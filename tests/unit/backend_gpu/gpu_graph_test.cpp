// SPDX-License-Identifier: Apache-2.0
// gpu_graph_test.cpp: capture_graph and StepGraph (gpu_graph.h, ST1). A captured graph must give
// the same bits as running the same ops eagerly, read its inputs from device memory at every
// launch, and hold the vendor GEMMs too. A failed capture must leave the stream usable, because the
// caller then runs the step eagerly. Skips without a GPU.

#include "gpu_graph.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <random>
#include <span>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "gpu_device.h"
#include "gpu_ops.h"
#include "ops/device.h"
#include "ops/gemm_args.h"
#include "ulie/dtype.h"
#include "ulie/status.h"

namespace {

using ulie::Status;
using ulie::ops::Buffer;

class GpuGraph : public ::testing::Test {
protected:
    void SetUp() override {
        auto probe = ulie::gpu::device_probe().probe();
        if (!probe.ok() || probe->devices.empty()) {
            GTEST_SKIP() << "no GPU";
        }
        dev_ = std::move(probe->devices.front());
        auto stream = dev_->create_stream();
        ASSERT_TRUE(stream.ok()) << stream.status().to_string();
        stream_ = std::move(stream).value();
    }

    template <typename T>
    Buffer put(const std::vector<T>& host) {
        auto b = dev_->alloc(host.size() * sizeof(T));
        EXPECT_TRUE(b.ok()) << b.status().to_string();
        EXPECT_TRUE(
            dev_->copy_to_device(*b, 0, host.data(), host.size() * sizeof(T), nullptr).ok());
        return std::move(b).value();
    }

    std::vector<uint32_t> bits(const Buffer& b) {
        std::vector<uint32_t> host(b.size() / sizeof(uint32_t));
        EXPECT_TRUE(dev_->copy_to_host(host.data(), b, 0, b.size(), nullptr).ok());
        return host;
    }

    std::vector<float> random(std::size_t n) {
        std::uniform_real_distribution<float> u(-1.0F, 1.0F);
        std::vector<float> v(n);
        for (float& x : v) {
            x = u(rng_);
        }
        return v;
    }

    static float* floats(const Buffer& b) { return static_cast<float*>(b.data()); }

    std::mt19937 rng_{61};
    std::unique_ptr<ulie::ops::Device> dev_;
    std::unique_ptr<ulie::ops::Stream> stream_;
};

// Capture runs nothing; every launch reads what the input buffer holds then.
TEST_F(GpuGraph, ReplayReadsTheInputsOfEachLaunch) {
    const std::size_t n = 1000;
    const Buffer b = put(std::vector<float>(n, 2.0F));
    const Buffer out = put(std::vector<float>(n, -1.0F));
    auto pinned = dev_->alloc_host(n * sizeof(float));
    auto back = dev_->alloc_host(n * sizeof(float));
    ASSERT_TRUE(pinned.ok() && back.ok());
    Buffer in = put(std::vector<float>(n, 0.0F));
    auto* host_in = static_cast<float*>(pinned->data());
    auto* host_out = static_cast<float*>(back->data());
    auto graph = ulie::gpu::capture_graph(*dev_, *stream_, [&]() -> Status {
        ULIE_RETURN_IF_ERROR(
            dev_->copy_to_device(in, 0, host_in, n * sizeof(float), stream_.get()));
        ULIE_RETURN_IF_ERROR(
            ulie::gpu::add(*dev_, floats(in), floats(b), floats(out), n, *stream_));
        return dev_->copy_to_host(host_out, out, 0, n * sizeof(float), stream_.get());
    });
    ASSERT_TRUE(graph.ok()) << graph.status().to_string();
    EXPECT_EQ((*graph)->nodes(), 3U);
    ASSERT_TRUE(stream_->synchronize().ok());
    EXPECT_EQ(bits(out), bits(put(std::vector<float>(n, -1.0F)))) << "capture must not run the ops";
    for (const float x : {1.0F, 5.0F, -3.0F}) {
        for (std::size_t i = 0; i < n; ++i) {
            host_in[i] = x + static_cast<float>(i);
        }
        ASSERT_TRUE((*graph)->launch(*stream_).ok());
        ASSERT_TRUE(stream_->synchronize().ok());
        for (std::size_t i = 0; i < n; ++i) {
            ASSERT_EQ(host_out[i], x + static_cast<float>(i) + 2.0F) << i;
        }
    }
}

// The vendor GEMMs (cuBLAS / hipBLAS) can be captured: FP32 with beta 0 and 1, and the 16-bit
// GemmEx. Replay equals the eager call bit for bit, also after another graph was captured with the
// same BLAS handle.
TEST_F(GpuGraph, VendorGemmReplaysExactly) {
    const std::size_t m = 3;
    const std::size_t n = 896;
    const std::size_t k = 1024;
    const Buffer a = put(random(m * k));
    const Buffer w = put(random(n * k));
    std::vector<uint16_t> w16(n * k);
    for (uint16_t& x : w16) {
        x = ulie::f32_to_f16_bits(random(1)[0]);
    }
    const Buffer w16_d = put(w16);
    const Buffer a16 = put(std::vector<uint16_t>(m * k));
    const std::vector<float> c0 = random(m * n);
    const auto fp32 = [&](float* c, float beta) {
        const ulie::ops::GemmArgs g{.trans_b = true,
                                    .m = m,
                                    .n = n,
                                    .k = k,
                                    .a = floats(a),
                                    .lda = k,
                                    .b = floats(w),
                                    .ldb = k,
                                    .beta = beta,
                                    .c = c,
                                    .ldc = n};
        return ulie::gpu::gemm_vendor(*dev_, g, *stream_);
    };
    const auto f16 = [&](float* c, float beta) {
        const ulie::gpu::GemmW16Args g{.m = m,
                                       .n = n,
                                       .k = k,
                                       .a = floats(a),
                                       .lda = k,
                                       .w = static_cast<const uint16_t*>(w16_d.data()),
                                       .ldw = k,
                                       .w_dtype = ulie::DType::kF16,
                                       .beta = beta,
                                       .c = c,
                                       .ldc = n,
                                       .a16 = static_cast<uint16_t*>(a16.data())};
        return ulie::gpu::gemm_w16_vendor(*dev_, g, *stream_);
    };
    std::vector<std::unique_ptr<ulie::gpu::StepGraph>> graphs;
    std::vector<Buffer> outs;
    std::vector<std::vector<uint32_t>> want;
    for (const bool half : {false, true}) {
        for (const float beta : {0.0F, 1.0F}) {
            const Buffer eager = put(c0);
            const Status s = half ? f16(floats(eager), beta) : fp32(floats(eager), beta);
            if (s.code() == ulie::ErrorCode::kUnsupported) {
                GTEST_SKIP() << s.to_string();
            }
            ASSERT_TRUE(s.ok()) << s.to_string();
            ASSERT_TRUE(stream_->synchronize().ok());
            want.push_back(bits(eager));
            outs.push_back(put(c0));
            float* c = floats(outs.back());
            auto graph = ulie::gpu::capture_graph(
                *dev_, *stream_, [&] { return half ? f16(c, beta) : fp32(c, beta); });
            ASSERT_TRUE(graph.ok()) << graph.status().to_string();
            graphs.push_back(std::move(graph).value());
        }
    }
    for (std::size_t i = 0; i < graphs.size(); ++i) {
        ASSERT_TRUE(graphs[i]->launch(*stream_).ok());
        ASSERT_TRUE(stream_->synchronize().ok());
        EXPECT_EQ(bits(outs[i]), want[i]) << "graph " << i;
    }
}

// Split-KV with the range length in device memory: one graph serves every context length that
// has the same number of ranges, each with the bits of the eager call.
TEST_F(GpuGraph, SplitKvReadsTheRangeLengthFromTheDevice) {
    const std::size_t heads = 2;
    const std::size_t dim = 32;
    const std::size_t block = 16;
    const std::size_t blocks = 8;
    const Buffer k = put(random(blocks * block * heads * dim));
    const Buffer v = put(random(blocks * block * heads * dim));
    const ulie::gpu::PagedKvView kv{.k = floats(k),
                                    .v = floats(v),
                                    .num_blocks = blocks,
                                    .block_size = block,
                                    .kv_heads = heads,
                                    .head_dim = dim};
    const Buffer q = put(random(heads * dim));
    const Buffer out = put(std::vector<float>(heads * dim));
    Buffer pos = put(std::vector<int32_t>{0});
    Buffer len = put(std::vector<uint32_t>{0});
    const Buffer seq = put(std::vector<int32_t>{0});
    const Buffer indptr = put(std::vector<int32_t>{0, 8});
    const Buffer indices = put(std::vector<int32_t>{5, 2, 7, 0, 3, 6, 1, 4});
    const std::size_t cap = heads * 4 * (dim + 2);
    const Buffer partial = put(std::vector<float>(cap));
    const ulie::gpu::PagedAttentionArgs args{
        .n_tokens = 1,
        .n_heads = heads,
        .n_kv_heads = heads,
        .head_dim = dim,
        .scale = 0.5F,
        .q = floats(q),
        .out = floats(out),
        .positions = static_cast<const int32_t*>(pos.data()),
        .token_seq = static_cast<const int32_t*>(seq.data()),
        .n_seqs = 1,
        .indptr = static_cast<const int32_t*>(indptr.data()),
        .indices = static_cast<const int32_t*>(indices.data())};
    const ulie::gpu::SplitKvWork by_value{
        .partial = floats(partial), .capacity = cap, .max_splits = 4, .chunk = 32};
    ulie::gpu::SplitKvWork by_device = by_value;
    by_device.split_len = static_cast<const uint32_t*>(len.data());
    // 65 to 96 keys: 3 ranges.
    auto graph = ulie::gpu::capture_graph(*dev_, *stream_, [&] {
        return ulie::gpu::paged_attention_split(*dev_, args, kv, by_device, 65, nullptr, *stream_);
    });
    ASSERT_TRUE(graph.ok()) << graph.status().to_string();
    EXPECT_EQ((*graph)->nodes(), 2U);
    for (const std::size_t keys : {65U, 80U, 95U, 96U}) {
        ASSERT_EQ(ulie::gpu::split_kv_count(by_value, keys), 3U);
        const auto last = static_cast<int32_t>(keys - 1);
        const auto range = static_cast<uint32_t>(ulie::gpu::split_kv_len(by_value, keys));
        EXPECT_EQ(range, (keys + 2) / 3);
        ASSERT_TRUE(dev_->copy_to_device(pos, 0, &last, sizeof(last), nullptr).ok());
        ASSERT_TRUE(dev_->copy_to_device(len, 0, &range, sizeof(range), nullptr).ok());
        ASSERT_TRUE(
            ulie::gpu::paged_attention_split(*dev_, args, kv, by_value, keys, nullptr, *stream_)
                .ok());
        ASSERT_TRUE(stream_->synchronize().ok());
        const std::vector<uint32_t> want = bits(out);
        const std::vector<float> zeros(heads * dim);
        ASSERT_TRUE(dev_->copy_to_device(const_cast<Buffer&>(out), 0, zeros.data(),
                                         zeros.size() * sizeof(float), nullptr)
                        .ok());
        ASSERT_TRUE((*graph)->launch(*stream_).ok());
        ASSERT_TRUE(stream_->synchronize().ok());
        EXPECT_EQ(bits(out), want) << keys << " keys";
    }
}

// Waiting for the captured stream breaks the capture; an op's own error is passed on. Either way
// the stream runs eager work afterwards.
TEST_F(GpuGraph, AFailedCaptureLeavesTheStreamUsable) {
    const std::size_t n = 16;
    const Buffer a = put(std::vector<float>(n, 1.0F));
    const Buffer out = put(std::vector<float>(n, 0.0F));
    const auto add = [&] {
        return ulie::gpu::add(*dev_, floats(a), floats(a), floats(out), n, *stream_);
    };
    auto broken = ulie::gpu::capture_graph(*dev_, *stream_, [&]() -> Status {
        ULIE_RETURN_IF_ERROR(add());
        static_cast<void>(stream_->synchronize());
        return add();
    });
    EXPECT_FALSE(broken.ok());
    auto refused = ulie::gpu::capture_graph(*dev_, *stream_, [&]() -> Status {
        ULIE_RETURN_IF_ERROR(add());
        return Status::out_of_range("the op said no");
    });
    ASSERT_FALSE(refused.ok());
    EXPECT_EQ(refused.status().code(), ulie::ErrorCode::kOutOfRange);
    EXPECT_TRUE(dev_->last_error().ok());
    ASSERT_TRUE(add().ok());
    ASSERT_TRUE(stream_->synchronize().ok());
    EXPECT_EQ(bits(out), bits(put(std::vector<float>(n, 2.0F))));
}

}  // namespace
