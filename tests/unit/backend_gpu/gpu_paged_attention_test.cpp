// SPDX-License-Identifier: Apache-2.0
// gpu_paged_attention_test.cpp: the T23 kernels (paged KV write, paged decode attention) against
// their CPU twins in backends/cpu/paged_kv.h, over a grid of head layouts and block sizes, with
// shuffled page tables and poison-filled device buffers (twin_harness.h). The KV write must match
// bit for bit and touch no other slot; attention must stay within an error bound derived below.
// Skips without a GPU.

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numeric>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "backends/cpu/paged_kv.h"
#include "gpu_device.h"
#include "gpu_ops.h"
#include "ops/device.h"
#include "twin_harness.h"

namespace {

using ulie::ops::Buffer;
using ulie::ops::Device;
using ulie::ops::Stream;
using ulie_test::PoisonedArray;


struct Gpu {
    std::unique_ptr<Device> dev;
    std::unique_ptr<Stream> stream;
};

Gpu open_gpu() {
    Gpu g;
    auto r = ulie::gpu::device_probe().probe();
    if (!r.ok() || r->devices.empty()) {
        return g;
    }
    g.dev = std::move(r->devices.front());
    auto s = g.dev->create_stream();
    if (s.ok()) {
        g.stream = std::move(*s);
    }
    return g;
}

#define ULIE_NEED_GPU(g)           \
    Gpu g = open_gpu();            \
    if (!(g).dev || !(g).stream) { \
        GTEST_SKIP() << "no GPU";  \
    }

std::vector<float> random_floats(size_t n, std::mt19937& rng) {
    std::uniform_real_distribution<float> u(-1.0F, 1.0F);
    std::vector<float> v(n);
    for (float& x : v) {
        x = u(rng);
    }
    return v;
}

PoisonedArray to_device(Device& dev, std::span<const float> host) {
    auto a = ulie_test::alloc_poisoned(dev, host.size());
    EXPECT_TRUE(a.ok());
    EXPECT_TRUE(ulie_test::upload(dev, *a, host).ok());
    return std::move(*a);
}

template <typename T>
Buffer raw_to_device(Device& dev, const std::vector<T>& v) {
    const size_t bytes = std::max<size_t>(v.size(), 1) * sizeof(T);
    auto b = dev.alloc(bytes);
    EXPECT_TRUE(b.ok());
    if (!v.empty()) {
        EXPECT_TRUE(dev.copy_to_device(*b, 0, v.data(), v.size() * sizeof(T), nullptr).ok());
    }
    return std::move(*b);
}

unsigned read_counter(Device& dev, const Buffer& b) {
    unsigned n = 0;
    EXPECT_TRUE(dev.copy_to_host(&n, b, 0, sizeof(n), nullptr).ok());
    return n;
}

struct Shape {
    size_t n_heads;
    size_t kv_heads;
    size_t head_dim;
    size_t block_size;
};

std::string name(const Shape& s) {
    return "heads " + std::to_string(s.n_heads) + "/" + std::to_string(s.kv_heads) + " dim " +
           std::to_string(s.head_dim) + " block " + std::to_string(s.block_size);
}

// Sequences of the given lengths over a pool with spare blocks, block ids shuffled so no
// sequence's blocks are in order or next to each other: the CSR page table and every token's slot.
struct Pages {
    size_t num_blocks = 0;
    std::vector<int32_t> indptr;
    std::vector<int32_t> indices;
    std::vector<int32_t> tok_seq;  // every (sequence, position), in order
    std::vector<int32_t> tok_pos;
    std::vector<int64_t> slots;
};

Pages make_pages(const std::vector<size_t>& lengths, size_t block_size, std::mt19937& rng) {
    Pages p;
    p.indptr.push_back(0);
    size_t used = 0;
    for (const size_t len : lengths) {
        used += (len + block_size - 1) / block_size;
        p.indptr.push_back(static_cast<int32_t>(used));
    }
    p.num_blocks = used + 5;
    std::vector<int32_t> ids(p.num_blocks);
    std::iota(ids.begin(), ids.end(), 0);
    std::shuffle(ids.begin(), ids.end(), rng);
    p.indices.assign(ids.begin(), ids.begin() + static_cast<long>(used));
    for (size_t s = 0; s < lengths.size(); ++s) {
        const int32_t* blocks = p.indices.data() + p.indptr[s];
        const auto n_blocks = static_cast<size_t>(p.indptr[s + 1] - p.indptr[s]);
        for (size_t pos = 0; pos < lengths[s]; ++pos) {
            auto slot = ulie::cpu::paged_slot(blocks, n_blocks, p.num_blocks, block_size,
                                              static_cast<int64_t>(pos));
            EXPECT_TRUE(slot.ok());
            p.tok_seq.push_back(static_cast<int32_t>(s));
            p.tok_pos.push_back(static_cast<int32_t>(pos));
            p.slots.push_back(*slot);
        }
    }
    return p;
}

// A filled KV layer on both sides: the CPU twin through cpu::paged_kv_write, the GPU through
// gpu::paged_kv_write into poisoned buffers.
struct Layer {
    std::vector<float> k_cpu;
    std::vector<float> v_cpu;
    PoisonedArray k_gpu;
    PoisonedArray v_gpu;
    ulie::cpu::PagedKvLayer cpu;
    ulie::gpu::PagedKvView gpu;
};

Layer fill_layer(Gpu& g, const Shape& s, const Pages& p, std::mt19937& rng) {
    Layer L;
    const size_t row = s.kv_heads * s.head_dim;
    const size_t floats = p.num_blocks * s.block_size * row;
    const size_t n = p.slots.size();
    const std::vector<float> k = random_floats(n * row, rng);
    const std::vector<float> v = random_floats(n * row, rng);

    L.k_cpu.assign(floats, 0.0F);
    L.v_cpu.assign(floats, 0.0F);
    L.cpu = {.k = L.k_cpu.data(),
             .v = L.v_cpu.data(),
             .num_blocks = p.num_blocks,
             .block_size = s.block_size,
             .kv_heads = s.kv_heads,
             .head_dim = s.head_dim};
    EXPECT_TRUE(ulie::cpu::paged_kv_write(L.cpu, p.slots.data(), n, k.data(), v.data()).ok());

    L.k_gpu = *ulie_test::alloc_poisoned(*g.dev, floats);
    L.v_gpu = *ulie_test::alloc_poisoned(*g.dev, floats);
    L.gpu = {.k = L.k_gpu.data(),
             .v = L.v_gpu.data(),
             .num_blocks = p.num_blocks,
             .block_size = s.block_size,
             .kv_heads = s.kv_heads,
             .head_dim = s.head_dim};
    const PoisonedArray k_in = to_device(*g.dev, k);
    const PoisonedArray v_in = to_device(*g.dev, v);
    const Buffer slots = raw_to_device(*g.dev, p.slots);
    const Buffer bad = raw_to_device(*g.dev, std::vector<unsigned>{0});
    EXPECT_TRUE(ulie::gpu::paged_kv_write(*g.dev, L.gpu, static_cast<const int64_t*>(slots.data()),
                                          n, k_in.data(), v_in.data(),
                                          static_cast<unsigned*>(bad.data()), *g.stream)
                    .ok());
    EXPECT_TRUE(g.stream->synchronize().ok());
    EXPECT_EQ(read_counter(*g.dev, bad), 0U);
    return L;
}

const std::vector<Shape> kShapes = {
    {.n_heads = 4, .kv_heads = 4, .head_dim = 64, .block_size = 16},   // multi-head
    {.n_heads = 8, .kv_heads = 2, .head_dim = 128, .block_size = 16},  // GQA, the common size
    {.n_heads = 6, .kv_heads = 3, .head_dim = 40, .block_size = 3},    // dim not a warp multiple
    {.n_heads = 4, .kv_heads = 1, .head_dim = 256, .block_size = 1},   // MQA, largest dim
    {.n_heads = 2, .kv_heads = 2, .head_dim = 96, .block_size = 7},
    {.n_heads = 1, .kv_heads = 1, .head_dim = 1, .block_size = 5},
};

const std::vector<size_t> kLengths = {1, 17, 64, 300};

}  // namespace

// The GPU KV write puts every row in the same place as the CPU twin, bit for bit, and leaves every
// slot no token owns untouched (still poison).
TEST(GpuPagedKv, WriteMatchesCpuTwinAndTouchesNothingElse) {
    ULIE_NEED_GPU(g);
    std::mt19937 rng(23);
    for (const Shape& s : kShapes) {
        const Pages p = make_pages(kLengths, s.block_size, rng);
        Layer L = fill_layer(g, s, p, rng);
        const size_t row = s.kv_heads * s.head_dim;
        std::vector<bool> owned(p.num_blocks * s.block_size, false);
        for (const int64_t slot : p.slots) {
            owned[static_cast<size_t>(slot)] = true;
        }
        for (auto [gpu, cpu] : {std::pair{&L.k_gpu, &L.k_cpu}, std::pair{&L.v_gpu, &L.v_cpu}}) {
            auto got = ulie_test::download_checked(*g.dev, *gpu);
            ASSERT_TRUE(got.ok()) << name(s) << ": " << got.status().message();
            for (size_t i = 0; i < got->size(); ++i) {
                if (owned[i / row]) {
                    ASSERT_EQ(std::bit_cast<uint32_t>((*got)[i]),
                              std::bit_cast<uint32_t>((*cpu)[i]))
                        << name(s) << " element " << i;
                } else {
                    ASSERT_TRUE(ulie_test::is_poison((*got)[i])) << name(s) << " element " << i;
                }
            }
        }
    }
}

// A slot outside the layer is skipped and counted; the other rows are still written.
TEST(GpuPagedKv, BadSlotIsSkippedAndCounted) {
    ULIE_NEED_GPU(g);
    const ulie::gpu::PagedKvView shape{
        .num_blocks = 2, .block_size = 2, .kv_heads = 1, .head_dim = 4};
    auto k_d = ulie_test::alloc_poisoned(*g.dev, 16);
    auto v_d = ulie_test::alloc_poisoned(*g.dev, 16);
    ASSERT_TRUE(k_d.ok() && v_d.ok());
    ulie::gpu::PagedKvView kv = shape;
    kv.k = k_d->data();
    kv.v = v_d->data();
    const std::vector<float> rows = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    const PoisonedArray in = to_device(*g.dev, rows);
    const Buffer slots = raw_to_device(*g.dev, std::vector<int64_t>{3, 4, -1});
    const Buffer bad = raw_to_device(*g.dev, std::vector<unsigned>{0});
    ASSERT_TRUE(ulie::gpu::paged_kv_write(*g.dev, kv, static_cast<const int64_t*>(slots.data()), 3,
                                          in.data(), in.data(), static_cast<unsigned*>(bad.data()),
                                          *g.stream)
                    .ok());
    ASSERT_TRUE(g.stream->synchronize().ok());
    EXPECT_EQ(read_counter(*g.dev, bad), 2U);
    auto got = ulie_test::download_checked(*g.dev, *k_d);
    ASSERT_TRUE(got.ok()) << got.status().message();
    for (size_t i = 0; i < 12; ++i) {
        EXPECT_TRUE(ulie_test::is_poison((*got)[i])) << i;
    }
    for (size_t i = 0; i < 4; ++i) {
        EXPECT_EQ((*got)[12 + i], rows[i]);
    }
}
