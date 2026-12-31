// SPDX-License-Identifier: Apache-2.0
// testkit/gpu_checks.cpp: the GPU ops against their CPU twins on the user's GPU.

#include "testkit/gpu_checks.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include "backends/cpu/cpu_kernels.h"
#include "gpu_ops.h"
#include "models/gpu/gpu_llama_model.h"
#include "ops/gemm_args.h"
#include "ops/gemm_q4_args.h"
#include "ops/ops_registry.h"
#include "ops/q4_pick.h"
#include "ulie/dtype.h"
#include "ulie/status.h"

namespace ulie::testkit {

namespace {

constexpr float kUlp = FLT_EPSILON;  // 2^-23, as tests/unit/backend_gpu/gpu_kernels_test.cpp

// Device memory with host copies in and out on one stream.
class Scratch {
public:
    Scratch(ops::Device& device, ops::Stream& stream) : device_(device), stream_(stream) {}

    template <typename T>
    Result<T*> put(const std::vector<T>& host) {
        ULIE_ASSIGN_OR_RETURN(ops::Buffer b,
                              device_.alloc(std::max<std::size_t>(host.size(), 1) * sizeof(T)));
        ULIE_RETURN_IF_ERROR(
            device_.copy_to_device(b, 0, host.data(), host.size() * sizeof(T), nullptr));
        auto* p = static_cast<T*>(b.data());
        buffers_.push_back(std::move(b));
        return p;
    }

    Result<std::vector<float>> get(const float* p, std::size_t n) {
        ULIE_RETURN_IF_ERROR(stream_.synchronize());
        for (const ops::Buffer& b : buffers_) {
            if (b.data() == p) {
                std::vector<float> out(n);
                ULIE_RETURN_IF_ERROR(
                    device_.copy_to_host(out.data(), b, 0, n * sizeof(float), nullptr));
                return out;
            }
        }
        return Status::internal("selftest: unknown device pointer");
    }

private:
    ops::Device& device_;
    ops::Stream& stream_;
    std::vector<ops::Buffer> buffers_;
};

std::string sizes_text(const std::vector<std::size_t>& sizes) {
    std::string s = "n in {";
    for (std::size_t i = 0; i < sizes.size(); ++i) {
        s += (i > 0 ? ", " : "") + std::to_string(sizes[i]);
    }
    return s + "}";
}

Check error_check(const std::string& name, const std::string& device, const Status& s) {
    return {.name = name,
            .device = device,
            .status = "fail",
            .detail = s.to_string(),
            .max_error = std::nullopt};
}

}  // namespace

std::vector<Check> gpu_kernel_checks(ops::Device& device, bool full) {
    std::vector<Check> checks;
    const std::string id = device.id();
    auto stream_or = device.create_stream();
    if (!stream_or.ok()) {
        checks.push_back(error_check("kernel.setup", id, stream_or.status()));
        return checks;
    }
    ops::Stream& stream = **stream_or;
    std::mt19937 rng(20261211);
    const std::vector<std::size_t> sizes =
        full ? std::vector<std::size_t>{1, 7, 32, 33, 255, 1031, 4099}
             : std::vector<std::size_t>{1, 33, 1031};
    const std::string sizes_s = sizes_text(sizes);

    // Each block runs one op over the grid; a device error fails that op's check only.
    auto run = [&](const std::string& name, const std::string& shapes, auto&& body) {
        std::vector<Comparison> cases;
        const Status s = body(cases);
        if (!s.ok()) {
            checks.push_back(error_check(name, id, s));
        } else {
            add_result(checks, name, id, cases, shapes);
        }
    };

    run("kernel.embedding.generic", "vocab 50, " + sizes_s + " rows of 33",
        [&](std::vector<Comparison>& cases) -> Status {
            for (const std::size_t n : sizes) {
                Scratch s(device, stream);
                const std::size_t vocab = 50;
                const std::size_t dim = 33;
                const auto table = random_floats(rng, vocab * dim, -1.0F, 1.0F);
                std::vector<int32_t> ids(n);
                std::uniform_int_distribution<int32_t> pick(0, static_cast<int32_t>(vocab) - 1);
                for (int32_t& v : ids) {
                    v = pick(rng);
                }
                ids[n - 1] = static_cast<int32_t>(vocab) - 1;  // the last row
                std::vector<float> want(n * dim);
                ULIE_RETURN_IF_ERROR(
                    cpu::embedding_ref(table.data(), vocab, dim, ids.data(), n, want.data()));
                ULIE_ASSIGN_OR_RETURN(const float* t, s.put(table));
                ULIE_ASSIGN_OR_RETURN(const int32_t* d_ids, s.put(ids));
                ULIE_ASSIGN_OR_RETURN(float* out, s.put(std::vector<float>(n * dim)));
                ULIE_RETURN_IF_ERROR(
                    gpu::embedding(device, t, vocab, dim, d_ids, n, out, nullptr, stream));
                ULIE_ASSIGN_OR_RETURN(auto got, s.get(out, n * dim));
                cases.push_back(compare_exact(got, want));
            }
            return {};
        });

    run("kernel.add.generic", sizes_s, [&](std::vector<Comparison>& cases) -> Status {
        for (const std::size_t n : sizes) {
            Scratch s(device, stream);
            const auto a = random_floats(rng, n, -4.0F, 4.0F);
            const auto b = random_floats(rng, n, -4.0F, 4.0F);
            std::vector<float> want(n);
            cpu::add_ref(a.data(), b.data(), want.data(), n);
            ULIE_ASSIGN_OR_RETURN(const float* da, s.put(a));
            ULIE_ASSIGN_OR_RETURN(const float* db, s.put(b));
            ULIE_ASSIGN_OR_RETURN(float* out, s.put(std::vector<float>(n)));
            ULIE_RETURN_IF_ERROR(gpu::add(device, da, db, out, n, stream));
            ULIE_ASSIGN_OR_RETURN(auto got, s.get(out, n));
            cases.push_back(compare_exact(got, want));
        }
        return {};
    });

    run("kernel.silu_mul.generic", sizes_s, [&](std::vector<Comparison>& cases) -> Status {
        for (const std::size_t n : sizes) {
            Scratch s(device, stream);
            const auto gate = random_floats(rng, n, -20.0F, 20.0F);
            const auto up = random_floats(rng, n, -4.0F, 4.0F);
            std::vector<float> want(n);
            cpu::silu_mul_ref(gate.data(), up.data(), want.data(), n);
            ULIE_ASSIGN_OR_RETURN(const float* dg, s.put(gate));
            ULIE_ASSIGN_OR_RETURN(const float* du, s.put(up));
            ULIE_ASSIGN_OR_RETURN(float* out, s.put(std::vector<float>(n)));
            ULIE_RETURN_IF_ERROR(gpu::silu_mul(device, dg, du, out, n, stream));
            ULIE_ASSIGN_OR_RETURN(auto got, s.get(out, n));
            std::vector<float> bound(n);
            for (std::size_t i = 0; i < n; ++i) {
                bound[i] = 4.0F * kUlp * std::fabs(want[i]) + FLT_MIN;
            }
            cases.push_back(compare(got, want, bound));
        }
        return {};
    });

    run("kernel.rms_norm.generic", "3 rows, " + sizes_s,
        [&](std::vector<Comparison>& cases) -> Status {
            for (const std::size_t n : sizes) {
                Scratch s(device, stream);
                const std::size_t rows = 3;
                const auto x = random_floats(rng, rows * n, -8.0F, 8.0F);
                const auto w = random_floats(rng, n, 0.5F, 1.5F);
                std::vector<float> want(rows * n);
                cpu::rms_norm_ref(x.data(), w.data(), want.data(), rows, n, 1e-6F);
                ULIE_ASSIGN_OR_RETURN(const float* dx, s.put(x));
                ULIE_ASSIGN_OR_RETURN(const float* dw, s.put(w));
                ULIE_ASSIGN_OR_RETURN(float* out, s.put(std::vector<float>(rows * n)));
                ULIE_RETURN_IF_ERROR(gpu::rms_norm(device, dx, dw, out, rows, n, 1e-6F, stream));
                ULIE_ASSIGN_OR_RETURN(auto got, s.get(out, rows * n));
                std::vector<float> bound(rows * n);
                for (std::size_t i = 0; i < bound.size(); ++i) {
                    bound[i] =
                        (static_cast<float>(n) * kUlp + 8.0F * kUlp) * std::fabs(want[i]) + FLT_MIN;
                }
                cases.push_back(compare(got, want, bound));
            }
            return {};
        });

    run("kernel.rope.generic", "4 heads of 64, tokens in {1, 9, 40}",
        [&](std::vector<Comparison>& cases) -> Status {
            for (const std::size_t tokens : {std::size_t{1}, std::size_t{9}, std::size_t{40}}) {
                Scratch s(device, stream);
                const std::size_t heads = 4;
                const std::size_t head_dim = 64;
                std::vector<float> inv_freq(head_dim / 2);
                ULIE_RETURN_IF_ERROR(cpu::rope_inv_freq(head_dim, 1e6, nullptr, inv_freq.data()));
                std::vector<int32_t> positions(tokens);
                for (std::size_t t = 0; t < tokens; ++t) {
                    positions[t] = static_cast<int32_t>(t * 37 % 4096);
                }
                const auto x = random_floats(rng, tokens * heads * head_dim, -2.0F, 2.0F);
                auto want = x;
                cpu::rope_ref(want.data(), tokens, heads, head_dim, positions.data(),
                              inv_freq.data());
                ULIE_ASSIGN_OR_RETURN(float* dx, s.put(x));
                ULIE_ASSIGN_OR_RETURN(const int32_t* dp, s.put(positions));
                ULIE_ASSIGN_OR_RETURN(const float* df, s.put(inv_freq));
                ULIE_RETURN_IF_ERROR(
                    gpu::rope(device, dx, tokens, heads, head_dim, dp, df, stream));
                ULIE_ASSIGN_OR_RETURN(auto got, s.get(dx, x.size()));
                cases.push_back(compare_exact(got, want));
            }
            return {};
        });

    struct Shape {
        std::size_t m, n, k;
    };

    const std::vector<Shape> shapes =
        full ? std::vector<Shape>{{1, 64, 64},
                                  {3, 17, 100},
                                  {17, 33, 65},
                                  {64, 64, 256},
                                  {128, 96, 512}}
             : std::vector<Shape>{{1, 64, 64}, {17, 33, 65}, {64, 64, 256}};
    std::string shapes_s;
    for (const Shape& sh : shapes) {
        shapes_s += (shapes_s.empty() ? "" : ", ") + std::to_string(sh.m) + "x" +
                    std::to_string(sh.n) + "x" + std::to_string(sh.k);
    }
    using GemmOp = Status (*)(ops::Device&, const ops::GemmArgs&, ops::Stream&);
    for (const auto& [gemm_name, gemm] :
         {std::pair<std::string, GemmOp>{"vendor", gpu::gemm_vendor},
          std::pair<std::string, GemmOp>{"generic", gpu::gemm_generic}}) {
        std::vector<Comparison> cases;
        Status failed;
        bool unsupported = false;
        for (const Shape& sh : shapes) {
            Scratch s(device, stream);
            const auto a = random_floats(rng, sh.m * sh.k, -1.0F, 1.0F);
            const auto b = random_floats(rng, sh.k * sh.n, -1.0F, 1.0F);
            std::vector<float> want(sh.m * sh.n);
            ops::GemmArgs g{.m = sh.m,
                            .n = sh.n,
                            .k = sh.k,
                            .a = a.data(),
                            .lda = sh.k,
                            .b = b.data(),
                            .ldb = sh.n,
                            .c = want.data(),
                            .ldc = sh.n};
            cpu::gemm_ref(g);
            auto da = s.put(a);
            auto db = s.put(b);
            auto dc = s.put(std::vector<float>(sh.m * sh.n));
            if (!da.ok() || !db.ok() || !dc.ok()) {
                failed = !da.ok() ? da.status() : !db.ok() ? db.status() : dc.status();
                break;
            }
            g.a = *da;
            g.b = *db;
            g.c = *dc;
            if (const Status st = gemm(device, g, stream); !st.ok()) {
                unsupported = st.code() == ErrorCode::kUnsupported;
                failed = st;
                break;
            }
            auto got = s.get(*dc, sh.m * sh.n);
            if (!got.ok()) {
                failed = got.status();
                break;
            }
            cases.push_back(compare(*got, want, gemm_bound(a, b, sh.m, sh.n, sh.k)));
        }
        const std::string name = "kernel.gemm." + gemm_name;
        if (unsupported) {
            checks.push_back({.name = name,
                              .device = id,
                              .status = "skipped",
                              .detail = std::string(failed.message()),
                              .max_error = std::nullopt});
        } else if (!failed.ok()) {
            checks.push_back(error_check(name, id, failed));
        } else {
            add_result(checks, name, id, cases, "m x n x k: " + shapes_s);
        }
    }

    // INT4 weights (T47, T48): every kernel against the FP32 GEMM with the widened weights.
    struct Q4Shape {
        std::size_t m, n, k, group;
    };

    const std::vector<Q4Shape> q4_shapes =
        full ? std::vector<Q4Shape>{{1, 33, 200, 64},
                                    {3, 17, 96, 32},
                                    {9, 17, 256, 128},
                                    {12, 40, 100, 100},
                                    {40, 64, 512, 128}}
             : std::vector<Q4Shape>{{1, 33, 200, 64}, {9, 17, 256, 128}, {40, 64, 512, 128}};
    std::string q4_shapes_s;
    for (const Q4Shape& sh : q4_shapes) {
        q4_shapes_s += (q4_shapes_s.empty() ? "" : ", ") + std::to_string(sh.m) + "x" +
                       std::to_string(sh.n) + "x" + std::to_string(sh.k) + " in groups of " +
                       std::to_string(sh.group);
    }
    for (const std::string_view kernel :
         {ops::kQ4Direct, ops::kQ4Widen, ops::kQ4TensorCore, ops::kQ4WidenBf16}) {
        const std::string name = "kernel.gemm_q4." + std::string(kernel.substr(3));  // no "q4_"
        const bool tensor_core = kernel == ops::kQ4TensorCore;
        const bool widen_bf16 = kernel == ops::kQ4WidenBf16;
        if (const std::string why = ops::missing_caps(ops::kQ4TensorCoreNeeds, device.caps());
            (tensor_core || widen_bf16) && !why.empty()) {
            checks.push_back({.name = name,
                              .device = id,
                              .status = "skipped",
                              .detail = why,
                              .max_error = std::nullopt});
            continue;
        }
        run(name, "m x n x k: " + q4_shapes_s, [&](std::vector<Comparison>& cases) -> Status {
            for (const Q4Shape& sh : q4_shapes) {
                Scratch s(device, stream);
                const std::size_t unit = sh.group < sh.k ? sh.group : 32;
                const std::size_t stride = (sh.k + unit - 1) / unit * unit;
                std::vector<uint8_t> codes(sh.n * stride / 2);
                std::vector<uint8_t> zeros(sh.n * ((sh.k + sh.group - 1) / sh.group));
                std::vector<uint16_t> scales;
                std::uniform_int_distribution<int> byte(0, 255);
                std::ranges::generate(codes, [&] { return static_cast<uint8_t>(byte(rng)); });
                std::ranges::generate(zeros, [&] { return static_cast<uint8_t>(byte(rng) % 16); });
                for (const float f : random_floats(rng, zeros.size(), 0.001F, 0.02F)) {
                    scales.push_back(f32_to_f16_bits(f));
                }
                ops::GemmQ4Args g{.m = sh.m,
                                  .lda = sh.k,
                                  .w = {.codes = codes.data(),
                                        .scales = scales.data(),
                                        .zeros = zeros.data(),
                                        .scale_type = DType::kF16,
                                        .n = sh.n,
                                        .k = sh.k,
                                        .stride = stride,
                                        .group = sh.group},
                                  .ldc = sh.n};
                // The widened weights [k, n], for the bound and the FP32 reference.
                std::vector<float> rows(sh.n * sh.k);
                cpu::dequant_q4_ref(g.w, 0, sh.n, rows.data());
                if (widen_bf16) {  // as the kernel does
                    for (float& x : rows) {
                        x = bf16_bits_to_f32(f32_to_bf16_bits(x));
                    }
                }
                std::vector<float> b(rows.size());
                for (std::size_t i = 0; i < b.size(); ++i) {
                    b[i] = rows[((i % sh.n) * sh.k) + (i / sh.n)];
                }
                auto a = random_floats(rng, sh.m * sh.k, -1.0F, 1.0F);
                ULIE_ASSIGN_OR_RETURN(g.a, s.put(a));
                if (tensor_core) {  // the kernel rounds A, so the reference does as well
                    for (float& x : a) {
                        x = bf16_bits_to_f32(f32_to_bf16_bits(x));
                    }
                }
                std::vector<float> want(sh.m * sh.n);
                cpu::gemm_ref({.m = sh.m,
                               .n = sh.n,
                               .k = sh.k,
                               .a = a.data(),
                               .lda = sh.k,
                               .b = b.data(),
                               .ldb = sh.n,
                               .c = want.data(),
                               .ldc = sh.n});
                ULIE_ASSIGN_OR_RETURN(g.w.codes, s.put(codes));
                ULIE_ASSIGN_OR_RETURN(g.w.scales, s.put(scales));
                ULIE_ASSIGN_OR_RETURN(g.w.zeros, s.put(zeros));
                ULIE_ASSIGN_OR_RETURN(float* c, s.put(std::vector<float>(want.size())));
                g.c = c;
                if (kernel == ops::kQ4Direct) {
                    ULIE_RETURN_IF_ERROR(gpu::gemm_q4_direct(device, g, stream));
                } else if (tensor_core) {
                    const std::size_t values = gpu::q4_tile_values(sh.m, sh.k);
                    ULIE_ASSIGN_OR_RETURN(uint16_t* tiles, s.put(std::vector<uint16_t>(values)));
                    ULIE_RETURN_IF_ERROR(
                        gpu::gemm_q4_tensor_core(device, g, {tiles, values}, stream));
                } else if (widen_bf16) {  // in two parts, with ULIE's own GEMM, like q4_widen
                    const std::size_t values = (sh.n + 1) / 2 * sh.k;
                    ULIE_ASSIGN_OR_RETURN(uint16_t* wide, s.put(std::vector<uint16_t>(values)));
                    ULIE_RETURN_IF_ERROR(gpu::gemm_q4_widen_bf16(
                        device, g, {.rows = wide, .values = values}, stream));
                } else {  // in two parts, with ULIE's own GEMM: the vendor's is checked above
                    const std::size_t floats = (sh.n + 1) / 2 * sh.k;
                    ULIE_ASSIGN_OR_RETURN(float* wide, s.put(std::vector<float>(floats)));
                    ULIE_RETURN_IF_ERROR(gpu::gemm_q4_widen(
                        device, g, {.rows = wide, .floats = floats, .vendor = false}, stream));
                }
                ULIE_ASSIGN_OR_RETURN(auto got, s.get(c, want.size()));
                // The reference sums in double, so the doubled bound also covers tensor cores,
                // which may cut bits off a sum instead of rounding it.
                cases.push_back(compare(got, want, gemm_bound(a, b, sh.m, sh.n, sh.k)));
            }
            return {};
        });
    }
    return checks;
}

void gpu_golden_checks(const GoldenSet& set, const models::cpu::LlamaCpuModel& host,
                       ops::Device& device, std::size_t max_prompts, std::vector<Check>& checks) {
    // One sequence at a time: room for the longest golden prompt plus its generation.
    std::size_t longest = 0;
    for (const GoldenPrompt& p : set.prompts) {
        longest = std::max(longest, p.input.size() + p.want.size());
    }
    constexpr std::size_t kBlock = 16;
    const std::size_t blocks = (longest + kBlock - 1) / kBlock;
    const models::gpu::GpuModelLimits limits{.max_tokens = longest,
                                             .max_seqs = 1,
                                             .max_blocks_per_seq = blocks,
                                             .num_blocks = blocks,
                                             .block_size = kBlock};
    auto model = models::gpu::GpuLlamaModel::create(host, device, limits, nullptr);
    if (!model.ok()) {
        checks.push_back(error_check("golden." + set.model, device.id(), model.status()));
        return;
    }
    models::gpu::GpuLlamaModel& m = **model;
    // The model's KV pool is overwritten by each prompt's own blocks, so nothing to reset.
    run_golden(
        set, max_prompts, static_cast<std::size_t>(m.config().vocab_size), kBlock,
        [] { return Status{}; },
        [&m](const models::cpu::PagedBatch& batch, std::span<float> logits) {
            return m.forward_paged(batch, logits);
        },
        device.id(), /*allow_near_ties=*/true, checks);
}

}  // namespace ulie::testkit
