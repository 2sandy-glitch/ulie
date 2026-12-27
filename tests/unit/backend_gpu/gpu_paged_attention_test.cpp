// SPDX-License-Identifier: Apache-2.0
// gpu_paged_attention_test.cpp: the T23 kernels (paged KV write, paged decode attention) against
// their CPU twins in backends/cpu/attention/paged_kv.h, over a grid of head layouts and block
// sizes, with shuffled page tables and poison-filled device buffers (twin_harness.h). The KV write
// must match bit for bit and touch no other slot; attention must stay within an error bound derived
// below. Skips without a GPU.

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "backends/cpu/attention/paged_kv.h"
#include "backends/cpu/cpu_kernels.h"
#include "gpu_device.h"
#include "gpu_ops.h"
#include "int8_kv_twin.h"
#include "ops/device.h"
#include "twin_harness.h"
#include "ulie/dtype.h"

namespace {

using ulie::ops::Buffer;
using ulie::ops::Device;
using ulie::ops::Stream;
using ulie_test::PoisonedArray;

constexpr double kU = 0x1p-24;  // unit roundoff of FP32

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
    // int8 storage (ST2). k_cpu and v_cpu then hold the twin's numbers read back as FP32, so the
    // FP32 oracle over `cpu` is the oracle of the int8 kernels too.
    bool int8 = false;
    ulie_test::Int8KvTwin twin;
    Buffer k16_gpu;
    Buffer v8_gpu;
    PoisonedArray v_scale_gpu;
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

// The same with int8 storage on both sides, from the same kind of FP32 rows.
Layer fill_int8_layer(Gpu& g, const Shape& s, const Pages& p, std::mt19937& rng) {
    Layer L;
    L.int8 = true;
    const size_t row = s.kv_heads * s.head_dim;
    const size_t slots = p.num_blocks * s.block_size;
    const size_t n = p.slots.size();
    const std::vector<float> k = random_floats(n * row, rng);
    const std::vector<float> v = random_floats(n * row, rng);

    L.twin.resize(slots, s.kv_heads, s.head_dim, ulie_test::poison());
    L.k16_gpu = raw_to_device(*g.dev, L.twin.k);
    L.v8_gpu = raw_to_device(*g.dev, L.twin.v);
    L.v_scale_gpu = *ulie_test::alloc_poisoned(*g.dev, slots * s.kv_heads);
    const auto twin = L.twin.layer(p.num_blocks, s.block_size, s.kv_heads, s.head_dim);
    EXPECT_TRUE(ulie::cpu::paged_kv_write_int8(twin, p.slots.data(), n, k.data(), v.data()).ok());
    L.k_cpu.resize(slots * row);
    L.v_cpu.resize(slots * row);
    ulie::cpu::dequantize_kv(twin, L.k_cpu.data(), L.v_cpu.data());
    L.cpu = {.k = L.k_cpu.data(),
             .v = L.v_cpu.data(),
             .num_blocks = p.num_blocks,
             .block_size = s.block_size,
             .kv_heads = s.kv_heads,
             .head_dim = s.head_dim};
    L.gpu = {.num_blocks = p.num_blocks,
             .block_size = s.block_size,
             .kv_heads = s.kv_heads,
             .head_dim = s.head_dim,
             .k16 = static_cast<uint16_t*>(L.k16_gpu.data()),
             .v8 = static_cast<int8_t*>(L.v8_gpu.data()),
             .v_scale = L.v_scale_gpu.data()};
    const PoisonedArray k_in = to_device(*g.dev, k);
    const PoisonedArray v_in = to_device(*g.dev, v);
    const Buffer slots_d = raw_to_device(*g.dev, p.slots);
    const Buffer bad = raw_to_device(*g.dev, std::vector<unsigned>{0});
    EXPECT_TRUE(ulie::gpu::paged_kv_write(
                    *g.dev, L.gpu, static_cast<const int64_t*>(slots_d.data()), n, k_in.data(),
                    v_in.data(), static_cast<unsigned*>(bad.data()), *g.stream)
                    .ok());
    EXPECT_TRUE(g.stream->synchronize().ok());
    EXPECT_EQ(read_counter(*g.dev, bad), 0U);
    return L;
}

// The error bound of one GPU attention output against the double oracle, from the FP32 rounding of
// each step (u = 2^-24, d = head_dim, n = visible keys, S = max_j |scale| * sum_i |q_i| |k_j,i|):
//   each score is off by at most e_s = (d + 2) u S (dot product of d terms, then the scale);
//   each softmax weight, relative, by at most r = 2 e_s + (2 n + 16) u (two scores in the
//   exponent, expf within 2 ulp, the online rescaling multiplies once per key, the warp merge);
//   out_i = sum_j p_j v_j / sum_j p_j is off by at most (2 r + n u) max_j |v_j,i|,
// plus one rounding of the oracle's own result.
std::vector<float> attention_bounds(const Shape& s, const Pages& p, const Layer& L,
                                    const std::vector<float>& q, const std::vector<int32_t>& seq,
                                    const std::vector<int32_t>& pos, float scale,
                                    const std::vector<float>& want, size_t splits = 1,
                                    size_t window = 0) {
    const size_t d = s.head_dim;
    const size_t row = s.kv_heads * d;
    const size_t group = s.n_heads / s.kv_heads;
    std::vector<float> bound(want.size());
    for (size_t t = 0; t < seq.size(); ++t) {
        const int32_t* blocks = p.indices.data() + p.indptr[static_cast<size_t>(seq[t])];
        const auto end = static_cast<size_t>(pos[t]) + 1;
        const size_t first = ulie::cpu::first_visible_key(end - 1, window);
        const size_t n = end - first;
        for (size_t h = 0; h < s.n_heads; ++h) {
            const float* qh = q.data() + ((t * s.n_heads) + h) * d;
            const size_t off = (h / group) * d;
            double big_s = 0.0;
            std::vector<double> big_v(d, 0.0);
            for (size_t j = first; j < end; ++j) {
                const auto b = static_cast<size_t>(blocks[j / s.block_size]);
                const size_t base = ((b * s.block_size) + (j % s.block_size)) * row + off;
                double sum = 0.0;
                for (size_t i = 0; i < d; ++i) {
                    sum += std::fabs(static_cast<double>(qh[i]) *
                                     static_cast<double>(L.k_cpu[base + i]));
                    big_v[i] =
                        std::max(big_v[i], std::fabs(static_cast<double>(L.v_cpu[base + i])));
                }
                big_s = std::max(big_s, std::fabs(static_cast<double>(scale)) * sum);
            }
            // int8 KV (ST2): one rounding more for the row's scale and one for the oracle's
            // read-back, in the scores here and in the values below.
            const double scale_steps = L.int8 ? 2.0 : 0.0;
            const double e_s = (static_cast<double>(d + 2) + scale_steps) * kU * big_s;
            // Split-KV adds one more rescaled merge per split (ST7).
            const double r = (2.0 * e_s) + (static_cast<double>((2 * n) + 16 + (4 * splits)) * kU);
            for (size_t i = 0; i < d; ++i) {
                const size_t at = ((t * s.n_heads) + h) * d + i;
                const double e =
                    ((2.0 * r) + ((static_cast<double>(n) + scale_steps) * kU)) * big_v[i] +
                    (kU * std::fabs(static_cast<double>(want[at])));
                bound[at] = static_cast<float>(e);
            }
        }
    }
    return bound;
}

// Prefill tiles over a flattened batch: runs of consecutive tokens of one sequence, cut at
// kPrefillTile tokens.
std::vector<ulie::gpu::PrefillTile> make_tiles(const std::vector<int32_t>& seq) {
    std::vector<ulie::gpu::PrefillTile> tiles;
    for (size_t t = 0; t < seq.size(); ++t) {
        if (tiles.empty() || seq[t] != seq[static_cast<size_t>(tiles.back().first_token)] ||
            tiles.back().n_tokens == ulie::gpu::kPrefillTile) {
            tiles.push_back({.first_token = static_cast<int32_t>(t), .n_tokens = 0});
        }
        ++tiles.back().n_tokens;
    }
    return tiles;
}

// Runs GPU and oracle attention for the tokens (seq[t], pos[t]) and compares them; with
// `prefill`, through paged_prefill_attention over make_tiles(seq).
// With `split` (and not prefill), through paged_attention_split with that chunk and cap. `window`:
// the sliding window of both sides (T38; 0: full causal attention).
struct SplitCase {
    size_t chunk = 0;
    size_t max_splits = 0;
};

void check_attention(Gpu& g, const Shape& s, const Pages& p, Layer& L,
                     const std::vector<int32_t>& seq, const std::vector<int32_t>& pos,
                     std::mt19937& rng, bool prefill = false, const SplitCase* split = nullptr,
                     size_t window = 0) {
    const size_t n = seq.size();
    const size_t q_floats = n * s.n_heads * s.head_dim;
    const std::vector<float> q = random_floats(q_floats, rng);
    const float scale = 1.0F / std::sqrt(static_cast<float>(s.head_dim));

    std::vector<float> want(q_floats);
    ulie::cpu::PagedAttentionArgs ca{.n_tokens = n,
                                     .n_heads = s.n_heads,
                                     .n_kv_heads = s.kv_heads,
                                     .head_dim = s.head_dim,
                                     .scale = scale,
                                     .q = q.data(),
                                     .out = want.data(),
                                     .positions = pos.data(),
                                     .token_seq = seq.data(),
                                     .n_seqs = p.indptr.size() - 1,
                                     .indptr = p.indptr.data(),
                                     .indices = p.indices.data(),
                                     .window = window};
    ASSERT_TRUE(ulie::cpu::paged_attention_ref(ca, L.cpu).ok());

    size_t splits = 1;
    const PoisonedArray q_d = to_device(*g.dev, q);
    auto out_d = ulie_test::alloc_poisoned(*g.dev, q_floats);
    ASSERT_TRUE(out_d.ok());
    const Buffer pos_d = raw_to_device(*g.dev, pos);
    const Buffer seq_d = raw_to_device(*g.dev, seq);
    const Buffer indptr_d = raw_to_device(*g.dev, p.indptr);
    const Buffer indices_d = raw_to_device(*g.dev, p.indices);
    const Buffer bad = raw_to_device(*g.dev, std::vector<unsigned>{0});
    ulie::gpu::PagedAttentionArgs ga{.n_tokens = n,
                                     .n_heads = s.n_heads,
                                     .n_kv_heads = s.kv_heads,
                                     .head_dim = s.head_dim,
                                     .scale = scale,
                                     .q = q_d.data(),
                                     .out = out_d->data(),
                                     .positions = static_cast<const int32_t*>(pos_d.data()),
                                     .token_seq = static_cast<const int32_t*>(seq_d.data()),
                                     .n_seqs = p.indptr.size() - 1,
                                     .indptr = static_cast<const int32_t*>(indptr_d.data()),
                                     .indices = static_cast<const int32_t*>(indices_d.data()),
                                     .window = window};
    if (prefill) {
        const std::vector<ulie::gpu::PrefillTile> tiles = make_tiles(seq);
        const Buffer tiles_d = raw_to_device(*g.dev, tiles);
        ASSERT_TRUE(ulie::gpu::paged_prefill_attention(
                        *g.dev, ga, L.gpu,
                        static_cast<const ulie::gpu::PrefillTile*>(tiles_d.data()), tiles.size(),
                        static_cast<unsigned*>(bad.data()), *g.stream)
                        .ok());
        ASSERT_TRUE(g.stream->synchronize().ok());
    } else if (split != nullptr) {
        size_t max_visible = 0;
        for (const int32_t x : pos) {
            const auto end = static_cast<size_t>(x) + 1;
            max_visible =
                std::max(max_visible, end - ulie::cpu::first_visible_key(end - 1, window));
        }
        const size_t cap = n * s.n_heads * split->max_splits * (s.head_dim + 2);
        auto work = ulie_test::alloc_poisoned(*g.dev, cap);
        ASSERT_TRUE(work.ok());
        const ulie::gpu::SplitKvWork w{.partial = work->data(),
                                       .capacity = cap,
                                       .max_splits = split->max_splits,
                                       .chunk = split->chunk};
        splits = ulie::gpu::split_kv_count(w, max_visible);
        ASSERT_TRUE(ulie::gpu::paged_attention_split(*g.dev, ga, L.gpu, w, max_visible,
                                                     static_cast<unsigned*>(bad.data()), *g.stream)
                        .ok());
        ASSERT_TRUE(g.stream->synchronize().ok());
        // The workspace must not be written past what this step needs.
        auto used = ulie_test::download_checked(*g.dev, *work);
        ASSERT_TRUE(used.ok()) << used.status().message();
    } else {
        ASSERT_TRUE(ulie::gpu::paged_attention(*g.dev, ga, L.gpu,
                                               static_cast<unsigned*>(bad.data()), *g.stream)
                        .ok());
        ASSERT_TRUE(g.stream->synchronize().ok());
    }
    EXPECT_EQ(read_counter(*g.dev, bad), 0U) << name(s);
    auto got = ulie_test::download_checked(*g.dev, *out_d);
    ASSERT_TRUE(got.ok()) << name(s) << ": " << got.status().message();
    const std::vector<float> bound =
        attention_bounds(s, p, L, q, seq, pos, scale, want, splits, window);
    EXPECT_EQ(ulie_test::first_mismatch(*got, want, bound, [](size_t) { return false; }), "")
        << name(s);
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

// Decode: one query per sequence at its last position, over the shuffled pages.
TEST(GpuPagedAttention, DecodeMatchesOracleOverShuffledPages) {
    ULIE_NEED_GPU(g);
    std::mt19937 rng(2300);
    for (const Shape& s : kShapes) {
        const Pages p = make_pages(kLengths, s.block_size, rng);
        Layer L = fill_layer(g, s, p, rng);
        std::vector<int32_t> seq;
        std::vector<int32_t> pos;
        for (size_t i = 0; i < kLengths.size(); ++i) {
            seq.push_back(static_cast<int32_t>(i));
            pos.push_back(static_cast<int32_t>(kLengths[i] - 1));
        }
        check_attention(g, s, p, L, seq, pos, rng);
    }
}

// A flattened batch: every position of every sequence, in a shuffled order, so each token's
// output must depend only on its own query and its own sequence's keys.
TEST(GpuPagedAttention, MixedBatchMatchesOracle) {
    ULIE_NEED_GPU(g);
    std::mt19937 rng(2301);
    for (const Shape& s : kShapes) {
        const Pages p = make_pages({5, 33, 70}, s.block_size, rng);
        Layer L = fill_layer(g, s, p, rng);
        std::vector<size_t> order(p.tok_seq.size());
        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin(), order.end(), rng);
        std::vector<int32_t> seq;
        std::vector<int32_t> pos;
        for (const size_t i : order) {
            seq.push_back(p.tok_seq[i]);
            pos.push_back(p.tok_pos[i]);
        }
        check_attention(g, s, p, L, seq, pos, rng);
    }
}

// Bad tokens (row past the table, position past the blocks, a block id outside the pool) get a
// zero output and are counted; the good token in the same batch is unaffected.
TEST(GpuPagedAttention, BadTokensGiveZerosAndAreCounted) {
    ULIE_NEED_GPU(g);
    std::mt19937 rng(2302);
    const Shape s{.n_heads = 4, .kv_heads = 2, .head_dim = 32, .block_size = 4};
    Pages p = make_pages({8, 8}, s.block_size, rng);
    Layer L = fill_layer(g, s, p, rng);
    p.indices[static_cast<size_t>(p.indptr[1])] =
        static_cast<int32_t>(p.num_blocks);  // sequence 1: bad first block
    const std::vector<int32_t> seq = {0, 2, 0, 1};
    const std::vector<int32_t> pos = {7, 0, 8, 3};  // good, bad row, past blocks, bad block
    const size_t q_floats = seq.size() * s.n_heads * s.head_dim;
    const PoisonedArray q_d = to_device(*g.dev, random_floats(q_floats, rng));
    auto out_d = ulie_test::alloc_poisoned(*g.dev, q_floats);
    ASSERT_TRUE(out_d.ok());
    const Buffer pos_d = raw_to_device(*g.dev, pos);
    const Buffer seq_d = raw_to_device(*g.dev, seq);
    const Buffer indptr_d = raw_to_device(*g.dev, p.indptr);
    const Buffer indices_d = raw_to_device(*g.dev, p.indices);
    const Buffer bad = raw_to_device(*g.dev, std::vector<unsigned>{0});
    const ulie::gpu::PagedAttentionArgs ga{
        .n_tokens = seq.size(),
        .n_heads = s.n_heads,
        .n_kv_heads = s.kv_heads,
        .head_dim = s.head_dim,
        .scale = 0.5F,
        .q = q_d.data(),
        .out = out_d->data(),
        .positions = static_cast<const int32_t*>(pos_d.data()),
        .token_seq = static_cast<const int32_t*>(seq_d.data()),
        .n_seqs = 2,
        .indptr = static_cast<const int32_t*>(indptr_d.data()),
        .indices = static_cast<const int32_t*>(indices_d.data())};
    ASSERT_TRUE(
        ulie::gpu::paged_attention(*g.dev, ga, L.gpu, static_cast<unsigned*>(bad.data()), *g.stream)
            .ok());
    ASSERT_TRUE(g.stream->synchronize().ok());
    EXPECT_EQ(read_counter(*g.dev, bad), 3U);
    auto got = ulie_test::download_checked(*g.dev, *out_d);
    ASSERT_TRUE(got.ok()) << got.status().message();
    const size_t per_token = s.n_heads * s.head_dim;
    for (size_t i = 0; i < per_token; ++i) {
        EXPECT_FALSE(std::isnan((*got)[i])) << "good token element " << i;
    }
    for (size_t i = per_token; i < got->size(); ++i) {
        EXPECT_EQ((*got)[i], 0.0F) << "bad token element " << i;
    }
}

// ---- int8 KV (ST2, #70) -------------------------------------------------------------------------

// The int8 write gives the CPU twin's bytes and scales exactly and touches no other slot.
TEST(GpuInt8Kv, WriteEqualsTheCpuTwinByteForByte) {
    ULIE_NEED_GPU(g);
    std::mt19937 rng(70);
    for (const Shape& s : kShapes) {
        const Pages p = make_pages(kLengths, s.block_size, rng);
        Layer L = fill_int8_layer(g, s, p, rng);
        std::vector<uint16_t> k(L.twin.k.size());
        ASSERT_TRUE(
            g.dev->copy_to_host(k.data(), L.k16_gpu, 0, k.size() * sizeof(uint16_t), nullptr).ok());
        EXPECT_EQ(k, L.twin.k) << name(s);
        std::vector<int8_t> v(L.twin.v.size());
        ASSERT_TRUE(g.dev->copy_to_host(v.data(), L.v8_gpu, 0, v.size(), nullptr).ok());
        EXPECT_EQ(v, L.twin.v) << name(s);
        auto scale = ulie_test::download_checked(*g.dev, L.v_scale_gpu);
        ASSERT_TRUE(scale.ok()) << name(s) << ": " << scale.status().message();
        for (size_t i = 0; i < scale->size(); ++i) {
            ASSERT_EQ(std::bit_cast<uint32_t>((*scale)[i]),
                      std::bit_cast<uint32_t>(L.twin.v_scale[i]))
                << name(s) << " scale " << i;
        }
    }
}

// Rows without a usable scale: zeros, the smallest denormals, an infinity and a NaN. As keys they
// cover FP16 overflow, underflow and subnormals.
TEST(GpuInt8Kv, OddRowsEqualTheCpuTwin) {
    ULIE_NEED_GPU(g);
    constexpr size_t kDim = 5;
    const float inf = std::numeric_limits<float>::infinity();
    const float tiny = std::numeric_limits<float>::denorm_min();
    const std::vector<float> rows{0,      0,      0,
                                  0,      0,  // zeros
                                  tiny,   -tiny,  0,
                                  tiny,   0,  // no scale
                                  1,      inf,    2,
                                  3,      4,  // infinite scale
                                  1,      2,      std::nanf(""),
                                  3,      4,  // as an infinity
                                  1e-42F, 2e-42F, -3e-42F,
                                  0,      4e-42F,  // a denormal scale
                                  70000,  -65519, 65504,
                                  6e-8F,  -3e-6F};  // the ends of the FP16 range
    const size_t n = rows.size() / kDim;
    std::vector<int8_t> want(rows.size());
    std::vector<float> want_scale(n);
    for (size_t t = 0; t < n; ++t) {
        want_scale[t] =
            ulie::cpu::quantize_kv_row(rows.data() + (t * kDim), kDim, want.data() + (t * kDim));
    }
    const PoisonedArray in = to_device(*g.dev, rows);
    const Buffer slots = raw_to_device(*g.dev, std::vector<int64_t>{0, 1, 2, 3, 4, 5});
    const Buffer k16 =
        raw_to_device(*g.dev, std::vector<uint16_t>(rows.size(), ulie_test::kUnwrittenF16));
    const Buffer v8 =
        raw_to_device(*g.dev, std::vector<int8_t>(rows.size(), ulie_test::kUnwrittenInt8));
    auto v_scale = ulie_test::alloc_poisoned(*g.dev, n);
    ASSERT_TRUE(v_scale.ok());
    const ulie::gpu::PagedKvView kv{.num_blocks = n,
                                    .block_size = 1,
                                    .kv_heads = 1,
                                    .head_dim = kDim,
                                    .k16 = static_cast<uint16_t*>(k16.data()),
                                    .v8 = static_cast<int8_t*>(v8.data()),
                                    .v_scale = v_scale->data()};
    ASSERT_TRUE(ulie::gpu::paged_kv_write(*g.dev, kv, static_cast<const int64_t*>(slots.data()), n,
                                          in.data(), in.data(), nullptr, *g.stream)
                    .ok());
    ASSERT_TRUE(g.stream->synchronize().ok());
    std::vector<uint16_t> keys(rows.size());
    ASSERT_TRUE(
        g.dev->copy_to_host(keys.data(), k16, 0, keys.size() * sizeof(uint16_t), nullptr).ok());
    for (size_t i = 0; i < rows.size(); ++i) {
        EXPECT_EQ(keys[i], ulie::f32_to_f16_bits(rows[i])) << "key " << i;
    }
    std::vector<int8_t> got(rows.size());
    ASSERT_TRUE(g.dev->copy_to_host(got.data(), v8, 0, got.size(), nullptr).ok());
    EXPECT_EQ(got, want);
    EXPECT_EQ(*ulie_test::download_checked(*g.dev, *v_scale), want_scale);
}

// Every shape through the decode, split-KV and prefill kernels against the oracle over the CPU
// twin's numbers.
TEST(GpuInt8Kv, AttentionMatchesOracleOverShuffledPages) {
    ULIE_NEED_GPU(g);
    std::mt19937 rng(7000);
    for (const Shape& s : kShapes) {
        SCOPED_TRACE(name(s));
        const Pages p = make_pages(kLengths, s.block_size, rng);
        Layer L = fill_int8_layer(g, s, p, rng);
        std::vector<int32_t> seq;
        std::vector<int32_t> pos;
        for (size_t i = 0; i < kLengths.size(); ++i) {
            seq.push_back(static_cast<int32_t>(i));
            pos.push_back(static_cast<int32_t>(kLengths[i] - 1));
        }
        check_attention(g, s, p, L, seq, pos, rng);
        const SplitCase split{.chunk = 32, .max_splits = 5};
        check_attention(g, s, p, L, seq, pos, rng, false, &split);
        check_attention(g, s, p, L, p.tok_seq, p.tok_pos, rng, true);
    }
}

// A view with only part of the int8 storage is refused.
TEST(GpuInt8Kv, RefusesIncompleteStorage) {
    ULIE_NEED_GPU(g);
    int8_t q = 0;
    float dummy = 0.0F;
    const int64_t slot = 0;
    const ulie::gpu::PagedKvView kv{.num_blocks = 1,
                                    .block_size = 1,
                                    .kv_heads = 1,
                                    .head_dim = 1,
                                    .v8 = &q,
                                    .v_scale = &dummy};
    EXPECT_EQ(
        ulie::gpu::paged_kv_write(*g.dev, kv, &slot, 1, &dummy, &dummy, nullptr, *g.stream).code(),
        ulie::ErrorCode::kInvalidArgument);
}

// ---- Split-KV (ST7, D48) ------------------------------------------------------------------------

TEST(GpuSplitKv, SplitCountFollowsChunkAndCap) {
    const ulie::gpu::SplitKvWork w{.max_splits = 8, .chunk = 256};
    EXPECT_EQ(ulie::gpu::split_kv_count(w, 1), 1U);
    EXPECT_EQ(ulie::gpu::split_kv_count(w, 256), 1U);
    EXPECT_EQ(ulie::gpu::split_kv_count(w, 257), 2U);
    EXPECT_EQ(ulie::gpu::split_kv_count(w, 3421), 8U);  // capped: ranges grow instead
    EXPECT_EQ(ulie::gpu::split_kv_count({.max_splits = 64, .chunk = 256}, 3421), 14U);
    EXPECT_EQ(ulie::gpu::split_kv_count({.max_splits = 1, .chunk = 256}, 9000), 1U);
    EXPECT_EQ(ulie::gpu::split_kv_count({.max_splits = 8, .chunk = 0}, 9000), 1U);
}

// Decode over long contexts with every split shape: exact chunk multiples, one key past a
// chunk, uneven last ranges, a capped split count (ranges longer than the chunk) and contexts
// shorter than one chunk next to long ones in the same step.
TEST(GpuSplitKv, DecodeMatchesOracleOverLongContexts) {
    ULIE_NEED_GPU(g);
    std::mt19937 rng(2307);
    const std::vector<Shape> shapes = {
        {.n_heads = 8, .kv_heads = 2, .head_dim = 128, .block_size = 16},  // GQA, the common size
        {.n_heads = 6, .kv_heads = 3, .head_dim = 40, .block_size = 3},    // odd dim and block
        {.n_heads = 4, .kv_heads = 1, .head_dim = 256, .block_size = 7},   // MQA, largest dim
    };
    const std::vector<size_t> lengths = {1, 255, 256, 257, 1000, 4096, 8191};
    const SplitCase cases[] = {{.chunk = 256, .max_splits = 64},
                               {.chunk = 100, .max_splits = 64},
                               {.chunk = 64, .max_splits = 5}};
    for (const Shape& s : shapes) {
        const Pages p = make_pages(lengths, s.block_size, rng);
        Layer L = fill_layer(g, s, p, rng);
        std::vector<int32_t> seq;
        std::vector<int32_t> pos;
        for (size_t i = 0; i < lengths.size(); ++i) {
            seq.push_back(static_cast<int32_t>(i));
            pos.push_back(static_cast<int32_t>(lengths[i] - 1));
        }
        for (const SplitCase& c : cases) {
            SCOPED_TRACE("chunk " + std::to_string(c.chunk) + " cap " +
                         std::to_string(c.max_splits));
            check_attention(g, s, p, L, seq, pos, rng, false, &c);
        }
    }
}

// Every position of every sequence, shuffled, through the split path: tokens whose context is
// shorter than its split range see only their own keys.
TEST(GpuSplitKv, MixedBatchMatchesOracle) {
    ULIE_NEED_GPU(g);
    std::mt19937 rng(2308);
    const Shape s{.n_heads = 8, .kv_heads = 2, .head_dim = 128, .block_size = 16};
    const Pages p = make_pages({5, 33, 70}, s.block_size, rng);
    Layer L = fill_layer(g, s, p, rng);
    std::vector<size_t> order(p.tok_seq.size());
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), rng);
    std::vector<int32_t> seq;
    std::vector<int32_t> pos;
    for (const size_t i : order) {
        seq.push_back(p.tok_seq[i]);
        pos.push_back(p.tok_pos[i]);
    }
    const SplitCase c{.chunk = 16, .max_splits = 64};
    check_attention(g, s, p, L, seq, pos, rng, false, &c);
}

// Bad tokens through the split path: zero output, counted once each; the good token is unharmed.
TEST(GpuSplitKv, BadTokensGiveZerosAndAreCountedOnce) {
    ULIE_NEED_GPU(g);
    std::mt19937 rng(2309);
    const Shape s{.n_heads = 4, .kv_heads = 2, .head_dim = 32, .block_size = 4};
    Pages p = make_pages({40, 40}, s.block_size, rng);
    Layer L = fill_layer(g, s, p, rng);
    p.indices[static_cast<size_t>(p.indptr[1])] = static_cast<int32_t>(p.num_blocks);
    const std::vector<int32_t> seq = {0, 2, 0, 1};
    const std::vector<int32_t> pos = {39, 0, 40, 3};  // good, bad row, past blocks, bad block
    const size_t q_floats = seq.size() * s.n_heads * s.head_dim;
    const PoisonedArray q_d = to_device(*g.dev, random_floats(q_floats, rng));
    auto out_d = ulie_test::alloc_poisoned(*g.dev, q_floats);
    ASSERT_TRUE(out_d.ok());
    const Buffer pos_d = raw_to_device(*g.dev, pos);
    const Buffer seq_d = raw_to_device(*g.dev, seq);
    const Buffer indptr_d = raw_to_device(*g.dev, p.indptr);
    const Buffer indices_d = raw_to_device(*g.dev, p.indices);
    const Buffer bad = raw_to_device(*g.dev, std::vector<unsigned>{0});
    const size_t cap = seq.size() * s.n_heads * 8 * (s.head_dim + 2);
    auto work = ulie_test::alloc_poisoned(*g.dev, cap);
    ASSERT_TRUE(work.ok());
    const ulie::gpu::SplitKvWork w{
        .partial = work->data(), .capacity = cap, .max_splits = 8, .chunk = 8};
    const ulie::gpu::PagedAttentionArgs ga{
        .n_tokens = seq.size(),
        .n_heads = s.n_heads,
        .n_kv_heads = s.kv_heads,
        .head_dim = s.head_dim,
        .scale = 0.5F,
        .q = q_d.data(),
        .out = out_d->data(),
        .positions = static_cast<const int32_t*>(pos_d.data()),
        .token_seq = static_cast<const int32_t*>(seq_d.data()),
        .n_seqs = 2,
        .indptr = static_cast<const int32_t*>(indptr_d.data()),
        .indices = static_cast<const int32_t*>(indices_d.data())};
    ASSERT_EQ(ulie::gpu::split_kv_count(w, 41), 6U);
    ASSERT_TRUE(ulie::gpu::paged_attention_split(*g.dev, ga, L.gpu, w, 41,
                                                 static_cast<unsigned*>(bad.data()), *g.stream)
                    .ok());
    ASSERT_TRUE(g.stream->synchronize().ok());
    EXPECT_EQ(read_counter(*g.dev, bad), 3U);
    auto got = ulie_test::download_checked(*g.dev, *out_d);
    ASSERT_TRUE(got.ok()) << got.status().message();
    const size_t per_token = s.n_heads * s.head_dim;
    for (size_t i = 0; i < per_token; ++i) {
        EXPECT_FALSE(std::isnan((*got)[i])) << "good token element " << i;
    }
    for (size_t i = per_token; i < got->size(); ++i) {
        EXPECT_EQ((*got)[i], 0.0F) << "bad token element " << i;
    }
}

TEST(GpuSplitKv, RefusesAMissingOrSmallWorkspace) {
    ULIE_NEED_GPU(g);
    float dummy = 0.0F;
    const int32_t zero = 0;
    const ulie::gpu::PagedKvView kv{
        .k = &dummy, .v = &dummy, .num_blocks = 1, .block_size = 1, .kv_heads = 1, .head_dim = 4};
    const ulie::gpu::PagedAttentionArgs a{.n_tokens = 1,
                                          .n_heads = 1,
                                          .n_kv_heads = 1,
                                          .head_dim = 4,
                                          .scale = 1.0F,
                                          .q = &dummy,
                                          .out = &dummy,
                                          .positions = &zero,
                                          .token_seq = &zero,
                                          .n_seqs = 1,
                                          .indptr = &zero,
                                          .indices = &zero};
    EXPECT_EQ(ulie::gpu::paged_attention_split(*g.dev, a, kv, {.max_splits = 4, .chunk = 2}, 8,
                                               nullptr, *g.stream)
                  .code(),
              ulie::ErrorCode::kInvalidArgument);  // no workspace
    EXPECT_EQ(ulie::gpu::paged_attention_split(
                  *g.dev, a, kv, {.partial = &dummy, .capacity = 5, .max_splits = 4, .chunk = 2}, 8,
                  nullptr, *g.stream)
                  .code(),
              ulie::ErrorCode::kInvalidArgument);  // 4 splits x (4 + 2) floats do not fit in 5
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

// Shapes the kernel cannot run are refused before launch.
TEST(GpuPagedAttention, RefusesBadShapes) {
    ULIE_NEED_GPU(g);
    float dummy = 0.0F;
    const int32_t idummy = 0;
    ulie::gpu::PagedKvView kv{
        .k = &dummy, .v = &dummy, .num_blocks = 1, .block_size = 1, .kv_heads = 1, .head_dim = 258};
    ulie::gpu::PagedAttentionArgs a{.n_tokens = 1,
                                    .n_heads = 1,
                                    .n_kv_heads = 1,
                                    .head_dim = 258,
                                    .scale = 1.0F,
                                    .q = &dummy,
                                    .out = &dummy,
                                    .positions = &idummy,
                                    .token_seq = &idummy,
                                    .n_seqs = 1,
                                    .indptr = &idummy,
                                    .indices = &idummy};
    EXPECT_EQ(ulie::gpu::paged_attention(*g.dev, a, kv, nullptr, *g.stream).code(),
              ulie::ErrorCode::kInvalidArgument);  // head_dim over the maximum
    a.head_dim = kv.head_dim = 64;
    a.n_heads = 3;
    a.n_kv_heads = kv.kv_heads = 2;
    EXPECT_EQ(ulie::gpu::paged_attention(*g.dev, a, kv, nullptr, *g.stream).code(),
              ulie::ErrorCode::kInvalidArgument);  // heads not a multiple of kv heads
    a.n_heads = 2;
    kv.head_dim = 32;
    EXPECT_EQ(ulie::gpu::paged_attention(*g.dev, a, kv, nullptr, *g.stream).code(),
              ulie::ErrorCode::kInvalidArgument);  // layer shape differs
}

// Prefill in its natural layout: every position of every sequence, sequence by sequence, so the
// tiles are full runs of kPrefillTile tokens sharing their key reads.
TEST(GpuPagedPrefill, PrefillMatchesOracleOverShuffledPages) {
    ULIE_NEED_GPU(g);
    std::mt19937 rng(2400);
    for (const Shape& s : kShapes) {
        const Pages p = make_pages({1, 9, 40, 129}, s.block_size, rng);
        Layer L = fill_layer(g, s, p, rng);
        check_attention(g, s, p, L, p.tok_seq, p.tok_pos, rng, /*prefill=*/true);
    }
}

// Chunked prefill and mixed batches: a shuffled batch gives short and single-token tiles, and the
// output still depends only on each token's own query and sequence.
TEST(GpuPagedPrefill, ShuffledBatchMatchesOracle) {
    ULIE_NEED_GPU(g);
    std::mt19937 rng(2401);
    for (const Shape& s : kShapes) {
        const Pages p = make_pages({5, 33, 70}, s.block_size, rng);
        Layer L = fill_layer(g, s, p, rng);
        std::vector<size_t> order(p.tok_seq.size());
        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin(), order.end(), rng);
        std::vector<int32_t> seq;
        std::vector<int32_t> pos;
        for (const size_t i : order) {
            seq.push_back(p.tok_seq[i]);
            pos.push_back(p.tok_pos[i]);
        }
        check_attention(g, s, p, L, seq, pos, rng, /*prefill=*/true);
    }
}

// A tile that runs into another sequence: the stray token gets zeros and is counted; a malformed
// tile (past the batch) writes nothing.
TEST(GpuPagedPrefill, StrayAndMalformedTiles) {
    ULIE_NEED_GPU(g);
    std::mt19937 rng(2402);
    const Shape s{.n_heads = 2, .kv_heads = 1, .head_dim = 32, .block_size = 4};
    const Pages p = make_pages({6, 6}, s.block_size, rng);
    Layer L = fill_layer(g, s, p, rng);
    const std::vector<int32_t> seq = {0, 0, 1, 1};
    const std::vector<int32_t> pos = {4, 5, 0, 1};
    const size_t per_token = s.n_heads * s.head_dim;
    const size_t q_floats = seq.size() * per_token;
    const PoisonedArray q_d = to_device(*g.dev, random_floats(q_floats, rng));
    auto out_d = ulie_test::alloc_poisoned(*g.dev, q_floats);
    ASSERT_TRUE(out_d.ok());
    const Buffer pos_d = raw_to_device(*g.dev, pos);
    const Buffer seq_d = raw_to_device(*g.dev, seq);
    const Buffer indptr_d = raw_to_device(*g.dev, p.indptr);
    const Buffer indices_d = raw_to_device(*g.dev, p.indices);
    const Buffer bad = raw_to_device(*g.dev, std::vector<unsigned>{0});
    // Tile 0 spans tokens 0-2 (token 2 is of sequence 1); tile 1 runs past the batch.
    const std::vector<ulie::gpu::PrefillTile> tiles = {{.first_token = 0, .n_tokens = 3},
                                                       {.first_token = 3, .n_tokens = 2}};
    const Buffer tiles_d = raw_to_device(*g.dev, tiles);
    const ulie::gpu::PagedAttentionArgs ga{
        .n_tokens = seq.size(),
        .n_heads = s.n_heads,
        .n_kv_heads = s.kv_heads,
        .head_dim = s.head_dim,
        .scale = 0.25F,
        .q = q_d.data(),
        .out = out_d->data(),
        .positions = static_cast<const int32_t*>(pos_d.data()),
        .token_seq = static_cast<const int32_t*>(seq_d.data()),
        .n_seqs = 2,
        .indptr = static_cast<const int32_t*>(indptr_d.data()),
        .indices = static_cast<const int32_t*>(indices_d.data())};
    ASSERT_TRUE(ulie::gpu::paged_prefill_attention(
                    *g.dev, ga, L.gpu, static_cast<const ulie::gpu::PrefillTile*>(tiles_d.data()),
                    tiles.size(), static_cast<unsigned*>(bad.data()), *g.stream)
                    .ok());
    ASSERT_TRUE(g.stream->synchronize().ok());
    EXPECT_EQ(read_counter(*g.dev, bad), 1U);
    auto got = ulie_test::download_checked(*g.dev, *out_d);
    ASSERT_TRUE(got.ok()) << got.status().message();
    for (size_t i = 0; i < 2 * per_token; ++i) {
        ASSERT_FALSE(std::isnan((*got)[i])) << "good token element " << i;
    }
    for (size_t i = 2 * per_token; i < 3 * per_token; ++i) {
        ASSERT_EQ((*got)[i], 0.0F) << "stray token element " << i;
    }
    for (size_t i = 3 * per_token; i < 4 * per_token; ++i) {
        ASSERT_TRUE(ulie_test::is_poison((*got)[i])) << "malformed tile element " << i;
    }
}

// ---- Sliding window (T38) -----------------------------------------------------------------------
// A query at position p sees keys max(0, p - window + 1) .. p, the CPU rule (T37). The three
// kernels run against the double oracle with the same window.

namespace {

// Every (sequence, position) of `p` in a shuffled order.
void shuffled_tokens(const Pages& p, std::mt19937& rng, std::vector<int32_t>& seq,
                     std::vector<int32_t>& pos) {
    std::vector<size_t> order(p.tok_seq.size());
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), rng);
    for (const size_t i : order) {
        seq.push_back(p.tok_seq[i]);
        pos.push_back(p.tok_pos[i]);
    }
}

// Block borders of 16, 3 and 7, a tile of 8, a key chunk of 16, and windows over some contexts.
constexpr size_t kWindows[] = {1, 2, 3, 8, 16, 17, 63, 100, 1000};

}  // namespace

TEST(GpuSlidingWindow, DecodeMatchesOracle) {
    ULIE_NEED_GPU(g);
    std::mt19937 rng(3800);
    for (const Shape& s : kShapes) {
        const Pages p = make_pages({5, 33, 70}, s.block_size, rng);
        Layer L = fill_layer(g, s, p, rng);
        std::vector<int32_t> seq;
        std::vector<int32_t> pos;
        shuffled_tokens(p, rng, seq, pos);
        for (const size_t window : kWindows) {
            SCOPED_TRACE("window " + std::to_string(window));
            check_attention(g, s, p, L, seq, pos, rng, false, nullptr, window);
        }
    }
}

TEST(GpuSlidingWindow, SplitKvMatchesOracle) {
    ULIE_NEED_GPU(g);
    std::mt19937 rng(3801);
    const std::vector<Shape> shapes = {
        {.n_heads = 8, .kv_heads = 2, .head_dim = 128, .block_size = 16},
        {.n_heads = 6, .kv_heads = 3, .head_dim = 40, .block_size = 3},
    };
    const std::vector<size_t> lengths = {1, 255, 256, 257, 1000, 4096, 8191};
    const SplitCase cases[] = {{.chunk = 256, .max_splits = 64}, {.chunk = 64, .max_splits = 5}};
    for (const Shape& s : shapes) {
        const Pages p = make_pages(lengths, s.block_size, rng);
        Layer L = fill_layer(g, s, p, rng);
        std::vector<int32_t> seq;
        std::vector<int32_t> pos;
        for (size_t i = 0; i < lengths.size(); ++i) {
            seq.push_back(static_cast<int32_t>(i));
            pos.push_back(static_cast<int32_t>(lengths[i] - 1));
        }
        for (const SplitCase& c : cases) {
            for (const size_t window :
                 {size_t{1}, size_t{256}, size_t{257}, size_t{1000}, size_t{4096}, size_t{10000}}) {
                SCOPED_TRACE("chunk " + std::to_string(c.chunk) + " window " +
                             std::to_string(window));
                check_attention(g, s, p, L, seq, pos, rng, false, &c, window);
            }
        }
    }
}

TEST(GpuSlidingWindow, PrefillMatchesOracle) {
    ULIE_NEED_GPU(g);
    std::mt19937 rng(3802);
    for (const Shape& s : kShapes) {
        const Pages p = make_pages({1, 9, 40, 129}, s.block_size, rng);
        Layer L = fill_layer(g, s, p, rng);
        std::vector<int32_t> seq;
        std::vector<int32_t> pos;
        shuffled_tokens(p, rng, seq, pos);
        for (const size_t window : kWindows) {
            SCOPED_TRACE("window " + std::to_string(window));
            check_attention(g, s, p, L, p.tok_seq, p.tok_pos, rng, /*prefill=*/true, nullptr,
                            window);
            check_attention(g, s, p, L, seq, pos, rng, /*prefill=*/true, nullptr, window);
        }
    }
}

// Blocks wholly before the first visible key may be freed (-1): the kernels neither check nor read
// them. The last ten tokens of each sequence run in one step, as a prefill chunk would.
TEST(GpuSlidingWindow, BlocksBeforeTheWindowAreNeverRead) {
    ULIE_NEED_GPU(g);
    std::mt19937 rng(3803);
    const SplitCase split{.chunk = 4, .max_splits = 64};
    constexpr size_t kWindow = 9;
    constexpr size_t kLast = 10;
    for (const Shape& s : kShapes) {
        const std::vector<size_t> lengths = {33, 70};
        Pages p = make_pages(lengths, s.block_size, rng);
        Layer L = fill_layer(g, s, p, rng);
        std::vector<int32_t> seq;
        std::vector<int32_t> pos;
        for (size_t i = 0; i < lengths.size(); ++i) {
            const size_t from = lengths[i] - kLast;
            const size_t keep = ulie::cpu::first_visible_key(from, kWindow) / s.block_size;
            for (size_t b = 0; b < keep; ++b) {
                p.indices[static_cast<size_t>(p.indptr[i]) + b] = -1;
            }
            for (size_t x = from; x < lengths[i]; ++x) {
                seq.push_back(static_cast<int32_t>(i));
                pos.push_back(static_cast<int32_t>(x));
            }
        }
        check_attention(g, s, p, L, seq, pos, rng, false, nullptr, kWindow);
        check_attention(g, s, p, L, seq, pos, rng, false, &split, kWindow);
        check_attention(g, s, p, L, seq, pos, rng, /*prefill=*/true, nullptr, kWindow);
    }
}

// A freed block inside the window is still a bad token on all three paths: zeros, counted once.
TEST(GpuSlidingWindow, AFreedBlockInsideTheWindowIsCounted) {
    ULIE_NEED_GPU(g);
    std::mt19937 rng(3804);
    const Shape s{.n_heads = 4, .kv_heads = 2, .head_dim = 32, .block_size = 4};
    Pages p = make_pages({40}, s.block_size, rng);
    Layer L = fill_layer(g, s, p, rng);
    p.indices[8] = -1;  // positions 32..35
    // Window 4: position 31 sees 28..31 (good), 39 sees 36..39 (good), 35 sees 32..35 (bad).
    const std::vector<int32_t> seq = {0, 0, 0};
    const std::vector<int32_t> pos = {31, 39, 35};
    const size_t per_token = s.n_heads * s.head_dim;
    const size_t q_floats = seq.size() * per_token;
    const PoisonedArray q_d = to_device(*g.dev, random_floats(q_floats, rng));
    const Buffer pos_d = raw_to_device(*g.dev, pos);
    const Buffer seq_d = raw_to_device(*g.dev, seq);
    const Buffer indptr_d = raw_to_device(*g.dev, p.indptr);
    const Buffer indices_d = raw_to_device(*g.dev, p.indices);
    const std::vector<ulie::gpu::PrefillTile> tiles = {{.first_token = 0, .n_tokens = 3}};
    const Buffer tiles_d = raw_to_device(*g.dev, tiles);
    const size_t cap = seq.size() * s.n_heads * 8 * (s.head_dim + 2);
    auto work = ulie_test::alloc_poisoned(*g.dev, cap);
    ASSERT_TRUE(work.ok());
    for (int path = 0; path < 3; ++path) {
        SCOPED_TRACE(path == 0 ? "decode" : path == 1 ? "split" : "prefill");
        auto out_d = ulie_test::alloc_poisoned(*g.dev, q_floats);
        ASSERT_TRUE(out_d.ok());
        const Buffer bad = raw_to_device(*g.dev, std::vector<unsigned>{0});
        auto* counter = static_cast<unsigned*>(bad.data());
        const ulie::gpu::PagedAttentionArgs ga{
            .n_tokens = seq.size(),
            .n_heads = s.n_heads,
            .n_kv_heads = s.kv_heads,
            .head_dim = s.head_dim,
            .scale = 0.5F,
            .q = q_d.data(),
            .out = out_d->data(),
            .positions = static_cast<const int32_t*>(pos_d.data()),
            .token_seq = static_cast<const int32_t*>(seq_d.data()),
            .n_seqs = 1,
            .indptr = static_cast<const int32_t*>(indptr_d.data()),
            .indices = static_cast<const int32_t*>(indices_d.data()),
            .window = 4};
        const ulie::Status run =
            path == 0 ? ulie::gpu::paged_attention(*g.dev, ga, L.gpu, counter, *g.stream)
            : path == 1
                ? ulie::gpu::paged_attention_split(
                      *g.dev, ga, L.gpu,
                      {.partial = work->data(), .capacity = cap, .max_splits = 8, .chunk = 2}, 4,
                      counter, *g.stream)
                : ulie::gpu::paged_prefill_attention(
                      *g.dev, ga, L.gpu, static_cast<const ulie::gpu::PrefillTile*>(tiles_d.data()),
                      tiles.size(), counter, *g.stream);
        ASSERT_TRUE(run.ok()) << run.to_string();
        ASSERT_TRUE(g.stream->synchronize().ok());
        EXPECT_EQ(read_counter(*g.dev, bad), 1U);
        auto got = ulie_test::download_checked(*g.dev, *out_d);
        ASSERT_TRUE(got.ok()) << got.status().message();
        for (size_t i = 0; i < 2 * per_token; ++i) {
            ASSERT_FALSE(std::isnan((*got)[i])) << "good token element " << i;
        }
        for (size_t i = 2 * per_token; i < q_floats; ++i) {
            ASSERT_EQ((*got)[i], 0.0F) << "bad token element " << i;
        }
    }
}
