// SPDX-License-Identifier: Apache-2.0
// paged_attention_test.cpp: the CPU paged KV storage, paged KV write and paged attention (T14).
// - write / read round trip through shuffled block ids, copy_block, slot errors;
// - paged attention is BIT-IDENTICAL to the dense attention_causal for the same sequence (block
//   sizes 1, 4, 16; sequences crossing block boundaries; shuffled block order; prefill and decode
//   with a past; 4 query heads over 2 KV heads), at every SIMD level this CPU runs;
// - a token's output does not depend on the other tokens of the batch (bitwise);
// - the kernel is within rtol 1e-4 / atol 1e-5 of the double-precision oracle;
// - bad positions, block ids and page-table rows are refused.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "backends/cpu/attention/paged_kv.h"
#include "backends/cpu/cpu_kernels.h"
#include "kernel_test_util.h"
#include "ops/simd_level.h"
#include "ulie/status.h"

namespace {

using ulie::cpu::AttentionShape;
using ulie::cpu::CpuKvLayout;
using ulie::cpu::CpuPagedKvCache;
using ulie::cpu::PagedAttentionArgs;
using ulie::cpu::PagedKvLayer;
using ulie::ops::SimdLevel;

constexpr std::size_t kHeads = 4;
constexpr std::size_t kKvHeads = 2;
constexpr std::size_t kHeadDim = 24;  // not a multiple of 16: SIMD tails run
constexpr float kScale = 0.2041241F;
constexpr std::size_t kRow = kKvHeads * kHeadDim;

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// A shuffled list of `n` distinct block ids out of a pool of `pool` blocks.
std::vector<int32_t> shuffled_blocks(std::size_t n, std::size_t pool, uint32_t seed) {
    std::vector<int32_t> ids(pool);
    std::iota(ids.begin(), ids.end(), 0);
    std::mt19937 gen(seed);
    std::ranges::shuffle(ids, gen);
    ids.resize(n);
    return ids;
}

// One sequence's keys and values, contiguous ([len, kv_heads, head_dim]), and the same rows
// written into a paged cache through a shuffled block list.
struct PagedSequence {
    std::vector<float> k;
    std::vector<float> v;
    std::vector<int32_t> blocks;
};

PagedSequence write_sequence(CpuPagedKvCache& cache, std::size_t len, uint32_t seed) {
    PagedSequence s;
    s.k = ulie_test::random_vector(len * kRow, seed);
    s.v = ulie_test::random_vector(len * kRow, seed + 1000);
    const std::size_t bs = cache.layout().block_size;
    s.blocks = shuffled_blocks((len + bs - 1) / bs, cache.layout().num_blocks, seed);
    std::vector<int64_t> slots(len);
    for (std::size_t p = 0; p < len; ++p) {
        auto slot = ulie::cpu::paged_slot(s.blocks.data(), s.blocks.size(),
                                          cache.layout().num_blocks, bs, static_cast<int64_t>(p));
        EXPECT_TRUE(slot.ok()) << slot.status().to_string();
        slots[p] = *slot;
    }
    EXPECT_TRUE(
        ulie::cpu::paged_kv_write(cache.layer(0), slots.data(), len, s.k.data(), s.v.data()).ok());
    return s;
}

CpuPagedKvCache make_cache(std::size_t num_blocks, std::size_t block_size, std::size_t layers = 1) {
    auto cache = CpuPagedKvCache::create(CpuKvLayout{.num_layers = layers,
                                                     .num_blocks = num_blocks,
                                                     .block_size = block_size,
                                                     .kv_heads = kKvHeads,
                                                     .head_dim = kHeadDim});
    EXPECT_TRUE(cache.ok()) << cache.status().to_string();
    return std::move(cache).value();
}

TEST(PagedKv, LayoutSizes) {
    const CpuKvLayout l{
        .num_layers = 3, .num_blocks = 5, .block_size = 16, .kv_heads = 2, .head_dim = 8};
    EXPECT_EQ(l.row_floats(), 16U);
    EXPECT_EQ(l.bytes_per_block(), 3U * 2U * 16U * 16U * sizeof(float));
}

TEST(PagedKv, CreateRefusesZeroAndOverflow) {
    EXPECT_FALSE(
        CpuPagedKvCache::create(
            {.num_layers = 1, .num_blocks = 0, .block_size = 4, .kv_heads = 1, .head_dim = 8})
            .ok());
    EXPECT_FALSE(CpuPagedKvCache::create({.num_layers = 1,
                                          .num_blocks = SIZE_MAX / 4,
                                          .block_size = 1024,
                                          .kv_heads = 8,
                                          .head_dim = 128})
                     .ok());
}

TEST(PagedKv, WriteThenReadThroughShuffledBlocks) {
    for (const std::size_t bs : {1U, 4U, 16U}) {
        SCOPED_TRACE("block size " + std::to_string(bs));
        CpuPagedKvCache cache = make_cache(40, bs);
        const std::size_t len = 37;
        const PagedSequence s = write_sequence(cache, len, 7);
        const PagedKvLayer layer = cache.layer(0);
        for (std::size_t p = 0; p < len; ++p) {
            const auto b = static_cast<std::size_t>(s.blocks[p / bs]);
            const std::size_t row = (b * bs) + (p % bs);
            EXPECT_EQ(
                std::memcmp(layer.k + (row * kRow), s.k.data() + (p * kRow), kRow * sizeof(float)),
                0)
                << "key row " << p;
            EXPECT_EQ(
                std::memcmp(layer.v + (row * kRow), s.v.data() + (p * kRow), kRow * sizeof(float)),
                0)
                << "value row " << p;
        }
    }
}

TEST(PagedKv, SlotAndWriteErrors) {
    const std::vector<int32_t> blocks = {3, 1};
    EXPECT_EQ(*ulie::cpu::paged_slot(blocks.data(), 2, 4, 4, 5), 5);   // block 1, offset 1
    EXPECT_EQ(*ulie::cpu::paged_slot(blocks.data(), 2, 4, 4, 2), 14);  // block 3, offset 2
    EXPECT_EQ(ulie::cpu::paged_slot(blocks.data(), 2, 4, 4, 8).status().code(),
              ulie::ErrorCode::kOutOfRange);  // past the two blocks
    EXPECT_EQ(ulie::cpu::paged_slot(blocks.data(), 2, 4, 4, -1).status().code(),
              ulie::ErrorCode::kOutOfRange);
    EXPECT_EQ(ulie::cpu::paged_slot(blocks.data(), 2, 2, 4, 0).status().code(),
              ulie::ErrorCode::kOutOfRange);  // block 3 outside a 2-block pool

    CpuPagedKvCache cache = make_cache(2, 4);
    const std::vector<float> row(kRow, 1.0F);
    const std::vector<int64_t> bad = {8};
    EXPECT_EQ(
        ulie::cpu::paged_kv_write(cache.layer(0), bad.data(), 1, row.data(), row.data()).code(),
        ulie::ErrorCode::kOutOfRange);
}

TEST(PagedKv, CopyBlockCopiesEveryLayer) {
    CpuPagedKvCache cache = make_cache(3, 4, 2);
    const std::vector<float> rows = ulie_test::random_vector(4 * kRow, 3);
    const std::vector<int64_t> slots = {4, 5, 6, 7};  // block 1
    for (std::size_t l = 0; l < 2; ++l) {
        ASSERT_TRUE(
            ulie::cpu::paged_kv_write(cache.layer(l), slots.data(), 4, rows.data(), rows.data())
                .ok());
    }
    ASSERT_TRUE(cache.copy_block(1, 2).ok());
    for (std::size_t l = 0; l < 2; ++l) {
        const PagedKvLayer layer = cache.layer(l);
        EXPECT_EQ(std::memcmp(layer.k + (8 * kRow), rows.data(), 4 * kRow * sizeof(float)), 0);
        EXPECT_EQ(std::memcmp(layer.v + (8 * kRow), rows.data(), 4 * kRow * sizeof(float)), 0);
    }
    EXPECT_EQ(cache.copy_block(0, 3).code(), ulie::ErrorCode::kOutOfRange);
}

class PagedAttention : public ::testing::TestWithParam<SimdLevel> {
protected:
    void SetUp() override {
        std::string why;
        if (!ulie_test::level_runs_here(GetParam(), &why)) {
            GTEST_SKIP() << why;
        }
        kernels_ = ulie_test::table_for(GetParam());
    }

    // Paged attention of positions [past, len) of one sequence.
    // window: sliding window (0: full causal). blocks: the page table, default s.blocks.
    std::vector<float> run_paged(CpuPagedKvCache& cache, const PagedSequence& s, std::size_t past,
                                 std::size_t len, const std::vector<float>& q, bool oracle,
                                 std::size_t window = 0,
                                 const std::vector<int32_t>* blocks = nullptr) {
        const std::vector<int32_t>& table = blocks != nullptr ? *blocks : s.blocks;
        const std::size_t n = len - past;
        std::vector<int32_t> positions(n);
        std::iota(positions.begin(), positions.end(), static_cast<int32_t>(past));
        const std::vector<int32_t> token_seq(n, 0);
        const std::vector<int32_t> indptr = {0, static_cast<int32_t>(table.size())};
        std::vector<float> out(n * kHeads * kHeadDim, -7.0F);
        const PagedAttentionArgs args{.n_tokens = n,
                                      .n_heads = kHeads,
                                      .n_kv_heads = kKvHeads,
                                      .head_dim = kHeadDim,
                                      .scale = kScale,
                                      .q = q.data(),
                                      .out = out.data(),
                                      .positions = positions.data(),
                                      .token_seq = token_seq.data(),
                                      .n_seqs = 1,
                                      .indptr = indptr.data(),
                                      .indices = table.data(),
                                      .window = window};
        const ulie::Status st = oracle ? ulie::cpu::paged_attention_ref(args, cache.layer(0))
                                       : ulie::cpu::paged_attention(kernels_, args, cache.layer(0));
        EXPECT_TRUE(st.ok()) << st.to_string();
        return out;
    }

    ulie::cpu::CpuKernels kernels_;
};

TEST_P(PagedAttention, BitIdenticalToDenseAttention) {
    for (const std::size_t bs : {1U, 4U, 16U}) {
        for (const std::size_t len : {1U, 3U, 4U, 5U, 16U, 17U, 33U}) {
            for (const std::size_t past : {std::size_t{0}, len / 2, len - 1}) {
                SCOPED_TRACE("block " + std::to_string(bs) + " len " + std::to_string(len) +
                             " past " + std::to_string(past));
                CpuPagedKvCache cache = make_cache(64, bs);
                const PagedSequence s = write_sequence(cache, len, static_cast<uint32_t>(len + bs));
                const std::size_t n = len - past;
                const std::vector<float> q =
                    ulie_test::random_vector(n * kHeads * kHeadDim, static_cast<uint32_t>(len));
                std::vector<float> dense(n * kHeads * kHeadDim);
                const AttentionShape shape{.n_q = n,
                                           .n_kv = len,
                                           .n_heads = kHeads,
                                           .n_kv_heads = kKvHeads,
                                           .head_dim = kHeadDim,
                                           .scale = kScale};
                ASSERT_TRUE(ulie::cpu::attention_causal(kernels_, shape, q.data(), s.k.data(),
                                                        s.v.data(), dense.data())
                                .ok());
                EXPECT_TRUE(same_bits(run_paged(cache, s, past, len, q, false), dense));
            }
        }
    }
}

TEST_P(PagedAttention, MatchesDoubleOracle) {
    for (const std::size_t bs : {1U, 4U, 16U}) {
        CpuPagedKvCache cache = make_cache(64, bs);
        const std::size_t len = 41;
        const PagedSequence s = write_sequence(cache, len, 11);
        const std::vector<float> q = ulie_test::random_vector(len * kHeads * kHeadDim, 12);
        EXPECT_TRUE(ulie_test::all_near(run_paged(cache, s, 0, len, q, false),
                                        run_paged(cache, s, 0, len, q, true), 1e-4, 1e-5))
            << "block size " << bs;
    }
}

// Sliding window (T37): token at position p sees keys p - window + 1 .. p. The paged kernel is
// bit-identical to the dense one with the same window and near the double oracle.
TEST_P(PagedAttention, SlidingWindowEqualsDenseAndOracle) {
    for (const std::size_t bs : {1U, 4U, 16U}) {
        for (const std::size_t len : {1U, 5U, 17U, 33U}) {
            for (const std::size_t window : {1U, 3U, 4U, 16U, 64U}) {
                for (const std::size_t past : {std::size_t{0}, len / 2}) {
                    SCOPED_TRACE("block " + std::to_string(bs) + " len " + std::to_string(len) +
                                 " window " + std::to_string(window) + " past " +
                                 std::to_string(past));
                    CpuPagedKvCache cache = make_cache(64, bs);
                    const PagedSequence s =
                        write_sequence(cache, len, static_cast<uint32_t>(len + bs + window));
                    const std::size_t n = len - past;
                    const std::vector<float> q = ulie_test::random_vector(
                        n * kHeads * kHeadDim, static_cast<uint32_t>(len + window));
                    std::vector<float> dense(n * kHeads * kHeadDim);
                    const AttentionShape shape{.n_q = n,
                                               .n_kv = len,
                                               .n_heads = kHeads,
                                               .n_kv_heads = kKvHeads,
                                               .head_dim = kHeadDim,
                                               .scale = kScale,
                                               .window = window};
                    ASSERT_TRUE(ulie::cpu::attention_causal(kernels_, shape, q.data(), s.k.data(),
                                                            s.v.data(), dense.data())
                                    .ok());
                    const std::vector<float> paged =
                        run_paged(cache, s, past, len, q, false, window);
                    EXPECT_TRUE(same_bits(paged, dense));
                    EXPECT_TRUE(ulie_test::all_near(
                        paged, run_paged(cache, s, past, len, q, true, window), 1e-4, 1e-5));
                }
            }
        }
    }
}

// A window that covers the whole context is full attention, bit for bit.
TEST_P(PagedAttention, WindowCoveringTheContextEqualsFullAttention) {
    CpuPagedKvCache cache = make_cache(64, 4);
    const std::size_t len = 29;
    const PagedSequence s = write_sequence(cache, len, 5);
    const std::vector<float> q = ulie_test::random_vector(len * kHeads * kHeadDim, 6);
    const std::vector<float> full = run_paged(cache, s, 0, len, q, false);
    for (const std::size_t window : {len, len + 1, std::size_t{1} << 20}) {
        EXPECT_TRUE(same_bits(run_paged(cache, s, 0, len, q, false, window), full)) << window;
    }
}

// Blocks wholly before the window are never read, so the engine may free them: replacing them
// with the null id (-1) gives the same output.
TEST_P(PagedAttention, BlocksBeforeTheWindowAreNeverRead) {
    const std::size_t bs = 4;
    const std::size_t window = 6;
    const std::size_t len = 30;
    const std::size_t past = 20;  // first query at 20 sees keys 15..; blocks 0-2 (keys 0-11) unused
    CpuPagedKvCache cache = make_cache(64, bs);
    const PagedSequence s = write_sequence(cache, len, 9);
    const std::vector<float> q = ulie_test::random_vector((len - past) * kHeads * kHeadDim, 10);
    std::vector<int32_t> freed = s.blocks;
    for (std::size_t i = 0; (i + 1) * bs <= past + 1 - window; ++i) {
        freed[i] = -1;
    }
    ASSERT_EQ(freed[2], -1);
    ASSERT_NE(freed[3], -1);
    EXPECT_TRUE(same_bits(run_paged(cache, s, past, len, q, false, window, &freed),
                          run_paged(cache, s, past, len, q, false, window)));
    EXPECT_TRUE(same_bits(run_paged(cache, s, past, len, q, true, window, &freed),
                          run_paged(cache, s, past, len, q, true, window)));
}

// With a window of 1 a token sees only itself: softmax of one score is 1, so out is its value.
TEST_P(PagedAttention, WindowOfOneReturnsTheTokensOwnValue) {
    CpuPagedKvCache cache = make_cache(16, 4);
    const std::size_t len = 9;
    const PagedSequence s = write_sequence(cache, len, 3);
    const std::vector<float> q = ulie_test::random_vector(len * kHeads * kHeadDim, 4);
    const std::vector<float> out = run_paged(cache, s, 0, len, q, false, 1);
    for (std::size_t t = 0; t < len; ++t) {
        for (std::size_t h = 0; h < kHeads; ++h) {
            const float* want = s.v.data() + (t * kRow) + ((h / (kHeads / kKvHeads)) * kHeadDim);
            const float* got = out.data() + (((t * kHeads) + h) * kHeadDim);
            EXPECT_EQ(std::memcmp(got, want, kHeadDim * sizeof(float)), 0) << t << " " << h;
        }
    }
}

// Three sequences of different lengths share one pool; a batch mixes a prefill chunk of one, a
// decode token of another and a chunk of the third in a scrambled token order. Every token's
// output must equal running its sequence alone, bit for bit.
TEST_P(PagedAttention, TokenOutputDoesNotDependOnTheBatch) {
    const std::size_t bs = 4;
    CpuPagedKvCache cache = make_cache(64, bs);
    // Disjoint block lists: write each sequence through its own share of one shuffled id list.
    const std::vector<std::size_t> lens = {9, 14, 5};
    std::vector<int32_t> all = shuffled_blocks(64, 64, 99);
    std::vector<PagedSequence> seqs;
    std::vector<int32_t> indptr = {0};
    std::vector<int32_t> indices;
    for (std::size_t i = 0; i < lens.size(); ++i) {
        PagedSequence s;
        s.k = ulie_test::random_vector(lens[i] * kRow, static_cast<uint32_t>(50 + i));
        s.v = ulie_test::random_vector(lens[i] * kRow, static_cast<uint32_t>(60 + i));
        const std::size_t nb = (lens[i] + bs - 1) / bs;
        s.blocks.assign(all.begin() + static_cast<std::ptrdiff_t>(indices.size()),
                        all.begin() + static_cast<std::ptrdiff_t>(indices.size() + nb));
        indices.insert(indices.end(), s.blocks.begin(), s.blocks.end());
        indptr.push_back(static_cast<int32_t>(indices.size()));
        std::vector<int64_t> slots(lens[i]);
        for (std::size_t p = 0; p < lens[i]; ++p) {
            slots[p] = *ulie::cpu::paged_slot(s.blocks.data(), nb, 64, bs, static_cast<int64_t>(p));
        }
        ASSERT_TRUE(
            ulie::cpu::paged_kv_write(cache.layer(0), slots.data(), lens[i], s.k.data(), s.v.data())
                .ok());
        seqs.push_back(std::move(s));
    }
    // Tokens: (sequence, position), deliberately out of order.
    const std::vector<std::pair<int32_t, int32_t>> tokens = {{1, 13}, {0, 3}, {2, 4}, {0, 4},
                                                             {1, 12}, {0, 8}, {2, 0}};
    const std::size_t qrow = kHeads * kHeadDim;
    const std::vector<float> q = ulie_test::random_vector(tokens.size() * qrow, 5);
    std::vector<int32_t> positions;
    std::vector<int32_t> token_seq;
    for (const auto& [s, p] : tokens) {
        token_seq.push_back(s);
        positions.push_back(p);
    }
    std::vector<float> out(tokens.size() * qrow);
    const PagedAttentionArgs args{.n_tokens = tokens.size(),
                                  .n_heads = kHeads,
                                  .n_kv_heads = kKvHeads,
                                  .head_dim = kHeadDim,
                                  .scale = kScale,
                                  .q = q.data(),
                                  .out = out.data(),
                                  .positions = positions.data(),
                                  .token_seq = token_seq.data(),
                                  .n_seqs = 3,
                                  .indptr = indptr.data(),
                                  .indices = indices.data()};
    ASSERT_TRUE(ulie::cpu::paged_attention(kernels_, args, cache.layer(0)).ok());
    for (std::size_t t = 0; t < tokens.size(); ++t) {
        const auto [s, p] = tokens[t];
        const PagedSequence& seq = seqs[static_cast<std::size_t>(s)];
        // Alone: the dense attention of this one query at position p.
        std::vector<float> alone(qrow);
        const AttentionShape shape{.n_q = 1,
                                   .n_kv = static_cast<std::size_t>(p) + 1,
                                   .n_heads = kHeads,
                                   .n_kv_heads = kKvHeads,
                                   .head_dim = kHeadDim,
                                   .scale = kScale};
        ASSERT_TRUE(ulie::cpu::attention_causal(kernels_, shape, q.data() + (t * qrow),
                                                seq.k.data(), seq.v.data(), alone.data())
                        .ok());
        const std::vector<float> got(out.begin() + static_cast<std::ptrdiff_t>(t * qrow),
                                     out.begin() + static_cast<std::ptrdiff_t>((t + 1) * qrow));
        EXPECT_TRUE(same_bits(got, alone)) << "token " << t;
    }
}

TEST_P(PagedAttention, RefusesBadPositionsBlocksAndRows) {
    CpuPagedKvCache cache = make_cache(4, 4);
    const std::vector<int32_t> indices = {2, 3};
    const std::vector<int32_t> indptr = {0, 2};
    const std::vector<float> q(kHeads * kHeadDim, 0.5F);
    std::vector<float> out(kHeads * kHeadDim);
    std::vector<int32_t> position = {8};  // needs a third block
    std::vector<int32_t> seq = {0};
    PagedAttentionArgs args{.n_tokens = 1,
                            .n_heads = kHeads,
                            .n_kv_heads = kKvHeads,
                            .head_dim = kHeadDim,
                            .scale = kScale,
                            .q = q.data(),
                            .out = out.data(),
                            .positions = position.data(),
                            .token_seq = seq.data(),
                            .n_seqs = 1,
                            .indptr = indptr.data(),
                            .indices = indices.data()};
    EXPECT_EQ(ulie::cpu::paged_attention(kernels_, args, cache.layer(0)).code(),
              ulie::ErrorCode::kOutOfRange);
    position[0] = 7;
    EXPECT_TRUE(ulie::cpu::paged_attention(kernels_, args, cache.layer(0)).ok());
    seq[0] = 1;  // only one page-table row
    EXPECT_EQ(ulie::cpu::paged_attention(kernels_, args, cache.layer(0)).code(),
              ulie::ErrorCode::kOutOfRange);
    seq[0] = 0;
    const std::vector<int32_t> bad_ids = {2, 9};  // 9 is outside the 4-block pool
    args.indices = bad_ids.data();
    EXPECT_EQ(ulie::cpu::paged_attention(kernels_, args, cache.layer(0)).code(),
              ulie::ErrorCode::kOutOfRange);
    EXPECT_EQ(ulie::cpu::paged_attention_ref(args, cache.layer(0)).code(),
              ulie::ErrorCode::kOutOfRange);
    args.indices = indices.data();
    args.n_heads = 3;  // not a multiple of 2 KV heads
    EXPECT_EQ(ulie::cpu::paged_attention(kernels_, args, cache.layer(0)).code(),
              ulie::ErrorCode::kInvalidArgument);
}

INSTANTIATE_TEST_SUITE_P(Levels, PagedAttention, ::testing::ValuesIn(ulie_test::kAllLevels),
                         ulie_test::level_param_name);

}  // namespace
