// SPDX-License-Identifier: Apache-2.0
// paged_kv.cpp: the CPU paged KV storage, the paged KV write and paged attention (T14).

#include "backends/cpu/attention/paged_kv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <string>
#include <utility>
#include <vector>

#include "backends/cpu/attention/attention_row.h"
#include "backends/cpu/cpu_kernels.h"
#include "ulie/check.h"
#include "ulie/status.h"

namespace ulie::cpu {

namespace {

constexpr std::size_t kMaxFloats = std::numeric_limits<std::size_t>::max() / sizeof(float);

// Checks shapes, the page table and every token's position; fills rows_of_token with the
// sequence's block span. Shared by the kernel and the oracle so both refuse the same input.
Status check_paged_args(const PagedAttentionArgs& a, const PagedKvLayer& kv) {
    if (a.n_tokens == 0) {
        return {};
    }
    if (a.n_heads == 0 || a.n_kv_heads == 0 || a.head_dim == 0 || a.n_heads % a.n_kv_heads != 0) {
        return Status::invalid_argument(
            "paged attention: heads must be > 0 and a multiple of kv heads");
    }
    if (kv.kv_heads != a.n_kv_heads || kv.head_dim != a.head_dim || kv.block_size == 0) {
        return Status::invalid_argument("paged attention: KV layer shape does not match");
    }
    ULIE_CHECK(a.q != nullptr && a.out != nullptr && a.positions != nullptr &&
                   a.token_seq != nullptr && a.indptr != nullptr && a.indices != nullptr &&
                   kv.k != nullptr && kv.v != nullptr,
               "paged attention: null buffer");
    for (std::size_t t = 0; t < a.n_tokens; ++t) {
        const int32_t s = a.token_seq[t];
        if (s < 0 || std::cmp_greater_equal(s, a.n_seqs)) {
            return Status::out_of_range("paged attention: token " + std::to_string(t) +
                                        " names page-table row " + std::to_string(s));
        }
        const int32_t begin = a.indptr[s];
        const int32_t end = a.indptr[s + 1];
        if (begin < 0 || end < begin) {
            return Status::invalid_argument("paged attention: bad indptr");
        }
        if (a.positions[t] < 0) {
            return Status::out_of_range("paged attention: negative position");
        }
        const auto needed = (static_cast<std::size_t>(a.positions[t]) / kv.block_size) + 1;
        if (std::cmp_greater(needed, end - begin)) {
            return Status::out_of_range("paged attention: position " +
                                        std::to_string(a.positions[t]) +
                                        " is past the sequence's blocks");
        }
        const std::size_t first_block =
            first_visible_key(static_cast<std::size_t>(a.positions[t]), a.window) / kv.block_size;
        for (std::size_t i = first_block; i < needed; ++i) {
            const int32_t b = a.indices[static_cast<std::size_t>(begin) + i];
            if (b < 0 || std::cmp_greater_equal(b, kv.num_blocks)) {
                return Status::out_of_range("paged attention: block id " + std::to_string(b) +
                                            " outside the pool");
            }
        }
    }
    return {};
}

// Row offsets (in floats) of keys first .. visible - 1 of a sequence through its block list.
void key_rows(const int32_t* blocks, std::size_t first, std::size_t visible, const PagedKvLayer& kv,
              std::vector<std::size_t>& rows) {
    rows.resize(visible - first);
    const std::size_t row = kv.kv_heads * kv.head_dim;
    for (std::size_t j = first; j < visible; ++j) {
        const auto b = static_cast<std::size_t>(blocks[j / kv.block_size]);
        rows[j - first] = ((b * kv.block_size) + (j % kv.block_size)) * row;
    }
}

}  // namespace

CpuPagedKvCache::CpuPagedKvCache(const CpuKvLayout& layout) : layout_(layout) {
}

Result<CpuPagedKvCache> CpuPagedKvCache::create(const CpuKvLayout& layout) {
    if (layout.num_layers == 0 || layout.num_blocks == 0 || layout.block_size == 0 ||
        layout.kv_heads == 0 || layout.head_dim == 0) {
        return Status::invalid_argument("paged KV: every size must be > 0");
    }
    const std::size_t row = layout.row_floats();
    if (layout.head_dim > kMaxFloats / layout.kv_heads || layout.block_size > kMaxFloats / row ||
        layout.num_blocks > kMaxFloats / (row * layout.block_size)) {
        return Status::out_of_range("paged KV: size overflows");
    }
    CpuPagedKvCache cache(layout);
    const std::size_t floats = layout.num_blocks * layout.block_size * row;
    try {
        cache.keys_.assign(layout.num_layers, std::vector<float>(floats, 0.0F));
        cache.values_.assign(layout.num_layers, std::vector<float>(floats, 0.0F));
    } catch (const std::bad_alloc&) {
        return Status::resource_exhausted(
            "paged KV: out of memory for " +
            std::to_string(2 * layout.num_layers * floats * sizeof(float)) +
            " bytes; use fewer KV blocks");
    }
    return cache;
}

PagedKvLayer CpuPagedKvCache::layer(std::size_t layer) {
    ULIE_CHECK(layer < layout_.num_layers, "paged KV: layer out of range");
    return PagedKvLayer{.k = keys_[layer].data(),
                        .v = values_[layer].data(),
                        .num_blocks = layout_.num_blocks,
                        .block_size = layout_.block_size,
                        .kv_heads = layout_.kv_heads,
                        .head_dim = layout_.head_dim};
}

Status CpuPagedKvCache::copy_block(int32_t src, int32_t dst) {
    const auto n = static_cast<int64_t>(layout_.num_blocks);
    if (src < 0 || src >= n || dst < 0 || dst >= n) {
        return Status::out_of_range("paged KV: copy_block id outside the pool");
    }
    const std::size_t block = layout_.block_size * layout_.row_floats();
    for (std::size_t l = 0; l < layout_.num_layers; ++l) {
        for (auto* buf : {&keys_[l], &values_[l]}) {
            std::copy_n(buf->data() + (static_cast<std::size_t>(src) * block), block,
                        buf->data() + (static_cast<std::size_t>(dst) * block));
        }
    }
    return {};
}

Result<int64_t> paged_slot(const int32_t* blocks, std::size_t n_blocks, std::size_t num_blocks,
                           std::size_t block_size, int64_t pos) {
    if (pos < 0 || block_size == 0) {
        return Status::out_of_range("paged KV: negative position");
    }
    const auto upos = static_cast<std::size_t>(pos);
    const std::size_t index = upos / block_size;
    if (index >= n_blocks) {
        return Status::out_of_range("paged KV: position " + std::to_string(pos) +
                                    " is past the sequence's " + std::to_string(n_blocks) +
                                    " blocks");
    }
    const int32_t b = blocks[index];
    if (b < 0 || std::cmp_greater_equal(b, num_blocks)) {
        return Status::out_of_range("paged KV: block id " + std::to_string(b) +
                                    " outside the pool");
    }
    return static_cast<int64_t>((static_cast<std::size_t>(b) * block_size) + (upos % block_size));
}

Status paged_kv_write(const PagedKvLayer& layer, const int64_t* slots, std::size_t n,
                      const float* k, const float* v) {
    if (n == 0) {
        return {};
    }
    ULIE_CHECK(slots != nullptr && k != nullptr && v != nullptr && layer.k != nullptr &&
                   layer.v != nullptr,
               "paged KV write: null buffer");
    const std::size_t row = layer.kv_heads * layer.head_dim;
    const auto total = static_cast<int64_t>(layer.num_blocks * layer.block_size);
    for (std::size_t t = 0; t < n; ++t) {
        if (slots[t] < 0 || slots[t] >= total) {
            return Status::out_of_range("paged KV write: slot " + std::to_string(slots[t]) +
                                        " outside the layer");
        }
        const auto dst = static_cast<std::size_t>(slots[t]) * row;
        std::copy_n(k + (t * row), row, layer.k + dst);
        std::copy_n(v + (t * row), row, layer.v + dst);
    }
    return {};
}

Status paged_attention(const CpuKernels& kernels, const PagedAttentionArgs& a,
                       const PagedKvLayer& kv) {
    ULIE_RETURN_IF_ERROR(check_paged_args(a, kv));
    ULIE_CHECK(kernels.dot != nullptr && kernels.softmax != nullptr && kernels.axpy != nullptr,
               "paged attention: kernel table not filled");
    const std::size_t q_stride = a.n_heads * a.head_dim;
    std::vector<std::size_t> rows;
    std::vector<float> scores;
    for (std::size_t t = 0; t < a.n_tokens; ++t) {
        const auto visible = static_cast<std::size_t>(a.positions[t]) + 1;
        const std::size_t first = first_visible_key(visible - 1, a.window);
        key_rows(a.indices + a.indptr[a.token_seq[t]], first, visible, kv, rows);
        scores.resize(std::max(scores.size(), rows.size()));
        detail::attend_token(kernels, a.q + (t * q_stride), rows.size(), kv.k, kv.v, rows.data(),
                             a.n_heads, a.n_kv_heads, a.head_dim, a.scale, scores.data(),
                             a.out + (t * q_stride));
    }
    return {};
}

Status paged_attention_ref(const PagedAttentionArgs& a, const PagedKvLayer& kv) {
    ULIE_RETURN_IF_ERROR(check_paged_args(a, kv));
    const std::size_t group = a.n_heads / a.n_kv_heads;
    const std::size_t d = a.head_dim;
    const std::size_t row = a.n_kv_heads * d;
    std::vector<std::size_t> rows;
    for (std::size_t t = 0; t < a.n_tokens; ++t) {
        const auto pos = static_cast<std::size_t>(a.positions[t]);
        // Written out here rather than through key_rows, so the oracle checks the kernel's paging
        // and its window.
        const std::size_t first = a.window == 0 || pos < a.window ? 0 : pos - a.window + 1;
        const std::size_t visible = pos + 1 - first;
        const int32_t* blocks = a.indices + a.indptr[a.token_seq[t]];
        rows.assign(visible, 0);
        for (std::size_t j = 0; j < visible; ++j) {
            const std::size_t key = first + j;
            const auto block = static_cast<std::size_t>(blocks[key / kv.block_size]);
            rows[j] = (block * kv.block_size * row) + ((key % kv.block_size) * row);
        }
        for (std::size_t h = 0; h < a.n_heads; ++h) {
            const float* q = a.q + (((t * a.n_heads) + h) * d);
            const std::size_t kv_off = (h / group) * d;
            std::vector<double> w(visible);
            double max_score = -HUGE_VAL;
            for (std::size_t j = 0; j < visible; ++j) {
                double dot = 0.0;
                for (std::size_t i = 0; i < d; ++i) {
                    dot +=
                        static_cast<double>(q[i]) * static_cast<double>(kv.k[rows[j] + kv_off + i]);
                }
                w[j] = dot * static_cast<double>(a.scale);
                max_score = std::max(max_score, w[j]);
            }
            double sum = 0.0;
            for (double& x : w) {
                x = std::exp(x - max_score);
                sum += x;
            }
            float* out = a.out + (((t * a.n_heads) + h) * d);
            for (std::size_t i = 0; i < d; ++i) {
                double acc = 0.0;
                for (std::size_t j = 0; j < visible; ++j) {
                    acc += w[j] / sum * static_cast<double>(kv.v[rows[j] + kv_off + i]);
                }
                out[i] = static_cast<float>(acc);
            }
        }
    }
    return {};
}

}  // namespace ulie::cpu
