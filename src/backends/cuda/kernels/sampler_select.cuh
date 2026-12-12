// SPDX-License-Identifier: Apache-2.0
// sampler_select.cuh: the device-side steps of the GPU sampler (T24), shared by sampler.cu: the
// block scratch, the order-preserving float keys, the ordered chunk scan, and arg-max, top-k,
// top-p and the inverse-CDF draw. Each step works on one row of logits in `w`, where -inf marks a
// removed id, with every thread of a 1-D block taking part (they hold __syncthreads()). Ties and
// cuts follow the CPU sampler (sampler/logit_filters.h): rank order is higher logit, then lower
// id, and "first ids" means ascending id order. Include it only from sampler.cu.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "gpu_compat.h"
#include "vendor.h"

namespace ulie::gpu::sampler_detail {

constexpr int kBlock = 512;                 // a multiple of every warp size (32, 64)
constexpr int kBins = 256;                  // one radix digit (8 bits) per pass
constexpr uint32_t kKeyMax = ~uint32_t{0};  // the largest order key
constexpr int kNone = 0x7FFFFFFF;           // no id picked yet (atomicMin keeps the lowest id)

// Order-preserving map of a finite float to an unsigned key: a larger float, a larger key.
__device__ inline uint32_t order_key(float x) {
    const uint32_t u = __float_as_uint(x);
    return (u & 0x80000000U) != 0U ? ~u : (u | 0x80000000U);
}

// The per-block scratch every phase shares.
struct Shared {
    unsigned count[kBins];
    unsigned t_count[kBlock];
    double t_mass[kBlock];
    float t_best[kBlock];
    int t_best_id[kBlock];
    uint32_t prefix;
    uint32_t mask;
    unsigned need;
    double above;
    double total;
    float top;
    int n_alive;
    int result;
};

// This thread's contiguous chunk of ids: [lo, hi). Chunks in thread order cover [0, vocab) in
// ascending id order, which is what makes the "first ids" choices match the CPU.
__device__ inline void chunk(size_t vocab, size_t& lo, size_t& hi) {
    const size_t per = (vocab + blockDim.x - 1) / blockDim.x;
    lo = per * threadIdx.x;
    hi = lo + per < vocab ? lo + per : vocab;
    if (lo > vocab) {
        lo = vocab;
    }
}

// Exclusive prefix over threads of t_count and t_mass, in thread order (thread 0 walks them).
__device__ inline void exclusive_scan(Shared& s) {
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned c = 0;
        double m = 0.0;
        for (unsigned t = 0; t < blockDim.x; ++t) {
            const unsigned tc = s.t_count[t];
            const double tm = s.t_mass[t];
            s.t_count[t] = c;
            s.t_mass[t] = m;
            c += tc;
            m += tm;
        }
        s.total = m;
    }
    __syncthreads();
}

// The largest alive logit (alive = not -inf), and the number alive. Every thread gets them.
__device__ inline void max_alive(Shared& s, const float* w, size_t vocab) {
    float best = -INFINITY;
    unsigned n = 0;
    for (size_t i = threadIdx.x; i < vocab; i += blockDim.x) {
        if (w[i] != -INFINITY) {
            best = fmaxf(best, w[i]);
            ++n;
        }
    }
    s.t_best[threadIdx.x] = best;
    s.t_count[threadIdx.x] = n;
    __syncthreads();
    if (threadIdx.x == 0) {
        float b = -INFINITY;
        unsigned c = 0;
        for (unsigned t = 0; t < blockDim.x; ++t) {
            b = fmaxf(b, s.t_best[t]);
            c += s.t_count[t];
        }
        s.top = b;
        s.n_alive = static_cast<int>(c);
    }
    __syncthreads();
}

// Greedy: the alive id with the largest logit, the lowest id on ties.
__device__ inline int arg_max(Shared& s, const float* w, size_t vocab) {
    float best = -INFINITY;
    int best_id = -1;
    for (size_t i = threadIdx.x; i < vocab; i += blockDim.x) {
        const float x = w[i];
        if (x != -INFINITY && (best_id < 0 || x > best)) {
            best = x;
            best_id = static_cast<int>(i);  // ids rise within a thread, so ties keep the first
        }
    }
    s.t_best[threadIdx.x] = best;
    s.t_best_id[threadIdx.x] = best_id;
    __syncthreads();
    if (threadIdx.x == 0) {
        float b = -INFINITY;
        int id = -1;
        for (unsigned t = 0; t < blockDim.x; ++t) {
            const int tid = s.t_best_id[t];
            if (tid >= 0 && (id < 0 || s.t_best[t] > b || (s.t_best[t] == b && tid < id))) {
                b = s.t_best[t];
                id = tid;
            }
        }
        s.result = id;
    }
    __syncthreads();
    return s.result;
}

// Keeps the k best alive ids by rank order (higher logit, then lower id): a radix select finds
// the k-th key, then the ties at that key are kept from the lowest id up.
__device__ inline void top_k(Shared& s, float* w, size_t vocab, int k) {
    if (k <= 0 || k >= s.n_alive) {
        return;
    }
    if (threadIdx.x == 0) {
        s.prefix = 0;
        s.mask = 0;
        s.need = static_cast<unsigned>(k);
    }
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int b = static_cast<int>(threadIdx.x); b < kBins; b += static_cast<int>(blockDim.x)) {
            s.count[b] = 0;
        }
        __syncthreads();
        for (size_t i = threadIdx.x; i < vocab; i += blockDim.x) {
            if (w[i] != -INFINITY) {
                const uint32_t key = order_key(w[i]);
                if ((key & s.mask) == s.prefix) {
                    atomicAdd(&s.count[(key >> shift) & 0xFFU], 1U);
                }
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            unsigned before = 0;
            for (int b = kBins - 1; b >= 0; --b) {
                if (before + s.count[b] >= s.need) {
                    s.need -= before;
                    s.prefix |= static_cast<uint32_t>(b) << shift;
                    s.mask |= 0xFFU << shift;
                    break;
                }
                before += s.count[b];
            }
        }
        __syncthreads();
    }
    // Now prefix is the k-th key and need the number of its ties to keep (the lowest ids).
    size_t lo = 0;
    size_t hi = 0;
    chunk(vocab, lo, hi);
    unsigned ties = 0;
    for (size_t i = lo; i < hi; ++i) {
        ties += (w[i] != -INFINITY && order_key(w[i]) == s.prefix) ? 1U : 0U;
    }
    s.t_count[threadIdx.x] = ties;
    s.t_mass[threadIdx.x] = 0.0;
    exclusive_scan(s);
    unsigned seen = s.t_count[threadIdx.x];
    for (size_t i = lo; i < hi; ++i) {
        if (w[i] == -INFINITY) {
            continue;
        }
        const uint32_t key = order_key(w[i]);
        if (key < s.prefix || (key == s.prefix && seen++ >= s.need)) {
            w[i] = -INFINITY;
        }
    }
    __syncthreads();
}

// Mass (sum of exp(w - top), double) of the alive ids whose key is >= k, summed in a fixed order
// (strided per thread, then thread by thread) so the same row always gives the same bits.
__device__ inline double mass_at_least(Shared& s, const float* w, size_t vocab, uint32_t k) {
    const auto top = static_cast<double>(s.top);
    double m = 0.0;
    for (size_t i = threadIdx.x; i < vocab; i += blockDim.x) {
        if (w[i] != -INFINITY && order_key(w[i]) >= k) {
            m += exp(static_cast<double>(w[i]) - top);
        }
    }
    __syncthreads();  // t_mass may still be read by the previous call
    s.t_mass[threadIdx.x] = m;
    __syncthreads();
    if (threadIdx.x == 0) {
        double total = 0.0;
        for (unsigned t = 0; t < blockDim.x; ++t) {
            total += s.t_mass[t];
        }
        s.above = total;
    }
    __syncthreads();
    return s.above;
}

// Keeps the smallest rank-order prefix whose probability reaches top_p (at least one id). A
// binary search over the 32-bit keys finds the cut: the largest alive key K with mass(>= K) >=
// target. Every id above K is kept; the ties at K are kept from the lowest id up while the mass
// before them is still under the target (the very first id overall is always kept).
__device__ inline void top_p(Shared& s, float* w, size_t vocab, float p) {
    if (p >= 1.0F || s.n_alive <= 1) {
        return;
    }
    const auto top = static_cast<double>(s.top);
    const double target = static_cast<double>(p) * mass_at_least(s, w, vocab, 0U);
    uint32_t lo = 0;
    uint32_t hi = kKeyMax;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) / 2U) + 1U;
        if (mass_at_least(s, w, vocab, mid) >= target) {
            lo = mid;
        } else {
            hi = mid - 1U;
        }
    }
    // The cut is the smallest alive key >= lo (mass(>= lo) only changes at alive keys).
    uint32_t mine = kKeyMax;
    for (size_t i = threadIdx.x; i < vocab; i += blockDim.x) {
        if (w[i] != -INFINITY) {
            const uint32_t key = order_key(w[i]);
            if (key >= lo && key < mine) {
                mine = key;
            }
        }
    }
    if (threadIdx.x == 0) {
        s.prefix = kKeyMax;
    }
    __syncthreads();
    atomicMin(&s.prefix, mine);
    __syncthreads();
    const uint32_t cut = s.prefix;
    const double above = cut == kKeyMax ? 0.0 : mass_at_least(s, w, vocab, cut + 1U);

    size_t c_lo = 0;
    size_t c_hi = 0;
    chunk(vocab, c_lo, c_hi);
    unsigned ties = 0;
    for (size_t i = c_lo; i < c_hi; ++i) {
        ties += (w[i] != -INFINITY && order_key(w[i]) == cut) ? 1U : 0U;
    }
    s.t_count[threadIdx.x] = ties;
    s.t_mass[threadIdx.x] = 0.0;
    exclusive_scan(s);
    unsigned j = s.t_count[threadIdx.x];
    for (size_t i = c_lo; i < c_hi; ++i) {
        if (w[i] == -INFINITY) {
            continue;
        }
        const uint32_t key = order_key(w[i]);
        if (key < cut) {
            w[i] = -INFINITY;
        } else if (key == cut) {
            const double tie_w = exp(static_cast<double>(w[i]) - top);
            const bool first = above == 0.0 && j == 0;
            if (!first && above + (static_cast<double>(j) * tie_w) >= target) {
                w[i] = -INFINITY;
            }
            ++j;
        }
    }
    __syncthreads();
}

// Inverse-CDF draw over the alive ids in ascending id order: the first id whose running mass
// passes u * total; the last id with a non-zero weight when rounding leaves none.
__device__ inline int draw(Shared& s, const float* w, size_t vocab, double u) {
    const auto top = static_cast<double>(s.top);
    size_t lo = 0;
    size_t hi = 0;
    chunk(vocab, lo, hi);
    double m = 0.0;
    int last_pos = -1;
    for (size_t i = lo; i < hi; ++i) {
        if (w[i] != -INFINITY) {
            const double x = exp(static_cast<double>(w[i]) - top);
            m += x;
            if (x > 0.0) {
                last_pos = static_cast<int>(i);
            }
        }
    }
    __syncthreads();
    s.t_mass[threadIdx.x] = m;
    s.t_count[threadIdx.x] = 0;
    s.t_best_id[threadIdx.x] = last_pos;
    if (threadIdx.x == 0) {
        s.result = kNone;
    }
    exclusive_scan(s);  // t_mass[t] = mass before chunk t; s.total = the whole mass
    const double target = u * s.total;
    const double before = s.t_mass[threadIdx.x];
    if (before <= target && before + m > target) {  // the crossing is in this chunk
        double cumulative = before;
        int pick = last_pos;  // rounding inside the chunk may leave the crossing unmet
        for (size_t i = lo; i < hi; ++i) {
            if (w[i] != -INFINITY) {
                cumulative += exp(static_cast<double>(w[i]) - top);
                if (cumulative > target) {
                    pick = static_cast<int>(i);
                    break;
                }
            }
        }
        atomicMin(&s.result, pick);
    }
    __syncthreads();
    if (threadIdx.x == 0 &&
        s.result == kNone) {  // u * total at or past the sum: last non-zero weight
        for (int t = static_cast<int>(blockDim.x) - 1; t >= 0; --t) {
            if (s.t_best_id[t] >= 0) {
                s.result = s.t_best_id[t];
                break;
            }
        }
    }
    __syncthreads();
    return s.result;
}

}  // namespace ulie::gpu::sampler_detail
