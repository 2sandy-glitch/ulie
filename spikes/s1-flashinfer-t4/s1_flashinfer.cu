// SPDX-License-Identifier: Apache-2.0
//
// Spike S1: call FlashInfer's paged attention kernels from plain C++ (no Python, no PyTorch)
// and check them against a CPU reference on whatever GPU is present (target: Kaggle T4, sm_75).
//
// Throwaway code. It is not part of the engine. See README.md and docs/spikes/s1-flashinfer-t4.md.
//
// What it does:
//   1. Prints the device, compute capability, driver and runtime versions.
//   2. Batch decode (CUDA-core kernel) on a paged KV cache, FP16, several shapes.
//   3. Batch prefill with a causal mask (tensor-core FA2 kernel) on a paged KV cache, FP16.
//   4. Checks every output against an FP32 CPU reference.
//   5. Times decode for two model-like shapes and prints effective memory bandwidth.
// Exit code: 0 if every correctness case passes, 1 otherwise.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <random>
#include <string>
#include <vector>

#include <flashinfer/attention/decode.cuh>
#include <flashinfer/attention/default_decode_params.cuh>
#include <flashinfer/attention/default_prefill_params.cuh>
#include <flashinfer/attention/prefill.cuh>
#include <flashinfer/attention/scheduler.cuh>
#include <flashinfer/attention/variants.cuh>

using namespace flashinfer;

#define CK(x)                                                                          \
  do {                                                                                 \
    cudaError_t e_ = (x);                                                              \
    if (e_ != cudaSuccess) {                                                           \
      std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", cudaGetErrorName(e_), __FILE__, \
                   __LINE__, cudaGetErrorString(e_));                                  \
      std::exit(2);                                                                    \
    }                                                                                  \
  } while (0)

using IdType = int32_t;
using DecodeParams = BatchDecodeParams<half, half, half, IdType>;
using PrefillParams = BatchPrefillPagedParams<half, half, half, IdType>;
// No custom mask, no sliding window, no soft cap, no ALiBi.
using Variant = DefaultAttention<false, false, false, false>;

static constexpr double kAtol = 1e-2;
static constexpr double kRtol = 1e-2;
static constexpr size_t kFloatWorkspace = 128u << 20;  // same defaults as FlashInfer's Python API
static constexpr size_t kIntWorkspace = 8u << 20;

// ---------------------------------------------------------------------------------------------
// Test data: a paged KV cache in NHD layout [num_pages, page_size, num_kv_heads, head_dim].
// Pages are handed out in a shuffled order so the page table really is indirect.
// ---------------------------------------------------------------------------------------------
struct PagedCase {
  int head_dim, num_qo_heads, num_kv_heads, page_size;
  std::vector<int> kv_len;  // per request
  std::vector<int> qo_len;  // per request (all 1 for decode)
};

struct PagedData {
  int batch = 0, num_pages = 0;
  std::vector<IdType> indptr, indices, last_page_len, qo_indptr;
  std::vector<half> q, k, v;  // host copies (FP16)
};

static PagedData make_data(const PagedCase& c, uint32_t seed) {
  PagedData d;
  d.batch = (int)c.kv_len.size();
  d.indptr.push_back(0);
  d.qo_indptr.push_back(0);
  for (int b = 0; b < d.batch; ++b) {
    int pages = (c.kv_len[b] + c.page_size - 1) / c.page_size;
    d.indptr.push_back(d.indptr.back() + pages);
    d.last_page_len.push_back(c.kv_len[b] - (pages - 1) * c.page_size);
    d.qo_indptr.push_back(d.qo_indptr.back() + c.qo_len[b]);
  }
  d.num_pages = d.indptr.back();
  d.indices.resize(d.num_pages);
  for (int i = 0; i < d.num_pages; ++i) d.indices[i] = i;
  std::mt19937 rng(seed);
  std::shuffle(d.indices.begin(), d.indices.end(), rng);
  std::uniform_real_distribution<float> U(-1.f, 1.f);
  size_t kv_elems = (size_t)d.num_pages * c.page_size * c.num_kv_heads * c.head_dim;
  size_t q_elems = (size_t)d.qo_indptr.back() * c.num_qo_heads * c.head_dim;
  d.q.resize(q_elems);
  d.k.resize(kv_elems);
  d.v.resize(kv_elems);
  for (auto& x : d.q) x = __float2half(U(rng));
  for (auto& x : d.k) x = __float2half(U(rng));
  for (auto& x : d.v) x = __float2half(U(rng));
  return d;
}

// FP32 CPU reference. Causal mask is bottom-right aligned: query i of a request with qo_len q
// and kv_len n sees kv positions 0 .. n - q + i (the FlashInfer / vLLM convention).
static std::vector<float> reference(const PagedCase& c, const PagedData& d) {
  const int D = c.head_dim, G = c.num_qo_heads / c.num_kv_heads;
  const float scale = 1.f / std::sqrt((float)D);
  std::vector<float> out((size_t)d.qo_indptr.back() * c.num_qo_heads * D, 0.f);
  auto kv_at = [&](const std::vector<half>& buf, int b, int pos, int kvh, int dd) {
    int page = d.indices[d.indptr[b] + pos / c.page_size];
    size_t off = (((size_t)page * c.page_size + pos % c.page_size) * c.num_kv_heads + kvh) * D + dd;
    return __half2float(buf[off]);
  };
  for (int b = 0; b < d.batch; ++b) {
    const int n = c.kv_len[b], ql = c.qo_len[b];
    for (int i = 0; i < ql; ++i) {
      const int row = d.qo_indptr[b] + i;
      const int visible = n - ql + i + 1;
      for (int h = 0; h < c.num_qo_heads; ++h) {
        const int kvh = h / G;
        const half* qp = &d.q[((size_t)row * c.num_qo_heads + h) * D];
        std::vector<float> s(visible);
        float m = -INFINITY;
        for (int t = 0; t < visible; ++t) {
          float acc = 0.f;
          for (int dd = 0; dd < D; ++dd) acc += __half2float(qp[dd]) * kv_at(d.k, b, t, kvh, dd);
          s[t] = acc * scale;
          m = std::max(m, s[t]);
        }
        float denom = 0.f;
        for (int t = 0; t < visible; ++t) denom += (s[t] = std::exp(s[t] - m));
        float* op = &out[((size_t)row * c.num_qo_heads + h) * D];
        for (int t = 0; t < visible; ++t)
          for (int dd = 0; dd < D; ++dd) op[dd] += s[t] / denom * kv_at(d.v, b, t, kvh, dd);
      }
    }
  }
  return out;
}

// Device buffers for one case.
struct DeviceData {
  half *q = nullptr, *k = nullptr, *v = nullptr, *o = nullptr;
  IdType *indptr = nullptr, *indices = nullptr, *last = nullptr, *qo_indptr = nullptr;
  void *fws = nullptr, *iws = nullptr, *iws_host = nullptr;
  size_t o_elems = 0;
};

template <typename T>
static T* upload(const std::vector<T>& h) {
  T* p = nullptr;
  CK(cudaMalloc(&p, std::max<size_t>(1, h.size()) * sizeof(T)));
  if (!h.empty()) CK(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
  return p;
}

static DeviceData to_device(const PagedCase& c, const PagedData& d) {
  DeviceData g;
  g.q = upload(d.q);
  g.k = upload(d.k);
  g.v = upload(d.v);
  g.o_elems = d.q.size();
  CK(cudaMalloc(&g.o, g.o_elems * sizeof(half)));
  CK(cudaMemset(g.o, 0, g.o_elems * sizeof(half)));
  g.indptr = upload(d.indptr);
  g.indices = upload(d.indices);
  g.last = upload(d.last_page_len);
  g.qo_indptr = upload(d.qo_indptr);
  CK(cudaMalloc(&g.fws, kFloatWorkspace));
  CK(cudaMalloc(&g.iws, kIntWorkspace));
  CK(cudaMallocHost(&g.iws_host, kIntWorkspace));
  return g;
}

static void free_device(DeviceData& g) {
  cudaFree(g.q); cudaFree(g.k); cudaFree(g.v); cudaFree(g.o);
  cudaFree(g.indptr); cudaFree(g.indices); cudaFree(g.last); cudaFree(g.qo_indptr);
  cudaFree(g.fws); cudaFree(g.iws); cudaFreeHost(g.iws_host);
}

// ---------------------------------------------------------------------------------------------
// FlashInfer calls. These mirror csrc/batch_decode.cu and csrc/batch_prefill_paged.cuh in
// FlashInfer v0.7.5.post1, minus the TVM-FFI / PyTorch tensor wrappers.
// ---------------------------------------------------------------------------------------------
template <uint32_t HEAD_DIM>
static cudaError_t run_decode(const PagedCase& c, PagedData& d, DeviceData& g, cudaStream_t s,
                              DecodePlanInfo* plan_out = nullptr, bool plan_only = false,
                              const DecodePlanInfo* plan_in = nullptr) {
  paged_kv_t<half, IdType> paged_kv(c.num_kv_heads, c.page_size, HEAD_DIM, d.batch,
                                    QKVLayout::kNHD, g.k, g.v, g.indices, g.indptr, g.last);
  DecodePlanInfo plan;
  cudaError_t st = cudaSuccess;
  if (plan_in) {
    plan = *plan_in;  // reuse a plan (timing loop): measures the kernel, not the host planner
  } else DISPATCH_GQA_GROUP_SIZE(c.num_qo_heads / c.num_kv_heads, GROUP_SIZE, {
    auto work_est = BatchDecodeWithPagedKVCacheWorkEstimationDispatched<
        GROUP_SIZE, HEAD_DIM, PosEncodingMode::kNone, Variant, DecodeParams>;
    st = DecodePlan<HEAD_DIM, PosEncodingMode::kNone, Variant, DecodeParams>(
        g.fws, kFloatWorkspace, g.iws, g.iws_host, kIntWorkspace, plan, d.indptr.data(), d.batch,
        c.num_qo_heads, c.page_size, /*enable_cuda_graph=*/false, s, work_est);
  });
  if (st != cudaSuccess) return st;
  if (plan_out) *plan_out = plan;
  if (plan_only) return cudaSuccess;

  DecodeParams p;
  p.q = g.q;
  p.paged_kv = paged_kv;
  p.o = g.o;
  p.lse = nullptr;
  p.num_qo_heads = c.num_qo_heads;
  p.q_stride_n = c.num_qo_heads * HEAD_DIM;
  p.q_stride_h = HEAD_DIM;
  p.window_left = -1;
  p.logits_soft_cap = 0.f;
  p.sm_scale = 1.f / std::sqrt((float)HEAD_DIM);
  p.rope_rcp_scale = 1.f;
  p.rope_rcp_theta = 1.f / 1e4f;
  p.request_indices = GetPtrFromBaseOffset<IdType>(g.iws, plan.request_indices_offset);
  p.kv_tile_indices = GetPtrFromBaseOffset<IdType>(g.iws, plan.kv_tile_indices_offset);
  p.o_indptr = GetPtrFromBaseOffset<IdType>(g.iws, plan.o_indptr_offset);
  p.kv_chunk_size_ptr = GetPtrFromBaseOffset<IdType>(g.iws, plan.kv_chunk_size_ptr_offset);
  half* tmp_v = nullptr;
  float* tmp_s = nullptr;
  if (plan.split_kv) {
    tmp_v = GetPtrFromBaseOffset<half>(g.fws, plan.v_offset);
    tmp_s = GetPtrFromBaseOffset<float>(g.fws, plan.s_offset);
  }
  p.padded_batch_size = plan.padded_batch_size;
  return BatchDecodeWithPagedKVCacheDispatched<HEAD_DIM, PosEncodingMode::kNone, Variant>(
      p, tmp_v, tmp_s, /*enable_pdl=*/false, s);
}

template <uint32_t HEAD_DIM>
static cudaError_t run_prefill(const PagedCase& c, PagedData& d, DeviceData& g, cudaStream_t s,
                               int64_t* cta_tile_q_out) {
  PrefillPlanInfo plan;
  cudaError_t st = PrefillPlan<IdType>(
      g.fws, kFloatWorkspace, g.iws, g.iws_host, kIntWorkspace, plan, d.qo_indptr.data(),
      d.indptr.data(), /*total_num_rows=*/d.qo_indptr.back(), d.batch, c.num_qo_heads,
      c.num_kv_heads, HEAD_DIM, HEAD_DIM, c.page_size, /*enable_cuda_graph=*/false,
      /*sizeof_dtype_o=*/sizeof(half), /*window_left=*/-1, /*fixed_split_size=*/-1,
      /*disable_split_kv=*/false, /*num_colocated_ctas=*/0, /*uniform_q_len=*/0,
      /*fixed_uniform_q_len=*/false, s, /*kv_dtype_bytes=*/sizeof(half));
  if (st != cudaSuccess) return st;
  if (cta_tile_q_out) *cta_tile_q_out = plan.cta_tile_q;

  PrefillParams p;
  p.q = g.q;
  p.paged_kv = paged_kv_t<half, IdType>(c.num_kv_heads, c.page_size, HEAD_DIM, d.batch,
                                        QKVLayout::kNHD, g.k, g.v, g.indices, g.indptr, g.last);
  p.q_indptr = g.qo_indptr;
  p.o = g.o;
  p.lse = nullptr;
  p.num_qo_heads = c.num_qo_heads;
  p.group_size = uint_fastdiv(c.num_qo_heads / c.num_kv_heads);
  p.q_stride_n = c.num_qo_heads * HEAD_DIM;
  p.q_stride_h = HEAD_DIM;
  p.window_left = -1;
  p.logits_soft_cap = 0.f;
  p.sm_scale = 1.f / std::sqrt((float)HEAD_DIM);
  p.rope_rcp_scale = 1.f;
  p.rope_rcp_theta = 1.f / 1e4f;
  p.request_indices = GetPtrFromBaseOffset<IdType>(g.iws, plan.request_indices_offset);
  p.qo_tile_indices = GetPtrFromBaseOffset<IdType>(g.iws, plan.qo_tile_indices_offset);
  p.kv_tile_indices = GetPtrFromBaseOffset<IdType>(g.iws, plan.kv_tile_indices_offset);
  p.o_indptr = GetPtrFromBaseOffset<IdType>(g.iws, plan.o_indptr_offset);
  p.kv_chunk_size_ptr = GetPtrFromBaseOffset<IdType>(g.iws, plan.kv_chunk_size_ptr_offset);
  half* tmp_v = nullptr;
  float* tmp_s = nullptr;
  if (plan.split_kv) {
    p.merge_indptr = GetPtrFromBaseOffset<IdType>(g.iws, plan.merge_indptr_offset);
    tmp_v = GetPtrFromBaseOffset<half>(g.fws, plan.v_offset);
    tmp_s = GetPtrFromBaseOffset<float>(g.fws, plan.s_offset);
  }
  p.padded_batch_size = plan.padded_batch_size;
  p.max_total_num_rows = plan.total_num_rows;

  DISPATCH_CTA_TILE_Q(plan.cta_tile_q, CTA_TILE_Q, {
    st = BatchPrefillWithPagedKVCacheDispatched<
        /*SAME_KV_STRIDES=*/true, CTA_TILE_Q, HEAD_DIM, HEAD_DIM, PosEncodingMode::kNone,
        /*USE_FP16_QK_REDUCTION=*/false, MaskMode::kCausal, /*USE_TOKEN_HEAD_SF=*/false, Variant,
        PrefillParams>(p, tmp_v, tmp_s, /*enable_pdl=*/false, s);
  });
  return st;
}

// ---------------------------------------------------------------------------------------------
// Driver
// ---------------------------------------------------------------------------------------------
enum class Kind { kDecode, kPrefill };
enum class Expect { kPass, kUnsupported };

struct Case {
  std::string name;
  Kind kind;
  PagedCase pc;
  Expect expect = Expect::kPass;
};

static int g_failures = 0;

static void report(const char* status, const Case& t, const std::string& detail) {
  std::printf("%-5s | %-7s | %-44s | %s\n", status, t.kind == Kind::kDecode ? "decode" : "prefill",
              t.name.c_str(), detail.c_str());
}

static void run_case(const Case& t, uint32_t seed) {
  PagedData d = make_data(t.pc, seed);
  DeviceData g = to_device(t.pc, d);
  cudaStream_t s;
  CK(cudaStreamCreate(&s));
  cudaError_t st = cudaSuccess;
  int64_t cta = 0;
  std::string err;
  try {
    if (t.kind == Kind::kDecode) {
      st = t.pc.head_dim == 64 ? run_decode<64>(t.pc, d, g, s) : run_decode<128>(t.pc, d, g, s);
    } else {
      st = t.pc.head_dim == 64 ? run_prefill<64>(t.pc, d, g, s, &cta)
                               : run_prefill<128>(t.pc, d, g, s, &cta);
    }
    if (st == cudaSuccess) st = cudaStreamSynchronize(s);
  } catch (const std::exception& e) {
    err = e.what();
  }
  if (st != cudaSuccess) err = std::string(cudaGetErrorName(st)) + ": " + cudaGetErrorString(st);
  // Take only the first line of an exception message.
  if (auto nl = err.find('\n'); nl != std::string::npos) err.resize(nl);

  if (!err.empty()) {
    if (t.expect == Expect::kUnsupported) {
      report("OK", t, "rejected as expected: " + err);
    } else {
      report("FAIL", t, "error: " + err);
      ++g_failures;
    }
    // A sticky CUDA error (e.g. illegal instruction) poisons the context; stop here.
    if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
      std::printf("CUDA context is broken after this case; stopping.\n");
      std::exit(1);
    }
    cudaStreamDestroy(s);
    free_device(g);
    return;
  }
  if (t.expect == Expect::kUnsupported) {
    report("NOTE", t, "expected a rejection but it ran; checking numbers anyway");
  }

  std::vector<half> out(g.o_elems);
  CK(cudaMemcpy(out.data(), g.o, out.size() * sizeof(half), cudaMemcpyDeviceToHost));
  std::vector<float> ref = reference(t.pc, d);
  double max_abs = 0, max_rel = 0;
  size_t bad = 0, nan = 0;
  for (size_t i = 0; i < ref.size(); ++i) {
    double o = __half2float(out[i]), r = ref[i];
    if (std::isnan(o) || std::isinf(o)) { ++nan; continue; }
    double a = std::fabs(o - r);
    max_abs = std::max(max_abs, a);
    max_rel = std::max(max_rel, a / std::max(1e-6, std::fabs(r)));
    if (a > kAtol + kRtol * std::fabs(r)) ++bad;
  }
  char buf[256];
  std::snprintf(buf, sizeof buf, "max_abs_err=%.2e bad=%zu nan=%zu%s", max_abs, bad, nan,
                t.kind == Kind::kPrefill ? (" cta_tile_q=" + std::to_string(cta)).c_str() : "");
  bool ok = bad == 0 && nan == 0;
  report(ok ? "PASS" : "FAIL", t, buf);
  if (!ok) ++g_failures;
  cudaStreamDestroy(s);
  free_device(g);
}

// Decode timing: one shape, `iters` launches, CUDA events. Bandwidth counts only K+V bytes read.
template <uint32_t HEAD_DIM>
static void time_decode(const char* label, int batch, int kv_len, int qo_heads, int kv_heads,
                        double peak_gbs) {
  PagedCase c{(int)HEAD_DIM, qo_heads, kv_heads, 16, std::vector<int>(batch, kv_len),
              std::vector<int>(batch, 1)};
  PagedData d = make_data(c, 7);
  DeviceData g = to_device(c, d);
  cudaStream_t s;
  CK(cudaStreamCreate(&s));
  DecodePlanInfo plan;
  CK(run_decode<HEAD_DIM>(c, d, g, s, &plan, /*plan_only=*/true));
  for (int i = 0; i < 10; ++i) CK(run_decode<HEAD_DIM>(c, d, g, s, nullptr, false, &plan));
  const int iters = 100;
  cudaEvent_t a, b;
  CK(cudaEventCreate(&a));
  CK(cudaEventCreate(&b));
  CK(cudaEventRecord(a, s));
  for (int i = 0; i < iters; ++i) CK(run_decode<HEAD_DIM>(c, d, g, s, nullptr, false, &plan));
  CK(cudaEventRecord(b, s));
  CK(cudaEventSynchronize(b));
  float ms = 0;
  CK(cudaEventElapsedTime(&ms, a, b));
  double us = ms * 1000.0 / iters;  // kernel(s) only; the plan was made once above
  double bytes = 2.0 * batch * kv_len * kv_heads * HEAD_DIM * sizeof(half);
  double gbs = bytes / (us * 1e-6) / 1e9;
  std::printf("TIME  | decode  | %-44s | %8.1f us/call  %6.1f GB/s  %5.1f%% of %.0f GB/s peak  split_kv=%d\n",
              label, us, gbs, 100.0 * gbs / peak_gbs, peak_gbs, (int)plan.split_kv);
  cudaEventDestroy(a);
  cudaEventDestroy(b);
  cudaStreamDestroy(s);
  free_device(g);
}

int main(int argc, char** argv) {
  bool skip_timing = argc > 1 && std::strcmp(argv[1], "--no-timing") == 0;
  int dev = 0, drv = 0, rt = 0;
  CK(cudaGetDevice(&dev));
  cudaDeviceProp prop{};
  CK(cudaGetDeviceProperties(&prop, dev));
  CK(cudaDriverGetVersion(&drv));
  CK(cudaRuntimeGetVersion(&rt));
  int mem_clock_khz = 0, bus_bits = 0;
  cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, dev);
  cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, dev);
  // DDR: 2 transfers per clock. Falls back to the T4 datasheet value if the attribute is missing.
  double peak_gbs = (mem_clock_khz > 0 && bus_bits > 0)
                        ? 2.0 * mem_clock_khz * 1e3 * (bus_bits / 8.0) / 1e9
                        : 320.0;
  std::printf("S1 FlashInfer-from-C++ spike\n");
  std::printf("device      : %s (sm_%d%d), %d SMs, %.1f GiB\n", prop.name, prop.major, prop.minor,
              prop.multiProcessorCount, prop.totalGlobalMem / double(1 << 30));
  std::printf("driver API  : %d.%d   runtime: %d.%d   nvcc: %d.%d\n", drv / 1000, (drv % 1000) / 10,
              rt / 1000, (rt % 1000) / 10, __CUDACC_VER_MAJOR__, __CUDACC_VER_MINOR__);
  std::printf("peak memory bandwidth (from attributes): %.0f GB/s\n", peak_gbs);
  std::printf("tolerance   : |out - ref| <= %.0e + %.0e * |ref|\n\n", kAtol, kRtol);
  std::printf("%-5s | %-7s | %-44s | %s\n", "res", "kernel", "case", "detail");

  // Shapes: Llama-3.2-1B (32 q / 8 kv heads, head_dim 64), Llama-3-8B (32 / 8, 128),
  // MHA (group 1), TinyLlama (32 / 4 = group 8), Qwen2.5-0.5B (14 / 2 = group 7).
  std::vector<Case> cases = {
      {"MHA h=8/8 d=128 p=16 kv{1,17,255,1000}", Kind::kDecode,
       {128, 8, 8, 16, {1, 17, 255, 1000}, {1, 1, 1, 1}}},
      {"GQA4 Llama3-8B h=32/8 d=128 p=16 kv{5,300,2048}", Kind::kDecode,
       {128, 32, 8, 16, {5, 300, 2048}, {1, 1, 1}}},
      {"GQA4 Llama3.2-1B h=32/8 d=64 p=16 kv{33,700}", Kind::kDecode,
       {64, 32, 8, 16, {33, 700}, {1, 1}}},
      {"GQA8 TinyLlama h=32/4 d=64 p=16 kv{9,513}", Kind::kDecode,
       {64, 32, 4, 16, {9, 513}, {1, 1}}},
      {"GQA4 d=128 page=1 kv{3,129}", Kind::kDecode, {128, 32, 8, 1, {3, 129}, {1, 1}}},
      {"GQA4 d=128 long kv{8192} (split-kv path)", Kind::kDecode,
       {128, 32, 8, 16, {8192}, {1}}},
      {"GQA7 Qwen2.5-0.5B h=14/2 d=64 kv{40}", Kind::kDecode, {64, 14, 2, 16, {40}, {1}},
       Expect::kUnsupported},
      {"MHA h=8/8 d=128 p=16 q{17} kv{17}", Kind::kPrefill,
       {128, 8, 8, 16, {17}, {17}}},
      {"GQA4 h=32/8 d=128 p=16 q{1,64,200} kv{1,100,260}", Kind::kPrefill,
       {128, 32, 8, 16, {1, 100, 260}, {1, 64, 200}}},
      {"GQA4 h=32/8 d=64 p=16 q{300} kv{300}", Kind::kPrefill,
       {64, 32, 8, 16, {300}, {300}}},
      {"GQA4 chunked q{128} kv{1152} (prefix 1024)", Kind::kPrefill,
       {128, 32, 8, 16, {1152}, {128}}},
      {"GQA7 Qwen2.5-0.5B h=14/2 d=64 q{1,31} kv{40,31}", Kind::kPrefill,
       {64, 14, 2, 16, {40, 31}, {1, 31}}},
  };
  uint32_t seed = 1;
  for (const auto& t : cases) run_case(t, seed++);

  if (!skip_timing) {
    std::printf("\n");
    time_decode<128>("Llama3-8B shape b=32 kv=1024", 32, 1024, 32, 8, peak_gbs);
    time_decode<128>("Llama3-8B shape b=32 kv=4096", 32, 4096, 32, 8, peak_gbs);
    time_decode<64>("Llama3.2-1B shape b=64 kv=2048", 64, 2048, 32, 8, peak_gbs);
    time_decode<128>("Llama3-8B shape b=1 kv=4096", 1, 4096, 32, 8, peak_gbs);
  }

  std::printf("\nRESULT: %s (%d correctness failure%s)\n", g_failures ? "FAIL" : "PASS", g_failures,
              g_failures == 1 ? "" : "s");
  return g_failures ? 1 : 0;
}
