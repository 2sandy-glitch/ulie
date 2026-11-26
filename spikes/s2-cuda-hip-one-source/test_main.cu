// test_main.cu: runs both kernels on the GPU and compares with the CPU reference.
// Same file for CUDA (nvcc) and HIP (hipcc -x hip). Exit code 0 = PASS, 1 = FAIL, 2 = runtime error.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "fixture.h"
#include "kernels.cuh"
#include "ref.h"

static int g_warp = 32;

static float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  float m = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) m = std::fmax(m, std::fabs(a[i] - b[i]));
  return m;
}

// Launch helpers pick the template from the device's real warp size.
static void launch_rmsnorm(const float* x, const float* w, float* y, int rows, int hidden, float eps) {
  const int threads = 256;
  if (g_warp == 32) rmsnorm_kernel<32><<<rows, threads>>>(x, w, y, hidden, eps);
#if defined(ULIE_HIP)
  else if (g_warp == 64) rmsnorm_kernel<64><<<rows, threads>>>(x, w, y, hidden, eps);
#endif
  else { fprintf(stderr, "unsupported warp size %d\n", g_warp); exit(2); }
  ULIE_CHECK(cudaGetLastError());
}

static void launch_attn(dim3 grid, size_t smem, const float* q, const __half* k, const __half* v,
                        const int* bt, const int* cl, float* o, int nq, int nkv, int hd, int bs,
                        int mbps, float scale) {
  const int threads = 128;
  if (g_warp == 32)
    paged_decode_attention_kernel<32><<<grid, threads, smem>>>(q, k, v, bt, cl, o, nq, nkv, hd, bs, mbps, scale);
#if defined(ULIE_HIP)
  else if (g_warp == 64)
    paged_decode_attention_kernel<64><<<grid, threads, smem>>>(q, k, v, bt, cl, o, nq, nkv, hd, bs, mbps, scale);
#endif
  else { fprintf(stderr, "unsupported warp size %d\n", g_warp); exit(2); }
  ULIE_CHECK(cudaGetLastError());
}

static bool test_rmsnorm(int rows, int hidden) {
  Lcg rng(1234 + hidden);
  std::vector<float> x((size_t)rows * hidden), w(hidden), y(x.size()), ref(x.size());
  for (auto& v : x) v = rng.uniform() * 4.0f;
  for (auto& v : w) v = 1.0f + 0.1f * rng.uniform();
  rmsnorm_ref(x.data(), w.data(), ref.data(), rows, hidden, 1e-6f);

  float *dx, *dw, *dy;
  ULIE_CHECK(cudaMalloc(&dx, x.size() * 4));
  ULIE_CHECK(cudaMalloc(&dw, w.size() * 4));
  ULIE_CHECK(cudaMalloc(&dy, y.size() * 4));
  ULIE_CHECK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
  ULIE_CHECK(cudaMemcpy(dw, w.data(), w.size() * 4, cudaMemcpyHostToDevice));
  launch_rmsnorm(dx, dw, dy, rows, hidden, 1e-6f);
  ULIE_CHECK(cudaDeviceSynchronize());
  ULIE_CHECK(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
  (void)cudaFree(dx); (void)cudaFree(dw); (void)cudaFree(dy);

  const float err = max_abs_diff(y, ref);
  const bool ok = err <= 1e-4f;
  printf("rmsnorm   rows=%d hidden=%-5d            max_abs_err=%.3e  %s\n", rows, hidden, err, ok ? "PASS" : "FAIL");
  return ok;
}

static void launch_rmsnorm_f16(const __half* x, const __half* w, __half* y, int rows, int hidden, float eps) {
  const int threads = 256;
  if (g_warp == 32) rmsnorm_f16_kernel<32><<<rows, threads>>>(x, w, y, hidden, eps);
#if defined(ULIE_HIP)
  else if (g_warp == 64) rmsnorm_f16_kernel<64><<<rows, threads>>>(x, w, y, hidden, eps);
#endif
  else { fprintf(stderr, "unsupported warp size %d\n", g_warp); exit(2); }
  ULIE_CHECK(cudaGetLastError());
}

// Vertical slice: safetensors file -> fp16 RMSNorm on the GPU -> CPU twin check.
// Pass: every output finite, and |gpu - ref| <= 2e-3 * |ref| + 1e-3 (about 2 fp16 ulps).
static bool test_rmsnorm_f16_slice(const std::string& fixture, const std::string& model,
                                   const std::string& wname) {
  SliceInput in;
  try { in = load_slice(fixture, model, wname); }
  catch (const std::exception& e) { fprintf(stderr, "slice load failed: %s\n", e.what()); exit(2); }
  const size_t n = in.x.size();
  std::vector<float> ref(n), got(n);
  std::vector<uint16_t> yh(n);
  rmsnorm_f16_ref(in.x.data(), in.w.data(), ref.data(), in.rows, in.hidden, 1e-6f);

  __half *dx, *dw, *dy;
  ULIE_CHECK(cudaMalloc(&dx, n * 2));
  ULIE_CHECK(cudaMalloc(&dw, in.w.size() * 2));
  ULIE_CHECK(cudaMalloc(&dy, n * 2));
  ULIE_CHECK(cudaMemcpy(dx, in.x.data(), n * 2, cudaMemcpyHostToDevice));
  ULIE_CHECK(cudaMemcpy(dw, in.w.data(), in.w.size() * 2, cudaMemcpyHostToDevice));
  launch_rmsnorm_f16(dx, dw, dy, in.rows, in.hidden, 1e-6f);
  ULIE_CHECK(cudaDeviceSynchronize());
  ULIE_CHECK(cudaMemcpy(yh.data(), dy, n * 2, cudaMemcpyDeviceToHost));
  (void)cudaFree(dx); (void)cudaFree(dw); (void)cudaFree(dy);

  bool finite = true;
  float worst = 0.0f;  // worst ratio of error to allowed error
  for (size_t i = 0; i < n; ++i) {
    got[i] = half_bits_to_float(yh[i]);
    if (!std::isfinite(got[i])) finite = false;
    worst = std::fmax(worst, std::fabs(got[i] - ref[i]) / (2e-3f * std::fabs(ref[i]) + 1e-3f));
  }
  const bool ok = finite && worst <= 1.0f;
  printf("slice     weight=%s\n", in.weight_from.c_str());
  printf("rmsnorm16 rows=%d hidden=%-5d finite=%s err/allowed=%.3f  %s\n", in.rows, in.hidden,
         finite ? "yes" : "NO", worst, ok ? "PASS" : "FAIL");
  return ok;
}

static bool test_attention(int num_seqs, int nq, int nkv, int hd, int bs, const std::vector<int>& ctx_lens) {
  Lcg rng(42 + hd * 7 + nq);
  int max_ctx = 0;
  for (int c : ctx_lens) max_ctx = c > max_ctx ? c : max_ctx;
  const int mbps = (max_ctx + bs - 1) / bs;
  const int num_blocks = num_seqs * mbps + 3;  // a few spare blocks that nobody uses
  const size_t kv_elems = (size_t)num_blocks * bs * nkv * hd;

  std::vector<float> q((size_t)num_seqs * nq * hd), kf(kv_elems), vf(kv_elems);
  std::vector<__half> kh(kv_elems), vh(kv_elems);
  for (auto& v : q) v = rng.uniform();
  for (size_t i = 0; i < kv_elems; ++i) {
    kh[i] = __float2half(rng.uniform());
    vh[i] = __float2half(rng.uniform());
    kf[i] = __half2float(kh[i]);  // the reference sees exactly the fp16-rounded values
    vf[i] = __half2float(vh[i]);
  }
  std::vector<int> bt = make_block_tables(num_seqs, mbps, num_blocks, rng);
  const float scale = 1.0f / std::sqrt((float)hd);

  std::vector<float> out(q.size()), ref(q.size());
  paged_attention_ref(q.data(), kf.data(), vf.data(), bt.data(), ctx_lens.data(), ref.data(),
                      num_seqs, nq, nkv, hd, bs, mbps, scale);

  float *dq, *dout; __half *dk, *dv; int *dbt, *dcl;
  ULIE_CHECK(cudaMalloc(&dq, q.size() * 4));
  ULIE_CHECK(cudaMalloc(&dout, out.size() * 4));
  ULIE_CHECK(cudaMalloc(&dk, kv_elems * sizeof(__half)));
  ULIE_CHECK(cudaMalloc(&dv, kv_elems * sizeof(__half)));
  ULIE_CHECK(cudaMalloc(&dbt, bt.size() * 4));
  ULIE_CHECK(cudaMalloc(&dcl, ctx_lens.size() * 4));
  ULIE_CHECK(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
  ULIE_CHECK(cudaMemcpy(dk, kh.data(), kv_elems * sizeof(__half), cudaMemcpyHostToDevice));
  ULIE_CHECK(cudaMemcpy(dv, vh.data(), kv_elems * sizeof(__half), cudaMemcpyHostToDevice));
  ULIE_CHECK(cudaMemcpy(dbt, bt.data(), bt.size() * 4, cudaMemcpyHostToDevice));
  ULIE_CHECK(cudaMemcpy(dcl, ctx_lens.data(), ctx_lens.size() * 4, cudaMemcpyHostToDevice));
  launch_attn(dim3(nq, num_seqs), (size_t)max_ctx * sizeof(float), dq, dk, dv, dbt, dcl, dout,
              nq, nkv, hd, bs, mbps, scale);
  ULIE_CHECK(cudaDeviceSynchronize());
  ULIE_CHECK(cudaMemcpy(out.data(), dout, out.size() * 4, cudaMemcpyDeviceToHost));
  (void)cudaFree(dq); (void)cudaFree(dout); (void)cudaFree(dk); (void)cudaFree(dv); (void)cudaFree(dbt); (void)cudaFree(dcl);

  const float err = max_abs_diff(out, ref);
  const bool ok = err <= 1e-3f;
  printf("paged_attn seqs=%d q=%d kv=%d hd=%-3d bs=%d max_ctx=%-4d max_abs_err=%.3e  %s\n",
         num_seqs, nq, nkv, hd, bs, max_ctx, err, ok ? "PASS" : "FAIL");
  return ok;
}

// Usage: s2_cuda | s2_hip [--model FILE.safetensors] [--weight TENSOR_NAME]
// Without --model the slice weight comes from build/slice.safetensors (written here).
int main(int argc, char** argv) {
  std::string model, wname = kSliceWeight;
  for (int a = 1; a < argc; ++a) {
    if (!std::strcmp(argv[a], "--model") && a + 1 < argc) model = argv[++a];
    else if (!std::strcmp(argv[a], "--weight") && a + 1 < argc) wname = argv[++a];
    else { fprintf(stderr, "usage: %s [--model FILE] [--weight NAME]\n", argv[0]); return 2; }
  }
  const std::string fixture = "build/slice.safetensors";
  try { write_slice_fixture(fixture); }  // needs build/ in the current folder: run from the spike folder
  catch (const std::exception& e) { fprintf(stderr, "fixture write failed: %s\n", e.what()); return 2; }

  int n = 0;
  ULIE_CHECK(cudaGetDeviceCount(&n));
  if (n == 0) { fprintf(stderr, "no %s device\n", ULIE_BACKEND_NAME); return 2; }
  ULIE_CHECK(cudaSetDevice(0));
  cudaDeviceProp p;
  ULIE_CHECK(cudaGetDeviceProperties(&p, 0));
  int drv = 0, rt = 0;
  (void)cudaDriverGetVersion(&drv);
  (void)cudaRuntimeGetVersion(&rt);
  g_warp = p.warpSize;
#if defined(ULIE_HIP)
  printf("backend=%s device=\"%s\" arch=%s warp=%d driver=%d runtime=%d\n", ULIE_BACKEND_NAME, p.name,
         p.gcnArchName, p.warpSize, drv, rt);
#else
  printf("backend=%s device=\"%s\" arch=sm_%d%d warp=%d driver=%d runtime=%d\n", ULIE_BACKEND_NAME, p.name,
         p.major, p.minor, p.warpSize, drv, rt);
#endif

  bool ok = true;
  ok &= test_rmsnorm_f16_slice(fixture, model, wname);
  // Hidden sizes: Qwen2.5-0.5B (896), Qwen3-0.6B (1024), Llama-3-8B (4096), and an odd size.
  for (int hidden : {896, 1024, 4096, 1000}) ok &= test_rmsnorm(4, hidden);
  // Qwen3-0.6B-like heads (16 q / 8 kv, hd 128) and a hd-64 MHA case. Context 1 and block edges included.
  ok &= test_attention(4, 16, 8, 128, 16, {1, 16, 17, 515});
  ok &= test_attention(3, 8, 8, 64, 16, {33, 100, 2048});
  ok &= test_attention(2, 32, 4, 128, 32, {7, 1000});
  printf("RESULT: %s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
