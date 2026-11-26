// cpu_check.cpp: runs with no GPU. Checks that the paged reference (used to judge the GPU
// kernels) agrees with a naive contiguous attention, so a GPU PASS means something.
// Also checks rmsnorm_ref against a hand-computed case.
#include <cmath>
#include <cstdio>
#include <vector>

#include "fixture.h"
#include "ref.h"

int main() {
  bool ok = true;

  // RMSNorm: x = [3, 4], w = [1, 1] -> rms = sqrt(12.5) -> y = [0.8485, 1.1314].
  {
    float x[2] = {3.f, 4.f}, w[2] = {1.f, 1.f}, y[2];
    rmsnorm_ref(x, w, y, 1, 2, 0.0f);
    const float e0 = 3.f / std::sqrt(12.5f), e1 = 4.f / std::sqrt(12.5f);
    const float err = std::fmax(std::fabs(y[0] - e0), std::fabs(y[1] - e1));
    printf("rmsnorm_ref hand case        max_abs_err=%.3e  %s\n", err, err < 1e-6f ? "PASS" : "FAIL");
    ok &= err < 1e-6f;
  }

  // Paged vs contiguous, shuffled block table, GQA 16/8, hd 128, block 16.
  const int num_seqs = 3, nq = 16, nkv = 8, hd = 128, bs = 16;
  const std::vector<int> ctx = {1, 17, 515};
  const int mbps = (515 + bs - 1) / bs, num_blocks = num_seqs * mbps + 3;
  Lcg rng(7);
  const size_t kv_elems = (size_t)num_blocks * bs * nkv * hd;
  std::vector<float> q((size_t)num_seqs * nq * hd), k(kv_elems), v(kv_elems);
  for (auto& a : q) a = rng.uniform();
  for (auto& a : k) a = rng.uniform();
  for (auto& a : v) a = rng.uniform();
  std::vector<int> bt = make_block_tables(num_seqs, mbps, num_blocks, rng);
  const float scale = 1.0f / std::sqrt((float)hd);
  std::vector<float> paged(q.size());
  paged_attention_ref(q.data(), k.data(), v.data(), bt.data(), ctx.data(), paged.data(), num_seqs,
                      nq, nkv, hd, bs, mbps, scale);

  for (int s = 0; s < num_seqs; ++s) {
    // Gather this sequence's K/V into contiguous [ctx, nkv, hd] via the block table.
    std::vector<float> kc((size_t)ctx[s] * nkv * hd), vc(kc.size()), out((size_t)nq * hd);
    for (int t = 0; t < ctx[s]; ++t) {
      const int phys = bt[s * mbps + t / bs];
      for (int j = 0; j < nkv * hd; ++j) {
        kc[(size_t)t * nkv * hd + j] = k[((size_t)phys * bs + t % bs) * nkv * hd + j];
        vc[(size_t)t * nkv * hd + j] = v[((size_t)phys * bs + t % bs) * nkv * hd + j];
      }
    }
    contiguous_attention_ref(q.data() + (size_t)s * nq * hd, kc.data(), vc.data(), out.data(),
                             ctx[s], nq, nkv, hd, scale);
    float err = 0.f;
    for (size_t i = 0; i < out.size(); ++i)
      err = std::fmax(err, std::fabs(out[i] - paged[(size_t)s * nq * hd + i]));
    printf("paged_ref vs contiguous ctx=%-4d max_abs_err=%.3e  %s\n", ctx[s], err, err < 1e-6f ? "PASS" : "FAIL");
    ok &= err < 1e-6f;
  }
  // Sanity: context 1 means output == V of token 0 exactly.
  {
    const int phys = bt[0];
    float err = 0.f;
    for (int h = 0; h < nq; ++h)
      for (int d = 0; d < hd; ++d)
        err = std::fmax(err, std::fabs(paged[h * hd + d] - v[((size_t)phys * bs) * nkv * hd + (h / 2) * hd + d]));
    printf("ctx=1 output equals V[0]     max_abs_err=%.3e  %s\n", err, err < 1e-6f ? "PASS" : "FAIL");
    ok &= err < 1e-6f;
  }
  // ---- Vertical-slice pieces that need no GPU: fp16 bits, safetensors, fp16 RMSNorm twin.
  {
    // fp16 conversions against known bit patterns.
    struct { float f; uint16_t h; } cases[] = {{1.0f, 0x3c00}, {-2.0f, 0xc000}, {65504.f, 0x7bff},
                                               {70000.f, 0x7c00}, {6.103515625e-05f, 0x0400},
                                               {5.960464477539063e-08f, 0x0001}, {0.0f, 0x0000}};
    bool hok = true;
    for (auto c : cases) hok &= float_to_half_bits(c.f) == c.h && (c.h == 0x7c00 || half_bits_to_float(c.h) == c.f);
    hok &= bf16_bits_to_float(0x3f80) == 1.0f && bf16_bits_to_float(0xc040) == -3.0f;
    printf("fp16/bf16 bit conversions    %s\n", hok ? "PASS" : "FAIL");
    ok &= hok;
  }
  {
    // A hand-written safetensors file (not from our writer): BF16 + F32, metadata last, odd spacing.
    const std::string hdr = "{ \"b\" : {\"shape\":[2], \"dtype\":\"BF16\", \"data_offsets\":[8,12]},"
                            " \"a\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]},"
                            " \"__metadata__\":{\"format\":\"pt\"} }";
    std::vector<uint8_t> bytes(8);
    for (int b = 0; b < 8; ++b) bytes[b] = (uint8_t)((uint64_t)hdr.size() >> (8 * b));
    bytes.insert(bytes.end(), hdr.begin(), hdr.end());
    const float a[2] = {1.5f, -7.25f};
    const uint16_t bb[2] = {0x3f80, 0xc040};  // bf16 1.0, -3.0
    bytes.insert(bytes.end(), (const uint8_t*)a, (const uint8_t*)a + 8);
    bytes.insert(bytes.end(), (const uint8_t*)bb, (const uint8_t*)bb + 4);
    FILE* f = std::fopen("build/hand.safetensors", "wb");
    std::fwrite(bytes.data(), 1, bytes.size(), f);
    std::fclose(f);
    bool sok = false;
    try {
      StFile s = st_load("build/hand.safetensors");
      auto va = s.to_f32("a"), vb = s.to_f32("b");
      sok = s.tensors.size() == 2 && va[0] == 1.5f && va[1] == -7.25f && vb[0] == 1.0f && vb[1] == -3.0f;
    } catch (const std::exception& e) { printf("  error: %s\n", e.what()); }
    printf("safetensors hand-made file   %s\n", sok ? "PASS" : "FAIL");
    ok &= sok;
  }
  {
    // Fixture round trip, overflow proof, and the CPU twin of the fp16 kernel.
    write_slice_fixture("build/slice.safetensors");
    SliceInput in = load_slice("build/slice.safetensors", "", kSliceWeight);
    const float acc16 = sumsq_fp16_accum(in.x.data(), in.hidden);
    double acc32 = 0.0;
    for (int i = 0; i < in.hidden; ++i) { const double v = half_bits_to_float(in.x[i]); acc32 += v * v; }
    std::vector<float> y(in.x.size());
    rmsnorm_f16_ref(in.x.data(), in.w.data(), y.data(), in.rows, in.hidden, 1e-6f);
    bool finite = true;
    double row_ms[4] = {0, 0, 0, 0};
    for (int r = 0; r < in.rows; ++r)
      for (int i = 0; i < in.hidden; ++i) {
        const float v = y[(size_t)r * in.hidden + i];
        finite &= std::isfinite(v);
        const double xn = v / half_bits_to_float(in.w[i]);  // undo weight: should have mean square ~1
        row_ms[r] += xn * xn / in.hidden;
      }
    const bool rows_ok = std::fabs(row_ms[0] - 1) < 1e-2 && std::fabs(row_ms[2] - 1) < 1e-2;
    const bool fok = in.rows == 4 && in.hidden == 896 && std::isinf(acc16) && std::isfinite(acc32) && finite && rows_ok;
    printf("slice fixture rows=%d hidden=%d  row0 sumsq fp16-acc=%g fp32-acc=%.4g\n", in.rows, in.hidden, acc16, acc32);
    printf("rmsnorm_f16_ref finite=%s  mean(x_norm^2) row0=%.4f row2=%.4f   %s\n", finite ? "yes" : "NO",
           row_ms[0], row_ms[2], fok ? "PASS" : "FAIL");
    ok &= fok;
  }
  printf("RESULT: %s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
