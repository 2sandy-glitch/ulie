// fixture.h: the vertical-slice input. Writes a small safetensors file shaped like one
// Qwen2.5-0.5B layer norm (hidden 896) plus an fp16 activation batch, then reads it back.
// Row 0 has |x| up to ~300, so x*x overflows fp16 (RK-14); the other rows are ordinary.
// Host-only, no CUDA/HIP headers.
#pragma once
#include <string>
#include <vector>

#include "ref.h"
#include "safetensors.h"

static const char* const kSliceWeight = "model.layers.0.input_layernorm.weight";
static const int kSliceRows = 4, kSliceHidden = 896;

inline void write_slice_fixture(const std::string& path) {
  Lcg rng(2026);
  std::vector<uint16_t> w(kSliceHidden), x((size_t)kSliceRows * kSliceHidden);
  for (auto& v : w) v = float_to_half_bits(1.0f + 0.25f * rng.uniform());
  for (int r = 0; r < kSliceRows; ++r) {
    const float amp = r == 0 ? 300.0f : (r == 1 ? 1e-3f : 3.0f);  // overflow row, tiny row, normal rows
    for (int i = 0; i < kSliceHidden; ++i) x[(size_t)r * kSliceHidden + i] = float_to_half_bits(amp * rng.uniform());
  }
  st_save(path, {{kSliceWeight, "F16", {kSliceHidden}, f16_bytes(w)},
                 {"x", "F16", {kSliceRows, kSliceHidden}, f16_bytes(x)}});
}

struct SliceInput {
  std::vector<uint16_t> x, w;  // fp16 bits
  int rows = 0, hidden = 0;
  std::string weight_from;
};

// Loads x from the fixture. The weight comes from the fixture, or from a real model file
// (any F32/F16/BF16 1-D tensor of the right size) when model_path is given.
inline SliceInput load_slice(const std::string& fixture_path, const std::string& model_path,
                             const std::string& weight_name) {
  SliceInput in;
  StFile fx = st_load(fixture_path);
  const StTensor& tx = fx.at("x");
  in.rows = (int)tx.shape.at(0);
  in.hidden = (int)tx.shape.at(1);
  for (float v : fx.to_f32("x")) in.x.push_back(float_to_half_bits(v));
  std::vector<float> wf;
  if (model_path.empty()) {
    wf = fx.to_f32(kSliceWeight);
    in.weight_from = fixture_path + " : " + kSliceWeight + " (" + fx.at(kSliceWeight).dtype + ")";
  } else {
    StFile m = st_load(model_path);
    wf = m.to_f32(weight_name);
    in.weight_from = model_path + " : " + weight_name + " (" + m.at(weight_name).dtype + ")";
  }
  if ((int)wf.size() != in.hidden)
    throw std::runtime_error("weight has " + std::to_string(wf.size()) + " values, x has hidden " +
                             std::to_string(in.hidden));
  for (float v : wf) in.w.push_back(float_to_half_bits(v));
  return in;
}
