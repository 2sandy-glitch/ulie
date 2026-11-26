// safetensors.h: minimal host-only safetensors reader + writer (no deps, no CUDA/HIP).
// Format: 8-byte little-endian header length N, then N bytes of JSON, then raw tensor bytes.
// JSON: {"name": {"dtype": "F16", "shape": [896], "data_offsets": [begin, end]}, "__metadata__": {...}}
// Offsets are relative to the end of the header. Throwaway spike code: enough JSON for this format only.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "half_host.h"

struct StTensor {
  std::string dtype;            // "F32", "F16", "BF16", ...
  std::vector<int64_t> shape;
  uint64_t begin = 0, end = 0;  // byte offsets into the data section
};

struct StFile {
  std::map<std::string, StTensor> tensors;
  std::vector<uint8_t> data;  // whole data section (fine for a spike; a real loader mmaps)

  int64_t numel(const std::string& name) const {
    int64_t n = 1;
    for (int64_t d : at(name).shape) n *= d;
    return n;
  }
  const StTensor& at(const std::string& name) const {
    auto it = tensors.find(name);
    if (it == tensors.end()) throw std::runtime_error("safetensors: no tensor '" + name + "'");
    return it->second;
  }
  // Any of F32 / F16 / BF16 -> float.
  std::vector<float> to_f32(const std::string& name) const {
    const StTensor& t = at(name);
    const int64_t n = numel(name);
    const uint8_t* p = data.data() + t.begin;
    std::vector<float> out((size_t)n);
    const uint64_t esz = t.dtype == "F32" ? 4 : 2;
    if (t.dtype != "F32" && t.dtype != "F16" && t.dtype != "BF16")
      throw std::runtime_error("safetensors: unsupported dtype " + t.dtype);
    if (t.end - t.begin != (uint64_t)n * esz || t.end > data.size())
      throw std::runtime_error("safetensors: bad offsets for " + name);
    for (int64_t i = 0; i < n; ++i) {
      if (t.dtype == "F32") { std::memcpy(&out[i], p + 4 * i, 4); }
      else {
        uint16_t h; std::memcpy(&h, p + 2 * i, 2);
        out[i] = t.dtype == "F16" ? half_bits_to_float(h) : bf16_bits_to_float(h);
      }
    }
    return out;
  }
};

namespace st_detail {
struct Json {
  const char* s; size_t i = 0, n;
  void ws() { while (i < n && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i; }
  void expect(char c) {
    ws();
    if (i >= n || s[i] != c) throw std::runtime_error(std::string("safetensors JSON: expected ") + c);
    ++i;
  }
  bool peek(char c) { ws(); return i < n && s[i] == c; }
  std::string str() {
    expect('"');
    std::string r;
    while (i < n && s[i] != '"') {
      if (s[i] == '\\' && i + 1 < n) { r += s[i + 1]; i += 2; }  // good enough for tensor names
      else r += s[i++];
    }
    expect('"');
    return r;
  }
  int64_t integer() {
    ws();
    size_t j = i;
    if (i < n && s[i] == '-') ++i;
    while (i < n && s[i] >= '0' && s[i] <= '9') ++i;
    if (j == i) throw std::runtime_error("safetensors JSON: expected integer");
    return std::stoll(std::string(s + j, i - j));
  }
  std::vector<int64_t> int_array() {
    std::vector<int64_t> r;
    expect('[');
    if (peek(']')) { ++i; return r; }
    for (;;) { r.push_back(integer()); if (peek(',')) { ++i; continue; } expect(']'); return r; }
  }
  void skip_value() {  // for __metadata__ (object of strings)
    ws();
    if (peek('"')) { str(); return; }
    if (peek('{')) {
      ++i;
      if (peek('}')) { ++i; return; }
      for (;;) { str(); expect(':'); skip_value(); if (peek(',')) { ++i; continue; } expect('}'); return; }
    }
    if (peek('[')) {
      ++i;
      if (peek(']')) { ++i; return; }
      for (;;) { skip_value(); if (peek(',')) { ++i; continue; } expect(']'); return; }
    }
    while (i < n && s[i] != ',' && s[i] != '}' && s[i] != ']') ++i;  // number / true / false / null
  }
};
}  // namespace st_detail

inline StFile st_load(const std::string& path) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) throw std::runtime_error("safetensors: cannot open " + path);
  uint8_t len8[8];
  if (std::fread(len8, 1, 8, f) != 8) { std::fclose(f); throw std::runtime_error("safetensors: short file"); }
  uint64_t hlen = 0;
  for (int b = 7; b >= 0; --b) hlen = (hlen << 8) | len8[b];
  if (hlen > (100u << 20)) { std::fclose(f); throw std::runtime_error("safetensors: header too large"); }
  std::string hdr(hlen, '\0');
  if (std::fread(&hdr[0], 1, hlen, f) != hlen) { std::fclose(f); throw std::runtime_error("safetensors: short header"); }
  StFile out;
  std::fseek(f, 0, SEEK_END);
  const long total = std::ftell(f);
  std::fseek(f, (long)(8 + hlen), SEEK_SET);
  out.data.resize((size_t)(total - 8 - (long)hlen));
  if (!out.data.empty() && std::fread(out.data.data(), 1, out.data.size(), f) != out.data.size()) {
    std::fclose(f); throw std::runtime_error("safetensors: short data");
  }
  std::fclose(f);

  st_detail::Json j{hdr.data(), 0, hdr.size()};
  j.expect('{');
  if (j.peek('}')) return out;
  for (;;) {
    const std::string name = j.str();
    j.expect(':');
    if (name == "__metadata__") { j.skip_value(); }
    else {
      StTensor t;
      j.expect('{');
      for (;;) {
        const std::string key = j.str();
        j.expect(':');
        if (key == "dtype") t.dtype = j.str();
        else if (key == "shape") t.shape = j.int_array();
        else if (key == "data_offsets") {
          auto o = j.int_array();
          if (o.size() != 2) throw std::runtime_error("safetensors: bad data_offsets");
          t.begin = (uint64_t)o[0]; t.end = (uint64_t)o[1];
        } else j.skip_value();
        if (j.peek(',')) { ++j.i; continue; }
        j.expect('}');
        break;
      }
      out.tensors[name] = t;
    }
    if (j.peek(',')) { ++j.i; continue; }
    j.expect('}');
    break;
  }
  return out;
}

// Writer for the test fixture. Tensors are F16 (raw half bits) or F32.
struct StOut { std::string name, dtype; std::vector<int64_t> shape; std::vector<uint8_t> bytes; };

inline void st_save(const std::string& path, const std::vector<StOut>& ts) {
  std::string hdr = "{\"__metadata__\":{\"format\":\"pt\"}";
  uint64_t off = 0;
  for (const auto& t : ts) {
    hdr += ",\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
    for (size_t k = 0; k < t.shape.size(); ++k) hdr += (k ? "," : "") + std::to_string(t.shape[k]);
    hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + t.bytes.size()) + "]}";
    off += t.bytes.size();
  }
  hdr += "}";
  while (hdr.size() % 8) hdr += ' ';  // spec: pad header with spaces to 8-byte alignment
  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) throw std::runtime_error("safetensors: cannot write " + path);
  uint8_t len8[8];
  for (int b = 0; b < 8; ++b) len8[b] = (uint8_t)((uint64_t)hdr.size() >> (8 * b));
  std::fwrite(len8, 1, 8, f);
  std::fwrite(hdr.data(), 1, hdr.size(), f);
  for (const auto& t : ts) std::fwrite(t.bytes.data(), 1, t.bytes.size(), f);
  std::fclose(f);
}

inline std::vector<uint8_t> f16_bytes(const std::vector<uint16_t>& h) {
  std::vector<uint8_t> b(h.size() * 2);
  std::memcpy(b.data(), h.data(), b.size());
  return b;
}
