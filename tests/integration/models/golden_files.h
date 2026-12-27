// SPDX-License-Identifier: Apache-2.0
// golden_files.h: shared helpers of the golden model tests: JSON and safetensors golden files,
// the Hugging Face cache path of a golden's pinned weights, and the per-tensor tolerance check of
// tests/golden/tolerances.json (max |got - want| <= atol + rtol * max |want|).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "ulie/dtype.h"
#include "ulie/loader.h"

namespace ulie_golden {

namespace fs = std::filesystem;

// The parsed file, or a discarded value when it is missing or not valid JSON.
inline nlohmann::json read_json(const fs::path& path) {
    const std::ifstream in(path, std::ios::binary);
    if (!in) {
        return {};
    }
    std::stringstream buf;
    buf << in.rdbuf();
    return nlohmann::json::parse(buf.str(), nullptr, /*allow_exceptions=*/false);
}

inline std::string env_or_empty(const char* name) {
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)  // getenv: deprecated by MSVC, fine in single-threaded tests
#endif
    const char* v = std::getenv(name);  // NOLINT(concurrency-mt-unsafe): tests are single-threaded
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
    return v != nullptr ? std::string(v) : std::string();
}

// Hugging Face hub cache, resolved like huggingface_hub does.
inline fs::path hf_hub_cache() {
    if (auto v = env_or_empty("HF_HUB_CACHE"); !v.empty()) {
        return v;
    }
    if (auto v = env_or_empty("HF_HOME"); !v.empty()) {
        return fs::path(v) / "hub";
    }
    if (auto v = env_or_empty("XDG_CACHE_HOME"); !v.empty()) {
        return fs::path(v) / "huggingface" / "hub";
    }
    auto home = env_or_empty("HOME");
    if (home.empty()) {
        home = env_or_empty("USERPROFILE");
    }
    return fs::path(home) / ".cache" / "huggingface" / "hub";
}

// Where the weights of a golden manifest's repo at its pinned revision live in the cache.
inline fs::path snapshot_dir(const nlohmann::json& manifest) {
    const auto repo = manifest.at("repo").get<std::string>();
    std::string folder = "models--" + repo;
    for (std::size_t pos = 0; (pos = folder.find('/', pos)) != std::string::npos;) {
        folder.replace(pos, 1, "--");
    }
    return hf_hub_cache() / folder / "snapshots" / manifest.at("revision").get<std::string>();
}

inline bool has_weights(const fs::path& snapshot) {
    return fs::exists(snapshot / "config.json") && fs::exists(snapshot / "model.safetensors");
}

// The model folder a golden was made from. A manifest with config_overrides (T37: a small sliding
// window) needs those config.json keys replaced: `scratch` (created, emptied first) then holds the
// patched config.json and links to the snapshot's other files, and is returned; the caller removes
// it. Without overrides, the snapshot itself.
inline fs::path golden_model_dir(const nlohmann::json& manifest, const fs::path& snapshot,
                                 const fs::path& scratch) {
    if (!manifest.contains("config_overrides")) {
        return snapshot;
    }
    nlohmann::json config = read_json(snapshot / "config.json");
    EXPECT_TRUE(config.is_object()) << snapshot / "config.json";
    config.update(manifest.at("config_overrides"));
    fs::remove_all(scratch);
    fs::create_directories(scratch);
    for (const auto& entry : fs::directory_iterator(snapshot)) {
        if (entry.path().filename() != "config.json") {
            fs::create_symlink(fs::canonical(entry.path()), scratch / entry.path().filename());
        }
    }
    std::ofstream(scratch / "config.json") << config.dump(2);
    return scratch;
}

// One golden tensor, copied out of the safetensors file as float (F32) or int32 (I32).
struct GoldenTensor {
    std::vector<int64_t> shape;
    std::vector<float> f32;
    std::vector<int32_t> i32;
};

// Every tensor of one golden file.
inline std::map<std::string, GoldenTensor> read_golden(const fs::path& file) {
    std::map<std::string, GoldenTensor> out;
    auto src = ulie::loader::WeightSource::open_safetensors(file);
    EXPECT_TRUE(src.ok()) << src.status().to_string();
    if (!src.ok()) {
        return out;
    }
    for (const auto& info : (*src)->tensors()) {
        GoldenTensor t;
        t.shape = info.shape;
        const auto bytes = (*src)->bytes(info);
        if (info.dtype == ulie::DType::kF32) {
            t.f32.resize(bytes.size() / sizeof(float));
            std::memcpy(t.f32.data(), bytes.data(), bytes.size());
        } else if (info.dtype == ulie::DType::kI32) {
            t.i32.resize(bytes.size() / sizeof(int32_t));
            std::memcpy(t.i32.data(), bytes.data(), bytes.size());
        } else {
            ADD_FAILURE() << file << ": unexpected dtype for " << info.name;
        }
        out.emplace(info.name, std::move(t));
    }
    return out;
}

struct Tolerance {
    double rtol = 0.0;
    double atol = 0.0;
};

// The CPU FP32 tolerance of one tensor class ("logits" or "hidden_states") in tolerances.json.
inline Tolerance cpu_tolerance(const nlohmann::json& tolerances, const char* tensor_class) {
    const nlohmann::json& t = tolerances.at("cpu_fp32").at(tensor_class);
    return {.rtol = t.at("rtol").get<double>(), .atol = t.at("atol").get<double>()};
}

// max |got - want| over n values (infinite when a difference is NaN) and the limit it is judged
// against: atol + rtol * max |want|.
struct TensorError {
    double max_abs = 0.0;
    double limit = 0.0;
    double max_golden = 0.0;

    [[nodiscard]] bool within() const { return max_abs <= limit; }
};

inline TensorError tensor_error(const float* got, const float* want, std::size_t n,
                                const Tolerance& tol) {
    TensorError e;
    for (std::size_t i = 0; i < n; ++i) {
        e.max_golden = std::max(e.max_golden, std::fabs(static_cast<double>(want[i])));
        const double d = std::fabs(static_cast<double>(got[i]) - static_cast<double>(want[i]));
        e.max_abs = std::isnan(d) ? HUGE_VAL : std::max(e.max_abs, d);
    }
    e.limit = tol.atol + (tol.rtol * e.max_golden);
    return e;
}

}  // namespace ulie_golden
