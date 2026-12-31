// SPDX-License-Identifier: Apache-2.0
// testkit/golden_check.cpp: golden manifests and the greedy check per prompt.

#include "testkit/golden_check.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <system_error>

#include <nlohmann/json.hpp>

#include "ulie/dtype.h"
#include "ulie/loader.h"

namespace ulie::testkit {

namespace {

using nlohmann::json;
namespace fs = std::filesystem;

json read_json(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return nullptr;
    }
    std::stringstream text;
    text << in.rdbuf();
    return json::parse(text.str(), nullptr, /*allow_exceptions=*/false);
}

// The value of environment variable `name`, or "" when unset. MSVC deprecates getenv (C4996,
// an error under /WX), so it reads a copy with _dupenv_s there.
std::string env(const char* name) {
#if defined(_MSC_VER)
    char* v = nullptr;
    size_t len = 0;
    if (_dupenv_s(&v, &len, name) != 0 || v == nullptr) {
        return {};
    }
    std::string out(v);
    std::free(v);  // NOLINT(cppcoreguidelines-no-malloc): _dupenv_s allocates with malloc
    return out;
#else
    const char* v = std::getenv(name);  // NOLINT(concurrency-mt-unsafe): read at start-up
    return v != nullptr ? std::string(v) : std::string();
#endif
}

// Fills p.topk_ids, p.topk_values and p.k from the prompt's golden file.
Status read_topk(const fs::path& file, GoldenPrompt& p) {
    if (!fs::exists(file)) {
        return Status::not_found("golden file " + file.string() + " is missing");
    }
    auto src = loader::WeightSource::open_safetensors(file);
    if (!src.ok()) {
        return src.status();
    }
    const loader::TensorInfo* ids = (*src)->find("topk_ids");
    const loader::TensorInfo* values = (*src)->find("topk_values");
    if (ids == nullptr || values == nullptr || ids->dtype != DType::kI32 ||
        values->dtype != DType::kF32 || ids->shape.size() != 2 || ids->shape != values->shape ||
        ids->shape[0] != static_cast<int64_t>(p.want.size()) || ids->shape[1] < 1) {
        return Status::parse_error(file.string() + ": no [steps, k] topk_ids (i32) and " +
                                   "topk_values (f32) matching the generated ids");
    }
    const auto id_bytes = (*src)->bytes(*ids);
    const auto value_bytes = (*src)->bytes(*values);
    p.k = static_cast<std::size_t>(ids->shape[1]);
    p.topk_ids.resize(id_bytes.size() / sizeof(int32_t));
    p.topk_values.resize(value_bytes.size() / sizeof(float));
    std::memcpy(p.topk_ids.data(), id_bytes.data(), id_bytes.size());
    std::memcpy(p.topk_values.data(), value_bytes.data(), value_bytes.size());
    return {};
}

}  // namespace

std::size_t GoldenSet::longest() const noexcept {
    std::size_t tokens = 0;
    for (const GoldenPrompt& p : prompts) {
        tokens = std::max(tokens, p.input.size() + p.want.size());
    }
    return tokens;
}

Result<GoldenSet> load_golden(const fs::path& golden) {
    std::error_code ec;
    const fs::path manifest = fs::is_regular_file(golden, ec) ? golden : golden / "manifest.json";
    const fs::path dir = manifest.parent_path();
    const json m = read_json(manifest);
    if (m.is_null()) {
        return Status::not_found("no golden manifest at " + manifest.string());
    }
    if (!m.is_object() || !m.contains("prompts") || !m.contains("repo")) {
        return Status::parse_error(manifest.string() + " is not a golden manifest");
    }
    GoldenSet set;
    try {
        set.model = m.value("model", dir.filename().string());
        set.repo = m.at("repo").get<std::string>();
        set.revision = m.at("revision").get<std::string>();
        set.file = m.value("file", std::string());
        set.sha256 = m.value("sha256", std::string());
        if (set.file.empty() != set.sha256.empty()) {
            return Status::parse_error(manifest.string() +
                                       ": the golden of a GGUF file needs both \"file\" and "
                                       "\"sha256\"");
        }
        set.near_tie = m.at("settings").value("near_tie_gap", 1e-3);
        const json tol = read_json(dir.parent_path() / "tolerances.json");
        if (tol.is_object() && tol.contains("gpu")) {
            const json& gpu = tol.at("gpu");
            set.near_tie = gpu.at("near_tie_gap_abs").get<double>();
            if (gpu.contains("fp32") && gpu.at("fp32").contains("logits")) {
                const json& logits = gpu.at("fp32").at("logits");
                set.gpu_logits = LogitLimit{.rtol = logits.at("rtol").get<double>(),
                                            .atol = logits.at("atol").get<double>()};
            }
        }
        for (const json& p : m.at("prompts")) {
            GoldenPrompt g;
            g.id = p.at("id").get<std::string>();
            g.input = p.at("input_ids").get<std::vector<int32_t>>();
            g.want = p.at("generated_ids").get<std::vector<int32_t>>();
            g.gap = p.at("top2_gaps").get<std::vector<float>>();
            if (g.input.empty() || g.want.empty() || g.gap.size() != g.want.size()) {
                return Status::parse_error("golden prompt " + g.id +
                                           " has empty or mismatched ids");
            }
            if (p.contains("file")) {
                if (Status s = read_topk(dir / p.at("file").get<std::string>(), g); !s.ok()) {
                    return s;
                }
            }
            set.prompts.push_back(std::move(g));
        }
    } catch (const json::exception& e) {
        return Status::parse_error(manifest.string() + ": " + e.what());
    }
    return set;
}

fs::path hf_snapshot(const GoldenSet& set) {
    fs::path hub;
    if (auto v = env("HF_HUB_CACHE"); !v.empty()) {
        hub = v;
    } else if (auto h = env("HF_HOME"); !h.empty()) {
        hub = fs::path(h) / "hub";
    } else if (auto x = env("XDG_CACHE_HOME"); !x.empty()) {
        hub = fs::path(x) / "huggingface" / "hub";
    } else {
        hub = fs::path(env("HOME")) / ".cache" / "huggingface" / "hub";
    }
    // "org/name" is cached as "models--org--name".
    std::string folder = "models--" + set.repo;
    for (std::size_t pos = 0; (pos = folder.find('/', pos)) != std::string::npos;) {
        folder.replace(pos, 1, "--");
    }
    return hub / folder / "snapshots" / set.revision;
}

void run_golden(const GoldenSet& set, std::size_t max_prompts, std::size_t vocab,
                std::size_t block_size, const std::function<Status()>& reset,
                const ForwardFn& forward, const std::string& device, bool allow_near_ties,
                std::vector<Check>& checks) {
    const std::size_t count = std::min(max_prompts, set.prompts.size());
    std::vector<float> logits(vocab);
    for (std::size_t pi = 0; pi < count; ++pi) {
        const GoldenPrompt& p = set.prompts[pi];
        Check check{.name = "golden." + set.model + "." + p.id,
                    .device = device,
                    .status = "pass",
                    .detail = {},
                    .max_error = std::nullopt};
        auto fail = [&](const std::string& why) {
            check.status = "fail";
            check.detail = why;
        };
        if (const Status s = reset(); !s.ok()) {
            fail(s.to_string());
            checks.push_back(check);
            continue;
        }
        const std::size_t total = p.input.size() + p.want.size();
        std::vector<int32_t> blocks((total + block_size - 1) / block_size);
        for (std::size_t b = 0; b < blocks.size(); ++b) {
            blocks[b] = static_cast<int32_t>(b);
        }
        const std::vector<int32_t> indptr{0, static_cast<int32_t>(blocks.size())};
        std::vector<int32_t> ids = p.input;
        std::size_t done = 0;
        std::size_t near_ties = 0;
        std::size_t compared = 0;
        double logit_error = 0.0;
        double golden_max = 0.0;     // largest |golden| top-k logit of the compared steps
        std::size_t worst_step = 0;  // the step of logit_error
        for (std::size_t s = 0; s < p.want.size(); ++s) {
            const std::vector<int32_t> step(ids.begin() + static_cast<std::ptrdiff_t>(done),
                                            ids.end());
            std::vector<int32_t> positions(step.size());
            for (std::size_t i = 0; i < step.size(); ++i) {
                positions[i] = static_cast<int32_t>(done + i);
            }
            const std::vector<int32_t> token_seq(step.size(), 0);
            const std::vector<int32_t> logit_tokens{static_cast<int32_t>(step.size() - 1)};
            const models::cpu::PagedBatch batch{.token_ids = step,
                                                .positions = positions,
                                                .token_seq = token_seq,
                                                .indptr = indptr,
                                                .indices = blocks,
                                                .logit_tokens = logit_tokens};
            if (const Status st = forward(batch, logits); !st.ok()) {
                fail("step " + std::to_string(s) + ": " + st.to_string());
                break;
            }
            done = ids.size();
            for (std::size_t j = 0; j < p.k; ++j) {
                const auto tok = static_cast<std::size_t>(p.topk_ids[(s * p.k) + j]);
                if (tok < logits.size()) {
                    const float want = p.topk_values[(s * p.k) + j];
                    const auto err = static_cast<double>(std::fabs(logits[tok] - want));
                    if (err > logit_error) {
                        logit_error = err;
                        worst_step = s;
                    }
                    golden_max = std::max(golden_max, static_cast<double>(std::fabs(want)));
                }
            }
            const auto top = static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) -
                                                  logits.begin());
            ++compared;
            if (top != p.want[s]) {
                if (allow_near_ties && static_cast<double>(p.gap[s]) < set.near_tie) {
                    ++near_ties;  // the texts differ from here; the rest is not compared
                    break;
                }
                std::ostringstream why;
                why << "step " << s << ": got id " << top << ", " << set.source() << " gives "
                    << p.want[s] << " with a top-2 gap of " << p.gap[s]
                    << (allow_near_ties ? " (not a near-tie)" : " (the CPU rule is exact)");
                fail(why.str());
                break;
            }
            ids.push_back(top);
        }
        std::string logit_note;
        if (p.k > 0 && compared > 0) {
            check.max_error = logit_error;
            if (allow_near_ties && set.gpu_logits.has_value()) {
                const double limit = set.gpu_logits->atol + (set.gpu_logits->rtol * golden_max);
                const double ratio = logit_error / limit;
                std::ostringstream note;
                note << "top-k logit error " << logit_error << " at step " << worst_step << " = "
                     << ratio << " x the GPU FP32 limit " << limit;
                logit_note = note.str();
                if (ratio > 1.0 && check.status == "pass") {
                    fail(logit_note + " (tolerances.json gpu.fp32.logits)");
                }
            }
        }
        if (check.status == "pass") {
            check.detail = std::to_string(compared) + "/" + std::to_string(p.want.size()) +
                           " ids compared, " + std::to_string(near_ties) + " near-tie(s)";
            if (!logit_note.empty()) {
                check.detail += "; " + logit_note;
            }
        }
        checks.push_back(std::move(check));
    }
}

}  // namespace ulie::testkit
