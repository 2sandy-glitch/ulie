// SPDX-License-Identifier: Apache-2.0
// config_test.cpp: the key table, load_config() precedence, sources, errors, TOML and JSON output.

#include "ulie/config.h"

#include <array>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "loader_test_util.h"
#include "ulie/config_keys.h"
#include "ulie/dtype.h"
#include "ulie/log.h"
#include "ulie/status.h"

namespace {

using ulie::Config;
using ulie::ConfigInputs;
using ulie::ConfigSource;
using ulie::ErrorCode;

// A TOML file in its own temp folder, removed when the object goes away. The folder name holds
// the test name and the process id, so two ctest runs on one machine do not share files.
class TempToml {
public:
    explicit TempToml(std::string_view content) : path_(dir_ / "config.toml") {
        std::ofstream out(path_, std::ios::binary | std::ios::trunc);
        out << content;
    }

    [[nodiscard]] std::string path() const { return path_.string(); }

private:
    ulie::loader::testing::TempDir dir_;
    std::filesystem::path path_;
};

// Three distinct valid values per key, for the precedence tests. Every key in the table must
// have a row here, so a new key cannot skip the precedence test.
const std::map<std::string, std::array<std::string, 3>>& sample_values() {
    static const std::map<std::string, std::array<std::string, 3>> samples{
        {"log-level", {"debug", "warn", "error"}},
        {"log-format", {"text", "json", "text"}},
        {"host", {"10.0.0.1", "0.0.0.0", "::1"}},
        {"port", {"8001", "8002", "8003"}},
        {"model", {"/models/a", "/models/b", "/models/c"}},
        {"tokenizer", {"/text/a", "/text/b", "/text/c"}},
        {"dtype", {"f32", "f16", "bf16"}},
        {"cpu-simd", {"scalar", "avx2", "neon"}},
        {"force-impl", {"gemm:blocked", "rms_norm:scalar", "gemm:blas,add:scalar"}},
        {"gpu-weight-dtype", {"f32", "int8", "int4"}},
        {"device", {"cpu", "cuda:0", "hip:1"}},
        {"max-num-seqs", {"1", "2", "3"}},
        {"max-num-batched-tokens", {"100", "200", "300"}},
        {"split-kv-chunk", {"0", "128", "1024"}},
        {"decode-graphs", {"off", "on", "auto"}},
        {"gpu-kv-dtype", {"int8", "f32", "int8"}},
        {"kv-cache-mib", {"64", "512", "4096"}},
        {"chunked-prefill", {"off", "on", "off"}},
        {"prefix-caching", {"off", "on", "off"}},
        {"api-key-file", {"/run/a.key", "/run/b.key", "/run/c.key"}},
        {"api-key", {"key-a", "key-b", "key-c"}},
        {"served-model-name", {"a", "org/b", "c"}},
        {"max-model-len", {"0", "512", "4096"}},
        {"max-body-bytes", {"1024", "65536", "1048576"}},
        {"max-queue", {"0", "4", "128"}},
        {"max-prompt-tokens", {"0", "100", "2000"}},
        {"max-output-tokens", {"0", "50", "1000"}},
        {"max-stop-strings", {"0", "4", "16"}},
        {"max-stop-len", {"1", "32", "1024"}},
        {"max-messages", {"1", "64", "4096"}},
        {"drain-timeout-s", {"0", "5", "120"}},
        {"logprobs", {"off", "on", "off"}},
        {"max-n", {"1", "4", "16"}},
        {"admission-kv-percent", {"0", "100", "800"}},
    };
    return samples;
}

std::string toml_line(std::string_view key, std::string_view value) {
    const ulie::ConfigKeySpec* spec = ulie::find_config_key(key);
    const bool quoted = spec == nullptr || spec->type != ulie::ConfigValueType::kInt;
    return std::string(key) + " = " +
           (quoted ? "\"" + std::string(value) + "\"" : std::string(value)) + "\n";
}

Config load_ok(const ConfigInputs& inputs) {
    ulie::Result<Config> result = ulie::load_config(inputs);
    EXPECT_TRUE(result.ok()) << result.status().to_string();
    return result.ok() ? std::move(result).value() : Config{};
}

ulie::Status load_error(const ConfigInputs& inputs) {
    const ulie::Result<Config> result = ulie::load_config(inputs);
    EXPECT_FALSE(result.ok());
    return result.status();
}

// ---- Key table --------------------------------------------------------------------------------

TEST(ConfigKeys, NamesAreUniqueAndEnvNamesFollowTheRule) {
    std::set<std::string_view> names;
    for (const ulie::ConfigKeySpec& spec : ulie::config_keys()) {
        EXPECT_TRUE(names.insert(spec.name).second) << spec.name;
        std::string expected = "ULIE_";
        for (const char c : spec.name) {
            expected +=
                c == '-' ? '_' : static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
        }
        EXPECT_EQ(spec.env, expected);
        EXPECT_FALSE(spec.help.empty()) << spec.name;
        EXPECT_NE(spec.apply, nullptr) << spec.name;
        EXPECT_NE(spec.render, nullptr) << spec.name;
        EXPECT_TRUE(ulie::validate_config_value(spec, spec.default_value).ok()) << spec.name;
        EXPECT_EQ(ulie::find_config_key(spec.name), &spec);
        EXPECT_EQ(ulie::find_config_key_by_env(spec.env), &spec);
        EXPECT_TRUE(sample_values().contains(std::string(spec.name)))
            << "add sample values for " << spec.name;
    }
}

TEST(ConfigKeys, NearestKeySuggestsCloseNamesOnly) {
    EXPECT_EQ(ulie::nearest_config_key("max-num-seq"), "max-num-seqs");
    EXPECT_EQ(ulie::nearest_config_key("log-levl"), "log-level");
    EXPECT_EQ(ulie::nearest_config_key("completely-different-thing"), "");
}

TEST(ConfigKeys, SecretValuesAreRedactedForDisplay) {
    ulie::ConfigKeySpec spec{};
    spec.name = "fake-secret";
    spec.secret = true;
    EXPECT_EQ(ulie::displayed_config_value(spec, "hunter2"), "<redacted>");
    EXPECT_EQ(ulie::displayed_config_value(spec, ""), "");
    spec.secret = false;
    EXPECT_EQ(ulie::displayed_config_value(spec, "hunter2"), "hunter2");
}

// ---- Defaults and precedence ------------------------------------------------------------------

TEST(LoadConfig, DefaultsComeFromTheTable) {
    const Config config = load_ok({});
    EXPECT_EQ(config.log_level, ulie::LogLevel::kInfo);
    EXPECT_EQ(config.log_format, ulie::LogFormat::kJson);
    EXPECT_EQ(config.host, "127.0.0.1");
    EXPECT_EQ(config.port, 8000);
    EXPECT_EQ(config.model, "");
    EXPECT_EQ(config.tokenizer, "");
    EXPECT_FALSE(config.dtype.has_value());
    EXPECT_EQ(config.max_num_seqs, 64);
    EXPECT_EQ(config.max_num_batched_tokens, 2048);
    EXPECT_EQ(config.api_key_file, "");
    EXPECT_EQ(config.config_file, "");
    ASSERT_EQ(config.entries.size(), ulie::config_keys().size());
    for (const ulie::ConfigEntry& entry : config.entries) {
        EXPECT_EQ(entry.source, ConfigSource::kDefault) << entry.key;
    }
}

// RFC-0009: a GGUF file holds the weights only, so the folder of its text files has its own key.
TEST(LoadConfig, TheTokenizerFolderIsSetApartFromTheModel) {
    const Config config = load_ok(
        {.config_file = "", .env = {{"ULIE_TOKENIZER", "/text"}}, .flags = {{"model", "m.gguf"}}});
    EXPECT_EQ(config.model, "m.gguf");
    EXPECT_EQ(config.tokenizer, "/text");
}

// For every key: file beats default, env beats file, flag beats env, and the source is tracked.
TEST(LoadConfig, PrecedenceDefaultFileEnvFlagForEveryKey) {
    for (const ulie::ConfigKeySpec& spec : ulie::config_keys()) {
        SCOPED_TRACE(std::string(spec.name));
        if (spec.env_only) {
            continue;  // secrets: covered by SecretKeyIsEnvOnly
        }
        const auto& v = sample_values().at(std::string(spec.name));
        const TempToml file(toml_line(spec.name, v[0]));
        const std::string env_name(spec.env);

        ConfigInputs inputs;
        inputs.config_file = file.path();
        Config config = load_ok(inputs);
        ASSERT_NE(config.entry(spec.name), nullptr);
        EXPECT_EQ(config.entry(spec.name)->value, v[0]);
        EXPECT_EQ(config.entry(spec.name)->source, ConfigSource::kFile);

        inputs.env = {{env_name, v[1]}};
        config = load_ok(inputs);
        EXPECT_EQ(config.entry(spec.name)->value, v[1]);
        EXPECT_EQ(config.entry(spec.name)->source, ConfigSource::kEnv);

        inputs.flags = {{std::string(spec.name), v[2]}};
        config = load_ok(inputs);
        EXPECT_EQ(config.entry(spec.name)->value, v[2]);
        EXPECT_EQ(config.entry(spec.name)->source, ConfigSource::kFlag);

        // Flag without env or file, and env without file.
        config = load_ok({.config_file = "", .env = {}, .flags = {{std::string(spec.name), v[2]}}});
        EXPECT_EQ(config.entry(spec.name)->source, ConfigSource::kFlag);
        config = load_ok({.config_file = "", .env = {{env_name, v[1]}}, .flags = {}});
        EXPECT_EQ(config.entry(spec.name)->value, v[1]);
        EXPECT_EQ(config.entry(spec.name)->source, ConfigSource::kEnv);

        // Other keys keep their defaults.
        for (const ulie::ConfigEntry& entry : config.entries) {
            if (entry.key != spec.name) {
                EXPECT_EQ(entry.source, ConfigSource::kDefault) << entry.key;
            }
        }
    }
}

// FR-A35 / NFR-S24: a secret comes from the environment only; a flag or file value is refused
// with a message naming the env var and the file flag, and never echoing the value.
TEST(LoadConfig, SecretKeyIsEnvOnly) {
    const Config config =
        load_ok({.config_file = "", .env = {{"ULIE_API_KEY", "s3cr3t"}}, .flags = {}});
    EXPECT_EQ(config.api_key, "s3cr3t");
    EXPECT_EQ(config.entry("api-key")->source, ConfigSource::kEnv);
    EXPECT_EQ(ulie::config_to_json(config).find("s3cr3t"), std::string::npos);

    const ulie::Status flag =
        load_error({.config_file = "", .env = {}, .flags = {{"api-key", "s3cr3t"}}});
    EXPECT_EQ(flag.code(), ulie::ErrorCode::kInvalidArgument);
    EXPECT_NE(flag.message().find("ULIE_API_KEY"), std::string_view::npos);
    EXPECT_NE(flag.message().find("--api-key-file"), std::string_view::npos);
    EXPECT_EQ(flag.message().find("s3cr3t"), std::string_view::npos);

    const TempToml file("api-key = \"s3cr3t\"\n");
    const ulie::Status from_file = load_error({.config_file = file.path(), .env = {}, .flags = {}});
    EXPECT_NE(from_file.message().find("ULIE_API_KEY"), std::string_view::npos);
    EXPECT_EQ(from_file.message().find("s3cr3t"), std::string_view::npos);
}

TEST(LoadConfig, ServerLimitDefaults) {
    const Config config = load_ok({});
    EXPECT_EQ(config.api_key, "");
    EXPECT_EQ(config.max_body_bytes, 8 << 20);
    EXPECT_EQ(config.max_queue, 0);
    EXPECT_EQ(config.max_stop_strings, 8);
    EXPECT_EQ(config.max_stop_len, 256);
    EXPECT_EQ(config.drain_timeout_s, 30);
}

TEST(LoadConfig, TypedFieldsFollowTheFinalValue) {
    const TempToml file("port = 9000\ndtype = \"f16\"\nlog-level = \"debug\"\n");
    const Config config = load_ok({.config_file = file.path(),
                                   .env = {{"ULIE_DTYPE", "bf16"}, {"ULIE_MAX_NUM_SEQS", "7"}},
                                   .flags = {{"log-level", "error"}, {"log-format", "text"}}});
    EXPECT_EQ(config.port, 9000);
    EXPECT_EQ(config.dtype, ulie::DType::kBF16);
    EXPECT_EQ(config.max_num_seqs, 7);
    EXPECT_EQ(config.log_level, ulie::LogLevel::kError);
    EXPECT_EQ(config.log_format, ulie::LogFormat::kText);
    EXPECT_EQ(config.config_file, file.path());
}

TEST(LoadConfig, LaterFlagWins) {
    const Config config =
        load_ok({.config_file = "", .env = {}, .flags = {{"port", "1"}, {"port", "2"}}});
    EXPECT_EQ(config.port, 2);
}

TEST(LoadConfig, DtypeAutoIsNullopt) {
    const Config config = load_ok({.config_file = "", .env = {}, .flags = {{"dtype", "auto"}}});
    EXPECT_FALSE(config.dtype.has_value());
    EXPECT_EQ(config.entry("dtype")->value, "auto");
}

TEST(LoadConfig, NonUlieEnvVarsAreIgnored) {
    const Config config =
        load_ok({.config_file = "",
                 .env = {{"PATH", "/bin"}, {"ULIEX", "1"}, {"MY_ULIE_PORT", "1"}, {"HOME", ""}},
                 .flags = {}});
    EXPECT_EQ(config.port, 8000);
}

TEST(LoadConfig, UlieConfigEnvNamesTheFileAndFlagOverridesIt) {
    const TempToml env_file("port = 1111\n");
    const TempToml flag_file("port = 2222\n");
    Config config =
        load_ok({.config_file = "", .env = {{"ULIE_CONFIG", env_file.path()}}, .flags = {}});
    EXPECT_EQ(config.port, 1111);
    EXPECT_EQ(config.config_file, env_file.path());
    config = load_ok(
        {.config_file = flag_file.path(), .env = {{"ULIE_CONFIG", env_file.path()}}, .flags = {}});
    EXPECT_EQ(config.port, 2222);
    EXPECT_EQ(config.config_file, flag_file.path());
}

// ---- Unknown keys -----------------------------------------------------------------------------

TEST(LoadConfig, UnknownFileKeyIsRejectedWithItsName) {
    const TempToml file("max-num-seq = 4\n");
    const ulie::Status s = load_error({.config_file = file.path(), .env = {}, .flags = {}});
    EXPECT_EQ(s.code(), ErrorCode::kInvalidArgument);
    EXPECT_NE(s.message().find("max-num-seq"), std::string_view::npos) << s.message();
    EXPECT_NE(s.message().find("did you mean \"max-num-seqs\""), std::string_view::npos)
        << s.message();
    EXPECT_NE(s.message().find(file.path()), std::string_view::npos) << s.message();
}

TEST(LoadConfig, UnknownUlieEnvVarIsRejectedWithItsName) {
    const ulie::Status s =
        load_error({.config_file = "", .env = {{"ULIE_MAX_NUM_SEQ", "4"}}, .flags = {}});
    EXPECT_EQ(s.code(), ErrorCode::kInvalidArgument);
    EXPECT_NE(s.message().find("ULIE_MAX_NUM_SEQ"), std::string_view::npos) << s.message();
    EXPECT_NE(s.message().find("ULIE_MAX_NUM_SEQS"), std::string_view::npos) << s.message();
}

TEST(LoadConfig, UnknownFlagKeyIsRejectedWithItsName) {
    const ulie::Status s =
        load_error({.config_file = "", .env = {}, .flags = {{"max-num-seq", "4"}}});
    EXPECT_EQ(s.code(), ErrorCode::kInvalidArgument);
    EXPECT_NE(s.message().find("--max-num-seq"), std::string_view::npos) << s.message();
}

// ---- Type errors ------------------------------------------------------------------------------

TEST(LoadConfig, TypeErrorsNameKeyAndSource) {
    struct Case {
        ConfigInputs inputs;
        std::vector<std::string> expected;
    };

    const TempToml bad_file("log-level = \"loud\"\n");
    const std::vector<Case> cases = {
        {{.config_file = "", .env = {{"ULIE_PORT", "abc"}}, .flags = {}},
         {"port", "ULIE_PORT", "integer", "abc"}},
        {{.config_file = "", .env = {}, .flags = {{"port", "70000"}}}, {"port", "--port", "65535"}},
        {{.config_file = "", .env = {}, .flags = {{"max-num-seqs", "0"}}},
         {"max-num-seqs", "--max-num-seqs"}},
        {{.config_file = "", .env = {}, .flags = {{"max-num-batched-tokens", "12x"}}},
         {"max-num-batched-tokens", "integer"}},
        {{.config_file = "", .env = {}, .flags = {{"dtype", "i8"}}}, {"dtype", "auto, f32"}},
        {{.config_file = "", .env = {}, .flags = {{"log-format", "xml"}}}, {"log-format", "xml"}},
        {{.config_file = "", .env = {}, .flags = {{"gpu-weight-dtype", "int2"}}},
         {"gpu-weight-dtype", "auto, f32, bf16, f16, int8 or int4", "int2"}},
        {{.config_file = bad_file.path(), .env = {}, .flags = {}},
         {"log-level", "config file", bad_file.path(), "loud"}},
    };
    for (const Case& c : cases) {
        const ulie::Status s = load_error(c.inputs);
        EXPECT_EQ(s.code(), ErrorCode::kInvalidArgument);
        for (const std::string& part : c.expected) {
            EXPECT_NE(s.message().find(part), std::string_view::npos)
                << "missing \"" << part << "\" in: " << s.message();
        }
    }
}

TEST(LoadConfig, BadValueIsAnErrorEvenWhenAHigherLayerOverridesIt) {
    // Strict: a typo in the env layer fails even if a flag sets the same key.
    const ulie::Status s =
        load_error({.config_file = "", .env = {{"ULIE_PORT", "abc"}}, .flags = {{"port", "1"}}});
    EXPECT_NE(s.message().find("ULIE_PORT"), std::string_view::npos) << s.message();
}

// ---- Config file ------------------------------------------------------------------------------

TEST(LoadConfig, MissingConfigFileIsNotFound) {
    const ulie::loader::testing::TempDir dir;
    const std::string path = (dir / "no_such_config.toml").string();
    const ulie::Status s = load_error({.config_file = path, .env = {}, .flags = {}});
    EXPECT_EQ(s.code(), ErrorCode::kNotFound);
    EXPECT_NE(s.message().find(path), std::string_view::npos) << s.message();
}

TEST(LoadConfig, TomlFileWithEveryKeyType) {
    const TempToml file(
        "# ULIE config\n"
        "version = 1\n"
        "log-level = \"warn\"      # enum\n"
        "log-format = 'text'\n"
        "host = \"0.0.0.0\"        # string\n"
        "port = 8080              # int\n"
        "model = \"/models/qwen3 0.6b\"  # path with a space\n"
        "tokenizer = \"/models/text\"\n"
        "dtype = \"bf16\"\n"
        "cpu-simd = \"scalar\"\n"
        "force-impl = \"gemm:blocked\"\n"
        "max-num-seqs = 16\n"
        "max-num-batched-tokens = 4096\n"
        "api-key-file = \"/run/secrets/ulie.key\"\n"
        "served-model-name = \"org/name\"\n"
        "max-model-len = 2048\n"
        "max-body-bytes = 65536\n"
        "max-queue = 8\n"
        "max-prompt-tokens = 1000\n"
        "max-output-tokens = 500\n"
        "max-stop-strings = 4\n"
        "max-stop-len = 64\n"
        "max-messages = 100\n"
        "drain-timeout-s = 10\n"
        "logprobs = \"off\"\n"
        "max-n = 2\n"
        "admission-kv-percent = 150\n"
        "kv-cache-mib = 512\n"
        "device = \"cuda:1\"\n"
        "gpu-weight-dtype = \"f16\"\n"
        "split-kv-chunk = 64\n"
        "decode-graphs = \"off\"\n"
        "gpu-kv-dtype = \"int8\"\n"
        "chunked-prefill = \"off\"\n"
        "prefix-caching = \"off\"\n"
        "\n");
    const Config config = load_ok({.config_file = file.path(), .env = {}, .flags = {}});
    EXPECT_EQ(config.log_level, ulie::LogLevel::kWarn);
    EXPECT_EQ(config.log_format, ulie::LogFormat::kText);
    EXPECT_EQ(config.host, "0.0.0.0");
    EXPECT_EQ(config.port, 8080);
    EXPECT_EQ(config.model, "/models/qwen3 0.6b");
    EXPECT_EQ(config.tokenizer, "/models/text");
    EXPECT_EQ(config.dtype, ulie::DType::kBF16);
    EXPECT_EQ(config.cpu_simd, "scalar");
    EXPECT_EQ(config.force_impl, "gemm:blocked");
    EXPECT_EQ(config.gpu_weight_dtype, "f16");
    EXPECT_EQ(config.split_kv_chunk, 64);
    EXPECT_EQ(config.decode_graphs, "off");
    EXPECT_EQ(config.gpu_kv_dtype, "int8");
    EXPECT_EQ(config.max_num_seqs, 16);
    EXPECT_EQ(config.max_num_batched_tokens, 4096);
    EXPECT_EQ(config.api_key_file, "/run/secrets/ulie.key");
    EXPECT_EQ(config.served_model_name, "org/name");
    EXPECT_EQ(config.max_model_len, 2048);
    EXPECT_EQ(config.max_body_bytes, 65536);
    EXPECT_EQ(config.max_queue, 8);
    EXPECT_EQ(config.max_prompt_tokens, 1000);
    EXPECT_EQ(config.max_output_tokens, 500);
    EXPECT_EQ(config.max_stop_strings, 4);
    EXPECT_EQ(config.max_stop_len, 64);
    EXPECT_EQ(config.max_messages, 100);
    EXPECT_EQ(config.drain_timeout_s, 10);
    EXPECT_EQ(config.kv_cache_mib, 512);
    EXPECT_EQ(config.device, "cuda:1");
    EXPECT_FALSE(config.chunked_prefill);
    EXPECT_FALSE(config.prefix_caching);
    EXPECT_FALSE(config.logprobs);
    EXPECT_EQ(config.max_n, 2);
    EXPECT_EQ(config.admission_kv_percent, 150);
    // Every key except the env-only secret can come from the file.
    for (const ulie::ConfigEntry& entry : config.entries) {
        const ulie::ConfigKeySpec* spec = ulie::find_config_key(entry.key);
        ASSERT_NE(spec, nullptr);
        EXPECT_EQ(entry.source, spec->env_only ? ConfigSource::kDefault : ConfigSource::kFile)
            << entry.key;
    }
}

TEST(LoadConfig, EmptyTomlFileGivesDefaults) {
    const TempToml file("# nothing here\n");
    const Config config = load_ok({.config_file = file.path(), .env = {}, .flags = {}});
    EXPECT_EQ(config.port, 8000);
    EXPECT_EQ(config.entry("port")->source, ConfigSource::kDefault);
}

TEST(LoadConfig, BadTomlShapesAreRejected) {
    struct Case {
        std::string content;
        ErrorCode code;
        std::string expected;
    };

    const std::vector<Case> cases = {
        {"[serve]\nport = 1\n", ErrorCode::kParseError, "serve"},
        {"port = [1, 2]\n", ErrorCode::kParseError, "port"},
        {"port = 1\nport = 2\n", ErrorCode::kParseError, "port"},
        {"version = 2\n", ErrorCode::kParseError, "version"},
        {"host\n", ErrorCode::kParseError, "host"},
    };
    for (const Case& c : cases) {
        const TempToml file(c.content);
        const ulie::Status s = load_error({.config_file = file.path(), .env = {}, .flags = {}});
        EXPECT_EQ(s.code(), c.code) << c.content << " -> " << s.to_string();
        EXPECT_NE(s.message().find(c.expected), std::string_view::npos)
            << c.content << " -> " << s.message();
    }
}

// ---- JSON output ------------------------------------------------------------------------------

TEST(ConfigToJson, ShowsValueAndSourcePerKey) {
    const TempToml file("host = \"0.0.0.0\"\n");
    const Config config = load_ok(
        {.config_file = file.path(), .env = {{"ULIE_PORT", "9001"}}, .flags = {{"dtype", "f16"}}});
    // ordered_json keeps the printed key order, so the order check below is meaningful.
    const nlohmann::ordered_json j = nlohmann::ordered_json::parse(ulie::config_to_json(config));
    EXPECT_EQ(j.at("config_file"), file.path());
    const nlohmann::ordered_json& keys = j.at("keys");
    ASSERT_EQ(keys.size(), ulie::config_keys().size());
    EXPECT_EQ(keys.at("host").at("value"), "0.0.0.0");
    EXPECT_EQ(keys.at("host").at("source"), "file");
    EXPECT_EQ(keys.at("port").at("value"), 9001);  // a JSON number
    EXPECT_EQ(keys.at("port").at("source"), "env");
    EXPECT_EQ(keys.at("dtype").at("value"), "f16");
    EXPECT_EQ(keys.at("dtype").at("source"), "flag");
    EXPECT_EQ(keys.at("log-level").at("value"), "info");
    EXPECT_EQ(keys.at("log-level").at("source"), "default");
    // Keys appear in table order.
    size_t i = 0;
    for (const auto& [name, value] : keys.items()) {
        EXPECT_EQ(name, ulie::config_keys()[i++].name);
    }
}

TEST(ConfigToJson, NoConfigFileIsNull) {
    const nlohmann::json j = nlohmann::json::parse(ulie::config_to_json(load_ok({})));
    EXPECT_TRUE(j.at("config_file").is_null());
}

TEST(ConfigSourceName, AllNames) {
    EXPECT_EQ(ulie::config_source_name(ConfigSource::kDefault), "default");
    EXPECT_EQ(ulie::config_source_name(ConfigSource::kFile), "file");
    EXPECT_EQ(ulie::config_source_name(ConfigSource::kEnv), "env");
    EXPECT_EQ(ulie::config_source_name(ConfigSource::kFlag), "flag");
}

}  // namespace
