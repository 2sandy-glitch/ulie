// SPDX-License-Identifier: Apache-2.0
// config.cpp: load_config() (default < file < env < flag) and config_to_json().

#include "ulie/config.h"

#include <charconv>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

#include "config_file.h"
#include "ulie/config_keys.h"
#include "ulie/status.h"

namespace ulie {

namespace {

constexpr std::string_view kEnvPrefix = "ULIE_";
constexpr std::string_view kConfigFileEnv = "ULIE_CONFIG";  // the only ULIE_* var that is no key

// The winning text of each key so far, in table order.
struct Layers {
    std::vector<std::string> values;
    std::vector<ConfigSource> sources;
};

std::string hint(std::string_view nearest, std::string_view prefix = "") {
    if (nearest.empty()) {
        return {};
    }
    return "; did you mean \"" + std::string(prefix) + std::string(nearest) + "\"?";
}

std::string env_hint(std::string_view env) {
    // Turn ULIE_MAX_NUM_SEQ into max-num-seq, then look for the nearest key.
    std::string name;
    for (const char c : env.substr(kEnvPrefix.size())) {
        if (c == '_') {
            name += '-';
        } else {
            name += (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
        }
    }
    const ConfigKeySpec* spec = find_config_key(nearest_config_key(name));
    return spec == nullptr ? std::string{} : hint(spec->env);
}

// Validates `text` for `spec` and records it as the winner from `source`. An env-only key
// (a secret) is refused from a flag or the config file without echoing the value.
Status set_value(Layers& layers, const ConfigKeySpec& spec, std::string_view text,
                 ConfigSource source, std::string_view origin) {
    if (spec.env_only && source != ConfigSource::kEnv) {
        std::string message = std::string(spec.name) + " is a secret and cannot be set from " +
                              std::string(origin) + "; set the environment variable " +
                              std::string(spec.env);
        if (!spec.env_only_hint.empty()) {
            message += " or use " + std::string(spec.env_only_hint);
        }
        return Status::invalid_argument(message);
    }
    const Status s = validate_config_value(spec, text);
    if (!s.ok()) {
        return Status::invalid_argument(std::string(spec.name) + " from " + std::string(origin) +
                                        " " + std::string(s.message()));
    }
    const auto index = static_cast<size_t>(&spec - config_keys().data());
    layers.values[index] = text;
    layers.sources[index] = source;
    return {};
}

Status apply_file(Layers& layers, const std::string& path) {
    ULIE_ASSIGN_OR_RETURN(const std::vector<detail::ConfigFileEntry> entries,
                          detail::read_config_file(path));
    const std::string origin = "config file \"" + path + "\"";
    for (const detail::ConfigFileEntry& entry : entries) {
        const ConfigKeySpec* spec = find_config_key(entry.key);
        if (spec == nullptr) {
            return Status::invalid_argument("unknown key \"" + entry.key + "\" in " + origin +
                                            hint(nearest_config_key(entry.key)));
        }
        ULIE_RETURN_IF_ERROR(set_value(layers, *spec, entry.value, ConfigSource::kFile, origin));
    }
    return {};
}

Status apply_env(Layers& layers, const EnvVars& env) {
    for (const auto& [name, value] : env) {
        if (!name.starts_with(kEnvPrefix) || name == kConfigFileEnv) {
            continue;
        }
        const ConfigKeySpec* spec = find_config_key_by_env(name);
        if (spec == nullptr) {
            return Status::invalid_argument("unknown environment variable " + name +
                                            env_hint(name) +
                                            " (every ULIE_* variable must be a config key)");
        }
        ULIE_RETURN_IF_ERROR(
            set_value(layers, *spec, value, ConfigSource::kEnv, "environment variable " + name));
    }
    return {};
}

Status apply_flags(Layers& layers, const std::vector<ConfigFlag>& flags) {
    for (const ConfigFlag& flag : flags) {
        const ConfigKeySpec* spec = find_config_key(flag.key);
        if (spec == nullptr) {
            return Status::invalid_argument("unknown flag --" + flag.key +
                                            hint(nearest_config_key(flag.key), "--"));
        }
        ULIE_RETURN_IF_ERROR(
            set_value(layers, *spec, flag.value, ConfigSource::kFlag, "flag --" + flag.key));
    }
    return {};
}

std::string config_file_path(const ConfigInputs& inputs) {
    if (!inputs.config_file.empty()) {
        return inputs.config_file;
    }
    for (const auto& [name, value] : inputs.env) {
        if (name == kConfigFileEnv) {
            return value;
        }
    }
    return {};
}

}  // namespace

std::string_view config_source_name(ConfigSource source) noexcept {
    switch (source) {
        case ConfigSource::kDefault:
            return "default";
        case ConfigSource::kFile:
            return "file";
        case ConfigSource::kEnv:
            return "env";
        case ConfigSource::kFlag:
            return "flag";
    }
    return "unknown";
}

const ConfigEntry* Config::entry(std::string_view key) const noexcept {
    for (const ConfigEntry& e : entries) {
        if (e.key == key) {
            return &e;
        }
    }
    return nullptr;
}

Result<Config> load_config(const ConfigInputs& inputs) {
    const std::span<const ConfigKeySpec> keys = config_keys();
    Layers layers;
    layers.values.reserve(keys.size());
    layers.sources.assign(keys.size(), ConfigSource::kDefault);
    for (const ConfigKeySpec& spec : keys) {
        layers.values.emplace_back(spec.default_value);
    }

    Config config;
    config.config_file = config_file_path(inputs);
    if (!config.config_file.empty()) {
        ULIE_RETURN_IF_ERROR(apply_file(layers, config.config_file));
    }
    ULIE_RETURN_IF_ERROR(apply_env(layers, inputs.env));
    ULIE_RETURN_IF_ERROR(apply_flags(layers, inputs.flags));

    for (size_t i = 0; i < keys.size(); ++i) {
        const Status s = keys[i].apply(config, layers.values[i]);
        if (!s.ok()) {
            return Status::invalid_argument(std::string(keys[i].name) + ": " +
                                            std::string(s.message()));
        }
    }
    config.entries.reserve(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        config.entries.push_back({.key = std::string(keys[i].name),
                                  .value = keys[i].render(config),
                                  .source = layers.sources[i]});
    }
    return config;
}

std::string config_to_json(const Config& config) {
    nlohmann::ordered_json keys = nlohmann::ordered_json::object();
    for (const ConfigEntry& entry : config.entries) {
        const ConfigKeySpec* spec = find_config_key(entry.key);
        nlohmann::ordered_json value;
        if (spec != nullptr && spec->type == ConfigValueType::kInt && !spec->secret) {
            int64_t number = 0;
            static_cast<void>(std::from_chars(entry.value.data(),
                                              entry.value.data() + entry.value.size(), number));
            value = number;
        } else {
            value = spec != nullptr ? displayed_config_value(*spec, entry.value)
                                    : std::string_view(entry.value);
        }
        keys[entry.key] = {{"value", value}, {"source", config_source_name(entry.source)}};
    }
    nlohmann::ordered_json root;
    root["config_file"] = config.config_file.empty() ? nlohmann::ordered_json(nullptr)
                                                     : nlohmann::ordered_json(config.config_file);
    root["keys"] = keys;
    return root.dump(2, ' ', false, nlohmann::ordered_json::error_handler_t::replace);
}

}  // namespace ulie
