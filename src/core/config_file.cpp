// SPDX-License-Identifier: Apache-2.0
// config_file.cpp: the TOML config file reader, built on CLI11's ConfigTOML.

#include "config_file.h"

#include <array>
#include <cstddef>
#include <exception>
#include <filesystem>
#include <fstream>
#include <ios>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include <CLI/CLI.hpp>

#include "ulie/status.h"

namespace ulie::detail {

namespace {

// The file schema version this build reads (ADR-0013: `version` key from the first release).
constexpr std::string_view kConfigFileVersion = "1";

std::string_view trim(std::string_view s) noexcept {
    const size_t begin = s.find_first_not_of(" \t\r");
    if (begin == std::string_view::npos) {
        return {};
    }
    return s.substr(begin, s.find_last_not_of(" \t\r") - begin + 1);
}

// CLI11's reader is lenient: a bare word becomes `word = true`. TOML requires `key = value`,
// so check that every content line has an '=' (or is a [table], rejected later with its name).
Status check_lines(std::string_view text, const std::string& where) {
    size_t line_no = 0;
    while (!text.empty()) {
        ++line_no;
        const size_t nl = text.find('\n');
        const std::string_view line = trim(text.substr(0, nl));
        text = nl == std::string_view::npos ? std::string_view{} : text.substr(nl + 1);
        if (line.empty() || line.front() == '#' || line.front() == '[') {
            continue;
        }
        if (line.find('=') == std::string_view::npos) {
            return Status::parse_error(where + " line " + std::to_string(line_no) +
                                       ": expected `key = value`, got \"" + std::string(line) +
                                       "\"");
        }
    }
    return {};
}

Result<std::string> read_text(const std::string& path, const std::string& where) {
    std::error_code ec;
    if (!std::filesystem::exists(path, ec)) {
        return Status::not_found(where + " does not exist");
    }
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return Status::io_error(where + " cannot be opened");
    }
    // Read in blocks with istream::read, not std::istreambuf_iterator: GCC 13 at -O3 inlines the
    // iterator's sbumpc() and reports a false -Wnull-dereference inside libstdc++'s <streambuf>.
    std::string text;
    std::array<char, 4096> block{};
    while (in.read(block.data(), static_cast<std::streamsize>(block.size())) || in.gcount() > 0) {
        text.append(block.data(), static_cast<size_t>(in.gcount()));
    }
    if (in.bad()) {
        return Status::io_error(where + " cannot be read");
    }
    return text;
}

}  // namespace

Result<std::vector<ConfigFileEntry>> read_config_file(std::string_view path_view) {
    const std::string path(path_view);
    const std::string where = "config file \"" + path + "\"";
    ULIE_ASSIGN_OR_RETURN(const std::string text, read_text(path, where));
    ULIE_RETURN_IF_ERROR(check_lines(text, where));

    std::vector<CLI::ConfigItem> items;
    try {  // the parse boundary: no CLI11 exception leaves this function
        std::istringstream stream(text);
        items = CLI::ConfigTOML().from_config(stream);
    } catch (const std::exception& e) {
        return Status::parse_error(where + ": " + e.what());
    }

    std::vector<ConfigFileEntry> entries;
    std::set<std::string> seen;
    for (const CLI::ConfigItem& item : items) {
        if (!item.parents.empty()) {
            return Status::parse_error(where + ": tables are not supported; found [" +
                                       item.parents.front() + "]. Put every key at the top level");
        }
        if (!seen.insert(item.name).second) {
            return Status::parse_error(where + ": key \"" + item.name + "\" is set twice");
        }
        if (item.inputs.size() != 1) {
            return Status::parse_error(where + ": key \"" + item.name +
                                       "\" must have exactly one value, not an array");
        }
        if (item.name == "version") {
            if (item.inputs.front() != kConfigFileVersion) {
                return Status::parse_error(where + ": version " + item.inputs.front() +
                                           " is not supported; this build reads version " +
                                           std::string(kConfigFileVersion));
            }
            continue;
        }
        entries.push_back({.key = item.name, .value = item.inputs.front()});
    }
    return entries;
}

}  // namespace ulie::detail
