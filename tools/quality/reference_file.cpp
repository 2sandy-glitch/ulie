// SPDX-License-Identifier: Apache-2.0
// reference_file.cpp: writes and checks reference files.

#include "reference_file.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <ios>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "ulie/dtype.h"
#include "ulie/loader.h"
#include "ulie/status.h"

namespace ulie::quality {

namespace {

using nlohmann::json;

// The rows are written before their number is known, so the header gets a fixed place at the start
// and is filled in last. The spaces after it are legal JSON.
constexpr std::size_t kHeaderBytes = 4096 - sizeof(uint64_t);
constexpr std::size_t kKeptBytes = 2 * sizeof(int32_t);  // a kept token: its id and logprob bits
constexpr std::size_t kDigestBytes = 64;

struct Section {
    std::string_view name;
    std::string_view dtype;
    json shape;
    std::span<const std::byte> bytes;
};

template <typename T>
Result<std::vector<T>> read_vector(const loader::WeightSource& file, std::string_view name,
                                   DType dtype, std::size_t n) {
    const loader::TensorInfo* t = file.find(name);
    if (t == nullptr || t->dtype != dtype || t->nbytes != n * sizeof(T)) {
        return Status::parse_error("no " + std::string(name) + " with " + std::to_string(n) +
                                   " values of type " + std::string(dtype_name(dtype)));
    }
    std::vector<T> out(n);
    if (n > 0) {
        std::memcpy(out.data(), file.bytes(*t).data(), t->nbytes);
    }
    return out;
}

Result<std::string> read_text(const loader::WeightSource& file, std::string_view name) {
    const loader::TensorInfo* t = file.find(name);
    if (t == nullptr || t->dtype != DType::kI8) {
        return Status::parse_error("no " + std::string(name) + " section");
    }
    const auto bytes = file.bytes(*t);
    return std::string(reinterpret_cast<const char*>(bytes.data()), bytes.size());
}

// The digest of every section's bytes in file order, up to the digest itself.
std::string digest(const loader::WeightSource& file) {
    std::vector<const loader::TensorInfo*> order;
    for (const loader::TensorInfo& t : file.tensors()) {
        if (t.name != "sha256") {
            order.push_back(&t);
        }
    }
    std::ranges::sort(order, {}, &loader::TensorInfo::offset);
    loader::detail::Sha256 sha;
    for (const loader::TensorInfo* t : order) {
        sha.update(file.bytes(*t));
    }
    return loader::detail::Sha256::to_hex(sha.finish());
}

}  // namespace

Status check_plan(const ChunkPlan& plan) {
    if (plan.vocab < 2 || plan.first_scored < 1 || plan.first_scored >= plan.chunk_tokens) {
        return Status::invalid_argument(
            "the first scored token must be between 1 and the chunk length - 1");
    }
    if (plan.tokens.empty() || plan.tokens.size() % plan.chunk_tokens != 0) {
        return Status::invalid_argument("the tokens are not a whole number of chunks");
    }
    for (const int32_t id : plan.tokens) {
        if (id < 0 || std::cmp_greater_equal(id, plan.vocab)) {
            return Status::invalid_argument("token id " + std::to_string(id) +
                                            " is outside the vocabulary of " +
                                            std::to_string(plan.vocab));
        }
    }
    return {};
}

Result<ReferenceWriter> ReferenceWriter::create(const std::filesystem::path& path) {
    ReferenceWriter w;
    w.path_ = path;
    w.tmp_ = path;
    w.tmp_ += ".tmp";
    w.out_.open(w.tmp_, std::ios::binary | std::ios::trunc);
    const std::string space(kHeaderBytes + sizeof(uint64_t), ' ');
    if (!w.out_.write(space.data(), static_cast<std::streamsize>(space.size()))) {
        return Status::io_error("cannot write " + w.tmp_.string());
    }
    return w;
}

ReferenceWriter::~ReferenceWriter() {
    if (out_.is_open()) {  // not finished, and not moved away
        out_.close();
        std::error_code ec;
        std::filesystem::remove(tmp_, ec);
    }
}

void ReferenceWriter::put(std::span<const std::byte> bytes) {
    sha_.update(bytes);
    out_.write(reinterpret_cast<const char*>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));
}

Status ReferenceWriter::add(const HeadRow& row, const RowFacts& facts) {
    std::vector<int32_t> kept(row.ids.size() * 2);
    for (std::size_t i = 0; i < row.ids.size(); ++i) {
        kept[2 * i] = row.ids[i];
        kept[(2 * i) + 1] = std::bit_cast<int32_t>(row.logprobs[i]);
    }
    put(std::as_bytes(std::span(kept)));
    if (!out_) {
        return Status::io_error("cannot write " + tmp_.string() + " (is the disk full?)");
    }
    kept_ += row.ids.size();
    row_len_.push_back(static_cast<int32_t>(row.ids.size()));
    rest_.push_back(row.rest);
    top1_.push_back(facts.top1);
    top2_gap_.push_back(facts.top2_gap);
    next_logprob_.push_back(facts.next_logprob);
    return {};
}

Status ReferenceWriter::finish(const ChunkPlan& plan, const json& about) {
    ULIE_RETURN_IF_ERROR(check_plan(plan));
    const std::size_t n = row_len_.size();
    if (n != plan.positions()) {
        return Status::invalid_argument("the reference has " + std::to_string(n) +
                                        " positions, its chunks need " +
                                        std::to_string(plan.positions()));
    }
    json all = about;
    all["format"] = kReferenceFormat;
    all["vocab"] = plan.vocab;
    all["chunk_tokens"] = plan.chunk_tokens;
    all["first_scored"] = plan.first_scored;
    const std::string text = all.dump();
    const auto of = [](const auto& v) {
        return std::as_bytes(std::span(v));
    };
    std::vector<Section> sections{
        {"row_len", "I32", {n}, of(row_len_)},
        {"rest", "F32", {n}, of(rest_)},
        {"top1", "I32", {n}, of(top1_)},
        {"top2_gap", "F32", {n}, of(top2_gap_)},
        {"next_logprob", "F32", {n}, of(next_logprob_)},
        {"tokens", "I32", {plan.chunks(), plan.chunk_tokens}, of(plan.tokens)},
        {"about", "I8", {text.size()}, of(text)}};
    std::size_t at = kept_ * kKeptBytes;
    json header;
    header["rows"] = {{"dtype", "I32"}, {"shape", {kept_, 2}}, {"data_offsets", {0, at}}};
    const auto place = [&](const Section& s) {
        header[std::string(s.name)] = {
            {"dtype", s.dtype}, {"shape", s.shape}, {"data_offsets", {at, at + s.bytes.size()}}};
        at += s.bytes.size();
        put(s.bytes);
    };
    for (const Section& s : sections) {
        place(s);
    }
    const std::string sum = loader::detail::Sha256::to_hex(sha_.finish());
    place({"sha256", "I8", {kDigestBytes}, of(sum)});

    const std::string head = header.dump();  // about 600 bytes
    const uint64_t length = kHeaderBytes;
    out_.seekp(0);
    out_.write(reinterpret_cast<const char*>(&length), sizeof(length));
    out_.write(head.data(), static_cast<std::streamsize>(head.size()));
    out_.close();
    std::error_code ec;
    if (out_.good()) {
        std::filesystem::rename(tmp_, path_, ec);
    }
    if (!out_.good() || ec) {
        std::error_code ignored;
        std::filesystem::remove(tmp_, ignored);
        return Status::io_error("cannot write " + path_.string());
    }
    return {};
}

Result<ReferenceFile> ReferenceFile::open(const std::filesystem::path& path) {
    const auto bad = [&path](std::string_view why) {
        return Status::parse_error(path.string() +
                                   " is not a usable reference file: " + std::string(why));
    };
    ReferenceFile f;
    ULIE_ASSIGN_OR_RETURN(f.file_, loader::WeightSource::open_safetensors(path));
    const loader::WeightSource& file = *f.file_;
    const Result<std::string> stored = read_text(file, "sha256");
    const Result<std::string> text = read_text(file, "about");
    if (!stored.ok() || !text.ok()) {
        return bad("its sections are missing");
    }
    f.sha256_ = digest(file);
    if (f.sha256_ != *stored) {
        return bad("its contents do not match its digest; make it again");
    }
    f.about_ = json::parse(*text, nullptr, /*allow_exceptions=*/false);
    try {
        const int format = f.about_.at("format").get<int>();
        if (format != kReferenceFormat) {
            return bad("format " + std::to_string(format) + ", this program reads format " +
                       std::to_string(kReferenceFormat));
        }
        f.plan_.vocab = f.about_.at("vocab").get<std::size_t>();
        f.plan_.chunk_tokens = f.about_.at("chunk_tokens").get<std::size_t>();
        f.plan_.first_scored = f.about_.at("first_scored").get<std::size_t>();
    } catch (const json::exception& e) {
        return bad(e.what());
    }
    const loader::TensorInfo* tokens = file.find("tokens");
    const loader::TensorInfo* rows = file.find("rows");
    if (tokens == nullptr || rows == nullptr) {
        return bad("its sections are missing");
    }
    // Reads the sections and checks every number a later step uses as an index or a size.
    const auto fill = [&]() -> Status {
        ULIE_ASSIGN_OR_RETURN(
            f.plan_.tokens,
            read_vector<int32_t>(file, "tokens", DType::kI32, tokens->nbytes / sizeof(int32_t)));
        ULIE_RETURN_IF_ERROR(check_plan(f.plan_));
        const std::size_t n = f.plan_.positions();
        ULIE_ASSIGN_OR_RETURN(const std::vector<int32_t> row_len,
                              read_vector<int32_t>(file, "row_len", DType::kI32, n));
        ULIE_ASSIGN_OR_RETURN(f.rest_, read_vector<float>(file, "rest", DType::kF32, n));
        ULIE_ASSIGN_OR_RETURN(f.top1_, read_vector<int32_t>(file, "top1", DType::kI32, n));
        ULIE_ASSIGN_OR_RETURN(f.top2_gap_, read_vector<float>(file, "top2_gap", DType::kF32, n));
        ULIE_ASSIGN_OR_RETURN(f.next_logprob_,
                              read_vector<float>(file, "next_logprob", DType::kF32, n));
        f.row_begin_.push_back(0);
        for (const int32_t len : row_len) {
            if (len < 1 || std::cmp_greater(len, f.plan_.vocab)) {
                return Status::parse_error("a row has a bad length");
            }
            f.row_begin_.push_back(f.row_begin_.back() + static_cast<std::size_t>(len));
        }
        f.rows_ = file.bytes(*rows);
        if (rows->dtype != DType::kI32 || f.rows_.size() != f.row_begin_.back() * kKeptBytes) {
            return Status::parse_error("the rows do not have the size their lengths add up to");
        }
        for (std::size_t p = 0; p < n; ++p) {
            const HeadRow row = f.row(p);
            int32_t last = -1;
            for (std::size_t i = 0; i < row.ids.size(); ++i) {
                if (row.ids[i] <= last || std::cmp_greater_equal(row.ids[i], f.plan_.vocab) ||
                    !std::isfinite(row.logprobs[i])) {
                    return Status::parse_error("position " + std::to_string(p) +
                                               " has a bad token");
                }
                last = row.ids[i];
            }
        }
        return {};
    };
    if (const Status s = fill(); !s.ok()) {
        return bad(s.message());
    }
    file.release(*rows);
    return f;
}

HeadRow ReferenceFile::row(std::size_t position) const {
    const std::size_t begin = row_begin_[position];
    const std::size_t n = row_begin_[position + 1] - begin;
    std::vector<int32_t> kept(n * 2);
    std::memcpy(kept.data(), rows_.data() + (begin * kKeptBytes), n * kKeptBytes);
    HeadRow row{
        .ids = std::vector<int32_t>(n), .logprobs = std::vector<float>(n), .rest = rest_[position]};
    for (std::size_t i = 0; i < n; ++i) {
        row.ids[i] = kept[2 * i];
        row.logprobs[i] = std::bit_cast<float>(kept[(2 * i) + 1]);
    }
    return row;
}

}  // namespace ulie::quality
