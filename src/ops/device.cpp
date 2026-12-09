// SPDX-License-Identifier: Apache-2.0
// device.cpp: device kind names and the Buffer RAII handle.

#include "device.h"

#include <cstddef>
#include <string>
#include <string_view>

namespace ulie::ops {

std::string_view device_kind_name(DeviceKind kind) noexcept {
    switch (kind) {
        case DeviceKind::kCpu:
            return "cpu";
        case DeviceKind::kCuda:
            return "cuda";
        case DeviceKind::kHip:
            return "hip";
    }
    return "unknown";
}

Buffer::~Buffer() {
    reset();
}

Buffer::Buffer(Buffer&& other) noexcept
    : device_(other.device_),
      data_(other.data_),
      size_(other.size_),
      host_pinned_(other.host_pinned_) {
    other.host_pinned_ = false;
    other.device_ = nullptr;
    other.data_ = nullptr;
    other.size_ = 0;
}

Buffer& Buffer::operator=(Buffer&& other) noexcept {
    if (this != &other) {
        reset();
        device_ = other.device_;
        data_ = other.data_;
        size_ = other.size_;
        host_pinned_ = other.host_pinned_;
        other.host_pinned_ = false;
        other.device_ = nullptr;
        other.data_ = nullptr;
        other.size_ = 0;
    }
    return *this;
}

void Buffer::reset() noexcept {
    if (device_ != nullptr && data_ != nullptr) {
        if (host_pinned_) {
            device_->release_host(data_, size_);
        } else {
            device_->release(data_, size_);
        }
    }
    host_pinned_ = false;
    device_ = nullptr;
    data_ = nullptr;
    size_ = 0;
}

namespace {

// OK when [offset, offset + bytes) lies inside `buf`, a device buffer of `device`.
Status check_range(const Device& device, const Buffer& buf, size_t offset, size_t bytes,
                   const void* host, const char* what) {
    if (buf.device() != &device || buf.host_pinned() || buf.empty()) {
        return Status::invalid_argument(device.id() + ": " + what +
                                        " needs a device buffer of this device");
    }
    if (host == nullptr) {
        return Status::invalid_argument(device.id() + ": " + what + " with a null host pointer");
    }
    if (offset > buf.size() || bytes > buf.size() - offset) {
        return Status::out_of_range(device.id() + ": " + what + " of " + std::to_string(bytes) +
                                    " bytes at offset " + std::to_string(offset) +
                                    " passes the end of a " + std::to_string(buf.size()) +
                                    "-byte buffer");
    }
    return {};
}

}  // namespace

Status Device::copy_to_device(Buffer& dst, size_t offset, const void* src, size_t bytes,
                              Stream* stream) {
    if (bytes == 0) {
        return {};
    }
    ULIE_RETURN_IF_ERROR(check_range(*this, dst, offset, bytes, src, "copy_to_device"));
    return copy_in(static_cast<std::byte*>(dst.data()) + offset, src, bytes, stream);
}

Status Device::copy_to_host(void* dst, const Buffer& src, size_t offset, size_t bytes,
                            Stream* stream) {
    if (bytes == 0) {
        return {};
    }
    ULIE_RETURN_IF_ERROR(check_range(*this, src, offset, bytes, dst, "copy_to_host"));
    return copy_out(dst, static_cast<const std::byte*>(src.data()) + offset, bytes, stream);
}

}  // namespace ulie::ops
