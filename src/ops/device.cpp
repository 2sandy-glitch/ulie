// SPDX-License-Identifier: Apache-2.0
// device.cpp: device kind names and the Buffer RAII handle.

#include "device.h"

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
    : device_(other.device_), data_(other.data_), size_(other.size_) {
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
        other.device_ = nullptr;
        other.data_ = nullptr;
        other.size_ = 0;
    }
    return *this;
}

void Buffer::reset() noexcept {
    if (device_ != nullptr && data_ != nullptr) {
        device_->release(data_, size_);
    }
    device_ = nullptr;
    data_ = nullptr;
    size_ = 0;
}

}  // namespace ulie::ops
