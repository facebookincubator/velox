/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#pragma once

#include <algorithm>
#include <functional>
#include <span>
#include <string_view>

#include "velox/dwio/nimble/encodings/common/EncodingPrimitives.h"
#include "velox/dwio/nimble/encodings/views/EncodingView.h"

namespace facebook::nimble {

template <typename T>
class ConstantEncodingView final : public TypedEncodingView<T> {
 public:
  using physicalType = typename TypedEncodingView<T>::physicalType;

  ConstantEncodingView(
      std::string_view data,
      velox::memory::MemoryPool* pool,
      const Encoding::Options& options)
      : TypedEncodingView<T>{data, pool, options} {
    NIMBLE_CHECK_EQ(this->encodingType_, EncodingType::Constant);
    bind(data);
  }

 private:
  bool rebindImpl(std::string_view data) final {
    bind(data);
    return true;
  }

  // Reads the value of 'data', the encoding that the view is created over or
  // rebound to.
  void bind(std::string_view data) {
    const char* pos = data.data() + this->dataOffset_;
    value_ = encoding::read<physicalType>(pos);
  }

  // Passes the input string buffer, which a string value points into, or
  // copies the value once when the view has no input string buffer. Passes
  // nothing for an empty value.
  void addStrings(
      const std::function<void(velox::BufferPtr)>& addStringBuffer,
      std::span<std::string_view> values) const final {
    if (!values.empty() && !values.front().empty()) {
      this->addInputStrings(addStringBuffer, values);
    }
  }

  T readTypedAt(uint32_t index) const final {
    NIMBLE_CHECK_LT(index, this->rowCount_);
    return detail::castFromPhysicalType<T>(value_);
  }

  void readPhysical(uint32_t offset, uint32_t length, physicalType* output)
      const final {
    this->checkReadRange(offset, length);
    std::fill(output, output + length, value_);
  }

  physicalType value_{};
};

} // namespace facebook::nimble
