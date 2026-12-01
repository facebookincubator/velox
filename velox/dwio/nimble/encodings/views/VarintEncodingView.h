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
#include <span>

#include "velox/dwio/nimble/common/Vector.h"
#include "velox/dwio/nimble/encodings/common/EncodingFactory.h"
#include "velox/dwio/nimble/encodings/views/EncodingView.h"

namespace facebook::nimble {

/// Reads a Varint stream through the default Varint decoder, which only reads
/// forward. With Encoding::Options::cacheEncodingView, the view decodes every
/// value at construction. Otherwise each read decodes up to its row with a new
/// decoder, which skips the preceding values without decoding them.
template <typename T>
class VarintEncodingView final : public TypedEncodingView<T> {
 public:
  using physicalType = typename TypedEncodingView<T>::physicalType;

  VarintEncodingView(const VarintEncodingView&) = delete;
  VarintEncodingView& operator=(const VarintEncodingView&) = delete;
  VarintEncodingView(VarintEncodingView&&) = delete;
  VarintEncodingView& operator=(VarintEncodingView&&) = delete;

  VarintEncodingView(
      std::string_view data,
      velox::memory::MemoryPool* pool,
      const Encoding::Options& options)
      : TypedEncodingView<T>{data, pool, options},
        values_{this->template getVectorBuffer<physicalType>()} {
    NIMBLE_CHECK_EQ(this->encodingType_, EncodingType::Varint);
    bind(data);
  }

  ~VarintEncodingView() override {
    this->releaseVectorBuffer(values_);
  }

 private:
  bool rebindImpl(std::string_view data) final {
    bind(data);
    return true;
  }

  // Checks the payload of 'data', the encoding that the view is created over
  // or rebound to, and decodes every value with cacheEncodingView.
  void bind(std::string_view data) {
    // Decoders read each varint up to its last byte, so a non-empty payload
    // must follow the baseline and end with one.
    NIMBLE_CHECK_FILE_GE(
        data.size(),
        this->dataOffset_ + sizeof(physicalType) +
            (this->rowCount_ > 0 ? 1 : 0),
        "Varint payload is truncated");
    if (this->rowCount_ > 0) {
      NIMBLE_CHECK_FILE_EQ(
          static_cast<uint8_t>(data.back()) & 0x80,
          0,
          "Varint payload is truncated");
    }
    if (!this->options_.cacheEncodingView) {
      values_.clear();
      return;
    }
    auto encoding = createDecoder();
    values_.resize(this->rowCount_);
    encoding->materialize(this->rowCount_, values_.data());
  }

  std::unique_ptr<Encoding> createDecoder() const {
    auto noStringBufferFactory = [](uint32_t) -> void* { return nullptr; };
    auto encoding = EncodingFactory().create(
        *this->pool_, this->data_, noStringBufferFactory, this->options_);
    NIMBLE_CHECK_NOT_NULL(encoding);
    return encoding;
  }

  T readTypedAt(uint32_t index) const final {
    NIMBLE_CHECK_LT(index, this->rowCount_);
    if (!this->options_.cacheEncodingView) {
      physicalType value;
      readPhysical(index, 1, &value);
      return detail::castFromPhysicalType<T>(value);
    }
    return detail::castFromPhysicalType<T>(values_[index]);
  }

  void readPhysical(uint32_t offset, uint32_t length, physicalType* output)
      const final {
    this->checkReadRange(offset, length);
    if (!this->options_.cacheEncodingView) {
      auto encoding = createDecoder();
      encoding->skip(offset);
      encoding->materialize(length, output);
      return;
    }
    std::copy(
        values_.data() + offset, values_.data() + offset + length, output);
  }

  // Without cacheEncodingView, decodes the stream once up to the largest index
  // instead of once per index, which matters for a view read once per row,
  // such as an ALP Dictionary alphabet.
  void readPhysicalAt(std::span<const uint32_t> indices, physicalType* output)
      const final {
    if (indices.empty()) {
      return;
    }
    const auto maxIndex = this->checkReadIndices(indices);
    if (this->options_.cacheEncodingView) {
      for (size_t i{0}; i < indices.size(); ++i) {
        output[i] = values_[indices[i]];
      }
      return;
    }
    if (indices.size() == 1) {
      readPhysical(maxIndex, 1, output);
      return;
    }
    ScopedVector<physicalType> decoded{
        maxIndex + 1, this->pool_, this->options_.bufferPool};
    createDecoder()->materialize(maxIndex + 1, decoded.data());
    for (size_t i{0}; i < indices.size(); ++i) {
      output[i] = decoded[indices[i]];
    }
  }

  // Holds every decoded value. Empty without cacheEncodingView.
  Vector<physicalType> values_;
};

} // namespace facebook::nimble
