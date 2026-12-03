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

#include <cstdint>

#include "velox/dwio/nimble/encodings/EliasFanoEncoding.h"
#include "velox/dwio/nimble/encodings/views/EncodingView.h"

namespace facebook::nimble {

/// Provides stateless random and contiguous access to Elias-Fano values.
template <typename T>
class EliasFanoEncodingView final : public TypedEncodingView<T> {
 public:
  using physicalType = typename TypedEncodingView<T>::physicalType;

  /// Creates a view over an Elias-Fano encoded stream.
  EliasFanoEncodingView(
      std::string_view data,
      velox::memory::MemoryPool* pool,
      const Encoding::Options& options)
      : TypedEncodingView<T>{data, pool, options},
        useVarintRowCount_{options.useVarintRowCount},
        bufferPool_{options.bufferPool},
        encoding_{*pool, data, {}, options} {
    NIMBLE_CHECK_EQ(this->encodingType_, EncodingType::EliasFano);
  }

  using TypedEncodingView<T>::lowerBound;

  /// Returns the first row whose value is at least `value`.
  uint32_t lowerBound(physicalType value) const {
    return encoding_.lowerBound(value);
  }

 private:
  // Rebinds the encoding, which reads 'data' with the options that it was
  // created with. A binding whose options read the prefix otherwise or take
  // buffers from another pool gets a new view instead.
  bool rebindImpl(std::string_view data) final {
    if (this->options_.useVarintRowCount != useVarintRowCount_ ||
        this->options_.bufferPool != bufferPool_) {
      return false;
    }
    return encoding_.rebind(data, /*stringBufferFactory=*/{});
  }

  T readTypedAt(uint32_t index) const final {
    return encoding_.valueAt(index);
  }

  void readPhysical(uint32_t offset, uint32_t length, physicalType* output)
      const final {
    encoding_.materializeAt(offset, length, output);
  }

  // Needs no order check: the stream ascends as a whole.
  uint32_t typedLowerBound(uint32_t begin, uint32_t end, T value, T& found)
      const final {
    physicalType physicalFound;
    const auto row = encoding_.lowerBound(
        begin, end, static_cast<physicalType>(value), physicalFound);
    if (row < end) {
      found = static_cast<T>(physicalFound);
    }
    return row;
  }

  // Row count format and buffer pool of the options that 'encoding_' reads
  // with.
  const bool useVarintRowCount_;
  velox::BufferPool* const bufferPool_;
  // Owns the parsed list. Random reads reuse a thread-local cursor, preserving
  // safe concurrent and out-of-order access to a shared view.
  EliasFanoEncoding<T> encoding_;
};

} // namespace facebook::nimble
