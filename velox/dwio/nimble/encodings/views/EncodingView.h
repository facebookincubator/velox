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
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <span>
#include <string_view>
#include <type_traits>
#include <vector>

#include "velox/buffer/Buffer.h"
#include "velox/common/memory/Memory.h"
#include "velox/dwio/nimble/common/Exceptions.h"
#include "velox/dwio/nimble/common/RowRange.h"
#include "velox/dwio/nimble/common/Types.h"
#include "velox/dwio/nimble/common/Vector.h"
#include "velox/dwio/nimble/compression/Compression.h"
#include "velox/dwio/nimble/encodings/common/Encoding.h"
#include "velox/dwio/nimble/encodings/common/EncodingPrefix.h"
#include "velox/dwio/nimble/encodings/common/EncodingPrimitives.h"
#include "velox/dwio/nimble/encodings/common/EncodingType.h"

namespace facebook::nimble {

class EncodingView {
 public:
  EncodingView(const EncodingView&) = delete;
  EncodingView& operator=(const EncodingView&) = delete;
  EncodingView(EncodingView&&) = delete;
  EncodingView& operator=(EncodingView&&) = delete;

  virtual ~EncodingView();

  /// Reads the physical value at the given row index into a typed output
  /// buffer.
  virtual void readAt(uint32_t index, void* output) const = 0;

  /// Reads physical values at the given row indices into a typed output buffer.
  virtual void readAt(std::span<const uint32_t> indices, void* output)
      const = 0;

  /// Reads physical values in the given row range into a typed output buffer.
  virtual void read(uint32_t offset, uint32_t length, void* output) const = 0;

  /// Reads selected physical values densely and reports null output positions.
  /// Non-nullable views ignore `setNull` and return `indices.size()`.
  /// `addStringBuffer` is as for the read of ranges below.
  virtual uint32_t read(
      std::span<const uint32_t> indices,
      const std::function<void(uint32_t)>& setNull,
      const std::function<void(velox::BufferPtr)>& addStringBuffer,
      void* output) const;

  /// Reads ordered, disjoint source ranges densely and reports null output
  /// positions. Non-nullable views ignore `setNull`.
  ///
  /// A caller passes a non-null `addStringBuffer` to a read of strings only if
  /// it holds every buffer that the read passes to it for as long as it keeps
  /// the values. The read must then pass to `addStringBuffer` buffers, each
  /// non-null and non-empty, that hold every non-empty value it returns, and
  /// may pass none only when every value is empty. A passed buffer can also
  /// hold bytes that are not values of the read, such as values that later
  /// reads decode into it while the caller holds it, so the caller reads the
  /// values, never the whole buffer. The view may decode the values into
  /// buffers that it does not keep. The default reads pass the values to
  /// addStrings(), which copies them into one buffer that it passes.
  /// A view whose values lie in a buffer that it can pass, such as its input,
  /// overrides addStrings() to pass it, and a view that returns the values of
  /// another view passes `addStringBuffer` to the read of that view.
  virtual uint32_t read(
      std::span<const RowRange> ranges,
      const std::function<void(uint32_t)>& setNull,
      const std::function<void(velox::BufferPtr)>& addStringBuffer,
      void* output) const = 0;

  /// Rebinds the view to `data`, another serialized encoding read with
  /// `options`, as if the view were created over it, and reuses the objects
  /// and buffers that it can. A nested view that does not rebind is created
  /// anew. Returns false, leaving the view bound to its encoding, when `data`
  /// holds another encoding or data type, or when the view does not support
  /// rebinding to `data`. On success, `data` and what `options` point to must
  /// outlive the reads, as for a new view. The view must not be read during the
  /// call, and a call that throws leaves it unusable. `data` must start with a
  /// complete encoding prefix, which only debug builds check.
  bool rebind(std::string_view data, const Encoding::Options& options);

  /// Returns the number of rows in the encoded stream.
  uint32_t rowCount() const {
    return rowCount_;
  }

  /// Returns the encoding type backing this view.
  EncodingType encodingType() const {
    return encodingType_;
  }

  /// Returns the logical data type stored by this view.
  DataType dataType() const {
    return dataType_;
  }

 protected:
  EncodingView(
      std::string_view data,
      velox::memory::MemoryPool* pool,
      const Encoding::Options& options)
      : data_{data},
        pool_{pool},
        options_{options},
        encodingType_{EncodingPrefix::encodingType(data)},
        dataType_{EncodingPrefix::readDataType(data)},
        rowCount_{
            EncodingPrefix::readRowCount(data, options.useVarintRowCount)},
        dataOffset_{
            EncodingPrefix::prefixSize(data, options.useVarintRowCount)} {
    NIMBLE_CHECK_NOT_NULL(pool_);
  }

  // Reads the encoding-specific part of 'data' for rebind(), which has checked
  // the prefix of 'data' and pointed data_, options_, rowCount_ and
  // dataOffset_ to it, and replaces everything the view derived from its
  // previous encoding. Returns false, before it replaces any of that, when the
  // view does not support rebinding to 'data'.
  virtual bool rebindImpl(std::string_view /*data*/) {
    return false;
  }

  template <typename V>
  Vector<V> getVectorBuffer() const {
    if (auto* bufferPool = options_.bufferPool) {
      if (auto buffer = bufferPool->get()) {
        return Vector<V>{std::move(buffer)};
      }
    }
    return Vector<V>{pool_};
  }

  void releaseVectorBuffer(auto& vector) const {
    if (auto* bufferPool = options_.bufferPool) {
      bufferPool->release(vector.releaseBuffer());
    }
  }

  void checkReadRange(uint32_t offset, uint32_t length) const {
    NIMBLE_CHECK_LE(offset, rowCount_);
    NIMBLE_CHECK_LE(length, rowCount_ - offset);
  }

  // Checks that every index is a row of the view and returns the largest.
  // 'indices' must not be empty. Reduces the values instead of tracking a
  // position as std::max_element does, so the loop vectorizes.
  uint32_t checkReadIndices(std::span<const uint32_t> indices) const {
    NIMBLE_DCHECK(!indices.empty(), "Read indices must not be empty");
    uint32_t maxIndex{0};
    for (const auto index : indices) {
      maxIndex = std::max(maxIndex, index);
    }
    NIMBLE_CHECK_LT(maxIndex, rowCount_, "Read index out of range");
    return maxIndex;
  }

  uint32_t checkReadRanges(std::span<const RowRange> ranges) const {
    uint32_t numRows{0};
    for (size_t i{0}; i < ranges.size(); ++i) {
      const auto& range = ranges[i];
      NIMBLE_CHECK(!range.empty(), "Read range must not be empty");
      checkReadRange(range.startRow, range.numRows());
      if (i > 0) {
        NIMBLE_CHECK_LE(
            ranges[i - 1].endRow,
            range.startRow,
            "Read ranges must be ordered and disjoint");
      }
      numRows += range.numRows();
    }
    return numRows;
  }

  // Passes to 'addStringBuffer', which is not null, buffers that hold the
  // non-empty strings in 'values', the values that a default read of strings
  // returns. Copies them as copyStrings() does. A view whose strings lie in a
  // buffer that it can pass overrides it to pass that buffer.
  virtual void addStrings(
      const std::function<void(velox::BufferPtr)>& addStringBuffer,
      std::span<std::string_view> values) const {
    copyStrings(addStringBuffer, values);
  }

  // Passes Encoding::Options::inputStringBuffer to 'addStringBuffer' for the
  // strings in 'values', which point into the input of the view, or copies
  // them as copyStrings() does when the view has no input string buffer. Does
  // nothing when 'addStringBuffer' is null.
  void addInputStrings(
      const std::function<void(velox::BufferPtr)>& addStringBuffer,
      std::span<std::string_view> values) const;

  // Copies the non-empty strings in 'values' into one new buffer, points them
  // to it and passes it to 'addStringBuffer'. A string that points to the same
  // bytes as the non-empty string before it, such as a repeated value, shares
  // its copy. Does nothing when 'addStringBuffer' is null or every string is
  // empty.
  void copyStrings(
      const std::function<void(velox::BufferPtr)>& addStringBuffer,
      std::span<std::string_view> values) const;

  // Returns uncompressed bytes while retaining decompressed storage for as
  // long as the view stays bound to its encoding. May be called at most once
  // per encoding that the view is created over or rebound to.
  std::string_view decompressPayload(
      CompressionType compressionType,
      DataType dataType,
      std::string_view payload);

  // Bytes of the encoding from 'pos' to its end. 'pos' must lie inside it.
  size_t remainingBytes(const char* pos) const {
    return static_cast<size_t>(data_.data() + data_.size() - pos);
  }

  // Reads a uint32 size and the bytes it covers from 'pos', advancing 'pos'
  // past them. 'description' names the bytes in errors.
  std::string_view readSizedBytes(
      const char*& pos,
      std::string_view description) const {
    NIMBLE_CHECK_FILE_GE(
        remainingBytes(pos), sizeof(uint32_t), "Truncated {}.", description);
    const auto size = encoding::readUint32(pos);
    NIMBLE_CHECK_FILE_LE(
        size, remainingBytes(pos), "Truncated {}.", description);
    const std::string_view bytes{pos, size};
    pos += size;
    return bytes;
  }

  std::string_view data_;
  velox::memory::MemoryPool* pool_;
  Encoding::Options options_;
  EncodingType encodingType_;
  DataType dataType_;
  uint32_t rowCount_;
  uint32_t dataOffset_;
  // Keeps a codec-expanded payload alive while the view is bound to its
  // encoding.
  velox::BufferPtr decompressedPayload_;
};

template <typename T>
class TypedEncodingView : public EncodingView {
 public:
  using physicalType = typename TypeTraits<T>::physicalType;
  using EncodingView::read;

  T readAt(uint32_t index) const {
    return readTypedAt(index);
  }

  void readAt(std::span<const uint32_t> indices, physicalType* output) const {
    readAt(indices, static_cast<void*>(output));
  }

  void read(uint32_t offset, uint32_t length, physicalType* output) const {
    read(offset, length, static_cast<void*>(output));
  }

  void readAt(uint32_t index, void* output) const final {
    *static_cast<physicalType*>(output) = readPhysicalAt(index);
  }

  void readAt(std::span<const uint32_t> indices, void* output) const final {
    readPhysicalAt(indices, static_cast<physicalType*>(output));
  }

  void read(uint32_t offset, uint32_t length, void* output) const final {
    readPhysical(offset, length, static_cast<physicalType*>(output));
  }

  uint32_t read(
      std::span<const RowRange> ranges,
      const std::function<void(uint32_t)>& /*setNull*/,
      const std::function<void(velox::BufferPtr)>& addStringBuffer,
      void* output) const override {
    const auto numRows = this->checkReadRanges(ranges);
    auto* typedOutput = static_cast<physicalType*>(output);
    uint32_t outputOffset{0};
    for (const auto& range : ranges) {
      readPhysical(range.startRow, range.numRows(), typedOutput + outputOffset);
      outputOffset += range.numRows();
    }
    if constexpr (std::is_same_v<physicalType, std::string_view>) {
      if (addStringBuffer != nullptr) {
        this->addStrings(addStringBuffer, {typedOutput, numRows});
      }
    }
    return numRows;
  }

  /// Returns the number of rows before 'end' whose value equals 'value', such
  /// as the null rows of a null-flag stream. Reads the rows in blocks. Some
  /// types of view, such as SparseBool, can answer without reading them and
  /// override it.
  virtual uint32_t count(uint32_t end, physicalType value) const {
    this->checkReadRange(end, 0);
    // readPhysical() fills each block before it is counted.
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
    std::array<physicalType, kBlockRows> block;
    uint32_t numMatches{0};
    for (uint32_t offset{0}; offset < end; offset += kBlockRows) {
      const auto length = std::min(kBlockRows, end - offset);
      readPhysical(offset, length, block.data());
      numMatches += static_cast<uint32_t>(
          std::count(block.begin(), block.begin() + length, value));
    }
    return numMatches;
  }

  /// Returns the first row in [begin, end) whose value is at least 'value', or
  /// 'end'. Stores the value of a returned row before 'end' in 'found', so a
  /// caller that compares it needs no second read.
  ///
  /// The values in [begin, end) must be non-decreasing. In debug builds the
  /// default binary search checks the first and last rows of the range against
  /// the result in O(1), which catches common disorder without a scan. An
  /// EliasFano stream ascends as a whole, and a PartitionedEliasFano view
  /// checks in O(1) that the range stays within one ascending partition.
  uint32_t lowerBound(uint32_t begin, uint32_t end, T value, T& found) const {
    NIMBLE_CHECK_LE(begin, end, "Invalid lowerBound range.");
    NIMBLE_CHECK_LE(end, rowCount_, "Invalid lowerBound range.");
    if (begin == end) {
      return end;
    }
    return typedLowerBound(begin, end, value, found);
  }

  /// Returns the sum of the values in the rows [begin, end) of an integral
  /// view, such as the row lengths of a string stream, whose sum is the byte
  /// offset of a row. Reads the rows in blocks, so the cost follows the range
  /// and nothing is allocated for it.
  uint64_t sum(uint32_t begin, uint32_t end) const {
    static_assert(
        std::is_integral_v<physicalType> && !std::is_same_v<physicalType, bool>,
        "sum() requires an integral view");
    NIMBLE_CHECK_LE(begin, end);
    this->checkReadRange(begin, end - begin);
    // readPhysical() fills each block before it is summed.
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
    std::array<physicalType, kBlockRows> block;
    uint64_t sum{0};
    for (uint32_t offset{begin}; offset < end; offset += kBlockRows) {
      const auto length = std::min(kBlockRows, end - offset);
      readPhysical(offset, length, block.data());
      sum +=
          std::accumulate(block.begin(), block.begin() + length, uint64_t{0});
    }
    return sum;
  }

  /// Writes to 'sums[i]' the sum of the values before row 'indices[i]'. Reads
  /// the rows once up to the largest index, instead of once per index, so the
  /// cost does not multiply with the number of indices.
  void sum(std::span<const uint32_t> indices, uint64_t* sums) const {
    ScopedVector<uint32_t> order{
        indices.size(), this->pool_, this->options_.bufferPool};
    std::iota(order.data(), order.data() + order.size(), 0);
    std::sort(
        order.data(),
        order.data() + order.size(),
        [&](uint32_t lhs, uint32_t rhs) {
          return indices[lhs] < indices[rhs];
        });
    uint64_t sum{0};
    uint32_t row{0};
    for (size_t i{0}; i < order.size(); ++i) {
      const auto position = order[i];
      const auto target = indices[position];
      sum += this->sum(row, target);
      row = target;
      sums[position] = sum;
    }
  }

 protected:
  // Rows that count() and sum() read at once, which fill 4 KiB of stack.
  static constexpr uint32_t kBlockRows{
      std::max<uint32_t>(1, 4'096 / sizeof(physicalType))};

  TypedEncodingView(
      std::string_view data,
      velox::memory::MemoryPool* pool,
      const Encoding::Options& options)
      : EncodingView{data, pool, options} {}

  virtual void readPhysical(
      uint32_t offset,
      uint32_t length,
      physicalType* output) const = 0;

  virtual physicalType readPhysicalAt(uint32_t index) const {
    return castToPhysicalType(readTypedAt(index));
  }

  // Reads arbitrary row indices. Repeated and contiguous runs reuse cheaper
  // scalar-fill and range reads before falling back to per-index reads.
  virtual void readPhysicalAt(
      std::span<const uint32_t> indices,
      physicalType* output) const {
    size_t outputOffset{0};
    while (outputOffset < indices.size()) {
      const auto firstIndex = indices[outputOffset];
      if (outputOffset + 1 == indices.size()) {
        output[outputOffset] = readPhysicalAt(firstIndex);
        return;
      }

      const auto secondIndex = indices[outputOffset + 1];
      if (secondIndex == firstIndex) {
        size_t repeatedLength{2};
        while (outputOffset + repeatedLength < indices.size() &&
               indices[outputOffset + repeatedLength] == firstIndex) {
          ++repeatedLength;
        }
        const auto value = readPhysicalAt(firstIndex);
        std::fill(
            output + outputOffset,
            output + outputOffset + repeatedLength,
            value);
        outputOffset += repeatedLength;
        continue;
      }

      if (secondIndex == static_cast<uint64_t>(firstIndex) + 1) {
        size_t rangeLength{2};
        while (outputOffset + rangeLength < indices.size() &&
               indices[outputOffset + rangeLength] ==
                   static_cast<uint64_t>(firstIndex) + rangeLength) {
          ++rangeLength;
        }
        readPhysical(
            firstIndex,
            static_cast<uint32_t>(rangeLength),
            output + outputOffset);
        outputOffset += rangeLength;
        continue;
      }

      output[outputOffset++] = readPhysicalAt(firstIndex);
    }
  }

  virtual T readTypedAt(uint32_t index) const = 0;

  // Implements lowerBound() for a non-empty range by binary search. Views that
  // index their values, such as EliasFano, override it.
  virtual uint32_t
  typedLowerBound(uint32_t begin, uint32_t end, T value, T& found) const {
    NIMBLE_DEBUG_ONLY const auto rangeBegin = begin;
    NIMBLE_DEBUG_ONLY const auto rangeEnd = end;
    while (begin < end) {
      const auto middle = begin + (end - begin) / 2;
      const auto middleValue = readTypedAt(middle);
      if (middleValue < value) {
        begin = middle + 1;
      } else {
        // The last value read at or above 'value' is the one at the result.
        found = middleValue;
        end = middle;
      }
    }
#ifndef NDEBUG
    // The rows next to the result are compared by the search itself, so check
    // the ends of the range, which a sorted range orders the same way.
    if (begin > rangeBegin) {
      NIMBLE_DCHECK_LT(
          readTypedAt(rangeBegin),
          value,
          "lowerBound range must be non-decreasing.");
    }
    if (begin < rangeEnd) {
      NIMBLE_DCHECK_GE(
          readTypedAt(rangeEnd - 1),
          value,
          "lowerBound range must be non-decreasing.");
    }
#endif
    return begin;
  }

  static physicalType castToPhysicalType(T value) {
    if constexpr (isFloatingPointType<T>()) {
      static_assert(sizeof(T) == sizeof(physicalType));
      return reinterpret_cast<const physicalType&>(value);
    } else {
      return value;
    }
  }
};

} // namespace facebook::nimble
