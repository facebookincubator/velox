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

#include <functional>
#include <limits>
#include <memory>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>

#include "velox/dwio/nimble/common/Vector.h"
#include "velox/dwio/nimble/encodings/SharedDictionaryEncoding.h"
#include "velox/dwio/nimble/encodings/common/EncodingPrimitives.h"
#include "velox/dwio/nimble/encodings/views/EncodingViewFactory.h"

namespace facebook::nimble {

template <typename T>
class DictionaryEncodingView final : public TypedEncodingView<T> {
 public:
  using physicalType = typename TypedEncodingView<T>::physicalType;
  using TypedEncodingView<T>::read;

  DictionaryEncodingView(
      std::string_view data,
      velox::memory::MemoryPool* pool,
      const Encoding::Options& options)
      : TypedEncodingView<T>{data, pool, options} {
    NIMBLE_CHECK_EQ(this->encodingType_, EncodingType::Dictionary);
    bind(data);
  }

  /// Reads the alphabet indices of the rows, then their values with one read
  /// of the alphabet that takes `addStringBuffer`, so that the alphabet passes
  /// the buffers of the strings.
  uint32_t read(
      std::span<const uint32_t> indices,
      const std::function<void(uint32_t)>& setNull,
      const std::function<void(velox::BufferPtr)>& addStringBuffer,
      void* output) const final {
    ScopedVector<uint32_t> alphabetIndices{
        indices.size(), this->pool_, this->options_.bufferPool};
    indices_->readAt(indices, alphabetIndices.data());
    return alphabet_->read(
        std::span<const uint32_t>{alphabetIndices.data(), indices.size()},
        setNull,
        addStringBuffer,
        output);
  }

  /// Does the same as the read of indices above for ordered, disjoint ranges.
  uint32_t read(
      std::span<const RowRange> ranges,
      const std::function<void(uint32_t)>& setNull,
      const std::function<void(velox::BufferPtr)>& addStringBuffer,
      void* output) const final {
    const auto numRows = this->checkReadRanges(ranges);
    if (numRows == 0) {
      return 0;
    }
    ScopedVector<uint32_t> alphabetIndices{
        numRows, this->pool_, this->options_.bufferPool};
    uint32_t outputOffset{0};
    for (const auto& range : ranges) {
      indices_->read(
          range.startRow,
          range.numRows(),
          alphabetIndices.data() + outputOffset);
      outputOffset += range.numRows();
    }
    return alphabet_->read(
        std::span<const uint32_t>{alphabetIndices.data(), numRows},
        setNull,
        addStringBuffer,
        output);
  }

 private:
  bool rebindImpl(std::string_view data) final {
    bind(data);
    return true;
  }

  // Binds the alphabet and the indices of 'data', the encoding that the view
  // is created over or rebound to, to views.
  void bind(std::string_view data) {
    const char* pos = data.data() + this->dataOffset_;
    alphabet_ = detail::rebindTypedEncodingView<alphabetType>(
        std::move(alphabet_),
        this->readSizedBytes(pos, "Dictionary alphabet"),
        this->pool_,
        this->options_);
    NIMBLE_CHECK_NOT_NULL(alphabet_);
    indices_ = detail::rebindTypedEncodingView<uint32_t>(
        std::move(indices_),
        {pos, this->remainingBytes(pos)},
        this->pool_,
        this->options_);
    NIMBLE_CHECK_NOT_NULL(indices_);
  }

  T readTypedAt(uint32_t index) const final {
    NIMBLE_CHECK_LT(index, this->rowCount_);
    return detail::castFromPhysicalType<T>(
        alphabet_->readAt(indices_->readAt(index)));
  }

  // Reads the alphabet indices of the rows, then gathers their values with one
  // read of the alphabet rather than one virtual read per row.
  void readPhysical(uint32_t offset, uint32_t length, physicalType* output)
      const final {
    this->checkReadRange(offset, length);
    ScopedVector<uint32_t> alphabetIndices{
        length, this->pool_, this->options_.bufferPool};
    indices_->read(offset, length, alphabetIndices.data());
    alphabet_->readAt(
        std::span<const uint32_t>{alphabetIndices.data(), length}, output);
  }

  // Does the same as readPhysical() for rows at arbitrary 'indices': reads
  // their alphabet indices, then gathers the values with one alphabet read.
  void readPhysicalAt(std::span<const uint32_t> indices, physicalType* output)
      const final {
    ScopedVector<uint32_t> alphabetIndices{
        indices.size(), this->pool_, this->options_.bufferPool};
    indices_->readAt(indices, alphabetIndices.data());
    alphabet_->readAt(
        std::span<const uint32_t>{alphabetIndices.data(), indices.size()},
        output);
  }

  // Dictionary serializes floating alphabets with their logical type and all
  // other alphabets with their physical type.
  using alphabetType =
      std::conditional_t<isFloatingPointType<T>(), T, physicalType>;

  std::unique_ptr<TypedEncodingView<alphabetType>> alphabet_;
  std::unique_ptr<TypedEncodingView<uint32_t>> indices_;
};

/// Reads a SharedDictionary encoding, which holds the alphabet index of each
/// row but not the alphabet. The alphabet belongs to the dictionary bound to
/// the value stream, and the caller passes it in
/// Encoding::Options::sharedDictionaryAlphabet.
template <typename T>
class SharedDictionaryEncodingView final : public TypedEncodingView<T> {
 public:
  using physicalType = typename TypedEncodingView<T>::physicalType;
  using TypedEncodingView<T>::read;

  SharedDictionaryEncodingView(
      std::string_view data,
      velox::memory::MemoryPool* pool,
      const Encoding::Options& options)
      : TypedEncodingView<T>{data, pool, options},
        alphabet_{options.sharedDictionaryAlphabet},
        indices_{detail::createTypedEncodingView<uint32_t>(
            getIndicesSection(data.substr(this->dataOffset_)),
            this->pool_,
            options)} {
    NIMBLE_CHECK_EQ(this->encodingType_, EncodingType::SharedDictionary);
    NIMBLE_USER_CHECK_NOT_NULL(
        alphabet_, "Shared dictionary encoding requires an alphabet.");
    NIMBLE_USER_CHECK_EQ(
        alphabet_->dataType(),
        TypeTraits<T>::dataType,
        "Shared dictionary alphabet has unexpected type.");
    NIMBLE_CHECK_FILE_EQ(
        indices_->dataType(),
        DataType::Uint32,
        "Shared dictionary indices have unexpected type.");
    NIMBLE_CHECK_FILE_EQ(
        indices_->rowCount(),
        this->rowCount_,
        "Shared dictionary index count differs from row count.");
  }

  /// Reads the alphabet indices of string rows, then their strings with one
  /// read of the alphabet that passes the buffers that hold them to
  /// `addStringBuffer`. Reads other values as the base view does.
  uint32_t read(
      std::span<const uint32_t> indices,
      const std::function<void(uint32_t)>& setNull,
      const std::function<void(velox::BufferPtr)>& addStringBuffer,
      void* output) const final {
    if constexpr (std::is_same_v<physicalType, std::string_view>) {
      if (addStringBuffer != nullptr) {
        NIMBLE_CHECK_LE(indices.size(), std::numeric_limits<uint32_t>::max());
        ScopedVector<uint32_t> alphabetIndices{
            indices.size(), this->pool_, this->options_.bufferPool};
        indices_->readAt(indices, alphabetIndices.data());
        alphabet_->readStrings(
            std::span<const uint32_t>{alphabetIndices.data(), indices.size()},
            addStringBuffer,
            static_cast<std::string_view*>(output));
        return static_cast<uint32_t>(indices.size());
      }
    }
    return EncodingView::read(indices, setNull, addStringBuffer, output);
  }

  /// Does the same as the read of indices above for ordered, disjoint ranges.
  uint32_t read(
      std::span<const RowRange> ranges,
      const std::function<void(uint32_t)>& setNull,
      const std::function<void(velox::BufferPtr)>& addStringBuffer,
      void* output) const final {
    if constexpr (std::is_same_v<physicalType, std::string_view>) {
      if (addStringBuffer != nullptr) {
        const auto numRows = this->checkReadRanges(ranges);
        ScopedVector<uint32_t> alphabetIndices{
            numRows, this->pool_, this->options_.bufferPool};
        uint32_t outputOffset{0};
        for (const auto& range : ranges) {
          indices_->read(
              range.startRow,
              range.numRows(),
              alphabetIndices.data() + outputOffset);
          outputOffset += range.numRows();
        }
        alphabet_->readStrings(
            std::span<const uint32_t>{alphabetIndices.data(), numRows},
            addStringBuffer,
            static_cast<std::string_view*>(output));
        return numRows;
      }
    }
    return TypedEncodingView<T>::read(ranges, setNull, addStringBuffer, output);
  }

 private:
  // Returns the index encoding of 'data', the bytes after the prefix. A row of
  // a stream with exceptions would need the count of in-dictionary rows before
  // it to find its index or exception, which the view does not keep yet.
  static std::string_view getIndicesSection(std::string_view data) {
    const auto indices = encoding::readLengthPrefixedBytes(data);
    const auto inDictionary = encoding::readLengthPrefixedBytes(data);
    if (!inDictionary.empty()) {
      NIMBLE_NOT_IMPLEMENTED(
          "Shared dictionary encoding views do not support exceptions yet.");
    }
    return indices;
  }

  T readTypedAt(uint32_t index) const final {
    NIMBLE_CHECK_LT(index, this->rowCount_);
    return detail::castFromPhysicalType<T>(
        alphabet_->template physicalValueAt<T>(indices_->readAt(index)));
  }

  // Reads the alphabet indices of the rows, then gathers their values with one
  // read of the alphabet rather than one read per row.
  void readPhysical(uint32_t offset, uint32_t length, physicalType* output)
      const final {
    this->checkReadRange(offset, length);
    ScopedVector<uint32_t> alphabetIndices{
        length, this->pool_, this->options_.bufferPool};
    indices_->read(offset, length, alphabetIndices.data());
    alphabet_->template materialize<T>(
        std::span<const uint32_t>{alphabetIndices.data(), length}, output);
  }

  // Does the same as readPhysical() for rows at arbitrary 'indices'.
  void readPhysicalAt(std::span<const uint32_t> indices, physicalType* output)
      const final {
    ScopedVector<uint32_t> alphabetIndices{
        indices.size(), this->pool_, this->options_.bufferPool};
    indices_->readAt(indices, alphabetIndices.data());
    alphabet_->template materialize<T>(
        std::span<const uint32_t>{alphabetIndices.data(), indices.size()},
        output);
  }

  // Shared with every chunk bound to the same dictionary. Keeps the strings
  // that reads return alive for the lifetime of the view.
  const std::shared_ptr<const SharedDictionaryAlphabet> alphabet_;
  // Reads the alphabet index of each row.
  const std::unique_ptr<TypedEncodingView<uint32_t>> indices_;
};

} // namespace facebook::nimble
