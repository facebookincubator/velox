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
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include <folly/ScopeGuard.h>
#include "velox/dwio/nimble/common/Vector.h"
#include "velox/dwio/nimble/encodings/common/EncodingFactory.h"
#include "velox/dwio/nimble/encodings/common/EncodingPrimitives.h"
#include "velox/dwio/nimble/encodings/subintsplit/Format.h"
#include "velox/dwio/nimble/encodings/views/EncodingViewFactory.h"

namespace facebook::nimble {

/// Provides random access to integers encoded as independent bit-range
/// streams.
template <typename T>
class SubIntSplitEncodingView final : public TypedEncodingView<T> {
 public:
  using physicalType = typename TypedEncodingView<T>::physicalType;

  SubIntSplitEncodingView(
      std::string_view data,
      velox::memory::MemoryPool* pool,
      const Encoding::Options& options)
      : TypedEncodingView<T>{data, pool, options} {
    static_assert(
        sizeof(physicalType) == 4 || sizeof(physicalType) == 8,
        "SubIntSplit only supports 32- and 64-bit physical types");
    NIMBLE_CHECK_EQ(this->encodingType_, EncodingType::SubIntSplit);
    bind(data);
    checkNoFlags(data);
  }

 private:
  // Each section holds at least one bit of the physical type.
  static constexpr uint8_t kMaxSections{sizeof(physicalType) * 8};

  bool rebindImpl(std::string_view data) final {
    if (subintsplit::isDeltaStream(data.substr(this->dataOffset_))) {
      return false;
    }
    bind(data);
    checkNoFlags(data);
    return true;
  }

  // Any flag changes how the sections map to values.
  void checkNoFlags(std::string_view data) const {
    const char* position = data.data() + this->dataOffset_;
    NIMBLE_CHECK_FILE_EQ(
        subintsplit::readStreamHeader(position).flags,
        0,
        "SubIntSplit view does not support the stream flags.");
  }

  // Reads the bit ranges of 'data', the encoding that the view is created over
  // or rebound to, and binds the encoding of each to a view. Rebinds the views
  // of the sections that the view had.
  void bind(std::string_view data) {
    const char* position = data.data() + this->dataOffset_;
    const auto numSections = encoding::read<uint8_t>(position);
    // Skip the reserved section-order byte.
    encoding::read<uint8_t>(position);
    NIMBLE_CHECK_GT(numSections, 0);
    NIMBLE_CHECK_FILE_LE(
        numSections,
        kMaxSections,
        "SubIntSplit section count exceeds the bit width of its data type.");

    // The headers of the sections precede their encodings, so the first pass
    // reads the headers and keeps the encoded size of each section.
    std::array<uint32_t, kMaxSections> encodedSizes{};
    sections_.resize(numSections);
    uint8_t expectedBitStart{0};
    for (uint8_t section{0}; section < numSections; ++section) {
      const auto bitStart = encoding::read<uint8_t>(position);
      const auto bitEnd = encoding::read<uint8_t>(position);
      encodedSizes[section] = encoding::readUint32(position);
      NIMBLE_CHECK_EQ(bitStart, expectedBitStart);
      NIMBLE_CHECK_GE(bitEnd, bitStart);
      NIMBLE_CHECK_LT(bitEnd, sizeof(physicalType) * 8);
      const auto width = bitEnd - bitStart + 1;
      auto& target = sections_[section];
      target.bitStart = bitStart;
      target.mask = width == 64 ? ~uint64_t{0} : (uint64_t{1} << width) - 1;
      target.storageBytes = sectionStorageBytes(width);
      expectedBitStart = bitEnd + 1;
    }
    NIMBLE_CHECK_EQ(expectedBitStart, sizeof(physicalType) * 8);

    for (uint8_t section{0}; section < numSections; ++section) {
      const auto encodedSize = encodedSizes[section];
      NIMBLE_CHECK_LE(
          encodedSize,
          static_cast<size_t>(data.data() + data.size() - position));
      auto& target = sections_[section];
      target.view = rebindEncodingView(
          std::move(target.view),
          {position, encodedSize},
          this->pool_,
          this->options_);
      NIMBLE_CHECK_EQ(target.view->rowCount(), this->rowCount_);
      NIMBLE_CHECK_EQ(
          target.view->dataType(), sectionDataType(target.storageBytes));
      position += encodedSize;
    }
    NIMBLE_CHECK_EQ(position, data.data() + data.size());
  }

  struct Section {
    uint8_t bitStart{0};
    uint64_t mask{0};
    uint8_t storageBytes{0};
    std::unique_ptr<EncodingView> view;
  };

  static constexpr uint8_t sectionStorageBytes(uint8_t bitWidth) {
    if (bitWidth <= 8) {
      return 1;
    }
    if (bitWidth <= 16) {
      return 2;
    }
    if (bitWidth <= 32) {
      return 4;
    }
    return 8;
  }

  static DataType sectionDataType(uint8_t storageBytes) {
    switch (storageBytes) {
      case 1:
        return DataType::Uint8;
      case 2:
        return DataType::Uint16;
      case 4:
        return DataType::Uint32;
      case 8:
        return DataType::Uint64;
      default:
        NIMBLE_UNREACHABLE("Invalid SubIntSplit storage width.");
    }
  }

  template <typename SectionType>
  static physicalType mergeValue(
      physicalType value,
      SectionType sectionValue,
      const Section& section) {
    return value |
        static_cast<physicalType>(
               (static_cast<uint64_t>(sectionValue) & section.mask)
               << section.bitStart);
  }

  template <typename SectionType>
  void mergeSection(
      const Section& section,
      uint32_t offset,
      uint32_t length,
      physicalType* output) const {
    auto values = this->template getVectorBuffer<SectionType>();
    SCOPE_EXIT {
      this->releaseVectorBuffer(values);
    };
    values.resize(length);
    section.view->read(offset, length, values.data());
    for (uint32_t i{0}; i < length; ++i) {
      output[i] = mergeValue(output[i], values[i], section);
    }
  }

  template <typename SectionType>
  void mergeSectionAt(
      const Section& section,
      std::span<const uint32_t> indices,
      physicalType* output) const {
    auto values = this->template getVectorBuffer<SectionType>();
    SCOPE_EXIT {
      this->releaseVectorBuffer(values);
    };
    values.resize(indices.size());
    section.view->readAt(indices, values.data());
    for (size_t i{0}; i < indices.size(); ++i) {
      output[i] = mergeValue(output[i], values[i], section);
    }
  }

  physicalType readPhysicalAt(uint32_t index) const final {
    NIMBLE_CHECK_LT(index, this->rowCount_);
    physicalType value{0};
    for (const auto& section : sections_) {
      switch (section.storageBytes) {
        case 1: {
          uint8_t sectionValue{0};
          section.view->readAt(index, &sectionValue);
          value = mergeValue(value, sectionValue, section);
          break;
        }
        case 2: {
          uint16_t sectionValue{0};
          section.view->readAt(index, &sectionValue);
          value = mergeValue(value, sectionValue, section);
          break;
        }
        case 4: {
          uint32_t sectionValue{0};
          section.view->readAt(index, &sectionValue);
          value = mergeValue(value, sectionValue, section);
          break;
        }
        case 8: {
          uint64_t sectionValue{0};
          section.view->readAt(index, &sectionValue);
          value = mergeValue(value, sectionValue, section);
          break;
        }
        default:
          NIMBLE_UNREACHABLE(
              "Invalid SubIntSplit storage width: {}", section.storageBytes);
      }
    }
    return value;
  }

  T readTypedAt(uint32_t index) const final {
    return detail::castFromPhysicalType<T>(readPhysicalAt(index));
  }

  void readPhysical(uint32_t offset, uint32_t length, physicalType* output)
      const final {
    this->checkReadRange(offset, length);
    std::fill(output, output + length, physicalType{0});
    for (const auto& section : sections_) {
      switch (section.storageBytes) {
        case 1:
          mergeSection<uint8_t>(section, offset, length, output);
          break;
        case 2:
          mergeSection<uint16_t>(section, offset, length, output);
          break;
        case 4:
          mergeSection<uint32_t>(section, offset, length, output);
          break;
        case 8:
          mergeSection<uint64_t>(section, offset, length, output);
          break;
        default:
          NIMBLE_UNREACHABLE(
              "Invalid SubIntSplit storage width: {}", section.storageBytes);
      }
    }
  }

  void readPhysicalAt(std::span<const uint32_t> indices, physicalType* output)
      const final {
    std::fill(output, output + indices.size(), physicalType{0});
    for (const auto& section : sections_) {
      switch (section.storageBytes) {
        case 1:
          mergeSectionAt<uint8_t>(section, indices, output);
          break;
        case 2:
          mergeSectionAt<uint16_t>(section, indices, output);
          break;
        case 4:
          mergeSectionAt<uint32_t>(section, indices, output);
          break;
        case 8:
          mergeSectionAt<uint64_t>(section, indices, output);
          break;
        default:
          NIMBLE_UNREACHABLE(
              "Invalid SubIntSplit storage width: {}", section.storageBytes);
      }
    }
  }

  // Sections collectively cover every physical bit exactly once.
  std::vector<Section> sections_;
};

/// Reads a SubIntSplit stream of zigzag deltas, which only decodes from row
/// zero, so the view decodes every value at construction.
template <typename T>
class SubIntSplitDeltaEncodingView final : public TypedEncodingView<T> {
 public:
  using physicalType = typename TypedEncodingView<T>::physicalType;

  SubIntSplitDeltaEncodingView(const SubIntSplitDeltaEncodingView&) = delete;
  SubIntSplitDeltaEncodingView& operator=(const SubIntSplitDeltaEncodingView&) =
      delete;
  SubIntSplitDeltaEncodingView(SubIntSplitDeltaEncodingView&&) = delete;
  SubIntSplitDeltaEncodingView& operator=(SubIntSplitDeltaEncodingView&&) =
      delete;

  SubIntSplitDeltaEncodingView(
      std::string_view data,
      velox::memory::MemoryPool* pool,
      const Encoding::Options& options)
      : TypedEncodingView<T>{data, pool, options},
        values_{this->template getVectorBuffer<physicalType>()} {
    auto noStringBufferFactory = [](uint32_t) -> void* { return nullptr; };
    auto encoding = EncodingFactory().create(
        *this->pool_, data, noStringBufferFactory, options);
    values_.resize(this->rowCount_);
    encoding->materialize(this->rowCount_, values_.data());
  }

  ~SubIntSplitDeltaEncodingView() override {
    this->releaseVectorBuffer(values_);
  }

 private:
  T readTypedAt(uint32_t index) const final {
    NIMBLE_CHECK_LT(index, this->rowCount_);
    return detail::castFromPhysicalType<T>(values_[index]);
  }

  void readPhysical(uint32_t offset, uint32_t length, physicalType* output)
      const final {
    this->checkReadRange(offset, length);
    std::copy_n(values_.data() + offset, length, output);
  }

  // Holds every decoded value.
  Vector<physicalType> values_;
};

} // namespace facebook::nimble
