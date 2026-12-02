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
#include "velox/dwio/nimble/encodings/common/EncodingFactory.h"

#include <utility>

#include <folly/CPortability.h>

#include "velox/dwio/nimble/common/Exceptions.h"
#include "velox/dwio/nimble/encodings/ALPEncoding.h"
#include "velox/dwio/nimble/encodings/ALPRDEncoding.h"
#include "velox/dwio/nimble/encodings/BlockBitPackingV2Encoding.h"
#include "velox/dwio/nimble/encodings/ConstantEncoding.h"
#include "velox/dwio/nimble/encodings/DeltaBlockEncoding.h"
#include "velox/dwio/nimble/encodings/DeltaEncoding.h"
#include "velox/dwio/nimble/encodings/DictionaryEncoding.h"
#include "velox/dwio/nimble/encodings/EliasFanoEncoding.h"
#include "velox/dwio/nimble/encodings/EncodingSliceFactory.h"
#include "velox/dwio/nimble/encodings/FixedBitWidthEncoding.h"
#include "velox/dwio/nimble/encodings/ForEncoding.h"
#include "velox/dwio/nimble/encodings/FsstEncoding.h"
#include "velox/dwio/nimble/encodings/HuffmanEncoding.h"
#include "velox/dwio/nimble/encodings/MainlyConstantEncoding.h"
#include "velox/dwio/nimble/encodings/MainlyIntegerEncoding.h"
#include "velox/dwio/nimble/encodings/NullableEncoding.h"
#include "velox/dwio/nimble/encodings/PFOREncoding.h"
#include "velox/dwio/nimble/encodings/PartitionedEliasFanoEncoding.h"
#include "velox/dwio/nimble/encodings/PrefixEncoding.h"
#include "velox/dwio/nimble/encodings/RLEEncoding.h"
#include "velox/dwio/nimble/encodings/ReversedEncoding.h"
#include "velox/dwio/nimble/encodings/SequenceEncoding.h"
#include "velox/dwio/nimble/encodings/SharedDictionaryEncoding.h"
#include "velox/dwio/nimble/encodings/SimdForBitpackEncoding.h"
#include "velox/dwio/nimble/encodings/SliceEncoding.h"
#include "velox/dwio/nimble/encodings/SparseBoolEncoding.h"
#include "velox/dwio/nimble/encodings/SubIntSplitEncoding.h"
#include "velox/dwio/nimble/encodings/TrivialEncoding.h"
#include "velox/dwio/nimble/encodings/VarintEncoding.h"
#include "velox/dwio/nimble/encodings/common/EncodingLayout.h"
#include "velox/dwio/nimble/encodings/common/EncodingPrefix.h"
#include "velox/dwio/nimble/encodings/common/EncodingTypeDispatch.h"
#include "velox/dwio/nimble/encodings/deprecated/BlockBitPackingEncoding.h"
#include "velox/dwio/nimble/encodings/selection/EncodingSelection.h"
#include "velox/dwio/nimble/encodings/selection/EncodingSelectionPolicy.h"

namespace facebook::nimble {

namespace {

template <typename T>
std::span<const typename TypeTraits<T>::physicalType> toPhysicalSpan(
    std::span<const T> values) {
  return std::span<const typename TypeTraits<T>::physicalType>(
      reinterpret_cast<const typename TypeTraits<T>::physicalType*>(
          values.data()),
      values.size());
}

template <typename T>
std::unique_ptr<Encoding> createSharedDictionaryEncoding(
    velox::memory::MemoryPool& pool,
    std::string_view data,
    const std::function<void*(uint32_t)>& stringBufferFactory,
    const Encoding::Options& options,
    DataType dataType) {
  if constexpr (isSharedDictionaryType<T>()) {
    return std::make_unique<SharedDictionaryEncoding<T>>(
        pool, data, std::move(stringBufferFactory), options);
  }
  NIMBLE_INCOMPATIBLE_ENCODING(
      "Trying to deserialize a SharedDictionary stream for an incompatible "
      "data type {}.",
      dataType);
}

// Creates the encoding `data` holds, reading it with `options`. Inlined into
// both create() overloads so that neither pays an extra call.
FOLLY_ALWAYS_INLINE std::unique_ptr<Encoding> createEncoding(
    velox::memory::MemoryPool& pool,
    std::string_view data,
    const std::function<void*(uint32_t)>& stringBufferFactory,
    const Encoding::Options& options) {
  NIMBLE_CHECK_FILE(
      data.size() >= EncodingPrefix::kRowCountOffset,
      "Truncated encoding prefix.");
  // Maybe we should have a magic number of encodings too? Hrm.
  const EncodingType encodingType = EncodingPrefix::encodingType(data);
  const DataType dataType = EncodingPrefix::dataType(data);

  switch (encodingType) {
    case EncodingType::Trivial: {
      RETURN_ENCODING_BY_DATA_TYPE(TrivialEncoding, dataType);
    }
    case EncodingType::RLE: {
      RETURN_ENCODING_BY_DATA_TYPE(RLEEncoding, dataType);
    }
    case EncodingType::Dictionary: {
      RETURN_ENCODING_BY_NON_BOOL_TYPE(DictionaryEncoding, dataType);
    }
    case EncodingType::SharedDictionary: {
      NIMBLE_RETURN_BY_NON_BOOL_DATA_TYPE(
          dataType,
          T,
          createSharedDictionaryEncoding<T>(
              pool, data, stringBufferFactory, options, dataType));
    }
    case EncodingType::FixedBitWidth: {
      RETURN_ENCODING_BY_NUMERIC_TYPE(FixedBitWidthEncoding, dataType);
    }
    case EncodingType::Nullable: {
      RETURN_ENCODING_BY_DATA_TYPE(NullableEncoding, dataType);
    }
    case EncodingType::SparseBool: {
      NIMBLE_CHECK_EQ(
          dataType,
          DataType::Bool,
          "Trying to deserialize a SparseBoolEncoding with a non-bool data type.");
      return std::make_unique<SparseBoolEncoding>(
          pool, data, stringBufferFactory, options);
    }
    case EncodingType::Varint: {
      RETURN_ENCODING_BY_VARINT_TYPE(VarintEncoding, dataType);
    }
    case EncodingType::Constant: {
      RETURN_ENCODING_BY_DATA_TYPE(ConstantEncoding, dataType);
    }
    case EncodingType::MainlyConstant: {
      RETURN_ENCODING_BY_NON_BOOL_TYPE(MainlyConstantEncoding, dataType);
    }
    case EncodingType::Slice: {
      RETURN_ENCODING_BY_DATA_TYPE(SliceEncoding, dataType);
    }
    case EncodingType::Prefix: {
      NIMBLE_CHECK_EQ(
          dataType,
          DataType::String,
          "Trying to deserialize a PrefixEncoding with a non-string data type.");
      return std::make_unique<PrefixEncoding>(
          pool, data, stringBufferFactory, options);
    }
    case EncodingType::Fsst: {
      NIMBLE_CHECK_EQ(
          dataType,
          DataType::String,
          "Trying to deserialize a FsstEncoding with a non-string data type.");
      return std::make_unique<FsstEncoding>(
          pool, data, stringBufferFactory, options);
    }
    case EncodingType::MainlyInteger: {
      NIMBLE_CHECK_FILE_EQ(
          dataType, DataType::String, "MainlyInteger must be a string stream");
      return std::make_unique<MainlyIntegerEncoding>(
          pool, data, stringBufferFactory, options);
    }
    case EncodingType::Delta: {
      RETURN_ENCODING_BY_NUMERIC_TYPE(DeltaEncoding, dataType);
    }
    case EncodingType::DeltaBlock: {
      RETURN_ENCODING_BY_INTEGER_TYPE(DeltaBlockEncoding, dataType);
    }
    case EncodingType::EliasFano: {
      RETURN_ENCODING_BY_INTEGER_TYPE(EliasFanoEncoding, dataType);
    }
    case EncodingType::PartitionedEliasFano: {
      RETURN_ENCODING_BY_INTEGER_TYPE(PartitionedEliasFanoEncoding, dataType);
    }
    case EncodingType::Sequence: {
      RETURN_ENCODING_BY_INTEGER_TYPE(SequenceEncoding, dataType);
    }
    case EncodingType::Reversed: {
      // NOLINTNEXTLINE(clang-diagnostic-switch-enum)
      RETURN_ENCODING_BY_INTEGER_TYPE(ReversedEncoding, dataType);
    }
    case EncodingType::ALP: {
      switch (dataType) {
        case DataType::Float:
          return std::make_unique<ALPEncoding<float>>(
              pool, data, stringBufferFactory, options);
        case DataType::Double:
          return std::make_unique<ALPEncoding<double>>(
              pool, data, stringBufferFactory, options);
        default:
          NIMBLE_INCOMPATIBLE_ENCODING(
              "ALP encoding only supports float and double data types, got {}.",
              dataType);
      }
    }
    case EncodingType::ALPRD: {
      switch (dataType) {
        case DataType::Float:
          return std::make_unique<ALPRDEncoding<float>>(
              pool, data, stringBufferFactory, options);
        case DataType::Double:
          return std::make_unique<ALPRDEncoding<double>>(
              pool, data, stringBufferFactory, options);
        default:
          NIMBLE_INCOMPATIBLE_ENCODING(
              "ALPRD encoding only supports float and double data types, got {}.",
              dataType);
      }
    }
    case EncodingType::BlockBitPacking: {
      RETURN_ENCODING_BY_NUMERIC_TYPE(
          deprecated::BlockBitPackingEncoding, dataType);
    }
    case EncodingType::BlockBitPackingV2: {
      RETURN_ENCODING_BY_NUMERIC_TYPE(BlockBitPackingV2Encoding, dataType);
    }
    case EncodingType::PFOR: {
      RETURN_ENCODING_BY_NUMERIC_TYPE(PFOREncoding, dataType);
    }
    case EncodingType::SimdForBitpack: {
      RETURN_ENCODING_BY_NUMERIC_TYPE(SimdForBitpackEncoding, dataType);
    }
    case EncodingType::SubIntSplit: {
      RETURN_ENCODING_BY_WIDE_NUMERIC_TYPE(SubIntSplitEncoding, dataType);
    }
    case EncodingType::Huffman: {
      RETURN_ENCODING_BY_INTEGER_TYPE(HuffmanEncoding, dataType);
    }
    case EncodingType::FOR: {
      RETURN_ENCODING_BY_INTEGER_TYPE(ForEncoding, dataType);
    }
    default: {
      NIMBLE_CHECK_FILE_NE(
          encodingType,
          kRemovedBitRangeSplitEncodingType,
          "BitRangeSplit encoding was removed; rewrite the data with "
          "SubIntSplit");
      NIMBLE_UNREACHABLE(
          "Trying to deserialize invalid EncodingType:{} -- garbage input?",
          static_cast<int>(encodingType));
    }
  }
}

} // namespace

std::unique_ptr<Encoding> EncodingFactory::create(
    velox::memory::MemoryPool& pool,
    std::string_view data,
    std::function<void*(uint32_t)> stringBufferFactory) const {
  return createEncoding(pool, data, stringBufferFactory, options_);
}

std::unique_ptr<Encoding> EncodingFactory::create(
    velox::memory::MemoryPool& pool,
    std::string_view data,
    std::function<void*(uint32_t)> stringBufferFactory,
    const Encoding::Options& options) const {
  return createEncoding(pool, data, stringBufferFactory, options);
}

std::string_view EncodingFactory::slice(
    std::string_view encoded,
    uint32_t offset,
    uint32_t length,
    Buffer& buffer,
    const Encoding::Options& options) {
  return EncodingSliceFactory::slice(encoded, offset, length, buffer, options);
}

std::string_view EncodingFactory::slice(
    std::string_view encoded,
    uint32_t offset,
    uint32_t length,
    int64_t valueDelta,
    Buffer& buffer,
    const Encoding::Options& options) {
  ScopedEncodingBuffer scopedBuffer{
      &buffer.getMemoryPool(), options.encodingBufferPool};
  const auto sliced =
      slice(encoded, offset, length, scopedBuffer.get(), options);
  const auto dataType = EncodingPrefix::dataType(encoded);
  NIMBLE_RETURN_BY_INTEGER_DATA_TYPE_OR(
      dataType,
      T,
      SliceEncoding<T>::wrap(
          sliced, /*offset=*/0, length, buffer, valueDelta, options),
      NIMBLE_FAIL("A value delta requires an integer stream: {}", dataType));
}

template <typename T>
std::string_view EncodingFactory::encode(
    std::unique_ptr<EncodingSelectionPolicy<T>>&& selectorPolicy,
    std::span<const T> values,
    Buffer& buffer,
    const Encoding::Options& options) {
  using physicalType = typename TypeTraits<T>::physicalType;
  auto physicalValues = toPhysicalSpan(values);
  auto statistics = Statistics<physicalType>::create(physicalValues);
  auto selectionResult =
      selectorPolicy->select(physicalValues, statistics, options);
  EncodingSelection<physicalType> selection{
      std::move(selectionResult),
      std::move(statistics),
      std::move(selectorPolicy)};
  return EncodingFactory::encode<T>(
      std::move(selection), physicalValues, buffer, options);
}

// The encoding layout is honored, except for nullable encodings, which are
// replaced with the appropriate nullable encoding.
template <typename T>
std::string_view EncodingFactory::encodeWithCapturedLayout(
    std::string_view encodedLayoutSource,
    std::span<const T> values,
    Buffer& buffer,
    const Encoding::Options& options,
    std::string_view missingChildContext) {
  auto policy = std::make_unique<ReplayedEncodingSelectionPolicy<T>>(
      EncodingLayoutCapture::capture(encodedLayoutSource, options),
      CompressionOptions{},
      [missingChildContext](
          DataType dataType) -> std::unique_ptr<EncodingSelectionPolicyBase> {
        NIMBLE_FAIL(
            "{} is missing nested child for {}.",
            missingChildContext,
            dataType);
      });
  return EncodingFactory::encode<T>(std::move(policy), values, buffer, options);
}

template <typename T>
std::string_view EncodingFactory::encodeNullable(
    std::unique_ptr<EncodingSelectionPolicy<T>>&& selectorPolicy,
    std::span<const T> values,
    std::span<const bool> nulls,
    Buffer& buffer,
    const Encoding::Options& options) {
  using physicalType = typename TypeTraits<T>::physicalType;
  auto physicalValues = toPhysicalSpan(values);
  auto statistics = Statistics<physicalType>::create(physicalValues);
  auto selectionResult = selectorPolicy->selectNullable(
      physicalValues, nulls, statistics, options);
  EncodingSelection<physicalType> selection{
      std::move(selectionResult),
      std::move(statistics),
      std::move(selectorPolicy)};
  return EncodingFactory::encodeNullable<T>(
      std::move(selection), physicalValues, nulls, buffer, options);
}

template <typename T>
std::string_view EncodingFactory::encode(
    EncodingSelection<typename TypeTraits<T>::physicalType>&& selection,
    std::span<const typename TypeTraits<T>::physicalType> values,
    Buffer& buffer,
    const Encoding::Options& options) {
  using physicalType = typename TypeTraits<T>::physicalType;
  auto castedValues = toPhysicalSpan(values);
  switch (selection.encodingType()) {
    case EncodingType::Constant: {
      return ConstantEncoding<T>::encode(
          selection, castedValues, buffer, options);
    }
    case EncodingType::Trivial: {
      return TrivialEncoding<T>::encode(
          selection, castedValues, buffer, options);
    }
    case EncodingType::RLE: {
      return RLEEncoding<T>::encode(selection, castedValues, buffer, options);
    }
    case EncodingType::Dictionary: {
      if constexpr (std::is_same<T, bool>::value) {
        NIMBLE_INCOMPATIBLE_ENCODING(
            "Dictionary encoding cannot be used for boolean data.");
      }
      if (castedValues.empty()) {
        // A replayed Dictionary layout can land on an empty stream (e.g. a
        // MainlyConstant whose OtherValues are all the common value). Reject it
        // as an incompatible encoding -- like the other data-requiring
        // encodings here -- so the writer retries without the captured layout
        // instead of aborting on an empty dictionary.
        NIMBLE_INCOMPATIBLE_ENCODING(
            "Dictionary encoding cannot be used with 0 rows.");
      }
      return DictionaryEncoding<T>::encode(
          selection, castedValues, buffer, options);
    }
    case EncodingType::SharedDictionary: {
      if constexpr (isSharedDictionaryType<T>()) {
        const auto& sharedDictionaryInput = selection.sharedDictionaryInput();
        NIMBLE_CHECK(
            sharedDictionaryInput.has_value(),
            "SharedDictionary encoding requires writer-provided dictionary "
            "indices.");
        const auto& inDictionary = sharedDictionaryInput->inDictionary;
        // The values the dictionary misses, in row order.
        Vector<T> exceptions{&buffer.getMemoryPool()};
        if (inDictionary.empty()) {
          NIMBLE_CHECK_EQ(
              sharedDictionaryInput->indices.size(),
              castedValues.size(),
              "SharedDictionary index count differs from value count.");
        } else {
          NIMBLE_CHECK_EQ(
              inDictionary.size(),
              castedValues.size(),
              "SharedDictionary in-dictionary flag count differs from value "
              "count.");
          for (size_t i = 0; i < castedValues.size(); ++i) {
            if (!inDictionary[i]) {
              exceptions.push_back(
                  detail::castFromPhysicalType<T>(castedValues[i]));
            }
          }
        }
        // Temporary. The policy creator gets only a data type, so the children
        // are told apart by data type and creation order. encode() creates
        // them in order: indices (unless every row is a miss), inDictionary,
        // then exceptions. Uint32 exceptions follow the indices.
        // TODO: Remove this when shared dictionary children get their
        // identifiers through encodeNested.
        bool indicesPending =
            !sharedDictionaryInput->indices.empty() || exceptions.empty();
        EncodingSelectionPolicyCreator nestedPolicyCreator =
            [&selection, &indicesPending](DataType nestedDataType)
            -> std::unique_ptr<EncodingSelectionPolicyBase> {
          if (nestedDataType == DataType::Uint32 && indicesPending) {
            indicesPending = false;
            return selection.template createNestedPolicy<uint32_t>(
                EncodingType::SharedDictionary,
                EncodingIdentifiers::SharedDictionary::Indices);
          }
          if (nestedDataType == DataType::Bool) {
            return selection.template createNestedPolicy<bool>(
                EncodingType::SharedDictionary,
                EncodingIdentifiers::SharedDictionary::InDictionary);
          }
          NIMBLE_CHECK_EQ(
              nestedDataType,
              TypeTraits<T>::dataType,
              "SharedDictionary exceptions must use the stream data type.");
          return selection.template createNestedPolicy<T>(
              EncodingType::SharedDictionary,
              EncodingIdentifiers::SharedDictionary::Exceptions);
        };
        return SharedDictionaryEncoding<T>::encode(
            sharedDictionaryInput->indices,
            inDictionary,
            std::span<const T>{exceptions.data(), exceptions.size()},
            nestedPolicyCreator,
            buffer,
            options);
      }
      NIMBLE_INCOMPATIBLE_ENCODING(
          "SharedDictionary encoding only supports integer or string data "
          "types.");
    }
    case EncodingType::FixedBitWidth: {
      if constexpr (isNumericType<physicalType>()) {
        return FixedBitWidthEncoding<T>::encode(
            selection, castedValues, buffer, options);
      }
      NIMBLE_INCOMPATIBLE_ENCODING(
          "FixedBitWidth encoding should not be selected for non-numeric data types.");
    }
    case EncodingType::Varint: {
      // TODO: we can support floating point types, but currently Statistics
      // doesn't calculate buckets for floating point types. We should convert
      // floating point types to their physical type, and then Statistics and
      // Varint encoding will just work.
      if constexpr (
          isNumericType<physicalType>() &&
          (sizeof(physicalType) == 4 || sizeof(T) == 8)) {
        return VarintEncoding<T>::encode(
            selection, castedValues, buffer, options);
      }
      NIMBLE_INCOMPATIBLE_ENCODING(
          "Varint encoding can only be selected for large numeric data types.");
    }
    case EncodingType::MainlyConstant: {
      if constexpr (!std::is_same<T, bool>::value) {
        return MainlyConstantEncoding<T>::encode(
            selection, castedValues, buffer, options);
      }
      NIMBLE_INCOMPATIBLE_ENCODING(
          "MainlyConstant encoding should not be selected for bool data types.");
    }
    case EncodingType::SparseBool: {
      if constexpr (std::is_same<T, bool>::value) {
        return SparseBoolEncoding::encode(
            selection, castedValues, buffer, options);
      }
      NIMBLE_INCOMPATIBLE_ENCODING(
          "SparseBool encoding should not be selected for non-bool data types.");
    }
    case EncodingType::Prefix: {
      if constexpr (std::is_same<T, std::string_view>::value) {
        return PrefixEncoding::encode(selection, castedValues, buffer, options);
      }
      NIMBLE_INCOMPATIBLE_ENCODING(
          "Prefix encoding should only be selected for string_view data types.");
    }
    case EncodingType::Fsst: {
      if constexpr (std::is_same<T, std::string_view>::value) {
        return FsstEncoding::encode(selection, castedValues, buffer, options);
      }
      NIMBLE_INCOMPATIBLE_ENCODING(
          "Fsst encoding should only be selected for string_view data types.");
    }
    case EncodingType::MainlyInteger: {
      if constexpr (std::is_same_v<T, std::string_view>) {
        return MainlyIntegerEncoding::encode(
            selection, castedValues, buffer, options);
      }
      NIMBLE_INCOMPATIBLE_ENCODING(
          "MainlyInteger encoding should only be selected for string_view data types.");
    }
    case EncodingType::Delta: {
      if constexpr (isNumericType<physicalType>()) {
        return DeltaEncoding<T>::encode(
            selection, castedValues, buffer, options);
      }
      NIMBLE_INCOMPATIBLE_ENCODING(
          "Delta encoding should not be selected for non-numeric data type: {}.",
          TypeTraits<T>::dataType);
    }
    case EncodingType::DeltaBlock: {
      if constexpr (isIntegralType<T>()) {
        return DeltaBlockEncoding<T>::encode(
            selection, castedValues, buffer, options);
      }
      NIMBLE_INCOMPATIBLE_ENCODING(
          "DeltaBlock encoding only supports integral data types, got {}.",
          TypeTraits<T>::dataType);
    }
    case EncodingType::EliasFano: {
      if constexpr (isIntegralType<T>()) {
        return EliasFanoEncoding<T>::encode(
            selection, castedValues, buffer, options);
      }
      NIMBLE_INCOMPATIBLE_ENCODING(
          "EliasFano encoding only supports integral data types, got {}.",
          TypeTraits<T>::dataType);
    }
    case EncodingType::PartitionedEliasFano: {
      if constexpr (isIntegralType<T>()) {
        return PartitionedEliasFanoEncoding<T>::encode(
            selection, castedValues, buffer, options);
      }
      NIMBLE_INCOMPATIBLE_ENCODING(
          "PartitionedEliasFano encoding only supports integral data types, got {}.",
          TypeTraits<T>::dataType);
    }
    case EncodingType::Sequence: {
      if constexpr (isIntegralType<T>()) {
        return SequenceEncoding<T>::encode(
            selection, castedValues, buffer, options);
      }
      NIMBLE_INCOMPATIBLE_ENCODING(
          "Sequence encoding only supports integral data types, got {}.",
          TypeTraits<T>::dataType);
    }
    case EncodingType::ALP: {
      if constexpr (isFloatingPointType<T>()) {
        return ALPEncoding<T>::encode(selection, castedValues, buffer, options);
      }
      NIMBLE_INCOMPATIBLE_ENCODING(
          "ALP encoding should only be selected for float or double data types, got {}.",
          TypeTraits<T>::dataType);
    }
    case EncodingType::ALPRD: {
      if constexpr (isFloatingPointType<T>()) {
        return ALPRDEncoding<T>::encode(
            selection, castedValues, buffer, options);
      }
      NIMBLE_INCOMPATIBLE_ENCODING(
          "ALPRD encoding only supports float and double data types, got {}.",
          TypeTraits<T>::dataType);
    }
    case EncodingType::BlockBitPacking: {
      if constexpr (isNumericType<physicalType>()) {
        return deprecated::BlockBitPackingEncoding<T>::encode(
            selection, castedValues, buffer, options);
      }
      NIMBLE_INCOMPATIBLE_ENCODING(
          "BlockBitPacking encoding should not be selected for non-numeric data types.");
    }
    case EncodingType::BlockBitPackingV2: {
      if constexpr (isNumericType<physicalType>()) {
        return BlockBitPackingV2Encoding<T>::encode(
            selection, castedValues, buffer, options);
      }
      NIMBLE_INCOMPATIBLE_ENCODING(
          "BlockBitPackingV2 encoding should not be selected for non-numeric data types.");
    }
    case EncodingType::PFOR: {
      if constexpr (isIntegralType<physicalType>()) {
        return PFOREncoding<T>::encode(
            selection, castedValues, buffer, options);
      }
      NIMBLE_INCOMPATIBLE_ENCODING(
          "PFOR encoding should not be selected for non-integral data type: {}.",
          TypeTraits<T>::dataType);
    }
    case EncodingType::SimdForBitpack: {
      if constexpr (isIntegralType<physicalType>()) {
        return SimdForBitpackEncoding<T>::encode(
            selection, castedValues, buffer, options);
      }
      NIMBLE_INCOMPATIBLE_ENCODING(
          "SimdForBitpack encoding only supports integral data types, got {}.",
          TypeTraits<T>::dataType);
    }
    // Reachable only when something names SubIntSplit explicitly, such as an
    // encoding-layout replay or a benchmark. EncodingSizeEstimation has no
    // SubIntSplit case, so estimateSize() returns nullopt for it and the
    // selection policy skips it as incompatible -- default selection can never
    // land here.
    case EncodingType::SubIntSplit: {
      if constexpr (
          isNumericType<physicalType>() &&
          (sizeof(physicalType) == 4 || sizeof(physicalType) == 8)) {
        return SubIntSplitEncoding<T>::encode(
            selection, castedValues, buffer, options);
      }
      NIMBLE_INCOMPATIBLE_ENCODING(
          "SubIntSplit encoding only supports 32- and 64-bit numeric data "
          "types, got {}.",
          TypeTraits<T>::dataType);
    }
    case EncodingType::Reversed: {
      if constexpr (isIntegralType<T>()) {
        return ReversedEncoding<T>::encode(
            selection, castedValues, buffer, options);
      }
      NIMBLE_INCOMPATIBLE_ENCODING(
          "Reversed encoding only supports integral data types, got {}.",
          TypeTraits<T>::dataType);
    }
    case EncodingType::Huffman: {
      if constexpr (isIntegralType<physicalType>()) {
        return HuffmanEncoding<T>::encode(
            selection, castedValues, buffer, options);
      }
      NIMBLE_INCOMPATIBLE_ENCODING(
          "Huffman encoding only supports integral data types, got {}.",
          TypeTraits<T>::dataType);
    }
    case EncodingType::FOR: {
      if constexpr (isIntegralType<physicalType>()) {
        return ForEncoding<T>::encode(selection, castedValues, buffer, options);
      }
      NIMBLE_INCOMPATIBLE_ENCODING(
          "FOR encoding only supports integral data types, got {}.",
          TypeTraits<T>::dataType);
    }
    default: {
      NIMBLE_UNSUPPORTED(
          "Encoding {} is not supported.", selection.encodingType());
    }
  }
}

template <typename T>
std::string_view EncodingFactory::encodeNullable(
    EncodingSelection<typename TypeTraits<T>::physicalType>&& selection,
    std::span<const typename TypeTraits<T>::physicalType> values,
    std::span<const bool> nulls,
    Buffer& buffer,
    const Encoding::Options& options) {
  auto physicalValues = toPhysicalSpan(values);
  switch (selection.encodingType()) {
    case EncodingType::Nullable: {
      return NullableEncoding<T>::encodeNullable(
          selection, physicalValues, nulls, buffer, options);
    }
    case EncodingType::SharedDictionary: {
      if constexpr (isSharedDictionaryType<T>()) {
        return SharedDictionaryEncoding<T>::encodeNullable(
            std::move(selection), physicalValues, nulls, buffer, options);
      }
      NIMBLE_INCOMPATIBLE_ENCODING(
          "SharedDictionary encoding only supports integer or string data "
          "types.");
    }
    default: {
      NIMBLE_UNSUPPORTED(
          "Encoding {} is not supported for nullable data.",
          selection.encodingType());
    }
  }
}

#define DEFINE_TEMPLATES(type)                                                 \
  template std::string_view EncodingFactory::encode<type>(                     \
      std::unique_ptr<EncodingSelectionPolicy<type>> && selectorPolicy,        \
      std::span<const type> values,                                            \
      Buffer & buffer,                                                         \
      const Encoding::Options& options);                                       \
  template std::string_view EncodingFactory::encodeWithCapturedLayout<type>(   \
      std::string_view encodedLayoutSource,                                    \
      std::span<const type> values,                                            \
      Buffer & buffer,                                                         \
      const Encoding::Options& options,                                        \
      std::string_view missingChildContext);                                   \
  template std::string_view EncodingFactory::encodeNullable<type>(             \
      std::unique_ptr<EncodingSelectionPolicy<type>> && selectorPolicy,        \
      std::span<const type> values,                                            \
      std::span<const bool> nulls,                                             \
      Buffer & buffer,                                                         \
      const Encoding::Options& options);                                       \
  template std::string_view EncodingFactory::encode<type>(                     \
      EncodingSelection<typename TypeTraits<type>::physicalType> && selection, \
      std::span<const typename TypeTraits<type>::physicalType> values,         \
      Buffer & buffer,                                                         \
      const Encoding::Options& options);                                       \
  template std::string_view EncodingFactory::encodeNullable<type>(             \
      EncodingSelection<typename TypeTraits<type>::physicalType> && selection, \
      std::span<const typename TypeTraits<type>::physicalType> values,         \
      std::span<const bool> nulls,                                             \
      Buffer & buffer,                                                         \
      const Encoding::Options& options);

DEFINE_TEMPLATES(int8_t);
DEFINE_TEMPLATES(uint8_t);
DEFINE_TEMPLATES(int16_t);
DEFINE_TEMPLATES(uint16_t);
DEFINE_TEMPLATES(int32_t);
DEFINE_TEMPLATES(uint32_t);
DEFINE_TEMPLATES(int64_t);
DEFINE_TEMPLATES(uint64_t);
DEFINE_TEMPLATES(float);
DEFINE_TEMPLATES(double);
DEFINE_TEMPLATES(bool);
DEFINE_TEMPLATES(std::string_view);

} // namespace facebook::nimble
