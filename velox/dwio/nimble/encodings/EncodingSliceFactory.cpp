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
#include "velox/dwio/nimble/encodings/EncodingSliceFactory.h"

#include <algorithm>
#include <span>
#include <vector>

#include "velox/dwio/nimble/common/DataTypeDispatch.h"
#include "velox/dwio/nimble/common/NimbleException.h"
#include "velox/dwio/nimble/common/Vector.h"
#include "velox/dwio/nimble/encodings/ALPEncoding.h"
#include "velox/dwio/nimble/encodings/ALPRDEncoding.h"
#include "velox/dwio/nimble/encodings/BlockBitPackingV2Encoding.h"
#include "velox/dwio/nimble/encodings/ConstantEncoding.h"
#include "velox/dwio/nimble/encodings/DeltaBlockEncoding.h"
#include "velox/dwio/nimble/encodings/DictionaryEncoding.h"
#include "velox/dwio/nimble/encodings/EliasFanoEncoding.h"
#include "velox/dwio/nimble/encodings/FixedBitWidthEncoding.h"
#include "velox/dwio/nimble/encodings/ForEncoding.h"
#include "velox/dwio/nimble/encodings/FsstEncoding.h"
#include "velox/dwio/nimble/encodings/MainlyConstantEncoding.h"
#include "velox/dwio/nimble/encodings/NullableEncoding.h"
#include "velox/dwio/nimble/encodings/PFOREncoding.h"
#include "velox/dwio/nimble/encodings/PartitionedEliasFanoEncoding.h"
#include "velox/dwio/nimble/encodings/RLEEncoding.h"
#include "velox/dwio/nimble/encodings/ReversedEncoding.h"
#include "velox/dwio/nimble/encodings/SequenceEncoding.h"
#include "velox/dwio/nimble/encodings/SharedDictionaryEncoding.h"
#include "velox/dwio/nimble/encodings/SimdForBitpackEncoding.h"
#include "velox/dwio/nimble/encodings/SliceEncoding.h"
#include "velox/dwio/nimble/encodings/SparseBoolEncoding.h"
#include "velox/dwio/nimble/encodings/TrivialEncoding.h"
#include "velox/dwio/nimble/encodings/VarintEncoding.h"
#include "velox/dwio/nimble/encodings/common/EncodingFactory.h"
#include "velox/dwio/nimble/encodings/common/EncodingLayout.h"
#include "velox/dwio/nimble/encodings/common/EncodingPrefix.h"
#include "velox/dwio/nimble/encodings/common/EncodingPrimitives.h"
#include "velox/dwio/nimble/encodings/common/EncodingTypeDispatch.h"
#include "velox/dwio/nimble/encodings/deprecated/BlockBitPackingEncoding.h"
#include "velox/dwio/nimble/encodings/selection/EncodingSelectionPolicy.h"

namespace facebook::nimble {
namespace {

// Encodes 'values' with the root encoding of 'encodingLayout' and selects the
// encodings of the child streams. 'values' are a range: a non-empty run of rows
// of the stream that 'encodingLayout' was captured from. A range still fits the
// root encoding: a run of a constant, arithmetic or non-decreasing stream is
// one too. The child streams of a range are computed from its values, so they
// can break what the child encodings in 'encodingLayout' need. For example, a
// dictionary alphabet {1, 2, 3, 4, 5} fits Sequence, but the alphabet of a
// range that holds only 1, 3 and 4 does not. The range also cuts runs of an RLE
// child, and adds its first row to the restatements of a Delta child.
template <typename T>
std::string_view encodeWithRootLayout(
    const EncodingLayout& encodingLayout,
    std::span<const T> values,
    Buffer& buffer,
    const Encoding::Options& options) {
  EncodingLayout rootLayout{
      encodingLayout.encodingType(),
      encodingLayout.config(),
      encodingLayout.compressionType(),
      std::vector<std::optional<const EncodingLayout>>(
          encodingLayout.childrenCount(), std::nullopt)};
  auto policy = std::make_unique<ReplayedEncodingSelectionPolicy<T>>(
      std::move(rootLayout),
      CompressionOptions{},
      // Selects the encodings of the child streams, which 'rootLayout' leaves
      // out, from the default encodings and leaves them uncompressed. The slice
      // API takes neither read factors nor compression options, and trying
      // compression on each candidate costs several times the rest of the
      // slice.
      // TODO: Take an encoding selection policy factory from the caller, so the
      // child streams use the read factors and compression options of the
      // caller.
      [](DataType dataType) -> std::unique_ptr<EncodingSelectionPolicyBase> {
        return ManualEncodingSelectionPolicyFactory{
            ManualEncodingSelectionPolicyFactory::defaultEncodingReadFactors(),
            /*compressionOptions=*/std::nullopt}
            .createPolicy(dataType);
      });
  return EncodingFactory::encode<T>(std::move(policy), values, buffer, options);
}

template <typename T>
std::string_view sliceByMaterializing(
    std::string_view encoded,
    uint32_t offset,
    uint32_t length,
    Buffer& buffer,
    const Encoding::Options& options) {
  using physicalType = typename TypeTraits<T>::physicalType;
  auto* pool = &buffer.getMemoryPool();
  ScopedEncodingBuffer scopedBuffer{pool, options.encodingBufferPool};
  ScopedVector<physicalType> physicalValues{length, pool, options.bufferPool};

  auto encoding = EncodingFactory{options}.create(
      *pool, encoded, [&scopedBuffer](uint32_t size) -> void* {
        return scopedBuffer.get().reserve(size);
      });
  encoding->skip(offset);
  encoding->materialize(length, physicalValues->data());

  return encodeWithRootLayout<T>(
      EncodingLayoutCapture::capture(encoded, options),
      {reinterpret_cast<const T*>(physicalValues->data()),
       physicalValues->size()},
      buffer,
      options);
}

std::string_view sliceByMaterializing(
    std::string_view encoded,
    EncodingType encodingType,
    DataType dataType,
    uint32_t offset,
    uint32_t length,
    Buffer& buffer,
    const Encoding::Options& options) {
  NIMBLE_CHECK_NE(
      encodingType,
      EncodingType::Nullable,
      "Slicing nullable {} encoding by materializing is not supported.",
      encodingType);
  NIMBLE_RETURN_BY_DATA_TYPE(
      dataType,
      T,
      sliceByMaterializing<T>(encoded, offset, length, buffer, options));
}

std::string_view sliceDeltaBlock(
    std::string_view encoded,
    DataType dataType,
    uint32_t offset,
    uint32_t length,
    Buffer& buffer,
    const Encoding::Options& options) {
  NIMBLE_RETURN_BY_INTEGER_DATA_TYPE(
      dataType,
      T,
      DeltaBlockEncoding<T>::slice(encoded, offset, length, buffer, options));
}

std::string_view sliceNullable(
    std::string_view encoded,
    DataType dataType,
    uint32_t offset,
    uint32_t length,
    Buffer& buffer,
    const Encoding::Options& options) {
  NIMBLE_RETURN_BY_DATA_TYPE(
      dataType,
      T,
      NullableEncoding<T>::slice(encoded, offset, length, buffer, options));
}

std::string_view sliceMainlyConstant(
    std::string_view encoded,
    DataType dataType,
    uint32_t offset,
    uint32_t length,
    Buffer& buffer,
    const Encoding::Options& options) {
  NIMBLE_RETURN_BY_NON_BOOL_DATA_TYPE(
      dataType,
      T,
      MainlyConstantEncoding<T>::slice(
          encoded, offset, length, buffer, options));
}

std::string_view sliceSlice(
    std::string_view encoded,
    DataType dataType,
    uint32_t offset,
    uint32_t length,
    Buffer& buffer,
    const Encoding::Options& options) {
  NIMBLE_RETURN_BY_DATA_TYPE(
      dataType,
      T,
      SliceEncoding<T>::slice(encoded, offset, length, buffer, options));
}

std::string_view sliceTrivial(
    std::string_view encoded,
    DataType dataType,
    uint32_t offset,
    uint32_t length,
    Buffer& buffer,
    const Encoding::Options& options) {
  NIMBLE_RETURN_BY_DATA_TYPE(
      dataType,
      T,
      TrivialEncoding<T>::slice(encoded, offset, length, buffer, options));
}

std::string_view sliceRLE(
    std::string_view encoded,
    DataType dataType,
    uint32_t offset,
    uint32_t length,
    Buffer& buffer,
    const Encoding::Options& options) {
  NIMBLE_RETURN_BY_DATA_TYPE(
      dataType,
      T,
      RLEEncoding<T>::slice(encoded, offset, length, buffer, options));
}

std::string_view sliceConstant(
    std::string_view encoded,
    DataType dataType,
    uint32_t offset,
    uint32_t length,
    Buffer& buffer,
    const Encoding::Options& options) {
  NIMBLE_RETURN_BY_DATA_TYPE(
      dataType,
      T,
      ConstantEncoding<T>::slice(encoded, offset, length, buffer, options));
}

std::string_view sliceDictionary(
    std::string_view encoded,
    DataType dataType,
    uint32_t offset,
    uint32_t length,
    Buffer& buffer,
    const Encoding::Options& options) {
  NIMBLE_RETURN_BY_NON_BOOL_DATA_TYPE(
      dataType,
      T,
      DictionaryEncoding<T>::slice(encoded, offset, length, buffer, options));
}

template <typename T>
std::string_view sliceSharedDictionaryTyped(
    std::string_view encoded,
    uint32_t offset,
    uint32_t length,
    Buffer& buffer,
    const Encoding::Options& options,
    DataType dataType) {
  if constexpr (isSharedDictionaryType<T>()) {
    return SharedDictionaryEncoding<T>::slice(
        encoded, offset, length, buffer, options);
  }
  NIMBLE_INCOMPATIBLE_ENCODING(
      "Cannot slice SharedDictionary encoding for an incompatible data type "
      "{}.",
      dataType);
}

std::string_view sliceSharedDictionary(
    std::string_view encoded,
    DataType dataType,
    uint32_t offset,
    uint32_t length,
    Buffer& buffer,
    const Encoding::Options& options) {
  NIMBLE_RETURN_BY_NON_BOOL_DATA_TYPE(
      dataType,
      T,
      sliceSharedDictionaryTyped<T>(
          encoded, offset, length, buffer, options, dataType));
}

std::string_view sliceFixedBitWidth(
    std::string_view encoded,
    DataType dataType,
    uint32_t offset,
    uint32_t length,
    Buffer& buffer,
    const Encoding::Options& options) {
  NIMBLE_RETURN_BY_NUMERIC_DATA_TYPE(
      dataType,
      T,
      FixedBitWidthEncoding<T>::slice(
          encoded, offset, length, buffer, options));
}

std::string_view sliceBlockBitPacking(
    std::string_view encoded,
    DataType dataType,
    uint32_t offset,
    uint32_t length,
    Buffer& buffer,
    const Encoding::Options& options) {
  NIMBLE_RETURN_BY_NUMERIC_DATA_TYPE(
      dataType,
      T,
      deprecated::BlockBitPackingEncoding<T>::slice(
          encoded, offset, length, buffer, options));
}

std::string_view sliceBlockBitPackingV2(
    std::string_view encoded,
    DataType dataType,
    uint32_t offset,
    uint32_t length,
    Buffer& buffer,
    const Encoding::Options& options) {
  NIMBLE_RETURN_BY_NUMERIC_DATA_TYPE(
      dataType,
      T,
      BlockBitPackingV2Encoding<T>::slice(
          encoded, offset, length, buffer, options));
}

std::string_view sliceVarint(
    std::string_view encoded,
    DataType dataType,
    uint32_t offset,
    uint32_t length,
    Buffer& buffer,
    const Encoding::Options& options) {
  switch (dataType) {
    case DataType::Int32:
      return VarintEncoding<int32_t>::slice(
          encoded, offset, length, buffer, options);
    case DataType::Uint32:
      return VarintEncoding<uint32_t>::slice(
          encoded, offset, length, buffer, options);
    case DataType::Int64:
      return VarintEncoding<int64_t>::slice(
          encoded, offset, length, buffer, options);
    case DataType::Uint64:
      return VarintEncoding<uint64_t>::slice(
          encoded, offset, length, buffer, options);
    case DataType::Float:
      return VarintEncoding<float>::slice(
          encoded, offset, length, buffer, options);
    case DataType::Double:
      return VarintEncoding<double>::slice(
          encoded, offset, length, buffer, options);
    case DataType::Undefined:
    case DataType::Int8:
    case DataType::Uint8:
    case DataType::Int16:
    case DataType::Uint16:
    case DataType::Bool:
    case DataType::String:
    default:
      NIMBLE_INCOMPATIBLE_ENCODING(
          "Varint encoding only supports 4 and 8 byte numeric types, got {}.",
          dataType);
  }
}

std::string_view sliceEliasFano(
    std::string_view encoded,
    DataType dataType,
    uint32_t offset,
    uint32_t length,
    Buffer& buffer,
    const Encoding::Options& options) {
  NIMBLE_RETURN_BY_INTEGER_DATA_TYPE(
      dataType,
      T,
      EliasFanoEncoding<T>::slice(encoded, offset, length, buffer, options));
}

std::string_view sliceSequence(
    std::string_view encoded,
    DataType dataType,
    uint32_t offset,
    uint32_t length,
    Buffer& buffer,
    const Encoding::Options& options) {
  NIMBLE_RETURN_BY_INTEGER_DATA_TYPE(
      dataType,
      T,
      SequenceEncoding<T>::slice(encoded, offset, length, buffer, options));
}

std::string_view slicePartitionedEliasFano(
    std::string_view encoded,
    DataType dataType,
    uint32_t offset,
    uint32_t length,
    Buffer& buffer,
    const Encoding::Options& options) {
  NIMBLE_RETURN_BY_INTEGER_DATA_TYPE(
      dataType,
      T,
      PartitionedEliasFanoEncoding<T>::slice(
          encoded, offset, length, buffer, options));
}

std::string_view sliceReversed(
    std::string_view encoded,
    DataType dataType,
    uint32_t offset,
    uint32_t length,
    Buffer& buffer,
    const Encoding::Options& options) {
  // NOLINTNEXTLINE(clang-diagnostic-switch-enum)
  NIMBLE_RETURN_BY_INTEGER_DATA_TYPE(
      dataType,
      T,
      ReversedEncoding<T>::slice(encoded, offset, length, buffer, options));
}

std::string_view slicePFOR(
    std::string_view encoded,
    DataType dataType,
    uint32_t offset,
    uint32_t length,
    Buffer& buffer,
    const Encoding::Options& options) {
  NIMBLE_RETURN_BY_NUMERIC_DATA_TYPE(
      dataType,
      T,
      PFOREncoding<T>::slice(encoded, offset, length, buffer, options));
}

std::string_view sliceSimdForBitpack(
    std::string_view encoded,
    DataType dataType,
    uint32_t offset,
    uint32_t length,
    Buffer& buffer,
    const Encoding::Options& options) {
  NIMBLE_RETURN_BY_NUMERIC_DATA_TYPE(
      dataType,
      T,
      SimdForBitpackEncoding<T>::slice(
          encoded, offset, length, buffer, options));
}

std::string_view sliceFOR(
    std::string_view encoded,
    DataType dataType,
    uint32_t offset,
    uint32_t length,
    Buffer& buffer,
    const Encoding::Options& options) {
  NIMBLE_RETURN_BY_INTEGER_DATA_TYPE(
      dataType,
      T,
      ForEncoding<T>::slice(encoded, offset, length, buffer, options));
}

std::string_view sliceFsst(
    std::string_view encoded,
    DataType dataType,
    uint32_t offset,
    uint32_t length,
    Buffer& buffer,
    const Encoding::Options& options) {
  NIMBLE_CHECK_EQ(
      dataType,
      DataType::String,
      "Trying to slice FsstEncoding with a non-string data type.");
  return FsstEncoding::slice(encoded, offset, length, buffer, options);
}

std::string_view sliceALPRD(
    std::string_view encoded,
    DataType dataType,
    uint32_t offset,
    uint32_t length,
    Buffer& buffer,
    const Encoding::Options& options) {
  NIMBLE_RETURN_BY_FLOATING_POINT_DATA_TYPE_OR(
      dataType,
      T,
      ALPRDEncoding<T>::slice(encoded, offset, length, buffer, options),
      NIMBLE_INCOMPATIBLE_ENCODING(
          "ALPRD encoding only supports float and double data types, got {}.",
          dataType));
}

std::string_view sliceALP(
    std::string_view encoded,
    DataType dataType,
    uint32_t offset,
    uint32_t length,
    Buffer& buffer,
    const Encoding::Options& options) {
  NIMBLE_RETURN_BY_FLOATING_POINT_DATA_TYPE_OR(
      dataType,
      T,
      ALPEncoding<T>::slice(encoded, offset, length, buffer, options),
      NIMBLE_INCOMPATIBLE_ENCODING(
          "ALP encoding only supports float and double data types, got {}.",
          dataType));
}

} // namespace

std::string_view EncodingSliceFactory::slice(
    std::string_view encoded,
    uint32_t offset,
    uint32_t length,
    Buffer& buffer,
    const Encoding::Options& options) {
  const auto encodingType = EncodingPrefix::encodingType(encoded);
  const uint32_t rowCount =
      EncodingPrefix::readRowCount(encoded, options.useVarintRowCount);
  EncodingPrefix::checkSliceRange(rowCount, offset, length);
  if (offset == 0 && length == rowCount &&
      encodingType != EncodingType::SharedDictionary) {
    return buffer.writeString(encoded);
  }

  const auto dataType = EncodingPrefix::dataType(encoded);
  switch (encodingType) {
    case EncodingType::Constant:
      return sliceConstant(encoded, dataType, offset, length, buffer, options);
    case EncodingType::Trivial:
      return sliceTrivial(encoded, dataType, offset, length, buffer, options);
    case EncodingType::RLE:
      return sliceRLE(encoded, dataType, offset, length, buffer, options);
    case EncodingType::Dictionary:
      return sliceDictionary(
          encoded, dataType, offset, length, buffer, options);
    case EncodingType::SharedDictionary:
      return sliceSharedDictionary(
          encoded, dataType, offset, length, buffer, options);
    case EncodingType::FixedBitWidth:
      return sliceFixedBitWidth(
          encoded, dataType, offset, length, buffer, options);
    case EncodingType::BlockBitPacking:
      return sliceBlockBitPacking(
          encoded, dataType, offset, length, buffer, options);
    case EncodingType::BlockBitPackingV2:
      return sliceBlockBitPackingV2(
          encoded, dataType, offset, length, buffer, options);
    case EncodingType::Varint:
      return sliceVarint(encoded, dataType, offset, length, buffer, options);
    case EncodingType::DeltaBlock:
      return sliceDeltaBlock(
          encoded, dataType, offset, length, buffer, options);
    case EncodingType::EliasFano:
      return sliceEliasFano(encoded, dataType, offset, length, buffer, options);
    case EncodingType::PartitionedEliasFano:
      return slicePartitionedEliasFano(
          encoded, dataType, offset, length, buffer, options);
    case EncodingType::Sequence:
      return sliceSequence(encoded, dataType, offset, length, buffer, options);
    case EncodingType::Reversed:
      return sliceReversed(encoded, dataType, offset, length, buffer, options);
    case EncodingType::PFOR:
      return slicePFOR(encoded, dataType, offset, length, buffer, options);
    case EncodingType::SimdForBitpack:
      return sliceSimdForBitpack(
          encoded, dataType, offset, length, buffer, options);
    case EncodingType::FOR:
      return sliceFOR(encoded, dataType, offset, length, buffer, options);
    case EncodingType::Fsst:
      return sliceFsst(encoded, dataType, offset, length, buffer, options);
    case EncodingType::ALP:
      return sliceALP(encoded, dataType, offset, length, buffer, options);
    case EncodingType::ALPRD:
      return sliceALPRD(encoded, dataType, offset, length, buffer, options);
    case EncodingType::Nullable:
      return sliceNullable(encoded, dataType, offset, length, buffer, options);
    case EncodingType::SparseBool:
      return SparseBoolEncoding::slice(
          encoded, offset, length, buffer, options);
    case EncodingType::MainlyConstant:
      return sliceMainlyConstant(
          encoded, dataType, offset, length, buffer, options);
    case EncodingType::Slice:
      return sliceSlice(encoded, dataType, offset, length, buffer, options);
    default:
      return sliceByMaterializing(
          encoded, encodingType, dataType, offset, length, buffer, options);
  }
}

} // namespace facebook::nimble
