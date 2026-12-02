/*
 * Copyright (c) Facebook, Inc. and its affiliates.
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

#include "velox/experimental/wave/dwio/nimble/NimbleStream.h"

#include <fmt/format.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <tuple>

#include "velox/common/base/BitUtil.h"
#include "velox/common/base/Exceptions.h"
#include "velox/dwio/nimble/common/ChunkHeader.h"
#include "velox/dwio/nimble/common/Types.h"
#include "velox/dwio/nimble/compression/Compression.h"
#include "velox/dwio/nimble/encodings/common/EncodingPrefix.h"

namespace facebook::velox::wave {

namespace {

using nimble::CompressionType;
using nimble::DataType;
using nimble::EncodingPrefix;
using nimble::EncodingType;

template <typename T>
T readAt(std::string_view data, int64_t offset) {
  VELOX_CHECK_LE(offset + sizeof(T), data.size(), "Truncated Nimble encoding");
  T value;
  memcpy(&value, data.data() + offset, sizeof(T));
  return value;
}

// Returns the width of the physical type of 'dataType' in bits.
int32_t physicalBits(DataType dataType) {
  switch (dataType) { // NOLINT(clang-diagnostic-switch-enum)
    case DataType::Int8:
    case DataType::Uint8:
      return 8;
    case DataType::Int16:
    case DataType::Uint16:
      return 16;
    case DataType::Int32:
    case DataType::Uint32:
    case DataType::Float:
      return 32;
    case DataType::Int64:
    case DataType::Uint64:
    case DataType::Double:
      return 64;
    default:
      VELOX_NYI(
          "Nimble data type not supported on GPU: {}", toString(dataType));
  }
}

int64_t readPhysical(std::string_view data, int64_t offset, int32_t bits) {
  switch (bits) {
    case 8:
      return readAt<uint8_t>(data, offset);
    case 16:
      return readAt<uint16_t>(data, offset);
    case 32:
      return readAt<uint32_t>(data, offset);
    default:
      return static_cast<int64_t>(readAt<uint64_t>(data, offset));
  }
}

// Returns the accessor template 'name' instantiated with the unsigned type
// that holds values of 'bits'. Values of 8 and 16 bits are read as uint32_t.
std::string accessorOf(std::string_view name, int32_t bits) {
  return fmt::format("{}<{}>", name, bits <= 32 ? "uint32_t" : "uint64_t");
}

// Reads the varint at 'offset' in 'data' and advances 'offset' past it.
uint32_t readVarintAt(std::string_view data, int64_t& offset) {
  VELOX_CHECK_LT(offset, data.size(), "Truncated Nimble encoding");
  const char* pos = data.data() + offset;
  const char* end = data.data() + data.size();
  uint32_t value = 0;
  for (int32_t shift = 0; shift < 35; shift += 7) {
    VELOX_CHECK_LT(pos, end, "Truncated Nimble encoding");
    const auto byte = static_cast<uint8_t>(*pos++);
    value |= static_cast<uint32_t>(byte & 0x7f) << shift;
    if ((byte & 0x80) == 0) {
      offset = pos - data.data();
      return value;
    }
  }
  VELOX_FAIL("Nimble varint is longer than 5 bytes");
}

// Reads the varint of up to 64 bits at 'offset' in 'data' and advances
// 'offset' past it.
uint64_t readVarint64At(std::string_view data, int64_t& offset) {
  uint64_t value = 0;
  for (int32_t shift = 0; shift < 70; shift += 7) {
    VELOX_CHECK_LT(offset, data.size(), "Truncated Nimble encoding");
    const auto byte = static_cast<uint8_t>(data[offset++]);
    value |= static_cast<uint64_t>(byte & 0x7f) << shift;
    if ((byte & 0x80) == 0) {
      return value;
    }
  }
  VELOX_FAIL("Nimble varint is longer than 10 bytes");
}

bool isSignedInteger(DataType dataType) {
  return dataType == DataType::Int8 || dataType == DataType::Int16 ||
      dataType == DataType::Int32 || dataType == DataType::Int64;
}

bool isBlockBitPacking(EncodingType encoding) {
  return encoding == EncodingType::BlockBitPacking ||
      encoding == EncodingType::BlockBitPackingV2;
}

class TreeParser {
 public:
  TreeParser(
      std::string_view stream,
      memory::MemoryPool* pool,
      NimbleStream& result)
      : stream_(stream), pool_(pool), result_(result) {}

  // Parses the value encoding of 'size' bytes at 'offset' in the stream.
  // Returns the node index and the accessor type.
  std::pair<int32_t, std::string> parse(int64_t offset, int64_t size) {
    auto data = encodingAt(offset, size);
    auto encoding = EncodingPrefix::encodingType(data);
    auto dataType = EncodingPrefix::dataType(data);
    NimbleNode node = makeNode(data);
    const int32_t nodeIdx = addNode(node);
    const int64_t pos = EncodingPrefix::kFixedPrefixSize;
    std::string accessor;
    const bool isString = dataType == DataType::String;
    if (isString &&
        (encoding == EncodingType::Trivial ||
         encoding == EncodingType::Constant)) {
      accessor = parseString(data, offset, nodeIdx, node);
      result_.nodes.at(nodeIdx) = node;
      setAccessor(nodeIdx, accessor);
      return {nodeIdx, accessor};
    }
    switch (encoding) { // NOLINT(clang-diagnostic-switch-enum)
      case EncodingType::Trivial:
      case EncodingType::FixedBitWidth:
      case EncodingType::Constant:
      case EncodingType::Varint:
      case EncodingType::SimdForBitpack:
      case EncodingType::BlockBitPacking:
      case EncodingType::BlockBitPackingV2:
        setLeaf(data, offset, nodeIdx, node);
        accessor = leafAccessor(encoding, physicalBits(dataType));
        break;
      case EncodingType::Dictionary: {
        checkValueType(dataType);
        auto alphabetSize = readAt<uint32_t>(data, pos);
        auto alphabet = parse(offset + pos + 4, alphabetSize);
        auto indicesOffset = pos + 4 + alphabetSize;
        auto indices = parse(offset + indicesOffset, size - indicesOffset);
        node.children[0] = alphabet.first;
        node.children[1] = indices.first;
        accessor =
            fmt::format("NDict<{}, {}>", indices.second, alphabet.second);
        break;
      }
      case EncodingType::RLE: {
        checkValueType(dataType);
        auto lengthsSize = readAt<uint32_t>(data, pos);
        node.children[0] = parse(offset + pos + 4, lengthsSize).first;
        auto valuesOffset = pos + 4 + lengthsSize;
        auto values = parse(offset + valuesOffset, size - valuesOffset);
        node.children[1] = values.first;
        accessor = fmt::format("NRle<{}>", values.second);
        result_.prepareNodes.push_back(nodeIdx);
        break;
      }
      case EncodingType::MainlyConstant: {
        auto isCommonSize = readAt<uint32_t>(data, pos);
        node.children[0] = parseBool(offset + pos + 4, isCommonSize);
        auto othersOffset = pos + 4 + isCommonSize;
        auto othersSize = readAt<uint32_t>(data, othersOffset);
        auto others = parse(offset + othersOffset + 4, othersSize);
        node.children[1] = others.first;
        const auto commonOffset = othersOffset + 4 + othersSize;
        if (isString) {
          // The common string is its size and bytes.
          node.value = readAt<uint32_t>(data, commonOffset);
          node.dataOffset = offset + commonOffset + 4;
          accessor = fmt::format("NMainlyConstantString<{}>", others.second);
        } else {
          node.value = readPhysical(data, commonOffset, physicalBits(dataType));
          accessor = fmt::format("NMainlyConstant<{}>", others.second);
        }
        result_.prepareNodes.push_back(nodeIdx);
        break;
      }
      case EncodingType::Delta: {
        // The sizes of the deltas and the restatements, then the deltas, the
        // restatements and the is-restatement flags.
        checkValueType(dataType);
        const auto deltasSize = readAt<uint32_t>(data, pos);
        const auto restatementsSize = readAt<uint32_t>(data, pos + 4);
        const int64_t deltasPos = pos + 8;
        const int64_t restatementsPos = deltasPos + deltasSize;
        const int64_t flagsPos = restatementsPos + restatementsSize;
        node.children[0] = parse(offset + deltasPos, deltasSize).first;
        node.children[1] =
            parse(offset + restatementsPos, restatementsSize).first;
        node.extra = parseBool(offset + flagsPos, size - flagsPos);
        accessor = "NDelta";
        result_.prepareNodes.push_back(nodeIdx);
        break;
      }
      case EncodingType::DeltaBlock:
        setDeltaBlock(data, offset, dataType, node);
        accessor = "NDelta";
        result_.prepareNodes.push_back(nodeIdx);
        break;
      case EncodingType::Nullable: {
        auto valuesSize = readAt<uint32_t>(data, pos);
        auto values = parse(offset + pos + 4, valuesSize);
        node.children[0] = values.first;
        auto nullsOffset = pos + 4 + valuesSize;
        node.children[1] = parseBool(offset + nullsOffset, size - nullsOffset);
        accessor = fmt::format("NNullable<{}>", values.second);
        result_.prepareNodes.push_back(nodeIdx);
        break;
      }
      default:
        VELOX_NYI(
            "Nimble encoding not supported on GPU: {}",
            static_cast<int32_t>(encoding));
    }
    result_.nodes.at(nodeIdx) = node;
    setAccessor(nodeIdx, accessor);
    return {nodeIdx, accessor};
  }

  void setAccessor(int32_t nodeIdx, std::string accessor) {
    auto& accessors = result_.nodeAccessors;
    if (accessors.size() <= nodeIdx) {
      accessors.resize(nodeIdx + 1);
    }
    VELOX_CHECK_LT(nodeIdx, accessors.size());
    accessors[nodeIdx] = std::move(accessor);
  }

  static void checkValueType(DataType dataType) {
    if (dataType != DataType::String) {
      physicalBits(dataType);
    }
  }

  // Sets the fields of a Trivial or Constant string node. A Trivial node gets
  // a prepare op that makes the offsets of the strings from their lengths.
  std::string parseString(
      std::string_view data,
      int64_t offset,
      int32_t nodeIdx,
      NimbleNode& node) {
    const int64_t pos = EncodingPrefix::kFixedPrefixSize;
    if (EncodingPrefix::encodingType(data) == EncodingType::Constant) {
      node.value = readAt<uint32_t>(data, pos);
      node.dataOffset = offset + pos + 4;
      return "NConstantString";
    }
    // Compression byte, size of the lengths encoding, lengths, string bytes.
    const auto lengthsSize = readAt<uint32_t>(data, pos + 1);
    const int64_t blobPos = pos + 5 + lengthsSize;
    node.children[0] = parse(offset + pos + 5, lengthsSize).first;
    node.dataOffset = payloadOffset(data, offset, blobPos, DataType::String);
    result_.prepareNodes.push_back(nodeIdx);
    return "NString";
  }

  std::string_view encodingAt(int64_t offset, int64_t size) const {
    VELOX_CHECK_GE(size, EncodingPrefix::kFixedPrefixSize);
    VELOX_CHECK_LE(offset + size, stream_.size(), "Truncated Nimble stream");
    return stream_.substr(offset, size);
  }

  static NimbleNode makeNode(std::string_view data) {
    NimbleNode node{};
    node.encoding = static_cast<uint8_t>(EncodingPrefix::encodingType(data));
    node.dataType = static_cast<uint8_t>(EncodingPrefix::dataType(data));
    node.numRows = static_cast<int32_t>(
        readAt<uint32_t>(data, EncodingPrefix::kRowCountOffset));
    node.children[0] = -1;
    node.children[1] = -1;
    node.aux = -1;
    node.extra = -1;
    return node;
  }

  int32_t addNode(const NimbleNode& node) {
    result_.nodes.push_back(node);
    return static_cast<int32_t>(result_.nodes.size() - 1);
  }

  static std::string leafAccessor(EncodingType encoding, int32_t bits) {
    switch (encoding) { // NOLINT(clang-diagnostic-switch-enum)
      case EncodingType::Constant:
        return "NConstant";
      case EncodingType::Varint:
        return accessorOf("NVarint", bits);
      case EncodingType::SimdForBitpack:
        return accessorOf("NSimdFor", bits);
      case EncodingType::BlockBitPacking:
      case EncodingType::BlockBitPackingV2:
        return accessorOf("NBlockBits", bits);
      default:
        return accessorOf("NFbw", bits);
    }
  }

  // Sets the fields of a node of integers that is read by row number without
  // a template accessor: Trivial, FixedBitWidth, Constant, Varint,
  // SimdForBitpack or BlockBitPacking. A Varint node gets a prepare op that
  // makes the offsets of its values.
  void setLeaf(
      std::string_view data,
      int64_t offset,
      int32_t nodeIdx,
      NimbleNode& node) {
    const int64_t pos = EncodingPrefix::kFixedPrefixSize;
    const auto bits = physicalBits(EncodingPrefix::dataType(data));
    const auto encoding = EncodingPrefix::encodingType(data);
    switch (encoding) { // NOLINT(clang-diagnostic-switch-enum)
      case EncodingType::Trivial:
        node.bitWidth = bits;
        node.dataOffset = payloadOffset(
            data, offset, pos + 1, EncodingPrefix::dataType(data));
        break;
      case EncodingType::FixedBitWidth:
        node.value = readPhysical(data, pos + 1, bits);
        node.bitWidth = readAt<uint8_t>(data, pos + 1 + bits / 8);
        node.dataOffset = payloadOffset(
            data, offset, pos + 2 + bits / 8, DataType::Undefined);
        break;
      case EncodingType::Constant:
        node.value = readPhysical(data, pos, bits);
        break;
      case EncodingType::Varint: {
        // Baseline, then the varints.
        node.value = readPhysical(data, pos, bits);
        const int64_t payload = pos + bits / 8;
        VELOX_CHECK_LE(payload, data.size(), "Truncated Nimble encoding");
        node.dataOffset = offset + payload;
        node.extra = static_cast<int32_t>(data.size() - payload);
        result_.prepareNodes.push_back(nodeIdx);
        break;
      }
      case EncodingType::SimdForBitpack: {
        // Baseline, bit width, rows of the first group, then the groups.
        node.value = readPhysical(data, pos, bits);
        node.bitWidth = readAt<uint8_t>(data, pos + bits / 8);
        int64_t payload = pos + bits / 8 + 1;
        node.extra = static_cast<int32_t>(readVarintAt(data, payload));
        node.dataOffset = offset + payload;
        break;
      }
      case EncodingType::BlockBitPacking:
      case EncodingType::BlockBitPackingV2:
        setBlockBits(data, offset, node);
        break;
      default:
        VELOX_NYI(
            "Nimble encoding of integers read by row number not supported on GPU: {}",
            static_cast<int32_t>(encoding));
    }
  }

  // Sets the fields of a BlockBitPacking node. The layout after the prefix
  // is: compression byte, varint rows per block, varint number of blocks, then
  // the baselines, bit widths and payload offsets of the blocks as nested
  // encodings, each after its varint size. The first layout then has the
  // varint rows of the first block. The payload of all blocks is last.
  void setBlockBits(std::string_view data, int64_t offset, NimbleNode& node) {
    int64_t pos = EncodingPrefix::kFixedPrefixSize + 1;
    const auto blockSize = readVarintAt(data, pos);
    readVarintAt(data, pos);
    VELOX_CHECK_GT(blockSize, 0);
    // Baselines, bit widths and payload offsets.
    std::array<int32_t, 3> metadataNodes{};
    for (auto& metadataNode : metadataNodes) {
      const auto metadataSize = readVarintAt(data, pos);
      metadataNode =
          parseLeaf(offset + pos, metadataSize, /*allowBlockBits=*/false);
      pos += metadataSize;
    }
    uint32_t firstBlockRows = blockSize;
    if (EncodingPrefix::encodingType(data) == EncodingType::BlockBitPacking) {
      firstBlockRows = readVarintAt(data, pos);
    }
    node.children[0] = metadataNodes[0];
    node.children[1] = metadataNodes[1];
    node.extra = metadataNodes[2];
    node.value = static_cast<int64_t>(blockSize) |
        (static_cast<int64_t>(firstBlockRows) << 32);
    node.bitWidth = physicalBits(EncodingPrefix::dataType(data));
    node.dataOffset = payloadOffset(data, offset, pos, DataType::Undefined);
  }

  // Sets the fields of a DeltaBlock node. The layout after the prefix is:
  // varint rows per block, varint number of blocks, the varint base of each
  // block in toOrdered() form, the bit width of each block, the varint
  // payload offset of each block, then the payloads. Each payload has the
  // deltas of the rows of the block after the first at the bit width. Makes
  // a table of the base, the payload offset in the stream and the bit width
  // of each block in the decompressed area. The base is the physical value,
  // which differs from the ordered one by a constant at the width of the
  // type, so that the device adds the deltas to it.
  void setDeltaBlock(
      std::string_view data,
      int64_t offset,
      DataType dataType,
      NimbleNode& node) {
    const auto numBits = physicalBits(dataType);
    int64_t pos = EncodingPrefix::kFixedPrefixSize;
    const auto blockSize = readVarint64At(data, pos);
    const auto numBlocks = readVarint64At(data, pos);
    VELOX_CHECK_GT(blockSize, 0);
    VELOX_CHECK_EQ(numBlocks, bits::divRoundUp(node.numRows, blockSize));
    std::vector<uint64_t> table(3 * numBlocks);
    const uint64_t signBit =
        isSignedInteger(dataType) ? uint64_t{1} << (numBits - 1) : 0;
    for (auto i = 0; i < numBlocks; ++i) {
      table[3 * i] = readVarint64At(data, pos) ^ signBit;
    }
    for (auto i = 0; i < numBlocks; ++i) {
      table[3 * i + 2] = readAt<uint8_t>(data, pos + i);
    }
    pos += static_cast<int64_t>(numBlocks);
    std::vector<uint64_t> payloadOffsets(numBlocks);
    for (auto& payloadOffset : payloadOffsets) {
      payloadOffset = readVarint64At(data, pos);
    }
    for (auto i = 0; i < numBlocks; ++i) {
      table[3 * i + 1] = offset + pos + payloadOffsets[i];
    }
    auto& area = result_.decompressed;
    area.resize(bits::roundUp(area.size(), sizeof(int64_t)));
    const auto position = static_cast<int64_t>(area.size());
    area.append(
        reinterpret_cast<const char*>(table.data()),
        table.size() * sizeof(uint64_t));
    node.dataOffset = result_.decompressedOffset() + position;
    node.value = static_cast<int64_t>(blockSize);
    node.extra = static_cast<int32_t>(numBlocks);
  }

  // Returns the offset of the payload of a leaf encoding at 'offset' in the
  // stream. The compression byte is at prefix end and the payload is from
  // 'payloadPos' to the end of 'data'. A compressed payload is decompressed
  // and appended to the decompressed area, which follows the stream.
  int64_t payloadOffset(
      std::string_view data,
      int64_t offset,
      int64_t payloadPos,
      DataType dataType) {
    auto compression = static_cast<CompressionType>(
        readAt<uint8_t>(data, EncodingPrefix::kFixedPrefixSize));
    if (compression == CompressionType::Uncompressed) {
      return offset + payloadPos;
    }
    VELOX_CHECK_NOT_NULL(
        pool_, "Compressed Nimble encoding needs a memory pool");
    auto uncompressed = nimble::Compression::uncompress(
        *pool_, compression, dataType, data.substr(payloadPos), nullptr);
    auto& area = result_.decompressed;
    area.resize(bits::roundUp(area.size(), sizeof(int64_t)));
    const auto position = static_cast<int64_t>(area.size());
    area.append(uncompressed->as<char>(), uncompressed->size());
    return result_.decompressedOffset() + position;
  }

  // Parses an encoding of integers that is read by row number, e.g. the run
  // lengths or positions of a bool encoding or the block metadata of
  // BlockBitPacking. These are read with their accessor or nimbleScalar() and,
  // if 'allowBlockBits' is false, with nimbleLeaf(). Only Delta and
  // DeltaBlock get a prepare op.
  int32_t parseLeaf(int64_t offset, int64_t size, bool allowBlockBits) {
    auto data = encodingAt(offset, size);
    const auto encoding = EncodingPrefix::encodingType(data);
    // The writer chooses DeltaBlock for ascending positions of SparseBool.
    // The values are made by a prepare op that runs before the prepare op of
    // the parent.
    if (encoding == EncodingType::Delta ||
        encoding == EncodingType::DeltaBlock) {
      return parse(offset, size).first;
    }
    if (encoding == EncodingType::Varint ||
        (!allowBlockBits && isBlockBitPacking(encoding))) {
      VELOX_NYI(
          "Nimble encoding of run lengths, positions or block metadata not supported on GPU: {}",
          static_cast<int32_t>(encoding));
    }
    NimbleNode node = makeNode(data);
    const int32_t nodeIdx = addNode(node);
    setLeaf(data, offset, nodeIdx, node);
    result_.nodes.at(nodeIdx) = node;
    setAccessor(
        nodeIdx,
        leafAccessor(encoding, physicalBits(EncodingPrefix::dataType(data))));
    return nodeIdx;
  }

  // Parses a bool encoding of nulls or isCommon flags.
  int32_t parseBool(int64_t offset, int64_t size) {
    auto data = encodingAt(offset, size);
    VELOX_CHECK(
        EncodingPrefix::dataType(data) == DataType::Bool,
        "Nimble nulls must be bool");
    NimbleNode node = makeNode(data);
    const int32_t nodeIdx = addNode(node);
    const int64_t pos = EncodingPrefix::kFixedPrefixSize;
    std::string accessor;
    // NOLINTNEXTLINE(clang-diagnostic-switch-enum)
    switch (EncodingPrefix::encodingType(data)) {
      case EncodingType::Trivial:
        node.bitWidth = 1;
        node.dataOffset =
            payloadOffset(data, offset, pos + 1, DataType::Undefined);
        accessor = "NBoolTrivial";
        break;
      case EncodingType::Constant:
        node.value = readAt<uint8_t>(data, pos);
        accessor = "NBoolConstant";
        break;
      case EncodingType::SparseBool:
        node.value = readAt<uint8_t>(data, pos);
        node.children[0] = parseLeaf(
            offset + pos + 1, size - pos - 1, /*allowBlockBits=*/true);
        VELOX_CHECK_LT(node.children[0], result_.nodeAccessors.size());
        accessor = fmt::format(
            "NSparseBool<{}>", result_.nodeAccessors[node.children[0]]);
        break;
      case EncodingType::RLE: {
        auto lengthsSize = readAt<uint32_t>(data, pos);
        node.children[0] =
            parseLeaf(offset + pos + 4, lengthsSize, /*allowBlockBits=*/true);
        node.value = readAt<uint8_t>(data, pos + 4 + lengthsSize);
        VELOX_CHECK_LT(node.children[0], result_.nodeAccessors.size());
        accessor = fmt::format(
            "NBoolRle<{}>", result_.nodeAccessors[node.children[0]]);
        break;
      }
      default:
        VELOX_NYI(
            "Nimble bool encoding not supported on GPU: {}",
            static_cast<int32_t>(EncodingPrefix::encodingType(data)));
    }
    result_.nodes.at(nodeIdx) = node;
    setAccessor(nodeIdx, std::move(accessor));
    return nodeIdx;
  }

 private:
  const std::string_view stream_;
  memory::MemoryPool* const pool_;
  NimbleStream& result_;
};

// Gives the nodes that hold values of a column the type of the column.
// Nimble writes the values nested in a Nullable, Dictionary, RLE or
// MainlyConstant with the unsigned physical type, e.g. the data of a
// Nullable<Int32> is Uint32 and the data of a Nullable<Float> is Uint32. The
// filters test integers sign extended by the type of the column and floats as
// floats.
void setValueType(
    std::vector<NimbleNode>& nodes,
    int32_t nodeIdx,
    DataType columnType) {
  VELOX_CHECK_LT(nodeIdx, nodes.size());
  auto& node = nodes[nodeIdx];
  const auto dataType = static_cast<DataType>(node.dataType);
  if (physicalBits(dataType) == physicalBits(columnType)) {
    node.dataType = static_cast<uint8_t>(columnType);
  }
  int32_t valuesChild = -1;
  // NOLINTNEXTLINE(clang-diagnostic-switch-enum)
  switch (static_cast<EncodingType>(node.encoding)) {
    case EncodingType::Nullable:
    case EncodingType::Dictionary:
      valuesChild = node.children[0];
      break;
    case EncodingType::RLE:
    case EncodingType::MainlyConstant:
      valuesChild = node.children[1];
      break;
    default:
      break;
  }
  if (valuesChild >= 0) {
    setValueType(nodes, valuesChild, columnType);
  }
}

} // namespace

// static
NimbleStream NimbleStream::parse(
    std::string_view data,
    memory::MemoryPool* pool,
    bool isNulls) {
  NimbleStream result;
  parse(data, pool, isNulls, result);
  return result;
}

// static
void NimbleStream::parse(
    std::string_view data,
    memory::MemoryPool* pool,
    bool isNulls,
    NimbleStream& result) {
  result.chunks.clear();
  result.nodes.clear();
  result.accessors.clear();
  result.nodeAccessors.clear();
  result.prepareNodes.clear();
  result.decompressed.clear();
  result.numRows = 0;
  result.hasNulls = false;
  result.streamSize = static_cast<int64_t>(data.size());
  TreeParser parser(data, pool, result);
  int64_t offset = 0;
  while (offset < data.size()) {
    const char* pos = data.data() + offset;
    VELOX_CHECK_LE(offset + nimble::kChunkHeaderSize, data.size());
    auto header = nimble::readChunkHeader(pos);
    VELOX_CHECK(
        header.compressionType == CompressionType::Uncompressed,
        "Compressed Nimble chunks are not supported on GPU: {}",
        toString(header.compressionType));
    offset += nimble::kChunkHeaderSize;
    int32_t root;
    std::string accessor;
    if (isNulls) {
      root = parser.parseBool(offset, header.length);
    } else {
      std::tie(root, accessor) = parser.parse(offset, header.length);
      VELOX_CHECK_LT(root, result.nodes.size());
      const auto columnType =
          static_cast<DataType>(result.nodes[root].dataType);
      if (columnType == DataType::Int8 || columnType == DataType::Int16 ||
          columnType == DataType::Int32 || columnType == DataType::Int64 ||
          columnType == DataType::Float || columnType == DataType::Double) {
        setValueType(result.nodes, root, columnType);
      }
    }
    VELOX_CHECK_LT(root, result.nodes.size());
    result.hasNulls |= isNulls ||
        result.nodes[root].encoding ==
            static_cast<uint8_t>(EncodingType::Nullable);
    int32_t shape = 0;
    if (!isNulls) {
      auto it =
          std::find(result.accessors.begin(), result.accessors.end(), accessor);
      if (it == result.accessors.end()) {
        it = result.accessors.insert(it, accessor);
      }
      shape = static_cast<int32_t>(it - result.accessors.begin());
    }
    result.chunks.push_back(
        ChunkDesc{
            .firstRow = result.numRows,
            .root = root,
            .shape = shape,
            .padding = 0});
    result.numRows += result.nodes[root].numRows;
    offset += header.length;
  }
}

std::string NimbleStream::accessorList() const {
  std::string result;
  for (const auto& accessor : accessors) {
    if (!result.empty()) {
      result += ", ";
    }
    result += accessor;
  }
  return result;
}

} // namespace facebook::velox::wave
