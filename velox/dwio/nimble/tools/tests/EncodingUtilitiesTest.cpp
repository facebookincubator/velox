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

#include <gtest/gtest.h>

#include <sstream>
#include <string_view>
#include <tuple>
#include <vector>

#include "velox/common/Casts.h"
#include "velox/common/memory/Memory.h"
#include "velox/dwio/nimble/common/Buffer.h"
#include "velox/dwio/nimble/common/Types.h"
#include "velox/dwio/nimble/common/Varint.h"
#include "velox/dwio/nimble/encodings/FsstEncoding.h"
#include "velox/dwio/nimble/encodings/MainlyIntegerEncoding.h"
#include "velox/dwio/nimble/encodings/PartitionedEliasFanoEncoding.h"
#include "velox/dwio/nimble/encodings/ReversedEncoding.h"
#include "velox/dwio/nimble/encodings/SharedDictionaryEncoding.h"
#include "velox/dwio/nimble/encodings/common/EncodingFactory.h"
#include "velox/dwio/nimble/encodings/common/EncodingPrefix.h"
#include "velox/dwio/nimble/encodings/common/EncodingPrimitives.h"
#include "velox/dwio/nimble/encodings/tests/SharedDictionaryEncodingTestUtils.h"
#include "velox/dwio/nimble/encodings/tests/TestUtils.h"
#include "velox/dwio/nimble/tools/EncodingUtilities.h"

namespace facebook::nimble::tools::test {

using namespace facebook::nimble;

class EncodingUtilitiesTest : public ::testing::Test {
 protected:
  void SetUp() override {
    pool_ = velox::memory::deprecatedAddDefaultLeafMemoryPool();
  }

  // Build a Trivial-encoded stream for uint32_t data (uncompressed).
  // Layout:
  //   byte 0: EncodingType::Trivial (0)
  //   byte 1: DataType::Uint32 (6)
  //   bytes 2-5: rowCount (uint32_t)
  //   byte 6: CompressionType::Uncompressed (0)
  //   bytes 7+: raw data (rowCount * sizeof(uint32_t))
  std::string buildTrivialUint32Stream(
      const std::vector<uint32_t>& values,
      bool useVarintRowCount = false) {
    uint32_t rowCount = static_cast<uint32_t>(values.size());
    uint32_t dataSize = rowCount * sizeof(uint32_t);
    uint32_t totalSize =
        EncodingPrefix::serializedSize(rowCount, useVarintRowCount) + 1 +
        dataSize;
    std::string buf(totalSize, '\0');
    char* pos = buf.data();
    EncodingPrefix::serialize(
        EncodingType::Trivial,
        DataType::Uint32,
        rowCount,
        useVarintRowCount,
        pos);
    encoding::writeChar(
        static_cast<char>(CompressionType::Uncompressed), pos); // byte 6
    for (auto v : values) {
      encoding::writeUint32(v, pos);
    }
    return buf;
  }

  // Build a Constant-encoded stream for uint32_t data.
  // Layout:
  //   byte 0: EncodingType::Constant (9)
  //   byte 1: DataType::Uint32 (6)
  //   bytes 2-5: rowCount (uint32_t)
  //   bytes 6-9: the constant value (uint32_t)
  std::string buildConstantUint32Stream(uint32_t value, uint32_t rowCount) {
    uint32_t totalSize = 6 + sizeof(uint32_t); // prefix + value
    std::string buf(totalSize, '\0');
    char* pos = buf.data();
    encoding::writeChar(
        static_cast<char>(EncodingType::Constant), pos); // byte 0
    encoding::writeChar(static_cast<char>(DataType::Uint32), pos); // byte 1
    encoding::writeUint32(rowCount, pos); // bytes 2-5
    encoding::writeUint32(value, pos); // bytes 6-9
    return buf;
  }

  // Build a PFOR-encoded stream wrapping the given exception positions / values
  // sub-streams. baseBitWidth is 0 so there is no trailing bitpacked residual
  // region (traverseEncodings does not read it).
  // Layout:
  //   bytes 0-5: prefix (EncodingType::PFOR, DataType::Uint32, rowCount)
  //   bytes 6-9: baseline (uint32)
  //   byte 10: baseBitWidth (0)
  //   byte 11+: numExceptions (varint)
  //   then the positions sub-stream and the values sub-stream, each preceded by
  //   a varint size.
  std::string buildPforUint32Stream(
      uint32_t numExceptions,
      const std::string& positions,
      const std::string& values) {
    const size_t totalSize = 6 + sizeof(uint32_t) /* baseline */ +
        1 /* baseBitWidth */ + varint::varintSize(numExceptions) +
        varint::varintSize(positions.size()) + positions.size() +
        varint::varintSize(values.size()) + values.size();
    std::string buf(totalSize, '\0');
    char* pos = buf.data();
    encoding::writeChar(static_cast<char>(EncodingType::PFOR), pos);
    encoding::writeChar(static_cast<char>(DataType::Uint32), pos);
    encoding::writeUint32(/* rowCount */ 100, pos);
    encoding::writeUint32(/* baseline */ 0, pos);
    encoding::writeChar(/* baseBitWidth */ 0, pos);
    varint::writeVarint(numExceptions, &pos);
    varint::writeVarint(static_cast<uint32_t>(positions.size()), &pos);
    encoding::writeBytes(positions, pos);
    varint::writeVarint(static_cast<uint32_t>(values.size()), &pos);
    encoding::writeBytes(values, pos);
    return buf;
  }

  // Build a BlockBitPacking-encoded stream wrapping the given per-block
  // metadata sub-streams. The packed data region is omitted since
  // traverseEncodings does not read it. Layout:
  //   bytes 0-5: prefix (EncodingType::BlockBitPacking, DataType::Uint32,
  //              rowCount)
  //   byte 6: compressionType (Uncompressed)
  //   varint: blockSize
  //   varint: numBlocks
  //   then the baselines / bitWidths / offsets sub-streams, each preceded by a
  //   varint size, followed by firstBlockRows.
  std::string buildBlockBitPackingUint32Stream(
      const std::string& baselines,
      const std::string& bitWidths,
      const std::string& offsets) {
    constexpr uint32_t kRowCount{100};
    constexpr uint32_t kBlockSize{64};
    constexpr uint32_t kNumBlocks{2};
    constexpr uint32_t kFirstBlockRows{kBlockSize};
    const size_t totalSize =
        EncodingPrefix::serializedSize(kRowCount, /*useVarint=*/false) +
        1 /* compressionType */ + varint::varintSize(kBlockSize) +
        varint::varintSize(kNumBlocks) +
        varint::varintSize(static_cast<uint32_t>(baselines.size())) +
        baselines.size() +
        varint::varintSize(static_cast<uint32_t>(bitWidths.size())) +
        bitWidths.size() +
        varint::varintSize(static_cast<uint32_t>(offsets.size())) +
        offsets.size() + varint::varintSize(kFirstBlockRows);
    std::string buf(totalSize, '\0');
    char* pos = buf.data();
    EncodingPrefix::serialize(
        EncodingType::BlockBitPacking,
        DataType::Uint32,
        kRowCount,
        /*useVarint=*/false,
        pos);
    encoding::writeChar(static_cast<char>(CompressionType::Uncompressed), pos);
    varint::writeVarint(kBlockSize, &pos);
    varint::writeVarint(kNumBlocks, &pos);
    varint::writeVarint(static_cast<uint32_t>(baselines.size()), &pos);
    encoding::writeBytes(baselines, pos);
    varint::writeVarint(static_cast<uint32_t>(bitWidths.size()), &pos);
    encoding::writeBytes(bitWidths, pos);
    varint::writeVarint(static_cast<uint32_t>(offsets.size()), &pos);
    encoding::writeBytes(offsets, pos);
    varint::writeVarint(kFirstBlockRows, &pos);
    return buf;
  }

  std::shared_ptr<velox::memory::MemoryPool> pool_;
};

// --- operator<< for EncodingPropertyType ---

TEST_F(EncodingUtilitiesTest, encodingPropertyTypeStreamOperator) {
  {
    std::ostringstream ss;
    ss << EncodingPropertyType::Compression;
    EXPECT_EQ(ss.str(), "Compression");
  }
  {
    std::ostringstream ss;
    ss << EncodingPropertyType::EncodedSize;
    EXPECT_EQ(ss.str(), "Unknown");
  }
}

// --- getEncodingLabel ---

TEST_F(EncodingUtilitiesTest, getEncodingLabelTrivial) {
  auto stream = buildTrivialUint32Stream({10, 20, 30});
  auto label = getEncodingLabel(stream);
  // Should contain "Trivial" and "Uint32"
  EXPECT_NE(label.find("Trivial"), std::string::npos);
  EXPECT_NE(label.find("Uint32"), std::string::npos);
  // Should contain "Uncompressed" since we set that compression type
  EXPECT_NE(label.find("Uncompressed"), std::string::npos);
}

TEST_F(EncodingUtilitiesTest, getEncodingLabelConstant) {
  auto stream = buildConstantUint32Stream(42, 100);
  auto label = getEncodingLabel(stream);
  EXPECT_NE(label.find("Constant"), std::string::npos);
  EXPECT_NE(label.find("Uint32"), std::string::npos);
}

// --- traverseEncodings ---

TEST_F(EncodingUtilitiesTest, traverseEncodingsTrivialVisitor) {
  auto stream = buildTrivialUint32Stream({1, 2, 3});
  int visitCount = 0;
  EncodingType visitedType = EncodingType::Constant; // init to something else

  traverseEncodings(
      stream,
      [&](EncodingType encodingType,
          DataType dataType,
          uint32_t level,
          uint32_t index,
          const std::string& /* nestedEncodingName */,
          std::unordered_map<EncodingPropertyType, EncodingProperty> properties)
          -> bool {
        ++visitCount;
        visitedType = encodingType;
        EXPECT_EQ(dataType, DataType::Uint32);
        EXPECT_EQ(level, 0u);
        EXPECT_EQ(index, 0u);
        // Should have EncodedSize property
        EXPECT_NE(
            properties.find(EncodingPropertyType::EncodedSize),
            properties.end());
        // Should have Compression property for Trivial
        EXPECT_NE(
            properties.find(EncodingPropertyType::Compression),
            properties.end());
        return true;
      });

  EXPECT_EQ(visitCount, 1);
  EXPECT_EQ(visitedType, EncodingType::Trivial);
}

TEST_F(EncodingUtilitiesTest, traverseEncodingsConstantVisitor) {
  auto stream = buildConstantUint32Stream(99, 50);
  int visitCount = 0;

  traverseEncodings(
      stream,
      [&](EncodingType encodingType,
          DataType dataType,
          uint32_t level,
          uint32_t /* index */,
          const std::string& /* nestedEncodingName */,
          std::unordered_map<EncodingPropertyType, EncodingProperty> properties)
          -> bool {
        ++visitCount;
        EXPECT_EQ(encodingType, EncodingType::Constant);
        EXPECT_EQ(dataType, DataType::Uint32);
        EXPECT_EQ(level, 0u);
        // Constant encoding should have EncodedSize but no Compression
        EXPECT_NE(
            properties.find(EncodingPropertyType::EncodedSize),
            properties.end());
        EXPECT_EQ(
            properties.find(EncodingPropertyType::Compression),
            properties.end());
        return true;
      });

  EXPECT_EQ(visitCount, 1);
}

TEST_F(EncodingUtilitiesTest, traverseEncodingsEarlyStop) {
  auto stream = buildTrivialUint32Stream({1, 2, 3});
  int visitCount = 0;

  traverseEncodings(
      stream,
      [&](EncodingType /* encodingType */,
          DataType /* dataType */,
          uint32_t /* level */,
          uint32_t /* index */,
          const std::string& /* nestedEncodingName */,
          const std::unordered_map<EncodingPropertyType, EncodingProperty>&
          /* properties */) -> bool {
        ++visitCount;
        return false; // stop traversal
      });

  EXPECT_EQ(visitCount, 1);
}

TEST_F(EncodingUtilitiesTest, traverseEncodingsEncodedSizeValue) {
  auto stream = buildTrivialUint32Stream({10, 20});
  std::string encodedSize;

  traverseEncodings(
      stream,
      [&](EncodingType /* encodingType */,
          DataType /* dataType */,
          uint32_t /* level */,
          uint32_t /* index */,
          const std::string& /* nestedEncodingName */,
          std::unordered_map<EncodingPropertyType, EncodingProperty> properties)
          -> bool {
        auto it = properties.find(EncodingPropertyType::EncodedSize);
        if (it != properties.end()) {
          encodedSize = it->second.value;
        }
        return true;
      });

  // Stream size = 6 (prefix) + 1 (compression) + 2*4 (data) = 15
  EXPECT_EQ(encodedSize, std::to_string(stream.size()));
}

// --- Test with real encoder (using test utilities) ---

TEST_F(EncodingUtilitiesTest, getEncodingLabelWithRealTrivialEncoding) {
  nimble::Buffer buffer(*pool_);
  nimble::Vector<uint32_t> values(pool_.get());
  for (uint32_t i = 0; i < 10; ++i) {
    values.push_back(i * 100);
  }

  auto encoded =
      nimble::test::Encoder<nimble::TrivialEncoding<uint32_t>>::encode(
          buffer, values);
  auto label = getEncodingLabel(encoded);
  EXPECT_NE(label.find("Trivial"), std::string::npos);
  EXPECT_NE(label.find("Uint32"), std::string::npos);
}

TEST_F(EncodingUtilitiesTest, getEncodingLabelWithRealConstantEncoding) {
  nimble::Buffer buffer(*pool_);
  nimble::Vector<uint32_t> values(pool_.get());
  for (uint32_t i = 0; i < 5; ++i) {
    values.push_back(42);
  }

  auto encoded =
      nimble::test::Encoder<nimble::ConstantEncoding<uint32_t>>::encode(
          buffer, values);
  auto label = getEncodingLabel(encoded);
  EXPECT_NE(label.find("Constant"), std::string::npos);
  EXPECT_NE(label.find("Uint32"), std::string::npos);
}

// --- PFOR nested exception sub-streams ---

TEST_F(EncodingUtilitiesTest, traverseEncodingsPforChildren) {
  auto positions = buildTrivialUint32Stream({0, 5});
  auto values = buildTrivialUint32Stream({100, 200});
  auto stream = buildPforUint32Stream(/* numExceptions */ 2, positions, values);

  EncodingType rootType = EncodingType::Constant; // init to something else
  std::vector<std::pair<std::string, uint32_t>> nestedVisits; // name, level
  traverseEncodings(
      stream,
      [&](EncodingType encodingType,
          DataType /* dataType */,
          uint32_t level,
          uint32_t /* index */,
          const std::string& nestedEncodingName,
          const std::unordered_map<EncodingPropertyType, EncodingProperty>&
          /* properties */) -> bool {
        if (level == 0) {
          rootType = encodingType;
        } else {
          nestedVisits.emplace_back(nestedEncodingName, level);
        }
        return true;
      });

  EXPECT_EQ(rootType, EncodingType::PFOR);
  const std::vector<std::pair<std::string, uint32_t>> expected{
      {"ExceptionPositions", 1u}, {"ExceptionValues", 1u}};
  EXPECT_EQ(nestedVisits, expected);
}

TEST_F(EncodingUtilitiesTest, traverseEncodingsFsstChildren) {
  std::vector<std::string> storage;
  storage.reserve(200);
  for (int i = 0; i < 200; ++i) {
    storage.push_back("common/prefix/for/fsst/tool/" + std::to_string(i % 8));
  }
  Vector<std::string_view> values{pool_.get()};
  for (const auto& value : storage) {
    values.emplace_back(value);
  }

  Buffer buffer{*pool_};
  const auto current = nimble::test::Encoder<FsstEncoding>::encode(
      buffer,
      values,
      CompressionType::Uncompressed,
      {.fsstCompressionTargetRatio = std::numeric_limits<double>::max()});

  // The layout written before decoded lengths existed: no decoded lengths
  // section and no flag in the compression type byte.
  const auto prefixSize = EncodingPrefix::prefixSize(current, false);
  const auto header = FsstEncoding::parseHeader(current, prefixSize);
  std::string older{current.substr(0, prefixSize)};
  older.push_back(static_cast<char>(header.compressionType));
  for (const auto section : {header.symbolTable, header.lengths}) {
    char size[5];
    char* cursor = size;
    varint::writeVarint(static_cast<uint32_t>(section.size()), &cursor);
    older.append(size, cursor);
    older.append(section);
  }
  older.append(header.blob);

  for (const bool hasDecodedLengths : {false, true}) {
    SCOPED_TRACE(hasDecodedLengths ? "decoded lengths" : "no decoded lengths");
    const std::string_view stream =
        hasDecodedLengths ? std::string_view{current} : std::string_view{older};
    EncodingType rootType = EncodingType::Constant; // init to something else
    std::vector<std::tuple<std::string, uint32_t, uint32_t>>
        nestedVisits; // name, level, index
    traverseEncodings(
        stream,
        [&](EncodingType encodingType,
            DataType /* dataType */,
            uint32_t level,
            uint32_t index,
            const std::string& nestedEncodingName,
            const std::unordered_map<EncodingPropertyType, EncodingProperty>&
            /* properties */) -> bool {
          if (level == 0) {
            rootType = encodingType;
          } else {
            nestedVisits.emplace_back(nestedEncodingName, level, index);
          }
          return true;
        });

    EXPECT_EQ(rootType, EncodingType::Fsst);
    std::vector<std::tuple<std::string, uint32_t, uint32_t>> expected{
        {"Lengths", 1u, 0u}};
    if (hasDecodedLengths) {
      expected.emplace_back("DecodedLengths", 1u, 1u);
    }
    EXPECT_EQ(nestedVisits, expected);
  }
}

TEST_F(EncodingUtilitiesTest, traverseEncodingsPforNoExceptions) {
  // With zero exceptions both sub-streams are empty and must be skipped rather
  // than traversed (which would read past the end of the stream).
  auto stream = buildPforUint32Stream(
      /* numExceptions */ 0, /* positions */ "", /* values */ "");

  int nestedVisitCount = 0;
  traverseEncodings(
      stream,
      [&](EncodingType /* encodingType */,
          DataType /* dataType */,
          uint32_t level,
          uint32_t /* index */,
          const std::string& /* nestedEncodingName */,
          const std::unordered_map<EncodingPropertyType, EncodingProperty>&
          /* properties */) -> bool {
        if (level > 0) {
          ++nestedVisitCount;
        }
        return true;
      });

  EXPECT_EQ(nestedVisitCount, 0);
}

TEST_F(EncodingUtilitiesTest, getEncodingLabelPfor) {
  // The rendered label surfaces the picked sub-encodings for the exception
  // side-channels, e.g. PFOR<Uint32>[ExceptionPositions:Trivial<...>,
  // ExceptionValues:Trivial<...>].
  auto positions = buildTrivialUint32Stream({0, 5});
  auto values = buildTrivialUint32Stream({100, 200});
  auto stream = buildPforUint32Stream(/* numExceptions */ 2, positions, values);

  auto label = getEncodingLabel(stream);
  EXPECT_NE(label.find("PFOR"), std::string::npos);
  EXPECT_NE(label.find("ExceptionPositions:Trivial"), std::string::npos);
  EXPECT_NE(label.find("ExceptionValues:Trivial"), std::string::npos);
}

// --- BlockBitPacking nested metadata sub-streams ---

TEST_F(EncodingUtilitiesTest, traverseEncodingsBlockBitPackingChildren) {
  auto baselines =
      buildTrivialUint32Stream({0, 64}, /*useVarintRowCount=*/false);
  auto bitWidths =
      buildTrivialUint32Stream({4, 5}, /*useVarintRowCount=*/false);
  auto offsets = buildTrivialUint32Stream({0, 32}, /*useVarintRowCount=*/false);
  auto stream = buildBlockBitPackingUint32Stream(baselines, bitWidths, offsets);

  EncodingType rootType = EncodingType::Constant; // init to something else
  std::vector<std::string> nestedNames;
  traverseEncodings(
      stream,
      [&](EncodingType encodingType,
          DataType /* dataType */,
          uint32_t level,
          uint32_t /* index */,
          const std::string& nestedEncodingName,
          const std::unordered_map<EncodingPropertyType, EncodingProperty>&
          /* properties */) -> bool {
        if (level == 0) {
          rootType = encodingType;
        } else {
          nestedNames.push_back(nestedEncodingName);
        }
        return true;
      });

  EXPECT_EQ(rootType, EncodingType::BlockBitPacking);
  const std::vector<std::string> expected{
      "Baselines", "BitWidths", "DataOffsets"};
  EXPECT_EQ(nestedNames, expected);
}

TEST_F(EncodingUtilitiesTest, getEncodingLabelBlockBitPacking) {
  // The rendered label surfaces the picked sub-encodings for the per-block
  // metadata, e.g. BlockBitPacking<Uint32>[Baselines:Trivial<...>,
  // BitWidths:Trivial<...>,DataOffsets:Trivial<...>].
  auto baselines =
      buildTrivialUint32Stream({0, 64}, /*useVarintRowCount=*/false);
  auto bitWidths =
      buildTrivialUint32Stream({4, 5}, /*useVarintRowCount=*/false);
  auto offsets = buildTrivialUint32Stream({0, 32}, /*useVarintRowCount=*/false);
  auto stream = buildBlockBitPackingUint32Stream(baselines, bitWidths, offsets);

  auto label = getEncodingLabel(stream);
  EXPECT_NE(label.find("BlockBitPacking"), std::string::npos);
  EXPECT_NE(label.find("Baselines:Trivial"), std::string::npos);
  EXPECT_NE(label.find("BitWidths:Trivial"), std::string::npos);
  EXPECT_NE(label.find("DataOffsets:Trivial"), std::string::npos);
}

// --- PartitionedEliasFano nested directories ---

TEST_F(EncodingUtilitiesTest, traverseEncodingsPartitionedEliasFanoChildren) {
  nimble::Buffer buffer(*pool_);
  // Partitions [3, 5] and [1, 2].
  nimble::Vector<uint32_t> values(pool_.get());
  for (const uint32_t value : {3, 5, 1, 2}) {
    values.push_back(value);
  }
  const auto stream = nimble::test::Encoder<
      nimble::PartitionedEliasFanoEncoding<uint32_t>>::encode(buffer, values);

  EncodingType rootType = EncodingType::Constant; // init to something else
  std::vector<std::string> nestedNames;
  traverseEncodings(
      stream,
      [&](EncodingType encodingType,
          DataType /* dataType */,
          uint32_t level,
          uint32_t /* index */,
          const std::string& nestedEncodingName,
          const std::unordered_map<EncodingPropertyType, EncodingProperty>&
          /* properties */) -> bool {
        if (level == 0) {
          rootType = encodingType;
        } else {
          nestedNames.push_back(nestedEncodingName);
        }
        return true;
      });

  EXPECT_EQ(rootType, EncodingType::PartitionedEliasFano);
  const std::vector<std::string> expected{"PartitionOffsets", "PartitionBases"};
  EXPECT_EQ(nestedNames, expected);
}

// --- Reversed nested values ---

TEST_F(EncodingUtilitiesTest, traverseEncodingsReversedChild) {
  nimble::Buffer buffer(*pool_);
  nimble::Vector<int32_t> values(pool_.get());
  for (const int32_t value : {5, 3, 1, -1}) {
    values.push_back(value);
  }
  const auto stream =
      nimble::test::Encoder<nimble::ReversedEncoding<int32_t>>::encode(
          buffer, values);

  struct TraversedEncoding {
    EncodingType encodingType;
    uint32_t level;
    std::string nestedEncodingName;
  };
  std::vector<TraversedEncoding> traversed;
  traverseEncodings(
      stream,
      [&](EncodingType encodingType,
          DataType /* dataType */,
          uint32_t level,
          uint32_t /* index */,
          const std::string& nestedEncodingName,
          const std::unordered_map<EncodingPropertyType, EncodingProperty>&
          /* properties */) -> bool {
        traversed.push_back({encodingType, level, nestedEncodingName});
        return true;
      });

  ASSERT_EQ(traversed.size(), 2);
  EXPECT_EQ(traversed[0].encodingType, EncodingType::Reversed);
  EXPECT_EQ(traversed[0].level, 0);
  EXPECT_EQ(traversed[1].level, 1);
  EXPECT_EQ(traversed[1].nestedEncodingName, "Values");
}

TEST_F(EncodingUtilitiesTest, traverseEncodingsSharedDictionary) {
  nimble::Buffer buffer(*pool_);
  const std::vector<uint32_t> indices{0, 1, 0, 2, 1, 2};
  // Every row is in the dictionary, so the encoding stores none of the values.
  const std::vector<int32_t> values(indices.size());
  const ManualEncodingSelectionPolicyFactory factory{
      {{EncodingType::FixedBitWidth, 1.0}}, std::nullopt};
  const auto encoded = SharedDictionaryEncoding<int32_t>::encode(
      velox::checkedPointerCast<EncodingSelectionPolicy<int32_t>>(
          factory.createPolicy(DataType::Int32)),
      SharedDictionaryEncodingInput{.indices = indices},
      values,
      buffer);

  struct TraversedEncoding {
    EncodingType encodingType;
    DataType dataType;
    uint32_t level;
    uint32_t index;
    std::string nestedEncodingName;
  };
  std::vector<TraversedEncoding> traversed;
  traverseEncodings(
      encoded,
      [&](EncodingType encodingType,
          DataType dataType,
          uint32_t level,
          uint32_t index,
          std::string nestedEncodingName,
          std::unordered_map<EncodingPropertyType, EncodingProperty>
          /* properties */) {
        traversed.push_back(
            TraversedEncoding{
                .encodingType = encodingType,
                .dataType = dataType,
                .level = level,
                .index = index,
                .nestedEncodingName = std::move(nestedEncodingName)});
        return true;
      });

  ASSERT_EQ(traversed.size(), 2);
  EXPECT_EQ(traversed[0].encodingType, EncodingType::SharedDictionary);
  EXPECT_EQ(traversed[0].dataType, DataType::Int32);
  EXPECT_EQ(traversed[0].level, 0);
  EXPECT_TRUE(traversed[0].nestedEncodingName.empty());
  EXPECT_EQ(traversed[1].encodingType, EncodingType::FixedBitWidth);
  EXPECT_EQ(traversed[1].dataType, DataType::Uint32);
  EXPECT_EQ(traversed[1].level, 1);
  EXPECT_EQ(traversed[1].index, 0);
  EXPECT_EQ(traversed[1].nestedEncodingName, "Indices");
}

// --- MainlyInteger nested children ---

TEST_F(EncodingUtilitiesTest, traverseEncodingsMainlyIntegerChildren) {
  // A visited child: (name, level, index, data type, encoded size).
  using Child = std::tuple<std::string, uint32_t, uint32_t, DataType, size_t>;
  const auto traverseChildren = [&](const std::vector<std::string_view>& rows,
                                    nimble::Buffer& buffer) {
    const std::string_view stream =
        nimble::test::Encoder<nimble::MainlyIntegerEncoding>::encode(
            buffer,
            nimble::Vector<std::string_view>{
                pool_.get(), rows.begin(), rows.end()});
    EXPECT_EQ(
        EncodingPrefix::encodingType(stream), EncodingType::MainlyInteger);
    std::vector<Child> children;
    traverseEncodings(
        stream,
        [&](EncodingType /* encodingType */,
            DataType dataType,
            uint32_t level,
            uint32_t index,
            const std::string& nestedEncodingName,
            const std::unordered_map<EncodingPropertyType, EncodingProperty>&
                properties) -> bool {
          if (level == 1) {
            children.emplace_back(
                nestedEncodingName,
                level,
                index,
                dataType,
                std::stoull(
                    properties.at(EncodingPropertyType::EncodedSize).value));
          }
          return true;
        });
    return std::make_pair(stream, children);
  };
  // The child sizes as the decoder reads them: a varint size before the
  // is-integer stream and before the integers. The exceptions run to the end.
  const auto childSizes = [](std::string_view stream) {
    std::string_view body =
        stream.substr(EncodingPrefix::prefixSize(stream, /*useVarint=*/false));
    const size_t isIntegerSize = encoding::readLengthPrefixedBytes(body).size();
    const size_t integersSize = encoding::readLengthPrefixedBytes(body).size();
    return std::make_tuple(isIntegerSize, integersSize, body.size());
  };

  {
    SCOPED_TRACE("mixed");
    nimble::Buffer buffer(*pool_);
    const auto [stream, children] =
        traverseChildren({"12", "x", "-3", "40000", "y"}, buffer);
    const auto [isIntegerSize, integersSize, exceptionsSize] =
        childSizes(stream);
    const std::vector<Child> expected{
        {"IsInteger", 1, 0, DataType::Bool, isIntegerSize},
        {"Integers", 1, 1, DataType::Uint64, integersSize},
        {"Exceptions", 1, 2, DataType::String, exceptionsSize}};
    EXPECT_EQ(children, expected);
  }
  {
    SCOPED_TRACE("all integers");
    nimble::Buffer buffer(*pool_);
    const auto [stream, children] =
        traverseChildren({"12", "-3", "40000"}, buffer);
    const auto [isIntegerSize, integersSize, exceptionsSize] =
        childSizes(stream);
    EXPECT_EQ(isIntegerSize, 0);
    EXPECT_EQ(exceptionsSize, 0);
    const std::vector<Child> expected{
        {"Integers", 1, 1, DataType::Uint64, integersSize}};
    EXPECT_EQ(children, expected);
  }
  {
    SCOPED_TRACE("all exceptions");
    nimble::Buffer buffer(*pool_);
    const auto [stream, children] = traverseChildren({"x", "y", "007"}, buffer);
    const auto [isIntegerSize, integersSize, exceptionsSize] =
        childSizes(stream);
    EXPECT_EQ(isIntegerSize, 0);
    EXPECT_EQ(integersSize, 0);
    const std::vector<Child> expected{
        {"Exceptions", 1, 2, DataType::String, exceptionsSize}};
    EXPECT_EQ(children, expected);
  }
}

TEST_F(EncodingUtilitiesTest, traverseEncodingsSharedDictionaryExceptions) {
  nimble::Buffer buffer(*pool_);
  // The values [40, 5, 7] against the dictionary [7, 40].
  const std::vector<int32_t> values{40, 5, 7};
  const std::vector<uint32_t> indices{1, 0};
  const std::array<bool, 3> inDictionary{true, false, true};
  const ManualEncodingSelectionPolicyFactory factory{
      {{EncodingType::FixedBitWidth, 1.0}}, std::nullopt};
  const auto encoded = SharedDictionaryEncoding<int32_t>::encode(
      velox::checkedPointerCast<EncodingSelectionPolicy<int32_t>>(
          factory.createPolicy(DataType::Int32)),
      SharedDictionaryEncodingInput{
          .indices = indices, .inDictionary = inDictionary},
      values,
      buffer);

  std::vector<std::tuple<EncodingType, uint32_t, uint32_t, std::string>>
      traversed;
  traverseEncodings(
      encoded,
      [&](EncodingType encodingType,
          DataType /* dataType */,
          uint32_t level,
          uint32_t index,
          std::string nestedEncodingName,
          const std::unordered_map<EncodingPropertyType, EncodingProperty>&
          /* properties */) {
        if (level <= 1) {
          traversed.emplace_back(
              encodingType, level, index, std::move(nestedEncodingName));
        }
        return true;
      });

  const std::vector<std::tuple<EncodingType, uint32_t, uint32_t, std::string>>
      expected{
          {EncodingType::SharedDictionary, 0, 0, ""},
          {EncodingType::FixedBitWidth, 1, 0, "Indices"},
          {EncodingType::Trivial, 1, 1, "InDictionary"},
          {EncodingType::FixedBitWidth, 1, 2, "Exceptions"},
      };
  EXPECT_EQ(traversed, expected);
}

TEST_F(EncodingUtilitiesTest, traverseEncodingsSharedDictionaryAllExceptions) {
  nimble::Buffer buffer(*pool_);
  // The values [5, 6] against the dictionary [7, 40]: every row is a miss.
  const std::vector<int32_t> values{5, 6};
  const std::array<bool, 2> inDictionary{false, false};
  const ManualEncodingSelectionPolicyFactory factory{
      {{EncodingType::FixedBitWidth, 1.0}}, std::nullopt};
  const auto encoded = SharedDictionaryEncoding<int32_t>::encode(
      velox::checkedPointerCast<EncodingSelectionPolicy<int32_t>>(
          factory.createPolicy(DataType::Int32)),
      SharedDictionaryEncodingInput{.inDictionary = inDictionary},
      values,
      buffer);

  std::vector<std::tuple<uint32_t, uint32_t, std::string>> traversed;
  traverseEncodings(
      encoded,
      [&](EncodingType /* encodingType */,
          DataType /* dataType */,
          uint32_t level,
          uint32_t index,
          std::string nestedEncodingName,
          const std::unordered_map<EncodingPropertyType, EncodingProperty>&
          /* properties */) {
        if (level <= 1) {
          traversed.emplace_back(level, index, std::move(nestedEncodingName));
        }
        return true;
      });

  const std::vector<std::tuple<uint32_t, uint32_t, std::string>> expected{
      {0, 0, ""},
      {1, 1, "InDictionary"},
      {1, 2, "Exceptions"},
  };
  EXPECT_EQ(traversed, expected);
}

} // namespace facebook::nimble::tools::test
