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
#include "velox/connectors/paimon/PaimonRoaringBitmap.h"

#include <folly/String.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <string>
#include <vector>

#include "velox/common/base/BitUtil.h"
#include "velox/common/base/tests/GTestUtils.h"

namespace facebook::velox::connector::paimon {
namespace {

constexpr auto kType32{PaimonRoaringBitmap::Type::k32Bit};
constexpr auto kType64{PaimonRoaringBitmap::Type::k64Bit};

// A container of a 32-bit Roaring bitmap: the high 16 bits of its values, its
// kind and its values, or for runs the start and length - 1 of each run.
struct RoaringContainer {
  enum class Kind { kArray, kBitmap, kRun };

  uint16_t key;
  Kind kind;
  std::vector<uint16_t> values;
};

// Appends the little-endian bytes of 'value' to 'bytes'.
template <typename T>
void appendLittleEndian(T value, std::string& bytes) {
  for (size_t i = 0; i < sizeof(T); ++i) {
    bytes.push_back(static_cast<char>(static_cast<uint64_t>(value) >> (8 * i)));
  }
}

// Serializes 'containers' in the portable Roaring format, as Java's
// RoaringArray.serialize does.
std::string serializeRoaring32(
    const std::vector<RoaringContainer>& containers) {
  using Kind = RoaringContainer::Kind;
  const auto cardinality = [](const RoaringContainer& container) {
    if (container.kind != Kind::kRun) {
      return static_cast<uint32_t>(container.values.size());
    }
    uint32_t sum{0};
    for (size_t i = 1; i < container.values.size(); i += 2) {
      sum += container.values[i] + 1;
    }
    return sum;
  };
  const auto payloadSize = [&](const RoaringContainer& container) {
    switch (container.kind) {
      case Kind::kArray:
        return 2 * cardinality(container);
      case Kind::kBitmap:
        return uint32_t{8'192};
      case Kind::kRun:
        return static_cast<uint32_t>(2 + 2 * container.values.size());
    }
    VELOX_UNREACHABLE();
  };
  const auto size = static_cast<uint32_t>(containers.size());
  const bool hasRuns = std::any_of(
      containers.begin(), containers.end(), [](const auto& container) {
        return container.kind == Kind::kRun;
      });
  std::string bytes;
  uint32_t offset{0};
  if (hasRuns) {
    appendLittleEndian<uint32_t>(12'347 | ((size - 1) << 16), bytes);
    for (uint32_t i = 0; i < size; i += 8) {
      uint8_t markers{0};
      for (uint32_t j = 0; j < 8 && i + j < size; ++j) {
        if (containers[i + j].kind == Kind::kRun) {
          markers |= 1 << j;
        }
      }
      appendLittleEndian(markers, bytes);
    }
    offset = 4 + 8 * size + (size + 7) / 8;
  } else {
    appendLittleEndian<uint32_t>(12'346, bytes);
    appendLittleEndian(size, bytes);
    offset = 8 + 8 * size;
  }
  for (const auto& container : containers) {
    appendLittleEndian(container.key, bytes);
    appendLittleEndian<uint16_t>(cardinality(container) - 1, bytes);
  }
  if (!hasRuns || size >= 4) {
    for (const auto& container : containers) {
      appendLittleEndian(offset, bytes);
      offset += payloadSize(container);
    }
  }
  for (const auto& container : containers) {
    if (container.kind == Kind::kBitmap) {
      std::vector<uint64_t> words(1'024);
      for (const auto value : container.values) {
        bits::setBit(words.data(), value);
      }
      for (const auto word : words) {
        appendLittleEndian(word, bytes);
      }
      continue;
    }
    if (container.kind == Kind::kRun) {
      appendLittleEndian(
          static_cast<uint16_t>(container.values.size() / 2), bytes);
    }
    for (const auto value : container.values) {
      appendLittleEndian(value, bytes);
    }
  }
  return bytes;
}

// Serializes the Roaring64Bitmap of 'value' as Java's
// Roaring64Bitmap.serialize does: a tree of one leaf and a store of one
// array container.
std::string serializeRoaring64(uint64_t value) {
  std::string bytes;
  // Not empty, 1 key, a leaf without prefix of the high 48 bits of 'value'
  // in big-endian order and of container 0.
  appendLittleEndian<uint8_t>(1, bytes);
  appendLittleEndian<uint64_t>(1, bytes);
  appendLittleEndian<uint8_t>(4, bytes);
  appendLittleEndian<uint16_t>(0, bytes);
  appendLittleEndian<uint8_t>(0, bytes);
  for (int32_t shift = 56; shift >= 16; shift -= 8) {
    appendLittleEndian(static_cast<uint8_t>(value >> shift), bytes);
  }
  appendLittleEndian<uint64_t>(0, bytes);
  // One array of capacity 1, which holds the array container of the low 16
  // bits, then 1 container of which the last is at index 0.
  appendLittleEndian<uint32_t>(1, bytes);
  appendLittleEndian<uint8_t>(0xFE, bytes);
  appendLittleEndian<uint32_t>(1, bytes);
  appendLittleEndian<uint8_t>(1, bytes);
  appendLittleEndian<uint8_t>(2, bytes);
  appendLittleEndian<uint32_t>(1, bytes);
  appendLittleEndian(static_cast<uint16_t>(value), bytes);
  appendLittleEndian<uint64_t>(1, bytes);
  appendLittleEndian<uint32_t>(0, bytes);
  appendLittleEndian<uint32_t>(0, bytes);
  return bytes;
}

// Java's Arrays.hashCode of 'bytes'.
int32_t javaHashCode(std::string_view bytes) {
  uint32_t hash{1};
  for (const char byte : bytes) {
    hash = 31 * hash + static_cast<uint32_t>(static_cast<int8_t>(byte));
  }
  return static_cast<int32_t>(hash);
}

// FieldRoaringBitmap32Agg.agg of the bitmaps 'accumulator' and 'input':
// deserializes both, ORs the input into the accumulator and serializes the
// result after runOptimize.
std::string or32(std::string_view accumulator, std::string_view input) {
  auto bitmap = PaimonRoaringBitmap::deserialize(kType32, accumulator);
  bitmap->orWith(*PaimonRoaringBitmap::deserialize(kType32, input));
  bitmap->optimize();
  return bitmap->serialize();
}

// FieldRoaringBitmap64Agg.agg, as or32() for 64-bit bitmaps.
std::string or64(std::string_view accumulator, std::string_view input) {
  auto bitmap = PaimonRoaringBitmap::deserialize(kType64, accumulator);
  bitmap->orWith(*PaimonRoaringBitmap::deserialize(kType64, input));
  bitmap->optimize();
  return bitmap->serialize();
}

// Paimon Java's FieldRoaringBitmap32Agg ORs bitmaps in the portable Roaring
// format: it deserializes both, ORs the input into the accumulator and
// serializes the result after runOptimize. Each container of 2^16 values is an
// array, a bitmap or runs, and Java's operations decide the kind from the kinds
// of their inputs, so the bytes do too. Expected bytes are Paimon Java
// 1.4.1's.
TEST(PaimonRoaringBitmapTest, or32) {
  struct TestParam {
    std::string testName;
    std::string accumulator;
    std::string input;
    std::string expected;

    std::string debugString() const {
      return testName;
    }
  };
  const std::vector<TestParam> testSettings{
      // {0, 1, 2} ORed with {10}: 4 values in 2 runs are as large as an array
      // as they are as runs, and an array stays an array.
      {"array tie",
       "3a300000010000000000020010000000000001000200",
       "3a3000000100000000000000100000000a00",
       "3a3000000100000000000300100000000000010002000a00"},
      // The same values with {0, 1, 2} as a run: runs stay runs.
      {"run tie",
       "3b3000000100000200010000000200",
       "3a3000000100000000000000100000000a00",
       "3b30000001000003000200000002000a000000"},
      {"other array",
       "3a300000010000000000020010000000000001000200",
       "3a3000000100000001000000100000000000",
       "3a300000020000000000020001000000180000001e0000000000010002000000"},
      {"other runs",
       "3b3000000100000200010000000200",
       "3a3000000100000001000000100000000000",
       "3b3001000100000200010000000100000002000000"},
      {"contiguous values become runs",
       "3a300000010000000000020010000000010003000500",
       "3a30000001000000000001001000000002000400",
       "3b3000000100000400010001000400"},
      {"empty bitmaps",
       "3a30000000000000",
       "3a30000000000000",
       "3a30000000000000"},
      // Runs [0, 0] and [2, 2] take more bytes than the array {0, 2}.
      {"runs larger than an array become an array",
       "3b300000010000010002000000000002000000",
       "3a3000000100000001000000100000000000",
       "3a300000020000000000010001000000180000001c000000000002000000"},
      // Bitmaps with runs list the container offsets from 4 containers on.
      {"offsets of runs",
       "3b3004001f00000200010002000200020003000200040002002d000000330000"
       "00390000003f0000004500000001000000020001000000020001000000020001"
       "0000000200010000000200",
       "3a3000000100000005000000100000000000",
       "3b3005001f000002000100020002000200030002000400020005000000350000"
       "003b00000041000000470000004d000000530000000100000002000100000002"
       "000100000002000100000002000100000002000000"},
      {"offsets",
       "3a3000000400000000000000010000000200000003000000280000002a000000"
       "2c0000002e0000000000000000000000",
       "3a3000000100000004000000100000000000",
       "3a30000005000000000000000100000002000000030000000400000030000000"
       "3200000034000000360000003800000000000000000000000000"},
      // Java orders the high 16 bits of the ints as unsigned values.
      {"negative values",
       "3a3000000200000000000000ffff0000180000001a0000000500ffff",
       "3a3000000100000000800000100000000000",
       "3a300000030000000000000000800000ffff0000200000002200000024000000"
       "05000000ffff"},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    EXPECT_EQ(
        folly::hexlify(or32(
            folly::unhexlify(testData.accumulator),
            folly::unhexlify(testData.input))),
        testData.expected);
  }
}

// Containers of more than 4,096 values: Java ORs arrays into a bitmap and
// keeps a bitmap ORed with anything a bitmap, and runOptimize then turns a
// bitmap into runs if they take fewer bytes.
TEST(PaimonRoaringBitmapTest, or32LargeContainers) {
  using Kind = RoaringContainer::Kind;
  const auto evens = [](uint16_t begin, uint16_t end) {
    std::vector<uint16_t> values;
    for (uint32_t value = begin; value < end; value += 2) {
      values.push_back(static_cast<uint16_t>(value));
    }
    return values;
  };
  struct TestParam {
    std::string testName;
    RoaringContainer accumulator;
    RoaringContainer input;
    RoaringContainer expected;

    std::string debugString() const {
      return testName;
    }
  };
  const std::vector<TestParam> testSettings{
      // 6,000 values in arrays become a bitmap of 4,000 values, which Java
      // turns back into an array.
      {"arrays of 4,096 values or fewer",
       {0, Kind::kArray, evens(0, 6'000)},
       {0, Kind::kArray, evens(2'000, 8'000)},
       {0, Kind::kArray, evens(0, 8'000)}},
      {"arrays of more than 4,096 values",
       {0, Kind::kArray, evens(0, 8'000)},
       {0, Kind::kArray, evens(8'000, 12'000)},
       {0, Kind::kBitmap, evens(0, 12'000)}},
      {"a bitmap and an array",
       {0, Kind::kBitmap, evens(0, 10'000)},
       {0, Kind::kArray, {1}},
       {0,
        Kind::kBitmap,
        [&] {
          auto values = evens(0, 10'000);
          values.insert(values.begin() + 1, 1);
          return values;
        }()}},
      // [0, 10,000) and 20,000 are 2 runs.
      {"a bitmap of few runs",
       {0, Kind::kBitmap, evens(0, 10'000)},
       {0, Kind::kRun, {1, 9'998, 20'000, 0}},
       {0, Kind::kRun, {0, 9'999, 20'000, 0}}},
      {"runs and a bitmap",
       {0, Kind::kRun, {20'000, 99}},
       {0, Kind::kBitmap, evens(0, 10'000)},
       {0,
        Kind::kBitmap,
        [&] {
          auto values = evens(0, 10'000);
          for (uint16_t value = 20'000; value < 20'100; ++value) {
            values.push_back(value);
          }
          return values;
        }()}},
      {"full container",
       {0, Kind::kBitmap, evens(0, 10'000)},
       {0, Kind::kRun, {0, 65'535}},
       {0, Kind::kRun, {0, 65'535}}},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    EXPECT_EQ(
        or32(
            serializeRoaring32({testData.accumulator}),
            serializeRoaring32({testData.input})),
        serializeRoaring32({testData.expected}));
  }
}

// Paimon Java's FieldRoaringBitmap64Agg ORs Roaring64Bitmap serializations.
// Java's Roaring64Bitmap maps the high 48 bits of the values to the index of a
// container in a store through an adaptive radix tree, and serializes the
// tree and the store as they are. ORing a bitmap into the accumulator inserts
// its new keys into the tree and its new containers into the store, so the
// bytes depend on which bitmap is the accumulator. Unlike rbm32, runOptimize
// keeps runs that take more bytes than the values. Expected bytes are Paimon
// Java 1.4.1's.
TEST(PaimonRoaringBitmapTest, or64) {
  struct TestParam {
    std::string testName;
    std::string accumulator;
    std::string input;
    std::string expected;
    // Expected bytes of addReversed, if they differ.
    std::optional<std::string> expectedReversed;

    std::string debugString() const {
      return testName;
    }
  };
  const std::vector<TestParam> testSettings{
      {"one container",
       "01010000000000000004000000000000000000000000000000000001000000fe"
       "0100000001020300000001000300050001000000000000000000000000000000",
       "01010000000000000004000000000000000000000000000000000001000000fe"
       "010000000102020000000200040001000000000000000000000000000000",
       "01010000000000000004000000000000000000000000000000000001000000fe"
       "0100000001000500000001000100040001000000000000000000000000000000",
       std::nullopt},
      {"two keys",
       "01010000000000000004000000000000000000000000000000000001000000fe"
       "01000000010201000000010001000000000000000000000000000000",
       "01010000000000000004000000000001000000000000000000000001000000fe"
       "01000000010201000000000001000000000000000000000000000000",
       "0102000000000000000002000200000000010004000000000000000000000000"
       "000000000004000000000001000000010000000000000001000000fe02000000"
       "0102010000000100010201000000000002000000000000000000000001000000",
       "0102000000000000000002000200000000010004000000000000000000010000"
       "000000000004000000000001000000000000000000000001000000fe02000000"
       "0102010000000000010201000000010002000000000000000000000001000000"},
      {"empty bitmaps", "00", "00", "00", std::nullopt},
      {"empty accumulator",
       "00",
       "0102000000000000000002000300000000000200040000000000000000000000"
       "00000000000004000000000000020000010000000000000001000000fe020000"
       "0001020100000007000102010000000000020000000000000000000000010000"
       "00",
       "0102000000000000000002000300000000000200040000000000000000000000"
       "00000000000004000000000000020000010000000000000001000000fe020000"
       "0001020100000007000102010000000000020000000000000000000000010000"
       "00",
       std::nullopt},
      // Runs [0, 0] and [2, 2] stay runs.
      {"runs larger than an array",
       "01010000000000000004000000000000000000000000000000000001000000fe"
       "0100000001000200000002000000000002000000010000000000000000000000"
       "00000000",
       "01010000000000000004000000000000000010000000000000000001000000fe"
       "01000000010201000000000001000000000000000000000000000000",
       "0102000000000000000002000500000000000000100004000000000000000000"
       "000000000000000004000000000000000010010000000000000001000000fe02"
       "0000000100020000000200000000000200000001020100000000000200000000"
       "0000000000000001000000",
       "0102000000000000000002000500000000000000100004000000000000000000"
       "010000000000000004000000000000000010000000000000000001000000fe02"
       "0000000102010000000000010002000000020000000000020000000200000000"
       "0000000000000001000000"},
      // Java orders the high 48 bits of the longs as unsigned values.
      {"negative values",
       "010200000000000000000200000000ff00040000000000000000000100000000"
       "00000004000000ffffffffffff000000000000000001000000fe020000000102"
       "01000000ffff010201000000050002000000000000000000000001000000",
       "01010000000000000004000000800000000000000000000000000001000000fe"
       "01000000010201000000000001000000000000000000000000000000",
       "0103000000000000000003000000ff8000040000000000000000000100000000"
       "00000004000000800000000000020000000000000004000000ffffffffffff00"
       "0000000000000001000000fe03000000010201000000ffff0102010000000500"
       "010201000000000003000000000000000000000002000000",
       "0103000000000000000003000000ff8000040000000000000000000100000000"
       "00000004000000800000000000000000000000000004000000ffffffffffff02"
       "0000000000000001000000fe0300000001020100000000000102010000000500"
       "010201000000ffff03000000000000000000000002000000"},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    const auto accumulator = folly::unhexlify(testData.accumulator);
    const auto input = folly::unhexlify(testData.input);
    EXPECT_EQ(folly::hexlify(or64(accumulator, input)), testData.expected);
    // FieldAggregator.aggReversed ORs the accumulator into the input.
    EXPECT_EQ(
        folly::hexlify(or64(input, accumulator)),
        testData.expectedReversed.value_or(testData.expected));
  }
}

// ORs the bitmaps of one value each into the accumulator, as a key with a row
// per value does. The new keys grow the tree from a leaf to nodes of 4, 16, 48
// and 256 children, and split the prefixes nodes share. Expected sizes and
// Arrays.hashCode values are those of Paimon Java 1.4.1's bytes.
TEST(PaimonRoaringBitmapTest, or64Tree) {
  const auto shiftedKeys = [](int32_t count, int32_t step) {
    std::vector<uint64_t> values;
    values.reserve(count);
    for (int32_t i = 0; i < count; ++i) {
      values.push_back(static_cast<uint64_t>(i * step % count) << 16);
    }
    return values;
  };
  struct TestParam {
    std::string testName;
    std::vector<uint64_t> values;
    size_t expectedSize;
    int32_t expectedHash;

    std::string debugString() const {
      return testName;
    }
  };
  const std::vector<TestParam> testSettings{
      {"node of 16 children",
       {4ULL << 16, 3ULL << 16, 2ULL << 16, 1ULL << 16, 0},
       190,
       -1'044'854'776},
      {"node of 48 children", shiftedKeys(17, 7), 743, 2'063'788'035},
      {"node of 256 children", shiftedKeys(49, 5), 1'363, 1'218'492'198},
      {"prefix splits",
       {1ULL << 16, 2ULL << 16, 1ULL << 40, 1ULL << 32, 3ULL << 40, 1ULL << 56},
       224,
       535'202'942},
      // The store grows its capacity by half each time it is full.
      {"store capacity",
       [] {
         std::vector<uint64_t> values;
         values.reserve(10);
         for (uint64_t i = 0; i < 10; ++i) {
           values.push_back((i << 16) | i);
         }
         return values;
       }(),
       322,
       -634'358'985},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    // Java deserializes the accumulator for each merge.
    auto bytes = serializeRoaring64(testData.values[0]);
    for (size_t i = 1; i < testData.values.size(); ++i) {
      bytes = or64(bytes, serializeRoaring64(testData.values[i]));
    }
    EXPECT_EQ(bytes.size(), testData.expectedSize);
    EXPECT_EQ(javaHashCode(bytes), testData.expectedHash);
  }
}

// Deserializing and serializing a bitmap that Java wrote gives its bytes back.
TEST(PaimonRoaringBitmapTest, serializeRoundTrip) {
  const std::vector<std::string> bitmaps32{
      "3a30000000000000",
      // An array, with the container offsets of bitmaps without runs.
      "3a3000000100000000000300100000000000010002000a00",
      // Runs and an array, without offsets for fewer than 4 containers.
      "3b3001000100000200010000000100000002000000",
      // 6 containers with runs, with offsets.
      "3b3005001f000002000100020002000200030002000400020005000000350000"
      "003b00000041000000470000004d000000530000000100000002000100000002"
      "000100000002000100000002000100000002000000",
  };
  for (const auto& bitmap : bitmaps32) {
    SCOPED_TRACE(bitmap);
    EXPECT_EQ(
        folly::hexlify(
            PaimonRoaringBitmap::deserialize(kType32, folly::unhexlify(bitmap))
                ->serialize()),
        bitmap);
  }
  const std::vector<std::string> bitmaps64{
      "00",
      "01010000000000000004000000000000000000000000000000000001000000fe"
      "0100000001000500000001000100040001000000000000000000000000000000",
  };
  for (const auto& bitmap : bitmaps64) {
    SCOPED_TRACE(bitmap);
    EXPECT_EQ(
        folly::hexlify(
            PaimonRoaringBitmap::deserialize(kType64, folly::unhexlify(bitmap))
                ->serialize()),
        bitmap);
  }
}

// An empty bitmap holds no values and has the bytes of Java's empty bitmaps.
TEST(PaimonRoaringBitmapTest, emptyBitmaps) {
  struct TestParam {
    PaimonRoaringBitmap::Type type;
    std::string expectedBytes;

    std::string debugString() const {
      return expectedBytes;
    }
  };
  const std::vector<TestParam> testSettings{
      {kType32, "3a30000000000000"},
      {kType64, "00"},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    const auto bitmap = PaimonRoaringBitmap::create(testData.type);
    EXPECT_EQ(bitmap->type(), testData.type);
    bitmap->orWith(*PaimonRoaringBitmap::create(testData.type));
    bitmap->optimize();
    EXPECT_EQ(bitmap->cardinality(), 0u);
    EXPECT_FALSE(bitmap->contains(0));
    EXPECT_EQ(folly::hexlify(bitmap->serialize()), testData.expectedBytes);
  }
}

// orWith() takes a bitmap of the same type only.
TEST(PaimonRoaringBitmapTest, orWithOtherType) {
  const auto bitmap32 = PaimonRoaringBitmap::create(kType32);
  const auto bitmap64 = PaimonRoaringBitmap::create(kType64);
  VELOX_ASSERT_RUNTIME_THROW(
      bitmap32->orWith(*bitmap64),
      "Cannot OR a 64-bit bitmap into a 32-bit bitmap");
  VELOX_ASSERT_RUNTIME_THROW(
      bitmap64->orWith(*bitmap32),
      "Cannot OR a 32-bit bitmap into a 64-bit bitmap");
}

TEST(PaimonRoaringBitmapTest, cardinalityAndContains32) {
  using Kind = RoaringContainer::Kind;
  std::vector<uint16_t> evens;
  for (uint32_t value = 0; value < 10'000; value += 2) {
    evens.push_back(static_cast<uint16_t>(value));
  }
  // An array, a bitmap and runs. Java orders the high 16 bits as unsigned
  // values.
  const auto bitmap = PaimonRoaringBitmap::deserialize(
      kType32,
      serializeRoaring32({
          {0, Kind::kArray, {1, 5, 65'535}},
          {1, Kind::kBitmap, evens},
          {65'535, Kind::kRun, {0, 99, 1'000, 0}},
      }));
  EXPECT_EQ(bitmap->type(), kType32);
  EXPECT_EQ(bitmap->cardinality(), 3u + 5'000 + 101);
  constexpr uint32_t kOne{1 << 16};
  constexpr uint32_t kLast{65'535u << 16};
  for (const auto value :
       {1u,
        5u,
        65'535u,
        kOne,
        kOne + 9'998,
        kLast,
        kLast + 99,
        kLast + 1'000}) {
    EXPECT_TRUE(bitmap->contains(value)) << value;
  }
  // Values past 32 bits are not in the bitmap, even when their low 32 bits are.
  for (const auto value :
       {0ULL,
        2ULL,
        65'534ULL,
        kOne + 1ULL,
        kOne + 10'000ULL,
        2ULL * kOne,
        kLast - kOne + 0ULL,
        kLast + 100ULL,
        kLast + 1'001ULL,
        (1ULL << 32) | 1,
        (1ULL << 63) | kOne}) {
    EXPECT_FALSE(bitmap->contains(value)) << value;
  }
}

TEST(PaimonRoaringBitmapTest, cardinalityAndContains64) {
  // Values under 5 keys, with two values in each of two containers.
  const std::vector<uint64_t> values{
      1, 7, 1ULL << 16, 1ULL << 40, (1ULL << 40) | 3, 1ULL << 63, ~0ULL};
  auto bitmap =
      PaimonRoaringBitmap::deserialize(kType64, serializeRoaring64(values[0]));
  for (size_t i = 1; i < values.size(); ++i) {
    bitmap->orWith(*PaimonRoaringBitmap::deserialize(
        kType64, serializeRoaring64(values[i])));
  }
  EXPECT_EQ(bitmap->type(), kType64);
  EXPECT_EQ(bitmap->cardinality(), values.size());
  for (const auto value : values) {
    EXPECT_TRUE(bitmap->contains(value)) << value;
  }
  for (const auto value :
       {0ULL,
        2ULL,
        (1ULL << 16) | 1,
        1ULL << 32,
        (1ULL << 40) | 1,
        (1ULL << 63) | 1,
        ~0ULL - 1}) {
    EXPECT_FALSE(bitmap->contains(value)) << value;
  }
}

// Java fails to deserialize these bitmaps, or reads past their end.
TEST(PaimonRoaringBitmapTest, errors) {
  // Valid bitmaps of {1} to OR with.
  const auto valid32 = folly::unhexlify("3a3000000100000000000000100000000100");
  const auto valid64 = folly::unhexlify(
      "01010000000000000004000000000000000000000000000000000001000000fe01"
      "000000010201000000010001000000000000000000000000000000");
  struct TestParam {
    std::string bitmap;
    std::string expectedError;

    std::string debugString() const {
      return bitmap;
    }
  };
  const std::vector<TestParam> testSettings32{
      {"00000000", "Unknown cookie: 0"},
      {"3a300000ffffffff", "Invalid number of containers: -1"},
      // A run of 65,535 and 65,536.
      {"3b30000001000001000100ffff0100",
       "Run ends past its container: 65535 + 1"},
  };
  for (const auto& testData : testSettings32) {
    SCOPED_TRACE(testData.debugString());
    VELOX_ASSERT_USER_THROW(
        or32(valid32, folly::unhexlify(testData.bitmap)),
        testData.expectedError);
  }
  const std::vector<TestParam> testSettings64{
      {"01010000000000000009000000", "Unknown node type: 9"},
      {"01010000000000000004000000000000000000000000000000000001000000fe"
       "0100000007",
       "Unknown container tag: 7"},
      {"01010000000000000004000000000000000000000000000000000001000000fe"
       "01000000010501000000",
       "Unknown container type: 5"},
      // An array of 2^31 - 1 values in 2 bytes.
      {"01010000000000000004000000000000000000000000000000000001000000fe"
       "010000000102ffffff7f01000100000000000000000000000000000000",
       "Invalid cardinality: 2147483647"},
      // A leaf of container 1 in a store of 1 container.
      {"01010000000000000004000000000000000000010000000000000001000000fe"
       "01000000010201000000010001000000000000000000000000000000",
       "Missing container: 1"},
  };
  for (const auto& testData : testSettings64) {
    SCOPED_TRACE(testData.debugString());
    VELOX_ASSERT_USER_THROW(
        or64(valid64, folly::unhexlify(testData.bitmap)),
        testData.expectedError);
  }
  // Java writes no such bitmaps, and would OR and serialize them wrongly.
  {
    using Kind = RoaringContainer::Kind;
    VELOX_ASSERT_USER_THROW(
        or32(
            valid32,
            serializeRoaring32(
                {{5, Kind::kArray, {1}}, {2, Kind::kArray, {1}}})),
        "Container keys must increase: 2 after 5");
    VELOX_ASSERT_USER_THROW(
        or32(
            valid32,
            serializeRoaring32(
                {{3, Kind::kArray, {1}}, {3, Kind::kArray, {2}}})),
        "Container keys must increase: 3 after 3");
  }
  {
    // A tree of 2 keys whose root is a node of 48 children without prefix.
    // The slots of key bytes 0 to 7 are the bytes of the first word from the
    // highest: key bytes 3 and 7 in slot 0. No other key byte has a child.
    std::string node48{
        "01"
        "0200000000000000"
        "02"
        "0200"
        "00"
        "00ffffff00ffffff"};
    for (int32_t i = 0; i < 31; ++i) {
      node48 += "ffffffffffffffff";
    }
    // The leaves of containers 0 and 1, a store of {1} and {1}, then the
    // number of containers and the index of the last.
    node48 +=
        "04"
        "0000"
        "00"
        "030000000000"
        "0000000000000000"
        "04"
        "0000"
        "00"
        "070000000000"
        "0100000000000000"
        "01000000"
        "fe"
        "02000000"
        "01"
        "02"
        "01000000"
        "0100"
        "01"
        "02"
        "01000000"
        "0100"
        "0200000000000000"
        "00000000"
        "01000000";
    VELOX_ASSERT_USER_THROW(
        or64(valid64, folly::unhexlify(node48)),
        "Node of 48 children uses slot 0 twice");
  }
  {
    // The store of 2 containers says its last container is at 0, 0, not
    // 0, 1, so adding a key would replace the container at 0, 1.
    const auto staleIndex = folly::unhexlify(
        "0102000000000000000002000200000000010004000000000000000000000000"
        "000000000004000000000001000000010000000000000001000000fe02000000"
        "0102010000000100010201000000000002000000000000000000000000000000");
    VELOX_ASSERT_USER_THROW(
        or64(staleIndex, serializeRoaring64(5ULL << 16)),
        "Invalid index of the last container: 0, 1");
  }
  // Bitmaps that end early fail in the stream that reads them.
  for (const std::string bitmap :
       {"", "3a300000", "3a30000001000000000000001000000000"}) {
    SCOPED_TRACE(bitmap);
    VELOX_ASSERT_RUNTIME_THROW(
        or32(valid32, folly::unhexlify(bitmap)),
        "Reading past end of BufferInputStream");
  }
  // Java reads a tree after any tag but 0.
  for (const std::string bitmap : {"", "02"}) {
    SCOPED_TRACE(bitmap);
    VELOX_ASSERT_RUNTIME_THROW(
        or64(valid64, folly::unhexlify(bitmap)),
        "Reading past end of BufferInputStream");
  }
}

} // namespace
} // namespace facebook::velox::connector::paimon
