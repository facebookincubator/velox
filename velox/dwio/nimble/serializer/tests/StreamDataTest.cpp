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

#include <algorithm>
#include <array>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <string_view>
#include <type_traits>
#include <unordered_map>

#include <fmt/format.h>
#include <folly/Random.h>
#include <glog/logging.h>
#include <gtest/gtest.h>
#include <lz4.h>
#include <zstd.h>

#include "velox/common/Casts.h"
#include "velox/common/base/BitUtil.h"
#include "velox/common/memory/Memory.h"
#include "velox/dwio/nimble/common/ChunkHeader.h"
#include "velox/dwio/nimble/common/Exceptions.h"
#include "velox/dwio/nimble/common/SchemaBuilder.h"
#include "velox/dwio/nimble/common/Varint.h"
#include "velox/dwio/nimble/common/Vector.h"
#include "velox/dwio/nimble/common/tests/GTestUtils.h"
#include "velox/dwio/nimble/encodings/ConstantEncoding.h"
#include "velox/dwio/nimble/encodings/NullableEncoding.h"
#include "velox/dwio/nimble/encodings/SharedDictionaryEncoding.h"
#include "velox/dwio/nimble/encodings/TrivialEncoding.h"
#include "velox/dwio/nimble/encodings/common/EncodingFactory.h"
#include "velox/dwio/nimble/encodings/common/EncodingLayout.h"
#include "velox/dwio/nimble/encodings/common/EncodingPrefix.h"
#include "velox/dwio/nimble/encodings/common/EncodingPrimitives.h"
#include "velox/dwio/nimble/encodings/selection/EncodingSelectionPolicy.h"
#include "velox/dwio/nimble/encodings/selection/tests/RandomEncodingSelectionPolicy.h"
#include "velox/dwio/nimble/encodings/tests/SharedDictionaryEncodingTestUtils.h"
#include "velox/dwio/nimble/encodings/tests/TestUtils.h"
#include "velox/dwio/nimble/serializer/SerializationHeader.h"
#include "velox/dwio/nimble/serializer/StreamData.h"
#include "velox/dwio/nimble/serializer/StreamDataParser.h"
#include "velox/dwio/nimble/serializer/StreamDataWriter.h"
#include "velox/dwio/nimble/serializer/legacy/TrailerReader.h"
#include "velox/dwio/nimble/writer/BufferGrowthPolicy.h"
#include "velox/dwio/nimble/writer/StreamData.h"

using namespace facebook::nimble;
using namespace facebook::nimble::serde;
using namespace facebook::velox;

// Tests for the serde stream-data wire format, grouped by the class under
// test: StreamData (decode), StreamDataParser (blob walk), StreamDataWriter
// (encode) and the detail:: trailer codec they share.

// ---------------------------------------------------------------------------
// StreamData
// ---------------------------------------------------------------------------

class StreamDataTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
  }

  void SetUp() override {
    pool_ = memory::memoryManager()->addLeafPool("stream_data_test");
  }

  std::shared_ptr<memory::MemoryPool> pool_;
};

TEST_F(StreamDataTest, zeroCountDecodeIsNoOp) {
  // Empty streams are omitted from the payload, so they never carry an
  // encoding. A zero-count decode of such a stream must be a no-op rather than
  // throwing on the missing encoding.
  std::vector<BufferPtr> stringBuffers;
  BufferPtr decompressionBuffer;
  serde::StreamData sd(
      /*data=*/{},
      ScalarKind::Undefined,
      stringBuffers,
      pool_.get(),
      serde::StreamData::Options{.decompressionBuffer = &decompressionBuffer});
  ASSERT_FALSE(sd.hasEncoding());

  const auto result =
      sd.decode(/*output=*/nullptr, /*offset=*/0, /*count=*/0, sizeof(int32_t));
  EXPECT_EQ(result.numOutputRows, 0);
  EXPECT_EQ(result.nonNullOutputRows, 0);
}

TEST_F(StreamDataTest, decodeWithoutEncodingThrows) {
  std::vector<BufferPtr> stringBuffers;
  BufferPtr decompressionBuffer;
  serde::StreamData sd(
      /*data=*/{},
      ScalarKind::Undefined,
      stringBuffers,
      pool_.get(),
      serde::StreamData::Options{.decompressionBuffer = &decompressionBuffer});

  std::vector<int32_t> output(4);
  NIMBLE_ASSERT_THROW(
      sd.decode(
          output.data(),
          /*offset=*/0,
          static_cast<uint32_t>(output.size()),
          sizeof(int32_t)),
      "StreamData has no encoding to decode");
}

TEST_F(StreamDataTest, resetRebindsAlternatingEncodings) {
  // A stream whose segments alternate between two encodings, as a stream
  // does across payloads of different shapes, rebuilds its encoding on each
  // switch, as the current one does not rebind; every segment decodes as its
  // own.
  facebook::nimble::Buffer buffer{*pool_};
  const auto makeValues = [&](const std::vector<int32_t>& values) {
    Vector<int32_t> vector{pool_.get(), values.size()};
    std::copy(values.begin(), values.end(), vector.begin());
    return vector;
  };
  const std::vector<int32_t> constantValues{5, 5, 5};
  const std::vector<int32_t> trivialValues{1, 2};
  const auto constant = test::Encoder<ConstantEncoding<int32_t>>::encode(
      buffer, makeValues(constantValues));
  const auto trivial = test::Encoder<TrivialEncoding<int32_t>>::encode(
      buffer, makeValues(trivialValues));

  std::vector<BufferPtr> stringBuffers;
  BufferPtr decompressionBuffer;
  serde::StreamData stream(
      constant,
      ScalarKind::Int32,
      stringBuffers,
      pool_.get(),
      serde::StreamData::Options{
          .streamEncodingUsesVarintRowCount = false,
          .decompressionBuffer = &decompressionBuffer});
  for (int round = 0; round < 3; ++round) {
    for (const auto& [data, expected] :
         {std::pair{constant, constantValues},
          std::pair{trivial, trivialValues}}) {
      stream.reset(
          data,
          {.useVarintRowCount = false},
          /*rebindEncoding=*/true);
      std::vector<int32_t> output(expected.size());
      stream.decode(
          output.data(),
          /*offset=*/0,
          static_cast<uint32_t>(output.size()),
          sizeof(int32_t));
      EXPECT_EQ(output, expected);
    }
  }
}

TEST_F(StreamDataTest, sharedDictionaryDecodesAgainstSetAlphabet) {
  // The same SharedDictionary segment decodes against whichever alphabet is
  // set, as payloads of two files with their own dictionaries do, also when
  // the encoding would otherwise be rebound.
  facebook::nimble::Buffer buffer{*pool_};
  const std::vector<uint32_t> indices{2, 0, 1};
  // Every row is in the dictionary, so the encoding stores none of the values.
  const std::vector<int32_t> values(indices.size());
  const auto segment = SharedDictionaryEncoding<int32_t>::encode(
      facebook::velox::checkedPointerCast<EncodingSelectionPolicy<int32_t>>(
          defaultEncodingSelectionPolicyCreator()(DataType::Int32)),
      SharedDictionaryEncodingInput{.indices = indices},
      values,
      buffer);
  const std::vector<int32_t> firstEntries{10, 20, 30};
  const std::vector<int32_t> secondEntries{7, 8, 9};
  const auto first = test::createSharedDictionaryAlphabet<int32_t>(
      firstEntries, /*candidateEncodings=*/{}, pool_.get());
  const auto second = test::createSharedDictionaryAlphabet<int32_t>(
      secondEntries, /*candidateEncodings=*/{}, pool_.get());

  std::vector<BufferPtr> stringBuffers;
  BufferPtr decompressionBuffer;
  serde::StreamData stream(
      /*data=*/{},
      ScalarKind::Int32,
      stringBuffers,
      pool_.get(),
      serde::StreamData::Options{.decompressionBuffer = &decompressionBuffer});
  const auto decode = [&] {
    std::vector<int32_t> output(3);
    stream.decode(output.data(), /*offset=*/0, 3, sizeof(int32_t));
    return output;
  };
  for (const auto& [alphabet, expected] :
       {std::pair{first, std::vector<int32_t>{30, 10, 20}},
        std::pair{second, std::vector<int32_t>{9, 7, 8}},
        std::pair{first, std::vector<int32_t>{30, 10, 20}}}) {
    stream.reset(
        segment,
        {.useVarintRowCount = false, .sharedDictionaryAlphabet = alphabet},
        /*rebindEncoding=*/true);
    EXPECT_EQ(decode(), expected);
  }

  NIMBLE_ASSERT_THROW(
      stream.reset(
          segment, {.useVarintRowCount = false}, /*rebindEncoding=*/true),
      "Shared dictionary encoding requires an alphabet.");
}

namespace {

// A SharedDictionary segment of T values with fixed-width row counts: one
// index per row into the alphabet the reader passes.
template <typename T>
std::string_view encodeSharedDictionarySegment(
    facebook::nimble::Buffer& buffer,
    const std::vector<uint32_t>& indices) {
  // Every row is in the dictionary, so the encoding stores none of the values.
  const std::vector<T> values(indices.size());
  return SharedDictionaryEncoding<T>::encode(
      facebook::velox::checkedPointerCast<EncodingSelectionPolicy<T>>(
          defaultEncodingSelectionPolicyCreator()(
              facebook::nimble::TypeTraits<T>::dataType)),
      SharedDictionaryEncodingInput{.indices = indices},
      values,
      buffer,
      Encoding::Options{.useVarintRowCount = false});
}

// `values`, a segment of `numRows` int32 rows, under a Nullable encoding whose
// rows are all non-null. Unlike a SharedDictionary encoding, a Nullable one
// rebinds, rebuilding a child that does not rebind with its own options, so
// it shows which alphabet a rebound encoding decodes against.
std::string_view wrapInNullable(
    facebook::nimble::Buffer& buffer,
    std::string_view values,
    uint32_t numRows,
    memory::MemoryPool* pool) {
  const Vector<bool> nonNulls{pool, numRows, true};
  const auto nulls =
      test::Encoder<TrivialEncoding<bool>>::encode(buffer, nonNulls);
  return NullableEncoding<int32_t>::encodeNullable(
      numRows,
      values,
      nulls,
      buffer,
      Encoding::Options{.useVarintRowCount = false});
}

// A Trivial segment of int32 `values` with fixed-width row counts.
std::string_view encodeTrivialSegment(
    facebook::nimble::Buffer& buffer,
    const std::vector<int32_t>& values,
    memory::MemoryPool* pool) {
  const Vector<int32_t> vector{pool, values.begin(), values.end()};
  return test::Encoder<TrivialEncoding<int32_t>>::encode(buffer, vector);
}

// Decodes the next `count` int32 rows of `stream`, nullable or not.
std::vector<int32_t> decodeInt32s(serde::StreamData& stream, uint32_t count) {
  std::vector<int32_t> output(count);
  std::vector<uint64_t> nulls(bits::nwords(count));
  stream.decode(
      output.data(), /*offset=*/0, count, sizeof(int32_t), [&]() -> void* {
        return nulls.data();
      });
  return output;
}

// An int32 alphabet over `entries`.
std::shared_ptr<const SharedDictionaryAlphabet> int32Alphabet(
    const std::vector<int32_t>& entries,
    memory::MemoryPool* pool) {
  return test::createSharedDictionaryAlphabet<int32_t>(
      entries, /*candidateEncodings=*/{}, pool);
}

} // namespace

TEST_F(StreamDataTest, sharedDictionaryDecodesStringAlphabet) {
  facebook::nimble::Buffer buffer{*pool_};
  const auto segment =
      encodeSharedDictionarySegment<std::string_view>(buffer, {1, 1, 0});
  const std::vector<std::string_view> firstEntries{"us", "ca"};
  const std::vector<std::string_view> secondEntries{"mx", "fr"};
  const auto first = test::createSharedDictionaryAlphabet<std::string_view>(
      firstEntries, /*candidateEncodings=*/{}, pool_.get());
  const auto second = test::createSharedDictionaryAlphabet<std::string_view>(
      secondEntries, /*candidateEncodings=*/{}, pool_.get());
  std::vector<BufferPtr> stringBuffers;
  serde::StreamData stream(stringBuffers, pool_.get());
  const auto decode = [&] {
    std::vector<std::string_view> output(3);
    stream.decodeStrings(3, output.data());
    return output;
  };

  stream.reset(
      segment, {.useVarintRowCount = false, .sharedDictionaryAlphabet = first});
  EXPECT_EQ(decode(), (std::vector<std::string_view>{"ca", "ca", "us"}));

  stream.reset(
      segment,
      {.useVarintRowCount = false, .sharedDictionaryAlphabet = second},
      /*rebindEncoding=*/true);
  EXPECT_EQ(decode(), (std::vector<std::string_view>{"fr", "fr", "mx"}));
}

TEST_F(StreamDataTest, sharedDictionaryAlphabetOfAnotherTypeThrows) {
  facebook::nimble::Buffer buffer{*pool_};
  const auto segment = encodeSharedDictionarySegment<int32_t>(buffer, {0});
  const std::vector<std::string_view> entries{"us"};
  const auto strings = test::createSharedDictionaryAlphabet<std::string_view>(
      entries, /*candidateEncodings=*/{}, pool_.get());
  std::vector<BufferPtr> stringBuffers;
  serde::StreamData stream(stringBuffers, pool_.get());

  NIMBLE_ASSERT_THROW(
      stream.reset(
          segment,
          {.useVarintRowCount = false, .sharedDictionaryAlphabet = strings}),
      "Shared dictionary alphabet has unexpected type.");
}

TEST_F(
    StreamDataTest,
    sharedDictionaryAlphabetChangeRebuildsRebindableEncoding) {
  // A Nullable encoding would rebind to the next segment and rebuild its
  // SharedDictionary child with the alphabet it was built with; a new
  // alphabet must rebuild the whole encoding instead.
  facebook::nimble::Buffer buffer{*pool_};
  const auto segment = wrapInNullable(
      buffer,
      encodeSharedDictionarySegment<int32_t>(buffer, {2, 0, 1}),
      /*numRows=*/3,
      pool_.get());
  const auto first = int32Alphabet({10, 20, 30}, pool_.get());
  const auto second = int32Alphabet({7, 8, 9}, pool_.get());
  std::vector<BufferPtr> stringBuffers;
  serde::StreamData stream(stringBuffers, pool_.get());

  stream.reset(
      segment,
      {.useVarintRowCount = false, .sharedDictionaryAlphabet = first},
      /*rebindEncoding=*/true);
  EXPECT_EQ(decodeInt32s(stream, 3), (std::vector<int32_t>{30, 10, 20}));

  stream.reset(
      segment,
      {.useVarintRowCount = false, .sharedDictionaryAlphabet = second},
      /*rebindEncoding=*/true);
  EXPECT_EQ(decodeInt32s(stream, 3), (std::vector<int32_t>{9, 7, 8}));
}

TEST_F(StreamDataTest, sharedDictionarySameAlphabetRebinds) {
  // Under one alphabet, a repeated Nullable SharedDictionary segment rebinds
  // the current encoding, a Trivial segment between them rebuilds it, and
  // each decodes against that alphabet.
  facebook::nimble::Buffer buffer{*pool_};
  const auto nullable = wrapInNullable(
      buffer,
      encodeSharedDictionarySegment<int32_t>(buffer, {1, 0}),
      /*numRows=*/2,
      pool_.get());
  const auto trivial = encodeTrivialSegment(buffer, {4, 5}, pool_.get());
  const auto alphabet = int32Alphabet({10, 20}, pool_.get());
  std::vector<BufferPtr> stringBuffers;
  serde::StreamData stream(stringBuffers, pool_.get());

  for (int round = 0; round < 3; ++round) {
    SCOPED_TRACE(fmt::format("round {}", round));
    for (int repeat = 0; repeat < 2; ++repeat) {
      stream.reset(
          nullable,
          {.useVarintRowCount = false, .sharedDictionaryAlphabet = alphabet},
          /*rebindEncoding=*/true);
      EXPECT_EQ(decodeInt32s(stream, 2), (std::vector<int32_t>{20, 10}));
    }
    stream.reset(
        trivial,
        {.useVarintRowCount = false, .sharedDictionaryAlphabet = alphabet},
        /*rebindEncoding=*/true);
    EXPECT_EQ(decodeInt32s(stream, 2), (std::vector<int32_t>{4, 5}));
  }
}

TEST_F(StreamDataTest, sharedDictionaryAlphabetToNoAlphabet) {
  // A segment without an alphabet after one with an alphabet, and back: the
  // stream decodes each against the alphabet its own reset() passes, and a
  // SharedDictionary segment reset without one throws rather than decoding
  // against the previous segment's.
  facebook::nimble::Buffer buffer{*pool_};
  const auto shared = wrapInNullable(
      buffer,
      encodeSharedDictionarySegment<int32_t>(buffer, {1, 0}),
      /*numRows=*/2,
      pool_.get());
  const auto trivial = encodeTrivialSegment(buffer, {4, 5}, pool_.get());
  const auto alphabet = int32Alphabet({10, 20}, pool_.get());
  std::vector<BufferPtr> stringBuffers;
  serde::StreamData stream(stringBuffers, pool_.get());

  stream.reset(trivial, {.useVarintRowCount = false}, /*rebindEncoding=*/true);
  EXPECT_EQ(decodeInt32s(stream, 2), (std::vector<int32_t>{4, 5}));
  stream.reset(
      shared,
      {.useVarintRowCount = false, .sharedDictionaryAlphabet = alphabet},
      /*rebindEncoding=*/true);
  EXPECT_EQ(decodeInt32s(stream, 2), (std::vector<int32_t>{20, 10}));
  stream.reset(trivial, {.useVarintRowCount = false}, /*rebindEncoding=*/true);
  EXPECT_EQ(decodeInt32s(stream, 2), (std::vector<int32_t>{4, 5}));
  NIMBLE_ASSERT_THROW(
      stream.reset(
          shared, {.useVarintRowCount = false}, /*rebindEncoding=*/true),
      "Shared dictionary encoding requires an alphabet.");
}

TEST_F(StreamDataTest, releaseSharedDictionaryAlphabet) {
  facebook::nimble::Buffer buffer{*pool_};
  const auto shared = wrapInNullable(
      buffer,
      encodeSharedDictionarySegment<int32_t>(buffer, {1, 0}),
      /*numRows=*/2,
      pool_.get());
  const auto trivial = encodeTrivialSegment(buffer, {4, 5}, pool_.get());
  const auto first = int32Alphabet({10, 20}, pool_.get());
  const auto second = int32Alphabet({7, 8}, pool_.get());
  std::vector<BufferPtr> stringBuffers;
  serde::StreamData stream(stringBuffers, pool_.get());

  // The stream and its encodings hold the alphabet until it is released.
  stream.reset(
      shared,
      {.useVarintRowCount = false, .sharedDictionaryAlphabet = first},
      /*rebindEncoding=*/true);
  EXPECT_EQ(decodeInt32s(stream, 2), (std::vector<int32_t>{20, 10}));
  EXPECT_GT(first.use_count(), 1);
  stream.releaseSharedDictionaryAlphabet();
  EXPECT_EQ(first.use_count(), 1);
  EXPECT_FALSE(stream.hasEncoding());

  // The next reset() rebuilds the encoding, against its own alphabet.
  stream.reset(
      shared,
      {.useVarintRowCount = false, .sharedDictionaryAlphabet = second},
      /*rebindEncoding=*/true);
  EXPECT_EQ(decodeInt32s(stream, 2), (std::vector<int32_t>{8, 7}));

  // A stream reset without an alphabet keeps its encoding and rows.
  stream.reset(trivial, {.useVarintRowCount = false});
  stream.releaseSharedDictionaryAlphabet();
  ASSERT_TRUE(stream.hasEncoding());
  EXPECT_EQ(decodeInt32s(stream, 2), (std::vector<int32_t>{4, 5}));
}

namespace {

// One payload of a stream: its encoded data and the row-count format it was
// encoded with.
struct StreamPayload {
  std::string_view data;
  bool useVarintRowCount;
};

// Random values of one of a few shapes, from `rng` alone so that a seed
// reproduces them.
template <typename T>
Vector<T> makeRandomStreamValues(
    memory::MemoryPool& pool,
    std::mt19937& rng,
    facebook::nimble::Buffer& buffer) {
  const auto numRows = 1 + folly::Random::rand32(600, rng);
  const auto randomValue = [&]() -> T {
    if constexpr (std::is_same_v<T, std::string_view>) {
      std::string value(folly::Random::rand32(24, rng), '\0');
      for (auto& character : value) {
        character = static_cast<char>('a' + folly::Random::rand32(4, rng));
      }
      return buffer.writeString(value);
    } else if constexpr (std::is_same_v<T, bool>) {
      return folly::Random::oneIn(8, rng);
    } else if constexpr (std::is_floating_point_v<T>) {
      return static_cast<T>(folly::Random::rand32(1'000, rng)) / T{8};
    } else {
      return static_cast<T>(folly::Random::rand64(rng));
    }
  };
  // Number of distinct values to draw rows from: one (constant), a few, or
  // every row its own.
  const std::array<uint32_t, 3> numDistinctChoices{1, 4, numRows};
  const auto numDistinct = numDistinctChoices[folly::Random::rand32(3, rng)];
  Vector<T> distinct{&pool};
  for (uint32_t i = 0; i < numDistinct; ++i) {
    distinct.push_back(randomValue());
  }
  Vector<T> values{&pool};
  values.reserve(numRows);
  for (uint32_t row = 0; row < numRows; ++row) {
    values.push_back(distinct[folly::Random::rand32(numDistinct, rng)]);
  }
  return values;
}

// Encodes `values` with random encodings. Half of the time the payload, when
// not nullable, takes the layout of `previous`, so that it rebinds.
template <typename T>
StreamPayload encodeRandomStreamPayload(
    const Vector<T>& values,
    const std::optional<StreamPayload>& previous,
    bool useVarintRowCount,
    memory::MemoryPool& pool,
    std::mt19937& rng,
    facebook::nimble::Buffer& buffer) {
  Encoding::Options options;
  options.useVarintRowCount = useVarintRowCount;
  const std::span<const T> span{values.data(), values.size()};
  if (previous.has_value() &&
      previous->useVarintRowCount == useVarintRowCount &&
      folly::Random::oneIn(2, rng)) {
    try {
      // Nested streams the layout lacks get random encodings.
      auto sameLayoutPolicy = std::make_unique<
          ReplayedEncodingSelectionPolicy<T>>(
          EncodingLayoutCapture::capture(previous->data, options),
          CompressionOptions{},
          [factory =
               facebook::nimble::testing::RandomEncodingSelectionPolicyFactory{
                   rng()}](DataType dataType) {
            return factory.createPolicy(dataType);
          });
      return {
          EncodingFactory::encode<T>(
              std::move(sameLayoutPolicy), span, buffer, options),
          useVarintRowCount};
    } catch (const NimbleUserError& e) {
      if (e.errorCode() != facebook::nimble::error_code::IncompatibleEncoding) {
        throw;
      }
    }
  }
  auto policy = std::make_unique<
      facebook::nimble::testing::RandomEncodingSelectionPolicy<T>>(
      rng(),
      facebook::nimble::testing::RandomEncodingSelectionPolicyFactory::
          defaultEncodingChoices());
  if (!folly::Random::oneIn(4, rng)) {
    return {
        EncodingFactory::encode<T>(std::move(policy), span, buffer, options),
        useVarintRowCount};
  }
  Vector<bool> nonNulls{&pool};
  for (size_t row = 0; row < values.size(); ++row) {
    nonNulls.push_back(!folly::Random::oneIn(3, rng));
  }
  return {
      EncodingFactory::encodeNullable<T>(
          std::move(policy),
          span,
          std::span<const bool>{nonNulls.data(), nonNulls.size()},
          buffer,
          options),
      useVarintRowCount};
}

// Decodes the next `numRows` of both streams and expects the same values and
// nulls.
template <typename T>
void expectSameStreamRows(
    uint32_t numRows,
    memory::MemoryPool& pool,
    serde::StreamData& rebound,
    serde::StreamData& rebuilt) {
  constexpr uint32_t kWidth =
      std::is_same_v<T, std::string_view> ? 0 : sizeof(T);
  Vector<T> reboundValues{&pool, numRows};
  Vector<T> rebuiltValues{&pool, numRows};
  std::vector<uint64_t> reboundNulls(bits::nwords(numRows), ~0ULL);
  std::vector<uint64_t> rebuiltNulls(bits::nwords(numRows), ~0ULL);
  const auto reboundResult = rebound.decode(
      reboundValues.data(), /*offset=*/0, numRows, kWidth, [&]() -> void* {
        return reboundNulls.data();
      });
  const auto rebuiltResult = rebuilt.decode(
      rebuiltValues.data(), /*offset=*/0, numRows, kWidth, [&]() -> void* {
        return rebuiltNulls.data();
      });
  ASSERT_EQ(reboundResult.numOutputRows, rebuiltResult.numOutputRows);
  ASSERT_EQ(reboundResult.nonNullOutputRows, rebuiltResult.nonNullOutputRows);
  ASSERT_EQ(reboundNulls, rebuiltNulls);
  for (uint32_t row = 0; row < numRows; ++row) {
    if (bits::isBitSet(rebuiltNulls.data(), row)) {
      ASSERT_EQ(
          EncodingPhysicalType<T>::asEncodingPhysicalType(reboundValues[row]),
          EncodingPhysicalType<T>::asEncodingPhysicalType(rebuiltValues[row]))
          << "row " << row << " of " << numRows;
    }
  }
}

// Feeds one random sequence of payloads of a `T` stream through two
// StreamData, one rebinding its encoding on reset() and one rebuilding it,
// reads both through the same random skips and decodes, and expects the same
// rows.
template <typename T>
void expectRebindDecodesLikeRebuild(
    memory::MemoryPool& pool,
    std::mt19937& rng) {
  SCOPED_TRACE(toString(facebook::nimble::TypeTraits<T>::dataType));
  facebook::nimble::Buffer buffer{pool};
  const bool streamUsesVarintRowCount = folly::Random::oneIn(2, rng);
  std::vector<StreamPayload> payloads;
  const auto numPayloads = 2 + folly::Random::rand32(15, rng);
  for (uint32_t i = 0; i < numPayloads; ++i) {
    // Now and then a payload switches the row-count format.
    const bool useVarintRowCount = folly::Random::oneIn(8, rng)
        ? !streamUsesVarintRowCount
        : streamUsesVarintRowCount;
    const auto values = makeRandomStreamValues<T>(pool, rng, buffer);
    payloads.push_back(
        encodeRandomStreamPayload<T>(
            values,
            payloads.empty() ? std::nullopt
                             : std::optional<StreamPayload>{payloads.back()},
            useVarintRowCount,
            pool,
            rng,
            buffer));
  }

  std::vector<BufferPtr> reboundStringBuffers;
  std::vector<BufferPtr> rebuiltStringBuffers;
  BufferPtr reboundDecompressionBuffer;
  BufferPtr rebuiltDecompressionBuffer;
  const auto makeStream = [&](std::vector<BufferPtr>& stringBuffers,
                              BufferPtr& decompressionBuffer) {
    return serde::StreamData(
        payloads[0].data,
        ScalarKind::Undefined,
        stringBuffers,
        &pool,
        serde::StreamData::Options{
            .streamEncodingUsesVarintRowCount = payloads[0].useVarintRowCount,
            .decompressionBuffer = &decompressionBuffer});
  };
  auto rebound = makeStream(reboundStringBuffers, reboundDecompressionBuffer);
  auto rebuilt = makeStream(rebuiltStringBuffers, rebuiltDecompressionBuffer);
  for (size_t i = 0; i < payloads.size(); ++i) {
    SCOPED_TRACE(fmt::format("payload {} of {}", i, payloads.size()));
    if (i > 0) {
      rebound.reset(
          payloads[i].data,
          {.useVarintRowCount = payloads[i].useVarintRowCount},
          /*rebindEncoding=*/true);
      rebuilt.reset(
          payloads[i].data,
          {.useVarintRowCount = payloads[i].useVarintRowCount},
          /*rebindEncoding=*/false);
    }
    ASSERT_EQ(rebound.remainingRows(), rebuilt.remainingRows());
    while (rebuilt.remainingRows() > 0) {
      const auto runRows =
          1 + folly::Random::rand32(rebuilt.remainingRows(), rng);
      if (folly::Random::oneIn(3, rng)) {
        rebound.skip(runRows);
        rebuilt.skip(runRows);
      } else {
        expectSameStreamRows<T>(runRows, pool, rebound, rebuilt);
      }
    }
  }
}

} // namespace

// Draws one seed per process; repeat with --stress-runs.
TEST_F(StreamDataTest, resetRebindDecodesLikeRebuild) {
  const auto seed = folly::Random::rand32();
  LOG(INFO) << "resetRebindDecodesLikeRebuild seed: " << seed;
  SCOPED_TRACE(fmt::format("seed {}", seed));
  std::mt19937 rng(seed);
  expectRebindDecodesLikeRebuild<bool>(*pool_, rng);
  expectRebindDecodesLikeRebuild<int8_t>(*pool_, rng);
  expectRebindDecodesLikeRebuild<uint16_t>(*pool_, rng);
  expectRebindDecodesLikeRebuild<int32_t>(*pool_, rng);
  expectRebindDecodesLikeRebuild<uint32_t>(*pool_, rng);
  expectRebindDecodesLikeRebuild<int64_t>(*pool_, rng);
  expectRebindDecodesLikeRebuild<uint64_t>(*pool_, rng);
  expectRebindDecodesLikeRebuild<float>(*pool_, rng);
  expectRebindDecodesLikeRebuild<double>(*pool_, rng);
  expectRebindDecodesLikeRebuild<std::string_view>(*pool_, rng);
}

// ---------------------------------------------------------------------------
// StreamDataParser
// ---------------------------------------------------------------------------

namespace {

void writeTabletTrailer(
    const std::vector<uint32_t>& sizes,
    std::string& buffer) {
  std::vector<uint32_t> streamIds;
  std::vector<uint32_t> streamSizeIndices;
  std::vector<uint32_t> uniqueStreamSizes;
  for (size_t i = 0; i < sizes.size(); ++i) {
    const auto streamSize = sizes[i];
    if (streamSize == 0) {
      continue;
    }
    streamIds.emplace_back(static_cast<uint32_t>(i));
    streamSizeIndices.emplace_back(
        static_cast<uint32_t>(uniqueStreamSizes.size()));
    uniqueStreamSizes.emplace_back(streamSize);
  }
  serde::detail::writeTrailer(
      streamIds,
      streamSizeIndices,
      uniqueStreamSizes,
      EncodingType::Trivial,
      EncodingType::Trivial,
      EncodingType::Trivial,
      buffer);
}

} // namespace

class StreamDataParserHeaderTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
  }

  void SetUp() override {
    pool_ = memory::memoryManager()->addLeafPool("stream_data_parser_header");
  }

  static std::string buildSerializedBuffer(
      SerializationVersion version,
      uint32_t rowCount,
      std::string_view stream) {
    std::string buffer;
    writeSerializationHeader(buffer, version, rowCount);
    buffer.append(stream);
    serde::detail::writeTrailer(
        std::vector<uint32_t>{static_cast<uint32_t>(stream.size())},
        EncodingType::Trivial,
        EncodingType::Trivial,
        buffer);
    return buffer;
  }

  static std::string buildTabletBuffer(uint32_t rowCount) {
    auto header = createTabletChunkHeader(
        {.rowCount = rowCount,
         .requiredBarrier = false,
         .rowRange = RowRange{/*start=*/0, rowCount}});
    std::string buffer{
        reinterpret_cast<const char*>(header.data()), header.length()};
    writeTabletTrailer(/*sizes=*/{}, buffer);
    return buffer;
  }

  std::shared_ptr<memory::MemoryPool> pool_;
};

TEST_F(StreamDataParserHeaderTest, readsStreamRowCountEncodingByVersion) {
  struct TestCase {
    SerializationVersion version;
    bool streamEncodingUsesVarintRowCount;
    std::string buffer;
  };

  constexpr uint32_t kRowCount{7};
  const TestCase testCases[]{
      {
          .version = SerializationVersion::kSerialization,
          .streamEncodingUsesVarintRowCount = true,
          .buffer = buildSerializedBuffer(
              SerializationVersion::kSerialization, kRowCount, "stream-data"),
      },
      {
          .version = SerializationVersion::kProjection,
          .streamEncodingUsesVarintRowCount = true,
          .buffer = buildSerializedBuffer(
              SerializationVersion::kProjection, kRowCount, "stream-data"),
      },
      {
          .version = SerializationVersion::kTablet,
          .streamEncodingUsesVarintRowCount = false,
          .buffer = buildTabletBuffer(kRowCount),
      },
      {
          .version = SerializationVersion::kBlob,
          .streamEncodingUsesVarintRowCount = true,
          .buffer = buildSerializedBuffer(
              SerializationVersion::kBlob, kRowCount, "stream-data"),
      },
  };

  for (const auto& testCase : testCases) {
    SCOPED_TRACE(toString(testCase.version));
    DeserializerOptions options{};
    StreamDataParser parser{pool_.get()};

    EXPECT_EQ(parser.initialize(testCase.buffer), kRowCount);
    EXPECT_EQ(parser.version(), testCase.version);
    EXPECT_EQ(
        parser.streamEncodingUsesVarintRowCount(),
        testCase.streamEncodingUsesVarintRowCount);
  }
}

class StreamDataParserBlobTest : public StreamDataParserHeaderTest {
 protected:
  // Returns a kBlob buffer with one stream. The body holds the
  // stream and the trailer. The payload is the u32 body size, then the body
  // as an Lz4 block.
  static std::string buildLz4Buffer(
      uint32_t rowCount,
      std::string_view stream) {
    const auto uncompressed =
        buildSerializedBuffer(SerializationVersion::kBlob, rowCount, stream);
    const auto headerSize =
        estimateSerializationHeaderSize(SerializationVersion::kBlob, rowCount);
    const std::string_view body{
        uncompressed.data() + headerSize, uncompressed.size() - headerSize};

    // The blob compression byte ends the header.
    std::string buffer{uncompressed.data(), headerSize};
    buffer.back() = static_cast<char>(CompressionType::Lz4);
    std::string payload(
        sizeof(uint32_t) + LZ4_compressBound(static_cast<int>(body.size())),
        '\0');
    char* pos = payload.data();
    encoding::writeUint32(static_cast<uint32_t>(body.size()), pos);
    const auto blockSize = LZ4_compress_default(
        body.data(),
        pos,
        static_cast<int>(body.size()),
        static_cast<int>(payload.size() - sizeof(uint32_t)));
    payload.resize(sizeof(uint32_t) + blockSize);
    return buffer + payload;
  }
};

TEST_F(StreamDataParserBlobTest, keepsDecompressedBodyUntilReset) {
  constexpr uint32_t kRowCount{7};
  const std::string stream(4'096, 'a');
  const auto buffer = buildLz4Buffer(kRowCount, stream);

  // The fixture's pool hangs off the memory manager's default root, which does
  // not track usage.
  const auto rootPool = memory::memoryManager()->addRootPool("blob_parser");
  const auto parserPool = rootPool->addLeafChild("parser");
  StreamDataParser parser{parserPool.get()};
  const auto initialUsedBytes = parserPool->usedBytes();

  // initialize() does not decompress yet: a caller may still call reset() for
  // an earlier decode run before iterateStreams() reads this batch.
  EXPECT_EQ(parser.initialize(buffer), kRowCount);
  EXPECT_EQ(parserPool->usedBytes(), initialUsedBytes);
  parser.reset();

  std::vector<std::pair<uint32_t, std::string>> streams;
  parser.iterateStreams([&](uint32_t offset, std::string_view data) {
    streams.emplace_back(offset, std::string{data});
  });
  const std::vector<std::pair<uint32_t, std::string>> expectedStreams{
      {0, stream}};
  EXPECT_EQ(streams, expectedStreams);
  EXPECT_GT(parserPool->usedBytes(), initialUsedBytes);

  parser.reset();
  EXPECT_EQ(parserPool->usedBytes(), initialUsedBytes);
}

class TabletChunkStripTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
  }

  void SetUp() override {
    pool_ = memory::memoryManager()->addLeafPool("tablet_chunk_test");
  }

  // Builds a single uncompressed chunk: [length:u32][Uncompressed:1B][data].
  static std::string buildUncompressedChunk(std::string_view data) {
    std::string chunk(kChunkHeaderSize + data.size(), '\0');
    auto* pos = chunk.data();
    writeChunkHeader(
        static_cast<uint32_t>(data.size()), CompressionType::Uncompressed, pos);
    std::memcpy(pos, data.data(), data.size());
    return chunk;
  }

  // Builds a single zstd-compressed chunk.
  static std::string buildCompressedChunk(std::string_view data) {
    const auto maxCompressedSize = ZSTD_compressBound(data.size());
    std::string compressed(sizeof(uint32_t) + maxCompressedSize, '\0');
    auto* compressedData = compressed.data();
    encoding::writeUint32(data.size(), compressedData);
    const auto compressedSize = ZSTD_compress(
        compressedData, maxCompressedSize, data.data(), data.size(), 1);
    NIMBLE_CHECK(!ZSTD_isError(compressedSize));
    compressed.resize(sizeof(uint32_t) + compressedSize);

    std::string chunk(kChunkHeaderSize + compressed.size(), '\0');
    auto* pos = chunk.data();
    writeChunkHeader(
        static_cast<uint32_t>(compressed.size()), CompressionType::Zstd, pos);
    std::memcpy(pos, compressed.data(), compressed.size());
    return chunk;
  }

  // Concatenates multiple chunks into a single stream.
  static std::string concatChunks(const std::vector<std::string>& chunks) {
    std::string result;
    for (const auto& chunk : chunks) {
      result.append(chunk);
    }
    return result;
  }

  // Assembles a kTablet buffer from streams and returns the data collected
  // by iterateStreams.
  // Each entry in 'streams' is the stored stream bytes in the format selected
  // by streamHasChunkHeader.
  std::string buildTabletBuffer(
      uint32_t rowCount,
      const std::vector<std::pair<uint32_t, std::string>>& streams,
      bool streamHasChunkHeader) {
    // Build dense sizes array.
    uint32_t maxOffset = 0;
    for (const auto& [offset, _] : streams) {
      maxOffset = std::max(maxOffset, offset);
    }
    std::vector<uint32_t> sizes(streams.empty() ? 0 : maxOffset + 1, 0);
    std::string streamData;
    for (const auto& [offset, data] : streams) {
      sizes[offset] = static_cast<uint32_t>(data.size());
      streamData.append(data);
    }

    // Assemble: [header][stream data][trailer].
    auto headerIOBuf = serde::createTabletChunkHeader(
        {.rowCount = rowCount,
         .requiredBarrier = false,
         .streamHasChunkHeader = streamHasChunkHeader,
         .rowRange = RowRange{0, rowCount}});
    std::string buffer(
        reinterpret_cast<const char*>(headerIOBuf.data()),
        headerIOBuf.length());
    buffer.append(streamData);
    writeTabletTrailer(sizes, buffer);
    return buffer;
  }

  std::vector<std::pair<uint32_t, std::string>> parseTablet(
      uint32_t rowCount,
      const std::vector<std::pair<uint32_t, std::string>>& streams,
      bool streamHasChunkHeader) {
    const auto buffer =
        buildTabletBuffer(rowCount, streams, streamHasChunkHeader);

    // Parse via StreamDataParser.
    DeserializerOptions options{};
    StreamDataParser reader(pool_.get());
    auto actualRows = reader.initialize(std::string_view(buffer));
    EXPECT_EQ(actualRows, rowCount);

    std::vector<std::pair<uint32_t, std::string>> result;
    reader.iterateStreams([&](uint32_t offset, std::string_view data) {
      result.emplace_back(offset, std::string(data));
    });
    return result;
  }

  std::vector<std::pair<uint32_t, std::string>> deserializeTablet(
      uint32_t rowCount,
      const std::vector<std::pair<uint32_t, std::string>>& chunkedStreams) {
    const auto result =
        parseTablet(rowCount, chunkedStreams, /*streamHasChunkHeader=*/true);
    EXPECT_EQ(
        parseTablet(rowCount, result, /*streamHasChunkHeader=*/false), result);
    return result;
  }

  std::shared_ptr<memory::MemoryPool> pool_;
};

TEST_F(TabletChunkStripTest, singleChunkUncompressed) {
  std::string payload = "hello world test data";
  auto stream = buildUncompressedChunk(payload);
  auto result = deserializeTablet(10, {{0, stream}});

  ASSERT_EQ(result.size(), 1);
  EXPECT_EQ(result[0].first, 0);
  EXPECT_EQ(result[0].second, payload);
}

TEST_F(TabletChunkStripTest, singleChunkCompressed) {
  std::string payload = "compressed data that should be zstd encoded";
  auto stream = buildCompressedChunk(payload);
  auto result = deserializeTablet(10, {{0, stream}});

  ASSERT_EQ(result.size(), 1);
  EXPECT_EQ(result[0].first, 0);
  EXPECT_EQ(result[0].second, payload);
}

TEST_F(TabletChunkStripTest, multipleChunksAllUncompressed) {
  std::string part1 = "first chunk data";
  std::string part2 = "second chunk data";
  std::string part3 = "third chunk data";
  auto stream = concatChunks(
      {buildUncompressedChunk(part1),
       buildUncompressedChunk(part2),
       buildUncompressedChunk(part3)});
  auto result = deserializeTablet(10, {{0, stream}});

  ASSERT_EQ(result.size(), 1);
  EXPECT_EQ(result[0].first, 0);
  EXPECT_EQ(result[0].second, part1 + part2 + part3);
}

TEST_F(TabletChunkStripTest, multipleChunksAllCompressed) {
  std::string part1 = "first chunk of compressed data here";
  std::string part2 = "second chunk of compressed data here";
  auto stream =
      concatChunks({buildCompressedChunk(part1), buildCompressedChunk(part2)});
  auto result = deserializeTablet(10, {{0, stream}});

  ASSERT_EQ(result.size(), 1);
  EXPECT_EQ(result[0].first, 0);
  EXPECT_EQ(result[0].second, part1 + part2);
}

TEST_F(TabletChunkStripTest, multipleChunksMixed) {
  std::string part1 = "uncompressed chunk one";
  std::string part2 = "compressed chunk two with some data";
  std::string part3 = "another uncompressed chunk three";
  auto stream = concatChunks(
      {buildUncompressedChunk(part1),
       buildCompressedChunk(part2),
       buildUncompressedChunk(part3)});
  auto result = deserializeTablet(10, {{0, stream}});

  ASSERT_EQ(result.size(), 1);
  EXPECT_EQ(result[0].first, 0);
  EXPECT_EQ(result[0].second, part1 + part2 + part3);
}

TEST_F(TabletChunkStripTest, multipleStreams) {
  std::string payload1 = "stream zero payload";
  std::string payload2 = "stream two payload data";
  auto stream0 = buildUncompressedChunk(payload1);
  auto stream2 = buildCompressedChunk(payload2);
  // Stream offsets 0 and 2 (gap at 1).
  auto result = deserializeTablet(10, {{0, stream0}, {2, stream2}});

  ASSERT_EQ(result.size(), 2);
  EXPECT_EQ(result[0].first, 0);
  EXPECT_EQ(result[0].second, payload1);
  EXPECT_EQ(result[1].first, 2);
  EXPECT_EQ(result[1].second, payload2);
}

TEST_F(TabletChunkStripTest, streamViewsRemainStable) {
  struct StreamViewCase {
    std::string name;
    std::vector<std::pair<uint32_t, std::string>> firstStreams;
    std::vector<std::pair<uint32_t, std::string>> secondStreams;
    std::vector<std::pair<uint32_t, std::string>> expectedAfterFirstBatch;
    std::vector<std::pair<uint32_t, std::string>> expectedAfterSecondBatch;
  };

  const auto payload = [](char value) { return std::string(4096, value); };
  const auto materialize =
      [](const std::vector<std::pair<uint32_t, std::string_view>>& views) {
        std::vector<std::pair<uint32_t, std::string>> result;
        result.reserve(views.size());
        for (const auto& [offset, data] : views) {
          result.emplace_back(offset, std::string{data});
        }
        return result;
      };

  const auto uncompressed0 = payload('a');
  const auto uncompressed1 = payload('b');
  const auto uncompressed2 = payload('c');
  const auto compressed0 = payload('d');
  const auto compressed1 = payload('e');
  const auto compressed2 = payload('f');
  const auto mixed0 = payload('g');
  const auto mixed1 = payload('h');
  const auto mixed2 = payload('i');
  const auto mixed3 = payload('j');
  const auto mixed4 = payload('k');
  const auto mixed5 = payload('l');

  const std::vector<StreamViewCase> testCases{
      {
          .name = "uncompressed",
          .firstStreams =
              {{0, buildUncompressedChunk(uncompressed0)},
               {1, buildUncompressedChunk(uncompressed1)}},
          .secondStreams = {{0, buildUncompressedChunk(uncompressed2)}},
          .expectedAfterFirstBatch = {{0, uncompressed0}, {1, uncompressed1}},
          .expectedAfterSecondBatch =
              {{0, uncompressed0}, {1, uncompressed1}, {0, uncompressed2}},
      },
      {
          .name = "compressed",
          .firstStreams =
              {{0, buildCompressedChunk(compressed0)},
               {1, buildCompressedChunk(compressed1)}},
          .secondStreams = {{0, buildCompressedChunk(compressed2)}},
          .expectedAfterFirstBatch = {{0, compressed0}, {1, compressed1}},
          .expectedAfterSecondBatch =
              {{0, compressed0}, {1, compressed1}, {0, compressed2}},
      },
      {
          .name = "mixed",
          .firstStreams =
              {{0,
                concatChunks(
                    {buildUncompressedChunk(mixed0),
                     buildCompressedChunk(mixed1)})},
               {1,
                concatChunks(
                    {buildCompressedChunk(mixed2),
                     buildUncompressedChunk(mixed3)})}},
          .secondStreams =
              {{0,
                concatChunks(
                    {buildUncompressedChunk(mixed4),
                     buildCompressedChunk(mixed5)})}},
          .expectedAfterFirstBatch =
              {{0, mixed0 + mixed1}, {1, mixed2 + mixed3}},
          .expectedAfterSecondBatch =
              {{0, mixed0 + mixed1},
               {1, mixed2 + mixed3},
               {0, mixed4 + mixed5}},
      },
  };

  for (const auto& testCase : testCases) {
    SCOPED_TRACE(testCase.name);

    const auto firstBatch = buildTabletBuffer(
        10, testCase.firstStreams, /*streamHasChunkHeader=*/true);
    const auto secondBatch = buildTabletBuffer(
        20, testCase.secondStreams, /*streamHasChunkHeader=*/true);

    DeserializerOptions options{};
    StreamDataParser reader(pool_.get());

    std::vector<std::pair<uint32_t, std::string_view>> views;
    EXPECT_EQ(reader.initialize(firstBatch), 10);
    reader.iterateStreams([&](uint32_t offset, std::string_view data) {
      views.emplace_back(offset, data);
    });
    EXPECT_EQ(materialize(views), testCase.expectedAfterFirstBatch);

    EXPECT_EQ(reader.initialize(secondBatch), 20);
    reader.iterateStreams([&](uint32_t offset, std::string_view data) {
      views.emplace_back(offset, data);
    });
    EXPECT_EQ(materialize(views), testCase.expectedAfterSecondBatch);

    reader.reset();
  }
}

TEST_F(TabletChunkStripTest, multipleStreamsMultipleChunks) {
  // Stream 0: two uncompressed chunks.
  std::string s0p1 = "stream0 part1";
  std::string s0p2 = "stream0 part2";
  auto stream0 = concatChunks(
      {buildUncompressedChunk(s0p1), buildUncompressedChunk(s0p2)});

  // Stream 1: one compressed chunk.
  std::string s1p1 = "stream1 compressed single chunk";
  auto stream1 = buildCompressedChunk(s1p1);

  // Stream 2: mixed chunks.
  std::string s2p1 = "stream2 uncompressed";
  std::string s2p2 = "stream2 compressed part";
  auto stream2 =
      concatChunks({buildUncompressedChunk(s2p1), buildCompressedChunk(s2p2)});

  auto result =
      deserializeTablet(10, {{0, stream0}, {1, stream1}, {2, stream2}});

  ASSERT_EQ(result.size(), 3);
  EXPECT_EQ(result[0].first, 0);
  EXPECT_EQ(result[0].second, s0p1 + s0p2);
  EXPECT_EQ(result[1].first, 1);
  EXPECT_EQ(result[1].second, s1p1);
  EXPECT_EQ(result[2].first, 2);
  EXPECT_EQ(result[2].second, s2p1 + s2p2);
}

TEST_F(TabletChunkStripTest, emptyPayloadChunk) {
  for (const auto& [name, stream] : {
           std::pair{"uncompressed", buildUncompressedChunk("")},
           std::pair{"compressed", buildCompressedChunk("")},
       }) {
    SCOPED_TRACE(name);
    NIMBLE_ASSERT_THROW(
        deserializeTablet(10, {{0, stream}}),
        "Chunked stream must have a non-empty payload");
  }
}

TEST_F(TabletChunkStripTest, largePayload) {
  // Large payload to exercise buffer growth.
  std::string payload(100'000, 'x');
  for (size_t i = 0; i < payload.size(); ++i) {
    payload[i] = static_cast<char>('a' + (i % 26));
  }

  // Test single compressed chunk with large data.
  auto stream = buildCompressedChunk(payload);
  auto result = deserializeTablet(10, {{0, stream}});
  ASSERT_EQ(result.size(), 1);
  EXPECT_EQ(result[0].second, payload);
}

TEST_F(TabletChunkStripTest, largePayloadMultipleChunks) {
  // Split large payload across multiple chunks of different types.
  std::string payload(50'000, '\0');
  for (size_t i = 0; i < payload.size(); ++i) {
    payload[i] = static_cast<char>(i % 256);
  }

  std::string part1 = payload.substr(0, 20'000);
  std::string part2 = payload.substr(20'000, 15'000);
  std::string part3 = payload.substr(35'000);

  auto stream = concatChunks(
      {buildUncompressedChunk(part1),
       buildCompressedChunk(part2),
       buildCompressedChunk(part3)});
  auto result = deserializeTablet(10, {{0, stream}});

  ASSERT_EQ(result.size(), 1);
  EXPECT_EQ(result[0].second, payload);
}

class ZstdDCtxReuseTest : public TabletChunkStripTest {
 protected:
  // Like TabletChunkStripTest::deserializeTablet, but passes
  // the fixture's shared dctx to StreamDataParser.
  std::vector<std::pair<uint32_t, std::string>> deserializeTabletWithDCtx(
      uint32_t rowCount,
      const std::vector<std::pair<uint32_t, std::string>>& streams) {
    const auto result =
        parseTablet(rowCount, streams, /*streamHasChunkHeader=*/true);
    EXPECT_EQ(
        parseTablet(rowCount, result, /*streamHasChunkHeader=*/false), result);
    return result;
  }
};

TEST_F(ZstdDCtxReuseTest, streamDataParserCompressedChunkWithDCtx) {
  std::string payload = "compressed data that should be zstd encoded for test";
  auto chunk = buildCompressedChunk(payload);
  auto result = deserializeTabletWithDCtx(10, {{0, chunk}});

  ASSERT_EQ(result.size(), 1);
  EXPECT_EQ(result[0].first, 0);
  EXPECT_EQ(result[0].second, payload);
}

TEST_F(ZstdDCtxReuseTest, streamDataParserDCtxReusedAcrossStreams) {
  std::string payload1 = "first compressed stream payload data";
  std::string payload2 = "second compressed stream payload data";
  auto chunk1 = buildCompressedChunk(payload1);
  auto chunk2 = buildCompressedChunk(payload2);

  auto result = deserializeTabletWithDCtx(10, {{0, chunk1}, {1, chunk2}});

  ASSERT_EQ(result.size(), 2);
  EXPECT_EQ(result[0].second, payload1);
  EXPECT_EQ(result[1].second, payload2);
}

class StreamDataParserLz4Test : public TabletChunkStripTest {
 protected:
  static std::string buildLZ4CompressedChunk(std::string_view data) {
    const auto maxCompressedSize =
        LZ4_compressBound(static_cast<int>(data.size()));
    std::string compressed(maxCompressedSize, '\0');
    const auto compressedSize = LZ4_compress_default(
        data.data(),
        compressed.data(),
        static_cast<int>(data.size()),
        maxCompressedSize);
    NIMBLE_CHECK_GT(compressedSize, 0, "LZ4 compression failed");
    compressed.resize(compressedSize);

    // Chunk payload: [origSize:u32][lz4_data...]
    const auto chunkPayloadSize = sizeof(uint32_t) + compressedSize;
    std::string chunk(kChunkHeaderSize + chunkPayloadSize, '\0');
    auto* pos = chunk.data();
    writeChunkHeader(
        static_cast<uint32_t>(chunkPayloadSize), CompressionType::Lz4, pos);
    encoding::writeUint32(static_cast<uint32_t>(data.size()), pos);
    std::memcpy(pos, compressed.data(), compressedSize);
    return chunk;
  }
};

TEST_F(StreamDataParserLz4Test, streamDataParserLZ4CompressedChunk) {
  std::string payload = "compressed data that should be lz4 encoded for test";
  auto chunk = buildLZ4CompressedChunk(payload);
  auto result = deserializeTablet(10, {{0, chunk}});

  ASSERT_EQ(result.size(), 1);
  EXPECT_EQ(result[0].first, 0);
  EXPECT_EQ(result[0].second, payload);
}

TEST_F(StreamDataParserLz4Test, streamDataParserLZ4ReusedAcrossStreams) {
  std::string payload1 = "first compressed stream payload data";
  std::string payload2 = "second compressed stream payload data";
  auto chunk1 = buildLZ4CompressedChunk(payload1);
  auto chunk2 = buildLZ4CompressedChunk(payload2);

  auto result = deserializeTablet(10, {{0, chunk1}, {1, chunk2}});

  ASSERT_EQ(result.size(), 2);
  EXPECT_EQ(result[0].second, payload1);
  EXPECT_EQ(result[1].second, payload2);
}

TEST_F(StreamDataParserLz4Test, streamDataParserLZ4MultipleChunks) {
  std::string part1 = "first chunk of lz4 compressed data here";
  std::string part2 = "second chunk of lz4 compressed data here";
  auto stream = concatChunks(
      {buildLZ4CompressedChunk(part1), buildLZ4CompressedChunk(part2)});
  auto result = deserializeTablet(10, {{0, stream}});

  ASSERT_EQ(result.size(), 1);
  EXPECT_EQ(result[0].first, 0);
  EXPECT_EQ(result[0].second, part1 + part2);
}

TEST_F(StreamDataParserLz4Test, streamDataParserLZ4MixedWithUncompressed) {
  std::string part1 = "uncompressed chunk one";
  std::string part2 = "lz4 compressed chunk two with some data";
  std::string part3 = "another uncompressed chunk three";
  auto stream = concatChunks(
      {buildUncompressedChunk(part1),
       buildLZ4CompressedChunk(part2),
       buildUncompressedChunk(part3)});
  auto result = deserializeTablet(10, {{0, stream}});

  ASSERT_EQ(result.size(), 1);
  EXPECT_EQ(result[0].first, 0);
  EXPECT_EQ(result[0].second, part1 + part2 + part3);
}

class StreamDataParserTabletTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
  }

  void SetUp() override {
    pool_ = memory::memoryManager()->addLeafPool("stream_data_parser_tablet");
  }
  void expectInitializeThrows(const std::string& buf) {
    DeserializerOptions options;
    StreamDataParser reader{pool_.get()};
    EXPECT_THROW(
        reader.initialize(std::string_view(buf.data(), buf.size())),
        NimbleInternalError);
  }
  std::shared_ptr<memory::MemoryPool> pool_;
};

TEST_F(StreamDataParserTabletTest, rejectsRowRangeExceedingRowCount) {
  std::string buf;
  buf.push_back(static_cast<char>(SerializationVersion::kTablet));
  buf.push_back(0x05); // rowCount = 5
  buf.push_back(0x00); // startRow = 0
  buf.push_back(0x64); // endRow = 100 (> rowCount)
  buf.push_back(0x00); // resumeKeyLength = 0
  expectInitializeThrows(buf);
}

TEST_F(StreamDataParserTabletTest, rejectsInvertedRowRange) {
  std::string buf;
  buf.push_back(static_cast<char>(SerializationVersion::kTablet));
  buf.push_back(0x0a); // rowCount = 10
  buf.push_back(0x05); // startRow = 5
  buf.push_back(0x03); // endRow = 3
  buf.push_back(0x00); // resumeKeyLength = 0
  expectInitializeThrows(buf);
}

TEST_F(StreamDataParserTabletTest, rejectsTruncatedResumeKey) {
  // Valid version + rowCount + row range + resumeKeyLength=4 (declares a
  // 3-byte key), but only 1 byte of resume key follows.
  std::string buf;
  buf.push_back(static_cast<char>(SerializationVersion::kTablet));
  buf.push_back(0x0a); // rowCount = 10
  buf.push_back(0x00); // startRow = 0
  buf.push_back(0x05); // endRow = 5
  buf.push_back(0x04); // resumeKeyLength = 4 → declares 3 key bytes
  buf.push_back('a'); // only 1 key byte present
  expectInitializeThrows(buf);
}

// ---------------------------------------------------------------------------
// StreamDataWriter
// ---------------------------------------------------------------------------

namespace {

// Test-only helper: scatter the sparse (stream ids, sizes) trailer into a dense
// vector sized to max(stream ids) + 1, matching the legacy dense round-trip
// view the tests below were written against.
std::vector<uint32_t> readTrailerStreamMetadataDenseForTest(const char* end) {
  auto [streamIds, sizes] = serde::detail::readTrailerStreamMetadata(end);
  if (streamIds.empty()) {
    return {};
  }
  std::vector<uint32_t> dense(streamIds.back() + 1, 0);
  for (size_t i = 0; i < streamIds.size(); ++i) {
    dense[streamIds[i]] = sizes[i];
  }
  return dense;
}

void skipTrailerSectionPayloadForTest(
    EncodingType encodingType,
    const char*& payload) {
  switch (encodingType) {
    case EncodingType::Trivial: {
      const auto count = varint::readVarint32(&payload);
      payload += count * sizeof(uint32_t);
      return;
    }
    case EncodingType::Varint: {
      const auto count = varint::readVarint32(&payload);
      for (uint32_t i = 0; i < count; ++i) {
        varint::readVarint32(&payload);
      }
      return;
    }
    case EncodingType::Delta: {
      const auto count = varint::readVarint32(&payload);
      for (uint32_t i = 0; i < count; ++i) {
        varint::readVarint32(&payload);
      }
      return;
    }
    case EncodingType::FixedBitWidth: {
      const auto bitWidth = static_cast<uint8_t>(*payload++);
      const auto count = varint::readVarint32(&payload);
      if (bitWidth > 0 && count > 0) {
        payload += FixedBitArray::bufferSize(count, bitWidth);
      }
      return;
    }
    default:
      FAIL() << "Unsupported trailer encoding type: " << encodingType;
  }
}

void expectTabletTrailerEncodingTypes(
    const std::string& buffer,
    EncodingType streamIdsEncodingType,
    EncodingType sizeIndicesEncodingType,
    EncodingType uniqueSizesEncodingType) {
  const char* const end = buffer.data() + buffer.size();
  const auto trailerSize = serde::detail::readTrailerSize(end);
  const char* payload = end - sizeof(uint32_t) - trailerSize;
  const char* const trailerEnd = end - sizeof(uint32_t);

  const auto verifySection = [&](EncodingType expectedEncodingType) {
    ASSERT_LT(payload, trailerEnd);
    const auto actualEncodingType =
        static_cast<EncodingType>(static_cast<uint8_t>(*payload++));
    EXPECT_EQ(actualEncodingType, expectedEncodingType);
    skipTrailerSectionPayloadForTest(actualEncodingType, payload);
  };

  verifySection(streamIdsEncodingType);
  verifySection(sizeIndicesEncodingType);
  verifySection(uniqueSizesEncodingType);
  EXPECT_EQ(payload, trailerEnd);
}

} // namespace

namespace {

// Expands a serialized body into per-offset stream views using the production
// sparse trailer reader. Gaps stay empty. Test-only: production readers walk
// streams through StreamDataParser::iterateStreams instead.
std::vector<std::string_view> parseStreams(
    const char* pos,
    const char* end,
    SerializationVersion version,
    memory::MemoryPool* pool) {
  NIMBLE_CHECK_NOT_NULL(pool, "Memory pool cannot be null");
  NIMBLE_CHECK(!isTabletVersion(version), "Unexpected serialization version");

  auto [streamIds, streamSizes] = usesLegacyTrailer(version)
      ? legacy::readLegacyTrailerStreamMetadata(end)
      : serde::detail::readTrailerStreamMetadata(end);
  std::vector<std::string_view> streams;
  if (!streamIds.empty()) {
    streams.resize(streamIds.back() + 1);
    for (size_t i = 0; i < streamIds.size(); ++i) {
      // NOLINTNEXTLINE(facebook-hte-LocalUncheckedArrayBounds)
      streams[streamIds[i]] = std::string_view(pos, streamSizes[i]);
      pos += streamSizes[i];
    }
  }
  return streams;
}

} // namespace

class StreamDataWriterSharedDictionaryTest : public ::testing::Test {
 protected:
  using IndicesMap =
      std::unordered_map<uint32_t, SharedDictionaryEncodingInput>;

  static void SetUpTestSuite() {
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
  }

  void SetUp() override {
    pool_ = memory::memoryManager()->addLeafPool(
        "stream_data_writer_shared_dictionary_test");
  }

  // A content stream of `kind` at stream offset `offset` holding `values`.
  template <typename T>
  std::unique_ptr<ContentStreamData<T>> contentStream(
      uint32_t offset,
      ScalarKind kind,
      const std::vector<T>& values) {
    const auto& descriptor = *descriptors_.emplace_back(
        std::make_unique<StreamDescriptorBuilder>(offset, kind));
    auto stream = std::make_unique<ContentStreamData<T>>(
        *pool_, descriptor, *growthPolicy_);
    for (const auto& value : values) {
      stream->mutableData().push_back(value);
    }
    return stream;
  }

  // A payload of `rowCount` rows holding `streams`, each stream that
  // `sharedDictionaryIndicesMap` names written as SharedDictionary indices.
  std::string write(
      const std::vector<const facebook::nimble::StreamData*>& streams,
      const IndicesMap& sharedDictionaryIndicesMap,
      uint32_t rowCount = 1) {
    std::string payload;
    serde::StreamDataWriter<std::string> writer{
        options_,
        payload,
        rowCount,
        pool_.get(),
        /*streamEncodingLayouts=*/nullptr,
        &sharedDictionaryIndicesMap};
    for (const auto* stream : streams) {
      writer.writeData(*stream);
    }
    writer.close();
    return payload;
  }

  // The bytes of stream `offset` of `payload`.
  std::string_view streamBytes(std::string_view payload, uint32_t offset) {
    serde::StreamDataParser parser{pool_.get()};
    parser.initialize(payload);
    std::string_view bytes;
    parser.iterateStreams([&](uint32_t streamOffset, std::string_view data) {
      if (streamOffset == offset) {
        bytes = data;
      }
    });
    NIMBLE_CHECK(!bytes.empty(), "No stream {} in the payload", offset);
    return bytes;
  }

  // The encoding of stream `offset` of `payload`.
  EncodingType streamEncoding(std::string_view payload, uint32_t offset) {
    return EncodingPrefix::encodingType(streamBytes(payload, offset));
  }

  // The `count` values of stream `offset` of `payload`, decoded against
  // `alphabet`.
  template <typename T>
  std::vector<T> decodeStream(
      std::string_view payload,
      uint32_t offset,
      uint32_t count,
      std::shared_ptr<const SharedDictionaryAlphabet> alphabet) {
    serde::StreamData stream{stringBuffers_, pool_.get()};
    stream.reset(
        streamBytes(payload, offset),
        {.useVarintRowCount = true,
         .sharedDictionaryAlphabet = std::move(alphabet)});
    std::vector<T> values(count);
    if constexpr (std::is_same_v<T, std::string_view>) {
      stream.decodeStrings(count, values.data());
    } else {
      stream.decode(values.data(), count);
    }
    return values;
  }

  // Writes `values` of `kind` against the dictionary `entries` with
  // `indices`, and reads them back with the dictionary's alphabet.
  template <typename T>
  void expectRoundTrip(
      ScalarKind kind,
      const std::vector<T>& entries,
      const std::vector<uint32_t>& indices) {
    SCOPED_TRACE(fmt::format("{}", kind));
    std::vector<T> values;
    for (const auto index : indices) {
      values.push_back(entries[index]);
    }
    const auto stream = contentStream<T>(/*offset=*/0, kind, values);
    const auto payload = write({stream.get()}, {{0, {.indices = indices}}});

    EXPECT_EQ(streamEncoding(payload, 0), EncodingType::SharedDictionary);
    const auto alphabet = test::createSharedDictionaryAlphabet<T>(
        entries, /*candidateEncodings=*/{}, pool_.get());
    EXPECT_EQ(decodeStream<T>(payload, 0, values.size(), alphabet), values);
  }

  // Writes `values` of `kind` against the dictionary `entries`, which may
  // lack some of them, and reads them back with the dictionary's alphabet.
  template <typename T>
  void expectExceptionsRoundTrip(
      ScalarKind kind,
      const std::vector<T>& entries,
      const std::vector<T>& values,
      uint32_t rowCount = 1) {
    SCOPED_TRACE(fmt::format("{}", kind));
    Vector<bool> inDictionary{pool_.get()};
    std::vector<uint32_t> indices;
    for (const auto& value : values) {
      const auto it = std::find(entries.begin(), entries.end(), value);
      inDictionary.push_back(it != entries.end());
      if (it != entries.end()) {
        indices.push_back(static_cast<uint32_t>(it - entries.begin()));
      }
    }
    const auto stream = contentStream<T>(/*offset=*/0, kind, values);
    const auto payload = write(
        {stream.get()},
        {{0,
          {.indices = indices,
           .inDictionary = {inDictionary.data(), inDictionary.size()}}}},
        rowCount);

    const auto bytes = streamBytes(payload, 0);
    EXPECT_EQ(
        EncodingPrefix::encodingType(bytes), EncodingType::SharedDictionary);
    // The in-dictionary flags follow the indices.
    auto children =
        bytes.substr(EncodingPrefix::prefixSize(bytes, /*useVarint=*/true));
    encoding::readLengthPrefixedBytes(children);
    EXPECT_FALSE(encoding::readLengthPrefixedBytes(children).empty());
    const auto alphabet = test::createSharedDictionaryAlphabet<T>(
        entries, /*candidateEncodings=*/{}, pool_.get());
    EXPECT_EQ(decodeStream<T>(payload, 0, values.size(), alphabet), values);
  }

  std::shared_ptr<memory::MemoryPool> pool_;
  // The writer keeps a reference to its options.
  const SerializerOptions options_;
  const std::unique_ptr<InputBufferGrowthPolicy> growthPolicy_{
      DefaultInputBufferGrowthPolicy::withDefaultRanges()};
  // The streams' descriptors, which the streams reference.
  std::vector<std::unique_ptr<StreamDescriptorBuilder>> descriptors_;
  std::vector<BufferPtr> stringBuffers_;
};

TEST_F(StreamDataWriterSharedDictionaryTest, indicesStreamsOnly) {
  // Stream 0 is written as indices into the dictionary [7, 40]; stream 1,
  // which the map does not name, is encoded as usual.
  const auto shared =
      contentStream<int32_t>(/*offset=*/0, ScalarKind::Int32, {40, 7, 40});
  const auto plain =
      contentStream<int32_t>(/*offset=*/1, ScalarKind::Int32, {1, 2});
  const std::vector<uint32_t> indices{1, 0, 1};
  const auto payload =
      write({shared.get(), plain.get()}, {{0, {.indices = indices}}});

  EXPECT_EQ(streamEncoding(payload, 0), EncodingType::SharedDictionary);
  EXPECT_NE(streamEncoding(payload, 1), EncodingType::SharedDictionary);
  const auto alphabet = test::createSharedDictionaryAlphabet<int32_t>(
      std::vector<int32_t>{7, 40}, /*candidateEncodings=*/{}, pool_.get());
  EXPECT_EQ(
      decodeStream<int32_t>(payload, 0, 3, alphabet),
      (std::vector<int32_t>{40, 7, 40}));
  EXPECT_EQ(
      decodeStream<int32_t>(payload, 1, 2, nullptr),
      (std::vector<int32_t>{1, 2}));
}

TEST_F(StreamDataWriterSharedDictionaryTest, multipleRows) {
  // A payload of 3 rows: the stream holds every row's values, 2 + 1 + 2, as
  // one run of indices.
  const std::vector<std::string_view> values{"ca", "us", "ca", "mx", "us"};
  const auto stream =
      contentStream<std::string_view>(/*offset=*/0, ScalarKind::String, values);
  const std::vector<uint32_t> indices{1, 0, 1, 2, 0};
  const auto payload =
      write({stream.get()}, {{0, {.indices = indices}}}, /*rowCount=*/3);

  serde::StreamDataParser parser{pool_.get()};
  EXPECT_EQ(parser.initialize(payload), 3);
  const std::vector<std::string_view> entries{"us", "ca", "mx"};
  const auto alphabet = test::createSharedDictionaryAlphabet<std::string_view>(
      entries, /*candidateEncodings=*/{}, pool_.get());
  EXPECT_EQ(
      decodeStream<std::string_view>(payload, 0, values.size(), alphabet),
      values);
}

TEST_F(StreamDataWriterSharedDictionaryTest, eachScalarKind) {
  expectRoundTrip<int8_t>(ScalarKind::Int8, {-1, 5}, {1, 0, 1});
  expectRoundTrip<uint8_t>(ScalarKind::UInt8, {200, 5}, {1, 0, 0});
  expectRoundTrip<int16_t>(ScalarKind::Int16, {-300, 7}, {0, 1});
  expectRoundTrip<uint16_t>(ScalarKind::UInt16, {60'000, 1}, {0, 0, 1});
  expectRoundTrip<int32_t>(ScalarKind::Int32, {-70'000, 3}, {1, 0});
  expectRoundTrip<uint32_t>(ScalarKind::UInt32, {4'000'000'000, 2}, {0, 1});
  expectRoundTrip<int64_t>(
      ScalarKind::Int64, {-(int64_t{1} << 40), 9}, {0, 1, 0});
  expectRoundTrip<uint64_t>(ScalarKind::UInt64, {uint64_t{1} << 63, 4}, {1, 0});
  expectRoundTrip<std::string_view>(
      ScalarKind::String, {"us", "ca"}, {1, 1, 0});
  expectRoundTrip<std::string_view>(
      ScalarKind::Binary, {std::string_view{"\0\1", 2}, "b"}, {0, 1});
}

TEST_F(StreamDataWriterSharedDictionaryTest, exceptionsForMissingValues) {
  // The dictionary [7, 40] lacks 5 and 9, which the stream stores inline.
  expectExceptionsRoundTrip<int32_t>(
      ScalarKind::Int32, {7, 40}, {40, 5, 7, 40, 9});
}

TEST_F(StreamDataWriterSharedDictionaryTest, exceptionsMultipleRows) {
  // A payload of 3 rows whose values the dictionary partly holds, as one run.
  expectExceptionsRoundTrip<std::string_view>(
      ScalarKind::String,
      {"us", "ca"},
      {"ca", "mx", "us", "ca", "br", "br"},
      /*rowCount=*/3);
}

TEST_F(StreamDataWriterSharedDictionaryTest, exceptionsOnly) {
  expectExceptionsRoundTrip<int64_t>(ScalarKind::Int64, {7}, {1, 2, 3});
}

TEST_F(StreamDataWriterSharedDictionaryTest, exceptionsEachScalarKind) {
  expectExceptionsRoundTrip<int8_t>(ScalarKind::Int8, {-1}, {-1, 5, -1});
  expectExceptionsRoundTrip<uint8_t>(ScalarKind::UInt8, {200}, {7, 200});
  expectExceptionsRoundTrip<int16_t>(ScalarKind::Int16, {7}, {-300, 7});
  expectExceptionsRoundTrip<uint16_t>(ScalarKind::UInt16, {1}, {60'000, 1});
  expectExceptionsRoundTrip<int32_t>(ScalarKind::Int32, {3}, {3, -70'000});
  expectExceptionsRoundTrip<uint32_t>(
      ScalarKind::UInt32, {2}, {4'000'000'000, 2});
  expectExceptionsRoundTrip<int64_t>(
      ScalarKind::Int64, {9}, {-(int64_t{1} << 40), 9});
  expectExceptionsRoundTrip<uint64_t>(
      ScalarKind::UInt64, {4}, {4, uint64_t{1} << 63});
  expectExceptionsRoundTrip<std::string_view>(
      ScalarKind::Binary, {"b"}, {std::string_view{"\0\1", 2}, "b"});
}

TEST_F(StreamDataWriterSharedDictionaryTest, flagCountMismatchThrows) {
  const auto stream =
      contentStream<int32_t>(/*offset=*/0, ScalarKind::Int32, {1, 2});
  const std::array<bool, 1> inDictionary{false};
  NIMBLE_ASSERT_THROW(
      write({stream.get()}, {{0, {.inDictionary = inDictionary}}}),
      "Shared dictionary in-dictionary flags must cover every row.");
}

TEST_F(StreamDataWriterSharedDictionaryTest, unsupportedKindThrows) {
  const std::vector<uint32_t> indices{0};
  {
    const auto stream =
        contentStream<float>(/*offset=*/0, ScalarKind::Float, {1.5});
    NIMBLE_ASSERT_USER_THROW(
        write({stream.get()}, {{0, {.indices = indices}}}),
        "A shared dictionary holds integers or strings, not");
  }
  {
    const auto stream =
        contentStream<double>(/*offset=*/0, ScalarKind::Double, {1.5});
    NIMBLE_ASSERT_USER_THROW(
        write({stream.get()}, {{0, {.indices = indices}}}),
        "A shared dictionary holds integers or strings, not");
  }
  {
    const auto stream =
        contentStream<bool>(/*offset=*/0, ScalarKind::Bool, {true});
    NIMBLE_ASSERT_USER_THROW(
        write({stream.get()}, {{0, {.indices = indices}}}),
        "A shared dictionary holds integers or strings, not");
  }
}

TEST_F(StreamDataWriterSharedDictionaryTest, indexCountMismatchThrows) {
  const auto stream =
      contentStream<int32_t>(/*offset=*/0, ScalarKind::Int32, {1, 2});
  const std::vector<uint32_t> indices{0};
  NIMBLE_ASSERT_THROW(
      write({stream.get()}, {{0, {.indices = indices}}}),
      "SharedDictionary index count differs from value count.");
}

TEST_F(StreamDataWriterSharedDictionaryTest, nullableStreamThrows) {
  const auto& descriptor = *descriptors_.emplace_back(
      std::make_unique<StreamDescriptorBuilder>(0, ScalarKind::Int32));
  NullableContentStreamData<int32_t> stream{*pool_, descriptor, *growthPolicy_};
  stream.mutableData().push_back(5);
  stream.mutableNonNulls().push_back(true);
  stream.mutableNonNulls().push_back(false);
  const std::vector<uint32_t> indices{0};
  NIMBLE_ASSERT_USER_THROW(
      write({&stream}, {{0, {.indices = indices}}}),
      "A shared dictionary stream may hold no nulls");
}

class WriteHeaderTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
  }

  void SetUp() override {
    pool_ = memory::memoryManager()->addLeafPool("write_header_test");
  }

  // Helper to build a complete kLegacyCompact buffer: header + raw trailer.
  // Uses the same encoding for both the indices and sizes axes of the
  // two-array trailer.
  std::string buildCompactRawHeaderTrailer(
      uint32_t rowCount,
      const std::vector<uint32_t>& sizes,
      EncodingType encodingType = EncodingType::Trivial) {
    std::string buffer;
    serde::writeSerializationHeader(
        buffer, SerializationVersion::kSerialization, rowCount);
    serde::detail::writeTrailer(sizes, encodingType, encodingType, buffer);
    return buffer;
  }

  // Helper to verify header by writing and parsing back using roundtrip.
  // For kLegacyCompact format, verifies the dense offsets array from trailer.
  // The dense reconstruction may be shorter than expectedSizes when trailing
  // entries are zero — pad with zeros to expectedSizes.size() before
  // comparing so the test's dense data model still works against the
  // sparse-on-wire trailer.
  void verifyHeader(
      const std::string& buffer,
      SerializationVersion expectedVersion,
      uint32_t expectedRowCount,
      const std::vector<uint32_t>& expectedSizes = {}) {
    const char* pos = buffer.data();
    const char* end = buffer.data() + buffer.size();

    // Read version byte.
    auto actualVersion = static_cast<SerializationVersion>(*pos++);
    EXPECT_EQ(actualVersion, expectedVersion);

    EXPECT_EQ(varint::readVarint32(&pos), expectedRowCount);

    // Skip the flags byte for versions that carry one (no nulls expected here).
    if (usesCompactHeaderFlags(expectedVersion)) {
      EXPECT_EQ(
          static_cast<uint8_t>(*pos++),
          SerializationHeader::kStreamVarintRowCountFlag)
          << "unexpected serialization header flags";
    }

    // Sequential stream layouts keep stream sizes in the trailer.
    if (!isTabletVersion(expectedVersion)) {
      auto actualSizes = readTrailerStreamMetadataDenseForTest(end);
      if (actualSizes.size() < expectedSizes.size()) {
        actualSizes.resize(expectedSizes.size(), 0);
      }
      EXPECT_EQ(actualSizes, expectedSizes);
    }
  }

  std::shared_ptr<memory::MemoryPool> pool_;
};

TEST_F(WriteHeaderTest, compactRawFormatTrivial) {
  std::vector<uint32_t> sizes = {10, 20, 30};
  auto buffer = buildCompactRawHeaderTrailer(200, sizes, EncodingType::Trivial);
  verifyHeader(buffer, SerializationVersion::kSerialization, 200, sizes);
}

TEST_F(WriteHeaderTest, compactRawFormatVarint) {
  std::vector<uint32_t> sizes = {10, 20, 30};
  auto buffer = buildCompactRawHeaderTrailer(200, sizes, EncodingType::Varint);
  verifyHeader(buffer, SerializationVersion::kSerialization, 200, sizes);
}

TEST_F(WriteHeaderTest, compactRawFormatDelta) {
  std::vector<uint32_t> sizes = {10, 20, 30};
  auto buffer = buildCompactRawHeaderTrailer(200, sizes, EncodingType::Delta);
  verifyHeader(buffer, SerializationVersion::kSerialization, 200, sizes);
}

TEST_F(WriteHeaderTest, compactRawFormatDeltaSimilarSizes) {
  // Stream sizes that are very similar benefit most from delta encoding.
  std::vector<uint32_t> sizes = {1'000, 1'002, 998, 1'001, 999, 1'003};
  auto buffer = buildCompactRawHeaderTrailer(500, sizes, EncodingType::Delta);
  verifyHeader(buffer, SerializationVersion::kSerialization, 500, sizes);
}

TEST_F(WriteHeaderTest, compactRawFormatDeltaWithZeros) {
  std::vector<uint32_t> sizes = {100, 0, 0, 50, 0, 200};
  auto buffer = buildCompactRawHeaderTrailer(300, sizes, EncodingType::Delta);
  verifyHeader(buffer, SerializationVersion::kSerialization, 300, sizes);
}

TEST_F(WriteHeaderTest, compactRawFormatDeltaSingleElement) {
  std::vector<uint32_t> sizes = {42};
  auto buffer = buildCompactRawHeaderTrailer(100, sizes, EncodingType::Delta);
  verifyHeader(buffer, SerializationVersion::kSerialization, 100, sizes);
}

TEST_F(WriteHeaderTest, compactRawFormatEmptySizes) {
  auto buffer = buildCompactRawHeaderTrailer(10, {});
  verifyHeader(buffer, SerializationVersion::kSerialization, 10, {});
}

TEST_F(WriteHeaderTest, compactRawFormatManySizes) {
  std::vector<uint32_t> sizes(200, 0);
  for (uint32_t i = 0; i < 100; ++i) {
    sizes[i * 2] = i + 1;
  }
  auto buffer = buildCompactRawHeaderTrailer(1000, sizes);
  verifyHeader(buffer, SerializationVersion::kSerialization, 1000, sizes);
}

TEST_F(WriteHeaderTest, zeroRowCount) {
  auto buffer = buildCompactRawHeaderTrailer(0, {});
  verifyHeader(buffer, SerializationVersion::kSerialization, 0, {});
}

TEST_F(WriteHeaderTest, maxRowCount) {
  auto buffer =
      buildCompactRawHeaderTrailer(std::numeric_limits<uint32_t>::max(), {});
  verifyHeader(
      buffer,
      SerializationVersion::kSerialization,
      std::numeric_limits<uint32_t>::max(),
      {});
}

TEST_F(WriteHeaderTest, rejectsUnsupportedBlobCompression) {
  const SerializerOptions options{
      .version = SerializationVersion::kBlob,
      .blobCompressionOptions =
          {.compressionType = static_cast<CompressionType>(99)},
  };
  std::string buffer;

  NIMBLE_ASSERT_USER_THROW(
      (StreamDataWriter<std::string>{
          options,
          buffer,
          /*rowCount=*/1,
          pool_.get(),
          /*streamEncodingLayouts=*/nullptr}),
      "kBlob blob compression must be Lz4, Zstd, MetaInternal, OpenZL or Uncompressed");
  EXPECT_TRUE(buffer.empty());
}

TEST_F(WriteHeaderTest, estimateHeaderSizeCompactRaw) {
  struct TestParam {
    uint32_t rowCount;
    std::string debugString() const {
      return fmt::format("rowCount {}", rowCount);
    }
  };
  std::vector<TestParam> testSettings = {
      {0},
      {1},
      {127},
      {128},
      {16383},
      {16384},
      {1000000},
      {std::numeric_limits<uint32_t>::max()}};
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    std::string buffer;
    serde::writeSerializationHeader(
        buffer, SerializationVersion::kSerialization, testData.rowCount);
    EXPECT_EQ(
        serde::estimateSerializationHeaderSize(
            SerializationVersion::kSerialization, testData.rowCount),
        buffer.size());
  }
}

TEST_F(WriteHeaderTest, estimateTrailerSize) {
  struct TestParam {
    std::vector<uint32_t> sizes;
    std::string debugString() const {
      return fmt::format("numStreams {}", sizes.size());
    }
  };
  std::vector<TestParam> testSettings = {
      {{}},
      {{10}},
      {{10, 20, 30}},
      {{0, 0, 0, 0, 5}},
      {std::vector<uint32_t>(100, 42)},
      {std::vector<uint32_t>(500, 0)}};
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    std::string buffer;
    serde::detail::writeTrailer(
        testData.sizes, EncodingType::Trivial, EncodingType::Trivial, buffer);
    EXPECT_GE(
        serde::detail::estimateTrailerSize(
            testData.sizes.size(),
            EncodingType::Trivial,
            EncodingType::Trivial),
        buffer.size())
        << "Estimate must be >= actual trailer size";
  }
}

class DenseTrailerRoundTripTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
  }

  void SetUp() override {
    pool_ =
        memory::memoryManager()->addLeafPool("dense_trailer_roundtrip_test");
  }

  std::shared_ptr<memory::MemoryPool> pool_;
};

TEST_F(DenseTrailerRoundTripTest, denseFormatEmpty) {
  // Write header + trailer with empty sizes array, then parse.
  std::string buffer;
  serde::writeSerializationHeader(
      buffer, SerializationVersion::kSerialization, 10);
  serde::detail::writeTrailer(
      {}, EncodingType::Trivial, EncodingType::Trivial, buffer);

  // Skip the header to reach the streams.
  const char* streamsPos = buffer.data();
  serde::readSerializationHeader(streamsPos, buffer.data() + buffer.size());
  auto streams = parseStreams(
      streamsPos,
      buffer.data() + buffer.size(),
      SerializationVersion::kSerialization,
      pool_.get());
  EXPECT_TRUE(streams.empty());
}

TEST_F(DenseTrailerRoundTripTest, denseFormatSequential) {
  // Dense sizes array: sizes[0]=4, sizes[1]=3, sizes[2]=3.
  std::vector<std::string> data = {"zero", "one", "two"};
  std::vector<uint32_t> sizes;
  for (const auto& d : data) {
    sizes.push_back(d.size());
  }

  std::string buffer;
  serde::writeSerializationHeader(
      buffer, SerializationVersion::kSerialization, 100);
  for (const auto& d : data) {
    buffer.append(d);
  }
  serde::detail::writeTrailer(
      sizes, EncodingType::Trivial, EncodingType::Trivial, buffer);

  // Skip the header.
  const char* pos = buffer.data();
  serde::readSerializationHeader(pos, buffer.data() + buffer.size());

  auto streams = parseStreams(
      pos,
      buffer.data() + buffer.size(),
      SerializationVersion::kSerialization,
      pool_.get());

  ASSERT_EQ(streams.size(), 3);
  EXPECT_EQ(streams[0], "zero");
  EXPECT_EQ(streams[1], "one");
  EXPECT_EQ(streams[2], "two");
}

TEST_F(DenseTrailerRoundTripTest, denseFormatWithGaps) {
  // Dense sizes array with gaps (zeros at indices 1, 3, 4).
  // sizes = {4, 0, 3, 0, 0, 4}
  std::vector<uint32_t> sizes = {4, 0, 3, 0, 0, 4};

  std::string buffer;
  serde::writeSerializationHeader(
      buffer, SerializationVersion::kSerialization, 100);
  buffer.append("zero");
  buffer.append("two");
  buffer.append("five");
  serde::detail::writeTrailer(
      sizes, EncodingType::Trivial, EncodingType::Trivial, buffer);

  const char* pos = buffer.data();
  serde::readSerializationHeader(pos, buffer.data() + buffer.size());

  auto streams = parseStreams(
      pos,
      buffer.data() + buffer.size(),
      SerializationVersion::kSerialization,
      pool_.get());

  ASSERT_EQ(streams.size(), 6);
  EXPECT_EQ(streams[0], "zero");
  EXPECT_TRUE(streams[1].empty()); // gap
  EXPECT_EQ(streams[2], "two");
  EXPECT_TRUE(streams[3].empty()); // gap
  EXPECT_TRUE(streams[4].empty()); // gap
  EXPECT_EQ(streams[5], "five");
}

TEST_F(DenseTrailerRoundTripTest, denseFormatOnlyLastStream) {
  // Dense sizes array with only the last stream present.
  // sizes = {0, 0, 0, 0, 5}
  std::vector<uint32_t> sizes = {0, 0, 0, 0, 5};

  std::string buffer;
  serde::writeSerializationHeader(
      buffer, SerializationVersion::kSerialization, 100);
  buffer.append("hello");
  serde::detail::writeTrailer(
      sizes, EncodingType::Trivial, EncodingType::Trivial, buffer);

  const char* pos = buffer.data();
  serde::readSerializationHeader(pos, buffer.data() + buffer.size());

  auto streams = parseStreams(
      pos,
      buffer.data() + buffer.size(),
      SerializationVersion::kSerialization,
      pool_.get());

  ASSERT_EQ(streams.size(), 5);
  EXPECT_TRUE(streams[0].empty());
  EXPECT_TRUE(streams[1].empty());
  EXPECT_TRUE(streams[2].empty());
  EXPECT_TRUE(streams[3].empty());
  EXPECT_EQ(streams[4], "hello");
}

class EncodeDecodeTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
  }

  void SetUp() override {
    pool_ = memory::memoryManager()->addLeafPool("encode_decode_test");
  }

  // Helper to build a kLegacyCompact trailer (two-array sparse) using the same
  // encoding on both axes.
  std::string buildCompactTrailer(const std::vector<uint32_t>& values) {
    return buildCompactTrailer(
        values, EncodingType::Trivial, EncodingType::Trivial);
  }

  std::string buildCompactTrailer(
      const std::vector<uint32_t>& values,
      EncodingType indicesEnc,
      EncodingType sizesEnc) {
    std::string buffer;
    serde::detail::writeTrailer(values, indicesEnc, sizesEnc, buffer);
    return buffer;
  }

  // Roundtrip-compare the dense view, padding the readback with trailing
  // zeros to match the expected dense length (the sparse-on-wire trailer
  // does not preserve trailing zeros structurally — only via the schema's
  // streamCount which lives outside the trailer).
  void expectDenseRoundtripEq(
      const std::vector<uint32_t>& expected,
      const std::string& buffer) {
    auto decoded =
        readTrailerStreamMetadataDenseForTest(buffer.data() + buffer.size());
    if (decoded.size() < expected.size()) {
      decoded.resize(expected.size(), 0);
    }
    EXPECT_EQ(decoded, expected);
  }

  std::shared_ptr<memory::MemoryPool> pool_;
};

TEST_F(EncodeDecodeTest, readTrailerStreamMetadataRoundtrip) {
  struct TestParam {
    std::vector<uint32_t> values;
    std::string debugString() const {
      return fmt::format("values.size() {}", values.size());
    }
  };
  std::vector<TestParam> testSettings = {
      {{}},
      {{0}},
      {{0, 1, 2}},
      {{5, 0, 3, 1, 4, 2}},
      {{100, 200, 300, 400, 500}},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    auto buffer = buildCompactTrailer(testData.values);
    expectDenseRoundtripEq(testData.values, buffer);
  }
}

// Round-trips the kTablet trailer layout (streamIds, sizeIndices, uniqueSizes).
// Duplicate slots carry the stream size index of the stream they alias, so the
// reader rebuilds the same (streamIds, offsets, sizes) triple without storing
// offsets or duplicated sizes.
TEST_F(EncodeDecodeTest, tabletTrailerRoundtrip) {
  // Slot 2 aliases slot 0 (size index 0) and slot 4 aliases slot 1
  // (size index 1). Unique streams in body order are slots 0, 1, 5.
  const std::vector<uint32_t> streamIds = {0, 1, 2, 4, 5};
  const std::vector<uint32_t> streamSizeIndices = {0, 1, 0, 1, 2};
  const std::vector<uint32_t> uniqueStreamSizes = {100, 50, 80};
  constexpr auto kStreamIdsEncoding = EncodingType::Varint;
  constexpr auto kSizeIndicesEncoding = EncodingType::Trivial;
  constexpr auto kUniqueSizesEncoding = EncodingType::FixedBitWidth;

  std::string buffer;
  serde::detail::writeTrailer(
      streamIds,
      streamSizeIndices,
      uniqueStreamSizes,
      kStreamIdsEncoding,
      kSizeIndicesEncoding,
      kUniqueSizesEncoding,
      buffer);
  expectTabletTrailerEncodingTypes(
      buffer, kStreamIdsEncoding, kSizeIndicesEncoding, kUniqueSizesEncoding);
  EXPECT_LE(
      buffer.size(),
      serde::detail::estimateTrailerSize(
          streamIds.size(),
          uniqueStreamSizes.size(),
          kStreamIdsEncoding,
          kSizeIndicesEncoding,
          kUniqueSizesEncoding));

  std::vector<uint32_t> decodedStreamIds;
  std::vector<uint32_t> offsets;
  std::vector<uint32_t> sizes;
  std::vector<uint32_t> uniqueStreamSizesScratch;
  serde::detail::readTrailerStreamMetadata(
      buffer.data() + buffer.size(),
      decodedStreamIds,
      offsets,
      sizes,
      uniqueStreamSizesScratch);

  const std::vector<uint32_t> expectedStreamIds = {0, 1, 2, 4, 5};
  const std::vector<uint32_t> expectedOffsets = {0, 100, 0, 100, 150};
  const std::vector<uint32_t> expectedSizes = {100, 50, 100, 50, 80};
  EXPECT_EQ(decodedStreamIds, expectedStreamIds);
  EXPECT_EQ(offsets, expectedOffsets);
  EXPECT_EQ(sizes, expectedSizes);
}

// Verifies that every kTablet trailer section encoding combination round-trips
// to the same decoded (streamIds, offsets, sizes) metadata.
TEST_F(EncodeDecodeTest, tabletTrailerEncodingCombinations) {
  const std::vector<EncodingType> encodings = {
      EncodingType::Trivial,
      EncodingType::Varint,
      EncodingType::Delta,
      EncodingType::FixedBitWidth,
  };
  struct TestCase {
    std::string_view label;
    std::vector<uint32_t> streamIds;
    std::vector<uint32_t> streamSizeIndices;
    std::vector<uint32_t> uniqueStreamSizes;
    std::vector<uint32_t> expectedOffsets;
    std::vector<uint32_t> expectedSizes;
  };
  const std::vector<TestCase> testCases = {
      {
          "empty",
          {},
          {},
          {},
          {},
          {},
      },
      {
          "no-duplicates",
          {0, 3, 7},
          {0, 1, 2},
          {10, 20, 30},
          {0, 10, 30},
          {10, 20, 30},
      },
      {
          "duplicates",
          {0, 1, 2, 4, 5},
          {0, 1, 0, 1, 2},
          {100, 50, 80},
          {0, 100, 0, 100, 150},
          {100, 50, 100, 50, 80},
      },
  };

  for (const auto streamIdsEnc : encodings) {
    for (const auto sizeIndicesEnc : encodings) {
      for (const auto uniqueSizesEnc : encodings) {
        for (const auto& testCase : testCases) {
          SCOPED_TRACE(
              fmt::format(
                  "streamIdsEnc={} sizeIndicesEnc={} uniqueSizesEnc={} case={}",
                  toString(streamIdsEnc),
                  toString(sizeIndicesEnc),
                  toString(uniqueSizesEnc),
                  testCase.label));
          std::string buffer;
          serde::detail::writeTrailer(
              testCase.streamIds,
              testCase.streamSizeIndices,
              testCase.uniqueStreamSizes,
              streamIdsEnc,
              sizeIndicesEnc,
              uniqueSizesEnc,
              buffer);
          expectTabletTrailerEncodingTypes(
              buffer, streamIdsEnc, sizeIndicesEnc, uniqueSizesEnc);

          const auto estimate = serde::detail::estimateTrailerSize(
              testCase.streamIds.size(),
              testCase.uniqueStreamSizes.size(),
              streamIdsEnc,
              sizeIndicesEnc,
              uniqueSizesEnc);
          EXPECT_LE(buffer.size(), estimate);

          std::vector<uint32_t> decodedStreamIds;
          std::vector<uint32_t> offsets;
          std::vector<uint32_t> sizes;
          std::vector<uint32_t> uniqueStreamSizesScratch;
          serde::detail::readTrailerStreamMetadata(
              buffer.data() + buffer.size(),
              decodedStreamIds,
              offsets,
              sizes,
              uniqueStreamSizesScratch);

          EXPECT_EQ(decodedStreamIds, testCase.streamIds);
          EXPECT_EQ(offsets, testCase.expectedOffsets);
          EXPECT_EQ(sizes, testCase.expectedSizes);
        }
      }
    }
  }
}

// Verifies that every (indicesEncoding, sizesEncoding) combination from the
// supported encoding set round-trips correctly across representative shapes:
// empty, dense, sparse (mostly-zero), and all-nonzero.
TEST_F(EncodeDecodeTest, readTrailerStreamMetadataAxisEncodingCombinations) {
  const std::vector<EncodingType> encodings = {
      EncodingType::Trivial,
      EncodingType::Varint,
      EncodingType::Delta,
      EncodingType::FixedBitWidth,
  };
  std::vector<std::pair<std::string, std::vector<uint32_t>>> namedCases = {
      {"empty", {}},
      {"single-nonzero", {42}},
      {"all-zero", {0, 0, 0, 0}},
      {"mostly-zero-scattered", {0, 0, 11, 0, 0, 22, 0, 0, 33, 0}},
      {"all-nonzero-small", {1, 2, 3, 4, 5}},
      {"all-nonzero-similar", {1000, 1002, 998, 1001, 999, 1003}},
      {"uint32-max-scattered",
       {0, std::numeric_limits<uint32_t>::max(), 0, 12345}},
  };
  {
    std::vector<uint32_t> v1000(1000, 0);
    v1000[50] = 11;
    v1000[123] = 22;
    v1000[456] = 33;
    v1000[789] = 44;
    v1000[999] = 55;
    namedCases.emplace_back("sparse-1000-slots", std::move(v1000));
  }

  for (const auto indicesEnc : encodings) {
    for (const auto sizesEnc : encodings) {
      for (const auto& [label, values] : namedCases) {
        SCOPED_TRACE(
            fmt::format(
                "indicesEnc={} sizesEnc={} case={}",
                toString(indicesEnc),
                toString(sizesEnc),
                label));
        auto buffer = buildCompactTrailer(values, indicesEnc, sizesEnc);
        expectDenseRoundtripEq(values, buffer);
        const auto estimate = serde::detail::estimateTrailerSize(
            values.size(), indicesEnc, sizesEnc);
        EXPECT_LE(buffer.size(), estimate)
            << "Estimate must be >= actual trailer size";
      }
    }
  }
}

// Randomized roundtrip over all (indicesEnc, sizesEnc) combinations.
// Length drawn uniformly from [0, kMaxStreamCount]; per-entry value drawn
// uniformly across uint32_t with a random nonzero density per iteration.
// Seed is fixed so the test is fully deterministic.
TEST_F(EncodeDecodeTest, readTrailerStreamMetadataRandomRoundtrip) {
  constexpr uint32_t kSeed = 0xC0FFEE;
  std::mt19937 rng(kSeed);
  constexpr uint32_t kMaxStreamCount = 1000;
  constexpr int kIterationsPerCombo = 5;
  std::uniform_int_distribution<uint32_t> lengthDist(0, kMaxStreamCount);
  std::uniform_int_distribution<uint32_t> valueDist(
      0, std::numeric_limits<uint32_t>::max());
  std::uniform_int_distribution<int> densityDist(0, 100);
  const std::vector<EncodingType> encodings = {
      EncodingType::Trivial,
      EncodingType::Varint,
      EncodingType::Delta,
      EncodingType::FixedBitWidth,
  };
  for (const auto indicesEnc : encodings) {
    for (const auto sizesEnc : encodings) {
      for (int iter = 0; iter < kIterationsPerCombo; ++iter) {
        const uint32_t streamCount = lengthDist(rng);
        const int nonzeroPercent = densityDist(rng);
        SCOPED_TRACE(
            fmt::format(
                "indicesEnc={} sizesEnc={} iter={} streamCount={} nonzero%={}",
                toString(indicesEnc),
                toString(sizesEnc),
                iter,
                streamCount,
                nonzeroPercent));
        std::vector<uint32_t> sizes;
        sizes.reserve(streamCount);
        std::uniform_int_distribution<int> coinDist(0, 99);
        for (uint32_t i = 0; i < streamCount; ++i) {
          sizes.push_back(coinDist(rng) < nonzeroPercent ? valueDist(rng) : 0);
        }
        auto buffer = buildCompactTrailer(sizes, indicesEnc, sizesEnc);
        expectDenseRoundtripEq(sizes, buffer);
      }
    }
  }
}

TEST_F(EncodeDecodeTest, readTrailerStreamMetadataLargeValues) {
  std::vector<uint32_t> values;
  values.reserve(1000);
  for (uint32_t i = 0; i < 1000; ++i) {
    values.emplace_back(i * 3);
  }

  auto buffer = buildCompactTrailer(values);
  expectDenseRoundtripEq(values, buffer);
}

// Decoder must reject a trailer whose indices and sizes axes report
// different counts — the two-array layout requires identical lengths.
TEST_F(EncodeDecodeTest, readTrailerStreamMetadataAxisCountMismatch) {
  // Build a buffer by writing two independent axes with differing counts.
  // Indices axis: 3 values via Trivial encoding; sizes axis: 2 values via
  // Trivial encoding. Then append the trailer-size suffix manually.
  std::string buffer;
  const auto trailerStart = buffer.size();
  std::vector<uint32_t> indices{0u, 1u, 2u};
  std::vector<uint32_t> sizes{10u, 20u};
  // Indices axis.
  buffer.push_back(static_cast<char>(EncodingType::Trivial));
  serde::detail::writeTrivialSection(indices, buffer);
  // Sizes axis with mismatching count.
  buffer.push_back(static_cast<char>(EncodingType::Trivial));
  serde::detail::writeTrivialSection(sizes, buffer);
  const uint32_t trailerSize =
      static_cast<uint32_t>(buffer.size() - trailerStart);
  const auto sizeOffset = buffer.size();
  buffer.resize(sizeOffset + sizeof(uint32_t));
  char* sizePos = buffer.data() + sizeOffset;
  encoding::writeUint32(trailerSize, sizePos);

  EXPECT_THROW(
      serde::detail::readTrailerStreamMetadata(buffer.data() + buffer.size()),
      facebook::nimble::NimbleInternalError);
}

TEST_F(EncodeDecodeTest, streamSizesEncodingType) {
  std::vector<uint32_t> sizes = {2, 2, 2};

  for (auto encodingType :
       {EncodingType::Trivial,
        EncodingType::FixedBitWidth,
        EncodingType::Varint}) {
    SCOPED_TRACE(toString(encodingType));

    std::string buffer;
    serde::writeSerializationHeader(
        buffer, SerializationVersion::kSerialization, 100);
    buffer.append("s0");
    buffer.append("s1");
    buffer.append("s2");
    serde::detail::writeTrailer(sizes, encodingType, encodingType, buffer);

    const char* pos = buffer.data();
    serde::readSerializationHeader(pos, buffer.data() + buffer.size());
    auto streams = parseStreams(
        pos,
        buffer.data() + buffer.size(),
        SerializationVersion::kSerialization,
        pool_.get());

    ASSERT_EQ(streams.size(), 3);
    EXPECT_EQ(streams[0], "s0");
    EXPECT_EQ(streams[1], "s1");
    EXPECT_EQ(streams[2], "s2");
  }
}

TEST_F(EncodeDecodeTest, streamSizesEncodingTypeDefault) {
  std::vector<uint32_t> sizes = {1, 1, 1};

  std::string buffer;
  serde::writeSerializationHeader(
      buffer, SerializationVersion::kSerialization, 100);
  buffer.append("a");
  buffer.append("b");
  buffer.append("c");
  serde::detail::writeTrailer(
      sizes, EncodingType::Trivial, EncodingType::Trivial, buffer);

  const char* pos = buffer.data();
  serde::readSerializationHeader(pos, buffer.data() + buffer.size());
  auto streams = parseStreams(
      pos,
      buffer.data() + buffer.size(),
      SerializationVersion::kSerialization,
      pool_.get());

  ASSERT_EQ(streams.size(), 3);
  EXPECT_EQ(streams[0], "a");
  EXPECT_EQ(streams[1], "b");
  EXPECT_EQ(streams[2], "c");
}

TEST_F(EncodeDecodeTest, streamSizesEncodingTypeCompactRaw) {
  std::vector<uint32_t> sizes = {10, 20, 30};

  for (auto encodingType :
       {EncodingType::Trivial, EncodingType::Varint, EncodingType::Delta}) {
    SCOPED_TRACE(toString(encodingType));

    std::string buffer;
    serde::writeSerializationHeader(
        buffer, SerializationVersion::kSerialization, 100);
    buffer.append(std::string(10, 'a'));
    buffer.append(std::string(20, 'b'));
    buffer.append(std::string(30, 'c'));
    serde::detail::writeTrailer(sizes, encodingType, encodingType, buffer);

    const char* pos = buffer.data();
    serde::readSerializationHeader(pos, buffer.data() + buffer.size());
    auto streams = parseStreams(
        pos,
        buffer.data() + buffer.size(),
        SerializationVersion::kSerialization,
        pool_.get());

    ASSERT_EQ(streams.size(), 3);
    EXPECT_EQ(streams[0], std::string(10, 'a'));
    EXPECT_EQ(streams[1], std::string(20, 'b'));
    EXPECT_EQ(streams[2], std::string(30, 'c'));
  }
}

TEST_F(EncodeDecodeTest, rawTrailerRoundtrip) {
  std::vector<uint32_t> sizes(500);
  for (uint32_t i = 0; i < sizes.size(); ++i) {
    sizes[i] = i * 7 + 1;
  }

  std::string buffer;
  serde::detail::writeTrailer(
      sizes, EncodingType::Trivial, EncodingType::Trivial, buffer);

  const auto* end = buffer.data() + buffer.size();
  auto decoded = readTrailerStreamMetadataDenseForTest(end);
  EXPECT_EQ(decoded, sizes);
}

class StreamDataEncodedResetTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
  }

  void SetUp() override {
    pool_ = memory::memoryManager()->addLeafPool("stream_data_encoded_reset");
  }

  std::string_view encode(
      std::span<const int32_t> values,
      facebook::nimble::Buffer& buffer,
      bool useVarintRowCount) {
    ManualEncodingSelectionPolicyFactory factory{
        ManualEncodingSelectionPolicyFactory::defaultEncodingReadFactors(),
        /*compressionOptions=*/std::nullopt};
    auto policyFactory = [&factory](DataType dataType) {
      return factory.createPolicy(dataType);
    };
    EncodingLayout layout{
        EncodingType::Trivial, {}, CompressionType::Uncompressed};

    return serde::detail::encodeTyped<int32_t>(
        values,
        buffer,
        policyFactory,
        Encoding::Options{.useVarintRowCount = useVarintRowCount},
        &layout,
        /*compressionOptions=*/std::nullopt);
  }

  void expectDecoded(
      serde::StreamData& streamData,
      std::span<const int32_t> values) {
    std::vector<int32_t> output(values.size());
    const auto result = streamData.decode(
        output.data(),
        /*offset=*/0,
        static_cast<uint32_t>(output.size()),
        sizeof(int32_t));

    EXPECT_EQ(result.numOutputRows, values.size());
    EXPECT_EQ(result.nonNullOutputRows, values.size());
    EXPECT_TRUE(result.segmentExhausted);
    EXPECT_EQ(output, std::vector<int32_t>(values.begin(), values.end()));
  }

  std::shared_ptr<memory::MemoryPool> pool_;
};

TEST_F(StreamDataEncodedResetTest, resetUpdatesRowCountEncodingFlag) {
  // TODO: Add kTablet coverage if tablet streams start carrying row-count
  // encoding mode in the tablet header.
  for (const auto version :
       {SerializationVersion::kSerialization,
        SerializationVersion::kProjection}) {
    SCOPED_TRACE(toString(version));
    facebook::nimble::Buffer varintBuffer(*pool_);
    facebook::nimble::Buffer fixedBuffer(*pool_);
    const std::vector<int32_t> varintValues{1, 2, 3};
    const std::vector<int32_t> fixedValues{10, 20, 30, 40};

    const auto varintEncoded =
        encode(varintValues, varintBuffer, /*useVarintRowCount=*/true);
    const auto fixedEncoded =
        encode(fixedValues, fixedBuffer, /*useVarintRowCount=*/false);

    std::vector<BufferPtr> stringBuffers;
    serde::StreamData streamData(stringBuffers, pool_.get());

    streamData.reset(varintEncoded, {.useVarintRowCount = true});
    expectDecoded(streamData, varintValues);

    streamData.reset(fixedEncoded, {.useVarintRowCount = false});
    expectDecoded(streamData, fixedValues);
  }
}

// With rebinding, a segment shorter than its encoding prefix is rejected
// before the stream rebinds or rebuilds its encoding, including
// one cut inside a multi-byte varint row count.
TEST_F(StreamDataEncodedResetTest, rebindRejectsTruncatedPrefix) {
  facebook::nimble::Buffer buffer(*pool_);
  // 200 rows need a 2-byte varint row count.
  const std::vector<int32_t> values(200, 7);
  const auto encoded = encode(values, buffer, /*useVarintRowCount=*/true);
  std::vector<BufferPtr> stringBuffers;
  serde::StreamData streamData(stringBuffers, pool_.get());
  streamData.reset(encoded, {.useVarintRowCount = true});
  expectDecoded(streamData, values);

  NIMBLE_ASSERT_THROW(
      streamData.reset(
          encoded.substr(0, 3),
          {.useVarintRowCount = true},
          /*rebindEncoding=*/true),
      "Truncated uint32 varint.");
  NIMBLE_ASSERT_THROW(
      streamData.reset(
          encoded.substr(0, 1),
          {.useVarintRowCount = true},
          /*rebindEncoding=*/true),
      "Truncated encoding prefix.");
}

TEST_F(StreamDataEncodedResetTest, decodeBoolsAsBits) {
  constexpr uint32_t kRows = 1'000;
  const std::vector<uint32_t> setRows{3, 64, 65, 700, 999};
  std::unique_ptr<bool[]> values{new bool[kRows]()};
  for (const auto row : setRows) {
    values[row] = true;
  }
  ManualEncodingSelectionPolicyFactory factory{
      ManualEncodingSelectionPolicyFactory::defaultEncodingReadFactors(),
      /*compressionOptions=*/std::nullopt};
  auto policyFactory = [&factory](DataType dataType) {
    return factory.createPolicy(dataType);
  };
  const EncodingLayout trivial{
      EncodingType::Trivial, {}, CompressionType::Uncompressed};
  // Selection picks a sparse encoding for these rows; Trivial is the dense
  // case.
  for (const EncodingLayout* layout :
       {(const EncodingLayout*)nullptr, &trivial}) {
    SCOPED_TRACE(layout == nullptr ? "selected" : "trivial");
    facebook::nimble::Buffer buffer(*pool_);
    const auto encoded = serde::detail::encodeTyped<bool>(
        std::span<const bool>{values.get(), kRows},
        buffer,
        policyFactory,
        Encoding::Options{},
        layout,
        /*compressionOptions=*/std::nullopt);
    std::vector<BufferPtr> stringBuffers;
    serde::StreamData streamData(stringBuffers, pool_.get());
    streamData.reset(encoded, {.useVarintRowCount = false});

    // Two reads, so the second starts mid-word and mid-stream; poisoned words
    // check that the read overwrites rather than ORs.
    std::vector<uint32_t> decodedRows;
    for (const uint32_t begin : {0u, 500u}) {
      std::vector<uint64_t> bits(bits::nwords(500), ~0ULL);
      streamData.decodeBoolsAsBits(500, bits.data());
      bits::forEachSetBit(bits.data(), 0, 500, [&](int32_t row) {
        decodedRows.push_back(begin + row);
      });
    }
    EXPECT_EQ(decodedRows, setRows);
    EXPECT_EQ(streamData.remainingRows(), 0);
  }
}

namespace {

// Encodes `values` as a bool stream, with the encoding selection picks or
// with `layout`.
std::string_view encodeBools(
    std::span<const bool> values,
    facebook::nimble::Buffer& buffer,
    const EncodingLayout* layout) {
  ManualEncodingSelectionPolicyFactory factory{
      ManualEncodingSelectionPolicyFactory::defaultEncodingReadFactors(),
      /*compressionOptions=*/std::nullopt};
  return serde::detail::encodeTyped<bool>(
      values,
      buffer,
      [&factory](DataType dataType) { return factory.createPolicy(dataType); },
      Encoding::Options{},
      layout,
      /*compressionOptions=*/std::nullopt);
}

} // namespace

// Reads of 0, 63, 65 and 64 rows, so reads start and end both on and off
// 64-bit word boundaries.
TEST_F(StreamDataEncodedResetTest, decodeBoolsAsBitsWordBoundaries) {
  constexpr uint32_t kRows = 192;
  std::unique_ptr<bool[]> values{new bool[kRows]()};
  for (uint32_t row = 0; row < kRows; ++row) {
    values[row] = row % 3 == 0 || row == 63 || row == 64 || row == 127;
  }
  const EncodingLayout trivial{
      EncodingType::Trivial, {}, CompressionType::Uncompressed};
  for (const EncodingLayout* layout :
       {(const EncodingLayout*)nullptr, &trivial}) {
    SCOPED_TRACE(layout == nullptr ? "selected" : "trivial");
    facebook::nimble::Buffer buffer(*pool_);
    const auto encoded = encodeBools({values.get(), kRows}, buffer, layout);
    std::vector<BufferPtr> stringBuffers;
    serde::StreamData streamData(stringBuffers, pool_.get());
    streamData.reset(encoded, {.useVarintRowCount = false});
    uint32_t begin = 0;
    for (const uint32_t count : {0u, 63u, 65u, 0u, 64u}) {
      SCOPED_TRACE(fmt::format("read [{}, {})", begin, begin + count));
      std::vector<uint64_t> bits(bits::nwords(count) + 1, ~0ULL);
      streamData.decodeBoolsAsBits(count, bits.data());
      for (uint32_t row = 0; row < count; ++row) {
        EXPECT_EQ(bits::isBitSet(bits.data(), row), values[begin + row])
            << "row " << begin + row;
      }
      begin += count;
    }
    EXPECT_EQ(streamData.remainingRows(), 0);
  }
}

namespace {

// A bool pattern over `rows` rows.
enum class BoolPattern { Sparse, Dense, Alternating, Runs, AllTrue, AllFalse };

std::vector<char> boolPattern(BoolPattern pattern, uint32_t rows) {
  std::vector<char> values(rows);
  for (uint32_t row = 0; row < rows; ++row) {
    switch (pattern) {
      case BoolPattern::Sparse:
        values[row] = static_cast<char>(row % 97 == 5 || row == 64);
        break;
      case BoolPattern::Dense:
        values[row] = static_cast<char>(!(row % 89 == 7 || row == 63));
        break;
      case BoolPattern::Alternating:
        values[row] = static_cast<char>(row % 2 == 0);
        break;
      case BoolPattern::Runs:
        values[row] = static_cast<char>((row / 37) % 2 == 1);
        break;
      case BoolPattern::AllTrue:
        values[row] = true;
        break;
      case BoolPattern::AllFalse:
        values[row] = false;
        break;
    }
  }
  return values;
}

std::string boolPatternName(BoolPattern pattern) {
  switch (pattern) {
    case BoolPattern::Sparse:
      return "sparse";
    case BoolPattern::Dense:
      return "dense";
    case BoolPattern::Alternating:
      return "alternating";
    case BoolPattern::Runs:
      return "runs";
    case BoolPattern::AllTrue:
      return "allTrue";
    case BoolPattern::AllFalse:
      return "allFalse";
  }
  return "unknown";
}

} // namespace

// A bool stream encoded with one encoding, the only candidate the selection
// may pick, and one pattern.
class StreamDataBoolsAsBitsTest
    : public StreamDataEncodedResetTest,
      public ::testing::WithParamInterface<
          std::tuple<std::string_view, BoolPattern>> {
 protected:
  static constexpr uint32_t kRows = 1'000;

  // Encodes the parameter's pattern with only the parameter's encoding.
  std::string_view encodePattern(
      const std::vector<char>& values,
      facebook::nimble::Buffer& buffer) {
    const auto factory =
        facebook::nimble::testing::RandomEncodingSelectionPolicyFactory::create(
            fmt::format("seed:1,encodings:{}", std::get<0>(GetParam())),
            /*compressionOptions=*/std::nullopt);
    return serde::detail::encodeTyped<bool>(
        std::span<const bool>{
            reinterpret_cast<const bool*>(values.data()), values.size()},
        buffer,
        [&factory](DataType dataType) {
          return factory.createPolicy(dataType);
        },
        Encoding::Options{},
        /*encodingLayout=*/nullptr,
        /*compressionOptions=*/std::nullopt);
  }
};

// Reads of 0, 63, 64, 65 and 300 rows and the rest, starting and ending on and
// off word boundaries, into poisoned words.
TEST_P(StreamDataBoolsAsBitsTest, readsAcrossWordBoundaries) {
  const auto values = boolPattern(std::get<1>(GetParam()), kRows);
  facebook::nimble::Buffer buffer(*pool_);
  const auto encoded = encodePattern(values, buffer);
  // The encoding's first byte names it: the selection had no other choice.
  ASSERT_EQ(
      static_cast<EncodingType>(encoded[0]),
      toEncodingType(std::get<0>(GetParam())));
  std::vector<BufferPtr> stringBuffers;
  serde::StreamData streamData(stringBuffers, pool_.get());
  streamData.reset(encoded, {.useVarintRowCount = false});
  uint32_t begin = 0;
  for (const uint32_t count : {0u, 63u, 64u, 65u, 300u, kRows - 492u}) {
    SCOPED_TRACE(fmt::format("read [{}, {})", begin, begin + count));
    std::vector<uint64_t> bits(bits::nwords(count) + 1, ~0ULL);
    streamData.decodeBoolsAsBits(count, bits.data());
    for (uint32_t row = 0; row < count; ++row) {
      ASSERT_EQ(bits::isBitSet(bits.data(), row), values[begin + row] != 0)
          << "row " << begin + row;
    }
    begin += count;
  }
  EXPECT_EQ(streamData.remainingRows(), 0);
}

// Bit reads and bool reads interleaved on one stream continue from each
// other's position.
TEST_P(StreamDataBoolsAsBitsTest, interleavedWithDecode) {
  const auto values = boolPattern(std::get<1>(GetParam()), kRows);
  facebook::nimble::Buffer buffer(*pool_);
  const auto encoded = encodePattern(values, buffer);
  std::vector<BufferPtr> stringBuffers;
  serde::StreamData streamData(stringBuffers, pool_.get());
  streamData.reset(encoded, {.useVarintRowCount = false});
  uint32_t begin = 0;
  bool asBits = false;
  for (const uint32_t count : {10u, 70u, 1u, 129u, 64u, 3u, 200u, 523u}) {
    SCOPED_TRACE(
        fmt::format(
            "{} [{}, {})", asBits ? "bits" : "bools", begin, begin + count));
    if (asBits) {
      std::vector<uint64_t> bits(bits::nwords(count) + 1, ~0ULL);
      streamData.decodeBoolsAsBits(count, bits.data());
      for (uint32_t row = 0; row < count; ++row) {
        ASSERT_EQ(bits::isBitSet(bits.data(), row), values[begin + row] != 0)
            << "row " << begin + row;
      }
    } else {
      std::unique_ptr<bool[]> decoded{new bool[count]};
      streamData.decode(decoded.get(), count);
      for (uint32_t row = 0; row < count; ++row) {
        ASSERT_EQ(decoded[row], values[begin + row] != 0)
            << "row " << begin + row;
      }
    }
    begin += count;
    asBits = !asBits;
  }
  EXPECT_EQ(begin, kRows);
  EXPECT_EQ(streamData.remainingRows(), 0);
}

INSTANTIATE_TEST_SUITE_P(
    BoolEncodings,
    StreamDataBoolsAsBitsTest,
    ::testing::Values(
        std::make_tuple("Trivial", BoolPattern::Sparse),
        std::make_tuple("Trivial", BoolPattern::Dense),
        std::make_tuple("Trivial", BoolPattern::Alternating),
        std::make_tuple("SparseBool", BoolPattern::Sparse),
        std::make_tuple("SparseBool", BoolPattern::Dense),
        std::make_tuple("RLE", BoolPattern::Runs),
        std::make_tuple("RLE", BoolPattern::Alternating),
        std::make_tuple("Constant", BoolPattern::AllTrue),
        std::make_tuple("Constant", BoolPattern::AllFalse)),
    [](const auto& info) {
      return fmt::format(
          "{}_{}",
          std::get<0>(info.param),
          boolPatternName(std::get<1>(info.param)));
    });

TEST_F(StreamDataEncodedResetTest, decodeBoolsAsBitsPastEndThrows) {
  std::unique_ptr<bool[]> values{new bool[10]()};
  values[4] = true;
  facebook::nimble::Buffer buffer(*pool_);
  const auto encoded = encodeBools({values.get(), 10}, buffer, nullptr);
  std::vector<BufferPtr> stringBuffers;
  serde::StreamData streamData(stringBuffers, pool_.get());
  streamData.reset(encoded, {.useVarintRowCount = false});
  uint64_t bits = 0;
  streamData.decodeBoolsAsBits(4, &bits);
  NIMBLE_ASSERT_THROW(
      streamData.decodeBoolsAsBits(7, &bits),
      "StreamData::decodeBoolsAsBits past end of segment");
}

class EncodeTypedCompressionTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
  }

  void SetUp() override {
    pool_ = memory::memoryManager()->addLeafPool("encode_typed_compression");
  }

  // Helper to verify leaf compression types in captured encoding layout.
  void verifyLeafCompression(
      const EncodingLayout& layout,
      CompressionType expectedType) {
    if (layout.encodingType() == EncodingType::Trivial ||
        layout.encodingType() == EncodingType::FixedBitWidth) {
      EXPECT_EQ(layout.compressionType(), expectedType);
    }
    for (uint32_t i = 0; i < layout.childrenCount(); ++i) {
      auto child = layout.child(i);
      if (child.has_value()) {
        verifyLeafCompression(child.value(), expectedType);
      }
    }
  }

  std::shared_ptr<memory::MemoryPool> pool_;
};

TEST_F(EncodeTypedCompressionTest, withEncodingLayout) {
  facebook::nimble::Buffer buffer(*pool_);

  ManualEncodingSelectionPolicyFactory factory{
      ManualEncodingSelectionPolicyFactory::defaultEncodingReadFactors(),
      /*compressionOptions=*/std::nullopt};
  auto policyFactory = [&factory](DataType dataType) {
    return factory.createPolicy(dataType);
  };

  std::vector<uint32_t> data(100, 42);
  EncodingLayout layout{
      EncodingType::Trivial, {}, CompressionType::Uncompressed};

  struct TestParam {
    std::optional<CompressionOptions> compressionOptions;
    std::string debugString() const {
      return fmt::format("compress {}", compressionOptions.has_value());
    }
  };
  std::vector<TestParam> testSettings = {
      {std::nullopt},
      {CompressionOptions{}},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    buffer.reset();

    auto encoded = serde::detail::encodeTyped<uint32_t>(
        std::span<const uint32_t>(data),
        buffer,
        policyFactory,
        Encoding::Options{.useVarintRowCount = true},
        &layout,
        testData.compressionOptions);

    // Decode and verify round-trip.
    auto encoding =
        EncodingFactory(Encoding::Options{.useVarintRowCount = true})
            .create(*pool_, encoded, [&](uint32_t totalLength) -> void* {
              return pool_->allocate(totalLength);
            });
    EXPECT_EQ(encoding->encodingType(), EncodingType::Trivial);
    EXPECT_EQ(encoding->rowCount(), data.size());

    std::vector<uint32_t> decoded(data.size());
    encoding->materialize(data.size(), decoded.data());
    EXPECT_EQ(decoded, data);

    // Verify compression type in the encoded output.
    auto capturedLayout =
        EncodingLayoutCapture::capture(encoded, Encoding::Options{});
    if (!testData.compressionOptions.has_value()) {
      verifyLeafCompression(capturedLayout, CompressionType::Uncompressed);
    }
  }
}

// Verify that compressionOptions has no effect when no encoding layout is
// provided (manual policy path). The policy factory's own compression settings
// are used instead.
TEST_F(EncodeTypedCompressionTest, withoutEncodingLayout) {
  facebook::nimble::Buffer buffer(*pool_);

  // Factory with compression disabled.
  ManualEncodingSelectionPolicyFactory noCompressFactory{
      ManualEncodingSelectionPolicyFactory::defaultEncodingReadFactors(),
      /*compressionOptions=*/std::nullopt};
  auto noCompressPolicyFactory = [&noCompressFactory](DataType dataType) {
    return noCompressFactory.createPolicy(dataType);
  };

  std::vector<uint32_t> data(100, 42);

  // Even though compressionOptions is set, it should be ignored because
  // no encoding layout is provided — the factory's own settings are used.
  buffer.reset();
  auto encoded = serde::detail::encodeTyped<uint32_t>(
      std::span<const uint32_t>(data),
      buffer,
      noCompressPolicyFactory,
      Encoding::Options{.useVarintRowCount = true},
      /*encodingLayout=*/nullptr,
      /*compressionOptions=*/CompressionOptions{});

  auto capturedLayout =
      EncodingLayoutCapture::capture(encoded, Encoding::Options{});
  verifyLeafCompression(capturedLayout, CompressionType::Uncompressed);

  // Verify round-trip.
  auto encoding =
      EncodingFactory(Encoding::Options{.useVarintRowCount = true})
          .create(*pool_, encoded, [&](uint32_t totalLength) -> void* {
            return pool_->allocate(totalLength);
          });
  std::vector<uint32_t> decoded(data.size());
  encoding->materialize(data.size(), decoded.data());
  EXPECT_EQ(decoded, data);
}

// Verify that the default SerializerOptions.encodingSelectionPolicyCreator
// creates policies with compression disabled.
TEST_F(EncodeTypedCompressionTest, defaultFactoryNoCompression) {
  SerializerOptions options{};

  auto policy = options.encodingSelectionPolicyCreator(DataType::Uint32);
  auto* typed = dynamic_cast<EncodingSelectionPolicy<uint32_t>*>(policy.get());
  ASSERT_NE(typed, nullptr);

  std::vector<uint32_t> data(1000, 42);
  auto result = typed->select(
      data, Statistics<uint32_t>::create(data), Encoding::Options{});
  auto compressionPolicy = result.compressionPolicyFactory();
  EXPECT_EQ(
      compressionPolicy->config().compressionType,
      CompressionType::Uncompressed);
}
