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
#include <atomic>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <folly/coro/BlockingWait.h>
#include <folly/executors/CPUThreadPoolExecutor.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "velox/common/Casts.h"
#include "velox/common/memory/Memory.h"
#include "velox/common/testutil/TestValue.h"
#include "velox/dwio/nimble/common/Buffer.h"
#include "velox/dwio/nimble/common/ChunkHeader.h"
#include "velox/dwio/nimble/common/NimbleException.h"
#include "velox/dwio/nimble/common/SchemaReader.h"
#include "velox/dwio/nimble/common/Vector.h"
#include "velox/dwio/nimble/common/tests/GTestUtils.h"
#include "velox/dwio/nimble/encodings/SharedDictionaryEncoding.h"
#include "velox/dwio/nimble/encodings/common/EncodingFactory.h"
#include "velox/dwio/nimble/encodings/common/EncodingPrefix.h"
#include "velox/dwio/nimble/encodings/common/EncodingPrimitives.h"
#include "velox/dwio/nimble/encodings/selection/EncodingSelectionPolicy.h"
#include "velox/dwio/nimble/encodings/views/DecodedStringBuffers.h"
#include "velox/dwio/nimble/serializer/StreamReader.h"
#include "velox/dwio/nimble/writer/ChunkedStreamWriter.h"
#include "velox/type/Type.h"
#include "velox/vector/BaseVector.h"
#include "velox/vector/SelectivityVector.h"
#include "velox/vector/tests/utils/VectorMaker.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

namespace facebook::nimble {
namespace {

// Builds ordered, disjoint ranges with randomized gaps and lengths.
std::vector<RowRange> makeRandomRanges(uint32_t rowCount, std::mt19937& rng) {
  std::vector<RowRange> ranges;
  uint32_t row = static_cast<uint32_t>(rng() % std::min<uint32_t>(rowCount, 8));
  while (row < rowCount) {
    const auto maxLength = std::min<uint32_t>(rowCount - row, 16);
    const uint32_t length{1 + static_cast<uint32_t>(rng() % maxLength)};
    const auto end = row + length;
    ranges.emplace_back(row, end);
    row = std::min<uint32_t>(rowCount, end + static_cast<uint32_t>(rng() % 8));
  }
  return ranges;
}

class StreamReaderTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    velox::memory::MemoryManager::testingSetInstance({});
  }

  void SetUp() override {
    pool_ = velox::memory::memoryManager()->addLeafPool("stream_reader_test");
  }

  template <typename T>
  std::string encodeChunk(
      std::span<const T> values,
      EncodingType encodingType,
      CompressionParams compressionParams =
          {.type = CompressionType::Uncompressed},
      const Encoding::Options& encodingOptions = {}) {
    Buffer buffer{*pool_};
    auto policy = std::make_unique<ManualEncodingSelectionPolicy<T>>(
        std::vector<std::pair<EncodingType, float>>{{encodingType, 1.0}},
        CompressionOptions{},
        std::nullopt);
    const auto encoded = EncodingFactory::encode<T>(
        std::move(policy), values, buffer, encodingOptions);
    ChunkedStreamWriter writer{buffer, compressionParams};
    std::string stream;
    for (const auto segment : writer.encode(encoded)) {
      stream.append(segment);
    }
    return stream;
  }

  template <typename T>
  std::string encodeNullableChunk(
      const std::vector<std::optional<T>>& values,
      EncodingType encodingType) {
    std::vector<T> nonNullValues;
    Vector<bool> isNonNull{pool_.get(), values.size()};
    for (size_t i{0}; i < values.size(); ++i) {
      isNonNull[i] = values[i].has_value();
      if (values[i].has_value()) {
        nonNullValues.push_back(*values[i]);
      }
    }

    Buffer buffer{*pool_};
    auto policy = std::make_unique<ManualEncodingSelectionPolicy<T>>(
        std::vector<std::pair<EncodingType, float>>{{encodingType, 1.0}},
        CompressionOptions{},
        std::nullopt);
    const auto encoded = EncodingFactory::encodeNullable<T>(
        std::move(policy), nonNullValues, isNonNull, buffer);
    ChunkedStreamWriter writer{buffer};
    std::string stream;
    for (const auto segment : writer.encode(encoded)) {
      stream.append(segment);
    }
    return stream;
  }

  // Encodes the alphabet indices of the rows of a shared dictionary into one
  // chunk. The alphabet is not part of the chunk.
  template <typename T>
  std::string encodeSharedDictionaryChunk(
      const std::vector<uint32_t>& indices) {
    Buffer buffer{*pool_};
    const ManualEncodingSelectionPolicyFactory factory{
        {{EncodingType::Trivial, 1.0}}, std::nullopt};
    // Every row is in the dictionary, so the encoding stores none of the
    // values.
    const std::vector<T> values(indices.size());
    const auto encoded = SharedDictionaryEncoding<T>::encode(
        velox::checkedPointerCast<EncodingSelectionPolicy<T>>(
            factory.createPolicy(TypeTraits<T>::dataType)),
        SharedDictionaryEncodingInput{.indices = indices},
        values,
        buffer);
    ChunkedStreamWriter writer{buffer};
    std::string stream;
    for (const auto segment : writer.encode(encoded)) {
      stream.append(segment);
    }
    return stream;
  }

  template <typename T>
  std::shared_ptr<const SharedDictionaryAlphabet> makeAlphabet(
      const std::vector<T>& values) {
    Buffer buffer{*pool_};
    auto encoded =
        std::make_shared<const std::string>(SharedDictionaryAlphabet::encode<T>(
            values, std::array{EncodingType::Trivial}, buffer));
    const std::string_view encodedAlphabet{*encoded};
    return SharedDictionaryAlphabet::create(
        encodedAlphabet, std::move(encoded), pool_.get());
  }

  void runRead(
      StreamReader& reader,
      std::span<const std::string_view> streams,
      std::span<const RowRange> ranges,
      velox::vector_size_t outputOffset,
      velox::VectorPtr& output) {
    folly::coro::blockingWait(
        reader.co_read(streams, ranges, outputOffset, /*options=*/{}, output));
  }

  void runRead(
      StreamReader& reader,
      std::span<const RowRange> ranges,
      velox::vector_size_t outputOffset,
      velox::VectorPtr& output) {
    folly::coro::blockingWait(reader.co_read(ranges, outputOffset, output));
  }

  void runRead(
      StreamReader& reader,
      std::span<const RowRange> sourceRanges,
      std::span<const velox::BaseVector::CopyRange> outputRanges,
      velox::VectorPtr& output) {
    folly::coro::blockingWait(
        reader.co_read(sourceRanges, outputRanges, output));
  }

  std::vector<std::optional<std::vector<int64_t>>> readArrays(
      const velox::VectorPtr& output,
      velox::vector_size_t offset,
      velox::vector_size_t count) {
    const auto* arrays = output->as<velox::ArrayVector>();
    NIMBLE_CHECK_NOT_NULL(arrays);
    const auto* elements = arrays->elements()->asFlatVector<int64_t>();
    NIMBLE_CHECK_NOT_NULL(elements);
    std::vector<std::optional<std::vector<int64_t>>> result;
    result.reserve(count);
    for (velox::vector_size_t row{offset}; row < offset + count; ++row) {
      if (arrays->isNullAt(row)) {
        result.emplace_back(std::nullopt);
        continue;
      }
      std::vector<int64_t> values;
      for (velox::vector_size_t i{0}; i < arrays->sizeAt(row); ++i) {
        values.push_back(elements->valueAt(arrays->offsetAt(row) + i));
      }
      result.emplace_back(std::move(values));
    }
    return result;
  }

  // Returns a Row with one FlatMap column, "attributes", with a BIGINT value
  // under each of 'keys'. Its streams, in the layout of co_read(), are the row
  // nulls, the map nulls, then the values and the in-map stream of each key.
  static std::shared_ptr<const RowType> makeFlatMapRowType(
      const std::vector<std::string>& keys) {
    std::vector<std::unique_ptr<StreamDescriptor>> inMapDescriptors;
    std::vector<std::shared_ptr<const Type>> valueTypes;
    for (uint32_t key{0}; key < keys.size(); ++key) {
      inMapDescriptors.push_back(
          std::make_unique<StreamDescriptor>(2 + 2 * key, ScalarKind::Bool));
      valueTypes.push_back(
          std::make_shared<const ScalarType>(
              StreamDescriptor{3 + 2 * key, ScalarKind::Int64}));
    }
    const auto flatMapType = std::make_shared<const FlatMapType>(
        StreamDescriptor{1, ScalarKind::Bool},
        ScalarKind::String,
        keys,
        std::move(inMapDescriptors),
        std::move(valueTypes));
    return std::make_shared<const RowType>(
        StreamDescriptor{0, ScalarKind::Bool},
        std::vector<std::string>{"attributes"},
        std::vector<std::shared_ptr<const Type>>{flatMapType});
  }

  std::vector<std::optional<std::vector<std::pair<std::string, int64_t>>>>
  readMaps(
      const velox::VectorPtr& output,
      velox::vector_size_t offset,
      velox::vector_size_t count) {
    const auto* maps = output->as<velox::MapVector>();
    NIMBLE_CHECK_NOT_NULL(maps);
    const auto* keys = maps->mapKeys()->asFlatVector<velox::StringView>();
    const auto* values = maps->mapValues()->asFlatVector<int64_t>();
    NIMBLE_CHECK_NOT_NULL(keys);
    NIMBLE_CHECK_NOT_NULL(values);
    std::vector<std::optional<std::vector<std::pair<std::string, int64_t>>>>
        result;
    result.reserve(count);
    for (velox::vector_size_t row{offset}; row < offset + count; ++row) {
      if (maps->isNullAt(row)) {
        result.emplace_back(std::nullopt);
        continue;
      }
      std::vector<std::pair<std::string, int64_t>> entries;
      for (velox::vector_size_t i{0}; i < maps->sizeAt(row); ++i) {
        const auto entry = maps->offsetAt(row) + i;
        entries.emplace_back(
            keys->valueAt(entry).str(), values->valueAt(entry));
      }
      result.emplace_back(std::move(entries));
    }
    return result;
  }

  // Same as readMaps(), for maps whose values can be null.
  std::vector<std::optional<
      std::vector<std::pair<std::string, std::optional<int64_t>>>>>
  readMapsWithNullValues(
      const velox::VectorPtr& output,
      velox::vector_size_t offset,
      velox::vector_size_t count) {
    const auto* maps = output->as<velox::MapVector>();
    NIMBLE_CHECK_NOT_NULL(maps);
    const auto* keys = maps->mapKeys()->asFlatVector<velox::StringView>();
    const auto* values = maps->mapValues()->asFlatVector<int64_t>();
    NIMBLE_CHECK_NOT_NULL(keys);
    NIMBLE_CHECK_NOT_NULL(values);
    std::vector<std::optional<
        std::vector<std::pair<std::string, std::optional<int64_t>>>>>
        result;
    result.reserve(count);
    for (velox::vector_size_t row{offset}; row < offset + count; ++row) {
      if (maps->isNullAt(row)) {
        result.emplace_back(std::nullopt);
        continue;
      }
      std::vector<std::pair<std::string, std::optional<int64_t>>> entries;
      for (velox::vector_size_t i{0}; i < maps->sizeAt(row); ++i) {
        const auto entry = maps->offsetAt(row) + i;
        entries.emplace_back(
            keys->valueAt(entry).str(),
            values->isNullAt(entry)
                ? std::nullopt
                : std::optional<int64_t>(values->valueAt(entry)));
      }
      result.emplace_back(std::move(entries));
    }
    return result;
  }

  std::vector<std::optional<int64_t>> readScalars(
      const velox::VectorPtr& output,
      velox::vector_size_t offset,
      velox::vector_size_t count) {
    const auto* values = output->asFlatVector<int64_t>();
    NIMBLE_CHECK_NOT_NULL(values);
    std::vector<std::optional<int64_t>> result;
    result.reserve(count);
    for (velox::vector_size_t row{offset}; row < offset + count; ++row) {
      if (values->isNullAt(row)) {
        result.emplace_back(std::nullopt);
        continue;
      }
      result.emplace_back(values->valueAt(row));
    }
    return result;
  }

  // Returns the values of the BIGINT fields of each struct, or nullopt for a
  // null struct.
  std::vector<std::optional<std::vector<std::optional<int64_t>>>> readStructs(
      const velox::VectorPtr& output,
      velox::vector_size_t offset,
      velox::vector_size_t count) {
    const auto* structs = output->as<velox::RowVector>();
    NIMBLE_CHECK_NOT_NULL(structs);
    std::vector<std::vector<std::optional<int64_t>>> fields;
    fields.reserve(structs->childrenSize());
    for (const auto& child : structs->children()) {
      fields.emplace_back(readScalars(child, offset, count));
    }
    std::vector<std::optional<std::vector<std::optional<int64_t>>>> result;
    result.reserve(count);
    for (velox::vector_size_t row{0}; row < count; ++row) {
      if (structs->isNullAt(offset + row)) {
        result.emplace_back(std::nullopt);
        continue;
      }
      std::vector<std::optional<int64_t>> values;
      values.reserve(fields.size());
      for (const auto& field : fields) {
        values.emplace_back(field[row]);
      }
      result.emplace_back(std::move(values));
    }
    return result;
  }

  std::vector<std::optional<std::vector<std::vector<int64_t>>>>
  readNestedArrays(
      const velox::VectorPtr& output,
      velox::vector_size_t offset,
      velox::vector_size_t count) {
    const auto* outer = output->as<velox::ArrayVector>();
    NIMBLE_CHECK_NOT_NULL(outer);
    const auto* inner = outer->elements()->as<velox::ArrayVector>();
    NIMBLE_CHECK_NOT_NULL(inner);
    const auto* elements = inner->elements()->asFlatVector<int64_t>();
    NIMBLE_CHECK_NOT_NULL(elements);
    std::vector<std::optional<std::vector<std::vector<int64_t>>>> result;
    result.reserve(count);
    for (velox::vector_size_t row{offset}; row < offset + count; ++row) {
      if (outer->isNullAt(row)) {
        result.emplace_back(std::nullopt);
        continue;
      }
      std::vector<std::vector<int64_t>> outerValues;
      for (velox::vector_size_t i{0}; i < outer->sizeAt(row); ++i) {
        const auto innerRow = outer->offsetAt(row) + i;
        std::vector<int64_t> innerValues;
        for (velox::vector_size_t j{0}; j < inner->sizeAt(innerRow); ++j) {
          innerValues.push_back(
              elements->valueAt(inner->offsetAt(innerRow) + j));
        }
        outerValues.emplace_back(std::move(innerValues));
      }
      result.emplace_back(std::move(outerValues));
    }
    return result;
  }

  // Returns each timestamp as a seconds and nanoseconds pair, which prints
  // legibly when a matcher fails.
  std::vector<std::optional<std::pair<int64_t, uint64_t>>> readTimestamps(
      const velox::VectorPtr& output,
      velox::vector_size_t offset,
      velox::vector_size_t count) {
    const auto* timestamps = output->asFlatVector<velox::Timestamp>();
    NIMBLE_CHECK_NOT_NULL(timestamps);
    std::vector<std::optional<std::pair<int64_t, uint64_t>>> result;
    result.reserve(count);
    for (velox::vector_size_t row{offset}; row < offset + count; ++row) {
      if (timestamps->isNullAt(row)) {
        result.emplace_back(std::nullopt);
        continue;
      }
      const auto value = timestamps->valueAt(row);
      result.emplace_back(std::pair{value.getSeconds(), value.getNanos()});
    }
    return result;
  }

  std::shared_ptr<velox::memory::MemoryPool> pool_;
};

TEST_F(StreamReaderTest, decodesSparseRowsFromSingleEncodingChunk) {
  const std::vector<int64_t> values{
      10, 11, 12, 13, 14, 15, 20, 21, 22, 23, 24, 25};
  const auto stream = encodeChunk<int64_t>(values, EncodingType::Trivial);

  velox::BufferPool bufferPool{velox::BufferPool::kDefaultCapacity};
  const auto type = std::make_shared<const ScalarType>(
      StreamDescriptor{0, ScalarKind::Int64});
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  const std::array<std::string_view, 1> streams{stream};
  auto output = velox::BaseVector::create(velox::BIGINT(), 7, pool_.get());
  const std::array<RowRange, 4> ranges{{{1, 3}, {3, 5}, {5, 7}, {10, 11}}};

  folly::coro::blockingWait(reader.co_read(
      streams,
      ranges,
      /*outputOffset=*/0,
      {.bufferPool = &bufferPool},
      output));

  const auto* flat = output->asFlatVector<int64_t>();
  ASSERT_NE(flat, nullptr);
  std::vector<int64_t> actual;
  actual.reserve(output->size());
  for (velox::vector_size_t row{0}; row < output->size(); ++row) {
    actual.push_back(flat->valueAt(row));
  }
  EXPECT_EQ(actual, (std::vector<int64_t>{11, 12, 13, 14, 15, 20, 24}));
}

TEST_F(StreamReaderTest, decodesRowsWithCoroutineApi) {
  const auto stream = encodeChunk<int64_t>(
      std::vector<int64_t>{10, 11, 12}, EncodingType::Trivial);
  const auto type = std::make_shared<const RowType>(
      StreamDescriptor{0, ScalarKind::Bool},
      std::vector<std::string>{"value"},
      std::vector<std::shared_ptr<const Type>>{
          std::make_shared<const ScalarType>(
              StreamDescriptor{1, ScalarKind::Int64}),
      });
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  const std::array<std::string_view, 2> streams{std::string_view{}, stream};
  auto output = velox::BaseVector::create(
      velox::ROW("value", velox::BIGINT()), 2, pool_.get());
  const std::array<RowRange, 1> ranges{{{1, 3}}};

  folly::coro::blockingWait(reader.co_read(
      streams, ranges, /*outputOffset=*/0, /*options=*/{}, output));

  const auto* row = output->as<velox::RowVector>();
  ASSERT_NE(row, nullptr);
  const auto* flat = row->childAt(0)->asFlatVector<int64_t>();
  ASSERT_NE(flat, nullptr);
  EXPECT_EQ(
      (std::vector<int64_t>{flat->valueAt(0), flat->valueAt(1)}),
      (std::vector<int64_t>{11, 12}));
}

// A read without null rows does not allocate nulls for an output without them,
// and clears the null rows that it writes in an output with them.
TEST_F(StreamReaderTest, readsRowsWithoutNullsIntoOutputNulls) {
  const auto stream = encodeChunk<int64_t>(
      std::vector<int64_t>{10, 11, 12}, EncodingType::Trivial);
  const auto type = std::make_shared<const RowType>(
      StreamDescriptor{0, ScalarKind::Bool},
      std::vector<std::string>{"value"},
      std::vector<std::shared_ptr<const Type>>{
          std::make_shared<const ScalarType>(
              StreamDescriptor{1, ScalarKind::Int64}),
      });
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  const std::array<std::string_view, 2> streams{std::string_view{}, stream};
  const std::array<RowRange, 1> ranges{{{1, 3}}};
  const auto expectValues = [](const velox::VectorPtr& output) {
    const auto* flat =
        output->as<velox::RowVector>()->childAt(0)->asFlatVector<int64_t>();
    ASSERT_NE(flat, nullptr);
    EXPECT_EQ(
        (std::vector<int64_t>{flat->valueAt(0), flat->valueAt(1)}),
        (std::vector<int64_t>{11, 12}));
  };

  auto output = velox::BaseVector::create(
      velox::ROW("value", velox::BIGINT()), 2, pool_.get());
  runRead(reader, streams, ranges, /*outputOffset=*/0, output);
  expectValues(output);
  EXPECT_EQ(output->rawNulls(), nullptr);
  EXPECT_EQ(output->as<velox::RowVector>()->childAt(0)->rawNulls(), nullptr);

  auto nullOutput = velox::BaseVector::create(
      velox::ROW("value", velox::BIGINT()), 2, pool_.get());
  auto& child = nullOutput->as<velox::RowVector>()->childAt(0);
  for (velox::vector_size_t row{0}; row < 2; ++row) {
    nullOutput->setNull(row, true);
    child->setNull(row, true);
  }
  runRead(reader, streams, ranges, /*outputOffset=*/0, nullOutput);
  expectValues(nullOutput);
  for (velox::vector_size_t row{0}; row < 2; ++row) {
    EXPECT_FALSE(nullOutput->isNullAt(row));
    EXPECT_FALSE(child->isNullAt(row));
  }
}

DEBUG_ONLY_TEST_F(StreamReaderTest, decodesChildFieldsInParallel) {
  auto lengths = encodeNullableChunk<uint32_t>(
      {2, std::nullopt, 1}, EncodingType::Trivial);
  auto elements = encodeChunk<int64_t>(
      std::array<int64_t, 3>{10, 11, 12}, EncodingType::Trivial);
  const std::string longValue(500, 'a');
  auto strings = encodeChunk<std::string_view>(
      std::vector<std::string_view>(3, longValue),
      EncodingType::Trivial,
      {.type = CompressionType::Zstd, .acceptRatio = 1.0F});
  const auto type = std::make_shared<const RowType>(
      StreamDescriptor{0, ScalarKind::Bool},
      std::vector<std::string>{"numbers", "text"},
      std::vector<std::shared_ptr<const Type>>{
          std::make_shared<const ArrayType>(
              StreamDescriptor{1, ScalarKind::UInt32},
              std::make_shared<const ScalarType>(
                  StreamDescriptor{2, ScalarKind::Int64})),
          std::make_shared<const ScalarType>(
              StreamDescriptor{3, ScalarKind::String}),
      });
  const std::array<std::string_view, 4> streams{
      std::string_view{}, lengths, elements, strings};
  folly::CPUThreadPoolExecutor executor{2};

  velox::common::testutil::TestValue::enable();
  std::atomic_uint32_t parallelFieldReads{0};
  SCOPED_TESTVALUE_SET(
      "facebook::nimble::decodeChildRanges",
      std::function<void(const uint32_t*)>([&](const uint32_t* count) {
        EXPECT_EQ(*count, 2);
        ++parallelFieldReads;
      }));

  {
    StreamReader serialReader{type, pool_.get(), {.decodeExecutor = &executor}};
    velox::VectorPtr output;
    serialReader.setStreams(
        streams, /*streamBufferHolders=*/{}, /*alphabets=*/{}, {});
    folly::coro::blockingWait(serialReader.co_next(3, output));
    EXPECT_EQ(parallelFieldReads, 0);
  }
  parallelFieldReads = 0;
  StreamReader reader{
      type,
      pool_.get(),
      {.decodeExecutor = &executor,
       .maxDecodeParallelism = 4,
       .minStreamsPerDecodeTask = 1}};

  velox::BufferPool bufferPool{velox::BufferPool::kDefaultCapacity};
  std::array<velox::VectorPtr, 2> outputs;
  for (auto& output : outputs) {
    reader.setStreams(
        streams,
        /*streamBufferHolders=*/{},
        /*alphabets=*/{},
        {.bufferPool = &bufferPool});
    folly::coro::blockingWait(reader.co_next(3, output));
    reader.reset();
  }
  EXPECT_EQ(parallelFieldReads, 2);
  EXPECT_EQ(bufferPool.size(), 0);
  lengths.assign(lengths.size(), 'x');
  elements.assign(elements.size(), 'x');
  strings.assign(strings.size(), 'x');
  for (const auto& output : outputs) {
    const auto* row = output->as<velox::RowVector>();
    using NullableArray = std::optional<std::vector<int64_t>>;
    EXPECT_THAT(
        readArrays(row->childAt(0), 0, 3),
        testing::ElementsAre(
            NullableArray{{10, 11}}, std::nullopt, NullableArray{{12}}));
    const auto* text = row->childAt(1)->asFlatVector<velox::StringView>();
    for (velox::vector_size_t i{0}; i < 3; ++i) {
      EXPECT_EQ(text->valueAt(i).str(), longValue);
    }
  }
}

TEST_F(StreamReaderTest, reusesRowOutputAcrossSequentialReads) {
  const std::vector<int64_t> values{10, 11, 12, 13, 14, 15, 16, 17, 18, 19};
  const auto stream = encodeChunk<int64_t>(values, EncodingType::Trivial);
  const auto type = std::make_shared<const RowType>(
      StreamDescriptor{0, ScalarKind::Bool},
      std::vector<std::string>{"value"},
      std::vector<std::shared_ptr<const Type>>{
          std::make_shared<const ScalarType>(
              StreamDescriptor{1, ScalarKind::Int64}),
      });
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  const std::array<std::string_view, 2> streams{std::string_view{}, stream};
  reader.setStreams(
      streams, /*streamBufferHolders=*/{}, /*alphabets=*/{}, /*options=*/{});
  velox::VectorPtr output;
  folly::coro::blockingWait(reader.co_next(3, output));
  ASSERT_NE(output, nullptr);
  EXPECT_THAT(
      readScalars(output->as<velox::RowVector>()->childAt(0), 0, 3),
      testing::ElementsAre(10, 11, 12));
  const auto* rowOutput = output.get();
  const auto* childOutput = output->as<velox::RowVector>()->childAt(0).get();
  const auto* valuesBuffer = childOutput->asFlatVector<int64_t>()->rawValues();

  velox::vector_size_t offset{3};
  for (const uint32_t numRows : {2, 3}) {
    SCOPED_TRACE(numRows);
    folly::coro::blockingWait(reader.co_next(numRows, output));
    EXPECT_EQ(output.get(), rowOutput);
    EXPECT_EQ(output->as<velox::RowVector>()->childAt(0).get(), childOutput);
    EXPECT_EQ(
        output->as<velox::RowVector>()
            ->childAt(0)
            ->asFlatVector<int64_t>()
            ->rawValues(),
        valuesBuffer);
    EXPECT_THAT(
        readScalars(output->as<velox::RowVector>()->childAt(0), 0, numRows),
        testing::ElementsAreArray(
            values.begin() + offset, values.begin() + offset + numRows));
    offset += numRows;
  }

  const auto retainedChild = output->as<velox::RowVector>()->childAt(0);
  folly::coro::blockingWait(reader.co_next(2, output));
  EXPECT_NE(
      output->as<velox::RowVector>()->childAt(0).get(), retainedChild.get());
  EXPECT_THAT(
      readScalars(retainedChild, 0, 3), testing::ElementsAre(15, 16, 17));
  EXPECT_THAT(
      readScalars(output->as<velox::RowVector>()->childAt(0), 0, 2),
      testing::ElementsAre(18, 19));

  const auto* decodedRows = output.get();
  reader.reset();
  NIMBLE_ASSERT_THROW(
      folly::coro::blockingWait(reader.co_next(1, output)),
      "No streams are bound");
  EXPECT_EQ(output.get(), decodedRows);
}

TEST_F(StreamReaderTest, readsScalarAfterResettingOutput) {
  const auto stream = encodeChunk<int64_t>(
      std::vector<int64_t>{10, 11, 12}, EncodingType::Trivial);
  const auto type = std::make_shared<const ScalarType>(
      StreamDescriptor{0, ScalarKind::Int64});
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  const std::array<std::string_view, 1> streams{stream};
  reader.setStreams(
      streams, /*streamBufferHolders=*/{}, /*alphabets=*/{}, /*options=*/{});
  auto output = velox::BaseVector::create(
      velox::ROW("value", velox::BIGINT()), 1, pool_.get());

  output.reset();
  folly::coro::blockingWait(reader.co_next(2, output));

  ASSERT_NE(output, nullptr);
  EXPECT_TRUE(output->type()->equivalent(*velox::BIGINT()));
  EXPECT_THAT(readScalars(output, 0, 2), testing::ElementsAre(10, 11));
}

TEST_F(StreamReaderTest, readsRowAfterResettingOutput) {
  const auto stream = encodeChunk<int64_t>(
      std::vector<int64_t>{10, 11, 12}, EncodingType::Trivial);
  const auto type = std::make_shared<const RowType>(
      StreamDescriptor{0, ScalarKind::Bool},
      std::vector<std::string>{"value"},
      std::vector<std::shared_ptr<const Type>>{
          std::make_shared<const ScalarType>(
              StreamDescriptor{1, ScalarKind::Int64}),
      });
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  const std::array<std::string_view, 2> streams{std::string_view{}, stream};
  const auto outputType = velox::ROW("value", velox::BIGINT());

  for (const bool retainOutput : {false, true}) {
    SCOPED_TRACE(retainOutput);
    auto output = velox::BaseVector::create(
        velox::ROW("value", velox::VARCHAR()), 1, pool_.get());
    output->as<velox::RowVector>()
        ->childAt(0)
        ->asFlatVector<velox::StringView>()
        ->set(0, velox::StringView{"retained"});
    const auto retainedOutput = retainOutput ? output : nullptr;

    reader.setStreams(
        streams, /*streamBufferHolders=*/{}, /*alphabets=*/{}, /*options=*/{});
    output.reset();
    folly::coro::blockingWait(reader.co_next(3, output));

    ASSERT_NE(output, nullptr);
    EXPECT_TRUE(output->type()->equivalent(*outputType));
    EXPECT_THAT(
        readScalars(output->as<velox::RowVector>()->childAt(0), 0, 3),
        testing::ElementsAre(10, 11, 12));
    if (retainedOutput != nullptr) {
      EXPECT_NE(output.get(), retainedOutput.get());
      EXPECT_EQ(
          retainedOutput->as<velox::RowVector>()
              ->childAt(0)
              ->asFlatVector<velox::StringView>()
              ->valueAt(0)
              .str(),
          "retained");
    }
  }
}

TEST_F(StreamReaderTest, decodesMultipleEncodingChunks) {
  const auto stream =
      encodeChunk<int64_t>(
          std::vector<int64_t>{10, 11, 12}, EncodingType::Trivial) +
      encodeChunk<int64_t>(
          std::vector<int64_t>{20, 21, 22}, EncodingType::Trivial);
  const auto type = std::make_shared<const ScalarType>(
      StreamDescriptor{0, ScalarKind::Int64});
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  const std::array<std::string_view, 1> streams{stream};
  auto output = velox::BaseVector::create(velox::BIGINT(), 4, pool_.get());
  const std::array<RowRange, 2> ranges{{{1, 4}, {5, 6}}};

  runRead(reader, streams, ranges, /*outputOffset=*/0, output);

  EXPECT_THAT(readScalars(output, 0, 4), testing::ElementsAre(11, 12, 20, 22));
}

TEST_F(StreamReaderTest, decodesMultipleNullableEncodingChunks) {
  const auto stream =
      encodeNullableChunk<std::string_view>(
          {"alpha", std::nullopt, "gamma"}, EncodingType::Trivial) +
      encodeNullableChunk<std::string_view>(
          {std::nullopt, "epsilon", "zeta"}, EncodingType::Trivial);
  const auto type = std::make_shared<const ScalarType>(
      StreamDescriptor{0, ScalarKind::String});
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  const std::array<std::string_view, 1> streams{stream};
  auto output = velox::BaseVector::create(velox::VARCHAR(), 5, pool_.get());
  const std::array<RowRange, 2> ranges{{{0, 2}, {3, 6}}};

  runRead(reader, streams, ranges, /*outputOffset=*/0, output);

  const auto* flat = output->asFlatVector<velox::StringView>();
  ASSERT_NE(flat, nullptr);
  std::vector<std::optional<std::string>> actual;
  for (velox::vector_size_t row{0}; row < output->size(); ++row) {
    actual.push_back(
        flat->isNullAt(row) ? std::nullopt
                            : std::optional<std::string>{flat->valueAt(row)});
  }
  EXPECT_THAT(
      actual,
      testing::ElementsAre(
          "alpha", std::nullopt, std::nullopt, "epsilon", "zeta"));
}

// Ranges that fill consecutive output rows decode in place at their output
// offset, with their nulls, and leave the other output rows as they are.
TEST_F(StreamReaderTest, readsDenseScalarRangesInPlace) {
  const auto stream = encodeNullableChunk<int64_t>(
      {10, std::nullopt, 12, 13, std::nullopt, 15}, EncodingType::Trivial);
  const auto type = std::make_shared<const ScalarType>(
      StreamDescriptor{0, ScalarKind::Int64});
  const std::array<std::string_view, 1> streams{stream};

  struct TestParam {
    std::vector<RowRange> ranges;
    velox::vector_size_t outputOffset;
    std::vector<std::optional<int64_t>> expected;

    std::string debugString() const {
      return fmt::format(
          "ranges {}, outputOffset {}", ranges.size(), outputOffset);
    }
  };
  const std::vector<TestParam> testSettings{
      {{{0, 2}}, 0, {10, std::nullopt, -1, -1, -1, -1, -1}},
      {{{2, 4}}, 3, {-1, -1, -1, 12, 13, -1, -1}},
      {{{1, 3}, {4, 6}}, 2, {-1, -1, std::nullopt, 12, std::nullopt, 15, -1}},
      {{{2, 4}}, 5, {-1, -1, -1, -1, -1, 12, 13}},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    StreamReader reader{type, pool_.get(), /*options=*/{}};
    auto output = velox::BaseVector::create(velox::BIGINT(), 7, pool_.get());
    auto* flat = output->asFlatVector<int64_t>();
    for (velox::vector_size_t row{0}; row < output->size(); ++row) {
      flat->set(row, -1);
    }

    runRead(reader, streams, testData.ranges, testData.outputOffset, output);

    std::vector<std::optional<int64_t>> actual;
    for (velox::vector_size_t row{0}; row < output->size(); ++row) {
      actual.push_back(
          flat->isNullAt(row) ? std::nullopt
                              : std::optional<int64_t>{flat->valueAt(row)});
    }
    EXPECT_THAT(actual, testing::ElementsAreArray(testData.expected));
  }
}

TEST_F(StreamReaderTest, decodesMultipleCompressedEncodingChunks) {
  // Encodes 256 copies of 'value' into one Zstd chunk.
  const auto encodeCompressedChunk = [&](const std::string& value) {
    auto chunk = encodeChunk<std::string_view>(
        std::vector<std::string_view>(256, value),
        EncodingType::Trivial,
        CompressionParams{
            .type = CompressionType::Zstd,
            .acceptRatio = 1.0F,
        });
    const char* position = chunk.data();
    EXPECT_EQ(readChunkHeader(position).compressionType, CompressionType::Zstd);
    return chunk;
  };
  const std::string firstValue(500, 'a');
  const std::string secondValue(500, 'b');
  const std::string thirdValue(500, 'c');
  const std::string fourthValue(500, 'd');
  const auto firstStream =
      encodeCompressedChunk(firstValue) + encodeCompressedChunk(secondValue);
  const auto secondStream =
      encodeCompressedChunk(thirdValue) + encodeCompressedChunk(fourthValue);
  const auto type = std::make_shared<const RowType>(
      StreamDescriptor{0, ScalarKind::Bool},
      std::vector<std::string>{"first", "second"},
      std::vector<std::shared_ptr<const Type>>{
          std::make_shared<const ScalarType>(
              StreamDescriptor{1, ScalarKind::String}),
          std::make_shared<const ScalarType>(
              StreamDescriptor{2, ScalarKind::String}),
      });
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  const std::array<std::string_view, 3> streams{
      std::string_view{}, firstStream, secondStream};
  auto output = velox::BaseVector::create(
      velox::ROW({"first", "second"}, velox::VARCHAR()), 4, pool_.get());

  // The second range reads the end of each stream's first chunk and the start
  // of its second, so the decompressed chunks of both streams must be alive at
  // once.
  const std::array<RowRange, 3> ranges{{{7, 8}, {255, 257}, {400, 401}}};

  runRead(reader, streams, ranges, /*outputOffset=*/0, output);

  const auto readStrings = [](const velox::VectorPtr& vector) {
    const auto* flat = vector->asFlatVector<velox::StringView>();
    NIMBLE_CHECK_NOT_NULL(flat);
    std::vector<std::string> values;
    for (velox::vector_size_t row{0}; row < vector->size(); ++row) {
      values.push_back(flat->valueAt(row).str());
    }
    return values;
  };
  const auto* row = output->as<velox::RowVector>();
  ASSERT_NE(row, nullptr);
  EXPECT_THAT(
      readStrings(row->childAt(0)),
      testing::ElementsAre(firstValue, firstValue, secondValue, secondValue));
  EXPECT_THAT(
      readStrings(row->childAt(1)),
      testing::ElementsAre(thirdValue, thirdValue, fourthValue, fourthValue));
}

TEST_F(StreamReaderTest, rejectsInvalidChunkHeaders) {
  const auto chunk = encodeChunk<int64_t>(
      std::vector<int64_t>{10, 11, 12}, EncodingType::Trivial);
  const auto type = std::make_shared<const ScalarType>(
      StreamDescriptor{0, ScalarKind::Int64});
  StreamReader reader{type, pool_.get(), /*options=*/{}};

  {
    const auto stream = chunk + chunk.substr(0, kChunkHeaderSize - 1);
    const std::array<std::string_view, 1> streams{stream};
    NIMBLE_ASSERT_FILE_THROW(
        reader.setStreams(
            streams,
            /*streamBufferHolders=*/{},
            /*alphabets=*/{},
            /*options=*/{}),
        "Truncated chunk header in stream");
  }

  {
    const auto stream = chunk.substr(0, chunk.size() - 1);
    const std::array<std::string_view, 1> streams{stream};
    NIMBLE_ASSERT_FILE_THROW(
        reader.setStreams(
            streams,
            /*streamBufferHolders=*/{},
            /*alphabets=*/{},
            /*options=*/{}),
        "Chunk data exceeds stream boundary");
  }

  {
    auto stream = chunk;
    char* header = stream.data();
    writeChunkHeader(
        static_cast<uint32_t>(stream.size() - kChunkHeaderSize),
        CompressionType::OpenZL,
        header);
    const std::array<std::string_view, 1> streams{stream};
    NIMBLE_ASSERT_FILE_THROW(
        reader.setStreams(
            streams,
            /*streamBufferHolders=*/{},
            /*alphabets=*/{},
            /*options=*/{}),
        "Unsupported chunk compression type");
  }
}

TEST_F(StreamReaderTest, readsSequentialRowsAcrossEncodingChunks) {
  {
    const auto stream =
        encodeChunk<int64_t>(
            std::vector<int64_t>{10, 11, 12}, EncodingType::Trivial) +
        encodeChunk<int64_t>(
            std::vector<int64_t>{20, 21}, EncodingType::Trivial);
    const auto type = std::make_shared<const ScalarType>(
        StreamDescriptor{0, ScalarKind::Int64});
    StreamReader reader{type, pool_.get(), /*options=*/{}};
    const std::array<std::string_view, 1> streams{stream};
    reader.setStreams(
        streams, /*streamBufferHolders=*/{}, /*alphabets=*/{}, /*options=*/{});
    velox::VectorPtr output;

    folly::coro::blockingWait(reader.co_skip(1));
    folly::coro::blockingWait(reader.co_next(3, output));

    ASSERT_NE(output, nullptr);
    EXPECT_THAT(readScalars(output, 0, 3), testing::ElementsAre(11, 12, 20));
  }

  // The null row makes the row reader scatter the child's values, and the
  // child's scattered read crosses the child's chunk boundary.
  {
    const auto presence = encodeChunk<bool>(
        std::array<bool, 5>{true, false, true, true, true},
        EncodingType::Trivial);
    const auto values =
        encodeChunk<int64_t>(
            std::array<int64_t, 2>{10, 12}, EncodingType::Trivial) +
        encodeChunk<int64_t>(
            std::array<int64_t, 2>{13, 14}, EncodingType::Trivial);
    const auto type = std::make_shared<const RowType>(
        StreamDescriptor{0, ScalarKind::Bool},
        std::vector<std::string>{"value"},
        std::vector<std::shared_ptr<const Type>>{
            std::make_shared<const ScalarType>(
                StreamDescriptor{1, ScalarKind::Int64}),
        });
    StreamReader reader{type, pool_.get(), /*options=*/{}};
    const std::array<std::string_view, 2> streams{presence, values};
    reader.setStreams(
        streams, /*streamBufferHolders=*/{}, /*alphabets=*/{}, /*options=*/{});
    velox::VectorPtr output;

    folly::coro::blockingWait(reader.co_skip(1));
    folly::coro::blockingWait(reader.co_next(4, output));

    ASSERT_NE(output, nullptr);
    const auto* row = output->as<velox::RowVector>();
    ASSERT_NE(row, nullptr);
    EXPECT_TRUE(row->isNullAt(0));
    EXPECT_THAT(
        readScalars(row->childAt(0), 1, 3), testing::ElementsAre(12, 13, 14));
  }
}

TEST_F(StreamReaderTest, rebindsStreamsWithDifferentChunkCounts) {
  const auto oneChunk = encodeChunk<int64_t>(
      std::vector<int64_t>{10, 11, 12}, EncodingType::Trivial);
  const auto threeChunks =
      encodeChunk<int64_t>(std::vector<int64_t>{20}, EncodingType::Trivial) +
      encodeChunk<int64_t>(
          std::vector<int64_t>{21, 22}, EncodingType::Trivial) +
      encodeChunk<int64_t>(std::vector<int64_t>{23}, EncodingType::Trivial);
  const auto type = std::make_shared<const ScalarType>(
      StreamDescriptor{0, ScalarKind::Int64});
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  auto output = velox::BaseVector::create(velox::BIGINT(), 4, pool_.get());

  // Every stripe has the same presence pattern, so each stripe after the first
  // rebinds the cached reader's decoder.
  const std::array<std::string_view, 1> oneChunkStreams{oneChunk};
  reader.setStreams(
      oneChunkStreams,
      /*streamBufferHolders=*/{},
      /*alphabets=*/{},
      /*options=*/{});
  runRead(
      reader,
      std::array<RowRange, 1>{{{0, 3}}},
      /*outputOffset=*/0,
      output);
  EXPECT_THAT(readScalars(output, 0, 3), testing::ElementsAre(10, 11, 12));

  const std::array<std::string_view, 1> threeChunkStreams{threeChunks};
  reader.setStreams(
      threeChunkStreams,
      /*streamBufferHolders=*/{},
      /*alphabets=*/{},
      /*options=*/{});
  runRead(
      reader,
      std::array<RowRange, 1>{{{0, 4}}},
      /*outputOffset=*/0,
      output);
  EXPECT_THAT(readScalars(output, 0, 4), testing::ElementsAre(20, 21, 22, 23));

  reader.setStreams(
      oneChunkStreams,
      /*streamBufferHolders=*/{},
      /*alphabets=*/{},
      /*options=*/{});
  runRead(
      reader,
      std::array<RowRange, 1>{{{1, 3}}},
      /*outputOffset=*/0,
      output);
  EXPECT_THAT(readScalars(output, 0, 2), testing::ElementsAre(11, 12));
}

TEST_F(StreamReaderTest, rebindsStreamsWithEncodingOptionsOfEachStripe) {
  const Encoding::Options varintOptions{.useVarintRowCount = true};
  const auto varintChunk = encodeChunk<int64_t>(
      std::vector<int64_t>{10, 11, 12},
      EncodingType::Trivial,
      {.type = CompressionType::Uncompressed},
      varintOptions);
  const auto fixedChunk = encodeChunk<int64_t>(
      std::vector<int64_t>{20, 21, 22}, EncodingType::Trivial);
  const auto type = std::make_shared<const ScalarType>(
      StreamDescriptor{0, ScalarKind::Int64});
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  auto output = velox::BaseVector::create(velox::BIGINT(), 3, pool_.get());

  // Every stripe has the same presence pattern, so each stripe after the first
  // rebinds the cached reader's decoder. Its views must read the row count of
  // each stripe with the options that bind the stripe.
  const std::array<std::string_view, 1> varintStreams{varintChunk};
  const std::array<std::string_view, 1> fixedStreams{fixedChunk};
  reader.setStreams(
      varintStreams,
      /*streamBufferHolders=*/{},
      /*alphabets=*/{},
      varintOptions);
  runRead(
      reader,
      std::array<RowRange, 1>{{{0, 3}}},
      /*outputOffset=*/0,
      output);
  EXPECT_THAT(readScalars(output, 0, 3), testing::ElementsAre(10, 11, 12));

  reader.setStreams(
      fixedStreams,
      /*streamBufferHolders=*/{},
      /*alphabets=*/{},
      /*options=*/{});
  runRead(
      reader,
      std::array<RowRange, 1>{{{0, 3}}},
      /*outputOffset=*/0,
      output);
  EXPECT_THAT(readScalars(output, 0, 3), testing::ElementsAre(20, 21, 22));

  reader.setStreams(
      varintStreams,
      /*streamBufferHolders=*/{},
      /*alphabets=*/{},
      varintOptions);
  runRead(
      reader,
      std::array<RowRange, 1>{{{1, 3}}},
      /*outputOffset=*/0,
      output);
  EXPECT_THAT(readScalars(output, 0, 2), testing::ElementsAre(11, 12));
}

TEST_F(StreamReaderTest, rebindsStreamsWithBufferPoolOfEachStripe) {
  const auto presence = encodeChunk<bool>(
      std::array<bool, 4>{true, false, true, true}, EncodingType::Trivial);
  const auto values = encodeChunk<int64_t>(
      std::array<int64_t, 3>{10, 12, 13}, EncodingType::Trivial);
  const auto type = std::make_shared<const RowType>(
      StreamDescriptor{0, ScalarKind::Bool},
      std::vector<std::string>{"value"},
      std::vector<std::shared_ptr<const Type>>{
          std::make_shared<const ScalarType>(
              StreamDescriptor{1, ScalarKind::Int64}),
      });
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  const std::array<std::string_view, 2> streams{presence, values};
  velox::VectorPtr output;
  velox::BufferPool firstPool{velox::BufferPool::kDefaultCapacity};
  velox::BufferPool secondPool{velox::BufferPool::kDefaultCapacity};

  // The null row makes the decoder of the values scatter them, so it decodes
  // them into scratch buffers from the pool of the binding first. Both stripes
  // have the same presence pattern, so the second rebinds the decoders of the
  // first, which must then use the pool of the second.
  reader.setStreams(
      streams,
      /*streamBufferHolders=*/{},
      /*alphabets=*/{},
      {.bufferPool = &firstPool});
  folly::coro::blockingWait(reader.co_next(4, output));
  reader.reset();
  const auto numScratchBuffers = firstPool.size();
  ASSERT_GT(numScratchBuffers, 0);

  reader.setStreams(
      streams,
      /*streamBufferHolders=*/{},
      /*alphabets=*/{},
      {.bufferPool = &secondPool});
  folly::coro::blockingWait(reader.co_next(4, output));
  reader.reset();
  EXPECT_EQ(secondPool.size(), numScratchBuffers);
  EXPECT_EQ(firstPool.size(), numScratchBuffers);
}

TEST_F(StreamReaderTest, readsSharedDictionaryStreamsWithTheirAlphabets) {
  // The descriptor offsets differ from the indices of the streams, which key
  // the alphabets.
  const auto type = std::make_shared<const RowType>(
      StreamDescriptor{4, ScalarKind::Bool},
      std::vector<std::string>{"id", "name"},
      std::vector<std::shared_ptr<const Type>>{
          std::make_shared<const ScalarType>(
              StreamDescriptor{6, ScalarKind::Int64}),
          std::make_shared<const ScalarType>(
              StreamDescriptor{9, ScalarKind::String}),
      });
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  const auto outputType =
      velox::ROW({{"id", velox::BIGINT()}, {"name", velox::VARCHAR()}});
  const auto readStripe = [&](std::span<const std::string_view> streams,
                              StreamReader::SharedDictionaryAlphabets alphabets,
                              std::span<const RowRange> ranges,
                              velox::vector_size_t numRows) {
    auto output = velox::BaseVector::create(outputType, numRows, pool_.get());
    reader.setStreams(
        streams, /*streamBufferHolders=*/{}, alphabets, /*options=*/{});
    // The map holds the only other references to the alphabets, so the read
    // checks that the views of the binding keep the alphabets they use.
    alphabets.clear();
    runRead(reader, ranges, /*outputOffset=*/0, output);
    reader.reset();
    const auto* row = output->as<velox::RowVector>();
    NIMBLE_CHECK_NOT_NULL(row);
    std::vector<std::pair<int64_t, std::string>> rows;
    for (velox::vector_size_t i{0}; i < numRows; ++i) {
      rows.emplace_back(
          row->childAt(0)->asFlatVector<int64_t>()->valueAt(i),
          row->childAt(1)->asFlatVector<velox::StringView>()->valueAt(i).str());
    }
    return std::pair{std::move(output), std::move(rows)};
  };

  // Names longer than an inline StringView check that the output holds the
  // buffers of the strings and not only views into the alphabet.
  const auto firstIds = encodeSharedDictionaryChunk<int64_t>({0, 2, 1, 2});
  const auto firstNames =
      encodeSharedDictionaryChunk<std::string_view>({1, 0, 1, 2});
  const std::array<std::string_view, 3> firstStreams{
      std::string_view{}, firstIds, firstNames};
  auto [firstOutput, firstRows] = readStripe(
      firstStreams,
      {
          {1, makeAlphabet<int64_t>({100, 200, 300})},
          {2,
           makeAlphabet<std::string_view>({
               "first_name_of_alphabet",
               "second_name_of_alphabet",
               "third_name_of_alphabet",
           })},
      },
      std::array<RowRange, 2>{{{1, 2}, {3, 4}}},
      2);
  EXPECT_THAT(
      firstRows,
      testing::ElementsAre(
          std::pair<int64_t, std::string>{300, "first_name_of_alphabet"},
          std::pair<int64_t, std::string>{300, "third_name_of_alphabet"}));

  // A stripe dictionary differs from stripe to stripe, and a stream can use a
  // shared dictionary in one stripe and its own encoding in another. The
  // second stripe has the same presence pattern, so it rebinds the decoders of
  // the first, which must take the alphabets of the second binding. The names
  // of the second stripe are not dictionary encoded, so their alphabet is
  // ignored.
  const auto secondIds = encodeSharedDictionaryChunk<int64_t>({2, 2, 0, 1});
  const auto secondNames = encodeChunk<std::string_view>(
      std::vector<std::string_view>{"p", "q", "r", "s"}, EncodingType::Trivial);
  const std::array<std::string_view, 3> secondStreams{
      std::string_view{}, secondIds, secondNames};
  const auto [_, secondRows] = readStripe(
      secondStreams,
      {
          {1, makeAlphabet<int64_t>({7, 8, 9})},
          {2, makeAlphabet<std::string_view>({"unused"})},
      },
      std::array<RowRange, 1>{{{0, 4}}},
      4);
  EXPECT_THAT(
      secondRows,
      testing::ElementsAre(
          std::pair<int64_t, std::string>{9, "p"},
          std::pair<int64_t, std::string>{9, "q"},
          std::pair<int64_t, std::string>{7, "r"},
          std::pair<int64_t, std::string>{8, "s"}));

  // The reader released the views of the first stripe, and with them its
  // alphabets, so the output of the first stripe holds its strings on its own.
  const auto* firstNamesOutput = firstOutput->as<velox::RowVector>()
                                     ->childAt(1)
                                     ->asFlatVector<velox::StringView>();
  EXPECT_EQ(firstNamesOutput->valueAt(1).str(), "third_name_of_alphabet");
}

TEST_F(StreamReaderTest, rejectsAlphabetsFromBothMapAndOptions) {
  const auto type = std::make_shared<const RowType>(
      StreamDescriptor{0, ScalarKind::Bool},
      std::vector<std::string>{"mapped", "unmapped"},
      std::vector<std::shared_ptr<const Type>>{
          std::make_shared<const ScalarType>(
              StreamDescriptor{1, ScalarKind::Int64}),
          std::make_shared<const ScalarType>(
              StreamDescriptor{2, ScalarKind::Int64}),
      });
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  const auto mapped = encodeSharedDictionaryChunk<int64_t>({0, 1});
  const auto unmapped = encodeSharedDictionaryChunk<int64_t>({1, 0});
  const std::array<std::string_view, 3> streams{
      std::string_view{}, mapped, unmapped};

  {
    NIMBLE_ASSERT_USER_THROW(
        reader.setStreams(
            streams,
            /*streamBufferHolders=*/{},
            {{1, makeAlphabet<int64_t>({10, 20})}},
            {.sharedDictionaryAlphabet = makeAlphabet<int64_t>({30, 40})}),
        "Shared dictionary alphabets must come from the map or the options, not both");
  }

  // The mapped stream binds first, so the unmapped stream checks that the
  // alphabet of the mapped stream does not stay in the options of the binding.
  {
    NIMBLE_ASSERT_USER_THROW(
        reader.setStreams(
            streams,
            /*streamBufferHolders=*/{},
            {{1, makeAlphabet<int64_t>({10, 20})}},
            /*options=*/{}),
        "Shared dictionary encoding requires an alphabet.");
  }
}

TEST_F(StreamReaderTest, decodesCompressedStreamChunk) {
  const std::string value(500, 'x');
  const std::vector<std::string_view> values(256, value);
  const auto stream = encodeChunk<std::string_view>(
      values,
      EncodingType::Trivial,
      CompressionParams{
          .type = CompressionType::Zstd,
          .acceptRatio = 1.0F,
      });
  const char* position = stream.data();
  EXPECT_EQ(readChunkHeader(position).compressionType, CompressionType::Zstd);

  const auto type = std::make_shared<const ScalarType>(
      StreamDescriptor{0, ScalarKind::String});
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  const std::array<std::string_view, 1> streams{stream};
  auto output = velox::BaseVector::create(velox::VARCHAR(), 2, pool_.get());
  const std::array<RowRange, 2> ranges{{{7, 8}, {200, 201}}};

  runRead(reader, streams, ranges, /*outputOffset=*/0, output);

  const auto* flat = output->asFlatVector<velox::StringView>();
  ASSERT_NE(flat, nullptr);
  const std::vector<std::string> actual{
      flat->valueAt(0).str(), flat->valueAt(1).str()};
  EXPECT_EQ(actual, (std::vector<std::string>{value, value}));
}

TEST_F(StreamReaderTest, rejectsOverlappingSourceRanges) {
  const auto stream = encodeChunk<int64_t>(
      std::vector<int64_t>{10, 11, 12, 13, 20, 21, 22, 23},
      EncodingType::Trivial);
  const auto type = std::make_shared<const ScalarType>(
      StreamDescriptor{0, ScalarKind::Int64});
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  const std::array<std::string_view, 1> streams{stream};
  auto output = velox::BaseVector::create(velox::BIGINT(), 7, pool_.get());
  const std::array<RowRange, 2> ranges{{{1, 6}, {3, 5}}};

  NIMBLE_ASSERT_THROW(
      runRead(reader, streams, ranges, /*outputOffset=*/0, output),
      "Read ranges must be ordered and disjoint");
}

TEST_F(StreamReaderTest, rejectsUnorderedSourceRanges) {
  const auto stream = encodeChunk<int64_t>(
      std::vector<int64_t>{10, 11, 12, 13}, EncodingType::Trivial);
  const auto type = std::make_shared<const ScalarType>(
      StreamDescriptor{0, ScalarKind::Int64});
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  const std::array<std::string_view, 1> streams{stream};
  auto output = velox::BaseVector::create(velox::BIGINT(), 2, pool_.get());
  const std::array<RowRange, 2> ranges{{{2, 3}, {0, 1}}};

  NIMBLE_ASSERT_THROW(
      runRead(reader, streams, ranges, /*outputOffset=*/0, output),
      "Read ranges must be ordered and disjoint");
}

TEST_F(StreamReaderTest, rejectsOutputOverflow) {
  const auto stream = encodeChunk<int64_t>(
      std::vector<int64_t>{10, 11, 12}, EncodingType::Trivial);
  const auto type = std::make_shared<const ScalarType>(
      StreamDescriptor{0, ScalarKind::Int64});
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  const std::array<std::string_view, 1> streams{stream};
  auto output = velox::BaseVector::create(velox::BIGINT(), 2, pool_.get());
  const std::array<RowRange, 1> ranges{{{0, 2}}};

  NIMBLE_ASSERT_THROW(
      runRead(reader, streams, ranges, /*outputOffset=*/1, output),
      "Read rows exceed the output vector");
}

TEST_F(StreamReaderTest, rejectsNegativeOutputOffset) {
  const auto stream = encodeChunk<int64_t>(
      std::vector<int64_t>{10, 11, 12}, EncodingType::Trivial);
  const auto type = std::make_shared<const ScalarType>(
      StreamDescriptor{0, ScalarKind::Int64});
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  const std::array<std::string_view, 1> streams{stream};
  auto output = velox::BaseVector::create(velox::BIGINT(), 1, pool_.get());
  const std::array<RowRange, 1> ranges{{{0, 1}}};

  NIMBLE_ASSERT_THROW(
      runRead(reader, streams, ranges, /*outputOffset=*/-1, output),
      "Output offset must be non-negative");
}

// Each output range holds the rows of the source range at its index, in source
// order, within the output and apart from the other output ranges. Each range
// is {sourceIndex, targetIndex, count}.
TEST_F(StreamReaderTest, rejectsInvalidOutputRanges) {
  const auto stream = encodeChunk<int64_t>(
      std::vector<int64_t>{10, 11, 12, 13}, EncodingType::Trivial);
  const auto type = std::make_shared<const ScalarType>(
      StreamDescriptor{0, ScalarKind::Int64});
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  const std::array<std::string_view, 1> streams{stream};
  reader.setStreams(
      streams, /*streamBufferHolders=*/{}, /*alphabets=*/{}, /*options=*/{});
  auto output = velox::BaseVector::create(velox::BIGINT(), 4, pool_.get());
  const std::array<RowRange, 2> sourceRanges{{{0, 2}, {3, 4}}};
  using OutputRanges = std::vector<velox::BaseVector::CopyRange>;

  {
    const OutputRanges outputRanges{{0, 0, 3}};
    NIMBLE_ASSERT_THROW(
        runRead(reader, sourceRanges, outputRanges, output),
        "Output ranges must pair with the source ranges");
  }
  {
    const OutputRanges outputRanges{{0, 0, 1}, {1, 2, 2}};
    NIMBLE_ASSERT_THROW(
        runRead(reader, sourceRanges, outputRanges, output),
        "Output range must hold the rows of its source range");
  }
  {
    const OutputRanges outputRanges{{0, 0, 2}, {1, 2, 1}};
    NIMBLE_ASSERT_THROW(
        runRead(reader, sourceRanges, outputRanges, output),
        "Output ranges must take the decoded rows in source order");
  }
  {
    const OutputRanges outputRanges{{0, -1, 2}, {2, 2, 1}};
    NIMBLE_ASSERT_THROW(
        runRead(reader, sourceRanges, outputRanges, output),
        "Output range target must be non-negative");
  }
  {
    const OutputRanges outputRanges{{0, 0, 2}, {2, 4, 1}};
    NIMBLE_ASSERT_THROW(
        runRead(reader, sourceRanges, outputRanges, output),
        "Read rows exceed the output vector");
  }
  {
    const OutputRanges outputRanges{{0, 0, 2}, {2, 1, 1}};
    NIMBLE_ASSERT_THROW(
        runRead(reader, sourceRanges, outputRanges, output),
        "Output ranges must not overlap");
  }
  {
    // Targets out of order overlap once sorted: rows [0, 2) and [1, 2).
    const std::array<RowRange, 3> splitSourceRanges{{{0, 1}, {1, 3}, {3, 4}}};
    const OutputRanges outputRanges{{0, 3, 1}, {1, 0, 2}, {3, 1, 1}};
    NIMBLE_ASSERT_THROW(
        runRead(reader, splitSourceRanges, outputRanges, output),
        "Output ranges must not overlap");
  }
  {
    const std::array<RowRange, 2> unorderedSourceRanges{{{3, 4}, {0, 2}}};
    const OutputRanges outputRanges{{0, 0, 1}, {1, 1, 2}};
    NIMBLE_ASSERT_THROW(
        runRead(reader, unorderedSourceRanges, outputRanges, output),
        "Read ranges must be ordered and disjoint");
  }
  {
    auto stringOutput =
        velox::BaseVector::create(velox::VARCHAR(), 4, pool_.get());
    const OutputRanges outputRanges{{0, 0, 2}, {2, 2, 1}};
    NIMBLE_ASSERT_THROW(
        runRead(reader, sourceRanges, outputRanges, stringOutput),
        "Output type does not match the projected schema");
  }
}

TEST_F(StreamReaderTest, readsSelectedBooleans) {
  const std::array<bool, 6> values{false, true, false, true, true, false};
  const auto stream = encodeChunk<bool>(values, EncodingType::Trivial);
  const auto type =
      std::make_shared<const ScalarType>(StreamDescriptor{0, ScalarKind::Bool});
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  const std::array<std::string_view, 1> streams{stream};
  auto output = velox::BaseVector::create(velox::BOOLEAN(), 4, pool_.get());
  const std::array<RowRange, 2> ranges{{{1, 3}, {4, 6}}};

  runRead(reader, streams, ranges, /*outputOffset=*/0, output);

  const auto* flat = output->asFlatVector<bool>();
  ASSERT_NE(flat, nullptr);
  const std::vector<bool> actual{
      flat->valueAt(0),
      flat->valueAt(1),
      flat->valueAt(2),
      flat->valueAt(3),
  };
  EXPECT_EQ(actual, (std::vector<bool>{true, false, true, false}));
}

TEST_F(StreamReaderTest, rejectsEmptyRanges) {
  const auto stream = encodeChunk<int64_t>(
      std::vector<int64_t>{10, 11, 12}, EncodingType::Trivial);
  const auto type = std::make_shared<const ScalarType>(
      StreamDescriptor{0, ScalarKind::Int64});
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  const std::array<std::string_view, 1> streams{stream};
  auto output = velox::BaseVector::create(velox::BIGINT(), 1, pool_.get());

  NIMBLE_ASSERT_THROW(
      runRead(reader, streams, {}, /*outputOffset=*/0, output),
      "Read ranges must not be empty");
}

TEST_F(StreamReaderTest, rejectsEmptySourceRange) {
  const auto stream = encodeChunk<int64_t>(
      std::vector<int64_t>{10, 11, 12}, EncodingType::Trivial);
  const auto type = std::make_shared<const ScalarType>(
      StreamDescriptor{0, ScalarKind::Int64});
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  const std::array<std::string_view, 1> streams{stream};
  auto output = velox::BaseVector::create(velox::BIGINT(), 1, pool_.get());
  const std::array<RowRange, 1> ranges{{{0, 0}}};

  NIMBLE_ASSERT_THROW(
      runRead(reader, streams, ranges, /*outputOffset=*/0, output),
      "Read range must not be empty");
}

TEST_F(StreamReaderTest, rejectsUnsupportedEncodingViews) {
  const auto type = std::make_shared<const ScalarType>(
      StreamDescriptor{0, ScalarKind::Int64});
  // The encoding prefix alone selects the unsupported encoding.
  std::string encoded(EncodingPrefix::kFixedPrefixSize, 0);
  char* pos = encoded.data();
  encoding::writeChar(static_cast<char>(EncodingType::Delta), pos);
  encoding::writeChar(static_cast<char>(DataType::Int64), pos);
  encoding::writeUint32(/*value=*/3, pos);
  Buffer buffer{*pool_};
  ChunkedStreamWriter writer{
      buffer, CompressionParams{.type = CompressionType::Uncompressed}};
  std::string stream;
  for (const auto segment : writer.encode(encoded)) {
    stream.append(segment);
  }
  const std::array<std::string_view, 1> streams{stream};
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  auto output = velox::BaseVector::create(velox::BIGINT(), 1, pool_.get());
  const std::array<RowRange, 1> ranges{{{1, 2}}};
  const auto expectUnsupported = [](auto read) {
    try {
      read();
      FAIL() << "Expected unsupported EncodingView to throw";
    } catch (const NimbleException& exception) {
      EXPECT_EQ(exception.errorCode(), error_code::NotSupported);
      EXPECT_EQ(
          exception.errorMessage(), "Delta does not support EncodingView.");
    }
  };

  expectUnsupported(
      [&] { runRead(reader, streams, ranges, /*outputOffset=*/0, output); });
  expectUnsupported([&] {
    reader.setStreams(
        streams, /*streamBufferHolders=*/{}, /*alphabets=*/{}, /*options=*/{});
  });
}

TEST_F(StreamReaderTest, rejectsSharedDictionaryStreamWithoutAlphabet) {
  const auto stream = encodeSharedDictionaryChunk<int64_t>({0, 1});
  const auto type = std::make_shared<const ScalarType>(
      StreamDescriptor{0, ScalarKind::Int64});
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  const std::array<std::string_view, 1> streams{stream};

  NIMBLE_ASSERT_USER_THROW(
      reader.setStreams(
          streams,
          /*streamBufferHolders=*/{},
          /*alphabets=*/{},
          /*options=*/{}),
      "Shared dictionary encoding requires an alphabet.");

  // An alphabet keyed by another stream does not serve this one.
  NIMBLE_ASSERT_USER_THROW(
      reader.setStreams(
          streams,
          /*streamBufferHolders=*/{},
          {{1, makeAlphabet<int64_t>({10, 20})}},
          /*options=*/{}),
      "Shared dictionary encoding requires an alphabet.");
}

TEST_F(StreamReaderTest, readsNewStreamsAcrossCalls) {
  const auto firstStream = encodeChunk<int64_t>(
      std::vector<int64_t>{10, 11, 12}, EncodingType::Trivial);
  const auto secondStream = encodeChunk<int64_t>(
      std::vector<int64_t>{20, 21, 22}, EncodingType::Trivial);
  const auto type = std::make_shared<const ScalarType>(
      StreamDescriptor{0, ScalarKind::Int64});
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  auto output = velox::BaseVector::create(velox::BIGINT(), 2, pool_.get());
  const std::array<RowRange, 2> ranges{{{0, 1}, {2, 3}}};

  const auto outputValues = [&]() {
    const auto* flat = output->asFlatVector<int64_t>();
    return std::vector<int64_t>{flat->valueAt(0), flat->valueAt(1)};
  };

  const std::array<std::string_view, 1> firstStreams{firstStream};
  runRead(reader, firstStreams, ranges, /*outputOffset=*/0, output);
  EXPECT_EQ(outputValues(), (std::vector<int64_t>{10, 12}));

  const std::array<std::string_view, 1> secondStreams{secondStream};
  runRead(reader, secondStreams, ranges, /*outputOffset=*/0, output);
  EXPECT_EQ(outputValues(), (std::vector<int64_t>{20, 22}));
}

TEST_F(StreamReaderTest, readsBoundStreamsAcrossCalls) {
  const auto firstStream = encodeChunk<int64_t>(
      std::vector<int64_t>{10, 11, 12, 13}, EncodingType::Trivial);
  const auto secondStream = encodeChunk<int64_t>(
      std::vector<int64_t>{20, 21, 22, 23}, EncodingType::Trivial);
  const auto type = std::make_shared<const ScalarType>(
      StreamDescriptor{0, ScalarKind::Int64});
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  auto output = velox::BaseVector::create(velox::BIGINT(), 3, pool_.get());
  const std::array<RowRange, 1> leadingRanges{{{0, 2}}};
  const std::array<RowRange, 1> trailingRanges{{{3, 4}}};

  const std::array<std::string_view, 1> firstStreams{firstStream};
  reader.setStreams(
      firstStreams,
      /*streamBufferHolders=*/{},
      /*alphabets=*/{},
      /*options=*/{});
  runRead(reader, leadingRanges, /*outputOffset=*/0, output);
  runRead(reader, trailingRanges, /*outputOffset=*/2, output);
  EXPECT_THAT(readScalars(output, 0, 3), testing::ElementsAre(10, 11, 13));

  const std::array<std::string_view, 1> secondStreams{secondStream};
  reader.setStreams(
      secondStreams,
      /*streamBufferHolders=*/{},
      /*alphabets=*/{},
      /*options=*/{});
  runRead(reader, trailingRanges, /*outputOffset=*/0, output);
  EXPECT_THAT(readScalars(output, 0, 1), testing::ElementsAre(23));
}

// Reads source ranges into the output rows that their output ranges place in
// descending order, or apart with rows between them that keep their values.
// Covers each kind of column with null values and null maps, in a schema with
// and without null rows.
TEST_F(StreamReaderTest, readsRowsIntoScatteredOutputRows) {
  using MapEntries = std::vector<std::pair<std::string, int64_t>>;
  using NullableValueEntries =
      std::vector<std::pair<std::string, std::optional<int64_t>>>;
  using Struct = std::vector<std::optional<int64_t>>;

  // The columns of the rows of the stripe. The FlatMap read as a map has keys
  // "a" and "b". The FlatMap read as a struct has keys "x" and "y", and a null
  // field for a key that its row lacks.
  const std::vector<std::optional<int64_t>> ids{
      100, std::nullopt, 102, 103, std::nullopt, 105, 106, std::nullopt};
  const std::vector<std::optional<std::string>> names{
      "name of row 0",
      std::nullopt,
      "name of row 2",
      "name of row 3",
      "name of row 4",
      std::nullopt,
      "name of row 6",
      "name of row 7"};
  const std::vector<std::optional<std::vector<int64_t>>> arrays{
      std::vector<int64_t>{},
      std::vector<int64_t>{10},
      std::vector<int64_t>{20, 21},
      std::nullopt,
      std::vector<int64_t>{40},
      std::vector<int64_t>{50, 51, 52},
      std::vector<int64_t>{},
      std::vector<int64_t>{70}};
  const std::vector<std::optional<MapEntries>> maps{
      MapEntries{{"k0", 0}},
      std::nullopt,
      MapEntries{{"k2", 2}, {"l2", 22}},
      MapEntries{},
      MapEntries{{"k4", 4}},
      std::nullopt,
      MapEntries{{"k6", 6}},
      MapEntries{{"k7", 7}, {"l7", 77}}};
  const std::vector<std::optional<NullableValueEntries>> attributes{
      NullableValueEntries{{"a", 1'000}, {"b", 2'000}},
      NullableValueEntries{},
      std::nullopt,
      NullableValueEntries{{"b", std::nullopt}},
      NullableValueEntries{{"a", 1'004}},
      NullableValueEntries{{"a", 1'005}, {"b", 2'005}},
      NullableValueEntries{{"b", 2'006}},
      std::nullopt};
  const std::vector<std::optional<Struct>> features{
      Struct{std::nullopt, 4'000},
      Struct{3'001, std::nullopt},
      Struct{std::nullopt, 4'002},
      Struct{3'003, 4'003},
      Struct{std::nullopt, std::nullopt},
      std::nullopt,
      Struct{3'006, std::nullopt},
      Struct{3'007, 4'007}};
  const auto numRows = static_cast<uint32_t>(ids.size());

  // A FlatMap of BIGINT values whose nulls stream is at 'nullsOffset',
  // followed by the values and in-map streams of each key.
  const auto makeFlatMapType = [](offset_size nullsOffset,
                                  const std::vector<std::string>& keys) {
    std::vector<std::unique_ptr<StreamDescriptor>> inMapDescriptors;
    std::vector<std::shared_ptr<const Type>> valueTypes;
    for (offset_size key{0}; key < keys.size(); ++key) {
      valueTypes.push_back(
          std::make_shared<const ScalarType>(
              StreamDescriptor{nullsOffset + 1 + 2 * key, ScalarKind::Int64}));
      inMapDescriptors.push_back(
          std::make_unique<StreamDescriptor>(
              nullsOffset + 2 + 2 * key, ScalarKind::Bool));
    }
    return std::make_shared<const FlatMapType>(
        StreamDescriptor{nullsOffset, ScalarKind::Bool},
        ScalarKind::String,
        keys,
        std::move(inMapDescriptors),
        std::move(valueTypes));
  };
  const auto type = std::make_shared<const RowType>(
      StreamDescriptor{0, ScalarKind::Bool},
      std::vector<std::string>{
          "id", "name", "values", "props", "attributes", "features"},
      std::vector<std::shared_ptr<const Type>>{
          std::make_shared<const ScalarType>(
              StreamDescriptor{1, ScalarKind::Int64}),
          std::make_shared<const ScalarType>(
              StreamDescriptor{2, ScalarKind::String}),
          std::make_shared<const ArrayType>(
              StreamDescriptor{3, ScalarKind::UInt32},
              std::make_shared<const ScalarType>(
                  StreamDescriptor{4, ScalarKind::Int64})),
          std::make_shared<const MapType>(
              StreamDescriptor{5, ScalarKind::UInt32},
              std::make_shared<const ScalarType>(
                  StreamDescriptor{6, ScalarKind::String}),
              std::make_shared<const ScalarType>(
                  StreamDescriptor{7, ScalarKind::Int64})),
          makeFlatMapType(8, {"a", "b"}),
          makeFlatMapType(13, {"x", "y"}),
      });

  // Reads rows 0-1, 3 and 5-7, which hold row 6 but not row 2, the null rows
  // of a schema with null rows. Each output range is {sourceIndex,
  // targetIndex, count}.
  const std::array<RowRange, 3> sourceRanges{{{0, 2}, {3, 4}, {5, 8}}};
  struct TestParam {
    bool rowNulls;
    std::string targetOrder;
    velox::vector_size_t outputSize;
    std::vector<velox::BaseVector::CopyRange> outputRanges;

    std::string debugString() const {
      return fmt::format(
          "rowNulls {}, targetOrder {}, outputSize {}",
          rowNulls,
          targetOrder,
          outputSize);
    }
  };
  const std::vector<velox::BaseVector::CopyRange> descendingRanges{
      {0, 4, 2}, {2, 3, 1}, {3, 0, 3}};
  const std::vector<velox::BaseVector::CopyRange> scatteredRanges{
      {0, 6, 2}, {2, 0, 1}, {3, 2, 3}};
  const std::vector<TestParam> testSettings{
      {false, "descending", 6, descendingRanges},
      {false, "scattered", 9, scatteredRanges},
      {true, "descending", 6, descendingRanges},
      {true, "scattered", 9, scatteredRanges},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    const auto rowPresent = [&](uint32_t row) {
      return !testData.rowNulls || (row != 2 && row != 6);
    };

    // Builds the streams from the rows that are not null, as a writer does.
    Vector<bool> rowFlags{pool_.get()};
    std::vector<std::optional<int64_t>> idValues;
    std::vector<std::optional<std::string_view>> nameValues;
    std::vector<std::optional<uint32_t>> arrayLengths;
    std::vector<int64_t> arrayElements;
    std::vector<std::optional<uint32_t>> mapLengths;
    std::vector<std::string_view> mapKeys;
    std::vector<int64_t> mapValues;
    Vector<bool> attributesFlags{pool_.get()};
    std::array<Vector<bool>, 2> attributeInMaps{
        Vector<bool>{pool_.get()}, Vector<bool>{pool_.get()}};
    std::array<std::vector<std::optional<int64_t>>, 2> attributeValues;
    Vector<bool> featuresFlags{pool_.get()};
    std::array<Vector<bool>, 2> featureInMaps{
        Vector<bool>{pool_.get()}, Vector<bool>{pool_.get()}};
    std::array<std::vector<int64_t>, 2> featureValues;
    const std::array<std::string_view, 2> attributeKeys{"a", "b"};
    for (uint32_t row{0}; row < numRows; ++row) {
      rowFlags.push_back(rowPresent(row));
      if (!rowPresent(row)) {
        continue;
      }
      idValues.push_back(ids[row]);
      nameValues.push_back(
          names[row].has_value() ? std::optional<std::string_view>{*names[row]}
                                 : std::nullopt);
      if (arrays[row].has_value()) {
        arrayLengths.emplace_back(static_cast<uint32_t>(arrays[row]->size()));
        arrayElements.insert(
            arrayElements.end(), arrays[row]->begin(), arrays[row]->end());
      } else {
        arrayLengths.emplace_back(std::nullopt);
      }
      if (maps[row].has_value()) {
        mapLengths.emplace_back(static_cast<uint32_t>(maps[row]->size()));
        for (const auto& [key, value] : *maps[row]) {
          mapKeys.emplace_back(key);
          mapValues.push_back(value);
        }
      } else {
        mapLengths.emplace_back(std::nullopt);
      }
      attributesFlags.push_back(attributes[row].has_value());
      if (attributes[row].has_value()) {
        for (size_t key{0}; key < attributeKeys.size(); ++key) {
          const auto entry = std::find_if(
              attributes[row]->begin(),
              attributes[row]->end(),
              [&](const auto& keyValue) {
                return keyValue.first == attributeKeys[key];
              });
          const bool inMap = entry != attributes[row]->end();
          attributeInMaps[key].push_back(inMap);
          if (inMap) {
            attributeValues[key].push_back(entry->second);
          }
        }
      }
      featuresFlags.push_back(features[row].has_value());
      if (features[row].has_value()) {
        for (size_t key{0}; key < featureValues.size(); ++key) {
          const auto& value = (*features[row])[key];
          featureInMaps[key].push_back(value.has_value());
          if (value.has_value()) {
            featureValues[key].push_back(*value);
          }
        }
      }
    }
    const auto encodeFlags = [&](const Vector<bool>& flags) {
      return encodeChunk<bool>(
          std::span<const bool>{flags.data(), flags.size()},
          EncodingType::Trivial);
    };
    const std::vector<std::string> encoded{
        testData.rowNulls ? encodeFlags(rowFlags) : std::string{},
        encodeNullableChunk<int64_t>(idValues, EncodingType::Trivial),
        encodeNullableChunk<std::string_view>(
            nameValues, EncodingType::Trivial),
        encodeNullableChunk<uint32_t>(arrayLengths, EncodingType::Trivial),
        encodeChunk<int64_t>(arrayElements, EncodingType::Trivial),
        encodeNullableChunk<uint32_t>(mapLengths, EncodingType::Trivial),
        encodeChunk<std::string_view>(mapKeys, EncodingType::Trivial),
        encodeChunk<int64_t>(mapValues, EncodingType::Trivial),
        encodeFlags(attributesFlags),
        encodeNullableChunk<int64_t>(attributeValues[0], EncodingType::Trivial),
        encodeFlags(attributeInMaps[0]),
        encodeNullableChunk<int64_t>(attributeValues[1], EncodingType::Trivial),
        encodeFlags(attributeInMaps[1]),
        encodeFlags(featuresFlags),
        encodeChunk<int64_t>(featureValues[0], EncodingType::Trivial),
        encodeFlags(featureInMaps[0]),
        encodeChunk<int64_t>(featureValues[1], EncodingType::Trivial),
        encodeFlags(featureInMaps[1]),
    };
    const std::vector<std::string_view> streams{encoded.begin(), encoded.end()};
    StreamReader reader{
        type, pool_.get(), {.readFlatMapFieldAsStruct = {"features"}}};
    reader.setStreams(
        streams, /*streamBufferHolders=*/{}, /*alphabets=*/{}, /*options=*/{});
    auto output = velox::BaseVector::create(
        reader.outputType(), testData.outputSize, pool_.get());

    // Marks the id of every output row, so that the rows that no range
    // targets show that they keep their values.
    auto* outputIds =
        output->as<velox::RowVector>()->childAt(0)->asFlatVector<int64_t>();
    for (velox::vector_size_t row{0}; row < testData.outputSize; ++row) {
      outputIds->set(row, -1);
    }

    runRead(reader, sourceRanges, testData.outputRanges, output);

    const auto* rowVector = output->as<velox::RowVector>();
    ASSERT_NE(rowVector, nullptr);
    // Pairs each output row that a range targets with its source row.
    std::vector<std::pair<velox::vector_size_t, uint32_t>> targets;
    for (size_t i{0}; i < sourceRanges.size(); ++i) {
      for (uint32_t row{0}; row < sourceRanges[i].numRows(); ++row) {
        targets.emplace_back(
            testData.outputRanges[i].targetIndex +
                static_cast<velox::vector_size_t>(row),
            sourceRanges[i].startRow + row);
      }
    }
    std::vector<bool> actualNulls;
    std::vector<bool> expectedNulls;
    for (const auto& [outputRow, sourceRow] : targets) {
      actualNulls.push_back(rowVector->isNullAt(outputRow));
      expectedNulls.push_back(!rowPresent(sourceRow));
    }
    EXPECT_EQ(actualNulls, expectedNulls);

    // Compares the column at 'column' of each targeted row that is not null,
    // as 'readRow' reads it, with the column of its source row in 'expected'.
    const auto expectColumn = [&](velox::column_index_t column,
                                  const auto& expected,
                                  const auto& readRow) {
      std::decay_t<decltype(expected)> actualValues;
      std::decay_t<decltype(expected)> expectedValues;
      for (const auto& [outputRow, sourceRow] : targets) {
        if (rowPresent(sourceRow)) {
          actualValues.push_back(
              readRow(rowVector->childAt(column), outputRow));
          expectedValues.push_back(expected[sourceRow]);
        }
      }
      EXPECT_THAT(actualValues, ::testing::ElementsAreArray(expectedValues));
    };
    expectColumn(
        0, ids, [&](const velox::VectorPtr& column, velox::vector_size_t row) {
          return readScalars(column, row, 1).front();
        });
    expectColumn(
        1, names, [](const velox::VectorPtr& column, velox::vector_size_t row) {
          const auto* strings = column->asFlatVector<velox::StringView>();
          return strings->isNullAt(row)
              ? std::nullopt
              : std::optional<std::string>{strings->valueAt(row).str()};
        });
    expectColumn(
        2,
        arrays,
        [&](const velox::VectorPtr& column, velox::vector_size_t row) {
          return readArrays(column, row, 1).front();
        });
    expectColumn(
        3, maps, [&](const velox::VectorPtr& column, velox::vector_size_t row) {
          return readMaps(column, row, 1).front();
        });
    expectColumn(
        4,
        attributes,
        [&](const velox::VectorPtr& column, velox::vector_size_t row) {
          return readMapsWithNullValues(column, row, 1).front();
        });
    expectColumn(
        5,
        features,
        [&](const velox::VectorPtr& column, velox::vector_size_t row) {
          return readStructs(column, row, 1).front();
        });

    std::vector<bool> targeted(static_cast<size_t>(testData.outputSize));
    for (const auto& [outputRow, _] : targets) {
      targeted[outputRow] = true;
    }
    for (velox::vector_size_t row{0}; row < testData.outputSize; ++row) {
      if (!targeted[row]) {
        EXPECT_FALSE(rowVector->isNullAt(row));
        EXPECT_THAT(
            readScalars(rowVector->childAt(0), row, 1),
            ::testing::ElementsAre(-1));
      }
    }
  }
}

// A synchronous read writes the rows that the coroutine read writes, from a
// reader that decodes serially, with a decode executor or without.
TEST_F(StreamReaderTest, readMatchesCoroutineRead) {
  const auto ids = encodeNullableChunk<int64_t>(
      {1, 2, std::nullopt, 4, 5}, EncodingType::Trivial);
  const auto lengths = encodeNullableChunk<uint32_t>(
      {2, std::nullopt, 0, 1, 2}, EncodingType::Trivial);
  const auto elements = encodeChunk<int64_t>(
      std::array<int64_t, 5>{10, 11, 13, 14, 15}, EncodingType::Trivial);
  const auto type = std::make_shared<const RowType>(
      StreamDescriptor{0, ScalarKind::Bool},
      std::vector<std::string>{"id", "values"},
      std::vector<std::shared_ptr<const Type>>{
          std::make_shared<const ScalarType>(
              StreamDescriptor{1, ScalarKind::Int64}),
          std::make_shared<const ArrayType>(
              StreamDescriptor{2, ScalarKind::UInt32},
              std::make_shared<const ScalarType>(
                  StreamDescriptor{3, ScalarKind::Int64})),
      });
  const std::array<std::string_view, 4> streams{
      std::string_view{}, ids, lengths, elements};
  // Rows 0-1 go to output rows 2-3, and rows 3-4 to output rows 0-1.
  const std::array<RowRange, 2> sourceRanges{{{0, 2}, {3, 5}}};
  const std::array<velox::BaseVector::CopyRange, 2> outputRanges{
      {{0, 2, 2}, {2, 0, 2}}};
  folly::CPUThreadPoolExecutor executor{2};
  for (const bool withExecutor : {false, true}) {
    SCOPED_TRACE(fmt::format("withExecutor {}", withExecutor));
    StreamReader reader{
        type,
        pool_.get(),
        {.decodeExecutor = withExecutor ? &executor : nullptr}};
    reader.setStreams(
        streams, /*streamBufferHolders=*/{}, /*alphabets=*/{}, /*options=*/{});
    auto expected =
        velox::BaseVector::create(reader.outputType(), 4, pool_.get());
    runRead(reader, sourceRanges, outputRanges, expected);
    auto output =
        velox::BaseVector::create(reader.outputType(), 4, pool_.get());

    reader.read(sourceRanges, outputRanges, output);

    velox::test::assertEqualVectors(expected, output);
    const auto* row = output->as<velox::RowVector>();
    ASSERT_NE(row, nullptr);
    EXPECT_THAT(
        readScalars(row->childAt(0), 0, 4), testing::ElementsAre(4, 5, 1, 2));
    using NullableArray = std::optional<std::vector<int64_t>>;
    EXPECT_THAT(
        readArrays(row->childAt(1), 0, 4),
        testing::ElementsAre(
            NullableArray{{13}},
            NullableArray{{14, 15}},
            NullableArray{{10, 11}},
            NullableArray{std::nullopt}));
  }
}

// A synchronous read fails on a reader that decodes in parallel, which serves
// coroutine reads.
TEST_F(StreamReaderTest, rejectsReadWithParallelDecode) {
  const auto stream = encodeChunk<int64_t>(
      std::vector<int64_t>{10, 11, 12}, EncodingType::Trivial);
  const auto type = std::make_shared<const ScalarType>(
      StreamDescriptor{0, ScalarKind::Int64});
  folly::CPUThreadPoolExecutor executor{2};
  StreamReader reader{
      type,
      pool_.get(),
      {.decodeExecutor = &executor, .maxDecodeParallelism = 2}};
  const std::array<std::string_view, 1> streams{stream};
  reader.setStreams(
      streams, /*streamBufferHolders=*/{}, /*alphabets=*/{}, /*options=*/{});
  auto output = velox::BaseVector::create(velox::BIGINT(), 2, pool_.get());
  const std::array<RowRange, 1> sourceRanges{{{1, 3}}};
  const std::array<velox::BaseVector::CopyRange, 1> outputRanges{{{0, 0, 2}}};

  NIMBLE_ASSERT_USER_THROW(
      reader.read(sourceRanges, outputRanges, output),
      "Synchronous reads must decode serially");

  runRead(reader, sourceRanges, outputRanges, output);
  EXPECT_THAT(readScalars(output, 0, 2), testing::ElementsAre(11, 12));
}

TEST_F(StreamReaderTest, rejectsBoundReadWithoutStreams) {
  const auto stream = encodeChunk<int64_t>(
      std::vector<int64_t>{10, 11, 12}, EncodingType::Trivial);
  const auto type = std::make_shared<const ScalarType>(
      StreamDescriptor{0, ScalarKind::Int64});
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  auto output = velox::BaseVector::create(velox::BIGINT(), 1, pool_.get());
  const std::array<RowRange, 1> ranges{{{0, 1}}};

  NIMBLE_ASSERT_THROW(
      runRead(reader, ranges, /*outputOffset=*/0, output),
      "No streams are bound");

  const std::array<std::string_view, 1> streams{stream};
  reader.setStreams(
      streams, /*streamBufferHolders=*/{}, /*alphabets=*/{}, /*options=*/{});
  reader.reset();
  NIMBLE_ASSERT_THROW(
      runRead(reader, ranges, /*outputOffset=*/0, output),
      "No streams are bound");
}

TEST_F(StreamReaderTest, rejectsStreamCountMismatch) {
  const auto stream = encodeChunk<int64_t>(
      std::vector<int64_t>{10, 11, 12}, EncodingType::Trivial);
  const auto type = std::make_shared<const ScalarType>(
      StreamDescriptor{0, ScalarKind::Int64});
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  const std::array<std::string_view, 2> streams{stream, stream};
  auto output = velox::BaseVector::create(velox::BIGINT(), 1, pool_.get());
  const std::array<RowRange, 1> ranges{{{0, 1}}};

  NIMBLE_ASSERT_THROW(
      reader.setStreams(
          streams,
          /*streamBufferHolders=*/{},
          /*alphabets=*/{},
          /*options=*/{}),
      "Stream count must match the projected schema");
  NIMBLE_ASSERT_THROW(
      runRead(reader, streams, ranges, /*outputOffset=*/0, output),
      "Stream count must match the projected schema");
}

TEST_F(StreamReaderTest, rejectsStreamBufferHoldersNotAlignedWithStreams) {
  const auto stream = encodeChunk<std::string_view>(
      std::vector<std::string_view>{"long string value"},
      EncodingType::Trivial);
  const auto type = std::make_shared<const ScalarType>(
      StreamDescriptor{0, ScalarKind::String});
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  const std::array<std::string_view, 1> streams{stream};
  const std::array<velox::BufferPtr, 2> holders{};

  NIMBLE_ASSERT_USER_THROW(
      reader.setStreams(streams, holders, /*alphabets=*/{}, /*options=*/{}),
      "Stream buffer holders must align with the streams");
}

TEST_F(StreamReaderTest, readsStripesWithDifferingPresencePatterns) {
  // More than eight children, so that the presence key spans several bytes,
  // with one pattern per absent child and the absent children placed around
  // the byte boundaries.
  constexpr uint32_t kNumChildren{70};
  std::vector<std::string> names;
  std::vector<std::shared_ptr<const Type>> children;
  std::vector<velox::TypePtr> outputTypes;
  for (uint32_t child{0}; child < kNumChildren; ++child) {
    names.emplace_back("c" + std::to_string(child));
    children.emplace_back(
        std::make_shared<const ScalarType>(
            StreamDescriptor{child + 1, ScalarKind::Int64}));
    outputTypes.emplace_back(velox::BIGINT());
  }
  const auto type = std::make_shared<const RowType>(
      StreamDescriptor{0, ScalarKind::Bool}, names, children);
  const auto outputType = velox::ROW(names, outputTypes);
  StreamReader reader{type, pool_.get(), /*options=*/{}};

  // Visits each pattern twice in a row, forward and then backward. The first
  // visit of a pattern replaces the reader, and the second one reuses it with
  // new data.
  const std::vector<uint32_t> absentChildren{
      0, 7, 8, 15, 16, 31, 32, 63, 64, 69};
  std::vector<uint32_t> visits;
  for (const auto absent : absentChildren) {
    visits.insert(visits.end(), {absent, absent});
  }
  for (auto it = absentChildren.rbegin(); it != absentChildren.rend(); ++it) {
    visits.insert(visits.end(), {*it, *it});
  }
  for (size_t visit{0}; visit < visits.size(); ++visit) {
    const auto absent = visits[visit];
    SCOPED_TRACE(
        ::testing::Message() << "visit=" << visit << ", absent=" << absent);
    std::vector<std::string> encoded;
    encoded.reserve(kNumChildren);
    std::vector<std::string_view> streams{std::string_view{}};
    for (uint32_t child{0}; child < kNumChildren; ++child) {
      if (child == absent) {
        streams.emplace_back();
        continue;
      }
      encoded.emplace_back(
          encodeChunk<int64_t>(
              std::vector<int64_t>{static_cast<int64_t>(child * 1'000 + visit)},
              EncodingType::Trivial));
      streams.emplace_back(encoded.back());
    }
    auto output = velox::BaseVector::create(outputType, 1, pool_.get());
    const std::array<RowRange, 1> ranges{{{0, 1}}};

    runRead(reader, streams, ranges, /*outputOffset=*/0, output);

    const auto* row = output->as<velox::RowVector>();
    ASSERT_NE(row, nullptr);
    for (uint32_t child{0}; child < kNumChildren; ++child) {
      const auto actual = readScalars(row->childAt(child), 0, 1);
      if (child == absent) {
        EXPECT_THAT(actual, testing::ElementsAre(std::nullopt));
      } else {
        EXPECT_THAT(
            actual,
            testing::ElementsAre(static_cast<int64_t>(child * 1'000 + visit)));
      }
    }
  }
}

TEST_F(StreamReaderTest, readsStripeAfterFailedRebind) {
  constexpr uint32_t kNumChildren{3};
  std::vector<std::string> names;
  std::vector<std::shared_ptr<const Type>> children;
  std::vector<velox::TypePtr> outputTypes;
  for (uint32_t child{0}; child < kNumChildren; ++child) {
    names.emplace_back("c" + std::to_string(child));
    children.emplace_back(
        std::make_shared<const ScalarType>(
            StreamDescriptor{child + 1, ScalarKind::Int64}));
    outputTypes.emplace_back(velox::BIGINT());
  }
  const auto type = std::make_shared<const RowType>(
      StreamDescriptor{0, ScalarKind::Bool}, names, children);
  const auto outputType = velox::ROW(names, outputTypes);
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  const std::array<RowRange, 1> ranges{{{0, 1}}};

  const auto encodeStripe = [&](int64_t firstValue) {
    std::vector<std::string> encoded;
    for (uint32_t child{0}; child < kNumChildren; ++child) {
      encoded.emplace_back(
          encodeChunk<int64_t>(
              std::vector<int64_t>{firstValue + child}, EncodingType::Trivial));
    }
    return encoded;
  };
  const auto makeStreams = [](const std::vector<std::string>& encoded) {
    std::vector<std::string_view> streams{std::string_view{}};
    for (const auto& stream : encoded) {
      streams.emplace_back(stream);
    }
    return streams;
  };

  // The first stripe builds the reader, and the next stripes with the same
  // presence pattern rebind it. Their second child is invalid, so each rebind
  // fails after the first child has been rebound.
  const auto firstStripe = encodeStripe(100);
  const auto firstStreams = makeStreams(firstStripe);
  reader.setStreams(
      firstStreams,
      /*streamBufferHolders=*/{},
      /*alphabets=*/{},
      /*options=*/{});

  // A truncated chunk header fails before the second child's decoder is
  // rebound.
  auto truncatedStripe = encodeStripe(200);
  truncatedStripe[1] += truncatedStripe[1].substr(0, kChunkHeaderSize - 1);
  const auto truncatedStreams = makeStreams(truncatedStripe);
  NIMBLE_ASSERT_FILE_THROW(
      reader.setStreams(
          truncatedStreams,
          /*streamBufferHolders=*/{},
          /*alphabets=*/{},
          /*options=*/{}),
      "Truncated chunk header in stream");

  // A chunk of another data type fails after the second child's decoder has
  // bound its first chunk.
  auto mixedTypeStripe = encodeStripe(200);
  mixedTypeStripe[1] +=
      encodeChunk<int32_t>(std::vector<int32_t>{0}, EncodingType::Trivial);
  const auto mixedTypeStreams = makeStreams(mixedTypeStripe);
  NIMBLE_ASSERT_FILE_THROW(
      reader.setStreams(
          mixedTypeStreams,
          /*streamBufferHolders=*/{},
          /*alphabets=*/{},
          /*options=*/{}),
      "Encoding chunks of a stream must store the same data type");

  auto output = velox::BaseVector::create(outputType, 1, pool_.get());
  NIMBLE_ASSERT_THROW(
      runRead(reader, ranges, /*outputOffset=*/0, output),
      "No streams are bound");

  const auto recoveredStripe = encodeStripe(300);
  const auto recoveredStreams = makeStreams(recoveredStripe);
  runRead(reader, recoveredStreams, ranges, /*outputOffset=*/0, output);

  const auto* row = output->as<velox::RowVector>();
  ASSERT_NE(row, nullptr);
  for (uint32_t child{0}; child < kNumChildren; ++child) {
    EXPECT_THAT(
        readScalars(row->childAt(child), 0, 1),
        testing::ElementsAre(static_cast<int64_t>(300 + child)));
  }
}

TEST_F(StreamReaderTest, readsStripeAfterFailedPatternChange) {
  constexpr uint32_t kNumChildren{3};
  std::vector<std::string> names;
  std::vector<std::shared_ptr<const Type>> children;
  std::vector<velox::TypePtr> outputTypes;
  for (uint32_t child{0}; child < kNumChildren; ++child) {
    names.emplace_back("c" + std::to_string(child));
    children.emplace_back(
        std::make_shared<const ScalarType>(
            StreamDescriptor{child + 1, ScalarKind::Int64}));
    outputTypes.emplace_back(velox::BIGINT());
  }
  const auto type = std::make_shared<const RowType>(
      StreamDescriptor{0, ScalarKind::Bool}, names, children);
  const auto outputType = velox::ROW(names, outputTypes);
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  const std::array<RowRange, 1> ranges{{{0, 1}}};

  const auto encodeStripe = [&](int64_t firstValue) {
    std::vector<std::string> encoded;
    for (uint32_t child{0}; child < kNumChildren; ++child) {
      encoded.emplace_back(
          encodeChunk<int64_t>(
              std::vector<int64_t>{firstValue + child}, EncodingType::Trivial));
    }
    return encoded;
  };
  const auto makeStreams = [](const std::vector<std::string>& encoded,
                              std::optional<uint32_t> absentChild) {
    std::vector<std::string_view> streams{std::string_view{}};
    for (uint32_t child{0}; child < encoded.size(); ++child) {
      streams.emplace_back(
          child == absentChild ? std::string_view{}
                               : std::string_view{encoded[child]});
    }
    return streams;
  };
  const auto readAndCheck = [&](const std::vector<std::string_view>& streams,
                                int64_t firstValue,
                                std::optional<uint32_t> absentChild) {
    auto output = velox::BaseVector::create(outputType, 1, pool_.get());
    runRead(reader, streams, ranges, /*outputOffset=*/0, output);

    const auto* row = output->as<velox::RowVector>();
    ASSERT_NE(row, nullptr);
    for (uint32_t child{0}; child < kNumChildren; ++child) {
      const auto actual = readScalars(row->childAt(child), 0, 1);
      if (child == absentChild) {
        EXPECT_THAT(actual, testing::ElementsAre(std::nullopt));
      } else {
        EXPECT_THAT(
            actual,
            testing::ElementsAre(static_cast<int64_t>(firstValue + child)));
      }
    }
  };

  // The first stripe builds the reader over all three children. The next
  // stripes have no last child, which changes the presence pattern. Their
  // second child is invalid, so each rebuild fails after the first child has
  // been rebound and before the last child's decoder is dropped.
  const auto firstStripe = encodeStripe(100);
  readAndCheck(makeStreams(firstStripe, std::nullopt), 100, std::nullopt);

  // A truncated chunk header fails before the second child's decoder is
  // rebound.
  auto truncatedStripe = encodeStripe(200);
  truncatedStripe[1] += truncatedStripe[1].substr(0, kChunkHeaderSize - 1);
  const auto truncatedStreams = makeStreams(truncatedStripe, /*absentChild=*/2);
  NIMBLE_ASSERT_FILE_THROW(
      reader.setStreams(
          truncatedStreams,
          /*streamBufferHolders=*/{},
          /*alphabets=*/{},
          /*options=*/{}),
      "Truncated chunk header in stream");

  // A chunk of another data type fails after the second child's decoder has
  // bound its first chunk.
  auto mixedTypeStripe = encodeStripe(200);
  mixedTypeStripe[1] +=
      encodeChunk<int32_t>(std::vector<int32_t>{0}, EncodingType::Trivial);
  const auto mixedTypeStreams = makeStreams(mixedTypeStripe, /*absentChild=*/2);
  NIMBLE_ASSERT_FILE_THROW(
      reader.setStreams(
          mixedTypeStreams,
          /*streamBufferHolders=*/{},
          /*alphabets=*/{},
          /*options=*/{}),
      "Encoding chunks of a stream must store the same data type");

  auto output = velox::BaseVector::create(outputType, 1, pool_.get());
  NIMBLE_ASSERT_THROW(
      runRead(reader, ranges, /*outputOffset=*/0, output),
      "No streams are bound");

  // A stripe with the pattern of the failed one rebuilds the reader instead of
  // reusing the partly rebuilt one.
  const auto sameAsFailedStripe = encodeStripe(300);
  readAndCheck(makeStreams(sameAsFailedStripe, /*absentChild=*/2), 300, 2);

  // The last child's decoder was dropped, so a stripe that has the child again
  // creates a new decoder.
  const auto lastStripe = encodeStripe(400);
  readAndCheck(makeStreams(lastStripe, std::nullopt), 400, std::nullopt);
}

TEST_F(StreamReaderTest, retainsScatteredStringsAcrossStreamBindings) {
  const auto firstStream = encodeChunk<std::string_view>(
      std::vector<std::string_view>{
          "first long string", "unused long string", "third long string"},
      EncodingType::Trivial);
  const auto secondStream = encodeChunk<std::string_view>(
      std::vector<std::string_view>{"second long string", "fourth long string"},
      EncodingType::Trivial);
  const auto type = std::make_shared<const ScalarType>(
      StreamDescriptor{0, ScalarKind::String});
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  auto output = velox::BaseVector::create(velox::VARCHAR(), 4, pool_.get());

  const std::array<std::string_view, 1> firstStreams{firstStream};
  const std::array<RowRange, 1> firstRanges{{{0, 2}}};
  runRead(reader, firstStreams, firstRanges, /*outputOffset=*/0, output);

  const std::array<std::string_view, 1> secondStreams{secondStream};
  const std::array<RowRange, 1> secondRanges{{{0, 2}}};
  runRead(reader, secondStreams, secondRanges, /*outputOffset=*/2, output);

  const auto* flat = output->asFlatVector<velox::StringView>();
  ASSERT_NE(flat, nullptr);
  std::vector<std::string> actual;
  actual.reserve(output->size());
  for (velox::vector_size_t row{0}; row < output->size(); ++row) {
    actual.push_back(flat->valueAt(row).str());
  }
  EXPECT_EQ(
      actual,
      (std::vector<std::string>{
          "first long string",
          "unused long string",
          "second long string",
          "fourth long string"}));
}

TEST_F(StreamReaderTest, keepsStringsInStreamBufferHolders) {
  const auto firstStream = encodeChunk<std::string_view>(
      std::vector<std::string_view>{"first long string", "second long string"},
      EncodingType::Trivial);
  const auto secondStream = encodeChunk<std::string_view>(
      std::vector<std::string_view>{"third long string", "fourth long string"},
      EncodingType::Trivial);
  const auto thirdStream = encodeChunk<std::string_view>(
      std::vector<std::string_view>{"fifth long string", "sixth long string"},
      EncodingType::Trivial);

  // The first two streams lie one after the other in one buffer, which holds
  // both. The third stream has no buffer holder.
  auto holder = velox::AlignedBuffer::allocate<char>(
      firstStream.size() + secondStream.size(), pool_.get());
  auto* rawHolder = holder->asMutable<char>();
  std::copy(firstStream.begin(), firstStream.end(), rawHolder);
  std::copy(
      secondStream.begin(), secondStream.end(), rawHolder + firstStream.size());
  const std::array<std::string_view, 4> streams{
      std::string_view{},
      std::string_view{rawHolder, firstStream.size()},
      std::string_view{rawHolder + firstStream.size(), secondStream.size()},
      thirdStream,
  };
  std::array<velox::BufferPtr, 4> holders{nullptr, holder, holder, nullptr};
  const std::vector<std::string> names{"first", "second", "third"};
  std::vector<std::shared_ptr<const Type>> children;
  for (uint32_t child{1}; child <= names.size(); ++child) {
    children.emplace_back(
        std::make_shared<const ScalarType>(
            StreamDescriptor{child, ScalarKind::String}));
  }
  const auto type = std::make_shared<const RowType>(
      StreamDescriptor{0, ScalarKind::Bool}, names, children);
  auto output = velox::BaseVector::create(
      velox::ROW(names, velox::VARCHAR()), 2, pool_.get());
  {
    StreamReader reader{type, pool_.get(), /*options=*/{}};
    reader.setStreams(streams, holders, /*alphabets=*/{}, /*options=*/{});
    const std::array<RowRange, 1> ranges{{{0, 2}}};
    runRead(reader, ranges, /*outputOffset=*/0, output);
  }

  const auto* row = output->as<velox::RowVector>();
  ASSERT_NE(row, nullptr);
  const auto childStrings = [&](velox::column_index_t child) {
    const auto* flat = row->childAt(child)->asFlatVector<velox::StringView>();
    NIMBLE_CHECK_NOT_NULL(flat);
    return flat;
  };
  const auto liesIn = [](velox::StringView value, std::string_view bytes) {
    return value.data() >= bytes.data() &&
        value.data() + value.size() <= bytes.data() + bytes.size();
  };
  const std::string_view holderBytes{holder->as<char>(), holder->size()};
  for (velox::column_index_t child{0}; child < 2; ++child) {
    SCOPED_TRACE(fmt::format("child {}", child));
    EXPECT_THAT(
        childStrings(child)->stringBuffers(), testing::Contains(holder));
    for (velox::vector_size_t i{0}; i < 2; ++i) {
      EXPECT_TRUE(liesIn(childStrings(child)->valueAt(i), holderBytes));
    }
  }
  EXPECT_THAT(
      childStrings(2)->stringBuffers(),
      testing::Not(testing::Contains(holder)));
  for (velox::vector_size_t i{0}; i < 2; ++i) {
    EXPECT_FALSE(liesIn(childStrings(2)->valueAt(i), thirdStream));
  }

  // The output alone keeps the holder alive.
  holders.fill(nullptr);
  holder.reset();
  std::vector<std::string> actual;
  for (velox::column_index_t child{0}; child < names.size(); ++child) {
    for (velox::vector_size_t i{0}; i < 2; ++i) {
      actual.push_back(childStrings(child)->valueAt(i).str());
    }
  }
  EXPECT_THAT(
      actual,
      testing::ElementsAre(
          "first long string",
          "second long string",
          "third long string",
          "fourth long string",
          "fifth long string",
          "sixth long string"));
}

TEST_F(StreamReaderTest, keepsStreamBufferHoldersUntilTheBindingEnds) {
  const auto stream = encodeChunk<std::string_view>(
      std::vector<std::string_view>{"first long string", "second long string"},
      EncodingType::Trivial);
  auto holder =
      velox::AlignedBuffer::allocate<char>(stream.size(), pool_.get());
  std::copy(stream.begin(), stream.end(), holder->asMutable<char>());
  const std::array<std::string_view, 1> streams{
      std::string_view{holder->as<char>(), holder->size()}};
  const auto type = std::make_shared<const ScalarType>(
      StreamDescriptor{0, ScalarKind::String});
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  auto* rawHolder = holder.get();
  {
    // The caller drops every reference to the buffer once the streams bind,
    // so that the reader alone keeps its bytes alive.
    const std::array<velox::BufferPtr, 1> holders{std::move(holder)};
    reader.setStreams(streams, holders, /*alphabets=*/{}, /*options=*/{});
  }
  ASSERT_GT(rawHolder->refCount(), 0);

  auto output = velox::BaseVector::create(velox::VARCHAR(), 2, pool_.get());
  const std::array<RowRange, 1> ranges{{{0, 2}}};
  runRead(reader, ranges, /*outputOffset=*/0, output);
  const auto* flat = output->asFlatVector<velox::StringView>();
  ASSERT_NE(flat, nullptr);
  EXPECT_THAT(
      flat->stringBuffers(), testing::Contains(velox::BufferPtr{rawHolder}));

  // The output keeps the buffer after the binding ends.
  reader.reset();
  EXPECT_EQ(rawHolder->refCount(), 1);
  EXPECT_EQ(flat->valueAt(0).str(), "first long string");
  EXPECT_EQ(flat->valueAt(1).str(), "second long string");
}

TEST_F(StreamReaderTest, keepsStreamBufferHoldersOfStringsOnly) {
  // Only the views of the chunks of a stream of strings point to the buffer of
  // their stream, so the reader keeps the buffer of the stream of strings and
  // not that of the stream of integers.
  const auto makeHolder = [&](std::string_view stream) {
    auto holder =
        velox::AlignedBuffer::allocate<char>(stream.size(), pool_.get());
    std::copy(stream.begin(), stream.end(), holder->asMutable<char>());
    return holder;
  };
  const auto stringHolder = makeHolder(
      encodeChunk<std::string_view>(
          std::vector<std::string_view>{
              "first long string", "second long string"},
          EncodingType::Trivial));
  const auto integerHolder = makeHolder(
      encodeChunk<int64_t>(
          std::vector<int64_t>{10, 11}, EncodingType::Trivial));
  const std::array<std::string_view, 3> streams{
      std::string_view{},
      std::string_view{stringHolder->as<char>(), stringHolder->size()},
      std::string_view{integerHolder->as<char>(), integerHolder->size()}};
  const auto type = std::make_shared<const RowType>(
      StreamDescriptor{0, ScalarKind::Bool},
      std::vector<std::string>{"name", "count"},
      std::vector<std::shared_ptr<const Type>>{
          std::make_shared<const ScalarType>(
              StreamDescriptor{1, ScalarKind::String}),
          std::make_shared<const ScalarType>(
              StreamDescriptor{2, ScalarKind::Int64}),
      });
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  EXPECT_THAT(reader.stringStreams(), testing::ElementsAre(false, true, false));
  {
    const std::array<velox::BufferPtr, 3> holders{
        nullptr, stringHolder, integerHolder};
    reader.setStreams(streams, holders, /*alphabets=*/{}, /*options=*/{});
  }
  EXPECT_EQ(stringHolder->refCount(), 2);
  EXPECT_EQ(integerHolder->refCount(), 1);

  auto output = velox::BaseVector::create(
      velox::ROW({{"name", velox::VARCHAR()}, {"count", velox::BIGINT()}}),
      2,
      pool_.get());
  const std::array<RowRange, 1> ranges{{{0, 2}}};
  runRead(reader, ranges, /*outputOffset=*/0, output);
  reader.reset();
  const auto* row = output->as<velox::RowVector>();
  ASSERT_NE(row, nullptr);
  const auto* names = row->childAt(0)->asFlatVector<velox::StringView>();
  ASSERT_NE(names, nullptr);
  EXPECT_EQ(names->valueAt(0).str(), "first long string");
  EXPECT_EQ(names->valueAt(1).str(), "second long string");
  const auto* counts = row->childAt(1)->asFlatVector<int64_t>();
  ASSERT_NE(counts, nullptr);
  EXPECT_EQ(counts->valueAt(0), 10);
  EXPECT_EQ(counts->valueAt(1), 11);
}

TEST_F(StreamReaderTest, keepsStringsOfStreamChunksInOneBuffer) {
  // Three FSST chunks, whose views decode their strings into the buffers that
  // the reader gives the stream, cached or not. Their strings fit in the first
  // buffer, of 32 KB.
  constexpr uint32_t kChunkRows{200};
  constexpr uint32_t kNumRows{3 * kChunkRows};
  std::vector<std::string> storage;
  storage.reserve(kNumRows);
  for (uint32_t row{0}; row < kNumRows; ++row) {
    storage.push_back(
        fmt::format("https://www.example.com/experiments/{}", row % 97));
  }
  std::string stream;
  for (uint32_t chunk{0}; chunk < 3; ++chunk) {
    const std::vector<std::string_view> values(
        storage.begin() + chunk * kChunkRows,
        storage.begin() + (chunk + 1) * kChunkRows);
    stream += encodeChunk<std::string_view>(
        values,
        EncodingType::Fsst,
        {.type = CompressionType::Uncompressed},
        {.fsstCompressionTargetRatio = 10.0});
  }
  const auto type = std::make_shared<const ScalarType>(
      StreamDescriptor{0, ScalarKind::String});
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  const std::array<std::string_view, 1> streams{stream};
  const std::array<RowRange, 1> ranges{{{0, kNumRows}}};

  struct TestParam {
    std::string debugString() const {
      return fmt::format(
          "cacheEncodingView {}, stripe {}", cacheEncodingView, stripe);
    }

    bool cacheEncodingView;
    int stripe;
  };

  // Reads every row of the stream in two stripes, with cached views and
  // without. The strings of the three chunks of each stripe lie in one buffer,
  // which the output alone keeps alive.
  const std::vector<TestParam> testSettings{
      {true, 0}, {true, 1}, {false, 0}, {false, 1}};
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    auto output =
        velox::BaseVector::create(velox::VARCHAR(), kNumRows, pool_.get());
    reader.setStreams(
        streams,
        /*streamBufferHolders=*/{},
        /*alphabets=*/{},
        {.cacheEncodingView = testData.cacheEncodingView});
    runRead(reader, ranges, /*outputOffset=*/0, output);
    reader.reset();

    const auto* flat = output->asFlatVector<velox::StringView>();
    ASSERT_NE(flat, nullptr);
    for (velox::vector_size_t row{0}; row < output->size(); ++row) {
      ASSERT_EQ(flat->valueAt(row).str(), storage[row]) << "row " << row;
    }
    ASSERT_EQ(flat->stringBuffers().size(), 1);
    const auto* begin = flat->stringBuffers()[0]->as<char>();
    const auto* end = begin + flat->stringBuffers()[0]->size();
    for (velox::vector_size_t row{0}; row < output->size(); ++row) {
      const auto value = flat->valueAt(row);
      EXPECT_TRUE(value.data() >= begin && value.data() + value.size() <= end)
          << "row " << row;
    }
  }
}

TEST_F(StreamReaderTest, keepsDecodedStringBuffersAcrossStripes) {
  // Three FSST chunks, whose strings fit twice in the first buffer, of 32 KB.
  constexpr uint32_t kChunkRows{100};
  constexpr uint32_t kNumRows{3 * kChunkRows};
  std::vector<std::string> storage;
  storage.reserve(kNumRows);
  for (uint32_t row{0}; row < kNumRows; ++row) {
    storage.push_back(
        fmt::format("https://www.example.com/experiments/{}", row % 97));
  }
  std::string stream;
  for (uint32_t chunk{0}; chunk < 3; ++chunk) {
    const std::vector<std::string_view> values(
        storage.begin() + chunk * kChunkRows,
        storage.begin() + (chunk + 1) * kChunkRows);
    stream += encodeChunk<std::string_view>(
        values,
        EncodingType::Fsst,
        {.type = CompressionType::Uncompressed},
        {.fsstCompressionTargetRatio = 10.0});
  }
  const auto type = std::make_shared<const ScalarType>(
      StreamDescriptor{0, ScalarKind::String});
  const std::array<std::string_view, 1> streams{stream};
  const std::array<RowRange, 1> ranges{{{0, kNumRows}}};

  struct TestParam {
    std::string debugString() const {
      return fmt::format(
          "cacheEncodingView {}, keepDecodedStringBuffersAcrossStripes {}",
          cacheEncodingView,
          keepDecodedStringBuffersAcrossStripes);
    }

    bool cacheEncodingView;
    bool keepDecodedStringBuffersAcrossStripes;
  };

  // Reads every row of the stream in two stripes, with cached views and
  // without, each into an output of its own, which holds one buffer: the views
  // decode their strings into the buffers that the reader gives the stream. A
  // reader that keeps the buffers across stripes decodes the strings of the
  // second stripe after those of the first in the same buffer. Otherwise the
  // second stripe takes a new buffer. The strings of the first stripe stay
  // intact either way.
  const std::vector<TestParam> testSettings{
      {true, true}, {true, false}, {false, true}, {false, false}};
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    StreamReader reader{
        type,
        pool_.get(),
        {.keepDecodedStringBuffersAcrossStripes =
             testData.keepDecodedStringBuffersAcrossStripes}};
    std::array<velox::VectorPtr, 2> outputs;
    for (auto& output : outputs) {
      output =
          velox::BaseVector::create(velox::VARCHAR(), kNumRows, pool_.get());
      reader.setStreams(
          streams,
          /*streamBufferHolders=*/{},
          /*alphabets=*/{},
          {.cacheEncodingView = testData.cacheEncodingView});
      runRead(reader, ranges, /*outputOffset=*/0, output);
      reader.reset();
    }

    std::array<const velox::Buffer*, 2> buffers{};
    for (size_t stripe{0}; stripe < outputs.size(); ++stripe) {
      const auto* flat = outputs[stripe]->asFlatVector<velox::StringView>();
      ASSERT_NE(flat, nullptr);
      for (velox::vector_size_t row{0}; row < flat->size(); ++row) {
        ASSERT_EQ(flat->valueAt(row).str(), storage[row])
            << "stripe " << stripe << ", row " << row;
      }
      ASSERT_EQ(flat->stringBuffers().size(), 1);
      buffers[stripe] = flat->stringBuffers()[0].get();
    }
    EXPECT_EQ(
        buffers[0] == buffers[1],
        testData.keepDecodedStringBuffersAcrossStripes);
  }
}

TEST_F(StreamReaderTest, rejectsDecodedStringBuffersInOptions) {
  const auto stream = encodeChunk<std::string_view>(
      std::vector<std::string_view>{"first long string"},
      EncodingType::Trivial);
  const auto type = std::make_shared<const ScalarType>(
      StreamDescriptor{0, ScalarKind::String});
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  const std::array<std::string_view, 1> streams{stream};
  DecodedStringBuffers decodedStringBuffers{pool_.get()};
  Encoding::Options options{.cacheEncodingView = true};
  options.decodedStringBuffers = &decodedStringBuffers;
  NIMBLE_ASSERT_USER_THROW(
      reader.setStreams(
          streams, /*streamBufferHolders=*/{}, /*alphabets=*/{}, options),
      "Decoded string buffers must not be set");
}

TEST_F(StreamReaderTest, readsSelectedFlatRowThroughFieldReader) {
  const auto firstStream = encodeChunk<int64_t>(
      std::vector<int64_t>{10, 11, 12, 13}, EncodingType::Trivial);
  const auto secondStream = encodeChunk<int32_t>(
      std::vector<int32_t>{20, 21, 22, 23}, EncodingType::Trivial);
  const auto type = std::make_shared<const RowType>(
      StreamDescriptor{0, ScalarKind::Bool},
      std::vector<std::string>{"first", "second"},
      std::vector<std::shared_ptr<const Type>>{
          std::make_shared<const ScalarType>(
              StreamDescriptor{1, ScalarKind::Int64}),
          std::make_shared<const ScalarType>(
              StreamDescriptor{2, ScalarKind::Int32}),
      });
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  const std::array<std::string_view, 3> streams{
      std::string_view{}, firstStream, secondStream};
  auto output = velox::BaseVector::create(
      velox::ROW({{"first", velox::BIGINT()}, {"second", velox::INTEGER()}}),
      2,
      pool_.get());
  const std::array<RowRange, 2> ranges{{{1, 2}, {3, 4}}};

  runRead(reader, streams, ranges, /*outputOffset=*/0, output);

  const auto* row = output->as<velox::RowVector>();
  ASSERT_NE(row, nullptr);
  const auto* first = row->childAt(0)->asFlatVector<int64_t>();
  const auto* second = row->childAt(1)->asFlatVector<int32_t>();
  const std::vector<int64_t> actualFirst{first->valueAt(0), first->valueAt(1)};
  const std::vector<int32_t> actualSecond{
      second->valueAt(0), second->valueAt(1)};
  EXPECT_EQ(actualFirst, (std::vector<int64_t>{11, 13}));
  EXPECT_EQ(actualSecond, (std::vector<int32_t>{21, 23}));
}

// Reads each column as the type that the requested type gives it, under the
// name that it gives it, both by range and in sequence: logical types over the
// stored values, and types wider than the stored ones.
TEST_F(StreamReaderTest, readsRequestedTypes) {
  const auto type = std::make_shared<const RowType>(
      StreamDescriptor{0, ScalarKind::Bool},
      std::vector<std::string>{"day", "price", "count", "score"},
      std::vector<std::shared_ptr<const Type>>{
          std::make_shared<const ScalarType>(
              StreamDescriptor{1, ScalarKind::Int32}),
          std::make_shared<const ScalarType>(
              StreamDescriptor{2, ScalarKind::Int64}),
          std::make_shared<const ScalarType>(
              StreamDescriptor{3, ScalarKind::Int32}),
          std::make_shared<const ScalarType>(
              StreamDescriptor{4, ScalarKind::Float}),
      });
  const auto days = encodeChunk<int32_t>(
      std::array<int32_t, 4>{19'000, 19'001, 19'002, 19'003},
      EncodingType::Trivial);
  const auto prices = encodeChunk<int64_t>(
      std::array<int64_t, 4>{1'050, 2'099, 300, 45}, EncodingType::Trivial);
  const auto counts = encodeNullableChunk<int32_t>(
      {1, std::nullopt, -3, std::nullopt}, EncodingType::Trivial);
  const auto scores = encodeChunk<float>(
      std::array<float, 4>{1.5F, 2.25F, -0.5F, 8.0F}, EncodingType::Trivial);
  const std::array<std::string_view, 5> streams{
      std::string_view{}, days, prices, counts, scores};
  const auto requestedType = velox::ROW({
      {"event_date", velox::DATE()},
      {"amount", velox::DECIMAL(10, 2)},
      {"total", velox::BIGINT()},
      {"rating", velox::DOUBLE()},
  });
  StreamReader reader{type, pool_.get(), {.requestedType = requestedType}};
  EXPECT_EQ(reader.outputType()->toString(), requestedType->toString());
  velox::test::VectorMaker vectorMaker{pool_.get()};
  const auto expected = vectorMaker.rowVector(
      {"event_date", "amount", "total", "rating"},
      {
          vectorMaker.flatVector<int32_t>(
              {19'000, 19'001, 19'002, 19'003}, velox::DATE()),
          vectorMaker.flatVector<int64_t>(
              {1'050, 2'099, 300, 45}, velox::DECIMAL(10, 2)),
          vectorMaker.flatVectorNullable<int64_t>(
              {1, std::nullopt, -3, std::nullopt}),
          vectorMaker.flatVector<double>({1.5, 2.25, -0.5, 8.0}),
      });

  auto output = velox::BaseVector::create(requestedType, 3, pool_.get());
  const std::array<RowRange, 1> ranges{{{1, 4}}};
  runRead(reader, streams, ranges, /*outputOffset=*/0, output);
  velox::test::assertEqualVectors(expected->slice(1, 3), output);

  reader.setStreams(
      streams, /*streamBufferHolders=*/{}, /*alphabets=*/{}, /*options=*/{});
  velox::VectorPtr sequentialOutput;
  folly::coro::blockingWait(reader.co_next(4, sequentialOutput));
  EXPECT_EQ(sequentialOutput->type()->toString(), requestedType->toString());
  velox::test::assertEqualVectors(expected, sequentialOutput);
}

// Fails for a requested type that a column cannot read as.
TEST_F(StreamReaderTest, rejectsUnsupportedRequestedTypes) {
  const auto type = std::make_shared<const RowType>(
      StreamDescriptor{0, ScalarKind::Bool},
      std::vector<std::string>{"value"},
      std::vector<std::shared_ptr<const Type>>{
          std::make_shared<const ScalarType>(
              StreamDescriptor{1, ScalarKind::Int64}),
      });
  {
    // A DECIMAL of more than 18 digits takes 128 bits, which no column stores.
    NIMBLE_ASSERT_USER_THROW(
        (StreamReader{
            type,
            pool_.get(),
            {.requestedType = velox::ROW("value", velox::DECIMAL(20, 2))}}),
        "Unsupported type: HUGEINT");
  }
  {
    NIMBLE_ASSERT_THROW(
        (StreamReader{
            type,
            pool_.get(),
            {.requestedType = velox::ROW("value", velox::INTEGER())}}),
        "Provided schema doesn't match file schema");
  }
  {
    NIMBLE_ASSERT_THROW(
        (StreamReader{
            type,
            pool_.get(),
            {.requestedType = velox::ROW("value", velox::DOUBLE())}}),
        "Provided schema doesn't match file schema");
  }
}

// Fails for a requested type whose columns are not those of the schema.
TEST_F(StreamReaderTest, rejectsRequestedTypesNotMatchingSchema) {
  const auto type = std::make_shared<const RowType>(
      StreamDescriptor{0, ScalarKind::Bool},
      std::vector<std::string>{"first", "second"},
      std::vector<std::shared_ptr<const Type>>{
          std::make_shared<const ScalarType>(
              StreamDescriptor{1, ScalarKind::Int64}),
          std::make_shared<const ScalarType>(
              StreamDescriptor{2, ScalarKind::Int64}),
      });
  {
    const auto scalarType = std::make_shared<const ScalarType>(
        StreamDescriptor{0, ScalarKind::Int64});
    NIMBLE_ASSERT_USER_THROW(
        (StreamReader{
            scalarType, pool_.get(), {.requestedType = velox::BIGINT()}}),
        "A schema read as a requested type must be a Row");
  }
  {
    NIMBLE_ASSERT_USER_THROW(
        (StreamReader{type, pool_.get(), {.requestedType = velox::BIGINT()}}),
        "A requested type must be a ROW");
  }
  {
    NIMBLE_ASSERT_USER_THROW(
        (StreamReader{
            type,
            pool_.get(),
            {.requestedType = velox::ROW("first", velox::BIGINT())}}),
        "A requested type must have one column per schema column");
  }
  {
    NIMBLE_ASSERT_USER_THROW(
        (StreamReader{
            type,
            pool_.get(),
            {.requestedType =
                 velox::ROW({"first", "second", "third"}, velox::BIGINT())}}),
        "A requested type must have one column per schema column");
  }
}

TEST_F(StreamReaderTest, resizesShortRowChildren) {
  const auto stream =
      encodeChunk<int64_t>(std::vector<int64_t>{10, 11}, EncodingType::Trivial);
  const auto type = std::make_shared<const RowType>(
      StreamDescriptor{0, ScalarKind::Bool},
      std::vector<std::string>{"value"},
      std::vector<std::shared_ptr<const Type>>{
          std::make_shared<const ScalarType>(
              StreamDescriptor{1, ScalarKind::Int64}),
      });
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  const std::array<std::string_view, 2> streams{std::string_view{}, stream};
  auto output = velox::BaseVector::create(
      velox::ROW("value", velox::BIGINT()), 2, pool_.get());
  auto* row = output->as<velox::RowVector>();
  ASSERT_NE(row, nullptr);
  row->childAt(0)->resize(1);
  const std::array<RowRange, 1> ranges{{{0, 2}}};

  runRead(reader, streams, ranges, /*outputOffset=*/0, output);

  EXPECT_EQ(row->childAt(0)->size(), 2);
  EXPECT_EQ(
      row->childAt(0)->asFlatVector<int64_t>()->rawValues()[1], int64_t{11});
}

TEST_F(StreamReaderTest, readsNullableRows) {
  const auto presence = encodeChunk<bool>(
      std::array<bool, 6>{true, false, true, true, true, true},
      EncodingType::Trivial);
  const auto values = encodeChunk<int64_t>(
      std::array<int64_t, 5>{10, 12, 13, 14, 15}, EncodingType::Trivial);
  const auto type = std::make_shared<const RowType>(
      StreamDescriptor{0, ScalarKind::Bool},
      std::vector<std::string>{"value"},
      std::vector<std::shared_ptr<const Type>>{
          std::make_shared<const ScalarType>(
              StreamDescriptor{1, ScalarKind::Int64}),
      });
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  const std::array<std::string_view, 2> streams{presence, values};
  auto output = velox::BaseVector::create(
      velox::ROW("value", velox::BIGINT()), 5, pool_.get());
  const std::array<RowRange, 2> ranges{{{1, 4}, {5, 6}}};

  runRead(reader, streams, ranges, /*outputOffset=*/1, output);

  const auto* row = output->as<velox::RowVector>();
  ASSERT_NE(row, nullptr);
  const auto* child = row->childAt(0)->asFlatVector<int64_t>();
  ASSERT_NE(child, nullptr);
  std::vector<std::optional<int64_t>> actual;
  for (velox::vector_size_t i{1}; i < output->size(); ++i) {
    actual.push_back(
        row->isNullAt(i) ? std::nullopt
                         : std::optional<int64_t>{child->valueAt(i)});
  }
  EXPECT_EQ(
      actual, (std::vector<std::optional<int64_t>>{std::nullopt, 12, 13, 15}));
}

TEST_F(StreamReaderTest, readsAllNullRows) {
  const auto presence = encodeChunk<bool>(
      std::array<bool, 2>{false, false}, EncodingType::Trivial);
  const auto values =
      encodeChunk<int64_t>(std::array<int64_t, 0>{}, EncodingType::Trivial);
  const auto type = std::make_shared<const RowType>(
      StreamDescriptor{0, ScalarKind::Bool},
      std::vector<std::string>{"value"},
      std::vector<std::shared_ptr<const Type>>{
          std::make_shared<const ScalarType>(
              StreamDescriptor{1, ScalarKind::Int64}),
      });
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  const std::array<std::string_view, 2> streams{presence, values};
  auto output = velox::BaseVector::create(
      velox::ROW("value", velox::BIGINT()), 2, pool_.get());
  const std::array<RowRange, 1> ranges{{{0, 2}}};

  runRead(reader, streams, ranges, /*outputOffset=*/0, output);

  const auto* row = output->as<velox::RowVector>();
  ASSERT_NE(row, nullptr);
  EXPECT_TRUE(row->isNullAt(0));
  EXPECT_TRUE(row->isNullAt(1));
}

TEST_F(StreamReaderTest, readsNestedNullableRows) {
  const auto innerPresence = encodeChunk<bool>(
      std::array<bool, 4>{true, false, true, true}, EncodingType::Trivial);
  const auto values = encodeChunk<int64_t>(
      std::array<int64_t, 3>{10, 12, 13}, EncodingType::Trivial);
  const auto innerType = std::make_shared<const RowType>(
      StreamDescriptor{1, ScalarKind::Bool},
      std::vector<std::string>{"value"},
      std::vector<std::shared_ptr<const Type>>{
          std::make_shared<const ScalarType>(
              StreamDescriptor{2, ScalarKind::Int64}),
      });
  const auto type = std::make_shared<const RowType>(
      StreamDescriptor{0, ScalarKind::Bool},
      std::vector<std::string>{"nested"},
      std::vector<std::shared_ptr<const Type>>{innerType});
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  const std::array<std::string_view, 3> streams{
      std::string_view{}, innerPresence, values};
  auto output = velox::BaseVector::create(
      velox::ROW("nested", velox::ROW("value", velox::BIGINT())),
      4,
      pool_.get());
  const std::array<RowRange, 1> ranges{{{0, 4}}};

  runRead(reader, streams, ranges, /*outputOffset=*/0, output);

  const auto* outer = output->as<velox::RowVector>();
  ASSERT_NE(outer, nullptr);
  const auto* inner = outer->childAt(0)->as<velox::RowVector>();
  ASSERT_NE(inner, nullptr);
  const auto* child = inner->childAt(0)->asFlatVector<int64_t>();
  ASSERT_NE(child, nullptr);
  std::vector<std::optional<int64_t>> actual;
  for (velox::vector_size_t i{0}; i < output->size(); ++i) {
    actual.push_back(
        inner->isNullAt(i) ? std::nullopt
                           : std::optional<int64_t>{child->valueAt(i)});
  }
  EXPECT_EQ(
      actual, (std::vector<std::optional<int64_t>>{10, std::nullopt, 12, 13}));
}

TEST_F(StreamReaderTest, readsRandomNullableRowsAndProjections) {
  constexpr uint32_t kSeed{8'675'309};
  std::mt19937 rng{kSeed};
  for (uint32_t iteration{0}; iteration < 100; ++iteration) {
    SCOPED_TRACE(
        ::testing::Message()
        << "seed=" << kSeed << ", iteration=" << iteration);
    const uint32_t rowCount{1 + static_cast<uint32_t>(rng() % 128)};
    const uint32_t nullModulo{1 + static_cast<uint32_t>(rng() % 8)};
    const uint32_t projectionMask{1 + static_cast<uint32_t>(rng() % 3)};
    Vector<bool> isNonNull{pool_.get(), rowCount};
    std::vector<int64_t> firstValues;
    std::vector<int32_t> secondValues;
    for (uint32_t row{0}; row < rowCount; ++row) {
      isNonNull[row] = rng() % nullModulo != 0;
      if (isNonNull[row]) {
        firstValues.push_back(static_cast<int64_t>(row) * 10 + 1);
        secondValues.push_back(static_cast<int32_t>(row) * 10 + 2);
      }
    }

    std::vector<std::string> names;
    std::vector<std::shared_ptr<const Type>> childTypes;
    std::vector<velox::TypePtr> outputTypes;
    std::vector<std::string> encodedStreams;
    encodedStreams.push_back(
        encodeChunk<bool>(
            std::span<const bool>{isNonNull.data(), isNonNull.size()},
            EncodingType::Trivial));
    if (projectionMask & 1) {
      names.emplace_back("first");
      childTypes.push_back(
          std::make_shared<const ScalarType>(
              StreamDescriptor{1, ScalarKind::Int64}));
      outputTypes.push_back(velox::BIGINT());
      encodedStreams.push_back(
          encodeChunk<int64_t>(firstValues, EncodingType::Trivial));
    }
    if (projectionMask & 2) {
      names.emplace_back("second");
      childTypes.push_back(
          std::make_shared<const ScalarType>(
              StreamDescriptor{2, ScalarKind::Int32}));
      outputTypes.push_back(velox::INTEGER());
      encodedStreams.push_back(
          encodeChunk<int32_t>(secondValues, EncodingType::Trivial));
    }
    const auto type = std::make_shared<const RowType>(
        StreamDescriptor{0, ScalarKind::Bool}, names, childTypes);
    StreamReader reader{type, pool_.get(), /*options=*/{}};
    std::vector<std::string_view> streams;
    streams.reserve(encodedStreams.size());
    for (const auto& stream : encodedStreams) {
      streams.push_back(stream);
    }
    const auto ranges = makeRandomRanges(rowCount, rng);
    velox::vector_size_t numSelectedRows{0};
    for (const auto& range : ranges) {
      numSelectedRows += static_cast<velox::vector_size_t>(range.numRows());
    }
    const auto outputOffset = static_cast<velox::vector_size_t>(rng() % 4);
    auto output = velox::BaseVector::create(
        velox::ROW(names, outputTypes),
        outputOffset + numSelectedRows,
        pool_.get());

    runRead(reader, streams, ranges, outputOffset, output);

    const auto* row = output->as<velox::RowVector>();
    ASSERT_NE(row, nullptr);
    std::vector<std::optional<int64_t>> actualFirst;
    std::vector<std::optional<int32_t>> actualSecond;
    std::vector<std::optional<int64_t>> expectedFirst;
    std::vector<std::optional<int32_t>> expectedSecond;
    velox::vector_size_t outputRow{outputOffset};
    for (const auto& range : ranges) {
      for (uint32_t sourceRow{range.startRow}; sourceRow < range.endRow;
           ++sourceRow, ++outputRow) {
        if (projectionMask & 1) {
          expectedFirst.push_back(
              isNonNull[sourceRow]
                  ? std::optional<
                        int64_t>{static_cast<int64_t>(sourceRow) * 10 + 1}
                  : std::nullopt);
          const auto* child = row->childAt(0)->asFlatVector<int64_t>();
          actualFirst.push_back(
              row->isNullAt(outputRow)
                  ? std::nullopt
                  : std::optional<int64_t>{child->valueAt(outputRow)});
        }
        if (projectionMask & 2) {
          expectedSecond.push_back(
              isNonNull[sourceRow]
                  ? std::optional<
                        int32_t>{static_cast<int32_t>(sourceRow) * 10 + 2}
                  : std::nullopt);
          const auto childIndex = projectionMask & 1 ? 1 : 0;
          const auto* child = row->childAt(childIndex)->asFlatVector<int32_t>();
          actualSecond.push_back(
              row->isNullAt(outputRow)
                  ? std::nullopt
                  : std::optional<int32_t>{child->valueAt(outputRow)});
        }
      }
    }
    EXPECT_EQ(actualFirst, expectedFirst);
    EXPECT_EQ(actualSecond, expectedSecond);
  }
}

TEST_F(StreamReaderTest, readsSelectedTimestamps) {
  const auto micros = encodeNullableChunk<int64_t>(
      {1'000'001, std::nullopt, -1, 2'000'003}, EncodingType::Trivial);
  const auto nanos = encodeChunk<uint16_t>(
      std::array<uint16_t, 3>{2, 999, 4}, EncodingType::Trivial);
  const auto type = std::make_shared<const TimestampMicroNanoType>(
      StreamDescriptor{0, ScalarKind::Int64},
      StreamDescriptor{1, ScalarKind::UInt16});
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  const std::array<std::string_view, 2> streams{micros, nanos};
  auto output = velox::BaseVector::create(velox::TIMESTAMP(), 3, pool_.get());
  const std::array<RowRange, 2> ranges{{{0, 2}, {3, 4}}};

  runRead(reader, streams, ranges, /*outputOffset=*/0, output);

  const auto* timestamps = output->asFlatVector<velox::Timestamp>();
  ASSERT_NE(timestamps, nullptr);
  EXPECT_FALSE(timestamps->isNullAt(0));
  EXPECT_TRUE(timestamps->isNullAt(1));
  EXPECT_FALSE(timestamps->isNullAt(2));
  EXPECT_EQ(timestamps->valueAt(0), velox::Timestamp(1, 1'002));
  EXPECT_EQ(timestamps->valueAt(2), velox::Timestamp(2, 3'004));
}

TEST_F(StreamReaderTest, readsSelectedArrays) {
  const auto lengths = encodeNullableChunk<uint32_t>(
      {2, std::nullopt, 0, 1, 2}, EncodingType::Trivial);
  const auto elements = encodeChunk<int64_t>(
      std::array<int64_t, 5>{10, 11, 13, 14, 15}, EncodingType::Trivial);
  const auto type = std::make_shared<const ArrayType>(
      StreamDescriptor{0, ScalarKind::UInt32},
      std::make_shared<const ScalarType>(
          StreamDescriptor{1, ScalarKind::Int64}));
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  const std::array<std::string_view, 2> streams{lengths, elements};
  auto output =
      velox::BaseVector::create(velox::ARRAY(velox::BIGINT()), 4, pool_.get());
  const std::array<RowRange, 2> ranges{{{1, 2}, {3, 5}}};

  runRead(reader, streams, ranges, /*outputOffset=*/1, output);

  using NullableArray = std::optional<std::vector<int64_t>>;
  EXPECT_THAT(
      readArrays(output, /*offset=*/1, /*count=*/3),
      ::testing::ElementsAre(
          NullableArray{std::nullopt},
          NullableArray{{13}},
          NullableArray{{14, 15}}));
}

TEST_F(StreamReaderTest, readsArraysAcrossEncodingChunks) {
  // The lengths stream splits after row 2 and the elements stream after its
  // fourth element. Reading row 4 needs the lengths of rows 0-3 from both
  // chunks, and its elements cross the elements stream's chunk boundary.
  const auto lengths = encodeNullableChunk<uint32_t>(
                           {2, std::nullopt, 1}, EncodingType::Trivial) +
      encodeNullableChunk<uint32_t>({0, 2}, EncodingType::Trivial);
  const auto elements =
      encodeChunk<int64_t>(
          std::array<int64_t, 4>{10, 11, 12, 14}, EncodingType::Trivial) +
      encodeChunk<int64_t>(std::array<int64_t, 1>{15}, EncodingType::Trivial);
  const auto type = std::make_shared<const ArrayType>(
      StreamDescriptor{0, ScalarKind::UInt32},
      std::make_shared<const ScalarType>(
          StreamDescriptor{1, ScalarKind::Int64}));
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  const std::array<std::string_view, 2> streams{lengths, elements};
  auto output =
      velox::BaseVector::create(velox::ARRAY(velox::BIGINT()), 3, pool_.get());
  const std::array<RowRange, 2> ranges{{{1, 3}, {4, 5}}};

  runRead(reader, streams, ranges, /*outputOffset=*/0, output);

  using NullableArray = std::optional<std::vector<int64_t>>;
  EXPECT_THAT(
      readArrays(output, /*offset=*/0, /*count=*/3),
      ::testing::ElementsAre(
          NullableArray{std::nullopt},
          NullableArray{{12}},
          NullableArray{{14, 15}}));
}

TEST_F(StreamReaderTest, readsRandomArrays) {
  constexpr uint32_t kSeed{2'236'067};
  std::mt19937 rng{kSeed};
  for (uint32_t iteration{0}; iteration < 100; ++iteration) {
    SCOPED_TRACE(
        ::testing::Message()
        << "seed=" << kSeed << ", iteration=" << iteration);
    const uint32_t numRows{1 + static_cast<uint32_t>(rng() % 128)};
    std::vector<std::optional<std::vector<int64_t>>> arrays;
    std::vector<std::optional<uint32_t>> lengths;
    std::vector<int64_t> elements;
    arrays.reserve(numRows);
    lengths.reserve(numRows);
    for (uint32_t row{0}; row < numRows; ++row) {
      if (rng() % 5 == 0) {
        arrays.emplace_back(std::nullopt);
        lengths.emplace_back(std::nullopt);
        continue;
      }
      const uint32_t numElements{static_cast<uint32_t>(rng() % 6)};
      std::vector<int64_t> rowValues;
      rowValues.reserve(numElements);
      for (uint32_t i{0}; i < numElements; ++i) {
        const int64_t value{static_cast<int64_t>(row) * 10 + i};
        rowValues.push_back(value);
        elements.push_back(value);
      }
      arrays.emplace_back(std::move(rowValues));
      lengths.emplace_back(numElements);
    }

    const auto lengthsStream =
        encodeNullableChunk<uint32_t>(lengths, EncodingType::Trivial);
    const auto elementsStream =
        encodeChunk<int64_t>(elements, EncodingType::Trivial);
    const auto type = std::make_shared<const ArrayType>(
        StreamDescriptor{0, ScalarKind::UInt32},
        std::make_shared<const ScalarType>(
            StreamDescriptor{1, ScalarKind::Int64}));
    StreamReader reader{type, pool_.get(), /*options=*/{}};
    const std::array<std::string_view, 2> streams{
        lengthsStream, elementsStream};
    const auto ranges = makeRandomRanges(numRows, rng);
    velox::vector_size_t numSelectedRows{0};
    std::vector<std::optional<std::vector<int64_t>>> expected;
    for (const auto& range : ranges) {
      numSelectedRows += static_cast<velox::vector_size_t>(range.numRows());
      expected.insert(
          expected.end(),
          arrays.begin() + range.startRow,
          arrays.begin() + range.endRow);
    }
    const auto outputOffset = static_cast<velox::vector_size_t>(rng() % 4);
    auto output = velox::BaseVector::create(
        velox::ARRAY(velox::BIGINT()),
        outputOffset + numSelectedRows,
        pool_.get());

    runRead(reader, streams, ranges, outputOffset, output);

    EXPECT_THAT(
        readArrays(output, outputOffset, numSelectedRows),
        ::testing::ElementsAreArray(expected));
  }
}

TEST_F(StreamReaderTest, readsSelectedMaps) {
  const auto lengths = encodeNullableChunk<uint32_t>(
      {1, std::nullopt, 0, 2}, EncodingType::Trivial);
  const auto keys = encodeChunk<std::string_view>(
      std::array<std::string_view, 3>{"a", "b", "c"}, EncodingType::Trivial);
  const auto values = encodeChunk<int64_t>(
      std::array<int64_t, 3>{10, 20, 30}, EncodingType::Trivial);
  const auto type = std::make_shared<const MapType>(
      StreamDescriptor{0, ScalarKind::UInt32},
      std::make_shared<const ScalarType>(
          StreamDescriptor{1, ScalarKind::String}),
      std::make_shared<const ScalarType>(
          StreamDescriptor{2, ScalarKind::Int64}));
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  const std::array<std::string_view, 3> streams{lengths, keys, values};
  auto output = velox::BaseVector::create(
      velox::MAP(velox::VARCHAR(), velox::BIGINT()), 3, pool_.get());
  const std::array<RowRange, 2> ranges{{{0, 2}, {3, 4}}};

  runRead(reader, streams, ranges, /*outputOffset=*/0, output);

  using MapEntries = std::vector<std::pair<std::string, int64_t>>;
  using NullableMap = std::optional<MapEntries>;
  EXPECT_THAT(
      readMaps(output, /*offset=*/0, /*count=*/3),
      ::testing::ElementsAre(
          NullableMap{MapEntries{{"a", 10}}},
          NullableMap{std::nullopt},
          NullableMap{MapEntries{{"b", 20}, {"c", 30}}}));
}

TEST_F(StreamReaderTest, readsSelectedDeduplicatedArrays) {
  const auto offsets = encodeNullableChunk<uint32_t>(
      {0, 0, std::nullopt, 1, 2}, EncodingType::Trivial);
  const auto lengths = encodeChunk<uint32_t>(
      std::array<uint32_t, 3>{2, 1, 2}, EncodingType::Trivial);
  const auto elements = encodeChunk<int64_t>(
      std::array<int64_t, 5>{10, 11, 13, 14, 15}, EncodingType::Trivial);
  const auto type = std::make_shared<const ArrayWithOffsetsType>(
      StreamDescriptor{0, ScalarKind::UInt32},
      StreamDescriptor{1, ScalarKind::UInt32},
      std::make_shared<const ScalarType>(
          StreamDescriptor{2, ScalarKind::Int64}));
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  const std::array<std::string_view, 3> streams{offsets, lengths, elements};
  auto output =
      velox::BaseVector::create(velox::ARRAY(velox::BIGINT()), 2, pool_.get());
  const std::array<RowRange, 2> ranges{{{1, 2}, {4, 5}}};

  runRead(reader, streams, ranges, /*outputOffset=*/0, output);

  using NullableArray = std::optional<std::vector<int64_t>>;
  EXPECT_THAT(
      readArrays(output, /*offset=*/0, /*count=*/2),
      ::testing::ElementsAre(NullableArray{{10, 11}}, NullableArray{{14, 15}}));
}

TEST_F(StreamReaderTest, readsSelectedSlidingWindowArrays) {
  // Rows 0, 1, 3 and 4 are the windows [10, 11, 12], [11, 12, 13], [11, 12]
  // and [13] over one elements stream. Row 2 is null.
  const auto offsets = encodeNullableChunk<uint32_t>(
      {0, 1, std::nullopt, 1, 3}, EncodingType::Trivial);
  const auto lengths = encodeChunk<uint32_t>(
      std::array<uint32_t, 4>{3, 3, 2, 1}, EncodingType::Trivial);
  const auto elements = encodeChunk<int64_t>(
      std::array<int64_t, 4>{10, 11, 12, 13}, EncodingType::Trivial);
  const auto type = std::make_shared<const SlidingWindowArrayType>(
      StreamDescriptor{0, ScalarKind::UInt32},
      StreamDescriptor{1, ScalarKind::UInt32},
      std::make_shared<const ScalarType>(
          StreamDescriptor{2, ScalarKind::Int64}));
  const std::array<std::string_view, 3> streams{offsets, lengths, elements};
  using NullableArray = std::optional<std::vector<int64_t>>;

  {
    // Rows 3 and 4 fall inside the window of row 1, so all three rows share
    // the three output elements [11, 12, 13].
    StreamReader reader{type, pool_.get(), /*options=*/{}};
    auto output = velox::BaseVector::create(
        velox::ARRAY(velox::BIGINT()), 4, pool_.get());
    const std::array<RowRange, 2> ranges{{{1, 3}, {3, 5}}};
    runRead(reader, streams, ranges, /*outputOffset=*/0, output);
    EXPECT_THAT(
        readArrays(output, /*offset=*/0, /*count=*/4),
        ::testing::ElementsAre(
            NullableArray{{11, 12, 13}},
            NullableArray{std::nullopt},
            NullableArray{{11, 12}},
            NullableArray{{13}}));
    EXPECT_EQ(output->as<velox::ArrayVector>()->elements()->size(), 3);
  }
  {
    // Row 4 starts where the window of row 0 ends, so its element is staged
    // as a separate range.
    StreamReader reader{type, pool_.get(), /*options=*/{}};
    auto output = velox::BaseVector::create(
        velox::ARRAY(velox::BIGINT()), 2, pool_.get());
    const std::array<RowRange, 2> ranges{{{0, 1}, {4, 5}}};
    runRead(reader, streams, ranges, /*outputOffset=*/0, output);
    EXPECT_THAT(
        readArrays(output, /*offset=*/0, /*count=*/2),
        ::testing::ElementsAre(
            NullableArray{{10, 11, 12}}, NullableArray{{13}}));
    EXPECT_EQ(output->as<velox::ArrayVector>()->elements()->size(), 4);
  }
}

// The index projector fills one output stripe by stripe, so the rows of a
// stripe go after the rows and elements of the stripes before it.
TEST_F(StreamReaderTest, readsSelectedSlidingWindowArraysAcrossStripes) {
  const auto type = std::make_shared<const SlidingWindowArrayType>(
      StreamDescriptor{0, ScalarKind::UInt32},
      StreamDescriptor{1, ScalarKind::UInt32},
      std::make_shared<const ScalarType>(
          StreamDescriptor{2, ScalarKind::Int64}));
  // The first stripe holds the rows [1, 2] and [2, 3].
  const auto firstOffsets =
      encodeNullableChunk<uint32_t>({0, 1}, EncodingType::Trivial);
  const auto firstLengths = encodeChunk<uint32_t>(
      std::array<uint32_t, 2>{2, 2}, EncodingType::Trivial);
  const auto firstElements = encodeChunk<int64_t>(
      std::array<int64_t, 3>{1, 2, 3}, EncodingType::Trivial);
  // The second stripe holds the rows [7, 8], null, [] and [8]. Its window
  // starts count from 0 again.
  const auto secondOffsets = encodeNullableChunk<uint32_t>(
      {0, std::nullopt, 0, 1}, EncodingType::Trivial);
  const auto secondLengths = encodeChunk<uint32_t>(
      std::array<uint32_t, 3>{2, 0, 1}, EncodingType::Trivial);
  const auto secondElements =
      encodeChunk<int64_t>(std::array<int64_t, 2>{7, 8}, EncodingType::Trivial);
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  auto output =
      velox::BaseVector::create(velox::ARRAY(velox::BIGINT()), 5, pool_.get());

  const std::array<std::string_view, 3> firstStreams{
      firstOffsets, firstLengths, firstElements};
  reader.setStreams(
      firstStreams,
      /*streamBufferHolders=*/{},
      /*alphabets=*/{},
      /*options=*/{});
  runRead(
      reader,
      std::array<RowRange, 1>{{{0, 2}}},
      /*outputOffset=*/0,
      output);
  // Skips the null row 1 of the second stripe.
  const std::array<std::string_view, 3> secondStreams{
      secondOffsets, secondLengths, secondElements};
  reader.setStreams(
      secondStreams,
      /*streamBufferHolders=*/{},
      /*alphabets=*/{},
      /*options=*/{});
  runRead(
      reader,
      std::array<RowRange, 2>{{{0, 1}, {2, 4}}},
      /*outputOffset=*/2,
      output);

  using NullableArray = std::optional<std::vector<int64_t>>;
  EXPECT_THAT(
      readArrays(output, /*offset=*/0, /*count=*/5),
      ::testing::ElementsAre(
          NullableArray{{1, 2}},
          NullableArray{{2, 3}},
          NullableArray{{7, 8}},
          NullableArray{std::vector<int64_t>{}},
          NullableArray{{8}}));
  EXPECT_EQ(output->as<velox::ArrayVector>()->elements()->size(), 5);
}

// A selection of only null and empty rows reads no elements.
TEST_F(StreamReaderTest, readsSelectedSlidingWindowArraysWithoutElements) {
  // Rows 0 to 3 are [10, 11], [], null and [12].
  const auto offsets = encodeNullableChunk<uint32_t>(
      {0, 0, std::nullopt, 2}, EncodingType::Trivial);
  const auto lengths = encodeChunk<uint32_t>(
      std::array<uint32_t, 3>{2, 0, 1}, EncodingType::Trivial);
  const auto elements = encodeChunk<int64_t>(
      std::array<int64_t, 3>{10, 11, 12}, EncodingType::Trivial);
  const auto type = std::make_shared<const SlidingWindowArrayType>(
      StreamDescriptor{0, ScalarKind::UInt32},
      StreamDescriptor{1, ScalarKind::UInt32},
      std::make_shared<const ScalarType>(
          StreamDescriptor{2, ScalarKind::Int64}));
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  const std::array<std::string_view, 3> streams{offsets, lengths, elements};
  auto output =
      velox::BaseVector::create(velox::ARRAY(velox::BIGINT()), 2, pool_.get());

  runRead(
      reader,
      streams,
      std::array<RowRange, 1>{{{1, 3}}},
      /*outputOffset=*/0,
      output);

  using NullableArray = std::optional<std::vector<int64_t>>;
  EXPECT_THAT(
      readArrays(output, /*offset=*/0, /*count=*/2),
      ::testing::ElementsAre(
          NullableArray{std::vector<int64_t>{}}, NullableArray{std::nullopt}));
  EXPECT_EQ(output->as<velox::ArrayVector>()->elements()->size(), 0);
}

// Sequential reads keep the tail of the last batch, so a row can start inside
// it. A skip passes over windows without reading their elements.
TEST_F(StreamReaderTest, readsSequentialSlidingWindowArrays) {
  // Rows 0 to 7 are [10, 11, 12], [11, 12, 13], null, [], [12, 13, 14],
  // [14, 15], [15] and [16, 17] over one elements stream. The empty row 3
  // keeps the window start of row 1, as the writer stores it.
  const auto offsets = encodeNullableChunk<uint32_t>(
      {0, 1, std::nullopt, 1, 2, 4, 5, 6}, EncodingType::Trivial);
  const auto lengths = encodeChunk<uint32_t>(
      std::array<uint32_t, 7>{3, 3, 0, 3, 2, 1, 2}, EncodingType::Trivial);
  const auto elements = encodeChunk<int64_t>(
      std::array<int64_t, 8>{10, 11, 12, 13, 14, 15, 16, 17},
      EncodingType::Trivial);
  const auto type = std::make_shared<const SlidingWindowArrayType>(
      StreamDescriptor{0, ScalarKind::UInt32},
      StreamDescriptor{1, ScalarKind::UInt32},
      std::make_shared<const ScalarType>(
          StreamDescriptor{2, ScalarKind::Int64}));
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  const std::array<std::string_view, 3> streams{offsets, lengths, elements};
  using NullableArray = std::optional<std::vector<int64_t>>;
  velox::VectorPtr output;

  reader.setStreams(
      streams, /*streamBufferHolders=*/{}, /*alphabets=*/{}, /*options=*/{});
  folly::coro::blockingWait(reader.co_next(2, output));
  EXPECT_THAT(
      readArrays(output, /*offset=*/0, /*count=*/2),
      ::testing::ElementsAre(
          NullableArray{{10, 11, 12}}, NullableArray{{11, 12, 13}}));
  // The two rows share the elements [10, 11, 12, 13].
  EXPECT_EQ(output->as<velox::ArrayVector>()->elements()->size(), 4);

  // Row 4 starts inside the window of row 1, which the last batch read.
  folly::coro::blockingWait(reader.co_next(3, output));
  EXPECT_THAT(
      readArrays(output, /*offset=*/0, /*count=*/3),
      ::testing::ElementsAre(
          NullableArray{std::nullopt},
          NullableArray{std::vector<int64_t>{}},
          NullableArray{{12, 13, 14}}));

  // Skipping rows 5 and 6 leaves element 15 unread, so the next batch skips
  // it in the elements stream.
  folly::coro::blockingWait(reader.co_skip(2));
  folly::coro::blockingWait(reader.co_next(1, output));
  EXPECT_THAT(
      readArrays(output, /*offset=*/0, /*count=*/1),
      ::testing::ElementsAre(NullableArray{{16, 17}}));

  // Binding the stripe again rewinds the reader, tail included.
  reader.setStreams(
      streams, /*streamBufferHolders=*/{}, /*alphabets=*/{}, /*options=*/{});
  folly::coro::blockingWait(reader.co_skip(1));
  folly::coro::blockingWait(reader.co_next(7, output));
  EXPECT_THAT(
      readArrays(output, /*offset=*/0, /*count=*/7),
      ::testing::ElementsAre(
          NullableArray{{11, 12, 13}},
          NullableArray{std::nullopt},
          NullableArray{std::vector<int64_t>{}},
          NullableArray{{12, 13, 14}},
          NullableArray{{14, 15}},
          NullableArray{{15}},
          NullableArray{{16, 17}}));
}

// String elements longer than the inline size of a StringView live in string
// buffers. A row that starts in the tail of the last batch reads them from
// the tail.
TEST_F(StreamReaderTest, readsSlidingWindowArraysWithStringElements) {
  // Rows 0 to 2 are [a, b], [b, c] and [c, d] over one elements stream, where
  // each letter stands for a 16-character string.
  const std::array<std::string, 4> values{
      std::string(16, 'a'),
      std::string(16, 'b'),
      std::string(16, 'c'),
      std::string(16, 'd'),
  };
  const auto offsets =
      encodeNullableChunk<uint32_t>({0, 1, 2}, EncodingType::Trivial);
  const auto lengths = encodeChunk<uint32_t>(
      std::array<uint32_t, 3>{2, 2, 2}, EncodingType::Trivial);
  const auto elements = encodeChunk<std::string_view>(
      std::array<std::string_view, 4>{
          values[0], values[1], values[2], values[3]},
      EncodingType::Trivial);
  const auto type = std::make_shared<const SlidingWindowArrayType>(
      StreamDescriptor{0, ScalarKind::UInt32},
      StreamDescriptor{1, ScalarKind::UInt32},
      std::make_shared<const ScalarType>(
          StreamDescriptor{2, ScalarKind::String}));
  const std::array<std::string_view, 3> streams{offsets, lengths, elements};
  const auto readStringArrays = [](const velox::VectorPtr& output) {
    const auto* arrays = output->as<velox::ArrayVector>();
    NIMBLE_CHECK_NOT_NULL(arrays);
    const auto* strings = arrays->elements()->asFlatVector<velox::StringView>();
    NIMBLE_CHECK_NOT_NULL(strings);
    std::vector<std::vector<std::string>> result;
    for (velox::vector_size_t row{0}; row < arrays->size(); ++row) {
      std::vector<std::string> array;
      for (velox::vector_size_t i{0}; i < arrays->sizeAt(row); ++i) {
        array.push_back(strings->valueAt(arrays->offsetAt(row) + i).str());
      }
      result.push_back(std::move(array));
    }
    return result;
  };
  using Strings = std::vector<std::string>;

  {
    // Row 2 starts in the tail of the first batch.
    StreamReader reader{type, pool_.get(), /*options=*/{}};
    reader.setStreams(
        streams, /*streamBufferHolders=*/{}, /*alphabets=*/{}, /*options=*/{});
    velox::VectorPtr output;
    folly::coro::blockingWait(reader.co_next(2, output));
    EXPECT_THAT(
        readStringArrays(output),
        ::testing::ElementsAre(
            Strings{values[0], values[1]}, Strings{values[1], values[2]}));
    folly::coro::blockingWait(reader.co_next(1, output));
    EXPECT_THAT(
        readStringArrays(output),
        ::testing::ElementsAre(Strings{values[2], values[3]}));
  }
  {
    StreamReader reader{type, pool_.get(), /*options=*/{}};
    auto output = velox::BaseVector::create(
        velox::ARRAY(velox::VARCHAR()), 2, pool_.get());
    runRead(
        reader,
        streams,
        std::array<RowRange, 2>{{{0, 1}, {2, 3}}},
        /*outputOffset=*/0,
        output);
    EXPECT_THAT(
        readStringArrays(output),
        ::testing::ElementsAre(
            Strings{values[0], values[1]}, Strings{values[2], values[3]}));
  }
}

TEST_F(StreamReaderTest, readsSelectedSlidingWindowMaps) {
  const auto offsets = encodeNullableChunk<uint32_t>(
      {0, 0, std::nullopt, 2, 2}, EncodingType::Trivial);
  const auto lengths = encodeChunk<uint32_t>(
      std::array<uint32_t, 4>{2, 2, 1, 1}, EncodingType::Trivial);
  const auto keys = encodeChunk<std::string_view>(
      std::array<std::string_view, 3>{"a", "b", "c"}, EncodingType::Trivial);
  const auto values = encodeChunk<int64_t>(
      std::array<int64_t, 3>{10, 20, 30}, EncodingType::Trivial);
  const auto type = std::make_shared<const SlidingWindowMapType>(
      StreamDescriptor{0, ScalarKind::UInt32},
      StreamDescriptor{1, ScalarKind::UInt32},
      std::make_shared<const ScalarType>(
          StreamDescriptor{2, ScalarKind::String}),
      std::make_shared<const ScalarType>(
          StreamDescriptor{3, ScalarKind::Int64}));
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  const std::array<std::string_view, 4> streams{offsets, lengths, keys, values};
  auto output = velox::BaseVector::create(
      velox::MAP(velox::VARCHAR(), velox::BIGINT()), 3, pool_.get());
  const std::array<RowRange, 2> ranges{{{1, 3}, {4, 5}}};

  runRead(reader, streams, ranges, /*outputOffset=*/0, output);

  using MapEntries = std::vector<std::pair<std::string, int64_t>>;
  using NullableMap = std::optional<MapEntries>;
  EXPECT_THAT(
      readMaps(output, /*offset=*/0, /*count=*/3),
      ::testing::ElementsAre(
          NullableMap{MapEntries{{"a", 10}, {"b", 20}}},
          NullableMap{std::nullopt},
          NullableMap{MapEntries{{"c", 30}}}));
}

// Selecting two rows of one deduplicated run has to place the elements once
// and point both rows at them.
TEST_F(StreamReaderTest, readsSelectedDeduplicatedArraysSharingOneRun) {
  const auto offsets = encodeNullableChunk<uint32_t>(
      {0, 0, std::nullopt, 1, 2}, EncodingType::Trivial);
  const auto lengths = encodeChunk<uint32_t>(
      std::array<uint32_t, 3>{2, 1, 2}, EncodingType::Trivial);
  const auto elements = encodeChunk<int64_t>(
      std::array<int64_t, 5>{10, 11, 13, 14, 15}, EncodingType::Trivial);
  const auto type = std::make_shared<const ArrayWithOffsetsType>(
      StreamDescriptor{0, ScalarKind::UInt32},
      StreamDescriptor{1, ScalarKind::UInt32},
      std::make_shared<const ScalarType>(
          StreamDescriptor{2, ScalarKind::Int64}));
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  const std::array<std::string_view, 3> streams{offsets, lengths, elements};
  auto output =
      velox::BaseVector::create(velox::ARRAY(velox::BIGINT()), 3, pool_.get());
  // Rows 0 and 1 share a run; row 3 starts a later one.
  const std::array<RowRange, 2> ranges{{{0, 2}, {3, 4}}};

  runRead(reader, streams, ranges, /*outputOffset=*/0, output);

  using NullableArray = std::optional<std::vector<int64_t>>;
  EXPECT_THAT(
      readArrays(output, /*offset=*/0, /*count=*/3),
      ::testing::ElementsAre(
          NullableArray{{10, 11}},
          NullableArray{{10, 11}},
          NullableArray{{13}}));
  const auto* arrays = output->as<velox::ArrayVector>();
  ASSERT_NE(arrays, nullptr);
  // The shared run is stored once rather than copied per row.
  EXPECT_EQ(arrays->offsetAt(0), arrays->offsetAt(1));
  EXPECT_EQ(arrays->elements()->size(), 3);
}

// A run may carry no elements, and rows sharing it stay non-null and empty.
TEST_F(StreamReaderTest, readsSelectedDeduplicatedArraysWithEmptyRun) {
  const auto offsets =
      encodeNullableChunk<uint32_t>({0, 1, 1}, EncodingType::Trivial);
  const auto lengths = encodeChunk<uint32_t>(
      std::array<uint32_t, 2>{2, 0}, EncodingType::Trivial);
  const auto elements = encodeChunk<int64_t>(
      std::array<int64_t, 2>{10, 11}, EncodingType::Trivial);
  const auto type = std::make_shared<const ArrayWithOffsetsType>(
      StreamDescriptor{0, ScalarKind::UInt32},
      StreamDescriptor{1, ScalarKind::UInt32},
      std::make_shared<const ScalarType>(
          StreamDescriptor{2, ScalarKind::Int64}));
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  const std::array<std::string_view, 3> streams{offsets, lengths, elements};
  auto output =
      velox::BaseVector::create(velox::ARRAY(velox::BIGINT()), 3, pool_.get());
  const std::array<RowRange, 1> ranges{{{0, 3}}};

  runRead(reader, streams, ranges, /*outputOffset=*/0, output);

  using NullableArray = std::optional<std::vector<int64_t>>;
  EXPECT_THAT(
      readArrays(output, /*offset=*/0, /*count=*/3),
      ::testing::ElementsAre(
          NullableArray{{10, 11}},
          NullableArray{std::vector<int64_t>{}},
          NullableArray{std::vector<int64_t>{}}));
}

// Every selected row being null leaves no run, so the lengths stream is never
// read and the rows still come back null.
TEST_F(StreamReaderTest, readsSelectedDeduplicatedArraysWithAllNullRows) {
  const auto offsets = encodeNullableChunk<uint32_t>(
      {std::nullopt, std::nullopt, std::nullopt}, EncodingType::Trivial);
  const auto lengths =
      encodeChunk<uint32_t>(std::array<uint32_t, 1>{2}, EncodingType::Trivial);
  const auto elements = encodeChunk<int64_t>(
      std::array<int64_t, 2>{10, 11}, EncodingType::Trivial);
  const auto type = std::make_shared<const ArrayWithOffsetsType>(
      StreamDescriptor{0, ScalarKind::UInt32},
      StreamDescriptor{1, ScalarKind::UInt32},
      std::make_shared<const ScalarType>(
          StreamDescriptor{2, ScalarKind::Int64}));
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  const std::array<std::string_view, 3> streams{offsets, lengths, elements};
  auto output =
      velox::BaseVector::create(velox::ARRAY(velox::BIGINT()), 2, pool_.get());
  const std::array<RowRange, 1> ranges{{{1, 3}}};

  runRead(reader, streams, ranges, /*outputOffset=*/0, output);

  using NullableArray = std::optional<std::vector<int64_t>>;
  EXPECT_THAT(
      readArrays(output, /*offset=*/0, /*count=*/2),
      ::testing::ElementsAre(
          NullableArray{std::nullopt}, NullableArray{std::nullopt}));
}

// Deduplicated rows are written in place, so a second read has to land past
// the rows and elements the first one placed.
TEST_F(StreamReaderTest, readsSelectedDeduplicatedArraysAtOutputOffset) {
  const auto offsets = encodeNullableChunk<uint32_t>(
      {0, 0, std::nullopt, 1, 2}, EncodingType::Trivial);
  const auto lengths = encodeChunk<uint32_t>(
      std::array<uint32_t, 3>{2, 1, 2}, EncodingType::Trivial);
  const auto elements = encodeChunk<int64_t>(
      std::array<int64_t, 5>{10, 11, 13, 14, 15}, EncodingType::Trivial);
  const auto type = std::make_shared<const ArrayWithOffsetsType>(
      StreamDescriptor{0, ScalarKind::UInt32},
      StreamDescriptor{1, ScalarKind::UInt32},
      std::make_shared<const ScalarType>(
          StreamDescriptor{2, ScalarKind::Int64}));
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  const std::array<std::string_view, 3> streams{offsets, lengths, elements};
  auto output =
      velox::BaseVector::create(velox::ARRAY(velox::BIGINT()), 4, pool_.get());

  const std::array<RowRange, 1> firstRanges{{{0, 2}}};
  runRead(reader, streams, firstRanges, /*outputOffset=*/0, output);
  const std::array<RowRange, 2> secondRanges{{{2, 3}, {4, 5}}};
  runRead(reader, streams, secondRanges, /*outputOffset=*/2, output);

  using NullableArray = std::optional<std::vector<int64_t>>;
  EXPECT_THAT(
      readArrays(output, /*offset=*/0, /*count=*/4),
      ::testing::ElementsAre(
          NullableArray{{10, 11}},
          NullableArray{{10, 11}},
          NullableArray{std::nullopt},
          NullableArray{{14, 15}}));
}

// Skipping a whole window leaves a gap between the element ranges handed to
// the key and value readers, which only a selection that drops a middle row
// produces.
TEST_F(StreamReaderTest, readsSelectedSlidingWindowMapsSkippingAWindow) {
  const auto offsets =
      encodeNullableChunk<uint32_t>({0, 2, 4, 6}, EncodingType::Trivial);
  const auto lengths = encodeChunk<uint32_t>(
      std::array<uint32_t, 4>{2, 2, 2, 2}, EncodingType::Trivial);
  const auto keys = encodeChunk<std::string_view>(
      std::array<std::string_view, 8>{"a", "b", "c", "d", "e", "f", "g", "h"},
      EncodingType::Trivial);
  const auto values = encodeChunk<int64_t>(
      std::array<int64_t, 8>{10, 20, 30, 40, 50, 60, 70, 80},
      EncodingType::Trivial);
  const auto type = std::make_shared<const SlidingWindowMapType>(
      StreamDescriptor{0, ScalarKind::UInt32},
      StreamDescriptor{1, ScalarKind::UInt32},
      std::make_shared<const ScalarType>(
          StreamDescriptor{2, ScalarKind::String}),
      std::make_shared<const ScalarType>(
          StreamDescriptor{3, ScalarKind::Int64}));
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  const std::array<std::string_view, 4> streams{offsets, lengths, keys, values};
  auto output = velox::BaseVector::create(
      velox::MAP(velox::VARCHAR(), velox::BIGINT()), 2, pool_.get());
  // Rows 1 and 2 are skipped, so elements 2 through 5 are never read.
  const std::array<RowRange, 2> ranges{{{0, 1}, {3, 4}}};

  runRead(reader, streams, ranges, /*outputOffset=*/0, output);

  using MapEntries = std::vector<std::pair<std::string, int64_t>>;
  using NullableMap = std::optional<MapEntries>;
  EXPECT_THAT(
      readMaps(output, /*offset=*/0, /*count=*/2),
      ::testing::ElementsAre(
          NullableMap{MapEntries{{"a", 10}, {"b", 20}}},
          NullableMap{MapEntries{{"g", 70}, {"h", 80}}}));
}

// Sliding-window map rows are written straight into the caller's vector, so a
// second read has to land past the rows and entries the first one placed.
TEST_F(StreamReaderTest, readsSelectedSlidingWindowMapsAtOutputOffset) {
  const auto offsets = encodeNullableChunk<uint32_t>(
      {0, 0, std::nullopt, 2, 2}, EncodingType::Trivial);
  const auto lengths = encodeChunk<uint32_t>(
      std::array<uint32_t, 4>{2, 2, 1, 1}, EncodingType::Trivial);
  const auto keys = encodeChunk<std::string_view>(
      std::array<std::string_view, 3>{"a", "b", "c"}, EncodingType::Trivial);
  const auto values = encodeChunk<int64_t>(
      std::array<int64_t, 3>{10, 20, 30}, EncodingType::Trivial);
  const auto type = std::make_shared<const SlidingWindowMapType>(
      StreamDescriptor{0, ScalarKind::UInt32},
      StreamDescriptor{1, ScalarKind::UInt32},
      std::make_shared<const ScalarType>(
          StreamDescriptor{2, ScalarKind::String}),
      std::make_shared<const ScalarType>(
          StreamDescriptor{3, ScalarKind::Int64}));
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  const std::array<std::string_view, 4> streams{offsets, lengths, keys, values};
  auto output = velox::BaseVector::create(
      velox::MAP(velox::VARCHAR(), velox::BIGINT()), 4, pool_.get());

  const std::array<RowRange, 1> firstRanges{{{0, 2}}};
  runRead(reader, streams, firstRanges, /*outputOffset=*/0, output);
  const std::array<RowRange, 2> secondRanges{{{2, 3}, {4, 5}}};
  runRead(reader, streams, secondRanges, /*outputOffset=*/2, output);

  using MapEntries = std::vector<std::pair<std::string, int64_t>>;
  using NullableMap = std::optional<MapEntries>;
  EXPECT_THAT(
      readMaps(output, /*offset=*/0, /*count=*/4),
      ::testing::ElementsAre(
          NullableMap{MapEntries{{"a", 10}, {"b", 20}}},
          NullableMap{MapEntries{{"a", 10}, {"b", 20}}},
          NullableMap{std::nullopt},
          NullableMap{MapEntries{{"c", 30}}}));
}

// A non-null empty map keeps an offset but consumes no entry, which is the
// shape that corrupted sliding-window map reads in S505299. Covers one inside
// a selected range and one inside a skipped gap.
TEST_F(StreamReaderTest, readsSelectedSlidingWindowMapsWithEmptyMaps) {
  const auto offsets = encodeNullableChunk<uint32_t>(
      {0, 2, 2, 3, std::nullopt, 3}, EncodingType::Trivial);
  const auto lengths = encodeChunk<uint32_t>(
      std::array<uint32_t, 5>{2, 0, 1, 0, 1}, EncodingType::Trivial);
  const auto keys = encodeChunk<std::string_view>(
      std::array<std::string_view, 4>{"a", "b", "c", "d"},
      EncodingType::Trivial);
  const auto values = encodeChunk<int64_t>(
      std::array<int64_t, 4>{10, 20, 30, 40}, EncodingType::Trivial);
  const auto type = std::make_shared<const SlidingWindowMapType>(
      StreamDescriptor{0, ScalarKind::UInt32},
      StreamDescriptor{1, ScalarKind::UInt32},
      std::make_shared<const ScalarType>(
          StreamDescriptor{2, ScalarKind::String}),
      std::make_shared<const ScalarType>(
          StreamDescriptor{3, ScalarKind::Int64}));
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  const std::array<std::string_view, 4> streams{offsets, lengths, keys, values};
  auto output = velox::BaseVector::create(
      velox::MAP(velox::VARCHAR(), velox::BIGINT()), 5, pool_.get());
  // Skips row 1, the empty map sharing an offset with the following row.
  const std::array<RowRange, 2> ranges{{{0, 1}, {2, 6}}};

  runRead(reader, streams, ranges, /*outputOffset=*/0, output);

  using MapEntries = std::vector<std::pair<std::string, int64_t>>;
  using NullableMap = std::optional<MapEntries>;
  EXPECT_THAT(
      readMaps(output, /*offset=*/0, /*count=*/5),
      ::testing::ElementsAre(
          NullableMap{MapEntries{{"a", 10}, {"b", 20}}},
          NullableMap{MapEntries{{"c", 30}}},
          NullableMap{MapEntries{}},
          NullableMap{std::nullopt},
          NullableMap{MapEntries{{"d", 40}}}));
}

// Entry counting walks the rows each key was found present in. A key that no
// selected row carries drops out of the entry layout, and a present key whose
// value decoded as null keeps its entry with a null value, as in a contiguous
// read.
TEST_F(StreamReaderTest, readsSelectedFlatMapsWithSparseAndNullKeys) {
  std::vector<std::unique_ptr<StreamDescriptor>> inMapDescriptors;
  for (offset_size offset : {2, 4, 6}) {
    inMapDescriptors.push_back(
        std::make_unique<StreamDescriptor>(offset, ScalarKind::Bool));
  }
  std::vector<std::shared_ptr<const Type>> valueTypes;
  for (offset_size offset : {3, 5, 7}) {
    valueTypes.push_back(
        std::make_shared<const ScalarType>(
            StreamDescriptor{offset, ScalarKind::Int64}));
  }
  const auto flatMapType = std::make_shared<const FlatMapType>(
      StreamDescriptor{1, ScalarKind::Bool},
      ScalarKind::String,
      std::vector<std::string>{"a", "b", "c"},
      std::move(inMapDescriptors),
      std::move(valueTypes));
  const auto type = std::make_shared<const RowType>(
      StreamDescriptor{0, ScalarKind::Bool},
      std::vector<std::string>{"attributes"},
      std::vector<std::shared_ptr<const Type>>{flatMapType});
  const auto mapPresence = encodeChunk<bool>(
      std::array<bool, 4>{true, true, true, true}, EncodingType::Trivial);
  // "a" is present in rows 0 and 3, and its row 3 value decodes as null.
  const auto inMapA = encodeChunk<bool>(
      std::array<bool, 4>{true, false, false, true}, EncodingType::Trivial);
  const auto valuesA =
      encodeNullableChunk<int64_t>({10, std::nullopt}, EncodingType::Trivial);
  // "b" is present only in row 1, which no range selects.
  const auto inMapB = encodeChunk<bool>(
      std::array<bool, 4>{false, true, false, false}, EncodingType::Trivial);
  const auto valuesB =
      encodeChunk<int64_t>(std::array<int64_t, 1>{21}, EncodingType::Trivial);
  // "c" is present in rows 0 and 3.
  const auto inMapC = encodeChunk<bool>(
      std::array<bool, 4>{true, false, false, true}, EncodingType::Trivial);
  const auto valuesC = encodeChunk<int64_t>(
      std::array<int64_t, 2>{30, 33}, EncodingType::Trivial);
  const std::array<std::string_view, 8> streams{
      std::string_view{},
      mapPresence,
      valuesA,
      inMapA,
      valuesB,
      inMapB,
      valuesC,
      inMapC};
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  auto output = velox::BaseVector::create(
      velox::ROW("attributes", velox::MAP(velox::VARCHAR(), velox::BIGINT())),
      3,
      pool_.get());
  const std::array<RowRange, 2> ranges{{{0, 1}, {2, 4}}};

  runRead(reader, streams, ranges, /*outputOffset=*/0, output);

  const auto* row = output->as<velox::RowVector>();
  ASSERT_NE(row, nullptr);
  using MapEntries =
      std::vector<std::pair<std::string, std::optional<int64_t>>>;
  using NullableMap = std::optional<MapEntries>;
  EXPECT_THAT(
      readMapsWithNullValues(row->childAt(0), /*offset=*/0, /*count=*/3),
      ::testing::ElementsAre(
          NullableMap{MapEntries{{"a", 10}, {"c", 30}}},
          NullableMap{MapEntries{}},
          NullableMap{MapEntries{{"a", std::nullopt}, {"c", 33}}}));
}

TEST_F(StreamReaderTest, readsSelectedFlatMaps) {
  std::vector<std::unique_ptr<StreamDescriptor>> inMapDescriptors;
  inMapDescriptors.push_back(
      std::make_unique<StreamDescriptor>(2, ScalarKind::Bool));
  inMapDescriptors.push_back(
      std::make_unique<StreamDescriptor>(4, ScalarKind::Bool));
  std::vector<std::shared_ptr<const Type>> valueTypes;
  valueTypes.push_back(
      std::make_shared<const ScalarType>(
          StreamDescriptor{3, ScalarKind::Int64}));
  valueTypes.push_back(
      std::make_shared<const ScalarType>(
          StreamDescriptor{5, ScalarKind::Int64}));
  const auto flatMapType = std::make_shared<const FlatMapType>(
      StreamDescriptor{1, ScalarKind::Bool},
      ScalarKind::String,
      std::vector<std::string>{"a", "b"},
      std::move(inMapDescriptors),
      std::move(valueTypes));
  const auto type = std::make_shared<const RowType>(
      StreamDescriptor{0, ScalarKind::Bool},
      std::vector<std::string>{"attributes"},
      std::vector<std::shared_ptr<const Type>>{flatMapType});
  const auto mapPresence = encodeChunk<bool>(
      std::array<bool, 4>{true, false, true, true}, EncodingType::Trivial);
  const auto inMapA = encodeChunk<bool>(
      std::array<bool, 3>{true, true, false}, EncodingType::Trivial);
  const auto valuesA = encodeChunk<int64_t>(
      std::array<int64_t, 2>{10, 12}, EncodingType::Trivial);
  const auto inMapB = encodeChunk<bool>(
      std::array<bool, 3>{false, true, false}, EncodingType::Trivial);
  const auto valuesB =
      encodeChunk<int64_t>(std::array<int64_t, 1>{22}, EncodingType::Trivial);
  const std::array<std::string_view, 6> streams{
      std::string_view{}, mapPresence, valuesA, inMapA, valuesB, inMapB};
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  auto output = velox::BaseVector::create(
      velox::ROW("attributes", velox::MAP(velox::VARCHAR(), velox::BIGINT())),
      3,
      pool_.get());
  const std::array<RowRange, 2> ranges{{{0, 2}, {3, 4}}};

  runRead(reader, streams, ranges, /*outputOffset=*/0, output);

  const auto* row = output->as<velox::RowVector>();
  ASSERT_NE(row, nullptr);
  using MapEntries = std::vector<std::pair<std::string, int64_t>>;
  using NullableMap = std::optional<MapEntries>;
  EXPECT_THAT(
      readMaps(row->childAt(0), /*offset=*/0, /*count=*/3),
      ::testing::ElementsAre(
          NullableMap{MapEntries{{"a", 10}}},
          NullableMap{std::nullopt},
          NullableMap{MapEntries{}}));
}

TEST_F(StreamReaderTest, readsSelectedFlatMapsAsStructs) {
  const auto type = makeFlatMapRowType({"a", "b", "c"});
  StreamReader reader{
      type, pool_.get(), {.readFlatMapFieldAsStruct = {"attributes"}}};
  const auto outputType =
      velox::ROW("attributes", velox::ROW({"a", "b", "c"}, velox::BIGINT()));
  EXPECT_EQ(reader.outputType()->toString(), outputType->toString());

  // Row 1 is a null map. "a" is present in rows 0 and 3, and its row 3 value
  // decodes as null. "b" is present only in row 2, which no range selects,
  // and "c" in rows 0 and 3.
  const auto mapPresence = encodeChunk<bool>(
      std::array<bool, 4>{true, false, true, true}, EncodingType::Trivial);
  const auto inMapA = encodeChunk<bool>(
      std::array<bool, 3>{true, false, true}, EncodingType::Trivial);
  const auto valuesA =
      encodeNullableChunk<int64_t>({10, std::nullopt}, EncodingType::Trivial);
  const auto inMapB = encodeChunk<bool>(
      std::array<bool, 3>{false, true, false}, EncodingType::Trivial);
  const auto valuesB =
      encodeChunk<int64_t>(std::array<int64_t, 1>{22}, EncodingType::Trivial);
  const auto inMapC = encodeChunk<bool>(
      std::array<bool, 3>{true, false, true}, EncodingType::Trivial);
  const auto valuesC = encodeChunk<int64_t>(
      std::array<int64_t, 2>{30, 33}, EncodingType::Trivial);
  const std::array<std::string_view, 8> streams{
      std::string_view{},
      mapPresence,
      valuesA,
      inMapA,
      valuesB,
      inMapB,
      valuesC,
      inMapC};
  auto output = velox::BaseVector::create(outputType, 3, pool_.get());
  const std::array<RowRange, 2> ranges{{{0, 2}, {3, 4}}};

  runRead(reader, streams, ranges, /*outputOffset=*/0, output);

  const auto* row = output->as<velox::RowVector>();
  ASSERT_NE(row, nullptr);
  using Struct = std::optional<std::vector<std::optional<int64_t>>>;
  EXPECT_THAT(
      readStructs(row->childAt(0), /*offset=*/0, /*count=*/3),
      ::testing::ElementsAre(
          Struct{{10, std::nullopt, 30}},
          Struct{std::nullopt},
          Struct{{std::nullopt, std::nullopt, 33}}));
}

TEST_F(StreamReaderTest, readsFlatMapsAsStructsAcrossStripesWithOtherKeys) {
  const std::vector<std::string> keys{"a", "b", "c"};
  const auto type = makeFlatMapRowType(keys);
  StreamReader reader{
      type, pool_.get(), {.readFlatMapFieldAsStruct = {"attributes"}}};
  const auto& outputType = reader.outputType();

  // The keys of each stripe, in rows 0 and 1. Key a leaves in the second
  // stripe and returns in the third.
  using InMap = std::array<bool, 2>;
  const std::vector<std::map<std::string, InMap>> stripes{
      {{"a", {true, false}}, {"b", {true, true}}},
      {{"b", {false, true}}, {"c", {true, true}}},
      {{"a", {true, true}}, {"b", {true, false}}},
  };
  // Key nodes reused by the end of each stripe: b in the second stripe, a and
  // b in the third.
  const std::array<uint64_t, 3> expectedReusedKeyNodes{0, 1, 3};
  using Struct = std::optional<std::vector<std::optional<int64_t>>>;
  for (size_t stripe{0}; stripe < stripes.size(); ++stripe) {
    SCOPED_TRACE(::testing::Message() << "stripe=" << stripe);
    std::vector<std::string> encoded;
    encoded.reserve(2 * keys.size());
    std::vector<std::string_view> streams{std::string_view{}, {}};
    std::array<std::vector<std::optional<int64_t>>, 2> expected;
    for (auto& values : expected) {
      values.resize(keys.size());
    }
    for (uint32_t key{0}; key < keys.size(); ++key) {
      const auto it = stripes[stripe].find(keys[key]);
      if (it == stripes[stripe].end()) {
        streams.insert(streams.end(), {std::string_view{}, {}});
        continue;
      }
      std::vector<int64_t> values;
      for (uint32_t row{0}; row < 2; ++row) {
        if (it->second[row]) {
          const auto value =
              static_cast<int64_t>(stripe * 100 + key * 10 + row);
          values.push_back(value);
          expected[row][key] = value;
        }
      }
      encoded.push_back(encodeChunk<int64_t>(values, EncodingType::Trivial));
      encoded.push_back(encodeChunk<bool>(it->second, EncodingType::Trivial));
      streams.insert(
          streams.end(),
          {encoded[encoded.size() - 2], encoded[encoded.size() - 1]});
    }
    auto output = velox::BaseVector::create(outputType, 2, pool_.get());
    const std::array<RowRange, 1> ranges{{{0, 2}}};

    runRead(reader, streams, ranges, /*outputOffset=*/0, output);

    const auto* row = output->as<velox::RowVector>();
    ASSERT_NE(row, nullptr);
    EXPECT_THAT(
        readStructs(row->childAt(0), /*offset=*/0, /*count=*/2),
        ::testing::ElementsAre(Struct{expected[0]}, Struct{expected[1]}));
    EXPECT_EQ(
        reader.stats().numReusedFlatMapKeyNodes(),
        expectedReusedKeyNodes[stripe]);
  }
}

// Reads as structs only the FlatMap columns that the options name, and writes
// the rows of each stripe at its output offset, as the index projector does
// when it reads several stripes into one result.
TEST_F(StreamReaderTest, readsNamedFlatMapsAsStructsAtOutputOffsets) {
  // A FlatMap of BIGINT values whose nulls stream is at 'nullsOffset', followed
  // by the in-map and value streams of each key.
  const auto makeFlatMapType = [](offset_size nullsOffset,
                                  const std::vector<std::string>& keys) {
    std::vector<std::unique_ptr<StreamDescriptor>> inMapDescriptors;
    std::vector<std::shared_ptr<const Type>> valueTypes;
    for (offset_size key{0}; key < keys.size(); ++key) {
      inMapDescriptors.push_back(
          std::make_unique<StreamDescriptor>(
              nullsOffset + 1 + 2 * key, ScalarKind::Bool));
      valueTypes.push_back(
          std::make_shared<const ScalarType>(
              StreamDescriptor{nullsOffset + 2 + 2 * key, ScalarKind::Int64}));
    }
    return std::make_shared<const FlatMapType>(
        StreamDescriptor{nullsOffset, ScalarKind::Bool},
        ScalarKind::String,
        keys,
        std::move(inMapDescriptors),
        std::move(valueTypes));
  };
  const auto type = std::make_shared<const RowType>(
      StreamDescriptor{0, ScalarKind::Bool},
      std::vector<std::string>{"id", "attributes", "tags"},
      std::vector<std::shared_ptr<const Type>>{
          std::make_shared<const ScalarType>(
              StreamDescriptor{1, ScalarKind::Int64}),
          makeFlatMapType(2, {"a", "b"}),
          makeFlatMapType(7, {"x"}),
      });
  StreamReader reader{
      type, pool_.get(), {.readFlatMapFieldAsStruct = {"attributes"}}};
  EXPECT_EQ(
      reader.outputType()->toString(),
      velox::ROW({{"id", velox::BIGINT()},
                  {"attributes", velox::ROW({"a", "b"}, velox::BIGINT())},
                  {"tags", velox::MAP(velox::VARCHAR(), velox::BIGINT())}})
          ->toString());

  // The streams of each stripe of two rows, in the layout of co_read(): the
  // row nulls, the ids, the attributes nulls, the values and in-map stream of
  // "a" then of "b", the tags nulls, then the values and in-map stream of "x".
  // The first stripe has key "a" in row 0 only. The second stripe has a null
  // attributes map in row 0, and no stream for "a".
  const std::vector<std::vector<std::string>> stripes{
      {
          std::string{},
          encodeChunk<int64_t>(
              std::array<int64_t, 2>{1, 2}, EncodingType::Trivial),
          encodeChunk<bool>(
              std::array<bool, 2>{true, true}, EncodingType::Trivial),
          encodeChunk<int64_t>(
              std::array<int64_t, 1>{10}, EncodingType::Trivial),
          encodeChunk<bool>(
              std::array<bool, 2>{true, false}, EncodingType::Trivial),
          encodeChunk<int64_t>(
              std::array<int64_t, 2>{20, 21}, EncodingType::Trivial),
          encodeChunk<bool>(
              std::array<bool, 2>{true, true}, EncodingType::Trivial),
          encodeChunk<bool>(
              std::array<bool, 2>{true, true}, EncodingType::Trivial),
          encodeChunk<int64_t>(
              std::array<int64_t, 1>{100}, EncodingType::Trivial),
          encodeChunk<bool>(
              std::array<bool, 2>{true, false}, EncodingType::Trivial),
      },
      {
          std::string{},
          encodeChunk<int64_t>(
              std::array<int64_t, 2>{3, 4}, EncodingType::Trivial),
          encodeChunk<bool>(
              std::array<bool, 2>{false, true}, EncodingType::Trivial),
          std::string{},
          std::string{},
          encodeChunk<int64_t>(
              std::array<int64_t, 1>{31}, EncodingType::Trivial),
          encodeChunk<bool>(std::array<bool, 1>{true}, EncodingType::Trivial),
          encodeChunk<bool>(
              std::array<bool, 2>{true, true}, EncodingType::Trivial),
          encodeChunk<int64_t>(
              std::array<int64_t, 1>{101}, EncodingType::Trivial),
          encodeChunk<bool>(
              std::array<bool, 2>{false, true}, EncodingType::Trivial),
      },
  };
  auto output = velox::BaseVector::create(reader.outputType(), 4, pool_.get());
  const std::array<RowRange, 1> ranges{{{0, 2}}};
  for (size_t stripe{0}; stripe < stripes.size(); ++stripe) {
    const std::vector<std::string_view> streams{
        stripes[stripe].begin(), stripes[stripe].end()};
    reader.setStreams(
        streams, /*streamBufferHolders=*/{}, /*alphabets=*/{}, /*options=*/{});
    runRead(
        reader,
        ranges,
        /*outputOffset=*/static_cast<velox::vector_size_t>(2 * stripe),
        output);
    reader.reset();
  }

  const auto* row = output->as<velox::RowVector>();
  ASSERT_NE(row, nullptr);
  EXPECT_THAT(
      readScalars(row->childAt(0), /*offset=*/0, /*count=*/4),
      ::testing::ElementsAre(1, 2, 3, 4));
  using Struct = std::optional<std::vector<std::optional<int64_t>>>;
  EXPECT_THAT(
      readStructs(row->childAt(1), /*offset=*/0, /*count=*/4),
      ::testing::ElementsAre(
          Struct{{10, 20}},
          Struct{{std::nullopt, 21}},
          Struct{std::nullopt},
          Struct{{std::nullopt, 31}}));
  using MapEntries = std::vector<std::pair<std::string, int64_t>>;
  using NullableMap = std::optional<MapEntries>;
  EXPECT_THAT(
      readMaps(row->childAt(2), /*offset=*/0, /*count=*/4),
      ::testing::ElementsAre(
          NullableMap{MapEntries{{"x", 100}}},
          NullableMap{MapEntries{}},
          NullableMap{MapEntries{}},
          NullableMap{MapEntries{{"x", 101}}}));
}

// Reads a FlatMap column that the requested type renames as a struct, under
// the name that the requested type and the options give it.
TEST_F(StreamReaderTest, readsFlatMapsAsStructsWithRequestedType) {
  const auto type = makeFlatMapRowType({"a", "b"});
  StreamReader reader{
      type,
      pool_.get(),
      {.readFlatMapFieldAsStruct = {"features"},
       .requestedType = velox::ROW(
           "features", velox::MAP(velox::VARCHAR(), velox::BIGINT()))}};
  EXPECT_EQ(
      reader.outputType()->toString(),
      velox::ROW("features", velox::ROW({"a", "b"}, velox::BIGINT()))
          ->toString());

  // Row 1 is a null map. "a" is present in rows 0 and 2, and "b" in row 2.
  const auto mapPresence = encodeChunk<bool>(
      std::array<bool, 3>{true, false, true}, EncodingType::Trivial);
  const auto inMapA =
      encodeChunk<bool>(std::array<bool, 2>{true, true}, EncodingType::Trivial);
  const auto valuesA = encodeChunk<int64_t>(
      std::array<int64_t, 2>{10, 12}, EncodingType::Trivial);
  const auto inMapB = encodeChunk<bool>(
      std::array<bool, 2>{false, true}, EncodingType::Trivial);
  const auto valuesB =
      encodeChunk<int64_t>(std::array<int64_t, 1>{22}, EncodingType::Trivial);
  const std::array<std::string_view, 6> streams{
      std::string_view{}, mapPresence, valuesA, inMapA, valuesB, inMapB};
  auto output = velox::BaseVector::create(reader.outputType(), 3, pool_.get());
  const std::array<RowRange, 1> ranges{{{0, 3}}};

  runRead(reader, streams, ranges, /*outputOffset=*/0, output);

  const auto* row = output->as<velox::RowVector>();
  ASSERT_NE(row, nullptr);
  using Struct = std::optional<std::vector<std::optional<int64_t>>>;
  EXPECT_THAT(
      readStructs(row->childAt(0), /*offset=*/0, /*count=*/3),
      ::testing::ElementsAre(
          Struct{{10, std::nullopt}}, Struct{std::nullopt}, Struct{{12, 22}}));
}

DEBUG_ONLY_TEST_F(StreamReaderTest, decodesFlatMapStructFieldsInParallel) {
  const auto type = makeFlatMapRowType({"a", "b", "c"});
  // Every key is in every row.
  const auto mapPresence = encodeChunk<bool>(
      std::array<bool, 3>{true, true, true}, EncodingType::Trivial);
  const auto inMap = encodeChunk<bool>(
      std::array<bool, 3>{true, true, true}, EncodingType::Trivial);
  const auto valuesA = encodeChunk<int64_t>(
      std::array<int64_t, 3>{10, 11, 12}, EncodingType::Trivial);
  const auto valuesB = encodeChunk<int64_t>(
      std::array<int64_t, 3>{20, 21, 22}, EncodingType::Trivial);
  const auto valuesC = encodeChunk<int64_t>(
      std::array<int64_t, 3>{30, 31, 32}, EncodingType::Trivial);
  const std::array<std::string_view, 8> streams{
      std::string_view{},
      mapPresence,
      valuesA,
      inMap,
      valuesB,
      inMap,
      valuesC,
      inMap};
  folly::CPUThreadPoolExecutor executor{2};

  // The root has one column, so only the struct splits its keys into tasks.
  // Sequential reads decode child fields in parallel, while reads of row
  // ranges decode them one after another.
  velox::common::testutil::TestValue::enable();
  std::atomic_uint32_t parallelFieldReads{0};
  SCOPED_TESTVALUE_SET(
      "facebook::nimble::decodeChildRanges",
      std::function<void(const uint32_t*)>([&](const uint32_t* count) {
        EXPECT_EQ(*count, 3);
        ++parallelFieldReads;
      }));
  StreamReader reader{
      type,
      pool_.get(),
      {.decodeExecutor = &executor,
       .maxDecodeParallelism = 4,
       .readFlatMapFieldAsStruct = {"attributes"}}};
  velox::VectorPtr output;
  reader.setStreams(
      streams, /*streamBufferHolders=*/{}, /*alphabets=*/{}, /*options=*/{});

  folly::coro::blockingWait(reader.co_next(3, output));

  EXPECT_EQ(parallelFieldReads, 1);
  EXPECT_EQ(output->type()->toString(), reader.outputType()->toString());
  const auto* row = output->as<velox::RowVector>();
  ASSERT_NE(row, nullptr);
  using Struct = std::optional<std::vector<std::optional<int64_t>>>;
  EXPECT_THAT(
      readStructs(row->childAt(0), /*offset=*/0, /*count=*/3),
      ::testing::ElementsAre(
          Struct{{10, 20, 30}}, Struct{{11, 21, 31}}, Struct{{12, 22, 32}}));
}

TEST_F(StreamReaderTest, rejectsInvalidStructColumns) {
  {
    const auto type = makeFlatMapRowType({"a", "b"});
    NIMBLE_ASSERT_USER_THROW(
        (StreamReader{
            type, pool_.get(), {.readFlatMapFieldAsStruct = {"missing"}}}),
        "A column read as a struct must be in the schema: missing");
  }
  {
    const auto type = std::make_shared<const RowType>(
        StreamDescriptor{0, ScalarKind::Bool},
        std::vector<std::string>{"value"},
        std::vector<std::shared_ptr<const Type>>{
            std::make_shared<const ScalarType>(
                StreamDescriptor{1, ScalarKind::Int64}),
        });
    NIMBLE_ASSERT_USER_THROW(
        (StreamReader{
            type, pool_.get(), {.readFlatMapFieldAsStruct = {"value"}}}),
        "A column read as a struct must be a FlatMap: value");
  }
  {
    // An empty FlatMap has one unnamed key, which carries its value type.
    const auto type = makeFlatMapRowType({""});
    NIMBLE_ASSERT_USER_THROW(
        (StreamReader{
            type, pool_.get(), {.readFlatMapFieldAsStruct = {"attributes"}}}),
        "A FlatMap read as a struct must have a key: attributes");
  }
  {
    const auto type = std::make_shared<const ScalarType>(
        StreamDescriptor{0, ScalarKind::Int64});
    NIMBLE_ASSERT_USER_THROW(
        (StreamReader{
            type, pool_.get(), {.readFlatMapFieldAsStruct = {"value"}}}),
        "A schema that reads FlatMaps as structs must be a Row");
  }
  {
    // The requested type names the columns, so the options name "features"
    // rather than the schema's "attributes".
    const auto type = makeFlatMapRowType({"a", "b"});
    NIMBLE_ASSERT_USER_THROW(
        (StreamReader{
            type,
            pool_.get(),
            {.readFlatMapFieldAsStruct = {"attributes"},
             .requestedType = velox::ROW(
                 "features", velox::MAP(velox::VARCHAR(), velox::BIGINT()))}}),
        "A column read as a struct must be in the requested type: attributes");
  }
  {
    const auto type = makeFlatMapRowType({"a", "b"});
    NIMBLE_ASSERT_USER_THROW(
        (StreamReader{
            type,
            pool_.get(),
            {.readFlatMapFieldAsStruct = {"attributes"},
             .requestedType = velox::ROW(
                 "attributes", velox::ROW({"a", "b"}, velox::BIGINT()))}}),
        "A column read as a struct must be a MAP in the requested type: attributes");
  }
}

TEST_F(StreamReaderTest, readsFlatMapKeysThatLeaveAndReturn) {
  const std::vector<std::string> keys{"a", "b", "c"};
  std::vector<std::unique_ptr<StreamDescriptor>> inMapDescriptors;
  std::vector<std::shared_ptr<const Type>> valueTypes;
  for (uint32_t key{0}; key < keys.size(); ++key) {
    inMapDescriptors.push_back(
        std::make_unique<StreamDescriptor>(2 + 2 * key, ScalarKind::Bool));
    valueTypes.push_back(
        std::make_shared<const ScalarType>(
            StreamDescriptor{3 + 2 * key, ScalarKind::Int64}));
  }
  const auto flatMapType = std::make_shared<const FlatMapType>(
      StreamDescriptor{1, ScalarKind::Bool},
      ScalarKind::String,
      keys,
      std::move(inMapDescriptors),
      std::move(valueTypes));
  const auto type = std::make_shared<const RowType>(
      StreamDescriptor{0, ScalarKind::Bool},
      std::vector<std::string>{"attributes"},
      std::vector<std::shared_ptr<const Type>>{flatMapType});
  const auto outputType =
      velox::ROW("attributes", velox::MAP(velox::VARCHAR(), velox::BIGINT()));

  // The keys of each stripe, in rows 0 and 1. Key a leaves in the second
  // stripe and returns in the third, over the decoders the reader kept for
  // it, and the fourth stripe repeats the pattern of the third.
  using InMap = std::array<bool, 2>;
  const std::vector<std::map<std::string, InMap>> stripes{
      {{"a", {true, false}}, {"b", {true, true}}},
      {{"b", {false, true}}, {"c", {true, true}}},
      {{"a", {true, true}}, {"b", {true, false}}},
      {{"a", {false, true}}, {"b", {true, true}}},
  };
  // Key nodes reused by the end of each stripe: b in the second stripe, a and
  // b in the third. The fourth stripe keeps the reader of the third.
  const std::array<uint64_t, 4> expectedReusedKeyNodes{0, 1, 3, 3};
  using MapEntries = std::vector<std::pair<std::string, int64_t>>;
  using NullableMap = std::optional<MapEntries>;
  // Without reuse, the reader builds every key node, and returns the same maps.
  for (const bool reuseFlatMapKeyNodes : {true, false}) {
    SCOPED_TRACE(fmt::format("reuseFlatMapKeyNodes={}", reuseFlatMapKeyNodes));
    StreamReader reader{
        type, pool_.get(), {.reuseFlatMapKeyNodes = reuseFlatMapKeyNodes}};
    for (size_t stripe{0}; stripe < stripes.size(); ++stripe) {
      SCOPED_TRACE(::testing::Message() << "stripe=" << stripe);
      std::vector<std::string> encoded;
      encoded.reserve(2 * keys.size());
      std::vector<std::string_view> streams{std::string_view{}, {}};
      std::array<MapEntries, 2> expected;
      for (uint32_t key{0}; key < keys.size(); ++key) {
        const auto it = stripes[stripe].find(keys[key]);
        if (it == stripes[stripe].end()) {
          streams.insert(streams.end(), {std::string_view{}, {}});
          continue;
        }
        std::vector<int64_t> values;
        for (uint32_t row{0}; row < 2; ++row) {
          if (it->second[row]) {
            const auto value =
                static_cast<int64_t>(stripe * 100 + key * 10 + row);
            values.push_back(value);
            expected[row].emplace_back(keys[key], value);
          }
        }
        encoded.push_back(encodeChunk<int64_t>(values, EncodingType::Trivial));
        encoded.push_back(encodeChunk<bool>(it->second, EncodingType::Trivial));
        streams.insert(
            streams.end(),
            {encoded[encoded.size() - 2], encoded[encoded.size() - 1]});
      }
      auto output = velox::BaseVector::create(outputType, 2, pool_.get());
      const std::array<RowRange, 1> ranges{{{0, 2}}};

      runRead(reader, streams, ranges, /*outputOffset=*/0, output);

      const auto* row = output->as<velox::RowVector>();
      ASSERT_NE(row, nullptr);
      EXPECT_THAT(
          readMaps(row->childAt(0), /*offset=*/0, /*count=*/2),
          ::testing::ElementsAre(
              NullableMap{expected[0]}, NullableMap{expected[1]}));
      EXPECT_EQ(
          reader.stats().numReusedFlatMapKeyNodes(),
          reuseFlatMapKeyNodes ? expectedReusedKeyNodes[stripe] : 0);
    }
  }
}

TEST_F(StreamReaderTest, readsRandomNestedSchemaNodes) {
  using MapEntries = std::vector<std::pair<std::string, int64_t>>;
  constexpr uint32_t kSeed{3'141'592};
  std::mt19937 rng{kSeed};
  for (uint32_t iteration{0}; iteration < 50; ++iteration) {
    SCOPED_TRACE(
        ::testing::Message()
        << "seed=" << kSeed << ", iteration=" << iteration);
    const uint32_t numRows{1 + static_cast<uint32_t>(rng() % 64)};

    std::vector<std::optional<int64_t>> scalars;
    std::vector<std::optional<uint32_t>> arrayLengths;
    std::vector<int64_t> arrayElements;
    std::vector<std::optional<uint32_t>> mapLengths;
    std::vector<std::string> mapKeyValues;
    std::vector<int64_t> mapEntryValues;
    std::vector<std::optional<uint32_t>> outerLengths;
    std::vector<uint32_t> innerLengths;
    std::vector<int64_t> innerElements;
    std::vector<std::optional<int64_t>> micros;
    std::vector<uint16_t> nanos;
    std::vector<std::optional<std::vector<int64_t>>> expectedArrays;
    std::vector<std::optional<MapEntries>> expectedMaps;
    std::vector<std::optional<std::vector<std::vector<int64_t>>>>
        expectedNestedArrays;
    std::vector<std::optional<std::pair<int64_t, uint64_t>>> expectedTimestamps;

    for (uint32_t row{0}; row < numRows; ++row) {
      // Keep every child stream of row 0 populated so that no encoded stream
      // is empty, which the chunk encoders do not accept.
      const bool forcePresent = row == 0;

      if (!forcePresent && rng() % 5 == 0) {
        scalars.emplace_back(std::nullopt);
      } else {
        scalars.emplace_back(static_cast<int64_t>(rng() % 1'000));
      }

      if (!forcePresent && rng() % 5 == 0) {
        arrayLengths.emplace_back(std::nullopt);
        expectedArrays.emplace_back(std::nullopt);
      } else {
        const uint32_t numElements{
            forcePresent ? 2u : static_cast<uint32_t>(rng() % 5)};
        std::vector<int64_t> values;
        values.reserve(numElements);
        for (uint32_t i{0}; i < numElements; ++i) {
          const auto value = static_cast<int64_t>(row) * 100 + i;
          values.push_back(value);
          arrayElements.push_back(value);
        }
        arrayLengths.emplace_back(numElements);
        expectedArrays.emplace_back(std::move(values));
      }

      if (!forcePresent && rng() % 5 == 0) {
        mapLengths.emplace_back(std::nullopt);
        expectedMaps.emplace_back(std::nullopt);
      } else {
        const uint32_t numEntries{
            forcePresent ? 2u : static_cast<uint32_t>(rng() % 4)};
        MapEntries entries;
        entries.reserve(numEntries);
        for (uint32_t i{0}; i < numEntries; ++i) {
          auto key =
              std::string("k") + std::to_string(row) + "_" + std::to_string(i);
          const auto value = static_cast<int64_t>(row) * 10 + i;
          mapKeyValues.push_back(key);
          mapEntryValues.push_back(value);
          entries.emplace_back(std::move(key), value);
        }
        mapLengths.emplace_back(numEntries);
        expectedMaps.emplace_back(std::move(entries));
      }

      if (!forcePresent && rng() % 5 == 0) {
        outerLengths.emplace_back(std::nullopt);
        expectedNestedArrays.emplace_back(std::nullopt);
      } else {
        const uint32_t numInnerArrays{
            forcePresent ? 2u : static_cast<uint32_t>(rng() % 4)};
        std::vector<std::vector<int64_t>> outerValues;
        outerValues.reserve(numInnerArrays);
        for (uint32_t i{0}; i < numInnerArrays; ++i) {
          const uint32_t numElements{
              forcePresent ? 2u : static_cast<uint32_t>(rng() % 4)};
          std::vector<int64_t> innerValues;
          innerValues.reserve(numElements);
          for (uint32_t j{0}; j < numElements; ++j) {
            const auto value = static_cast<int64_t>(row) * 1'000 + i * 10 + j;
            innerValues.push_back(value);
            innerElements.push_back(value);
          }
          innerLengths.push_back(numElements);
          outerValues.emplace_back(std::move(innerValues));
        }
        outerLengths.emplace_back(numInnerArrays);
        expectedNestedArrays.emplace_back(std::move(outerValues));
      }

      if (!forcePresent && rng() % 5 == 0) {
        micros.emplace_back(std::nullopt);
        expectedTimestamps.emplace_back(std::nullopt);
      } else {
        // Span both signs so that the conversion's borrow-a-second path for
        // negative remainders is exercised.
        const auto microValue =
            static_cast<int64_t>(rng() % 10'000'000) - 5'000'000;
        const auto nanoValue = static_cast<uint16_t>(rng() % 1'000);
        micros.emplace_back(microValue);
        nanos.push_back(nanoValue);
        int64_t seconds = microValue / 1'000'000;
        int64_t remainder = microValue % 1'000'000;
        if (remainder < 0) {
          --seconds;
          remainder += 1'000'000;
        }
        expectedTimestamps.emplace_back(
            std::pair{
                seconds, static_cast<uint64_t>(remainder) * 1'000 + nanoValue});
      }
    }

    std::vector<std::string_view> mapKeyViews;
    mapKeyViews.reserve(mapKeyValues.size());
    for (const auto& key : mapKeyValues) {
      mapKeyViews.emplace_back(key);
    }

    const auto scalarStream =
        encodeNullableChunk<int64_t>(scalars, EncodingType::Trivial);
    const auto arrayLengthStream =
        encodeNullableChunk<uint32_t>(arrayLengths, EncodingType::Trivial);
    const auto arrayElementStream =
        encodeChunk<int64_t>(arrayElements, EncodingType::Trivial);
    const auto mapLengthStream =
        encodeNullableChunk<uint32_t>(mapLengths, EncodingType::Trivial);
    const auto mapKeyStream =
        encodeChunk<std::string_view>(mapKeyViews, EncodingType::Trivial);
    const auto mapValueStream =
        encodeChunk<int64_t>(mapEntryValues, EncodingType::Trivial);
    const auto outerLengthStream =
        encodeNullableChunk<uint32_t>(outerLengths, EncodingType::Trivial);
    const auto innerLengthStream =
        encodeChunk<uint32_t>(innerLengths, EncodingType::Trivial);
    const auto innerElementStream =
        encodeChunk<int64_t>(innerElements, EncodingType::Trivial);
    const auto microStream =
        encodeNullableChunk<int64_t>(micros, EncodingType::Trivial);
    const auto nanoStream = encodeChunk<uint16_t>(nanos, EncodingType::Trivial);

    const auto type = std::make_shared<const RowType>(
        StreamDescriptor{0, ScalarKind::Bool},
        std::vector<std::string>{
            "scalar", "array", "map", "nestedArray", "timestamp"},
        std::vector<std::shared_ptr<const Type>>{
            std::make_shared<const ScalarType>(
                StreamDescriptor{1, ScalarKind::Int64}),
            std::make_shared<const ArrayType>(
                StreamDescriptor{2, ScalarKind::UInt32},
                std::make_shared<const ScalarType>(
                    StreamDescriptor{3, ScalarKind::Int64})),
            std::make_shared<const MapType>(
                StreamDescriptor{4, ScalarKind::UInt32},
                std::make_shared<const ScalarType>(
                    StreamDescriptor{5, ScalarKind::String}),
                std::make_shared<const ScalarType>(
                    StreamDescriptor{6, ScalarKind::Int64})),
            std::make_shared<const ArrayType>(
                StreamDescriptor{7, ScalarKind::UInt32},
                std::make_shared<const ArrayType>(
                    StreamDescriptor{8, ScalarKind::UInt32},
                    std::make_shared<const ScalarType>(
                        StreamDescriptor{9, ScalarKind::Int64}))),
            std::make_shared<const TimestampMicroNanoType>(
                StreamDescriptor{10, ScalarKind::Int64},
                StreamDescriptor{11, ScalarKind::UInt16}),
        });
    const std::array<std::string_view, 12> streams{
        std::string_view{},
        scalarStream,
        arrayLengthStream,
        arrayElementStream,
        mapLengthStream,
        mapKeyStream,
        mapValueStream,
        outerLengthStream,
        innerLengthStream,
        innerElementStream,
        microStream,
        nanoStream};

    const auto ranges = makeRandomRanges(numRows, rng);
    velox::vector_size_t numSelectedRows{0};
    for (const auto& range : ranges) {
      numSelectedRows += static_cast<velox::vector_size_t>(range.numRows());
    }
    const auto select = [&](const auto& source) {
      std::decay_t<decltype(source)> selected;
      selected.reserve(numSelectedRows);
      for (const auto& range : ranges) {
        selected.insert(
            selected.end(),
            source.begin() + range.startRow,
            source.begin() + range.endRow);
      }
      return selected;
    };

    const auto outputOffset = static_cast<velox::vector_size_t>(rng() % 4);
    auto output = velox::BaseVector::create(
        velox::ROW(
            {{"scalar", velox::BIGINT()},
             {"array", velox::ARRAY(velox::BIGINT())},
             {"map", velox::MAP(velox::VARCHAR(), velox::BIGINT())},
             {"nestedArray", velox::ARRAY(velox::ARRAY(velox::BIGINT()))},
             {"timestamp", velox::TIMESTAMP()}}),
        outputOffset + numSelectedRows,
        pool_.get());
    StreamReader reader{type, pool_.get(), /*options=*/{}};

    runRead(reader, streams, ranges, outputOffset, output);

    const auto* rowVector = output->as<velox::RowVector>();
    ASSERT_NE(rowVector, nullptr);
    EXPECT_THAT(
        readScalars(rowVector->childAt(0), outputOffset, numSelectedRows),
        ::testing::ElementsAreArray(select(scalars)));
    EXPECT_THAT(
        readArrays(rowVector->childAt(1), outputOffset, numSelectedRows),
        ::testing::ElementsAreArray(select(expectedArrays)));
    EXPECT_THAT(
        readMaps(rowVector->childAt(2), outputOffset, numSelectedRows),
        ::testing::ElementsAreArray(select(expectedMaps)));
    EXPECT_THAT(
        readNestedArrays(rowVector->childAt(3), outputOffset, numSelectedRows),
        ::testing::ElementsAreArray(select(expectedNestedArrays)));
    EXPECT_THAT(
        readTimestamps(rowVector->childAt(4), outputOffset, numSelectedRows),
        ::testing::ElementsAreArray(select(expectedTimestamps)));
  }
}

TEST_F(StreamReaderTest, writesNullForAbsentScalarStream) {
  const auto type = std::make_shared<const RowType>(
      StreamDescriptor{0, ScalarKind::Bool},
      std::vector<std::string>{"value"},
      std::vector<std::shared_ptr<const Type>>{
          std::make_shared<const ScalarType>(
              StreamDescriptor{1, ScalarKind::Int64}),
      });
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  const std::array<std::string_view, 2> streams{};
  auto output = velox::BaseVector::create(
      velox::ROW("value", velox::BIGINT()), 2, pool_.get());
  const std::array<RowRange, 1> ranges{{{3, 5}}};

  runRead(reader, streams, ranges, /*outputOffset=*/0, output);

  const auto* row = output->as<velox::RowVector>();
  ASSERT_NE(row, nullptr);
  EXPECT_FALSE(row->isNullAt(0));
  EXPECT_FALSE(row->isNullAt(1));
  EXPECT_TRUE(row->childAt(0)->isNullAt(0));
  EXPECT_TRUE(row->childAt(0)->isNullAt(1));
}

TEST_F(StreamReaderTest, clearsReusedOutputForAbsentScalarStream) {
  const auto valueStream =
      encodeChunk<int64_t>(std::vector<int64_t>{10, 11}, EncodingType::Trivial);
  const auto type = std::make_shared<const RowType>(
      StreamDescriptor{0, ScalarKind::Bool},
      std::vector<std::string>{"value"},
      std::vector<std::shared_ptr<const Type>>{
          std::make_shared<const ScalarType>(
              StreamDescriptor{1, ScalarKind::Int64}),
      });
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  auto output = velox::BaseVector::create(
      velox::ROW("value", velox::BIGINT()), 2, pool_.get());
  const std::array<RowRange, 1> ranges{{{0, 2}}};

  runRead(
      reader,
      std::array<std::string_view, 2>{std::string_view{}, valueStream},
      ranges,
      /*outputOffset=*/0,
      output);
  auto* values = output->as<velox::RowVector>()->childAt(0).get();
  EXPECT_FALSE(values->isNullAt(0));
  EXPECT_FALSE(values->isNullAt(1));

  runRead(
      reader,
      std::array<std::string_view, 2>{},
      ranges,
      /*outputOffset=*/0,
      output);

  EXPECT_TRUE(values->isNullAt(0));
  EXPECT_TRUE(values->isNullAt(1));
}

TEST_F(StreamReaderTest, writesSelectedNullsIntoOutput) {
  const auto stream = encodeNullableChunk<int64_t>(
      {10, std::nullopt, 12, std::nullopt, 14}, EncodingType::Trivial);
  const auto type = std::make_shared<const ScalarType>(
      StreamDescriptor{0, ScalarKind::Int64});
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  const std::array<std::string_view, 1> streams{stream};
  auto output = velox::BaseVector::create(velox::BIGINT(), 3, pool_.get());
  const std::array<RowRange, 2> ranges{{{0, 2}, {4, 5}}};

  runRead(reader, streams, ranges, /*outputOffset=*/0, output);
  const auto* flat = output->asFlatVector<int64_t>();
  ASSERT_NE(flat, nullptr);

  std::vector<std::optional<int64_t>> actual;
  actual.reserve(output->size());
  for (velox::vector_size_t row{0}; row < output->size(); ++row) {
    actual.push_back(
        flat->isNullAt(row) ? std::nullopt
                            : std::optional<int64_t>{flat->valueAt(row)});
  }
  EXPECT_EQ(
      actual, (std::vector<std::optional<int64_t>>{10, std::nullopt, 14}));
}

TEST_F(StreamReaderTest, clearsValueBufferForSelectedNulls) {
  const auto stream =
      encodeNullableChunk<int64_t>({10, std::nullopt}, EncodingType::Trivial);
  const auto type = std::make_shared<const ScalarType>(
      StreamDescriptor{0, ScalarKind::Int64});
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  const std::array<std::string_view, 1> streams{stream};
  auto output = velox::BaseVector::create(velox::BIGINT(), 1, pool_.get());
  auto* flat = output->asFlatVector<int64_t>();
  ASSERT_NE(flat, nullptr);
  flat->set(0, 42);
  const std::array<RowRange, 1> ranges{{{1, 2}}};

  runRead(reader, streams, ranges, /*outputOffset=*/0, output);

  EXPECT_TRUE(flat->isNullAt(0));
  EXPECT_EQ(flat->rawValues()[0], int64_t{0});
}

TEST_F(StreamReaderTest, clearsStringValueBufferForSelectedNulls) {
  const auto stream = encodeNullableChunk<std::string_view>(
      {"value", std::nullopt}, EncodingType::Trivial);
  const auto type = std::make_shared<const ScalarType>(
      StreamDescriptor{0, ScalarKind::String});
  StreamReader reader{type, pool_.get(), /*options=*/{}};
  const std::array<std::string_view, 1> streams{stream};
  auto output = velox::BaseVector::create(velox::VARCHAR(), 1, pool_.get());
  auto* flat = output->asFlatVector<velox::StringView>();
  ASSERT_NE(flat, nullptr);
  flat->set(0, velox::StringView{"stale"});
  const std::array<RowRange, 1> ranges{{{1, 2}}};

  runRead(reader, streams, ranges, /*outputOffset=*/0, output);

  EXPECT_TRUE(flat->isNullAt(0));
  EXPECT_TRUE(flat->rawValues()[0].empty());
}

TEST_F(StreamReaderTest, readsNullableEdgeCases) {
  const std::vector<std::vector<std::optional<int64_t>>> testCases{
      {std::nullopt, std::nullopt, std::nullopt},
      {10, 11, 12},
      {std::nullopt},
      {42},
  };

  for (const auto& values : testCases) {
    SCOPED_TRACE(values.size());
    const auto stream =
        encodeNullableChunk<int64_t>(values, EncodingType::Trivial);
    const auto type = std::make_shared<const ScalarType>(
        StreamDescriptor{0, ScalarKind::Int64});
    StreamReader reader{type, pool_.get(), /*options=*/{}};
    const std::array<std::string_view, 1> streams{stream};
    auto output = velox::BaseVector::create(
        velox::BIGINT(),
        static_cast<velox::vector_size_t>(values.size()),
        pool_.get());
    const std::array<RowRange, 1> ranges{
        {{0, static_cast<uint32_t>(values.size())}}};

    runRead(reader, streams, ranges, /*outputOffset=*/0, output);

    const auto* flat = output->asFlatVector<int64_t>();
    ASSERT_NE(flat, nullptr);
    std::vector<std::optional<int64_t>> actual;
    actual.reserve(values.size());
    for (velox::vector_size_t row{0}; row < output->size(); ++row) {
      actual.push_back(
          flat->isNullAt(row) ? std::nullopt
                              : std::optional<int64_t>{flat->valueAt(row)});
    }
    EXPECT_EQ(actual, values);
  }
}

} // namespace
} // namespace facebook::nimble
