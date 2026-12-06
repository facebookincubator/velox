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
#include "velox/serializers/ArrowSerializer.h"

#include <arrow/api.h>
#include <arrow/io/memory.h>
#include <arrow/ipc/writer.h>
#include <arrow/record_batch.h>
#include <folly/io/IOBuf.h>
#include <gtest/gtest.h>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/common/memory/ByteStream.h"
#include "velox/vector/LazyVector.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

namespace facebook::velox::serializer::arrow {
namespace {

std::shared_ptr<::arrow::RecordBatch> makeInt64RecordBatch(
    const std::vector<int64_t>& values) {
  ::arrow::Int64Builder builder;
  auto status = builder.AppendValues(values);
  VELOX_CHECK(status.ok(), "Arrow append failed: {}", status.ToString());

  std::shared_ptr<::arrow::Array> array;
  status = builder.Finish(&array);
  VELOX_CHECK(status.ok(), "Arrow finish failed: {}", status.ToString());

  auto schema = ::arrow::schema({::arrow::field("c0", ::arrow::int64())});
  VELOX_CHECK_LE(
      values.size(),
      static_cast<size_t>(std::numeric_limits<int64_t>::max()),
      "Too many rows for Arrow RecordBatch.");
  return ::arrow::RecordBatch::Make(
      schema, static_cast<int64_t>(values.size()), {array});
}

std::unique_ptr<folly::IOBuf> makeIpcStreamWithMultipleRecordBatches(
    const std::shared_ptr<::arrow::RecordBatch>& firstBatch,
    const std::shared_ptr<::arrow::RecordBatch>& secondBatch) {
  auto sink = ::arrow::io::BufferOutputStream::Create();
  VELOX_CHECK(
      sink.ok(),
      "Arrow BufferOutputStream creation failed: {}",
      sink.status().ToString());

  auto writer = ::arrow::ipc::MakeStreamWriter(*sink, firstBatch->schema());
  VELOX_CHECK(
      writer.ok(),
      "Arrow MakeStreamWriter failed: {}",
      writer.status().ToString());

  auto status = (*writer)->WriteRecordBatch(*firstBatch);
  VELOX_CHECK(
      status.ok(), "Arrow WriteRecordBatch failed: {}", status.ToString());
  status = (*writer)->WriteRecordBatch(*secondBatch);
  VELOX_CHECK(
      status.ok(), "Arrow WriteRecordBatch failed: {}", status.ToString());
  status = (*writer)->Close();
  VELOX_CHECK(status.ok(), "Arrow writer Close failed: {}", status.ToString());

  auto buffer = (*sink)->Finish();
  VELOX_CHECK(
      buffer.ok(),
      "Arrow BufferOutputStream finish failed: {}",
      buffer.status().ToString());
  return folly::IOBuf::copyBuffer((*buffer)->data(), (*buffer)->size());
}

class SimpleVectorLoader : public VectorLoader {
 public:
  explicit SimpleVectorLoader(VectorPtr vector) : vector_(std::move(vector)) {}

  void loadInternal(
      RowSet /*rows*/,
      ValueHook* /*hook*/,
      vector_size_t /*resultSize*/,
      VectorPtr* result) override {
    *result = vector_;
  }

 private:
  VectorPtr vector_;
};

class ArrowSerializerTest : public testing::Test,
                            public velox::test::VectorTestBase {
 protected:
  static void SetUpTestSuite() {
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
  }

  void SetUp() override {
    deregisterNamedVectorSerde(std::string(ArrowVectorSerde::name()));
    deregisterVectorSerdeFactory(ArrowVectorSerde::name());
    deregisterVectorSerde();
    ArrowVectorSerde::registerNamedVectorSerde();
    serde_ = std::make_unique<ArrowVectorSerde>();
  }

  void TearDown() override {
    deregisterNamedVectorSerde(std::string(ArrowVectorSerde::name()));
    deregisterVectorSerdeFactory(ArrowVectorSerde::name());
    deregisterVectorSerde();
  }

  // Serializes and deserializes 'input' via the batch path.
  RowVectorPtr roundTrip(const RowVectorPtr& input) {
    auto ioBuf = rowVectorToIOBufBatch(input, *pool_, serde_.get());
    return IOBufToRowVector(
        ioBuf, asRowType(input->type()), *pool_, serde_.get());
  }

  // Serializes and deserializes 'input' via the iterative path.
  RowVectorPtr roundTripIterative(const RowVectorPtr& input) {
    auto ioBuf = rowVectorToIOBuf(input, *pool_, serde_.get());
    return IOBufToRowVector(
        ioBuf, asRowType(input->type()), *pool_, serde_.get());
  }

  std::unique_ptr<ArrowVectorSerde> serde_;
};

TEST_F(ArrowSerializerTest, registrationAndKind) {
  EXPECT_EQ(
      VectorSerde::kindName(VectorSerde::Kind::kArrowIpc),
      ArrowVectorSerde::name());
  EXPECT_EQ(
      VectorSerde::kindByName(std::string(ArrowVectorSerde::name())),
      VectorSerde::Kind::kArrowIpc);

  ASSERT_TRUE(
      isRegisteredNamedVectorSerde(std::string(ArrowVectorSerde::name())));
  ArrowVectorSerde::tryRegisterNamedVectorSerde();
  auto* namedSerde = getNamedVectorSerde(std::string(ArrowVectorSerde::name()));
  ASSERT_NE(namedSerde, nullptr);
  EXPECT_EQ(namedSerde->kind(), ArrowVectorSerde::name());

  ArrowVectorSerde::registerVectorSerdeFactory();
  ASSERT_TRUE(isRegisteredVectorSerdeFactory(ArrowVectorSerde::name()));
  auto factorySerde = createVectorSerde(ArrowVectorSerde::name());
  ASSERT_NE(factorySerde, nullptr);
  EXPECT_EQ(factorySerde->kind(), ArrowVectorSerde::name());

  auto input = makeRowVector({makeFlatVector<int64_t>({1, 2, 3})});
  auto ioBuf = rowVectorToIOBufBatch(input, *pool_, factorySerde.get());
  auto output = IOBufToRowVector(
      ioBuf, asRowType(input->type()), *pool_, factorySerde.get());
  test::assertEqualVectors(input, output);
}

TEST_F(ArrowSerializerTest, estimateSerializedSize) {
  auto estimateBatch = [&](const RowVectorPtr& vector) {
    auto serializer = serde_->createBatchSerializer(pool_.get(), nullptr);
    IndexRange range{0, vector->size()};
    vector_size_t estimate{0};
    vector_size_t* estimatePtr = &estimate;
    Scratch scratch;
    serializer->estimateSerializedSize(
        vector, folly::Range(&range, 1), &estimatePtr, scratch);
    return estimate;
  };

  auto narrow = makeRowVector({makeFlatVector<int64_t>({1, 2, 3})});
  auto wide = makeRowVector({
      makeFlatVector<int64_t>({1, 2, 3}),
      makeFlatVector<std::string>({
          std::string(64, 'a'),
          std::string(64, 'b'),
          std::string(64, 'c'),
      }),
  });
  EXPECT_GT(estimateBatch(wide), estimateBatch(narrow));

  auto empty = makeRowVector({makeFlatVector<int64_t>({})});
  EXPECT_EQ(estimateBatch(empty), 0);

  // Row-index overload on VectorStreamGroup::estimateSerializedSize.
  std::vector<vector_size_t> selectedRows{0, 2};
  std::vector<vector_size_t> rowSizes(selectedRows.size(), 0);
  std::vector<vector_size_t*> rowSizePtrs{rowSizes.data(), rowSizes.data() + 1};
  Scratch scratch;
  VectorStreamGroup::estimateSerializedSize(
      wide.get(),
      folly::Range(selectedRows.data(), selectedRows.size()),
      serde_.get(),
      rowSizePtrs.data(),
      scratch);
  EXPECT_GT(rowSizes[0], 0);
  EXPECT_EQ(rowSizes[0], rowSizes[1]);

  // Both overloads saturate at INT32_MAX instead of overflowing vector_size_t.
  constexpr vector_size_t kMaxSize = std::numeric_limits<vector_size_t>::max();
  {
    vector_size_t rangeSize{kMaxSize - 10};
    vector_size_t* rangeSizePtr = &rangeSize;
    IndexRange range{0, wide->size()};
    serde_->estimateSerializedSize(
        wide.get(), folly::Range(&range, 1), &rangeSizePtr, scratch);
    EXPECT_EQ(rangeSize, kMaxSize);
  }
  {
    vector_size_t rowSize{kMaxSize - 10};
    vector_size_t* rowSizePtr = &rowSize;
    vector_size_t row{0};
    serde_->estimateSerializedSize(
        wide.get(), folly::Range(&row, 1), &rowSizePtr, scratch);
    EXPECT_EQ(rowSize, kMaxSize);
  }
}

TEST_F(ArrowSerializerTest, integers) {
  auto input = makeRowVector({
      makeFlatVector<int8_t>({1, -2, 3}),
      makeFlatVector<int16_t>({100, -200, 300}),
      makeFlatVector<int32_t>({1'000, -2'000, 3'000}),
      makeFlatVector<int64_t>({10'000, -20'000, 30'000}),
  });
  test::assertEqualVectors(input, roundTrip(input));
}

TEST_F(ArrowSerializerTest, floats) {
  auto input = makeRowVector({
      makeFlatVector<float>({1.5f, -2.5f, 3.5f}),
      makeFlatVector<double>({1.1, -2.2, 3.3}),
  });
  test::assertEqualVectors(input, roundTrip(input));
}

TEST_F(ArrowSerializerTest, booleans) {
  auto input = makeRowVector({
      makeFlatVector<bool>({true, false, true, false, true}),
  });
  test::assertEqualVectors(input, roundTrip(input));
}

TEST_F(ArrowSerializerTest, stringsAndVarbinary) {
  {
    SCOPED_TRACE("short and empty strings");
    auto input = makeRowVector({
        makeFlatVector<StringView>({"short"_sv, ""_sv, "a longer string"_sv}),
        makeFlatVector<StringView>({""_sv, ""_sv, ""_sv}),
    });
    test::assertEqualVectors(input, roundTrip(input));
  }
  {
    SCOPED_TRACE("non-inline strings");
    const std::string mediumString(128, 'a');
    const std::string largeString(4'096, 'b');
    const std::string hugeString(65'536, 'c');
    auto input = makeRowVector({
        makeFlatVector<StringView>({
            StringView(mediumString),
            StringView(largeString),
            StringView(hugeString),
            ""_sv,
            "inline"_sv,
        }),
    });
    test::assertEqualVectors(input, roundTrip(input));
  }
  {
    SCOPED_TRACE("varbinary");
    const std::string binaryPayload("\x00\x01\x02\xff\xfe", 5);
    auto input = makeRowVector({
        makeNullableFlatVector<StringView>(
            {StringView(binaryPayload), std::nullopt, ""_sv}, VARBINARY()),
    });
    test::assertEqualVectors(input, roundTrip(input));
  }
}

TEST_F(ArrowSerializerTest, temporalAndDecimals) {
  auto input = makeRowVector({
      makeNullableFlatVector<int32_t>({0, std::nullopt, 19'850}, DATE()),
      makeNullableFlatVector<Timestamp>(
          {Timestamp(1'700'000'000, 123'456'000),
           std::nullopt,
           Timestamp(0, 0)}),
      makeNullableFlatVector<int64_t>(
          {12'345, std::nullopt, -67'890}, DECIMAL(10, 2)),
      makeNullableFlatVector<int128_t>(
          {HugeInt::build(1ULL, 2ULL),
           std::nullopt,
           -HugeInt::build(1ULL, 5ULL)},
          DECIMAL(20, 4)),
  });
  test::assertEqualVectors(input, roundTrip(input));
  test::assertEqualVectors(input, roundTripIterative(input));
}

TEST_F(ArrowSerializerTest, nullsInEveryScalarType) {
  auto input = makeRowVector({
      makeNullableFlatVector<bool>({true, std::nullopt, false}),
      makeNullableFlatVector<int8_t>({1, std::nullopt, 3}),
      makeNullableFlatVector<int16_t>({100, std::nullopt, 300}),
      makeNullableFlatVector<int32_t>({1'000, std::nullopt, 3'000}),
      makeNullableFlatVector<int64_t>({10'000, std::nullopt, 30'000}),
      makeNullableFlatVector<float>({1.5f, std::nullopt, 3.5f}),
      makeNullableFlatVector<double>({1.1, std::nullopt, 3.3}),
      makeNullableFlatVector<StringView>(
          {"hello"_sv, std::nullopt, "world"_sv}),
  });
  test::assertEqualVectors(input, roundTrip(input));
  test::assertEqualVectors(input, roundTripIterative(input));
}

TEST_F(ArrowSerializerTest, allNulls) {
  {
    auto input = makeRowVector({makeNullableFlatVector<int64_t>(
        {std::nullopt, std::nullopt, std::nullopt})});
    test::assertEqualVectors(input, roundTrip(input));
  }
  {
    auto input = makeRowVector({makeNullableFlatVector<StringView>(
        {std::nullopt, std::nullopt, std::nullopt})});
    test::assertEqualVectors(input, roundTrip(input));
  }
  {
    auto input = makeRowVector({makeNullableFlatVector<bool>(
        {std::nullopt, std::nullopt, std::nullopt})});
    test::assertEqualVectors(input, roundTrip(input));
  }
  {
    auto input = makeRowVector({makeNullableFlatVector<double>(
        {std::nullopt, std::nullopt, std::nullopt})});
    test::assertEqualVectors(input, roundTrip(input));
  }
}

TEST_F(ArrowSerializerTest, batchEdgeCases) {
  {
    SCOPED_TRACE("empty batch");
    auto input = makeRowVector({makeFlatVector<int64_t>({})});
    auto batchResult = roundTrip(input);
    ASSERT_EQ(batchResult->size(), 0);
    EXPECT_EQ(batchResult->type()->toString(), input->type()->toString());

    auto iterativeResult = roundTripIterative(input);
    ASSERT_EQ(iterativeResult->size(), 0);
    EXPECT_EQ(iterativeResult->type()->toString(), input->type()->toString());
  }
  {
    SCOPED_TRACE("single row");
    auto input = makeRowVector({
        makeFlatVector<int64_t>({42}),
        makeFlatVector<StringView>({"only-one"_sv}),
    });
    test::assertEqualVectors(input, roundTrip(input));
  }
  {
    SCOPED_TRACE("large batch");
    constexpr int32_t kSize{10'000};
    std::vector<int64_t> values(kSize);
    std::iota(values.begin(), values.end(), 0);
    auto input = makeRowVector({makeFlatVector<int64_t>(values)});
    test::assertEqualVectors(input, roundTrip(input));
  }
}

TEST_F(ArrowSerializerTest, complexTypes) {
  {
    SCOPED_TRACE("array and nullable array");
    auto input = makeRowVector({
        makeArrayVector<int32_t>({{1, 2, 3}, {4, 5}, {}}),
        makeNullableArrayVector<int32_t>(
            {{{1, std::nullopt, 3}}, {{std::nullopt}}, std::nullopt}),
    });
    test::assertEqualVectors(input, roundTrip(input));
  }
  {
    SCOPED_TRACE("map and nullable map entries");
    auto input = makeRowVector({
        makeMapVector<int32_t, StringView>(
            {{{1, "a"_sv}, {2, "b"_sv}}, {{3, "c"_sv}}}),
        makeMapVector<int32_t, StringView>(
            {{{1, "a"_sv}, {2, std::nullopt}}, {{3, "c"_sv}}}),
    });
    test::assertEqualVectors(input, roundTrip(input));
  }
  {
    SCOPED_TRACE("nested row and array of rows");
    auto innerRow = makeRowVector({
        makeFlatVector<int32_t>({1, 2, 3, 4}),
        makeFlatVector<StringView>({"a"_sv, "b"_sv, "c"_sv, "d"_sv}),
    });
    auto offsets = AlignedBuffer::allocate<vector_size_t>(2, pool());
    auto* rawOffsets = offsets->asMutable<vector_size_t>();
    rawOffsets[0] = 0;
    rawOffsets[1] = 2;
    auto sizes = AlignedBuffer::allocate<vector_size_t>(2, pool());
    auto* rawSizes = sizes->asMutable<vector_size_t>();
    rawSizes[0] = 2;
    rawSizes[1] = 2;
    auto arrayOfRows = std::make_shared<ArrayVector>(
        pool(),
        ARRAY(ROW({INTEGER(), VARCHAR()})),
        nullptr,
        2,
        offsets,
        sizes,
        innerRow);
    auto input = makeRowVector({
        makeRowVector({
            makeFlatVector<int32_t>({10, 20}),
            makeFlatVector<StringView>({"x"_sv, "y"_sv}),
        }),
        arrayOfRows,
    });
    test::assertEqualVectors(input, roundTrip(input));
  }
}

TEST_F(ArrowSerializerTest, encodings) {
  {
    SCOPED_TRACE("constant vectors");
    auto input = makeRowVector({
        BaseVector::createConstant(BIGINT(), 42LL, 4, pool()),
        BaseVector::createConstant(
            VARCHAR(), "repeated_constant_str", 4, pool()),
        BaseVector::createNullConstant(BIGINT(), 4, pool()),
    });
    test::assertEqualVectors(input, roundTrip(input));
    test::assertEqualVectors(input, roundTripIterative(input));
  }
  {
    SCOPED_TRACE("dictionary vector");
    auto base = makeNullableFlatVector<StringView>(
        {"alpha"_sv, std::nullopt, "gamma_longer_than_inline"_sv});
    auto indices = makeIndices({2, 0, 1, 2});
    auto nulls = makeNulls({false, false, false, true});
    auto dictionary = BaseVector::wrapInDictionary(nulls, indices, 4, base);
    auto input = makeRowVector({dictionary});
    test::assertEqualVectors(input, roundTrip(input));
    test::assertEqualVectors(input, roundTripIterative(input));
  }
  {
    SCOPED_TRACE("lazy vector");
    auto underlying = makeFlatVector<int64_t>({10, 20, 30, 40});
    {
      auto lazy = std::make_shared<LazyVector>(
          pool(),
          BIGINT(),
          4,
          std::make_unique<SimpleVectorLoader>(underlying));
      auto input = makeRowVector({lazy});
      test::assertEqualVectors(makeRowVector({underlying}), roundTrip(input));
    }
    {
      auto lazy = std::make_shared<LazyVector>(
          pool(),
          BIGINT(),
          4,
          std::make_unique<SimpleVectorLoader>(underlying));
      auto input = makeRowVector({lazy});
      test::assertEqualVectors(
          makeRowVector({underlying}), roundTripIterative(input));
    }
  }
}

TEST_F(ArrowSerializerTest, partialRanges) {
  auto input = makeRowVector({
      makeFlatVector<int64_t>({0, 10, 20, 30, 40, 50}),
      makeNullableFlatVector<StringView>(
          {"a"_sv,
           std::nullopt,
           "ccc"_sv,
           "dddd"_sv,
           std::nullopt,
           "ffffff"_sv}),
  });

  std::vector<IndexRange> ranges{{1, 2}, {3, 0}, {4, 2}};
  auto serializer = serde_->createBatchSerializer(pool_.get(), nullptr);
  IOBufOutputStream stream(*pool_);
  Scratch scratch;
  serializer->serialize(
      input, folly::Range(ranges.data(), ranges.size()), scratch, &stream);

  auto output = IOBufToRowVector(
      *stream.getIOBuf(), asRowType(input->type()), *pool_, serde_.get());
  auto expected = makeRowVector({
      makeFlatVector<int64_t>({10, 20, 40, 50}),
      makeNullableFlatVector<StringView>(
          {std::nullopt, "ccc"_sv, std::nullopt, "ffffff"_sv}),
  });
  test::assertEqualVectors(expected, output);
}

TEST_F(ArrowSerializerTest, iterativeSerializerLifecycle) {
  auto rowType = ROW({{"a", BIGINT()}, {"b", VARCHAR()}});

  StreamArena arena(pool_.get());
  auto serializer =
      serde_->createIterativeSerializer(rowType, 6, &arena, nullptr);

  // Flushing before any append produces a valid 0-row Arrow IPC stream.
  {
    IOBufOutputStream emptyStream(*pool_);
    serializer->flush(&emptyStream);
    auto emptyResult = IOBufToRowVector(
        *emptyStream.getIOBuf(), rowType, *pool_, serde_.get());
    ASSERT_EQ(emptyResult->size(), 0);
    EXPECT_EQ(emptyResult->type()->toString(), rowType->toString());
  }

  // Appending multiple vectors and row subsets merges them in order.
  const std::string longString(256, 'c');
  auto firstBatch = makeRowVector({
      makeFlatVector<int64_t>({1, 2}),
      makeFlatVector<StringView>({"x"_sv, "y"_sv}),
  });
  auto secondBatch = makeRowVector({
      makeFlatVector<int64_t>({3, 4, 5}),
      makeFlatVector<StringView>({"a"_sv, "b"_sv, StringView(longString)}),
  });
  auto thirdBatch = makeRowVector({
      makeFlatVector<int64_t>({99, 6, 100}),
      makeFlatVector<StringView>({"skip"_sv, "z"_sv, "skip"_sv}),
  });

  const auto initialMaxSize = serializer->maxSerializedSize();
  serializer->append(firstBatch);
  serializer->append(secondBatch);
  ASSERT_TRUE(serializer->supportsAppendRows());
  std::vector<vector_size_t> selectedRows{1};
  Scratch scratch;
  serializer->append(
      thirdBatch,
      folly::Range(selectedRows.data(), selectedRows.size()),
      scratch);
  EXPECT_GT(serializer->maxSerializedSize(), initialMaxSize + 256);

  IOBufOutputStream stream(*pool_);
  serializer->flush(&stream);
  EXPECT_EQ(serializer->maxSerializedSize(), initialMaxSize);

  auto result =
      IOBufToRowVector(*stream.getIOBuf(), rowType, *pool_, serde_.get());
  auto expected = makeRowVector({
      makeFlatVector<int64_t>({1, 2, 3, 4, 5, 6}),
      makeFlatVector<StringView>(
          {"x"_sv, "y"_sv, "a"_sv, "b"_sv, StringView(longString), "z"_sv}),
  });
  test::assertEqualVectors(expected, result);

  // VectorStreamGroup::clear() resets accumulated state cleanly.
  VectorStreamGroup group(pool_.get(), serde_.get());
  group.createStreamTree(rowType, 2);
  group.append(firstBatch);
  group.clear();
  IOBufOutputStream clearedStream(*pool_);
  group.flush(&clearedStream);
  auto clearedResult = IOBufToRowVector(
      *clearedStream.getIOBuf(), rowType, *pool_, serde_.get());
  EXPECT_EQ(clearedResult->size(), 0);

  // Appended batches load LazyVectors and copy values immediately, so reader
  // state advancing or upstream buffer reuse before flush() cannot corrupt
  // already-appended rows.
  {
    class SingleBatchLoader : public VectorLoader {
     public:
      SingleBatchLoader(VectorPtr vector, const bool* readerAdvanced)
          : vector_(std::move(vector)), readerAdvanced_(readerAdvanced) {}

      void loadInternal(
          RowSet /*rows*/,
          ValueHook* /*hook*/,
          vector_size_t /*resultSize*/,
          VectorPtr* output) override {
        VELOX_CHECK(
            !*readerAdvanced_, "LazyVector loaded after reader advanced.");
        *output = vector_;
      }

     private:
      VectorPtr vector_;
      const bool* const readerAdvanced_;
    };

    bool readerAdvanced{false};
    auto lazyInts = std::make_shared<LazyVector>(
        pool(),
        BIGINT(),
        2,
        std::make_unique<SingleBatchLoader>(
            makeFlatVector<int64_t>({100, 200}), &readerAdvanced));
    auto reusableStrings = makeFlatVector<StringView>({"keep1"_sv, "keep2"_sv});
    auto transientBatch = makeRowVector({lazyInts, reusableStrings});

    serializer->append(transientBatch);
    readerAdvanced = true;
    reusableStrings->set(0, "mutated"_sv);

    IOBufOutputStream eagerStream(*pool_);
    serializer->flush(&eagerStream);
    auto eagerResult = IOBufToRowVector(
        *eagerStream.getIOBuf(), rowType, *pool_, serde_.get());
    auto expectedBatch = makeRowVector({
        makeFlatVector<int64_t>({100, 200}),
        makeFlatVector<StringView>({"keep1"_sv, "keep2"_sv}),
    });
    test::assertEqualVectors(expectedBatch, eagerResult);
  }

  // If flush() throws while writing to the OutputStream, the serializer remains
  // in a consistent reset state for subsequent append() and flush() calls.
  {
    class FailingOutputStream : public OutputStream {
     public:
      FailingOutputStream() : OutputStream(nullptr) {}

      void write(const char* /*data*/, std::streamsize /*count*/) override {
        VELOX_FAIL("Simulated OutputStream write failure.");
      }

      std::streampos tellp() const override {
        return 0;
      }

      void seekp(std::streampos /*pos*/) override {}
    };

    serializer->append(firstBatch);
    FailingOutputStream failingStream;
    VELOX_ASSERT_THROW(
        serializer->flush(&failingStream),
        "Simulated OutputStream write failure.");
    EXPECT_EQ(serializer->maxSerializedSize(), initialMaxSize);

    serializer->append(secondBatch);
    IOBufOutputStream recoveryStream(*pool_);
    serializer->flush(&recoveryStream);
    auto recoveredResult = IOBufToRowVector(
        *recoveryStream.getIOBuf(), rowType, *pool_, serde_.get());
    test::assertEqualVectors(secondBatch, recoveredResult);
  }
}

TEST_F(ArrowSerializerTest, iterativeSerializerUsesDeclaredType) {
  auto declaredNestedType = ROW("declared", BIGINT());
  auto declaredType = ROW("nested", declaredNestedType);
  auto input = makeRowVector(
      {"nested"},
      {makeRowVector({"input"}, {makeFlatVector<int64_t>({1, 2, 3})})});
  ASSERT_TRUE(input->type()->equivalent(*declaredType));
  ASSERT_NE(input->type()->toString(), declaredType->toString());

  StreamArena arena(pool_.get());
  auto serializer = serde_->createIterativeSerializer(
      declaredType, input->size(), &arena, nullptr);
  serializer->append(input);

  IOBufOutputStream stream(*pool_);
  serializer->flush(&stream);
  auto result =
      IOBufToRowVector(*stream.getIOBuf(), declaredType, *pool_, serde_.get());

  EXPECT_EQ(result->type()->toString(), declaredType->toString());
  EXPECT_EQ(
      result->childAt(0)->type()->toString(), declaredNestedType->toString());
  test::assertEqualVectors(input, result);
}

TEST_F(ArrowSerializerTest, deserializeFromByteInputStream) {
  auto firstPage = makeRowVector({
      makeFlatVector<int64_t>({1, 2, 3}),
      makeFlatVector<StringView>({"a"_sv, "b"_sv, "c"_sv}),
  });
  auto secondPage = makeRowVector({
      makeFlatVector<int64_t>({40, 50}),
      makeFlatVector<StringView>({"dd"_sv, "ee"_sv}),
  });

  IOBufOutputStream outputStream(*pool_);
  auto batchSerializer = serde_->createBatchSerializer(pool_.get(), nullptr);
  Scratch scratch;
  IndexRange firstRange{0, firstPage->size()};
  batchSerializer->serialize(
      firstPage, folly::Range(&firstRange, 1), scratch, &outputStream);
  IndexRange secondRange{0, secondPage->size()};
  batchSerializer->serialize(
      secondPage, folly::Range(&secondRange, 1), scratch, &outputStream);

  auto concatenated = outputStream.getIOBuf();
  std::vector<ByteRange> ranges;
  for (const auto& range : *concatenated) {
    ranges.push_back(
        ByteRange{
            const_cast<uint8_t*>(range.data()),
            static_cast<int32_t>(range.size()),
            0,
        });
  }
  auto byteStream = std::make_unique<BufferInputStream>(std::move(ranges));

  RowVectorPtr firstResult;
  serde_->deserialize(
      byteStream.get(),
      pool_.get(),
      asRowType(firstPage->type()),
      &firstResult,
      nullptr);
  EXPECT_FALSE(byteStream->atEnd());
  test::assertEqualVectors(firstPage, firstResult);

  RowVectorPtr secondResult;
  serde_->deserialize(
      byteStream.get(),
      pool_.get(),
      asRowType(secondPage->type()),
      &secondResult,
      nullptr);
  EXPECT_TRUE(byteStream->atEnd());
  test::assertEqualVectors(secondPage, secondResult);
}

TEST_F(ArrowSerializerTest, rowVectorNullBufferWithoutSelectedNulls) {
  // Allocated nulls buffer with all valid bits succeeds on both paths.
  {
    auto child = makeFlatVector<int64_t>({10, 20, 30});
    auto allValidNulls = allocateNulls(3, pool(), bits::kNotNull);
    auto input = std::make_shared<RowVector>(
        pool(),
        ROW("c0", BIGINT()),
        allValidNulls,
        3,
        std::vector<VectorPtr>{child});
    ASSERT_TRUE(input->mayHaveNulls());
    test::assertEqualVectors(makeRowVector({child}), roundTrip(input));
    test::assertEqualVectors(makeRowVector({child}), roundTripIterative(input));
  }

  // Row-level nulls outside the serialized IndexRange are ignored.
  {
    auto input = makeRowVector(
        {makeFlatVector<int64_t>({10, 20, 30})},
        [](auto row) { return row == 0; });
    IndexRange validTail{1, 2};
    Scratch scratch;

    auto batchSerializer = serde_->createBatchSerializer(pool_.get(), nullptr);
    IOBufOutputStream batchStream(*pool_);
    batchSerializer->serialize(
        input, folly::Range(&validTail, 1), scratch, &batchStream);
    auto batchOutput = IOBufToRowVector(
        *batchStream.getIOBuf(),
        asRowType(input->type()),
        *pool_,
        serde_.get());
    auto expected = makeRowVector({makeFlatVector<int64_t>({20, 30})});
    test::assertEqualVectors(expected, batchOutput);

    StreamArena arena(pool_.get());
    auto iterativeSerializer = serde_->createIterativeSerializer(
        asRowType(input->type()), 2, &arena, nullptr);
    iterativeSerializer->append(input, folly::Range(&validTail, 1), scratch);
    IOBufOutputStream iterativeStream(*pool_);
    iterativeSerializer->flush(&iterativeStream);
    auto iterativeOutput = IOBufToRowVector(
        *iterativeStream.getIOBuf(),
        asRowType(input->type()),
        *pool_,
        serde_.get());
    test::assertEqualVectors(expected, iterativeOutput);
  }
}

TEST_F(ArrowSerializerTest, ioBufBufferShapes) {
  const std::string nonInlineString(64, 'z');
  auto input = makeRowVector({
      makeNullableFlatVector<int64_t>({10, std::nullopt, 30, std::nullopt, 50}),
      makeNullableFlatVector<StringView>(
          {StringView(nonInlineString),
           std::nullopt,
           "inline"_sv,
           StringView(nonInlineString),
           ""_sv}),
      makeNullableFlatVector<int128_t>(
          {HugeInt::build(0ULL, 100ULL),
           std::nullopt,
           HugeInt::build(1ULL, 200ULL),
           std::nullopt,
           -HugeInt::build(1ULL, 300ULL)},
          DECIMAL(20, 4)),
  });
  auto serialized = rowVectorToIOBufBatch(input, *pool_, serde_.get());
  const auto coalesced = serialized.coalesce();

  // Contiguous, 8-byte aligned slice with headroom/tailroom stays zero-copy.
  {
    SCOPED_TRACE("aligned slice with headroom and tailroom");
    constexpr size_t kHeadroom{16};
    constexpr size_t kTailroom{24};
    folly::IOBuf sliced(
        folly::IOBuf::CREATE, kHeadroom + coalesced.size() + kTailroom);
    sliced.advance(kHeadroom);
    std::memcpy(sliced.writableData(), coalesced.data(), coalesced.size());
    sliced.append(coalesced.size());
    ASSERT_EQ(reinterpret_cast<uintptr_t>(sliced.data()) % 8, 0);

    auto* payloadStart = sliced.data();
    auto* payloadEnd = payloadStart + sliced.length();
    auto output = IOBufToRowVector(
        sliced, asRowType(input->type()), *pool_, serde_.get());
    const auto* stringData = reinterpret_cast<const uint8_t*>(
        output->childAt(1)->asFlatVector<StringView>()->valueAt(0).data());
    EXPECT_GE(stringData, payloadStart);
    EXPECT_LT(stringData, payloadEnd);
    test::assertEqualVectors(input, output);
  }

  // Unaligned contiguous slices (like Thrift payload slices inside a frame)
  // are realigned safely.
  for (size_t offset : {size_t{1}, size_t{3}, size_t{5}, size_t{7}}) {
    SCOPED_TRACE(fmt::format("unaligned offset {}", offset));
    folly::IOBuf unaligned(folly::IOBuf::CREATE, offset + coalesced.size());
    unaligned.advance(offset);
    std::memcpy(unaligned.writableData(), coalesced.data(), coalesced.size());
    unaligned.append(coalesced.size());
    ASSERT_NE(reinterpret_cast<uintptr_t>(unaligned.data()) % 8, 0);

    auto output = IOBufToRowVector(
        unaligned, asRowType(input->type()), *pool_, serde_.get());
    test::assertEqualVectors(input, output);
  }

  // Multi-fragment chained IOBuf is coalesced into an aligned buffer.
  {
    SCOPED_TRACE("chained IOBuf");
    std::unique_ptr<folly::IOBuf> head;
    constexpr size_t kChunkSize{13};
    for (size_t pos = 0; pos < coalesced.size(); pos += kChunkSize) {
      const auto chunkLength = std::min(kChunkSize, coalesced.size() - pos);
      auto chunk =
          folly::IOBuf::copyBuffer(coalesced.data() + pos, chunkLength);
      if (head == nullptr) {
        head = std::move(chunk);
      } else {
        head->prev()->appendChain(std::move(chunk));
      }
    }
    ASSERT_NE(head, nullptr);
    ASSERT_TRUE(head->isChained());

    auto output =
        IOBufToRowVector(*head, asRowType(input->type()), *pool_, serde_.get());
    test::assertEqualVectors(input, output);
  }

  // Unmanaged IOBuf copies into an owned buffer so freeing the caller's buffer
  // leaves the deserialized RowVector valid.
  {
    SCOPED_TRACE("unmanaged IOBuf");
    RowVectorPtr output;
    {
      std::vector<uint8_t> transientCopy(
          coalesced.data(), coalesced.data() + coalesced.size());
      auto unmanaged = folly::IOBuf::wrapBufferAsValue(
          transientCopy.data(), transientCopy.size());
      ASSERT_FALSE(unmanaged.isManaged());
      output = IOBufToRowVector(
          unmanaged, asRowType(input->type()), *pool_, serde_.get());
      std::memset(transientCopy.data(), 0xAB, transientCopy.size());
    }
    test::assertEqualVectors(input, output);
  }

  // Copy fallback and ByteInputStream deserialization allocate buffers from
  // the caller's Velox memory pool and release them when the output drops.
  {
    SCOPED_TRACE("velox memory pool accounting");
    constexpr size_t kPayloadBytes{64 * 1'024};
    auto largeInput = makeRowVector(
        {makeFlatVector<std::string>({std::string(kPayloadBytes, 'p')})});
    auto largeSerialized =
        rowVectorToIOBufBatch(largeInput, *pool_, serde_.get());
    const auto largeCoalesced = largeSerialized.coalesce();

    auto deserRoot = memory::memoryManager()->addRootPool("arrowDeserRoot");
    auto deserPool = deserRoot->addLeafChild("arrowDeserLeaf");
    ASSERT_EQ(deserPool->usedBytes(), 0);

    // Unaligned IOBuf copy fallback charges deserPool.
    {
      constexpr size_t kMisalignment{3};
      folly::IOBuf unaligned(
          folly::IOBuf::CREATE, largeCoalesced.size() + kMisalignment);
      unaligned.advance(kMisalignment);
      std::memcpy(
          unaligned.writableData(),
          largeCoalesced.data(),
          largeCoalesced.size());
      unaligned.append(largeCoalesced.size());
      ASSERT_NE(reinterpret_cast<uintptr_t>(unaligned.data()) % 8, 0);

      auto output = IOBufToRowVector(
          unaligned, asRowType(largeInput->type()), *deserPool, serde_.get());
      EXPECT_GE(deserPool->usedBytes(), kPayloadBytes);
      test::assertEqualVectors(largeInput, output);
    }
    EXPECT_EQ(deserPool->usedBytes(), 0);

    // ByteInputStream path charges deserPool.
    {
      std::vector<ByteRange> ranges{ByteRange{
          const_cast<uint8_t*>(largeCoalesced.data()),
          static_cast<int32_t>(largeCoalesced.size()),
          0,
      }};
      BufferInputStream byteStream(std::move(ranges));
      RowVectorPtr output;
      serde_->deserialize(
          &byteStream,
          deserPool.get(),
          asRowType(largeInput->type()),
          &output,
          nullptr);
      EXPECT_GE(deserPool->usedBytes(), kPayloadBytes);
      test::assertEqualVectors(largeInput, output);
    }
    EXPECT_EQ(deserPool->usedBytes(), 0);
  }
}

TEST_F(ArrowSerializerTest, validationErrors) {
  {
    SCOPED_TRACE("empty input");
    RowVectorPtr result;
    folly::IOBuf emptyBuf;
    VELOX_ASSERT_THROW(
        serde_->deserialize(
            emptyBuf, pool_.get(), ROW("c0", BIGINT()), &result, nullptr),
        "Empty input to Arrow IPC deserializer.");

    BufferInputStream emptyStream(
        std::vector<ByteRange>{ByteRange{nullptr, 0, 0}});
    VELOX_ASSERT_THROW(
        serde_->deserialize(
            &emptyStream, pool_.get(), ROW("c0", BIGINT()), &result, nullptr),
        "Empty input to Arrow IPC deserializer.");
  }
  {
    SCOPED_TRACE("out-of-bounds range");
    auto input = makeRowVector({makeFlatVector<int64_t>({1, 2, 3})});
    auto serializer = serde_->createBatchSerializer(pool_.get(), nullptr);
    IOBufOutputStream stream(*pool_);
    Scratch scratch;
    IndexRange invalidRange{2, 2};
    VELOX_ASSERT_THROW(
        serializer->serialize(
            input, folly::Range(&invalidRange, 1), scratch, &stream),
        "IndexRange exceeds vector size.");
  }
  {
    SCOPED_TRACE("schema mismatch");
    auto input = makeRowVector({makeFlatVector<int64_t>({1, 2, 3})});
    auto ioBuf = rowVectorToIOBufBatch(input, *pool_, serde_.get());

    RowVectorPtr result;
    VELOX_ASSERT_THROW(
        serde_->deserialize(
            ioBuf, pool_.get(), ROW("c0", VARCHAR()), &result, nullptr),
        "Arrow IPC schema mismatch: expected ROW<c0:VARCHAR>, got ROW<c0:BIGINT>.");
  }
  {
    SCOPED_TRACE("row-level nulls");
    auto input = makeRowVector(
        {makeFlatVector<int64_t>({1, 2, 3})},
        [](auto row) { return row == 1; });

    VELOX_ASSERT_THROW(
        rowVectorToIOBufBatch(input, *pool_, serde_.get()),
        "Arrow IPC serializer does not support row-level RowVector nulls.");
    VELOX_ASSERT_THROW(
        rowVectorToIOBuf(input, *pool_, serde_.get()),
        "Arrow IPC serializer does not support row-level RowVector nulls.");
  }
  {
    SCOPED_TRACE("multiple record batches");
    auto ioBuf = makeIpcStreamWithMultipleRecordBatches(
        makeInt64RecordBatch({1, 2}), makeInt64RecordBatch({3, 4}));

    RowVectorPtr result;
    VELOX_ASSERT_THROW(
        serde_->deserialize(
            *ioBuf, pool_.get(), ROW("c0", BIGINT()), &result, nullptr),
        "Arrow IPC stream contains multiple record batches, which ArrowVectorSerde does not support.");
  }
  {
    SCOPED_TRACE("trailing bytes in IOBuf");
    auto input = makeRowVector({makeFlatVector<int64_t>({1, 2})});
    auto firstBuf = rowVectorToIOBufBatch(input, *pool_, serde_.get());
    auto secondBuf = rowVectorToIOBufBatch(input, *pool_, serde_.get());
    firstBuf.prependChain(secondBuf.clone());

    RowVectorPtr result;
    VELOX_ASSERT_THROW(
        serde_->deserialize(
            firstBuf, pool_.get(), asRowType(input->type()), &result, nullptr),
        "Arrow IPC stream contains unexpected trailing bytes");
  }
}

} // namespace
} // namespace facebook::velox::serializer::arrow
