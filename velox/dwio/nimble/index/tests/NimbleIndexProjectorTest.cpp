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

#include "velox/dwio/nimble/index/tests/NimbleIndexTestBase.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <functional>
#include <future>
#include <limits>
#include <numeric>
#include <random>
#include <set>
#include <string_view>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <folly/ScopeGuard.h>
#include <folly/coro/BlockingWait.h>
#include <folly/coro/Timeout.h>
#include <folly/executors/CPUThreadPoolExecutor.h>

#include "velox/dwio/nimble/common/ChunkHeader.h"
#include "velox/dwio/nimble/common/Exceptions.h"
#include "velox/dwio/nimble/common/HybridFlatMap.h"
#include "velox/dwio/nimble/common/SchemaBuilder.h"
#include "velox/dwio/nimble/common/SchemaReader.h"
#include "velox/dwio/nimble/common/SchemaSerialization.h"
#include "velox/dwio/nimble/common/SchemaUtils.h"
#include "velox/dwio/nimble/common/SharedDictionaryConfig.h"
#include "velox/dwio/nimble/common/tests/GTestUtils.h"
#include "velox/dwio/nimble/common/tests/TestUtils.h"
#include "velox/dwio/nimble/encodings/SharedDictionaryEncoding.h"
#include "velox/dwio/nimble/encodings/selection/EncodingSelectionPolicy.h"
#include "velox/dwio/nimble/encodings/views/EncodingViewFactory.h"
#include "velox/dwio/nimble/index/ClusterIndexConfig.h"
#include "velox/dwio/nimble/index/NimbleIterator.h"
#include "velox/dwio/nimble/index/StripeStreams.h"
#include "velox/dwio/nimble/index/tests/ClusterIndexTestUtils.h"
#include "velox/dwio/nimble/reader/BatchReader.h"
#include "velox/dwio/nimble/serializer/Deserializer.h"
#include "velox/dwio/nimble/serializer/SerializationHeader.h"
#include "velox/dwio/nimble/serializer/Serializer.h"
#include "velox/dwio/nimble/serializer/StreamDataParser.h"
#include "velox/dwio/nimble/serializer/StreamReader.h"
#include "velox/dwio/nimble/tablet/Constants.h"
#include "velox/dwio/nimble/tablet/FileProperties.h"
#include "velox/dwio/nimble/tablet/FilePropertiesGenerated.h"
#include "velox/dwio/nimble/tablet/TabletReader.h"
#include "velox/dwio/nimble/tablet/TabletReaderCache.h"
#include "velox/dwio/nimble/tablet/TabletWriter.h"
#include "velox/dwio/nimble/tablet/tests/TabletTestUtils.h"
#include "velox/dwio/nimble/tests/SchemaUtils.h"
#include "velox/dwio/nimble/tests/SharedDictionaryTestUtils.h"
#include "velox/dwio/nimble/writer/ChunkedStreamWriter.h"
#include "velox/dwio/nimble/writer/Writer.h"

#include "folly/Random.h"
#include "velox/common/caching/AsyncDataCache.h"
#include "velox/common/caching/FileIds.h"
#include "velox/common/file/IoUringReader.h"
#include "velox/common/file/LocalFile.h"
#include "velox/common/io/IoStatistics.h"
#include "velox/common/memory/Memory.h"
#include "velox/common/testutil/TempFilePath.h"
#include "velox/common/testutil/TestValue.h"
#include "velox/row/CompactRow.h"
#include "velox/row/UnsafeRowFast.h"
#include "velox/serializers/KeyEncoder.h"
#include "velox/vector/fuzzer/VectorFuzzer.h"
#include "velox/vector/tests/utils/VectorMaker.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

namespace facebook::nimble::test {

TEST(StripeSelectionTest, selectedRowRange) {
  StripeSelection selection{
      .startRow = 100,
      .numRows = 10,
      .rowRange = RowRange{2, 5},
  };
  EXPECT_EQ(selection.selectedRowRange(), RowRange(102, 105));
  selection.rowRange = RowRange{0, 10};
  EXPECT_EQ(selection.selectedRowRange(), RowRange(100, 110));
  selection.rowRange = RowRange{5, 5};
  EXPECT_EQ(selection.selectedRowRange(), RowRange(105, 105));
}

TEST(StripeSelectionTest, containsFileRows) {
  StripeSelection selection{
      .startRow = 100,
      .numRows = 10,
      .rowRange = RowRange{2, 5},
  };
  EXPECT_FALSE(selection.contains(101));
  EXPECT_TRUE(selection.contains(102));
  EXPECT_TRUE(selection.contains(104));
  EXPECT_FALSE(selection.contains(105));
  selection.rowRange = RowRange{5, 5};
  EXPECT_FALSE(selection.contains(105));
}

TEST(StripeSelectionTest, validatesSelectedRowRange) {
  StripeSelection selection{
      .startRow = 100,
      .numRows = 10,
      .rowRange = RowRange{5, 4},
  };
  NIMBLE_ASSERT_THROW(
      selection.selectedRowRange(), "Selected row range is reversed");
  selection.rowRange = RowRange{0, 11};
  NIMBLE_ASSERT_THROW(
      selection.selectedRowRange(),
      "Selected row range exceeds stripe row count");
  selection.startRow = std::numeric_limits<uint32_t>::max() - 4;
  selection.rowRange = RowRange{0, 10};
  NIMBLE_ASSERT_THROW(
      selection.selectedRowRange(),
      "Selected row range exceeds file row limit");
}

TEST(StripeSelectionTest, formatsSelection) {
  const StripeSelection selection{
      .startRow = 100,
      .numRows = 10,
      .rowRange = RowRange{2, 5},
  };
  EXPECT_EQ(
      fmt::format("{}", selection),
      "StripeSelection{stripeIndex=0, startRow=100, numRows=10, "
      "rowRange=[2, 5)}");
}

TEST(NimbleTypeProjectionTest, buildsScalarProjection) {
  SchemaBuilder schemaBuilder;
  NIMBLE_SCHEMA(
      schemaBuilder,
      NIMBLE_ROW({
          {"id", NIMBLE_BIGINT()},
          {"value", NIMBLE_INTEGER()},
      }));
  auto nimbleSchema = SchemaReader::getSchema(schemaBuilder.schemaNodes());

  std::vector<Subfield> projectedSubfields;
  projectedSubfields.emplace_back("value");
  auto projection =
      buildProjectedNimbleType(nimbleSchema.get(), projectedSubfields);

  ASSERT_NE(projection.nimbleType, nullptr);
  ASSERT_EQ(projection.nimbleType->kind(), Kind::Row);
  const auto& projectedRow = projection.nimbleType->asRow();
  ASSERT_EQ(projectedRow.childrenCount(), 1);
  EXPECT_EQ(projectedRow.nameAt(0), "value");
  EXPECT_EQ(projectedRow.childAt(0)->kind(), Kind::Scalar);
  EXPECT_EQ(projection.streamOffsets, std::vector<uint32_t>({2, 1}));
  EXPECT_EQ(projection.barrierStreams, std::vector<bool>({true, false}));
}

TEST(NimbleTypeProjectionTest, buildsFlatMapProjectionWithMissingKey) {
  SchemaBuilder schemaBuilder;
  test::FlatMapChildAdder featuresAdder;
  NIMBLE_SCHEMA(
      schemaBuilder,
      NIMBLE_ROW({
          {"features", NIMBLE_FLATMAP(String, NIMBLE_INTEGER(), featuresAdder)},
      }));
  featuresAdder.addChild("a");
  featuresAdder.addChild("c");
  auto nimbleSchema = SchemaReader::getSchema(schemaBuilder.schemaNodes());

  std::vector<Subfield> projectedSubfields;
  projectedSubfields.emplace_back("features[\"a\"]");
  projectedSubfields.emplace_back("features[\"missing\"]");
  auto projection =
      buildProjectedNimbleType(nimbleSchema.get(), projectedSubfields);

  ASSERT_NE(projection.nimbleType, nullptr);
  ASSERT_EQ(projection.nimbleType->kind(), Kind::Row);
  const auto& projectedRow = projection.nimbleType->asRow();
  ASSERT_EQ(projectedRow.childrenCount(), 1);
  ASSERT_EQ(projectedRow.childAt(0)->kind(), Kind::FlatMap);
  const auto& projectedFlatMap = projectedRow.childAt(0)->asFlatMap();
  ASSERT_EQ(projectedFlatMap.childrenCount(), 2);
  EXPECT_EQ(projectedFlatMap.nameAt(0), "a");
  EXPECT_EQ(projectedFlatMap.nameAt(1), "missing");
  EXPECT_EQ(
      projection.streamOffsets,
      std::vector<uint32_t>({1, 0, 2, 3, UINT32_MAX, UINT32_MAX}));
  EXPECT_EQ(
      projection.barrierStreams,
      std::vector<bool>({true, true, false, false, false, false}));
}

TEST(NimbleTypeProjectionTest, rejectsEmptyProjection) {
  SchemaBuilder schemaBuilder;
  NIMBLE_SCHEMA(
      schemaBuilder,
      NIMBLE_ROW({
          {"value", NIMBLE_INTEGER()},
      }));
  auto nimbleSchema = SchemaReader::getSchema(schemaBuilder.schemaNodes());

  const std::vector<Subfield> projectedSubfields;
  NIMBLE_ASSERT_THROW(
      buildProjectedNimbleType(nimbleSchema.get(), projectedSubfields),
      "projectedSubfields must not be empty");
}

TEST_P(NimbleIndexProjectorTest, projectorReportsSourceMetadata) {
  const auto rowType = ROW({{"key", BIGINT()}, {"value", INTEGER()}});
  const auto input = vectorMaker_->rowVector(
      {"key", "value"},
      {vectorMaker_->flatVector<int64_t>({11, 22, 33}),
       vectorMaker_->flatVector<int32_t>({110, 220, 330})});
  std::vector<Subfield> subfields;
  subfields.emplace_back("value");

  for (const bool compactRowCountEncoding : {false, true}) {
    SCOPED_TRACE(
        fmt::format("compactRowCountEncoding={}", compactRowCountEncoding));
    writeData(
        {input},
        {"key"},
        /*flatMapColumns=*/{},
        /*stripeSize=*/1 << 20,
        /*enableStreamDeduplication=*/true,
        compactRowCountEncoding);
    auto projector = createProjector(subfields);

    EXPECT_EQ(projector->numRows(), input->size());
    EXPECT_EQ(
        projector->properties().compactRowCountEncoding(),
        compactRowCountEncoding);
    const auto projectedType =
        convertToVeloxType(*projector->projectedNimbleType());
    EXPECT_TRUE(projectedType->equivalent(*ROW("value", INTEGER())))
        << projectedType->toString();
    const auto expectedKey = makePointLookup(rowType, {"key"}, 22);
    EXPECT_EQ(
        projector->clusterIndex().keyAtRow(1), expectedKey.lowerKey.value());
    EXPECT_EQ(dataIoStats_->read().count(), 0);
  }
}

TEST_P(NimbleIndexProjectorTest, projectorLooksUpStripeSelections) {
  constexpr uint32_t kRowsPerStripe{4};
  constexpr uint32_t kNumStripes{3};
  writeResumeKeyTestData(kRowsPerStripe, kNumStripes);
  const auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});

  std::vector<Subfield> projectedSubfields;
  projectedSubfields.emplace_back("value");
  auto projector = createProjector(projectedSubfields);
  const auto bounds = makeRangeLookup(rowType, {"key"}, 2, 10);
  const auto selections = projector->lookup(bounds);

  std::vector<uint32_t> stripeIndices;
  std::vector<uint32_t> stripeStartRows;
  std::vector<uint32_t> numRowsPerStripe;
  std::vector<RowRange> rowRanges;
  for (const auto& selection : selections) {
    SCOPED_TRACE(fmt::format("stripeIndex={}", selection.stripeIndex));
    stripeIndices.push_back(selection.stripeIndex);
    stripeStartRows.push_back(selection.startRow);
    numRowsPerStripe.push_back(selection.numRows);
    rowRanges.push_back(selection.rowRange);
  }
  EXPECT_THAT(stripeIndices, ::testing::ElementsAre(0, 1, 2));
  EXPECT_THAT(stripeStartRows, ::testing::ElementsAre(0, 4, 8));
  EXPECT_THAT(
      numRowsPerStripe,
      ::testing::ElementsAre(kRowsPerStripe, kRowsPerStripe, kRowsPerStripe));
  EXPECT_THAT(
      rowRanges,
      ::testing::ElementsAre(RowRange(2, 4), RowRange(0, 4), RowRange(0, 2)));
  EXPECT_THAT(
      projector->lookup(makeRangeLookup(rowType, {"key"}, 20, 30)),
      ::testing::IsEmpty());
  EXPECT_THAT(projector->lookup(RowRange{}), ::testing::IsEmpty());
  EXPECT_THAT(
      projector->lookup(RowRange{5, 6}),
      ::testing::ElementsAre(
          ::testing::AllOf(
              ::testing::Field(&StripeSelection::stripeIndex, 1),
              ::testing::Field(&StripeSelection::startRow, 4),
              ::testing::Field(&StripeSelection::numRows, kRowsPerStripe),
              ::testing::Field(&StripeSelection::rowRange, RowRange(1, 2)))));
  EXPECT_EQ(projector->stats().numReadStripes, 0);
  EXPECT_EQ(dataIoStats_->read().count(), 0);
}

TEST_P(NimbleIndexProjectorTest, projectorLooksUpAKeyCursor) {
  writeResumeKeyTestData(/*rowsPerBatch=*/4, /*numBatches=*/3);
  const auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});
  const auto encodeKey = [&](int64_t key) {
    return makePointLookup(rowType, {"key"}, key).lowerKey.value();
  };
  std::vector<Subfield> projectedSubfields;
  projectedSubfields.emplace_back("value");
  auto projector = createProjector(projectedSubfields);

  // The key cursor of a key range reads the keys of its rows, which span the
  // three stripes.
  std::unique_ptr<index::KeyCursor> keyCursor;
  const auto bounds = makeRangeLookup(rowType, {"key"}, 2, 10);
  EXPECT_EQ(
      projector->lookup(bounds, /*keyChunk=*/std::nullopt, keyCursor),
      projector->lookup(bounds));
  ASSERT_NE(keyCursor, nullptr);
  for (int64_t key{2}; key < 10; ++key) {
    SCOPED_TRACE(key);
    ASSERT_TRUE(keyCursor->hasNext());
    EXPECT_EQ(keyCursor->next(), encodeKey(key));
  }
  EXPECT_FALSE(keyCursor->hasNext());

  // The key cursor of a key reads its row.
  EXPECT_THAT(
      projector->lookup(
          makePointLookup(rowType, {"key"}, 5),
          /*keyChunk=*/std::nullopt,
          keyCursor),
      ::testing::ElementsAre(
          ::testing::AllOf(
              ::testing::Field(&StripeSelection::stripeIndex, 1),
              ::testing::Field(&StripeSelection::rowRange, RowRange(1, 2)))));
  ASSERT_NE(keyCursor, nullptr);
  EXPECT_EQ(keyCursor->next(), encodeKey(5));
  EXPECT_FALSE(keyCursor->hasNext());

  // A miss clears the key cursor.
  for (const auto& missBounds :
       {makeRangeLookup(rowType, {"key"}, 20, 30),
        makePointLookup(rowType, {"key"}, 20)}) {
    SCOPED_TRACE(missBounds.toString());
    keyCursor = projector->clusterIndex().keyCursor(RowRange{0, 1});
    EXPECT_THAT(
        projector->lookup(missBounds, /*keyChunk=*/std::nullopt, keyCursor),
        ::testing::IsEmpty());
    EXPECT_EQ(keyCursor, nullptr);
  }
  EXPECT_EQ(projector->stats().numReadStripes, 0);
}

TEST_P(NimbleIndexProjectorTest, projectionUsesRequestValidator) {
  // Requires an index type without exposing the constraint to the projector.
  class IndexTypeRangeRequest final : public index::IndexLookup::LookupRequest {
   public:
    // Creates a range request that requires the selected index type.
    IndexTypeRangeRequest(
        velox::serializer::EncodedKeyBounds bounds,
        index::IndexType indexType)
        : LookupRequest{std::vector<velox::serializer::EncodedKeyBounds>{std::move(bounds)}, nullptr},
          indexType_{indexType} {}

    // Rejects indexes that do not meet the request's requirement.
    void validateFor(const index::IndexLookup& index) const override {
      NIMBLE_USER_CHECK_EQ(
          index.type(),
          indexType_,
          "Lookup request requires a different index type");
    }

   private:
    // Index type required by this request.
    const index::IndexType indexType_;
  };

  writeResumeKeyTestData(/*rowsPerBatch=*/4, /*numBatches=*/3);
  const auto rowType = ROW({{"key", BIGINT()}, {"value", INTEGER()}});
  std::vector<Subfield> subfields;
  subfields.emplace_back("value");
  auto projector = createProjector(subfields);
  const auto bounds = makeRangeLookup(rowType, {"key"}, 2, 10);

  const IndexTypeRangeRequest incompatible{bounds, index::IndexType::Hash};
  NIMBLE_ASSERT_USER_THROW(
      projector->projectStreams(incompatible, {}),
      "Lookup request requires a different index type");
  NIMBLE_ASSERT_USER_THROW(
      projectRows(*projector, incompatible, {}),
      "Lookup request requires a different index type");
  EXPECT_EQ(dataIoStats_->read().count(), 0);

  const IndexTypeRangeRequest request{bounds, index::IndexType::Cluster};
  const auto streams = projector->projectStreams(request, {});
  ASSERT_EQ(streams.responses.size(), 1);
  EXPECT_EQ(streams.responses[0].slices.size(), 3);
  EXPECT_EQ(projectRows(*projector, request, {}).values->size(), 8);
}

TEST_P(NimbleIndexProjectorTest, collectsNoTimingsWhenDisabled) {
  writeResumeKeyTestData(/*rowsPerBatch=*/4, /*numBatches=*/3);
  const auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});
  std::vector<Subfield> projectedSubfields;
  projectedSubfields.emplace_back("value");
  for (const bool timingEnabled : {true, false}) {
    SCOPED_TRACE(timingEnabled);
    auto projector = createProjector(projectedSubfields);
    projector->setTimingEnabled(timingEnabled);
    const auto bounds = makeRangeLookup(rowType, {"key"}, 2, 10);
    const auto request = index::IndexLookup::LookupRequest::rangeScan({bounds});
    projector->projectStreams(*request, {});
    projector->lookup(bounds);
    projector->loadStripeStreams(/*stripeOffset=*/0, /*numStripes=*/1);

    const auto stats = projector->stats();
    EXPECT_GT(stats.numReadStripes, 0);
    for (const auto& timing :
         {stats.lookupTiming,
          stats.prepareTiming,
          stats.scanTiming,
          stats.projectionTiming}) {
      if (timingEnabled) {
        EXPECT_GT(timing.count, 0);
      } else {
        EXPECT_EQ(timing, velox::CpuWallTiming{});
      }
    }
  }
}

TEST_P(NimbleIndexProjectorTest, projectorLoadsContiguousStripeStreams) {
  constexpr uint32_t kRowsPerStripe{4};
  constexpr uint32_t kNumStripes{3};
  writeResumeKeyTestData(kRowsPerStripe, kNumStripes);

  std::vector<Subfield> projectedSubfields;
  projectedSubfields.emplace_back("value");
  auto projector =
      createProjector(projectedSubfields, /*coLoadKeyStreams=*/false);
  const auto schema = projector->projectedNimbleType();
  const Encoding::Options encodingOptions{
      .useVarintRowCount = projector->properties().compactRowCountEncoding(),
  };
  EXPECT_EQ(dataIoStats_->read().count(), 0);

  auto stripes =
      projector->loadStripeStreams(/*stripeOffset=*/1, /*numStripes=*/2);
  ASSERT_THAT(stripes, ::testing::SizeIs(2));
  EXPECT_THAT(
      stripes,
      ::testing::ElementsAre(
          ::testing::Field(
              &ProjectedStripe::selection,
              ::testing::AllOf(
                  ::testing::Field(&StripeSelection::stripeIndex, 1),
                  ::testing::Field(&StripeSelection::startRow, 4),
                  ::testing::Field(&StripeSelection::numRows, kRowsPerStripe),
                  ::testing::Field(
                      &StripeSelection::rowRange,
                      RowRange(0, kRowsPerStripe)))),
          ::testing::Field(
              &ProjectedStripe::selection,
              ::testing::AllOf(
                  ::testing::Field(&StripeSelection::stripeIndex, 2),
                  ::testing::Field(&StripeSelection::startRow, 8),
                  ::testing::Field(&StripeSelection::numRows, kRowsPerStripe),
                  ::testing::Field(
                      &StripeSelection::rowRange,
                      RowRange(0, kRowsPerStripe))))));
  ASSERT_NE(stripes.front().dataHandle, nullptr);
  EXPECT_EQ(stripes.front().dataHandle, stripes.back().dataHandle);
  EXPECT_EQ(projector->stats().numReadStripes, 2);
  EXPECT_EQ(projector->stats().numLoadedStripes, 2);
  EXPECT_EQ(projector->stats().numReadRows, 2 * kRowsPerStripe);
  EXPECT_GT(projector->stats().numPlannedBytes, 0);
  EXPECT_EQ(dataIoStats_->read().count(), 1);

  // Keep earlier stream views alive across another load and projector teardown.
  auto firstStripe =
      projector->loadStripeStreams(/*stripeOffset=*/0, /*numStripes=*/1);
  ASSERT_THAT(firstStripe, ::testing::SizeIs(1));
  EXPECT_THAT(
      firstStripe.front(),
      ::testing::Field(
          &ProjectedStripe::selection,
          ::testing::AllOf(
              ::testing::Field(&StripeSelection::stripeIndex, 0),
              ::testing::Field(&StripeSelection::numRows, kRowsPerStripe),
              ::testing::Field(
                  &StripeSelection::rowRange, RowRange(0, kRowsPerStripe)))));
  stripes.push_back(std::move(firstStripe.front()));
  projector.reset();

  for (const auto& stripe : stripes) {
    SCOPED_TRACE(fmt::format("stripeIndex={}", stripe.selection.stripeIndex));
    StreamReader reader(schema, leafPool_.get(), /*options=*/{});
    reader.setStreams(
        stripe.streams,
        /*streamBufferHolders=*/{},
        /*alphabets=*/{},
        encodingOptions);
    velox::VectorPtr actual;
    folly::coro::blockingWait(reader.co_next(kRowsPerStripe, actual));
    const auto expected = vectorMaker_->rowVector(
        {"value"},
        {vectorMaker_->flatVector<int32_t>(kRowsPerStripe, [&](auto row) {
          return (stripe.selection.stripeIndex * kRowsPerStripe + row) * 10;
        })});
    velox::test::assertEqualVectors(expected, actual);
  }
}

TEST_P(NimbleIndexProjectorTest, projectorValidatesStripeLoadRange) {
  writeResumeKeyTestData(/*rowsPerBatch=*/4, /*numBatches=*/3);
  std::vector<Subfield> projectedSubfields;
  projectedSubfields.emplace_back("value");
  auto projector = createProjector(projectedSubfields);

  try {
    projector->loadStripeStreams(3, 0);
    FAIL() << "Expected a non-zero stripe-count check failure";
  } catch (const NimbleException& exception) {
    EXPECT_EQ(exception.failingExpression(), "numStripes > 0");
  }
  NIMBLE_ASSERT_THROW(
      projector->loadStripeStreams(4, 0), "Stripe index out of bounds");
  NIMBLE_ASSERT_THROW(
      projector->loadStripeStreams(2, 2),
      "Stripe load range exceeds the tablet");
  EXPECT_EQ(dataIoStats_->read().count(), 0);
}

TEST_P(NimbleIndexProjectorTest, basicColumnProjection) {
  // Schema: key (int64, sorted), col_a (int32), col_b (varchar)
  auto rowType =
      ROW({"key", "col_a", "col_b"}, {BIGINT(), INTEGER(), VARCHAR()});

  // Generate sorted data.
  const int numRows = 200;
  std::vector<int64_t> keys(numRows);
  std::vector<int32_t> colA(numRows);
  std::vector<std::string> colB(numRows);
  for (int i = 0; i < numRows; ++i) {
    keys[i] = i * 10; // 0, 10, 20, ...
    colA[i] = i * 100;
    colB[i] = fmt::format("value_{}", i);
  }

  std::vector<StringView> colBViews;
  colBViews.reserve(numRows);
  for (const auto& s : colB) {
    colBViews.emplace_back(s);
  }
  auto batch = vectorMaker_->rowVector(
      {"key", "col_a", "col_b"},
      {vectorMaker_->flatVector<int64_t>(keys),
       vectorMaker_->flatVector<int32_t>(colA),
       vectorMaker_->flatVector(colBViews)});

  writeData({batch}, {"key"});

  std::vector<Subfield> subfields;
  subfields.emplace_back("col_a");
  subfields.emplace_back("col_b");
  auto projector = createProjector(subfields);

  // Point lookup for key=50 (row index 5).
  auto pointBounds = makePointLookup(rowType, {"key"}, 50);
  const auto request =
      index::IndexLookup::LookupRequest::rangeScan({pointBounds});
  auto result = projector->projectStreams(*request, {});

  ASSERT_EQ(result.responses.size(), 1);
  const auto& response = result.responses[0];
  ASSERT_FALSE(response.slices.empty());
  EXPECT_FALSE(response.resumeKey.has_value());

  const auto& slice = response.slices[0];
  const auto rowRange = readEmbeddedRowRange(slice);
  ASSERT_GT(rowRange.numRows(), 0);

  // Coalesce the chunk slice IOBuf chain into a contiguous buffer that the
  // Deserializer can read end-to-end.
  auto coalesced = coalesceChunkSlice(slice);
  const std::string_view projectedData{
      reinterpret_cast<const char*>(coalesced.data()), coalesced.length()};

  DeserializerOptions deserOptions;
  // Deserialize using nimble Deserializer with nimble schema.
  auto projectedVeloxType = ROW({"col_a", "col_b"}, {INTEGER(), VARCHAR()});
  auto projectedNimbleSchema = convertToNimbleType(*projectedVeloxType);
  Deserializer deserializer(
      projectedNimbleSchema, leafPool_.get(), deserOptions);

  VectorPtr deserialized;
  deserializer.deserialize(projectedData, deserialized);
  ASSERT_NE(deserialized, nullptr);

  auto* rowResult = deserialized->as<RowVector>();
  ASSERT_NE(rowResult, nullptr);
  // The Deserializer honors the header's row range at decode time, so the
  // output contains exactly the requested rows starting at index 0.
  ASSERT_EQ(rowResult->size(), rowRange.numRows());
  auto* colAResult = rowResult->childAt(0)->as<FlatVector<int32_t>>();
  ASSERT_NE(colAResult, nullptr);
  // key=50 -> colA=500 (single-row point lookup).
  EXPECT_EQ(colAResult->valueAt(0), 500);
}

TEST_P(NimbleIndexProjectorTest, projectsFlatRowsWithEncodingViews) {
  auto rowType =
      ROW({"key", "value", "nullable_value"}, {BIGINT(), INTEGER(), TINYINT()});

  constexpr int kRowsPerBatch{100};
  std::vector<RowVectorPtr> batches;
  for (int batchIndex{0}; batchIndex < 2; ++batchIndex) {
    std::vector<int64_t> keys(kRowsPerBatch);
    std::vector<int32_t> values(kRowsPerBatch);
    std::vector<std::optional<int8_t>> nullableValues(kRowsPerBatch);
    for (int row{0}; row < kRowsPerBatch; ++row) {
      const auto sourceRow = batchIndex * kRowsPerBatch + row;
      keys[row] = sourceRow;
      values[row] = sourceRow * 10;
      nullableValues[row] = sourceRow == 5
          ? std::nullopt
          : std::optional<int8_t>{static_cast<int8_t>(sourceRow % 100)};
    }
    batches.push_back(vectorMaker_->rowVector(
        {"key", "value", "nullable_value"},
        {vectorMaker_->flatVector<int64_t>(keys),
         vectorMaker_->flatVector<int32_t>(values),
         vectorMaker_->flatVectorNullable<int8_t>(nullableValues)}));
  }
  writeData(
      batches,
      {"key"},
      /*flatMapColumns=*/{},
      /*stripeSize=*/1 << 20);

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");
  subfields.emplace_back("nullable_value");
  auto projector = createProjector(subfields);

  const auto request = index::IndexLookup::LookupRequest::rangeScan({
      makePointLookup(rowType, {"key"}, 150),
      makePointLookup(rowType, {"key"}, 5),
      makePointLookup(rowType, {"key"}, 999),
      makePointLookup(rowType, {"key"}, 120),
  });
  auto result = projectRows(*projector, *request, {});

  ASSERT_NE(result.values, nullptr);
  auto expected = vectorMaker_->rowVector(
      {"value", "nullable_value"},
      {vectorMaker_->flatVector<int32_t>({1'500, 50, 1'200}),
       vectorMaker_->flatVectorNullable<int8_t>(
           {int8_t{50}, std::nullopt, int8_t{20}})});
  velox::test::assertEqualVectors(expected, result.values);

  std::vector<vector_size_t> responseOffsets;
  std::vector<vector_size_t> responseSizes;
  for (const auto& response : result.responses) {
    responseOffsets.push_back(response.offset);
    responseSizes.push_back(response.size);
    EXPECT_FALSE(response.resumeKey.has_value());
  }
  EXPECT_EQ(responseOffsets, std::vector<vector_size_t>({0, 1, 2, 2}));
  EXPECT_EQ(responseSizes, std::vector<vector_size_t>({1, 1, 0, 1}));
  EXPECT_EQ(projector->stats().numProjectedRows, 3);
}

TEST_P(NimbleIndexProjectorTest, projectsNeighborRequestsOfOneStripe) {
  constexpr int kNumRows{200};
  std::vector<int64_t> keys(kNumRows);
  std::vector<int32_t> values(kNumRows);
  std::vector<std::vector<int64_t>> ids(kNumRows);
  for (int row{0}; row < kNumRows; ++row) {
    keys[row] = row;
    values[row] = row * 10;
    ids[row] = std::vector<int64_t>(row % 3, row);
  }
  writeData(
      {vectorMaker_->rowVector(
          {"key", "value", "ids"},
          {vectorMaker_->flatVector<int64_t>(keys),
           vectorMaker_->flatVector<int32_t>(values),
           vectorMaker_->arrayVector<int64_t>(ids)})},
      {"key"},
      /*flatMapColumns=*/{},
      /*stripeSize=*/1 << 20);
  const auto rowType = ROW({{"key", BIGINT()}, {"value", INTEGER()}});

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");
  subfields.emplace_back("ids");
  auto projector = createProjector(subfields);
  // Requests whose rows follow each other in the stripe and in the output,
  // then a repeated row, a row before the previous one, a range, a missing
  // key and a row after a gap.
  const std::vector<int64_t> pointKeys{10, 11, 12, 12, 11};
  std::vector<velox::serializer::EncodedKeyBounds> lookups;
  lookups.reserve(pointKeys.size() + 3);
  for (const auto key : pointKeys) {
    lookups.push_back(makePointLookup(rowType, {"key"}, key));
  }
  lookups.push_back(makeRangeLookup(rowType, {"key"}, 20, 24));
  lookups.push_back(makePointLookup(rowType, {"key"}, 999));
  lookups.push_back(makePointLookup(rowType, {"key"}, 40));
  const auto request =
      index::IndexLookup::LookupRequest::rangeScan(std::move(lookups));
  const auto result = projectRows(*projector, *request, {});

  const std::vector<int64_t> expectedKeys{
      10, 11, 12, 12, 11, 20, 21, 22, 23, 40};
  std::vector<int32_t> expectedValues;
  std::vector<std::vector<int64_t>> expectedIds;
  expectedValues.reserve(expectedKeys.size());
  expectedIds.reserve(expectedKeys.size());
  for (const auto key : expectedKeys) {
    expectedValues.push_back(static_cast<int32_t>(key * 10));
    expectedIds.push_back(ids[key]);
  }
  velox::test::assertEqualVectors(
      vectorMaker_->rowVector(
          {"value", "ids"},
          {vectorMaker_->flatVector<int32_t>(expectedValues),
           vectorMaker_->arrayVector<int64_t>(expectedIds)}),
      result.values);
  std::vector<vector_size_t> responseOffsets;
  std::vector<vector_size_t> responseSizes;
  for (const auto& response : result.responses) {
    responseOffsets.push_back(response.offset);
    responseSizes.push_back(response.size);
  }
  EXPECT_EQ(
      responseOffsets, std::vector<vector_size_t>({0, 1, 2, 3, 4, 5, 9, 9}));
  EXPECT_EQ(
      responseSizes, std::vector<vector_size_t>({1, 1, 1, 1, 1, 4, 0, 1}));
}

TEST_P(NimbleIndexProjectorTest, projectsRowsWithCachedEncodingViews) {
  auto rowType =
      ROW({"key", "value", "nullable_value"}, {BIGINT(), INTEGER(), TINYINT()});

  constexpr int kRowsPerBatch{100};
  std::vector<RowVectorPtr> batches;
  for (int batchIndex{0}; batchIndex < 2; ++batchIndex) {
    std::vector<int64_t> keys(kRowsPerBatch);
    std::vector<int32_t> values(kRowsPerBatch);
    std::vector<std::optional<int8_t>> nullableValues(kRowsPerBatch);
    for (int row{0}; row < kRowsPerBatch; ++row) {
      const auto sourceRow = batchIndex * kRowsPerBatch + row;
      keys[row] = sourceRow;
      values[row] = sourceRow * 10;
      nullableValues[row] = sourceRow == 5
          ? std::nullopt
          : std::optional<int8_t>{static_cast<int8_t>(sourceRow % 100)};
    }
    batches.push_back(vectorMaker_->rowVector(
        {"key", "value", "nullable_value"},
        {vectorMaker_->flatVector<int64_t>(keys),
         vectorMaker_->flatVector<int32_t>(values),
         vectorMaker_->flatVectorNullable<int8_t>(nullableValues)}));
  }
  writeData(
      batches,
      {"key"},
      /*flatMapColumns=*/{},
      /*stripeSize=*/1 << 20);

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");
  subfields.emplace_back("nullable_value");
  auto projector = createProjector(subfields);

  const auto request = index::IndexLookup::LookupRequest::rangeScan({
      makeRangeLookup(rowType, {"key"}, 3, 8),
      makePointLookup(rowType, {"key"}, 150),
  });
  const auto expected = vectorMaker_->rowVector(
      {"value", "nullable_value"},
      {vectorMaker_->flatVector<int32_t>({30, 40, 50, 60, 70, 1'500}),
       vectorMaker_->flatVectorNullable<int8_t>({
           int8_t{3},
           int8_t{4},
           std::nullopt,
           int8_t{6},
           int8_t{7},
           int8_t{50},
       })});
  // The projector keeps one reader and decodes each call with the encoding
  // options of the call, including a call that switches back.
  for (const bool cacheEncodingView : {false, true, false}) {
    SCOPED_TRACE(fmt::format("cacheEncodingView={}", cacheEncodingView));
    const auto result = projectRows(
        *projector, *request, {.cacheEncodingView = cacheEncodingView});
    ASSERT_NE(result.values, nullptr);
    velox::test::assertEqualVectors(expected, result.values);
  }
}

// With zeroCopyStrings, a read of every row of a stripe returns the strings
// that lie in its loaded streams as views over the loaded bytes instead of
// copies, and the result keeps those bytes alive after the projector is gone.
TEST_P(NimbleIndexProjectorTest, projectsRowsWithZeroCopyStrings) {
  const auto rowType = ROW({{"key", BIGINT()}, {"name", VARCHAR()}});
  constexpr int kNumRows{100};
  std::vector<int64_t> keys(kNumRows);
  std::vector<std::string> names(kNumRows);
  for (int row{0}; row < kNumRows; ++row) {
    keys[row] = row;
    names[row] = fmt::format("a name too long to inline {:04}", row);
  }
  // Uncompressed Trivial strings lie in their stream as they are.
  WriterOptions writerOptions;
  writerOptions.encodingSelectionPolicyCreator =
      [encodingFactory = ManualEncodingSelectionPolicyFactory{
           {{EncodingType::Trivial, 1.0f}},
           /*compressionOptions=*/std::nullopt}](DataType dataType) {
        return encodingFactory.createPolicy(dataType);
      };
  writerOptions.clusterIndexConfig = makeClusterIndexConfig({"key"});
  writeBatches(
      {vectorMaker_->rowVector(
          {"key", "name"},
          {vectorMaker_->flatVector<int64_t>(keys),
           vectorMaker_->flatVector<std::string>(names)})},
      std::move(writerOptions));

  std::vector<Subfield> subfields;
  subfields.emplace_back("name");
  const auto request = index::IndexLookup::LookupRequest::rangeScan(
      {makeRangeLookup(rowType, {"key"}, 0, kNumRows)});
  const auto expected = vectorMaker_->rowVector(
      {"name"}, {vectorMaker_->flatVector<std::string>(names)});
  for (const bool zeroCopyStrings : {false, true}) {
    SCOPED_TRACE(fmt::format("zeroCopyStrings={}", zeroCopyStrings));
    auto projector = createProjector(subfields);
    const auto result =
        projectRows(*projector, *request, {.zeroCopyStrings = zeroCopyStrings});
    projector.reset();
    ASSERT_NE(result.values, nullptr);
    velox::test::assertEqualVectors(expected, result.values);
    const auto& stringBuffers = result.values->childAt(0)
                                    ->asFlatVector<velox::StringView>()
                                    ->stringBuffers();
    EXPECT_EQ(
        std::any_of(
            stringBuffers.begin(),
            stringBuffers.end(),
            [](const auto& buffer) { return buffer->isView(); }),
        zeroCopyStrings);
  }
}

// A cluster index that stores its key chunks in stripes puts each stripe's key
// stream first, as stream 0, ahead of the column streams. Projections read
// only the column streams and serve the same rows.
TEST_P(NimbleIndexProjectorTest, projectsFileWithStripeKeyStreams) {
  const auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});
  constexpr int kNumBatches{3};
  constexpr int kRowsPerBatch{100};
  std::vector<RowVectorPtr> batches;
  for (int batchIndex{0}; batchIndex < kNumBatches; ++batchIndex) {
    const auto firstKey = batchIndex * kRowsPerBatch;
    batches.push_back(vectorMaker_->rowVector(
        {"key", "value"},
        {vectorMaker_->flatVector<int64_t>(
             kRowsPerBatch, [firstKey](auto row) { return firstKey + row; }),
         vectorMaker_->flatVector<int32_t>(kRowsPerBatch, [firstKey](auto row) {
           return (firstKey + row) * 10;
         })}));
  }
  WriterOptions options;
  options.encodingSelectionPolicyCreator = encodingViewSelectionPolicy();
  options.clusterIndexConfig = makeClusterIndexConfig({"key"});
  options.clusterIndexKeyStreamLayout = index::KeyStreamLayout::kStripe;
  // One stripe per batch.
  options.flushPolicyFactory = [] {
    return std::make_unique<LambdaFlushPolicy>(
        [](const StripeProgress& /*progress*/) { return true; });
  };
  writeBatches(batches, std::move(options));
  ASSERT_EQ(openSinkTablet()->stripeCount(), kNumBatches);

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");
  auto projector = createProjector(subfields);

  // A key in the second stripe, and a range across the first two stripes.
  const auto request = index::IndexLookup::LookupRequest::rangeScan({
      makePointLookup(rowType, {"key"}, 150),
      makeRangeLookup(rowType, {"key"}, 95, 105),
  });
  const auto rows = projectRows(*projector, *request, {});
  std::vector<int32_t> expectedValues{1'500};
  for (int key = 95; key < 105; ++key) {
    expectedValues.push_back(key * 10);
  }
  velox::test::assertEqualVectors(
      vectorMaker_->rowVector(
          {"value"}, {vectorMaker_->flatVector<int32_t>(expectedValues)}),
      rows.values);

  // The serialized slices decode with the projected schema.
  const auto pointRequest = index::IndexLookup::LookupRequest::rangeScan(
      {makePointLookup(rowType, {"key"}, 150)});
  const auto streams = projector->projectStreams(*pointRequest, {});
  ASSERT_EQ(streams.responses.size(), 1);
  ASSERT_EQ(streams.responses[0].slices.size(), 1);
  const auto coalesced = coalesceChunkSlice(streams.responses[0].slices[0]);
  Deserializer deserializer(
      convertToNimbleType(*ROW({"value"}, {INTEGER()})),
      leafPool_.get(),
      DeserializerOptions{});
  VectorPtr deserialized;
  deserializer.deserialize(
      std::string_view{
          reinterpret_cast<const char*>(coalesced.data()), coalesced.length()},
      deserialized);
  velox::test::assertEqualVectors(
      vectorMaker_->rowVector(
          {"value"}, {vectorMaker_->flatVector<int32_t>({1'500})}),
      deserialized);
}

namespace {

// A file of makeEvenKeyFile(), one stripe per batch.
struct EvenKeyFile {
  std::vector<RowVectorPtr> batches;
  // First row of each stripe, then the number of rows of the file. Row r holds
  // key 2 * r.
  std::vector<int64_t> stripeStartRows;

  int64_t firstKey(size_t stripe) const {
    return 2 * stripeStartRows.at(stripe);
  }

  int64_t lastKey(size_t stripe) const {
    return 2 * (stripeStartRows.at(stripe + 1) - 1);
  }
};

// Returns a file of a batch of 'numRowsPerBatch[i]' rows for each i, whose keys
// are the even numbers from 0 up, so that an odd key falls in a stripe or
// between two without being in the file. The values are random, so that the
// stripes hold different projected bytes.
EvenKeyFile makeEvenKeyFile(
    velox::test::VectorMaker& vectorMaker,
    const std::vector<vector_size_t>& numRowsPerBatch,
    folly::detail::DefaultGenerator& random) {
  EvenKeyFile file;
  file.stripeStartRows.push_back(0);
  for (const auto numRows : numRowsPerBatch) {
    const auto firstKey = 2 * file.stripeStartRows.back();
    file.batches.push_back(vectorMaker.rowVector(
        {"key", "value"},
        {vectorMaker.flatVector<int64_t>(
             numRows, [firstKey](auto row) { return firstKey + 2 * row; }),
         vectorMaker.flatVector<int32_t>(numRows, [&random](auto /*row*/) {
           return static_cast<int32_t>(folly::Random::rand32(random));
         })}));
    file.stripeStartRows.push_back(file.stripeStartRows.back() + numRows);
  }
  return file;
}

// Describes the limits of 'options' for a trace.
std::string limitsString(const NimbleIndexProjector::Options& options) {
  return fmt::format(
      "maxRows {}, maxBytes {}, maxRowsPerRequest {}, needResumeKey {}",
      options.maxRows,
      options.maxBytes,
      options.maxRowsPerRequest,
      options.needResumeKey);
}

} // namespace

// Runs the tests of co-loads, which read the key streams that only a file
// storing its key chunks in stripes has.
class NimbleIndexProjectorCoLoadTest : public NimbleIndexProjectorTest {
 public:
  // Returns NimbleIndexProjectorTestBase::getTestParams() with keyStreamLayout
  // set to kStripe.
  static std::vector<TestParam> getTestParams() {
    auto params = NimbleIndexProjectorTestBase::getTestParams();
    for (auto& param : params) {
      param.keyStreamLayout = index::KeyStreamLayout::kStripe;
    }
    return params;
  }

 protected:
  // Projects 'request' under 'options' with a co-load from a fresh reader,
  // whose index has its partition loaded and no key chunk decoded, and checks
  // the co-load against a projection that reads the key chunks first. A
  // co-load picks its stripes from metadata before the lookup, so a co-load
  // that stops picking stripes before planning stops would return fewer rows,
  // or fail on a stripe that it did not load. The co-load must return the same
  // rows, response offsets and sizes and resume keys, read rows of the same
  // stripes, make one data read when it loads stripes, and read no index bytes,
  // as it takes the resume keys from the key streams that it read. It hands a
  // request that planning does not reach its lower key back also when the
  // request selects no row, where the projection that reads the key chunks
  // first hands back none.
  void expectCoLoadMatchesKeyChunksFirst(
      const std::vector<Subfield>& subfields,
      const index::IndexLookup::LookupRequest& request,
      NimbleIndexProjector::Options options) {
    resetReaders();
    // Loads the index partition with a co-load, which decodes the key chunks
    // that it reads in place and keeps none.
    projectRows(*createProjector(subfields), request, {});

    auto projector = createProjector(subfields, /*coLoadKeyStreams=*/true);
    const auto indexBytesBefore = indexBytesRead();
    const auto dataReadsBefore = dataIoStats_->read().count();
    const auto rows = projectRows(*projector, request, options);
    const auto stats = projector->stats();
    EXPECT_EQ(
        dataIoStats_->read().count() - dataReadsBefore,
        stats.numLoadedStripes > 0 ? 1 : 0);
    EXPECT_EQ(indexBytesRead(), indexBytesBefore);

    auto expectedProjector =
        createProjector(subfields, /*coLoadKeyStreams=*/false);
    const auto expected = projectRows(*expectedProjector, request, options);
    velox::test::assertEqualVectors(expected.values, rows.values);
    ASSERT_EQ(rows.responses.size(), expected.responses.size());
    for (size_t i = 0; i < rows.responses.size(); ++i) {
      SCOPED_TRACE(fmt::format("request {}", i));
      const auto& response = rows.responses[i];
      const auto& expectedResponse = expected.responses[i];
      EXPECT_EQ(response.offset, expectedResponse.offset);
      EXPECT_EQ(response.size, expectedResponse.size);
      if (expectedResponse.size == 0 &&
          !expectedResponse.resumeKey.has_value() &&
          response.resumeKey.has_value()) {
        EXPECT_EQ(
            response.resumeKey,
            request.rangeBound(static_cast<uint32_t>(i)).lowerKey);
      } else {
        EXPECT_EQ(response.resumeKey, expectedResponse.resumeKey);
      }
    }
    EXPECT_EQ(stats.numReadStripes, expectedProjector->stats().numReadStripes);
    EXPECT_GE(stats.numLoadedStripes, stats.numReadStripes);
  }
};

// A file that stores its key chunks in stripes lets a projection read the key
// streams that resolve its key bounds in the same load as the stripe streams.
// Without the co-load, it reads the key chunks from the index first. A co-load
// reads no index bytes and still makes one data read.
TEST_P(NimbleIndexProjectorCoLoadTest, coLoadsKeyStreamsWithStripeStreams) {
  const auto rowType = ROW({{"key", BIGINT()}, {"value", INTEGER()}});
  writeStripeKeyStreamData(
      makeEvenKeyBatches(*vectorMaker_, /*numBatches=*/3),
      /*enableStreamChecksums=*/false);
  std::vector<Subfield> subfields;
  subfields.emplace_back("value");

  for (const bool coLoadKeyStreams : {false, true}) {
    SCOPED_TRACE(fmt::format("coLoadKeyStreams={}", coLoadKeyStreams));
    // Drops the previous tablet, whose index keeps the key chunks it decoded.
    resetReaders();
    auto projector = createProjector(subfields, coLoadKeyStreams);
    const NimbleIndexProjector::Options options;

    // Loads the index partition, which covers all three stripes, so the
    // projection below reads no index metadata.
    auto firstStripeRequest = index::IndexLookup::LookupRequest::rangeScan(
        {makePointLookup(rowType, {"key"}, 10)});
    projectRows(*projector, *firstStripeRequest, options);

    const auto indexBytesBefore = indexBytesRead();
    const auto dataReadsBefore = dataIoStats_->read().count();
    auto request = index::IndexLookup::LookupRequest::rangeScan(
        {makePointLookup(rowType, {"key"}, 300)});
    const auto rows = projectRows(*projector, *request, options);
    velox::test::assertEqualVectors(
        vectorMaker_->rowVector(
            {"value"}, {vectorMaker_->flatVector<int32_t>({3'000})}),
        rows.values);
    EXPECT_EQ(dataIoStats_->read().count() - dataReadsBefore, 1);
    const auto indexBytes = indexBytesRead() - indexBytesBefore;
    if (!coLoadKeyStreams) {
      EXPECT_GT(indexBytes, 0);
      EXPECT_EQ(projector->stats().numKeyStreamCoLoads, 0);
    } else {
      EXPECT_EQ(indexBytes, 0);
      EXPECT_EQ(projector->stats().numKeyStreamCoLoads, 2);
    }
    // Each projection loads only the stripe of its key, with or without a
    // co-load.
    EXPECT_EQ(projector->stats().numReadStripes, 2);
    EXPECT_EQ(projector->stats().numLoadedStripes, 2);
  }
}

TEST_P(NimbleIndexProjectorCoLoadTest, rowWindowPrecedesStripePlanning) {
  const auto rowType = ROW({{"key", BIGINT()}, {"value", INTEGER()}});
  writeStripeKeyStreamData(
      makeEvenKeyBatches(*vectorMaker_, /*numBatches=*/3),
      /*enableStreamChecksums=*/false);
  std::vector<Subfield> subfields;
  subfields.emplace_back("value");
  const auto request = index::IndexLookup::LookupRequest::rangeScan(
      {makeRangeLookup(rowType, {"key"}, 0, 600)},
      std::make_shared<index::IndexLookup::LookupOptions>(RowRange{200, 205}));
  const auto expected = vectorMaker_->rowVector(
      {"value"}, {vectorMaker_->flatVector<int32_t>(evenKeyValues(400, 410))});
  for (const bool coLoadKeyStreams : {false, true}) {
    auto projector = createProjector(subfields, coLoadKeyStreams);
    const auto rows = projectRows(*projector, *request, {.maxRows = 1});
    velox::test::assertEqualVectors(expected, rows.values);
    ASSERT_EQ(rows.responses.size(), 1);
    EXPECT_EQ(rows.responses[0].size, 5);
    EXPECT_EQ(projector->stats().numReadStripes, 1);
    EXPECT_EQ(projector->stats().numKeyStreamCoLoads, 0);
  }
}

// A co-load reads the stripes a key bound can fall in before it knows whether
// the key is in the file. A key missing from inside a stripe costs that
// stripe, also ahead of a stripe that the projection reads rows from. A key
// past the last key of the file costs nothing.
TEST_P(NimbleIndexProjectorCoLoadTest, coLoadReadsStripesOfMissingKeys) {
  const auto rowType = ROW({{"key", BIGINT()}, {"value", INTEGER()}});
  writeStripeKeyStreamData(
      makeEvenKeyBatches(*vectorMaker_, /*numBatches=*/3),
      /*enableStreamChecksums=*/false);
  std::vector<Subfield> subfields;
  subfields.emplace_back("value");
  auto projector = createProjector(subfields);

  // Key 301 falls in the second stripe, which holds keys 200 to 398. Key 1'000
  // is past the last key, 598.
  auto request = index::IndexLookup::LookupRequest::rangeScan({
      makePointLookup(rowType, {"key"}, 301),
      makePointLookup(rowType, {"key"}, 1'000),
  });
  {
    const auto result = projector->projectStreams(*request, {});
    ASSERT_EQ(result.responses.size(), 2);
    EXPECT_THAT(result.responses[0].slices, ::testing::IsEmpty());
    EXPECT_THAT(result.responses[1].slices, ::testing::IsEmpty());
    EXPECT_EQ(dataIoStats_->read().count(), 1);
    EXPECT_EQ(projector->stats().numKeyStreamCoLoads, 1);
    EXPECT_EQ(projector->stats().numReadStripes, 0);
    EXPECT_EQ(projector->stats().numLoadedStripes, 1);
  }

  request = index::IndexLookup::LookupRequest::rangeScan(
      {makePointLookup(rowType, {"key"}, 1'000)});
  {
    const auto result = projector->projectStreams(*request, {});
    ASSERT_EQ(result.responses.size(), 1);
    EXPECT_THAT(result.responses[0].slices, ::testing::IsEmpty());
    EXPECT_EQ(dataIoStats_->read().count(), 1);
    EXPECT_EQ(projector->stats().numKeyStreamCoLoads, 1);
    EXPECT_EQ(projector->stats().numReadStripes, 0);
    EXPECT_EQ(projector->stats().numLoadedStripes, 1);
  }

  // Key 11 falls in the first stripe and is missing, and key 300 is in the
  // second stripe. The co-load reads both stripes, and the projection reads
  // the rows of key 300 from the second.
  request = index::IndexLookup::LookupRequest::rangeScan({
      makePointLookup(rowType, {"key"}, 11),
      makePointLookup(rowType, {"key"}, 300),
  });
  {
    const auto rows = projectRows(*projector, *request, {});
    velox::test::assertEqualVectors(
        vectorMaker_->rowVector(
            {"value"}, {vectorMaker_->flatVector<int32_t>({3'000})}),
        rows.values);
    std::vector<vector_size_t> responseSizes;
    responseSizes.reserve(rows.responses.size());
    for (const auto& response : rows.responses) {
      responseSizes.push_back(response.size);
    }
    EXPECT_THAT(responseSizes, ::testing::ElementsAre(0, 1));
    EXPECT_EQ(dataIoStats_->read().count(), 2);
    EXPECT_EQ(projector->stats().numKeyStreamCoLoads, 2);
    EXPECT_EQ(projector->stats().numReadStripes, 1);
    EXPECT_EQ(projector->stats().numLoadedStripes, 3);
  }
}

// A co-load reads the stripes of the bounds of the requests with their key
// streams, and serves the rows of ranges across stripes and of ranges open at
// either end from the same load.
TEST_P(NimbleIndexProjectorCoLoadTest, coLoadResolvesRangesAcrossStripes) {
  const auto rowType = ROW({{"key", BIGINT()}, {"value", INTEGER()}});
  writeStripeKeyStreamData(
      makeEvenKeyBatches(*vectorMaker_, /*numBatches=*/3),
      /*enableStreamChecksums=*/false);
  std::vector<Subfield> subfields;
  subfields.emplace_back("value");

  // Keys 190 to 408 span the three stripes. Keys from 500 are in the last
  // stripe, and keys before 10 in the first.
  auto keysFrom500 = makePointLookup(rowType, {"key"}, 500);
  keysFrom500.upperKey.reset();
  auto keysBefore10 = makeRangeLookup(rowType, {"key"}, 0, 10);
  keysBefore10.lowerKey.reset();
  auto request = index::IndexLookup::LookupRequest::rangeScan({
      makeRangeLookup(rowType, {"key"}, 190, 410),
      makePointLookup(rowType, {"key"}, 300),
      keysFrom500,
      keysBefore10,
  });
  std::vector<int32_t> expectedValues;
  for (const auto& values :
       {evenKeyValues(190, 410),
        evenKeyValues(300, 301),
        evenKeyValues(500, 600),
        evenKeyValues(0, 10)}) {
    expectedValues.insert(expectedValues.end(), values.begin(), values.end());
  }
  const auto expected = vectorMaker_->rowVector(
      {"value"}, {vectorMaker_->flatVector<int32_t>(expectedValues)});

  auto projector = createProjector(subfields);
  const auto rows = projectRows(*projector, *request, {});
  velox::test::assertEqualVectors(expected, rows.values);
  std::vector<vector_size_t> responseSizes;
  responseSizes.reserve(rows.responses.size());
  for (const auto& response : rows.responses) {
    responseSizes.push_back(response.size);
  }
  EXPECT_THAT(responseSizes, ::testing::ElementsAre(110, 1, 50, 5));
  EXPECT_EQ(dataIoStats_->read().count(), 1);
  EXPECT_EQ(projector->stats().numKeyStreamCoLoads, 1);
  EXPECT_EQ(projector->stats().numReadStripes, 3);
  EXPECT_EQ(projector->stats().numLoadedStripes, 3);
}

// A range whose bounds are in the first and the last stripe selects every row
// of the stripe between them, which holds no key chunk that the lookup
// decodes. The co-load reads that stripe, with its key stream like every
// stripe it reads, in the same load as the stripes of the bounds.
TEST_P(NimbleIndexProjectorCoLoadTest, coLoadReadsStripesBetweenBounds) {
  const auto rowType = ROW({{"key", BIGINT()}, {"value", INTEGER()}});
  writeStripeKeyStreamData(
      makeEvenKeyBatches(*vectorMaker_, /*numBatches=*/3),
      /*enableStreamChecksums=*/false);
  std::vector<Subfield> subfields;
  subfields.emplace_back("value");
  auto projector = createProjector(subfields);

  auto request = index::IndexLookup::LookupRequest::rangeScan(
      {makeRangeLookup(rowType, {"key"}, 190, 410)});
  const auto rows = projectRows(*projector, *request, {});
  velox::test::assertEqualVectors(
      vectorMaker_->rowVector(
          {"value"},
          {vectorMaker_->flatVector<int32_t>(evenKeyValues(190, 410))}),
      rows.values);
  EXPECT_EQ(dataIoStats_->read().count(), 1);
  EXPECT_EQ(projector->stats().numKeyStreamCoLoads, 1);
  EXPECT_EQ(projector->stats().numReadStripes, 3);
  EXPECT_EQ(projector->stats().numLoadedStripes, 3);

  // maxRows stops a projection at a stripe boundary, so under maxRows 1 the
  // projection reads the rows of the range in the first stripe only. The
  // co-load still reads the stripe between the bounds, as the first stripe may
  // hold no row of the range, and the last stripe, right after where the
  // limits stop the projection, for its key stream.
  auto limitedProjector = createProjector(subfields);
  const auto limitedRows =
      projectRows(*limitedProjector, *request, {.maxRows = 1});
  velox::test::assertEqualVectors(
      vectorMaker_->rowVector(
          {"value"},
          {vectorMaker_->flatVector<int32_t>(evenKeyValues(190, 200))}),
      limitedRows.values);
  EXPECT_EQ(limitedProjector->stats().numKeyStreamCoLoads, 1);
  EXPECT_EQ(limitedProjector->stats().numReadStripes, 1);
  EXPECT_EQ(limitedProjector->stats().numLoadedStripes, 3);
}

// Bounds out of order select no rows, and a co-load reads neither their key
// chunks nor the stripes between them.
TEST_P(NimbleIndexProjectorCoLoadTest, coLoadSkipsReversedRanges) {
  const auto rowType = ROW({{"key", BIGINT()}, {"value", INTEGER()}});
  writeStripeKeyStreamData(
      makeEvenKeyBatches(*vectorMaker_, /*numBatches=*/3),
      /*enableStreamChecksums=*/false);
  std::vector<Subfield> subfields;
  subfields.emplace_back("value");
  auto projector = createProjector(subfields);

  // The reversed range has its bounds in the third and the first stripe, and
  // key 300 is in the second.
  auto request = index::IndexLookup::LookupRequest::rangeScan({
      makeRangeLookup(rowType, {"key"}, 410, 190),
      makePointLookup(rowType, {"key"}, 300),
  });
  const auto rows = projectRows(*projector, *request, {});
  velox::test::assertEqualVectors(
      vectorMaker_->rowVector(
          {"value"}, {vectorMaker_->flatVector<int32_t>({3'000})}),
      rows.values);
  std::vector<vector_size_t> responseSizes;
  responseSizes.reserve(rows.responses.size());
  for (const auto& response : rows.responses) {
    responseSizes.push_back(response.size);
  }
  EXPECT_THAT(responseSizes, ::testing::ElementsAre(0, 1));
  EXPECT_EQ(dataIoStats_->read().count(), 1);
  EXPECT_EQ(projector->stats().numKeyStreamCoLoads, 1);
  EXPECT_EQ(projector->stats().numReadStripes, 1);
  EXPECT_EQ(projector->stats().numLoadedStripes, 1);
}

// Under maxRows, maxBytes and maxRowsPerRequest, a co-load picks the stripes
// to read from stripe metadata, cuts the rows after the lookup, and returns the
// rows and resume keys of a projection that reads the key chunks first, in one
// data read. It reads no index bytes either, as it takes the resume keys from
// the key streams that it read.
TEST_P(NimbleIndexProjectorCoLoadTest, coLoadAppliesLimits) {
  const auto rowType = ROW({{"key", BIGINT()}, {"value", INTEGER()}});
  writeStripeKeyStreamData(
      makeEvenKeyBatches(*vectorMaker_, /*numBatches=*/3),
      /*enableStreamChecksums=*/false);
  std::vector<Subfield> subfields;
  subfields.emplace_back("value");

  // Stripe s holds keys 200 * s to 200 * s + 198. Keys from 250 reach the end
  // of the file, and keys before 1'000 cover it.
  auto keysFrom250 = makePointLookup(rowType, {"key"}, 250);
  keysFrom250.upperKey.reset();
  auto keysBefore1000 = makeRangeLookup(rowType, {"key"}, 0, 1'000);
  keysBefore1000.lowerKey.reset();
  struct TestRequest {
    std::string name;
    std::vector<velox::serializer::EncodedKeyBounds> keyBounds;
  };
  const std::vector<TestRequest> testRequests{
      {"a range across the stripes",
       {makeRangeLookup(rowType, {"key"}, 190, 410)}},
      {"ranges, a key and a missing key",
       {makeRangeLookup(rowType, {"key"}, 100, 250),
        makePointLookup(rowType, {"key"}, 301),
        makeRangeLookup(rowType, {"key"}, 150, 450),
        makePointLookup(rowType, {"key"}, 300)}},
      {"open ranges", {keysFrom250, keysBefore1000}},
  };
  struct TestSetting {
    NimbleIndexProjector::Options options;
    std::string name;

    std::string debugString() const {
      return name;
    }
  };
  const std::vector<TestSetting> testSettings{
      {{.maxRows = 1}, "maxRows 1"},
      {{.maxRows = 60}, "maxRows 60"},
      {{.maxRows = 150, .needResumeKey = true}, "maxRows 150, resume keys"},
      {{.maxBytes = 1}, "maxBytes 1"},
      {{.maxBytes = 1 << 20}, "maxBytes 1MB"},
      {{.maxRowsPerRequest = 1, .needResumeKey = true},
       "maxRowsPerRequest 1, resume keys"},
      {{.maxRowsPerRequest = 30, .needResumeKey = true},
       "maxRowsPerRequest 30, resume keys"},
      {{.maxRowsPerRequest = 120}, "maxRowsPerRequest 120"},
      {{.maxRows = 100, .maxRowsPerRequest = 40, .needResumeKey = true},
       "maxRows 100, maxRowsPerRequest 40, resume keys"},
      {{.maxBytes = 1, .maxRowsPerRequest = 10},
       "maxBytes 1, maxRowsPerRequest 10"},
  };
  for (const auto& testRequest : testRequests) {
    auto request =
        index::IndexLookup::LookupRequest::rangeScan(testRequest.keyBounds);
    for (const auto& testSetting : testSettings) {
      SCOPED_TRACE(
          fmt::format("{}, {}", testRequest.name, testSetting.debugString()));
      const auto options = testSetting.options;
      auto expectedProjector =
          createProjector(subfields, /*coLoadKeyStreams=*/false);
      const auto expected = projectRows(*expectedProjector, *request, options);
      // Without a co-load, the projection loads only the stripes that it reads
      // rows from.
      const auto expectedStats = expectedProjector->stats();
      EXPECT_EQ(expectedStats.numLoadedStripes, expectedStats.numReadStripes);

      auto projector = createProjector(subfields, /*coLoadKeyStreams=*/true);
      const auto indexBytesBefore = indexBytesRead();
      const auto dataReadsBefore = dataIoStats_->read().count();
      const auto rows = projectRows(*projector, *request, options);
      velox::test::assertEqualVectors(expected.values, rows.values);
      ASSERT_EQ(rows.responses.size(), expected.responses.size());
      for (size_t i = 0; i < rows.responses.size(); ++i) {
        SCOPED_TRACE(fmt::format("request {}", i));
        EXPECT_EQ(rows.responses[i].offset, expected.responses[i].offset);
        EXPECT_EQ(rows.responses[i].size, expected.responses[i].size);
        EXPECT_EQ(rows.responses[i].resumeKey, expected.responses[i].resumeKey);
      }
      EXPECT_EQ(dataIoStats_->read().count() - dataReadsBefore, 1);
      EXPECT_EQ(projector->stats().numKeyStreamCoLoads, 1);
      // A co-load reads rows of the same stripes, and loads at least those.
      const auto stats = projector->stats();
      EXPECT_EQ(stats.numReadStripes, expectedStats.numReadStripes);
      EXPECT_GE(stats.numLoadedStripes, stats.numReadStripes);
      EXPECT_EQ(indexBytesRead(), indexBytesBefore);
    }
  }
}

// Sweeps maxRows and maxRowsPerRequest over every value up to the rows that a
// projection without limits takes, and maxBytes in 32 steps up to the bytes
// that it plans, so that the limits stop planning at and around the edge of
// every stripe. The stripes hold different numbers of rows, down to one and
// two. A co-load picks the same stripes with or without resume keys, so each
// projection asks for them, which checks the rows as well. Checks each co-load
// as expectCoLoadMatchesKeyChunksFirst() describes.
TEST_P(
    NimbleIndexProjectorCoLoadTest,
    coLoadMatchesKeyChunksFirstUnderEveryLimit) {
  const auto rowType = ROW({{"key", BIGINT()}, {"value", INTEGER()}});
  folly::detail::DefaultGenerator random{0};
  const auto file =
      makeEvenKeyFile(*vectorMaker_, {10, 1, 15, 2, 20, 8}, random);
  writeStripeKeyStreamData(file.batches, /*enableStreamChecksums=*/false);
  std::vector<Subfield> subfields;
  subfields.emplace_back("value");

  auto keysFromFourthStripe =
      makePointLookup(rowType, {"key"}, file.firstKey(3));
  keysFromFourthStripe.upperKey.reset();
  auto keysBeforeEndOfThirdStripe =
      makeRangeLookup(rowType, {"key"}, 0, file.lastKey(2));
  keysBeforeEndOfThirdStripe.lowerKey.reset();
  struct TestRequest {
    std::string name;
    std::vector<velox::serializer::EncodedKeyBounds> keyBounds;
  };
  // The second request has a range from the last key of the first stripe up to
  // the first key of the fourth, the key of the one-row stripe, a key missing
  // between the last two stripes, a key missing inside the third stripe, a
  // range from inside the third stripe up to the first key of the last, and
  // ranges open at either end. A range up to the first key of a stripe selects
  // no row of the stripe of its upper bound.
  const std::vector<TestRequest> testRequests{
      {"a range from the middle of the first stripe to the middle of the last",
       {makeRangeLookup(
           rowType, {"key"}, file.firstKey(0) + 10, file.firstKey(5) + 8)}},
      {"ranges, keys, missing keys and open ranges",
       {makeRangeLookup(rowType, {"key"}, file.lastKey(0), file.firstKey(3)),
        makePointLookup(rowType, {"key"}, file.firstKey(1)),
        makePointLookup(rowType, {"key"}, file.lastKey(4) + 1),
        makePointLookup(rowType, {"key"}, file.firstKey(2) + 11),
        makeRangeLookup(
            rowType, {"key"}, file.firstKey(2) + 10, file.firstKey(5)),
        keysFromFourthStripe,
        keysBeforeEndOfThirdStripe}},
  };
  for (const auto& testRequest : testRequests) {
    auto request =
        index::IndexLookup::LookupRequest::rangeScan(testRequest.keyBounds);
    uint64_t numRows{0};
    uint64_t maxRequestRows{0};
    uint64_t plannedBytes{0};
    // The projector must not outlive the reader that
    // expectCoLoadMatchesKeyChunksFirst() resets.
    {
      auto projector = createProjector(subfields, /*coLoadKeyStreams=*/false);
      const auto rows = projectRows(*projector, *request, {});
      numRows = rows.values->size();
      for (const auto& response : rows.responses) {
        maxRequestRows = std::max<uint64_t>(maxRequestRows, response.size);
      }
      plannedBytes = projector->stats().numPlannedBytes;
    }

    std::vector<NimbleIndexProjector::Options> testOptions;
    for (uint64_t maxRows = 1; maxRows <= numRows + 1; ++maxRows) {
      testOptions.push_back({.maxRows = maxRows, .needResumeKey = true});
    }
    for (uint64_t maxRowsPerRequest = 1;
         maxRowsPerRequest <= maxRequestRows + 1;
         ++maxRowsPerRequest) {
      testOptions.push_back(
          {.maxRowsPerRequest = maxRowsPerRequest, .needResumeKey = true});
    }
    for (uint64_t step = 1; step <= 32; ++step) {
      testOptions.push_back(
          {.maxBytes = std::max<uint64_t>(1, plannedBytes * step / 32),
           .needResumeKey = true});
    }
    for (const auto& options : testOptions) {
      SCOPED_TRACE(
          fmt::format("{}, {}", testRequest.name, limitsString(options)));
      expectCoLoadMatchesKeyChunksFirst(subfields, *request, options);
    }
  }
}

// Projects random requests from random files under random limits, and checks
// each co-load as expectCoLoadMatchesKeyChunksFirst() describes. The files have
// 1 to 8 stripes of 1 to 60 rows. A request mixes keys and ranges whose
// bounds are often at the edges of stripes, missing or not, and ranges across
// stripes, open at either end or reversed. The limits reach up to past what a
// projection without limits takes. The seed is random, and a failure traces
// it.
TEST_P(
    NimbleIndexProjectorCoLoadTest,
    coLoadMatchesKeyChunksFirstUnderRandomLimits) {
  constexpr int kNumFiles{20};
  constexpr int kNumProjectionsPerFile{10};
  const auto rowType = ROW({{"key", BIGINT()}, {"value", INTEGER()}});
  std::vector<Subfield> subfields;
  subfields.emplace_back("value");

  const auto seed = folly::Random::rand32();
  LOG(INFO) << "coLoadMatchesKeyChunksFirstUnderRandomLimits seed: " << seed;
  folly::detail::DefaultGenerator random{seed};
  // Returns a random number in [min, max].
  const auto randomIn = [&random](int64_t min, int64_t max) {
    return min +
        static_cast<int64_t>(folly::Random::rand64(
            static_cast<uint64_t>(max - min + 1), random));
  };

  for (int fileIndex = 0; fileIndex < kNumFiles; ++fileIndex) {
    std::vector<vector_size_t> numRowsPerStripe(randomIn(1, 8));
    std::string stripeRowsString;
    for (auto& numRows : numRowsPerStripe) {
      numRows = static_cast<vector_size_t>(randomIn(1, 60));
      stripeRowsString += fmt::format(" {}", numRows);
    }
    const auto file = makeEvenKeyFile(*vectorMaker_, numRowsPerStripe, random);
    writeStripeKeyStreamData(file.batches, /*enableStreamChecksums=*/false);
    // Every test file has the same file id, so drop what the cache holds of
    // the previous file.
    dataCache()->clear();

    // The first and the last key of each stripe, and the missing keys next to
    // them, where a bound decides whether a co-load reads a stripe.
    std::vector<int64_t> edgeKeys;
    for (size_t stripe = 0; stripe < numRowsPerStripe.size(); ++stripe) {
      edgeKeys.insert(
          edgeKeys.end(),
          {file.firstKey(stripe) - 1,
           file.firstKey(stripe),
           file.lastKey(stripe),
           file.lastKey(stripe) + 1});
    }
    const auto maxKey = file.lastKey(numRowsPerStripe.size() - 1);
    const auto randomKey = [&]() {
      if (folly::Random::oneIn(2, random)) {
        return edgeKeys[randomIn(0, static_cast<int64_t>(edgeKeys.size()) - 1)];
      }
      return randomIn(-2, maxKey + 2);
    };

    for (int projection = 0; projection < kNumProjectionsPerFile;
         ++projection) {
      std::vector<velox::serializer::EncodedKeyBounds> bounds;
      std::string keyBoundsString;
      const auto numKeyBounds = randomIn(1, 6);
      for (int64_t i = 0; i < numKeyBounds; ++i) {
        if (folly::Random::oneIn(3, random)) {
          const auto key = randomKey();
          bounds.push_back(makePointLookup(rowType, {"key"}, key));
          keyBoundsString += fmt::format(" {}", key);
          continue;
        }
        auto lowerKey = randomKey();
        auto upperKey = folly::Random::oneIn(2, random)
            ? lowerKey + randomIn(0, 10)
            : randomKey();
        if (lowerKey > upperKey) {
          std::swap(lowerKey, upperKey);
        }
        // Reverses one range in ten.
        if (folly::Random::oneIn(10, random)) {
          std::swap(lowerKey, upperKey);
        }
        // A lookup needs at least one bound of a range.
        auto keyBounds = makeRangeLookup(rowType, {"key"}, lowerKey, upperKey);
        if (folly::Random::oneIn(8, random)) {
          keyBounds.lowerKey.reset();
        } else if (folly::Random::oneIn(8, random)) {
          keyBounds.upperKey.reset();
        }
        keyBoundsString += fmt::format(
            " [{}, {})",
            keyBounds.lowerKey.has_value() ? std::to_string(lowerKey) : "-inf",
            keyBounds.upperKey.has_value() ? std::to_string(upperKey) : "inf");
        bounds.push_back(std::move(keyBounds));
      }

      auto request =
          index::IndexLookup::LookupRequest::rangeScan(std::move(bounds));
      int64_t numRows{0};
      int64_t maxRequestRows{0};
      int64_t plannedBytes{0};
      // The projector must not outlive the reader that
      // expectCoLoadMatchesKeyChunksFirst() resets.
      {
        auto projector = createProjector(subfields, /*coLoadKeyStreams=*/false);
        const auto rows = projectRows(*projector, *request, {});
        numRows = rows.values->size();
        for (const auto& response : rows.responses) {
          maxRequestRows = std::max<int64_t>(maxRequestRows, response.size);
        }
        plannedBytes = static_cast<int64_t>(projector->stats().numPlannedBytes);
      }
      NimbleIndexProjector::Options options;
      if (folly::Random::oneIn(2, random)) {
        options.maxRows = static_cast<uint64_t>(randomIn(1, numRows + 1));
      }
      if (folly::Random::oneIn(3, random)) {
        options.maxBytes = static_cast<uint64_t>(randomIn(1, plannedBytes + 1));
      }
      if (folly::Random::oneIn(2, random)) {
        options.maxRowsPerRequest =
            static_cast<uint64_t>(randomIn(1, maxRequestRows + 1));
      }
      options.needResumeKey = folly::Random::oneIn(2, random);
      SCOPED_TRACE(
          fmt::format(
              "seed {}, file {}, stripe rows{}, projection {}, key bounds{}, {}",
              seed,
              fileIndex,
              stripeRowsString,
              projection,
              keyBoundsString,
              limitsString(options)));
      expectCoLoadMatchesKeyChunksFirst(subfields, *request, options);
    }
  }
}

// Under limits, a co-load counts the rows of a request only over the stripes
// the request covers. A key counted again past its stripe would make the
// co-load stop picking stripes before the projection does.
TEST_P(NimbleIndexProjectorCoLoadTest, coLoadCountsRequestsOverTheirStripes) {
  const auto rowType = ROW({{"key", BIGINT()}, {"value", INTEGER()}});
  writeStripeKeyStreamData(
      makeEvenKeyBatches(*vectorMaker_, /*numBatches=*/4),
      /*enableStreamChecksums=*/false);
  std::vector<Subfield> subfields;
  subfields.emplace_back("value");

  // Key 10 is in the first stripe. Keys 190 to 698 run from the last five rows
  // of the first stripe through the fourth stripe, which holds the upper bound.
  // The projection reaches 150 rows in the third stripe. Counting key 10 over
  // the second stripe as well would stop the co-load there.
  auto request = index::IndexLookup::LookupRequest::rangeScan({
      makePointLookup(rowType, {"key"}, 10),
      makeRangeLookup(rowType, {"key"}, 190, 700),
  });
  NimbleIndexProjector::Options options{.maxRows = 150};
  auto expectedProjector =
      createProjector(subfields, /*coLoadKeyStreams=*/false);
  const auto expected = projectRows(*expectedProjector, *request, options);
  EXPECT_EQ(expectedProjector->stats().numReadStripes, 3);

  auto projector = createProjector(subfields, /*coLoadKeyStreams=*/true);
  const auto rows = projectRows(*projector, *request, options);
  velox::test::assertEqualVectors(expected.values, rows.values);
  EXPECT_EQ(projector->stats().numKeyStreamCoLoads, 1);
  EXPECT_EQ(projector->stats().numReadStripes, 3);
  // Also the fourth stripe, right after where the limits stop the projection,
  // for its key stream. It holds the upper bound.
  EXPECT_EQ(projector->stats().numLoadedStripes, 4);
}

// Under maxRowsPerRequest, a co-load counts the rows of a request only up to
// the cap. Counting past it would make the co-load stop picking stripes before
// the projection does.
TEST_P(NimbleIndexProjectorCoLoadTest, coLoadCountsRowsUpToRequestCap) {
  const auto rowType = ROW({{"key", BIGINT()}, {"value", INTEGER()}});
  writeStripeKeyStreamData(
      makeEvenKeyBatches(*vectorMaker_, /*numBatches=*/5),
      /*enableStreamChecksums=*/false);
  std::vector<Subfield> subfields;
  subfields.emplace_back("value");

  // Keys 190 to 898 run from the last five rows of the first stripe through
  // the fifth stripe, which holds the upper bounds, and keys 390 to 898 from
  // the last five rows of the second stripe. Under a cap of 60 rows per
  // request, the projection takes 5 and 55 rows of the first range from the
  // first two stripes, and 5 and 55 rows of the second from the second and the
  // third stripe, where it reaches 100 rows.
  auto request = index::IndexLookup::LookupRequest::rangeScan({
      makeRangeLookup(rowType, {"key"}, 190, 900),
      makeRangeLookup(rowType, {"key"}, 390, 900),
  });
  NimbleIndexProjector::Options options{
      .maxRows = 100,
      .maxRowsPerRequest = 60,
  };
  auto expectedProjector =
      createProjector(subfields, /*coLoadKeyStreams=*/false);
  const auto expected = projectRows(*expectedProjector, *request, options);
  EXPECT_EQ(expectedProjector->stats().numReadStripes, 3);

  auto projector = createProjector(subfields, /*coLoadKeyStreams=*/true);
  const auto rows = projectRows(*projector, *request, options);
  velox::test::assertEqualVectors(expected.values, rows.values);
  EXPECT_EQ(projector->stats().numKeyStreamCoLoads, 1);
  EXPECT_EQ(projector->stats().numReadStripes, 3);
  // Also the fourth stripe, right after where the limits stop the projection,
  // for its key stream. The co-load reads nothing of the fifth, which holds
  // the upper bounds.
  EXPECT_EQ(projector->stats().numLoadedStripes, 4);
}

// Under maxRowsPerRequest, a co-load counts no bytes of a stripe that a request
// asks for in full once the request may have reached the cap. The request may
// take all its rows in its first stripe, so the projection may skip the
// stripes after it, and counting their bytes would make the co-load stop
// picking stripes before the projection does.
TEST_P(
    NimbleIndexProjectorCoLoadTest,
    coLoadCountsNoBytesOfStripesPastRequestCap) {
  const auto rowType = ROW({{"key", BIGINT()}, {"value", INTEGER()}});

  // Five stripes of even keys from 0 up: 0 to 198, 200 to 2198, 2200 to 2398,
  // 2400 to 2598 and 2600 to 2798. The second stripe holds ten times the rows
  // of each other one, and the values are random, so that it holds more
  // projected bytes than three other stripes.
  std::mt19937 random{0};
  std::vector<RowVectorPtr> batches;
  int64_t firstKey{0};
  for (const vector_size_t numRows : {100, 1'000, 100, 100, 100}) {
    batches.push_back(vectorMaker_->rowVector(
        {"key", "value"},
        {vectorMaker_->flatVector<int64_t>(
             numRows, [firstKey](auto row) { return firstKey + 2 * row; }),
         vectorMaker_->flatVector<int32_t>(numRows, [&random](auto /*row*/) {
           return static_cast<int32_t>(random());
         })}));
    firstKey += 2 * numRows;
  }
  writeStripeKeyStreamData(batches, /*enableStreamChecksums=*/false);
  std::vector<Subfield> subfields;
  subfields.emplace_back("value");

  // Keys 190 to 2298 run from the last five rows of the first stripe through
  // half of the third stripe, and keys 2398 to 2698 from the last row of the
  // third stripe through half of the fifth. Under a cap of 5 rows per request,
  // the projection takes the 5 rows of the first range from the first stripe,
  // skips the second stripe, and takes key 2398 from the third stripe and 4
  // rows from the fourth.
  auto request = index::IndexLookup::LookupRequest::rangeScan({
      makeRangeLookup(rowType, {"key"}, 190, 2300),
      makeRangeLookup(rowType, {"key"}, 2398, 2700),
  });
  NimbleIndexProjector::Options options{.maxRowsPerRequest = 5};
  uint64_t plannedBytes{0};
  {
    auto projector = createProjector(subfields, /*coLoadKeyStreams=*/false);
    projectRows(*projector, *request, options);
    ASSERT_EQ(projector->stats().numReadStripes, 3);
    plannedBytes = projector->stats().numPlannedBytes;
  }

  // The second stripe alone holds at least the projected bytes that the
  // projection plans, so counting them would stop the co-load at the second
  // stripe and leave out the fourth.
  {
    auto secondStripeRequest = index::IndexLookup::LookupRequest::rangeScan(
        {makeRangeLookup(rowType, {"key"}, 200, 2200)});
    auto projector = createProjector(subfields, /*coLoadKeyStreams=*/false);
    projectRows(*projector, *secondStripeRequest, {});
    ASSERT_EQ(projector->stats().numReadStripes, 1);
    ASSERT_GE(projector->stats().numPlannedBytes, plannedBytes);
  }

  options.maxBytes = plannedBytes;
  auto expectedProjector =
      createProjector(subfields, /*coLoadKeyStreams=*/false);
  const auto expected = projectRows(*expectedProjector, *request, options);
  EXPECT_EQ(expectedProjector->stats().numReadStripes, 3);

  auto projector = createProjector(subfields, /*coLoadKeyStreams=*/true);
  const auto rows = projectRows(*projector, *request, options);
  velox::test::assertEqualVectors(expected.values, rows.values);
  EXPECT_EQ(projector->stats().numKeyStreamCoLoads, 1);
  EXPECT_EQ(projector->stats().numReadStripes, 3);
  // All five: the projection may plan the second and the fourth stripe, and
  // the second range may resume at the first key of the fifth.
  EXPECT_EQ(projector->stats().numLoadedStripes, 5);
}

// Under maxRowsPerRequest, a co-load skips the stripes after the one where
// every request that covers them has surely reached the cap, and reads that
// next stripe, where a request may resume, for its key stream. The projection
// takes no more rows from such a request, so it plans none of those stripes.
TEST_P(NimbleIndexProjectorCoLoadTest, coLoadSkipsStripesPastRequestCap) {
  const auto rowType = ROW({{"key", BIGINT()}, {"value", INTEGER()}});
  writeStripeKeyStreamData(
      makeEvenKeyBatches(*vectorMaker_, /*numBatches=*/5),
      /*enableStreamChecksums=*/false);
  std::vector<Subfield> subfields;
  subfields.emplace_back("value");

  // Keys 190 to 898 run from the last five rows of the first stripe through
  // the fifth stripe, which holds the upper bound. Under a cap of 1 row per
  // request, the projection takes key 190 from the first stripe. The co-load
  // counts no row of the first stripe, which holds the lower bound, and 1 row
  // of the second, so it reads the third stripe for its key stream and skips
  // the fourth and the fifth.
  auto request = index::IndexLookup::LookupRequest::rangeScan(
      {makeRangeLookup(rowType, {"key"}, 190, 900)});
  NimbleIndexProjector::Options options{.maxRowsPerRequest = 1};
  auto expectedProjector =
      createProjector(subfields, /*coLoadKeyStreams=*/false);
  const auto expected = projectRows(*expectedProjector, *request, options);
  EXPECT_EQ(expectedProjector->stats().numReadStripes, 1);

  auto projector = createProjector(subfields, /*coLoadKeyStreams=*/true);
  const auto rows = projectRows(*projector, *request, options);
  velox::test::assertEqualVectors(expected.values, rows.values);
  EXPECT_EQ(projector->stats().numKeyStreamCoLoads, 1);
  EXPECT_EQ(projector->stats().numReadStripes, 1);
  // The first two stripes, and the third for its key stream.
  EXPECT_EQ(projector->stats().numLoadedStripes, 3);
}

// A co-load skips a stripe that only requests at their caps cover, also right
// after where the limits stop the projection. No request resumes in that
// stripe, so the projection decodes no key of it.
TEST_P(
    NimbleIndexProjectorCoLoadTest,
    coLoadDecodesNoKeyOfSkippedStripeAfterLimits) {
  const auto rowType = ROW({{"key", BIGINT()}, {"value", INTEGER()}});
  writeStripeKeyStreamData(
      makeEvenKeyBatches(*vectorMaker_, /*numBatches=*/4),
      /*enableStreamChecksums=*/false);
  std::vector<Subfield> subfields;
  subfields.emplace_back("value");

  // Keys from 0 cover the four stripes, and key 450 is in the third. The range
  // has no upper key, so its rows run through the fourth stripe, which the
  // co-load skips: with an upper key in that stripe, they would end at its
  // first row. Under a cap of 10 rows per request, the projection takes keys 0
  // to 18 of the range from the first stripe, and key 450 from the third,
  // where maxRows 11 stops it. The range resumes at key 20, in the first
  // stripe. The co-load counts the range at its cap in the second stripe,
  // reads the third, and skips the fourth, which only the range covers.
  auto keysFrom0 = makeRangeLookup(rowType, {"key"}, 0, 800);
  keysFrom0.upperKey.reset();
  auto request = index::IndexLookup::LookupRequest::rangeScan({
      keysFrom0,
      makePointLookup(rowType, {"key"}, 450),
  });
  NimbleIndexProjector::Options options{
      .maxRows = 11,
      .maxRowsPerRequest = 10,
      .needResumeKey = true,
  };
  auto projector = createProjector(subfields);
  const auto rows = projectRows(*projector, *request, options);
  EXPECT_EQ(projector->stats().numReadStripes, 2);
  EXPECT_EQ(projector->stats().numLoadedStripes, 3);
  ASSERT_EQ(rows.responses.size(), 2);
  EXPECT_EQ(rows.responses[0].size, 10);
  EXPECT_EQ(
      rows.responses[0].resumeKey,
      makePointLookup(rowType, {"key"}, 20).lowerKey);
  EXPECT_EQ(rows.responses[1].size, 1);
  EXPECT_FALSE(rows.responses[1].resumeKey.has_value());

  // A projection that reads the key chunks first returns the same rows.
  auto expectedProjector =
      createProjector(subfields, /*coLoadKeyStreams=*/false);
  const auto expected = projectRows(*expectedProjector, *request, options);
  velox::test::assertEqualVectors(expected.values, rows.values);
}

// Under maxRows, a co-load reads the stripe right after where the limits stop
// the projection, for its key stream, which holds the first key that a
// request continuing past there resumes at, and nothing after it. A request
// that the projection does not reach resumes at its lower key, so the co-load
// reads none of its stripes either. It reads no index bytes, as it takes the
// resume keys from the key streams that it read.
TEST_P(
    NimbleIndexProjectorCoLoadTest,
    coLoadReadsKeyStreamOfStripeAfterLimits) {
  const auto rowType = ROW({{"key", BIGINT()}, {"value", INTEGER()}});
  writeStripeKeyStreamData(
      makeEvenKeyBatches(*vectorMaker_, /*numBatches=*/5),
      /*enableStreamChecksums=*/false);
  std::vector<Subfield> subfields;
  subfields.emplace_back("value");

  // Keys 198 to 988 run from the last row of the first stripe through the
  // fifth stripe, which holds the upper bounds, and keys 810 to 988 are in the
  // fifth stripe. Under maxRows 102, the projection takes key 198 from the
  // first stripe and the rows of the second and the third stripe, where it
  // reaches the limit. The first range resumes at key 600, the first key of
  // the fourth stripe, and the second, which the projection does not reach, at
  // its lower key.
  auto request = index::IndexLookup::LookupRequest::rangeScan({
      makeRangeLookup(rowType, {"key"}, 198, 990),
      makeRangeLookup(rowType, {"key"}, 810, 990),
  });

  // Loads the index partition with a co-load, which decodes the key chunks
  // that it reads in place and keeps none, so that the co-load below reads no
  // index metadata and finds no key chunk decoded.
  projectRows(*createProjector(subfields), *request, {});

  NimbleIndexProjector::Options options{
      .maxRows = 102,
      .needResumeKey = true,
  };
  auto projector = createProjector(subfields);
  const auto indexBytesBefore = indexBytesRead();
  const auto dataReadsBefore = dataIoStats_->read().count();
  const auto rows = projectRows(*projector, *request, options);
  EXPECT_EQ(dataIoStats_->read().count() - dataReadsBefore, 1);
  EXPECT_EQ(indexBytesRead(), indexBytesBefore);
  EXPECT_EQ(projector->stats().numKeyStreamCoLoads, 1);
  EXPECT_EQ(projector->stats().numReadStripes, 3);
  // Also the fourth stripe, for its key stream, and nothing of the fifth.
  EXPECT_EQ(projector->stats().numLoadedStripes, 4);
  ASSERT_EQ(rows.responses.size(), 2);
  EXPECT_EQ(
      rows.responses[0].resumeKey,
      makePointLookup(rowType, {"key"}, 600).lowerKey);
  EXPECT_EQ(rows.responses[1].resumeKey, request->rangeBound(1).lowerKey);

  // A projection that reads the key chunks first returns the same rows and
  // resume keys.
  auto expectedProjector =
      createProjector(subfields, /*coLoadKeyStreams=*/false);
  const auto expected = projectRows(*expectedProjector, *request, options);
  EXPECT_EQ(expectedProjector->stats().numReadStripes, 3);
  velox::test::assertEqualVectors(expected.values, rows.values);
  ASSERT_EQ(expected.responses.size(), 2);
  for (size_t i = 0; i < rows.responses.size(); ++i) {
    SCOPED_TRACE(fmt::format("request {}", i));
    EXPECT_EQ(rows.responses[i].size, expected.responses[i].size);
    EXPECT_EQ(rows.responses[i].resumeKey, expected.responses[i].resumeKey);
  }
}

// A co-load does not look up a request that the projection does not reach, so
// it hands the request back its lower key to resume at, even when that key is
// missing from the file. A projection that reads the key chunks first finds the
// key missing and hands back no resume key. Resumed, the request is reached,
// and the co-load finds the key missing too.
TEST_P(
    NimbleIndexProjectorCoLoadTest,
    coLoadResumesUnloadedRequestFromLowerKey) {
  const auto rowType = ROW({{"key", BIGINT()}, {"value", INTEGER()}});
  writeStripeKeyStreamData(
      makeEvenKeyBatches(*vectorMaker_, /*numBatches=*/5),
      /*enableStreamChecksums=*/false);
  std::vector<Subfield> subfields;
  subfields.emplace_back("value");

  // Keys 198 to 988 run from the last row of the first stripe through the
  // fifth stripe, and key 811 falls in the fifth stripe without being in the
  // file. Under maxRows 102, the projection stops at the third stripe, and the
  // range resumes at key 600, the first key of the fourth stripe.
  auto request = index::IndexLookup::LookupRequest::rangeScan({
      makeRangeLookup(rowType, {"key"}, 198, 990),
      makePointLookup(rowType, {"key"}, 811),
  });
  for (const bool coLoadKeyStreams : {false, true}) {
    SCOPED_TRACE(fmt::format("coLoadKeyStreams={}", coLoadKeyStreams));
    auto projector = createProjector(subfields, coLoadKeyStreams);
    const auto rows = projectRows(
        *projector, *request, {.maxRows = 102, .needResumeKey = true});
    ASSERT_EQ(rows.responses.size(), 2);
    EXPECT_EQ(
        rows.responses[0].resumeKey,
        makePointLookup(rowType, {"key"}, 600).lowerKey);
    EXPECT_EQ(rows.responses[1].size, 0);
    if (coLoadKeyStreams) {
      EXPECT_EQ(rows.responses[1].resumeKey, request->rangeBound(1).lowerKey);
    } else {
      EXPECT_FALSE(rows.responses[1].resumeKey.has_value());
    }
  }

  auto resumedRequest = index::IndexLookup::LookupRequest::rangeScan(
      {makePointLookup(rowType, {"key"}, 811)});
  auto projector = createProjector(subfields);
  const auto rows =
      projectRows(*projector, *resumedRequest, {.needResumeKey = true});
  ASSERT_EQ(rows.responses.size(), 1);
  EXPECT_EQ(rows.responses[0].size, 0);
  EXPECT_FALSE(rows.responses[0].resumeKey.has_value());
  EXPECT_EQ(projector->stats().numKeyStreamCoLoads, 1);
}

// A request without a lower key starts at the first row. A co-load that leaves
// out the stripe of its upper key seeks no key in that stripe, so the rows end
// at the first row of that stripe, as every row before it is below the upper
// key. Planning stops before that stripe.
TEST_P(NimbleIndexProjectorCoLoadTest, coLoadLooksUpRangeWithoutLowerKey) {
  const auto rowType = ROW({{"key", BIGINT()}, {"value", INTEGER()}});
  writeStripeKeyStreamData(
      makeEvenKeyBatches(*vectorMaker_, /*numBatches=*/5),
      /*enableStreamChecksums=*/false);
  std::vector<Subfield> subfields;
  subfields.emplace_back("value");

  // Keys before 990 run from the first row through the fifth stripe, which
  // holds the upper bound. Under maxRows 102, the co-load stops picking at the
  // third stripe and reads the fourth for its key stream. The projection
  // takes the rows of the first two stripes and resumes at key 400, the first
  // key of the third stripe.
  auto keysBefore990 = makeRangeLookup(rowType, {"key"}, 0, 990);
  keysBefore990.lowerKey.reset();
  auto request = index::IndexLookup::LookupRequest::rangeScan({keysBefore990});

  // Loads the index partition with a co-load, which decodes the key chunks
  // that it reads in place and keeps none, so that the co-load below reads no
  // index metadata and finds no key chunk decoded.
  projectRows(*createProjector(subfields), *request, {});

  NimbleIndexProjector::Options options{
      .maxRows = 102,
      .needResumeKey = true,
  };
  auto projector = createProjector(subfields);
  const auto indexBytesBefore = indexBytesRead();
  const auto rows = projectRows(*projector, *request, options);
  EXPECT_EQ(indexBytesRead(), indexBytesBefore);
  EXPECT_EQ(projector->stats().numReadStripes, 2);
  EXPECT_EQ(projector->stats().numLoadedStripes, 4);
  velox::test::assertEqualVectors(
      vectorMaker_->rowVector(
          {"value"},
          {vectorMaker_->flatVector<int32_t>(evenKeyValues(0, 400))}),
      rows.values);
  ASSERT_EQ(rows.responses.size(), 1);
  EXPECT_EQ(
      rows.responses[0].resumeKey,
      makePointLookup(rowType, {"key"}, 400).lowerKey);

  // A projection that reads the key chunks first returns the same rows and
  // resume key.
  auto expectedProjector =
      createProjector(subfields, /*coLoadKeyStreams=*/false);
  const auto expected = projectRows(*expectedProjector, *request, options);
  velox::test::assertEqualVectors(expected.values, rows.values);
  ASSERT_EQ(expected.responses.size(), 1);
  EXPECT_EQ(expected.responses[0].resumeKey, rows.responses[0].resumeKey);
}

// Under maxRowsPerRequest, a co-load reads the stripe right after the one where
// a request may reach the cap, for its key stream, as the request may reach it
// exactly at the end of that stripe and resume at the first key of the next.
// The first stripe of the request below projects nothing, so the request
// takes no rows from it, and reaches the cap at the end of the second stripe.
TEST_P(
    NimbleIndexProjectorCoLoadTest,
    coLoadReadsKeyStreamOfStripeAfterRequestCap) {
  writeData(
      {singleFeatureBatch(0, StringView("b")),
       singleFeatureBatch(kFeatureRowsPerBatch, StringView("a")),
       singleFeatureBatch(2 * kFeatureRowsPerBatch, StringView("a")),
       singleFeatureBatch(3 * kFeatureRowsPerBatch, StringView("a"))},
      {"key"},
      {{"features", {}}},
      /*stripeSize=*/1);
  std::vector<Subfield> subfields;
  subfields.emplace_back("features[\"a\"]");

  // Stripe s holds keys 4 * s to 4 * s + 3, and only the first stripe lacks
  // "a". Keys 0 to 13 run from the first stripe to the fourth, which holds the
  // upper bound. Under a cap of 4 rows per request, the projection takes the 4
  // rows of the second stripe and resumes at key 8, the first key of the third
  // stripe. The co-load counts no row of the first stripe and 4 of the second,
  // so it reads the third stripe for its key stream and nothing of the fourth.
  const auto rowType = singleFeatureRowType();
  auto request = index::IndexLookup::LookupRequest::rangeScan({makeRangeLookup(
      rowType,
      {"key"},
      /*lowerKey=*/0,
      /*upperKey=*/3 * kFeatureRowsPerBatch + 2)});

  // Loads the index partition with a co-load, which decodes the key chunks
  // that it reads in place and keeps none, so that the co-load below reads no
  // index metadata and finds no key chunk decoded.
  createProjector(subfields)->projectStreams(*request, {});

  NimbleIndexProjector::Options options{
      .maxRowsPerRequest = kFeatureRowsPerBatch,
      .needResumeKey = true,
  };
  auto projector = createProjector(subfields);
  const auto indexBytesBefore = indexBytesRead();
  const auto result = projector->projectStreams(*request, options);
  EXPECT_EQ(indexBytesRead(), indexBytesBefore);
  EXPECT_EQ(projector->stats().numKeyStreamCoLoads, 1);
  EXPECT_EQ(projector->stats().numReadStripes, 1);
  // The first two stripes, and the third for its key stream.
  EXPECT_EQ(projector->stats().numLoadedStripes, 3);
  ASSERT_EQ(result.responses.size(), 1);
  ASSERT_EQ(result.responses[0].slices.size(), 1);
  EXPECT_EQ(
      readEmbeddedRowRange(result.responses[0].slices[0]),
      RowRange(0, kFeatureRowsPerBatch));
  EXPECT_EQ(
      result.responses[0].resumeKey,
      makePointLookup(rowType, {"key"}, 2 * kFeatureRowsPerBatch).lowerKey);

  // A projection that reads the key chunks first returns the same rows and
  // resume key.
  auto expectedProjector =
      createProjector(subfields, /*coLoadKeyStreams=*/false);
  const auto expected = expectedProjector->projectStreams(*request, options);
  ASSERT_EQ(expected.responses.size(), 1);
  ASSERT_EQ(expected.responses[0].slices.size(), 1);
  EXPECT_EQ(
      readEmbeddedRowRange(expected.responses[0].slices[0]),
      RowRange(0, kFeatureRowsPerBatch));
  EXPECT_EQ(expected.responses[0].resumeKey, result.responses[0].resumeKey);
}

// A projection co-loads the key streams only from a file that stores its key
// chunks in stripes. From a file that stores them outside stripes, it reads
// the key chunks first.
TEST_P(NimbleIndexProjectorTest, coLoadNeedsStripeKeyStreams) {
  const auto rowType = ROW({{"key", BIGINT()}, {"value", INTEGER()}});
  writeData(makeEvenKeyBatches(*vectorMaker_, /*numBatches=*/3), {"key"});
  std::vector<Subfield> subfields;
  subfields.emplace_back("value");
  auto request = index::IndexLookup::LookupRequest::rangeScan(
      {makeRangeLookup(rowType, {"key"}, 190, 210)});

  auto projector = createProjector(subfields);
  const auto rows = projectRows(*projector, *request, {});
  velox::test::assertEqualVectors(
      vectorMaker_->rowVector(
          {"value"},
          {vectorMaker_->flatVector<int32_t>(evenKeyValues(190, 210))}),
      rows.values);
  EXPECT_EQ(
      projector->stats().numKeyStreamCoLoads,
      GetParam().keyStreamLayout == index::KeyStreamLayout::kStripe ? 1 : 0);
}

// The stripes that a key can lie in come from index metadata alone. A lookup
// given the key chunk that a stripe load read with the stripe resolves the key
// in it, and so does its key cursor, without reading the index. The index then
// caches the chunk, so a later lookup in that stripe without the key chunk
// reads no index either, and a lookup in another stripe reads its chunk through
// the index.
TEST_P(NimbleIndexProjectorTest, lookupResolvesKeysInGivenKeyChunk) {
  const auto rowType = ROW({{"key", BIGINT()}, {"value", INTEGER()}});
  writeStripeKeyStreamData(
      makeEvenKeyBatches(*vectorMaker_, /*numBatches=*/3),
      /*enableStreamChecksums=*/false);
  std::vector<Subfield> subfields;
  subfields.emplace_back("value");
  auto projector = createProjector(subfields);
  ASSERT_TRUE(projector->coLoadKeyStreams());
  // Loads the index partition, which covers all three stripes.
  projector->clusterIndex().seek(makePointLookup(rowType, {"key"}, 10));
  const auto indexBytesBefore = indexBytesRead();

  // Key 300 is row 50 of the second stripe.
  const auto bounds = makePointLookup(rowType, {"key"}, 300);
  EXPECT_EQ(projector->lookupStripes(bounds), nimble::StripeRange(1, 2));
  EXPECT_EQ(indexBytesRead(), indexBytesBefore);
  const auto stripes =
      projector->loadStripeStreams(/*stripeOffset=*/1, /*numStripes=*/1);
  ASSERT_EQ(stripes.size(), 1);
  ASSERT_TRUE(stripes[0].keyChunk.has_value());
  EXPECT_EQ(dataIoStats_->read().count(), 1);
  EXPECT_EQ(projector->stats().numKeyStreamCoLoads, 1);

  std::unique_ptr<index::KeyCursor> keyCursor;
  const auto selections =
      projector->lookup(bounds, stripes[0].keyChunk, keyCursor);
  ASSERT_EQ(selections.size(), 1);
  EXPECT_EQ(selections[0].stripeIndex, 1);
  EXPECT_EQ(selections[0].rowRange, RowRange(50, 51));
  ASSERT_NE(keyCursor, nullptr);
  ASSERT_TRUE(keyCursor->hasNext());
  EXPECT_EQ(keyCursor->next(), bounds.lowerKey.value());
  EXPECT_FALSE(keyCursor->hasNext());
  EXPECT_EQ(indexBytesRead(), indexBytesBefore);
  EXPECT_EQ(dataIoStats_->read().count(), 1);

  EXPECT_EQ(
      projector->lookup(bounds, /*keyChunk=*/std::nullopt, keyCursor),
      selections);
  EXPECT_EQ(indexBytesRead(), indexBytesBefore);

  // Key 500 is row 50 of the third stripe.
  const auto thirdStripeSelections = projector->lookup(
      makePointLookup(rowType, {"key"}, 500),
      /*keyChunk=*/std::nullopt,
      keyCursor);
  ASSERT_EQ(thirdStripeSelections.size(), 1);
  EXPECT_EQ(thirdStripeSelections[0].stripeIndex, 2);
  EXPECT_GT(indexBytesRead(), indexBytesBefore);
}

// A stripe load can read the key stream of each stripe with its streams, so
// that the keys of its rows decode without reading the index. A file that
// stores its key chunks outside stripes has no key streams to read.
TEST_P(NimbleIndexProjectorTest, loadStripeStreamsReadsKeyStreams) {
  const auto rowType = ROW({{"key", BIGINT()}, {"value", INTEGER()}});
  const auto batches = makeEvenKeyBatches(*vectorMaker_, /*numBatches=*/3);
  std::vector<Subfield> subfields;
  subfields.emplace_back("value");

  {
    writeStripeKeyStreamData(batches, /*enableStreamChecksums=*/false);
    auto projector = createProjector(subfields);
    const auto stripes =
        projector->loadStripeStreams(/*stripeOffset=*/0, /*numStripes=*/3);
    ASSERT_EQ(stripes.size(), 3);
    EXPECT_EQ(dataIoStats_->read().count(), 1);
    EXPECT_EQ(projector->stats().numKeyStreamCoLoads, 1);

    const auto& clusterIndex = projector->clusterIndex();
    // Loads the index metadata of the stripe group, which covers all three
    // stripes, without reading a key chunk.
    clusterIndex.lookupStripes(*index::IndexLookup::LookupRequest::pointLookup(
        {makePointLookup(rowType, {"key"}, 10).lowerKey.value()}));
    for (const auto& stripe : stripes) {
      SCOPED_TRACE(stripe.selection.stripeIndex);
      ASSERT_TRUE(stripe.keyChunk.has_value());
      EXPECT_EQ(stripe.keyChunk->stripe, stripe.selection.stripeIndex);
      EXPECT_EQ(
          stripe.keyChunk->data,
          stripeKeyStream(
              clusterIndex.keyStreamId(), stripe.selection.stripeIndex));
      ASSERT_NE(stripe.dataHandle, nullptr);
      EXPECT_EQ(stripe.keyChunk->dataHandle, stripe.dataHandle);

      const auto indexBytesBefore = indexBytesRead();
      const auto keyCursor = clusterIndex.keyCursor(
          RowRange{
              stripe.selection.startRow,
              stripe.selection.startRow + stripe.selection.numRows},
          stripe.keyChunk);
      for (int64_t row{0}; row < stripe.selection.numRows; ++row) {
        const auto key = (stripe.selection.startRow + row) * 2;
        ASSERT_TRUE(keyCursor->hasNext());
        EXPECT_EQ(
            keyCursor->next(),
            makePointLookup(rowType, {"key"}, key).lowerKey.value());
      }
      EXPECT_EQ(indexBytesRead(), indexBytesBefore);
    }
  }

  {
    SCOPED_TRACE("projector without a co-load");
    auto projector = createProjector(subfields, /*coLoadKeyStreams=*/false);
    EXPECT_FALSE(projector->coLoadKeyStreams());
    const auto stripes =
        projector->loadStripeStreams(/*stripeOffset=*/0, /*numStripes=*/3);
    ASSERT_EQ(stripes.size(), 3);
    for (const auto& stripe : stripes) {
      SCOPED_TRACE(stripe.selection.stripeIndex);
      EXPECT_FALSE(stripe.keyChunk.has_value());
    }
    EXPECT_EQ(projector->stats().numKeyStreamCoLoads, 0);
  }

  {
    SCOPED_TRACE("writeData() key stream layout");
    // writeData() stores the key chunks as the test parameter sets.
    writeData(batches, {"key"});
    const bool stripeKeyLayout =
        GetParam().keyStreamLayout == index::KeyStreamLayout::kStripe;
    auto projector = createProjector(subfields);
    EXPECT_EQ(projector->coLoadKeyStreams(), stripeKeyLayout);
    const auto stripes =
        projector->loadStripeStreams(/*stripeOffset=*/0, /*numStripes=*/1);
    ASSERT_EQ(stripes.size(), 1);
    EXPECT_EQ(stripes[0].keyChunk.has_value(), stripeKeyLayout);
    EXPECT_EQ(projector->stats().numKeyStreamCoLoads, stripeKeyLayout ? 1 : 0);
  }
}

TEST_P(NimbleIndexProjectorTest, projectsRowsWithCachedData) {
  auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});
  constexpr vector_size_t kNumRows{100};
  auto batch = vectorMaker_->rowVector(
      {"key", "value"},
      {
          vectorMaker_->flatVector<int64_t>(
              kNumRows, [](auto row) { return row; }),
          vectorMaker_->flatVector<int32_t>(
              kNumRows, [](auto row) { return row * 10; }),
      });
  writeData({batch}, {"key"});

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");
  const auto fileHandle = makeFileHandle();
  auto projector = createProjectorWithFileHandle(
      subfields,
      fileHandle,
      /*setDataIoStats=*/true,
      /*setMetadataIoStats=*/true,
      /*setIndexIoStats=*/true,
      /*cacheData=*/true);
  const auto request = index::IndexLookup::LookupRequest::rangeScan(
      {makeRangeLookup(rowType, {"key"}, 10, 20)});
  const auto expected = vectorMaker_->rowVector(
      {"value"}, {vectorMaker_->flatVector<int32_t>(10, [](auto row) {
        return (row + 10) * 10;
      })});

  const auto first = projectRows(*projector, *request, {});
  velox::test::assertEqualVectors(expected, first.values);
  const auto ramHitsAfterFirstRead = dataIoStats_->ramHit().count();

  const auto second = projectRows(*projector, *request, {});
  velox::test::assertEqualVectors(expected, second.values);
  EXPECT_GT(dataIoStats_->ramHit().count(), ramHitsAfterFirstRead);
}

// Exercises the BlockCache parameter on NimbleIndexProjector::create directly:
// without a BlockCache, every projection reads from storage; with one, the
// second projection hits the cache for the same stripe. This complements
// projectsRowsWithCachedData, which flows through the test base's
// cacheData/BlockCache wiring, by verifying the parameter contract itself.
TEST_P(NimbleIndexProjectorTest, blockCacheParameterControlsCaching) {
  auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});
  constexpr vector_size_t kNumRows{100};
  auto batch = vectorMaker_->rowVector(
      {"key", "value"},
      {
          vectorMaker_->flatVector<int64_t>(
              kNumRows, [](auto row) { return row; }),
          vectorMaker_->flatVector<int32_t>(
              kNumRows, [](auto row) { return row * 10; }),
      });
  writeData({batch}, {"key"});

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");
  const auto expected = vectorMaker_->rowVector(
      {"value"}, {vectorMaker_->flatVector<int32_t>(10, [](auto row) {
        return (row + 10) * 10;
      })});
  const auto request = index::IndexLookup::LookupRequest::rangeScan(
      {makeRangeLookup(rowType, {"key"}, 10, 20)});

  // Shared reader options with IO stats and no cacheData flag; the projector's
  // behavior is driven by the BlockCache argument alone.
  const auto fileHandle = makeFileHandle();
  dataIoStats_ = std::make_shared<io::IoStatistics>();
  metadataIoStats_ = std::make_shared<io::IoStatistics>();
  indexIoStats_ = std::make_shared<io::IoStatistics>();
  dwio::common::ReaderOptions readerOptions(leafPool_.get());
  readerOptions.setFileFormat(dwio::common::FileFormat::NIMBLE);
  readerOptions.setLoadClusterIndex(true);
  readerOptions.setDataIoStats(dataIoStats_);
  readerOptions.setMetadataIoStats(metadataIoStats_);
  readerOptions.setIndexIoStats(indexIoStats_);
  readerOptions.setIOExecutor(ioExecutor_);
  ensureTabletReaderCache();

  // blockCache = nullptr: repeat reads never report ram hits.
  {
    auto projector = NimbleIndexProjector::create(
        *tabletReaderCache_,
        fileHandle,
        subfields,
        /*readFlatMapFieldAsStruct=*/{},
        /*blockCache=*/nullptr,
        readerOptions);
    const auto first = projectRows(*projector, *request, {});
    velox::test::assertEqualVectors(expected, first.values);
    const auto second = projectRows(*projector, *request, {});
    velox::test::assertEqualVectors(expected, second.values);
    EXPECT_EQ(dataIoStats_->ramHit().count(), 0);
  }

  // blockCache != nullptr: the second projection into the same stripe hits.
  {
    auto* blockCache = getBlockCache(velox::checkedNotNull(dataCache()));
    auto projector = NimbleIndexProjector::create(
        *tabletReaderCache_,
        fileHandle,
        subfields,
        /*readFlatMapFieldAsStruct=*/{},
        blockCache,
        readerOptions);
    const auto first = projectRows(*projector, *request, {});
    velox::test::assertEqualVectors(expected, first.values);
    const auto ramHitsAfterFirstRead = dataIoStats_->ramHit().count();
    const auto second = projectRows(*projector, *request, {});
    velox::test::assertEqualVectors(expected, second.values);
    EXPECT_GT(dataIoStats_->ramHit().count(), ramHitsAfterFirstRead);
  }
}

// Through the data cache, a stream's checksum is checked when its stripe is
// read from storage, before the stripe enters the cache, and later reads are
// served from the cache. A stripe that fails the check never enters it, so a
// retry fails too rather than reading the corrupt bytes unchecked.
TEST_P(NimbleIndexProjectorTest, projectsRowsWithCachedDataAndStreamChecksums) {
  auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});
  constexpr vector_size_t kNumRows{100};
  auto batch = vectorMaker_->rowVector(
      {"key", "value"},
      {
          vectorMaker_->flatVector<int64_t>(
              kNumRows, [](auto row) { return row; }),
          vectorMaker_->flatVector<int32_t>(
              kNumRows, [](auto row) { return row * 10; }),
      });
  writeData(
      {batch},
      {"key"},
      /*flatMapColumns=*/{},
      /*stripeSize=*/4 << 10,
      /*enableStreamDeduplication=*/true,
      /*compactRowCountEncoding=*/false,
      /*chunkCompressionType=*/CompressionType::Uncompressed,
      /*skipConstantFlatMapInMapStreams=*/false,
      /*enableChunking=*/true,
      /*enableStreamChecksums=*/true);
  {
    // The cache holds whole stripes, and the trailer of the stripe's last
    // stream ends it, so reading that stream reaches the cached region's end.
    auto tablet = openSinkTablet();
    ASSERT_EQ(tablet->stripeCount(), 1);
    const auto stripe = tablet->stripeIdentifier(0);
    std::vector<TabletReader::StreamMetadata> locations(
        tablet->streamCount(stripe));
    tablet->streamLocations(stripe, locations);
    uint64_t streamsEnd{0};
    for (const auto& location : locations) {
      streamsEnd = std::max<uint64_t>(
          streamsEnd, uint64_t{location.offset} + location.size);
    }
    ASSERT_EQ(
        streamsEnd + StreamTrailerLayout::kChecksum32Size,
        tablet->stripeSize(0));
  }

  std::vector<Subfield> subfields;
  subfields.emplace_back("key");
  subfields.emplace_back("value");

  // The cache keys entries by the handle's file id, so the handle must outlive
  // the projectors.
  const auto fileHandle = makeFileHandle();
  const auto createCachedVerifyingProjector = [&]() {
    return createProjectorWithFileHandle(
        subfields,
        fileHandle,
        /*setDataIoStats=*/true,
        /*setMetadataIoStats=*/true,
        /*setIndexIoStats=*/true,
        /*cacheData=*/true,
        /*verifyStreamChecksums=*/true);
  };
  const auto request = index::IndexLookup::LookupRequest::rangeScan(
      {makeRangeLookup(rowType, {"key"}, 10, 20)});
  const auto expected = vectorMaker_->rowVector(
      {"key", "value"},
      {vectorMaker_->flatVector<int64_t>(10, [](auto row) { return row + 10; }),
       vectorMaker_->flatVector<int32_t>(
           10, [](auto row) { return (row + 10) * 10; })});

  auto projector = createCachedVerifyingProjector();
  const auto first = projectRows(*projector, *request, {});
  velox::test::assertEqualVectors(expected, first.values);
  const auto ramHitsAfterFirstRead = dataIoStats_->ramHit().count();
  const auto second = projectRows(*projector, *request, {});
  velox::test::assertEqualVectors(expected, second.values);
  EXPECT_GT(dataIoStats_->ramHit().count(), ramHitsAfterFirstRead);

  // Every test file has the same file id, so drop the stripe cached above.
  dataCache()->clear();
  ASSERT_NO_FATAL_FAILURE(corruptStreamTrailers());
  auto corruptedProjector = createCachedVerifyingProjector();
  for (int attempt = 0; attempt < 2; ++attempt) {
    SCOPED_TRACE(fmt::format("attempt={}", attempt));
    NIMBLE_ASSERT_THROW(
        projectRows(*corruptedProjector, *request, {}),
        "Stream checksum mismatch");
  }
}

TEST_P(NimbleIndexProjectorTest, projectsNestedRowsWithFieldReader) {
  auto profileType = ROW({"age", "score"}, {INTEGER(), BIGINT()});
  auto rowType = ROW({"key", "profile"}, {BIGINT(), profileType});

  constexpr vector_size_t kNumRows{20};
  auto profiles = vectorMaker_->rowVector(
      {"age", "score"},
      {vectorMaker_->flatVector<int32_t>(
           kNumRows, [](auto row) { return row * 10; }),
       vectorMaker_->flatVector<int64_t>(
           kNumRows, [](auto row) { return row * 1'000; })});
  auto batch = vectorMaker_->rowVector(
      {"key", "profile"},
      {vectorMaker_->flatVector<int64_t>(
           kNumRows, [](auto row) { return row; }),
       profiles});
  writeData({batch}, {"key"});

  std::vector<Subfield> subfields;
  subfields.emplace_back("profile");
  auto projector = createProjector(subfields);
  const auto request = index::IndexLookup::LookupRequest::rangeScan({
      makePointLookup(rowType, {"key"}, 7),
      makePointLookup(rowType, {"key"}, 2),
  });

  auto result = projectRows(*projector, *request, {});

  auto expectedProfiles = vectorMaker_->rowVector(
      {"age", "score"},
      {vectorMaker_->flatVector<int32_t>({70, 20}),
       vectorMaker_->flatVector<int64_t>({7'000, 2'000})});
  auto expected = vectorMaker_->rowVector({"profile"}, {expectedProfiles});
  velox::test::assertEqualVectors(expected, result.values);
}

TEST_P(NimbleIndexProjectorTest, projectsStructSelectedWithItsField) {
  // Listing a struct and one of its fields returns the whole struct.
  auto profileType = ROW({"age", "score"}, {INTEGER(), BIGINT()});
  auto rowType = ROW({"key", "profile"}, {BIGINT(), profileType});

  constexpr vector_size_t kNumRows{20};
  auto profiles = vectorMaker_->rowVector(
      {"age", "score"},
      {vectorMaker_->flatVector<int32_t>(
           kNumRows, [](auto row) { return row * 10; }),
       vectorMaker_->flatVector<int64_t>(
           kNumRows, [](auto row) { return row * 1'000; })});
  auto batch = vectorMaker_->rowVector(
      {"key", "profile"},
      {vectorMaker_->flatVector<int64_t>(
           kNumRows, [](auto row) { return row; }),
       profiles});
  writeData({batch}, {"key"});

  std::vector<Subfield> subfields;
  subfields.emplace_back("profile.score");
  subfields.emplace_back("profile");
  auto projector = createProjector(subfields);
  const auto request = index::IndexLookup::LookupRequest::rangeScan({
      makePointLookup(rowType, {"key"}, 7),
      makePointLookup(rowType, {"key"}, 2),
  });
  auto expected = vectorMaker_->rowVector(
      {"profile"},
      {vectorMaker_->rowVector(
          {"age", "score"},
          {vectorMaker_->flatVector<int32_t>({70, 20}),
           vectorMaker_->flatVector<int64_t>({7'000, 2'000})})});

  velox::test::assertEqualVectors(
      expected, projectRows(*projector, *request, {}).values);

  const auto streams = projector->projectStreams(*request, {});
  ASSERT_EQ(streams.responses.size(), 2);
  for (vector_size_t i = 0; i < 2; ++i) {
    SCOPED_TRACE(fmt::format("request {}", i));
    ASSERT_EQ(streams.responses[i].slices.size(), 1);
    velox::test::assertEqualVectors(
        expected->slice(i, 1),
        deserializeProjectedSlice(*projector, streams.responses[i].slices[0]));
  }
}

// Every IOBuf node in a result slice chain should be managed (own/refcount its
// own buffer) so the chain is self-contained. This currently fails when the
// projected streams are non-contiguous in the read buffer, because packStripe
// wraps the additional run(s) with folly::IOBuf::wrapBuffer (unmanaged). It
// asserts the invariant we are moving toward.
TEST_P(NimbleIndexProjectorTest, resultSlicesAreManaged) {
  // 4 columns; project a NON-adjacent subset (col_a, col_c) so the skipped
  // col_b stream sits between them in the read buffer, forcing a second run.
  auto rowType =
      ROW({"key", "col_a", "col_b", "col_c"},
          {BIGINT(), INTEGER(), INTEGER(), INTEGER()});

  const int numRows = 200;
  std::vector<int64_t> keys(numRows);
  std::vector<int32_t> colA(numRows);
  std::vector<int32_t> colB(numRows);
  std::vector<int32_t> colC(numRows);
  for (int i = 0; i < numRows; ++i) {
    keys[i] = i * 10;
    colA[i] = i * 100;
    colB[i] = i * 1000;
    colC[i] = i * 7;
  }
  auto batch = vectorMaker_->rowVector(
      {"key", "col_a", "col_b", "col_c"},
      {vectorMaker_->flatVector<int64_t>(keys),
       vectorMaker_->flatVector<int32_t>(colA),
       vectorMaker_->flatVector<int32_t>(colB),
       vectorMaker_->flatVector<int32_t>(colC)});

  writeData({batch}, {"key"}, /*flatMapColumns=*/{}, /*stripeSize=*/1 << 10);

  // Skip col_b: its stream lands between col_a's and col_c's in the read
  // buffer, so packStripe cannot extend a single contiguous run.
  std::vector<Subfield> subfields;
  subfields.emplace_back("col_a");
  subfields.emplace_back("col_c");
  auto projector = createProjector(subfields);

  // Range scan over all keys hits every stripe.
  auto rangeBounds = makeRangeLookup(rowType, {"key"}, 0, numRows * 10);
  const auto request =
      index::IndexLookup::LookupRequest::rangeScan({rangeBounds});
  auto result = projector->projectStreams(*request, {});

  ASSERT_EQ(result.responses.size(), 1);
  const auto& response = result.responses[0];
  ASSERT_FALSE(response.slices.empty());

  for (size_t s = 0; s < response.slices.size(); ++s) {
    const auto& slice = response.slices[s];
    EXPECT_TRUE(slice.isManaged())
        << "slice " << s << "/" << response.slices.size()
        << " has an unmanaged (wrapBuffer) IOBuf node";
  }
}

// Counts the stripe-group metadata loads a projection makes while planning.
// These tests call the groups that one load returns a window, as
// StripeGroupLoader does. Files have several stripe groups because a file with
// one group can have that group pinned when the reader opens it.
class NimbleIndexProjectorMetadataLoadTest : public NimbleIndexProjectorTest {
 protected:
  // Rows in each stripe that writeGroupedStripes() writes.
  static constexpr vector_size_t kRowsPerStripe{10};

  // Schema of the files that writeGroupedStripes() writes.
  static RowTypePtr keyValueRowType() {
    return ROW({{"key", BIGINT()}, {"value", INTEGER()}});
  }

  // Writes `numStripes` stripes of kRowsPerStripe rows with keys 0, 1, ... and
  // closes a stripe group after every `stripesPerGroup` stripes. Each row's
  // value equals its key, so decoded values show which stripe they came from.
  void writeGroupedStripes(uint32_t numStripes, uint32_t stripesPerGroup) {
    std::vector<RowVectorPtr> batches;
    for (uint32_t stripe{0}; stripe < numStripes; ++stripe) {
      batches.push_back(vectorMaker_->rowVector(
          {"key", "value"},
          {vectorMaker_->flatVector<int64_t>(
               kRowsPerStripe,
               [stripe](auto row) {
                 return int64_t{stripe} * kRowsPerStripe + row;
               }),
           vectorMaker_->flatVector<int32_t>(
               kRowsPerStripe, [stripe](auto row) {
                 return static_cast<int32_t>(stripe * kRowsPerStripe + row);
               })}));
    }

    // stripeSize=1 cuts a stripe per batch. The writer closes a stripe group
    // once its estimate of the group's metadata, 4 bytes plus 13 per stream
    // per stripe, reaches the flush threshold. A first write finds the stream
    // count, and the layout check below catches a wrong estimate.
    writeData(batches, {"key"}, /*flatMapColumns=*/{}, /*stripeSize=*/1);
    const auto numStreams = [&] {
      const auto tablet = openSinkTablet();
      return tablet->streamCount(tablet->stripeIdentifier(0));
    }();
    writeData(
        batches,
        {"key"},
        /*flatMapColumns=*/{},
        /*stripeSize=*/1,
        /*enableStreamDeduplication=*/true,
        /*compactRowCountEncoding=*/false,
        /*chunkCompressionType=*/CompressionType::Uncompressed,
        /*skipConstantFlatMapInMapStreams=*/false,
        /*enableChunking=*/true,
        /*enableStreamChecksums=*/false,
        StripeGroup::EncodingLayout::kRaw,
        /*metadataFlushThreshold=*/4 + stripesPerGroup * numStreams * 13);

    const auto tablet = openSinkTablet();
    ASSERT_EQ(tablet->stripeCount(), numStripes);
    std::vector<uint32_t> stripes(numStripes);
    std::iota(stripes.begin(), stripes.end(), 0);
    const auto descriptors = tablet->stripeGroupDescriptors(stripes);
    for (uint32_t stripe{0}; stripe < numStripes; ++stripe) {
      ASSERT_EQ(descriptors[stripe].index, stripe / stripesPerGroup);
    }
  }

  // Returns the key bounds of stripes [firstStripe, firstStripe + numStripes)
  // of a file from writeGroupedStripes().
  velox::serializer::EncodedKeyBounds stripeKeys(
      uint32_t firstStripe,
      uint32_t numStripes) {
    return makeRangeLookup(
        keyValueRowType(),
        {"key"},
        int64_t{firstStripe} * kRowsPerStripe,
        int64_t{firstStripe + numStripes} * kRowsPerStripe);
  }

  // Creates a projector that reads only the `value` column.
  std::unique_ptr<NimbleIndexProjector> createValueProjector() {
    std::vector<Subfield> subfields;
    subfields.emplace_back("value");
    return createProjector(subfields);
  }

  // Returns the tablet reader cache entry of the projector's file. Every
  // in-memory file has the same cache key, so the entry found is the one the
  // projector created.
  std::shared_ptr<CachedTabletReader> cachedTablet() {
    auto cachedTablet = tabletReaderCache_->testingGet(
        InMemoryReadFile(std::string_view(sinkData_)).getName());
    NIMBLE_CHECK_NOT_NULL(
        cachedTablet, "Create a projector before looking up its tablet");
    return cachedTablet;
  }

  // Returns how many metadata loads the cached tablet has made and how many
  // bytes they read. The tablet reader cache replaces the IO statistics a
  // projector's reader options carry, so the cache entry is the only place
  // that counts stripe-group loads.
  std::pair<uint64_t, uint64_t> tabletMetadataReads() {
    // The entry exposes its statistics read-only, and reading a counter needs
    // a mutable copy.
    io::IoStatistics stats;
    stats.merge(cachedTablet()->metadataIoStats());
    return {stats.read().count(), stats.rawBytesRead()};
  }

  // Runs `project` and returns how many stripe-group metadata loads it made
  // and how many bytes they read.
  template <typename Project>
  std::pair<uint64_t, uint64_t> countMetadataReads(Project&& project) {
    const auto [loadsBefore, bytesBefore] = tabletMetadataReads();
    project();
    const auto [loadsAfter, bytesAfter] = tabletMetadataReads();
    return {loadsAfter - loadsBefore, bytesAfter - bytesBefore};
  }

  // Returns the stored size of the given stripe groups' metadata sections.
  uint64_t stripeGroupBytes(const std::vector<uint32_t>& stripeGroups) {
    const auto sections = openSinkTablet()->stripeGroupsMetadata();
    uint64_t numBytes{0};
    for (const auto stripeGroup : stripeGroups) {
      numBytes += sections.at(stripeGroup).size();
    }
    return numBytes;
  }

  // Returns the summed decompressed size of the file's `numStripeGroups`
  // largest stripe groups. That budget fits any `numStripeGroups` groups, and
  // for groups of about the same size, no more. These files have no chunk
  // stats, so a group's metadata is just its stripe-group section.
  uint64_t budgetForStripeGroups(uint32_t numStripeGroups) {
    const auto tablet = openSinkTablet();
    NIMBLE_CHECK(
        !tablet->hasChunkStatsSection(), "The budget leaves out chunk stats.");
    std::vector<uint64_t> sizes;
    for (const auto& section : tablet->stripeGroupsMetadata()) {
      sizes.push_back(section.uncompressedSize().value());
    }
    NIMBLE_CHECK_LE(
        numStripeGroups,
        sizes.size(),
        "File has fewer stripe groups than requested.");
    std::sort(sizes.begin(), sizes.end(), std::greater<>());
    return std::accumulate(
        sizes.begin(), sizes.begin() + numStripeGroups, uint64_t{0});
  }
};

TEST_P(NimbleIndexProjectorMetadataLoadTest, stripesOfAGroupShareOneLoad) {
  ASSERT_NO_FATAL_FAILURE(
      writeGroupedStripes(/*numStripes=*/6, /*stripesPerGroup=*/3));
  {
    const auto request = index::IndexLookup::LookupRequest::rangeScan(
        {stripeKeys(/*firstStripe=*/0, /*numStripes=*/3)});
    auto projector = createValueProjector();
    NimbleIndexProjector::SerializedResult result;
    EXPECT_EQ(
        countMetadataReads(
            [&] { result = projector->projectStreams(*request, {}); }),
        std::make_pair(uint64_t{1}, stripeGroupBytes({0})));
    ASSERT_EQ(result.responses.size(), 1);
    ASSERT_EQ(result.responses[0].slices.size(), 3);

    // Stripes 1 and 2 are located through the group held since stripe 0.
    for (uint32_t stripe{0}; stripe < 3; ++stripe) {
      SCOPED_TRACE(fmt::format("stripe={}", stripe));
      expectVectorRows(
          deserializeProjectedSlice(
              *projector, result.responses[0].slices[stripe]),
          vectorMaker_->rowVector(
              {"value"},
              {vectorMaker_->flatVector<int32_t>(
                  kRowsPerStripe, [stripe](auto row) {
                    return static_cast<int32_t>(stripe * kRowsPerStripe + row);
                  })}));
    }

    // A pinned group outlives the projection. An unpinned one goes with it,
    // so the next projection loads it again.
    EXPECT_EQ(
        countMetadataReads([&] {
          projector->projectStreams(*request, {});
        }).first,
        GetParam().pinMetadata ? 0 : 1);
  }
  {
    resetReaders();
    const auto request = index::IndexLookup::LookupRequest::rangeScan(
        {stripeKeys(/*firstStripe=*/0, /*numStripes=*/6)});
    auto projector = createValueProjector();
    EXPECT_EQ(
        countMetadataReads([&] { projector->projectStreams(*request, {}); }),
        std::make_pair(uint64_t{2}, stripeGroupBytes({0, 1})));
  }
}

TEST_P(NimbleIndexProjectorMetadataLoadTest, windowLoadsGroupsWithinBudget) {
  ASSERT_NO_FATAL_FAILURE(
      writeGroupedStripes(/*numStripes=*/5, /*stripesPerGroup=*/1));
  const auto request = index::IndexLookup::LookupRequest::rangeScan(
      {stripeKeys(/*firstStripe=*/0, /*numStripes=*/5)});
  const auto allGroupBytes = stripeGroupBytes({0, 1, 2, 3, 4});

  // The groups are equal in size, so one byte less than the size of two fits
  // only one.
  const auto sections = openSinkTablet()->stripeGroupsMetadata();
  for (const auto& section : sections) {
    ASSERT_EQ(section.uncompressedSize(), sections.front().uncompressedSize());
  }

  // A budget smaller than one group still reads the stripe's own group.
  for (const auto& [budget, expectedLoads] :
       std::vector<std::pair<uint64_t, uint64_t>>{
           {0, 5},
           {1, 5},
           {budgetForStripeGroups(2) - 1, 5},
           {budgetForStripeGroups(2), 3},
           {std::numeric_limits<uint64_t>::max(), 1},
       }) {
    SCOPED_TRACE(fmt::format("maxStripeGroupMetadataBytesPerLoad={}", budget));
    resetReaders();
    auto projector = createValueProjector();
    NimbleIndexProjector::SerializedResult result;
    EXPECT_EQ(
        countMetadataReads([&] {
          result = projector->projectStreams(
              *request, {.maxStripeGroupMetadataBytesPerLoad = budget});
        }),
        std::make_pair(expectedLoads, allGroupBytes));
    ASSERT_EQ(result.responses.size(), 1);
    EXPECT_EQ(result.responses[0].slices.size(), 5);
  }
}

TEST_P(NimbleIndexProjectorMetadataLoadTest, windowEndsAtFirstGroupOverBudget) {
  // Groups 0 and 1 hold two stripes each and group 2 holds one, so group 2 has
  // the least metadata.
  ASSERT_NO_FATAL_FAILURE(
      writeGroupedStripes(/*numStripes=*/5, /*stripesPerGroup=*/2));
  const auto sections = openSinkTablet()->stripeGroupsMetadata();
  const auto groupSize = [&](uint32_t stripeGroup) {
    return uint64_t{sections.at(stripeGroup).uncompressedSize().value()};
  };

  // Group 1 does not fit after group 0, though group 2 would.
  const auto budget = groupSize(1) + groupSize(2);
  ASSERT_GT(groupSize(0) + groupSize(1), budget);
  ASSERT_LE(groupSize(0) + groupSize(2), budget);
  const auto request = index::IndexLookup::LookupRequest::rangeScan(
      {stripeKeys(/*firstStripe=*/0, /*numStripes=*/5)});

  // The loads are {0} and {1, 2}. A first load of {0, 2} would release group 2
  // when planning reaches group 1, so unpinned metadata would read it twice.
  auto projector = createValueProjector();
  NimbleIndexProjector::SerializedResult result;
  EXPECT_EQ(
      countMetadataReads([&] {
        result = projector->projectStreams(
            *request, {.maxStripeGroupMetadataBytesPerLoad = budget});
      }),
      std::make_pair(uint64_t{2}, stripeGroupBytes({0, 1, 2})));
  ASSERT_EQ(result.responses.size(), 1);
  EXPECT_EQ(result.responses[0].slices.size(), 5);
}

TEST_P(NimbleIndexProjectorMetadataLoadTest, cachedGroupsCountTowardBudget) {
  ASSERT_NO_FATAL_FAILURE(
      writeGroupedStripes(/*numStripes=*/5, /*stripesPerGroup=*/1));
  const auto request = index::IndexLookup::LookupRequest::rangeScan(
      {stripeKeys(/*firstStripe=*/0, /*numStripes=*/5)});
  auto projector = createValueProjector();

  // Holding stripe 1 keeps group 1 cached through the projection.
  const auto heldStripe = cachedTablet()->tablet()->stripeIdentifier(1);
  const auto budget = budgetForStripeGroups(2);

  // The loads are still {0, 1}, {2, 3} and {4}, and the first reads only
  // group 0.
  NimbleIndexProjector::SerializedResult result;
  EXPECT_EQ(
      countMetadataReads([&] {
        result = projector->projectStreams(
            *request, {.maxStripeGroupMetadataBytesPerLoad = budget});
      }),
      std::make_pair(uint64_t{3}, stripeGroupBytes({0, 2, 3, 4})));
  ASSERT_EQ(result.responses.size(), 1);
  EXPECT_EQ(result.responses[0].slices.size(), 5);
}

TEST_P(
    NimbleIndexProjectorMetadataLoadTest,
    windowReadsAheadOfRowAndByteLimits) {
  ASSERT_NO_FATAL_FAILURE(
      writeGroupedStripes(/*numStripes=*/6, /*stripesPerGroup=*/1));
  const auto request = index::IndexLookup::LookupRequest::rangeScan(
      {stripeKeys(/*firstStripe=*/0, /*numStripes=*/6)});

  // Each limit leaves stripe 0 the only stripe planning locates, but a window
  // also reads the next groups that hold resolved stripes.
  const auto expectStripe0Only =
      [&](const NimbleIndexProjector::Options& options,
          const std::vector<uint32_t>& expectedGroups) {
        SCOPED_TRACE(
            fmt::format(
                "maxStripeGroupMetadataBytesPerLoad={}",
                options.maxStripeGroupMetadataBytesPerLoad));
        resetReaders();
        auto projector = createValueProjector();
        NimbleIndexProjector::SerializedResult result;
        EXPECT_EQ(
            countMetadataReads(
                [&] { result = projector->projectStreams(*request, options); }),
            std::make_pair(uint64_t{1}, stripeGroupBytes(expectedGroups)));
        ASSERT_EQ(result.responses.size(), 1);
        EXPECT_EQ(result.responses[0].slices.size(), 1);
      };
  {
    SCOPED_TRACE("maxRowsPerRequest");
    expectStripe0Only({.maxRowsPerRequest = kRowsPerStripe / 2}, {0});
    expectStripe0Only(
        {
            .maxRowsPerRequest = kRowsPerStripe / 2,
            .maxStripeGroupMetadataBytesPerLoad = budgetForStripeGroups(4),
        },
        {0, 1, 2, 3});
  }
  {
    SCOPED_TRACE("maxRows");
    expectStripe0Only({.maxRows = 1}, {0});
    expectStripe0Only(
        {
            .maxRows = 1,
            .maxStripeGroupMetadataBytesPerLoad = budgetForStripeGroups(3),
        },
        {0, 1, 2});
  }
  {
    SCOPED_TRACE("maxBytes");
    expectStripe0Only({.maxBytes = 1}, {0});
    expectStripe0Only(
        {
            .maxBytes = 1,
            .maxStripeGroupMetadataBytesPerLoad = budgetForStripeGroups(2),
        },
        {0, 1});
  }
}

TEST_P(
    NimbleIndexProjectorMetadataLoadTest,
    windowSkipsGroupsWithoutResolvedStripes) {
  ASSERT_NO_FATAL_FAILURE(
      writeGroupedStripes(/*numStripes=*/8, /*stripesPerGroup=*/2));
  // The requests come out of key order. Planning still visits stripes 0, 1, 6
  // and 7 in ascending order, which a load of several groups requires. They
  // live in groups 0 and 3, so a budget that fits two groups loads both at
  // once.
  const auto request = index::IndexLookup::LookupRequest::rangeScan({
      stripeKeys(/*firstStripe=*/6, /*numStripes=*/2),
      stripeKeys(/*firstStripe=*/0, /*numStripes=*/2),
  });
  for (const auto& [budget, expectedLoads] :
       std::vector<std::pair<uint64_t, uint64_t>>{
           {0, 2},
           {budgetForStripeGroups(2), 1},
       }) {
    SCOPED_TRACE(fmt::format("maxStripeGroupMetadataBytesPerLoad={}", budget));
    resetReaders();
    auto projector = createValueProjector();
    NimbleIndexProjector::SerializedResult result;
    EXPECT_EQ(
        countMetadataReads([&] {
          result = projector->projectStreams(
              *request, {.maxStripeGroupMetadataBytesPerLoad = budget});
        }),
        std::make_pair(expectedLoads, stripeGroupBytes({0, 3})));
    ASSERT_EQ(result.responses.size(), 2);
    EXPECT_EQ(result.responses[0].slices.size(), 2);
    EXPECT_EQ(result.responses[1].slices.size(), 2);
  }
}

TEST_P(NimbleIndexProjectorMetadataLoadTest, laterRequestStartsNewWindow) {
  ASSERT_NO_FATAL_FAILURE(
      writeGroupedStripes(/*numStripes=*/8, /*stripesPerGroup=*/1));
  // The row cap stops the first request inside stripe 0 although its range
  // covers every stripe. The second request needs stripe 6, which neither
  // window here reaches from stripe 0.
  const auto request = index::IndexLookup::LookupRequest::rangeScan({
      stripeKeys(/*firstStripe=*/0, /*numStripes=*/8),
      stripeKeys(/*firstStripe=*/6, /*numStripes=*/1),
  });
  for (const auto& [budget, expectedGroups] :
       std::vector<std::pair<uint64_t, std::vector<uint32_t>>>{
           {0, {0, 6}},
           {budgetForStripeGroups(2), {0, 1, 6, 7}},
       }) {
    SCOPED_TRACE(fmt::format("maxStripeGroupMetadataBytesPerLoad={}", budget));
    resetReaders();
    auto projector = createValueProjector();
    NimbleIndexProjector::SerializedResult result;
    EXPECT_EQ(
        countMetadataReads([&] {
          result = projector->projectStreams(
              *request,
              {
                  .maxRowsPerRequest = kRowsPerStripe / 2,
                  .maxStripeGroupMetadataBytesPerLoad = budget,
              });
        }),
        std::make_pair(uint64_t{2}, stripeGroupBytes(expectedGroups)));
    ASSERT_EQ(result.responses.size(), 2);
    EXPECT_EQ(result.responses[0].slices.size(), 1);
    EXPECT_EQ(result.responses[1].slices.size(), 1);
  }
}

TEST_P(
    NimbleIndexProjectorMetadataLoadTest,
    windowServesStripePastSkippedGroups) {
  ASSERT_NO_FATAL_FAILURE(
      writeGroupedStripes(/*numStripes=*/8, /*stripesPerGroup=*/1));
  // The row cap stops the first request inside stripe 0, so planning skips
  // stripes 1 and 2. The second request's stripe 3 is still in the window that
  // stripe 0 loaded, so it needs no load of its own.
  const auto request = index::IndexLookup::LookupRequest::rangeScan({
      stripeKeys(/*firstStripe=*/0, /*numStripes=*/4),
      stripeKeys(/*firstStripe=*/3, /*numStripes=*/1),
  });
  const auto budget = budgetForStripeGroups(4);
  auto projector = createValueProjector();
  NimbleIndexProjector::SerializedResult result;
  EXPECT_EQ(
      countMetadataReads([&] {
        result = projector->projectStreams(
            *request,
            {
                .maxRowsPerRequest = kRowsPerStripe / 2,
                .maxStripeGroupMetadataBytesPerLoad = budget,
            });
      }),
      std::make_pair(uint64_t{1}, stripeGroupBytes({0, 1, 2, 3})));
  ASSERT_EQ(result.responses.size(), 2);
  EXPECT_EQ(result.responses[0].slices.size(), 1);
  EXPECT_EQ(result.responses[1].slices.size(), 1);
}

TEST_P(
    NimbleIndexProjectorMetadataLoadTest,
    stripesProjectingNoStreamsUseWindow) {
  // Alternating the feature key leaves stripes 1 and 3 projecting nothing.
  // Planning still locates them, so their groups take part in windows like any
  // other.
  writeData(
      {singleFeatureBatch(0, StringView("a")),
       singleFeatureBatch(kFeatureRowsPerBatch, StringView("b")),
       singleFeatureBatch(2 * kFeatureRowsPerBatch, StringView("a")),
       singleFeatureBatch(3 * kFeatureRowsPerBatch, StringView("b"))},
      {"key"},
      {{"features", {}}},
      /*stripeSize=*/1,
      /*enableStreamDeduplication=*/true,
      /*compactRowCountEncoding=*/false,
      /*chunkCompressionType=*/CompressionType::Uncompressed,
      /*skipConstantFlatMapInMapStreams=*/false,
      /*enableChunking=*/true,
      /*enableStreamChecksums=*/false,
      StripeGroup::EncodingLayout::kRaw,
      /*metadataFlushThreshold=*/1);
  ASSERT_EQ(openSinkTablet()->stripeGroupsMetadata().size(), 4);
  const auto request =
      index::IndexLookup::LookupRequest::rangeScan({makeRangeLookup(
          singleFeatureRowType(),
          {"key"},
          /*lowerKey=*/0,
          /*upperKey=*/4 * kFeatureRowsPerBatch)});
  std::vector<Subfield> subfields;
  subfields.emplace_back("features[\"a\"]");
  const auto allGroupBytes = stripeGroupBytes({0, 1, 2, 3});
  for (const auto& [budget, expectedLoads] :
       std::vector<std::pair<uint64_t, uint64_t>>{
           {0, 4},
           {budgetForStripeGroups(2), 2},
       }) {
    SCOPED_TRACE(fmt::format("maxStripeGroupMetadataBytesPerLoad={}", budget));
    resetReaders();
    auto projector = createProjector(subfields);
    NimbleIndexProjector::SerializedResult result;
    EXPECT_EQ(
        countMetadataReads([&] {
          result = projector->projectStreams(
              *request, {.maxStripeGroupMetadataBytesPerLoad = budget});
        }),
        std::make_pair(expectedLoads, allGroupBytes));
    ASSERT_EQ(result.responses.size(), 1);
    EXPECT_EQ(result.responses[0].slices.size(), 2);
  }
}

TEST_P(NimbleIndexProjectorMetadataLoadTest, missingKeysLoadNoMetadata) {
  ASSERT_NO_FATAL_FAILURE(
      writeGroupedStripes(/*numStripes=*/4, /*stripesPerGroup=*/1));
  const auto request =
      index::IndexLookup::LookupRequest::rangeScan({makeRangeLookup(
          keyValueRowType(),
          {"key"},
          /*lowerKey=*/100 * kRowsPerStripe,
          /*upperKey=*/200 * kRowsPerStripe)});
  auto projector = createValueProjector();
  NimbleIndexProjector::SerializedResult result;
  EXPECT_EQ(
      countMetadataReads(
          [&] { result = projector->projectStreams(*request, {}); }),
      std::make_pair(uint64_t{0}, uint64_t{0}));
  ASSERT_EQ(result.responses.size(), 1);
  EXPECT_THAT(result.responses[0].slices, ::testing::IsEmpty());
}

TEST_P(NimbleIndexProjectorMetadataLoadTest, projectRowsLoadsInWindows) {
  ASSERT_NO_FATAL_FAILURE(
      writeGroupedStripes(/*numStripes=*/5, /*stripesPerGroup=*/1));
  const auto request = index::IndexLookup::LookupRequest::rangeScan(
      {stripeKeys(/*firstStripe=*/0, /*numStripes=*/5)});
  const NimbleIndexProjector::Options options{
      .maxStripeGroupMetadataBytesPerLoad = budgetForStripeGroups(2),
  };
  auto projector = createValueProjector();
  NimbleIndexProjector::RowProjectionResult result;
  EXPECT_EQ(
      countMetadataReads(
          [&] { result = projectRows(*projector, *request, options); }),
      std::make_pair(uint64_t{3}, stripeGroupBytes({0, 1, 2, 3, 4})));

  // Stripes located through a held group decode their own rows.
  ASSERT_NE(result.values, nullptr);
  velox::test::assertEqualVectors(
      vectorMaker_->rowVector(
          {"value"},
          {vectorMaker_->flatVector<int32_t>(
              5 * kRowsPerStripe, [](auto row) { return row; })}),
      result.values);
}

// Runs the metadata-load tests of co-loads, which only a file storing its key
// chunks in stripes has. Each test projects once before the projection it
// measures. The first projection loads the index partitions, whose key stream
// lookups load stripe groups of their own, so the measured one counts only the
// loads of the projector. Pinned metadata keeps every group that the first
// projection loads, so the measured one loads none.
class NimbleIndexProjectorCoLoadMetadataTest
    : public NimbleIndexProjectorMetadataLoadTest {};

// A co-load without limits reads every stripe of its requests. It loads their
// stripe groups within the budget, one load at a time, as planning does.
// Planning then takes the stream locations from the co-load and loads none.
TEST_P(NimbleIndexProjectorCoLoadMetadataTest, coLoadLoadsGroupsWithinBudget) {
  ASSERT_NO_FATAL_FAILURE(
      writeGroupedStripes(/*numStripes=*/5, /*stripesPerGroup=*/1));
  auto request = index::IndexLookup::LookupRequest::rangeScan(
      {stripeKeys(/*firstStripe=*/0, /*numStripes=*/5)});
  for (const auto& [budget, expectedLoads] :
       std::vector<std::pair<uint64_t, uint64_t>>{
           {0, 5},
           {budgetForStripeGroups(2), 3},
           {std::numeric_limits<uint64_t>::max(), 1},
       }) {
    SCOPED_TRACE(fmt::format("maxStripeGroupMetadataBytesPerLoad={}", budget));
    resetReaders();
    auto projector = createValueProjector();
    const NimbleIndexProjector::Options options{
        .maxStripeGroupMetadataBytesPerLoad = budget,
    };
    projector->projectStreams(*request, options);

    NimbleIndexProjector::SerializedResult result;
    EXPECT_EQ(
        countMetadataReads(
            [&] { result = projector->projectStreams(*request, options); }),
        GetParam().pinMetadata
            ? std::make_pair(uint64_t{0}, uint64_t{0})
            : std::make_pair(expectedLoads, stripeGroupBytes({0, 1, 2, 3, 4})));
    ASSERT_EQ(result.responses.size(), 1);
    EXPECT_EQ(result.responses[0].slices.size(), 5);
    EXPECT_EQ(projector->stats().numKeyStreamCoLoads, 2);
  }
}

// Under limits, a co-load picks stripes and loads their stripe groups within
// the budget as it passes them in order. The upper key of each request is the
// first key of the stripe after its rows, so the stripes of the requests are
// [0, 4), [3, 5) and [4, 5): a request's stripes run to the stripe of its
// upper key, or to the last stripe when that key is past the last key.
// maxRows = 1 stops the pick at stripe 1, the first stripe whose rows a
// request selects for sure, so the co-load reads stripes 0 and 1 and the key
// stream alone of stripe 2, and nothing of the stripes of the other two
// requests, which the projection does not reach.
TEST_P(
    NimbleIndexProjectorCoLoadMetadataTest,
    coLoadUnderLimitsLoadsGroupsWithinBudget) {
  ASSERT_NO_FATAL_FAILURE(
      writeGroupedStripes(/*numStripes=*/5, /*stripesPerGroup=*/1));
  auto request = index::IndexLookup::LookupRequest::rangeScan({
      stripeKeys(/*firstStripe=*/0, /*numStripes=*/3),
      stripeKeys(/*firstStripe=*/3, /*numStripes=*/1),
      stripeKeys(/*firstStripe=*/4, /*numStripes=*/1),
  });
  struct TestCase {
    uint64_t budget;
    uint64_t numLoads;
    std::vector<uint32_t> stripeGroups;

    std::string debugString() const {
      return fmt::format("maxStripeGroupMetadataBytesPerLoad={}", budget);
    }
  };
  for (const auto& testCase : std::vector<TestCase>{
           // Groups 0, 1 and 2 one at a time.
           {.budget = 0, .numLoads = 3, .stripeGroups = {0, 1, 2}},
           // Groups 0 and 1 together, then groups 2 and 3 together, as a load
           // takes in the requested stripes after stripe 2 up to the budget.
           {.budget = budgetForStripeGroups(2),
            .numLoads = 2,
            .stripeGroups = {0, 1, 2, 3}},
           // Every group from group 0.
           {.budget = std::numeric_limits<uint64_t>::max(),
            .numLoads = 1,
            .stripeGroups = {0, 1, 2, 3, 4}},
       }) {
    SCOPED_TRACE(testCase.debugString());
    resetReaders();
    auto projector = createValueProjector();
    const NimbleIndexProjector::Options options{
        .maxRows = 1,
        .maxStripeGroupMetadataBytesPerLoad = testCase.budget,
    };
    projector->projectStreams(*request, options);

    EXPECT_EQ(
        countMetadataReads(
            [&] { projector->projectStreams(*request, options); }),
        GetParam().pinMetadata
            ? std::make_pair(uint64_t{0}, uint64_t{0})
            : std::make_pair(
                  testCase.numLoads, stripeGroupBytes(testCase.stripeGroups)));
    // Each projection co-loads stripes 0 and 1, and stripe 2 for its key
    // stream, and reads rows of stripe 0.
    EXPECT_EQ(projector->stats().numKeyStreamCoLoads, 2);
    EXPECT_EQ(projector->stats().numLoadedStripes, 6);
    EXPECT_EQ(projector->stats().numReadStripes, 2);
  }
}

// Under limits, a co-load locates the streams of each stripe that planning can
// reach, and records them also for a stripe that holds no projected stream,
// of which it reads only the key stream. Alternating the feature key leaves
// stripes 1 and 3 projecting nothing, and the stripes of the request are
// [0, 4), so the co-load reads all four. Planning drops stripes 1 and 3
// without locating their streams again.
TEST_P(
    NimbleIndexProjectorCoLoadMetadataTest,
    coLoadRecordsStripesWithoutProjectedStreams) {
  writeData(
      {singleFeatureBatch(0, StringView("a")),
       singleFeatureBatch(kFeatureRowsPerBatch, StringView("b")),
       singleFeatureBatch(2 * kFeatureRowsPerBatch, StringView("a")),
       singleFeatureBatch(3 * kFeatureRowsPerBatch, StringView("b"))},
      {"key"},
      {{"features", {}}},
      /*stripeSize=*/1,
      /*enableStreamDeduplication=*/true,
      /*compactRowCountEncoding=*/false,
      /*chunkCompressionType=*/CompressionType::Uncompressed,
      /*skipConstantFlatMapInMapStreams=*/false,
      /*enableChunking=*/true,
      /*enableStreamChecksums=*/false,
      StripeGroup::EncodingLayout::kRaw,
      /*metadataFlushThreshold=*/1);
  ASSERT_EQ(openSinkTablet()->stripeGroupsMetadata().size(), 4);
  auto request = index::IndexLookup::LookupRequest::rangeScan({makeRangeLookup(
      singleFeatureRowType(),
      {"key"},
      /*lowerKey=*/0,
      /*upperKey=*/4 * kFeatureRowsPerBatch)});
  std::vector<Subfield> subfields;
  subfields.emplace_back("features[\"a\"]");
  const auto allGroupBytes = stripeGroupBytes({0, 1, 2, 3});
  for (const auto& [budget, expectedLoads] :
       std::vector<std::pair<uint64_t, uint64_t>>{
           {0, 4},
           {budgetForStripeGroups(2), 2},
       }) {
    SCOPED_TRACE(fmt::format("maxStripeGroupMetadataBytesPerLoad={}", budget));
    resetReaders();
    auto projector = createProjector(subfields);
    // The request does not reach the row limit, so the co-load picks all its
    // stripes.
    const NimbleIndexProjector::Options options{
        .maxRows = 4 * kFeatureRowsPerBatch,
        .maxStripeGroupMetadataBytesPerLoad = budget,
    };
    projector->projectStreams(*request, options);

    NimbleIndexProjector::SerializedResult result;
    EXPECT_EQ(
        countMetadataReads(
            [&] { result = projector->projectStreams(*request, options); }),
        GetParam().pinMetadata ? std::make_pair(uint64_t{0}, uint64_t{0})
                               : std::make_pair(expectedLoads, allGroupBytes));
    ASSERT_EQ(result.responses.size(), 1);
    EXPECT_EQ(result.responses[0].slices.size(), 2);
    // Each projection co-loads stripes 0 to 3 and reads rows of stripes 0
    // and 2.
    EXPECT_EQ(projector->stats().numKeyStreamCoLoads, 2);
    EXPECT_EQ(projector->stats().numLoadedStripes, 8);
    EXPECT_EQ(projector->stats().numReadStripes, 4);
  }
}

TEST_P(NimbleIndexProjectorTest, loadsStripesWithAbsentProjectedStreams) {
  writeData(
      {singleFeatureBatch(0, StringView("a")),
       singleFeatureBatch(kFeatureRowsPerBatch, StringView("b")),
       singleFeatureBatch(2 * kFeatureRowsPerBatch, StringView("a")),
       singleFeatureBatch(3 * kFeatureRowsPerBatch, StringView("b"))},
      {"key"},
      {{"features", {}}},
      /*stripeSize=*/1);
  std::vector<Subfield> subfields;
  subfields.emplace_back("features[\"a\"]");
  // Without a co-load, a stripe without projected streams reads nothing.
  auto projector = createProjector(subfields, /*coLoadKeyStreams=*/false);

  const auto stripes = projector->loadStripeStreams(0, 4);
  ASSERT_THAT(stripes, ::testing::SizeIs(4));
  std::vector<bool> hasStreams;
  for (const auto& stripe : stripes) {
    SCOPED_TRACE(fmt::format("stripeIndex={}", stripe.selection.stripeIndex));
    EXPECT_EQ(stripe.selection.numRows, kFeatureRowsPerBatch);
    EXPECT_EQ(stripe.selection.rowRange, RowRange(0, kFeatureRowsPerBatch));
    hasStreams.push_back(
        std::any_of(
            stripe.streams.begin(), stripe.streams.end(), [](auto stream) {
              return !stream.empty();
            }));
  }
  EXPECT_THAT(hasStreams, ::testing::ElementsAre(true, false, true, false));
  EXPECT_EQ(projector->stats().numReadStripes, 2);
  const auto numDataReads = dataIoStats_->read().count();
  EXPECT_GT(numDataReads, 0);

  const auto emptyStripe = projector->loadStripeStreams(1, 1);
  ASSERT_THAT(emptyStripe, ::testing::SizeIs(1));
  EXPECT_EQ(emptyStripe.front().dataHandle, nullptr);
  EXPECT_THAT(
      emptyStripe.front().streams, ::testing::Each(::testing::IsEmpty()));
  EXPECT_EQ(projector->stats().numReadStripes, 2);
  EXPECT_EQ(dataIoStats_->read().count(), numDataReads);
}

TEST_P(NimbleIndexProjectorTest, loadsBatchWithOnlyAbsentProjectedStreams) {
  writeData(
      {singleFeatureBatch(0, StringView("a")),
       singleFeatureBatch(kFeatureRowsPerBatch, StringView("b")),
       singleFeatureBatch(2 * kFeatureRowsPerBatch, StringView("b"))},
      {"key"},
      {{"features", {}}},
      /*stripeSize=*/1);
  std::vector<Subfield> subfields;
  subfields.emplace_back("features[\"a\"]");
  // Without a co-load, a stripe without projected streams reads nothing.
  auto projector = createProjector(subfields, /*coLoadKeyStreams=*/false);

  const auto stripes = projector->loadStripeStreams(1, 2);
  ASSERT_THAT(stripes, ::testing::SizeIs(2));
  std::vector<RowRange> selectedRowRanges;
  for (const auto& stripe : stripes) {
    SCOPED_TRACE(fmt::format("stripeIndex={}", stripe.selection.stripeIndex));
    selectedRowRanges.push_back(stripe.selection.selectedRowRange());
    EXPECT_EQ(stripe.dataHandle, nullptr);
    ASSERT_FALSE(stripe.streams.empty());
    EXPECT_THAT(stripe.streams, ::testing::Each(::testing::IsEmpty()));
  }
  EXPECT_THAT(
      selectedRowRanges,
      ::testing::ElementsAre(
          RowRange(kFeatureRowsPerBatch, 2 * kFeatureRowsPerBatch),
          RowRange(2 * kFeatureRowsPerBatch, 3 * kFeatureRowsPerBatch)));
  EXPECT_EQ(projector->stats().numReadStripes, 0);
  EXPECT_EQ(projector->stats().numPlannedBytes, 0);
  EXPECT_EQ(projector->stats().numProjectedRows, 2 * kFeatureRowsPerBatch);
  EXPECT_EQ(dataIoStats_->read().count(), 0);
}

// Omit serialized slices for stripes with no projected FlatMap keys.
TEST_P(NimbleIndexProjectorTest, stripeProjectingNoStreams) {
  auto rowType = singleFeatureRowType();

  // stripeSize=1 cuts a stripe per batch. Alternating the feature key leaves
  // stripes 1 and 3 projecting nothing: one in the middle of the plan and one
  // at its end, which used to fail through different checks.
  writeData(
      {singleFeatureBatch(0, StringView("a")),
       singleFeatureBatch(kFeatureRowsPerBatch, StringView("b")),
       singleFeatureBatch(2 * kFeatureRowsPerBatch, StringView("a")),
       singleFeatureBatch(3 * kFeatureRowsPerBatch, StringView("b"))},
      {"key"},
      {{"features", {}}},
      /*stripeSize=*/1);

  std::vector<Subfield> subfields;
  subfields.emplace_back("features[\"a\"]");
  auto projector = createProjector(subfields);

  // Spans every stripe, so the ones without "a" are still planned.
  auto bounds = makeRangeLookup(rowType, {"key"}, 0, 4 * kFeatureRowsPerBatch);
  const auto request = index::IndexLookup::LookupRequest::rangeScan({bounds});

  auto result = projector->projectStreams(*request, {});
  ASSERT_EQ(result.responses.size(), 1);
  // Only the two stripes carrying "a" contribute; the others hold no projected
  // data, so they produce no slice.
  ASSERT_EQ(result.responses[0].slices.size(), 2);
  for (const auto& slice : result.responses[0].slices) {
    EXPECT_EQ(readEmbeddedRowRange(slice), RowRange(0, kFeatureRowsPerBatch));
  }
  // Nothing truncated the scan, so there is nothing to resume from. The retry
  // path this fix also guards needs global truncation to run at all, and is
  // covered by emptyStripeCountsAsReachedUnderTruncation below.
  EXPECT_FALSE(result.responses[0].resumeKey.has_value());
}

// A request whose only stripe projects no streams was still reached, so global
// truncation must not hand it back its own lower key: it has nothing left to
// read, and retrying would re-scan the same empty ground forever. Truncation
// needs a stripe that carries data, so it takes a second request to set up.
TEST_P(NimbleIndexProjectorTest, emptyStripeCountsAsReachedUnderTruncation) {
  auto rowType = singleFeatureRowType();

  // stripe 0 holds only "b"; stripes 1 and 2 hold "a".
  writeData(
      {singleFeatureBatch(0, StringView("b")),
       singleFeatureBatch(kFeatureRowsPerBatch, StringView("a")),
       singleFeatureBatch(2 * kFeatureRowsPerBatch, StringView("a"))},
      {"key"},
      {{"features", {}}},
      /*stripeSize=*/1);

  std::vector<Subfield> subfields;
  subfields.emplace_back("features[\"a\"]");
  auto projector = createProjector(subfields);

  // Request 0 covers only the "b" stripe, so it is reached but gets no data.
  // Request 1 covers both "a" stripes; the first of them trips maxRows, so the
  // plan truncates with the second still unprocessed.
  const auto request = index::IndexLookup::LookupRequest::rangeScan(
      {makeRangeLookup(rowType, {"key"}, 0, kFeatureRowsPerBatch),
       makeRangeLookup(
           rowType, {"key"}, kFeatureRowsPerBatch, 3 * kFeatureRowsPerBatch)});

  NimbleIndexProjector::Options options;
  options.needResumeKey = true;
  options.maxRows = kFeatureRowsPerBatch;

  auto result = projector->projectStreams(*request, options);
  ASSERT_EQ(result.responses.size(), 2);

  // Request 0: reached, nothing to read, and — the point of the test — not
  // told to start over.
  EXPECT_TRUE(result.responses[0].slices.empty());
  EXPECT_FALSE(result.responses[0].resumeKey.has_value());

  // Request 1: genuinely cut short, so it does carry a resume key.
  ASSERT_EQ(result.responses[1].slices.size(), 1);
  EXPECT_TRUE(result.responses[1].resumeKey.has_value());
}

// A stripe that projects nothing must not spend the request's row budget. The
// caller receives none of its rows, so charging them would prune later stripes
// that do carry data, and hand back a resume key past rows never returned.
TEST_P(NimbleIndexProjectorTest, emptyStripeDoesNotConsumeRowBudget) {
  auto rowType = singleFeatureRowType();

  // stripeSize=1 cuts a stripe per batch, so stripe 0 carries only "b" and
  // stripe 1 only "a". A projection pinned to "a" gets nothing from stripe 0.
  writeData(
      {singleFeatureBatch(0, StringView("b")),
       singleFeatureBatch(kFeatureRowsPerBatch, StringView("a"))},
      {"key"},
      {{"features", {}}},
      /*stripeSize=*/1);

  std::vector<Subfield> subfields;
  subfields.emplace_back("features[\"a\"]");
  auto projector = createProjector(subfields);

  auto bounds = makeRangeLookup(rowType, {"key"}, 0, 2 * kFeatureRowsPerBatch);
  const auto request = index::IndexLookup::LookupRequest::rangeScan({bounds});

  // Budget for exactly one stripe. Spending it on the stripe that projects
  // nothing would leave the "a" stripe pruned and the response empty.
  NimbleIndexProjector::Options options;
  options.maxRowsPerRequest = kFeatureRowsPerBatch;
  options.needResumeKey = true;

  auto result = projector->projectStreams(*request, options);
  ASSERT_EQ(result.responses.size(), 1);
  ASSERT_EQ(result.responses[0].slices.size(), 1);
  EXPECT_EQ(
      readEmbeddedRowRange(result.responses[0].slices[0]),
      RowRange(0, kFeatureRowsPerBatch));
  // All matching data was returned, so there is nothing to resume from.
  EXPECT_FALSE(result.responses[0].resumeKey.has_value());
}

TEST_P(NimbleIndexProjectorTest, emptyResult) {
  auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});

  // Keys: 0, 10, 20, ..., 90
  const int numRows = 10;
  std::vector<int64_t> keys(numRows);
  std::vector<int32_t> values(numRows);
  for (int i = 0; i < numRows; ++i) {
    keys[i] = i * 10;
    values[i] = i;
  }

  auto batch = vectorMaker_->rowVector(
      {"key", "value"},
      {vectorMaker_->flatVector<int64_t>(keys),
       vectorMaker_->flatVector<int32_t>(values)});

  writeData({batch}, {"key"});

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");
  auto projector = createProjector(subfields);

  // Lookup key=1000, which doesn't exist (beyond max).
  auto bounds = makePointLookup(rowType, {"key"}, 1000);
  const auto request = index::IndexLookup::LookupRequest::rangeScan({bounds});
  auto result = projector->projectStreams(*request, {});

  ASSERT_EQ(result.responses.size(), 1);
  EXPECT_TRUE(result.responses[0].slices.empty());
  EXPECT_FALSE(result.responses[0].resumeKey.has_value());

  // All stats should be zero for a miss.
  EXPECT_EQ(projector->stats().numReadStripes, 0);
  EXPECT_EQ(projector->stats().numReadRows, 0);
  EXPECT_EQ(projector->stats().numProjectedRows, 0);
  EXPECT_EQ(dataIoStats_->rawBytesRead(), 0);
  EXPECT_EQ(dataIoStats_->rawOverreadBytes(), 0);
  EXPECT_EQ(dataIoStats_->read().count(), 0);
  EXPECT_EQ(dataIoStats_->readGap().count(), 0);
}

TEST_P(NimbleIndexProjectorTest, multipleRequests) {
  auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});

  const int numRows = 100;
  std::vector<int64_t> keys(numRows);
  std::vector<int32_t> values(numRows);
  for (int i = 0; i < numRows; ++i) {
    keys[i] = i;
    values[i] = i * 10;
  }

  auto batch = vectorMaker_->rowVector(
      {"key", "value"},
      {vectorMaker_->flatVector<int64_t>(keys),
       vectorMaker_->flatVector<int32_t>(values)});

  writeData({batch}, {"key"});

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");
  auto projector = createProjector(subfields);

  // Multiple point lookups.
  auto bounds0 = makePointLookup(rowType, {"key"}, 5);
  auto bounds1 = makePointLookup(rowType, {"key"}, 50);
  auto bounds2 = makePointLookup(rowType, {"key"}, 95);

  const auto request =
      index::IndexLookup::LookupRequest::rangeScan({bounds0, bounds1, bounds2});
  auto result = projector->projectStreams(*request, {});

  ASSERT_EQ(result.responses.size(), 3);
  uint64_t totalBytes = 0;
  for (const auto& response : result.responses) {
    for (const auto& slice : response.slices) {
      totalBytes += slice.computeChainDataLength();
    }
  }
  EXPECT_GT(totalBytes, 0);

  // All requests should have results (no misses).
  for (const auto& response : result.responses) {
    EXPECT_FALSE(response.slices.empty());
    EXPECT_FALSE(response.resumeKey.has_value());
  }
}

TEST_P(NimbleIndexProjectorTest, overlappingRequestsShareBody) {
  // Two range scans that hit the same single stripe with different row ranges.
  // Verify that the per-request kTablet chunk slices share the body+trailer
  // IOBuf bytes via cloneOne() and carry distinct per-slice header nodes.
  auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});

  const int numRows = 100;
  std::vector<int64_t> keys(numRows);
  std::vector<int32_t> values(numRows);
  for (int i = 0; i < numRows; ++i) {
    keys[i] = i;
    values[i] = i * 10;
  }
  auto batch = vectorMaker_->rowVector(
      {"key", "value"},
      {vectorMaker_->flatVector<int64_t>(keys),
       vectorMaker_->flatVector<int32_t>(values)});

  // Single stripe with all 100 rows (default 4KB stripe size easily fits).
  writeData({batch}, {"key"});

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");
  auto projector = createProjector(subfields);

  // Two overlapping range scans into the same stripe.
  auto bounds0 = makeRangeLookup(rowType, {"key"}, 10, 40); // 30 rows
  auto bounds1 = makeRangeLookup(rowType, {"key"}, 25, 70); // 45 rows

  const auto request =
      index::IndexLookup::LookupRequest::rangeScan({bounds0, bounds1});
  auto result = projector->projectStreams(*request, {});

  ASSERT_EQ(result.responses.size(), 2);
  ASSERT_EQ(result.responses[0].slices.size(), 1);
  ASSERT_EQ(result.responses[1].slices.size(), 1);

  const auto& slice0 = result.responses[0].slices[0];
  const auto& slice1 = result.responses[1].slices[0];

  // Each chunk slice is a 2-node chain: per-slice header + shared body+trailer.
  ASSERT_TRUE(slice0.isChained());
  ASSERT_TRUE(slice1.isChained());

  // Header nodes (first node in each chunk slice) must be DISTINCT
  // allocations since they carry per-request row range bytes.
  EXPECT_NE(slice0.data(), slice1.data());

  // Body nodes (second node in each chunk slice) must point to the same
  // underlying memory because they are cloneOne() copies of the shared
  // per-stripe body+trailer.
  EXPECT_EQ(slice0.prev()->data(), slice1.prev()->data());
  EXPECT_EQ(slice0.prev()->length(), slice1.prev()->length());

  // Embedded row ranges match the (stripe-relative) request ranges.
  const auto range0 = readEmbeddedRowRange(slice0);
  const auto range1 = readEmbeddedRowRange(slice1);
  EXPECT_EQ(range0, RowRange(10, 40));
  EXPECT_EQ(range1, RowRange(25, 70));

  // Neither response is truncated, so neither slice carries a resume key.
  EXPECT_FALSE(readEmbeddedResumeKey(slice0).has_value());
  EXPECT_FALSE(readEmbeddedResumeKey(slice1).has_value());

  // The shared body dominates each chunk slice size — assert that
  // computeChainDataLength reflects header + body and that the body is
  // refcount-shared.
  EXPECT_GT(slice0.computeChainDataLength(), slice0.length());
  EXPECT_GT(slice0.prev()->length(), 0u);
}

TEST_P(NimbleIndexProjectorTest, slicesStripeBasedOnOverfetchRatio) {
  auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});

  constexpr int numRows = 200;
  std::vector<int64_t> keys(numRows);
  std::vector<int32_t> values(numRows);
  for (int i = 0; i < numRows; ++i) {
    keys[i] = i;
    values[i] = i * 10;
  }
  auto batch = vectorMaker_->rowVector(
      {"key", "value"},
      {vectorMaker_->flatVector<int64_t>(keys),
       vectorMaker_->flatVector<int32_t>(values)});

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");

  struct TestCase {
    double maxOverfetchRowsRatio;
    uint32_t expectedRowCount;
    RowRange expectedRowRange;
    bool expectedStreamHasChunkHeader;
    uint32_t expectedNumSlicedStripes;
  };
  const std::vector<TestCase> testCases = {
      {0.0, 100, RowRange(0, 100), false, 1},
      {0.4, 100, RowRange(0, 100), false, 1},
      {0.5, numRows, RowRange(50, 150), true, 0},
      {0.6, numRows, RowRange(50, 150), true, 0},
      {1.0, numRows, RowRange(50, 150), true, 0},
  };
  const std::vector<int32_t> expectedValues(
      values.begin() + 50, values.begin() + 150);
  const auto expected = vectorMaker_->rowVector(
      {"value"}, {vectorMaker_->flatVector<int32_t>(expectedValues)});

  for (const bool compactRowCountEncoding : {false, true}) {
    SCOPED_TRACE(
        ::testing::Message()
        << "compactRowCountEncoding=" << compactRowCountEncoding);
    writeData(
        {batch},
        {"key"},
        {},
        /*stripeSize=*/1 << 20,
        /*enableStreamDeduplication=*/true,
        compactRowCountEncoding);

    for (const auto& testCase : testCases) {
      SCOPED_TRACE(
          ::testing::Message()
          << "maxOverfetchRowsRatio=" << testCase.maxOverfetchRowsRatio);
      auto projector = createProjector(subfields);
      const auto request = index::IndexLookup::LookupRequest::rangeScan(
          {makeRangeLookup(rowType, {"key"}, 50, 150)});
      NimbleIndexProjector::Options options;
      options.maxOverfetchRowsRatio = testCase.maxOverfetchRowsRatio;
      auto result = projector->projectStreams(*request, options);

      ASSERT_EQ(result.responses.size(), 1);
      ASSERT_EQ(result.responses[0].slices.size(), 1);
      const auto header =
          readEmbeddedTabletChunkHeader(result.responses[0].slices[0]);
      EXPECT_EQ(header.rowCount, testCase.expectedRowCount);
      EXPECT_EQ(header.rowRange, testCase.expectedRowRange);
      EXPECT_EQ(
          header.streamEncodingUsesVarintRowCount, compactRowCountEncoding);
      EXPECT_EQ(
          header.streamHasChunkHeader, testCase.expectedStreamHasChunkHeader);
      EXPECT_EQ(projector->stats().numReadStripes, 1);
      EXPECT_EQ(
          projector->stats().numSlicedStripes,
          testCase.expectedNumSlicedStripes);
      expectVectorRows(
          deserializeProjectedSlice(*projector, result.responses[0].slices[0]),
          expected);
    }
  }
}

TEST_P(NimbleIndexProjectorTest, slicesPartialStripesAroundFullStripe) {
  auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});
  writeResumeKeyTestData(/*rowsPerBatch=*/100, /*numBatches=*/3);

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");
  auto projector = createProjector(subfields);

  const auto request = index::IndexLookup::LookupRequest::rangeScan(
      {makeRangeLookup(rowType, {"key"}, 10, 290)});
  NimbleIndexProjector::Options options;
  options.maxOverfetchRowsRatio = 0.0;
  auto result = projector->projectStreams(*request, options);

  ASSERT_EQ(result.responses.size(), 1);
  ASSERT_EQ(result.responses[0].slices.size(), 3);

  const auto firstHeader =
      readEmbeddedTabletChunkHeader(result.responses[0].slices[0]);
  const auto middleHeader =
      readEmbeddedTabletChunkHeader(result.responses[0].slices[1]);
  const auto lastHeader =
      readEmbeddedTabletChunkHeader(result.responses[0].slices[2]);
  EXPECT_EQ(firstHeader.rowCount, 90);
  EXPECT_EQ(firstHeader.rowRange, RowRange(0, 90));
  EXPECT_FALSE(firstHeader.streamHasChunkHeader);
  EXPECT_EQ(middleHeader.rowCount, 100);
  EXPECT_EQ(middleHeader.rowRange, RowRange(0, 100));
  EXPECT_TRUE(middleHeader.streamHasChunkHeader);
  EXPECT_EQ(lastHeader.rowCount, 90);
  EXPECT_EQ(lastHeader.rowRange, RowRange(0, 90));
  EXPECT_FALSE(lastHeader.streamHasChunkHeader);

  const auto& stats = projector->stats();
  EXPECT_EQ(stats.numReadStripes, 3);
  EXPECT_EQ(stats.numSlicedStripes, 2);
}

// One deserialize() over every slice of a lookup, as a Sequence Storage client
// decodes a response: full-stripe slices keep chunk headers, partial ones are
// sliced, and each stripe picks its own encodings. With rebindEncodings the
// decoders rebind from slice to slice.
TEST_P(NimbleIndexProjectorTest, decodesSlicesWithRebindEncodings) {
  constexpr int kRowsPerBatch = 1'000;
  constexpr int kNumBatches = 6;
  auto rowType = ROW({
      {"key", BIGINT()},
      {"value", INTEGER()},
      {"label", VARCHAR()},
      {"ids", ARRAY(BIGINT())},
  });
  std::vector<RowVectorPtr> batches;
  for (int b = 0; b < kNumBatches; ++b) {
    std::vector<int64_t> keys(kRowsPerBatch);
    std::vector<std::optional<int32_t>> values(kRowsPerBatch);
    std::vector<std::optional<std::string>> labels(kRowsPerBatch);
    std::vector<std::vector<int64_t>> ids(kRowsPerBatch);
    for (int i = 0; i < kRowsPerBatch; ++i) {
      keys[i] = b * kRowsPerBatch + i;
      // Constant, long runs, all distinct and mostly null stripes.
      const int64_t value = b % 4 == 0 ? 7
          : b % 4 == 1                 ? i / 250
                                       : keys[i] * 1'000'003 - 50'000;
      if (b % 4 != 3 || i % 7 == 0) {
        values[i] = static_cast<int32_t>(value);
        labels[i] = fmt::format("label-{}", value);
      }
      ids[i].assign(b % 2 == 0 ? 2 : i % 4, value);
    }
    batches.emplace_back(vectorMaker_->rowVector(
        {"key", "value", "label", "ids"},
        {vectorMaker_->flatVector<int64_t>(keys),
         vectorMaker_->flatVectorNullable<int32_t>(values),
         vectorMaker_->flatVectorNullable<std::string>(labels),
         vectorMaker_->arrayVector<int64_t>(ids)}));
  }
  // stripeSize=1 forces each batch into its own stripe.
  writeData(batches, {"key"}, {}, /*stripeSize=*/1);

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");
  subfields.emplace_back("label");
  subfields.emplace_back("ids");
  auto projector = createProjector(subfields);
  const auto request = index::IndexLookup::LookupRequest::rangeScan({
      makeRangeLookup(rowType, {"key"}, 100, 2'900),
      makeRangeLookup(rowType, {"key"}, 1'600, 1'700),
      makeRangeLookup(rowType, {"key"}, 1'100, 1'400),
      makeRangeLookup(rowType, {"key"}, 5'350, 5'900),
      makeRangeLookup(rowType, {"key"}, 3'050, 4'990),
      makeRangeLookup(rowType, {"key"}, 0, 1),
      makeRangeLookup(rowType, {"key"}, 2'000, 4'000),
  });
  NimbleIndexProjector::Options options;
  options.maxOverfetchRowsRatio = 0.0;
  auto result = projector->projectStreams(*request, options);

  std::vector<folly::IOBuf> chunks;
  for (const auto& response : result.responses) {
    for (const auto& slice : response.slices) {
      chunks.push_back(coalesceChunkSlice(slice));
    }
  }
  ASSERT_GT(chunks.size(), kNumBatches);
  std::vector<std::string_view> views;
  views.reserve(chunks.size());
  for (const auto& chunk : chunks) {
    views.emplace_back(
        reinterpret_cast<const char*>(chunk.data()), chunk.length());
  }

  const auto decode = [&](Deserializer& deserializer) {
    VectorPtr output;
    std::vector<uint32_t> rowCounts;
    deserializer.deserialize(views, output, rowCounts);
    return std::make_pair(output, rowCounts);
  };
  Deserializer reference(
      projector->projectedNimbleType(), leafPool_.get(), DeserializerOptions{});
  const auto [expected, expectedRowCounts] = decode(reference);
  ASSERT_GT(expected->size(), 0);

  Deserializer rebinding(
      projector->projectedNimbleType(),
      leafPool_.get(),
      DeserializerOptions{.rebindEncodings = true});
  // The second call rebinds the encodings the first call left.
  for (int call = 0; call < 2; ++call) {
    SCOPED_TRACE(fmt::format("call {}", call));
    const auto [actual, actualRowCounts] = decode(rebinding);
    EXPECT_EQ(actualRowCounts, expectedRowCounts);
    ASSERT_EQ(actual->size(), expected->size());
    for (vector_size_t row = 0; row < expected->size(); ++row) {
      ASSERT_TRUE(actual->equalValueAt(expected.get(), row, row))
          << "row " << row << ": " << actual->toString(row) << " vs "
          << expected->toString(row);
    }
  }
}

TEST_P(NimbleIndexProjectorTest, slicedRequestsShareShiftedBody) {
  auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});

  constexpr int numRows = 100;
  std::vector<int64_t> keys(numRows);
  std::vector<int32_t> values(numRows);
  for (int i = 0; i < numRows; ++i) {
    keys[i] = i;
    values[i] = i * 10;
  }
  auto batch = vectorMaker_->rowVector(
      {"key", "value"},
      {vectorMaker_->flatVector<int64_t>(keys),
       vectorMaker_->flatVector<int32_t>(values)});
  writeData({batch}, {"key"}, {}, /*stripeSize=*/1 << 20);

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");

  struct TestCase {
    RowRange firstRequest;
    RowRange secondRequest;
    uint32_t expectedPackedRowCount;
    RowRange expectedFirstRange;
    RowRange expectedSecondRange;
  };
  const std::vector<TestCase> testCases = {
      {
          RowRange(10, 40),
          RowRange(25, 70),
          60,
          RowRange(0, 30),
          RowRange(15, 60),
      },
      {
          RowRange(10, 80),
          RowRange(30, 50),
          70,
          RowRange(0, 70),
          RowRange(20, 40),
      },
      {
          RowRange(60, 80),
          RowRange(10, 30),
          70,
          RowRange(50, 70),
          RowRange(0, 20),
      },
  };

  for (const auto& testCase : testCases) {
    SCOPED_TRACE(
        ::testing::Message()
        << "firstRequest=[" << testCase.firstRequest.startRow << ", "
        << testCase.firstRequest.endRow << ") secondRequest=["
        << testCase.secondRequest.startRow << ", "
        << testCase.secondRequest.endRow << ")");
    auto projector = createProjector(subfields);
    const auto request = index::IndexLookup::LookupRequest::rangeScan({
        makeRangeLookup(
            rowType,
            {"key"},
            testCase.firstRequest.startRow,
            testCase.firstRequest.endRow),
        makeRangeLookup(
            rowType,
            {"key"},
            testCase.secondRequest.startRow,
            testCase.secondRequest.endRow),
    });
    NimbleIndexProjector::Options options;
    options.maxOverfetchRowsRatio = 0.0;
    auto result = projector->projectStreams(*request, options);

    ASSERT_EQ(result.responses.size(), 2);
    ASSERT_EQ(result.responses[0].slices.size(), 1);
    ASSERT_EQ(result.responses[1].slices.size(), 1);

    const auto& slice0 = result.responses[0].slices[0];
    const auto& slice1 = result.responses[1].slices[0];
    EXPECT_EQ(slice0.prev()->data(), slice1.prev()->data());
    EXPECT_EQ(
        readEmbeddedTabletChunkHeader(slice0).rowCount,
        testCase.expectedPackedRowCount);
    EXPECT_EQ(
        readEmbeddedTabletChunkHeader(slice1).rowCount,
        testCase.expectedPackedRowCount);
    EXPECT_EQ(readEmbeddedRowRange(slice0), testCase.expectedFirstRange);
    EXPECT_EQ(readEmbeddedRowRange(slice1), testCase.expectedSecondRange);

    const std::vector<int32_t> expectedValues0(
        values.begin() + testCase.firstRequest.startRow,
        values.begin() + testCase.firstRequest.endRow);
    const auto expected0 = vectorMaker_->rowVector(
        {"value"}, {vectorMaker_->flatVector<int32_t>(expectedValues0)});
    expectVectorRows(deserializeProjectedSlice(*projector, slice0), expected0);

    const std::vector<int32_t> expectedValues1(
        values.begin() + testCase.secondRequest.startRow,
        values.begin() + testCase.secondRequest.endRow);
    const auto expected1 = vectorMaker_->rowVector(
        {"value"}, {vectorMaker_->flatVector<int32_t>(expectedValues1)});
    expectVectorRows(deserializeProjectedSlice(*projector, slice1), expected1);
  }
}

TEST_P(NimbleIndexProjectorTest, projectsFlatMapWithoutConstantInMapStream) {
  constexpr vector_size_t kNumRows{64};
  constexpr uint32_t kRequestStart{10};
  constexpr uint32_t kRequestEnd{30};
  auto rowType = ROW({"key", "features"}, {BIGINT(), MAP(VARCHAR(), BIGINT())});
  auto batch = vectorMaker_->rowVector(
      {"key", "features"},
      {vectorMaker_->flatVector<int64_t>(
           kNumRows, [](auto row) { return static_cast<int64_t>(row); }),
       vectorMaker_->mapVector<StringView, int64_t>(
           kNumRows,
           /*sizeAt=*/[](auto /*row*/) { return 1; },
           /*keyAt=*/
           [](auto /*row*/, auto /*mapIndex*/) { return StringView{"always"}; },
           /*valueAt=*/
           [](auto row, auto /*mapIndex*/) {
             return static_cast<int64_t>(row * 100);
           })});

  writeData(
      {batch},
      {"key"},
      {{"features", {"always"}}},
      /*stripeSize=*/1 << 20,
      /*enableStreamDeduplication=*/true,
      /*compactRowCountEncoding=*/false,
      CompressionType::Uncompressed,
      /*skipConstantFlatMapInMapStreams=*/true,
      // TODO: Enable chunking here once chunked writer skips constant FlatMap
      // in-map streams.
      /*enableChunking=*/false);

  auto readFile =
      std::make_shared<InMemoryReadFile>(std::string_view(sinkData_));
  auto tablet = TabletReader::create(
      readFile, leafPool_.get(), makeTestTabletOptions(leafPool_.get()));
  ASSERT_EQ(tablet->stripeCount(), 1);
  BatchReader schemaReader(readFile.get(), *leafPool_);
  const auto& flatMap = schemaReader.schema()->asRow().childAt(1)->asFlatMap();
  ASSERT_EQ(flatMap.childrenCount(), 1);
  ASSERT_EQ(flatMap.nameAt(0), "always");
  const auto stripe = tablet->stripeIdentifier(0);
  const auto inMapStream = flatMap.inMapDescriptorAt(0).offset();
  EXPECT_TRUE(
      inMapStream >= tablet->streamCount(stripe) ||
      tablet->streamSize(stripe, inMapStream) == 0);

  std::vector<Subfield> subfields;
  subfields.emplace_back("features[\"always\"]");
  const auto expected = vectorMaker_->rowVector(
      {"features"},
      {vectorMaker_->mapVector<StringView, int64_t>(
          kRequestEnd - kRequestStart,
          /*sizeAt=*/[](auto /*row*/) { return 1; },
          /*keyAt=*/
          [](auto /*row*/, auto /*mapIndex*/) { return StringView{"always"}; },
          /*valueAt=*/
          [](auto row, auto /*mapIndex*/) {
            return static_cast<int64_t>((row + kRequestStart) * 100);
          })});

  for (const bool sliceStripe : {false, true}) {
    SCOPED_TRACE(fmt::format("sliceStripe={}", sliceStripe));
    auto projector = createProjector(subfields);
    const auto request = index::IndexLookup::LookupRequest::rangeScan(
        {makeRangeLookup(rowType, {"key"}, kRequestStart, kRequestEnd)});
    NimbleIndexProjector::Options options;
    options.maxOverfetchRowsRatio = sliceStripe ? 0.0 : 1.0;
    auto result = projector->projectStreams(*request, options);

    ASSERT_EQ(result.responses.size(), 1);
    ASSERT_EQ(result.responses[0].slices.size(), 1);
    const auto& slice = result.responses[0].slices[0];
    const auto header = readEmbeddedTabletChunkHeader(slice);
    EXPECT_EQ(
        header.rowCount, sliceStripe ? kRequestEnd - kRequestStart : kNumRows);
    EXPECT_EQ(
        header.rowRange,
        sliceStripe ? RowRange(0, kRequestEnd - kRequestStart)
                    : RowRange(kRequestStart, kRequestEnd));
    EXPECT_EQ(header.streamHasChunkHeader, !sliceStripe);
    expectVectorRows(deserializeProjectedSlice(*projector, slice), expected);
  }
}

// A flat map entry whose value is null stays in the map that projectRows()
// returns, whether or not the key has an in-map stream.
TEST_P(NimbleIndexProjectorTest, projectRowsKeepsNullFlatMapValues) {
  constexpr vector_size_t kNumRows{12};
  const auto rowType =
      ROW({"key", "features"}, {BIGINT(), MAP(VARCHAR(), BIGINT())});
  // Key "a" is in every row and null in odd rows, and key "b" is in rows that
  // are multiples of 3.
  std::vector<std::vector<std::pair<StringView, std::optional<int64_t>>>> maps(
      kNumRows);
  for (vector_size_t row = 0; row < kNumRows; ++row) {
    maps[row].emplace_back(
        "a", row % 2 == 1 ? std::nullopt : std::optional<int64_t>(row));
    if (row % 3 == 0) {
      maps[row].emplace_back("b", row * 10);
    }
  }
  const auto features = vectorMaker_->mapVector<StringView, int64_t>(maps);
  const auto batch = vectorMaker_->rowVector(
      {"key", "features"},
      {vectorMaker_->flatVector<int64_t>(
           kNumRows, [](auto row) { return static_cast<int64_t>(row); }),
       features});
  std::vector<Subfield> subfields;
  subfields.emplace_back("features[\"a\"]");
  subfields.emplace_back("features[\"b\"]");
  const auto expected =
      vectorMaker_->rowVector({"features"}, {features->slice(2, 8)});

  for (const bool skipConstantInMapStreams : {false, true}) {
    SCOPED_TRACE(
        fmt::format("skipConstantInMapStreams={}", skipConstantInMapStreams));
    writeData(
        {batch},
        {"key"},
        {{"features", {}}},
        /*stripeSize=*/1 << 20,
        /*enableStreamDeduplication=*/true,
        /*compactRowCountEncoding=*/false,
        CompressionType::Uncompressed,
        skipConstantInMapStreams,
        // The chunked writer keeps constant FlatMap in-map streams.
        /*enableChunking=*/!skipConstantInMapStreams);
    auto projector = createProjector(subfields);
    const auto request = index::IndexLookup::LookupRequest::rangeScan(
        {makeRangeLookup(rowType, {"key"}, 2, 10)});

    const auto result = projectRows(*projector, *request, {});

    ASSERT_EQ(result.responses.size(), 1);
    const auto& response = result.responses[0];
    velox::test::assertEqualVectors(
        expected, result.values->slice(response.offset, response.size));
  }
}

// A projector created with readFlatMapFieldAsStruct returns those FlatMaps as
// structs of the keys that the projection selects, sorted by name, with null
// where a row or the file lacks a key, on every call. A projector created
// without them returns maps.
TEST_P(NimbleIndexProjectorTest, projectRowsReadsFlatMapsAsStructs) {
  constexpr vector_size_t kRowsPerStripe{4};
  const auto rowType =
      ROW({{"key", BIGINT()}, {"features", MAP(VARCHAR(), BIGINT())}});
  using MapEntries = std::vector<std::pair<StringView, std::optional<int64_t>>>;
  // Each stripe holds four rows. Key "a" is in the first and last stripes, and
  // key "b" in the last two. Row 9 holds a null map.
  const std::vector<std::vector<std::optional<MapEntries>>> stripeMaps{
      {MapEntries{{"a", 0}},
       MapEntries{{"a", std::nullopt}},
       MapEntries{{"a", 2}},
       MapEntries{{"a", std::nullopt}}},
      {MapEntries{{"b", 40}},
       MapEntries{},
       MapEntries{{"b", 60}},
       MapEntries{{"b", 70}}},
      {MapEntries{{"a", 8}, {"b", 80}},
       std::nullopt,
       MapEntries{{"a", 10}},
       MapEntries{{"a", std::nullopt}, {"b", 110}}},
  };
  std::vector<RowVectorPtr> batches;
  std::vector<std::optional<MapEntries>> allMaps;
  for (size_t stripe = 0; stripe < stripeMaps.size(); ++stripe) {
    const auto keyBase = static_cast<int64_t>(stripe * kRowsPerStripe);
    batches.push_back(vectorMaker_->rowVector(
        {"key", "features"},
        {vectorMaker_->flatVector<int64_t>(
             kRowsPerStripe, [&](auto row) { return keyBase + row; }),
         vectorMaker_->mapVector<StringView, int64_t>(stripeMaps[stripe])}));
    allMaps.insert(
        allMaps.end(), stripeMaps[stripe].begin(), stripeMaps[stripe].end());
  }
  writeData(batches, {"key"}, {{"features", {}}}, /*stripeSize=*/1);
  const auto maps = vectorMaker_->mapVector<StringView, int64_t>(allMaps);

  // Requests the keys out of order, and "c", which the file lacks.
  std::vector<Subfield> subfields;
  subfields.emplace_back("features[\"c\"]");
  subfields.emplace_back("features[\"b\"]");
  subfields.emplace_back("features[\"a\"]");
  auto mapProjector = createProjector(subfields);
  dwio::common::ReaderOptions readerOptions(leafPool_.get());
  configureReaderOptions(
      readerOptions,
      /*setDataIoStats=*/true,
      /*setMetadataIoStats=*/true,
      /*setIndexIoStats=*/true,
      /*cacheData=*/false,
      /*verifyStreamChecksums=*/false);
  ensureTabletReaderCache();
  auto structProjector = NimbleIndexProjector::create(
      *tabletReaderCache_,
      makeFileHandle(),
      subfields,
      /*readFlatMapFieldAsStruct=*/{"features"},
      /*blockCache=*/nullptr,
      readerOptions);
  // Rows 1 to 5 span the first two stripes, and rows 7 to 10 the last two.
  const auto request = index::IndexLookup::LookupRequest::rangeScan(
      {makeRangeLookup(rowType, {"key"}, 1, 6),
       makeRangeLookup(rowType, {"key"}, 7, 11)});
  // The first row and the number of rows of each request.
  const std::array<std::pair<vector_size_t, vector_size_t>, 2> requestRows{
      {{1, 5}, {7, 4}}};
  // Returns the structs of 'size' maps from row 'offset': the value of each
  // key, or null where a map lacks the key, and null for a null map.
  const auto makeStructs = [&](vector_size_t offset, vector_size_t size) {
    std::vector<VectorPtr> fields;
    for (const auto* key : {"a", "b"}) {
      std::vector<std::optional<int64_t>> values(size);
      for (vector_size_t row = 0; row < size; ++row) {
        const auto& map = allMaps[offset + row];
        if (!map.has_value()) {
          continue;
        }
        for (const auto& [mapKey, value] : map.value()) {
          if (mapKey == StringView(key)) {
            values[row] = value;
          }
        }
      }
      fields.push_back(vectorMaker_->flatVectorNullable<int64_t>(values));
    }
    fields.push_back(vectorMaker_->flatVectorNullable<int64_t>(
        std::vector<std::optional<int64_t>>(size)));
    auto structs = vectorMaker_->rowVector({"a", "b", "c"}, fields);
    for (vector_size_t row = 0; row < size; ++row) {
      if (!allMaps[offset + row].has_value()) {
        structs->setNull(row, true);
      }
    }
    return structs;
  };
  const auto structType =
      ROW("features", ROW({"a", "b", "c"}, BIGINT()))->toString();
  const auto mapType = ROW("features", MAP(VARCHAR(), BIGINT()))->toString();

  // Reads with the struct projector again after the map projector, which
  // reuses the struct projector's stream reader.
  for (const bool asStruct : {true, false, true}) {
    SCOPED_TRACE(fmt::format("asStruct={}", asStruct));
    auto& projector = asStruct ? *structProjector : *mapProjector;

    const auto result = projectRows(projector, *request, {});

    EXPECT_EQ(
        result.values->type()->toString(), asStruct ? structType : mapType);
    ASSERT_EQ(result.responses.size(), requestRows.size());
    for (size_t i = 0; i < requestRows.size(); ++i) {
      SCOPED_TRACE(fmt::format("request={}", i));
      const auto [offset, size] = requestRows[i];
      const auto& response = result.responses[i];
      ASSERT_EQ(response.size, size);
      velox::test::assertEqualVectors(
          vectorMaker_->rowVector(
              {"features"},
              {asStruct ? VectorPtr{makeStructs(offset, size)}
                        : maps->slice(offset, size)}),
          result.values->slice(response.offset, response.size));
    }
  }
}

// Repeated reads through one projector must not accumulate retained output:
// node values reset between reads, so pool usage stays flat instead of
// growing with every call.
TEST_P(NimbleIndexProjectorTest, projectRowsReleasesRetainedNodeValues) {
  constexpr vector_size_t kNumRows{12};
  const auto rowType =
      ROW({{"key", BIGINT()}, {"features", MAP(BIGINT(), ARRAY(BIGINT()))}});
  // Two trait keys with a few events per row, the array-valued flat-map
  // shape whose nested elements accumulate without the reset.
  std::vector<int64_t> keys;
  std::vector<std::vector<int64_t>> elements;
  for (vector_size_t row = 0; row < kNumRows; ++row) {
    keys.push_back(7);
    elements.push_back({row, row + 100});
    if (row % 3 == 0) {
      keys.push_back(9);
      elements.push_back({row * 10});
    }
  }
  std::vector<velox::vector_size_t> offsets{0};
  for (vector_size_t row = 0; row < kNumRows; ++row) {
    offsets.push_back(offsets.back() + (row % 3 == 0 ? 2 : 1));
  }
  const auto features = vectorMaker_->mapVector(
      offsets,
      vectorMaker_->flatVector<int64_t>(keys),
      vectorMaker_->arrayVector<int64_t>(elements));
  const auto batch = vectorMaker_->rowVector(
      {"key", "features"},
      {vectorMaker_->flatVector<int64_t>(
           kNumRows, [](auto row) { return static_cast<int64_t>(row); }),
       features});
  std::vector<Subfield> subfields;
  subfields.emplace_back("features[7]");
  subfields.emplace_back("features[9]");
  const auto expected =
      vectorMaker_->rowVector({"features"}, {features->slice(2, 8)});
  writeData(
      {batch},
      {"key"},
      {{"features", {}}},
      /*stripeSize=*/1 << 20);
  auto projector = createProjector(subfields);
  const auto request = index::IndexLookup::LookupRequest::rangeScan(
      {makeRangeLookup(rowType, {"key"}, 2, 10)});
  const auto first = projectRows(*projector, *request, {});
  ASSERT_EQ(first.responses.size(), 1);
  velox::test::assertEqualVectors(
      expected,
      first.values->slice(first.responses[0].offset, first.responses[0].size));
  const auto bytesAfterFirst = leafPool_->usedBytes();
  constexpr int kRepeatReads{8};
  for (int read = 0; read < kRepeatReads; ++read) {
    const auto repeated = projectRows(*projector, *request, {});
    ASSERT_EQ(repeated.responses.size(), 1);
    velox::test::assertEqualVectors(
        expected,
        repeated.values->slice(
            repeated.responses[0].offset, repeated.responses[0].size));
  }
  EXPECT_EQ(leafPool_->usedBytes(), bytesAfterFirst);
}

// Point lookups of neighboring rows return the array values of every flat map
// key in the right map entries, including null and empty arrays and keys
// missing from some rows.
TEST_P(NimbleIndexProjectorTest, projectRowsReadsFlatMapArrayValues) {
  constexpr vector_size_t kNumRows{16};
  constexpr int32_t kNumKeys{4};
  const auto rowType =
      ROW({{"key", BIGINT()}, {"features", MAP(INTEGER(), ARRAY(BIGINT()))}});
  // Key k is missing from the rows where (row + k) % 3 is 0, holds an array
  // of (row + k) % 4 values elsewhere, and is null in row 5 for key 2.
  std::vector<vector_size_t> offsets;
  std::vector<int32_t> mapKeys;
  std::vector<std::optional<std::vector<std::optional<int64_t>>>> mapValues;
  for (vector_size_t row = 0; row < kNumRows; ++row) {
    offsets.push_back(static_cast<vector_size_t>(mapKeys.size()));
    for (int32_t key = 1; key <= kNumKeys; ++key) {
      if ((row + key) % 3 == 0) {
        continue;
      }
      mapKeys.push_back(key);
      if (row == 5 && key == 2) {
        mapValues.emplace_back(std::nullopt);
        continue;
      }
      const int32_t numValues = (row + key) % 4;
      std::vector<std::optional<int64_t>> values;
      values.reserve(numValues);
      for (int32_t i = 0; i < numValues; ++i) {
        values.emplace_back(row * 100 + key * 10 + i);
      }
      mapValues.emplace_back(std::move(values));
    }
  }
  const auto features = vectorMaker_->mapVector(
      offsets,
      vectorMaker_->flatVector<int32_t>(mapKeys),
      vectorMaker_->arrayVectorNullable<int64_t>(mapValues));
  const auto batch = vectorMaker_->rowVector(
      {"key", "features"},
      {vectorMaker_->flatVector<int64_t>(
           kNumRows, [](auto row) { return static_cast<int64_t>(row); }),
       features});
  writeData({batch}, {"key"}, {{"features", {}}}, /*stripeSize=*/1 << 20);
  std::vector<Subfield> subfields;
  subfields.reserve(kNumKeys);
  for (int32_t key = 1; key <= kNumKeys; ++key) {
    subfields.emplace_back(fmt::format("features[{}]", key));
  }
  auto projector = createProjector(subfields);

  const std::vector<int64_t> pointKeys{3, 4, 5, 4, 9};
  std::vector<velox::serializer::EncodedKeyBounds> lookups;
  lookups.reserve(pointKeys.size() + 1);
  for (const auto key : pointKeys) {
    lookups.push_back(makePointLookup(rowType, {"key"}, key));
  }
  lookups.push_back(makeRangeLookup(rowType, {"key"}, 10, 14));
  const auto request =
      index::IndexLookup::LookupRequest::rangeScan(std::move(lookups));
  const auto result = projectRows(*projector, *request, {});

  const std::vector<vector_size_t> expectedRows{3, 4, 5, 4, 9, 10, 11, 12, 13};
  auto expectedFeatures = BaseVector::create(
      features->type(),
      static_cast<vector_size_t>(expectedRows.size()),
      leafPool_.get());
  for (size_t i = 0; i < expectedRows.size(); ++i) {
    expectedFeatures->copy(
        features.get(), static_cast<vector_size_t>(i), expectedRows[i], 1);
  }
  velox::test::assertEqualVectors(
      vectorMaker_->rowVector({"features"}, {expectedFeatures}), result.values);
}

TEST_P(NimbleIndexProjectorTest, preservesStreamRowCountEncoding) {
  constexpr vector_size_t kNumRows{64};
  constexpr uint32_t kRequestStart{10};
  constexpr uint32_t kRequestEnd{30};
  auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});
  auto batch = vectorMaker_->rowVector(
      {"key", "value"},
      {vectorMaker_->flatVector<int64_t>(
           kNumRows, [](auto row) { return static_cast<int64_t>(row); }),
       vectorMaker_->flatVector<int32_t>(
           kNumRows, [](auto row) { return row * 10; })});
  std::vector<Subfield> subfields;
  subfields.emplace_back("value");
  const auto expected = vectorMaker_->rowVector(
      {"value"},
      {vectorMaker_->flatVector<int32_t>(
          kRequestEnd - kRequestStart,
          [](auto row) { return (row + kRequestStart) * 10; })});

  for (const bool streamsUseVarintRowCount : {false, true}) {
    SCOPED_TRACE(
        fmt::format("streamsUseVarintRowCount={}", streamsUseVarintRowCount));
    writeData(
        {batch},
        {"key"},
        {},
        /*stripeSize=*/1 << 20,
        /*enableStreamDeduplication=*/true,
        /*compactRowCountEncoding=*/streamsUseVarintRowCount);

    for (const bool sliceStripe : {false, true}) {
      SCOPED_TRACE(fmt::format("sliceStripe={}", sliceStripe));
      auto projector = createProjector(subfields);
      const auto request = index::IndexLookup::LookupRequest::rangeScan(
          {makeRangeLookup(rowType, {"key"}, kRequestStart, kRequestEnd)});
      NimbleIndexProjector::Options options;
      options.maxOverfetchRowsRatio = sliceStripe ? 0.0 : 1.0;
      auto result = projector->projectStreams(*request, options);

      ASSERT_EQ(result.responses.size(), 1);
      ASSERT_EQ(result.responses[0].slices.size(), 1);
      const auto& slice = result.responses[0].slices[0];
      const auto header = readEmbeddedTabletChunkHeader(slice);
      EXPECT_EQ(
          header.streamEncodingUsesVarintRowCount, streamsUseVarintRowCount);
      EXPECT_EQ(
          header.rowCount,
          sliceStripe ? kRequestEnd - kRequestStart : kNumRows);
      EXPECT_EQ(
          header.rowRange,
          sliceStripe ? RowRange(0, kRequestEnd - kRequestStart)
                      : RowRange(kRequestStart, kRequestEnd));
      EXPECT_EQ(header.streamHasChunkHeader, !sliceStripe);
      expectVectorRows(deserializeProjectedSlice(*projector, slice), expected);
    }
  }
}

TEST_P(NimbleIndexProjectorTest, fuzzesFlatMapPartialStripeProjection) {
  constexpr vector_size_t kRows{256};
  constexpr int kIterations{4};
  const auto rowType =
      ROW({"key", "features", "payload"},
          {BIGINT(), MAP(VARCHAR(), BIGINT()), VARCHAR()});
  const folly::F14FastMap<std::string, std::set<std::string>> flatMapColumns = {
      {"features", {"always", "never", "sparse"}}};

  const auto seed = folly::Random::rand32();
  LOG(INFO) << "fuzzesFlatMapPartialStripeProjection seed: " << seed;
  folly::detail::DefaultGenerator random{seed};

  for (int iteration = 0; iteration < kIterations; ++iteration) {
    const auto rangeStart =
        8 + static_cast<uint32_t>(folly::Random::rand32(random) % 24);
    const std::array<RowRange, 3> requestRanges = {
        RowRange{rangeStart, rangeStart + 64},
        RowRange{rangeStart + 16, rangeStart + 96},
        RowRange{rangeStart + 80, rangeStart + 128},
    };
    SCOPED_TRACE(
        fmt::format(
            "seed={} iteration={} rangeStart={}", seed, iteration, rangeStart));

    std::vector<bool> sparsePresent(kRows);
    std::vector<bool> alwaysValueNull(kRows);
    std::vector<bool> sparseValueNull(kRows);
    for (vector_size_t row = 0; row < kRows; ++row) {
      sparsePresent[row] = folly::Random::oneIn(2, random);
      alwaysValueNull[row] = folly::Random::oneIn(5, random);
      sparseValueNull[row] = folly::Random::oneIn(4, random);
    }
    sparsePresent[rangeStart] = false;
    sparsePresent[rangeStart + 1] = true;
    alwaysValueNull[rangeStart + 2] = true;
    sparseValueNull[rangeStart + 1] = true;
    vector_size_t numEntries{kRows};
    for (const bool isPresent : sparsePresent) {
      numEntries += isPresent;
    }

    auto offsets = allocateOffsets(kRows, leafPool_.get());
    auto sizes = allocateSizes(kRows, leafPool_.get());
    auto* rawOffsets = offsets->asMutable<vector_size_t>();
    auto* rawSizes = sizes->asMutable<vector_size_t>();
    auto mapKeys = BaseVector::create<FlatVector<StringView>>(
        VARCHAR(), numEntries, leafPool_.get());
    auto mapValues = BaseVector::create<FlatVector<int64_t>>(
        BIGINT(), numEntries, leafPool_.get());
    vector_size_t entry{0};
    for (vector_size_t row = 0; row < kRows; ++row) {
      rawOffsets[row] = entry;
      rawSizes[row] = sparsePresent[row] ? 2 : 1;
      mapKeys->set(entry, StringView{"always"});
      mapValues->set(entry, row * 100);
      mapValues->setNull(entry, alwaysValueNull[row]);
      ++entry;
      if (sparsePresent[row]) {
        mapKeys->set(entry, StringView{"sparse"});
        mapValues->set(entry, row * 100 + 1);
        mapValues->setNull(entry, sparseValueNull[row]);
        ++entry;
      }
    }
    ASSERT_EQ(entry, numEntries);

    auto features = std::make_shared<MapVector>(
        leafPool_.get(),
        MAP(VARCHAR(), BIGINT()),
        nullptr,
        kRows,
        offsets,
        sizes,
        mapKeys,
        mapValues);
    VectorFuzzer fuzzer(
        {
            .vectorSize = kRows,
            .nullRatio = 0.25,
            .useRandomNullPattern = true,
            .stringLength = 256,
            .stringVariableLength = false,
        },
        leafPool_.get(),
        folly::Random::rand32(random));
    auto payload = fuzzer.fuzzFlat(VARCHAR(), kRows);
    payload->setNull(rangeStart + 3, true);
    const std::string compressiblePayload(256, 'p');
    auto* payloadValues = payload->as<FlatVector<StringView>>();
    ASSERT_NE(payloadValues, nullptr);
    for (vector_size_t row = 0; row < kRows; ++row) {
      if (!payloadValues->isNullAt(row)) {
        payloadValues->set(row, StringView{compressiblePayload});
      }
    }
    auto batch = vectorMaker_->rowVector(
        {"key", "features", "payload"},
        {vectorMaker_->flatVector<int64_t>(
             kRows, [](auto row) { return static_cast<int64_t>(row); }),
         features,
         payload});

    for (const bool skipConstantInMapStreams : {false, true}) {
      for (const bool compressChunks : {false, true}) {
        SCOPED_TRACE(
            fmt::format(
                "skipConstantInMapStreams={} compressChunks={}",
                skipConstantInMapStreams,
                compressChunks));
        const auto chunkCompressionType = compressChunks
            ? CompressionType::Zstd
            : CompressionType::Uncompressed;
        writeData(
            {batch},
            {"key"},
            flatMapColumns,
            /*stripeSize=*/1 << 20,
            /*enableStreamDeduplication=*/true,
            /*compactRowCountEncoding=*/false,
            chunkCompressionType,
            skipConstantInMapStreams);

        auto readFile =
            std::make_shared<InMemoryReadFile>(std::string_view(sinkData_));
        auto tablet = TabletReader::create(
            readFile, leafPool_.get(), makeTestTabletOptions(leafPool_.get()));
        ASSERT_EQ(tablet->stripeCount(), 1);
        const auto stripe = tablet->stripeIdentifier(0);
        BatchReader schemaReader(readFile.get(), *leafPool_);
        const auto& root = schemaReader.schema()->asRow();
        const auto& flatMap = root.childAt(1)->asFlatMap();
        const auto findFlatMapKey = [&](std::string_view key) {
          for (size_t i = 0; i < flatMap.childrenCount(); ++i) {
            if (flatMap.nameAt(i) == key) {
              return i;
            }
          }
          NIMBLE_FAIL("Missing FlatMap key {}", key);
        };
        const auto streamIsPresent = [&](uint32_t streamId) {
          return streamId < tablet->streamCount(stripe) &&
              tablet->streamSize(stripe, streamId) > 0;
        };
        EXPECT_EQ(
            streamIsPresent(
                flatMap.inMapDescriptorAt(findFlatMapKey("never")).offset()),
            false);
        EXPECT_TRUE(streamIsPresent(
            flatMap.inMapDescriptorAt(findFlatMapKey("sparse")).offset()));

        std::vector<uint32_t> streamIds(tablet->streamCount(stripe));
        std::iota(streamIds.begin(), streamIds.end(), 0);
        auto streams = tablet->load(stripe, streamIds);
        bool sawCompressedChunk{false};
        for (const auto& stream : streams) {
          if (stream == nullptr) {
            continue;
          }
          const auto streamData = stream->getStream();
          const auto* position = streamData.data();
          const auto* const end = position + streamData.size();
          while (position < end) {
            const auto chunkHeader = readChunkHeader(position);
            ASSERT_LE(chunkHeader.length, end - position);
            if (chunkHeader.compressionType == CompressionType::Zstd) {
              sawCompressedChunk = true;
            } else {
              EXPECT_EQ(
                  chunkHeader.compressionType, CompressionType::Uncompressed);
            }
            position += chunkHeader.length;
          }
          EXPECT_EQ(position, end);
        }
        EXPECT_EQ(sawCompressedChunk, compressChunks);

        std::vector<Subfield> subfields;
        subfields.emplace_back("features[\"always\"]");
        subfields.emplace_back("features[\"never\"]");
        subfields.emplace_back("features[\"sparse\"]");
        subfields.emplace_back("payload");
        auto projector = createProjector(subfields);
        std::vector<velox::serializer::EncodedKeyBounds> keyBounds;
        keyBounds.reserve(requestRanges.size());
        for (const auto& requestRange : requestRanges) {
          keyBounds.push_back(makeRangeLookup(
              rowType, {"key"}, requestRange.startRow, requestRange.endRow));
        }
        const auto request =
            index::IndexLookup::LookupRequest::rangeScan(std::move(keyBounds));
        NimbleIndexProjector::Options options;
        options.maxOverfetchRowsRatio = 0.0;
        auto result = projector->projectStreams(*request, options);

        ASSERT_EQ(result.responses.size(), requestRanges.size());
        const RowRange packRange{
            requestRanges.front().startRow, requestRanges.back().endRow};
        const folly::IOBuf* sharedBody{nullptr};
        for (size_t requestIndex = 0; requestIndex < requestRanges.size();
             ++requestIndex) {
          const auto& response = result.responses[requestIndex];
          ASSERT_EQ(response.slices.size(), 1);
          const auto& slice = response.slices[0];
          ASSERT_TRUE(slice.isChained());
          if (sharedBody == nullptr) {
            sharedBody = slice.prev();
          } else {
            EXPECT_EQ(slice.prev()->data(), sharedBody->data());
          }

          const auto header = readEmbeddedTabletChunkHeader(slice);
          EXPECT_EQ(header.rowCount, packRange.numRows());
          const RowRange expectedRowRange{
              requestRanges[requestIndex].startRow - packRange.startRow,
              requestRanges[requestIndex].endRow - packRange.startRow};
          EXPECT_EQ(header.rowRange, expectedRowRange);
          EXPECT_FALSE(header.streamHasChunkHeader);

          auto output = deserializeProjectedSlice(*projector, slice);
          ASSERT_NE(output, nullptr);
          ASSERT_EQ(output->size(), requestRanges[requestIndex].numRows());
          const auto* outputRow = output->as<RowVector>();
          ASSERT_NE(outputRow, nullptr);
          const auto* outputFeatures = outputRow->childAt(0)->as<MapVector>();
          const auto* outputPayload =
              outputRow->childAt(1)->as<FlatVector<StringView>>();
          ASSERT_NE(outputFeatures, nullptr);
          ASSERT_NE(outputPayload, nullptr);
          const auto* outputMapKeys =
              outputFeatures->mapKeys()->as<FlatVector<StringView>>();
          const auto* outputMapValues =
              outputFeatures->mapValues()->as<FlatVector<int64_t>>();
          ASSERT_NE(outputMapKeys, nullptr);
          ASSERT_NE(outputMapValues, nullptr);
          const auto* inputPayload = payload->as<FlatVector<StringView>>();
          ASSERT_NE(inputPayload, nullptr);

          for (vector_size_t outputIndex = 0; outputIndex < output->size();
               ++outputIndex) {
            const auto inputIndex = static_cast<vector_size_t>(
                requestRanges[requestIndex].startRow + outputIndex);
            SCOPED_TRACE(
                fmt::format(
                    "requestIndex={} outputIndex={} inputIndex={}",
                    requestIndex,
                    outputIndex,
                    inputIndex));
            EXPECT_EQ(
                outputPayload->isNullAt(outputIndex),
                inputPayload->isNullAt(inputIndex));
            if (!inputPayload->isNullAt(inputIndex)) {
              EXPECT_EQ(
                  outputPayload->valueAt(outputIndex),
                  inputPayload->valueAt(inputIndex));
            }

            bool sawAlways{false};
            bool sawSparse{false};
            const auto mapOffset = outputFeatures->offsetAt(outputIndex);
            const auto mapSize = outputFeatures->sizeAt(outputIndex);
            for (vector_size_t mapIndex = 0; mapIndex < mapSize; ++mapIndex) {
              const auto outputEntry = mapOffset + mapIndex;
              const auto key = outputMapKeys->valueAt(outputEntry).str();
              if (key == "always") {
                sawAlways = true;
                EXPECT_EQ(
                    outputMapValues->isNullAt(outputEntry),
                    alwaysValueNull[inputIndex]);
                if (!alwaysValueNull[inputIndex]) {
                  EXPECT_EQ(
                      outputMapValues->valueAt(outputEntry), inputIndex * 100);
                }
              } else if (key == "sparse") {
                sawSparse = true;
                EXPECT_TRUE(sparsePresent[inputIndex]);
                EXPECT_EQ(
                    outputMapValues->isNullAt(outputEntry),
                    sparseValueNull[inputIndex]);
                if (!sparseValueNull[inputIndex]) {
                  EXPECT_EQ(
                      outputMapValues->valueAt(outputEntry),
                      inputIndex * 100 + 1);
                }
              } else {
                ADD_FAILURE() << "Unexpected FlatMap key: " << key;
              }
            }
            EXPECT_TRUE(sawAlways);
            EXPECT_EQ(sawSparse, sparsePresent[inputIndex]);
          }
        }
      }
    }
  }
}

TEST_P(NimbleIndexProjectorTest, deduplicatedProjectedStreamsReadOnce) {
  auto rowType =
      ROW({"key", "dup_a", "dup_b"}, {BIGINT(), INTEGER(), INTEGER()});

  constexpr int numRows = 1'024;
  std::vector<int64_t> keys(numRows);
  std::vector<int32_t> values(numRows);
  for (int i = 0; i < numRows; ++i) {
    keys[i] = i;
    values[i] = i % 17;
  }

  auto batch = vectorMaker_->rowVector(
      {"key", "dup_a", "dup_b"},
      {vectorMaker_->flatVector<int64_t>(keys),
       vectorMaker_->flatVector<int32_t>(values),
       vectorMaker_->flatVector<int32_t>(values)});

  // Keep encoded bytes deterministic so the writer can alias these streams.
  WriterOptions writerOptions;
  writerOptions.encodingSelectionPolicyCreator =
      [encodingFactory = ManualEncodingSelectionPolicyFactory{
           {{EncodingType::FixedBitWidth, 1.0f}},
           /*compressionOptions=*/std::nullopt}](DataType dataType) {
        return encodingFactory.createPolicy(dataType);
      };
  writerOptions.clusterIndexConfig = makeClusterIndexConfig({"key"});
  writerOptions.enableStreamDeduplication = true;
  writeBatches({batch}, std::move(writerOptions));

  ASSERT_GT(countDeduplicatedStreams(), 0);

  std::vector<Subfield> subfields;
  subfields.emplace_back("dup_a");
  subfields.emplace_back("dup_b");
  auto projector = createProjector(subfields);

  auto bounds = makeRangeLookup(rowType, {"key"}, 0, numRows);
  const auto request = index::IndexLookup::LookupRequest::rangeScan({bounds});
  auto result = projector->projectStreams(*request, {});

  ASSERT_EQ(result.responses.size(), 1);
  ASSERT_EQ(result.responses[0].slices.size(), 1);
  EXPECT_EQ(projector->stats().numReadStripes, 1);
  EXPECT_EQ(dataIoStats_->read().count(), 1);
  // dup_a and dup_b carry identical data, so the source tablet aliases their
  // streams to one extent. The packed output is now deduplicated too: the body
  // holds a single physical copy that both logical streams reference via the
  // kTablet dedup trailer, so the output stays well under the ~2x size it would
  // be if each logical stream carried its own copy.
  EXPECT_LT(projector->stats().numOutputBytes, dataIoStats_->rawBytesRead() * 2)
      << "Deduplicated output must hold a single physical copy of the aliased "
         "stream, not two";

  // The duplicate streams are reported through IoStatistics when the data read
  // reaches DirectDataInput. With pinned metadata enabled, the read may be
  // served from pinned stream bodies, so duplicate read counters are not a
  // stable signal.
  if (!GetParam().pinMetadata) {
    EXPECT_GT(dataIoStats_->duplicateReadRegions(), 0u)
        << "dup_a and dup_b should be detected as duplicate read regions";
    EXPECT_GT(dataIoStats_->duplicateReadBytes(), 0u);
  }

  // Both aliased logical streams must still decode correctly from the single
  // shared body copy: the kTablet dedup trailer resolves both slots to the same
  // body extent.
  auto expected = vectorMaker_->rowVector(
      {"dup_a", "dup_b"},
      {vectorMaker_->flatVector<int32_t>(values),
       vectorMaker_->flatVector<int32_t>(values)});
  expectVectorRows(
      deserializeProjectedSlice(*projector, result.responses[0].slices[0]),
      expected);
}

TEST_P(NimbleIndexProjectorTest, projectedNullableDataDeserializes) {
  auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});

  constexpr int numRows = 64;
  auto batch = vectorMaker_->rowVector(
      {"key", "value"},
      {vectorMaker_->flatVector<int64_t>(
           numRows, [](auto row) { return static_cast<int64_t>(row); }),
       vectorMaker_->flatVector<int32_t>(
           numRows,
           [](auto row) { return static_cast<int32_t>(row * 10); },
           [](auto row) { return row % 5 == 0; })});

  writeData({batch}, {"key"});

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");
  auto projector = createProjector(subfields);

  auto bounds = makeRangeLookup(rowType, {"key"}, 10, 30);
  const auto request = index::IndexLookup::LookupRequest::rangeScan({bounds});
  auto result = projector->projectStreams(*request, {});

  ASSERT_EQ(result.responses.size(), 1);
  ASSERT_EQ(result.responses[0].slices.size(), 1);

  auto expected = vectorMaker_->rowVector(
      {"value"},
      {vectorMaker_->flatVector<int32_t>(
          20,
          [](auto row) { return static_cast<int32_t>((row + 10) * 10); },
          [](auto row) { return (row + 10) % 5 == 0; })});
  expectVectorRows(
      deserializeProjectedSlice(*projector, result.responses[0].slices[0]),
      expected);
}

TEST_P(NimbleIndexProjectorTest, projectedTabletTimestampsDeserialize) {
  // A timestamp keeps its sub-microsecond nanoseconds in a second stream with
  // one value per non-null row, which slicing and deserializing keep aligned
  // with the microseconds.
  constexpr vector_size_t kRowsPerBatch = 100;
  constexpr int kNumBatches = 3;
  const auto rowType = ROW({{"key", BIGINT()}, {"ts", TIMESTAMP()}});
  const auto timestampAt = [](int64_t key) {
    return Timestamp(
        key * 1'000 - 150'000,
        static_cast<uint64_t>(key) * 1'001 % 1'000'000'000);
  };
  const auto isNullAt = [](int64_t key) { return key % 3 == 0; };
  const auto makeRows = [&](int64_t firstKey, vector_size_t numRows) {
    return vectorMaker_->rowVector(
        {"key", "ts"},
        {vectorMaker_->flatVector<int64_t>(
             numRows, [&](auto row) { return firstKey + row; }),
         vectorMaker_->flatVector<Timestamp>(
             numRows,
             [&](auto row) { return timestampAt(firstKey + row); },
             [&](auto row) { return isNullAt(firstKey + row); })});
  };
  std::vector<RowVectorPtr> batches;
  batches.reserve(kNumBatches);
  for (int batch = 0; batch < kNumBatches; ++batch) {
    batches.push_back(makeRows(batch * kRowsPerBatch, kRowsPerBatch));
  }
  writeData(batches, {"key"}, /*flatMapColumns=*/{}, /*stripeSize=*/2 << 10);
  ASSERT_GT(openSinkTablet()->stripeCount(), 1);

  std::vector<Subfield> subfields;
  subfields.emplace_back("key");
  subfields.emplace_back("ts");

  // 1.0 packs whole stripes; 0.0 slices the part of each stripe a range reads.
  // Each range is its own request, since requests that share a stripe pack the
  // union of their rows in it.
  for (const double maxOverfetchRowsRatio : {1.0, 0.0}) {
    SCOPED_TRACE(
        fmt::format("maxOverfetchRowsRatio {}", maxOverfetchRowsRatio));
    NimbleIndexProjector::Options options;
    options.maxOverfetchRowsRatio = maxOverfetchRowsRatio;
    auto projector = createProjector(subfields);
    // Whole file, a range inside one stripe, one row, and a range across
    // stripes.
    for (const auto& [startKey, endKey] :
         std::vector<std::pair<int64_t, int64_t>>{
             {0, kNumBatches * kRowsPerBatch},
             {5, 37},
             {150, 151},
             {123, 260}}) {
      SCOPED_TRACE(fmt::format("keys [{}, {})", startKey, endKey));
      const auto request = index::IndexLookup::LookupRequest::rangeScan(
          {makeRangeLookup(rowType, {"key"}, startKey, endKey)});
      const auto expected =
          makeRows(startKey, static_cast<vector_size_t>(endKey - startKey));

      const auto rows = projectRows(*projector, *request, options);
      ASSERT_EQ(rows.responses.size(), 1);
      expectVectorRows(
          rows.values->slice(rows.responses[0].offset, rows.responses[0].size),
          expected);

      const auto streams = projector->projectStreams(*request, options);
      ASSERT_EQ(streams.responses.size(), 1);
      std::vector<folly::IOBuf> owned;
      std::vector<std::string_view> serializedBatches;
      owned.reserve(streams.responses[0].slices.size());
      for (const auto& slice : streams.responses[0].slices) {
        owned.push_back(coalesceChunkSlice(slice));
        serializedBatches.emplace_back(
            reinterpret_cast<const char*>(owned.back().data()),
            owned.back().length());
      }
      expectVectorRows(
          deserializeProjectedBatches(*projector, serializedBatches), expected);
    }
    EXPECT_EQ(
        projector->stats().numSlicedStripes > 0, maxOverfetchRowsRatio == 0.0);
  }
}

TEST_P(NimbleIndexProjectorTest, projectedTabletNullFlatMapsDeserialize) {
  // A flat map's in-map streams hold one value per non-null map, so slicing a
  // range of null maps leaves no keys to slice.
  constexpr vector_size_t kRowsPerBatch = 100;
  constexpr int kNumBatches = 3;
  const auto rowType =
      ROW({{"key", BIGINT()}, {"features", MAP(VARCHAR(), BIGINT())}});
  // Rows 10 to 19 of every 30 hold null maps. The others hold key "a", and key
  // "b" when even.
  const auto isNullAt = [](int64_t key) {
    return key % 30 >= 10 && key % 30 < 20;
  };
  const auto makeRows = [&](int64_t firstKey, vector_size_t numRows) {
    std::vector<std::vector<std::pair<StringView, std::optional<int64_t>>>>
        entries(numRows);
    for (vector_size_t row = 0; row < numRows; ++row) {
      const auto key = firstKey + row;
      if (isNullAt(key)) {
        continue;
      }
      entries[row].emplace_back("a", key);
      if (key % 2 == 0) {
        entries[row].emplace_back("b", key * 10);
      }
    }
    auto features = vectorMaker_->mapVector<StringView, int64_t>(entries);
    for (vector_size_t row = 0; row < numRows; ++row) {
      if (isNullAt(firstKey + row)) {
        features->setNull(row, true);
      }
    }
    return vectorMaker_->rowVector(
        {"key", "features"},
        {vectorMaker_->flatVector<int64_t>(
             numRows, [&](auto row) { return firstKey + row; }),
         features});
  };
  std::vector<RowVectorPtr> batches;
  batches.reserve(kNumBatches);
  for (int batch = 0; batch < kNumBatches; ++batch) {
    batches.push_back(makeRows(batch * kRowsPerBatch, kRowsPerBatch));
  }
  writeData(batches, {"key"}, {{"features", {}}}, /*stripeSize=*/2 << 10);
  ASSERT_GT(openSinkTablet()->stripeCount(), 1);

  std::vector<Subfield> subfields;
  subfields.emplace_back("key");
  subfields.emplace_back("features[\"a\"]");
  subfields.emplace_back("features[\"b\"]");

  // 1.0 packs whole stripes; 0.0 slices the part of each stripe a range reads.
  for (const double maxOverfetchRowsRatio : {1.0, 0.0}) {
    SCOPED_TRACE(
        fmt::format("maxOverfetchRowsRatio {}", maxOverfetchRowsRatio));
    NimbleIndexProjector::Options options;
    options.maxOverfetchRowsRatio = maxOverfetchRowsRatio;
    auto projector = createProjector(subfields);
    // One null map, a range of null maps, a range with both, and the whole
    // file.
    for (const auto& [startKey, endKey] :
         std::vector<std::pair<int64_t, int64_t>>{
             {15, 16}, {130, 140}, {5, 37}, {0, kNumBatches * kRowsPerBatch}}) {
      SCOPED_TRACE(fmt::format("keys [{}, {})", startKey, endKey));
      const auto request = index::IndexLookup::LookupRequest::rangeScan(
          {makeRangeLookup(rowType, {"key"}, startKey, endKey)});
      const auto expected =
          makeRows(startKey, static_cast<vector_size_t>(endKey - startKey));

      const auto rows = projectRows(*projector, *request, options);
      ASSERT_EQ(rows.responses.size(), 1);
      expectVectorRows(
          rows.values->slice(rows.responses[0].offset, rows.responses[0].size),
          expected);

      const auto streams = projector->projectStreams(*request, options);
      ASSERT_EQ(streams.responses.size(), 1);
      std::vector<folly::IOBuf> owned;
      std::vector<std::string_view> serializedBatches;
      owned.reserve(streams.responses[0].slices.size());
      for (const auto& slice : streams.responses[0].slices) {
        owned.push_back(coalesceChunkSlice(slice));
        serializedBatches.emplace_back(
            reinterpret_cast<const char*>(owned.back().data()),
            owned.back().length());
      }
      expectVectorRows(
          deserializeProjectedBatches(*projector, serializedBatches), expected);
    }
    EXPECT_EQ(
        projector->stats().numSlicedStripes > 0, maxOverfetchRowsRatio == 0.0);
  }
}

TEST_P(NimbleIndexProjectorTest, projectedDedupStreamsDeserialize) {
  // A column in dictionaryArrayColumns stores its arrays as ArrayWithOffsets,
  // and one in deduplicatedMapColumns stores its maps as SlidingWindowMap.
  // Both keep one copy of a run of equal values: a per-row offsets stream
  // points into the lengths of the distinct values. Every value below repeats
  // in the next row, and features holds such arrays under its flat-map keys.
  auto batch = vectorMaker_->rowVector(
      {"key", "tags", "scores", "features"},
      {
          vectorMaker_->flatVector<int64_t>({0, 1, 2, 3, 4, 5, 6, 7}),
          vectorMaker_->arrayVector<int64_t>(
              {{1, 2}, {1, 2}, {3}, {3}, {}, {}, {4, 5, 6}, {4, 5, 6}}),
          vectorMaker_->mapVector<int32_t, float>({
              {{1, 0.5f}},
              {{1, 0.5f}},
              {{2, 1.5f}, {3, 2.5f}},
              {{2, 1.5f}, {3, 2.5f}},
              {},
              {},
              {{4, 3.5f}},
              {{4, 3.5f}},
          }),
          vectorMaker_->mapVector(
              {0, 2, 4, 6, 8, 10, 12, 14},
              vectorMaker_->flatVector<int32_t>(
                  {1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2}),
              vectorMaker_->arrayVector<int64_t>({
                  {10, 11},
                  {20},
                  {10, 11},
                  {20},
                  {12},
                  {20},
                  {12},
                  {20},
                  {12},
                  {21, 22},
                  {12},
                  {21, 22},
                  {13},
                  {23},
                  {13},
                  {23},
              })),
      });
  WriterOptions options;
  options.clusterIndexConfig = makeClusterIndexConfig({"key"});
  options.clusterIndexKeyStreamLayout = GetParam().keyStreamLayout;
  options.dictionaryArrayColumns = {"tags", "features"};
  options.deduplicatedMapColumns = {"scores"};
  options.flatMapColumns.emplace("features", std::set<std::string>{});
  // Ends a stripe after every two-row batch. Each stripe numbers its distinct
  // values from 0, so the lookup below reads two stripes whose offsets must
  // not be mixed up.
  options.flushPolicyFactory = [] {
    return std::make_unique<LambdaFlushPolicy>(
        /*shouldFlush=*/[](const StripeProgress&) { return true; });
  };
  std::vector<RowVectorPtr> batches;
  for (vector_size_t row = 0; row < batch->size(); row += 2) {
    batches.push_back(
        std::dynamic_pointer_cast<RowVector>(batch->slice(row, 2)));
  }
  writeBatches(batches, std::move(options));

  std::vector<Subfield> subfields;
  subfields.emplace_back("tags");
  subfields.emplace_back("scores");
  subfields.emplace_back("features[1]");
  subfields.emplace_back("features[2]");
  auto projector = createProjector(subfields);
  const auto& projectedRow = projector->projectedNimbleType()->asRow();
  ASSERT_EQ(projectedRow.childAt(0)->kind(), Kind::ArrayWithOffsets);
  ASSERT_EQ(projectedRow.childAt(1)->kind(), Kind::SlidingWindowMap);
  ASSERT_EQ(
      projectedRow.childAt(2)->asFlatMap().childAt(0)->kind(),
      Kind::ArrayWithOffsets);

  const auto request = index::IndexLookup::LookupRequest::rangeScan(
      {makeRangeLookup(ROW({"key"}, {BIGINT()}), {"key"}, 2, 6)});
  // The stream slicer cannot slice these kinds, so every slice holds a whole
  // stripe and its header selects the requested rows.
  NimbleIndexProjector::Options projectOptions;
  projectOptions.maxOverfetchRowsRatio = 1.0;
  const auto result = projector->projectStreams(*request, projectOptions);
  ASSERT_EQ(result.responses.size(), 1);
  const auto& slices = result.responses[0].slices;
  ASSERT_EQ(slices.size(), 2);
  std::vector<folly::IOBuf> owned;
  std::vector<std::string_view> serializedBatches;
  owned.reserve(slices.size());
  for (const auto& slice : slices) {
    // The projector asks for each stripe to be decoded on its own.
    EXPECT_TRUE(readEmbeddedTabletChunkHeader(slice).requiredBarrier);
    owned.push_back(coalesceChunkSlice(slice));
    serializedBatches.emplace_back(
        reinterpret_cast<const char*>(owned.back().data()),
        owned.back().length());
  }

  const auto expected = vectorMaker_->rowVector(
      {"tags", "scores", "features"},
      {
          batch->childAt(1)->slice(2, 4),
          batch->childAt(2)->slice(2, 4),
          batch->childAt(3)->slice(2, 4),
      });
  expectVectorRows(
      deserializeProjectedBatches(*projector, serializedBatches), expected);
}

TEST_P(
    NimbleIndexProjectorTest,
    projectedSlidingWindowArrayStreamsDeserialize) {
  // A column in slidingWindowArrayColumns stores each array as a window over
  // the elements of its stripe: a per-row offsets stream holds where the
  // window starts. The rows below slide the window of the row before, and
  // features holds such arrays under its flat-map keys.
  auto batch = vectorMaker_->rowVector(
      {"key", "events", "features"},
      {
          vectorMaker_->flatVector<int64_t>({0, 1, 2, 3, 4, 5, 6, 7}),
          vectorMaker_->arrayVectorNullable<int64_t>({
              std::vector<std::optional<int64_t>>{1, 2, 3},
              std::vector<std::optional<int64_t>>{2, 3, 4},
              std::vector<std::optional<int64_t>>{3, 4},
              std::vector<std::optional<int64_t>>{3, 4, 5, 6},
              std::nullopt,
              std::vector<std::optional<int64_t>>{},
              std::vector<std::optional<int64_t>>{7, 8},
              std::vector<std::optional<int64_t>>{8, 9},
          }),
          vectorMaker_->mapVector(
              {0, 2, 4, 6, 8, 10, 12, 14},
              vectorMaker_->flatVector<int32_t>(
                  {1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2}),
              vectorMaker_->arrayVector<int64_t>({
                  {10, 11},
                  {20},
                  {11, 12},
                  {20, 21},
                  {12, 13},
                  {21},
                  {13},
                  {21, 22},
                  {14, 15},
                  {22},
                  {15, 16},
                  {22, 23},
                  {16},
                  {23},
                  {16, 17},
                  {23, 24},
              })),
      });
  WriterOptions options;
  options.clusterIndexConfig = makeClusterIndexConfig({"key"});
  options.clusterIndexKeyStreamLayout = GetParam().keyStreamLayout;
  options.slidingWindowArrayColumns = {"events", "features"};
  options.flatMapColumns.emplace("features", std::set<std::string>{});
  // Ends a stripe after every two-row batch. Each stripe numbers its elements
  // from 0, so the lookup below reads two stripes whose window starts must not
  // be mixed up.
  options.flushPolicyFactory = [] {
    return std::make_unique<LambdaFlushPolicy>(
        /*shouldFlush=*/[](const StripeProgress&) { return true; });
  };
  std::vector<RowVectorPtr> batches;
  for (vector_size_t row = 0; row < batch->size(); row += 2) {
    batches.push_back(
        std::dynamic_pointer_cast<RowVector>(batch->slice(row, 2)));
  }
  writeBatches(batches, std::move(options));

  std::vector<Subfield> subfields;
  subfields.emplace_back("events");
  subfields.emplace_back("features[1]");
  subfields.emplace_back("features[2]");
  auto projector = createProjector(subfields);
  const auto& projectedRow = projector->projectedNimbleType()->asRow();
  ASSERT_EQ(projectedRow.childAt(0)->kind(), Kind::SlidingWindowArray);
  ASSERT_EQ(
      projectedRow.childAt(1)->asFlatMap().childAt(0)->kind(),
      Kind::SlidingWindowArray);

  const auto request = index::IndexLookup::LookupRequest::rangeScan(
      {makeRangeLookup(ROW({"key"}, {BIGINT()}), {"key"}, 2, 6)});
  // The stream slicer cannot slice this kind, so every slice holds a whole
  // stripe and its header selects the requested rows.
  NimbleIndexProjector::Options projectOptions;
  projectOptions.maxOverfetchRowsRatio = 1.0;
  const auto result = projector->projectStreams(*request, projectOptions);
  ASSERT_EQ(result.responses.size(), 1);
  const auto& slices = result.responses[0].slices;
  ASSERT_EQ(slices.size(), 2);
  std::vector<folly::IOBuf> owned;
  std::vector<std::string_view> serializedBatches;
  owned.reserve(slices.size());
  for (const auto& slice : slices) {
    // The projector asks for each stripe to be decoded on its own.
    EXPECT_TRUE(readEmbeddedTabletChunkHeader(slice).requiredBarrier);
    owned.push_back(coalesceChunkSlice(slice));
    serializedBatches.emplace_back(
        reinterpret_cast<const char*>(owned.back().data()),
        owned.back().length());
  }

  const auto expected = vectorMaker_->rowVector(
      {"events", "features"},
      {
          batch->childAt(1)->slice(2, 4),
          batch->childAt(2)->slice(2, 4),
      });
  expectVectorRows(
      deserializeProjectedBatches(*projector, serializedBatches), expected);
}

TEST_P(NimbleIndexProjectorTest, projectsSlidingWindowArrayRows) {
  // Decoded lookups read SlidingWindowArray columns through StreamReader. The
  // lookups below read three stripes into one output, so the rows of each
  // stripe go after those of the stripes before it. features holds such
  // arrays under its flat-map keys, and row 4 has no key 2.
  auto batch = vectorMaker_->rowVector(
      {"key", "events", "features"},
      {
          vectorMaker_->flatVector<int64_t>({0, 1, 2, 3, 4, 5}),
          vectorMaker_->arrayVectorNullable<int64_t>({
              std::vector<std::optional<int64_t>>{1, 2, 3},
              std::vector<std::optional<int64_t>>{2, 3, 4},
              std::nullopt,
              std::vector<std::optional<int64_t>>{},
              std::vector<std::optional<int64_t>>{5, 6},
              std::vector<std::optional<int64_t>>{6, 7},
          }),
          vectorMaker_->mapVector(
              {0, 2, 4, 6, 8, 9},
              vectorMaker_->flatVector<int32_t>(
                  {1, 2, 1, 2, 1, 2, 1, 2, 1, 1, 2}),
              vectorMaker_->arrayVector<int64_t>({
                  {10, 11},
                  {20},
                  {11, 12},
                  {20, 21},
                  {12},
                  {21},
                  {12, 13},
                  {22},
                  {14},
                  {14, 15},
                  {22, 23},
              })),
      });
  WriterOptions options;
  options.clusterIndexConfig = makeClusterIndexConfig({"key"});
  options.clusterIndexKeyStreamLayout = GetParam().keyStreamLayout;
  options.slidingWindowArrayColumns = {"events", "features"};
  options.flatMapColumns.emplace("features", std::set<std::string>{});
  // Ends a stripe after every two-row batch.
  options.flushPolicyFactory = [] {
    return std::make_unique<LambdaFlushPolicy>(
        /*shouldFlush=*/[](const StripeProgress&) { return true; });
  };
  std::vector<RowVectorPtr> batches;
  for (vector_size_t row = 0; row < batch->size(); row += 2) {
    batches.push_back(
        std::dynamic_pointer_cast<RowVector>(batch->slice(row, 2)));
  }
  writeBatches(batches, std::move(options));

  std::vector<Subfield> subfields;
  subfields.emplace_back("events");
  subfields.emplace_back("features[1]");
  subfields.emplace_back("features[2]");
  auto projector = createProjector(subfields);
  const auto& projectedRow = projector->projectedNimbleType()->asRow();
  ASSERT_EQ(projectedRow.childAt(0)->kind(), Kind::SlidingWindowArray);
  ASSERT_EQ(
      projectedRow.childAt(1)->asFlatMap().childAt(0)->kind(),
      Kind::SlidingWindowArray);
  const auto keyType = ROW({"key"}, {BIGINT()});
  // Key 1 is in the first stripe, and keys 3 to 5 span the last two.
  const auto request = index::IndexLookup::LookupRequest::rangeScan({
      makePointLookup(keyType, {"key"}, 1),
      makeRangeLookup(keyType, {"key"}, 3, 6),
  });

  const auto result = projectRows(*projector, *request, {});

  const auto projected = vectorMaker_->rowVector(
      {"events", "features"}, {batch->childAt(1), batch->childAt(2)});
  auto expected = BaseVector::create(projected->type(), 4, leafPool_.get());
  expected->copy(
      projected.get(), /*targetIndex=*/0, /*sourceIndex=*/1, /*count=*/1);
  expected->copy(
      projected.get(), /*targetIndex=*/1, /*sourceIndex=*/3, /*count=*/3);
  expectVectorRows(result.values, expected);
}

TEST_P(NimbleIndexProjectorTest, projectedTabletNullBarrierFlag) {
  constexpr vector_size_t kRows = 6;
  auto nestedValueType = ROW({{"score", INTEGER()}});
  auto nestedRowType = ROW({
      {"key", BIGINT()},
      {"id", BIGINT()},
      {"profile", nestedValueType},
      {"nullable_score", INTEGER()},
  });

  auto makeNestedBatch = [&](bool hasRowNulls) {
    auto ids = vectorMaker_->flatVector<int64_t>(
        kRows, [](auto row) { return static_cast<int64_t>(row); });
    auto profile = std::make_shared<RowVector>(
        leafPool_.get(),
        nestedValueType,
        nullptr,
        kRows,
        std::vector<VectorPtr>{vectorMaker_->flatVector<int32_t>(
            kRows, [](auto row) { return static_cast<int32_t>(row * 10); })});
    if (hasRowNulls) {
      profile->setNull(2, true);
    }

    auto nullableScore = vectorMaker_->flatVector<int32_t>(
        kRows,
        [](auto row) { return static_cast<int32_t>(1000 + row); },
        [](auto row) { return row == 4; });

    return vectorMaker_->rowVector(
        {"key", "id", "profile", "nullable_score"},
        {vectorMaker_->flatVector<int64_t>(
             kRows, [](auto row) { return static_cast<int64_t>(row); }),
         ids,
         profile,
         nullableScore});
  };

  auto flatMapRowType =
      ROW({{"key", BIGINT()}, {"features", MAP(VARCHAR(), DOUBLE())}});
  auto makeFlatMapBatch = [&](bool hasValueNulls, bool hasFlatMapNulls) {
    auto offsets = allocateOffsets(kRows, leafPool_.get());
    auto sizes = allocateSizes(kRows, leafPool_.get());
    auto* rawOffsets = offsets->asMutable<vector_size_t>();
    auto* rawSizes = sizes->asMutable<vector_size_t>();
    for (vector_size_t row = 0; row < kRows; ++row) {
      rawOffsets[row] = row;
      rawSizes[row] = 1;
    }
    auto featureValues = vectorMaker_->flatVector<double>(
        kRows, [](auto row) { return static_cast<double>(100 + row); });
    if (hasValueNulls) {
      featureValues->setNull(2, true);
    }
    auto features = std::make_shared<MapVector>(
        leafPool_.get(),
        MAP(VARCHAR(), DOUBLE()),
        nullptr,
        kRows,
        offsets,
        sizes,
        vectorMaker_->flatVector<StringView>(
            kRows, [](auto /*row*/) { return StringView("a"); }),
        featureValues);
    if (hasFlatMapNulls) {
      features->setNull(3, true);
    }

    return vectorMaker_->rowVector(
        {"key", "features"},
        {vectorMaker_->flatVector<int64_t>(
             kRows, [](auto row) { return static_cast<int64_t>(row); }),
         features});
  };

  auto assertBarrier =
      [&](const RowVectorPtr& batch,
          const RowTypePtr& rowType,
          std::string_view subfield,
          const folly::F14FastMap<std::string, std::set<std::string>>&
              flatMapColumns,
          bool expectedRequiredBarrier) {
        writeData(
            {batch},
            {"key"},
            flatMapColumns,
            /*stripeSize=*/1 << 20);
        std::vector<Subfield> subfields;
        subfields.emplace_back(std::string{subfield});
        auto projector = createProjector(subfields);
        auto bounds = makeRangeLookup(rowType, {"key"}, 0, kRows);
        const auto request =
            index::IndexLookup::LookupRequest::rangeScan({bounds});
        auto result = projector->projectStreams(*request, {});

        ASSERT_EQ(result.responses.size(), 1);
        ASSERT_EQ(result.responses[0].slices.size(), 1);
        EXPECT_EQ(
            readEmbeddedTabletChunkHeader(result.responses[0].slices[0])
                .requiredBarrier,
            expectedRequiredBarrier);
      };

  const auto nestedNoNulls = makeNestedBatch(false);
  const auto nestedHasNulls = makeNestedBatch(true);
  assertBarrier(nestedNoNulls, nestedRowType, "profile.score", {}, false);
  assertBarrier(nestedNoNulls, nestedRowType, "nullable_score", {}, false);
  assertBarrier(nestedHasNulls, nestedRowType, "id", {}, false);
  assertBarrier(nestedHasNulls, nestedRowType, "nullable_score", {}, false);
  assertBarrier(nestedHasNulls, nestedRowType, "profile.score", {}, true);

  const auto flatMapNoNulls = makeFlatMapBatch(false, false);
  const auto flatMapValueNulls = makeFlatMapBatch(true, false);
  const auto flatMapHasNulls = makeFlatMapBatch(false, true);
  assertBarrier(
      flatMapNoNulls,
      flatMapRowType,
      "features[\"a\"]",
      {{"features", {}}},
      false);
  assertBarrier(
      flatMapValueNulls,
      flatMapRowType,
      "features[\"a\"]",
      {{"features", {}}},
      false);
  assertBarrier(
      flatMapHasNulls,
      flatMapRowType,
      "features[\"a\"]",
      {{"features", {}}},
      true);
}

TEST_P(
    NimbleIndexProjectorTest,
    hybridFlatMapProjectionPreservesBatchBoundaries) {
  using Entry = std::pair<int32_t, std::optional<int64_t>>;
  constexpr vector_size_t kRowsPerBatch = 2;
  const auto rowType =
      ROW({{"key", BIGINT()}, {"features", MAP(INTEGER(), BIGINT())}});
  const auto makeBatch = [&](int64_t keyBase,
                             const std::vector<std::vector<Entry>>& maps) {
    return vectorMaker_->rowVector(
        {"key", "features"},
        {vectorMaker_->flatVector<int64_t>(
             kRowsPerBatch, [keyBase](auto row) { return keyBase + row; }),
         vectorMaker_->mapVector<int32_t, int64_t>(maps)});
  };

  // Key 7 is in no configured group, so the writer stores it in Default.
  const std::vector<RowVectorPtr> batches{
      makeBatch(0, {{{1, 10}, {2, 20}}, {{1, 11}, {7, 71}}}),
      makeBatch(2, {{{1, 12}, {7, 72}}, {{2, 23}}}),
  };

  Serializer serializer{
      SerializerOptions{
          .version = SerializationVersion::kSerialization,
          .hybridFlatMapColumns =
              {{"features",
                makeHybridFlatMapConfig(ScalarKind::Int32, {{"1", "2"}})}},
      },
      rowType,
      leafPool_.get()};
  index::test::TestClusterIndexMetadataWriter indexWriter{
      *leafPool_,
      {"key"},
      {SortOrder{.ascending = true}},
      /*enforceKeyOrder=*/true,
      /*noDuplicateKey=*/true};
  auto writeFile = std::make_unique<InMemoryWriteFile>(&sinkData_);
  auto* writeFilePtr = writeFile.get();
  auto tabletWriter = TabletWriter::create(
      writeFilePtr,
      *leafPool_,
      {
          .metadataFlushThreshold = 1 << 20,
          .streamDeduplicationEnabled = false,
          .stripeGroupFlushCallback =
              indexWriter.createStripeGroupFlushCallback(),
          .closeCallback = indexWriter.createCloseCallback(),
      });

  for (size_t batchIndex = 0; batchIndex < batches.size(); ++batchIndex) {
    const auto& batch = batches[batchIndex];
    const std::string serialized{
        serializer.serialize(batch, OrderedRanges::of(0, batch->size()))};
    serde::StreamDataParser parser{leafPool_.get()};
    ASSERT_EQ(parser.initialize(serialized), kRowsPerBatch);
    ASSERT_TRUE(parser.requiredBarrier());

    std::vector<std::unique_ptr<Buffer>> chunkBuffers;
    std::vector<Stream> streams;
    parser.iterateStreams([&](uint32_t streamOffset,
                              std::string_view streamData) {
      auto chunkBuffer = std::make_unique<Buffer>(*leafPool_);
      ChunkedStreamWriter chunkWriter{*chunkBuffer};
      auto content = chunkWriter.encode(streamData);
      streams.push_back(
          {.offset = streamOffset,
           .chunks = {
               {.rowCount = kRowsPerBatch, .content = std::move(content)}}});
      chunkBuffers.push_back(std::move(chunkBuffer));
    });

    std::vector<index::test::KeyChunkSpec> keyChunks;
    keyChunks.reserve(kRowsPerBatch);
    for (vector_size_t row = 0; row < kRowsPerBatch; ++row) {
      auto key = makePointLookup(
          rowType,
          {"key"},
          static_cast<int64_t>(batchIndex * kRowsPerBatch + row));
      ASSERT_TRUE(key.lowerKey.has_value());
      keyChunks.push_back({.rowCount = 1, .key = *key.lowerKey});
    }
    indexWriter.addStripe(keyChunks);
    tabletWriter->writeStripe(kRowsPerBatch, std::move(streams));
  }

  const auto schema = SchemaReader::getSchema(
      serializer.schemaBuilder().schemaNodes(), leafPool_.get());
  SchemaSerializer schemaSerializer{leafPool_.get()};
  tabletWriter->writeOptionalSection(
      std::string{kSchemaSection}, schemaSerializer.serialize(*schema));
  tabletWriter->writeOptionalSection(
      std::string{kPropertiesSection},
      FileProperties(
          /*compactRowCountEncoding=*/true,
          /*clusterIndexKeyColumnStorageOmitted=*/false,
          /*clusterIndexKeyColumnsWithOmittedStorage=*/{})
          .serialize());
  tabletWriter->close();
  writeFile->close();

  TabletReaderCache::testingReset();
  tabletReaderCache_.reset();
  keyEncoder_.reset();

  std::vector<Subfield> subfields;
  subfields.emplace_back("features[1]");
  auto projector = createProjector(subfields);
  const auto& projectedMap =
      projector->projectedNimbleType()->asRow().childAt(0)->asHybridFlatMap();
  ASSERT_EQ(projectedMap.groupCount(), 1);
  EXPECT_EQ(
      projectedMap.groupAt(0).groupKeys, (std::vector<std::string>{"1", "2"}));

  const auto request = index::IndexLookup::LookupRequest::rangeScan(
      {makeRangeLookup(rowType, {"key"}, 1, 3)});
  NimbleIndexProjector::Options options;
  options.maxOverfetchRowsRatio = 0;
  auto result = projector->projectStreams(*request, options);

  ASSERT_EQ(result.responses.size(), 1);
  ASSERT_EQ(result.responses[0].slices.size(), batches.size());
  EXPECT_EQ(projector->stats().numSlicedStripes, 0);
  std::vector<folly::IOBuf> owned;
  std::vector<std::string_view> projectedBatches;
  owned.reserve(result.responses[0].slices.size());
  projectedBatches.reserve(result.responses[0].slices.size());
  const std::array<RowRange, 2> expectedRanges{RowRange{1, 2}, RowRange{0, 1}};
  for (size_t i = 0; i < result.responses[0].slices.size(); ++i) {
    const auto& slice = result.responses[0].slices[i];
    EXPECT_TRUE(readEmbeddedTabletChunkHeader(slice).requiredBarrier);
    EXPECT_EQ(readEmbeddedRowRange(slice), expectedRanges[i]);
    owned.push_back(coalesceChunkSlice(slice));
    projectedBatches.emplace_back(
        reinterpret_cast<const char*>(owned.back().data()),
        owned.back().length());
  }

  Deserializer deserializer{
      projector->projectedNimbleType(),
      subfields,
      leafPool_.get(),
      DeserializerOptions{}};
  VectorPtr output;
  deserializer.deserialize(projectedBatches, output);
  auto expected = vectorMaker_->rowVector(
      {"features"},
      {vectorMaker_->mapVector<int32_t, int64_t>(
          std::vector<std::vector<Entry>>{{{1, 11}}, {{1, 12}}})});
  expectVectorRows(output, expected);

  // Key 42 is in no group, so the projection keeps a keyless Default group
  // whose streams map to no source stream, and Default's key 7 stays out of the
  // response. Projecting "key" keeps both stripes, which would otherwise carry
  // no projected bytes.
  {
    std::vector<Subfield> absentSubfields;
    absentSubfields.emplace_back("key");
    absentSubfields.emplace_back("features[42]");
    auto absentProjector = createProjector(absentSubfields);
    const auto& absentMap = absentProjector->projectedNimbleType()
                                ->asRow()
                                .childAt(1)
                                ->asHybridFlatMap();
    ASSERT_EQ(absentMap.groupCount(), 1);
    EXPECT_EQ(absentMap.groupAt(0).groupId, HybridFlatMap::kDefaultGroupId);
    EXPECT_TRUE(absentMap.groupAt(0).groupKeys.empty());

    auto absentResult = absentProjector->projectStreams(*request, options);
    ASSERT_EQ(absentResult.responses.size(), 1);
    ASSERT_EQ(absentResult.responses[0].slices.size(), batches.size());
    std::vector<folly::IOBuf> absentOwned;
    std::vector<std::string_view> absentBatches;
    absentOwned.reserve(absentResult.responses[0].slices.size());
    absentBatches.reserve(absentResult.responses[0].slices.size());
    for (const auto& slice : absentResult.responses[0].slices) {
      absentOwned.push_back(coalesceChunkSlice(slice));
      absentBatches.emplace_back(
          reinterpret_cast<const char*>(absentOwned.back().data()),
          absentOwned.back().length());
    }

    // Decoding without subfields reads every projected group.
    Deserializer wholeDeserializer{
        absentProjector->projectedNimbleType(),
        leafPool_.get(),
        DeserializerOptions{}};
    VectorPtr wholeOutput;
    wholeDeserializer.deserialize(absentBatches, wholeOutput);
    auto absentExpected = vectorMaker_->rowVector(
        {"key", "features"},
        {vectorMaker_->flatVector<int64_t>({1, 2}),
         vectorMaker_->mapVector<int32_t, int64_t>(
             std::vector<std::vector<Entry>>{{}, {}})});
    expectVectorRows(wholeOutput, absentExpected);
  }

  // With only the absent key projected, neither stripe has null maps, so every
  // projected stream is empty and both stripes are dropped.
  {
    std::vector<Subfield> absentOnlySubfields;
    absentOnlySubfields.emplace_back("features[42]");
    auto absentOnlyResult =
        createProjector(absentOnlySubfields)->projectStreams(*request, options);
    ASSERT_EQ(absentOnlyResult.responses.size(), 1);
    EXPECT_TRUE(absentOnlyResult.responses[0].slices.empty());
  }
}

TEST_P(
    NimbleIndexProjectorTest,
    projectedTabletMixedNullBarrierChunksPreserveNulls) {
  constexpr vector_size_t kRowsPerBatch = 5;
  auto nestedType = ROW({{"score", INTEGER()}});
  auto rowType = ROW({
      {"key", BIGINT()},
      {"nested", nestedType},
  });

  auto makeBatch = [&](int64_t keyBase,
                       int32_t valueBase,
                       std::optional<vector_size_t> nestedNullRow) {
    auto nested = std::make_shared<RowVector>(
        leafPool_.get(),
        nestedType,
        nullptr,
        kRowsPerBatch,
        std::vector<VectorPtr>{vectorMaker_->flatVector<int32_t>(
            kRowsPerBatch, [valueBase](auto row) {
              return static_cast<int32_t>(valueBase + row);
            })});
    if (nestedNullRow.has_value()) {
      nested->setNull(*nestedNullRow, true);
    }
    return vectorMaker_->rowVector(
        {"key", "nested"},
        {vectorMaker_->flatVector<int64_t>(
             kRowsPerBatch, [keyBase](auto row) { return keyBase + row; }),
         nested});
  };

  auto first = makeBatch(0, 100, std::nullopt);
  auto second = makeBatch(5, 200, 2);
  auto third = makeBatch(10, 300, std::nullopt);
  writeData({first, second, third}, {"key"}, {}, /*stripeSize=*/1);

  std::vector<Subfield> subfields;
  subfields.emplace_back("nested.score");
  auto projector = createProjector(subfields);
  auto bounds = makeRangeLookup(rowType, {"key"}, 0, 15);
  const auto request = index::IndexLookup::LookupRequest::rangeScan({bounds});
  auto result = projector->projectStreams(*request, {});

  ASSERT_EQ(result.responses.size(), 1);
  ASSERT_EQ(result.responses[0].slices.size(), 3);
  EXPECT_FALSE(readEmbeddedTabletChunkHeader(result.responses[0].slices[0])
                   .requiredBarrier);
  EXPECT_TRUE(readEmbeddedTabletChunkHeader(result.responses[0].slices[1])
                  .requiredBarrier);
  EXPECT_FALSE(readEmbeddedTabletChunkHeader(result.responses[0].slices[2])
                   .requiredBarrier);

  std::vector<folly::IOBuf> owned;
  std::vector<std::string_view> batches;
  owned.reserve(result.responses[0].slices.size());
  batches.reserve(result.responses[0].slices.size());
  for (const auto& slice : result.responses[0].slices) {
    owned.push_back(coalesceChunkSlice(slice));
    batches.emplace_back(
        reinterpret_cast<const char*>(owned.back().data()),
        owned.back().length());
  }
  auto output = deserializeProjectedBatches(*projector, batches);
  ASSERT_NE(output, nullptr);
  ASSERT_EQ(output->size(), 15);

  auto* nested = output->as<RowVector>()->childAt(0)->as<RowVector>();
  ASSERT_NE(nested, nullptr);
  auto* scores = nested->childAt(0)->as<FlatVector<int32_t>>();
  ASSERT_NE(scores, nullptr);
  for (vector_size_t row = 0; row < 15; ++row) {
    if (row == 7) {
      EXPECT_TRUE(nested->isNullAt(row));
      continue;
    }
    EXPECT_FALSE(nested->isNullAt(row));
    const auto batchBase = row < 5 ? 100 : (row < 10 ? 200 : 300);
    EXPECT_EQ(scores->valueAt(row), batchBase + row % kRowsPerBatch);
  }
}

TEST_P(
    NimbleIndexProjectorTest,
    projectedTabletUnselectedNullColumnDoesNotRequireNullBarrier) {
  constexpr vector_size_t kRows = 6;
  auto skippedType = ROW({{"score", INTEGER()}});
  auto rowType = ROW({
      {"key", BIGINT()},
      {"kept", INTEGER()},
      {"skipped", skippedType},
  });

  auto skipped = std::make_shared<RowVector>(
      leafPool_.get(),
      skippedType,
      nullptr,
      kRows,
      std::vector<VectorPtr>{vectorMaker_->flatVector<int32_t>(
          kRows, [](auto row) { return static_cast<int32_t>(100 + row); })});
  skipped->setNull(1, true);
  skipped->setNull(4, true);
  auto batch = vectorMaker_->rowVector(
      {"key", "kept", "skipped"},
      {vectorMaker_->flatVector<int64_t>(
           kRows, [](auto row) { return static_cast<int64_t>(row); }),
       vectorMaker_->flatVector<int32_t>(
           kRows, [](auto row) { return static_cast<int32_t>(10 + row); }),
       skipped});

  writeData({batch}, {"key"}, {}, /*stripeSize=*/1 << 20);

  std::vector<Subfield> subfields;
  subfields.emplace_back("kept");
  auto projector = createProjector(subfields);
  auto bounds = makeRangeLookup(rowType, {"key"}, 0, kRows);
  const auto request = index::IndexLookup::LookupRequest::rangeScan({bounds});
  auto result = projector->projectStreams(*request, {});

  ASSERT_EQ(result.responses.size(), 1);
  ASSERT_EQ(result.responses[0].slices.size(), 1);
  EXPECT_FALSE(readEmbeddedTabletChunkHeader(result.responses[0].slices[0])
                   .requiredBarrier);

  auto output =
      deserializeProjectedSlice(*projector, result.responses[0].slices[0]);
  ASSERT_EQ(output->size(), kRows);
  auto* kept = output->as<RowVector>()->childAt(0)->as<FlatVector<int32_t>>();
  ASSERT_NE(kept, nullptr);
  for (vector_size_t row = 0; row < kRows; ++row) {
    EXPECT_FALSE(kept->isNullAt(row));
    EXPECT_EQ(kept->valueAt(row), 10 + row);
  }
}

TEST_P(NimbleIndexProjectorTest, projectedComplexNullFuzzer) {
  constexpr vector_size_t kRowsPerBatch = 8;
  constexpr int kNumBatches = 4;
  constexpr vector_size_t kRows = kRowsPerBatch * kNumBatches;
  constexpr int kIterations = 8;
  constexpr vector_size_t kEntriesPerMapRow = 2;

  auto rowType = ROW({
      {"key", BIGINT()},
      {"profile",
       ROW({
           {"score", INTEGER()},
           {"details",
            ROW({
                {"rank", BIGINT()},
                {"quality", DOUBLE()},
            })},
       })},
      {"activity",
       ROW({
           {"clicks", INTEGER()},
           {"label", VARCHAR()},
           {"inner",
            ROW({
                {"flag", BOOLEAN()},
                {"weight", DOUBLE()},
            })},
       })},
      {"attrs", MAP(VARCHAR(), DOUBLE())},
      {"flatAttrs", MAP(VARCHAR(), DOUBLE())},
  });

  struct RowLeafPath {
    std::string path;
    std::vector<std::string_view> names;
  };
  struct FlatMapLeafPath {
    std::string path;
    std::string_view key;
  };

  const std::vector<RowLeafPath> rowLeafPaths = {
      {"profile.score", {"profile", "score"}},
      {"profile.details.rank", {"profile", "details", "rank"}},
      {"profile.details.quality", {"profile", "details", "quality"}},
      {"activity.clicks", {"activity", "clicks"}},
      {"activity.label", {"activity", "label"}},
      {"activity.inner.flag", {"activity", "inner", "flag"}},
      {"activity.inner.weight", {"activity", "inner", "weight"}},
  };
  const std::vector<FlatMapLeafPath> flatMapLeafPaths = {
      {"flatAttrs[\"a\"]", "a"},
      {"flatAttrs[\"b\"]", "b"},
  };

  auto makeFlatInputRow = [&](VectorFuzzer& fuzzer) {
    std::vector<VectorPtr> children;
    children.reserve(rowType->size());
    for (size_t child = 0; child < rowType->size(); ++child) {
      children.push_back(
          fuzzer.fuzzFlat(rowType->childAt(child), kRowsPerBatch));
    }
    return std::make_shared<RowVector>(
        leafPool_.get(), rowType, nullptr, kRowsPerBatch, std::move(children));
  };

  auto childIndex = [](const RowVector* row, std::string_view name) {
    const auto& type = row->type()->asRow();
    for (size_t i = 0; i < type.size(); ++i) {
      if (type.nameOf(i) == name) {
        return i;
      }
    }
    NIMBLE_FAIL("Missing child {}", name);
  };

  auto leafVector = [&](const RowVector* root,
                        const RowLeafPath& path) -> const BaseVector* {
    const RowVector* row = root;
    for (size_t i = 0; i + 1 < path.names.size(); ++i) {
      row = row->childAt(childIndex(row, path.names[i]))->as<RowVector>();
    }
    return row->childAt(childIndex(row, path.names.back())).get();
  };

  auto pathIsNull = [&](const RowVector* root,
                        const RowLeafPath& path,
                        vector_size_t rowIndex) {
    const RowVector* row = root;
    if (row->isNullAt(rowIndex)) {
      return true;
    }
    for (size_t i = 0; i + 1 < path.names.size(); ++i) {
      row = row->childAt(childIndex(row, path.names[i]))->as<RowVector>();
      if (row->isNullAt(rowIndex)) {
        return true;
      }
    }
    return row->childAt(childIndex(row, path.names.back()))->isNullAt(rowIndex);
  };

  auto expectLeafEqual = [&](const RowVector* expectedRoot,
                             vector_size_t expectedRow,
                             const RowVector* actualRoot,
                             vector_size_t actualRow,
                             const RowLeafPath& path) {
    const auto expectedNull = pathIsNull(expectedRoot, path, expectedRow);
    EXPECT_EQ(pathIsNull(actualRoot, path, actualRow), expectedNull)
        << "path=" << path.path << " expectedRow=" << expectedRow
        << " actualRow=" << actualRow;
    if (expectedNull) {
      return;
    }

    const auto* expected = leafVector(expectedRoot, path);
    const auto* actual = leafVector(actualRoot, path);
    switch (expected->type()->kind()) {
      case TypeKind::BOOLEAN:
        EXPECT_EQ(
            expected->as<FlatVector<bool>>()->valueAt(expectedRow),
            actual->as<FlatVector<bool>>()->valueAt(actualRow));
        break;
      case TypeKind::INTEGER:
        EXPECT_EQ(
            expected->as<FlatVector<int32_t>>()->valueAt(expectedRow),
            actual->as<FlatVector<int32_t>>()->valueAt(actualRow));
        break;
      case TypeKind::BIGINT:
        EXPECT_EQ(
            expected->as<FlatVector<int64_t>>()->valueAt(expectedRow),
            actual->as<FlatVector<int64_t>>()->valueAt(actualRow));
        break;
      case TypeKind::DOUBLE:
        EXPECT_EQ(
            expected->as<FlatVector<double>>()->valueAt(expectedRow),
            actual->as<FlatVector<double>>()->valueAt(actualRow));
        break;
      case TypeKind::VARCHAR:
        EXPECT_EQ(
            expected->as<FlatVector<StringView>>()->valueAt(expectedRow),
            actual->as<FlatVector<StringView>>()->valueAt(actualRow));
        break;
      default:
        NIMBLE_FAIL(
            "Unexpected projected type {}", expected->type()->toString());
    }
  };

  auto makeStringDoubleMap = [&](bool hasContainerNulls, double valueBase) {
    const auto numEntries = kRowsPerBatch * kEntriesPerMapRow;
    auto offsets = allocateOffsets(kRowsPerBatch, leafPool_.get());
    auto sizes = allocateSizes(kRowsPerBatch, leafPool_.get());
    auto* rawOffsets = offsets->asMutable<vector_size_t>();
    auto* rawSizes = sizes->asMutable<vector_size_t>();
    for (vector_size_t row = 0; row < kRowsPerBatch; ++row) {
      rawOffsets[row] = row * kEntriesPerMapRow;
      rawSizes[row] = kEntriesPerMapRow;
    }

    auto keys = BaseVector::create<FlatVector<StringView>>(
        VARCHAR(), numEntries, leafPool_.get());
    auto values = BaseVector::create<FlatVector<double>>(
        DOUBLE(), numEntries, leafPool_.get());
    for (vector_size_t row = 0; row < kRowsPerBatch; ++row) {
      for (vector_size_t mapIndex = 0; mapIndex < kEntriesPerMapRow;
           ++mapIndex) {
        const auto entry = row * kEntriesPerMapRow + mapIndex;
        keys->set(entry, StringView(mapIndex == 0 ? "a" : "b"));
        values->set(entry, valueBase + row * 10 + mapIndex);
      }
    }
    values->setNull(4 * kEntriesPerMapRow, true);
    auto map = std::make_shared<MapVector>(
        leafPool_.get(),
        MAP(VARCHAR(), DOUBLE()),
        nullptr,
        kRowsPerBatch,
        offsets,
        sizes,
        keys,
        values);
    if (hasContainerNulls) {
      map->setNull(5, true);
    }
    return map;
  };

  auto findStringKeyEntry =
      [&](const MapVector* map,
          vector_size_t row,
          std::string_view key) -> std::optional<vector_size_t> {
    if (map->isNullAt(row)) {
      return std::nullopt;
    }
    const auto* keys = map->mapKeys()->as<FlatVector<StringView>>();
    const auto offset = map->offsetAt(row);
    const auto size = map->sizeAt(row);
    for (vector_size_t i = 0; i < size; ++i) {
      const auto entry = offset + i;
      if (keys->valueAt(entry).str() == key) {
        return entry;
      }
    }
    return std::nullopt;
  };

  auto flatMapFieldVector =
      [&](const RowVector* root,
          const FlatMapLeafPath& path,
          vector_size_t row) -> std::pair<const BaseVector*, vector_size_t> {
    const auto* map =
        root->childAt(childIndex(root, "flatAttrs"))->as<MapVector>();
    const auto entry = findStringKeyEntry(map, row, path.key);
    NIMBLE_CHECK(entry.has_value(), "Expected FlatMap key in test data");
    return {map->mapValues().get(), *entry};
  };

  auto flatMapFieldIsNull = [&](const RowVector* root,
                                const FlatMapLeafPath& path,
                                vector_size_t row) {
    if (root->isNullAt(row)) {
      return true;
    }
    const auto* map =
        root->childAt(childIndex(root, "flatAttrs"))->as<MapVector>();
    const auto entry = findStringKeyEntry(map, row, path.key);
    if (!entry.has_value()) {
      return true;
    }
    return map->mapValues()->isNullAt(*entry);
  };

  auto expectFlatMapLeafEqual = [&](const RowVector* expectedRoot,
                                    vector_size_t expectedRow,
                                    const RowVector* actualRoot,
                                    vector_size_t actualRow,
                                    const FlatMapLeafPath& path) {
    const auto expectedNull =
        flatMapFieldIsNull(expectedRoot, path, expectedRow);
    EXPECT_EQ(flatMapFieldIsNull(actualRoot, path, actualRow), expectedNull)
        << "path=" << path.path << " expectedRow=" << expectedRow
        << " actualRow=" << actualRow;
    if (expectedNull) {
      return;
    }

    const auto [expected, expectedEntry] =
        flatMapFieldVector(expectedRoot, path, expectedRow);
    const auto [actual, actualEntry] =
        flatMapFieldVector(actualRoot, path, actualRow);
    EXPECT_EQ(
        expected->as<FlatVector<double>>()->valueAt(expectedEntry),
        actual->as<FlatVector<double>>()->valueAt(actualEntry));
  };

  auto expectRegularMapEqual = [&](const RowVector* expectedRoot,
                                   vector_size_t expectedRow,
                                   const RowVector* actualRoot,
                                   vector_size_t actualRow) {
    const auto* expectedMap =
        expectedRoot->childAt(childIndex(expectedRoot, "attrs"))
            ->as<MapVector>();
    const auto* actualMap =
        actualRoot->childAt(childIndex(actualRoot, "attrs"))->as<MapVector>();
    const auto expectedNull = expectedRoot->isNullAt(expectedRow) ||
        expectedMap->isNullAt(expectedRow);
    const auto actualNull =
        actualRoot->isNullAt(actualRow) || actualMap->isNullAt(actualRow);
    EXPECT_EQ(actualNull, expectedNull)
        << "expectedRow=" << expectedRow << " actualRow=" << actualRow;
    if (expectedNull) {
      return;
    }
    EXPECT_TRUE(actualMap->equalValueAt(expectedMap, actualRow, expectedRow))
        << "expectedRow=" << expectedRow << " actualRow=" << actualRow;
  };

  const auto seed = folly::Random::rand32();
  LOG(INFO) << "projectedComplexNullFuzzer seed: " << seed;
  folly::detail::DefaultGenerator rng{seed};

  for (int iteration = 0; iteration < kIterations; ++iteration) {
    SCOPED_TRACE(fmt::format("iteration {}", iteration));

    std::vector<size_t> selectedRowIndices;
    auto addRowIndex = [&](size_t index) {
      for (const auto selected : selectedRowIndices) {
        if (selected == index) {
          return;
        }
      }
      selectedRowIndices.push_back(index);
    };
    addRowIndex(0);
    for (size_t i = 0; i < rowLeafPaths.size(); ++i) {
      if (folly::Random::oneIn(2, rng)) {
        addRowIndex(i);
      }
    }
    if (selectedRowIndices.empty()) {
      addRowIndex(folly::Random::rand32(rng) % rowLeafPaths.size());
    }
    bool hasTwoLevelNestedProjection = false;
    for (const auto index : selectedRowIndices) {
      hasTwoLevelNestedProjection |= rowLeafPaths[index].names.size() > 2;
    }
    if (!hasTwoLevelNestedProjection) {
      addRowIndex(1 + folly::Random::rand32(rng) % 2);
    }

    std::vector<std::string_view> selectedFlatMapKeys = {"a"};
    if (folly::Random::oneIn(2, rng)) {
      selectedFlatMapKeys.emplace_back("b");
    }

    std::vector<Subfield> subfields;
    std::vector<const RowLeafPath*> selectedRowPaths;
    std::vector<const FlatMapLeafPath*> selectedFlatMapPaths;
    subfields.emplace_back("attrs");
    for (const auto index : selectedRowIndices) {
      subfields.emplace_back(rowLeafPaths[index].path);
      selectedRowPaths.push_back(&rowLeafPaths[index]);
    }
    for (const auto& path : flatMapLeafPaths) {
      for (const auto selectedKey : selectedFlatMapKeys) {
        if (path.key == selectedKey) {
          subfields.emplace_back(path.path);
          selectedFlatMapPaths.push_back(&path);
          break;
        }
      }
    }

    std::vector<RowVectorPtr> inputs;
    inputs.reserve(kNumBatches);
    for (int batchIndex = 0; batchIndex < kNumBatches; ++batchIndex) {
      const auto hasContainerNulls = batchIndex % 2 == 1;
      VectorFuzzer fuzzer(
          {
              .vectorSize = kRowsPerBatch,
              .nullRatio = 0,
              .useRandomNullPattern = true,
              .stringLength = 12,
              .stringVariableLength = true,
              .containerLength = 3,
              .containerVariableLength = true,
              .normalizeMapKeys = true,
          },
          leafPool_.get(),
          folly::Random::rand32(rng));
      auto fuzzed = makeFlatInputRow(fuzzer);
      std::vector<VectorPtr> children;
      children.reserve(rowType->size());
      for (size_t child = 0; child < rowType->size(); ++child) {
        children.push_back(fuzzed->childAt(child));
      }
      const auto keyBase = static_cast<int64_t>(batchIndex) * kRowsPerBatch;
      children[childIndex(fuzzed.get(), "key")] =
          vectorMaker_->flatVector<int64_t>(
              kRowsPerBatch, [keyBase](auto row) { return keyBase + row; });
      children[childIndex(fuzzed.get(), "attrs")] =
          makeStringDoubleMap(hasContainerNulls, 1000 + batchIndex * 100);
      children[childIndex(fuzzed.get(), "flatAttrs")] =
          makeStringDoubleMap(hasContainerNulls, 2000 + batchIndex * 100);
      auto input = std::make_shared<RowVector>(
          leafPool_.get(),
          rowType,
          nullptr,
          kRowsPerBatch,
          std::move(children));
      auto* profile =
          input->childAt(childIndex(input.get(), "profile"))->as<RowVector>();
      profile->childAt(childIndex(profile, "score"))->setNull(1, true);
      if (hasContainerNulls) {
        auto* details =
            profile->childAt(childIndex(profile, "details"))->as<RowVector>();
        details->setNull(2, true);
        auto* activity = input->childAt(childIndex(input.get(), "activity"))
                             ->as<RowVector>();
        auto* inner =
            activity->childAt(childIndex(activity, "inner"))->as<RowVector>();
        inner->setNull(3, true);
      }
      inputs.push_back(std::move(input));
    }

    writeData(inputs, {"key"}, {{"flatAttrs", {}}}, /*stripeSize=*/1);

    auto projector = createProjector(subfields);
    auto bounds = makeRangeLookup(rowType, {"key"}, 0, kRows);
    const auto request = index::IndexLookup::LookupRequest::rangeScan({bounds});
    auto result = projector->projectStreams(*request, {});

    ASSERT_EQ(result.responses.size(), 1);
    ASSERT_EQ(result.responses[0].slices.size(), kNumBatches);
    for (int batchIndex = 0; batchIndex < kNumBatches; ++batchIndex) {
      const auto& slice = result.responses[0].slices[batchIndex];
      EXPECT_EQ(readEmbeddedRowRange(slice), RowRange(0, kRowsPerBatch));
      EXPECT_EQ(
          readEmbeddedTabletChunkHeader(slice).requiredBarrier,
          batchIndex % 2 == 1);
    }

    std::vector<folly::IOBuf> owned;
    std::vector<std::string_view> batches;
    owned.reserve(result.responses[0].slices.size());
    batches.reserve(result.responses[0].slices.size());
    for (const auto& slice : result.responses[0].slices) {
      owned.push_back(coalesceChunkSlice(slice));
      batches.emplace_back(
          reinterpret_cast<const char*>(owned.back().data()),
          owned.back().length());
    }

    const auto output = deserializeProjectedBatches(*projector, batches);
    ASSERT_NE(output, nullptr);
    ASSERT_EQ(output->size(), kRows);
    const auto* outputRow = output->as<RowVector>();
    ASSERT_NE(outputRow, nullptr);

    for (int batchIndex = 0; batchIndex < kNumBatches; ++batchIndex) {
      const auto* input = inputs[batchIndex].get();
      const auto outputOffset = batchIndex * kRowsPerBatch;
      for (vector_size_t row = 0; row < kRowsPerBatch; ++row) {
        const auto outputRowIndex = outputOffset + row;
        SCOPED_TRACE(
            fmt::format(
                "batch {} row {} outputRow {}",
                batchIndex,
                row,
                outputRowIndex));
        expectRegularMapEqual(input, row, outputRow, outputRowIndex);
        for (const auto* path : selectedRowPaths) {
          expectLeafEqual(input, row, outputRow, outputRowIndex, *path);
        }
        for (const auto* path : selectedFlatMapPaths) {
          expectFlatMapLeafEqual(input, row, outputRow, outputRowIndex, *path);
        }
      }
    }
  }
}

// Round-trips a single-batch deserialize over a key range. The Deserializer
// honors the per-batch row range at decode time (via skip+next), so the
// decoded output contains exactly `upperKey_ - lowerKey_` rows with values
// that match the source stripe's in-range subset. Used by the four
// positional range tests below (start / middle / end / full).
//
// Defined as a macro (rather than a function) so it can access the protected
// fixture members from inside the TEST_P body.
#define RUN_DESERIALIZER_RANGE_TEST(lowerKey_, upperKey_)                      \
  do {                                                                         \
    auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});               \
    const int numRows = 100;                                                   \
    std::vector<int64_t> keys(numRows);                                        \
    std::vector<int32_t> values(numRows);                                      \
    for (int i = 0; i < numRows; ++i) {                                        \
      keys[i] = i;                                                             \
      values[i] = i * 10;                                                      \
    }                                                                          \
    auto batch = vectorMaker_->rowVector(                                      \
        {"key", "value"},                                                      \
        {vectorMaker_->flatVector<int64_t>(keys),                              \
         vectorMaker_->flatVector<int32_t>(values)});                          \
    writeData({batch}, {"key"});                                               \
    std::vector<Subfield> subfields;                                           \
    subfields.emplace_back("value");                                           \
    auto projector = createProjector(subfields);                               \
    auto bounds = makeRangeLookup(rowType, {"key"}, (lowerKey_), (upperKey_)); \
    const auto request =                                                       \
        index::IndexLookup::LookupRequest::rangeScan({bounds});                \
    auto result = projector->projectStreams(*request, {});                     \
    ASSERT_EQ(result.responses[0].slices.size(), 1);                           \
    const auto expectedOffset = static_cast<size_t>(lowerKey_);                \
    const auto expectedEnd = static_cast<size_t>(upperKey_);                   \
    std::vector<int32_t> expectedValues(                                       \
        values.begin() + expectedOffset, values.begin() + expectedEnd);        \
    auto expected = vectorMaker_->rowVector(                                   \
        {"value"}, {vectorMaker_->flatVector<int32_t>(expectedValues)});       \
    expectVectorRows(                                                          \
        deserializeProjectedSlice(*projector, result.responses[0].slices[0]),  \
        expected);                                                             \
  } while (0)

TEST_P(NimbleIndexProjectorTest, deserializerRangeAtStart) {
  // Range covers the first 30 rows of a 100-row stripe: [0, 30).
  RUN_DESERIALIZER_RANGE_TEST(0, 30);
}

TEST_P(NimbleIndexProjectorTest, deserializerRangeInMiddle) {
  // Range covers a 30-row window strictly inside the stripe: [30, 60).
  RUN_DESERIALIZER_RANGE_TEST(30, 60);
}

TEST_P(NimbleIndexProjectorTest, deserializerRangeAtEnd) {
  // Range covers the last 30 rows of a 100-row stripe: [70, 100).
  RUN_DESERIALIZER_RANGE_TEST(70, 100);
}

TEST_P(NimbleIndexProjectorTest, deserializerRangeFullStripe) {
  // Range spans the entire stripe: [0, 100). Validates round-trip on a
  // full-stripe row range (boundary case where the decoded output equals
  // the source stripe verbatim).
  RUN_DESERIALIZER_RANGE_TEST(0, 100);
}

#undef RUN_DESERIALIZER_RANGE_TEST

// Barrier + windowed kTablet + caller rowRange together. The projector marks a
// slice `requiredBarrier` whenever a Row/FlatMap null stream is physically
// present, so this combination is production-shaped rather than synthetic.
TEST_P(NimbleIndexProjectorTest, deserializerRowRangeOnBarrierWindowedSlice) {
  auto nestedType = ROW({"b"}, {INTEGER()});
  auto rowType = ROW({"key", "s"}, {BIGINT(), nestedType});
  constexpr int kStripeRows = 100;
  std::vector<int64_t> keys(kStripeRows);
  std::vector<int32_t> bs(kStripeRows);
  for (int i = 0; i < kStripeRows; ++i) {
    keys[i] = i;
    bs[i] = i * 10;
  }
  auto nested = std::make_shared<RowVector>(
      leafPool_.get(),
      nestedType,
      nullptr,
      kStripeRows,
      std::vector<VectorPtr>{vectorMaker_->flatVector<int32_t>(bs)});
  // Real nulls inside the projected window make the slice a barrier.
  for (int row : {32, 41, 55}) {
    nested->setNull(row, true);
  }
  auto batch = std::make_shared<RowVector>(
      leafPool_.get(),
      rowType,
      nullptr,
      kStripeRows,
      std::vector<VectorPtr>{vectorMaker_->flatVector<int64_t>(keys), nested});
  writeData({batch}, {"key"});

  std::vector<Subfield> subfields;
  subfields.emplace_back("s");
  auto projector = createProjector(subfields);
  auto bounds = makeRangeLookup(rowType, {"key"}, kWindowStart, kWindowEnd);
  const auto request = index::IndexLookup::LookupRequest::rangeScan({bounds});
  auto result = projector->projectStreams(*request, {});
  ASSERT_EQ(result.responses[0].slices.size(), 1);
  const auto& slice = result.responses[0].slices[0];
  const auto header = readEmbeddedTabletChunkHeader(slice);
  ASSERT_EQ(header.rowRange.startRow, kWindowStart);
  ASSERT_EQ(header.rowRange.endRow, kWindowEnd);
  // Without this the test would silently cover only the ordinary path.
  ASSERT_TRUE(header.requiredBarrier);

  // Caller [0, 10) narrows the [30, 60) window to stripe rows [30, 40), which
  // spans the null at row 32. Compare against the unranged decode sliced the
  // same way, so nulls and values are both checked.
  auto full = deserializeProjectedSlice(*projector, slice);
  ASSERT_EQ(full->size(), kWindowRows);
  auto expected = full->slice(0, 10);
  expectVectorRows(
      deserializeProjectedSlice(*projector, slice, {RowRange{0, 10}}),
      expected);
}

// A caller rowRange composes with the header window instead of replacing it:
// it is relative to the window start, so it can only narrow.
TEST_P(NimbleIndexProjectorTest, deserializerRowRangeNarrowsHeaderWindow) {
  auto windowed = makeWindowedSlice();
  ASSERT_NO_FATAL_FAILURE(expectWindow(windowed));

  // [0, 10) is relative to the window, so it selects stripe rows [30, 40)
  // (values 300..390). Replacing the window would have yielded [0, 10).
  std::vector<int32_t> expectedValues(
      windowed.values.begin() + kWindowStart,
      windowed.values.begin() + kWindowStart + 10);
  auto expected = vectorMaker_->rowVector(
      {"value"}, {vectorMaker_->flatVector<int32_t>(expectedValues)});
  expectVectorRows(
      deserializeProjectedSlice(
          *windowed.projector, windowed.slice(), {RowRange{0, 10}}),
      expected);
}

// The full window is addressable; one row past it is not.
TEST_P(NimbleIndexProjectorTest, deserializerRowRangeAcceptsWholeWindow) {
  auto windowed = makeWindowedSlice();
  ASSERT_NO_FATAL_FAILURE(expectWindow(windowed));

  std::vector<int32_t> expectedValues(
      windowed.values.begin() + kWindowStart,
      windowed.values.begin() + kWindowEnd);
  auto expected = vectorMaker_->rowVector(
      {"value"}, {vectorMaker_->flatVector<int32_t>(expectedValues)});
  expectVectorRows(
      deserializeProjectedSlice(
          *windowed.projector, windowed.slice(), {RowRange{0, kWindowRows}}),
      expected);
}

// The window, not the stripe, bounds a caller rowRange. Every one of these
// fits inside the 100-row stripe, so validating against the batch rowCount
// (the pre-composition contract) would have accepted them all and silently
// returned rows outside the window the slice was scoped to.
TEST_P(NimbleIndexProjectorTest, deserializerRowRangeRejectsRangePastWindow) {
  auto windowed = makeWindowedSlice();
  ASSERT_NO_FATAL_FAILURE(expectWindow(windowed));

  const std::vector<RowRange> pastWindow{
      // One row too many, starting at the window start.
      RowRange{0, kWindowRows + 1},
      // Starts inside the window but runs past its end.
      RowRange{kWindowRows - 5, kWindowRows + 5},
      // Starts at the first row past the window.
      RowRange{kWindowRows, kWindowRows + 1},
      // Entirely beyond the window.
      RowRange{kWindowRows + 10, kWindowRows + 20},
  };
  for (const auto& range : pastWindow) {
    SCOPED_TRACE(range.toString());
    NIMBLE_ASSERT_THROW(
        deserializeProjectedSlice(
            *windowed.projector, windowed.slice(), {range}),
        "rowRange endRow exceeds the rows this batch exposes");
  }
}

TEST_P(NimbleIndexProjectorTest, deserializerMultiBatchWithRowRange) {
  // Each input batch's embedded row range is applied per-segment by the
  // Deserializer; the output is the concatenation of each batch's in-range
  // rows. Same chunk slice passed twice yields 2 × range.numRows() output
  // rows, with values[10..39] repeated.
  auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});

  const int numRows = 100;
  std::vector<int64_t> keys(numRows);
  std::vector<int32_t> values(numRows);
  for (int i = 0; i < numRows; ++i) {
    keys[i] = i;
    values[i] = i * 10;
  }
  auto batch = vectorMaker_->rowVector(
      {"key", "value"},
      {vectorMaker_->flatVector<int64_t>(keys),
       vectorMaker_->flatVector<int32_t>(values)});
  writeData({batch}, {"key"});

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");
  auto projector = createProjector(subfields);

  auto bounds = makeRangeLookup(rowType, {"key"}, 10, 40);
  const auto request = index::IndexLookup::LookupRequest::rangeScan({bounds});
  auto result = projector->projectStreams(*request, {});
  ASSERT_EQ(result.responses[0].slices.size(), 1);

  auto coalesced = result.responses[0].slices[0].cloneCoalescedAsValue();
  auto bytes = std::string_view(
      reinterpret_cast<const char*>(coalesced.data()), coalesced.length());

  DeserializerOptions deserOptions;
  Deserializer deserializer(
      projector->projectedNimbleType(), leafPool_.get(), deserOptions);

  std::vector<std::string_view> multiBatch{bytes, bytes};
  VectorPtr output;
  deserializer.deserialize(multiBatch, output);

  // Each batch's [10, 40) range is honored at decode time, so the output
  // is 2 × 30 = 60 rows — values[10..39] repeated.
  ASSERT_EQ(output->size(), 60u);
  auto* rowVec = output->as<velox::RowVector>();
  auto* valueVec = rowVec->childAt(0)->as<velox::FlatVector<int32_t>>();
  for (uint32_t i = 0; i < 30; ++i) {
    const int32_t expected = static_cast<int32_t>((10 + i) * 10);
    EXPECT_EQ(valueVec->valueAt(i), expected) << "batch=0 i=" << i;
    EXPECT_EQ(valueVec->valueAt(30 + i), expected) << "batch=1 i=" << i;
  }
}

TEST_P(NimbleIndexProjectorTest, deserializerMultiBatchMixedRanges) {
  // Multi-batch deserialize where each batch carries a different positional
  // row range: start [0, 20), middle [30, 50), end [80, 100), and full
  // [0, 100). Output is the concatenation of in-range rows from each batch,
  // preserving order.
  auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});

  const int numRows = 100;
  std::vector<int64_t> keys(numRows);
  std::vector<int32_t> values(numRows);
  for (int i = 0; i < numRows; ++i) {
    keys[i] = i;
    values[i] = i * 10;
  }
  auto batch = vectorMaker_->rowVector(
      {"key", "value"},
      {vectorMaker_->flatVector<int64_t>(keys),
       vectorMaker_->flatVector<int32_t>(values)});
  writeData({batch}, {"key"});

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");
  auto projector = createProjector(subfields);

  // One projector call with four independent range requests; each produces
  // its own chunk slice (one per request × stripe intersection).
  const auto request = index::IndexLookup::LookupRequest::rangeScan({
      makeRangeLookup(rowType, {"key"}, 0, 20),
      makeRangeLookup(rowType, {"key"}, 30, 50),
      makeRangeLookup(rowType, {"key"}, 80, 100),
      makeRangeLookup(rowType, {"key"}, 0, 100),
  });
  auto result = projector->projectStreams(*request, {});
  ASSERT_EQ(result.responses.size(), 4);

  // Coalesce each response's chunk slice into a contiguous buffer the
  // deserializer can read from. The owned IOBufs must outlive the
  // string_views below — keep them in a parallel vector.
  std::vector<folly::IOBuf> ownedSlices;
  ownedSlices.reserve(4);
  std::vector<std::string_view> batches;
  batches.reserve(4);
  for (auto& response : result.responses) {
    ASSERT_EQ(response.slices.size(), 1u);
    ownedSlices.push_back(response.slices[0].cloneCoalescedAsValue());
    batches.emplace_back(
        reinterpret_cast<const char*>(ownedSlices.back().data()),
        ownedSlices.back().length());
  }

  DeserializerOptions deserOptions;
  Deserializer deserializer(
      projector->projectedNimbleType(), leafPool_.get(), deserOptions);
  VectorPtr output;
  deserializer.deserialize(batches, output);

  // Each batch is decoded to its embedded row range at ingest, so the
  // concatenated output is 20 + 20 + 20 + 100 = 160 rows.
  ASSERT_EQ(output->size(), 160u);
  auto* rowVec = output->as<velox::RowVector>();
  auto* valueVec = rowVec->childAt(0)->as<velox::FlatVector<int32_t>>();
  // Batch 0: range [0, 20) → values[0..19] at output offset 0.
  for (uint32_t i = 0; i < 20; ++i) {
    EXPECT_EQ(valueVec->valueAt(i), static_cast<int32_t>(i * 10))
        << "batch=0 i=" << i;
  }
  // Batch 1: range [30, 50) → values[30..49] at output offset 20.
  for (uint32_t i = 0; i < 20; ++i) {
    EXPECT_EQ(valueVec->valueAt(20 + i), static_cast<int32_t>((30 + i) * 10))
        << "batch=1 i=" << i;
  }
  // Batch 2: range [80, 100) → values[80..99] at output offset 40.
  for (uint32_t i = 0; i < 20; ++i) {
    EXPECT_EQ(valueVec->valueAt(40 + i), static_cast<int32_t>((80 + i) * 10))
        << "batch=2 i=" << i;
  }
  // Batch 3: range [0, 100) → all 100 values at output offset 60.
  for (uint32_t i = 0; i < 100; ++i) {
    EXPECT_EQ(valueVec->valueAt(60 + i), static_cast<int32_t>(i * 10))
        << "batch=3 i=" << i;
  }
}

TEST_P(NimbleIndexProjectorTest, deserializerMultiBatchMixedVersions) {
  // Mix a kTablet chunk slice (projector output, narrow row range) with
  // a kLegacyCompact chunk (Serializer output, no row range) in one deserialize
  // call. Verifies the no-range branch of the per-batch loop: when
  // batchRanges[i] is nullopt, numRowsInBatch falls back to batchRows
  // (the full kLegacyCompact batch).
  auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});

  const int numRows = 100;
  std::vector<int64_t> keys(numRows);
  std::vector<int32_t> values(numRows);
  for (int i = 0; i < numRows; ++i) {
    keys[i] = i;
    values[i] = i * 10;
  }
  auto batch = vectorMaker_->rowVector(
      {"key", "value"},
      {vectorMaker_->flatVector<int64_t>(keys),
       vectorMaker_->flatVector<int32_t>(values)});
  writeData({batch}, {"key"});

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");
  auto projector = createProjector(subfields);

  // kTablet batch: range [10, 40) = 30 rows.
  auto bounds = makeRangeLookup(rowType, {"key"}, 10, 40);
  const auto request = index::IndexLookup::LookupRequest::rangeScan({bounds});
  auto result = projector->projectStreams(*request, {});
  ASSERT_EQ(result.responses[0].slices.size(), 1u);
  auto tabletOwned = result.responses[0].slices[0].cloneCoalescedAsValue();

  // kLegacyCompact batch: serialize a 5-row Row<INTEGER> vector matching the
  // projected schema. The Serializer is constructed against the same velox
  // type the Deserializer will use, so the streams encode in lockstep.
  auto projectedVeloxType =
      convertToVeloxType(*projector->projectedNimbleType());
  std::vector<int32_t> kLegacyCompactValues = {1000, 2000, 3000, 4000, 5000};
  auto kLegacyCompactRow = vectorMaker_->rowVector(
      {"value"}, {vectorMaker_->flatVector<int32_t>(kLegacyCompactValues)});
  SerializerOptions serOptions{
      .version = SerializationVersion::kSerialization,
  };
  Serializer ser{
      serOptions,
      projectedVeloxType,
      leafPool_.get(),
  };
  auto kLegacyCompactBytes = ser.serialize(
      kLegacyCompactRow,
      OrderedRanges::of(0, static_cast<uint32_t>(kLegacyCompactValues.size())));

  DeserializerOptions deserOptions;
  Deserializer deserializer(
      projector->projectedNimbleType(), leafPool_.get(), deserOptions);

  std::vector<std::string_view> batches{
      std::string_view(
          reinterpret_cast<const char*>(tabletOwned.data()),
          tabletOwned.length()),
      kLegacyCompactBytes,
  };
  VectorPtr output;
  deserializer.deserialize(batches, output);

  // kTablet batch is honored to its [10, 40) range = 30 rows; kLegacyCompact
  // batch has no rowRange and contributes its full 5 rows. Concatenation =
  // 35 rows: values[10..39] followed by kLegacyCompactValues[0..4].
  ASSERT_EQ(output->size(), 35u);
  auto* rowVec = output->as<velox::RowVector>();
  auto* valueVec = rowVec->childAt(0)->as<velox::FlatVector<int32_t>>();
  for (uint32_t i = 0; i < 30; ++i) {
    EXPECT_EQ(valueVec->valueAt(i), static_cast<int32_t>((10 + i) * 10))
        << "kTablet i=" << i;
  }
  for (uint32_t i = 0; i < 5; ++i) {
    EXPECT_EQ(valueVec->valueAt(30 + i), kLegacyCompactValues[i])
        << "kLegacyCompact i=" << i;
  }
}

TEST_P(NimbleIndexProjectorTest, stats) {
  auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});

  // Write 4 batches of 10 rows each. The flush policy flushes every batch,
  // producing exactly 4 stripes with deterministic row counts.
  const int numBatches = 4;
  const int rowsPerBatch = 10;
  const int numRows = numBatches * rowsPerBatch;
  std::vector<RowVectorPtr> batches;
  for (int b = 0; b < numBatches; ++b) {
    std::vector<int64_t> keys(rowsPerBatch);
    std::vector<int32_t> values(rowsPerBatch);
    for (int i = 0; i < rowsPerBatch; ++i) {
      keys[i] = b * rowsPerBatch + i;
      values[i] = keys[i] * 10;
    }
    batches.emplace_back(vectorMaker_->rowVector(
        {"key", "value"},
        {vectorMaker_->flatVector<int64_t>(keys),
         vectorMaker_->flatVector<int32_t>(values)}));
  }

  // Flush every batch to get exactly numBatches stripes.
  writeData(batches, {"key"}, {}, /*stripeSize=*/1);

  std::vector<Subfield> subs;
  subs.emplace_back("value");

  // Point lookup request should throw.
  {
    auto proj = createProjector(subs);
    auto bounds = makePointLookup(rowType, {"key"}, 15);
    const auto request = index::IndexLookup::LookupRequest::pointLookup(
        {bounds.lowerKey.value()});
    NIMBLE_ASSERT_USER_THROW(
        proj->projectStreams(*request, {}),
        "Projection requires a range-scan request");
  }

  // Single point lookup: key=15 is in stripe 1 (rows 10..19).
  {
    auto proj = createProjector(subs);
    auto bounds = makePointLookup(rowType, {"key"}, 15);
    const auto request = index::IndexLookup::LookupRequest::rangeScan({bounds});
    proj->projectStreams(*request, {});

    EXPECT_EQ(proj->stats().numReadStripes, 1);
    EXPECT_EQ(proj->stats().numReadRows, rowsPerBatch);
    EXPECT_EQ(proj->stats().numProjectedRows, 1);

    // Timings should be non-zero for a hit.
    EXPECT_GT(proj->stats().lookupTiming.count, 0);
    EXPECT_GT(proj->stats().lookupTiming.wallNanos, 0);
    EXPECT_GT(proj->stats().prepareTiming.wallNanos, 0);
    EXPECT_GT(proj->stats().scanTiming.wallNanos, 0);
    EXPECT_GT(proj->stats().projectionTiming.wallNanos, 0);

    // IO stats should be non-zero for a hit.
    EXPECT_GT(dataIoStats_->rawBytesRead(), 0);
    EXPECT_GT(dataIoStats_->read().count(), 0);
  }

  // Two point lookups in first and last stripes.
  {
    auto proj = createProjector(subs);
    auto bounds0 = makePointLookup(rowType, {"key"}, 0);
    auto bounds1 = makePointLookup(rowType, {"key"}, numRows - 1);
    const auto request =
        index::IndexLookup::LookupRequest::rangeScan({bounds0, bounds1});
    proj->projectStreams(*request, {});

    EXPECT_EQ(proj->stats().numReadStripes, 2);
    EXPECT_EQ(
        proj->stats().numReadRows, static_cast<uint64_t>(2 * rowsPerBatch));
    EXPECT_EQ(proj->stats().numProjectedRows, 2);

    // IO stats should reflect more data read than single lookup.
    EXPECT_GT(dataIoStats_->rawBytesRead(), 0);
  }

  // Point lookup for a missing key (beyond max) should yield zero stats.
  {
    auto proj = createProjector(subs);
    auto bounds = makePointLookup(rowType, {"key"}, numRows + 1'000);
    const auto request = index::IndexLookup::LookupRequest::rangeScan({bounds});
    proj->projectStreams(*request, {});

    EXPECT_EQ(proj->stats().numReadStripes, 0);
    EXPECT_EQ(proj->stats().numReadRows, 0);
    EXPECT_EQ(proj->stats().numProjectedRows, 0);
    EXPECT_EQ(dataIoStats_->rawBytesRead(), 0);
  }
}

DEBUG_ONLY_TEST_P(NimbleIndexProjectorTest, statsDuringProjection) {
  constexpr uint32_t kNumRows{4};
  writeResumeKeyTestData(/*rowsPerBatch=*/kNumRows, /*numBatches=*/1);
  const auto rowType = ROW({{"key", BIGINT()}, {"value", INTEGER()}});
  const bool wasEnabled = velox::common::testutil::TestValue::enabled();
  velox::common::testutil::TestValue::enable();
  auto restoreTestValue = folly::makeGuard([&] {
    if (!wasEnabled) {
      velox::common::testutil::TestValue::disable();
    }
  });

  // Without a co-load, the cluster index reads its key chunk through a
  // DirectDataInput too. One projection up front decodes it in the cached
  // tablet that every projector below shares, so the stripe load is the only
  // allocation the hook sees.
  {
    std::vector<Subfield> subfields;
    subfields.emplace_back("value");
    const auto request = index::IndexLookup::LookupRequest::rangeScan(
        {makeRangeLookup(rowType, {"key"}, 0, kNumRows)});
    createProjector(subfields)->projectStreams(*request, {});
  }

  for (const std::string_view method :
       {"projectStreams", "co_projectRows", "loadStripeStreams"}) {
    SCOPED_TRACE(method);
    std::vector<Subfield> subfields;
    subfields.emplace_back("value");
    auto projector = createProjector(subfields);
    const auto request = index::IndexLookup::LookupRequest::rangeScan(
        {makeRangeLookup(rowType, {"key"}, 0, kNumRows)});
    std::promise<void> loadStarted;
    auto loading = loadStarted.get_future();
    std::promise<void> continueLoad;
    const auto continuation = continueLoad.get_future().share();
    std::promise<void> statsStarted;
    auto readingStats = statsStarted.get_future();
    std::future<void> projectionTask;
    std::future<NimbleIndexProjector::Stats> statsTask;
    bool released{false};
    const auto release = [&] {
      if (!released) {
        released = true;
        continueLoad.set_value();
      }
    };
    auto cleanup = folly::makeGuard([&] {
      release();
      if (projectionTask.valid()) {
        projectionTask.wait();
      }
      if (statsTask.valid()) {
        statsTask.wait();
      }
    });
    SCOPED_TESTVALUE_SET(
        "facebook::nimble::DirectDataInput::allocateBuffer",
        std::function<void(uint64_t*)>([&](uint64_t*) {
          loadStarted.set_value();
          continuation.wait();
        }));
    projectionTask = std::async(std::launch::async, [&] {
      if (method == "projectStreams") {
        projector->projectStreams(*request, {});
      } else if (method == "co_projectRows") {
        folly::coro::blockingWait(projector->co_projectRows(*request, {}));
      } else {
        projector->loadStripeStreams(0, 1);
      }
    });
    ASSERT_EQ(
        loading.wait_for(std::chrono::seconds{5}), std::future_status::ready);
    statsTask = std::async(std::launch::async, [&] {
      statsStarted.set_value();
      return projector->stats();
    });
    ASSERT_EQ(
        readingStats.wait_for(std::chrono::seconds{5}),
        std::future_status::ready);
    ASSERT_EQ(
        statsTask.wait_for(std::chrono::seconds{5}), std::future_status::ready);
    const auto partialStats = statsTask.get();
    // A projection of a file that stores its key chunks in stripes co-loads
    // the stripe streams with the key streams, after picking the stripes to
    // load, which counts as preparing, and before planning them.
    const bool coLoad =
        GetParam().keyStreamLayout == index::KeyStreamLayout::kStripe &&
        method != "loadStripeStreams";
    EXPECT_EQ(partialStats.numReadStripes, 0);
    if (coLoad) {
      EXPECT_EQ(partialStats.numPlannedBytes, 0);
    } else {
      EXPECT_GT(partialStats.numPlannedBytes, 0);
    }
    EXPECT_EQ(partialStats.prepareTiming.count, 1);
    EXPECT_EQ(partialStats.scanTiming.count, 0);
    release();
    projectionTask.get();
    const auto stats = projector->stats();
    EXPECT_EQ(stats.numReadStripes, 1);
    EXPECT_EQ(stats.numReadRows, kNumRows);
    EXPECT_EQ(stats.numProjectedRows, kNumRows);
    EXPECT_EQ(stats.prepareTiming.count, coLoad ? 2 : 1);
    EXPECT_EQ(stats.scanTiming.count, 1);
    EXPECT_EQ(stats.projectionTiming.count, 1);
  }
}

TEST_P(NimbleIndexProjectorTest, localReadModeStats) {
  auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});

  constexpr int numBatches = 4;
  constexpr int rowsPerBatch = 128;
  constexpr int numRows = numBatches * rowsPerBatch;
  std::vector<RowVectorPtr> inputBatches;
  std::vector<int32_t> expectedValues(numRows);
  inputBatches.reserve(numBatches);
  for (int batch = 0; batch < numBatches; ++batch) {
    std::vector<int64_t> keys(rowsPerBatch);
    std::vector<int32_t> values(rowsPerBatch);
    for (int row = 0; row < rowsPerBatch; ++row) {
      const auto key = batch * rowsPerBatch + row;
      keys[row] = key;
      values[row] = key * 10;
      expectedValues[key] = values[row];
    }
    inputBatches.emplace_back(vectorMaker_->rowVector(
        {"key", "value"},
        {vectorMaker_->flatVector<int64_t>(keys),
         vectorMaker_->flatVector<int32_t>(values)}));
  }
  writeData(inputBatches, {"key"}, {}, /*stripeSize=*/1);

  auto tempFile = velox::common::testutil::TempFilePath::create();
  {
    velox::LocalWriteFile writeFile(
        tempFile->getPath(),
        /*shouldCreateParentDirectories=*/false,
        /*shouldThrowOnFileAlreadyExists=*/false);
    writeFile.append(sinkData_);
    writeFile.close();
  }

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");

  struct TestCase {
    const char* name;
    bool bufferIo;
    bool useIoUring;
  };
  std::vector<TestCase> testCases = {
      {"buffered", /*bufferIo=*/true, /*useIoUring=*/false},
      {"direct", /*bufferIo=*/false, /*useIoUring=*/false},
  };
  // LocalReadFile rejects a useIoUring request outright when io_uring is
  // unavailable, which is the case whenever folly was built without liburing.
  // Velox neither declares nor installs liburing, so a stock OSS build never
  // has it. The cache assertions below are expressed in terms of
  // testCases.size(), so the mode is dropped rather than skipped in the loop.
  if (velox::IoUringReader::available()) {
    testCases.push_back(
        {"directIoUring", /*bufferIo=*/false, /*useIoUring=*/true});
  }

  for (const auto& testCase : testCases) {
    SCOPED_TRACE(testCase.name);
    velox::ThreadLocalIoUringReader::testingClear();
    uint64_t numIoUringReaders{0};
    EXPECT_EQ(velox::getIoUringReaderStats(numIoUringReaders).readCalls, 0);
    EXPECT_EQ(numIoUringReaders, 0);

    auto tabletReadFile = std::make_shared<velox::LocalReadFile>(
        tempFile->getPath(),
        /*executor=*/nullptr,
        /*bufferIo=*/true,
        /*useIoUring=*/false);
    auto dataReadFile = std::make_shared<velox::LocalReadFile>(
        tempFile->getPath(),
        /*executor=*/nullptr,
        testCase.bufferIo,
        testCase.useIoUring);
    const auto fileName = dataReadFile->getName();
    dwio::common::ReaderOptions tabletReaderOptions(leafPool_.get());
    tabletReaderOptions.setFileFormat(FileFormat::NIMBLE);
    tabletReaderOptions.setLoadClusterIndex(true);
    tabletReaderOptions.setCacheData(false);
    tabletReaderOptions.setCacheMetadata(GetParam().cacheMetadata);
    tabletReaderOptions.setPinMetadata(GetParam().pinMetadata);
    tabletReaderOptions.setIOExecutor(ioExecutor_);
    ensureTabletReaderCache();
    (void)tabletReaderCache_->get(
        tabletReadFile, TabletReader::configureOptions(tabletReaderOptions));
    auto projector = createProjectorWithFileHandle(
        subfields, makeFileHandle(dataReadFile, fileName));
    const auto fileBytesBeforeProject = dataReadFile->bytesRead();

    const auto request = index::IndexLookup::LookupRequest::rangeScan(
        {makeRangeLookup(rowType, {"key"}, 0, numRows)});
    auto result = projector->projectStreams(*request, {});

    ASSERT_EQ(result.responses.size(), 1);
    ASSERT_EQ(result.responses[0].slices.size(), numBatches);
    std::vector<folly::IOBuf> ownedSlices;
    std::vector<std::string_view> serializedBatches;
    ownedSlices.reserve(numBatches);
    serializedBatches.reserve(numBatches);
    for (const auto& slice : result.responses[0].slices) {
      const auto rowRange = readEmbeddedRowRange(slice);
      EXPECT_EQ(rowRange, RowRange(0, rowsPerBatch));
      ownedSlices.push_back(slice.cloneCoalescedAsValue());
      serializedBatches.emplace_back(
          reinterpret_cast<const char*>(ownedSlices.back().data()),
          ownedSlices.back().length());
    }

    auto expected = vectorMaker_->rowVector(
        {"value"}, {vectorMaker_->flatVector<int32_t>(expectedValues)});
    expectVectorRows(
        deserializeProjectedBatches(*projector, serializedBatches), expected);

    EXPECT_EQ(projector->stats().numReadStripes, numBatches);
    EXPECT_EQ(projector->stats().numReadRows, numRows);
    EXPECT_EQ(projector->stats().numProjectedRows, numRows);
    EXPECT_GT(projector->stats().numOutputBytes, 0);

    const auto physicalBytes = dataIoStats_->read().sum();
    const auto payloadBytes = dataIoStats_->rawBytesRead();
    EXPECT_GT(dataIoStats_->read().count(), 0);
    EXPECT_GT(payloadBytes, 0);
    EXPECT_EQ(
        dataReadFile->bytesRead() - fileBytesBeforeProject, physicalBytes);
    EXPECT_EQ(dataIoStats_->rawOverreadBytes(), physicalBytes - payloadBytes);
    EXPECT_GE(physicalBytes, payloadBytes);
    uint64_t alignment{0};
    EXPECT_EQ(dataReadFile->directIo(alignment), !testCase.bufferIo);
    if (!testCase.bufferIo) {
      EXPECT_EQ(physicalBytes % alignment, 0);
      EXPECT_GE(physicalBytes, payloadBytes);
    } else {
      EXPECT_EQ(alignment, 1);
    }
    uint64_t tabletAlignment{0};
    EXPECT_FALSE(tabletReadFile->directIo(tabletAlignment));
    EXPECT_EQ(tabletAlignment, 1);

    const auto ioUringStats = velox::getIoUringReaderStats(numIoUringReaders);
    if (testCase.useIoUring) {
      EXPECT_EQ(numIoUringReaders, 1);
      EXPECT_EQ(ioUringStats.readCalls, 1);
      EXPECT_EQ(ioUringStats.regions, dataIoStats_->read().count());
      EXPECT_EQ(ioUringStats.batches, 1);
      EXPECT_EQ(ioUringStats.minRegionsPerRead, dataIoStats_->read().count());
      EXPECT_EQ(ioUringStats.maxRegionsPerRead, dataIoStats_->read().count());
      EXPECT_EQ(ioUringStats.minBatchSize, dataIoStats_->read().count());
      EXPECT_EQ(ioUringStats.maxBatchSize, dataIoStats_->read().count());
    } else {
      EXPECT_EQ(numIoUringReaders, 0);
      EXPECT_EQ(ioUringStats.readCalls, 0);
      EXPECT_EQ(ioUringStats.regions, 0);
      EXPECT_EQ(ioUringStats.batches, 0);
    }
  }
  velox::ThreadLocalIoUringReader::testingClear();
  EXPECT_EQ(tabletReaderCache_->stats().numElements, 1);
  EXPECT_EQ(tabletReaderCache_->stats().numLookups, 2 * testCases.size());
  EXPECT_EQ(tabletReaderCache_->stats().numHits, 2 * testCases.size() - 1);
}

TEST_P(NimbleIndexProjectorTest, statsToString) {
  NimbleIndexProjector::Stats stats;
  stats.numReadStripes = 3;
  stats.numLoadedStripes = 5;
  stats.numSlicedStripes = 1;
  stats.numReadRows = 1'000;
  stats.numProjectedRows = 800;
  stats.numOutputBytes = 8'192;
  stats.numPlannedBytes = 16'384;
  stats.numMaxBytesTruncations = 2;
  stats.numKeyStreamCoLoads = 4;
  stats.numReusedFlatMapKeyNodes = 6;
  stats.numFilterInputRows = 900;
  EXPECT_EQ(
      stats.toString(),
      "Stats(numReadStripes=3, numLoadedStripes=5, numSlicedStripes=1, "
      "slicedStripePct=33.33%, numReadRows=1000, numProjectedRows=800, "
      "numOutputBytes=8.00KB, numPlannedBytes=16.00KB, "
      "numMaxBytesTruncations=2, "
      "numKeyStreamCoLoads=4, numReusedFlatMapKeyNodes=6, "
      "numFilterInputRows=900, "
      "lookupTiming=[count: 0, wallTime: 0ns, cpuTime: 0ns], "
      "prepareTiming=[count: 0, wallTime: 0ns, cpuTime: 0ns], "
      "scanTiming=[count: 0, wallTime: 0ns, cpuTime: 0ns], "
      "projectionTiming=[count: 0, wallTime: 0ns, cpuTime: 0ns], "
      "filterTiming=[count: 0, wallTime: 0ns, cpuTime: 0ns])");
}

TEST_P(NimbleIndexProjectorTest, flatMapProjection) {
  // Schema: key (int64, sorted), features (MAP<VARCHAR, BIGINT> as FlatMap).
  // FlatMap keys in the file: "a", "b", "c", "d", "e".
  // Project keys in non-alphabetical order: ["d", "b", "e"] to verify that
  // projectedNimbleType() stream ordering matches the serialized data.
  auto rowType = ROW({"key", "features"}, {BIGINT(), MAP(VARCHAR(), BIGINT())});

  const int numRows = 200;
  const std::vector<std::string> mapKeys = {"a", "b", "c", "d", "e"};
  const auto numMapKeys = static_cast<vector_size_t>(mapKeys.size());

  std::vector<StringView> mapKeyViews;
  mapKeyViews.reserve(mapKeys.size());
  for (const auto& k : mapKeys) {
    mapKeyViews.emplace_back(k);
  }

  auto batch = vectorMaker_->rowVector(
      {"key", "features"},
      {vectorMaker_->flatVector<int64_t>(
           numRows, [](auto row) { return row * 10; }),
       vectorMaker_->mapVector<StringView, int64_t>(
           numRows,
           /*sizeAt*/ [&](auto /*row*/) { return numMapKeys; },
           /*keyAt*/
           [&](auto /*row*/, auto mapIndex) { return mapKeyViews[mapIndex]; },
           /*valueAt*/
           [](auto row, auto mapIndex) {
             return static_cast<int64_t>(row * 100 + mapIndex);
           })});

  writeData({batch}, {"key"}, {{"features", {}}});

  // Project keys in non-alphabetical order to exercise FlatMap sorting.
  std::vector<Subfield> subfields;
  subfields.emplace_back("features[\"d\"]");
  subfields.emplace_back("features[\"b\"]");
  subfields.emplace_back("features[\"e\"]");
  auto projector = createProjector(subfields);

  // Point lookup for key=50 (row index 5).
  auto pointBounds = makePointLookup(rowType, {"key"}, 50);
  const auto request =
      index::IndexLookup::LookupRequest::rangeScan({pointBounds});
  auto result = projector->projectStreams(*request, {});

  ASSERT_EQ(result.responses.size(), 1);
  const auto& response = result.responses[0];
  ASSERT_FALSE(response.slices.empty());

  const auto& slice = response.slices[0];
  const auto rowRange = readEmbeddedRowRange(slice);
  ASSERT_GT(rowRange.numRows(), 0);

  // Deserialize using the projector's projected nimble type which accounts
  // for FlatMap key sorting (keys sorted alphabetically: "b", "d", "e").
  auto coalesced = coalesceChunkSlice(slice);
  DeserializerOptions deserOptions;
  Deserializer deserializer(
      projector->projectedNimbleType(), leafPool_.get(), deserOptions);

  VectorPtr deserialized;
  deserializer.deserialize(
      std::string_view(
          reinterpret_cast<const char*>(coalesced.data()), coalesced.length()),
      deserialized);
  ASSERT_NE(deserialized, nullptr);

  auto* rowResult = deserialized->as<RowVector>();
  ASSERT_NE(rowResult, nullptr);
  ASSERT_EQ(rowResult->childrenSize(), 1);

  // FlatMap is deserialized as a MapVector. The Deserializer honors the
  // header's row range at decode time, so the single point-lookup row
  // lands at output index 0.
  auto* mapResult = rowResult->childAt(0)->as<MapVector>();
  ASSERT_NE(mapResult, nullptr);
  ASSERT_EQ(mapResult->size(), rowRange.numRows());

  auto* mapKeyResults = mapResult->mapKeys()->as<FlatVector<StringView>>();
  auto* mapValues = mapResult->mapValues()->as<FlatVector<int64_t>>();
  ASSERT_NE(mapKeyResults, nullptr);
  ASSERT_NE(mapValues, nullptr);

  // Collect key-value pairs at the target row.
  const auto mapOffset = mapResult->offsetAt(0);
  const auto mapSize = mapResult->sizeAt(0);

  // row=5: key=50, features[k] = 5*100 + index_of(k).
  std::map<std::string, int64_t> kvPairs;
  for (vector_size_t i = 0; i < mapSize; ++i) {
    kvPairs[std::string(mapKeyResults->valueAt(mapOffset + i))] =
        mapValues->valueAt(mapOffset + i);
  }

  // Verify projected keys: "b"(idx=1), "d"(idx=3), "e"(idx=4).
  ASSERT_EQ(kvPairs.size(), 3);
  EXPECT_EQ(kvPairs["b"], 501); // 5*100 + 1
  EXPECT_EQ(kvPairs["d"], 503); // 5*100 + 3
  EXPECT_EQ(kvPairs["e"], 504); // 5*100 + 4
}

TEST_P(NimbleIndexProjectorTest, flatMapProjectionWithNarrowRowRange) {
  // Schema: key (int64, sorted), features (MAP<VARCHAR, BIGINT> as FlatMap).
  // Range scan over keys [50, 100) — 5 rows starting at source row index 5
  // (since keys are row*10). The Deserializer honors the header's row
  // range at decode time, so the output is exactly 5 rows.
  auto rowType = ROW({"key", "features"}, {BIGINT(), MAP(VARCHAR(), BIGINT())});

  const int numRows = 200;
  const std::vector<std::string> mapKeys = {"a", "b", "c"};
  const auto numMapKeys = static_cast<vector_size_t>(mapKeys.size());

  std::vector<StringView> mapKeyViews;
  mapKeyViews.reserve(mapKeys.size());
  for (const auto& k : mapKeys) {
    mapKeyViews.emplace_back(k);
  }

  auto batch = vectorMaker_->rowVector(
      {"key", "features"},
      {vectorMaker_->flatVector<int64_t>(
           numRows, [](auto row) { return row * 10; }),
       vectorMaker_->mapVector<StringView, int64_t>(
           numRows,
           /*sizeAt*/ [&](auto /*row*/) { return numMapKeys; },
           /*keyAt*/
           [&](auto /*row*/, auto mapIndex) { return mapKeyViews[mapIndex]; },
           /*valueAt*/
           [](auto row, auto mapIndex) {
             return static_cast<int64_t>(row * 100 + mapIndex);
           })});

  writeData({batch}, {"key"}, {{"features", {}}});

  std::vector<Subfield> subfields;
  subfields.emplace_back("features[\"a\"]");
  subfields.emplace_back("features[\"c\"]");
  auto projector = createProjector(subfields);

  // Range [50, 100) → rows 5..9 (5 rows).
  auto bounds = makeRangeLookup(rowType, {"key"}, 50, 100);
  const auto request = index::IndexLookup::LookupRequest::rangeScan({bounds});
  auto result = projector->projectStreams(*request, {});
  ASSERT_EQ(result.responses.size(), 1);
  ASSERT_EQ(result.responses[0].slices.size(), 1u);

  const auto& slice = result.responses[0].slices[0];
  const auto rowRange = readEmbeddedRowRange(slice);
  ASSERT_EQ(rowRange.numRows(), 5u);

  auto coalesced = coalesceChunkSlice(slice);
  DeserializerOptions deserOptions;
  Deserializer deserializer(
      projector->projectedNimbleType(), leafPool_.get(), deserOptions);

  VectorPtr deserialized;
  deserializer.deserialize(
      std::string_view(
          reinterpret_cast<const char*>(coalesced.data()), coalesced.length()),
      deserialized);
  ASSERT_NE(deserialized, nullptr);
  ASSERT_EQ(deserialized->size(), 5u);

  auto* rowResult = deserialized->as<RowVector>();
  ASSERT_NE(rowResult, nullptr);
  auto* mapResult = rowResult->childAt(0)->as<MapVector>();
  ASSERT_NE(mapResult, nullptr);
  ASSERT_EQ(mapResult->size(), 5u);

  auto* mapKeyResults = mapResult->mapKeys()->as<FlatVector<StringView>>();
  auto* mapValues = mapResult->mapValues()->as<FlatVector<int64_t>>();
  ASSERT_NE(mapKeyResults, nullptr);
  ASSERT_NE(mapValues, nullptr);

  // Verify each output row corresponds to source rows 5..9: both projected
  // FlatMap keys "a" (idx 0) and "c" (idx 2) are present with values
  // sourceRow*100 + index.
  for (vector_size_t outRow = 0; outRow < 5; ++outRow) {
    const int64_t sourceRow = 5 + outRow;
    const auto mapOffset = mapResult->offsetAt(outRow);
    const auto mapSize = mapResult->sizeAt(outRow);
    ASSERT_EQ(mapSize, 2) << "outRow=" << outRow;
    std::map<std::string, int64_t> kv;
    for (vector_size_t k = 0; k < mapSize; ++k) {
      kv[std::string(mapKeyResults->valueAt(mapOffset + k))] =
          mapValues->valueAt(mapOffset + k);
    }
    EXPECT_EQ(kv["a"], sourceRow * 100 + 0) << "outRow=" << outRow;
    EXPECT_EQ(kv["c"], sourceRow * 100 + 2) << "outRow=" << outRow;
  }
}

TEST_P(NimbleIndexProjectorTest, flatMapProjectionWithInterleavedMissingKeys) {
  auto rowType = ROW({"key", "features"}, {BIGINT(), MAP(VARCHAR(), BIGINT())});

  auto keyOrdinal = [](std::string_view key) -> int64_t {
    if (key == "a") {
      return 1;
    }
    if (key == "b") {
      return 2;
    }
    if (key == "c") {
      return 3;
    }
    NIMBLE_FAIL("Unexpected key {}", key);
  };

  std::vector<std::vector<std::vector<std::string>>> keysByBatch{
      {{"a", "b"}, {"a"}, {"b"}, {}, {"a", "b"}},
      {{"b"}, {"b", "c"}, {"c"}, {}, {"b"}},
      {{"a", "c"}, {"a"}, {"c"}, {}, {"a", "c"}},
      {{"a", "b", "c"}, {"b"}, {"a"}, {}, {"c"}},
  };

  std::vector<RowVectorPtr> batches;
  std::vector<std::map<std::string, int64_t>> expectedRows;
  batches.reserve(keysByBatch.size());
  for (size_t batchIndex = 0; batchIndex < keysByBatch.size(); ++batchIndex) {
    const auto& keysByRow = keysByBatch[batchIndex];
    const auto numRows = static_cast<vector_size_t>(keysByRow.size());
    const auto keyBase = static_cast<int64_t>(batchIndex * keysByRow.size());

    vector_size_t numEntries = 0;
    for (const auto& rowKeys : keysByRow) {
      numEntries += static_cast<vector_size_t>(rowKeys.size());
    }

    auto featureKeys = BaseVector::create<FlatVector<StringView>>(
        VARCHAR(), numEntries, leafPool_.get());
    auto featureValues = BaseVector::create<FlatVector<int64_t>>(
        BIGINT(), numEntries, leafPool_.get());

    auto offsets = allocateOffsets(numRows, leafPool_.get());
    auto sizes = allocateSizes(numRows, leafPool_.get());
    auto* rawOffsets = offsets->asMutable<vector_size_t>();
    auto* rawSizes = sizes->asMutable<vector_size_t>();

    vector_size_t entry = 0;
    for (vector_size_t row = 0; row < numRows; ++row) {
      rawOffsets[row] = entry;
      rawSizes[row] = static_cast<vector_size_t>(keysByRow[row].size());
      const auto globalRow = keyBase + row;
      auto& expected = expectedRows.emplace_back();
      for (const auto& key : keysByRow[row]) {
        featureKeys->set(entry, StringView(key));
        const auto value = globalRow * 100 + keyOrdinal(key);
        featureValues->set(entry, value);
        expected.emplace(key, value);
        ++entry;
      }
    }

    auto features = std::make_shared<MapVector>(
        leafPool_.get(),
        MAP(VARCHAR(), BIGINT()),
        nullptr,
        numRows,
        offsets,
        sizes,
        featureKeys,
        featureValues);
    batches.emplace_back(vectorMaker_->rowVector(
        {"key", "features"},
        {vectorMaker_->flatVector<int64_t>(
             numRows, [keyBase](auto row) { return keyBase + row; }),
         features}));
  }

  writeData(batches, {"key"}, {{"features", {}}}, /*stripeSize=*/1);

  std::vector<Subfield> subfields;
  subfields.emplace_back("features[\"a\"]");
  subfields.emplace_back("features[\"b\"]");
  subfields.emplace_back("features[\"c\"]");
  auto projector = createProjector(subfields);

  auto bounds = makeRangeLookup(
      rowType, {"key"}, 0, static_cast<int64_t>(expectedRows.size()));
  const auto request = index::IndexLookup::LookupRequest::rangeScan({bounds});
  auto result = projector->projectStreams(*request, {});

  ASSERT_EQ(result.responses.size(), 1);
  ASSERT_EQ(result.responses[0].slices.size(), keysByBatch.size());

  std::vector<folly::IOBuf> owned;
  std::vector<std::string_view> serializedBatches;
  owned.reserve(result.responses[0].slices.size());
  serializedBatches.reserve(result.responses[0].slices.size());
  for (const auto& slice : result.responses[0].slices) {
    owned.push_back(coalesceChunkSlice(slice));
    serializedBatches.emplace_back(
        reinterpret_cast<const char*>(owned.back().data()),
        owned.back().length());
  }

  auto output = deserializeProjectedBatches(*projector, serializedBatches);
  ASSERT_NE(output, nullptr);
  ASSERT_EQ(output->size(), expectedRows.size());

  auto* rowResult = output->as<RowVector>();
  ASSERT_NE(rowResult, nullptr);
  auto* features = rowResult->childAt(0)->as<MapVector>();
  ASSERT_NE(features, nullptr);
  auto* featureKeys = features->mapKeys()->as<FlatVector<StringView>>();
  auto* featureValues = features->mapValues()->as<FlatVector<int64_t>>();
  ASSERT_NE(featureKeys, nullptr);
  ASSERT_NE(featureValues, nullptr);

  for (vector_size_t row = 0; row < output->size(); ++row) {
    SCOPED_TRACE(fmt::format("row {}", row));
    std::map<std::string, int64_t> actual;
    const auto offset = features->offsetAt(row);
    const auto size = features->sizeAt(row);
    for (vector_size_t i = 0; i < size; ++i) {
      const auto entry = offset + i;
      actual.emplace(
          std::string(featureKeys->valueAt(entry)),
          featureValues->valueAt(entry));
    }
    EXPECT_EQ(actual, expectedRows[row]);
  }
}

TEST_P(NimbleIndexProjectorTest, flatMapFullColumnProjection) {
  // Full FlatMap projection (no key subscripts) is not supported —
  // buildProjectedNimbleType requires explicit key selection for FlatMap.
  auto rowType = ROW({"key", "features"}, {BIGINT(), MAP(VARCHAR(), BIGINT())});

  const int numRows = 200;
  const std::vector<std::string> mapKeys = {"a", "b", "c", "d", "e"};
  const auto numMapKeys = static_cast<vector_size_t>(mapKeys.size());

  std::vector<StringView> mapKeyViews;
  mapKeyViews.reserve(mapKeys.size());
  for (const auto& k : mapKeys) {
    mapKeyViews.emplace_back(k);
  }

  auto batch = vectorMaker_->rowVector(
      {"key", "features"},
      {vectorMaker_->flatVector<int64_t>(
           numRows, [](auto row) { return row * 10; }),
       vectorMaker_->mapVector<StringView, int64_t>(
           numRows,
           /*sizeAt*/ [&](auto /*row*/) { return numMapKeys; },
           /*keyAt*/
           [&](auto /*row*/, auto mapIndex) { return mapKeyViews[mapIndex]; },
           /*valueAt*/
           [](auto row, auto mapIndex) {
             return static_cast<int64_t>(row * 100 + mapIndex);
           })});

  writeData({batch}, {"key"}, {{"features", {}}});

  // Project entire column (no key subscripts) — should fail.
  std::vector<Subfield> subfields;
  subfields.emplace_back("features");
  NIMBLE_ASSERT_THROW(
      createProjector(subfields),
      "Cannot project entire FlatMap column without key subscripts");
}

TEST_P(NimbleIndexProjectorTest, flatMapKeyProjectionSchemaComparison) {
  // Verify that buildProjectedNimbleType (nimble-type overload) produces
  // FlatMap with keys sorted alphabetically for key-level projection.
  auto rowType = ROW({"key", "features"}, {BIGINT(), MAP(VARCHAR(), BIGINT())});

  const int numRows = 200;
  const std::vector<std::string> mapKeys = {"a", "b", "c", "d", "e"};
  const auto numMapKeys = static_cast<vector_size_t>(mapKeys.size());

  std::vector<StringView> mapKeyViews;
  mapKeyViews.reserve(mapKeys.size());
  for (const auto& k : mapKeys) {
    mapKeyViews.emplace_back(k);
  }

  auto batch = vectorMaker_->rowVector(
      {"key", "features"},
      {vectorMaker_->flatVector<int64_t>(
           numRows, [](auto row) { return row * 10; }),
       vectorMaker_->mapVector<StringView, int64_t>(
           numRows,
           /*sizeAt*/ [&](auto /*row*/) { return numMapKeys; },
           /*keyAt*/
           [&](auto /*row*/, auto mapIndex) { return mapKeyViews[mapIndex]; },
           /*valueAt*/
           [](auto row, auto mapIndex) {
             return static_cast<int64_t>(row * 100 + mapIndex);
           })});

  writeData({batch}, {"key"}, {{"features", {}}});

  // Project keys in non-alphabetical order: ["d", "b"].
  std::vector<Subfield> subfields;
  subfields.emplace_back("features[\"d\"]");
  subfields.emplace_back("features[\"b\"]");
  auto projector = createProjector(subfields);

  // Projected schema should be FlatMap with keys sorted alphabetically.
  const auto& buildSchema = projector->projectedNimbleType();
  ASSERT_TRUE(buildSchema->isRow());
  ASSERT_EQ(buildSchema->asRow().childrenCount(), 1);

  const auto& buildFlatMap = buildSchema->asRow().childAt(0)->asFlatMap();
  ASSERT_EQ(buildFlatMap.childrenCount(), 2);

  // Keys should be sorted alphabetically: "b", "d".
  EXPECT_EQ(buildFlatMap.nameAt(0), "b");
  EXPECT_EQ(buildFlatMap.nameAt(1), "d");

  // Verify schema decodes the projected data correctly.
  auto pointBounds = makePointLookup(rowType, {"key"}, 50);
  const auto request =
      index::IndexLookup::LookupRequest::rangeScan({pointBounds});
  auto result = projector->projectStreams(*request, {});

  ASSERT_EQ(result.responses.size(), 1);
  ASSERT_FALSE(result.responses[0].slices.empty());

  const auto& slice = result.responses[0].slices[0];
  auto coalesced = coalesceChunkSlice(slice);
  auto data = std::string_view(
      reinterpret_cast<const char*>(coalesced.data()), coalesced.length());

  DeserializerOptions deserOptions;
  Deserializer deserializer(buildSchema, leafPool_.get(), deserOptions);
  VectorPtr output;
  deserializer.deserialize(data, output);
  ASSERT_NE(output, nullptr);
  auto* row = output->as<RowVector>();
  auto* map = row->childAt(0)->as<MapVector>();
  ASSERT_NE(map, nullptr);
  EXPECT_GE(map->size(), 1);
}

TEST_P(NimbleIndexProjectorTest, flatMapIntKeyProjection) {
  // Schema: key (int64, sorted), features (MAP<INT, BIGINT> as FlatMap).
  // Tests LongSubscript handling in resolveSubfield: "features[3]" produces
  // a LongSubscript which is converted to string key "3" for FlatMap lookup.
  auto rowType = ROW({"key", "features"}, {BIGINT(), MAP(INTEGER(), BIGINT())});

  const int numRows = 200;
  const int numMapKeys = 5;
  auto batch = vectorMaker_->rowVector(
      {"key", "features"},
      {vectorMaker_->flatVector<int64_t>(
           numRows, [](auto row) { return row * 10; }),
       vectorMaker_->mapVector<int32_t, int64_t>(
           numRows,
           /*sizeAt*/ [&](auto /*row*/) { return numMapKeys; },
           /*keyAt*/
           [](auto /*row*/, auto mapIndex) {
             return static_cast<int32_t>(mapIndex);
           },
           /*valueAt*/
           [](auto row, auto mapIndex) {
             return static_cast<int64_t>(row * 100 + mapIndex);
           })});

  writeData({batch}, {"key"}, {{"features", {}}});

  // Project integer keys in non-sorted order: [3, 1, 4].
  std::vector<Subfield> subfields;
  subfields.emplace_back("features[3]");
  subfields.emplace_back("features[1]");
  subfields.emplace_back("features[4]");
  auto projector = createProjector(subfields);

  // Point lookup for key=50 (row index 5).
  auto pointBounds = makePointLookup(rowType, {"key"}, 50);
  const auto request =
      index::IndexLookup::LookupRequest::rangeScan({pointBounds});
  auto result = projector->projectStreams(*request, {});

  ASSERT_EQ(result.responses.size(), 1);
  const auto& response = result.responses[0];
  ASSERT_FALSE(response.slices.empty());

  const auto& slice = response.slices[0];
  const auto rowRange = readEmbeddedRowRange(slice);
  ASSERT_GT(rowRange.numRows(), 0);

  // Deserialize using the projector's projected nimble type.
  auto coalesced = coalesceChunkSlice(slice);
  DeserializerOptions deserOptions;
  Deserializer deserializer(
      projector->projectedNimbleType(), leafPool_.get(), deserOptions);

  VectorPtr deserialized;
  deserializer.deserialize(
      std::string_view(
          reinterpret_cast<const char*>(coalesced.data()), coalesced.length()),
      deserialized);
  ASSERT_NE(deserialized, nullptr);

  auto* rowResult = deserialized->as<RowVector>();
  ASSERT_NE(rowResult, nullptr);
  ASSERT_EQ(rowResult->childrenSize(), 1);

  auto* mapResult = rowResult->childAt(0)->as<MapVector>();
  ASSERT_NE(mapResult, nullptr);
  // Sliced output contains exactly the point-lookup row.
  ASSERT_EQ(mapResult->size(), rowRange.numRows());

  auto* mapKeyResults = mapResult->mapKeys()->as<FlatVector<int32_t>>();
  auto* mapValues = mapResult->mapValues()->as<FlatVector<int64_t>>();
  ASSERT_NE(mapKeyResults, nullptr);
  ASSERT_NE(mapValues, nullptr);

  const auto mapOffset = mapResult->offsetAt(0);
  const auto mapSize = mapResult->sizeAt(0);

  // row=5: key=50, features[k] = 5*100 + k.
  std::map<int32_t, int64_t> kvPairs;
  for (vector_size_t i = 0; i < mapSize; ++i) {
    kvPairs[mapKeyResults->valueAt(mapOffset + i)] =
        mapValues->valueAt(mapOffset + i);
  }

  // Verify projected keys: 1, 3, 4.
  ASSERT_EQ(kvPairs.size(), 3);
  EXPECT_EQ(kvPairs[1], 501); // 5*100 + 1
  EXPECT_EQ(kvPairs[3], 503); // 5*100 + 3
  EXPECT_EQ(kvPairs[4], 504); // 5*100 + 4
}

TEST_P(NimbleIndexProjectorTest, flatMapMissingKeys) {
  // Verify that missing FlatMap keys are emitted as synthetic placeholder
  // children in the projected schema so cross-schema-version reads decode
  // missing keys as null columns instead of silently shifting offsets.
  auto rowType = ROW({"key", "features"}, {BIGINT(), MAP(VARCHAR(), BIGINT())});

  const int numRows = 200;
  const std::vector<std::string> mapKeys = {"a", "b", "c"};
  const auto numMapKeys = static_cast<vector_size_t>(mapKeys.size());

  std::vector<StringView> mapKeyViews;
  mapKeyViews.reserve(mapKeys.size());
  for (const auto& k : mapKeys) {
    mapKeyViews.emplace_back(k);
  }

  auto batch = vectorMaker_->rowVector(
      {"key", "features"},
      {vectorMaker_->flatVector<int64_t>(
           numRows, [](auto row) { return row * 10; }),
       vectorMaker_->mapVector<StringView, int64_t>(
           numRows,
           /*sizeAt*/ [&](auto /*row*/) { return numMapKeys; },
           /*keyAt*/
           [&](auto /*row*/, auto mapIndex) { return mapKeyViews[mapIndex]; },
           /*valueAt*/
           [](auto row, auto mapIndex) {
             return static_cast<int64_t>(row * 100 + mapIndex);
           })});

  writeData({batch}, {"key"}, {{"features", {}}});

  // Project mix of existing ("a", "c") and missing ("x", "z") keys.
  {
    std::vector<Subfield> subfields;
    subfields.emplace_back("features[\"a\"]");
    subfields.emplace_back("features[\"x\"]");
    subfields.emplace_back("features[\"c\"]");
    subfields.emplace_back("features[\"z\"]");
    auto projector = createProjector(subfields);

    // Projected schema contains all requested keys in alphabetical order
    // ("a", "c", "x", "z"). Real keys ("a", "c") carry source data while
    // synthetic keys ("x", "z") hold placeholder slots that decode to nulls.
    const auto& schema = projector->projectedNimbleType();
    ASSERT_TRUE(schema->isRow());
    const auto& flatMap = schema->asRow().childAt(0)->asFlatMap();
    ASSERT_EQ(flatMap.childrenCount(), 4);
    EXPECT_EQ(flatMap.nameAt(0), "a");
    EXPECT_EQ(flatMap.nameAt(1), "c");
    EXPECT_EQ(flatMap.nameAt(2), "x");
    EXPECT_EQ(flatMap.nameAt(3), "z");

    // Decode the projected slice and verify per-row values. Source row r's
    // map values are `r * 100 + mapIndex` for mapIndex in {0, 1, 2} mapping
    // to keys {"a", "b", "c"} respectively. The decoded map for the target
    // row must contain only the present projected keys ("a" → r*100+0,
    // "c" → r*100+2) — "x" and "z" are missing in source and therefore not
    // present in the decoded MapVector entries (gap-fill renders their inMap
    // as all-false, producing no key entry).
    auto pointBounds = makePointLookup(rowType, {"key"}, 50);
    const auto request =
        index::IndexLookup::LookupRequest::rangeScan({pointBounds});
    auto result = projector->projectStreams(*request, {});
    ASSERT_EQ(result.responses.size(), 1);
    ASSERT_FALSE(result.responses[0].slices.empty());

    const auto& slice = result.responses[0].slices[0];
    const auto rowRange = readEmbeddedRowRange(slice);
    ASSERT_GT(rowRange.numRows(), 0);

    auto coalesced = coalesceChunkSlice(slice);
    DeserializerOptions deserOptions;
    Deserializer deserializer(
        projector->projectedNimbleType(), leafPool_.get(), deserOptions);
    VectorPtr deserialized;
    deserializer.deserialize(
        std::string_view(
            reinterpret_cast<const char*>(coalesced.data()),
            coalesced.length()),
        deserialized);
    ASSERT_NE(deserialized, nullptr);

    auto* mapResult =
        deserialized->as<RowVector>()->childAt(0)->as<MapVector>();
    ASSERT_NE(mapResult, nullptr);
    ASSERT_EQ(mapResult->size(), rowRange.numRows());

    auto* keysVec = mapResult->mapKeys()->as<FlatVector<StringView>>();
    auto* valsVec = mapResult->mapValues()->as<FlatVector<int64_t>>();
    ASSERT_NE(keysVec, nullptr);
    ASSERT_NE(valsVec, nullptr);

    const auto mapOffset = mapResult->offsetAt(0);
    const auto mapSize = mapResult->sizeAt(0);
    std::map<std::string, int64_t> kvPairs;
    for (vector_size_t i = 0; i < mapSize; ++i) {
      kvPairs[keysVec->valueAt(mapOffset + i).str()] =
          valsVec->valueAt(mapOffset + i);
    }
    // Only the present-key entries appear; "x" and "z" are absent (their
    // placeholder slots produced all-false in-map → no map entry).
    EXPECT_EQ(2, kvPairs.size());
    EXPECT_EQ(500, kvPairs["a"]); // row 5 * 100 + mapIndex 0
    EXPECT_EQ(502, kvPairs["c"]); // row 5 * 100 + mapIndex 2
    EXPECT_EQ(0, kvPairs.count("x"));
    EXPECT_EQ(0, kvPairs.count("z"));
  }

  // All requested keys missing — projection still succeeds. The FlatMap
  // contains alphabetically-sorted placeholder children for every requested
  // key, all decoded as null columns by the deserializer's gap-fill.
  {
    std::vector<Subfield> subfields;
    subfields.emplace_back("features[\"x\"]");
    subfields.emplace_back("features[\"y\"]");
    auto projector = createProjector(subfields);
    const auto& schema = projector->projectedNimbleType();
    ASSERT_TRUE(schema->isRow());
    const auto& flatMap = schema->asRow().childAt(0)->asFlatMap();
    ASSERT_EQ(flatMap.childrenCount(), 2);
    EXPECT_EQ(flatMap.nameAt(0), "x");
    EXPECT_EQ(flatMap.nameAt(1), "y");
  }
}

TEST_P(NimbleIndexProjectorTest, flatMapMissingKeyDeserializesAsNullField) {
  auto rowType = ROW({"key", "features"}, {BIGINT(), MAP(VARCHAR(), BIGINT())});

  constexpr int numRows = 64;
  const std::vector<std::string> mapKeys = {"a", "b", "c"};
  const auto numMapKeys = static_cast<vector_size_t>(mapKeys.size());

  std::vector<StringView> mapKeyViews;
  mapKeyViews.reserve(mapKeys.size());
  for (const auto& key : mapKeys) {
    mapKeyViews.emplace_back(key);
  }

  auto batch = vectorMaker_->rowVector(
      {"key", "features"},
      {vectorMaker_->flatVector<int64_t>(
           numRows, [](auto row) { return static_cast<int64_t>(row); }),
       vectorMaker_->mapVector<StringView, int64_t>(
           numRows,
           /*sizeAt*/ [&](auto /*row*/) { return numMapKeys; },
           /*keyAt*/
           [&](auto /*row*/, auto mapIndex) { return mapKeyViews[mapIndex]; },
           /*valueAt*/
           [](auto row, auto mapIndex) {
             return static_cast<int64_t>(row * 100 + mapIndex);
           })});

  writeData({batch}, {"key"}, {{"features", {}}});

  std::vector<Subfield> subfields;
  subfields.emplace_back("features[\"a\"]");
  subfields.emplace_back("features[\"x\"]");
  auto projector = createProjector(subfields);

  auto bounds = makeRangeLookup(rowType, {"key"}, 10, 20);
  const auto request = index::IndexLookup::LookupRequest::rangeScan({bounds});
  auto result = projector->projectStreams(*request, {});

  ASSERT_EQ(result.responses.size(), 1);
  ASSERT_EQ(result.responses[0].slices.size(), 1);

  auto coalesced = coalesceChunkSlice(result.responses[0].slices[0]);
  DeserializerOptions deserOptions{
      .outputType = ROW({"features"}, {ROW({"a", "x"}, {BIGINT(), BIGINT()})})};
  Deserializer deserializer(
      projector->projectedNimbleType(), leafPool_.get(), deserOptions);

  VectorPtr output;
  deserializer.deserialize(
      std::string_view(
          reinterpret_cast<const char*>(coalesced.data()), coalesced.length()),
      output);

  ASSERT_NE(output, nullptr);
  // Sliced output has 10 rows for the [10, 20) range.
  ASSERT_EQ(output->size(), 10);
  auto* features = output->as<RowVector>()->childAt(0)->as<RowVector>();
  ASSERT_NE(features, nullptr);
  ASSERT_EQ(features->childrenSize(), 2);
  EXPECT_EQ(features->type()->asRow().nameOf(0), "a");
  EXPECT_EQ(features->type()->asRow().nameOf(1), "x");

  const auto* presentKey = features->childAt(0)->asFlatVector<int64_t>();
  const auto* missingKey = features->childAt(1)->asFlatVector<int64_t>();
  ASSERT_NE(presentKey, nullptr);
  ASSERT_NE(missingKey, nullptr);

  for (vector_size_t outRow = 0; outRow < 10; ++outRow) {
    const int64_t sourceRow = 10 + outRow;
    SCOPED_TRACE(fmt::format("outRow={} sourceRow={}", outRow, sourceRow));
    EXPECT_FALSE(presentKey->isNullAt(outRow));
    EXPECT_EQ(presentKey->valueAt(outRow), sourceRow * 100);
    EXPECT_TRUE(missingKey->isNullAt(outRow));
  }
}

TEST_P(NimbleIndexProjectorTest, featureReorderingStorageReads) {
  // Schema: key (int64, sorted), features (MAP<INT, BIGINT> as FlatMap).
  // Write with 10 FlatMap keys (0-9), project 3 keys {7, 3, 1}.
  // With feature reordering, projected streams are adjacent on disk and require
  // fewer storage reads when coalesce distance is small.
  auto rowType = ROW({"key", "features"}, {BIGINT(), MAP(INTEGER(), BIGINT())});

  const int numRows = 1'000;
  const int numMapKeys = 10;
  const std::vector<int64_t> projectedKeys = {7, 3, 1};

  auto makeBatch = [&]() {
    return vectorMaker_->rowVector(
        {"key", "features"},
        {vectorMaker_->flatVector<int64_t>(
             numRows, [](auto row) { return static_cast<int64_t>(row); }),
         vectorMaker_->mapVector<int32_t, int64_t>(
             numRows,
             /*sizeAt*/ [&](auto /*row*/) { return numMapKeys; },
             /*keyAt*/
             [](auto /*row*/, auto mapIndex) {
               return static_cast<int32_t>(mapIndex);
             },
             /*valueAt*/
             [](auto row, auto mapIndex) {
               return static_cast<int64_t>(row * 100 + mapIndex);
             })});
  };

  // Write data with optional feature reordering.
  auto writeFile = [&](bool enableReordering,
                       StripeGroup::EncodingLayout metadataFormat =
                           StripeGroup::EncodingLayout::kRaw) {
    sinkData_.clear();
    auto file = std::make_unique<InMemoryWriteFile>(&sinkData_);

    WriterOptions options;
    options.enableChunking = true;
    options.flatMapColumns = {{"features", {}}};
    options.experimentalStripeGroupEncodingLayout = metadataFormat;

    options.clusterIndexConfig =
        ClusterIndexConfigBuilder{}
            .withKeyColumns({"key"})
            .withSortOrders({SortOrder{.ascending = true}})
            .withEnforceKeyOrder(true)
            .withNoDuplicateKey(true)
            .build();
    options.clusterIndexKeyStreamLayout = GetParam().keyStreamLayout;

    if (enableReordering) {
      // Ordinal 1 = "features" column (after "key").
      options.featureReordering =
          std::vector<std::tuple<size_t, std::vector<int64_t>>>{
              {1, projectedKeys}};
    }

    auto batch = makeBatch();
    Writer writer(
        batch->type(), std::move(file), *rootPool_, std::move(options));
    writer.write(batch);
    writer.close();
  };

  // Create projector with custom coalesce distance.
  auto makeProjector = [&](int32_t maxCoalesceDistance) {
    std::vector<Subfield> subfields;
    subfields.reserve(projectedKeys.size());
    for (auto key : projectedKeys) {
      subfields.emplace_back(fmt::format("features[{}]", key));
    }

    dataIoStats_ = std::make_shared<velox::io::IoStatistics>();
    metadataIoStats_ = std::make_shared<velox::io::IoStatistics>();
    indexIoStats_ = std::make_shared<velox::io::IoStatistics>();
    auto fileHandle = makeFileHandle();
    dwio::common::ReaderOptions readerOptions(leafPool_.get());
    readerOptions.setDataIoStats(dataIoStats_);
    readerOptions.setMetadataIoStats(metadataIoStats_);
    readerOptions.setIndexIoStats(indexIoStats_);
    readerOptions.setFileFormat(FileFormat::NIMBLE);
    readerOptions.setLoadClusterIndex(true);
    readerOptions.setMaxCoalesceDistance(maxCoalesceDistance);
    readerOptions.setCacheData(false);
    readerOptions.setIOExecutor(ioExecutor_);
    readerOptions.setFilePreloadThreshold(0);

    TabletReaderCache::testingReset();
    ensureTabletReaderCache();
    return NimbleIndexProjector::create(
        *tabletReaderCache_,
        fileHandle,
        subfields,
        /*readFlatMapFieldAsStruct=*/{},
        /*blockCache=*/nullptr,
        readerOptions);
  };

  // Part 1: Verify stream adjacency on disk with feature reordering, for each
  // stripe-group metadata format.
  for (auto metadataFormat :
       {StripeGroup::EncodingLayout::kRaw,
        StripeGroup::EncodingLayout::kStreamMajor}) {
    SCOPED_TRACE(
        fmt::format("metadataFormat={}", static_cast<int>(metadataFormat)));
    writeFile(/*enableReordering=*/true, metadataFormat);
    auto readFile =
        std::make_shared<InMemoryReadFile>(std::string_view(sinkData_));
    auto tablet = TabletReader::create(
        readFile, leafPool_.get(), makeTestTabletOptions(leafPool_.get()));
    ASSERT_GE(tablet->stripeCount(), 1);

    auto stripeId = tablet->stripeIdentifier(0);
    const auto streamCount = tablet->streamCount(stripeId);
    std::vector<TabletReader::StreamMetadata> streamLocations(streamCount);
    tablet->streamLocations(stripeId, streamLocations);

    BatchReader reader(readFile.get(), *leafPool_);
    const auto& flatMap = reader.schema()->asRow().childAt(1)->asFlatMap();

    std::unordered_map<std::string, uint32_t> keyToValueStreamId;
    for (size_t i = 0; i < flatMap.childrenCount(); ++i) {
      keyToValueStreamId[flatMap.nameAt(i)] =
          flatMap.childAt(i)->asScalar().scalarDescriptor().offset();
    }

    auto diskPosition = [&](int64_t key) -> uint32_t {
      return streamLocations[keyToValueStreamId.at(folly::to<std::string>(key))]
          .offset;
    };

    // Verify projected keys appear in reordering order on disk.
    for (size_t i = 1; i < projectedKeys.size(); ++i) {
      EXPECT_LT(
          diskPosition(projectedKeys[i - 1]), diskPosition(projectedKeys[i]))
          << "Key " << projectedKeys[i - 1] << " should appear before key "
          << projectedKeys[i] << " on disk";
    }

    // Verify projected keys' value streams are contiguous (adjacent on disk).
    for (size_t i = 1; i < projectedKeys.size(); ++i) {
      auto prevStreamId =
          keyToValueStreamId.at(folly::to<std::string>(projectedKeys[i - 1]));
      auto currStreamId =
          keyToValueStreamId.at(folly::to<std::string>(projectedKeys[i]));
      EXPECT_EQ(
          streamLocations[prevStreamId].offset +
              streamLocations[prevStreamId].size,
          streamLocations[currStreamId].offset)
          << "Key " << projectedKeys[i - 1]
          << " value stream should be adjacent to key " << projectedKeys[i];
    }
  }

  // Part 2: Compare storage reads with and without feature reordering.
  struct ReorderParam {
    bool enableReordering;
    int32_t maxCoalesceDistance;
    std::string debugString() const {
      return fmt::format(
          "enableReordering={}, maxCoalesceDistance={}",
          enableReordering,
          maxCoalesceDistance);
    }
  };

  std::vector<ReorderParam> testSettings = {
      {false, 0},
      {true, 0},
      {false, 512 << 10},
      {true, 512 << 10},
  };

  // Map from debugString to numStorageReads.
  std::map<std::string, uint64_t> storageReads;

  for (const auto& param : testSettings) {
    SCOPED_TRACE(param.debugString());

    writeFile(param.enableReordering);
    auto projector = makeProjector(param.maxCoalesceDistance);

    // Point lookup for key in the middle.
    auto bounds = makePointLookup(rowType, {"key"}, numRows / 2);
    const auto request = index::IndexLookup::LookupRequest::rangeScan({bounds});
    auto result = projector->projectStreams(*request, {});

    ASSERT_EQ(result.responses.size(), 1);
    ASSERT_FALSE(result.responses[0].slices.empty());

    storageReads[param.debugString()] = dataIoStats_->read().count();

    if (param.maxCoalesceDistance == 0 && !param.enableReordering) {
      EXPECT_GT(dataIoStats_->readGap().count(), 0)
          << "Projecting non-adjacent streams should produce gaps";
    }
  }

  // Verify all configurations produced valid results with non-zero reads.
  for (const auto& [key, reads] : storageReads) {
    SCOPED_TRACE(key);
    EXPECT_GT(reads, 0) << "Expected non-zero storage reads";
  }
}

TEST_P(NimbleIndexProjectorTest, readGapTracking) {
  // Schema with many columns: projecting a sparse subset creates gaps between
  // the projected stream regions on disk.
  auto rowType =
      ROW({"key", "a", "b", "c", "d", "e"},
          {BIGINT(), INTEGER(), INTEGER(), INTEGER(), INTEGER(), INTEGER()});

  const int numRows = 500;
  auto batch = vectorMaker_->rowVector(
      {"key", "a", "b", "c", "d", "e"},
      {vectorMaker_->flatVector<int64_t>(
           numRows, [](auto i) { return static_cast<int64_t>(i); }),
       vectorMaker_->flatVector<int32_t>(
           numRows, [](auto i) { return i * 10; }),
       vectorMaker_->flatVector<int32_t>(
           numRows, [](auto i) { return i * 20; }),
       vectorMaker_->flatVector<int32_t>(
           numRows, [](auto i) { return i * 30; }),
       vectorMaker_->flatVector<int32_t>(
           numRows, [](auto i) { return i * 40; }),
       vectorMaker_->flatVector<int32_t>(
           numRows, [](auto i) { return i * 50; })});

  writeData({batch}, {"key"});

  // Project only "a" and "e" (skipping b, c, d) — creates gaps.
  {
    std::vector<Subfield> subfields;
    subfields.emplace_back("a");
    subfields.emplace_back("e");
    auto projector = createProjector(subfields);

    auto bounds = makePointLookup(rowType, {"key"}, numRows / 2);
    const auto request = index::IndexLookup::LookupRequest::rangeScan({bounds});
    projector->projectStreams(*request, {});

    EXPECT_GT(dataIoStats_->readGap().count(), 0)
        << "Projecting non-adjacent columns should produce gaps";
    EXPECT_GT(dataIoStats_->readGap().min(), 0);
  }

  // Project all value columns. All-true root null streams are omitted, so the
  // projected value streams are physically contiguous. A file that stores its
  // key chunks in stripes has each stripe's key stream first, which the stream
  // of the key column separates from the value streams, and the co-load reads
  // it with them.
  {
    std::vector<Subfield> subfields;
    subfields.emplace_back("a");
    subfields.emplace_back("b");
    subfields.emplace_back("c");
    subfields.emplace_back("d");
    subfields.emplace_back("e");
    auto projector = createProjector(subfields);

    auto bounds = makePointLookup(rowType, {"key"}, numRows / 2);
    const auto request = index::IndexLookup::LookupRequest::rangeScan({bounds});
    projector->projectStreams(*request, {});

    EXPECT_EQ(
        dataIoStats_->readGap().count(),
        GetParam().keyStreamLayout == index::KeyStreamLayout::kStripe ? 1 : 0)
        << "Projecting all value columns should produce no gap between them";
  }
}

TEST_P(NimbleIndexProjectorTest, resumeKeyOnTruncation) {
  auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});
  // 10 stripes x 100 rows = 1000 rows, keys 0..999.
  writeResumeKeyTestData();

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");
  auto projector = createProjector(subfields);

  // Range scan [0, 500) with maxRows=50. Since maxRows is a soft limit
  // at stripe boundaries and each stripe has 100 rows, the first stripe
  // (100 rows) exceeds the limit but is fully included.
  auto bounds = makeRangeLookup(rowType, {"key"}, 0, 500);
  const auto request = index::IndexLookup::LookupRequest::rangeScan({bounds});
  NimbleIndexProjector::Options options;
  options.maxRows = 50;
  options.needResumeKey = true;
  auto result = projector->projectStreams(*request, options);

  ASSERT_EQ(result.responses.size(), 1);
  const auto& response = result.responses[0];
  ASSERT_FALSE(response.slices.empty());

  // Soft limit: first stripe (100 rows) included fully.
  uint64_t totalRows = 0;
  for (const auto& slice : response.slices) {
    totalRows += readEmbeddedRowRange(slice).numRows();
  }
  EXPECT_EQ(totalRows, 100);

  // Resume key must be set since the request spans more stripes.
  ASSERT_TRUE(response.resumeKey.has_value());
  EXPECT_FALSE(response.resumeKey->empty());

  // The resume key is embedded only on the last slice; earlier slices carry
  // an empty resume key marker.
  const auto numSlices = response.slices.size();
  for (size_t i = 0; i + 1 < numSlices; ++i) {
    EXPECT_FALSE(readEmbeddedResumeKey(response.slices[i]).has_value())
        << "non-last slice " << i << " unexpectedly carries a resume key";
  }
  const auto embeddedResumeKey = readEmbeddedResumeKey(response.slices.back());
  ASSERT_TRUE(embeddedResumeKey.has_value());
  EXPECT_EQ(*embeddedResumeKey, *response.resumeKey);
}

TEST_P(NimbleIndexProjectorTest, resumeKeyNotSetWithoutTruncation) {
  auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});
  writeResumeKeyTestData();

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");

  // Case 1: maxRows = 0 (unlimited).
  {
    auto projector = createProjector(subfields);
    auto bounds = makeRangeLookup(rowType, {"key"}, 0, 50);
    const auto request = index::IndexLookup::LookupRequest::rangeScan({bounds});
    auto result = projector->projectStreams(*request, {});
    ASSERT_EQ(result.responses.size(), 1);
    EXPECT_FALSE(result.responses[0].resumeKey.has_value());
  }

  // Case 2: maxRows > total matching rows.
  {
    auto projector = createProjector(subfields);
    auto bounds = makeRangeLookup(rowType, {"key"}, 0, 50);
    const auto request = index::IndexLookup::LookupRequest::rangeScan({bounds});
    NimbleIndexProjector::Options options;
    options.maxRows = 10000;
    auto result = projector->projectStreams(*request, options);
    ASSERT_EQ(result.responses.size(), 1);
    EXPECT_FALSE(result.responses[0].resumeKey.has_value());
  }

  // Case 3: Point lookup (always returns <=1 row per key).
  {
    auto projector = createProjector(subfields);
    auto bounds = makePointLookup(rowType, {"key"}, 50);
    const auto request = index::IndexLookup::LookupRequest::rangeScan({bounds});
    NimbleIndexProjector::Options options;
    options.maxRows = 10;
    auto result = projector->projectStreams(*request, options);
    ASSERT_EQ(result.responses.size(), 1);
    EXPECT_FALSE(result.responses[0].resumeKey.has_value());
  }
}

TEST_P(NimbleIndexProjectorTest, softLimitAtStripeBoundary) {
  auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});
  // 10 stripes x 100 rows.
  writeResumeKeyTestData(/*rowsPerBatch=*/100, /*numBatches=*/10);

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");

  // maxRows=99: below stripe size, but soft limit includes entire first stripe.
  {
    auto projector = createProjector(subfields);
    auto bounds = makeRangeLookup(rowType, {"key"}, 0, 500);
    const auto request = index::IndexLookup::LookupRequest::rangeScan({bounds});
    NimbleIndexProjector::Options options;
    options.maxRows = 99;
    options.needResumeKey = true;
    auto result = projector->projectStreams(*request, options);

    ASSERT_EQ(result.responses.size(), 1);
    uint64_t totalRows = 0;
    for (const auto& slice : result.responses[0].slices) {
      totalRows += readEmbeddedRowRange(slice).numRows();
    }
    EXPECT_EQ(totalRows, 100);
    EXPECT_TRUE(result.responses[0].resumeKey.has_value());
  }

  // maxRows=100: exactly one stripe, stops after it.
  {
    auto projector = createProjector(subfields);
    auto bounds = makeRangeLookup(rowType, {"key"}, 0, 500);
    const auto request = index::IndexLookup::LookupRequest::rangeScan({bounds});
    NimbleIndexProjector::Options options;
    options.maxRows = 100;
    options.needResumeKey = true;
    auto result = projector->projectStreams(*request, options);

    ASSERT_EQ(result.responses.size(), 1);
    uint64_t totalRows = 0;
    for (const auto& slice : result.responses[0].slices) {
      totalRows += readEmbeddedRowRange(slice).numRows();
    }
    EXPECT_EQ(totalRows, 100);
    EXPECT_TRUE(result.responses[0].resumeKey.has_value());
  }

  // maxRows=101: exceeds first stripe, processes second stripe too (soft
  // limit). Second stripe has 100 rows, total = 200.
  {
    auto projector = createProjector(subfields);
    auto bounds = makeRangeLookup(rowType, {"key"}, 0, 500);
    const auto request = index::IndexLookup::LookupRequest::rangeScan({bounds});
    NimbleIndexProjector::Options options;
    options.maxRows = 101;
    options.needResumeKey = true;
    auto result = projector->projectStreams(*request, options);

    ASSERT_EQ(result.responses.size(), 1);
    uint64_t totalRows = 0;
    for (const auto& slice : result.responses[0].slices) {
      totalRows += readEmbeddedRowRange(slice).numRows();
    }
    EXPECT_EQ(totalRows, 200);
    EXPECT_TRUE(result.responses[0].resumeKey.has_value());
  }
}

TEST_P(NimbleIndexProjectorTest, resumeKeyPagination) {
  auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});
  // 10 stripes x 100 rows = 1000 rows, keys 0..999.
  writeResumeKeyTestData();

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");

  const int64_t rangeStart = 0;
  const int64_t rangeEnd = 1000;
  // maxRows=150 with 100-row stripes: each page gets 2 stripes (200 rows)
  // because 1st stripe (100) is under limit, 2nd stripe (200 total) exceeds
  // the soft limit and stops.
  const uint64_t maxRows = 150;

  uint64_t totalRowsRead = 0;
  auto currentBounds = makeRangeLookup(rowType, {"key"}, rangeStart, rangeEnd);
  int pageCount = 0;

  while (true) {
    auto projector = createProjector(subfields);
    const auto request =
        index::IndexLookup::LookupRequest::rangeScan({currentBounds});
    NimbleIndexProjector::Options options;
    options.maxRows = maxRows;
    options.needResumeKey = true;
    auto result = projector->projectStreams(*request, options);

    ASSERT_EQ(result.responses.size(), 1);
    const auto& response = result.responses[0];

    uint64_t pageRows = 0;
    for (const auto& slice : response.slices) {
      pageRows += readEmbeddedRowRange(slice).numRows();
    }
    EXPECT_GT(pageRows, 0) << "Page " << pageCount << " returned no rows";
    totalRowsRead += pageRows;
    ++pageCount;

    if (!response.resumeKey.has_value()) {
      break;
    }

    currentBounds = velox::serializer::EncodedKeyBounds{
        .lowerKey = response.resumeKey.value(),
        .upperKey = currentBounds.upperKey};
    ASSERT_LT(pageCount, 100) << "Pagination loop exceeded safety limit";
  }

  // All rows should have been read across all pages.
  EXPECT_EQ(totalRowsRead, static_cast<uint64_t>(rangeEnd - rangeStart));
}

TEST_P(NimbleIndexProjectorTest, maxRowsTotalAcrossRequests) {
  auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});
  // 10 stripes x 100 rows = 1000 rows, keys 0..999.
  writeResumeKeyTestData();

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");
  auto projector = createProjector(subfields);

  // Two range scans: request 0 spans stripes 0-4, request 1 spans stripe 9.
  // maxRows=50 (soft limit): first stripe (100 rows) exceeds limit, stops.
  // Request 0 gets 100 rows from stripe 0, request 1 gets nothing (stripe 9
  // is never reached).
  auto bounds0 = makeRangeLookup(rowType, {"key"}, 0, 500);
  auto bounds1 = makeRangeLookup(rowType, {"key"}, 900, 1000);

  const auto request =
      index::IndexLookup::LookupRequest::rangeScan({bounds0, bounds1});
  NimbleIndexProjector::Options options;
  options.maxRows = 50;
  options.needResumeKey = true;
  auto result = projector->projectStreams(*request, options);

  ASSERT_EQ(result.responses.size(), 2);

  // Request 0: gets full first stripe (100 rows), has resume key.
  {
    const auto& response = result.responses[0];
    uint64_t totalRows = 0;
    for (const auto& slice : response.slices) {
      totalRows += readEmbeddedRowRange(slice).numRows();
    }
    EXPECT_EQ(totalRows, 100);
    EXPECT_TRUE(response.resumeKey.has_value());
  }

  // Request 1: stripe 9 was never processed, resume key = original lower key.
  {
    const auto& response = result.responses[1];
    ASSERT_EQ(response.slices.size(), 1);
    EXPECT_EQ(readEmbeddedRowRange(response.slices[0]).numRows(), 0);
    ASSERT_TRUE(response.resumeKey.has_value());
    EXPECT_EQ(response.resumeKey.value(), bounds1.lowerKey);
  }
}

TEST_P(NimbleIndexProjectorTest, noResumeKeyWhenRequestFullySatisfied) {
  auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});
  // 10 stripes x 100 rows = 1000 rows, keys 0..999.
  writeResumeKeyTestData();

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");
  auto projector = createProjector(subfields);

  // Request 0: [0, 100) — exactly one stripe, fully satisfied.
  // Request 1: [0, 500) — spans 5 stripes, will be truncated.
  // maxRows=100: first stripe covers both, request 0 ends within it.
  auto bounds0 = makeRangeLookup(rowType, {"key"}, 0, 100);
  auto bounds1 = makeRangeLookup(rowType, {"key"}, 0, 500);

  const auto request =
      index::IndexLookup::LookupRequest::rangeScan({bounds0, bounds1});
  NimbleIndexProjector::Options options;
  options.maxRows = 100;
  options.needResumeKey = true;
  auto result = projector->projectStreams(*request, options);

  ASSERT_EQ(result.responses.size(), 2);

  // Request 0: fully satisfied within stripe 0 — no resume key.
  {
    const auto& response = result.responses[0];
    ASSERT_FALSE(response.slices.empty());
    EXPECT_FALSE(response.resumeKey.has_value());
  }

  // Request 1: spans beyond stripe 0, truncated — has resume key.
  {
    const auto& response = result.responses[1];
    ASSERT_FALSE(response.slices.empty());
    EXPECT_TRUE(response.resumeKey.has_value());
  }
}

TEST_P(NimbleIndexProjectorTest, maxRowsExceedsTotal) {
  auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});
  // 10 stripes x 100 rows = 1000 rows.
  writeResumeKeyTestData();

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");
  auto projector = createProjector(subfields);

  // maxRows larger than total matching rows — no truncation.
  auto bounds = makeRangeLookup(rowType, {"key"}, 0, 300);
  const auto request = index::IndexLookup::LookupRequest::rangeScan({bounds});
  NimbleIndexProjector::Options options;
  options.maxRows = 10000;
  auto result = projector->projectStreams(*request, options);

  ASSERT_EQ(result.responses.size(), 1);
  uint64_t totalRows = 0;
  for (const auto& slice : result.responses[0].slices) {
    totalRows += readEmbeddedRowRange(slice).numRows();
  }
  EXPECT_EQ(totalRows, 300);
  EXPECT_FALSE(result.responses[0].resumeKey.has_value());
}

TEST_P(NimbleIndexProjectorTest, maxRowsZeroMeansUnlimited) {
  auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});
  writeResumeKeyTestData();

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");
  auto projector = createProjector(subfields);

  auto bounds = makeRangeLookup(rowType, {"key"}, 0, 1000);
  const auto request = index::IndexLookup::LookupRequest::rangeScan({bounds});
  NimbleIndexProjector::Options options;
  options.maxRows = 0;
  auto result = projector->projectStreams(*request, options);

  ASSERT_EQ(result.responses.size(), 1);
  uint64_t totalRows = 0;
  for (const auto& slice : result.responses[0].slices) {
    totalRows += readEmbeddedRowRange(slice).numRows();
  }
  EXPECT_EQ(totalRows, 1000);
  EXPECT_FALSE(result.responses[0].resumeKey.has_value());
}

TEST_P(NimbleIndexProjectorTest, maxRowsSingleRowStripes) {
  auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});
  // 10 stripes x 1 row each.
  writeResumeKeyTestData(/*rowsPerBatch=*/1, /*numBatches=*/10);

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");
  auto projector = createProjector(subfields);

  // maxRows=3: should process exactly 3 stripes (3 rows).
  auto bounds = makeRangeLookup(rowType, {"key"}, 0, 10);
  const auto request = index::IndexLookup::LookupRequest::rangeScan({bounds});
  NimbleIndexProjector::Options options;
  options.maxRows = 3;
  options.needResumeKey = true;
  auto result = projector->projectStreams(*request, options);

  ASSERT_EQ(result.responses.size(), 1);
  uint64_t totalRows = 0;
  for (const auto& slice : result.responses[0].slices) {
    totalRows += readEmbeddedRowRange(slice).numRows();
  }
  EXPECT_EQ(totalRows, 3);
  EXPECT_TRUE(result.responses[0].resumeKey.has_value());
}

TEST_P(NimbleIndexProjectorTest, maxRowsPerRequestClipping) {
  auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});
  writeResumeKeyTestData();

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");

  // Stripe-aligned: 200 rows = exactly 2 stripes. No resume key.
  {
    auto projector = createProjector(subfields);
    auto bounds = makeRangeLookup(rowType, {"key"}, 0, 500);
    const auto request = index::IndexLookup::LookupRequest::rangeScan({bounds});
    NimbleIndexProjector::Options options;
    options.maxRowsPerRequest = 200;
    auto result = projector->projectStreams(*request, options);

    ASSERT_EQ(result.responses.size(), 1);
    EXPECT_FALSE(result.responses[0].resumeKey.has_value());
    EXPECT_EQ(projector->stats().numProjectedRows, 200);
  }

  // Mid-stripe hard cut: 150 rows = 1 full stripe (100) + 50 from stripe 2.
  {
    auto projector = createProjector(subfields);
    auto bounds = makeRangeLookup(rowType, {"key"}, 0, 500);
    const auto request = index::IndexLookup::LookupRequest::rangeScan({bounds});
    NimbleIndexProjector::Options options;
    options.maxRowsPerRequest = 150;
    auto result = projector->projectStreams(*request, options);

    ASSERT_EQ(result.responses.size(), 1);
    const auto& response = result.responses[0];
    EXPECT_FALSE(response.resumeKey.has_value());
    EXPECT_EQ(projector->stats().numProjectedRows, 150);
    ASSERT_EQ(response.slices.size(), 2);
    EXPECT_EQ(readEmbeddedRowRange(response.slices[0]).numRows(), 100);
    EXPECT_EQ(readEmbeddedRowRange(response.slices[1]).numRows(), 50);
  }
}

TEST_P(NimbleIndexProjectorTest, maxRowsPerRequestIndependentPruning) {
  auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});
  writeResumeKeyTestData();

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");
  auto projector = createProjector(subfields);

  // Request 0: [0, 500) spans stripes 0-4.
  // Request 1: [200, 800) spans stripes 2-7.
  // maxRowsPerRequest=100: each gets exactly 100 rows, no resume key.
  auto bounds0 = makeRangeLookup(rowType, {"key"}, 0, 500);
  auto bounds1 = makeRangeLookup(rowType, {"key"}, 200, 800);

  const auto request =
      index::IndexLookup::LookupRequest::rangeScan({bounds0, bounds1});
  NimbleIndexProjector::Options options;
  options.maxRowsPerRequest = 100;
  auto result = projector->projectStreams(*request, options);

  ASSERT_EQ(result.responses.size(), 2);

  {
    const auto& response = result.responses[0];
    uint64_t totalRows = 0;
    for (const auto& slice : response.slices) {
      totalRows += readEmbeddedRowRange(slice).numRows();
    }
    EXPECT_EQ(totalRows, 100);
    EXPECT_FALSE(response.resumeKey.has_value());
  }

  {
    const auto& response = result.responses[1];
    uint64_t totalRows = 0;
    for (const auto& slice : response.slices) {
      totalRows += readEmbeddedRowRange(slice).numRows();
    }
    EXPECT_EQ(totalRows, 100);
    EXPECT_FALSE(response.resumeKey.has_value());
  }
}

TEST_P(NimbleIndexProjectorTest, maxBytesTruncation) {
  writeResumeKeyTestData();
  auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");

  // First, read one stripe without limits to learn the per-stripe byte size.
  uint64_t bytesPerStripe;
  {
    auto projector = createProjector(subfields);
    auto bounds = makeRangeLookup(rowType, {"key"}, 0, 100);
    const auto request = index::IndexLookup::LookupRequest::rangeScan({bounds});
    auto result = projector->projectStreams(*request, {});
    ASSERT_EQ(result.responses[0].slices.size(), 1);
    bytesPerStripe = projector->stats().numOutputBytes;
    ASSERT_GT(bytesPerStripe, 0);
  }

  // Range [0, 500) spans 5 stripes. Set byte limit to allow ~2 stripes.
  {
    auto projector = createProjector(subfields);
    auto bounds = makeRangeLookup(rowType, {"key"}, 0, 500);
    const auto request = index::IndexLookup::LookupRequest::rangeScan({bounds});
    NimbleIndexProjector::Options options;
    options.maxBytes = bytesPerStripe * 2;
    options.needResumeKey = true;

    auto result = projector->projectStreams(*request, options);
    ASSERT_EQ(result.responses.size(), 1);
    const auto& response = result.responses[0];

    // Should be truncated with a resume key.
    ASSERT_TRUE(response.resumeKey.has_value());

    // Soft byte limit — at most 3 stripes (planning uses raw stream sizes
    // which underestimate serialized output, so one extra stripe may fit).
    EXPECT_LE(projector->stats().numReadStripes, 3);
    EXPECT_LT(projector->stats().numReadStripes, 5);
  }
}

TEST_P(NimbleIndexProjectorTest, maxBytesNoTruncation) {
  writeResumeKeyTestData();
  auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");

  // maxBytes=0 (unlimited) -> no truncation, no resume key.
  {
    auto projector = createProjector(subfields);
    auto bounds = makeRangeLookup(rowType, {"key"}, 100, 300);
    const auto request = index::IndexLookup::LookupRequest::rangeScan({bounds});
    auto result = projector->projectStreams(*request, {});
    ASSERT_EQ(result.responses.size(), 1);
    EXPECT_FALSE(result.responses[0].resumeKey.has_value());
  }

  // maxBytes larger than total data -> no truncation, no resume key.
  {
    auto projector = createProjector(subfields);
    auto bounds = makeRangeLookup(rowType, {"key"}, 100, 300);
    const auto request = index::IndexLookup::LookupRequest::rangeScan({bounds});
    NimbleIndexProjector::Options options;
    options.maxBytes = std::numeric_limits<uint64_t>::max();
    auto result = projector->projectStreams(*request, options);
    ASSERT_EQ(result.responses.size(), 1);
    EXPECT_FALSE(result.responses[0].resumeKey.has_value());
  }
}

TEST_P(NimbleIndexProjectorTest, plannedBytesAndMaxBytesTruncations) {
  writeResumeKeyTestData();
  auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");

  // Each stripe holds 100 keys, so [100 * i, 100 * (i + 1)) is stripe i.
  const auto project = [&](int64_t lowerKey,
                           int64_t upperKey,
                           const NimbleIndexProjector::Options& options) {
    auto projector = createProjector(subfields);
    const auto request = index::IndexLookup::LookupRequest::rangeScan(
        {makeRangeLookup(rowType, {"key"}, lowerKey, upperKey)});
    projector->projectStreams(*request, options);
    return projector->stats();
  };

  std::vector<uint64_t> stripeBytes;
  uint64_t totalStripeBytes{0};
  for (int64_t stripe = 0; stripe < 5; ++stripe) {
    stripeBytes.push_back(
        project(stripe * 100, (stripe + 1) * 100, {}).numPlannedBytes);
    ASSERT_GT(stripeBytes.back(), 0);
    totalStripeBytes += stripeBytes.back();
  }

  // Unlimited, a range over the five stripes plans all of them.
  {
    const auto stats = project(0, 500, {});
    EXPECT_EQ(stats.numPlannedBytes, totalStripeBytes);
    EXPECT_EQ(stats.numMaxBytesTruncations, 0);
  }

  // A limit that the first two stripes meet exactly stops the projection
  // there, and the total is the value that was compared against it.
  {
    NimbleIndexProjector::Options options;
    options.maxBytes = stripeBytes[0] + stripeBytes[1];
    const auto stats = project(0, 500, options);
    EXPECT_EQ(stats.numPlannedBytes, options.maxBytes);
    EXPECT_EQ(stats.numReadStripes, 2);
    EXPECT_EQ(stats.numMaxBytesTruncations, 1);
  }

  // Meeting the limit on the range's last stripe cuts nothing short.
  {
    NimbleIndexProjector::Options options;
    options.maxBytes = stripeBytes[0] + stripeBytes[1];
    EXPECT_EQ(project(0, 200, options).numMaxBytesTruncations, 0);
  }

  // A projection stopped by the row limit is not a byte truncation.
  {
    NimbleIndexProjector::Options options;
    options.maxRows = 100;
    EXPECT_EQ(project(0, 500, options).numMaxBytesTruncations, 0);
  }
}

TEST_P(NimbleIndexProjectorTest, maxBytesPagination) {
  writeResumeKeyTestData();
  auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");

  // Learn per-stripe byte size.
  uint64_t bytesPerStripe;
  {
    auto projector = createProjector(subfields);
    auto bounds = makeRangeLookup(rowType, {"key"}, 0, 100);
    const auto request = index::IndexLookup::LookupRequest::rangeScan({bounds});
    auto result = projector->projectStreams(*request, {});
    ASSERT_EQ(result.responses[0].slices.size(), 1);
    bytesPerStripe = projector->stats().numOutputBytes;
  }

  // Paginate through the full range using byte limits.
  auto paginate =
      [&](int64_t lowerKey, int64_t upperKey, uint64_t maxBytes) -> uint64_t {
    auto currentBounds = makeRangeLookup(rowType, {"key"}, lowerKey, upperKey);
    uint64_t totalReadRows = 0;
    int iterations = 0;
    const int maxIterations = 100;

    while (iterations < maxIterations) {
      ++iterations;
      auto projector = createProjector(subfields);
      const auto request =
          index::IndexLookup::LookupRequest::rangeScan({currentBounds});
      NimbleIndexProjector::Options options;
      options.maxBytes = maxBytes;
      options.needResumeKey = true;

      auto result = projector->projectStreams(*request, options);
      EXPECT_EQ(result.responses.size(), 1);
      totalReadRows += projector->stats().numProjectedRows;

      const auto& response = result.responses[0];
      if (!response.resumeKey.has_value()) {
        break;
      }
      currentBounds = velox::serializer::EncodedKeyBounds{
          .lowerKey = response.resumeKey.value(),
          .upperKey = currentBounds.upperKey};
    }
    EXPECT_LT(iterations, maxIterations);
    return totalReadRows;
  };

  EXPECT_EQ(paginate(0, 1000, bytesPerStripe), 1000);
  EXPECT_EQ(paginate(0, 1000, bytesPerStripe * 2), 1000);
  EXPECT_EQ(paginate(0, 1000, bytesPerStripe * 3), 1000);
  EXPECT_EQ(paginate(0, 1000, bytesPerStripe * 100), 1000);
  EXPECT_EQ(paginate(150, 750, bytesPerStripe), 600);
  EXPECT_EQ(paginate(150, 750, bytesPerStripe * 2), 600);
}

TEST_P(NimbleIndexProjectorTest, maxBytesAndMaxRowsInteraction) {
  writeResumeKeyTestData();
  auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");

  // Learn per-stripe byte size.
  uint64_t bytesPerStripe;
  {
    auto projector = createProjector(subfields);
    auto bounds = makeRangeLookup(rowType, {"key"}, 0, 100);
    const auto request = index::IndexLookup::LookupRequest::rangeScan({bounds});
    auto result = projector->projectStreams(*request, {});
    ASSERT_EQ(result.responses[0].slices.size(), 1);
    bytesPerStripe = projector->stats().numOutputBytes;
  }

  // Range [0, 500) = 5 stripes, 500 rows.
  auto bounds = makeRangeLookup(rowType, {"key"}, 0, 500);

  // Case 1: Global row limit is tighter (50 rows < 3 stripes of bytes).
  {
    auto projector = createProjector(subfields);
    const auto request = index::IndexLookup::LookupRequest::rangeScan({bounds});
    NimbleIndexProjector::Options options;
    options.maxRows = 50;
    options.maxBytes = bytesPerStripe * 3;
    options.needResumeKey = true;

    auto result = projector->projectStreams(*request, options);
    ASSERT_EQ(result.responses.size(), 1);
    ASSERT_TRUE(result.responses[0].resumeKey.has_value());
    EXPECT_EQ(projector->stats().numReadStripes, 1);
    EXPECT_EQ(projector->stats().numReadRows, 100);
  }

  // Case 2: Byte limit is tighter (1 stripe of bytes < 500 rows).
  // Soft byte limit — planning uses raw stream sizes, so may include
  // one extra stripe beyond the serialized-byte budget.
  {
    auto projector = createProjector(subfields);
    const auto request = index::IndexLookup::LookupRequest::rangeScan({bounds});
    NimbleIndexProjector::Options options;
    options.maxRows = 500;
    options.maxBytes = bytesPerStripe;
    options.needResumeKey = true;

    auto result = projector->projectStreams(*request, options);
    ASSERT_EQ(result.responses.size(), 1);
    ASSERT_TRUE(result.responses[0].resumeKey.has_value());
    EXPECT_LE(projector->stats().numReadStripes, 2);
    EXPECT_LT(projector->stats().numReadStripes, 5);
  }
}

TEST_P(NimbleIndexProjectorTest, maxRowsPerRequestAndGlobalMaxRows) {
  auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});
  writeResumeKeyTestData();

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");

  // Per-request limit is tighter: 100 rows/request vs 500 global.
  // Request is fulfilled (100 rows), no resume key from maxRowsPerRequest.
  {
    auto projector = createProjector(subfields);
    auto bounds = makeRangeLookup(rowType, {"key"}, 0, 500);
    const auto request = index::IndexLookup::LookupRequest::rangeScan({bounds});
    NimbleIndexProjector::Options options;
    options.maxRowsPerRequest = 100;
    options.maxRows = 500;

    auto result = projector->projectStreams(*request, options);
    ASSERT_EQ(result.responses.size(), 1);
    EXPECT_FALSE(result.responses[0].resumeKey.has_value());
    EXPECT_EQ(projector->stats().numProjectedRows, 100);
  }

  // Global limit is tighter: 50 rows global vs 300 rows/request.
  // Global limit triggers a resume key (needResumeKey set; stripe-boundary
  // soft limit = 100 rows).
  {
    auto projector = createProjector(subfields);
    auto bounds = makeRangeLookup(rowType, {"key"}, 0, 500);
    const auto request = index::IndexLookup::LookupRequest::rangeScan({bounds});
    NimbleIndexProjector::Options options;
    options.maxRowsPerRequest = 300;
    options.maxRows = 50;
    options.needResumeKey = true;

    auto result = projector->projectStreams(*request, options);
    ASSERT_EQ(result.responses.size(), 1);
    EXPECT_TRUE(result.responses[0].resumeKey.has_value());
    EXPECT_EQ(projector->stats().numReadStripes, 1);
    EXPECT_EQ(projector->stats().numReadRows, 100);
  }

  // Per-request hard limit cuts mid-stripe: 50 rows/request < 100-row stripe.
  // No resume key — request is fulfilled with 50 rows.
  {
    auto projector = createProjector(subfields);
    auto bounds = makeRangeLookup(rowType, {"key"}, 0, 500);
    const auto request = index::IndexLookup::LookupRequest::rangeScan({bounds});
    NimbleIndexProjector::Options options;
    options.maxRowsPerRequest = 50;
    options.maxRows = 500;

    auto result = projector->projectStreams(*request, options);
    ASSERT_EQ(result.responses.size(), 1);
    EXPECT_FALSE(result.responses[0].resumeKey.has_value());
    EXPECT_EQ(projector->stats().numProjectedRows, 50);
  }
}

TEST_P(NimbleIndexProjectorTest, maxRowsPerRequestStripeAlignedSetsResumeKeys) {
  auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});
  writeResumeKeyTestData();

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");
  auto projector = createProjector(subfields);

  auto bounds0 = makeRangeLookup(rowType, {"key"}, 0, 500);
  auto bounds1 = makeRangeLookup(rowType, {"key"}, 200, 800);

  // maxRowsPerRequest=100 lands exactly on the stripe boundary; needResumeKey
  // makes each request resume from the next stripe that still contains it.
  const auto request =
      index::IndexLookup::LookupRequest::rangeScan({bounds0, bounds1});
  NimbleIndexProjector::Options options;
  options.maxRowsPerRequest = 100;
  options.needResumeKey = true;
  auto result = projector->projectStreams(*request, options);

  ASSERT_EQ(result.responses.size(), 2);
  EXPECT_EQ(projector->stats().numReadStripes, 2);
  EXPECT_EQ(projector->stats().numProjectedRows, 200);

  for (const auto& response : result.responses) {
    ASSERT_EQ(response.slices.size(), 1);
    EXPECT_EQ(readEmbeddedRowRange(response.slices[0]).numRows(), 100);
    ASSERT_TRUE(response.resumeKey.has_value());
    EXPECT_EQ(readEmbeddedResumeKey(response.slices[0]), response.resumeKey);
  }
}

TEST_P(NimbleIndexProjectorTest, maxRowsPerRequestResumeKeyWithStripeGap) {
  auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});
  // 10 stripes x 100 rows; stripe s holds keys [s*100, s*100+100).
  writeResumeKeyTestData();

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");
  auto projector = createProjector(subfields);

  // Request 0 covers stripes 3-5, request 1 covers stripe 9, so the resolved
  // stripe list is {3, 4, 5, 9}. No resolved stripe index equals its tablet
  // stripe index here, so confusing the two is observable rather than benign.
  auto bounds0 = makeRangeLookup(rowType, {"key"}, 300, 550);
  auto bounds1 = makeRangeLookup(rowType, {"key"}, 900, 1000);

  const auto request =
      index::IndexLookup::LookupRequest::rangeScan({bounds0, bounds1});
  NimbleIndexProjector::Options options;
  options.maxRowsPerRequest = 100;
  options.needResumeKey = true;
  auto result = projector->projectStreams(*request, options);

  ASSERT_EQ(result.responses.size(), 2);
  // Only the two stripes each request was capped in get planned; stripes 4-5
  // hold nothing once request 0 is at its cap.
  EXPECT_EQ(projector->stats().numReadStripes, 2);

  // Request 0 caps on stripe 3's boundary and continues into stripe 4, which
  // is adjacent and still holds it, so it resumes.
  const auto& capped = result.responses[0];
  ASSERT_EQ(capped.slices.size(), 1);
  EXPECT_EQ(readEmbeddedRowRange(capped.slices[0]).numRows(), 100);
  ASSERT_TRUE(capped.resumeKey.has_value());
  EXPECT_EQ(readEmbeddedResumeKey(capped.slices[0]), capped.resumeKey);

  // Request 1 caps on stripe 9's boundary, which is the last resolved stripe.
  // Nothing follows it in the resolved list, so it is fully satisfied.
  {
    const auto& response = result.responses[1];
    ASSERT_EQ(response.slices.size(), 1);
    EXPECT_EQ(readEmbeddedRowRange(response.slices[0]).numRows(), 100);
    EXPECT_FALSE(response.resumeKey.has_value());
  }

  // The resume key must name stripe 3's start plus the 100 rows already
  // returned -- key 400 -- not the start of the stripe that shares request 0's
  // resolved stripe index. Resuming returns the remaining 150 rows.
  auto resumed = createProjector(subfields);
  const auto resumeRequest = index::IndexLookup::LookupRequest::rangeScan(
      {velox::serializer::EncodedKeyBounds{
          .lowerKey = capped.resumeKey.value(), .upperKey = bounds0.upperKey}});
  auto resumeResult = resumed->projectStreams(*resumeRequest, {});

  ASSERT_EQ(resumeResult.responses.size(), 1);
  uint64_t resumedRows = 0;
  for (const auto& slice : resumeResult.responses[0].slices) {
    resumedRows += readEmbeddedRowRange(slice).numRows();
  }
  EXPECT_EQ(resumedRows, 150);
}

TEST_P(NimbleIndexProjectorTest, truncationResumeKeyWithStripeGap) {
  auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});
  // 10 stripes x 100 rows; stripe s holds keys [s*100, s*100+100).
  writeResumeKeyTestData();

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");

  // Request 0 covers stripe 0, request 1 covers stripes 5-8, so the resolved
  // stripe list is {0, 5, 6, 7, 8}. Truncation stops on stripe 5, whose
  // successor stripe 6 sits at resolved stripe index 2 -- far from the tablet
  // stripe index the pre-compaction layout would have used.
  auto bounds0 = makeRangeLookup(rowType, {"key"}, 0, 100);
  auto bounds1 = makeRangeLookup(rowType, {"key"}, 500, 900);

  auto projector = createProjector(subfields);
  const auto request =
      index::IndexLookup::LookupRequest::rangeScan({bounds0, bounds1});
  NimbleIndexProjector::Options options;
  // Soft limit: stripe 0 (100 rows) is under it, stripe 5 crosses it.
  options.maxRows = 150;
  options.needResumeKey = true;
  auto result = projector->projectStreams(*request, options);

  ASSERT_EQ(result.responses.size(), 2);
  EXPECT_EQ(projector->stats().numReadStripes, 2);

  // Request 0 ends inside stripe 0, so truncation leaves it complete.
  {
    const auto& response = result.responses[0];
    ASSERT_EQ(response.slices.size(), 1);
    EXPECT_EQ(readEmbeddedRowRange(response.slices[0]).numRows(), 100);
    EXPECT_FALSE(response.resumeKey.has_value());
  }

  // Request 1 was cut at stripe 5 and still holds stripes 6-8, so it resumes.
  const auto& truncated = result.responses[1];
  ASSERT_EQ(truncated.slices.size(), 1);
  EXPECT_EQ(readEmbeddedRowRange(truncated.slices[0]).numRows(), 100);
  ASSERT_TRUE(truncated.resumeKey.has_value());
  EXPECT_EQ(readEmbeddedResumeKey(truncated.slices[0]), truncated.resumeKey);

  // Resuming from that key returns exactly the rows the gap-aware lookup said
  // were left: stripes 6-8, keys 600-899.
  auto resumed = createProjector(subfields);
  const auto resumeRequest = index::IndexLookup::LookupRequest::rangeScan(
      {velox::serializer::EncodedKeyBounds{
          .lowerKey = truncated.resumeKey.value(),
          .upperKey = bounds1.upperKey}});
  NimbleIndexProjector::Options resumeOptions;
  resumeOptions.needResumeKey = true;
  auto resumeResult = resumed->projectStreams(*resumeRequest, resumeOptions);

  ASSERT_EQ(resumeResult.responses.size(), 1);
  uint64_t resumedRows = 0;
  for (const auto& slice : resumeResult.responses[0].slices) {
    resumedRows += readEmbeddedRowRange(slice).numRows();
  }
  EXPECT_EQ(resumedRows, 300);
  EXPECT_FALSE(resumeResult.responses[0].resumeKey.has_value());
}

// The stripe right after the last planned one can hold no ranges while a later
// stripe holds a request that planning never reached. That request must still
// get its lower key back.
TEST_P(
    NimbleIndexProjectorTest,
    truncationResumeKeyForUnreachedRequestPastGap) {
  const auto rowType = ROW({{"key", BIGINT()}, {"value", INTEGER()}});
  // 10 stripes x 100 rows; stripe s holds keys [s*100, s*100+100).
  writeResumeKeyTestData();

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");
  auto projector = createProjector(subfields);

  // Request 0 ends in stripe 0 and request 1 starts in stripe 5, so stripe 1
  // carries no ranges.
  const auto bounds0 = makeRangeLookup(rowType, {"key"}, 0, 100);
  const auto bounds1 = makeRangeLookup(rowType, {"key"}, 500, 900);
  const auto request =
      index::IndexLookup::LookupRequest::rangeScan({bounds0, bounds1});
  NimbleIndexProjector::Options options;
  // Stripe 0 alone reaches the soft limit, so planning stops before request 1.
  options.maxRows = 100;
  options.needResumeKey = true;
  const auto result = projector->projectStreams(*request, options);

  ASSERT_EQ(result.responses.size(), 2);
  EXPECT_FALSE(result.responses[0].resumeKey.has_value());
  ASSERT_EQ(result.responses[1].slices.size(), 1);
  EXPECT_EQ(readEmbeddedRowRange(result.responses[1].slices[0]).numRows(), 0);
  EXPECT_EQ(result.responses[1].resumeKey, bounds1.lowerKey);
}

// A request that truncation stops before any of its rows are read has no data
// slice to carry its resume key, so the key gets a header-only slice. Callers
// that keep only the slices can still continue the request.
TEST_P(
    NimbleIndexProjectorTest,
    truncationResumeKeyEmbeddedForUnreachedRequest) {
  const auto rowType = ROW({{"key", BIGINT()}, {"value", INTEGER()}});
  // 10 stripes x 100 rows; stripe s holds keys [s*100, s*100+100).
  writeResumeKeyTestData();

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");
  auto projector = createProjector(subfields);

  // Request 0 covers stripe 0 and request 1 covers stripe 1.
  const auto bounds0 = makeRangeLookup(rowType, {"key"}, 0, 100);
  const auto bounds1 = makeRangeLookup(rowType, {"key"}, 100, 200);
  const auto request =
      index::IndexLookup::LookupRequest::rangeScan({bounds0, bounds1});
  NimbleIndexProjector::Options options;
  // Stripe 0 alone reaches the soft limit, so planning stops before request 1.
  options.maxRows = 100;
  options.needResumeKey = true;
  const auto result = projector->projectStreams(*request, options);

  ASSERT_EQ(result.responses.size(), 2);
  EXPECT_FALSE(result.responses[0].resumeKey.has_value());

  const auto& unreached = result.responses[1];
  EXPECT_EQ(unreached.resumeKey, bounds1.lowerKey);
  ASSERT_EQ(unreached.slices.size(), 1);
  const auto& slice = unreached.slices[0];
  // The header node alone, with no stripe body behind it.
  EXPECT_FALSE(slice.isChained());
  const auto header = readEmbeddedTabletChunkHeader(slice);
  EXPECT_EQ(header.rowCount, 0);
  EXPECT_EQ(header.rowRange, RowRange(0, 0));
  EXPECT_EQ(header.resumeKey, bounds1.lowerKey);
}

// A request whose key range matches no rows has nothing to resume, so global
// truncation must not hand it back its lower key.
TEST_P(
    NimbleIndexProjectorTest,
    truncationResumeKeySkipsRequestMatchingNoRows) {
  const auto rowType = ROW({{"key", BIGINT()}, {"value", INTEGER()}});
  // 10 stripes x 100 rows; keys run from 0 to 999.
  writeResumeKeyTestData();

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");
  auto projector = createProjector(subfields);

  // Request 0 spans stripes 0-1 and is cut after stripe 0. Request 1 lies past
  // the last key.
  const auto request = index::IndexLookup::LookupRequest::rangeScan({
      makeRangeLookup(rowType, {"key"}, 0, 200),
      makeRangeLookup(rowType, {"key"}, 2'000, 2'100),
  });
  NimbleIndexProjector::Options options;
  options.maxRows = 100;
  options.needResumeKey = true;
  const auto result = projector->projectStreams(*request, options);

  ASSERT_EQ(result.responses.size(), 2);
  EXPECT_TRUE(result.responses[0].resumeKey.has_value());
  EXPECT_TRUE(result.responses[1].slices.empty());
  EXPECT_FALSE(result.responses[1].resumeKey.has_value());
}

TEST_P(NimbleIndexProjectorTest, needResumeKeyGatesResumeKey) {
  auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});
  // 10 stripes x 100 rows.
  writeResumeKeyTestData();

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");
  auto bounds = makeRangeLookup(rowType, {"key"}, 0, 500);

  // maxRows truncates after the first stripe, but needResumeKey is unset, so
  // neither the response nor the last slice carries a resume key.
  {
    auto projector = createProjector(subfields);
    const auto request = index::IndexLookup::LookupRequest::rangeScan({bounds});
    NimbleIndexProjector::Options options;
    options.maxRows = 50;
    auto result = projector->projectStreams(*request, options);
    ASSERT_EQ(result.responses.size(), 1);
    const auto& response = result.responses[0];
    ASSERT_FALSE(response.slices.empty());
    EXPECT_FALSE(response.resumeKey.has_value());
    EXPECT_FALSE(readEmbeddedResumeKey(response.slices.back()).has_value());
  }

  // Same truncation with needResumeKey set -> resume key present.
  {
    auto projector = createProjector(subfields);
    const auto request = index::IndexLookup::LookupRequest::rangeScan({bounds});
    NimbleIndexProjector::Options options;
    options.maxRows = 50;
    options.needResumeKey = true;
    auto result = projector->projectStreams(*request, options);
    ASSERT_EQ(result.responses.size(), 1);
    EXPECT_TRUE(result.responses[0].resumeKey.has_value());
  }

  // maxRowsPerRequest cuts the request mid-stripe; without needResumeKey the
  // request is returned capped with no resume key.
  {
    auto projector = createProjector(subfields);
    const auto request = index::IndexLookup::LookupRequest::rangeScan({bounds});
    NimbleIndexProjector::Options options;
    options.maxRowsPerRequest = 150;
    auto result = projector->projectStreams(*request, options);
    ASSERT_EQ(result.responses.size(), 1);
    EXPECT_FALSE(result.responses[0].resumeKey.has_value());
    EXPECT_EQ(projector->stats().numProjectedRows, 150);
  }

  // Same per-request cap with needResumeKey set -> resume key present.
  {
    auto projector = createProjector(subfields);
    const auto request = index::IndexLookup::LookupRequest::rangeScan({bounds});
    NimbleIndexProjector::Options options;
    options.maxRowsPerRequest = 150;
    options.needResumeKey = true;
    auto result = projector->projectStreams(*request, options);
    ASSERT_EQ(result.responses.size(), 1);
    EXPECT_TRUE(result.responses[0].resumeKey.has_value());
    EXPECT_EQ(projector->stats().numProjectedRows, 150);
  }
}

TEST_P(NimbleIndexProjectorTest, limitsTruncateButEmitNoResumeKeyWhenDisabled) {
  auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});
  // 10 stripes x 100 rows = 1000 rows, keys 0..999.
  writeResumeKeyTestData();

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");

  // maxRows still truncates at the stripe boundary (100 of the 500 matching
  // rows, one stripe), but with needResumeKey unset no resume key is produced.
  {
    auto projector = createProjector(subfields);
    auto bounds = makeRangeLookup(rowType, {"key"}, 0, 500);
    const auto request = index::IndexLookup::LookupRequest::rangeScan({bounds});
    NimbleIndexProjector::Options options;
    options.maxRows = 50;
    options.needResumeKey = false;
    auto result = projector->projectStreams(*request, options);

    ASSERT_EQ(result.responses.size(), 1);
    const auto& response = result.responses[0];
    uint64_t totalRows = 0;
    for (const auto& slice : response.slices) {
      totalRows += readEmbeddedRowRange(slice).numRows();
    }
    EXPECT_EQ(totalRows, 100);
    EXPECT_EQ(projector->stats().numReadStripes, 1);
    ASSERT_FALSE(response.slices.empty());
    EXPECT_FALSE(response.resumeKey.has_value());
    EXPECT_FALSE(readEmbeddedResumeKey(response.slices.back()).has_value());
  }

  // maxRowsPerRequest still hard-clips the request to 150 rows, but with
  // needResumeKey unset no resume key is produced.
  {
    auto projector = createProjector(subfields);
    auto bounds = makeRangeLookup(rowType, {"key"}, 0, 500);
    const auto request = index::IndexLookup::LookupRequest::rangeScan({bounds});
    NimbleIndexProjector::Options options;
    options.maxRowsPerRequest = 150;
    options.needResumeKey = false;
    auto result = projector->projectStreams(*request, options);

    ASSERT_EQ(result.responses.size(), 1);
    const auto& response = result.responses[0];
    EXPECT_EQ(projector->stats().numProjectedRows, 150);
    ASSERT_FALSE(response.slices.empty());
    EXPECT_FALSE(response.resumeKey.has_value());
    EXPECT_FALSE(readEmbeddedResumeKey(response.slices.back()).has_value());
  }

  // maxBytes still truncates the stripes read, but with needResumeKey unset no
  // resume key is produced.
  {
    uint64_t bytesPerStripe = 0;
    {
      auto probe = createProjector(subfields);
      auto bounds = makeRangeLookup(rowType, {"key"}, 0, 100);
      const auto request =
          index::IndexLookup::LookupRequest::rangeScan({bounds});
      auto result = probe->projectStreams(*request, {});
      bytesPerStripe = probe->stats().numOutputBytes;
      ASSERT_GT(bytesPerStripe, 0);
    }

    auto projector = createProjector(subfields);
    auto bounds = makeRangeLookup(rowType, {"key"}, 0, 500);
    const auto request = index::IndexLookup::LookupRequest::rangeScan({bounds});
    NimbleIndexProjector::Options options;
    options.maxBytes = bytesPerStripe * 2;
    options.needResumeKey = false;
    auto result = projector->projectStreams(*request, options);

    ASSERT_EQ(result.responses.size(), 1);
    const auto& response = result.responses[0];
    // Soft byte limit truncates before all 5 stripes are read.
    EXPECT_LT(projector->stats().numReadStripes, 5);
    ASSERT_FALSE(response.slices.empty());
    EXPECT_FALSE(response.resumeKey.has_value());
    EXPECT_FALSE(readEmbeddedResumeKey(response.slices.back()).has_value());
  }
}

TEST_P(NimbleIndexProjectorTest, maxRowsPerRequestResumeKeyPagination) {
  auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});
  // 10 stripes x 100 rows = 1000 rows, keys 0..999.
  writeResumeKeyTestData();

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");

  // maxRowsPerRequest=150 cuts mid-stripe. With needResumeKey, the row-precise
  // resume key lets the caller paginate the full range with no gaps or overlap:
  // every page returns exactly 150 rows until the final tail page.
  auto currentBounds = makeRangeLookup(rowType, {"key"}, 0, 1000);
  uint64_t totalRows = 0;
  int pages = 0;
  while (pages < 100) {
    ++pages;
    auto projector = createProjector(subfields);
    const auto request =
        index::IndexLookup::LookupRequest::rangeScan({currentBounds});
    NimbleIndexProjector::Options options;
    options.maxRowsPerRequest = 150;
    options.needResumeKey = true;
    auto result = projector->projectStreams(*request, options);
    ASSERT_EQ(result.responses.size(), 1);
    const auto& response = result.responses[0];

    uint64_t pageRows = 0;
    for (const auto& slice : response.slices) {
      pageRows += readEmbeddedRowRange(slice).numRows();
    }
    totalRows += pageRows;
    if (!response.resumeKey.has_value()) {
      break;
    }
    EXPECT_EQ(pageRows, 150) << "page " << pages;
    currentBounds = velox::serializer::EncodedKeyBounds{
        .lowerKey = response.resumeKey.value(),
        .upperKey = currentBounds.upperKey};
  }
  EXPECT_LT(pages, 100);
  EXPECT_EQ(totalRows, 1000);
}

TEST_P(
    NimbleIndexProjectorTest,
    maxRowsPerRequestMultiRequestMidStripeClipping) {
  auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});
  // 10 stripes x 100 rows.
  writeResumeKeyTestData();

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");
  auto projector = createProjector(subfields);

  // Request 0: [0, 300) spans stripes 0-2.
  // Request 1: [0, 300) same range.
  // maxRowsPerRequest=150: both get 100 (stripe 0) + 50 (clipped stripe 1).
  auto bounds0 = makeRangeLookup(rowType, {"key"}, 0, 300);
  auto bounds1 = makeRangeLookup(rowType, {"key"}, 0, 300);

  const auto request =
      index::IndexLookup::LookupRequest::rangeScan({bounds0, bounds1});
  NimbleIndexProjector::Options options;
  options.maxRowsPerRequest = 150;
  auto result = projector->projectStreams(*request, options);

  ASSERT_EQ(result.responses.size(), 2);
  for (int i = 0; i < 2; ++i) {
    SCOPED_TRACE(fmt::format("request {}", i));
    const auto& response = result.responses[i];
    uint64_t totalRows = 0;
    for (const auto& slice : response.slices) {
      totalRows += readEmbeddedRowRange(slice).numRows();
    }
    EXPECT_EQ(totalRows, 150);
    EXPECT_FALSE(response.resumeKey.has_value());
    ASSERT_EQ(response.slices.size(), 2);
    EXPECT_EQ(readEmbeddedRowRange(response.slices[0]).numRows(), 100);
    EXPECT_EQ(readEmbeddedRowRange(response.slices[1]).numRows(), 50);
  }
}

TEST_P(NimbleIndexProjectorTest, maxRowsPerRequestSingleRow) {
  auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});
  // 10 stripes x 100 rows.
  writeResumeKeyTestData();

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");
  auto projector = createProjector(subfields);

  // maxRowsPerRequest=1: each request gets exactly 1 row, clipped from the
  // first row of the first matching stripe.
  auto bounds = makeRangeLookup(rowType, {"key"}, 0, 500);
  const auto request = index::IndexLookup::LookupRequest::rangeScan({bounds});
  NimbleIndexProjector::Options options;
  options.maxRowsPerRequest = 1;
  auto result = projector->projectStreams(*request, options);

  ASSERT_EQ(result.responses.size(), 1);
  const auto& response = result.responses[0];
  EXPECT_FALSE(response.resumeKey.has_value());
  EXPECT_EQ(projector->stats().numProjectedRows, 1);
  ASSERT_EQ(response.slices.size(), 1);
  EXPECT_EQ(readEmbeddedRowRange(response.slices[0]).numRows(), 1);
}

TEST_P(NimbleIndexProjectorTest, maxRowsLargeScale) {
  auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});
  // 50 stripes x 200 rows = 10,000 rows.
  writeResumeKeyTestData(/*rowsPerBatch=*/200, /*numBatches=*/50);

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");

  // Paginate through all 10,000 rows with maxRows=500 (soft limit).
  // Each page gets at least 500 rows (soft limit includes the full stripe
  // that crosses the threshold, so ~600 rows per page with 200-row stripes).
  auto paginate = [&](uint64_t maxRows) -> uint64_t {
    auto currentBounds = makeRangeLookup(rowType, {"key"}, 0, 10000);
    uint64_t totalReadRows = 0;
    int pages = 0;
    while (pages < 100) {
      ++pages;
      auto projector = createProjector(subfields);
      const auto request =
          index::IndexLookup::LookupRequest::rangeScan({currentBounds});
      NimbleIndexProjector::Options options;
      options.maxRows = maxRows;
      options.needResumeKey = true;
      auto result = projector->projectStreams(*request, options);
      EXPECT_EQ(result.responses.size(), 1);
      totalReadRows += projector->stats().numProjectedRows;
      if (!result.responses[0].resumeKey.has_value()) {
        break;
      }
      currentBounds = velox::serializer::EncodedKeyBounds{
          .lowerKey = result.responses[0].resumeKey.value(),
          .upperKey = currentBounds.upperKey};
    }
    EXPECT_LT(pages, 100);
    return totalReadRows;
  };

  EXPECT_EQ(paginate(500), 10000);
  EXPECT_EQ(paginate(1000), 10000);
  EXPECT_EQ(paginate(5000), 10000);
}

TEST_P(NimbleIndexProjectorTest, maxRowsMultiRequestMixedSatisfaction) {
  auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});
  // 10 stripes x 100 rows.
  writeResumeKeyTestData();

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");
  auto projector = createProjector(subfields);

  // Request 0: [0, 50) — within stripe 0, fully satisfied.
  // Request 1: [0, 100) — exactly stripe 0, fully satisfied.
  // Request 2: [0, 500) — spans 5 stripes, truncated by maxRows.
  // Request 3: [950, 1000) — stripe 9, never reached.
  // maxRows=100: processes stripe 0, then stops.
  auto bounds0 = makeRangeLookup(rowType, {"key"}, 0, 50);
  auto bounds1 = makeRangeLookup(rowType, {"key"}, 0, 100);
  auto bounds2 = makeRangeLookup(rowType, {"key"}, 0, 500);
  auto bounds3 = makeRangeLookup(rowType, {"key"}, 950, 1000);

  const auto request = index::IndexLookup::LookupRequest::rangeScan(
      {bounds0, bounds1, bounds2, bounds3});
  NimbleIndexProjector::Options options;
  options.maxRows = 100;
  options.needResumeKey = true;
  auto result = projector->projectStreams(*request, options);

  ASSERT_EQ(result.responses.size(), 4);

  // Request 0: 50 rows, fully satisfied, no resume key.
  EXPECT_FALSE(result.responses[0].slices.empty());
  EXPECT_FALSE(result.responses[0].resumeKey.has_value());

  // Request 1: 100 rows, fully satisfied (ends at stripe boundary), no resume.
  EXPECT_FALSE(result.responses[1].slices.empty());
  EXPECT_FALSE(result.responses[1].resumeKey.has_value());

  // Request 2: 100 rows from stripe 0, has data in stripes 1-4, resume key.
  EXPECT_FALSE(result.responses[2].slices.empty());
  EXPECT_TRUE(result.responses[2].resumeKey.has_value());

  // Request 3: stripe 9 never processed, resume key = original lower key.
  ASSERT_EQ(result.responses[3].slices.size(), 1);
  EXPECT_EQ(readEmbeddedRowRange(result.responses[3].slices[0]).numRows(), 0);
  ASSERT_TRUE(result.responses[3].resumeKey.has_value());
  EXPECT_EQ(result.responses[3].resumeKey.value(), bounds3.lowerKey);
}

TEST_P(NimbleIndexProjectorTest, maxBytesAndMaxRowsPerRequestInteraction) {
  writeResumeKeyTestData();
  auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");

  // Learn per-stripe byte size.
  uint64_t bytesPerStripe;
  {
    auto projector = createProjector(subfields);
    auto bounds = makeRangeLookup(rowType, {"key"}, 0, 100);
    const auto request = index::IndexLookup::LookupRequest::rangeScan({bounds});
    auto result = projector->projectStreams(*request, {});
    ASSERT_EQ(result.responses[0].slices.size(), 1);
    bytesPerStripe = projector->stats().numOutputBytes;
  }

  // maxRowsPerRequest clips to 150 rows (mid-stripe), maxBytes allows 5
  // stripes. maxRowsPerRequest is tighter.
  {
    auto projector = createProjector(subfields);
    auto bounds = makeRangeLookup(rowType, {"key"}, 0, 500);
    const auto request = index::IndexLookup::LookupRequest::rangeScan({bounds});
    NimbleIndexProjector::Options options;
    options.maxRowsPerRequest = 150;
    options.maxBytes = bytesPerStripe * 5;

    auto result = projector->projectStreams(*request, options);
    ASSERT_EQ(result.responses.size(), 1);
    EXPECT_FALSE(result.responses[0].resumeKey.has_value());
    EXPECT_EQ(projector->stats().numProjectedRows, 150);
  }

  // maxBytes allows ~1 stripe of bytes, maxRowsPerRequest allows 300.
  // maxBytes is tighter — sets resume key.
  {
    auto projector = createProjector(subfields);
    auto bounds = makeRangeLookup(rowType, {"key"}, 0, 500);
    const auto request = index::IndexLookup::LookupRequest::rangeScan({bounds});
    NimbleIndexProjector::Options options;
    options.maxRowsPerRequest = 300;
    options.maxBytes = bytesPerStripe;
    options.needResumeKey = true;

    auto result = projector->projectStreams(*request, options);
    ASSERT_EQ(result.responses.size(), 1);
    EXPECT_TRUE(result.responses[0].resumeKey.has_value());
    EXPECT_LE(projector->stats().numReadStripes, 2);
    EXPECT_LT(projector->stats().numReadStripes, 5);
  }
}

TEST_P(NimbleIndexProjectorTest, maxBytesLargeScale) {
  auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});
  // 50 stripes x 200 rows = 10,000 rows.
  writeResumeKeyTestData(/*rowsPerBatch=*/200, /*numBatches=*/50);

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");

  // Learn per-stripe byte size.
  uint64_t bytesPerStripe;
  {
    auto projector = createProjector(subfields);
    auto bounds = makeRangeLookup(rowType, {"key"}, 0, 200);
    const auto request = index::IndexLookup::LookupRequest::rangeScan({bounds});
    auto result = projector->projectStreams(*request, {});
    ASSERT_EQ(result.responses[0].slices.size(), 1);
    bytesPerStripe = projector->stats().numOutputBytes;
  }

  // Paginate all 10,000 rows with byte limit of ~3 stripes per page.
  auto currentBounds = makeRangeLookup(rowType, {"key"}, 0, 10000);
  uint64_t totalReadRows = 0;
  int pages = 0;
  while (pages < 100) {
    ++pages;
    auto projector = createProjector(subfields);
    const auto request =
        index::IndexLookup::LookupRequest::rangeScan({currentBounds});
    NimbleIndexProjector::Options options;
    options.maxBytes = bytesPerStripe * 3;
    options.needResumeKey = true;
    auto result = projector->projectStreams(*request, options);
    EXPECT_EQ(result.responses.size(), 1);
    totalReadRows += projector->stats().numProjectedRows;
    if (!result.responses[0].resumeKey.has_value()) {
      break;
    }
    currentBounds = velox::serializer::EncodedKeyBounds{
        .lowerKey = result.responses[0].resumeKey.value(),
        .upperKey = currentBounds.upperKey};
  }
  EXPECT_LT(pages, 100);
  EXPECT_EQ(totalReadRows, 10000);
}

TEST_P(NimbleIndexProjectorTest, requiresIoStats) {
  auto batch = vectorMaker_->rowVector(
      {"key", "value"},
      {vectorMaker_->flatVector<int64_t>({1, 2, 3}),
       vectorMaker_->flatVector<int32_t>({10, 20, 30})});
  writeData({batch}, {"key"});

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");

  struct TestCase {
    bool setDataIoStats;
    bool setMetadataIoStats;
    bool setIndexIoStats;
    std::string expectedMessage;
  };

  const std::vector<TestCase> testCases = {
      {false,
       true,
       true,
       "NimbleIndexProjector requires ReaderOptions::dataIoStats to be set"},
      {true,
       false,
       true,
       "NimbleIndexProjector requires ReaderOptions::metadataIoStats to be "
       "set"},
      {true,
       true,
       false,
       "NimbleIndexProjector requires ReaderOptions::indexIoStats to be set"},
  };

  for (const auto& testCase : testCases) {
    SCOPED_TRACE(testCase.expectedMessage);
    NIMBLE_ASSERT_THROW(
        createProjector(
            subfields,
            /*coLoadKeyStreams=*/true,
            /*setDataIoStats=*/testCase.setDataIoStats,
            /*setMetadataIoStats=*/testCase.setMetadataIoStats,
            /*setIndexIoStats=*/testCase.setIndexIoStats),
        testCase.expectedMessage);
  }
}

TEST_P(NimbleIndexProjectorTest, rejectsSharedDictionaryEncoding) {
  constexpr uint32_t kDictionaryId{7};
  constexpr velox::vector_size_t kNumRows{2'000};
  const std::vector<int32_t> alphabet{0, 10, 20, 30};
  auto batch = vectorMaker_->rowVector(
      {"key", "value"},
      {vectorMaker_->flatVector<int64_t>(
           kNumRows, [](auto row) { return row; }),
       vectorMaker_->flatVector<int32_t>(kNumRows, [&](auto row) {
         return alphabet[row % alphabet.size()];
       })});

  // Stripe scope lands in the catalog's stripe references while File and
  // External land in its file and external references, so the two halves of
  // the guard are exercised separately.
  for (const auto scope :
       {SharedDictionaryScope::Stripe,
        SharedDictionaryScope::File,
        SharedDictionaryScope::External}) {
    SCOPED_TRACE(
        fmt::format("scope={}", SharedDictionaryScopeName::toName(scope)));
    SharedDictionaryConfig dictionary{.scope = scope};
    if (scope != SharedDictionaryScope::Stripe) {
      // Stripe scope derives the id from its auxiliary alphabet stream and
      // rejects a caller-assigned one.
      dictionary.dictionaryId = kDictionaryId;
    }

    WriterOptions options;
    options.clusterIndexConfig = makeClusterIndexConfig({"key"});
    options.experimentalSharedDictionaryEncoding =
        SharedDictionaryEncodingConfig::builder()
            .addColumnDictionary("value", std::move(dictionary))
            .build();
    if (scope == SharedDictionaryScope::External) {
      // An external alphabet is supplied rather than built from the data, so
      // it has to already hold every value written above.
      options.experimentalSharedDictionaryEncoding.externalResolver =
          std::make_shared<SharedDictionaryTestResolver>(
              std::vector<SharedDictionaryTestDictionary>{
                  {kDictionaryId, alphabet}},
              leafPool_.get());
    }
    // The catalog only records a dictionary the writer actually used, so steer
    // encoding selection to the shared-dictionary path.
    configureSharedDictionarySelectionPolicy(options);
    writeBatches({batch}, std::move(options));

    std::vector<Subfield> subfields;
    subfields.emplace_back("value");
    NIMBLE_ASSERT_THROW(
        createProjector(subfields),
        "NimbleIndexProjector does not support shared dictionary encoding");
  }
}

namespace {
// Two stripes of sorted keys, enough rows that each projected stream carries
// real bytes to checksum.
RowVectorPtr makeStreamChecksumBatch(
    velox::test::VectorMaker& vectorMaker,
    int numRows) {
  std::vector<int64_t> keys(numRows);
  std::vector<int32_t> values(numRows);
  for (int i = 0; i < numRows; ++i) {
    keys[i] = i * 10;
    values[i] = i * 100;
  }
  return vectorMaker.rowVector(
      {"key", "value"},
      {vectorMaker.flatVector<int64_t>(keys),
       vectorMaker.flatVector<int32_t>(values)});
}

// Globally ascending keys split across several batches. The flush policy is
// evaluated between write() calls, so multiple batches are what actually
// produces multiple stripes.
std::vector<RowVectorPtr> makeStreamChecksumBatches(
    velox::test::VectorMaker& vectorMaker,
    int numBatches,
    int rowsPerBatch) {
  std::vector<RowVectorPtr> batches;
  batches.reserve(numBatches);
  for (int batch = 0; batch < numBatches; ++batch) {
    std::vector<int64_t> keys(rowsPerBatch);
    std::vector<int32_t> values(rowsPerBatch);
    for (int i = 0; i < rowsPerBatch; ++i) {
      const int row = batch * rowsPerBatch + i;
      keys[i] = row * 10;
      values[i] = row * 100;
    }
    batches.push_back(vectorMaker.rowVector(
        {"key", "value"},
        {vectorMaker.flatVector<int64_t>(keys),
         vectorMaker.flatVector<int32_t>(values)}));
  }
  return batches;
}
} // namespace

enum class ProjectionOutput { kStreams, kRows };

struct ChecksumTestParam {
  TestParam reader;
  ProjectionOutput output;
};

class NimbleIndexProjectorChecksumTest
    : public NimbleIndexProjectorTestBase,
      public ::testing::WithParamInterface<ChecksumTestParam> {
 protected:
  struct ProjectionSummary {
    std::vector<bool> responseHasData;
  };

  TestParam currentTestParam() const override {
    return GetParam().reader;
  }

  // Creates a projector whose reader options ask it to verify stream checksums.
  std::unique_ptr<NimbleIndexProjector> createVerifyingProjector(
      const std::vector<Subfield>& projectedSubfields) {
    return createProjectorWithFileHandle(
        projectedSubfields,
        makeFileHandle(),
        /*setDataIoStats=*/true,
        /*setMetadataIoStats=*/true,
        /*setIndexIoStats=*/true,
        /*cacheData=*/false,
        /*verifyStreamChecksums=*/true);
  }

  ProjectionSummary project(
      NimbleIndexProjector& projector,
      const index::IndexLookup::LookupRequest& request,
      const NimbleIndexProjector::Options& options) {
    ProjectionSummary summary;
    if (GetParam().output == ProjectionOutput::kStreams) {
      auto result = projector.projectStreams(request, options);
      summary.responseHasData.reserve(result.responses.size());
      for (const auto& response : result.responses) {
        summary.responseHasData.push_back(!response.slices.empty());
      }
      return summary;
    }

    auto result = projectRows(projector, request, options);
    NIMBLE_CHECK_NOT_NULL(result.values);
    summary.responseHasData.reserve(result.responses.size());
    for (const auto& response : result.responses) {
      summary.responseHasData.push_back(response.size > 0);
    }
    return summary;
  }

  // Projects `request` and returns the rows of each response, decoded. Each
  // key bound must select rows of a single stripe.
  std::vector<VectorPtr> projectValues(
      NimbleIndexProjector& projector,
      const index::IndexLookup::LookupRequest& request) {
    std::vector<VectorPtr> values;
    if (GetParam().output == ProjectionOutput::kStreams) {
      auto result = projector.projectStreams(request, {});
      for (const auto& response : result.responses) {
        NIMBLE_CHECK_EQ(
            response.slices.size(),
            1,
            "Each key bound must select rows of a single stripe");
        values.push_back(
            deserializeProjectedSlice(projector, response.slices[0]));
      }
      return values;
    }
    auto result = projectRows(projector, request, {});
    for (const auto& response : result.responses) {
      values.push_back(result.values->slice(response.offset, response.size));
    }
    return values;
  }

  // What a projection returns, in a form two projections can be compared by:
  // the bytes of every slice for kStreams, the rows and how the responses
  // split them for kRows.
  struct ProjectedOutput {
    std::vector<std::vector<std::string>> slices;
    VectorPtr values;
    std::vector<std::pair<vector_size_t, vector_size_t>> responseRows;
  };

  ProjectedOutput projectOutput(
      NimbleIndexProjector& projector,
      const index::IndexLookup::LookupRequest& request) {
    ProjectedOutput output;
    if (GetParam().output == ProjectionOutput::kStreams) {
      auto result = projector.projectStreams(request, {});
      for (const auto& response : result.responses) {
        auto& slices = output.slices.emplace_back();
        for (const auto& slice : response.slices) {
          const auto coalesced = coalesceChunkSlice(slice);
          slices.emplace_back(
              reinterpret_cast<const char*>(coalesced.data()),
              coalesced.length());
        }
      }
      return output;
    }
    auto result = projectRows(projector, request, {});
    output.values = result.values;
    for (const auto& response : result.responses) {
      output.responseRows.emplace_back(response.offset, response.size);
    }
    return output;
  }

  static void expectSameOutput(
      const ProjectedOutput& actual,
      const ProjectedOutput& expected) {
    EXPECT_EQ(actual.slices, expected.slices);
    EXPECT_EQ(actual.responseRows, expected.responseRows);
    ASSERT_EQ(actual.values == nullptr, expected.values == nullptr);
    if (expected.values != nullptr) {
      velox::test::assertEqualVectors(expected.values, actual.values);
    }
  }

 public:
  static std::vector<ChecksumTestParam> getTestParams() {
    std::vector<ChecksumTestParam> params;
    for (const auto reader : NimbleIndexProjectorTestBase::getTestParams()) {
      for (const auto output :
           {ProjectionOutput::kStreams, ProjectionOutput::kRows}) {
        params.push_back({reader, output});
      }
    }
    return params;
  }
};

TEST_P(NimbleIndexProjectorChecksumTest, streamChecksumVerificationPasses) {
  auto batch = makeStreamChecksumBatch(*vectorMaker_, 200);
  writeData(
      {batch},
      {"key"},
      /*flatMapColumns=*/{},
      /*stripeSize=*/4 << 10,
      /*enableStreamDeduplication=*/true,
      /*compactRowCountEncoding=*/false,
      /*chunkCompressionType=*/CompressionType::Uncompressed,
      /*skipConstantFlatMapInMapStreams=*/false,
      /*enableChunking=*/true,
      /*enableStreamChecksums=*/true);

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");
  auto projector = createVerifyingProjector(subfields);

  auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});
  const auto request = index::IndexLookup::LookupRequest::rangeScan(
      {makePointLookup(rowType, {"key"}, 50)});
  auto result = project(*projector, *request, {});

  ASSERT_EQ(result.responseHasData.size(), 1);
  EXPECT_TRUE(result.responseHasData[0]);
}

// Flipping a byte inside a projected stream must surface as a checksum
// mismatch rather than as decoded garbage.
TEST_P(NimbleIndexProjectorChecksumTest, streamChecksumDetectsCorruptedStream) {
  auto batch = makeStreamChecksumBatch(*vectorMaker_, 200);
  writeData(
      {batch},
      {"key"},
      /*flatMapColumns=*/{},
      /*stripeSize=*/1 << 20,
      /*enableStreamDeduplication=*/true,
      /*compactRowCountEncoding=*/false,
      /*chunkCompressionType=*/CompressionType::Uncompressed,
      /*skipConstantFlatMapInMapStreams=*/false,
      /*enableChunking=*/true,
      /*enableStreamChecksums=*/true);

  ASSERT_NO_FATAL_FAILURE(corruptProjectedStreams());

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");
  auto projector = createVerifyingProjector(subfields);

  auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});
  const auto request = index::IndexLookup::LookupRequest::rangeScan(
      {makePointLookup(rowType, {"key"}, 50)});
  NIMBLE_ASSERT_THROW(
      project(*projector, *request, {}), "Stream checksum mismatch");
}

// A projection that co-loads stripe key streams verifies them like the streams
// it projects, so flipping a byte of a key stream fails it.
TEST_P(
    NimbleIndexProjectorChecksumTest,
    streamChecksumDetectsCorruptedStripeKeyStream) {
  writeStripeKeyStreamData(
      makeEvenKeyBatches(*vectorMaker_, /*numBatches=*/3),
      /*enableStreamChecksums=*/true);
  std::vector<Subfield> subfields;
  subfields.emplace_back("value");
  const auto rowType = ROW({{"key", BIGINT()}, {"value", INTEGER()}});
  auto request = index::IndexLookup::LookupRequest::rangeScan(
      {makePointLookup(rowType, {"key"}, 10)});
  const NimbleIndexProjector::Options options{};
  EXPECT_THAT(
      project(*createVerifyingProjector(subfields), *request, options)
          .responseHasData,
      ::testing::ElementsAre(true));

  // The key stream is stream 0 of each stripe.
  {
    const auto tablet = openSinkTablet();
    const auto stripe = tablet->stripeIdentifier(0);
    std::vector<TabletReader::StreamMetadata> locations(
        tablet->streamCount(stripe));
    tablet->streamLocations(stripe, locations);
    ASSERT_GT(locations[0].size, 0);
    const auto byteOffset =
        tablet->stripeOffset(0) + locations[0].offset + locations[0].size / 2;
    sinkData_[byteOffset] = static_cast<char>(sinkData_[byteOffset] ^ 0xFF);
  }
  resetReaders();
  NIMBLE_ASSERT_FILE_THROW(
      project(*createVerifyingProjector(subfields), *request, options),
      "stripe 0, cluster index key stream");
}

// A co-load reads and verifies the key stream of each stripe that it reads. A
// range with its bounds in the first and the last stripe reads the stripe
// between them with its key stream, so a corrupted key stream there fails the
// range, as it fails the lookup of a key in that stripe. A lookup that reads
// no row of that stripe does not read it.
TEST_P(
    NimbleIndexProjectorChecksumTest,
    coLoadVerifiesKeyStreamsOfStripesBetweenBounds) {
  writeStripeKeyStreamData(
      makeEvenKeyBatches(*vectorMaker_, /*numBatches=*/3),
      /*enableStreamChecksums=*/true);
  std::vector<Subfield> subfields;
  subfields.emplace_back("value");
  const auto rowType = ROW({{"key", BIGINT()}, {"value", INTEGER()}});
  // Stripe 1 holds keys 200 to 398, and its key stream is its stream 0.
  {
    const auto tablet = openSinkTablet();
    const auto stripe = tablet->stripeIdentifier(1);
    std::vector<TabletReader::StreamMetadata> locations(
        tablet->streamCount(stripe));
    tablet->streamLocations(stripe, locations);
    ASSERT_GT(locations[0].size, 0);
    const auto byteOffset =
        tablet->stripeOffset(1) + locations[0].offset + locations[0].size / 2;
    sinkData_[byteOffset] = static_cast<char>(sinkData_[byteOffset] ^ 0xFF);
  }
  resetReaders();

  const NimbleIndexProjector::Options options{};
  auto request = index::IndexLookup::LookupRequest::rangeScan(
      {makeRangeLookup(rowType, {"key"}, 190, 410)});
  NIMBLE_ASSERT_FILE_THROW(
      project(*createVerifyingProjector(subfields), *request, options),
      "stripe 1, cluster index key stream");
  request = index::IndexLookup::LookupRequest::rangeScan(
      {makePointLookup(rowType, {"key"}, 300)});
  NIMBLE_ASSERT_FILE_THROW(
      project(*createVerifyingProjector(subfields), *request, options),
      "stripe 1, cluster index key stream");
  request = index::IndexLookup::LookupRequest::rangeScan(
      {makePointLookup(rowType, {"key"}, 100)});
  EXPECT_THAT(
      project(*createVerifyingProjector(subfields), *request, options)
          .responseHasData,
      ::testing::ElementsAre(true));
}

// A co-load names a corrupted projected stream by the stripe it is in, not by
// the position of the stripe in the co-load.
TEST_P(
    NimbleIndexProjectorChecksumTest,
    coLoadNamesStripeOfCorruptedProjectedStream) {
  writeStripeKeyStreamData(
      makeEvenKeyBatches(*vectorMaker_, /*numBatches=*/3),
      /*enableStreamChecksums=*/true);
  // Stripe 1 holds keys 200 to 398. Flips a byte of each of its column streams
  // and leaves its key stream, stream 0, intact. Streams that the writer
  // deduplicated share one region, which is flipped once.
  {
    const auto tablet = openSinkTablet();
    const auto stripe = tablet->stripeIdentifier(1);
    std::vector<TabletReader::StreamMetadata> locations(
        tablet->streamCount(stripe));
    tablet->streamLocations(stripe, locations);
    std::set<uint64_t> flippedOffsets;
    for (size_t streamId = 1; streamId < locations.size(); ++streamId) {
      const auto& location = locations[streamId];
      if (location.size == 0) {
        continue;
      }
      const auto byteOffset =
          tablet->stripeOffset(1) + location.offset + location.size / 2;
      if (flippedOffsets.insert(byteOffset).second) {
        sinkData_[byteOffset] = static_cast<char>(sinkData_[byteOffset] ^ 0xFF);
      }
    }
    ASSERT_FALSE(flippedOffsets.empty());
  }
  resetReaders();

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");
  const auto rowType = ROW({{"key", BIGINT()}, {"value", INTEGER()}});
  // The co-load reads only stripe 1, at its first position.
  auto request = index::IndexLookup::LookupRequest::rangeScan(
      {makePointLookup(rowType, {"key"}, 300)});
  NIMBLE_ASSERT_FILE_THROW(
      project(*createVerifyingProjector(subfields), *request, {}),
      ": stripe 1, stream ");
}

// A trailer is checked as part of its stream: flipping a byte of it, with the
// stream's own bytes intact, must fail verification too.
TEST_P(
    NimbleIndexProjectorChecksumTest,
    streamChecksumDetectsCorruptedTrailer) {
  auto batch = makeStreamChecksumBatch(*vectorMaker_, 200);
  writeData(
      {batch},
      {"key"},
      /*flatMapColumns=*/{},
      /*stripeSize=*/1 << 20,
      /*enableStreamDeduplication=*/true,
      /*compactRowCountEncoding=*/false,
      /*chunkCompressionType=*/CompressionType::Uncompressed,
      /*skipConstantFlatMapInMapStreams=*/false,
      /*enableChunking=*/true,
      /*enableStreamChecksums=*/true);

  ASSERT_NO_FATAL_FAILURE(corruptStreamTrailers());

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");
  auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});
  const auto request = index::IndexLookup::LookupRequest::rangeScan(
      {makePointLookup(rowType, {"key"}, 50)});
  NIMBLE_ASSERT_THROW(
      project(*createVerifyingProjector(subfields), *request, {}),
      "Stream checksum mismatch");

  // A projector that does not verify ignores the trailers.
  const auto values = projectValues(*createProjector(subfields), *request);
  ASSERT_EQ(values.size(), 1);
  velox::test::assertEqualVectors(
      vectorMaker_->rowVector(
          {"value"}, {vectorMaker_->flatVector<int32_t>({500})}),
      values[0]);
}

// One projector turns verification on and off between requests, as a cached
// iterator does for lookups with different verify_checksums.
TEST_P(
    NimbleIndexProjectorChecksumTest,
    setVerifyStreamChecksumsTogglesVerification) {
  auto batch = makeStreamChecksumBatch(*vectorMaker_, 200);
  writeData(
      {batch},
      {"key"},
      /*flatMapColumns=*/{},
      /*stripeSize=*/1 << 20,
      /*enableStreamDeduplication=*/true,
      /*compactRowCountEncoding=*/false,
      /*chunkCompressionType=*/CompressionType::Uncompressed,
      /*skipConstantFlatMapInMapStreams=*/false,
      /*enableChunking=*/true,
      /*enableStreamChecksums=*/true);

  // The trailers are corrupt and the streams intact, so a verifying request
  // fails and an unverified one reads the value.
  ASSERT_NO_FATAL_FAILURE(corruptStreamTrailers());

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");
  auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});
  const auto request = index::IndexLookup::LookupRequest::rangeScan(
      {makePointLookup(rowType, {"key"}, 50)});
  const auto expectUnverified = [&](NimbleIndexProjector& projector) {
    const auto values = projectValues(projector, *request);
    ASSERT_EQ(values.size(), 1);
    velox::test::assertEqualVectors(
        vectorMaker_->rowVector(
            {"value"}, {vectorMaker_->flatVector<int32_t>({500})}),
        values[0]);
  };

  auto projector = createProjector(subfields);
  expectUnverified(*projector);
  projector->setVerifyStreamChecksums(true);
  NIMBLE_ASSERT_THROW(
      project(*projector, *request, {}), "Stream checksum mismatch");
  projector->setVerifyStreamChecksums(false);
  expectUnverified(*projector);

  auto verifyingProjector = createVerifyingProjector(subfields);
  verifyingProjector->setVerifyStreamChecksums(false);
  expectUnverified(*verifyingProjector);
  verifyingProjector->setVerifyStreamChecksums(true);
  NIMBLE_ASSERT_THROW(
      project(*verifyingProjector, *request, {}), "Stream checksum mismatch");
}

// Toggles verification at random between point lookups and range scans on one
// projector: each request verifies exactly when the setting before it says so.
TEST_P(
    NimbleIndexProjectorChecksumTest,
    randomVerifyStreamChecksumsTogglesWithLookupsAndScans) {
  constexpr int kNumRows{200};
  auto batch = makeStreamChecksumBatch(*vectorMaker_, kNumRows);
  writeData(
      {batch},
      {"key"},
      /*flatMapColumns=*/{},
      /*stripeSize=*/1 << 20,
      /*enableStreamDeduplication=*/true,
      /*compactRowCountEncoding=*/false,
      /*chunkCompressionType=*/CompressionType::Uncompressed,
      /*skipConstantFlatMapInMapStreams=*/false,
      /*enableChunking=*/true,
      /*enableStreamChecksums=*/true);

  // The trailers are corrupt and the streams intact, so a verifying request
  // fails and an unverified one reads the values.
  ASSERT_NO_FATAL_FAILURE(corruptStreamTrailers());

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");
  const auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});
  auto projector = createProjector(subfields);
  constexpr uint32_t kSeed{20'261'108};
  std::mt19937 random{kSeed};
  for (int iteration = 0; iteration < 100; ++iteration) {
    const bool verify = random() % 2 == 0;
    const bool scan = random() % 2 == 0;
    // A scan reads 5 rows. Its upper key falls between two keys, so the scan
    // reads the same rows whether the bound is inclusive or exclusive.
    const int firstRow = static_cast<int>(random() % (kNumRows - 5));
    const int numRows = scan ? 5 : 1;
    SCOPED_TRACE(
        fmt::format(
            "seed {}, iteration {}, verify {}, scan {}, firstRow {}",
            kSeed,
            iteration,
            verify,
            scan,
            firstRow));
    projector->setVerifyStreamChecksums(verify);
    const auto request = index::IndexLookup::LookupRequest::rangeScan(
        {scan ? makeRangeLookup(
                    rowType,
                    {"key"},
                    firstRow * 10,
                    (firstRow + numRows - 1) * 10 + 5)
              : makePointLookup(rowType, {"key"}, firstRow * 10)});
    if (verify) {
      NIMBLE_ASSERT_THROW(
          project(*projector, *request, {}), "Stream checksum mismatch");
      continue;
    }
    std::vector<int32_t> expected(numRows);
    for (int row = 0; row < numRows; ++row) {
      expected[row] = (firstRow + row) * 100;
    }
    const auto values = projectValues(*projector, *request);
    ASSERT_EQ(values.size(), 1);
    velox::test::assertEqualVectors(
        vectorMaker_->rowVector(
            {"value"}, {vectorMaker_->flatVector<int32_t>(expected)}),
        values[0]);
  }
}

// A trailer this reader cannot find a checksum in, such as one a newer writer
// filled with field kinds it does not know, leaves the file unverified: the
// projection skips the trailers and reads the streams as they are.
TEST_P(
    NimbleIndexProjectorChecksumTest,
    streamTrailerWithoutChecksumIsReadUnverified) {
  auto batch = makeStreamChecksumBatch(*vectorMaker_, 200);
  writeData(
      {batch},
      {"key"},
      /*flatMapColumns=*/{},
      /*stripeSize=*/1 << 20,
      /*enableStreamDeduplication=*/true,
      /*compactRowCountEncoding=*/false,
      /*chunkCompressionType=*/CompressionType::Uncompressed,
      /*skipConstantFlatMapInMapStreams=*/false,
      /*enableChunking=*/true,
      /*enableStreamChecksums=*/true);

  // Corrupt the trailers first, while they are still checksums, so that a
  // projector that verified anyway would fail.
  ASSERT_NO_FATAL_FAILURE(corruptStreamTrailers());
  ASSERT_NO_FATAL_FAILURE(setFirstStreamTrailerFieldKind(/*kind=*/200));
  const auto streamTrailerLayout =
      openSinkTablet()->properties().streamTrailerLayout();
  ASSERT_EQ(
      streamTrailerLayout.fields(),
      (std::vector<StreamTrailerField>{
          {static_cast<StreamTrailerFieldKind>(200),
           StreamTrailerLayout::kChecksum32Size}}));
  ASSERT_FALSE(streamTrailerLayout.checksumOffset().has_value());

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");
  auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});
  const auto request = index::IndexLookup::LookupRequest::rangeScan(
      {makePointLookup(rowType, {"key"}, 50)});
  const auto values =
      projectValues(*createVerifyingProjector(subfields), *request);
  ASSERT_EQ(values.size(), 1);
  velox::test::assertEqualVectors(
      vectorMaker_->rowVector(
          {"value"}, {vectorMaker_->flatVector<int32_t>({500})}),
      values[0]);
}

// A reader that asks to verify still reads a file written without checksums:
// the file is read unverified, so turning verification on ahead of the writers
// does not fail reads of older files.
TEST_P(
    NimbleIndexProjectorChecksumTest,
    streamChecksumVerificationSkipsFileWithoutChecksums) {
  auto batch = makeStreamChecksumBatch(*vectorMaker_, 100);
  writeData({batch}, {"key"});

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");
  auto projector = createVerifyingProjector(subfields);

  auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});
  const auto request = index::IndexLookup::LookupRequest::rangeScan(
      {makePointLookup(rowType, {"key"}, 50)});

  auto result = project(*projector, *request, {});
  ASSERT_EQ(result.responseHasData.size(), 1);
  EXPECT_TRUE(result.responseHasData[0]);
}

// The file's checksum type is resolved only to verify. A type this binary
// cannot build fails a projector that verifies, when it is created, and is
// ignored by one that does not.
TEST_P(
    NimbleIndexProjectorChecksumTest,
    streamChecksumTypeResolvedOnlyWhenVerifying) {
  auto batch = makeStreamChecksumBatch(*vectorMaker_, 100);
  writeData(
      {batch},
      {"key"},
      /*flatMapColumns=*/{},
      /*stripeSize=*/1 << 20,
      /*enableStreamDeduplication=*/true,
      /*compactRowCountEncoding=*/false,
      /*chunkCompressionType=*/CompressionType::Uncompressed,
      /*skipConstantFlatMapInMapStreams=*/false,
      /*enableChunking=*/true,
      /*enableStreamChecksums=*/true);
  // The checksum type byte follows the footer size and compression type in the
  // postscript, and the reader copies it without validation.
  sinkData_[sinkData_.size() - kPostscriptSize + kPostscriptChecksumedSize] =
      static_cast<char>(200);

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");
  NIMBLE_ASSERT_THROW(
      createVerifyingProjector(subfields), "Unsupported checksum type");

  auto projector = createProjector(subfields);
  auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});
  const auto request = index::IndexLookup::LookupRequest::rangeScan(
      {makePointLookup(rowType, {"key"}, 50)});
  auto result = project(*projector, *request, {});
  ASSERT_EQ(result.responseHasData.size(), 1);
  EXPECT_TRUE(result.responseHasData[0]);
}

// Exercises the projector against a file of several stripe groups in both
// stripe-group layouts, with compressed chunks and more than one key range,
// rather than the single-stripe uncompressed shape the other tests use.
TEST_P(
    NimbleIndexProjectorChecksumTest,
    streamChecksumsAcrossStripeGroupsAndLayouts) {
  for (const auto layout :
       {StripeGroup::EncodingLayout::kRaw,
        StripeGroup::EncodingLayout::kStreamMajor}) {
    SCOPED_TRACE(fmt::format("layout={}", toString(layout)));
    auto batches = makeStreamChecksumBatches(
        *vectorMaker_, /*numBatches=*/16, /*rowsPerBatch=*/250);
    writeData(
        batches,
        {"key"},
        /*flatMapColumns=*/{},
        /*stripeSize=*/1 << 10,
        /*enableStreamDeduplication=*/true,
        /*compactRowCountEncoding=*/false,
        /*chunkCompressionType=*/CompressionType::Zstd,
        /*skipConstantFlatMapInMapStreams=*/false,
        /*enableChunking=*/true,
        /*enableStreamChecksums=*/true,
        layout,
        /*metadataFlushThreshold=*/200);

    {
      auto tablet = openSinkTablet();
      ASSERT_GT(tablet->stripeCount(), 1);
      ASSERT_GT(
          tablet->stripeIdentifier(tablet->stripeCount() - 1)
              .stripeGroup()
              ->index(),
          0);
      ASSERT_TRUE(tablet->properties()
                      .streamTrailerLayout()
                      .checksumOffset()
                      .has_value());
    }

    std::vector<Subfield> subfields;
    subfields.emplace_back("value");
    auto projector = createVerifyingProjector(subfields);

    // The first and last rows, in the first and last stripe groups.
    auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});
    const auto request = index::IndexLookup::LookupRequest::rangeScan(
        {makePointLookup(rowType, {"key"}, 0),
         makePointLookup(rowType, {"key"}, 39'990)});
    const auto values = projectValues(*projector, *request);
    ASSERT_EQ(values.size(), 2);
    velox::test::assertEqualVectors(
        vectorMaker_->rowVector(
            {"value"}, {vectorMaker_->flatVector<int32_t>({0})}),
        values[0]);
    velox::test::assertEqualVectors(
        vectorMaker_->rowVector(
            {"value"}, {vectorMaker_->flatVector<int32_t>({399'900})}),
        values[1]);
  }
}

// A reused projector reads more stripes, and so more streams, on each call
// here. Every call must check exactly the streams it reads, each against its
// own trailer.
TEST_P(
    NimbleIndexProjectorChecksumTest,
    streamChecksumsAcrossRepeatedProjectCalls) {
  // One stripe per 100-row batch.
  auto batches = makeStreamChecksumBatches(
      *vectorMaker_, /*numBatches=*/4, /*rowsPerBatch=*/100);
  writeData(
      batches,
      {"key"},
      /*flatMapColumns=*/{},
      /*stripeSize=*/1 << 10,
      /*enableStreamDeduplication=*/true,
      /*compactRowCountEncoding=*/false,
      /*chunkCompressionType=*/CompressionType::Uncompressed,
      /*skipConstantFlatMapInMapStreams=*/false,
      /*enableChunking=*/true,
      /*enableStreamChecksums=*/true);
  ASSERT_EQ(openSinkTablet()->stripeCount(), 4);

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");
  auto projector = createVerifyingProjector(subfields);
  auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});

  // Call N looks up rows in N + 1 different stripes.
  const std::vector<int> rows{350, 5, 150};
  for (size_t call = 0; call < rows.size(); ++call) {
    SCOPED_TRACE(fmt::format("call={}", call));
    std::vector<velox::serializer::EncodedKeyBounds> keyBounds;
    for (size_t i = 0; i <= call; ++i) {
      keyBounds.push_back(makePointLookup(rowType, {"key"}, rows[i] * 10));
    }
    const auto request =
        index::IndexLookup::LookupRequest::rangeScan(std::move(keyBounds));
    const auto values = projectValues(*projector, *request);
    ASSERT_EQ(values.size(), call + 1);
    for (size_t i = 0; i <= call; ++i) {
      velox::test::assertEqualVectors(
          vectorMaker_->rowVector(
              {"value"}, {vectorMaker_->flatVector<int32_t>({rows[i] * 100})}),
          values[i]);
    }
  }
}

// A projector must stay usable after a verification failure: each projection
// clears its DataInput on the way out, so the next call starts from a clean
// index. Only stripe 0 is corrupted, so a later request that reads another
// stripe must still succeed on the same projector.
TEST_P(
    NimbleIndexProjectorChecksumTest,
    streamChecksumFailureLeavesProjectorUsable) {
  // One stripe per 100-row batch.
  auto batches = makeStreamChecksumBatches(
      *vectorMaker_, /*numBatches=*/4, /*rowsPerBatch=*/100);
  writeData(
      batches,
      {"key"},
      /*flatMapColumns=*/{},
      /*stripeSize=*/1 << 10,
      /*enableStreamDeduplication=*/true,
      /*compactRowCountEncoding=*/false,
      /*chunkCompressionType=*/CompressionType::Uncompressed,
      /*skipConstantFlatMapInMapStreams=*/false,
      /*enableChunking=*/true,
      /*enableStreamChecksums=*/true);

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");
  auto projector = createVerifyingProjector(subfields);
  auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});
  const auto firstStripeRequest = index::IndexLookup::LookupRequest::rangeScan(
      {makePointLookup(rowType, {"key"}, 50)});
  const auto lastStripeRequest = index::IndexLookup::LookupRequest::rangeScan(
      {makePointLookup(rowType, {"key"}, 3'500)});

  EXPECT_TRUE(project(*projector, *firstStripeRequest, {}).responseHasData[0]);

  ASSERT_NO_FATAL_FAILURE(corruptProjectedStreams());
  // The error names the stripe the damaged stream is in.
  NIMBLE_ASSERT_FILE_THROW(
      project(*projector, *firstStripeRequest, {}), ": stripe 0, stream ");

  auto result = project(*projector, *lastStripeRequest, {});
  ASSERT_EQ(result.responseHasData.size(), 1);
  EXPECT_TRUE(result.responseHasData[0]);
}

// Two columns holding identical values produce byte-identical streams, which
// the writer deduplicates: one copy on disk, trailer included, that both stream
// ids point at. The reader coalesces them into one region and checks it once,
// under the canonical index.
TEST_P(
    NimbleIndexProjectorChecksumTest,
    streamChecksumsWithDeduplicatedStreams) {
  const int numRows = 300;
  std::vector<int64_t> keys(numRows);
  std::vector<int32_t> values(numRows);
  for (int i = 0; i < numRows; ++i) {
    keys[i] = i * 10;
    values[i] = i * 100;
  }
  // valueA and valueB are identical, so their streams deduplicate.
  auto batch = vectorMaker_->rowVector(
      {"key", "valueA", "valueB"},
      {vectorMaker_->flatVector<int64_t>(keys),
       vectorMaker_->flatVector<int32_t>(values),
       vectorMaker_->flatVector<int32_t>(values)});
  writeData(
      {batch},
      {"key"},
      /*flatMapColumns=*/{},
      /*stripeSize=*/1 << 20,
      /*enableStreamDeduplication=*/true,
      /*compactRowCountEncoding=*/false,
      /*chunkCompressionType=*/CompressionType::Uncompressed,
      /*skipConstantFlatMapInMapStreams=*/false,
      /*enableChunking=*/true,
      /*enableStreamChecksums=*/true);

  ASSERT_GT(countDeduplicatedStreams(), 0);

  std::vector<Subfield> subfields;
  subfields.emplace_back("valueA");
  subfields.emplace_back("valueB");
  auto projector = createVerifyingProjector(subfields);

  auto rowType =
      ROW({"key", "valueA", "valueB"}, {BIGINT(), INTEGER(), INTEGER()});
  const auto request = index::IndexLookup::LookupRequest::rangeScan(
      {makePointLookup(rowType, {"key"}, 50)});
  auto result = project(*projector, *request, {});
  ASSERT_EQ(result.responseHasData.size(), 1);
  EXPECT_TRUE(result.responseHasData[0]);
}

// Flat maps are the shape this feature ships against: one stream per key, so a
// stripe carries many more streams than a flat schema, several of them
// byte-identical in-map bitmaps that the writer deduplicates. Verification has
// to hold across that whole topology, not just a two-column file.
TEST_P(NimbleIndexProjectorChecksumTest, streamChecksumsWithFlatMapColumns) {
  constexpr vector_size_t kRows{256};
  constexpr int kKeysPerRow{3};
  const folly::F14FastMap<std::string, std::set<std::string>> flatMapColumns = {
      {"features", {"a", "b", "c"}}};

  std::vector<int64_t> keys(kRows);
  for (vector_size_t row = 0; row < kRows; ++row) {
    keys[row] = row * 10;
  }

  auto offsets = allocateOffsets(kRows, leafPool_.get());
  auto sizes = allocateSizes(kRows, leafPool_.get());
  auto* rawOffsets = offsets->asMutable<vector_size_t>();
  auto* rawSizes = sizes->asMutable<vector_size_t>();
  const vector_size_t numEntries = kRows * kKeysPerRow;
  auto mapKeys = BaseVector::create<FlatVector<StringView>>(
      VARCHAR(), numEntries, leafPool_.get());
  auto mapValues = BaseVector::create<FlatVector<int64_t>>(
      BIGINT(), numEntries, leafPool_.get());

  // Every row carries all three keys, so the three in-map bitmaps are
  // identical and deduplicate against each other, while the value streams
  // differ.
  static constexpr std::array<const char*, kKeysPerRow> kKeys{"a", "b", "c"};
  vector_size_t entry{0};
  for (vector_size_t row = 0; row < kRows; ++row) {
    rawOffsets[row] = entry;
    rawSizes[row] = kKeysPerRow;
    for (int k = 0; k < kKeysPerRow; ++k) {
      mapKeys->set(entry, StringView{kKeys[k]});
      mapValues->set(entry, row * 100 + k);
      ++entry;
    }
  }
  ASSERT_EQ(entry, numEntries);

  auto features = std::make_shared<MapVector>(
      leafPool_.get(),
      MAP(VARCHAR(), BIGINT()),
      nullptr,
      kRows,
      offsets,
      sizes,
      mapKeys,
      mapValues);
  auto batch = vectorMaker_->rowVector(
      {"key", "features"}, {vectorMaker_->flatVector<int64_t>(keys), features});

  writeData(
      {batch},
      {"key"},
      flatMapColumns,
      /*stripeSize=*/1 << 20,
      /*enableStreamDeduplication=*/true,
      /*compactRowCountEncoding=*/false,
      /*chunkCompressionType=*/CompressionType::Uncompressed,
      /*skipConstantFlatMapInMapStreams=*/false,
      /*enableChunking=*/true,
      /*enableStreamChecksums=*/true);

  // A flat map is projected per key, which is what produces one stream per
  // key on the read side.
  std::vector<Subfield> subfields;
  subfields.emplace_back("features[\"a\"]");
  subfields.emplace_back("features[\"b\"]");
  subfields.emplace_back("features[\"c\"]");
  auto projector = createVerifyingProjector(subfields);

  auto rowType = ROW({"key", "features"}, {BIGINT(), MAP(VARCHAR(), BIGINT())});
  const auto request = index::IndexLookup::LookupRequest::rangeScan(
      {makePointLookup(rowType, {"key"}, 500)});
  auto result = project(*projector, *request, {});
  ASSERT_EQ(result.responseHasData.size(), 1);
  EXPECT_TRUE(result.responseHasData[0]);

  // And a corrupted flat-map stream is still caught.
  ASSERT_NO_FATAL_FAILURE(corruptProjectedStreams());
  auto corruptedProjector = createVerifyingProjector(subfields);
  NIMBLE_ASSERT_THROW(
      project(*corruptedProjector, *request, {}), "Stream checksum mismatch");
}

// Checksums present but verification off: reads proceed and corruption goes
// undetected. Pins that the write-side option alone changes nothing on read.
TEST_P(
    NimbleIndexProjectorChecksumTest,
    streamChecksumsUnusedWhenVerificationOff) {
  auto batch = makeStreamChecksumBatch(*vectorMaker_, 100);
  writeData(
      {batch},
      {"key"},
      /*flatMapColumns=*/{},
      /*stripeSize=*/1 << 20,
      /*enableStreamDeduplication=*/true,
      /*compactRowCountEncoding=*/false,
      /*chunkCompressionType=*/CompressionType::Uncompressed,
      /*skipConstantFlatMapInMapStreams=*/false,
      /*enableChunking=*/true,
      /*enableStreamChecksums=*/true);

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");
  auto projector = createProjector(subfields);

  auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});
  const auto request = index::IndexLookup::LookupRequest::rangeScan(
      {makePointLookup(rowType, {"key"}, 50)});
  auto result = project(*projector, *request, {});
  ASSERT_EQ(result.responseHasData.size(), 1);
  EXPECT_TRUE(result.responseHasData[0]);
}

// Verification must not change what a projection returns. Over a file with
// stream checksums, a verifying projector and one that does not verify both
// return exactly what a projector returns over the same rows written without
// checksums, so no trailer byte leaks into a projected stream.
TEST_P(
    NimbleIndexProjectorChecksumTest,
    streamChecksumVerificationIsTransparent) {
  const auto batches = makeStreamChecksumBatches(
      *vectorMaker_, /*numBatches=*/16, /*rowsPerBatch=*/250);
  auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});
  const auto request = index::IndexLookup::LookupRequest::rangeScan(
      {makePointLookup(rowType, {"key"}, 10),
       makeRangeLookup(rowType, {"key"}, 9'000, 21'000),
       makePointLookup(rowType, {"key"}, 39'990)});
  std::vector<Subfield> subfields;
  subfields.emplace_back("value");

  for (const auto layout :
       {StripeGroup::EncodingLayout::kRaw,
        StripeGroup::EncodingLayout::kStreamMajor}) {
    SCOPED_TRACE(fmt::format("layout={}", toString(layout)));
    const auto writeFile = [&](bool enableStreamChecksums) {
      writeData(
          batches,
          {"key"},
          /*flatMapColumns=*/{},
          /*stripeSize=*/1 << 10,
          /*enableStreamDeduplication=*/true,
          /*compactRowCountEncoding=*/false,
          /*chunkCompressionType=*/CompressionType::Zstd,
          /*skipConstantFlatMapInMapStreams=*/false,
          /*enableChunking=*/true,
          enableStreamChecksums,
          layout);
    };
    writeFile(/*enableStreamChecksums=*/false);
    auto withoutChecksums = sinkData_;
    writeFile(/*enableStreamChecksums=*/true);
    ASSERT_TRUE(
        openSinkTablet()
            ->properties()
            .streamTrailerLayout()
            .checksumOffset()
            .has_value());

    const auto verified =
        projectOutput(*createVerifyingProjector(subfields), *request);
    const auto unverified =
        projectOutput(*createProjector(subfields), *request);
    setFile(std::move(withoutChecksums));
    const auto expected = projectOutput(*createProjector(subfields), *request);

    if (GetParam().output == ProjectionOutput::kStreams) {
      ASSERT_EQ(expected.slices.size(), 3);
      for (const auto& slices : expected.slices) {
        EXPECT_FALSE(slices.empty());
      }
    } else {
      // 1200 rows from the range, one from each point lookup.
      ASSERT_EQ(expected.values->size(), 1'202);
    }
    ASSERT_NO_FATAL_FAILURE(expectSameOutput(verified, expected));
    ASSERT_NO_FATAL_FAILURE(expectSameOutput(unverified, expected));
  }
}

// A newer writer may put fields this reader does not know around the checksum
// in the stream trailer, which the reader skips by their declared size. The
// writer only ever emits a bare checksum, so this file is built by hand. Each
// stream is followed by a stream outside the schema whose bytes are exactly
// such a trailer: two filler bytes, the checksum, then one more filler byte.
// The properties declare that layout.
TEST_P(
    NimbleIndexProjectorChecksumTest,
    streamTrailerChecksumAmongUnknownFieldsVerifies) {
  constexpr vector_size_t kRows{100};
  constexpr uint8_t kLeadingFillerSize{2};
  constexpr uint8_t kTrailingFillerSize{1};
  constexpr uint32_t kTrailerSize = kLeadingFillerSize +
      StreamTrailerLayout::kChecksum32Size + kTrailingFillerSize;
  const auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});
  const auto batch = vectorMaker_->rowVector(
      {"key", "value"},
      {vectorMaker_->flatVector<int64_t>(
           kRows, [](auto row) { return row * 10; }),
       vectorMaker_->flatVector<int32_t>(
           kRows, [](auto row) { return row * 100; })});

  Serializer serializer{
      SerializerOptions{.version = SerializationVersion::kSerialization},
      rowType,
      leafPool_.get()};
  const std::string serialized{
      serializer.serialize(batch, OrderedRanges::of(0, kRows))};
  serde::StreamDataParser parser{leafPool_.get()};
  ASSERT_EQ(parser.initialize(serialized), kRows);
  Buffer buffer{*leafPool_};
  std::vector<Stream> streams;
  parser.iterateStreams([&](uint32_t streamOffset,
                            std::string_view streamData) {
    ChunkedStreamWriter chunkWriter{buffer};
    streams.push_back(
        {.offset = streamOffset,
         .chunks = {
             {.rowCount = kRows, .content = chunkWriter.encode(streamData)}}});
  });

  // Ids past every schema stream's are never projected.
  uint32_t nextTrailerStreamId{0};
  for (const auto& stream : streams) {
    nextTrailerStreamId = std::max(nextTrailerStreamId, stream.offset + 1);
  }
  auto checksum = ChecksumFactory::create(ChecksumType::XXH3_64);
  std::vector<Stream> streamsWithTrailers;
  std::vector<uint32_t> schemaStreamIds;
  for (auto& stream : streams) {
    std::string streamBytes;
    for (const auto& content : stream.chunks[0].content) {
      streamBytes.append(content);
    }
    const auto streamId = stream.offset;
    streamsWithTrailers.push_back(std::move(stream));
    if (streamBytes.empty()) {
      continue;
    }
    auto* trailer = buffer.reserve(kTrailerSize);
    std::memset(trailer, 0x5a, kTrailerSize);
    const auto streamChecksum = checksum->computeChecksum32(streamBytes);
    for (uint32_t i = 0; i < StreamTrailerLayout::kChecksum32Size; ++i) {
      trailer[kLeadingFillerSize + i] =
          static_cast<char>(streamChecksum >> (8 * i));
    }
    streamsWithTrailers.push_back(
        {.offset = nextTrailerStreamId++,
         .chunks = {
             {.rowCount = kRows, .content = {{trailer, kTrailerSize}}}}});
    schemaStreamIds.push_back(streamId);
  }
  ASSERT_FALSE(schemaStreamIds.empty());

  sinkData_.clear();
  index::test::TestClusterIndexMetadataWriter indexWriter{
      *leafPool_,
      {"key"},
      {SortOrder{.ascending = true}},
      /*enforceKeyOrder=*/true,
      /*noDuplicateKey=*/true};
  auto writeFile = std::make_unique<InMemoryWriteFile>(&sinkData_);
  auto tabletWriter = TabletWriter::create(
      writeFile.get(),
      *leafPool_,
      {
          .metadataFlushThreshold = 1 << 20,
          .streamDeduplicationEnabled = false,
          .stripeGroupFlushCallback =
              indexWriter.createStripeGroupFlushCallback(),
          .closeCallback = indexWriter.createCloseCallback(),
      });
  std::vector<index::test::KeyChunkSpec> keyChunks;
  keyChunks.reserve(kRows);
  for (vector_size_t row = 0; row < kRows; ++row) {
    auto key = makePointLookup(rowType, {"key"}, row * 10);
    ASSERT_TRUE(key.lowerKey.has_value());
    keyChunks.push_back({.rowCount = 1, .key = *key.lowerKey});
  }
  indexWriter.addStripe(keyChunks);
  tabletWriter->writeStripe(kRows, std::move(streamsWithTrailers));
  const auto schema =
      SchemaReader::getSchema(serializer.schemaBuilder().schemaNodes());
  SchemaSerializer schemaSerializer;
  tabletWriter->writeOptionalSection(
      std::string{kSchemaSection}, schemaSerializer.serialize(*schema));

  // FileProperties only builds the layout this writer emits, so the properties
  // a newer writer would declare are serialized by hand.
  flatbuffers::FlatBufferBuilder propertiesBuilder;
  const std::vector<serialization::StreamTrailerField> trailerFields{
      {/*kind=*/200, kLeadingFillerSize},
      {static_cast<uint8_t>(StreamTrailerFieldKind::kChecksum32),
       StreamTrailerLayout::kChecksum32Size},
      {/*kind=*/201, kTrailingFillerSize}};
  const auto compactEncoding = serialization::CreateCompactEncoding(
      propertiesBuilder, /*row_count=*/true);
  const auto streamTrailer =
      propertiesBuilder.CreateVectorOfStructs(trailerFields);
  propertiesBuilder.Finish(
      serialization::CreateFileProperties(
          propertiesBuilder,
          /*cluster_index_key_column_storage_omitted=*/false,
          /*cluster_index_key_columns_with_omitted_storage=*/0,
          compactEncoding,
          streamTrailer));
  tabletWriter->writeOptionalSection(
      std::string{kPropertiesSection},
      {reinterpret_cast<const char*>(propertiesBuilder.GetBufferPointer()),
       propertiesBuilder.GetSize()});
  tabletWriter->close();
  writeFile->close();
  resetReaders();
  {
    auto tablet = openSinkTablet();
    const auto& streamTrailerLayout =
        tablet->properties().streamTrailerLayout();
    ASSERT_EQ(streamTrailerLayout.size(), kTrailerSize);
    ASSERT_EQ(streamTrailerLayout.checksumOffset(), kLeadingFillerSize);
  }

  // Flips, after every schema stream, the trailer byte at `byteInTrailer`.
  const auto flipTrailerBytes = [&](uint32_t byteInTrailer) {
    auto tablet = openSinkTablet();
    const auto stripe = tablet->stripeIdentifier(0);
    std::vector<TabletReader::StreamMetadata> locations(schemaStreamIds.size());
    tablet->streamLocations(stripe, schemaStreamIds, locations);
    for (const auto& location : locations) {
      const auto byteOffset = tablet->stripeOffset(0) + location.offset +
          location.size + byteInTrailer;
      sinkData_[byteOffset] = static_cast<char>(sinkData_[byteOffset] ^ 0xFF);
    }
  };

  std::vector<Subfield> subfields;
  subfields.emplace_back("value");
  const auto request = index::IndexLookup::LookupRequest::rangeScan(
      {makePointLookup(rowType, {"key"}, 500)});
  const auto expected = vectorMaker_->rowVector(
      {"value"}, {vectorMaker_->flatVector<int32_t>({5'000})});
  auto values = projectValues(*createVerifyingProjector(subfields), *request);
  ASSERT_EQ(values.size(), 1);
  velox::test::assertEqualVectors(expected, values[0]);

  // The filler on either side is outside the checksum, so damaging it changes
  // nothing, while damaging the checksum fails verification.
  for (const uint32_t fillerByte : {0U, kTrailerSize - 1}) {
    SCOPED_TRACE(fmt::format("fillerByte={}", fillerByte));
    flipTrailerBytes(fillerByte);
    values = projectValues(*createVerifyingProjector(subfields), *request);
    ASSERT_EQ(values.size(), 1);
    velox::test::assertEqualVectors(expected, values[0]);
  }

  flipTrailerBytes(/*byteInTrailer=*/kLeadingFillerSize);
  NIMBLE_ASSERT_THROW(
      project(*createVerifyingProjector(subfields), *request, {}),
      "Stream checksum mismatch");
}

INSTANTIATE_TEST_SUITE_P(
    AllProjectionOutputs,
    NimbleIndexProjectorChecksumTest,
    ::testing::ValuesIn(NimbleIndexProjectorChecksumTest::getTestParams()),
    [](const ::testing::TestParamInfo<ChecksumTestParam>& info) {
      return fmt::format(
          "cacheMeta{}_pin{}_{}",
          info.param.reader.cacheMetadata ? "On" : "Off",
          info.param.reader.pinMetadata ? "On" : "Off",
          info.param.output == ProjectionOutput::kStreams ? "streams" : "rows");
    });

INSTANTIATE_TEST_CASE_P(
    AllCacheParams,
    NimbleIndexProjectorTest,
    ::testing::ValuesIn(
        NimbleIndexProjectorTest::getKeyStreamLayoutTestParams()),
    [](const ::testing::TestParamInfo<TestParam>& info) {
      return fmt::format(
          "cacheMeta{}_pin{}_{}",
          info.param.cacheMetadata ? "On" : "Off",
          info.param.pinMetadata ? "On" : "Off",
          index::toString(info.param.keyStreamLayout));
    });

INSTANTIATE_TEST_SUITE_P(
    StripeKeyStreams,
    NimbleIndexProjectorCoLoadTest,
    ::testing::ValuesIn(NimbleIndexProjectorCoLoadTest::getTestParams()),
    [](const ::testing::TestParamInfo<TestParam>& info) {
      return fmt::format(
          "cacheMeta{}_pin{}",
          info.param.cacheMetadata ? "On" : "Off",
          info.param.pinMetadata ? "On" : "Off");
    });

// createProjector() leaves ReaderOptions::fileHandle unset, so TabletReader
// ignores cacheMetadata and only pinning varies here.
INSTANTIATE_TEST_SUITE_P(
    MetadataPinning,
    NimbleIndexProjectorMetadataLoadTest,
    ::testing::Values(
        TestParam{.cacheMetadata = false, .pinMetadata = false},
        TestParam{.cacheMetadata = false, .pinMetadata = true}),
    [](const ::testing::TestParamInfo<TestParam>& info) {
      return fmt::format("pin{}", info.param.pinMetadata ? "On" : "Off");
    });

// Like MetadataPinning, on files that store their key chunks in stripes.
INSTANTIATE_TEST_SUITE_P(
    StripeKeyStreamMetadataPinning,
    NimbleIndexProjectorCoLoadMetadataTest,
    ::testing::Values(
        TestParam{
            .cacheMetadata = false,
            .pinMetadata = false,
            .keyStreamLayout = index::KeyStreamLayout::kStripe},
        TestParam{
            .cacheMetadata = false,
            .pinMetadata = true,
            .keyStreamLayout = index::KeyStreamLayout::kStripe}),
    [](const ::testing::TestParamInfo<TestParam>& info) {
      return fmt::format("pin{}", info.param.pinMetadata ? "On" : "Off");
    });

} // namespace facebook::nimble::test
