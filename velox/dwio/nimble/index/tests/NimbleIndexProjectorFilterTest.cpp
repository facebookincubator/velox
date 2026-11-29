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

#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include "velox/dwio/nimble/common/tests/GTestUtils.h"
#include "velox/type/Filter.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

namespace facebook::nimble::test {
namespace {

constexpr vector_size_t kRowsPerBatch{100};
constexpr int kNumBatches{3};

// Checks that a filtered projector returns what the unfiltered projector
// returns for the same requests, narrowed to the rows that pass the filters.
class NimbleIndexProjectorFilterTest : public NimbleIndexProjectorTest {
 protected:
  // Decides whether a row of an unfiltered projection passes the filters.
  using RowPredicate =
      std::function<bool(const RowVector& rows, vector_size_t row)>;

  static RowTypePtr rowType() {
    return ROW({
        {"key", BIGINT()},
        {"a", INTEGER()},
        {"b", VARCHAR()},
        {"s", ROW({{"x", BIGINT()}, {"y", VARCHAR()}})},
        {"arr", ARRAY(INTEGER())},
    });
  }

  // Writes kNumBatches batches of kRowsPerBatch rows sorted on 'key', over
  // several stripes. Every column has nulls except 'key' and 'a'.
  void writeTestData() {
    std::vector<RowVectorPtr> batches;
    for (int batch = 0; batch < kNumBatches; ++batch) {
      const int64_t firstKey = batch * kRowsPerBatch;
      std::vector<std::optional<StringView>> bValues;
      std::vector<std::optional<StringView>> yValues;
      std::vector<std::optional<std::vector<std::optional<int32_t>>>> arrays;
      for (vector_size_t row = 0; row < kRowsPerBatch; ++row) {
        const auto key = firstKey + row;
        // StringView keeps strings of at most 12 bytes inline, so the values
        // outlive these strings.
        const auto b = fmt::format("b{}", key);
        bValues.push_back(
            key % 7 == 0 ? std::nullopt : std::optional<StringView>{b});
        const auto y = fmt::format("y{}", key);
        yValues.emplace_back(y);
        arrays.push_back(
            key % 13 == 0 ? std::nullopt
                          : std::optional<std::vector<std::optional<int32_t>>>{
                                {static_cast<int32_t>(key),
                                 static_cast<int32_t>(key + 1)}});
      }
      auto structs = vectorMaker_->rowVector(
          {"x", "y"},
          {vectorMaker_->flatVector<int64_t>(
               kRowsPerBatch, [&](auto row) { return (firstKey + row) * 3; }),
           vectorMaker_->flatVectorNullable<StringView>(yValues)});
      for (vector_size_t row = 0; row < kRowsPerBatch; ++row) {
        if ((firstKey + row) % 11 == 0) {
          structs->setNull(row, true);
        }
      }
      batches.push_back(vectorMaker_->rowVector(
          {"key", "a", "b", "s", "arr"},
          {vectorMaker_->flatVector<int64_t>(
               kRowsPerBatch, [&](auto row) { return firstKey + row; }),
           vectorMaker_->flatVector<int32_t>(
               kRowsPerBatch,
               [&](auto row) {
                 return static_cast<int32_t>((firstKey + row) % 10);
               }),
           vectorMaker_->flatVectorNullable<StringView>(bValues),
           structs,
           vectorMaker_->arrayVectorNullable<int32_t>(arrays)}));
    }
    writeData(batches, {"key"}, /*flatMapColumns=*/{}, /*stripeSize=*/2 << 10);
    ASSERT_GT(openSinkTablet()->stripeCount(), 1);
  }

  // Requests that overlap, span stripes, end past the data, and look up keys
  // that pass and keys that do not.
  std::unique_ptr<const index::IndexLookup::LookupRequest> makeRequest() {
    const auto type = rowType();
    return index::IndexLookup::LookupRequest::rangeScan({
        makeRangeLookup(type, {"key"}, 10, 120),
        makeRangeLookup(type, {"key"}, 100, 250),
        makePointLookup(type, {"key"}, 33),
        makePointLookup(type, {"key"}, 34),
        makePointLookup(type, {"key"}, 35),
        makeRangeLookup(type, {"key"}, 280, 400),
    });
  }

  // Creates a projector that returns 'outputSubfields' of the rows passing
  // 'filters'.
  std::unique_ptr<NimbleIndexProjector> createFilteredProjector(
      const std::vector<Subfield>& outputSubfields,
      const velox::common::SubfieldFilters& filters) {
    dwio::common::ReaderOptions readerOptions(leafPool_.get());
    configureReaderOptions(
        readerOptions,
        /*setDataIoStats=*/true,
        /*setMetadataIoStats=*/true,
        /*setIndexIoStats=*/true,
        /*cacheData=*/false,
        /*verifyStreamChecksums=*/false);
    ensureTabletReaderCache();
    return NimbleIndexProjector::create(
        *tabletReaderCache_,
        makeFileHandle(),
        outputSubfields,
        filters,
        /*readFlatMapFieldAsStruct=*/{},
        /*blockCache=*/nullptr,
        readerOptions);
  }

  static std::vector<Subfield> toSubfields(
      const std::vector<std::string>& columns) {
    std::vector<Subfield> subfields;
    subfields.reserve(columns.size());
    for (const auto& column : columns) {
      subfields.emplace_back(column);
    }
    return subfields;
  }

  // Projects 'loadedColumns' without filters and returns, for each request,
  // the rows that pass 'predicate', narrowed to 'outputColumns'.
  std::vector<RowVectorPtr> expectedResponses(
      const std::vector<std::string>& loadedColumns,
      const std::vector<std::string>& outputColumns,
      const index::IndexLookup::LookupRequest& request,
      const NimbleIndexProjector::Options& options,
      const RowPredicate& predicate) {
    auto projector = createProjector(toSubfields(loadedColumns));
    const auto result = projectRows(*projector, request, options);
    std::vector<RowVectorPtr> expected;
    for (const auto& response : result.responses) {
      std::vector<vector_size_t> rows;
      for (vector_size_t row = response.offset;
           row < response.offset + response.size;
           ++row) {
        if (predicate(*result.values, row)) {
          rows.push_back(row);
        }
      }
      const auto numRows = static_cast<vector_size_t>(rows.size());
      const auto indices = vectorMaker_->flatVector<vector_size_t>(rows);
      std::vector<VectorPtr> children;
      children.reserve(outputColumns.size());
      for (const auto& column : outputColumns) {
        children.push_back(
            BaseVector::wrapInDictionary(
                /*nulls=*/nullptr,
                indices->values(),
                numRows,
                result.values->childAt(column)));
      }
      expected.push_back(vectorMaker_->rowVector(outputColumns, children));
    }
    return expected;
  }

  // Checks that 'projector' returns 'expected' for each request, through both
  // projectRows() and projectStreams().
  void verifyResponses(
      NimbleIndexProjector& projector,
      const index::IndexLookup::LookupRequest& request,
      const NimbleIndexProjector::Options& options,
      const std::vector<RowVectorPtr>& expected) {
    const auto rows = projectRows(projector, request, options);
    ASSERT_EQ(rows.responses.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
      SCOPED_TRACE(fmt::format("projectRows request {}", i));
      const auto& response = rows.responses[i];
      ASSERT_EQ(response.size, expected[i]->size());
      velox::test::assertEqualVectors(
          expected[i], rows.values->slice(response.offset, response.size));
    }

    const auto streams = projector.projectStreams(request, options);
    ASSERT_EQ(streams.responses.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
      SCOPED_TRACE(fmt::format("projectStreams request {}", i));
      const auto& slices = streams.responses[i].slices;
      if (expected[i]->size() == 0) {
        EXPECT_TRUE(slices.empty());
        continue;
      }
      std::vector<folly::IOBuf> coalesced;
      std::vector<std::string_view> batches;
      coalesced.reserve(slices.size());
      for (const auto& slice : slices) {
        coalesced.push_back(coalesceChunkSlice(slice));
        batches.emplace_back(
            reinterpret_cast<const char*>(coalesced.back().data()),
            coalesced.back().length());
      }
      velox::test::assertEqualVectors(
          expected[i], deserializeProjectedBatches(projector, batches));
    }
  }
};

// Reads 'column' of 'rows' as a nullable int64 at 'row'.
std::optional<int64_t>
int64At(const RowVector& rows, const std::string& column, vector_size_t row) {
  const auto& vector = rows.childAt(column);
  if (vector->isNullAt(row)) {
    return std::nullopt;
  }
  if (vector->typeKind() == TypeKind::INTEGER) {
    return vector->asChecked<SimpleVector<int32_t>>()->valueAt(row);
  }
  return vector->asChecked<SimpleVector<int64_t>>()->valueAt(row);
}

TEST_P(NimbleIndexProjectorFilterTest, returnsUnfilteredRowsThatPassFilters) {
  writeTestData();
  velox::common::SubfieldFilters filters;
  filters.emplace(
      Subfield("a"),
      std::make_shared<velox::common::BigintRange>(
          /*lower=*/2, /*upper=*/4, /*nullAllowed=*/false));
  filters.emplace(Subfield("b"), std::make_shared<velox::common::IsNotNull>());
  filters.emplace(
      Subfield("s.x"),
      std::make_shared<velox::common::BigintRange>(
          /*lower=*/60,
          std::numeric_limits<int64_t>::max(),
          /*nullAllowed=*/false));
  const auto predicate = [](const RowVector& rows, vector_size_t row) {
    const auto a = int64At(rows, "a", row);
    if (!a.has_value() || *a < 2 || *a > 4) {
      return false;
    }
    if (rows.childAt("b")->isNullAt(row)) {
      return false;
    }
    const auto& structs = rows.childAt("s");
    if (structs->isNullAt(row)) {
      return false;
    }
    const auto& x = structs->asChecked<RowVector>()->childAt("x");
    return !x->isNullAt(row) &&
        x->asChecked<SimpleVector<int64_t>>()->valueAt(row) >= 60;
  };
  const auto request = makeRequest();
  const auto expected =
      expectedResponses({"a", "b", "s"}, {"a", "s"}, *request, {}, predicate);
  // Key 33 has a null 's', key 34 passes, and key 35 has a = 5.
  ASSERT_EQ(expected[2]->size(), 0);
  ASSERT_EQ(expected[3]->size(), 1);
  ASSERT_EQ(expected[4]->size(), 0);

  auto projector = createFilteredProjector(toSubfields({"a", "s"}), filters);
  EXPECT_EQ(
      projector->projectedNimbleType()->asRow().childrenCount(), size_t{2});
  verifyResponses(*projector, *request, {}, expected);
  EXPECT_GT(projector->stats().numFilterInputRows, 0);
}

TEST_P(NimbleIndexProjectorFilterTest, filtersNullsOfComplexColumns) {
  writeTestData();
  velox::common::SubfieldFilters filters;
  filters.emplace(
      Subfield("arr"), std::make_shared<velox::common::IsNotNull>());
  filters.emplace(Subfield("s"), std::make_shared<velox::common::IsNull>());
  const auto predicate = [](const RowVector& rows, vector_size_t row) {
    return !rows.childAt("arr")->isNullAt(row) &&
        rows.childAt("s")->isNullAt(row);
  };
  const auto request = makeRequest();
  const auto expected =
      expectedResponses({"key", "s", "arr"}, {"key"}, *request, {}, predicate);
  // Key 33 has a null 's'; keys 34 and 35 do not.
  ASSERT_EQ(expected[2]->size(), 1);
  ASSERT_EQ(expected[3]->size(), 0);
  ASSERT_EQ(expected[4]->size(), 0);

  auto projector = createFilteredProjector(toSubfields({"key"}), filters);
  verifyResponses(*projector, *request, {}, expected);
}

TEST_P(NimbleIndexProjectorFilterTest, filtersNullableColumnAtScatteredRows) {
  // 'd' is null where key % 3 == 0. Point lookups of keys 1 and 5 read rows 1
  // and 5 of one stripe around the null at row 3, and the column readers load
  // rows a full SIMD width at a time.
  writeData(
      {vectorMaker_->rowVector(
          {"key", "d"},
          {vectorMaker_->flatVector<int64_t>(
               kRowsPerBatch, [](auto row) { return row; }),
           vectorMaker_->flatVector<double>(
               kRowsPerBatch,
               [](auto row) { return static_cast<double>(row) * 0.5; },
               [](auto row) { return row % 3 == 0; })})},
      {"key"});
  velox::common::SubfieldFilters filters;
  filters.emplace(
      Subfield("d"),
      std::make_shared<velox::common::DoubleRange>(
          /*lower=*/0.0,
          /*lowerUnbounded=*/false,
          /*lowerExclusive=*/false,
          /*upper=*/1'000.0,
          /*upperUnbounded=*/false,
          /*upperExclusive=*/false,
          /*nullAllowed=*/false));
  const auto request = index::IndexLookup::LookupRequest::rangeScan({
      makePointLookup(rowType(), {"key"}, 1),
      makePointLookup(rowType(), {"key"}, 5),
  });
  const auto expected = expectedResponses(
      {"key", "d"},
      {"key", "d"},
      *request,
      {},
      [](const RowVector& rows, vector_size_t row) {
        return !rows.childAt("d")->isNullAt(row);
      });
  auto projector = createFilteredProjector(toSubfields({"key", "d"}), filters);
  verifyResponses(*projector, *request, {}, expected);
}

TEST_P(NimbleIndexProjectorFilterTest, filterOnlyNullsDoNotRequireBarrier) {
  constexpr vector_size_t kRows{6};
  const auto skippedType = ROW({{"score", INTEGER()}});
  const auto type = ROW({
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
  skipped->setNull(2, true);
  skipped->setNull(3, true);
  writeData(
      {vectorMaker_->rowVector(
          {"key", "kept", "skipped"},
          {vectorMaker_->flatVector<int64_t>(
               kRows, [](auto row) { return static_cast<int64_t>(row); }),
           vectorMaker_->flatVector<int32_t>(
               kRows, [](auto row) { return static_cast<int32_t>(10 + row); }),
           skipped})},
      {"key"},
      /*flatMapColumns=*/{},
      /*stripeSize=*/1 << 20);
  velox::common::SubfieldFilters filters;
  filters.emplace(
      Subfield("skipped"), std::make_shared<velox::common::IsNotNull>());
  const auto request = index::IndexLookup::LookupRequest::rangeScan(
      {makeRangeLookup(type, {"key"}, 0, kRows)});

  // Rows 0, 1, 4 and 5 pass, so the stripe is packed whole with the null
  // stream of 'skipped' loaded but not returned.
  auto projector = createFilteredProjector(toSubfields({"kept"}), filters);
  const auto result = projector->projectStreams(*request, {});
  ASSERT_EQ(result.responses[0].slices.size(), 2);
  for (const auto& slice : result.responses[0].slices) {
    EXPECT_FALSE(readEmbeddedTabletChunkHeader(slice).requiredBarrier);
  }
}

TEST_P(NimbleIndexProjectorFilterTest, limitsBoundScannedRows) {
  writeTestData();
  NimbleIndexProjector::Options options;
  options.maxRowsPerRequest = 20;
  options.needResumeKey = true;
  const auto request = index::IndexLookup::LookupRequest::rangeScan(
      {makeRangeLookup(rowType(), {"key"}, 0, 300)});

  velox::common::SubfieldFilters passing;
  passing.emplace(
      Subfield("a"),
      std::make_shared<velox::common::BigintRange>(
          /*lower=*/0, /*upper=*/4, /*nullAllowed=*/false));
  const auto expected = expectedResponses(
      {"key", "a"},
      {"key"},
      *request,
      options,
      [](const RowVector& rows, vector_size_t row) {
        return int64At(rows, "a", row) <= 4;
      });
  // The limit counts the 20 rows scanned, half of which pass.
  ASSERT_EQ(expected[0]->size(), 10);

  auto unfiltered = createProjector(toSubfields({"key"}));
  const auto unfilteredResult = unfiltered->projectStreams(*request, options);
  ASSERT_TRUE(unfilteredResult.responses[0].resumeKey.has_value());

  auto filtered = createFilteredProjector(toSubfields({"key"}), passing);
  verifyResponses(*filtered, *request, options, expected);
  EXPECT_EQ(
      filtered->projectStreams(*request, options).responses[0].resumeKey,
      unfilteredResult.responses[0].resumeKey);

  // A request whose scanned rows all fail still gets its resume key, in a
  // header-only slice for callers that keep only the slices.
  velox::common::SubfieldFilters failing;
  failing.emplace(
      Subfield("a"),
      std::make_shared<velox::common::BigintRange>(
          /*lower=*/100, /*upper=*/200, /*nullAllowed=*/false));
  auto rejecting = createFilteredProjector(toSubfields({"key"}), failing);
  const auto rejected = rejecting->projectStreams(*request, options);
  EXPECT_EQ(
      rejected.responses[0].resumeKey, unfilteredResult.responses[0].resumeKey);
  ASSERT_EQ(rejected.responses[0].slices.size(), 1);
  const auto header =
      readEmbeddedTabletChunkHeader(rejected.responses[0].slices[0]);
  EXPECT_EQ(header.rowRange, RowRange(0, 0));
  EXPECT_EQ(header.resumeKey, unfilteredResult.responses[0].resumeKey);
}

TEST_P(NimbleIndexProjectorFilterTest, skipsStripesWithoutReturnedStreams) {
  // Stripe 1 holds feature "b" only, so a projection of feature "a" loads no
  // returned stream there, while the filter on 'key' still loads one.
  writeData(
      {singleFeatureBatch(0, "a"),
       singleFeatureBatch(kFeatureRowsPerBatch, "b"),
       singleFeatureBatch(2 * kFeatureRowsPerBatch, "a")},
      {"key"},
      /*flatMapColumns=*/{{"features", {}}},
      /*stripeSize=*/1);
  ASSERT_EQ(openSinkTablet()->stripeCount(), 3);
  const auto type = singleFeatureRowType();
  const auto request = index::IndexLookup::LookupRequest::rangeScan(
      {makeRangeLookup(type, {"key"}, 0, 3 * kFeatureRowsPerBatch)});

  std::vector<Subfield> output;
  output.emplace_back("features[\"a\"]");
  auto unfiltered = createProjector(output);
  const auto unfilteredRows = projectRows(*unfiltered, *request, {});

  velox::common::SubfieldFilters filters;
  filters.emplace(
      Subfield("key"),
      std::make_shared<velox::common::BigintRange>(
          /*lower=*/2,
          std::numeric_limits<int64_t>::max(),
          /*nullAllowed=*/false));
  auto filtered = createFilteredProjector(output, filters);
  // The unfiltered projector skips stripe 1, and the filter drops keys 0
  // and 1 from stripe 0.
  ASSERT_EQ(unfilteredRows.values->size(), 2 * kFeatureRowsPerBatch);
  const auto expected = std::static_pointer_cast<RowVector>(
      unfilteredRows.values->slice(2, 2 * kFeatureRowsPerBatch - 2));
  verifyResponses(*filtered, *request, {}, {expected});
}

// A filtered projector returns the FlatMap columns that
// readFlatMapFieldAsStruct names as structs, as an unfiltered one does.
TEST_P(NimbleIndexProjectorFilterTest, returnsFlatMapsAsStructs) {
  writeData(
      {singleFeatureBatch(0, "a"),
       singleFeatureBatch(kFeatureRowsPerBatch, "a")},
      {"key"},
      /*flatMapColumns=*/{{"features", {}}});
  const auto type = singleFeatureRowType();
  const auto request = index::IndexLookup::LookupRequest::rangeScan(
      {makeRangeLookup(type, {"key"}, 0, 2 * kFeatureRowsPerBatch)});
  std::vector<Subfield> output;
  output.emplace_back("features[\"a\"]");
  dwio::common::ReaderOptions readerOptions(leafPool_.get());
  configureReaderOptions(
      readerOptions,
      /*setDataIoStats=*/true,
      /*setMetadataIoStats=*/true,
      /*setIndexIoStats=*/true,
      /*cacheData=*/false,
      /*verifyStreamChecksums=*/false);
  ensureTabletReaderCache();
  const folly::F14FastSet<std::string> structColumns{"features"};

  auto unfiltered = NimbleIndexProjector::create(
      *tabletReaderCache_,
      makeFileHandle(),
      output,
      structColumns,
      /*blockCache=*/nullptr,
      readerOptions);
  const auto unfilteredRows = projectRows(*unfiltered, *request, {});
  ASSERT_EQ(unfilteredRows.values->size(), 2 * kFeatureRowsPerBatch);
  ASSERT_TRUE(unfilteredRows.values->childAt(0)->type()->isRow());

  velox::common::SubfieldFilters filters;
  filters.emplace(
      Subfield("key"),
      std::make_shared<velox::common::BigintRange>(
          /*lower=*/2,
          std::numeric_limits<int64_t>::max(),
          /*nullAllowed=*/false));
  auto filtered = NimbleIndexProjector::create(
      *tabletReaderCache_,
      makeFileHandle(),
      output,
      filters,
      structColumns,
      /*blockCache=*/nullptr,
      readerOptions);
  const auto rows = projectRows(*filtered, *request, {});
  velox::test::assertEqualVectors(
      unfilteredRows.values->slice(2, 2 * kFeatureRowsPerBatch - 2),
      rows.values);
}

TEST_P(NimbleIndexProjectorFilterTest, rejectsUnsupportedFilters) {
  writeTestData();
  const auto makeFilters = [](std::string_view subfield) {
    velox::common::SubfieldFilters filters;
    filters.emplace(
        Subfield(std::string{subfield}),
        std::make_shared<velox::common::IsNotNull>());
    return filters;
  };
  {
    SCOPED_TRACE("array element");
    NIMBLE_ASSERT_USER_THROW(
        createFilteredProjector(toSubfields({"key"}), makeFilters("arr[1]")),
        "Filters on map keys, map values or array elements remove entries "
        "instead of rows and are not supported");
  }
  {
    SCOPED_TRACE("unknown column");
    NIMBLE_ASSERT_USER_THROW(
        createFilteredProjector(toSubfields({"key"}), makeFilters("missing")),
        "Filter names a field that is not in the schema");
  }
  {
    SCOPED_TRACE("field of a scalar");
    NIMBLE_ASSERT_USER_THROW(
        createFilteredProjector(toSubfields({"key"}), makeFilters("a.x")),
        "Filter steps into a field that is not a struct");
  }
  {
    SCOPED_TRACE("iterator load");
    auto projector =
        createFilteredProjector(toSubfields({"key"}), makeFilters("b"));
    NIMBLE_ASSERT_USER_THROW(
        projector->loadStripeStreams(/*stripeOffset=*/0, /*numStripes=*/1),
        "A filtered projector cannot load stripes for iterators");
  }
}

TEST_P(NimbleIndexProjectorFilterTest, rejectsFlatMapKeyFilters) {
  writeData(
      {singleFeatureBatch(0, "a")},
      {"key"},
      /*flatMapColumns=*/{{"features", {}}});
  velox::common::SubfieldFilters filters;
  filters.emplace(
      Subfield("features[\"a\"]"),
      std::make_shared<velox::common::IsNotNull>());
  NIMBLE_ASSERT_THROW(
      createFilteredProjector(toSubfields({"key"}), filters),
      "Filters on flat map keys are not supported yet");
}

INSTANTIATE_TEST_SUITE_P(
    AllCacheParams,
    NimbleIndexProjectorFilterTest,
    ::testing::ValuesIn(NimbleIndexProjectorFilterTest::getTestParams()),
    [](const ::testing::TestParamInfo<TestParam>& info) {
      return fmt::format(
          "cacheMeta{}_pin{}",
          info.param.cacheMetadata ? "On" : "Off",
          info.param.pinMetadata ? "On" : "Off");
    });

} // namespace
} // namespace facebook::nimble::test
