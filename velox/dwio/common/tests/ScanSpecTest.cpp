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

#include "velox/dwio/common/ScanSpec.h"
#include "velox/dwio/common/Reader.h"
#include "velox/dwio/common/SelectiveStructColumnReader.h"
#include "velox/dwio/common/Statistics.h"
#include "velox/functions/prestosql/types/TimestampWithTimeZoneType.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

namespace facebook::velox::common {
namespace {

using testing::ElementsAre;
using testing::Pointer;

class ScanSpecTest : public testing::Test, public test::VectorTestBase {
 protected:
  static void SetUpTestCase() {
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
  }
};

TEST_F(ScanSpecTest, applyFilter) {
  auto rowVector = makeRowVector({
      makeFlatIdentityVector<int64_t>(64),
      makeFlatIdentityVector<int64_t>(128),
  });
  ASSERT_EQ(rowVector->size(), 64);
  ScanSpec scanSpec("<root>");
  scanSpec.addAllChildFields(*rowVector->type());
  scanSpec.childByName("c1")->setFilter(createBigintValues({63, 64}, false));
  uint64_t result = -1ll;
  scanSpec.applyFilter(*rowVector, rowVector->size(), &result);
  ASSERT_EQ(result, 1ull << 63);
  result = -1ll;
  scanSpec.childByName("c1")->applyFilter(
      *rowVector->childAt("c1"), rowVector->size(), &result);
  ASSERT_EQ(result, 1ull << 63);
  rowVector = makeRowVector({
      makeFlatIdentityVector<int64_t>(128),
      makeFlatIdentityVector<int64_t>(64),
  });
  ASSERT_THROW(
      scanSpec.applyFilter(*rowVector, rowVector->size(), &result),
      VeloxRuntimeError);
}

TEST_F(ScanSpecTest, setFilterResetsHasFilter) {
  auto rowVector = makeRowVector({
      makeFlatIdentityVector<int64_t>(64),
      makeFlatIdentityVector<int64_t>(64),
  });

  ScanSpec scanSpec("<root>");
  scanSpec.addAllChildFields(*rowVector->type());

  // Initially no filter, hasFilter should be false.
  ASSERT_FALSE(scanSpec.hasFilter());
  ASSERT_FALSE(scanSpec.childByName("c0")->hasFilter());
  ASSERT_FALSE(scanSpec.childByName("c1")->hasFilter());

  // Set a filter on c0, hasFilter should be true for c0 and root.
  scanSpec.childByName("c0")->setFilter(createBigintValues({1, 2, 3}, false));
  ASSERT_FALSE(scanSpec.childByName("c0")->hasFilter());
  ASSERT_FALSE(scanSpec.hasFilter());
  // Root's hasFilter_ was cached as false, but setFilter should have reset it.
  // After setting filter on child, root should report hasFilter as true.
  scanSpec.resetCachedValues(false);
  ASSERT_TRUE(scanSpec.hasFilter());
  ASSERT_TRUE(scanSpec.childByName("c0")->hasFilter());

  // Set filter to nullptr, hasFilter should become false.
  scanSpec.childByName("c0")->setFilter(nullptr);
  ASSERT_TRUE(scanSpec.childByName("c0")->hasFilter());
  ASSERT_TRUE(scanSpec.hasFilter());
  scanSpec.resetCachedValues(false);
  ASSERT_FALSE(scanSpec.childByName("c0")->hasFilter());
  ASSERT_FALSE(scanSpec.hasFilter());

  // Set a new filter on c1, verify hasFilter updates correctly.
  scanSpec.childByName("c1")->setFilter(
      std::make_shared<BigintRange>(10, 50, false));
  ASSERT_FALSE(scanSpec.childByName("c1")->hasFilter());
  ASSERT_FALSE(scanSpec.childByName("c0")->hasFilter());
  scanSpec.resetCachedValues(false);
  ASSERT_FALSE(scanSpec.childByName("c0")->hasFilter());
  ASSERT_TRUE(scanSpec.childByName("c1")->hasFilter());
  ASSERT_TRUE(scanSpec.hasFilter());

  // Replace filter on c1 with a different filter.
  scanSpec.childByName("c1")->setFilter(
      std::make_shared<BigintRange>(20, 30, false));
  // hasFilter should still be true after replacing with another filter.
  ASSERT_TRUE(scanSpec.childByName("c1")->hasFilter());
  ASSERT_FALSE(scanSpec.childByName("c0")->hasFilter());
  ASSERT_TRUE(scanSpec.hasFilter());
}

TEST_F(ScanSpecTest, setFilterEnabled) {
  auto rowVector = makeRowVector({
      makeFlatVector<int64_t>({5, 15, 25}),
  });
  ScanSpec scanSpec("<root>");
  scanSpec.addAllChildFields(*rowVector->type());
  auto* child = scanSpec.childByName("c0");
  child->setFilter(std::make_shared<BigintRange>(10, 20, false));
  BigintRange metadataFilter(0, 100, false);
  child->addMetadataFilter(nullptr, &metadataFilter);
  scanSpec.resetCachedValues(false);
  ASSERT_TRUE(scanSpec.hasFilter());

  child->setFilterEnabled(false);
  scanSpec.resetCachedValues(false);
  EXPECT_EQ(child->filter(), nullptr);
  EXPECT_EQ(child->numMetadataFilters(), 0);
  EXPECT_FALSE(child->hasFilter());
  EXPECT_FALSE(scanSpec.hasFilter());
  EXPECT_TRUE(child->hasFilterIgnoringDisabled());
  EXPECT_TRUE(scanSpec.hasFilterIgnoringDisabled());

  // applyFilter() ignores the disabled state.
  uint64_t result = -1ll;
  child->applyFilter(*rowVector->childAt(0), rowVector->size(), &result);
  EXPECT_EQ(result & 0b111, 0b010);

  child->setFilterEnabled(true);
  scanSpec.resetCachedValues(false);
  EXPECT_NE(child->filter(), nullptr);
  EXPECT_EQ(child->numMetadataFilters(), 1);
  EXPECT_TRUE(scanSpec.hasFilter());
}

TEST_F(ScanSpecTest, deltaUpdateKeepsMapKeysFilter) {
  class Update : public dwio::common::DeltaColumnUpdater {
   public:
    explicit Update(bool keepsMapKeysFilter)
        : keepsMapKeysFilter_(keepsMapKeysFilter) {}

    void update(const RowSet& /*baseRows*/, VectorPtr& /*result*/) override {}

    bool keepsMapKeysFilter() const override {
      return keepsMapKeysFilter_;
    }

   private:
    const bool keepsMapKeysFilter_;
  };

  ScanSpec scanSpec("<root>");
  scanSpec.addAllChildFields(*ROW({"c0"}, {MAP(BIGINT(), BIGINT())}));
  auto* column = scanSpec.childByName("c0");
  auto* keys = column->childByName(ScanSpec::kMapKeysFieldName);
  auto* values = column->childByName(ScanSpec::kMapValuesFieldName);
  column->setFilter(std::make_shared<IsNotNull>());
  keys->setFilter(std::make_shared<BigintRange>(10, 20, false));
  values->setFilter(std::make_shared<BigintRange>(0, 5, false));

  // Only the map keys filter stays.
  Update keepsKeys(true);
  column->setDeltaUpdate(&keepsKeys);
  EXPECT_EQ(column->filter(), nullptr);
  EXPECT_NE(keys->filter(), nullptr);
  EXPECT_EQ(values->filter(), nullptr);

  // All filters are disabled.
  scanSpec.resetDeltaUpdates();
  Update other(false);
  column->setDeltaUpdate(&other);
  EXPECT_EQ(column->filter(), nullptr);
  EXPECT_EQ(keys->filter(), nullptr);
  EXPECT_EQ(values->filter(), nullptr);

  // All filters are re-enabled.
  scanSpec.resetDeltaUpdates();
  EXPECT_NE(column->filter(), nullptr);
  EXPECT_NE(keys->filter(), nullptr);
  EXPECT_NE(values->filter(), nullptr);
}

TEST_F(ScanSpecTest, testFilterOnConstant) {
  auto test = [&](auto&& setup, bool expected) {
    ScanSpec scanSpec("<root>");
    auto* child = scanSpec.addField("c0", 0);
    setup(scanSpec, *child);
    ASSERT_EQ(
        dwio::common::SelectiveStructColumnReaderBase::testFilterOnConstant(
            *child),
        expected);
  };

  // Non-null constants are accepted regardless of filter kind.
  test(
      [&](ScanSpec&, ScanSpec& child) {
        child.setConstantValue(
            BaseVector::createConstant(BIGINT(), 1LL, 1, pool()));
        child.setFilter(std::make_shared<IsNull>());
      },
      true);
  test(
      [&](ScanSpec&, ScanSpec& child) {
        child.setConstantValue(
            BaseVector::createConstant(BIGINT(), 1LL, 1, pool()));
        child.setFilter(std::make_shared<IsNotNull>());
      },
      true);

  // Null constants are accepted only when the filter can match nulls.
  test(
      [&](ScanSpec&, ScanSpec& child) {
        child.setConstantValue(
            BaseVector::createNullConstant(BIGINT(), 1, pool()));
        child.setFilter(std::make_shared<IsNull>());
      },
      true);
  test(
      [&](ScanSpec& scanSpec, ScanSpec& child) {
        child.setConstantValue(
            BaseVector::createNullConstant(BIGINT(), 1, pool()));
        child.setFilter(std::make_shared<IsNotNull>());
      },
      false);

  // For non-constant specs, there is no filter or the filter accepts nulls.
  test([](ScanSpec&, ScanSpec&) {}, true);
  test(
      [](ScanSpec&, ScanSpec& child) {
        child.setFilter(std::make_shared<IsNull>());
      },
      true);
  test(
      [](ScanSpec&, ScanSpec& child) {
        child.setFilter(std::make_shared<IsNotNull>());
      },
      false);
}

// Reader of a file with 100 rows and one BIGINT column 'c0', whose statistics
// say it holds 0 through 99.
class StatisticsOnlyReader : public dwio::common::Reader {
 public:
  std::optional<uint64_t> numberOfRows() const override {
    return 100;
  }

  std::unique_ptr<dwio::common::ColumnStatistics> columnStatistics(
      uint32_t /*index*/) const override {
    return std::make_unique<dwio::common::IntegerColumnStatistics>(
        /*valueCount=*/100,
        /*hasNull=*/false,
        /*rawSize=*/std::nullopt,
        /*size=*/std::nullopt,
        /*min=*/0,
        /*max=*/99,
        /*sum=*/std::nullopt);
  }

  const RowTypePtr& rowType() const override {
    return rowType_;
  }

  const std::shared_ptr<const dwio::common::TypeWithId>& typeWithId()
      const override {
    return typeWithId_;
  }

  std::unique_ptr<dwio::common::RowReader> createRowReader(
      const dwio::common::RowReaderOptions& /*options*/) const override {
    VELOX_UNSUPPORTED();
  }

 private:
  const RowTypePtr rowType_{ROW("c0", BIGINT())};
  const std::shared_ptr<const dwio::common::TypeWithId> typeWithId_{
      dwio::common::TypeWithId::create(rowType_)};
};

TEST_F(ScanSpecTest, testFilters) {
  const StatisticsOnlyReader reader;

  // The statistics decide a column read from the file.
  {
    ScanSpec scanSpec("<root>");
    scanSpec.addField("c0", 0)->setFilter(
        std::make_shared<BigintRange>(50, 150, false));
    EXPECT_TRUE(testFilters(scanSpec, reader));
  }
  {
    ScanSpec scanSpec("<root>");
    scanSpec.addField("c0", 0)->setFilter(
        std::make_shared<BigintRange>(100, 200, false));
    EXPECT_FALSE(testFilters(scanSpec, reader));
  }

  // Columns whose values do not come from the file are skipped.
  {
    ScanSpec scanSpec("<root>");
    auto* child = scanSpec.addField("c0", 0);
    child->setConstantValue(
        BaseVector::createConstant(BIGINT(), 150LL, 1, pool()));
    child->setFilter(std::make_shared<BigintRange>(100, 200, false));
    EXPECT_TRUE(testFilters(scanSpec, reader));
  }
  {
    ScanSpec scanSpec("<root>");
    scanSpec.addField("c1", 0)->setFilter(
        std::make_shared<BigintRange>(100, 200, false));
    EXPECT_TRUE(testFilters(scanSpec, reader));
  }
}

// Statistics over packed TIMESTAMP WITH TIME ZONE values prune like those of
// any other BIGINT column. A format whose statistics hold something else, such
// as Parquet, converts them before calling testFilter.
TEST_F(ScanSpecTest, testFilterPrunesTimestampWithTimeZone) {
  dwio::common::IntegerColumnStatistics stats(
      /*valueCount=*/100,
      /*hasNull=*/false,
      /*rawSize=*/std::nullopt,
      /*size=*/std::nullopt,
      /*min=*/pack(100, 0),
      /*max=*/pack(200, 0),
      /*sum=*/std::nullopt);

  constexpr auto kMax = std::numeric_limits<int64_t>::max();
  const BigintRange above(pack(300, 0), kMax, false);
  const BigintRange overlapping(pack(150, 0), kMax, false);
  EXPECT_FALSE(testFilter(&above, &stats, 100, TIMESTAMP_WITH_TIME_ZONE()));
  EXPECT_TRUE(
      testFilter(&overlapping, &stats, 100, TIMESTAMP_WITH_TIME_ZONE()));
}

// A child added after a snapshot was taken appears at the end of the next one.
TEST_F(ScanSpecTest, stableChildrenAfterAddingChild) {
  ScanSpec scanSpec("<root>");
  scanSpec.addField("c0", 0);
  scanSpec.addField("c1", 1);

  auto* first = scanSpec.childByName("c0");
  auto* second = scanSpec.childByName("c1");
  const auto beforeAdd = scanSpec.stableChildren();
  EXPECT_THAT(*beforeAdd, ElementsAre(Pointer(first), Pointer(second)));

  auto* third = scanSpec.addField("c2", 2);
  EXPECT_THAT(
      *scanSpec.stableChildren(),
      ElementsAre(Pointer(first), Pointer(second), Pointer(third)));

  // The snapshot a reader tree is walking is never mutated.
  EXPECT_THAT(*beforeAdd, ElementsAre(Pointer(first), Pointer(second)));

  // 'c2' is the only child with a filter, so it sorts to the front. The
  // stable order must not follow.
  scanSpec.childByName("c2")->setFilter(
      std::make_shared<BigintRange>(10, 20, false));
  scanSpec.resetCachedValues(true);
  ASSERT_EQ(scanSpec.children().front().get(), third);
  EXPECT_THAT(
      *scanSpec.stableChildren(),
      ElementsAre(Pointer(first), Pointer(second), Pointer(third)));
}

// An add drops the published snapshot. The next call republishes the whole
// order, held or not.
TEST_F(ScanSpecTest, stableChildrenRepublishedAfterAdd) {
  ScanSpec scanSpec("<root>");
  auto* first = scanSpec.addField("c0", 0);
  // Published and dropped, so nothing holds it when 'c1' is added.
  EXPECT_THAT(*scanSpec.stableChildren(), ElementsAre(Pointer(first)));

  auto* second = scanSpec.addField("c1", 1);
  const auto held = scanSpec.stableChildren();
  EXPECT_THAT(*held, ElementsAre(Pointer(first), Pointer(second)));

  // Held this time, so adding 'c2' must leave 'held' alone.
  auto* third = scanSpec.addField("c2", 2);
  EXPECT_THAT(*held, ElementsAre(Pointer(first), Pointer(second)));
  EXPECT_THAT(
      *scanSpec.stableChildren(),
      ElementsAre(Pointer(first), Pointer(second), Pointer(third)));
}

class TypedScanSpecTest : public testing::TestWithParam<TypePtr>,
                          public test::VectorTestBase {
 protected:
  static void SetUpTestCase() {
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
  }

  VectorPtr makeConstNullVector(TypePtr type, vector_size_t size) {
    return BaseVector::createNullConstant(type, size, pool());
  }

  void addIsNullFilterRecursive(ScanSpec& scanSpec) {
    scanSpec.setFilter(std::make_shared<velox::common::IsNull>());
    for (auto& child : scanSpec.children()) {
      addIsNullFilterRecursive(*child);
    }
  }

  void addIsNotNullFilterRecursive(ScanSpec& scanSpec) {
    scanSpec.setFilter(std::make_shared<velox::common::IsNotNull>());
    for (auto& child : scanSpec.children()) {
      addIsNullFilterRecursive(*child);
    }
  }

  void addIsNullFilterToLeaf(ScanSpec& scanSpec) {
    if (scanSpec.children().empty()) {
      scanSpec.setFilter(std::make_shared<velox::common::IsNull>());
    } else {
      for (auto& child : scanSpec.children()) {
        addIsNullFilterToLeaf(*child);
      }
    }
  }

  void addIsNotNullFilterToLeaf(ScanSpec& scanSpec) {
    if (scanSpec.children().empty()) {
      scanSpec.setFilter(std::make_shared<velox::common::IsNotNull>());
    } else {
      for (auto& child : scanSpec.children()) {
        addIsNotNullFilterToLeaf(*child);
      }
    }
  }
};

// Due to how subfield filters of maps and arrays are pruning
// and can't affect the row selectivity, the current test skips
// cases when maps and arrays are the lone child of (nested) structs.
INSTANTIATE_TEST_SUITE_P(
    TypedScanSpecTestSuite,
    TypedScanSpecTest,
    testing::Values(
        TINYINT(),
        SMALLINT(),
        INTEGER(),
        BIGINT(),
        REAL(),
        DOUBLE(),
        VARCHAR(),
        VARBINARY(),
        ROW({"int", "real"}, {INTEGER(), REAL()}),
        // TODO: the test cases fail when not specifying names for
        // the struct fields. This indicates bug in internal topology
        // when finding children of nested scan specs.
        ROW({"int", "map"}, {INTEGER(), MAP(INTEGER(), REAL())}),
        ROW({"int", "array"}, {INTEGER(), ARRAY(INTEGER())}),
        ROW({"int0", "array0", "row0"},
            {INTEGER(),
             ARRAY(INTEGER()),
             ROW({"int1", "real1", "row1"},
                 {INTEGER(),
                  REAL(),
                  ROW({"int2", "real2"}, {INTEGER(), REAL()})})})));

TEST_P(TypedScanSpecTest, applyFilterSchemaEvolution) {
  auto rowVector = makeRowVector({
      makeFlatIdentityVector<int64_t>(64),
      makeConstNullVector(GetParam(), 64),
  });
  ASSERT_EQ(rowVector->size(), 64);
  LOG(INFO) << "Testing with type: " << rowVector->type()->toString();

  {
    ScanSpec scanSpec("<root>");
    scanSpec.addAllChildFields(*rowVector->type());

    ASSERT_TRUE(scanSpec.childByName("c0"));
    scanSpec.childByName("c0")->setFilter(
        std::make_shared<BigintRange>(32, 64, false));

    ASSERT_TRUE(scanSpec.childByName("c1"));
    addIsNullFilterRecursive(*scanSpec.childByName("c1"));

    uint64_t result = -1ll;
    scanSpec.applyFilter(*rowVector, rowVector->size(), &result);
    ASSERT_EQ(result, -1ll << 32);

    // Now add a non-null filter on the missing column.
    ASSERT_TRUE(scanSpec.childByName("c1"));
    addIsNotNullFilterRecursive(*scanSpec.childByName("c1"));
    result = -1ll;
    scanSpec.applyFilter(*rowVector, rowVector->size(), &result);
    ASSERT_EQ(result, 0);
  }

  {
    ScanSpec scanSpec("<root>");
    scanSpec.addAllChildFields(*rowVector->type());

    ASSERT_TRUE(scanSpec.childByName("c0"));
    scanSpec.childByName("c0")->setFilter(
        std::make_shared<BigintRange>(32, 64, false));

    // Now add a null filter only on the innermost node of the missing column.
    // Should have the same result as recursive filters.
    ASSERT_TRUE(scanSpec.childByName("c1"));
    addIsNullFilterToLeaf(*scanSpec.childByName("c1"));
    uint64_t result = -1ll;
    scanSpec.applyFilter(*rowVector, rowVector->size(), &result);
    ASSERT_EQ(result, -1ll << 32);

    // Now add is not null filter only on the innermost node of the missing
    // column. Should have the same result as recursive filters.
    ASSERT_TRUE(scanSpec.childByName("c1"));
    addIsNotNullFilterToLeaf(*scanSpec.childByName("c1"));
    result = -1ll;
    scanSpec.applyFilter(*rowVector, rowVector->size(), &result);
    ASSERT_EQ(result, 0);
  }
}

} // namespace
} // namespace facebook::velox::common
