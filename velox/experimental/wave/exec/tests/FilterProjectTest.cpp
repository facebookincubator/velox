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
#include <cuda_runtime.h> // @manual
#include <folly/ScopeGuard.h>
#include <gflags/gflags.h>
#include "velox/common/base/tests/GTestUtils.h"
#include "velox/dwio/common/tests/utils/BatchMaker.h"
#include "velox/exec/PlanNodeStats.h"
#include "velox/exec/tests/utils/AssertQueryBuilder.h"
#include "velox/exec/tests/utils/OperatorTestBase.h"
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/experimental/wave/exec/ToWave.h"

using namespace facebook::velox;
using namespace facebook::velox::exec;
using namespace facebook::velox::exec::test;

DECLARE_int32(wave_parallel_min_cost);
DECLARE_int32(wave_kernel_break_cost);
DECLARE_int32(ld_cost);
DECLARE_int32(wave_varlen_units_per_row);
DECLARE_int32(wave_thread_max_elements);
DECLARE_int32(wave_block_per_row_elements);

using facebook::velox::test::BatchMaker;

class FilterProjectTest : public OperatorTestBase {
 protected:
  void SetUp() override {
    OperatorTestBase::SetUp();
    if (int device; cudaGetDevice(&device) != cudaSuccess) {
      GTEST_SKIP() << "No CUDA detected, skipping all tests";
    }
    wave::registerWave();
  }

  void assertFilter(
      const std::vector<RowVectorPtr>& vectors,
      const std::string& filter = "c1 % 10  > 0") {
    auto plan = PlanBuilder().values(vectors).filter(filter).planNode();

    assertQuery(plan, "SELECT * FROM tmp WHERE " + filter);
  }

  void makeNotNull(
      RowVectorPtr row,
      int64_t mod = std::numeric_limits<int64_t>::max()) {
    for (auto i = 0; i < row->type()->size(); ++i) {
      auto child = row->childAt(i);
      if (auto ints = child->as<FlatVector<int64_t>>()) {
        for (auto i = 0; i < child->size(); ++i) {
          ints->set(i, ints->valueAt(i) % mod);
        }
      }
      child->clearNulls(0, row->size());
    }
  }

  void assertProject(const std::vector<RowVectorPtr>& vectors) {
    auto plan = PlanBuilder()
                    .values(vectors)
                    .project({"c0", "c1", "c0 + c1"})
                    .planNode();

    auto task = assertQuery(plan, "SELECT c0, c1, c0 + c1 FROM tmp");
  }

  std::shared_ptr<Task> assertFilterProject(
      const std::string& filter,
      const std::vector<std::string>& projections,
      const std::vector<RowVectorPtr>& vectors) {
    auto plan = PlanBuilder()
                    .values(vectors)
                    .filter(filter)
                    .project(projections)
                    .planNode();
    std::stringstream sql;
    sql << "SELECT ";
    for (auto i = 0; i < projections.size(); ++i) {
      sql << " " << projections[i] << (i == projections.size() - 1 ? "" : ",");
    }
    sql << " FROM tmp WHERE " << filter;

    auto task = assertQuery(plan, sql.str());
    return task;
  }

  // Runs 'plan' with Velox on CPU, without the Wave driver adapter.
  RowVectorPtr runOnCpu(const core::PlanNodePtr& plan) {
    auto saved = std::move(exec::DriverFactory::adapters);
    exec::DriverFactory::adapters.clear();
    auto guard = folly::makeGuard(
        [&]() { exec::DriverFactory::adapters = std::move(saved); });
    return AssertQueryBuilder(plan).copyResults(pool());
  }

  // Checks that Wave produces the same result as Velox on CPU.
  void assertSameAsCpu(const core::PlanNodePtr& plan) {
    auto expected = runOnCpu(plan);
    AssertQueryBuilder(plan).assertResults(expected);
  }

  // Rows with 0 to 9 elements, null rows and null elements.
  VectorPtr makeBigintArrays(int32_t size) {
    return makeArrayVector<int64_t>(
        size,
        [](auto row) { return row % 10; },
        [](auto index) { return index * 3; },
        [](auto row) { return row % 13 == 0; },
        [](auto index) { return index % 17 == 5; });
  }

  // Data for concats that run out of space when starting with 1 byte per
  // row. c0 and c1 make results of 30 to 45 bytes. c2 is 2 bytes, 10 bytes
  // in every 40th row, so concat(c2, c2) allocates little and fits.
  static std::string longString(int32_t row) {
    return fmt::format("string number {} of many", row);
  }

  static std::string middleString(int32_t row) {
    return fmt::format("/{}/{}/", row % 7, row);
  }

  static std::string shortString(int32_t row) {
    return row % 40 == 0 ? fmt::format("{:010}", row) : "ab";
  }

  RowVectorPtr makeConcatData(int32_t size) {
    return makeRowVector({
        makeFlatVector<std::string>(size, longString),
        makeFlatVector<std::string>(size, middleString),
        makeFlatVector<std::string>(size, shortString),
        makeFlatVector<int64_t>(size, [](auto row) { return row; }),
    });
  }

  // Bytes a string result allocates: none if inlined.
  static int64_t allocatedBytes(const std::string& value) {
    return value.size() > StringView::kInlineSize
        ? static_cast<int64_t>(value.size())
        : 0;
  }

  // 'numElements' elements of 'type' with nulls: BIGINT, ROW(BIGINT, VARCHAR,
  // BIGINT) with strings that are not inline, or ARRAY(BIGINT).
  VectorPtr makeElements(const TypePtr& type, int32_t numElements) {
    switch (type->kind()) { // NOLINT(clang-diagnostic-switch-enum)
      case TypeKind::BIGINT:
        return makeFlatVector<int64_t>(
            numElements, [](auto i) { return i * 7; }, nullEvery(7));
      case TypeKind::ROW:
        return makeRowVector(
            {makeFlatVector<int64_t>(numElements, [](auto i) { return i; }),
             makeFlatVector<std::string>(
                 numElements,
                 [](auto i) { return fmt::format("element string {}", i); },
                 nullEvery(5)),
             makeFlatVector<int64_t>(
                 numElements, [](auto i) { return -i; }, nullEvery(3))},
            nullEvery(11));
      case TypeKind::ARRAY:
        return makeArrayVector<int64_t>(
            numElements,
            [](auto i) { return i % 4; },
            [](auto i) { return i + 100; },
            nullEvery(9),
            nullEvery(6));
      default:
        VELOX_UNREACHABLE();
    }
  }

  // Sizes of the rows of an array column: 0 to 'maxSize' - 1 elements.
  static int32_t arraySize(int32_t row, int32_t maxSize, int32_t shift) {
    return (row * 3 + shift) % maxSize;
  }

  static bool isNullArray(int32_t row, int32_t shift) {
    return (row + shift) % 13 == 0;
  }

  // An array of 'elementType' column with rows of arraySize() elements and
  // null rows at isNullArray().
  VectorPtr makeArrays(
      const TypePtr& elementType,
      int32_t size,
      int32_t maxSize,
      int32_t shift) {
    std::vector<vector_size_t> offsets;
    std::vector<vector_size_t> nullRows;
    vector_size_t numElements = 0;
    for (auto row = 0; row < size; ++row) {
      offsets.push_back(numElements);
      if (isNullArray(row, shift)) {
        nullRows.push_back(row);
        continue;
      }
      numElements += arraySize(row, maxSize, shift);
    }
    return makeArrayVector(
        offsets, makeElements(elementType, numElements), nullRows);
  }

  // Runs allocating array functions on arrays of 'elementType' over several
  // batches whose arrays get larger, starting with space for 1 element per
  // row, so that results are written in several installments.
  void testArrayInstallments(const TypePtr& elementType) {
    constexpr int32_t kSize = 1'000;
    constexpr int32_t kNumBatches = 3;
    std::vector<RowVectorPtr> batches;
    int64_t expectedUnits = 0;
    for (auto batch = 0; batch < kNumBatches; ++batch) {
      const int32_t maxSize = 6 + 5 * batch;
      batches.push_back(makeRowVector({
          makeArrays(elementType, kSize, maxSize, 0),
          makeArrays(elementType, kSize, maxSize, 1),
      }));
      for (auto row = 0; row < kSize; ++row) {
        const auto left = isNullArray(row, 0) ? 0 : arraySize(row, maxSize, 0);
        const auto right = isNullArray(row, 1) ? 0 : arraySize(row, maxSize, 1);
        expectedUnits += left;
        if (isNullArray(row, 0)) {
          // reverse(c1) is not computed where concat(reverse(c1), c0) is
          // null because of c0.
          continue;
        }
        expectedUnits += right;
        if (!isNullArray(row, 1)) {
          // The three concats.
          expectedUnits += 3 * (left + right);
        }
      }
    }
    auto plan = PlanBuilder()
                    .values(batches)
                    .project(
                        {"concat(c0, c1)",
                         "reverse(c0)",
                         "concat(reverse(c1), c0)",
                         "cardinality(concat(c1, c0))"})
                    .planNode();
    gflags::FlagSaver saver;
    FLAGS_wave_varlen_units_per_row = 1'000;
    auto installments = wave::numVarlenInstallments();
    assertSameAsCpu(plan);
    const auto installmentsWithSpace =
        wave::numVarlenInstallments() - installments;

    FLAGS_wave_varlen_units_per_row = 1;
    installments = wave::numVarlenInstallments();
    const auto retries = wave::numVarlenRetries();
    const auto units = wave::numVarlenUnitsAllocated();
    assertSameAsCpu(plan);
    EXPECT_LT(retries, wave::numVarlenRetries());
    EXPECT_LT(
        installmentsWithSpace, wave::numVarlenInstallments() - installments);
    // No row is computed twice.
    EXPECT_EQ(expectedUnits, wave::numVarlenUnitsAllocated() - units);
  }

  std::shared_ptr<const RowType> rowType_{
      ROW({"c0", "c1", "c2", "c3"},
          {BIGINT(), BIGINT(), SMALLINT(), DOUBLE()})};
};

TEST_F(FilterProjectTest, roundTrip) {
  std::vector<RowVectorPtr> vectors;
  for (int32_t i = 0; i < 10; ++i) {
    auto vector = std::dynamic_pointer_cast<RowVector>(
        BatchMaker::createBatch(rowType_, 100, *pool_));
    makeNotNull(vector);
    vectors.push_back(vector);
  }
  auto plan = PlanBuilder().values(vectors).planNode();
  AssertQueryBuilder(plan).assertResults(vectors);
}

TEST_F(FilterProjectTest, project) {
  std::vector<RowVectorPtr> vectors;
  for (int32_t i = 0; i < 10; ++i) {
    auto vector = std::dynamic_pointer_cast<RowVector>(
        BatchMaker::createBatch(rowType_, 100, *pool_));
    makeNotNull(vector, 1000000000);
    vectors.push_back(vector);
  }
  createDuckDbTable(vectors);

  assertProject(vectors);
}

TEST_F(FilterProjectTest, filterProject) {
  std::vector<RowVectorPtr> vectors;
  for (int32_t i = 0; i < 1; ++i) {
    auto vector = std::dynamic_pointer_cast<RowVector>(
        BatchMaker::createBatch(rowType_, 100, *pool_));
    makeNotNull(vector, 1000000000);
    vectors.push_back(vector);
  }
  createDuckDbTable(vectors);

  assertFilterProject(
      "c0 < 400000000",
      std::vector<std::string>{"c0", "c1", "c1 + c0 as s", "c2", "c3"},
      vectors);
}

TEST_F(FilterProjectTest, strings) {
  // Short (inline), long and multibyte strings, with nulls.
  std::vector<std::string> words = {
      "apple",
      "a much longer string than twelve bytes",
      "pear",
      "zebra crossing on a long road",
      "\xc3\xa9t\xc3\xa9 caf\xc3\xa9",
      "",
      "m",
      "zz"};
  auto data = makeRowVector({
      makeFlatVector<std::string>(
          2'000,
          [&](auto row) {
            return words[row % words.size()] + std::to_string(row % 3);
          },
          nullEvery(7)),
      makeFlatVector<int64_t>(2'000, [](auto row) { return row; }),
  });
  createDuckDbTable({data});

  assertFilterProject("c0 < 'p'", {"c0", "length(c0)", "c1"}, {data});
  assertFilterProject(
      "c0 = 'a much longer string than twelve bytes1'",
      {"c1", "length(c0)"},
      {data});
  assertFilterProject("c0 <> 'pear2'", {"c0", "c1"}, {data});
}

TEST_F(FilterProjectTest, parallelBoxes) {
  // Makes every pair of independent projections worth a kernel break.
  gflags::FlagSaver saver;
  FLAGS_wave_parallel_min_cost = 1;
  FLAGS_wave_kernel_break_cost = 0;
  FLAGS_ld_cost = 0;
  std::vector<RowVectorPtr> vectors;
  for (int32_t i = 0; i < 3; ++i) {
    auto vector = std::dynamic_pointer_cast<RowVector>(
        BatchMaker::createBatch(rowType_, 1'000, *pool_));
    makeNotNull(vector, 1'000'000);
    vectors.push_back(vector);
  }
  createDuckDbTable(vectors);
  std::vector<std::string> projections = {
      "c0",
      "c0 + c1 * 3 as p1",
      "c0 * 2 - c1 as p2",
      "c0 % 7 + c1 % 11 as p3",
      "(c0 + c1) * 2 as p4",
      "(c0 + c1) * 3 as p5",
      "c1 - c0 % 13 as p6"};
  {
    auto before = wave::numParallelKernelLevels();
    auto plan = PlanBuilder().values(vectors).project(projections).planNode();
    assertQuery(
        plan,
        "SELECT c0, c0 + c1 * 3, c0 * 2 - c1, c0 % 7 + c1 % 11, "
        "(c0 + c1) * 2, (c0 + c1) * 3, c1 - c0 % 13 FROM tmp");
    EXPECT_LT(before, wave::numParallelKernelLevels());
  }
  {
    auto before = wave::numParallelKernelLevels();
    assertFilterProject("c0 % 3 > 0", projections, vectors);
    EXPECT_LT(before, wave::numParallelKernelLevels());
  }
}

TEST_F(FilterProjectTest, parallelBoxError) {
  gflags::FlagSaver saver;
  FLAGS_wave_parallel_min_cost = 1;
  FLAGS_wave_kernel_break_cost = 0;
  FLAGS_ld_cost = 0;
  auto data = makeRowVector(
      {makeFlatVector<int64_t>(12'000, [](auto row) { return row; })});
  auto before = wave::numParallelKernelLevels();
  auto plan = PlanBuilder()
                  .values({data})
                  .project({"c0 * 3 + 1", "5000000 / (c0 - 5000) + c0 * 2"})
                  .planNode();
  VELOX_ASSERT_THROW(
      AssertQueryBuilder(plan).copyResults(pool()), "division by zero");
  EXPECT_LT(before, wave::numParallelKernelLevels());
}

TEST_F(FilterProjectTest, arraysAndMaps) {
  std::vector<std::string> words = {
      "a", "a much longer string value", "bb", "", "another long string"};
  const int32_t size = 1'000;
  auto data = makeRowVector({
      makeBigintArrays(size),
      // Keys are unique within a map of up to 6 entries.
      makeMapVector<int64_t, double>(
          size,
          [](auto row) { return row % 7; },
          [](auto index) { return index % 7; },
          [](auto index) { return index * 1.5; },
          [](auto row) { return row % 11 == 0; },
          [](auto index) { return index % 5 == 2; }),
      makeArrayVector<StringView>(
          size,
          [](auto row) { return row % 4; },
          [&](auto row, auto index) {
            return StringView(words[(row + index) % words.size()]);
          },
          [](auto row) { return row % 9 == 0; }),
  });
  auto project = [&](const std::vector<std::string>& projections) {
    return PlanBuilder().values({data}).project(projections).planNode();
  };
  assertSameAsCpu(project(
      {"cardinality(c0)",
       "array_sum(c0)",
       "contains(c0, 41)",
       "element_at(c0, 2)",
       "element_at(c0, -1)",
       "array_max(c0)",
       "array_min(c0)"}));
  assertSameAsCpu(
      project({"cardinality(c1)", "element_at(c1, 2)", "element_at(c1, 5)"}));
  assertSameAsCpu(project(
      {"cardinality(c2)",
       "contains(c2, 'a much longer string value')",
       "element_at(c2, 1)"}));
  assertSameAsCpu(
      PlanBuilder()
          .values({data})
          .filter("cardinality(c0) > 3")
          .project({"c0", "array_sum(c0) + 1", "c1"})
          .planNode());
}

TEST_F(FilterProjectTest, views) {
  std::vector<std::string> words = {
      "  padded both sides  ",
      "short",
      "a much longer string value with \xc3\xa9 accents \xc3\xa9",
      "",
      " x",
      "trailing   "};
  const int32_t size = 1'000;
  auto data = makeRowVector({
      makeFlatVector<std::string>(
          size,
          [&](auto row) { return words[row % words.size()]; },
          nullEvery(11)),
      makeBigintArrays(size),
      makeMapVector<int64_t, double>(
          size,
          [](auto row) { return row % 7; },
          [](auto index) { return index % 7; },
          [](auto index) { return index * 1.5; },
          [](auto row) { return row % 11 == 0; },
          [](auto index) { return index % 5 == 2; }),
  });
  auto project = [&](const std::vector<std::string>& projections) {
    return PlanBuilder().values({data}).project(projections).planNode();
  };
  assertSameAsCpu(project(
      {"substr(c0, 2)",
       "substr(c0, 3, 20)",
       "substr(c0, -6, 4)",
       "trim(c0)",
       "ltrim(c0)",
       "rtrim(c0)",
       "length(substr(c0, 2, 30))"}));
  assertSameAsCpu(project(
      {"slice(c1, 2, 3)",
       "slice(c1, -2, 5)",
       "cardinality(slice(c1, 3, 4))",
       "array_sum(slice(c1, 1, 2))"}));
  assertSameAsCpu(project(
      {"map_keys(c2)",
       "map_values(c2)",
       "array_max(map_keys(c2))",
       "element_at(map_values(c2), 2)"}));
}

TEST_F(FilterProjectTest, allocation) {
  // Starts with 1 byte or element per row so that the first allocation runs
  // out and rows are retried.
  gflags::FlagSaver saver;
  FLAGS_wave_varlen_units_per_row = 1;
  std::vector<std::string> words = {
      "short",
      "a much longer string value with \xc3\xa9 accents \xc3\xa9",
      "",
      "twelve bytes",
      "thirteen byte"};
  const int32_t size = 2'000;
  auto data = makeRowVector({
      makeFlatVector<std::string>(
          size,
          [&](auto row) { return words[row % words.size()]; },
          nullEvery(11)),
      makeFlatVector<std::string>(
          size, [&](auto row) { return words[(row / 3) % words.size()]; }),
      makeBigintArrays(size),
      makeArrayVector<int64_t>(
          size,
          [](auto row) { return row % 6; },
          [](auto index) { return index + 1'000; },
          [](auto row) { return row % 17 == 0; }),
      makeFlatVector<int64_t>(size, [](auto row) { return row; }),
  });
  auto project = [&](const std::vector<std::string>& projections) {
    return PlanBuilder().values({data}).project(projections).planNode();
  };
  auto retries = wave::numVarlenRetries();
  assertSameAsCpu(project(
      {"concat(c0, c1)",
       "concat(c0, '-', c1)",
       "reverse(c0)",
       "length(concat(c0, c1, c0))"}));
  EXPECT_LT(retries, wave::numVarlenRetries());
  retries = wave::numVarlenRetries();
  assertSameAsCpu(project(
      {"concat(c2, c3)",
       "reverse(c2)",
       "cardinality(concat(c2, c3))",
       "array_sum(reverse(c3))"}));
  EXPECT_LT(retries, wave::numVarlenRetries());
  // A filter in front puts the allocating calls in a kernel of their own.
  assertSameAsCpu(
      PlanBuilder()
          .values({data})
          .filter("c4 % 3 > 0")
          .project({"c4", "concat(c0, c1)", "concat(c2, c3)"})
          .planNode());
}

// Concats one after the other in one kernel box. A row that runs out of
// space at the first concat does not reach the second, so retries have rows
// that failed at the first and rows that failed at the second.
TEST_F(FilterProjectTest, allocationConsecutiveInBox) {
  gflags::FlagSaver saver;
  FLAGS_wave_varlen_units_per_row = 1;
  FLAGS_wave_parallel_min_cost = 1'000'000'000;
  const int32_t size = 2'000;
  auto data = makeConcatData(size);
  int64_t expectedBytes = 0;
  for (auto row = 0; row < size; ++row) {
    expectedBytes += allocatedBytes(shortString(row) + shortString(row));
    expectedBytes += allocatedBytes(longString(row) + middleString(row));
    expectedBytes +=
        allocatedBytes(middleString(row) + longString(row) + middleString(row));
  }
  const auto levels = wave::numParallelKernelLevels();
  const auto retries = wave::numVarlenRetries();
  const auto bytes = wave::numVarlenUnitsAllocated();
  assertSameAsCpu(
      PlanBuilder()
          .values({data})
          .project(
              {"concat(c2, c2)",
               "concat(c0, c1)",
               "concat(c1, c0, c1)",
               "c3 * 2"})
          .planNode());
  EXPECT_EQ(levels, wave::numParallelKernelLevels());
  // The first round has failures at both long concats, the second at least
  // at the last one.
  EXPECT_LE(retries + 3, wave::numVarlenRetries());
  // No concat is computed twice for a row.
  EXPECT_EQ(expectedBytes, wave::numVarlenUnitsAllocated() - bytes);
}

// The same concats, each in its own parallel kernel box. The box of
// concat(c2, c2) does not run out of space and must not run again.
TEST_F(FilterProjectTest, allocationConsecutiveInParallelBoxes) {
  gflags::FlagSaver saver;
  FLAGS_wave_varlen_units_per_row = 1;
  FLAGS_wave_parallel_min_cost = 1;
  FLAGS_wave_kernel_break_cost = 0;
  FLAGS_ld_cost = 0;
  const int32_t size = 2'000;
  auto data = makeConcatData(size);
  int64_t expectedBytes = 0;
  for (auto row = 0; row < size; ++row) {
    expectedBytes += allocatedBytes(shortString(row) + shortString(row));
    expectedBytes += allocatedBytes(longString(row) + middleString(row));
    expectedBytes +=
        allocatedBytes(middleString(row) + longString(row) + middleString(row));
  }
  const auto levels = wave::numParallelKernelLevels();
  const auto retries = wave::numVarlenRetries();
  const auto bytes = wave::numVarlenUnitsAllocated();
  assertSameAsCpu(
      PlanBuilder()
          .values({data})
          .project(
              {"concat(c2, c2)",
               "concat(c0, c1)",
               "concat(c1, c0, c1)",
               "c3 * 2"})
          .planNode());
  EXPECT_LT(levels, wave::numParallelKernelLevels());
  EXPECT_LE(retries + 2, wave::numVarlenRetries());
  EXPECT_EQ(expectedBytes, wave::numVarlenUnitsAllocated() - bytes);
}

TEST_F(FilterProjectTest, allocationBeforeFilter) {
  gflags::FlagSaver saver;
  FLAGS_wave_varlen_units_per_row = 1;
  const int32_t size = 2'000;
  auto data = makeRowVector({
      makeFlatVector<std::string>(
          size,
          [](auto row) {
            return fmt::format("string number {} of many", row);
          }),
      makeFlatVector<std::string>(
          size, [](auto row) { return fmt::format("-{}-", row % 7); }),
      makeFlatVector<int64_t>(size, [](auto row) { return row; }),
  });
  // Retriable kernel, then a filter kernel.
  assertSameAsCpu(
      PlanBuilder()
          .values({data})
          .project({"c2", "concat(c0, c1) as x"})
          .filter("length(x) % 2 = 0")
          .project({"c2", "x"})
          .planNode());
}

TEST_F(FilterProjectTest, allocationAroundFilter) {
  gflags::FlagSaver saver;
  FLAGS_wave_varlen_units_per_row = 1;
  const int32_t size = 2'000;
  auto data = makeRowVector({
      makeFlatVector<std::string>(
          size,
          [](auto row) {
            return fmt::format("string number {} of many", row);
          }),
      makeFlatVector<std::string>(
          size, [](auto row) { return fmt::format("-{}-", row % 7); }),
      makeFlatVector<int64_t>(size, [](auto row) { return row; }),
  });
  // Retriable kernel, filter kernel, retriable kernel.
  assertSameAsCpu(
      PlanBuilder()
          .values({data})
          .project({"c2", "c1", "concat(c0, c1) as x"})
          .filter("c2 % 3 > 0")
          .project({"c2", "x", "concat(x, c1) as y"})
          .planNode());
}

TEST_F(FilterProjectTest, allocationInParallelBoxes) {
  gflags::FlagSaver saver;
  FLAGS_wave_varlen_units_per_row = 1;
  FLAGS_wave_parallel_min_cost = 1;
  FLAGS_wave_kernel_break_cost = 0;
  FLAGS_ld_cost = 0;
  const int32_t size = 2'000;
  auto data = makeRowVector({
      makeFlatVector<std::string>(
          size,
          [](auto row) {
            return fmt::format("string number {} of many", row);
          }),
      makeBigintArrays(size),
      makeFlatVector<int64_t>(size, [](auto row) { return row; }),
  });
  auto levels = wave::numParallelKernelLevels();
  auto retries = wave::numVarlenRetries();
  assertSameAsCpu(
      PlanBuilder()
          .values({data})
          .project(
              {"concat(c0, '/', c0)",
               "reverse(c1)",
               "c2 * 3 + 1",
               "concat(c1, c1)"})
          .planNode());
  EXPECT_LT(levels, wave::numParallelKernelLevels());
  EXPECT_LT(retries, wave::numVarlenRetries());
}

// A parallel level with retriable calls, followed by a kernel with a retriable
// call on its results.
TEST_F(FilterProjectTest, allocationInConsecutiveKernels) {
  gflags::FlagSaver saver;
  FLAGS_wave_varlen_units_per_row = 1;
  FLAGS_wave_parallel_min_cost = 1;
  FLAGS_wave_kernel_break_cost = 0;
  FLAGS_ld_cost = 0;
  const int32_t size = 2'000;
  auto data = makeRowVector({
      makeFlatVector<std::string>(
          size,
          [](auto row) {
            return fmt::format("string number {} of many", row);
          }),
      makeBigintArrays(size),
      makeFlatVector<int64_t>(size, [](auto row) { return row; }),
  });
  auto levels = wave::numParallelKernelLevels();
  auto retries = wave::numVarlenRetries();
  assertSameAsCpu(
      PlanBuilder()
          .values({data})
          .project(
              {"concat(c0, '/', c0) as x",
               "reverse(c1) as y",
               "c2 * 3 + 1 as z",
               "concat(c1, c1) as w"})
          .project({"concat(x, '!') as x2", "z", "y", "w"})
          .planNode());
  EXPECT_LT(levels, wave::numParallelKernelLevels());
  EXPECT_LT(retries, wave::numVarlenRetries());
}

// Array results written in several installments, for scalar, struct and
// array elements.
TEST_F(FilterProjectTest, arrayInstallments) {
  for (const auto& elementType : std::vector<TypePtr>{
           BIGINT(),
           ROW({{"c0", BIGINT()}, {"c1", VARCHAR()}, {"c2", BIGINT()}}),
           ARRAY(BIGINT())}) {
    SCOPED_TRACE(elementType->toString());
    testArrayInstallments(elementType);
  }
}

// Functions registered with type variables, on nested types.
TEST_F(FilterProjectTest, typeVariableRegistrations) {
  const int32_t size = 1'000;
  auto data = makeRowVector({
      makeArrays(ARRAY(BIGINT()), size, 6, 0),
      makeArrays(
          ROW({{"c0", BIGINT()}, {"c1", VARCHAR()}, {"c2", BIGINT()}}),
          size,
          5,
          1),
      makeMapVector<int64_t, int64_t>(
          size,
          [](auto row) { return row % 4; },
          [](auto index) { return index; },
          [](auto index) { return index * 2; },
          nullEvery(9)),
  });
  auto project = [&](const std::vector<std::string>& projections) {
    return PlanBuilder().values({data}).project(projections).planNode();
  };
  assertSameAsCpu(project(
      {"cardinality(c0)",
       "cardinality(c1)",
       "cardinality(c2)",
       "slice(c0, 2, 3)",
       "slice(c1, -2, 1)",
       "element_at(c0, 1)",
       "element_at(c0, -1)",
       "map_keys(c2)",
       "map_values(c2)"}));
  assertSameAsCpu(project(
      {"concat(c0, slice(c0, 1, 2))",
       "concat(c1, c1, reverse(c1))",
       "reverse(c1)",
       "cardinality(concat(c1, c1))"}));
}

// element_at and subscript return struct elements: scalar fields, and a
// struct with an array and a struct field.
TEST_F(FilterProjectTest, structResults) {
  const int32_t size = 1'000;
  const auto numElements = 3 * size;
  auto nested = makeRowVector(
      {makeArrayVector<int64_t>(
           numElements,
           [](auto i) { return i % 4; },
           [](auto i) { return i; },
           nullEvery(9)),
       makeRowVector(
           {makeFlatVector<int64_t>(
                numElements, [](auto i) { return i * 2; }, nullEvery(4)),
            makeFlatVector<std::string>(
                numElements,
                [](auto i) { return fmt::format("nested struct field {}", i); },
                nullEvery(6))},
           nullEvery(10))},
      nullEvery(7));
  // Three elements per row.
  std::vector<vector_size_t> offsets;
  offsets.reserve(size);
  for (auto row = 0; row < size; ++row) {
    offsets.push_back(row * 3);
  }
  auto data = makeRowVector({
      makeArrays(
          ROW({{"c0", BIGINT()}, {"c1", VARCHAR()}, {"c2", BIGINT()}}),
          size,
          5,
          1),
      makeArrayVector(offsets, nested),
  });
  auto project = [&](const std::vector<std::string>& projections) {
    return PlanBuilder().values({data}).project(projections).planNode();
  };
  assertSameAsCpu(project(
      {"element_at(c0, 1)",
       "element_at(c0, -1)",
       "element_at(c1, 2)",
       "c1[3]"}));
}

// map_concat() and map() allocate maps. Starting with space for 1 entry per
// row, rows run out of space. map() raises errors, here inside TRY.
TEST_F(FilterProjectTest, allocatingMaps) {
  const int32_t size = 1'000;
  // Row r of keys has r % 5 keys 3 * j. Every 11th row has a null key and
  // every 13th a duplicate. Every 7th row has one more value than keys.
  std::vector<std::optional<std::vector<std::optional<int64_t>>>> keys;
  std::vector<std::string> strings;
  strings.reserve(6 * size);
  for (auto row = 0; row < size; ++row) {
    std::vector<std::optional<int64_t>> rowKeys;
    rowKeys.reserve(row % 5);
    for (auto j = 0; j < row % 5; ++j) {
      rowKeys.emplace_back(3 * j);
    }
    if (row % 11 == 0 && !rowKeys.empty()) {
      rowKeys[0] = std::nullopt;
    } else if (row % 13 == 0 && rowKeys.size() >= 2) {
      rowKeys[1] = rowKeys[0];
    }
    keys.emplace_back(std::move(rowKeys));
  }
  for (auto i = 0; i < 6 * size; ++i) {
    strings.push_back(fmt::format("map value string {}", i));
  }
  auto data = makeRowVector({
      makeMapVector<int64_t, int64_t>(
          size,
          [](auto row) { return row % 6; },
          [](auto index) { return index % 6; },
          [](auto index) { return index; },
          nullEvery(9)),
      makeMapVector<int64_t, int64_t>(
          size,
          [](auto row) { return row % 4; },
          [](auto index) { return (index % 4) * 2; },
          [](auto index) { return -index; }),
      makeNullableArrayVector<int64_t>(keys),
      makeArrayVector<StringView>(
          size,
          [](auto row) { return row % 5 + (row % 7 == 0 ? 1 : 0); },
          [&](auto index) { return StringView(strings[index]); }),
  });
  auto project = [&](const std::vector<std::string>& projections) {
    return PlanBuilder().values({data}).project(projections).planNode();
  };
  auto plan = project(
      {"map_concat(c0, c1)",
       "map_concat(c1, c0)",
       "try(map(c2, c3))",
       "try(map(c2, c2))",
       "try(map_keys(map(reverse(c2), c3)))"});
  {
    gflags::FlagSaver saver;
    FLAGS_wave_varlen_units_per_row = 1;
    const auto installments = wave::numVarlenInstallments();
    assertSameAsCpu(plan);
    EXPECT_LT(installments, wave::numVarlenInstallments());
  }
  {
    gflags::FlagSaver saver;
    FLAGS_wave_thread_max_elements = 1;
    const auto kernels = wave::numVarlenGiveUpKernels();
    assertSameAsCpu(plan);
    EXPECT_LT(kernels, wave::numVarlenGiveUpKernels());
  }
  auto mapError = [&](const std::string& keys, const std::string& values) {
    auto input = makeRowVector({
        makeArrayVectorFromJson<int64_t>({keys}),
        makeArrayVectorFromJson<int64_t>({values}),
    });
    return PlanBuilder().values({input}).project({"map(c0, c1)"}).planNode();
  };
  VELOX_ASSERT_THROW(
      AssertQueryBuilder(mapError("[1, 2]", "[1]")).copyResults(pool()),
      "Key and value arrays must be the same length");
  VELOX_ASSERT_THROW(
      AssertQueryBuilder(mapError("[1, null]", "[1, 2]")).copyResults(pool()),
      "map key cannot be null");
  VELOX_ASSERT_THROW(
      AssertQueryBuilder(mapError("[1, 1]", "[1, 2]")).copyResults(pool()),
      "Duplicate map keys");
}

// contains() of arrays and structs in arrays: elementwise equality with
// nulls as in Velox.
TEST_F(FilterProjectTest, nestedContains) {
  const int32_t size = 2'000;
  // Row r has r % 6 inner arrays [r % 3 + j, j]. Every 7th row has a null
  // inner array. c1 is [r % 3 + 1, 1], found in rows with 2 or more inner
  // arrays.
  std::vector<std::vector<int64_t>> inner;
  std::vector<vector_size_t> offsets;
  std::vector<vector_size_t> nullInner;
  for (auto row = 0; row < size; ++row) {
    offsets.push_back(static_cast<vector_size_t>(inner.size()));
    for (auto j = 0; j < row % 6; ++j) {
      if (row % 7 == 0 && j == 0) {
        nullInner.push_back(static_cast<vector_size_t>(inner.size()));
      }
      inner.push_back({row % 3 + j, j});
    }
  }
  auto innerVector = makeArrayVector<int64_t>(inner);
  for (auto index : nullInner) {
    innerVector->setNull(index, true);
  }
  auto data = makeRowVector({
      makeArrayVector(offsets, innerVector, {5, 50}),
      makeArrayVector<int64_t>(
          size,
          [](auto) { return 2; },
          [](auto i) { return i % 2 == 0 ? (i / 2) % 3 + 1 : 1; }),
  });
  auto project = [&](const std::vector<std::string>& projections) {
    return PlanBuilder().values({data}).project(projections).planNode();
  };
  assertSameAsCpu(project({"contains(c0, c1)", "contains(c1, 1)"}));
  {
    // Maps are equal with their keys in any order.
    auto maps = makeMapVectorFromJson<int64_t, int64_t>(
        {"{1: 10, 2: 20}", "{3: 30}", "{2: 20, 1: 10}", "{1: 10}"});
    auto mapData = makeRowVector({
        makeArrayVector({0, 2, 3}, maps),
        makeMapVectorFromJson<int64_t, int64_t>(
            {"{2: 20, 1: 10}", "{1: 10, 2: 20}", "{1: 10, 2: 20}"}),
    });
    assertSameAsCpu(
        PlanBuilder()
            .values({mapData})
            .project({"contains(c0, c1)"})
            .planNode());
  }
  {
    // Inner arrays of more elements than one thread takes go to warps or
    // blocks.
    gflags::FlagSaver saver;
    FLAGS_wave_thread_max_elements = 4;
    const auto kernels = wave::numVarlenGiveUpKernels();
    assertSameAsCpu(project({"contains(c0, c1)"}));
    EXPECT_LT(kernels, wave::numVarlenGiveUpKernels());
  }
  // A null inside an element makes a comparison indeterminate. Velox throws
  // if that comes before a match, in thread and in group kernels.
  auto withNullInside = makeRowVector({
      makeArrayVectorFromJson<int64_t>({"[1, 2]"}),
      makeNestedArrayVectorFromJson<int64_t>({"[[1, null], [1, 2]]"}),
  });
  auto nullInsidePlan = PlanBuilder()
                            .values({withNullInside})
                            .project({"contains(c1, c0)"})
                            .planNode();
  VELOX_ASSERT_THROW(
      AssertQueryBuilder(nullInsidePlan).copyResults(pool()),
      "contains does not support arrays with elements that contain null");
  {
    gflags::FlagSaver saver;
    FLAGS_wave_thread_max_elements = 1;
    VELOX_ASSERT_THROW(
        AssertQueryBuilder(nullInsidePlan).copyResults(pool()),
        "contains does not support arrays with elements that contain null");
  }
}

// A null literal argument makes a function that propagates nulls null for
// all rows, without running it. The result column is then a constant.
TEST_F(FilterProjectTest, nullLiteralArgument) {
  auto data = makeRowVector({
      makeArrayVector<int64_t>(
          1'000, [](auto row) { return row % 3; }, [](auto i) { return i; }),
      makeFlatVector<int64_t>(1'000, [](auto row) { return row; }),
  });
  auto plan = PlanBuilder()
                  .values({data})
                  .project(
                      {"subscript(c0, cast(null as bigint))",
                       "c1 + subscript(c0, cast(null as bigint))",
                       "c1 * 2"})
                  .planNode();
  assertSameAsCpu(plan);
}

// A function that returns null for inputs that are not null, like
// element_at() of a missing key, makes a function over it null.
TEST_F(FilterProjectTest, nullFromFunctionUnderNullCheck) {
  const int32_t size = 1'000;
  auto data = makeRowVector({
      makeMapVector<int64_t, int64_t>(
          size,
          [](auto row) { return row % 4; },
          [](auto index) { return index % 4; },
          [](auto index) { return index; }),
      makeArrayVector<int64_t>(
          size, [](auto row) { return row % 3; }, [](auto i) { return i; }),
  });
  auto plan = PlanBuilder()
                  .values({data})
                  .project(
                      {"element_at(c0, 2) + 1",
                       "cardinality(concat(c1, slice(c1, element_at(c0, 1), "
                       "1)))"})
                  .planNode();
  assertSameAsCpu(plan);
  // Velox evaluates the arguments of a function in order and skips the rest
  // for a row once one is null. The negative slice length is then not an
  // error.
  assertSameAsCpu(
      PlanBuilder()
          .values({data})
          .project({"concat(slice(c1, element_at(c0, 7), cast(2 as bigint)), "
                    "slice(c1, cast(1 as bigint), cast(-1 as bigint)))"})
          .planNode());
}

// Velox ignores an error in an argument of a function that propagates nulls
// if another argument is null for the row, also one evaluated after it.
TEST_F(FilterProjectTest, nullCancelsError) {
  const int32_t size = 1'000;
  // c1 has one entry per row, key 2 in rows where 'withKey' is true, else 1.
  auto makeData = [&](std::function<bool(vector_size_t)> withKey) {
    return makeRowVector({
        makeArrayVector<int64_t>(
            size, [](auto) { return 2; }, [](auto i) { return i; }),
        makeMapVector<int64_t, int64_t>(
            size,
            [](auto) { return 1; },
            [&](auto index) { return withKey(index) ? 2 : 1; },
            [](auto index) { return index; }),
        // Arrays of 4 keys, 0 0 at the start in every 7th row.
        makeArrayVector<int64_t>(
            size,
            [](auto) { return 4; },
            [](auto i) { return (i / 4) % 7 == 0 && i % 4 < 2 ? 0 : i; }),
    });
  };
  auto project = [&](const RowVectorPtr& data, const std::string& expression) {
    return PlanBuilder().values({data}).project({expression}).planNode();
  };
  auto noKey = makeData([](auto) { return false; });
  // The subscript fails before element_at returns null.
  assertSameAsCpu(project(noKey, "subscript(c0, 5) + element_at(c1, 2)"));
  assertSameAsCpu(project(noKey, "element_at(c1, 2) + subscript(c0, 5)"));
  // Where element_at is not null, the error stands.
  VELOX_ASSERT_THROW(
      AssertQueryBuilder(project(
                             makeData([](auto row) { return row == 500; }),
                             "subscript(c0, 5) + element_at(c1, 2)"))
          .copyResults(pool()),
      "Array subscript out of bounds");
  // element_at over the failed slice does not run, so its null does not
  // cancel the error.
  VELOX_ASSERT_THROW(
      AssertQueryBuilder(
          project(
              noKey,
              "element_at(slice(c0, cast(1 as bigint), cast(-1 as bigint)), 1)"
              " + element_at(c1, 1)"))
          .copyResults(pool()),
      "should not be negative");
  {
    // map() with duplicate keys fails in the kernel for rows given up on.
    gflags::FlagSaver saver;
    FLAGS_wave_thread_max_elements = 1;
    const auto kernels = wave::numVarlenGiveUpKernels();
    assertSameAsCpu(
        project(noKey, "cardinality(map(c2, c2)) + element_at(c1, 2)"));
    EXPECT_LT(kernels, wave::numVarlenGiveUpKernels());
  }
}

// sum() of BIGINT fails if the sum does not fit, with and without grouping.
TEST_F(FilterProjectTest, sumOverflow) {
  constexpr int64_t kMax = std::numeric_limits<int64_t>::max();
  auto makeData = [&](int64_t value) {
    return makeRowVector({
        makeFlatVector<int64_t>(1'000, [](auto row) { return row % 3; }),
        makeFlatVector<int64_t>(
            1'000, [&](auto row) { return row % 2 ? value : value - 1; }),
    });
  };
  auto sum = [&](const RowVectorPtr& data,
                 const std::vector<std::string>& keys) {
    return PlanBuilder()
        .values({data})
        .singleAggregation(keys, {"sum(c1)"})
        .planNode();
  };
  for (auto sign : {1, -1}) {
    auto fits = makeData(sign * (kMax / 1'000));
    assertSameAsCpu(sum(fits, {}));
    assertSameAsCpu(sum(fits, {"c0"}));
    auto overflows = makeData(sign * (kMax / 300));
    VELOX_ASSERT_THROW(
        AssertQueryBuilder(sum(overflows, {})).copyResults(pool()),
        "integer overflow");
    VELOX_ASSERT_THROW(
        AssertQueryBuilder(sum(overflows, {"c0"})).copyResults(pool()),
        "integer overflow");
  }
}

// A subexpression shared by many expressions is computed once. A null or an
// error in it applies to each expression that uses it.
TEST_F(FilterProjectTest, sharedSubexpressions) {
  const int32_t size = 1'000;
  // c1 is 0 in every 10th row. c2 is null in every 10th row, c3 in every
  // 20th.
  auto data = makeRowVector({
      makeFlatVector<int64_t>(size, [](auto row) { return row; }),
      makeFlatVector<int64_t>(size, [](auto row) { return row % 10; }),
      makeFlatVector<int64_t>(
          size, [](auto row) { return row; }, nullEvery(10)),
      makeFlatVector<int64_t>(
          size, [](auto row) { return row; }, nullEvery(20)),
  });
  auto project = [&](const std::vector<std::string>& expressions) {
    return PlanBuilder().values({data}).project(expressions).planNode();
  };
  // A null in c2 skips the first expression, the second still needs c0 + c1.
  assertSameAsCpu(project({"(c0 + c1) * c2", "(c0 + c1) * 2"}));
  // The null in c2 cancels the division by 0 in both expressions.
  assertSameAsCpu(project({"c0 / c1 + c2", "c0 / c1 * c2"}));
  // c3 is not null in every row where c2 is, so the error stands.
  VELOX_ASSERT_THROW(
      AssertQueryBuilder(project({"c0 / c1 + c2", "c0 / c1 * c3"}))
          .copyResults(pool()),
      "division by zero");
  // The shared division is also a result by itself.
  VELOX_ASSERT_THROW(
      AssertQueryBuilder(project({"c0 / c1 + c2", "c0 / c1"}))
          .copyResults(pool()),
      "division by zero");
  // TRY makes the second expression null where the first is cancelled.
  assertSameAsCpu(project({"c0 / c1 + c2", "try(c0 / c1 * 2)"}));
  // The same expression twice.
  assertSameAsCpu(project({"c0 + c2", "c0 + c2"}));
  assertSameAsCpu(project({"c0 + c2", "try(c0 + c3)", "c0 + c2"}));
}

// TRY turns errors into nulls: in a scalar function, in the thread kernel of
// a variable length function and in the kernel for rows given up on. A TRY
// under a function that propagates nulls makes that function null.
TEST_F(FilterProjectTest, tryErrors) {
  const int32_t size = 1'000;
  auto data = makeRowVector({
      makeFlatVector<int64_t>(size, [](auto row) { return row; }),
      makeFlatVector<int64_t>(size, [](auto row) { return row % 10; }),
      makeArrayVector<int64_t>(
          size, [](auto) { return 2; }, [](auto i) { return i % 2 + 1; }),
      makeArrayVector<int64_t>(
          size,
          [](auto row) { return row % 8; },
          [](auto index) { return index; }),
      makeFlatVector<int32_t>(
          size, [](auto row) { return row % 7 == 0 ? 6 : 2; }),
  });
  // Every 5th row has a null inside its first inner array, which comes
  // before the match.
  std::vector<std::optional<std::vector<std::optional<int64_t>>>> inner;
  std::vector<vector_size_t> offsets;
  for (auto row = 0; row < size; ++row) {
    offsets.push_back(static_cast<vector_size_t>(inner.size()));
    if (row % 5 == 0) {
      inner.emplace_back(std::vector<std::optional<int64_t>>{1, std::nullopt});
    }
    inner.emplace_back(std::vector<std::optional<int64_t>>{1, 2});
  }
  auto nested = makeRowVector({
      makeArrayVector(offsets, makeNullableArrayVector<int64_t>(inner)),
      makeArrayVector<int64_t>(
          size, [](auto) { return 2; }, [](auto i) { return i % 2 + 1; }),
  });
  auto project = [](const RowVectorPtr& input,
                    const std::vector<std::string>& projections) {
    return PlanBuilder().values({input}).project(projections).planNode();
  };
  assertSameAsCpu(project(
      data,
      {"try(c0 / c1)",
       "try(c0 / c1) + 1",
       "try(c0 / c1 + c0 / (c1 - 1))",
       "try(combinations(c3, c4))"}));
  assertSameAsCpu(project(nested, {"try(contains(c0, c1))"}));
  {
    gflags::FlagSaver saver;
    FLAGS_wave_thread_max_elements = 1;
    const auto kernels = wave::numVarlenGiveUpKernels();
    assertSameAsCpu(
        project(nested, {"try(contains(c0, c1))", "c1", "cardinality(c0)"}));
    EXPECT_LT(kernels, wave::numVarlenGiveUpKernels());
  }
}

// An error in the lambda for one element is an error of the row: TRY makes
// the row null, a null in another argument cancels it, else the query fails.
// A TRY in the lambda makes the element null. An element that decides a
// match wins over errors in other elements.
TEST_F(FilterProjectTest, lambdaErrors) {
  const int32_t size = 1'000;
  // c0 has a 0 in about half of the rows. c1 has a 0 only in rows where c2
  // is null.
  auto data = makeRowVector({
      makeArrayVector<int64_t>(
          size,
          [](auto row) { return row % 6; },
          [](auto index) { return index % 5; },
          nullEvery(11)),
      makeArrayVector<int64_t>(
          size,
          [](auto) { return 3; },
          [](auto index) { return index / 3 % 9 == 0 ? 0 : index; }),
      makeFlatVector<int64_t>(
          size, [](auto row) { return row; }, nullEvery(9)),
      makeFlatVector<int64_t>(size, [](auto row) { return row % 4; }),
  });
  auto project = [&](const std::vector<std::string>& expressions) {
    return PlanBuilder().values({data}).project(expressions).planNode();
  };
  assertSameAsCpu(project(
      {"try(transform(c0, x -> 10 / x))",
       "transform(c0, x -> try(10 / x))",
       "try(filter(c0, x -> 10 / x > 2))",
       "try(cardinality(filter(c0, x -> 10 / x > 2)) + 1)"}));
  assertSameAsCpu(project(
      {"try(any_match(c0, x -> 10 / x > 3))",
       "try(all_match(c0, x -> 10 / x < 3))",
       "try(none_match(c0, x -> 10 / x = 5))",
       "any_match(c0, x -> x = 0 or 10 / x > 3)"}));
  // The rows with a 0 in c1 are null by c2.
  assertSameAsCpu(project({"cardinality(transform(c1, x -> 10 / x)) + c2"}));
  // A capture that is 0 makes errors, one that is null makes nulls.
  assertSameAsCpu(project({"try(transform(c0, x -> x / c3))"}));
  VELOX_ASSERT_THROW(
      AssertQueryBuilder(project({"transform(c0, x -> 10 / x)"}))
          .copyResults(pool()),
      "division by zero");
  VELOX_ASSERT_THROW(
      AssertQueryBuilder(project({"filter(c0, x -> 10 / x > 2)"}))
          .copyResults(pool()),
      "division by zero");
  VELOX_ASSERT_THROW(
      AssertQueryBuilder(project({"all_match(c0, x -> 10 / x < 30)"}))
          .copyResults(pool()),
      "division by zero");
}

// combinations() allocates the inner arrays and their elements at two
// levels. Starting with space for 1 unit per row, both levels run out.
TEST_F(FilterProjectTest, combinations) {
  auto binomial = [](int64_t n, int64_t k) {
    int64_t result = 1;
    for (auto i = 1; i <= k; ++i) {
      result = result * (n - k + i) / i;
    }
    return n < k ? 0 : result;
  };
  for (const auto& elementType : std::vector<TypePtr>{
           BIGINT(),
           VARCHAR(),
           ROW({{"c0", BIGINT()}, {"c1", VARCHAR()}, {"c2", BIGINT()}})}) {
    SCOPED_TRACE(elementType->toString());
    const int32_t size = 1'000;
    // Up to 19 elements: C(19, 3) * 4 is more than one thread takes.
    const int32_t maxSize = 20;
    std::vector<RowVectorPtr> batches;
    if (elementType->isVarchar()) {
      batches.push_back(makeRowVector({makeArrayVector<std::string>(
          size,
          [&](auto row) { return arraySize(row, maxSize, 0); },
          [](auto i) { return fmt::format("string element {}", i); },
          [](auto row) { return isNullArray(row, 0); },
          nullEvery(7))}));
    } else {
      batches.push_back(
          makeRowVector({makeArrays(elementType, size, maxSize, 0)}));
    }
    int64_t expectedUnits = 0;
    for (auto row = 0; row < size; ++row) {
      if (isNullArray(row, 0)) {
        continue;
      }
      const auto n = arraySize(row, maxSize, 0);
      for (auto k : {0, 2, 3}) {
        // Inner arrays at level 0, their elements at level 1.
        expectedUnits += binomial(n, k) * (1 + k);
      }
    }
    auto plan = PlanBuilder()
                    .values(batches)
                    .project(
                        {"combinations(c0, cast(0 as integer))",
                         "combinations(c0, cast(2 as integer))",
                         "combinations(c0, cast(3 as integer))"})
                    .planNode();
    gflags::FlagSaver saver;
    FLAGS_wave_varlen_units_per_row = 1;
    const auto retries = wave::numVarlenRetries();
    const auto kernels = wave::numVarlenGiveUpKernels();
    const auto units = wave::numVarlenUnitsAllocated();
    assertSameAsCpu(plan);
    EXPECT_LT(retries, wave::numVarlenRetries());
    EXPECT_LT(kernels, wave::numVarlenGiveUpKernels());
    // No row is computed twice and space left unused at one level when the
    // other did not fit is not counted.
    EXPECT_EQ(expectedUnits, wave::numVarlenUnitsAllocated() - units);
  }
}

TEST_F(FilterProjectTest, combinationsError) {
  auto data = makeRowVector({
      makeArrayVector<int64_t>(
          100, [](auto row) { return row % 60; }, [](auto i) { return i; }),
  });
  auto run = [&](const std::string& projection) {
    auto plan = PlanBuilder().values({data}).project({projection}).planNode();
    return AssertQueryBuilder(plan).copyResults(pool());
  };
  VELOX_ASSERT_THROW(
      run("combinations(c0, cast(-1 as integer))"),
      "combination size must not be negative");
  VELOX_ASSERT_THROW(
      run("combinations(c0, cast(6 as integer))"),
      "combination size must not exceed 5");
  VELOX_ASSERT_THROW(
      run("combinations(c0, cast(5 as integer))"),
      "combinations exceed max size of 100000");
}

// Functions with a lambda over arrays with nulls, with and without captured
// columns.
TEST_F(FilterProjectTest, lambdas) {
  const int32_t size = 1'000;
  auto data = makeRowVector({
      makeBigintArrays(size),
      makeFlatVector<int64_t>(
          size, [](auto row) { return row % 20; }, nullEvery(7)),
      makeArrayVector<int64_t>(
          size,
          [](auto row) { return row % 4; },
          [](auto index) { return index % 30; },
          nullEvery(9)),
  });
  auto project = [&](const std::vector<std::string>& expressions) {
    return PlanBuilder().values({data}).project(expressions).planNode();
  };
  // Lambdas in lambdas run on the thread of the outer element. The inner
  // lambda uses an outer parameter and an array captured by the outer one.
  assertSameAsCpu(project(
      {"filter(c0, x -> any_match(c2, y -> y = x + c1))",
       "transform(c0, x -> reduce(c2, x, (s, y) -> s * 2 + y, s -> s))",
       "transform(c0, x -> find_first(c2, y -> y > x))"}));
  assertSameAsCpu(project(
      {"transform(c0, x -> x * 2)",
       "transform(c0, x -> x + c1)",
       "filter(c0, x -> x % 2 = 0)",
       "filter(c0, x -> x > c1)"}));
  assertSameAsCpu(project(
      {"any_match(c0, x -> x > 20)",
       "all_match(c0, x -> x % 2 = 0)",
       "none_match(c0, x -> x = c1)",
       "cardinality(filter(c0, x -> x > c1))"}));
  // c1 is loaded for the lambda only where c0 is not null.
  assertSameAsCpu(project({"transform(c0, x -> x + c1)", "c1 * 3"}));
  // A null literal array makes the result null.
  assertSameAsCpu(
      project({"transform(slice(c0, cast(null as bigint), 2), x -> x)"}));

  auto strings = makeRowVector({makeArrayVector<std::string>(
      size,
      [](auto row) { return row % 5; },
      [](auto index) { return std::string(index % 20, 'a' + index % 26); },
      nullEvery(13),
      nullEvery(7))});
  assertSameAsCpu(
      PlanBuilder()
          .values({strings})
          .project(
              {"transform(c0, x -> length(x))",
               "transform(c0, x -> substr(x, 3))",
               "filter(c0, x -> length(x) > 10)",
               "any_match(c0, x -> x = 'ccc')"})
          .planNode());
}

// find_first() and find_first_index() stop at the first match, an error
// before it is an error of the row. reduce() folds with a state that may be
// null, also from a null initial state.
TEST_F(FilterProjectTest, lambdaFindFirstAndReduce) {
  const int32_t size = 1'000;
  auto data = makeRowVector({
      makeBigintArrays(size),
      makeFlatVector<int64_t>(
          size, [](auto row) { return row % 20; }, nullEvery(7)),
      makeArrayVector<int64_t>(
          size,
          [](auto row) { return row % 6; },
          [](auto index) { return index % 5; }),
      // 0 only in rows where c0 is null.
      makeFlatVector<int64_t>(
          size, [](auto row) { return row % 13 == 0 ? 0 : 1; }),
  });
  auto project = [&](const std::vector<std::string>& expressions) {
    return PlanBuilder().values({data}).project(expressions).planNode();
  };
  // An error in the initial state stands also where the array is null. The
  // division is shared with the second expression, so its error is kept
  // until reduce(). The lambda is not s + x, which Velox rewrites to a
  // plus() that is null for a null array.
  {
    auto plan = project(
        {"reduce(c0, c1 / c3, (s, x) -> cast(92 as bigint), s -> s)",
         "try(c1 / c3 * 2)"});
    VELOX_ASSERT_THROW(runOnCpu(plan), "division by zero");
    VELOX_ASSERT_THROW(
        AssertQueryBuilder(plan).copyResults(pool()), "division by zero");
  }
  // A shared division as an argument of plus() keeps its error.
  {
    auto plan = project(
        {"cardinality(transform(c2, x -> x)) + c1 / c3", "try(c1 / c3 * 2)"});
    VELOX_ASSERT_THROW(runOnCpu(plan), "division by zero");
    VELOX_ASSERT_THROW(
        AssertQueryBuilder(plan).copyResults(pool()), "division by zero");
  }
  // The same as an argument of plus(), which is not null where it fails.
  {
    auto plan = project(
        {"reduce(c0, c1 / c3, (s, x) -> cast(92 as bigint), s -> s) + c1",
         "try(c1 / c3 * 2)"});
    VELOX_ASSERT_THROW(runOnCpu(plan), "division by zero");
    VELOX_ASSERT_THROW(
        AssertQueryBuilder(plan).copyResults(pool()), "division by zero");
  }
  assertSameAsCpu(project(
      {"find_first(c0, x -> x > c1)",
       "find_first_index(c0, x -> x > 10)",
       "try(find_first(c2, x -> 10 / x > 2))",
       "try(find_first(c0, x -> coalesce(x, 0) = 0))"}));
  assertSameAsCpu(project(
      {"reduce(c0, cast(0 as bigint), (s, x) -> s + x, s -> s * 2)",
       "reduce(c0, c1, (s, x) -> s + coalesce(x, 1), s -> s)",
       "reduce(c0, c1, (s, x) -> coalesce(s, 0) + coalesce(x, 1), s -> s)",
       "try(reduce(c2, cast(0 as bigint), (s, x) -> s + 10 / x, s -> s))",
       "reduce(c0, cast(0 as bigint), (s, x) -> if(x > 10, s + x, s), s -> s)"}));
  VELOX_ASSERT_THROW(
      AssertQueryBuilder(project({"find_first(c0, x -> coalesce(x, 0) = 0)"}))
          .copyResults(pool()),
      "find_first found NULL as the first match");
  VELOX_ASSERT_THROW(
      AssertQueryBuilder(
          project(
              {"reduce(c2, cast(0 as bigint), (s, x) -> s + 10 / x, s -> s)"}))
          .copyResults(pool()),
      "division by zero");
}

// Lambdas over the keys and values of maps, and over two arrays.
TEST_F(FilterProjectTest, lambdaMapsAndZip) {
  const int32_t size = 1'000;
  auto data = makeRowVector({
      makeMapVector<int64_t, int64_t>(
          size,
          [](auto row) { return row % 7; },
          [](auto index) { return index; },
          [](auto index) { return index * 10; },
          nullEvery(11),
          nullEvery(9)),
      makeBigintArrays(size),
      makeFlatVector<int64_t>(
          size, [](auto row) { return row % 20; }, nullEvery(7)),
      makeArrayVector<int64_t>(
          size,
          [](auto row) { return row % 4; },
          [](auto index) { return index; },
          nullEvery(5)),
      makeMapVector<int64_t, int64_t>(
          size,
          [](auto row) { return row % 3; },
          [](auto index) { return index + 1'000; },
          [](auto index) { return index; }),
  });
  auto project = [&](const std::vector<std::string>& expressions) {
    return PlanBuilder().values({data}).project(expressions).planNode();
  };
  {
    // map_concat() may give up, so its arguments are stored for the kernel
    // of rows given up on. transform_keys() fails where a value is null, but
    // the null element_at() cancels the error.
    gflags::FlagSaver saver;
    FLAGS_wave_thread_max_elements = 8;
    assertSameAsCpu(project(
        {"element_at(c3, 100) + "
         "element_at(map_concat(c4, transform_keys(c0, (k, v) -> v)), c2)"}));
  }
  assertSameAsCpu(project(
      {"map_filter(c0, (k, v) -> v > k % 7 * 10)",
       "transform_values(c0, (k, v) -> v * 2 + k)",
       "transform_values(c0, (k, v) -> v + c2)",
       "transform_keys(c0, (k, v) -> k * 3)",
       "try(transform_keys(c0, (k, v) -> k % 3))",
       "try(transform_keys(c0, (k, v) -> v))"}));
  assertSameAsCpu(project(
      {"zip_with(c1, c3, (x, y) -> x + y)",
       "zip_with(c1, c3, (x, y) -> coalesce(x, 0) * coalesce(y, 1) + c2)"}));
  // A null literal argument makes element_at() null without evaluating the
  // map, which would have duplicate keys.
  assertSameAsCpu(project(
      {"element_at(transform_keys(c0, (k, v) -> k * 0), cast(null as bigint))"}));
  VELOX_ASSERT_THROW(
      AssertQueryBuilder(project({"transform_keys(c0, (k, v) -> k % 3)"}))
          .copyResults(pool()),
      "Duplicate map keys");
  VELOX_ASSERT_THROW(
      AssertQueryBuilder(project({"transform_keys(c0, (k, v) -> v)"}))
          .copyResults(pool()),
      "map key cannot be null");
  // The same argument twice, also under two calls: its error is not
  // cancelled by itself.
  VELOX_ASSERT_THROW(
      AssertQueryBuilder(
          project(
              {"element_at(map_concat(transform_keys(c0, (k, v) -> v), c4), "
               "cardinality(map_concat(c4, transform_keys(c0, (k, v) -> v))))"}))
          .copyResults(pool()),
      "map key cannot be null");
  VELOX_ASSERT_THROW(
      AssertQueryBuilder(project({"map_concat(transform_keys(c0, (k, v) -> v), "
                                  "transform_keys(c0, (k, v) -> v))"}))
          .copyResults(pool()),
      "map key cannot be null");
}

// Rows with too many elements for one thread go to a warp or a block, with
// the captures read from memory.
TEST_F(FilterProjectTest, lambdaGiveUp) {
  const int32_t size = 10'000;
  // Every other row 300 elements, every 500th 3000, so that many rows get a
  // warp and the largest a block. c2 has a 0 in every 1000th element.
  auto data = makeRowVector({
      makeArrayVector<int64_t>(
          size,
          [](auto row) {
            return row % 500 == 1 ? 3'000 : row % 2 == 0 ? 300 : 4;
          },
          [](auto index) { return index % 997 + 1; },
          nullEvery(17),
          nullEvery(101)),
      makeFlatVector<int64_t>(
          size, [](auto row) { return row % 50; }, nullEvery(7)),
      makeArrayVector<int64_t>(
          size,
          [](auto row) { return row % 10 == 0 ? 300 : 4; },
          [](auto index) { return index % 1'000 == 7 ? 0 : index; }),
  });
  auto project = [&](const std::vector<std::string>& expressions) {
    return PlanBuilder().values({data}).project(expressions).planNode();
  };
  const auto blocks = wave::numVarlenBlockPerRowRows();
  const auto warps = wave::numVarlenWarpPerRowRows();
  assertSameAsCpu(project(
      {"transform(c0, x -> x * c1)",
       "filter(c0, x -> x % 7 = c1 % 7)",
       "any_match(c0, x -> x = c1 + 900)",
       "all_match(c0, x -> x > c1)",
       "none_match(c0, x -> x = 0)"}));
  EXPECT_LT(blocks, wave::numVarlenBlockPerRowRows());
  EXPECT_LT(warps, wave::numVarlenWarpPerRowRows());
  assertSameAsCpu(project(
      {"try(transform(c2, x -> 10 / x))",
       "try(filter(c2, x -> 10 / x > 0))",
       "try(any_match(c2, x -> 10 / x = 10))"}));
  VELOX_ASSERT_THROW(
      AssertQueryBuilder(project({"transform(c2, x -> 10 / x)"}))
          .copyResults(pool()),
      "division by zero");
}

// Functions that allocate in a lambda body: values stored in the result,
// temporaries, a string reduce state and nested functions with lambdas. With
// one unit per row, most rows do not fit and are computed again after the
// allocators grow.
TEST_F(FilterProjectTest, lambdaAllocates) {
  const int32_t size = 1'000;
  auto data = makeRowVector({
      makeArrayVector<std::string>(
          size,
          [](auto row) { return row % 6; },
          [](auto index) { return std::string(index % 20, 'a' + index % 26); },
          nullEvery(13),
          nullEvery(7)),
      makeFlatVector<int64_t>(
          size, [](auto row) { return row % 20; }, nullEvery(11)),
      makeArrayVector<int64_t>(
          size,
          [](auto row) { return row % 5; },
          [](auto index) { return index % 30; },
          nullEvery(9)),
      makeNestedArrayVectorFromJson<int64_t>(std::vector<std::string>(
          size, "[[1, 2, 3], [4, null, 6], null, [], [7, 8, 9, 10, 11]]")),
  });
  auto project = [&](const std::vector<std::string>& expressions) {
    return PlanBuilder().values({data}).project(expressions).planNode();
  };
  auto run = [&]() {
    assertSameAsCpu(project(
        {"transform(c0, x -> concat(x, 'z'))",
         "filter(c0, x -> length(concat(x, x)) > 20)",
         "zip_with(c0, c0, (x, y) -> concat(x, '-', y))"}));
    assertSameAsCpu(project(
        {"any_match(c0, x -> concat(x, 'a') = 'ccca')",
         "find_first(c0, x -> length(reverse(x)) > 15)",
         "reduce(c0, '', (s, x) -> concat(s, x), s -> s)"}));
    // Nested functions with lambdas allocate their results in the body.
    assertSameAsCpu(project(
        {"transform(c3, x -> filter(x, y -> y > c1))",
         "transform(c3, x -> reverse(x))",
         "transform(c3, x -> transform(x, y -> y * c1))",
         "transform(c2, x -> transform(c0, y -> concat(y, 'q')))"}));
    // An error after an allocation in the body.
    assertSameAsCpu(project(
        {"try(filter(c0, x -> length(concat(x, 'a')) / (length(x) - 3) > 0))",
         "transform(c0, x -> if(length(x) > 10, concat(x, x), x))"}));
  };
  run();
  gflags::FlagSaver saver;
  FLAGS_wave_varlen_units_per_row = 1;
  auto retries = wave::numVarlenRetries();
  run();
  EXPECT_LT(retries, wave::numVarlenRetries());
  // reduce() neither allocates nor gives up, only its lambda allocates.
  retries = wave::numVarlenRetries();
  assertSameAsCpu(
      project({"reduce(c0, '', (s, x) -> concat(s, x, s), s -> s)"}));
  EXPECT_LT(retries, wave::numVarlenRetries());
}

// Rows too large for a thread go to the parallel kernel, also when the body
// allocates, and are computed again there when the body does not get space.
TEST_F(FilterProjectTest, lambdaAllocatesGiveUp) {
  const int32_t size = 4'000;
  auto data = makeRowVector({
      makeArrayVector<std::string>(
          size,
          [](auto row) { return row % 500 == 1 ? 2'000
                             : row % 2         ? 300
                                               : 3; },
          [](auto index) { return std::string(index % 17, 'a' + index % 26); },
          nullEvery(17),
          nullEvery(101)),
      makeFlatVector<int64_t>(
          size, [](auto row) { return row % 20; }, nullEvery(11)),
  });
  auto plan = PlanBuilder()
                  .values({data})
                  .project(
                      {"transform(c0, x -> concat(x, 'z'))",
                       "filter(c0, x -> length(concat(x, x)) > 20)",
                       "any_match(c0, x -> concat(x, 'a') = 'qqqa')"})
                  .planNode();
  const auto kernels = wave::numVarlenGiveUpKernels();
  assertSameAsCpu(plan);
  EXPECT_LT(kernels, wave::numVarlenGiveUpKernels());
  gflags::FlagSaver saver;
  FLAGS_wave_varlen_units_per_row = 1;
  const auto retries = wave::numVarlenRetries();
  assertSameAsCpu(plan);
  EXPECT_LT(retries, wave::numVarlenRetries());
}

// Maps whose lambda bodies allocate.
TEST_F(FilterProjectTest, lambdaAllocatesMaps) {
  const int32_t size = 1'000;
  auto data = makeRowVector({makeMapVector<std::string, std::string>(
      size,
      [](auto row) { return row % 5; },
      [](auto index) { return fmt::format("key{}", index); },
      [](auto index) { return std::string(index % 15, 'a' + index % 26); },
      nullEvery(11),
      nullEvery(7))});
  auto plan = PlanBuilder()
                  .values({data})
                  .project(
                      {"transform_values(c0, (k, v) -> concat(v, 'x'))",
                       "map_filter(c0, (k, v) -> length(concat(v, v)) > 12)",
                       "transform_keys(c0, (k, v) -> concat(k, 'k'))"})
                  .planNode();
  assertSameAsCpu(plan);
  gflags::FlagSaver saver;
  FLAGS_wave_varlen_units_per_row = 1;
  assertSameAsCpu(plan);
}

// A row given up on gets a warp or a block by its work. Many rows given up
// with medium work get warps, few or large ones blocks, in the same launch.
TEST_F(FilterProjectTest, giveUpWarpOrBlock) {
  const int32_t size = 10'000;
  // Every other row 300 elements, every 1000th 3000.
  auto data = makeRowVector({makeArrayVector<int64_t>(
      size,
      [](auto row) {
        return row % 1'000 == 1 ? 3'000 : row % 2 == 0 ? 300 : 3;
      },
      [](auto i) { return i % 1'000; })});
  auto plan = PlanBuilder()
                  .values({data})
                  .project({"array_sum(c0)", "reverse(c0)"})
                  .planNode();
  const auto blocks = wave::numVarlenBlockPerRowRows();
  const auto warps = wave::numVarlenWarpPerRowRows();
  assertSameAsCpu(plan);
  EXPECT_LE(blocks + 2 * 10, wave::numVarlenBlockPerRowRows());
  EXPECT_LE(warps + 2 * 5'000, wave::numVarlenWarpPerRowRows());

  // Few rows given up get a block each even with medium work.
  auto few = makeRowVector({makeArrayVector<int64_t>(
      1'000,
      [](auto row) { return row % 100 == 0 ? 300 : 3; },
      [](auto i) { return i; })});
  const auto fewBlocks = wave::numVarlenBlockPerRowRows();
  const auto fewWarps = wave::numVarlenWarpPerRowRows();
  assertSameAsCpu(
      PlanBuilder().values({few}).project({"array_sum(c0)"}).planNode());
  EXPECT_EQ(fewBlocks + 10, wave::numVarlenBlockPerRowRows());
  EXPECT_EQ(fewWarps, wave::numVarlenWarpPerRowRows());
}

// The work of a row counts the fields of struct elements, which are copied
// field by field.
TEST_F(FilterProjectTest, giveUpStructWork) {
  const int32_t size = 500;
  // 100 elements per row: reverse() moves 100 bigints in one thread but 100
  // structs of 3 fields are 300 > 256.
  auto sizeAt = [](auto) { return 100; };
  auto bigints = makeRowVector(
      {makeArrayVector<int64_t>(size, sizeAt, [](auto i) { return i; })});
  std::vector<vector_size_t> offsets;
  offsets.reserve(size);
  for (auto row = 0; row < size; ++row) {
    offsets.push_back(row * 100);
  }
  auto structs = makeRowVector({makeArrayVector(
      offsets,
      makeElements(
          ROW({{"c0", BIGINT()}, {"c1", VARCHAR()}, {"c2", BIGINT()}}),
          100 * size))});
  auto kernels = wave::numVarlenGiveUpKernels();
  assertSameAsCpu(
      PlanBuilder().values({bigints}).project({"reverse(c0)"}).planNode());
  EXPECT_EQ(kernels, wave::numVarlenGiveUpKernels());
  assertSameAsCpu(
      PlanBuilder().values({structs}).project({"reverse(c0)"}).planNode());
  EXPECT_LT(kernels, wave::numVarlenGiveUpKernels());
}

TEST_F(FilterProjectTest, giveUp) {
  // Arrays of more than 20 elements go to a warp or a block per row.
  gflags::FlagSaver saver;
  FLAGS_wave_thread_max_elements = 20;
  const int32_t size = 3'000;
  auto data = makeRowVector({
      makeArrayVector<int64_t>(
          size,
          [](auto row) { return row % 97 == 3 ? 3'000 + row : row % 10; },
          [](auto index) { return index % 1'000; },
          [](auto row) { return row % 13 == 0; },
          [](auto index) { return index % 401 == 7; }),
      makeArrayVector<int64_t>(
          size,
          [](auto row) { return row % 50; },
          [](auto index) { return index; }),
  });
  auto project = [&](const std::vector<std::string>& projections) {
    return PlanBuilder().values({data}).project(projections).planNode();
  };
  std::vector<std::string> projections = {
      "array_sum(c0)",
      "contains(c0, 999)",
      "array_max(c0)",
      "array_min(c1)",
      "concat(c0, c1)",
      "reverse(c0)",
      "cardinality(concat(c1, c0))"};
  for (auto blockPerRow : {100'000, 1}) {
    SCOPED_TRACE(fmt::format("blockPerRow elements {}", blockPerRow));
    FLAGS_wave_block_per_row_elements = blockPerRow;
    auto kernels = wave::numVarlenGiveUpKernels();
    assertSameAsCpu(project(projections));
    EXPECT_LT(kernels, wave::numVarlenGiveUpKernels());
  }
}

// Literals have the type of their expression, so that a call is not
// ambiguous between functions of several types in one kernel.
TEST_F(FilterProjectTest, typedLiterals) {
  auto data = makeRowVector({
      makeFlatVector<int16_t>(100, [](auto row) { return row; }),
      makeFlatVector<int64_t>(100, [](auto row) { return row; }),
      makeFlatVector<float>(100, [](auto row) { return row * 0.5f; }),
      makeFlatVector<double>(100, [](auto row) { return row * 0.25; }),
  });
  assertSameAsCpu(
      PlanBuilder()
          .values({data})
          .project(
              {"c0 + cast(3 as smallint)",
               "c1 + 5",
               "c1 + (-9223372036854775807 - 1)",
               "c2 + cast(0.1 as real)",
               "c3 + 0.1",
               "c3 + nan()",
               "c3 < infinity()"})
          .planNode());
}

// Floating point arithmetic and comparisons as in Velox: division and
// modulus by zero give infinity and NaN, NaN equals NaN and is greater than
// all other values, and multiply and add round after each operation.
TEST_F(FilterProjectTest, floatingPoint) {
  const auto nan = std::numeric_limits<double>::quiet_NaN();
  const std::vector<double> values = {0, 1.5, -2.25, nan, 3.1, 0.1};
  auto data = makeRowVector({
      makeFlatVector<double>(
          36, [&](auto row) { return values[row % values.size()]; }),
      makeFlatVector<double>(
          36, [&](auto row) { return values[row / values.size()]; }),
      makeFlatVector<float>(36, [&](auto row) { return 0.1f * row + 0.3f; }),
  });
  assertSameAsCpu(
      PlanBuilder()
          .values({data})
          .project(
              {"c0 / c1",
               "mod(c0, c1)",
               "c0 = c1",
               "c0 <> c1",
               "c0 < c1",
               "c0 <= c1",
               "c0 > c1",
               "c0 >= c1",
               "c2 * c2 + c2",
               "0.8497437834739685 * (c0 * (c0 + 0.4282)) - c0"})
          .planNode());
}

TEST_F(FilterProjectTest, arraySubscriptError) {
  auto data = makeRowVector({makeBigintArrays(1'000)});
  auto plan = PlanBuilder().values({data}).project({"c0[3]"}).planNode();
  VELOX_ASSERT_THROW(
      AssertQueryBuilder(plan).copyResults(pool()),
      "Array subscript out of bounds");
}

TEST_F(FilterProjectTest, error) {
  auto data = makeRowVector(
      {makeFlatVector<int64_t>(12'000, [](auto row) { return row; })});

  CursorParameters params;
  params.maxDrivers = 3;
  params.planNode = exec::test::PlanBuilder()
                        .values({data, data, data}, true, 3)
                        .project({"5000000 / (c0 - 5000)"})
                        .planNode();

  auto cursor = TaskCursor::create(params);

  EXPECT_THROW(while (cursor->moveNext()){}, VeloxUserError);
}

TEST_F(FilterProjectTest, ifs) {
  std::vector<RowVectorPtr> vectors;
  for (int32_t i = 0; i < 1; ++i) {
    auto vector = std::dynamic_pointer_cast<RowVector>(
        BatchMaker::createBatch(rowType_, 100, *pool_));
    makeNotNull(vector, 1000000000);
    vectors.push_back(vector);
  }
  createDuckDbTable(vectors);

  assertFilterProject(
      "if (c0 < 400000000, c0 < 100000000, if (c0 < 700000000, c0 + c0 < 900000000, c0 + -200000000 < 600000000))",
      std::vector<std::string>{
          "c0",
          "if (c1 > 300000000, c0, c0 + 100000000)",
          "c1 + c0 as s",
          "c2",
          "c3"},
      vectors);
}

// Only the rows that select a clause compute its value.
TEST_F(FilterProjectTest, conditionals) {
  const int32_t size = 1'000;
  auto data = makeRowVector({
      makeFlatVector<int64_t>(
          size, [](auto row) { return row % 17; }, nullEvery(11)),
      makeFlatVector<int64_t>(
          size, [](auto row) { return row % 5; }, nullEvery(7)),
      makeFlatVector<std::string>(
          size,
          [](auto row) { return std::string(row % 23, 'a' + row % 26); },
          nullEvery(13)),
      makeArrayVector<int64_t>(
          size,
          [](auto row) { return row % 5; },
          [](auto index) { return index % 30; },
          nullEvery(9)),
  });
  auto project = [&](const std::vector<std::string>& expressions) {
    return PlanBuilder().values({data}).project(expressions).planNode();
  };
  auto run = [&]() {
    // Null conditions, no else, null and constant values.
    assertSameAsCpu(project(
        {"if(c0 > 8, c0, c1)",
         "case when c0 > 8 then c0 + c1 end",
         "case when c0 < 3 then 1 when c0 < 6 then c1 * 2 when c1 = 2 then cast(null as bigint) else c0 + 100 end",
         "if(c0 > 8, 'big', 'small')"}));
    // Strings that point to literals of the kernel, also as array elements.
    assertSameAsCpu(project(
        {"if(c0 > 8, 'a literal longer than inline', c2)",
         "transform(c3, x -> if(x > 3, 'a long literal in a lambda', 'short'))"}));
    // No division by zero in the rows that do not select the division.
    assertSameAsCpu(project(
        {"if(c1 = 0, -1, c0 / c1)",
         "case when c1 = 0 then 0 when c0 / c1 > 2 then c0 / c1 else c1 / c1 end"}));
    // Values that allocate, nested conditionals, conditionals under a call
    // and under TRY.
    assertSameAsCpu(project(
        {"if(length(c2) > 10, concat(c2, c2), concat('x', c2))",
         "if(c0 > 3, if(c1 > 2, concat(c2, 'a'), reverse(c2)), c2)",
         "length(if(c0 > 5, concat(c2, 'b'), c2)) + 1",
         "try(if(c0 > 2, c0 / c1, c1 / c0))"}));
    // Subexpressions shared with other expressions, arrays and lambdas.
    assertSameAsCpu(project(
        {"c0 * c1 + 1",
         "if(c0 * c1 + 1 > 20, c0 * c1 + 1, c0 - c1)",
         "if(c1 > 2, transform(c3, x -> x + c0), filter(c3, x -> x > c1))",
         "transform(c3, x -> if(x > c1, x, c0))"}));
    // and, or: null unless an input decides the row. An error in an input
    // stands unless a later input decides the row.
    assertSameAsCpu(project(
        {"c0 > 5 and c1 < 3",
         "c0 > 5 or c1 < 3 or length(c2) > 10",
         "c1 = 0 or c0 / c1 > 2",
         "c0 / c1 > 2 or c1 = 0",
         "c0 / c1 > 1 and c1 <> 0",
         "try(c0 / c1 > 1 and c1 = 0)",
         "if(c0 > 2 and c1 > 1, 1, 0) + coalesce(c1, 0)"}));
    // A conditional argument with an error, under TRY: a null in another
    // argument cancels the error, so the condition is null and the row gets
    // the else value. Without the null the row is null.
    assertSameAsCpu(project(
        {"try(if(c0 + if(c1 > 2, c1, 4462368363604809548 * 5806509694743675154) > 3, 1, 2))",
         "try(case when c0 > if(c1 > 2, c1, 4462368363604809548 * 5806509694743675154) then 1 when true then 2 end)"}));
    // coalesce: later inputs only for the rows that are still null.
    assertSameAsCpu(project(
        {"coalesce(c0, c1)",
         "coalesce(c0, c1, 7)",
         "coalesce(c2, concat(c2, 'x'), 'none')",
         "try(coalesce(c0, c0 / c1))",
         "coalesce(c0 * 2, c1 * 3) + 1"}));
    assertSameAsCpu(
        PlanBuilder()
            .values({data})
            .filter("c0 > 3 and (c1 < 2 or length(c2) > 5)")
            .project({"c0", "coalesce(c1, c0)"})
            .planNode());
    assertSameAsCpu(
        PlanBuilder()
            .values({data})
            .filter("if(c0 > 5, c1 > 2, length(c2) > 5)")
            .project({"c0", "if(c1 = 0, c2, concat(c2, c2))"})
            .planNode());
  };
  run();
  gflags::FlagSaver saver;
  FLAGS_wave_varlen_units_per_row = 1;
  auto retries = wave::numVarlenRetries();
  run();
  EXPECT_LT(retries, wave::numVarlenRetries());
  {
    // A null argument cancels an error in another argument, also under TRY:
    // the condition is null, not an error, and the row gets the else value.
    auto overflow = makeRowVector({
        makeFlatVector<int16_t>(
            size, [](auto row) { return row % 2 == 0 ? 20'000 : row % 100; }),
        makeArrayVector<int16_t>(
            size,
            [](auto row) { return row % 3; },
            [](auto index) { return index % 50; },
            nullEvery(5)),
    });
    assertSameAsCpu(
        PlanBuilder()
            .values({overflow})
            .project(
                {"try(if(c0 * cast(3509 as smallint) < array_max(c1), 1, 2))"})
            .planNode());
  }
  // An error in a selected value fails the query.
  VELOX_ASSERT_THROW(
      AssertQueryBuilder(project({"if(c0 > 3, c0 / c1, 0)"}))
          .copyResults(pool()),
      "division by zero");
}
