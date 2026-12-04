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

#include "velox/exec/SortBuffer.h"
#include <folly/system/HardwareConcurrency.h>
#include <gtest/gtest.h>
#include <algorithm>
#include <numeric>
#include "velox/common/base/ConcurrentRuntimeStatWriter.h"

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/common/file/FileSystems.h"
#include "velox/common/testutil/TempDirectoryPath.h"
#include "velox/exec/tests/utils/OperatorTestBase.h"
#include "velox/type/Type.h"
#include "velox/vector/FlatMapVector.h"
#include "velox/vector/fuzzer/VectorFuzzer.h"
#include "velox/vector/tests/utils/VectorAssertions.h"

using namespace facebook::velox::exec;
using namespace facebook::velox::exec::test;
using namespace facebook::velox;
using namespace facebook::velox::memory;

namespace facebook::velox::functions::test {
using namespace facebook::velox::common::testutil;

class SortBufferTest : public OperatorTestBase,
                       public testing::WithParamInterface<bool> {
 protected:
  void SetUp() override {
    OperatorTestBase::SetUp();
    filesystems::registerLocalFileSystem();
    rng_.seed(123);
    setThreadLocalRunTimeStatWriter(&statWriter_);
  }

  void TearDown() override {
    setThreadLocalRunTimeStatWriter(nullptr);
    pool_.reset();
    rootPool_.reset();
    OperatorTestBase::TearDown();
  }

  common::SpillConfig getSpillConfig(
      const std::string& spillDir,
      bool enableSpillPrefixSort = true) const {
    std::optional<common::PrefixSortConfig> spillPrefixSortConfig =
        enableSpillPrefixSort
        ? std::optional<common::PrefixSortConfig>(prefixSortConfig_)
        : std::nullopt;
    return common::SpillConfig(
        [spillDir]() -> const std::string& { return spillDir; },
        [&](uint64_t) {},
        "0.0.0",
        0,
        0,
        1 << 20,
        executor_.get(),
        5,
        10,
        0,
        0,
        0,
        0,
        0,
        "none",
        0,
        spillPrefixSortConfig);
  }

  const bool enableSpillPrefixSort_{GetParam()};
  const velox::common::PrefixSortConfig prefixSortConfig_ =
      velox::common::PrefixSortConfig{
          std::numeric_limits<uint32_t>::max(),
          GetParam() ? 8 : std::numeric_limits<uint32_t>::max(),
          12};
  const std::optional<common::PrefixSortConfig> spillPrefixSortConfig_ =
      enableSpillPrefixSort_
      ? std::optional<common::PrefixSortConfig>(prefixSortConfig_)
      : std::nullopt;

  const RowTypePtr inputType_ = ROW(
      {{"c0", BIGINT()},
       {"c1", INTEGER()},
       {"c2", SMALLINT()},
       {"c3", REAL()},
       {"c4", DOUBLE()},
       {"c5", VARCHAR()}});
  // Specifies the sort columns ["c4", "c1"].
  std::vector<column_index_t> sortColumnIndices_{4, 1};
  std::vector<CompareFlags> sortCompareFlags_{
      {true, true, false, CompareFlags::NullHandlingMode::kNullAsValue},
      {true, true, false, CompareFlags::NullHandlingMode::kNullAsValue}};

  const std::shared_ptr<folly::Executor> executor_{
      std::make_shared<folly::CPUThreadPoolExecutor>(
          folly::available_concurrency())};
  const std::shared_ptr<memory::MemoryPool> fuzzerPool_ =
      memory::memoryManager()->addLeafPool("SortBufferTest");

  tsan_atomic<bool> nonReclaimableSection_{false};
  folly::Random::DefaultGenerator rng_;
  ConcurrentRuntimeStatWriter statWriter_;
};

TEST_P(SortBufferTest, singleKey) {
  const RowVectorPtr data = makeRowVector(
      {makeFlatVector<int64_t>({1, 2, 3, 4, 5, 6, 8, 10, 12, 15}),
       makeFlatVector<int32_t>(
           {15, 17, 16, 13, 14, 10, 8, 7, 3, 4}), // sorted column
       makeFlatVector<int16_t>({1, 2, 3, 4, 5, 6, 8, 10, 12, 15}),
       makeFlatVector<float>(
           {1.1, 2.2, 3.3, 4.4, 5.5, 6.6, 7.7, 8.8, 9.9, 10.1}),
       makeFlatVector<double>(
           {1.1, 2.2, 2.2, 5.5, 5.5, 6.6, 7.7, 8.8, 9.9, 10.1}),
       makeFlatVector<std::string>(
           {"hello",
            "world",
            "today",
            "is",
            "great",
            "hello",
            "world",
            "is",
            "great",
            "today"})});

  struct {
    std::vector<CompareFlags> sortCompareFlags;
    std::vector<int32_t> expectedResult;

    std::string debugString() const {
      const std::string expectedResultStr = folly::join(",", expectedResult);
      std::stringstream sortCompareFlagsStr;
      for (const auto sortCompareFlag : sortCompareFlags) {
        sortCompareFlagsStr << sortCompareFlag.toString();
      }
      return fmt::format(
          "sortCompareFlags:{}, expectedResult:{}",
          sortCompareFlagsStr.str(),
          expectedResultStr);
    }
  } testSettings[] = {
      {{{true,
         true,
         false,
         CompareFlags::NullHandlingMode::kNullAsValue}}, // Ascending
       {3, 4, 7, 8, 10, 13, 14, 15, 16, 17}},
      {{{true,
         false,
         false,
         CompareFlags::NullHandlingMode::kNullAsValue}}, // Descending
       {17, 16, 15, 14, 13, 10, 8, 7, 4, 3}}};

  // Specifies the sort columns ["c1"].
  sortColumnIndices_ = {1};
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    auto sortBuffer = std::make_unique<SortBuffer>(
        inputType_,
        sortColumnIndices_,
        testData.sortCompareFlags,
        pool_.get(),
        &nonReclaimableSection_,
        prefixSortConfig_);

    sortBuffer->addInput(data);
    sortBuffer->noMoreInput();
    auto output = sortBuffer->getOutput(10000);
    ASSERT_EQ(output->size(), 10);
    int resultIndex = 0;
    for (int expectedValue : testData.expectedResult) {
      ASSERT_EQ(
          output->childAt(1)->asFlatVector<int32_t>()->valueAt(resultIndex++),
          expectedValue);
    }
    const auto stats = statWriter_.runtimeStats();
    if (GetParam()) {
      ASSERT_EQ(
          stats.at(std::string(PrefixSort::kNumPrefixSortKeys)).sum,
          sortColumnIndices_.size());
      ASSERT_EQ(
          stats.at(std::string(PrefixSort::kNumPrefixSortKeys)).max,
          sortColumnIndices_.size());
      ASSERT_EQ(
          stats.at(std::string(PrefixSort::kNumPrefixSortKeys)).min,
          sortColumnIndices_.size());
    } else {
      ASSERT_EQ(stats.count(std::string(PrefixSort::kNumPrefixSortKeys)), 0);
    }
    statWriter_.clear();
  }
}

TEST_P(SortBufferTest, multipleKeys) {
  auto sortBuffer = std::make_unique<SortBuffer>(
      inputType_,
      sortColumnIndices_,
      sortCompareFlags_,
      pool_.get(),
      &nonReclaimableSection_,
      prefixSortConfig_);

  RowVectorPtr data = makeRowVector(
      {makeFlatVector<int64_t>({1, 2, 3, 4, 5, 6, 8, 10, 12, 15}),
       makeFlatVector<int32_t>(
           {15, 12, 9, 8, 7, 6, 5, 4, 3, 1}), // sorted-2 column
       makeFlatVector<int16_t>({1, 2, 3, 4, 5, 6, 8, 10, 12, 15}),
       makeFlatVector<float>(
           {1.1, 2.2, 3.3, 4.4, 5.5, 6.6, 7.7, 8.8, 9.9, 10.1}),
       makeFlatVector<double>(
           {1.1, 2.2, 2.2, 5.5, 5.5, 7.7, 8.1, 8, 8.1, 8.1, 10.0}), // sorted-1
                                                                    // column
       makeFlatVector<std::string>(
           {"hello",
            "world",
            "today",
            "is",
            "great",
            "hello",
            "world",
            "is",
            "sort",
            "sorted"})});

  sortBuffer->addInput(data);
  sortBuffer->noMoreInput();
  auto output = sortBuffer->getOutput(10000);
  ASSERT_EQ(output->size(), 10);
  ASSERT_EQ(output->childAt(1)->asFlatVector<int32_t>()->valueAt(0), 15);
  ASSERT_EQ(output->childAt(1)->asFlatVector<int32_t>()->valueAt(1), 9);
  ASSERT_EQ(output->childAt(1)->asFlatVector<int32_t>()->valueAt(2), 12);
  ASSERT_EQ(output->childAt(1)->asFlatVector<int32_t>()->valueAt(3), 7);
  ASSERT_EQ(output->childAt(1)->asFlatVector<int32_t>()->valueAt(4), 8);
  ASSERT_EQ(output->childAt(1)->asFlatVector<int32_t>()->valueAt(5), 6);
  ASSERT_EQ(output->childAt(1)->asFlatVector<int32_t>()->valueAt(6), 4);
  ASSERT_EQ(output->childAt(1)->asFlatVector<int32_t>()->valueAt(7), 1);
  ASSERT_EQ(output->childAt(1)->asFlatVector<int32_t>()->valueAt(8), 3);
  ASSERT_EQ(output->childAt(1)->asFlatVector<int32_t>()->valueAt(9), 5);
  const auto stats = statWriter_.runtimeStats();
  if (GetParam()) {
    ASSERT_EQ(
        stats.at(std::string(PrefixSort::kNumPrefixSortKeys)).sum,
        sortColumnIndices_.size());
    ASSERT_EQ(
        stats.at(std::string(PrefixSort::kNumPrefixSortKeys)).max,
        sortColumnIndices_.size());
    ASSERT_EQ(
        stats.at(std::string(PrefixSort::kNumPrefixSortKeys)).min,
        sortColumnIndices_.size());
  } else {
    ASSERT_EQ(stats.count(std::string(PrefixSort::kNumPrefixSortKeys)), 0);
  }
}

TEST_P(SortBufferTest, presortedInput) {
  // The rows take more than 256KB, so RowContainer stores them in both small
  // and huge page allocations. Input order must hold across both.
  constexpr vector_size_t kNumRows{10'000};
  constexpr vector_size_t kBatchSize{1'000};
  struct {
    std::string name;
    // The sort keys, c4 and c1, of the row at each input position.
    std::function<double(vector_size_t)> firstKey;
    std::function<int32_t(vector_size_t)> secondKey;
    bool firstAscending;
    bool secondAscending;
    bool presorted;

    std::string debugString() const {
      return fmt::format(
          "{}, ascending: {}, {}, presorted: {}",
          name,
          firstAscending,
          secondAscending,
          presorted);
    }
  } testSettings[] = {
      {"in order, ties in runs of 100",
       [](auto position) { return position / 100; },
       [](auto) { return 7; },
       true,
       true,
       true},
      {"in descending order, ties in runs of 100",
       [](auto position) { return -(position / 100); },
       [](auto) { return 7; },
       false,
       false,
       true},
      {"in order except the last row",
       [](auto position) { return position == kNumRows - 1 ? -1 : position; },
       [](auto) { return 7; },
       true,
       true,
       false},
      {"sorted runs of 2500 rows",
       [](auto position) { return position % 2'500; },
       [](auto) { return 7; },
       true,
       true,
       false},
      {"second key in descending order within ties",
       [](auto position) { return position / 100; },
       [](auto position) { return -(position % 100); },
       true,
       false,
       true},
      {"second key out of order within ties",
       [](auto position) { return position / 100; },
       [](auto position) { return -(position % 100); },
       true,
       true,
       false},
  };

  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    const std::vector<CompareFlags> compareFlags{
        {true,
         testData.firstAscending,
         false,
         CompareFlags::NullHandlingMode::kNullAsValue},
        {true,
         testData.secondAscending,
         false,
         CompareFlags::NullHandlingMode::kNullAsValue}};
    auto sortBuffer = std::make_unique<SortBuffer>(
        inputType_,
        sortColumnIndices_,
        compareFlags,
        pool_.get(),
        &nonReclaimableSection_,
        prefixSortConfig_);
    // c0 is the input position.
    for (vector_size_t offset = 0; offset < kNumRows; offset += kBatchSize) {
      const vector_size_t numRows = std::min(kBatchSize, kNumRows - offset);
      sortBuffer->addInput(makeRowVector({
          makeFlatVector<int64_t>(
              numRows, [&](auto row) { return offset + row; }),
          makeFlatVector<int32_t>(
              numRows,
              [&](auto row) { return testData.secondKey(offset + row); }),
          makeFlatVector<int16_t>(numRows, [](auto) { return int16_t{0}; }),
          makeFlatVector<float>(numRows, [](auto) { return 0.0f; }),
          makeFlatVector<double>(
              numRows,
              [&](auto row) { return testData.firstKey(offset + row); }),
          makeFlatVector<std::string>(
              numRows, [](auto row) { return std::to_string(row); }),
      }));
    }
    sortBuffer->noMoreInput();

    std::vector<int64_t> positions;
    // The sort keys, negated where descending, so that they are in ascending
    // order when the rows are sorted.
    std::vector<std::pair<double, int32_t>> keys;
    while (auto output = sortBuffer->getOutput(300)) {
      for (vector_size_t row = 0; row < output->size(); ++row) {
        positions.push_back(
            output->childAt(0)->asFlatVector<int64_t>()->valueAt(row));
        const auto firstKey =
            output->childAt(4)->asFlatVector<double>()->valueAt(row);
        const auto secondKey =
            output->childAt(1)->asFlatVector<int32_t>()->valueAt(row);
        keys.emplace_back(
            testData.firstAscending ? firstKey : -firstKey,
            testData.secondAscending ? secondKey : -secondKey);
      }
    }
    std::vector<int64_t> inputPositions(kNumRows);
    std::iota(inputPositions.begin(), inputPositions.end(), 0);
    const auto stats = statWriter_.runtimeStats();
    if (testData.presorted) {
      // Rows that tie stay in input order, since the sort is skipped.
      ASSERT_EQ(positions, inputPositions);
      ASSERT_EQ(
          stats.at(std::string(SortBuffer::kNumPresortedRows)).sum, kNumRows);
      ASSERT_EQ(stats.count(std::string(PrefixSort::kNumPrefixSortKeys)), 0);
    } else {
      ASSERT_TRUE(std::is_sorted(keys.begin(), keys.end()));
      std::sort(positions.begin(), positions.end());
      ASSERT_EQ(positions, inputPositions);
      ASSERT_EQ(stats.count(std::string(SortBuffer::kNumPresortedRows)), 0);
    }
    statWriter_.clear();
  }
}

TEST_P(SortBufferTest, randomData) {
  struct {
    std::vector<column_index_t> sortColumnIndices;
    std::vector<CompareFlags> sortCompareFlags;

    std::string debugString() const {
      const std::string sortColumnIndicesStr =
          folly::join(",", sortColumnIndices);
      std::stringstream sortCompareFlagsStr;
      for (auto sortCompareFlag : sortCompareFlags) {
        sortCompareFlagsStr << sortCompareFlag.toString() << ";";
      }
      return fmt::format(
          "sortColumnIndices:{}, sortCompareFlags:{}",
          sortColumnIndicesStr,
          sortCompareFlagsStr.str());
    }
  } testSettings[] = {
      {{2},
       {{true, true, false, CompareFlags::NullHandlingMode::kNullAsValue}}},
      {{4, 1},
       {{true, true, false, CompareFlags::NullHandlingMode::kNullAsValue},
        {true, true, false, CompareFlags::NullHandlingMode::kNullAsValue}}},
      {{4, 1},
       {{true, true, false, CompareFlags::NullHandlingMode::kNullAsValue},
        {false, false, false, CompareFlags::NullHandlingMode::kNullAsValue}}}};

  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    auto sortBuffer = std::make_unique<SortBuffer>(
        inputType_,
        testData.sortColumnIndices,
        testData.sortCompareFlags,
        pool_.get(),
        &nonReclaimableSection_,
        prefixSortConfig_);

    std::vector<RowVectorPtr> inputVectors;
    inputVectors.reserve(3);
    for (size_t inputRows : {1000, 1000, 1000}) {
      VectorFuzzer fuzzer({.vectorSize = inputRows}, fuzzerPool_.get());
      RowVectorPtr input = fuzzer.fuzzRow(inputType_);
      sortBuffer->addInput(input);
      inputVectors.push_back(input);
    }
    sortBuffer->noMoreInput();

    std::vector<RowVectorPtr> outputs;
    while (auto output = sortBuffer->getOutput(1'000)) {
      outputs.push_back(output);
    }

    std::vector<std::string> orderBy;
    for (size_t i = 0; i < testData.sortColumnIndices.size(); ++i) {
      const auto& flags = testData.sortCompareFlags[i];
      orderBy.push_back(
          fmt::format(
              "{} {} {}",
              inputType_->nameOf(testData.sortColumnIndices[i]),
              flags.ascending ? "ASC" : "DESC",
              flags.nullsFirst ? "NULLS FIRST" : "NULLS LAST"));
    }
    createDuckDbTable(inputVectors);
    velox::test::VectorAssertions::equalOrderedBy(
        duckDbQueryRunner_.executeOrdered(
            fmt::format(
                "SELECT * FROM tmp ORDER BY {}", folly::join(", ", orderBy)),
            inputType_),
        inputType_,
        outputs,
        testData.sortColumnIndices);
    statWriter_.clear();
  }
}

TEST_P(SortBufferTest, batchOutput) {
  struct {
    bool triggerSpill;
    std::vector<size_t> numInputRows;
    size_t maxOutputRows;
    std::vector<size_t> expectedOutputRowCount;

    std::string debugString() const {
      const std::string numInputRowsStr = folly::join(",", numInputRows);
      const std::string expectedOutputRowCountStr =
          folly::join(",", expectedOutputRowCount);
      return fmt::format(
          "triggerSpill:{}, numInputRows:{}, maxOutputRows:{}, expectedOutputRowCount:{}",
          triggerSpill,
          numInputRowsStr,
          maxOutputRows,
          expectedOutputRowCountStr);
    }
  } testSettings[] = {
      {false, {2, 3, 3}, 1, {1, 1, 1, 1, 1, 1, 1, 1}},
      {true, {2, 3, 3}, 1, {1, 1, 1, 1, 1, 1, 1, 1}},
      {false, {2000, 2000}, 10000, {4000}},
      {true, {2000, 2000}, 10000, {4000}},
      {false, {2000, 2000}, 2000, {2000, 2000}},
      {true, {2000, 2000}, 2000, {2000, 2000}},
      {false, {1024, 1024, 1024}, 1000, {1000, 1000, 1000, 72}},
      {true, {1024, 1024, 1024}, 1000, {1000, 1000, 1000, 72}}};

  TestScopedSpillInjection scopedSpillInjection(100);
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    auto spillDirectory = TempDirectoryPath::create();
    auto spillConfig = common::SpillConfig(
        [&]() -> const std::string& { return spillDirectory->getPath(); },
        [&](uint64_t) {},
        "0.0.0",
        1000,
        0,
        1 << 20,
        executor_.get(),
        5,
        10,
        0,
        0,
        0,
        0,
        0,
        "none",
        0,
        prefixSortConfig_);
    exec::SpillStats spillStats;
    auto sortBuffer = std::make_unique<SortBuffer>(
        inputType_,
        sortColumnIndices_,
        sortCompareFlags_,
        pool_.get(),
        &nonReclaimableSection_,
        prefixSortConfig_,
        testData.triggerSpill ? &spillConfig : nullptr,
        &spillStats);
    ASSERT_EQ(sortBuffer->canSpill(), testData.triggerSpill);
    std::vector<RowVectorPtr> inputVectors;
    inputVectors.reserve(testData.numInputRows.size());
    uint64_t totalNumInput = 0;
    for (size_t inputRows : testData.numInputRows) {
      VectorFuzzer fuzzer({.vectorSize = inputRows}, fuzzerPool_.get());
      RowVectorPtr input = fuzzer.fuzzRow(inputType_);
      sortBuffer->addInput(input);
      inputVectors.push_back(input);
      totalNumInput += inputRows;
    }
    sortBuffer->noMoreInput();
    int expectedOutputBufferIndex = 0;
    RowVectorPtr output = sortBuffer->getOutput(testData.maxOutputRows);
    while (output != nullptr) {
      ASSERT_EQ(
          output->size(),
          testData.expectedOutputRowCount[expectedOutputBufferIndex++]);
      output = sortBuffer->getOutput(testData.maxOutputRows);
    }

    if (!testData.triggerSpill) {
      ASSERT_TRUE(spillStats.empty());
    } else {
      ASSERT_FALSE(spillStats.empty());
      ASSERT_GT(spillStats.spilledRows, 0);
      ASSERT_LE(spillStats.spilledRows, totalNumInput);
      ASSERT_GT(spillStats.spilledBytes, 0);
      ASSERT_EQ(spillStats.spilledPartitions, 1);
      ASSERT_GT(spillStats.spilledFiles, 0);
    }
  }
}

namespace {
// Covers the variable-width and complex extraction paths as well as the fixed
// width one, so that releasing the accumulated rows is exercised against every
// way a column can be materialized into the output.
const RowTypePtr& releaseTestInputType() {
  static const RowTypePtr type = ROW(
      {{"c0", BIGINT()},
       {"c1", INTEGER()},
       {"c2", VARCHAR()},
       {"c3", ARRAY(BIGINT())},
       {"c4", MAP(INTEGER(), REAL())}});
  return type;
}

const std::vector<column_index_t> kReleaseTestSortColumnIndices{1};
const std::vector<CompareFlags> kReleaseTestSortCompareFlags{
    {true, true, false, CompareFlags::NullHandlingMode::kNullAsValue}};
} // namespace

TEST_P(SortBufferTest, releaseAfterOutput) {
  exec::SpillStats spillStats;
  auto sortBuffer = std::make_unique<SortBuffer>(
      releaseTestInputType(),
      kReleaseTestSortColumnIndices,
      kReleaseTestSortCompareFlags,
      pool_.get(),
      &nonReclaimableSection_,
      prefixSortConfig_,
      nullptr,
      &spillStats);

  VectorFuzzer fuzzer({.vectorSize = 1'024}, fuzzerPool_.get());
  for (int i = 0; i < 64; ++i) {
    sortBuffer->addInput(fuzzer.fuzzRow(releaseTestInputType()));
  }
  sortBuffer->noMoreInput();

  const uint64_t usedBytesAfterInput = pool_->usedBytes();
  ASSERT_GT(usedBytesAfterInput, 0);

  while (sortBuffer->getOutput(1'024) != nullptr) {
  }

  // A driver only closes its operators once the last one finishes, so in a
  // pipeline that fuses several sorts the accumulated rows have to be freed as
  // soon as the last output batch is produced. Otherwise every upstream sort
  // keeps its rows resident for the lifetime of the task.
  ASSERT_LT(pool_->usedBytes(), usedBytesAfterInput / 10);
}

TEST_P(SortBufferTest, releaseAfterOutputKeepsOutputReadable) {
  exec::SpillStats spillStats;
  auto sortBuffer = std::make_unique<SortBuffer>(
      releaseTestInputType(),
      kReleaseTestSortColumnIndices,
      kReleaseTestSortCompareFlags,
      pool_.get(),
      &nonReclaimableSection_,
      prefixSortConfig_,
      nullptr,
      &spillStats);

  VectorFuzzer fuzzer({.vectorSize = 256}, fuzzerPool_.get());
  constexpr int32_t kNumInputVectors = 4;
  for (int i = 0; i < kNumInputVectors; ++i) {
    sortBuffer->addInput(fuzzer.fuzzRow(releaseTestInputType()));
  }
  sortBuffer->noMoreInput();

  // A streaming window keeps the batches it was fed by reference long after the
  // sort has handed out its last row, so releasing the rows must not invalidate
  // anything reachable from the output.
  std::vector<RowVectorPtr> outputs;
  while (auto output = sortBuffer->getOutput(128)) {
    outputs.push_back(std::move(output));
  }

  vector_size_t numOutputRows = 0;
  for (const auto& output : outputs) {
    output->validate({});
    numOutputRows += output->size();
    // Reading every value dereferences the string and complex payloads, so a
    // stale reference into the freed row container is caught under ASAN.
    for (vector_size_t row = 0; row < output->size(); ++row) {
      output->toString(row);
    }
  }
  ASSERT_EQ(numOutputRows, kNumInputVectors * 256);
}

TEST_P(SortBufferTest, flatMapOutputReuse) {
  const auto inputType =
      ROW({"c0", "c1"}, {BIGINT(), MAP(INTEGER(), BIGINT())});
  const auto makeInput = [&]() {
    return makeRowVector({
        makeFlatVector<int64_t>({5, 3, 1, 4, 6, 2}),
        makeFlatMapVectorFromJson<int32_t, int64_t>(
            {"{2: 50}", "{2: 30}", "{1: 10}", "{2: 40}", "{2: 60}", "{1: 20}"}),
    });
  };
  const auto makeSortBuffer = [&](exec::SpillStats& spillStats) {
    auto sortBuffer = std::make_unique<SortBuffer>(
        inputType,
        std::vector<column_index_t>{0},
        std::vector<CompareFlags>{
            {true, true, false, CompareFlags::NullHandlingMode::kNullAsValue}},
        pool_.get(),
        &nonReclaimableSection_,
        prefixSortConfig_,
        nullptr,
        &spillStats);
    sortBuffer->addInput(makeInput());
    sortBuffer->noMoreInput();
    return sortBuffer;
  };

  {
    exec::SpillStats spillStats;
    auto sortBuffer = makeSortBuffer(spillStats);
    auto output = sortBuffer->getOutput(2);
    velox::test::assertEqualVectors(
        makeFlatMapVectorFromJson<int32_t, int64_t>({"{1: 10}", "{1: 20}"}),
        output->childAt(1));
    output.reset();

    output = sortBuffer->getOutput(2);
    velox::test::assertEqualVectors(
        makeFlatMapVectorFromJson<int32_t, int64_t>({"{2: 30}", "{2: 40}"}),
        output->childAt(1));
    ASSERT_EQ(output->childAt(1)->as<FlatMapVector>()->numDistinctKeys(), 2);
  }

  {
    exec::SpillStats spillStats;
    auto sortBuffer = makeSortBuffer(spillStats);
    auto first = sortBuffer->getOutput(2);
    auto second = sortBuffer->getOutput(2);
    velox::test::assertEqualVectors(
        makeFlatMapVectorFromJson<int32_t, int64_t>({"{1: 10}", "{1: 20}"}),
        first->childAt(1));
    velox::test::assertEqualVectors(
        makeFlatMapVectorFromJson<int32_t, int64_t>({"{2: 30}", "{2: 40}"}),
        second->childAt(1));
    ASSERT_EQ(second->childAt(1)->as<FlatMapVector>()->numDistinctKeys(), 1);
  }
}

TEST_P(SortBufferTest, spill) {
  struct {
    bool spillEnabled;
    bool memoryReservationFailure;
    bool triggerSpill;
    bool spillTriggered;

    std::string debugString() const {
      return fmt::format(
          "spillEnabled:{}, memoryReservationFailure:{}, triggerSpill:{}, spillTriggered:{}",
          spillEnabled,
          memoryReservationFailure,
          triggerSpill,
          spillTriggered);
    }
  } testSettings[] = {
      {false, true, 0, false}, // spilling is not enabled.
      {true,
       true,
       0,
       false}, // memory reservation failure won't trigger spilling.
      {true, false, true, true},
      {true, false, false, false}};

  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    auto spillDirectory = TempDirectoryPath::create();
    // memory pool limit is 20M
    // Set 'kSpillableReservationGrowthPct' to an extreme large value to trigger
    // memory reservation failure and thus trigger disk spilling.
    auto spillableReservationGrowthPct =
        testData.memoryReservationFailure ? 100000 : 100;
    auto spillConfig = common::SpillConfig(
        [&]() -> const std::string& { return spillDirectory->getPath(); },
        [&](uint64_t) {},
        "0.0.0",
        1000,
        0,
        1 << 20,
        executor_.get(),
        100,
        spillableReservationGrowthPct,
        0,
        0,
        0,
        0,
        0,
        "none",
        0,
        prefixSortConfig_);
    exec::SpillStats spillStats;
    auto sortBuffer = std::make_unique<SortBuffer>(
        inputType_,
        sortColumnIndices_,
        sortCompareFlags_,
        pool_.get(),
        &nonReclaimableSection_,
        prefixSortConfig_,
        testData.spillEnabled ? &spillConfig : nullptr,
        &spillStats);

    VectorFuzzer fuzzer({.vectorSize = 1024}, fuzzerPool_.get());
    uint64_t totalNumInput = 0;

    ASSERT_EQ(memory::spillMemoryPool()->stats().usedBytes, 0);
    const auto peakSpillMemoryUsage =
        memory::spillMemoryPool()->stats().peakBytes;

    TestScopedSpillInjection scopedSpillInjection(
        testData.triggerSpill ? 100 : 0);
    for (int i = 0; i < 3; ++i) {
      sortBuffer->addInput(fuzzer.fuzzRow(inputType_));
      totalNumInput += 1024;
    }
    sortBuffer->noMoreInput();

    if (!testData.spillTriggered) {
      ASSERT_TRUE(spillStats.empty());
      if (!testData.spillEnabled) {
        VELOX_ASSERT_THROW(sortBuffer->spill(), "spill config is null");
      }
    } else {
      ASSERT_FALSE(spillStats.empty());
      ASSERT_GT(spillStats.spilledRows, 0);
      ASSERT_LE(spillStats.spilledRows, totalNumInput);
      ASSERT_GT(spillStats.spilledBytes, 0);
      ASSERT_EQ(spillStats.spilledPartitions, 1);
      // SortBuffer shall not respect maxFileSize. Total files should be num
      // addInput() calls minus one which is the first one that has nothing to
      // spill.
      ASSERT_EQ(spillStats.spilledFiles, 3);
      sortBuffer.reset();
      ASSERT_EQ(memory::spillMemoryPool()->stats().usedBytes, 0);
      if (memory::spillMemoryPool()->trackUsage()) {
        ASSERT_GT(memory::spillMemoryPool()->stats().peakBytes, 0);
        ASSERT_GE(
            memory::spillMemoryPool()->stats().peakBytes, peakSpillMemoryUsage);
      }
    }
    const auto stats = statWriter_.runtimeStats();
    if (GetParam()) {
      ASSERT_GE(
          stats.at(std::string(PrefixSort::kNumPrefixSortKeys)).sum,
          sortColumnIndices_.size());
      ASSERT_EQ(
          stats.at(std::string(PrefixSort::kNumPrefixSortKeys)).max,
          sortColumnIndices_.size());
      ASSERT_EQ(
          stats.at(std::string(PrefixSort::kNumPrefixSortKeys)).min,
          sortColumnIndices_.size());
    } else {
      ASSERT_EQ(stats.count(std::string(PrefixSort::kNumPrefixSortKeys)), 0);
    }
    statWriter_.clear();
  }
}

// Regression test for an addInput OOM. Enabling 'useListRowIndex' on
// SortBuffer's RowContainer (Velox #15698) makes RowContainer::newRow() push
// each row pointer into a pool-backed 'rowPointers_' vector as input is
// accumulated. That vector grows by doubling reallocation, is not spillable,
// and can OOM addInput on a large/skewed sort -- the sort cannot spill its way
// out. SortBuffer never uses listRowsFast (noMoreInput() uses the scanning
// listRows()), so the index must stay disabled. Guard the invariant directly:
// no row-pointer index is built while accumulating input.
TEST_P(SortBufferTest, noRowPointerIndexDuringInput) {
  exec::SpillStats spillStats;
  auto sortBuffer = std::make_unique<SortBuffer>(
      inputType_,
      sortColumnIndices_,
      sortCompareFlags_,
      pool_.get(),
      &nonReclaimableSection_,
      prefixSortConfig_,
      /*spillConfig=*/nullptr,
      &spillStats);

  VectorFuzzer fuzzer({.vectorSize = 1024}, fuzzerPool_.get());
  constexpr int kNumInputs = 10;
  for (int i = 0; i < kNumInputs; ++i) {
    sortBuffer->addInput(fuzzer.fuzzRow(inputType_));
  }

  // Rows accumulated, but the non-spillable row-pointer index must be empty:
  // populating it here is what regresses addInput into an unspillable OOM.
  EXPECT_EQ(sortBuffer->testingData()->numRows(), kNumInputs * 1024);
  EXPECT_TRUE(sortBuffer->testingData()->testingRowPointers().empty());
}

DEBUG_ONLY_TEST_P(SortBufferTest, spillDuringInput) {
  auto spillDirectory = TempDirectoryPath::create();
  const auto spillConfig = getSpillConfig(spillDirectory->getPath());
  exec::SpillStats spillStats;
  auto sortBuffer = std::make_unique<SortBuffer>(
      inputType_,
      sortColumnIndices_,
      sortCompareFlags_,
      pool_.get(),
      &nonReclaimableSection_,
      prefixSortConfig_,
      &spillConfig,
      &spillStats);

  const int numInputs = 10;
  const int numSpilledInputs = 10 / 2;
  std::atomic_int processedInputs{0};
  SCOPED_TESTVALUE_SET(
      "facebook::velox::exec::SortBuffer::addInput",
      std::function<void(SortBuffer*)>(([&](SortBuffer* sortBuffer) {
        if (processedInputs++ != numSpilledInputs) {
          return;
        }
        ASSERT_GT(sortBuffer->pool()->usedBytes(), 0);
        sortBuffer->spill();
        ASSERT_EQ(sortBuffer->pool()->usedBytes(), 0);
      })));

  VectorFuzzer fuzzer({.vectorSize = 1024}, fuzzerPool_.get());

  ASSERT_EQ(memory::spillMemoryPool()->stats().usedBytes, 0);
  const auto peakSpillMemoryUsage =
      memory::spillMemoryPool()->stats().peakBytes;

  for (int i = 0; i < numInputs; ++i) {
    sortBuffer->addInput(fuzzer.fuzzRow(inputType_));
  }
  sortBuffer->noMoreInput();

  ASSERT_FALSE(spillStats.empty());
  ASSERT_GT(spillStats.spilledRows, 0);
  ASSERT_EQ(spillStats.spilledRows, numInputs * 1024);
  ASSERT_GT(spillStats.spilledBytes, 0);
  ASSERT_EQ(spillStats.spilledPartitions, 1);
  ASSERT_EQ(spillStats.spilledFiles, 2);

  ASSERT_EQ(memory::spillMemoryPool()->stats().usedBytes, 0);
  if (memory::spillMemoryPool()->trackUsage()) {
    ASSERT_GT(memory::spillMemoryPool()->stats().peakBytes, 0);
    ASSERT_GE(
        memory::spillMemoryPool()->stats().peakBytes, peakSpillMemoryUsage);
  }
  ASSERT_EQ(pool_->usedBytes(), 0);
}

DEBUG_ONLY_TEST_P(SortBufferTest, spillDuringOutput) {
  auto spillDirectory = TempDirectoryPath::create();
  const auto spillConfig = getSpillConfig(spillDirectory->getPath());
  exec::SpillStats spillStats;
  auto sortBuffer = std::make_unique<SortBuffer>(
      inputType_,
      sortColumnIndices_,
      sortCompareFlags_,
      pool_.get(),
      &nonReclaimableSection_,
      prefixSortConfig_,
      &spillConfig,
      &spillStats);

  const int numInputs = 10;
  SCOPED_TESTVALUE_SET(
      "facebook::velox::exec::SortBuffer::noMoreInput",
      std::function<void(SortBuffer*)>(([&](SortBuffer* sortBuffer) {
        ASSERT_GT(sortBuffer->pool()->usedBytes(), 0);
        sortBuffer->spill();
        ASSERT_EQ(sortBuffer->pool()->usedBytes(), 0);
      })));
  VectorFuzzer fuzzer({.vectorSize = 1024}, fuzzerPool_.get());

  ASSERT_EQ(memory::spillMemoryPool()->stats().usedBytes, 0);
  const auto peakSpillMemoryUsage =
      memory::spillMemoryPool()->stats().peakBytes;

  for (int i = 0; i < numInputs; ++i) {
    sortBuffer->addInput(fuzzer.fuzzRow(inputType_));
  }
  sortBuffer->noMoreInput();

  ASSERT_FALSE(spillStats.empty());
  ASSERT_GT(spillStats.spilledRows, 0);
  ASSERT_EQ(spillStats.spilledRows, numInputs * 1024);
  ASSERT_GT(spillStats.spilledBytes, 0);
  ASSERT_EQ(spillStats.spilledPartitions, 1);
  ASSERT_EQ(spillStats.spilledFiles, 1);

  ASSERT_EQ(memory::spillMemoryPool()->stats().usedBytes, 0);
  if (memory::spillMemoryPool()->trackUsage()) {
    ASSERT_GT(memory::spillMemoryPool()->stats().peakBytes, 0);
    ASSERT_GE(
        memory::spillMemoryPool()->stats().peakBytes, peakSpillMemoryUsage);
  }
}

DEBUG_ONLY_TEST_P(SortBufferTest, reserveMemorySortGetOutput) {
  for (bool spillEnabled : {false, true}) {
    SCOPED_TRACE(fmt::format("spillEnabled {}", spillEnabled));

    auto spillDirectory = TempDirectoryPath::create();
    const auto spillConfig = getSpillConfig(spillDirectory->getPath());
    exec::SpillStats spillStats;
    auto sortBuffer = std::make_unique<SortBuffer>(
        inputType_,
        sortColumnIndices_,
        sortCompareFlags_,
        pool_.get(),
        &nonReclaimableSection_,
        prefixSortConfig_,
        spillEnabled ? &spillConfig : nullptr,
        &spillStats);
    VectorFuzzer fuzzer({.vectorSize = 1024}, fuzzerPool_.get());

    const int numInputs{10};
    for (int i = 0; i < numInputs; ++i) {
      sortBuffer->addInput(fuzzer.fuzzRow(inputType_));
    }

    std::atomic_bool noMoreInput{false};
    SCOPED_TESTVALUE_SET(
        "facebook::velox::exec::SortBuffer::noMoreInput",
        std::function<void(SortBuffer*)>(
            ([&](SortBuffer* sortBuffer) { noMoreInput.store(true); })));

    std::atomic_int numReserves{0};
    SCOPED_TESTVALUE_SET(
        "facebook::velox::common::memory::MemoryPoolImpl::maybeReserve",
        std::function<void(memory::MemoryPoolImpl*)>(
            ([&](memory::MemoryPoolImpl* pool) {
              if (noMoreInput) {
                ++numReserves;
              }
            })));

    sortBuffer->noMoreInput();
    // Sets an extreme large value to get output once to avoid test flakiness.
    sortBuffer->getOutput(1'000'000);
    if (spillEnabled) {
      // Reserve memory for sort and getOutput.
      ASSERT_EQ(numReserves, 2);
    } else {
      ASSERT_EQ(numReserves, 0);
    }
  }
}

DEBUG_ONLY_TEST_P(SortBufferTest, reserveMemorySort) {
  struct {
    bool usePrefixSort;
    bool spillEnabled;
  } testSettings[] = {{false, true}, {true, false}, {true, true}};

  for (const auto [usePrefixSort, spillEnabled] : testSettings) {
    SCOPED_TRACE(
        fmt::format(
            "usePrefixSort: {}, spillEnabled: {}, ",
            usePrefixSort,
            spillEnabled));
    auto spillDirectory = TempDirectoryPath::create();
    auto spillConfig = getSpillConfig(spillDirectory->getPath(), usePrefixSort);
    exec::SpillStats spillStats;
    auto sortBuffer = std::make_unique<SortBuffer>(
        inputType_,
        sortColumnIndices_,
        sortCompareFlags_,
        pool_.get(),
        &nonReclaimableSection_,
        prefixSortConfig_,
        spillEnabled ? &spillConfig : nullptr,
        &spillStats);

    const std::shared_ptr<memory::MemoryPool> spillSource =
        memory::memoryManager()->addLeafPool("spillSource");
    VectorFuzzer fuzzer({.vectorSize = 100}, spillSource.get());

    TestScopedSpillInjection scopedSpillInjection(0);
    sortBuffer->addInput(fuzzer.fuzzRow(inputType_));

    std::atomic_bool hasReserveMemory = false;
    // Reserve memory for sort.
    SCOPED_TESTVALUE_SET(
        "facebook::velox::common::memory::MemoryPoolImpl::maybeReserve",
        std::function<void(memory::MemoryPoolImpl*)>(
            ([&](memory::MemoryPoolImpl* pool) {
              hasReserveMemory.store(true);
            })));

    sortBuffer->noMoreInput();
    if (spillEnabled) {
      // Reserve memory for sort.
      ASSERT_TRUE(hasReserveMemory);
    } else {
      ASSERT_FALSE(hasReserveMemory);
    }
  }
}

TEST_P(SortBufferTest, emptySpill) {
  for (bool hasPostSpillData : {false, true}) {
    SCOPED_TRACE(fmt::format("hasPostSpillData {}", hasPostSpillData));
    auto spillDirectory = TempDirectoryPath::create();
    auto spillConfig = getSpillConfig(spillDirectory->getPath());
    exec::SpillStats spillStats;
    auto sortBuffer = std::make_unique<SortBuffer>(
        inputType_,
        sortColumnIndices_,
        sortCompareFlags_,
        pool_.get(),
        &nonReclaimableSection_,
        prefixSortConfig_,
        &spillConfig,
        &spillStats);

    sortBuffer->spill();
    if (hasPostSpillData) {
      VectorFuzzer fuzzer({.vectorSize = 1024}, fuzzerPool_.get());
      sortBuffer->addInput(fuzzer.fuzzRow(inputType_));
    }
    sortBuffer->noMoreInput();
    ASSERT_TRUE(spillStats.empty());
  }
}

VELOX_INSTANTIATE_TEST_SUITE_P(
    SortBufferTest,
    SortBufferTest,
    testing::ValuesIn({false, true}));
} // namespace facebook::velox::functions::test
