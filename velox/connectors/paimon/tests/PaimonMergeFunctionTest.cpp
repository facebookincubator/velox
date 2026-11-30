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
#include "velox/connectors/paimon/PaimonMergeFunction.h"

#include <fmt/ranges.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <numeric>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

namespace facebook::velox::connector::paimon {
namespace {

using FieldAggregation = PaimonTableHandle::MergeOptions::FieldAggregation;
using SequenceGroup = PaimonTableHandle::MergeOptions::SequenceGroup;

class PaimonMergeFunctionTest : public testing::Test,
                                public test::VectorTestBase {
 protected:
  static void SetUpTestCase() {
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
  }

  // Returns the aggregation of 'function', with the defaults of the options
  // of other functions.
  static FieldAggregation makeAggregation(
      const std::string& function,
      bool ignoreRetract) {
    FieldAggregation aggregation;
    aggregation.function = function;
    aggregation.ignoreRetract = ignoreRetract;
    return aggregation;
  }

  static PaimonTableHandle::MergeOptions aggregationOptions(
      std::unordered_map<std::string, FieldAggregation> fieldAggregations,
      bool removeRecordOnDelete) {
    PaimonTableHandle::MergeOptions options;
    options.mergeEngine = PaimonMergeEngine::kAggregation;
    options.fieldAggregations = std::move(fieldAggregations);
    options.aggregationRemoveRecordOnDelete = removeRecordOnDelete;
    return options;
  }

  static PaimonTableHandle::MergeOptions partialUpdateOptions(
      std::vector<SequenceGroup> sequenceGroups,
      std::unordered_map<std::string, FieldAggregation> fieldAggregations) {
    PaimonTableHandle::MergeOptions options;
    options.mergeEngine = PaimonMergeEngine::kPartialUpdate;
    options.sequenceGroups = std::move(sequenceGroups);
    options.fieldAggregations = std::move(fieldAggregations);
    return options;
  }

  // Merges the rows of 'input', of kinds 'kinds', with the merge function of
  // 'options' over all columns. Returns the kind of the merged row and the
  // row.
  std::pair<PaimonRowKind, RowVectorPtr> merge(
      const RowVectorPtr& input,
      const std::vector<PaimonRowKind>& kinds,
      const PaimonTableHandle::MergeOptions& options) {
    VELOX_CHECK_EQ(kinds.size(), input->size());
    std::vector<column_index_t> channels(input->childrenSize());
    std::iota(channels.begin(), channels.end(), 0);
    const auto mergeFunction = PaimonMergeFunction::create(
        asRowType(input->type()), channels, options);
    mergeFunction->reset();
    for (vector_size_t row = 0; row < input->size(); ++row) {
      mergeFunction->add(*input, row, kinds[row]);
    }
    auto output = BaseVector::create<RowVector>(input->type(), 1, pool());
    mergeFunction->write(0, *output);
    return {mergeFunction->resultKind(), std::move(output)};
  }
};

// Paimon Java's AggregateMergeFunction aggregates each column in merge order
// and retracts DELETE and UPDATE_BEFORE rows. With
// 'aggregation.remove-record-on-delete', a DELETE row instead replaces the
// merged row with its values, and the key returns DELETE when that row comes
// last.
TEST_F(PaimonMergeFunctionTest, aggregation) {
  const auto input = makeRowVector(
      {"id", "total", "last"},
      {makeFlatVector<int64_t>({1, 1, 1}),
       makeFlatVector<int64_t>({10, 7, 20}),
       makeNullableFlatVector<int64_t>({100, 70, std::nullopt})});
  const std::unordered_map<std::string, FieldAggregation> fieldAggregations{
      {"id", makeAggregation("primary-key", false)},
      {"total", makeAggregation("sum", false)},
      {"last", makeAggregation("last_non_null_value", false)},
  };
  constexpr auto kInsert = PaimonRowKind::kInsert;
  constexpr auto kUpdateAfter = PaimonRowKind::kUpdateAfter;
  constexpr auto kUpdateBefore = PaimonRowKind::kUpdateBefore;
  constexpr auto kDelete = PaimonRowKind::kDelete;
  struct TestParam {
    std::string testName;
    std::vector<PaimonRowKind> kinds;
    bool removeRecordOnDelete;
    PaimonRowKind expectedKind;
    int64_t expectedTotal;
    std::optional<int64_t> expectedLast;

    std::string debugString() const {
      return fmt::format(
          "{}, removeRecordOnDelete {}", testName, removeRecordOnDelete);
    }
  };
  const std::vector<TestParam> testSettings{
      {"inserts", {kInsert, kUpdateAfter, kInsert}, false, kInsert, 37, 70},
      {"update before retracts",
       {kInsert, kUpdateBefore, kInsert},
       false,
       kInsert,
       23,
       std::nullopt},
      {"delete retracts", {kInsert, kDelete, kInsert}, false, kInsert, 23, {}},
      {"last delete retracts",
       {kInsert, kInsert, kDelete},
       false,
       kInsert,
       -3,
       70},
      {"delete replaces the row",
       {kInsert, kDelete, kInsert},
       true,
       kInsert,
       27,
       70},
      {"last delete removes the key",
       {kInsert, kInsert, kDelete},
       true,
       kDelete,
       20,
       std::nullopt},
      {"update before still retracts",
       {kInsert, kUpdateBefore, kInsert},
       true,
       kInsert,
       23,
       std::nullopt},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    const auto [kind, row] = merge(
        input,
        testData.kinds,
        aggregationOptions(fieldAggregations, testData.removeRecordOnDelete));
    EXPECT_EQ(kind, testData.expectedKind);
    test::assertEqualVectors(
        makeRowVector(
            {"id", "total", "last"},
            {makeFlatVector<int64_t>({1}),
             makeFlatVector<int64_t>({testData.expectedTotal}),
             makeNullableFlatVector<int64_t>({testData.expectedLast})}),
        row);
  }
}

// A DELETE row that replaces the merged row keeps the state of the functions,
// so 'first_value' keeps the value of the DELETE row, as in Paimon Java.
TEST_F(PaimonMergeFunctionTest, aggregationDeleteKeepsState) {
  const auto input = makeRowVector(
      {"id", "first"},
      {makeFlatVector<int64_t>({1, 1, 1}),
       makeFlatVector<int64_t>({100, 50, 200})});
  const auto [kind, row] = merge(
      input,
      {PaimonRowKind::kInsert, PaimonRowKind::kDelete, PaimonRowKind::kInsert},
      aggregationOptions(
          {{"id", makeAggregation("primary-key", false)},
           {"first", makeAggregation("first_value", false)}},
          /*removeRecordOnDelete=*/true));
  EXPECT_EQ(kind, PaimonRowKind::kInsert);
  test::assertEqualVectors(
      makeRowVector(
          {"id", "first"},
          {makeFlatVector<int64_t>({1}), makeFlatVector<int64_t>({50})}),
      row);
}

// A reader merges every key of a split with one merge function, which reset()
// clears between keys. Its channels leave out _SEQUENCE_NUMBER and
// _VALUE_KIND, which write() leaves alone.
TEST_F(PaimonMergeFunctionTest, aggregationAcrossKeys) {
  const auto input = makeRowVector(
      {"id", "_SEQUENCE_NUMBER", "total", "_VALUE_KIND", "first"},
      {makeFlatVector<int64_t>({1, 1, 2, 2}),
       makeFlatVector<int64_t>({0, 1, 2, 3}),
       makeFlatVector<int64_t>({10, 5, 7, 3}),
       makeFlatVector<int8_t>({0, 3, 0, 0}),
       makeFlatVector<int64_t>({100, 50, 70, 30})});
  const auto mergeFunction = PaimonMergeFunction::create(
      asRowType(input->type()),
      {0, 2, 4},
      aggregationOptions(
          {{"id", makeAggregation("primary-key", false)},
           {"total", makeAggregation("sum", false)},
           {"first", makeAggregation("first_value", false)}},
          /*removeRecordOnDelete=*/true));
  auto output = BaseVector::create<RowVector>(input->type(), 2, pool());
  output->childAt(1)->asFlatVector<int64_t>()->set(0, -1);
  output->childAt(3)->asFlatVector<int8_t>()->set(0, -1);

  mergeFunction->reset();
  mergeFunction->add(*input, 0, PaimonRowKind::kInsert);
  mergeFunction->add(*input, 1, PaimonRowKind::kDelete);
  EXPECT_EQ(mergeFunction->resultKind(), PaimonRowKind::kDelete);
  mergeFunction->write(0, *output);

  // Without reset(), 'total' would be 15 and 'first' 50.
  mergeFunction->reset();
  mergeFunction->add(*input, 2, PaimonRowKind::kInsert);
  mergeFunction->add(*input, 3, PaimonRowKind::kInsert);
  EXPECT_EQ(mergeFunction->resultKind(), PaimonRowKind::kInsert);
  mergeFunction->write(1, *output);

  test::assertEqualVectors(makeFlatVector<int64_t>({1, 2}), output->childAt(0));
  test::assertEqualVectors(
      makeFlatVector<int64_t>({5, 10}), output->childAt(2));
  test::assertEqualVectors(
      makeFlatVector<int64_t>({50, 70}), output->childAt(4));
  EXPECT_EQ(output->childAt(1)->asFlatVector<int64_t>()->valueAt(0), -1);
  EXPECT_EQ(output->childAt(3)->asFlatVector<int8_t>()->valueAt(0), -1);
}

TEST_F(PaimonMergeFunctionTest, aggregationOptionConflict) {
  const auto type = ROW({"id", "total"}, BIGINT());
  VELOX_ASSERT_USER_THROW(
      PaimonMergeFunction::create(
          type,
          {0, 1},
          aggregationOptions(
              {{"id", makeAggregation("primary-key", false)},
               {"total", makeAggregation("sum", true)}},
              /*removeRecordOnDelete=*/true)),
      "Paimon table options 'aggregation.remove-record-on-delete' and "
      "'fields.total.ignore-retract' cannot both be true");
  // Columns the read leaves out are not checked, as in Paimon Java.
  PaimonMergeFunction::create(
      type,
      {0},
      aggregationOptions(
          {{"id", makeAggregation("primary-key", false)},
           {"total", makeAggregation("sum", true)}},
          /*removeRecordOnDelete=*/true));
}

// Only the partial-update and aggregation engines merge by column. Deduplicate
// and first-row pick whole rows in PaimonMergeSplitReader.
TEST_F(PaimonMergeFunctionTest, unsupportedMergeEngines) {
  for (const auto mergeEngine :
       {PaimonMergeEngine::kDeduplicate, PaimonMergeEngine::kFirstRow}) {
    SCOPED_TRACE(fmt::format("mergeEngine {}", mergeEngine));
    PaimonTableHandle::MergeOptions options;
    options.mergeEngine = mergeEngine;
    VELOX_ASSERT_THROW(
        PaimonMergeFunction::create(ROW("id", BIGINT()), {0}, options),
        fmt::format(
            "Paimon merge function does not support the merge engine: {}",
            mergeEngine));
  }
}

// Without sequence groups, Paimon Java's PartialUpdateMergeFunction takes the
// last non-null value of each column. It rejects DELETE and UPDATE_BEFORE rows
// unless 'ignore-delete' skips them, or
// 'partial-update.remove-record-on-delete' makes a DELETE row replace the
// merged row and skips UPDATE_BEFORE rows. The first such row of a key still
// sets the merged row, and a key without an INSERT or UPDATE_AFTER row returns
// a DELETE.
TEST_F(PaimonMergeFunctionTest, partialUpdate) {
  constexpr auto kInsert = PaimonRowKind::kInsert;
  constexpr auto kUpdateBefore = PaimonRowKind::kUpdateBefore;
  constexpr auto kDelete = PaimonRowKind::kDelete;
  struct TestParam {
    std::string testName;
    std::vector<PaimonRowKind> kinds;
    std::vector<std::optional<int64_t>> a;
    std::vector<std::optional<int64_t>> b;
    bool ignoreDelete;
    bool removeRecordOnDelete;
    PaimonRowKind expectedKind;
    std::optional<int64_t> expectedA;
    std::optional<int64_t> expectedB;

    std::string debugString() const {
      return fmt::format(
          "{}, ignoreDelete {}, removeRecordOnDelete {}",
          testName,
          ignoreDelete,
          removeRecordOnDelete);
    }
  };
  const std::vector<TestParam> testSettings{
      {"takes the last non-null values",
       {kInsert, kInsert, kInsert},
       {10, std::nullopt, 30},
       {100, 200, std::nullopt},
       false,
       false,
       kInsert,
       30,
       200},
      {"a skipped row sets the merged row",
       {kUpdateBefore, kInsert},
       {10, std::nullopt},
       {100, 200},
       true,
       false,
       kInsert,
       10,
       200},
      {"skipped rows only",
       {kDelete, kUpdateBefore},
       {10, 20},
       {100, 200},
       true,
       false,
       kDelete,
       10,
       100},
      {"a delete replaces the row",
       {kInsert, kDelete, kInsert},
       {10, 20, std::nullopt},
       {100, std::nullopt, 300},
       false,
       true,
       kInsert,
       20,
       300},
      {"a last delete removes the key",
       {kInsert, kDelete},
       {10, 20},
       {100, std::nullopt},
       false,
       true,
       kDelete,
       20,
       std::nullopt},
      {"an update before is skipped",
       {kInsert, kUpdateBefore, kInsert},
       {10, 20, std::nullopt},
       {100, 200, std::nullopt},
       false,
       true,
       kInsert,
       10,
       100},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    auto options = partialUpdateOptions(
        {}, {{"id", makeAggregation("primary-key", false)}});
    options.ignoreDelete = testData.ignoreDelete;
    options.partialUpdateRemoveRecordOnDelete = testData.removeRecordOnDelete;
    const auto input = makeRowVector(
        {"id", "a", "b"},
        {makeFlatVector<int64_t>(
             std::vector<int64_t>(testData.kinds.size(), 1)),
         makeNullableFlatVector<int64_t>(testData.a),
         makeNullableFlatVector<int64_t>(testData.b)});
    const auto [kind, row] = merge(input, testData.kinds, options);
    EXPECT_EQ(kind, testData.expectedKind);
    test::assertEqualVectors(
        makeRowVector(
            {"id", "a", "b"},
            {makeFlatVector<int64_t>({1}),
             makeNullableFlatVector<int64_t>({testData.expectedA}),
             makeNullableFlatVector<int64_t>({testData.expectedB})}),
        row);
  }
  VELOX_ASSERT_USER_THROW(
      merge(
          makeRowVector(
              {"id", "a"},
              {makeFlatVector<int64_t>({1, 1}),
               makeFlatVector<int64_t>({10, 20})}),
          {kInsert, kDelete},
          partialUpdateOptions(
              {}, {{"id", makeAggregation("primary-key", false)}})),
      "Paimon partial-update table cannot merge a DELETE or UPDATE_BEFORE row "
      "unless 'ignore-delete' or 'partial-update.remove-record-on-delete' is "
      "true or the table has sequence groups");
}

// Paimon Java's sequence groups update their columns from the rows of a key
// with the largest sequence fields, and skip rows whose sequence fields are all
// null. A null value of a group replaces the merged value, and aggregated
// columns of a group merge older rows with aggReversed. Columns outside of
// groups take the last non-null values.
TEST_F(PaimonMergeFunctionTest, partialUpdateSequenceGroups) {
  constexpr auto kInsert = PaimonRowKind::kInsert;
  {
    // Row 1 is older than row 0 in the group of 's', and row 2 has no 's'.
    const auto input = makeRowVector(
        {"id", "s", "a", "total", "latest", "t", "b", "c"},
        {makeFlatVector<int64_t>({1, 1, 1}),
         makeNullableFlatVector<int64_t>({2, 1, std::nullopt}),
         makeFlatVector<int64_t>({20, 10, 99}),
         makeFlatVector<int64_t>({5, 7, 100}),
         makeFlatVector<int64_t>({200, 100, 999}),
         makeFlatVector<int64_t>({1, 2, 3}),
         makeNullableFlatVector<int64_t>({100, 200, std::nullopt}),
         makeNullableFlatVector<int64_t>({7, std::nullopt, std::nullopt})});
    const auto [kind, row] = merge(
        input,
        {kInsert, kInsert, kInsert},
        partialUpdateOptions(
            {{{"s"}, {"a", "total", "latest"}}, {{"t"}, {"b"}}},
            {{"id", makeAggregation("primary-key", false)},
             {"total", makeAggregation("sum", false)},
             {"latest", makeAggregation("last_non_null_value", false)}}));
    EXPECT_EQ(kind, kInsert);
    test::assertEqualVectors(
        makeRowVector(
            {"id", "s", "a", "total", "latest", "t", "b", "c"},
            {makeFlatVector<int64_t>({1}),
             makeFlatVector<int64_t>({2}),
             makeFlatVector<int64_t>({20}),
             makeFlatVector<int64_t>({12}),
             makeFlatVector<int64_t>({200}),
             makeFlatVector<int64_t>({3}),
             makeNullableFlatVector<int64_t>({std::nullopt}),
             makeFlatVector<int64_t>({7})}),
        row);
  }
  {
    // A group with several sequence fields compares them in order with nulls
    // first, and takes them together.
    const auto input = makeRowVector(
        {"id", "s1", "s2", "a"},
        {makeFlatVector<int64_t>({1, 1, 1, 1}),
         makeNullableFlatVector<int64_t>({1, 1, 2, std::nullopt}),
         makeNullableFlatVector<int64_t>(
             {5, std::nullopt, std::nullopt, std::nullopt}),
         makeFlatVector<int64_t>({10, 20, 30, 40})});
    const auto [kind, row] = merge(
        input,
        {kInsert, kInsert, kInsert, kInsert},
        partialUpdateOptions(
            {{{"s1", "s2"}, {"a"}}},
            {{"id", makeAggregation("primary-key", false)}}));
    EXPECT_EQ(kind, kInsert);
    test::assertEqualVectors(
        makeRowVector(
            {"id", "s1", "s2", "a"},
            {makeFlatVector<int64_t>({1}),
             makeFlatVector<int64_t>({2}),
             makeNullableFlatVector<int64_t>({std::nullopt}),
             makeFlatVector<int64_t>({30})}),
        row);
  }
}

// With sequence groups, a DELETE or UPDATE_BEFORE row that is not older than
// the merged row in a group sets the sequence fields of the group and clears
// its other columns, and every such row retracts the aggregated columns of the
// groups it has sequence fields for. With
// 'partial-update.remove-record-on-sequence-group', a DELETE row that sets one
// of the listed sequence fields replaces the merged row instead.
TEST_F(PaimonMergeFunctionTest, partialUpdateRetracts) {
  constexpr auto kInsert = PaimonRowKind::kInsert;
  constexpr auto kUpdateBefore = PaimonRowKind::kUpdateBefore;
  constexpr auto kDelete = PaimonRowKind::kDelete;
  using Values = std::vector<std::optional<int64_t>>;
  // Rows of key 1 with columns (s, a, total) in the group of 's', and (t, b)
  // in the group of 't'. 'c' is in no group.
  const auto makeRows = [&](const Values& s,
                            const Values& a,
                            const Values& total,
                            const Values& t,
                            const Values& b,
                            const Values& c) {
    return makeRowVector(
        {"id", "s", "a", "total", "t", "b", "c"},
        {makeFlatVector<int64_t>(std::vector<int64_t>(s.size(), 1)),
         makeNullableFlatVector<int64_t>(s),
         makeNullableFlatVector<int64_t>(a),
         makeNullableFlatVector<int64_t>(total),
         makeNullableFlatVector<int64_t>(t),
         makeNullableFlatVector<int64_t>(b),
         makeNullableFlatVector<int64_t>(c)});
  };
  struct TestParam {
    std::string testName;
    std::vector<PaimonRowKind> kinds;
    RowVectorPtr input;
    bool ignoreDelete;
    std::vector<std::string> removeRecordOnSequenceGroup;
    PaimonRowKind expectedKind;
    RowVectorPtr expected;

    std::string debugString() const {
      return fmt::format(
          "{}, ignoreDelete {}, removeRecordOnSequenceGroup [{}]",
          testName,
          ignoreDelete,
          fmt::join(removeRecordOnSequenceGroup, ", "));
    }
  };
  const auto newerRetract =
      makeRows({1, 2}, {10, 10}, {5, 3}, {1, std::nullopt}, {100, 999}, {7, 8});
  const auto olderRetract =
      makeRows({2, 1}, {10, 11}, {5, 3}, {1, 1}, {100, 50}, {7, 8});
  const std::vector<TestParam> testSettings{
      {"a newer retract clears and retracts",
       {kInsert, kUpdateBefore},
       newerRetract,
       false,
       {},
       kInsert,
       makeRows({2}, {std::nullopt}, {2}, {1}, {100}, {7})},
      {"an older retract only retracts",
       {kInsert, kDelete},
       olderRetract,
       false,
       {},
       kInsert,
       makeRows({2}, {10}, {2}, {1}, {std::nullopt}, {7})},
      {"a delete removes the key",
       {kInsert, kDelete},
       olderRetract,
       false,
       {"t"},
       kDelete,
       makeRows({1}, {11}, {3}, {1}, {50}, {8})},
      {"an update before does not remove the key",
       {kInsert, kUpdateBefore},
       olderRetract,
       false,
       {"t"},
       kInsert,
       makeRows({2}, {10}, {2}, {1}, {std::nullopt}, {7})},
      {"an older delete does not remove the key",
       {kInsert, kDelete},
       makeRows({2, 1}, {10, 11}, {5, 3}, {2, 1}, {100, 50}, {7, 8}),
       false,
       {"t"},
       kInsert,
       makeRows({2}, {10}, {2}, {2}, {100}, {7})},
      {"an insert after a removal builds on the delete row",
       {kInsert, kDelete, kInsert},
       makeRows(
           {2, 1, std::nullopt},
           {10, 11, std::nullopt},
           {5, 3, 4},
           {1, 1, 2},
           {100, 50, std::nullopt},
           {7, 8, std::nullopt}),
       false,
       {"t"},
       kInsert,
       makeRows({1}, {11}, {3}, {2}, {std::nullopt}, {8})},
      {"a skipped row sets the merged row",
       {kDelete, kInsert},
       makeRows(
           {1, std::nullopt},
           {10, std::nullopt},
           {5, std::nullopt},
           {1, 2},
           {100, std::nullopt},
           {7, std::nullopt}),
       true,
       {},
       kInsert,
       makeRows({1}, {10}, {5}, {2}, {std::nullopt}, {7})},
      {"retracts only",
       {kUpdateBefore, kDelete},
       makeRows({1, 2}, {10, 20}, {5, 3}, {1, 1}, {100, 50}, {7, 8}),
       false,
       {},
       kDelete,
       makeRows({2}, {std::nullopt}, {-3}, {1}, {std::nullopt}, {7})},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    auto options = partialUpdateOptions(
        {{{"s"}, {"a", "total"}}, {{"t"}, {"b"}}},
        {{"id", makeAggregation("primary-key", false)},
         {"total", makeAggregation("sum", false)}});
    options.ignoreDelete = testData.ignoreDelete;
    options.partialUpdateRemoveRecordOnSequenceGroup =
        testData.removeRecordOnSequenceGroup;
    const auto [kind, row] = merge(testData.input, testData.kinds, options);
    EXPECT_EQ(kind, testData.expectedKind);
    test::assertEqualVectors(testData.expected, row);
  }
}

// Paimon Java's partial-update merge also reads the sequence fields of the
// sequence groups of the columns it reads, as its adjustReadType adds them.
TEST_F(PaimonMergeFunctionTest, extraColumns) {
  const auto options =
      partialUpdateOptions({{{"s1", "s2"}, {"a", "b"}}, {{"t"}, {"c"}}}, {});
  EXPECT_THAT(
      PaimonMergeFunction::extraColumns(options, {"id", "a"}),
      testing::ElementsAre("s1", "s2"));
  EXPECT_THAT(
      PaimonMergeFunction::extraColumns(options, {"c", "s2", "b"}),
      testing::ElementsAre("t", "s1"));
  EXPECT_THAT(
      PaimonMergeFunction::extraColumns(options, {"a", "s1", "s2"}),
      testing::IsEmpty());
  EXPECT_THAT(
      PaimonMergeFunction::extraColumns(options, {"id", "d"}),
      testing::IsEmpty());
  EXPECT_THAT(
      PaimonMergeFunction::extraColumns(
          aggregationOptions({}, /*removeRecordOnDelete=*/false), {"a"}),
      testing::IsEmpty());
  // The merge function must get the columns extraColumns() adds.
  VELOX_ASSERT_RUNTIME_THROW(
      PaimonMergeFunction::create(ROW({"id", "a"}, BIGINT()), {0, 1}, options),
      "Paimon partial-update merge must read the sequence field: s1");
}

// Paimon Java creates the aggregate functions of the columns a partial-update
// read merges, with the checks of the aggregation engine.
TEST_F(PaimonMergeFunctionTest, partialUpdateFunctionChecks) {
  auto options = partialUpdateOptions(
      {{{"s"}, {"total"}}},
      {{"id", makeAggregation("primary-key", false)},
       {"total", makeAggregation("sum", true)}});
  options.aggregationRemoveRecordOnDelete = true;
  VELOX_ASSERT_USER_THROW(
      PaimonMergeFunction::create(
          ROW({"id", "s", "total"}, BIGINT()), {0, 1, 2}, options),
      "Paimon table options 'aggregation.remove-record-on-delete' and "
      "'fields.total.ignore-retract' cannot both be true");
  VELOX_ASSERT_USER_THROW(
      PaimonMergeFunction::create(
          ROW({{"s", BIGINT()}, {"name", VARCHAR()}}),
          {0, 1},
          partialUpdateOptions(
              {{{"s"}, {"name"}}}, {{"name", makeAggregation("sum", false)}})),
      "Paimon aggregate function sum does not support the type of column "
      "name: VARCHAR");
}

} // namespace
} // namespace facebook::velox::connector::paimon
