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

#include <folly/Synchronized.h>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/exec/tests/utils/AssertQueryBuilder.h"
#include "velox/exec/tests/utils/OperatorTestBase.h"
#include "velox/exec/tests/utils/PlanBuilder.h"

using namespace facebook::velox::exec::test;

namespace facebook::velox::exec {
namespace {

// Collects the partial rows ObserveNodes hand over, by node id, and merges
// them into the aggregates' final values.
class Observations {
 public:
  explicit Observations(memory::MemoryPool* pool) : pool_{pool} {}

  // Returns an onObserved callback that keeps copies of the partial rows.
  Task::ObservedCallback callback() {
    return
        [this](const core::PlanNodeId& planNodeId, const RowVector& partial) {
          (*partials_.wlock())[planNodeId].push_back(
              BaseVector::copy<RowVector>(partial, pool_));
        };
  }

  // Returns the number of partial rows 'observe' handed over.
  size_t size(const core::ObserveNode& observe) const {
    return partials(observe).size();
  }

  // Merges the partial rows 'observe' handed over with a final aggregation.
  // Returns the aggregates' final values.
  std::vector<Variant> merge(const core::ObserveNode& observe) const {
    const auto result = AssertQueryBuilder(
                            PlanBuilder()
                                .values(partials(observe))
                                .finalAggregation(observe)
                                .planNode())
                            .copyResults(pool_);
    VELOX_CHECK_EQ(result->size(), 1);
    return result->variantAt(0).row();
  }

  // Same as merge, for an ObserveNode with one aggregate whose final value is
  // a non-null T.
  template <typename T>
  T mergeOne(const core::ObserveNode& observe) const {
    const auto values = merge(observe);
    VELOX_CHECK_EQ(values.size(), 1);
    return values[0].value<T>();
  }

 private:
  // Returns a copy of the partial rows 'observe' handed over.
  std::vector<RowVectorPtr> partials(const core::ObserveNode& observe) const {
    return partials_.rlock()->at(observe.id());
  }

  memory::MemoryPool* const pool_;
  folly::Synchronized<
      folly::F14FastMap<core::PlanNodeId, std::vector<RowVectorPtr>>>
      partials_;
};

class ObserveTest : public OperatorTestBase {};

TEST_F(ObserveTest, passesRowsAndMergesDrivers) {
  const auto data = makeRowVector({
      makeFlatVector<int64_t>({1, 2, 3, 4, 5}),
      makeFlatVector<int32_t>({10, 20, 30, 40, 50}),
  });
  constexpr int32_t kNumDrivers = 4;

  std::shared_ptr<const core::ObserveNode> observe;
  const auto plan = PlanBuilder()
                        .values({data, data}, /*parallelizable=*/true)
                        .observe({"count(c0)", "max(c1)"})
                        .capturePlanNode(observe)
                        .planNode();

  Observations observations(pool());

  // Each driver reads both batches.
  AssertQueryBuilder(plan)
      .maxDrivers(kNumDrivers)
      .onObserved(observations.callback())
      .assertResults(std::vector<RowVectorPtr>(2 * kNumDrivers, data));

  EXPECT_EQ(observations.size(*observe), kNumDrivers);

  EXPECT_EQ(
      observations.merge(*observe),
      (std::vector<Variant>{int64_t{40}, int32_t{50}}));
}

TEST_F(ObserveTest, twoObserveNodes) {
  const auto data = makeRowVector({makeFlatVector<int64_t>({1, 2, 3, 4, 5})});

  std::shared_ptr<const core::ObserveNode> beforeFilter;
  std::shared_ptr<const core::ObserveNode> afterFilter;
  const auto plan = PlanBuilder()
                        .values({data})
                        .observe({"count(c0)"})
                        .capturePlanNode(beforeFilter)
                        .filter("c0 > 2")
                        .observe({"count(c0)"})
                        .capturePlanNode(afterFilter)
                        .planNode();
  Observations observations(pool());

  AssertQueryBuilder(plan)
      .onObserved(observations.callback())
      .assertResults(makeRowVector({makeFlatVector<int64_t>({3, 4, 5})}));

  EXPECT_EQ(observations.mergeOne<int64_t>(*beforeFilter), 5);
  EXPECT_EQ(observations.mergeOne<int64_t>(*afterFilter), 3);
}

TEST_F(ObserveTest, outputColumns) {
  const auto data = makeRowVector({
      makeFlatVector<int64_t>({1, 2, 3}),
      makeFlatVector<int32_t>({10, 20, 30}),
  });

  std::shared_ptr<const core::ObserveNode> observe;
  const auto plan = PlanBuilder()
                        .values({data})
                        .observe({"sum(c1)"}, {"c0"})
                        .capturePlanNode(observe)
                        .planNode();
  Observations observations(pool());

  AssertQueryBuilder(plan)
      .onObserved(observations.callback())
      .assertResults(makeRowVector({data->childAt(0)}));
  EXPECT_EQ(observations.mergeOne<int64_t>(*observe), 60);
}

TEST_F(ObserveTest, mask) {
  const auto data = makeRowVector({
      makeFlatVector<int64_t>({1, 2, 3, 4}),
      makeFlatVector<bool>({true, false, true, false}),
  });

  std::shared_ptr<const core::ObserveNode> observe;
  const auto plan = PlanBuilder()
                        .values({data})
                        .observe({"count(c0) FILTER (WHERE c1)", "sum(c0)"})
                        .capturePlanNode(observe)
                        .planNode();
  Observations observations(pool());

  AssertQueryBuilder(plan)
      .onObserved(observations.callback())
      .assertResults(data);
  EXPECT_EQ(
      observations.merge(*observe),
      (std::vector<Variant>{int64_t{2}, int64_t{10}}));
}

TEST_F(ObserveTest, loadsOnlyAggregateInputs) {
  std::vector<std::atomic_bool> loaded(2);
  const auto makeLazy = [&](size_t column) {
    return makeLazyFlatVector<int64_t>(3, [&loaded, column](auto row) {
      loaded[column] = true;
      return row;
    });
  };
  const auto data = makeRowVector({
      makeLazy(0),
      makeLazy(1),
      makeFlatVector<int64_t>({1, 2, 3}),
  });

  std::shared_ptr<const core::ObserveNode> observe;
  const auto plan = PlanBuilder()
                        .values({data})
                        .observe({"sum(c0)"}, {"c2"})
                        .capturePlanNode(observe)
                        .planNode();
  Observations observations(pool());

  AssertQueryBuilder(plan)
      .onObserved(observations.callback())
      .assertResults(makeRowVector({data->childAt(2)}));
  EXPECT_EQ(observations.mergeOne<int64_t>(*observe), 3);
  EXPECT_TRUE(loaded[0]);
  EXPECT_FALSE(loaded[1]);
}

TEST_F(ObserveTest, constantInput) {
  const auto data = makeRowVector({
      makeFlatVector<int64_t>({5, 1, 4, 2, 3}),
  });

  std::shared_ptr<const core::ObserveNode> observe;
  const auto plan = PlanBuilder()
                        .values({data})
                        .observe({"count(1)", "approx_percentile(c0, 0.5)"})
                        .capturePlanNode(observe)
                        .planNode();
  Observations observations(pool());

  AssertQueryBuilder(plan)
      .onObserved(observations.callback())
      .assertResults(data);
  EXPECT_EQ(
      observations.merge(*observe),
      (std::vector<Variant>{int64_t{5}, int64_t{3}}));
}

TEST_F(ObserveTest, emptyInput) {
  const auto data = makeRowVector({makeFlatVector<int64_t>({})});

  std::shared_ptr<const core::ObserveNode> observe;
  const auto plan = PlanBuilder()
                        .values({data})
                        .observe({"count(c0)", "max(c0)"})
                        .capturePlanNode(observe)
                        .planNode();
  Observations observations(pool());

  AssertQueryBuilder(plan)
      .onObserved(observations.callback())
      .assertEmptyResults();
  EXPECT_EQ(observations.size(*observe), 1);
  EXPECT_EQ(
      observations.merge(*observe),
      (std::vector<Variant>{int64_t{0}, Variant::null(TypeKind::BIGINT)}));
}

TEST_F(ObserveTest, earlyFinish) {
  const auto data = makeRowVector({makeFlatVector<int64_t>({1, 2, 3})});

  std::shared_ptr<const core::ObserveNode> observe;
  const auto plan = PlanBuilder()
                        .values(std::vector<RowVectorPtr>(100, data))
                        .observe({"count(c0)"})
                        .capturePlanNode(observe)
                        .limit(0, 1, /*isPartial=*/false)
                        .planNode();
  Observations observations(pool());

  // The limit stops the pipeline after the first batch, and the rows of that
  // batch are still observed.
  AssertQueryBuilder(plan)
      .onObserved(observations.callback())
      .assertResults(makeRowVector({makeFlatVector<int64_t>({1})}));
  EXPECT_EQ(observations.mergeOne<int64_t>(*observe), 3);
}

TEST_F(ObserveTest, missingCallback) {
  const auto data = makeRowVector({makeFlatVector<int64_t>({1})});
  const auto plan =
      PlanBuilder().values({data}).observe({"count(c0)"}).planNode();

  VELOX_ASSERT_THROW(
      AssertQueryBuilder(plan).countResults(),
      "A plan with an ObserveNode must be given an onObserved callback");
}

} // namespace
} // namespace facebook::velox::exec
