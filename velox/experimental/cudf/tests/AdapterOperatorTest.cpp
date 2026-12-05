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
#include "velox/experimental/cudf/CudfConfig.h"
#include "velox/experimental/cudf/exec/CudfConversion.h"
#include "velox/experimental/cudf/exec/OperatorAdapters.h"
#include "velox/experimental/cudf/exec/ToCudf.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"
#include "velox/experimental/cudf/tests/CudfFunctionBaseTest.h"
#include "velox/experimental/cudf/vector/CudfVector.h"

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/exec/FilterProject.h"
#include "velox/exec/PlanNodeStats.h"
#include "velox/exec/tests/utils/AssertQueryBuilder.h"
#include "velox/exec/tests/utils/OperatorTestBase.h"
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/functions/prestosql/registration/RegistrationFunctions.h"
#include "velox/type/tests/utils/CustomTypesForTesting.h"

using namespace facebook::velox;
using namespace facebook::velox::exec;
using namespace facebook::velox::exec::test;

class AdapterOperatorTest : public OperatorTestBase {
 protected:
  void SetUp() override {
    OperatorTestBase::SetUp();
    savedCpuFallback_ = cudf_velox::CudfConfig::getInstance().allowCpuFallback;
    cudf_velox::CudfConfig::getInstance().allowCpuFallback = false;
    cudf_velox::registerCudf();
  }

  void TearDown() override {
    cudf_velox::unregisterCudf();
    cudf_velox::CudfConfig::getInstance().allowCpuFallback = savedCpuFallback_;
    OperatorTestBase::TearDown();
  }

  // Gives the test adapter priority while preserving built-ins for other
  // operators.
  void registerAdapterFirst(
      std::unique_ptr<cudf_velox::OperatorAdapter> adapter) {
    cudf_velox::OperatorAdapterRegistry::getInstance().registerAdapterFront(
        std::move(adapter));
  }

  // Re-registers the driver adapter to capture the updated CPU fallback
  // setting.
  void enableCpuFallback() {
    cudf_velox::unregisterCudf();
    cudf_velox::CudfConfig::getInstance().allowCpuFallback = true;
    cudf_velox::registerCudf();
  }

  bool savedCpuFallback_{true};
};

namespace {
// Returns no replacements to exercise both keep and replace contracts.
class EmptyReplacementAdapter : public cudf_velox::OperatorAdapter {
 public:
  EmptyReplacementAdapter(bool keepOperator, bool producesGpuOutput = false)
      : cudf_velox::OperatorAdapter("EmptyReplacement"),
        keepOperator_{keepOperator},
        producesGpuOutput_{producesGpuOutput} {}

  bool canHandle(const exec::Operator* op) const override {
    return dynamic_cast<const exec::FilterProject*>(op) != nullptr;
  }

  bool canRunOnGPU(
      const exec::Operator* /*op*/,
      const core::PlanNodePtr& /*planNode*/,
      exec::DriverCtx* /*ctx*/) const override {
    return true;
  }

  bool acceptsGpuInput() const override {
    return false;
  }

  bool producesGpuOutput() const override {
    return producesGpuOutput_;
  }

  bool keepOperator() const override {
    return keepOperator_;
  }

  std::vector<std::unique_ptr<exec::Operator>> createReplacements(
      const exec::Operator* /*op*/,
      const core::PlanNodePtr& /*planNode*/,
      exec::DriverCtx* /*ctx*/,
      int32_t /*operatorId*/) const override {
    return {};
  }

 private:
  const bool keepOperator_;
  const bool producesGpuOutput_;
};

// Keeps FilterProject and appends a GPU round trip. The standard conversion
// suffixes preserve plan-node stat attribution.
class AppendingAdapter : public cudf_velox::OperatorAdapter {
 public:
  AppendingAdapter() : cudf_velox::OperatorAdapter("Appending") {}

  bool canHandle(const exec::Operator* op) const override {
    return dynamic_cast<const exec::FilterProject*>(op) != nullptr;
  }

  bool canRunOnGPU(
      const exec::Operator* /*op*/,
      const core::PlanNodePtr& /*planNode*/,
      exec::DriverCtx* /*ctx*/) const override {
    return true;
  }

  bool acceptsGpuInput() const override {
    return false;
  }

  bool producesGpuOutput() const override {
    return false;
  }

  bool keepOperator() const override {
    return true;
  }

  std::vector<std::unique_ptr<exec::Operator>> createReplacements(
      const exec::Operator* /*op*/,
      const core::PlanNodePtr& planNode,
      exec::DriverCtx* ctx,
      int32_t operatorId) const override {
    std::vector<std::unique_ptr<exec::Operator>> appended;
    appended.push_back(
        std::make_unique<cudf_velox::CudfFromVelox>(
            operatorId,
            planNode->outputType(),
            ctx,
            planNode->id() + "-from-velox"));
    appended.push_back(
        std::make_unique<cudf_velox::CudfToVelox>(
            operatorId,
            planNode->outputType(),
            ctx,
            planNode->id() + "-to-velox"));
    return appended;
  }
};
// Declines FilterProject; createReplacements() must not be called.
class DecliningAdapter : public cudf_velox::OperatorAdapter {
 public:
  DecliningAdapter() : cudf_velox::OperatorAdapter("Declining") {}

  bool canHandle(const exec::Operator* op) const override {
    return dynamic_cast<const exec::FilterProject*>(op) != nullptr;
  }

  bool canRunOnGPU(
      const exec::Operator* /*op*/,
      const core::PlanNodePtr& /*planNode*/,
      exec::DriverCtx* /*ctx*/) const override {
    return false;
  }

  bool acceptsGpuInput() const override {
    return false;
  }

  bool producesGpuOutput() const override {
    return false;
  }

  bool keepOperator() const override {
    return false;
  }

  std::vector<std::unique_ptr<exec::Operator>> createReplacements(
      const exec::Operator* /*op*/,
      const core::PlanNodePtr& /*planNode*/,
      exec::DriverCtx* /*ctx*/,
      int32_t /*operatorId*/) const override {
    VELOX_FAIL(
        "createReplacements() must not be called for a declined operator");
  }
};

// Accepts FilterProject but declares a key with custom comparison, so the
// driver adapter must keep the operator on CPU.
class CustomComparisonKeyAdapter : public cudf_velox::OperatorAdapter {
 public:
  CustomComparisonKeyAdapter()
      : cudf_velox::OperatorAdapter("CustomComparisonKey") {}

  bool canHandle(const exec::Operator* op) const override {
    return dynamic_cast<const exec::FilterProject*>(op) != nullptr;
  }

  bool canRunOnGPU(
      const exec::Operator* /*op*/,
      const core::PlanNodePtr& /*planNode*/,
      exec::DriverCtx* /*ctx*/) const override {
    return true;
  }

  bool acceptsGpuInput() const override {
    return true;
  }

  bool producesGpuOutput() const override {
    return true;
  }

  std::vector<core::TypedExprPtr> comparisonKeys(
      const core::PlanNodePtr& /*planNode*/) const override {
    return {std::make_shared<core::FieldAccessTypedExpr>(
        facebook::velox::test::BIGINT_TYPE_WITH_CUSTOM_COMPARISON(), "c0")};
  }

  std::vector<std::unique_ptr<exec::Operator>> createReplacements(
      const exec::Operator* /*op*/,
      const core::PlanNodePtr& /*planNode*/,
      exec::DriverCtx* /*ctx*/,
      int32_t /*operatorId*/) const override {
    VELOX_FAIL(
        "createReplacements() must not be called for a custom comparison key");
  }
};
} // namespace

TEST_F(AdapterOperatorTest, adapterStatsMergedIntoPlanNode) {
  auto data =
      makeNamedRowVector("c0", makeFlatVector<int32_t>({1, 2, 3, 4, 5}));

  core::PlanNodeId projNodeId;
  auto plan = PlanBuilder()
                  .values({data})
                  .project({"c0 * 2 as x"})
                  .capturePlanNodeId(projNodeId)
                  .planNode();

  std::shared_ptr<exec::Task> task;
  AssertQueryBuilder(plan).copyResults(pool(), task);

  auto stats = toPlanStats(task->taskStats());
  auto& projStats = stats.at(projNodeId);

  EXPECT_TRUE(projStats.isMultiOperatorTypeNode());
  EXPECT_TRUE(projStats.operatorStats.count("CudfToVelox"));
}

// An empty replacement is an adapter error, not CPU fallback.
TEST_F(AdapterOperatorTest, emptyReplacementIsRejectedWithoutFallback) {
  registerAdapterFirst(
      std::make_unique<EmptyReplacementAdapter>(/*keepOperator=*/false));

  auto data =
      makeNamedRowVector("c0", makeFlatVector<int32_t>({1, 2, 3, 4, 5}));
  auto plan = PlanBuilder().values({data}).project({"c0 * 2 as x"}).planNode();

  std::shared_ptr<exec::Task> task;
  VELOX_ASSERT_THROW(
      AssertQueryBuilder(plan).copyResults(pool(), task),
      "Adapter replaced an operator with nothing");
}

// Empty additions are valid when the original operator is kept.
TEST_F(AdapterOperatorTest, keptOperatorNeedsNoAppendedOperators) {
  registerAdapterFirst(
      std::make_unique<EmptyReplacementAdapter>(/*keepOperator=*/true));

  auto data =
      makeNamedRowVector("c0", makeFlatVector<int32_t>({1, 2, 3, 4, 5}));
  auto plan = PlanBuilder().values({data}).project({"c0 * 2 as x"}).planNode();

  std::shared_ptr<exec::Task> task;
  auto results = AssertQueryBuilder(plan).copyResults(pool(), task);
  EXPECT_EQ(results->size(), 5);
}

// Reject before CudfToVelox can make an empty replacement appear non-empty.
TEST_F(
    AdapterOperatorTest,
    emptyReplacementIsRejectedDespiteConversionOperator) {
  registerAdapterFirst(
      std::make_unique<EmptyReplacementAdapter>(
          /*keepOperator=*/false, /*producesGpuOutput=*/true));

  auto data =
      makeNamedRowVector("c0", makeFlatVector<int32_t>({1, 2, 3, 4, 5}));
  auto plan = PlanBuilder().values({data}).project({"c0 * 2 as x"}).planNode();

  std::shared_ptr<exec::Task> task;
  VELOX_ASSERT_THROW(
      AssertQueryBuilder(plan).copyResults(pool(), task),
      "Adapter replaced an operator with nothing");
}

// Adapter errors are rejected even when CPU fallback is enabled.
TEST_F(AdapterOperatorTest, emptyReplacementIsRejectedWithCpuFallbackEnabled) {
  enableCpuFallback();
  registerAdapterFirst(
      std::make_unique<EmptyReplacementAdapter>(
          /*keepOperator=*/false, /*producesGpuOutput=*/true));

  auto data =
      makeNamedRowVector("c0", makeFlatVector<int32_t>({1, 2, 3, 4, 5}));
  auto plan = PlanBuilder().values({data}).project({"c0 * 2 as x"}).planNode();

  std::shared_ptr<exec::Task> task;
  VELOX_ASSERT_THROW(
      AssertQueryBuilder(plan).copyResults(pool(), task),
      "Adapter replaced an operator with nothing");
}

// A declined GPU path requires CPU fallback.
TEST_F(AdapterOperatorTest, declinedOperatorIsRejectedWithoutFallback) {
  registerAdapterFirst(std::make_unique<DecliningAdapter>());

  auto data =
      makeNamedRowVector("c0", makeFlatVector<int32_t>({1, 2, 3, 4, 5}));
  auto plan = PlanBuilder().values({data}).project({"c0 * 2 as x"}).planNode();

  std::shared_ptr<exec::Task> task;
  VELOX_ASSERT_THROW(
      AssertQueryBuilder(plan).copyResults(pool(), task),
      "Replacement with cuDF operator failed: declined by adapter Declining");
}

// Verify that fallback keeps FilterProject on CPU.
TEST_F(AdapterOperatorTest, declinedOperatorRunsOnCpuWithFallback) {
  enableCpuFallback();
  registerAdapterFirst(std::make_unique<DecliningAdapter>());

  auto data =
      makeNamedRowVector("c0", makeFlatVector<int32_t>({1, 2, 3, 4, 5}));
  core::PlanNodeId projNodeId;
  auto plan = PlanBuilder()
                  .values({data})
                  .project({"c0 * 2 as x"})
                  .capturePlanNodeId(projNodeId)
                  .planNode();

  std::shared_ptr<exec::Task> task;
  auto results = AssertQueryBuilder(plan).copyResults(pool(), task);
  facebook::velox::test::assertEqualVectors(
      makeNamedRowVector("x", makeFlatVector<int64_t>({2, 4, 6, 8, 10})),
      results);

  auto stats = toPlanStats(task->taskStats());
  auto& projStats = stats.at(projNodeId);
  EXPECT_EQ(projStats.operatorStats.count("FilterProject"), 1);
  EXPECT_EQ(projStats.operatorStats.count("CudfFilterProject"), 0);
}

// Exercises appending after a kept operator and operator-ID renumbering.
TEST_F(AdapterOperatorTest, keptOperatorGetsAppendedOperators) {
  registerAdapterFirst(std::make_unique<AppendingAdapter>());

  auto data =
      makeNamedRowVector("c0", makeFlatVector<int32_t>({1, 2, 3, 4, 5}));
  core::PlanNodeId projNodeId;
  auto plan = PlanBuilder()
                  .values({data})
                  .project({"c0 * 2 as x"})
                  .capturePlanNodeId(projNodeId)
                  .planNode();

  std::shared_ptr<exec::Task> task;
  auto results = AssertQueryBuilder(plan).copyResults(pool(), task);

  facebook::velox::test::assertEqualVectors(
      makeNamedRowVector("x", makeFlatVector<int64_t>({2, 4, 6, 8, 10})),
      results);

  // All three operators must report under the original plan node.
  auto stats = toPlanStats(task->taskStats());
  auto& projStats = stats.at(projNodeId);
  EXPECT_TRUE(projStats.isMultiOperatorTypeNode());
  EXPECT_EQ(projStats.operatorStats.count("FilterProject"), 1);
  EXPECT_EQ(projStats.operatorStats.count("CudfFromVelox"), 1);
  EXPECT_EQ(projStats.operatorStats.count("CudfToVelox"), 1);
}

TEST_F(AdapterOperatorTest, fromVeloxRejectsDeviceInput) {
  // Values is classified as a CPU operator, so compile() places CudfFromVelox
  // after it. A device-resident batch arriving there means the upstream
  // operator was misclassified.
  auto uploadToDevice = [this](const RowVectorPtr& input) -> RowVectorPtr {
    auto stream = cudf::get_default_stream();
    auto table = cudf_velox::with_arrow::toCudfTable(
        input, pool(), stream, cudf::get_current_device_resource_ref());
    const auto numRows = table->num_rows();
    return std::make_shared<cudf_velox::CudfVector>(
        pool(), asRowType(input->type()), numRows, std::move(table), stream);
  };
  auto deviceBatch = uploadToDevice(
      makeNamedRowVector("c0", makeFlatVector<int64_t>({1, 2, 3})));
  auto plan =
      PlanBuilder().values({deviceBatch}).project({"c0 + 1 as x"}).planNode();
  VELOX_ASSERT_THROW(
      AssertQueryBuilder(plan).copyResults(pool()),
      "CudfFromVelox received a device-resident CudfVector");

  // The check applies to every input, not only the first one.
  auto hostBatch = makeNamedRowVector("c0", makeFlatVector<int64_t>({4, 5, 6}));
  plan = PlanBuilder()
             .values({hostBatch, deviceBatch})
             .project({"c0 + 1 as x"})
             .planNode();
  VELOX_ASSERT_THROW(
      AssertQueryBuilder(plan).copyResults(pool()),
      "CudfFromVelox received a device-resident CudfVector");
}

// A declared key with custom comparison keeps the operator on CPU.
TEST_F(AdapterOperatorTest, customComparisonKeyIsRejectedWithoutFallback) {
  registerAdapterFirst(std::make_unique<CustomComparisonKeyAdapter>());

  auto data =
      makeNamedRowVector("c0", makeFlatVector<int64_t>({1, 2, 3, 4, 5}));
  auto plan = PlanBuilder().values({data}).project({"c0 * 2 as x"}).planNode();

  VELOX_ASSERT_THROW(
      AssertQueryBuilder(plan).copyResults(pool()),
      "Replacement with cuDF operator failed: keys need custom comparison: "
      "\"c0\" of type BIGINT TYPE WITH CUSTOM COMPARISON");
}

TEST_F(AdapterOperatorTest, customComparisonKeyRunsOnCpuWithFallback) {
  enableCpuFallback();
  registerAdapterFirst(std::make_unique<CustomComparisonKeyAdapter>());

  auto data =
      makeNamedRowVector("c0", makeFlatVector<int64_t>({1, 2, 3, 4, 5}));
  core::PlanNodeId beforeId;
  core::PlanNodeId projNodeId;
  core::PlanNodeId afterId;
  auto plan = PlanBuilder()
                  .values({data})
                  .orderBy({"c0"}, false)
                  .capturePlanNodeId(beforeId)
                  .project({"c0 * 2 as x"})
                  .capturePlanNodeId(projNodeId)
                  .orderBy({"x"}, false)
                  .capturePlanNodeId(afterId)
                  .planNode();

  std::shared_ptr<exec::Task> task;
  auto results = AssertQueryBuilder(plan).copyResults(pool(), task);
  facebook::velox::test::assertEqualVectors(
      makeNamedRowVector("x", makeFlatVector<int64_t>({2, 4, 6, 8, 10})),
      results);

  auto stats = toPlanStats(task->taskStats());
  auto& projStats = stats.at(projNodeId);
  EXPECT_EQ(projStats.operatorStats.count("FilterProject"), 1);
  EXPECT_EQ(projStats.operatorStats.count("CudfFilterProject"), 0);
  EXPECT_EQ(projStats.operatorStats.count("CudfFromVelox"), 0);
  EXPECT_EQ(projStats.operatorStats.count("CudfToVelox"), 0);
  // The GPU operators on either side convert to and from the CPU operator.
  EXPECT_EQ(stats.at(beforeId).operatorStats.count("CudfToVelox"), 1);
  EXPECT_EQ(stats.at(afterId).operatorStats.count("CudfFromVelox"), 1);
}

TEST_F(AdapterOperatorTest, keyedAdaptersDeclareComparisonKeys) {
  const auto customType =
      facebook::velox::test::BIGINT_TYPE_WITH_CUSTOM_COMPARISON();
  // Returns plans that each have 'keyType' in exactly one key list and BIGINT
  // elsewhere, with the names of the adapters that declare that list. Each row
  // also has a custom comparison column that no key reads.
  const auto makePlans = [&](const TypePtr& keyType) {
    auto idGenerator = std::make_shared<core::PlanNodeIdGenerator>();
    const auto source = [&](const std::string& prefix) {
      return PlanBuilder(idGenerator)
          .values({BaseVector::create<RowVector>(
              ROW({prefix + "k", prefix + "v", prefix + "p"},
                  {keyType, BIGINT(), customType}),
              0,
              pool())});
    };
    const auto build = source("u_").planNode();
    return std::vector<std::pair<std::vector<std::string>, core::PlanNodePtr>>{
        {{"Aggregation"}, source("").singleAggregation({"k"}, {}).planNode()},
        {{"HashJoinBuild", "HashJoinProbe"},
         source("").hashJoin({"k"}, {"u_k"}, build, "", {"v"}).planNode()},
        {{"HashJoinBuild", "HashJoinProbe"},
         source("")
             .hashJoin({"v"}, {"u_v"}, build, "k = u_k", {"v"})
             .planNode()},
        {{"NestedLoopJoinBuild", "NestedLoopJoinProbe"},
         source("").nestedLoopJoin(build, "k = u_k", {"v"}).planNode()},
        {{"OrderBy"}, source("").orderBy({"k"}, false).planNode()},
        {{"TopN"}, source("").topN({"k"}, 1, false).planNode()},
        {{"TopNRowNumber"},
         source("").topNRowNumber({"k"}, {"v"}, 1, true).planNode()},
        {{"TopNRowNumber"},
         source("").topNRowNumber({"v"}, {"k"}, 1, true).planNode()},
        {{"MarkDistinct"}, source("").markDistinct("m", {"k"}).planNode()},
        {{"CallbackSink", "LocalMerge"},
         source("").localMerge({"k"}).planNode()},
        {{"Window"},
         source("")
             .window({"count(v) over (partition by k order by v)"})
             .planNode()},
        {{"Window"},
         source("")
             .window({"count(v) over (partition by v order by k)"})
             .planNode()},
    };
  };

  std::unordered_map<std::string, const cudf_velox::OperatorAdapter*> adapters;
  for (const auto& adapter :
       cudf_velox::OperatorAdapterRegistry::getInstance().getAdapters()) {
    adapters.emplace(adapter->name(), adapter.get());
  }
  const auto queryCtx = core::QueryCtx::create();
  for (const auto& [keyType, expected] : std::vector<std::pair<TypePtr, bool>>{
           {customType, true}, {ROW({customType}), true}, {BIGINT(), false}}) {
    for (const auto& [adapterNames, plan] : makePlans(keyType)) {
      for (const auto& name : adapterNames) {
        SCOPED_TRACE(fmt::format("{}: {}", name, plan->toString(true, false)));
        const auto key = adapters.at(name)->findCustomComparisonKey(
            plan, queryCtx.get(), pool());
        if (!expected) {
          EXPECT_EQ(key, nullptr);
          continue;
        }
        ASSERT_TRUE(key && key->isFieldAccessKind());
        EXPECT_EQ(key->asUnchecked<core::FieldAccessTypedExpr>()->name(), "k");
      }
    }
  }
}
