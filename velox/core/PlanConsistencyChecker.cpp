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

#include "velox/core/PlanConsistencyChecker.h"
#include "velox/common/base/Exceptions.h"
#include "velox/core/FixedPointPlanNodes.h"

namespace facebook::velox::core {

namespace {

// Returns a message describing the plan node for exception context.
std::string planNodeMessage(VeloxException::Type /*exceptionType*/, void* arg) {
  auto* node = static_cast<const PlanNode*>(arg);
  return fmt::format("Plan node: {}", node->toString(/*detailed=*/true));
}

class Checker : public PlanNodeVisitor {
 public:
  // Records every id it visits in 'ids', which the checkers of a plan and of
  // the plans nested in it share.
  Checker(PlanNodeId rootId, folly::F14FastSet<PlanNodeId>& ids)
      : rootId_{std::move(rootId)}, ids_{ids} {}

  // Checks 'plan', a whole plan or one nested in a FixedPointNode.
  static void checkPlan(
      const PlanNodePtr& plan,
      folly::F14FastSet<PlanNodeId>& ids) {
    ExceptionContextSetter exceptionContext(
        {planNodeMessage, (void*)plan.get()});
    PlanNodeVisitorContext ctx;
    Checker checker{plan->id(), ids};
    checker.recordId(*plan);
    plan->accept(checker, ctx);
  }

  void visit(const AggregationNode& node, PlanNodeVisitorContext& ctx)
      const override {
    const auto& rowType = node.sources().at(0)->outputType();
    for (const auto& expr : node.groupingKeys()) {
      checkInputs(expr, rowType);
    }

    for (const auto& expr : node.preGroupedKeys()) {
      checkInputs(expr, rowType);
    }

    for (const auto& aggregate : node.aggregates()) {
      checkInputs(aggregate.call, rowType);

      for (const auto& expr : aggregate.sortingKeys) {
        checkInputs(expr, rowType);
      }

      if (aggregate.mask) {
        checkInputs(aggregate.mask, rowType);
      }
    }

    verifyOutputNames(node);

    visitSources(&node, ctx);
  }

  void visit(const ArrowStreamNode& node, PlanNodeVisitorContext& ctx)
      const override {
    visitSources(&node, ctx);
  }

  void visit(const AssignUniqueIdNode& node, PlanNodeVisitorContext& ctx)
      const override {
    visitSources(&node, ctx);
  }

  void visit(const EnforceSingleRowNode& node, PlanNodeVisitorContext& ctx)
      const override {
    visitSources(&node, ctx);
  }

  void visit(const ExchangeNode& node, PlanNodeVisitorContext& ctx)
      const override {
    visitSources(&node, ctx);
  }

  void visit(const ExpandNode& node, PlanNodeVisitorContext& ctx)
      const override {
    visitSources(&node, ctx);
  }

  void visit(const FilterNode& node, PlanNodeVisitorContext& ctx)
      const override {
    checkInputs(node.filter(), node.sources().at(0)->outputType());

    visitSources(&node, ctx);
  }

  void visit(const GroupIdNode& node, PlanNodeVisitorContext& ctx)
      const override {
    visitSources(&node, ctx);
  }

  void visit(const HashJoinNode& node, PlanNodeVisitorContext& ctx)
      const override {
    std::unordered_set<std::pair<std::string, std::string>> keyNames;
    for (auto i = 0; i < node.leftKeys().size(); ++i) {
      const auto& leftKey = node.leftKeys().at(i);
      const auto& rightKey = node.rightKeys().at(i);

      auto [_, inserted] = keyNames.insert({leftKey->name(), rightKey->name()});
      VELOX_USER_CHECK(
          inserted,
          "Duplicate join condition: \"{}\" = \"{}\"",
          leftKey->name(),
          rightKey->name());
    }

    if (node.filter()) {
      const auto& leftRowType = node.sources().at(0)->outputType();
      const auto& rightRowType = node.sources().at(1)->outputType();
      auto rowType = leftRowType->unionWith(rightRowType);
      checkInputs(node.filter(), rowType);
    }

    visitSources(&node, ctx);
  }

  void visit(const IndexLookupJoinNode& node, PlanNodeVisitorContext& ctx)
      const override {
    visitSources(&node, ctx);
  }

  void visit(const LimitNode& node, PlanNodeVisitorContext& ctx)
      const override {
    visitSources(&node, ctx);
  }

  void visit(const LocalMergeNode& node, PlanNodeVisitorContext& ctx)
      const override {
    visitSources(&node, ctx);
  }

  void visit(const LocalPartitionNode& node, PlanNodeVisitorContext& ctx)
      const override {
    visitSources(&node, ctx);
  }

  void visit(const MixedUnionNode& node, PlanNodeVisitorContext& ctx)
      const override {
    visitSources(&node, ctx);
  }

  void visit(const MarkDistinctNode& node, PlanNodeVisitorContext& ctx)
      const override {
    visitSources(&node, ctx);
  }

  void visit(const EnforceDistinctNode& node, PlanNodeVisitorContext& ctx)
      const override {
    visitSources(&node, ctx);
  }

  void visit(const MarkSortedNode& node, PlanNodeVisitorContext& ctx)
      const override {
    visitSources(&node, ctx);
  }

  void visit(const ObserveNode& node, PlanNodeVisitorContext& ctx)
      const override {
    visitSources(&node, ctx);
  }

  void visit(const MergeExchangeNode& node, PlanNodeVisitorContext& ctx)
      const override {
    visitSources(&node, ctx);
  }

  void visit(const MergeJoinNode& node, PlanNodeVisitorContext& ctx)
      const override {
    visitSources(&node, ctx);
  }

  void visit(const NestedLoopJoinNode& node, PlanNodeVisitorContext& ctx)
      const override {
    if (node.joinCondition() != nullptr) {
      const auto& leftRowType = node.sources().at(0)->outputType();
      const auto& rightRowType = node.sources().at(1)->outputType();
      auto rowType = leftRowType->unionWith(rightRowType);
      checkInputs(node.joinCondition(), rowType);
    }

    verifyOutputNames(node);

    visitSources(&node, ctx);
  }

  void visit(const SpatialJoinNode& node, PlanNodeVisitorContext& ctx)
      const override {
    visitSources(&node, ctx);
  }

  void visit(const VectorSearchJoinNode& node, PlanNodeVisitorContext& ctx)
      const override {
    visitSources(&node, ctx);
  }

  void visit(const OrderByNode& node, PlanNodeVisitorContext& ctx)
      const override {
    visitSources(&node, ctx);
  }

  void visit(const PartitionedOutputNode& node, PlanNodeVisitorContext& ctx)
      const override {
    visitSources(&node, ctx);
  }

  void visit(const ProjectNode& node, PlanNodeVisitorContext& ctx)
      const override {
    const auto& rowType = node.sources().at(0)->outputType();
    for (const auto& expr : node.projections()) {
      checkInputs(expr, rowType);
    }

    // The root ProjectNode may have empty or duplicate output names when used
    // to apply user-specified column aliases (e.g. SELECT 1 as x, 2 as x).
    if (node.id() != rootId_) {
      verifyOutputNames(node);
    }

    visitSources(&node, ctx);
  }

  void visit(const ParallelProjectNode& node, PlanNodeVisitorContext& ctx)
      const override {
    const auto& rowType = node.sources().at(0)->outputType();
    for (const auto& group : node.exprGroups()) {
      for (const auto& expr : group) {
        checkInputs(expr, rowType);
      }
    }

    verifyOutputNames(node);

    visitSources(&node, ctx);
  }

  void visit(const RowNumberNode& node, PlanNodeVisitorContext& ctx)
      const override {
    visitSources(&node, ctx);
  }

  void visit(const TableScanNode& node, PlanNodeVisitorContext& ctx)
      const override {
    verifyOutputNames(node);

    // Verify assignments match outputType 1:1.
    const auto& names = node.outputType()->names();
    VELOX_USER_CHECK_EQ(
        names.size(),
        node.assignments().size(),
        "Column assignments must match output type");

    for (const auto& name : names) {
      VELOX_USER_CHECK(
          node.assignments().contains(name),
          "Column assignment is missing for {}",
          name);
    }

    visitSources(&node, ctx);
  }

  void visit(const TableWriteNode& node, PlanNodeVisitorContext& ctx)
      const override {
    visitSources(&node, ctx);
  }

  void visit(const TableWriteMergeNode& node, PlanNodeVisitorContext& ctx)
      const override {
    visitSources(&node, ctx);
  }

  void visit(const TopNNode& node, PlanNodeVisitorContext& ctx) const override {
    visitSources(&node, ctx);
  }

  void visit(const TopNRowNumberNode& node, PlanNodeVisitorContext& ctx)
      const override {
    visitSources(&node, ctx);
  }

  void visit(const TraceScanNode& node, PlanNodeVisitorContext& ctx)
      const override {
    visitSources(&node, ctx);
  }

  void visit(const UnnestNode& node, PlanNodeVisitorContext& ctx)
      const override {
    visitSources(&node, ctx);
  }

  void visit(const ValuesNode& node, PlanNodeVisitorContext& ctx)
      const override {
    visitSources(&node, ctx);
  }

  void visit(const WindowNode& node, PlanNodeVisitorContext& ctx)
      const override {
    visitSources(&node, ctx);
  }

  void visit(const FixedPointNode& node, PlanNodeVisitorContext& ctx)
      const override {
    // A fixed point has no sources: it runs nested plans, each a plan of its
    // own.
    for (const auto& plan : node.nestedPlans()) {
      checkPlan(plan, ids_);
    }
  }

  void visit(const StateSourceNode& node, PlanNodeVisitorContext& ctx)
      const override {
    visitSources(&node, ctx);
  }

  void visit(const StateHashJoinNode& node, PlanNodeVisitorContext& ctx)
      const override {
    visitSources(&node, ctx);
  }

  void visit(const PlanNode& node, PlanNodeVisitorContext& ctx) const override {
    visitSources(&node, ctx);
  }

 private:
  void visitSources(const PlanNode* node, PlanNodeVisitorContext& ctx) const {
    for (auto& source : node->sources()) {
      ExceptionContextSetter exceptionContext(
          {planNodeMessage, (void*)source.get()});
      recordId(*source);
      source->accept(*this, ctx);
    }
  }

  void recordId(const PlanNode& node) const {
    VELOX_USER_CHECK(
        ids_.insert(node.id()).second, "Duplicate plan node id: {}", node.id());
  }

  // Verify that output column names are not empty and unique.
  static void verifyOutputNames(const PlanNode& node) {
    folly::F14FastSet<std::string_view> names;
    for (const auto& name : node.outputType()->names()) {
      VELOX_USER_CHECK(!name.empty(), "Output column name cannot be empty");
      VELOX_USER_CHECK(
          names.emplace(name).second, "Duplicate output column: {}", name);
    }
  }

  using TypedExprCache = folly::F14FastSet<const ITypedExpr*>;

  static void checkInputs(
      const core::TypedExprPtr& expr,
      const RowTypePtr& rowType) {
    TypedExprCache visited;
    checkInputs(expr, rowType, visited);
  }

  static void checkInputs(
      const core::TypedExprPtr& expr,
      const RowTypePtr& rowType,
      TypedExprCache& visited) {
    // A TypedExpr is a DAG: a shared subexpression is reached from many
    // parents. Check each node once, so a heavily-shared expression is
    // validated in linear rather than exponential time.
    if (!visited.insert(expr.get()).second) {
      return;
    }

    if (expr->isFieldAccessKind()) {
      auto fieldAccess = expr->asUnchecked<core::FieldAccessTypedExpr>();
      if (fieldAccess->isInputColumn()) {
        // Verify that field name points to an existing column in the input and
        // the type matches.
        const auto& name = fieldAccess->name();
        const auto& type = fieldAccess->type();
        const auto& expectedType = rowType->findChild(fieldAccess->name());
        VELOX_USER_CHECK(
            *type == *expectedType,
            "Wrong type of input column: {}, {} vs. {}",
            name,
            type->toString(),
            expectedType->toString());
      }
    }

    if (expr->isLambdaKind()) {
      const auto& lambda = expr->asUnchecked<core::LambdaTypedExpr>();
      checkInputs(
          lambda->body(), lambda->signature()->unionWith(rowType), visited);
    }

    for (const auto& input : expr->inputs()) {
      checkInputs(input, rowType, visited);
    }
  }

  // ID of the root node. Used to skip output name validation on the root
  // ProjectNode, which may have user-specified aliases that are empty or
  // duplicated.
  const PlanNodeId rootId_;

  folly::F14FastSet<PlanNodeId>& ids_;
};
} // namespace

void PlanConsistencyChecker::check(const core::PlanNodePtr& plan) {
  folly::F14FastSet<PlanNodeId> ids;
  Checker::checkPlan(plan, ids);
}
}; // namespace facebook::velox::core
