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

#include "velox/exec/AggregateInfo.h"
#include "velox/exec/Aggregate.h"
#include "velox/exec/AggregateFunctionRegistry.h"
#include "velox/exec/Operator.h"
#include "velox/expression/Expr.h"

namespace facebook::velox::exec {

namespace {
std::vector<core::LambdaTypedExprPtr> extractLambdaInputs(
    const core::AggregationNode::Aggregate& aggregate) {
  std::vector<core::LambdaTypedExprPtr> lambdas;
  for (const auto& arg : aggregate.call->inputs()) {
    if (auto lambda =
            std::dynamic_pointer_cast<const core::LambdaTypedExpr>(arg)) {
      lambdas.push_back(lambda);
    }
  }

  return lambdas;
}
} // namespace

// static
AggregateInfo AggregateInfo::withInputs(
    const core::AggregationNode::Aggregate& aggregate,
    const RowTypePtr& inputType,
    memory::MemoryPool* pool) {
  AggregateInfo info;
  auto& channels = info.inputs;
  auto& constants = info.constantInputs;
  for (const auto& arg : aggregate.call->inputs()) {
    if (arg->isFieldAccessKind()) {
      channels.push_back(inputType->getChildIdx(
          arg->asUnchecked<core::FieldAccessTypedExpr>()->name()));
      constants.push_back(nullptr);
    } else if (arg->isConstantKind()) {
      channels.push_back(kConstantChannel);
      constants.push_back(
          arg->asUnchecked<core::ConstantTypedExpr>()->toConstantVector(pool));
    } else if (arg->isLambdaKind()) {
      const auto* lambda = arg->asUnchecked<core::LambdaTypedExpr>();
      for (const auto& name : lambda->signature()->names()) {
        if (auto captureIndex = inputType->getChildIdxIfExists(name)) {
          channels.push_back(captureIndex.value());
          constants.push_back(nullptr);
        }
      }
    } else {
      VELOX_FAIL(
          "Expression must be field access, constant, or lambda: {}",
          arg->toString());
    }
  }
  return info;
}

std::vector<AggregateInfo> toAggregateInfo(
    const core::AggregationNode& aggregationNode,
    const OperatorCtx& operatorCtx,
    uint32_t numKeys,
    std::shared_ptr<core::ExpressionEvaluator>& expressionEvaluator,
    bool isStreaming) {
  const auto numAggregates = aggregationNode.aggregates().size();
  std::vector<AggregateInfo> aggregates;
  aggregates.reserve(numAggregates);

  const auto& inputType = aggregationNode.sources()[0]->outputType();
  const auto& outputType = aggregationNode.outputType();
  const auto step = aggregationNode.step();

  for (auto i = 0; i < numAggregates; i++) {
    const auto& aggregate = aggregationNode.aggregates()[i];
    auto info =
        AggregateInfo::withInputs(aggregate, inputType, operatorCtx.pool());
    const auto& name = aggregate.call->name();

    info.intermediateType =
        resolveIntermediateType(name, aggregate.rawInputTypes);

    // Setup aggregation mask: convert the Variable Reference name to the
    // channel (projection) index, if there is a mask.
    if (const auto& mask = aggregate.mask) {
      info.mask = inputType->asRow().getChildIdx(mask->name());
    } else {
      info.mask = std::nullopt;
    }

    auto index = numKeys + i;
    const auto& aggResultType = outputType->childAt(index);
    info.function = Aggregate::create(
        name,
        isPartialOutput(step) ? core::AggregationNode::Step::kPartial
                              : core::AggregationNode::Step::kSingle,
        aggregate.rawInputTypes,
        aggResultType,
        operatorCtx.driverCtx()->queryConfig(),
        // Steps that merge intermediate results have no raw arguments.
        isRawInput(step) ? info.constantInputs : std::vector<VectorPtr>{});

    auto lambdas = extractLambdaInputs(aggregate);
    if (!lambdas.empty()) {
      if (expressionEvaluator == nullptr) {
        expressionEvaluator = std::make_shared<SimpleExpressionEvaluator>(
            operatorCtx.execCtx()->queryCtx(),
            operatorCtx.execCtx()->pool(),
            operatorCtx.execCtx()->driverUniqueId());
      }
      info.function->setLambdaExpressions(lambdas, expressionEvaluator);
    }

    // 1. Ignore duplicates property
    //    if aggregate function is not sensitive to duplicates.
    // 2. Ignore sorting properties
    //    if aggregate function is not sensitive to the order of inputs.
    auto* entry = getAggregateFunctionEntry(name);
    const auto& metadata = entry->metadata;
    info.distinct = !metadata.ignoreDuplicates && aggregate.distinct;
    if (metadata.orderSensitive) {
      // Sorting keys and orders.
      const auto numSortingKeys = aggregate.sortingKeys.size();
      VELOX_CHECK_EQ(numSortingKeys, aggregate.sortingOrders.size());
      info.sortingOrders = aggregate.sortingOrders;
      info.sortingKeys.reserve(numSortingKeys);
      for (const auto& key : aggregate.sortingKeys) {
        info.sortingKeys.push_back(exprToChannel(key.get(), inputType));
      }
    }

    info.output = index;
    aggregates.emplace_back(std::move(info));
  }
  return aggregates;
}

std::vector<std::optional<column_index_t>> extractMaskChannels(
    const std::vector<AggregateInfo>& aggregates) {
  std::vector<std::optional<column_index_t>> masks;
  masks.reserve(aggregates.size());
  for (const auto& aggregate : aggregates) {
    masks.push_back(aggregate.mask);
  }
  return masks;
}

} // namespace facebook::velox::exec
