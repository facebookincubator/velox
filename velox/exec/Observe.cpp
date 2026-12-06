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

#include "velox/exec/Observe.h"
#include "velox/exec/OperatorType.h"
#include "velox/exec/Task.h"

namespace facebook::velox::exec {

Observe::Observe(
    int32_t operatorId,
    DriverCtx* driverCtx,
    const std::shared_ptr<const core::ObserveNode>& planNode)
    : Operator(
          driverCtx,
          planNode->outputType(),
          operatorId,
          planNode->id(),
          OperatorType::kObserve),
      collector_(
          core::ColumnStatsSpec(
              /*_groupingKeys=*/{},
              core::AggregationNode::Step::kPartial,
              planNode->aggregateNames(),
              planNode->aggregates()),
          planNode->sources()[0]->outputType(),
          &driverCtx->queryConfig(),
          pool(),
          &nonReclaimableSection_) {
  const auto& inputType = planNode->sources()[0]->outputType();
  const auto& outputType = planNode->outputType();
  for (auto i = 0; i < outputType->size(); ++i) {
    identityProjections_.emplace_back(
        inputType->getChildIdx(outputType->nameOf(i)), i);
  }
}

void Observe::initialize() {
  Operator::initialize();
  collector_.initialize();
}

void Observe::addInput(RowVectorPtr input) {
  collector_.addInput(input);
  input_ = std::move(input);
}

RowVectorPtr Observe::getOutput() {
  if (input_ == nullptr) {
    return nullptr;
  }
  auto output = fillOutput(input_->size(), /*mapping=*/nullptr);
  input_ = nullptr;
  return output;
}

void Observe::noMoreInput() {
  Operator::noMoreInput();
  publish();
}

void Observe::publish() {
  if (published_) {
    return;
  }
  published_ = true;
  collector_.noMoreInput();
  const auto partial = collector_.getOutput();
  VELOX_CHECK_NOT_NULL(partial);
  operatorCtx_->task()->publishObserved(planNodeId(), *partial);
}

void Observe::close() {
  if (!published_ && isInitialized()) {
    // The pipeline stopped before the input ended. Hand over what was seen;
    // after a failure the pool may refuse the allocation, and close() must not
    // throw, so the rows of this driver are then lost.
    try {
      publish();
    } catch (const std::exception& e) {
      LOG(WARNING) << "Observe dropped its partial aggregates: " << e.what();
    }
  }
  collector_.close();
  Operator::close();
}

} // namespace facebook::velox::exec
