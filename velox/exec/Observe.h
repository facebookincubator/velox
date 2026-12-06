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

#pragma once

#include "velox/exec/ColumnStatsCollector.h"
#include "velox/exec/Operator.h"

namespace facebook::velox::exec {

/// Passes the ObserveNode's output columns through and computes its aggregates
/// over the input. Hands the one row of partial aggregates to the task's
/// onObserved callback when its input ends, or from close() when the pipeline
/// stops early, such as under a LIMIT or after a failure: the callback's owner
/// knows whether the task failed and decides whether to keep its rows.
class Observe : public Operator {
 public:
  Observe(
      int32_t operatorId,
      DriverCtx* driverCtx,
      const std::shared_ptr<const core::ObserveNode>& planNode);

  void initialize() override;

  bool preservesOrder() const override {
    return true;
  }

  bool isFilter() const override {
    return true;
  }

  bool needsInput() const override {
    return !noMoreInput_ && input_ == nullptr;
  }

  void addInput(RowVectorPtr input) override;

  RowVectorPtr getOutput() override;

  BlockingReason isBlocked(ContinueFuture* /*future*/) override {
    return BlockingReason::kNotBlocked;
  }

  bool isFinished() override {
    return noMoreInput_ && input_ == nullptr;
  }

  void noMoreInput() override;

  void close() override;

 private:
  // Hands the partial aggregates to the task, at most once.
  void publish();

  // Computes the aggregates' partial state over the input.
  ColumnStatsCollector collector_;

  // Whether the partial aggregates were handed to the task.
  bool published_{false};
};

} // namespace facebook::velox::exec
