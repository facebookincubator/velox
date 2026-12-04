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

#include "velox/core/PlanNode.h"
#include "velox/exec/Driver.h"
#include "velox/exec/Operator.h"

#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace facebook::velox::cudf_velox {

/// Base interface for operator adapters that handle GPU operator
/// replacement.
///
/// Each adapter is responsible for:
/// - Determining if it can handle a specific operator type
/// - Checking if the operator is supported for GPU execution
/// - Creating GPU replacement operators
/// - Providing metadata about GPU input/output capabilities
class OperatorAdapter {
 public:
  explicit OperatorAdapter(std::string name) : name_(std::move(name)) {}
  virtual ~OperatorAdapter() = default;

  /// Check if this adapter can handle the given operator type. Returns true
  /// if this adapter handles this operator type.
  virtual bool canHandle(const exec::Operator* op) const = 0;

  /// Returns whether the operator can use this adapter's GPU path.
  /// createReplacements() is called only when this returns true.
  /// keepOperator() independently determines whether the original remains.
  virtual bool canRunOnGPU(
      const exec::Operator* op,
      const core::PlanNodePtr& planNode,
      exec::DriverCtx* ctx) const = 0;

  /// Check if this operator accepts GPU input. Returns true if the operator
  /// can accept GPU vectors as input.
  virtual bool acceptsGpuInput() const = 0;

  /// Check if this operator produces GPU output. Returns true if the operator
  /// produces GPU vectors as output.
  virtual bool producesGpuOutput() const = 0;

  /// Returns the expressions whose values the operator hashes, compares, sorts
  /// or partitions by. The caller decides whether they can run on the GPU.
  virtual std::vector<core::TypedExprPtr> comparisonKeys(
      const core::PlanNodePtr& /*planNode*/) const {
    return {};
  }

  /// Returns the first of comparisonKeys(), or expression within them, whose
  /// type or nested type provides custom comparison, or nullptr if there is
  /// none. Keys are constant folded first, as the operators do before
  /// evaluating them.
  core::TypedExprPtr findCustomComparisonKey(
      const core::PlanNodePtr& planNode,
      core::QueryCtx* queryCtx,
      memory::MemoryPool* pool) const;

  /// Bundled GPU capability properties for an operator.
  struct Properties {
    bool canRunOnGPU = false;
    bool acceptsGpuInput = false;
    bool producesGpuOutput = false;
  };

  /// Query all GPU capability properties at once for the given operator.
  /// acceptsGpuInput and producesGpuOutput are AND-gated with canRunOnGPU.
  Properties properties(
      const exec::Operator* op,
      const core::PlanNodePtr& planNode,
      exec::DriverCtx* ctx) const {
    Properties props;
    props.canRunOnGPU = canRunOnGPU(op, planNode, ctx);
    props.acceptsGpuInput = props.canRunOnGPU && acceptsGpuInput();
    props.producesGpuOutput = props.canRunOnGPU && producesGpuOutput();
    return props;
  }

  /// Creates operators for a GPU-capable input. If keepOperator() is false,
  /// returns one or more operators that replace 'op'; returning none is an
  /// adapter error. Otherwise, returns operators to append after 'op'. The
  /// caller renumbers operator IDs, so 'operatorId' need not be unique.
  virtual std::vector<std::unique_ptr<exec::Operator>> createReplacements(
      const exec::Operator* op,
      const core::PlanNodePtr& planNode,
      exec::DriverCtx* ctx,
      int32_t operatorId) const = 0;

  /// Whether to keep 'op'. Operators returned by createReplacements() follow
  /// it when true and replace it when false.
  virtual bool keepOperator() const {
    return false;
  }

  /// Get the name of this adapter for debugging.
  const std::string& name() const {
    return name_;
  }

 private:
  const std::string name_;
};

/// Registry for operator adapters.
///
/// Manages the collection of operator adapters and provides lookup
/// functionality to find the appropriate adapter for a given operator.
class OperatorAdapterRegistry {
 public:
  /// Get the singleton instance of the registry.
  static OperatorAdapterRegistry& getInstance();

  /// Register an adapter with the registry.
  void registerAdapter(std::unique_ptr<OperatorAdapter> adapter);

  /// Inserts an adapter at highest lookup priority. Intended for tests that
  /// override a built-in adapter.
  void registerAdapterFront(std::unique_ptr<OperatorAdapter> adapter);

  /// Find an adapter that can handle the given operator. Returns a pointer
  /// to the adapter, or nullptr if none found.
  const OperatorAdapter* findAdapter(const exec::Operator* op) const;

  /// Get all registered adapters.
  const std::vector<std::unique_ptr<OperatorAdapter>>& getAdapters() const;

  /// Clear all registered adapters.
  void clear();

 private:
  OperatorAdapterRegistry() = default;
  std::vector<std::unique_ptr<OperatorAdapter>> adapters_;
};

/// Returns why the data source the connector creates for 'op' does not read
/// on the GPU, or std::nullopt if it is a cuDF data source. 'op' is the
/// TableScan of 'tableScanNode'. Asks the same question the connector asks,
/// with the ConnectorQueryCtx 'op' creates for it, so that the answer is the
/// connector's.
std::optional<std::string> tableScanCannotReadReason(
    const exec::Operator* op,
    const core::TableScanNode& tableScanNode);

/// Returns a reason if the cuDF connector declines 'op'/'planNode'
/// specifically because of TIMESTAMP reader precision or unrepresentable
/// TIMESTAMP filter bounds/constants, independent of other rejection reasons.
std::optional<std::string> tableScanTimestampFallbackReason(
    const exec::Operator* op,
    const core::PlanNodePtr& planNode);

/// Returns a reason to keep non-TableScan operators in the task on CPU if
/// 'root' contains any statically detectable source of TIMESTAMP values not
/// representable in the configured cudf.timestamp_unit.
std::optional<std::string> findTaskTimestampFallbackReason(
    const core::PlanNodePtr& root,
    core::QueryCtx* queryCtx);

/// Register all operator adapters.
///
/// This function should be called from registerCudf() to register all
/// operator adapters with the registry.
void registerAllOperatorAdapters();

} // namespace facebook::velox::cudf_velox
