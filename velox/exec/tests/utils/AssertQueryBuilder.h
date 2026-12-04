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

#include <folly/system/HardwareConcurrency.h>
#include "velox/exec/tests/utils/QueryAssertions.h"

namespace facebook::velox::exec::test {

class AssertQueryBuilder {
 public:
  AssertQueryBuilder(
      const core::PlanNodePtr& plan,
      DuckDbQueryRunner& duckDbQueryRunner);

  explicit AssertQueryBuilder(DuckDbQueryRunner& duckDbQueryRunner);

  explicit AssertQueryBuilder(const core::PlanNodePtr& plan);

  /// Set the plan.
  AssertQueryBuilder& plan(const core::PlanNodePtr& plan);

  /// Change requested number of drivers. Default is 1.
  AssertQueryBuilder& maxDrivers(int32_t maxDrivers);

  /// Change the query memory pool capacity. Default has no limit
  AssertQueryBuilder& maxQueryCapacity(int64_t maxCapacity);

  /// Change task's 'destination', the partition number assigned to the task.
  /// Default is 0.
  AssertQueryBuilder& destination(int32_t destination);

  /// Use serial execution mode to execute the Velox plan.
  /// Default is false.
  AssertQueryBuilder& serialExecution(bool serial);

  /// Use barrier task execution mode to execute the Velox plan.
  /// Default is false.
  AssertQueryBuilder& barrierExecution(bool barrier);

  /// Sets the per-task unique id used by AssignUniqueId operators. Default
  /// is 1. See core::PlanFragment::taskUniqueId.
  AssertQueryBuilder& taskUniqueId(int32_t taskUniqueId) {
    params_.taskUniqueId = taskUniqueId;
    return *this;
  }

  /// Sets a callback invoked with the Task after it is created but before it is
  /// started, allowing tests to tweak runtime task state.
  AssertQueryBuilder& beforeTaskStart(std::function<void(Task&)> callback) {
    params_.beforeTaskStart = std::move(callback);
    return *this;
  }

  /// Set configuration property. May be called multiple times to set multiple
  /// properties.
  AssertQueryBuilder& config(const std::string& key, const std::string& value);

  template <typename T>
  typename std::enable_if<std::is_arithmetic<T>::value, AssertQueryBuilder&>::
      type
      config(const std::string& key, const T& value) {
    if constexpr (std::is_same_v<T, bool>) {
      return config(key, std::string(value ? "true" : "false"));
    } else {
      return config(key, std::to_string(value));
    }
  }

  /// Set multiple configuration properties.
  AssertQueryBuilder& configs(
      const std::unordered_map<std::string, std::string>& values);

  /// Set connector-specific configuration session property. May be called
  /// multiple times to set multiple properties for one or multiple connectors.
  AssertQueryBuilder& connectorSessionProperty(
      const std::string& connectorId,
      const std::string& key,
      const std::string& value);

  AssertQueryBuilder& connectorSessionProperties(
      const std::unordered_map<
          std::string,
          std::unordered_map<std::string, std::string>>& properties);

  // Methods to add splits.

  /// Add a single split for the specified plan node.
  AssertQueryBuilder& split(const core::PlanNodeId& planNodeId, Split split);

  /// Add a single split to the only leaf plan node. Throws if there are
  /// multiple leaf nodes.
  AssertQueryBuilder& split(Split split);

  /// Add multiple splits for the specified plan node.
  AssertQueryBuilder& splits(
      const core::PlanNodeId& planNodeId,
      std::vector<Split> splits);

  /// Add multiple splits to the only leaf plan node. Throws if there are
  /// multiple leaf nodes.
  AssertQueryBuilder& splits(std::vector<Split> splits);

  /// Add a single connector split to the only leaf plan node. Throws if there
  /// are multiple leaf nodes.
  AssertQueryBuilder& split(
      const std::shared_ptr<connector::ConnectorSplit>& connectorSplit);

  /// Add a single connector split for the specified plan node.
  AssertQueryBuilder& split(
      const core::PlanNodeId& planNodeId,
      const std::shared_ptr<connector::ConnectorSplit>& connectorSplit);

  /// Add multiple connector splits for the specified plan node.
  AssertQueryBuilder& splits(
      const core::PlanNodeId& planNodeId,
      const std::vector<std::shared_ptr<connector::ConnectorSplit>>&
          connectorSplits);

  /// Add multiple connector splits to the only leaf plan node. Throws if there
  /// are multiple leaf nodes.
  AssertQueryBuilder& splits(
      const std::vector<std::shared_ptr<connector::ConnectorSplit>>&
          connectorSplits);

  /// Indicate that the splits should be added with sequence numbers to the task
  /// when the query runs.
  AssertQueryBuilder& addSplitWithSequence(bool addWithSequence);

  /// Options for running FixedPointNode loops.
  AssertQueryBuilder& fixedPointOptions(const FixedPointOptions* options) {
    params_.fixedPointOptions = options;
    return *this;
  }

  /// Receives the partial aggregates of each ObserveNode in the plan.
  AssertQueryBuilder& onObserved(Task::ObservedCallback callback) {
    params_.onObserved = std::move(callback);
    return *this;
  }

  /// Sets the QueryCtx.
  AssertQueryBuilder& queryCtx(const std::shared_ptr<core::QueryCtx>& ctx) {
    params_.queryCtx = ctx;
    return *this;
  }

  /// Set the maximum time to wait for task completion after all results have
  /// been consumed. Default is 5 seconds.
  AssertQueryBuilder& maxWaitMicros(uint64_t maxWaitMicros) {
    maxWaitMicros_ = maxWaitMicros;
    return *this;
  }

  /// Spilling directory, if not empty, then the task's spilling directory would
  /// be built from it.
  AssertQueryBuilder& spillDirectory(const std::string& dir) {
    params_.spillDirectory = dir;
    return *this;
  }

  /// Methods to configure the group execution mode.
  AssertQueryBuilder& executionStrategy(
      core::ExecutionStrategy executionStrategy) {
    params_.executionStrategy = executionStrategy;
    return *this;
  }

  AssertQueryBuilder& numSplitGroups(int numSplitGroups) {
    params_.numSplitGroups = numSplitGroups;
    return *this;
  }

  AssertQueryBuilder& numConcurrentSplitGroups(
      int32_t numConcurrentSplitGroups) {
    params_.numConcurrentSplitGroups = numConcurrentSplitGroups;
    return *this;
  }

  AssertQueryBuilder& groupedExecutionLeafNodeIds(
      const std::unordered_set<core::PlanNodeId>& groupedExecutionLeafNodeIds) {
    params_.groupedExecutionLeafNodeIds = groupedExecutionLeafNodeIds;
    return *this;
  }

  /// Methods to run the query and verify the results.

  /// Run the query and verify results against DuckDB. Requires
  /// duckDbQueryRunner to be provided in the constructor.
  TaskPtr assertResults(
      const std::string& duckDbSql,
      const std::optional<std::vector<uint32_t>>& sortingKeys = std::nullopt);

  /// Run the query and compare results with 'expected'.
  TaskPtr assertResults(const RowVectorPtr& expected);

  /// Run the query and compare results with 'expected'.
  TaskPtr assertResults(const std::vector<RowVectorPtr>& expected);

  /// Run the query and compare its single-row result with 'expected'.
  TaskPtr assertResults(std::initializer_list<Variant> expected);

  /// Run the query and compare its single-value result with 'expected'.
  template <typename T>
  TaskPtr assertSingleResult(T expected) {
    return assertResults({Variant(std::move(expected))});
  }

  /// Run the query and test that it returns no results (empty result set).
  TaskPtr assertEmptyResults();

  /// Run the query and ensure it returns batches of `expectedType`, and exactly
  /// `numRows`.
  TaskPtr assertTypeAndNumRows(
      const TypePtr& expectedType,
      vector_size_t expectedNumRows);

  /// Run the query and collect all results into a single vector.
  RowVectorPtr copyResults(memory::MemoryPool* pool);

  /// Similar to above method and also returns the task.
  RowVectorPtr copyResults(memory::MemoryPool* pool, TaskPtr& task);

  /// Runs a query that returns a single row with a single column and returns
  /// that value.
  Variant copySingleValue();

  /// Run the query and copy the result Vectors as their original batches.
  std::vector<RowVectorPtr> copyResultBatches(memory::MemoryPool* pool);

  /// Runs the query and returns its output batches as produced, without
  /// copying. The batches use the memory of 'task', so the caller must hold
  /// 'task' while using them.
  std::vector<RowVectorPtr> results(TaskPtr& task);

  /// Run the query and return the number of result rows.
  uint64_t countResults(TaskPtr& task);

  /// Run the query and return the number of result rows without requiring a
  /// task parameter.
  uint64_t countResults();

 private:
  std::pair<std::unique_ptr<TaskCursor>, std::vector<RowVectorPtr>>
  readCursor();

  // Creates a cursor for the query, applying configs and session properties.
  // 'copyResult' says whether the cursor copies each output batch into memory
  // of its own.
  std::unique_ptr<TaskCursor> createCursor(bool copyResult);

  // Runs the query of 'cursor', passing each output batch to 'onBatch' instead
  // of collecting the batches.
  void readCursor(
      TaskCursor& cursor,
      const std::function<void(const RowVectorPtr&)>& onBatch);

  static std::unique_ptr<folly::Executor> newExecutor() {
    return std::make_unique<folly::CPUThreadPoolExecutor>(
        folly::available_concurrency());
  }

  // Used by the created task as the default driver executor.
  std::unique_ptr<folly::Executor> executor_{newExecutor()};
  DuckDbQueryRunner* const duckDbQueryRunner_;
  CursorParameters params_;
  std::unordered_map<std::string, std::string> configs_;
  std::unordered_map<std::string, std::unordered_map<std::string, std::string>>
      connectorSessionProperties_;
  std::unordered_map<core::PlanNodeId, std::vector<Split>> splits_;
  bool addSplitWithSequence_{false};
  // The sequence Id to be used when addSplitWithSequence_ is true.
  int32_t sequenceId_{0};
  // Maximum time in microseconds to wait for task completion after all results
  // have been consumed.
  uint64_t maxWaitMicros_{5'000'000};
};

} // namespace facebook::velox::exec::test
