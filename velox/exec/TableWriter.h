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

#include <folly/stop_watch.h>

#include "velox/core/PlanNode.h"
#include "velox/core/TableWriteTraits.h"
#include "velox/exec/ColumnStatsCollector.h"
#include "velox/exec/MemoryReclaimer.h"
#include "velox/exec/Operator.h"
#include "velox/vector/DecodedVector.h"
#include "velox/vector/SelectivityVector.h"

namespace facebook::velox::exec {

class TableWriter : public Operator {
 public:
  TableWriter(
      int32_t operatorId,
      DriverCtx* driverCtx,
      const core::TableWriteNodePtr& tableWriteNode);

  BlockingReason isBlocked(ContinueFuture* future) override;

  void initialize() override;

  void addInput(RowVectorPtr input) override;

  void noMoreInput() override;

  virtual bool needsInput() const override {
    return true;
  }

  void close() override;

  RowVectorPtr getOutput() override;

  /// Closes the files written so far and outputs their fragments, then
  /// continues with new files, so that each barrier ends a set of files.
  bool startDrain() override;

  bool isFinished() override {
    return finished_;
  }

  /// NOTE: we don't reclaim memory from table write operator directly but from
  /// its paired connector pool which reclaims memory from the file writers
  /// created inside the connector.
  bool canReclaim() const override {
    return false;
  }

  OperatorStats stats(bool clear) override {
    auto stats = Operator::stats(clear);
    // NOTE: file writers allocates memory through 'connectorPool_', not from
    // the table writer operator pool. So we report the memory usage from
    // 'connectorPool_'.
    stats.memoryStats = MemoryStats::memStatsFromPool(connectorPool_);

    if (dataSink_ != nullptr) [[likely]] {
      const auto connectorStats = dataSink_->runtimeStats();
      for (const auto& [name, counter] : connectorStats) {
        stats.runtimeStats[name] = RuntimeMetric(counter.value, counter.unit);
      }
    }

    return stats;
  }

 private:
  // The memory reclaimer customized for connector which interface with the
  // memory arbitrator to reclaim memory from the file writers created within
  // the connector.
  class ConnectorReclaimer : public exec::ParallelMemoryReclaimer {
   public:
    static std::unique_ptr<memory::MemoryReclaimer> create(
        const std::optional<common::SpillConfig>& spillConfig,
        DriverCtx* driverCtx,
        Operator* op);

    void enterArbitration() override {}

    void leaveArbitration() noexcept override {}

    bool reclaimableBytes(
        const memory::MemoryPool& pool,
        uint64_t& reclaimableBytes) const override;

    uint64_t reclaim(
        memory::MemoryPool* pool,
        uint64_t targetBytes,
        uint64_t maxWaitMs,
        memory::MemoryReclaimer::Stats& stats) override;

    void abort(memory::MemoryPool* pool, const std::exception_ptr& /* error */)
        override {}

    std::shared_ptr<Driver> ensureDriver() const {
      return driver_.lock();
    }

   private:
    ConnectorReclaimer(
        const std::optional<common::SpillConfig>& spillConfig,
        const std::shared_ptr<Driver>& driver,
        Operator* op)
        : ParallelMemoryReclaimer(
              spillConfig.has_value() ? spillConfig.value().executor : nullptr,
              0),
          canReclaim_(spillConfig.has_value()),
          driver_(driver),
          op_(op) {}

    const bool canReclaim_{false};
    const std::weak_ptr<Driver> driver_;
    Operator* const op_;
  };

  // Finishes and closes the data sink at a barrier, returns its fragments as
  // a non-final output page, and opens a new data sink for the rows after the
  // barrier. Calls finishDrain() when there is nothing more to output.
  RowVectorPtr getDrainOutput();

  // Returns the output page with the written row count and 'fragments'.
  RowVectorPtr makeOutput(
      const std::vector<std::string>& fragments,
      bool lastOutput);

  void createDataSink();

  bool finishDataSink();

  std::vector<std::string> closeDataSink();

  void abortDataSink();

  void updateStats(const connector::DataSink::Stats& stats);

  // Sets type mappings in `inputMapping_`, `mappedInputType_`, and
  // `mappedOutputType_`.
  void setTypeMappings(const core::TableWriteNodePtr& tableWriteNode);

  // Fills 'notNullChannels_'. Must run after setTypeMappings(), which fills
  // 'inputMapping_'.
  void setNotNullChannels(const core::TableWriteNodePtr& tableWriteNode);

  // Throws a user error if 'input' has a null in a NOT NULL column.
  void checkNotNullConstraints(const RowVectorPtr& input);

  std::string createTableCommitContext(bool lastOutput);

  void setConnectorMemoryReclaimer();

  const DriverCtx* const driverCtx_;
  memory::MemoryPool* const connectorPool_;
  const connector::ConnectorInsertTableHandlePtr insertTableHandle_;
  const connector::CommitStrategy commitStrategy_;
  // Started at the writer operator creation. This is used to record the
  // running wall time of a writer operator. This can help to detect the slow
  // scaled writer scheduling in Prestissimo.
  const folly::stop_watch<std::chrono::nanoseconds> creationWatch_;

  std::unique_ptr<ColumnStatsCollector> statsCollector_;
  std::shared_ptr<connector::Connector> connector_;
  std::shared_ptr<connector::ConnectorQueryCtx> connectorQueryCtx_;
  std::unique_ptr<connector::DataSink> dataSink_;

  // Contains the mappings between input and output columns.
  std::vector<column_index_t> inputMapping_;

  // Input channels of the NOT NULL columns, each with the target column name
  // to report in the error.
  std::vector<std::pair<column_index_t, std::string>> notNullChannels_;

  // Reused across addInput() calls to avoid reallocating per batch.
  SelectivityVector notNullRows_;
  DecodedVector notNullDecodedVector_;

  // Stores the mapped input and output types. Note that input types must have
  // the same types as the types receing in addInput(), but they may be in a
  // different order. Output type may have different types to allow the writer
  // to convert them (for example, when writing structs as flap maps).
  std::shared_ptr<const RowType> mappedInputType_;
  std::shared_ptr<const RowType> mappedOutputType_;

  // The blocking future might be set when finish data sink.
  ContinueFuture blockingFuture_{ContinueFuture::makeEmpty()};
  BlockingReason blockingReason_{BlockingReason::kNotBlocked};

  bool finished_{false};
  bool closed_{false};
  // Rows written since the last output page.
  int64_t numWrittenRows_{0};
  // Bytes written by the data sinks closed at barriers.
  uint64_t closedSinksWrittenBytes_{0};
};

// TODO: TableWriteTraits got moved to velox/core as it pertains to plan
// metadata, not execution. Maintaining the alias here in order not to break
// backward compatibility.
using core::TableWriteTraits;

} // namespace facebook::velox::exec
