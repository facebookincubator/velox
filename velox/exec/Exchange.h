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

#include "velox/exec/InMemoryExchangeClient.h"
#include "velox/exec/Operator.h"
#include "velox/exec/OperatorType.h"
#include "velox/exec/SerializedPage.h"
#include "velox/serializers/PrestoSerializer.h"
#include "velox/serializers/RowSerializer.h"

namespace facebook::velox::exec {

struct RemoteConnectorSplit : public connector::ConnectorSplit {
  const std::string taskId;

  explicit RemoteConnectorSplit(const std::string& remoteTaskId)
      : ConnectorSplit(""), taskId(remoteTaskId) {}

  static std::shared_ptr<RemoteConnectorSplit> create(
      const folly::dynamic& obj);

  static void registerSerDe();

  folly::dynamic serialize() const override;

  std::string toString() const override {
    return fmt::format("Remote: {}", taskId);
  }
};

class ExchangeRowFilter;

class Exchange : public SourceOperator {
 public:
  /// Takes an InMemoryExchangeClient because this operator reads the client's
  /// queue directly. ExchangeTransportRegistry ensures that the operator
  /// receives the matching client type.
  Exchange(
      int32_t operatorId,
      DriverCtx* driverCtx,
      const std::shared_ptr<const core::ExchangeNode>& exchangeNode,
      std::shared_ptr<InMemoryExchangeClient> exchangeClient,
      std::string_view operatorType = OperatorType::kExchange);

  ~Exchange() override {
    close();
  }

  RowVectorPtr getOutput() override;

  void close() override;

  BlockingReason isBlocked(ContinueFuture* future) override;

  bool isFinished() override;

  /// Holds no rows across getOutput() calls once the client reports the
  /// barrier, so there is nothing to drain.
  bool startDrain() override {
    return false;
  }

 protected:
  virtual VectorSerde* getSerde();

  // When 'estimatedRowSize_' is unset, meaning we haven't materialized
  // and returned any output from this exchange operator, we return this
  // conservative number of output rows, to make sure memory does not grow too
  // much.
  static constexpr uint64_t kInitialOutputRows = 64;

  // Fetches splits from the task until there are no more splits or task returns
  // a future that will be complete when more splits arrive. Records split
  // stats and traces.
  void getSplits(ContinueFuture* future);

  // Fetches runtime stats from exchangeClient_ and replaces these in this
  // operator's stats.
  void recordExchangeClientStats();

  void recordInputStats(uint64_t rawInputBytes);

  RowVectorPtr getOutputFromColumnarPages(VectorSerde* serde);

  RowVectorPtr getOutputFromRowPages(VectorSerde* serde);

  // Rows [begin, end) of 'result_' deserialized from one page with a row
  // filter. Row 'begin' is row 'firstRowInPage' of the page.
  struct FilteredRange {
    vector_size_t begin;
    vector_size_t end;
    int64_t firstRowInPage;
    std::shared_ptr<const ExchangeRowFilter> filter;
  };

  // Returns 'result_' with the rows that the filters of 'ranges' drop removed,
  // or null if none is left.
  RowVectorPtr applyRowFilters(const std::vector<FilteredRange>& ranges);

  // Returns true while the driver drains the operators of its pipeline.
  bool driverDraining() const;

  // Returns the number of rows to fill the next output batch to.
  uint64_t targetNumRows() const;

  const uint64_t preferredOutputBatchBytes_;

  // From 'exchange_output_batch_rows'. When positive, the number of rows to
  // fill each output batch to, instead of a target derived from
  // 'preferredOutputBatchBytes_' and 'estimatedRowSize_'.
  const uint32_t outputBatchRows_;

  const std::string serdeKind_;

  const std::unique_ptr<VectorSerde::Options> serdeOptions_;

  // True if this operator takes splits from the Task, records split stats,
  // traces and exchange client stats, and reports the splits finished.
  const bool processSplits_;

  const int driverId_;

  bool noMoreSplits_ = false;

  std::shared_ptr<InMemoryExchangeClient> exchangeClient_;

  // A future received from Task::getSplitOrFuture(). It will be complete when
  // there are more splits available or no-more-splits signal has arrived.
  ContinueFuture splitFuture_{ContinueFuture::makeEmpty()};

  // Reusable result vector.
  RowVectorPtr result_;

  std::vector<std::unique_ptr<SerializedPageBase>> currentPages_;
  bool atEnd_{false};

  // True if the client has reported the barrier and the driver has not yet
  // been told to drain.
  bool drainPending_{false};

  // Memory holders for deserialization across 'getOutput' calls.
  // The merged pages for row serialization.
  std::unique_ptr<SerializedPageBase> mergedRowPage_;
  std::unique_ptr<RowIterator> rowIterator_;

  // Rows read so far from the page being deserialized.
  int64_t pageRowsRead_{0};
  // Row pages: filter of the page being read, which is then read by itself.
  std::shared_ptr<const ExchangeRowFilter> rowPageFilter_;
  // Row pages: true if 'mergedRowPage_' holds only the first page.
  bool singleRowPage_{false};

  // State for columnar page deserialization.
  // Index of the current page in 'currentPages_' being processed.
  size_t columnarPageIdx_{0};

  // Stream for deserialization used by both row and columnar.
  std::unique_ptr<ByteInputStream> inputStream_;

  // The estimated bytes per row of the output of this exchange operator
  // computed from the last processed output.
  std::optional<uint64_t> estimatedRowSize_;
};

} // namespace facebook::velox::exec
