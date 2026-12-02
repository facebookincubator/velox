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

#include "velox/common/file/File.h"
#include "velox/common/io/IoStatistics.h"
#include "velox/common/time/Timer.h"
#include "velox/connectors/hive/FileHandle.h"
#include "velox/connectors/hive/HiveConnector.h"
#include "velox/connectors/hive/TableHandle.h"
#include "velox/dwio/common/ScanSpec.h"
#include "velox/dwio/common/Statistics.h"
#include "velox/exec/Task.h"
#include "velox/experimental/wave/exec/WaveOperator.h"

namespace facebook::velox::wave {

/// Parameters for a Wave Hive SplitReaderFactory.
struct SplitReaderParams {
  connector::hive::HiveTableHandlePtr hiveTableHandle;
  std::shared_ptr<common::ScanSpec> scanSpec;
  RowTypePtr readerOutputType;
  std::unordered_map<std::string, connector::hive::HiveColumnHandlePtr>*
      partitionKeys;
  FileHandleFactory* fileHandleFactory;
  folly::Executor* executor;
  /// Valid while the split reader is made. A preloaded split reader outlives
  /// its ConnectorQueryCtx.
  const connector::ConnectorQueryCtx* connectorQueryCtx;
  std::shared_ptr<connector::hive::HiveConfig> hiveConfig;
  std::shared_ptr<io::IoStatistics> ioStatistics;
  std::shared_ptr<IoStats> ioStats;
};

/// State that the split readers of all drivers of a scan in a task share,
/// e.g. reader trees for files of the same schema. The split readers make
/// the state. It lives as long as a driver of the scan.
class SharedScanState {
 public:
  /// Returns the state of the scan 'planNodeId' in task 'taskId'.
  static std::shared_ptr<SharedScanState> get(
      const std::string& taskId,
      const core::PlanNodeId& planNodeId);

  /// Returns the state of type T, made by 'make' on the first call.
  template <typename T>
  std::shared_ptr<T> getOrMake(
      const std::function<std::shared_ptr<T>()>& make) {
    std::lock_guard<std::mutex> l(mutex_);
    if (!state_) {
      state_ = make();
    }
    return std::static_pointer_cast<T>(state_);
  }

 private:
  std::mutex mutex_;
  std::shared_ptr<void> state_;
};

class WaveSplitReaderFactory;

class WaveSplitReader {
 public:
  virtual ~WaveSplitReader() = default;

  static std::shared_ptr<WaveSplitReader> create(
      const std::shared_ptr<velox::connector::ConnectorSplit>& split,
      const SplitReaderParams& params,
      const DefinesMap* defines);

  virtual bool emptySplit() = 0;

  virtual int32_t canAdvance(WaveStream& stream) = 0;

  virtual void schedule(WaveStream& stream, int32_t maxRows) = 0;

  virtual bool isFinished() const = 0;

  virtual uint64_t getCompletedBytes() = 0;

  virtual uint64_t getCompletedRows() = 0;

  virtual std::unordered_map<std::string, RuntimeCounter> runtimeStats() = 0;

  /// Makes 'this' read for the driver whose operands are in 'defines' and
  /// whose subfields are in 'subfields'. 'sharedState' is shared with the
  /// other drivers of the scan. A preloaded split reader is made without a
  /// driver, and the driver that reads the split sets it before the first
  /// canAdvance().
  virtual void setDriver(
      const DefinesMap* /*defines*/,
      const SubfieldMap* /*subfields*/,
      std::shared_ptr<SharedScanState> /*sharedState*/) {}

  virtual void configureReaderOptions() {}
  virtual void prepareSplit(
      std::shared_ptr<common::MetadataFilter> metadataFilter,
      dwio::common::RuntimeStats& runtimeStats) {}

  static void registerFactory(std::unique_ptr<WaveSplitReaderFactory> factory);

  static std::vector<std::unique_ptr<WaveSplitReaderFactory>> factories_;
};

class WaveSplitReaderFactory {
 public:
  virtual ~WaveSplitReaderFactory() = default;

  /// Returns a new split reader corresponding to 'split' if 'this' recognizes
  /// the split, otherwise returns nullptr.
  virtual std::shared_ptr<WaveSplitReader> create(
      const std::shared_ptr<connector::ConnectorSplit>& split,
      const SplitReaderParams& params,
      const DefinesMap* defines) = 0;
};

} // namespace facebook::velox::wave
