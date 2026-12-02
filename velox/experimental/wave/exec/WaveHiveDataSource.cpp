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

#include "velox/experimental/wave/exec/WaveHiveDataSource.h"
#include "velox/connectors/ConnectorRegistry.h"
#include "velox/connectors/hive/HiveDataSource.h"

namespace facebook::velox::wave {

using namespace connector::hive;

WaveHiveDataSource::WaveHiveDataSource(
    const HiveTableHandlePtr& hiveTableHandle,
    const std::shared_ptr<common::ScanSpec>& scanSpec,
    const RowTypePtr& readerOutputType,
    std::unordered_map<std::string, HiveColumnHandlePtr>* partitionKeys,
    FileHandleFactory* fileHandleFactory,
    folly::Executor* executor,
    const connector::ConnectorQueryCtx* connectorQueryCtx,
    const std::shared_ptr<HiveConfig>& hiveConfig,
    const std::shared_ptr<io::IoStatistics>& ioStatistics,
    const std::shared_ptr<IoStats>& ioStats,
    const exec::ExprSet* remainingFilter,
    std::shared_ptr<common::MetadataFilter> metadataFilter) {
  params_.hiveTableHandle = hiveTableHandle;
  params_.scanSpec = scanSpec;
  params_.readerOutputType = readerOutputType;
  params_.partitionKeys = partitionKeys;
  params_.fileHandleFactory = fileHandleFactory;
  params_.executor = executor;
  params_.connectorQueryCtx = connectorQueryCtx;
  params_.hiveConfig = hiveConfig;
  params_.ioStatistics = ioStatistics;
  params_.ioStats = ioStats;
  remainingFilter_ = remainingFilter ? remainingFilter->exprs().at(0) : nullptr;
  metadataFilter_ = metadataFilter;
}

void WaveHiveDataSource::addDynamicFilter(
    column_index_t outputChannel,
    const std::shared_ptr<common::Filter>& filter) {
  VELOX_NYI();
}

void WaveHiveDataSource::setFromDataSource(
    std::shared_ptr<WaveDataSource> sourceShared) {
  auto source = dynamic_cast<WaveHiveDataSource*>(sourceShared.get());
  VELOX_CHECK(source, "Bad DataSource type");

  split_ = std::move(source->split_);
  if (source->splitReader_ && source->splitReader_->emptySplit()) {
    runtimeStats_.skippedSplits += source->runtimeStats_.skippedSplits;
    runtimeStats_.processedSplits += source->runtimeStats_.processedSplits;
    runtimeStats_.skippedSplitBytes += source->runtimeStats_.skippedSplitBytes;
    return;
  }
  // Wave does not adapt filters, so there is nothing to move from the
  // ScanSpec of the previous split. The reader trees of earlier splits, which
  // other drivers may use, keep that ScanSpec as it is.
  params_.scanSpec = std::move(source->params_.scanSpec);
  splitReader_ = std::move(source->splitReader_);
  // The split may have been preloaded for another driver.
  VELOX_CHECK_NOT_NULL(splitReader_);
  splitReader_->setDriver(defines_, threadSubfieldMap(), sharedState_);
  // New io will be accounted on the stats of 'source'. Add the existing
  // balance to that.
  source->params_.ioStatistics->merge(*params_.ioStatistics);
  params_.ioStatistics = std::move(source->params_.ioStatistics);
  params_.ioStats = std::move(source->params_.ioStats);
}

void WaveHiveDataSource::addSplit(
    std::shared_ptr<connector::ConnectorSplit> split) {
  VELOX_CHECK(
      split_ == nullptr,
      "Previous split has not been processed yet. Call next to process the split.");
  split_ = split;
  VELOX_CHECK(split_, "Wrong type of split");

  VLOG(1) << "Adding split " << split_->toString();

  if (splitReader_) {
    splitReader_.reset();
  }

  splitReader_ = WaveSplitReader::create(split, params_, defines_);
  VELOX_CHECK_NOT_NULL(splitReader_);
  splitReader_->setDriver(defines_, threadSubfieldMap(), sharedState_);

  // Split reader subclasses may need to use the reader options in prepareSplit
  // so we initialize it beforehand.
  splitReader_->configureReaderOptions();
  splitReader_->prepareSplit(metadataFilter_, runtimeStats_);
}

int32_t WaveHiveDataSource::canAdvance(WaveStream& stream) {
  if (!splitReader_) {
    return 0;
  }
  auto numRows = splitReader_->canAdvance(stream);
  if (numRows == 0) {
    split_ = nullptr;
  }
  return numRows;
}

void WaveHiveDataSource::schedule(WaveStream& stream, int32_t maxRows) {
  splitReader_->schedule(stream, maxRows);
  // The stream must hold the reader tree. 'this' can initiate many
  // concurrently running streams over potentially multiple splits.
  stream.setSplitReader(splitReader_);
}

bool WaveHiveDataSource::isFinished() {
  if (!splitReader_) {
    return false;
  }
  if (splitReader_->isFinished()) {
    auto stats = splitReader_->runtimeStats();
    for (const auto& [name, counter] : stats) {
      auto it = splitReaderStats_.find(name);
      if (it == splitReaderStats_.end()) {
        splitReaderStats_.insert(std::make_pair(name, counter));
      } else {
        splitReaderStats_.insert(
            std::make_pair(
                name, RuntimeCounter(it->second.value, counter.unit)));
      }
    }
    return true;
  }
  return false;
}

uint64_t WaveHiveDataSource::getCompletedBytes() {
  return 0;
}

uint64_t WaveHiveDataSource::getCompletedRows() {
  return completedRows_;
}

std::unordered_map<std::string, RuntimeMetric>
WaveHiveDataSource::getRuntimeStats() {
  auto map = runtimeStats_.toRuntimeMetricMap();
  for (const auto& [name, counter] : splitReaderStats_) {
    map.insert(
        std::make_pair(name, RuntimeMetric(counter.value, counter.unit)));
  }
  return map;
}

// static
void WaveHiveDataSource::registerConnector() {
  static bool registered = false;
  if (registered) {
    return;
  }
  registered = true;
  auto config = std::make_shared<const config::ConfigBase>(
      std::unordered_map<std::string, std::string>());

  // Create hive connector with config...
  connector::hive::HiveConnectorFactory factory;
  auto hiveConnector = factory.newConnector("wavemock", config, nullptr);
  connector::ConnectorRegistry::global().insert(
      hiveConnector->connectorId(), hiveConnector);
  connector::hive::HiveDataSource::registerWaveDelegateHook(
      [](const HiveTableHandlePtr& hiveTableHandle,
         const std::shared_ptr<common::ScanSpec>& scanSpec,
         const RowTypePtr& readerOutputType,
         std::unordered_map<std::string, connector::FileColumnHandlePtr>*
             partitionKeys,
         FileHandleFactory* fileHandleFactory,
         folly::Executor* executor,
         const connector::ConnectorQueryCtx* connectorQueryCtx,
         const std::shared_ptr<HiveConfig>& hiveConfig,
         const std::shared_ptr<io::IoStatistics>& ioStatistics,
         const std::shared_ptr<IoStats>& ioStats,
         const exec::ExprSet* remainingFilter,
         std::shared_ptr<common::MetadataFilter> metadataFilter) {
        // HiveColumnHandle extends FileColumnHandle, so this cast is safe.
        auto* hivePartitionKeys = reinterpret_cast<
            std::unordered_map<std::string, HiveColumnHandlePtr>*>(
            partitionKeys);
        return std::make_shared<WaveHiveDataSource>(
            hiveTableHandle,
            scanSpec,
            readerOutputType,
            hivePartitionKeys,
            fileHandleFactory,
            executor,
            connectorQueryCtx,
            hiveConfig,
            ioStatistics,
            ioStats,
            remainingFilter,
            metadataFilter);
      });
}

} // namespace facebook::velox::wave
