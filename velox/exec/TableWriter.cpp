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

#include "velox/exec/TableWriter.h"

#include "velox/connectors/ConnectorRegistry.h"
#include "velox/exec/OperatorType.h"
#include "velox/exec/TableWriterStatNames.h"
#include "velox/exec/Task.h"

namespace facebook::velox::exec {

TableWriter::TableWriter(
    int32_t operatorId,
    DriverCtx* driverCtx,
    const core::TableWriteNodePtr& tableWriteNode)
    : Operator(
          driverCtx,
          tableWriteNode->outputType(),
          operatorId,
          tableWriteNode->id(),
          OperatorType::kTableWrite,
          tableWriteNode->canSpill(driverCtx->queryConfig())
              ? driverCtx->makeSpillConfig(
                    operatorId,
                    OperatorType::kTableWrite)
              : std::nullopt),
      driverCtx_(driverCtx),
      connectorPool_(driverCtx_->task->addConnectorPoolLocked(
          planNodeId(),
          driverCtx_->pipelineId,
          driverCtx_->driverId,
          operatorType(),
          tableWriteNode->insertTableHandle()->connectorId())),
      insertTableHandle_(
          tableWriteNode->insertTableHandle()->connectorInsertTableHandle()),
      commitStrategy_(tableWriteNode->commitStrategy()) {
  setConnectorMemoryReclaimer();
  if (tableWriteNode->outputType()->size() == 1) {
    VELOX_USER_CHECK(!tableWriteNode->columnStatsSpec().has_value());
  } else {
    VELOX_USER_CHECK(tableWriteNode->outputType()->equivalent(
        *(TableWriteTraits::outputType(tableWriteNode->columnStatsSpec()))));
  }

  if (tableWriteNode->columnStatsSpec().has_value()) {
    statsCollector_ = std::make_unique<ColumnStatsCollector>(
        tableWriteNode->columnStatsSpec().value(),
        tableWriteNode->sources()[0]->outputType(),
        &operatorCtx_->driverCtx()->queryConfig(),
        operatorCtx_->pool(),
        &nonReclaimableSection_);
  }
  const auto& connectorId = tableWriteNode->insertTableHandle()->connectorId();
  connector_ = connector::ConnectorRegistry::tryGet(
      *driverCtx->task->queryCtx(), connectorId);
  connectorQueryCtx_ = operatorCtx_->createConnectorQueryCtx(
      connectorId,
      planNodeId(),
      connectorPool_,
      spillConfig_.has_value() ? &(spillConfig_.value()) : nullptr);
  setTypeMappings(tableWriteNode);
  setNotNullChannels(tableWriteNode);
}

void TableWriter::setTypeMappings(
    const core::TableWriteNodePtr& tableWriteNode) {
  auto outputNames = tableWriteNode->columnNames();
  auto outputTypes = tableWriteNode->columns()->children();

  const auto& inputType = tableWriteNode->sources()[0]->outputType();

  // Ids that map input to output columns.
  inputMapping_.reserve(outputTypes.size());
  std::vector<TypePtr> inputTypes;

  // Generate mappings between input and output types. Note that column names
  // must match, but in some case the types won't, for example, when writing a
  // struct (ROW) as a flat map (MAP).
  for (const auto& name : tableWriteNode->columns()->names()) {
    auto idx = inputType->getChildIdx(name);
    inputMapping_.emplace_back(idx);
    inputTypes.emplace_back(inputType->childAt(idx));
  }

  mappedOutputType_ = ROW(folly::copy(outputNames), std::move(outputTypes));
  mappedInputType_ = ROW(std::move(outputNames), std::move(inputTypes));
}

void TableWriter::setNotNullChannels(
    const core::TableWriteNodePtr& tableWriteNode) {
  const auto& notNullColumns =
      tableWriteNode->insertTableHandle()->notNullColumns();
  if (notNullColumns.empty()) {
    return;
  }

  const auto& targetNames = tableWriteNode->columnNames();
  for (auto i = 0; i < targetNames.size(); ++i) {
    if (notNullColumns.contains(targetNames[i])) {
      notNullChannels_.emplace_back(inputMapping_[i], targetNames[i]);
    }
  }
}

void TableWriter::initialize() {
  Operator::initialize();
  VELOX_CHECK_NULL(dataSink_);
  createDataSink();
  if (statsCollector_ != nullptr) {
    statsCollector_->initialize();
  }
}

void TableWriter::createDataSink() {
  dataSink_ = connector_->createDataSink(
      mappedOutputType_,
      insertTableHandle_,
      connectorQueryCtx_.get(),
      commitStrategy_);
}

void TableWriter::abortDataSink() {
  VELOX_CHECK(!closed_);
  auto abortGuard = folly::makeGuard([this]() { closed_ = true; });
  if (dataSink_ != nullptr) {
    try {
      dataSink_->abort();
    } catch (const std::exception& e) {
      LOG(WARNING) << "Failed to abort data sink from table writer: "
                   << toString() << ", error: " << e.what();
    }
  }
}

std::vector<std::string> TableWriter::closeDataSink() {
  // We only expect closeDataSink called once.
  VELOX_CHECK(!closed_);
  VELOX_CHECK_NOT_NULL(dataSink_);
  auto closeGuard = folly::makeGuard([this]() { closed_ = true; });
  return dataSink_->close();
}

bool TableWriter::finishDataSink() {
  // We only expect finish on a non-closed data sink.
  VELOX_CHECK(!closed_);
  VELOX_CHECK_NOT_NULL(dataSink_);
  return dataSink_->finish();
}

void TableWriter::checkNotNullConstraints(const RowVectorPtr& input) {
  if (notNullChannels_.empty()) {
    return;
  }

  // Bounded to the batch's rows because a child may be longer than 'input'.
  notNullRows_.resizeFill(input->size());

  for (const auto& [channel, name] : notNullChannels_) {
    notNullDecodedVector_.decode(*input->childAt(channel), notNullRows_);
    VELOX_USER_CHECK(
        !notNullDecodedVector_.hasNulls(),
        "NULL value not allowed for NOT NULL column: {}",
        name);
  }
}

void TableWriter::addInput(RowVectorPtr input) {
  if (input->size() == 0) {
    return;
  }

  checkNotNullConstraints(input);

  std::vector<VectorPtr> mappedChildren;
  mappedChildren.reserve(inputMapping_.size());
  for (const auto i : inputMapping_) {
    mappedChildren.emplace_back(input->childAt(i));
  }

  const auto mappedInput = std::make_shared<RowVector>(
      input->pool(),
      mappedInputType_,
      input->nulls(),
      input->size(),
      mappedChildren,
      input->getNullCount());

  dataSink_->appendData(mappedInput);
  numWrittenRows_ += dataSink_->numChangedRows(*mappedInput);
  updateStats(dataSink_->stats());

  if (statsCollector_ != nullptr) {
    statsCollector_->addInput(input);
  }
}

void TableWriter::noMoreInput() {
  Operator::noMoreInput();
  if (statsCollector_ != nullptr) {
    statsCollector_->noMoreInput();
  }
}

BlockingReason TableWriter::isBlocked(ContinueFuture* future) {
  if (blockingFuture_.valid()) {
    *future = std::move(blockingFuture_);
    return blockingReason_;
  }
  return BlockingReason::kNotBlocked;
}

bool TableWriter::startDrain() {
  VELOX_CHECK(isDraining());
  VELOX_CHECK_NULL(
      statsCollector_,
      "Barrier is not supported by a table writer that collects column statistics");
  return numWrittenRows_ > 0;
}

RowVectorPtr TableWriter::getDrainOutput() {
  if (numWrittenRows_ == 0) {
    finishDrain();
    return nullptr;
  }
  if (!finishDataSink()) {
    blockingReason_ = BlockingReason::kYield;
    blockingFuture_ = ContinueFuture{folly::Unit{}};
    return nullptr;
  }
  const auto fragments = closeDataSink();
  const auto stats = dataSink_->stats();
  updateStats(stats);
  closedSinksWrittenBytes_ += stats.numWrittenBytes;
  auto output = makeOutput(fragments, /*lastOutput=*/false);
  numWrittenRows_ = 0;
  createDataSink();
  closed_ = false;
  return output;
}

RowVectorPtr TableWriter::getOutput() {
  if (isDraining()) {
    return getDrainOutput();
  }
  // Making sure the output is read only once after the write is fully done.
  if (!noMoreInput_ || finished_) {
    return nullptr;
  }

  if (statsCollector_ != nullptr && !statsCollector_->finished()) {
    const std::string commitContext = createTableCommitContext(false);
    return TableWriteTraits::createAggregationStatsOutput(
        outputType_,
        statsCollector_->getOutput(),
        StringView(commitContext),
        pool());
  }

  if (!finishDataSink()) {
    blockingReason_ = BlockingReason::kYield;
    blockingFuture_ = ContinueFuture{folly::Unit{}};
    return nullptr;
  }

  finished_ = true;
  const std::vector<std::string> fragments = closeDataSink();
  const auto duplicateRows =
      static_cast<int64_t>(dataSink_->numDuplicateRows());
  VELOX_CHECK_LE(duplicateRows, numWrittenRows_);
  numWrittenRows_ -= duplicateRows;
  updateStats(dataSink_->stats());
  return makeOutput(fragments, /*lastOutput=*/true);
}

RowVectorPtr TableWriter::makeOutput(
    const std::vector<std::string>& fragments,
    bool lastOutput) {
  if (outputType_->size() == 1) {
    // NOTE: this is for non-prestissimo use cases.
    return std::make_shared<RowVector>(
        pool(),
        outputType_,
        nullptr,
        1,
        std::vector<VectorPtr>{std::make_shared<ConstantVector<int64_t>>(
            pool(),
            1,
            /*isNull=*/false,
            BIGINT(),
            static_cast<int64_t>(numWrittenRows_))});
  }

  const vector_size_t numOutputRows = fragments.size() + 1;

  // Page layout:
  // row     fragments     context    [partition]     [stats]
  // X         null          X        [null]          [null]
  // null       X            X        [null]          [null]
  // null       X            X        [null]          [null]

  // 1. Set rows column.
  FlatVectorPtr<int64_t> writtenRowsVector =
      BaseVector::create<FlatVector<int64_t>>(BIGINT(), numOutputRows, pool());
  writtenRowsVector->set(0, numWrittenRows_);
  for (int idx = 1; idx < numOutputRows; ++idx) {
    writtenRowsVector->setNull(idx, true);
  }

  // 2. Set fragments column.
  FlatVectorPtr<StringView> fragmentsVector =
      BaseVector::create<FlatVector<StringView>>(
          VARBINARY(), numOutputRows, pool());
  fragmentsVector->setNull(0, true);
  for (int i = 1; i < numOutputRows; ++i) {
    fragmentsVector->set(i, StringView(fragments[i - 1]));
  }

  // 3. Set commitcontext column.
  const std::string commitContext = createTableCommitContext(lastOutput);
  auto commitContextVector = std::make_shared<ConstantVector<StringView>>(
      pool(),
      numOutputRows,
      false /*isNull*/,
      VARBINARY(),
      StringView(commitContext));

  std::vector<VectorPtr> columns = {
      writtenRowsVector, fragmentsVector, commitContextVector};

  // 4. Set null statistics columns.
  if (statsCollector_ != nullptr) {
    for (int i = TableWriteTraits::kStatsChannel; i < outputType_->size();
         ++i) {
      columns.push_back(
          BaseVector::createNullConstant(
              outputType_->childAt(i), writtenRowsVector->size(), pool()));
    }
  }

  return std::make_shared<RowVector>(
      pool(), outputType_, nullptr, numOutputRows, columns);
}

std::string TableWriter::createTableCommitContext(bool lastOutput) {
  // clang-format off
    return folly::toJson(
      folly::dynamic::object
          (TableWriteTraits::kLifeSpanContextKey, "TaskWide")
          (TableWriteTraits::kTaskIdContextKey, connectorQueryCtx_->taskId())
          (TableWriteTraits::kCommitStrategyContextKey, connector::CommitStrategyName::toName(commitStrategy_))
          (TableWriteTraits::klastPageContextKey, lastOutput));
  // clang-format on
}

void TableWriter::updateStats(const connector::DataSink::Stats& stats) {
  {
    auto lockedStats = stats_.wlock();
    lockedStats->physicalWrittenBytes =
        closedSinksWrittenBytes_ + stats.numWrittenBytes;
    if (!closed_) {
      // NOTE: the other stats is only set when hive data sink is closed.
      VELOX_CHECK_EQ(stats.numWrittenFiles, 0);
      VELOX_CHECK(stats.spillStats.empty());
      return;
    }
    if (stats.numWrittenFiles != 0) {
      lockedStats->addRuntimeStat(
          TableWriterStatNames::kNumWrittenFiles,
          RuntimeCounter(stats.numWrittenFiles));
    }
    if (stats.writeIOTimeUs != 0) {
      lockedStats->addRuntimeStat(
          TableWriterStatNames::kWriteIOTime,
          RuntimeCounter(
              stats.writeIOTimeUs * 1000, RuntimeCounter::Unit::kNanos));
    }
    if (stats.recodeTimeNs != 0) {
      lockedStats->addRuntimeStat(
          TableWriterStatNames::kWriteRecodeTime,
          RuntimeCounter(stats.recodeTimeNs, RuntimeCounter::Unit::kNanos));
    }
    if (stats.compressionTimeNs != 0) {
      lockedStats->addRuntimeStat(
          TableWriterStatNames::kWriteCompressionTime,
          RuntimeCounter(
              stats.compressionTimeNs, RuntimeCounter::Unit::kNanos));
    }
    for (const auto& [name, metric] : stats.writerRuntimeStats) {
      lockedStats->setRuntimeStat(name, metric);
    }
    const auto backgroundTimingStat =
        stats.writerRuntimeStats.find(std::string{kBackgroundCpuTimeNanos});
    if (backgroundTimingStat != stats.writerRuntimeStats.end()) {
      lockedStats->backgroundTiming.clear();
      lockedStats->backgroundTiming.add(
          CpuWallTiming{
              backgroundTimingStat->second.count,
              0,
              static_cast<uint64_t>(backgroundTimingStat->second.sum)});
    }
    lockedStats->addRuntimeStat(
        TableWriterStatNames::kRunningWallNanos,
        RuntimeCounter(
            creationWatch_.elapsed().count(), RuntimeCounter::Unit::kNanos));
  }
  if (!stats.spillStats.empty()) {
    *spillStats_ += stats.spillStats;
  }
}

void TableWriter::close() {
  if (!closed_) {
    // Abort the data sink if the query has already failed and no need for
    // regular close.
    abortDataSink();
  }
  if (statsCollector_ != nullptr) {
    statsCollector_->close();
  }
  Operator::close();
}

void TableWriter::setConnectorMemoryReclaimer() {
  VELOX_CHECK_NOT_NULL(connectorPool_);
  if (connectorPool_->parent()->reclaimer() != nullptr) {
    connectorPool_->setReclaimer(
        TableWriter::ConnectorReclaimer::create(
            spillConfig_, operatorCtx_->driverCtx(), this));
  }
}

std::unique_ptr<memory::MemoryReclaimer>
TableWriter::ConnectorReclaimer::create(
    const std::optional<common::SpillConfig>& spillConfig,
    DriverCtx* driverCtx,
    Operator* op) {
  return std::unique_ptr<memory::MemoryReclaimer>(
      new TableWriter::ConnectorReclaimer(
          spillConfig, driverCtx->driver->shared_from_this(), op));
}

bool TableWriter::ConnectorReclaimer::reclaimableBytes(
    const memory::MemoryPool& pool,
    uint64_t& reclaimableBytes) const {
  reclaimableBytes = 0;
  if (!canReclaim_) {
    return false;
  }
  std::shared_ptr<Driver> driver = ensureDriver();
  if (driver == nullptr) [[unlikely]] {
    return false;
  }
  return memory::MemoryReclaimer::reclaimableBytes(pool, reclaimableBytes);
}

uint64_t TableWriter::ConnectorReclaimer::reclaim(
    memory::MemoryPool* pool,
    uint64_t targetBytes,
    uint64_t maxWaitMs,
    memory::MemoryReclaimer::Stats& stats) {
  if (!canReclaim_) {
    return 0;
  }
  std::shared_ptr<Driver> driver = ensureDriver();
  if (driver == nullptr) [[unlikely]] {
    return 0;
  }
  VELOX_CHECK(
      !driver->state().isOnThread() || driver->state().suspended() ||
      driver->state().isTerminated);
  VELOX_CHECK(driver->task()->pauseRequested());

  auto* writer = op_->as<TableWriter>();
  if (writer->closed_) {
    // TODO: reduce the log frequency if it is too verbose.
    ++stats.numNonReclaimableAttempts;
    LOG(WARNING) << "Can't reclaim from a closed writer connector pool: "
                 << pool->name() << ", root pool: " << pool->root()->name()
                 << ", used: " << succinctBytes(pool->usedBytes())
                 << ", reservation: " << succinctBytes(pool->reservedBytes())
                 << ", root pool reservation: "
                 << succinctBytes(pool->root()->reservedBytes());
    return 0;
  }

  if (writer->dataSink_ == nullptr) {
    // TODO: reduce the log frequency if it is too verbose.
    ++stats.numNonReclaimableAttempts;
    LOG(WARNING)
        << "Can't reclaim from a writer connector pool which hasn't initialized yet: "
        << pool->name() << ", root pool: " << pool->root()->name()
        << ", used: " << succinctBytes(pool->usedBytes())
        << ", reservation: " << succinctBytes(pool->reservedBytes())
        << ", root pool reservation: "
        << succinctBytes(pool->root()->reservedBytes());
    return 0;
  }
  RuntimeStatWriterScopeGuard opStatsGuard(op_);
  return ParallelMemoryReclaimer::reclaim(pool, targetBytes, maxWaitMs, stats);
}

} // namespace facebook::velox::exec
