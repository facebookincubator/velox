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

#include "velox/connectors/hive/SortingWriter.h"

#include <folly/stop_watch.h>

#include "velox/common/time/Timer.h"
#include "velox/exec/OperatorUtils.h"

namespace facebook::velox::connector::hive {
SortingWriter::SortingWriter(
    std::unique_ptr<dwio::common::Writer> writer,
    std::unique_ptr<exec::SortBuffer> sortBuffer,
    std::vector<column_index_t> dedupeKeyChannels,
    vector_size_t maxOutputRowsConfig,
    uint64_t maxOutputBytesConfig,
    uint64_t outputTimeSliceLimitMs)
    : outputWriter_(std::move(writer)),
      maxOutputRowsConfig_(maxOutputRowsConfig),
      maxOutputBytesConfig_(maxOutputBytesConfig),
      finishTimeSliceLimitMs_(outputTimeSliceLimitMs),
      sortPool_(sortBuffer->pool()),
      canReclaim_(sortBuffer->canSpill()),
      dedupeKeyChannels_(std::move(dedupeKeyChannels)),
      sortBuffer_(std::move(sortBuffer)) {
  VELOX_CHECK_GT(maxOutputRowsConfig_, 0);
  VELOX_CHECK_GT(maxOutputBytesConfig_, 0);
  if (sortPool_->parent()->reclaimer() != nullptr) {
    sortPool_->setReclaimer(MemoryReclaimer::create(this));
  }
  setState(State::kRunning);
}

SortingWriter::~SortingWriter() {
  sortPool_->release();
}

void SortingWriter::write(const VectorPtr& data) {
  checkRunning();
  sortBuffer_->addInput(data);
}

void SortingWriter::flush() {
  checkRunning();
  outputWriter_->flush();
}

bool SortingWriter::finish() {
  const folly::stop_watch<std::chrono::milliseconds> finishWatch;
  SCOPE_EXIT {
    const uint64_t flushTimeMs = finishWatch.elapsed().count();
    if (flushTimeMs != 0) {
      RECORD_HISTOGRAM_METRIC_VALUE(
          kMetricHiveSortWriterFinishTimeMs, flushTimeMs);
    }
  };
  if (isRunning()) {
    sortBuffer_->noMoreInput();
    setState(State::kFinishing);
  }
  if (sortBuffer_ == nullptr) {
    return true;
  }

  const auto maxOutputBatchRows = outputBatchRows();
  RowVectorPtr output{nullptr};
  do {
    if (finishWatch.elapsed().count() > finishTimeSliceLimitMs_) {
      return false;
    }
    output = sortBuffer_->getOutput(maxOutputBatchRows);
    if (output != nullptr) {
      output = dedupe(output);
      if (output->size() > 0) {
        outputWriter_->write(output);
      }
    }
  } while (output != nullptr);

  lastKeys_.clear();
  sortBuffer_.reset();
  sortPool_->release();
  return true;
}

folly::F14FastMap<std::string, RuntimeMetric> SortingWriter::runtimeStats()
    const {
  auto stats = outputWriter_ == nullptr ? outputWriterStats_
                                        : outputWriter_->runtimeStats();
  if (!dedupeKeyChannels_.empty()) {
    stats[kSortingWriterDedupedRows] = RuntimeMetric(
        static_cast<int64_t>(dedupedRows_), RuntimeCounter::Unit::kNone);
    stats[kSortingWriterDedupeNanos] = RuntimeMetric(
        static_cast<int64_t>(dedupeNs_), RuntimeCounter::Unit::kNanos);
  }
  return stats;
}

RowVectorPtr SortingWriter::dedupe(const RowVectorPtr& batch) {
  const vector_size_t size = batch->size();
  if (dedupeKeyChannels_.empty() || size == 0) {
    return batch;
  }
  NanosecondTimer timer(&dedupeNs_);

  std::vector<VectorPtr> keys;
  keys.reserve(dedupeKeyChannels_.size());
  for (const auto channel : dedupeKeyChannels_) {
    keys.push_back(BaseVector::loadedVectorShared(batch->childAt(channel)));
  }

  const auto duplicateKey = [&](vector_size_t row) {
    for (size_t i = 0; i < keys.size(); ++i) {
      const bool equal = row > 0
          ? keys[i]->equalValueAt(keys[i].get(), row, row - 1)
          : !lastKeys_.empty() &&
              keys[i]->equalValueAt(lastKeys_[i].get(), 0, 0);
      if (!equal) {
        return false;
      }
    }
    return true;
  };

  BufferPtr indices = allocateIndices(size, batch->pool());
  auto* rawIndices = indices->asMutable<vector_size_t>();
  vector_size_t numDedupRows{0};
  for (vector_size_t row = 0; row < size; ++row) {
    if (!duplicateKey(row)) {
      rawIndices[numDedupRows++] = row;
    }
  }

  // A batch without a kept row repeats the last key, so there is nothing to
  // update.
  if (numDedupRows > 0) {
    lastKeys_.resize(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
      if (lastKeys_[i] == nullptr) {
        lastKeys_[i] = BaseVector::create(keys[i]->type(), 1, batch->pool());
      } else {
        // Drops the string buffers of the previous batch held by the old key.
        BaseVector::prepareForReuse(lastKeys_[i], 1);
      }
      lastKeys_[i]->copy(keys[i].get(), 0, size - 1, 1);
    }
  }

  if (numDedupRows == size) {
    return batch;
  }
  dedupedRows_ += size - numDedupRows;
  indices->setSize(numDedupRows * sizeof(vector_size_t));
  return exec::wrap(numDedupRows, std::move(indices), batch);
}

std::unique_ptr<dwio::common::FileMetadata> SortingWriter::close() {
  VELOX_CHECK(isFinishing());
  setState(State::kClosed);
  VELOX_CHECK_NULL(sortBuffer_);
  auto metadata = outputWriter_->close();
  outputWriterStats_ = outputWriter_->runtimeStats();
  outputWriter_.reset();
  return metadata;
}

void SortingWriter::abort() {
  setState(State::kAborted);

  lastKeys_.clear();
  sortBuffer_.reset();
  sortPool_->release();
  outputWriter_->abort();
}

bool SortingWriter::canReclaim() const {
  return canReclaim_;
}

uint64_t SortingWriter::reclaim(
    uint64_t targetBytes,
    memory::MemoryReclaimer::Stats& stats) {
  if (!canReclaim_) {
    return 0;
  }

  if (!isRunning() && !isFinishing()) {
    LOG(WARNING) << "Can't reclaim from a not running hive sort writer pool: "
                 << sortPool_->name()
                 << ", root pool: " << sortPool_->root()->name()
                 << ", state: " << state()
                 << ", used: " << succinctBytes(sortPool_->usedBytes())
                 << ", reservation: "
                 << succinctBytes(sortPool_->reservedBytes())
                 << ", root pool reservation: "
                 << succinctBytes(sortPool_->root()->reservedBytes());
    ++stats.numNonReclaimableAttempts;
    return 0;
  }
  VELOX_CHECK_NOT_NULL(sortBuffer_);

  return memory::MemoryReclaimer::run(
      [&]() {
        int64_t reclaimedBytes{0};
        {
          memory::ScopedReclaimedBytesRecorder recorder(
              sortPool_, &reclaimedBytes);
          sortBuffer_->spill();
          sortPool_->release();
        }
        return reclaimedBytes;
      },
      stats);
}

vector_size_t SortingWriter::outputBatchRows() {
  vector_size_t estimatedMaxOutputRows =
      std::numeric_limits<vector_size_t>::max();
  if (sortBuffer_->estimateOutputRowSize().has_value() &&
      sortBuffer_->estimateOutputRowSize().value() != 0) {
    const auto maxOutputRows = std::max<size_t>(
        static_cast<size_t>(1),
        maxOutputBytesConfig_ / sortBuffer_->estimateOutputRowSize().value());
    if (UNLIKELY(maxOutputRows > std::numeric_limits<vector_size_t>::max())) {
      return maxOutputRowsConfig_;
    }

    estimatedMaxOutputRows = maxOutputRows;
  }
  return std::min(estimatedMaxOutputRows, maxOutputRowsConfig_);
}

std::unique_ptr<memory::MemoryReclaimer> SortingWriter::MemoryReclaimer::create(
    SortingWriter* writer) {
  return std::unique_ptr<memory::MemoryReclaimer>(new MemoryReclaimer(writer));
}

bool SortingWriter::MemoryReclaimer::reclaimableBytes(
    const memory::MemoryPool& pool,
    uint64_t& reclaimableBytes) const {
  VELOX_CHECK_EQ(pool.name(), writer_->sortPool_->name());

  reclaimableBytes = 0;
  if (!writer_->canReclaim()) {
    return false;
  }
  reclaimableBytes = pool.usedBytes();
  return true;
}

uint64_t SortingWriter::MemoryReclaimer::reclaim(
    memory::MemoryPool* pool,
    uint64_t targetBytes,
    uint64_t /*unused*/,
    memory::MemoryReclaimer::Stats& stats) {
  VELOX_CHECK_EQ(pool->name(), writer_->sortPool_->name());

  return writer_->reclaim(targetBytes, stats);
}
} // namespace facebook::velox::connector::hive
