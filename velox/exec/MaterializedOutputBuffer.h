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

#include <atomic>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include <fmt/format.h>
#include <folly/Synchronized.h>
#include <folly/concurrency/UnboundedQueue.h>
#include <folly/io/IOBuf.h>
#include "velox/common/future/VeloxPromise.h"
#include "velox/common/memory/MemoryPool.h"
#include "velox/exec/ExchangeSink.h"
#include "velox/exec/Operator.h"

namespace facebook::velox::exec {

/// Size of one partition in a unit of work.
struct PartitionSize {
  int32_t partition;
  int64_t numRows;
  int64_t numBytes;

  bool operator==(const PartitionSize& other) const = default;
};

/// Sparse per partition sizes of a unit of work: the partitions with more
/// than kOutlierFactor times the mean bytes, and a histogram of the others.
struct PartitionSizes {
  static constexpr int64_t kOutlierFactor = 2;

  /// Partitions with numBytes > kOutlierFactor x (total bytes / number of
  /// partitions), ascending by partition.
  std::vector<PartitionSize> outliers;

  /// histogram[k] counts the partitions with floor(log2(numBytes)) == k.
  /// Empty partitions are not counted.
  std::vector<int32_t> histogram;
};

/// What closeUnitOfWork() returns.
struct ClosedUnitOfWork {
  CommittedExchangeOutput output;
  int64_t numRows{0};
  int64_t numBytes{0};
  PartitionSizes partitionSizes;
};

/// Shared buffer between materialized output operators and an ExchangeSink.
/// Appenders enqueue without locking. A CAS-elected flusher serializes sink
/// appends for each partition, while cooperative high/low-watermark
/// backpressure bounds the total queued bytes.
class MaterializedOutputBuffer {
 public:
  enum class State : uint8_t {
    kActive,
    kDraining,
    kClosed,
    kAborted,
  };

  /// Returns the name of the buffer state.
  static std::string stateName(State state);

  static constexpr int64_t kDefaultDrainThreshold = 128L * 1024;

  MaterializedOutputBuffer(
      int32_t numPartitions,
      std::shared_ptr<ExchangeSink> sink,
      int64_t maxBufferedBytes,
      int64_t partitionDrainThreshold = kDefaultDrainThreshold,
      std::shared_ptr<memory::MemoryPool> pool = nullptr);

  ~MaterializedOutputBuffer();

  /// Enqueues a serialized RowGroup for a partition.
  void enqueue(int32_t partition, std::unique_ptr<folly::IOBuf> rowGroup);

  /// Enqueues a serialized RowGroup of 'numRows' rows for a partition, and
  /// counts its rows for the partition sizes of the unit of work.
  void enqueue(
      int32_t partition,
      std::unique_ptr<folly::IOBuf> rowGroup,
      int32_t numRows);

  /// Ends the current unit of work: drains every partition, commits the sink,
  /// and returns its output, row and byte counts and partition sizes. After
  /// this the buffer accepts no rows until openUnitOfWork(). The caller makes
  /// sure that no producer enqueues meanwhile, e.g. by holding a task barrier.
  ClosedUnitOfWork closeUnitOfWork();

  /// Starts the next unit of work after closeUnitOfWork(), writing to 'sink'
  /// with 'numPartitions' partitions, and increases generation(). Producers
  /// re-read numPartitions() when generation() changes.
  void openUnitOfWork(
      std::shared_ptr<ExchangeSink> sink,
      int32_t numPartitions);

  /// Returns the unit of work closed last, by closeUnitOfWork() or
  /// noMoreData(), or nullopt if none.
  std::optional<ClosedUnitOfWork> lastClosedUnitOfWork() const;

  /// Returns the number of units of work opened after the first.
  int64_t generation() const {
    return generation_;
  }

  /// Drains at the high watermark, then parks until below the low watermark.
  BlockingReason isBlocked(ContinueFuture* future);

  /// Best-effort drain of one partition without closing it.
  int64_t drainPartition(int32_t partition);

  /// Best-effort drain of every partition without closing them.
  uint64_t drainAll();

  /// Drains all remaining data and commits the sink.
  void noMoreData();

  /// Discards buffered data and aborts the sink.
  void abort();

  State state() const {
    return state_.load();
  }

  int64_t bufferedBytes() const {
    return bufferedBytes_;
  }

  int64_t partitionDrainThreshold() const {
    return partitionDrainThreshold_;
  }

  int64_t highWatermarkBytes() const {
    return highWatermarkBytes_;
  }

  int64_t lowWatermarkBytes() const {
    return lowWatermarkBytes_;
  }

  /// Returns true when buffered bytes reach the producer-blocking high
  /// watermark.
  bool isBufferFull() const;

  /// Records the number of drivers. Only the first call takes effect.
  void setNumDrivers(uint32_t numDrivers);

  /// Marks one driver complete and commits when the final driver finishes.
  bool noMoreDrivers();

  /// Returns sink and buffer runtime counters.
  folly::F14FastMap<std::string, int64_t> stats() const;

  /// Returns committed output locations after noMoreData().
  folly::F14FastMap<int32_t, std::string> outputLocations() const;

  /// Allocates a RowGroup IOBuf tracked by the configured memory pool.
  std::unique_ptr<folly::IOBuf> allocateTrackedIOBuf(size_t size);

  int32_t numPartitions() const {
    return numPartitions_;
  }

 private:
  class PartitionBuffer {
   public:
    PartitionBuffer(
        int32_t partition,
        int64_t drainThreshold,
        MaterializedOutputBuffer* buffer);

    /// Lock-free append that opportunistically drains above the threshold.
    int64_t enqueue(std::unique_ptr<folly::IOBuf> rowGroup);

   private:
    friend class MaterializedOutputBuffer;

    bool tryAcquireFlushing();

    void releaseFlushing();

    int64_t drainAndFlush();

    int64_t tryDrainPartition(int64_t targetBytes);

    int64_t finish(bool success);

    folly::UMPMCQueue<std::unique_ptr<folly::IOBuf>, false> rowGroupsQueue_;
    std::atomic_int64_t bufferedBytes_{0};
    // Rows and bytes enqueued in the current unit of work.
    std::atomic_int64_t numRows_{0};
    std::atomic_int64_t numBytes_{0};
    std::atomic<bool> flushing_{false};
    std::atomic<bool> closed_{false};
    const int32_t partition_;
    const int64_t drainThreshold_;
    MaterializedOutputBuffer* const buffer_;
  };

  void initializePartitions();

  // Sets the partition count and the drain thresholds that depend on it.
  void setNumPartitions(int32_t numPartitions, int64_t requestedDrainThreshold);

  PartitionSizes makePartitionSizes(int64_t totalBytes) const;

  // Commits the sink, records the closed unit of work, and moves to kClosed.
  // Requires 'lifecycleMutex_'.
  ClosedUnitOfWork finishUnitOfWorkLocked();

  int64_t drainPartitionInternal(int32_t partition, int64_t targetBytes);

  uint64_t tryDrainPartitionsInternal();

  void tryDrainForBackpressure();

  uint64_t reclaimableBufferedBytes() const;

  void addBlockedPromise(ContinueFuture* future);

  void maybeWakeBlockedDrivers();

  void updateDrainStats(int64_t drainedBytes);

  void flushDrained(
      int32_t partition,
      std::deque<std::unique_ptr<folly::IOBuf>>& rowGroups);

  static void freeTrackedIOBuf(void* buffer, void* userData);

  // The partition count, drain thresholds and sink change only between units
  // of work, when no producer runs.
  int32_t numPartitions_;
  const int64_t maxBufferedBytes_;
  const int64_t requestedPartitionDrainThreshold_;
  int64_t partitionDrainThreshold_{0};
  int64_t reclaimDrainThresholdBytes_{0};
  int64_t drainChunkThresholdBytes_{0};
  const int64_t highWatermarkBytes_;
  const int64_t lowWatermarkBytes_;
  const std::shared_ptr<memory::MemoryPool> pool_;
  std::shared_ptr<ExchangeSink> sink_;
  std::atomic_int64_t generation_{0};
  // True after closeUnitOfWork() until openUnitOfWork().
  bool unitOfWorkClosed_{false};
  // Guarded by 'lifecycleMutex_'.
  std::optional<ClosedUnitOfWork> lastClosed_;

  std::atomic<State> state_{State::kActive};
  std::atomic_int64_t bufferedBytes_{0};
  std::vector<std::unique_ptr<PartitionBuffer>> partitionBuffers_;

  std::atomic_int64_t drainedBytes_{0};
  std::atomic_int64_t drainCount_{0};
  std::atomic_int64_t peakBufferedBytes_{0};
  std::atomic_int64_t appendCount_{0};
  std::atomic_int64_t concurrentAppendCount_{0};
  std::atomic_int64_t flushAcquireCount_{0};
  std::atomic_int64_t backpressureBlockCount_{0};
  std::atomic_int64_t backpressureWakeCount_{0};
  std::atomic_int64_t backpressureDrainedBytes_{0};

  folly::Synchronized<std::vector<ContinuePromise>> blockedPromises_;

  mutable std::mutex lifecycleMutex_;
  std::optional<CommittedExchangeOutput> output_;

  std::mutex driverMutex_;
  uint32_t numDrivers_{0};
  uint32_t numFinishedDrivers_{0};
};

} // namespace facebook::velox::exec

template <>
struct fmt::formatter<facebook::velox::exec::MaterializedOutputBuffer::State>
    : formatter<std::string> {
  auto format(
      facebook::velox::exec::MaterializedOutputBuffer::State state,
      format_context& context) const {
    return formatter<std::string>::format(
        facebook::velox::exec::MaterializedOutputBuffer::stateName(state),
        context);
  }
};
