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

#include <memory>
#include <mutex>

#include "velox/common/memory/MemoryArbitrator.h"

namespace facebook::velox::memory {

/// Arbitrator that takes its memory from an external memory manager, such as
/// Spark's task memory manager, through a Source. It serves a single root
/// pool: growing the pool asks the source for memory, and shrinking or
/// removing the pool gives memory back.
///
/// The source is bound to an instance, so the caller registers a factory
/// that captures it, under a kind of its own, and selects that kind through
/// MemoryManager::Options::arbitratorKind:
///
///   MemoryArbitrator::registerFactory(kind, [source](const auto& config) {
///     return std::make_unique<ExternalArbitrator>(config, source);
///   });
///
/// The pool's drivers may grow it concurrently, as in a task that runs in
/// parallel mode. Growth is serialized, so a request that waits behind another
/// reuses the capacity that request rounded up. Source::reserve() may reclaim
/// memory from the same pool, for example by calling shrinkCapacity(pool, 0)
/// when the external manager asks the task to spill.
class ExternalArbitrator : public MemoryArbitrator {
 public:
  /// Grants the memory the arbitrator takes and gets back what it returns.
  /// Must be thread-safe: reserve() and release() can run concurrently.
  class Source {
   public:
    virtual ~Source() = default;

    /// Takes 'bytes' from the external memory manager. Throws if the manager
    /// cannot grant them.
    virtual void reserve(uint64_t bytes) = 0;

    /// Returns 'bytes' to the external memory manager. Must not throw: the
    /// arbitrator calls it to undo a failed request, and an exception would
    /// replace the request's error.
    virtual void release(uint64_t bytes) = 0;
  };

  /// Keys of MemoryArbitrator::Config::extraConfigs.
  struct ExtraConfig {
    /// Granularity of the memory taken from the source. A larger value
    /// reduces the number of source calls.
    static constexpr std::string_view kMemoryReservationBlockSize{
        "memory-reservation-block-size"};
    static constexpr std::string_view kDefaultMemoryReservationBlockSize{
        "128MB"};
    /// Returns the reservation block size in bytes from 'configs'.
    static uint64_t memoryReservationBlockSize(
        const std::unordered_map<std::string, std::string>& configs);
  };

  /// 'source' must outlive the arbitrator.
  ExternalArbitrator(const Config& config, Source* source);

  std::string kind() const override {
    return config().kind;
  }

  void shutdown() override {}

  /// Throws if a pool is already added.
  void addPool(const std::shared_ptr<MemoryPool>& pool) override;

  /// Returns the pool's whole capacity to the source.
  void removePool(MemoryPool* pool) override;

  /// Takes back the pool's free capacity and asks the source for the rest of
  /// 'requestBytes', rounded up to the reservation block size. Throws the
  /// source's error if it denies the request, or a capacity-exceeded error if
  /// the pool would exceed its max capacity.
  void growCapacity(MemoryPool* pool, uint64_t requestBytes) override;

  uint64_t shrinkCapacity(MemoryPool* pool, uint64_t targetBytes) override;

  /// Spills up to 'targetBytes' from the pool if 'allowSpill' is true, waiting
  /// without a time limit, then returns all of its free capacity to the
  /// source. Never aborts the pool.
  uint64_t shrinkCapacity(
      uint64_t targetBytes,
      bool allowSpill = true,
      bool allowAbort = false) override;

  /// Returns empty stats: the arbitrator does not track any.
  Stats stats() const override {
    return {};
  }

  std::string toString() const override;

 private:
  // Returns the added pool, or nullptr if there is none.
  MemoryPool* pool() const;

  // Shrinks up to 'targetBytes' of free capacity from 'pool', or all of it if
  // 'targetBytes' is 0, and returns it to the source.
  uint64_t shrinkAndRelease(MemoryPool* pool, uint64_t targetBytes);

  Source* const source_;
  // Unit in which capacity is taken from 'source_'.
  const uint64_t reservationBlockSize_;

  // Serializes growCapacity(). shrinkCapacity() does not take it, so
  // Source::reserve() can shrink the pool while a growth waits on the source.
  std::mutex growMutex_;

  // Guards 'pool_'.
  mutable std::mutex poolMutex_;

  // The added pool, or nullptr. Not owned: the pool calls removePool() before
  // it is destroyed.
  MemoryPool* pool_{nullptr};
};

} // namespace facebook::velox::memory
