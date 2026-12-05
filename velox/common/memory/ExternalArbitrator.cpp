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

#include "velox/common/memory/ExternalArbitrator.h"

#include "velox/common/base/BitUtil.h"
#include "velox/common/base/SuccinctPrinter.h"
#include "velox/common/config/Config.h"
#include "velox/common/memory/MemoryPool.h"

namespace facebook::velox::memory {

uint64_t ExternalArbitrator::ExtraConfig::memoryReservationBlockSize(
    const std::unordered_map<std::string, std::string>& configs) {
  const auto it = configs.find(std::string(kMemoryReservationBlockSize));
  return config::toCapacity(
      it == configs.end() ? std::string(kDefaultMemoryReservationBlockSize)
                          : it->second,
      config::CapacityUnit::BYTE);
}

ExternalArbitrator::ExternalArbitrator(const Config& config, Source* source)
    : MemoryArbitrator(config),
      source_(source),
      reservationBlockSize_(
          ExtraConfig::memoryReservationBlockSize(config.extraConfigs)) {
  VELOX_CHECK_NOT_NULL(source_);
  VELOX_USER_CHECK_GT(
      reservationBlockSize_,
      0,
      "{} must be positive",
      ExtraConfig::kMemoryReservationBlockSize);
}

void ExternalArbitrator::addPool(const std::shared_ptr<MemoryPool>& pool) {
  VELOX_CHECK_EQ(pool->capacity(), 0);
  std::lock_guard<std::mutex> poolLock(poolMutex_);
  VELOX_CHECK_NULL(
      pool_,
      "ExternalArbitrator must serve only one root pool: {}",
      pool->name());
  pool_ = pool.get();
}

void ExternalArbitrator::removePool(MemoryPool* pool) {
  VELOX_CHECK_EQ(pool->reservedBytes(), 0);
  {
    std::lock_guard<std::mutex> poolLock(poolMutex_);
    VELOX_CHECK(
        pool_ == pool,
        "Memory pool must be the one added to ExternalArbitrator: {}",
        pool->name());
    pool_ = nullptr;
  }
  shrinkAndRelease(pool, 0);
}

void ExternalArbitrator::growCapacity(MemoryPool* pool, uint64_t requestBytes) {
  VELOX_CHECK(
      pool == this->pool(),
      "Memory pool must be the one added to ExternalArbitrator: {}",
      pool->name());
  std::lock_guard<std::mutex> growLock(growMutex_);
  // Source::reserve() may spill this pool on this thread. Lets the spill's
  // allocations exceed the pool's capacity instead of re-entering
  // growCapacity(), which would deadlock on 'growMutex_'. See
  // MemoryPoolImpl::maybeIncrementReservation.
  ScopedMemoryArbitrationContext arbitrationContext;

  // A growth this request waited for may have left enough free capacity.
  if (pool->freeBytes() >= requestBytes && growPool(pool, 0, requestBytes)) {
    return;
  }

  // Takes back the free capacity and asks the source only for the rest.
  const uint64_t freedBytes = shrinkPool(pool, 0);
  // Other drivers may free memory in the meantime, so 'freedBytes' can exceed
  // 'requestBytes'.
  const uint64_t neededBytes = freedBytes >= requestBytes
      ? 0
      : bits::roundUp(requestBytes - freedBytes, reservationBlockSize_);
  if (neededBytes > 0) {
    try {
      source_->reserve(neededBytes);
    } catch (...) {
      // The pool no longer holds the capacity taken back, so it returns to the
      // source.
      if (freedBytes > 0) {
        source_->release(freedBytes);
      }
      throw;
    }
  }

  const uint64_t growBytes = freedBytes + neededBytes;
  if (!growPool(pool, growBytes, requestBytes)) {
    source_->release(growBytes);
    VELOX_MEM_POOL_CAP_EXCEEDED(
        "Memory pool cannot grow beyond its max capacity: pool {}, request "
        "{}, capacity {}, max capacity {}",
        pool->name(),
        succinctBytes(requestBytes),
        succinctBytes(pool->capacity()),
        succinctBytes(pool->maxCapacity()));
  }
}

uint64_t ExternalArbitrator::shrinkCapacity(
    MemoryPool* pool,
    uint64_t targetBytes) {
  VELOX_CHECK(
      pool == this->pool(),
      "Memory pool must be the one added to ExternalArbitrator: {}",
      pool->name());
  return shrinkAndRelease(pool, targetBytes);
}

uint64_t ExternalArbitrator::shrinkCapacity(
    uint64_t targetBytes,
    bool allowSpill,
    bool /*allowAbort*/) {
  auto* pool = this->pool();
  if (pool == nullptr) {
    return 0;
  }
  // Lets the spill's allocations exceed the pool's capacity instead of calling
  // growCapacity(), which could wait on 'growMutex_' held by the driver whose
  // request triggered this spill.
  ScopedMemoryArbitrationContext arbitrationContext;
  if (allowSpill) {
    MemoryReclaimer::Stats stats;
    // A 'maxWaitMs' of 0 waits for the reclaim without a time limit.
    pool->reclaim(targetBytes, /*maxWaitMs=*/0, stats);
  }
  return shrinkAndRelease(pool, 0);
}

std::string ExternalArbitrator::toString() const {
  std::lock_guard<std::mutex> poolLock(poolMutex_);
  return fmt::format(
      "ARBITRATOR[{}] POOL CAPACITY {}",
      kind(),
      pool_ == nullptr ? "no pool" : succinctBytes(pool_->capacity()));
}

MemoryPool* ExternalArbitrator::pool() const {
  std::lock_guard<std::mutex> poolLock(poolMutex_);
  return pool_;
}

uint64_t ExternalArbitrator::shrinkAndRelease(
    MemoryPool* pool,
    uint64_t targetBytes) {
  const uint64_t freedBytes = shrinkPool(pool, targetBytes);
  if (freedBytes > 0) {
    source_->release(freedBytes);
  }
  return freedBytes;
}

} // namespace facebook::velox::memory
