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
#include "velox/experimental/ucx-exchange/IntraNodeTransferRegistry.h"
#include <glog/logging.h>

#include <vector>

namespace facebook::velox::ucx_exchange {

/* static */
std::shared_ptr<IntraNodeTransferRegistry>
IntraNodeTransferRegistry::getInstance() {
  // In C++11, the static local variable is guaranteed to only be initialized
  // once even in a multi-threaded context.
  static std::shared_ptr<IntraNodeTransferRegistry> instance =
      std::shared_ptr<IntraNodeTransferRegistry>(
          new IntraNodeTransferRegistry());
  return instance;
}

std::future<void> IntraNodeTransferRegistry::publish(
    const IntraNodeTransferKey& key,
    std::shared_ptr<cudf::packed_columns> data,
    vector_size_t numRows,
    bool atEnd,
    ChannelOutcome outcome) {
  std::shared_ptr<IntraNodeTransferEntry> entry;
  std::future<void> future;
  bool entryExisted;
  size_t registrySize;

  bool cancelled = false;
  {
    std::lock_guard<std::mutex> lock(mutex_);

    // If the task was already cancelled (removeTask was called), don't create
    // a registry entry. A source polling for it reads the cancellation's
    // outcome instead of this transfer, so return an already-fulfilled future
    // for the server not to wait for a read that never happens.
    if (cancelledTasks_.count(key.taskId)) {
      cancelled = true;
    } else {
      // Check if entry already exists (source may have started waiting)
      auto it = registry_.find(key);
      entryExisted = (it != registry_.end());
      if (entryExisted) {
        entry = it->second;
      } else {
        entry = std::make_shared<IntraNodeTransferEntry>();
        registry_[key] = entry;
      }
      registrySize = registry_.size();
    }
  }

  if (cancelled) {
    VLOG(2) << "[INTRA-REG] publish skipped (task cancelled): task="
            << key.taskId << " dest=" << key.destination
            << " seq=" << key.sequenceNumber;
    std::promise<void> p;
    p.set_value();
    return p.get_future();
  }

  // Update the entry with data (under entry's own mutex)
  {
    std::lock_guard<std::mutex> entryLock(entry->entryMutex);
    entry->data = std::move(data);
    entry->numRows = numRows;
    entry->atEnd = atEnd;
    entry->outcome = std::move(outcome);
    entry->ready = true;
    // Get the future while holding the lock to avoid race with consumer
    future = entry->retrievedPromise.get_future();
  }

  VLOG(2) << "[INTRA-REG] publish: task=" << key.taskId
          << " dest=" << key.destination << " seq=" << key.sequenceNumber
          << " atEnd=" << atEnd << " entryExisted=" << entryExisted
          << " registrySize=" << registrySize;

  return future;
}

std::optional<IntraNodeTransferResult> IntraNodeTransferRegistry::poll(
    const IntraNodeTransferKey& key) {
  std::shared_ptr<IntraNodeTransferEntry> entry;
  IntraNodeTransferResult result;
  {
    // One critical section from lookup to erase, so that cancelTask() and
    // cancelTransfer() either find the entry still here or not at all, and
    // never complete its promise while this poll reads it.
    std::lock_guard<std::mutex> lock(mutex_);

    // Check if this task has been cancelled (producer removed).
    if (auto cancelled = cancelledTasks_.find(key.taskId);
        cancelled != cancelledTasks_.end()) {
      VLOG(2) << "[INTRA-REG] poll cancelled: task=" << key.taskId
              << " dest=" << key.destination << " seq=" << key.sequenceNumber;
      return IntraNodeTransferResult{
          .data = nullptr,
          .numRows = 0,
          .atEnd = true,
          .outcome = cancelled->second};
    }

    auto it = registry_.find(key);
    if (it == registry_.end()) {
      // No entry yet - server hasn't published
      VLOG(3) << "[INTRA-REG] poll miss (no entry): task=" << key.taskId
              << " dest=" << key.destination << " seq=" << key.sequenceNumber
              << " registrySize=" << registry_.size();
      return std::nullopt;
    }
    entry = it->second;
    {
      std::lock_guard<std::mutex> entryLock(entry->entryMutex);
      if (!entry->ready) {
        // Entry exists but data not ready yet
        VLOG(3) << "[INTRA-REG] poll miss (not ready): task=" << key.taskId
                << " dest=" << key.destination << " seq=" << key.sequenceNumber;
        return std::nullopt;
      }
      result.data = std::move(entry->data);
      result.numRows = entry->numRows;
      result.atEnd = entry->atEnd;
      result.outcome = std::move(entry->outcome);
    }
    registry_.erase(it);
  }

  // The entry left the registry above, so no cancellation can complete the
  // promise any more. publish() took the future before it marked the entry
  // ready.
  entry->retrievedPromise.set_value();

  VLOG(2) << "[INTRA-REG] poll hit: task=" << key.taskId
          << " dest=" << key.destination << " seq=" << key.sequenceNumber
          << " atEnd=" << result.atEnd;

  return result;
}

namespace {
// Frees the data of an entry that left the registry unread and completes its
// retrieval promise, so that its server stops waiting. Called without the
// registry's lock.
void dropEntry(IntraNodeTransferEntry& entry) {
  std::shared_ptr<cudf::packed_columns> data;
  {
    std::lock_guard<std::mutex> entryLock(entry.entryMutex);
    data = std::move(entry.data);
    try {
      entry.retrievedPromise.set_value();
    } catch (const std::future_error&) {
      // Promise already satisfied — safe to ignore.
    }
  }
}
} // namespace

void IntraNodeTransferRegistry::cancelTask(
    std::string_view taskId,
    ChannelOutcome outcome) {
  std::vector<std::shared_ptr<IntraNodeTransferEntry>> entriesToFulfill;

  {
    std::lock_guard<std::mutex> lock(mutex_);
    cancelledTasks_.try_emplace(std::string{taskId}, std::move(outcome));

    // Clean up any existing registry entries for this task so servers
    // waiting on the retrieved-promise don't hang.
    for (auto it = registry_.begin(); it != registry_.end();) {
      if (it->first.taskId == taskId) {
        entriesToFulfill.push_back(it->second);
        it = registry_.erase(it);
      } else {
        ++it;
      }
    }
  }

  // Fulfill promises outside the lock to avoid potential deadlocks.
  for (auto& entry : entriesToFulfill) {
    dropEntry(*entry);
  }

  VLOG(2) << "[INTRA-REG] cancelTask: task=" << taskId
          << " entriesCleaned=" << entriesToFulfill.size();
}

void IntraNodeTransferRegistry::cancelTransfer(
    const IntraNodeTransferKey& key) {
  std::shared_ptr<IntraNodeTransferEntry> entry;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = registry_.find(key);
    if (it == registry_.end()) {
      return;
    }
    entry = std::move(it->second);
    registry_.erase(it);
  }
  dropEntry(*entry);
  VLOG(2) << "[INTRA-REG] cancelTransfer: task=" << key.taskId
          << " dest=" << key.destination << " seq=" << key.sequenceNumber;
}

void IntraNodeTransferRegistry::clearCancelledTask(std::string_view taskId) {
  std::lock_guard<std::mutex> lock(mutex_);
  cancelledTasks_.erase(std::string{taskId});
}

} // namespace facebook::velox::ucx_exchange
