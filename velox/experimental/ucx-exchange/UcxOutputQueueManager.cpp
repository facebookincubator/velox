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
// Assisted by watsonx Code Assistant
#include "velox/experimental/ucx-exchange/UcxOutputQueueManager.h"
#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/io/types.hpp>
#include <cudf/table/table.hpp>
#include <rmm/exec_policy.hpp>
#include "velox/experimental/ucx-exchange/IntraNodeTransferRegistry.h"

namespace facebook::velox::ucx_exchange {

/* static */
const std::shared_ptr<UcxOutputQueueManager>&
UcxOutputQueueManager::getInstanceRef() {
  // In C++11, the static local variable is guaranteed to only be initialized
  // once even in a multi-threaded context.
  static const std::shared_ptr<UcxOutputQueueManager> instance =
      std::make_shared<UcxOutputQueueManager>();
  return instance;
}

void UcxOutputQueueManager::initializeTask(
    std::shared_ptr<exec::Task> task,
    core::PartitionedOutputNode::Kind kind,
    int numDestinations,
    int numDrivers,
    const std::string& /*transportOptions*/) {
  VELOX_CHECK_NOT_NULL(task);
  VELOX_CHECK_GE(numDestinations, 0);
  VELOX_CHECK_GE(numDrivers, 0);
  const auto& taskId = task->taskId();
  std::vector<UcxDataAvailable> notifications;
  std::shared_ptr<UcxOutputQueue> initializedQueue;
  queues_.withLock([&](auto& queues) {
    auto it = queues.find(taskId);
    if (it == queues.end()) {
      initializedQueue = std::make_shared<UcxOutputQueue>(
          std::move(task), numDestinations, numDrivers, kind);
      queues[taskId] = initializedQueue;
    } else {
      initializedQueue = it->second;
      if (!it->second->initialize(
              task, numDestinations, numDrivers, kind, notifications)) {
        VELOX_FAIL(
            "Registering a cudf output queue for pre-existing taskId {}",
            taskId);
      }
    }
    // Publish queue and lifecycle markers under the same lock. A concurrent
    // removeTask() must not be undone by clearing its tombstones afterwards.
    // Lock order is queues_ followed by removedTasks_.
    removedTasks_.withLock([&](auto& removed) { removed.erase(taskId); });
    IntraNodeTransferRegistry::getInstance()->clearCancelledTask(taskId);
  });
  // A transport failure can precede task creation. Publish it before any
  // ready callback can delete the final output and mark the task successful.
  initializedQueue->propagateError();
  if (kind == core::PartitionedOutputNode::Kind::kPartitioned &&
      !notifications.empty()) {
    VLOG(1) << "UCX reader requests outside partitioned destinations: task="
            << taskId << " rejected=" << notifications.size();
  }
  for (auto& notification : notifications) {
    notification.notify();
  }
}

bool UcxOutputQueueManager::updateOutputBuffers(
    const std::string& taskId,
    int numBuffers,
    bool noMoreBuffers) {
  if (auto queue = getQueueIfExists(taskId)) {
    queue->updateOutputBuffers(numBuffers, noMoreBuffers);
    return true;
  }
  return false;
}

void UcxOutputQueueManager::enqueue(
    std::string_view taskId,
    int destination,
    std::unique_ptr<cudf::packed_columns> txData,
    vector_size_t numRows) {
  if (auto queue = getQueueIfActive(taskId)) {
    queue->enqueue(destination, std::move(txData), numRows);
  }
}

bool UcxOutputQueueManager::checkBlocked(
    std::string_view taskId,
    ContinueFuture* future) {
  if (auto queue = getQueueIfActive(taskId)) {
    return queue->checkBlocked(future);
  }
  return false;
}

void UcxOutputQueueManager::noMoreData(std::string_view taskId) {
  if (auto queue = getQueueIfActive(taskId)) {
    queue->noMoreData();
  }
}

bool UcxOutputQueueManager::isFinished(std::string_view taskId) {
  if (auto queue = getQueueIfActive(taskId)) {
    return queue->isFinished();
  }
  return true;
}

void UcxOutputQueueManager::deleteResults(
    std::string_view taskId,
    int destination) {
  if (auto queue = getQueueIfExists(taskId)) {
    queue->deleteResults(destination);
  }
}

std::shared_ptr<UcxOutputQueue> UcxOutputQueueManager::getData(
    std::string_view taskId,
    int destination,
    UcxDataAvailableCallback notify) {
  auto outputQueue = getOrCreateQueueForExchange(taskId);
  if (!outputQueue) {
    notify(nullptr, /*numRows=*/0, {});
    return nullptr;
  }
  outputQueue->getData(destination, std::move(notify));
  return outputQueue;
}

std::shared_ptr<UcxOutputQueue>
UcxOutputQueueManager::getOrCreateQueueForExchange(std::string_view taskId) {
  std::shared_ptr<UcxOutputQueue> outputQueue;
  std::string taskIdStr{taskId};
  queues_.withLock([&](auto& queues) {
    auto it = queues.find(taskIdStr);
    if (it == queues.end()) {
      // Check if the task was already removed. If so, don't re-create a
      // placeholder — the task is dead and any server calling getData() is a
      // stale leftover. Re-creating would produce an undersized queue that
      // crashes when deleteResults() is called for other destinations.
      if (removedTasks_.withLock(
              [&](auto& removed) { return removed.count(taskIdStr) > 0; })) {
        VLOG(2) << "[QUEUE-MGR] task=" << taskId
                << " getData ignored (task already removed)";
        return;
      }
      // create the queue structures such that the notify callback can be
      // stored. It will be later initialized once the task is being created.
      VLOG(2)
          << "[QUEUE-MGR] task=" << taskId
          << " creating placeholder queue (server arrived before task init)";
      outputQueue = std::make_shared<UcxOutputQueue>(nullptr, 0, 0);
      queues[taskIdStr] = outputQueue;
    } else {
      // queue exists.
      outputQueue = it->second;
    }
  });
  return outputQueue;
}

bool UcxOutputQueueManager::canUseIntraNode(std::string_view taskId) {
  auto queue = getQueueIfExists(taskId);
  return queue && queue->isInitialized() &&
      queue->kind() != core::PartitionedOutputNode::Kind::kBroadcast;
}

void UcxOutputQueueManager::removeTask(const std::string& taskId) {
  std::string taskIdStr{taskId};
  auto queue =
      queues_.withLock([&](auto& queues) -> std::shared_ptr<UcxOutputQueue> {
        auto it = queues.find(taskIdStr);
        if (it == queues.end()) {
          // Idempotent removal must retain the tombstone. Otherwise a stale
          // server can recreate a zombie placeholder after a second cleanup.
          // initializeTask() is the sole operation that re-enables task IDs.
          removedTasks_.withLock(
              [&](auto& removed) { removed.insert(taskIdStr); });
          IntraNodeTransferRegistry::getInstance()->cancelTask(taskId);
          return nullptr;
        }
        auto taskQueue = it->second;
        queues.erase(it);
        // Insert into removedTasks_ while still holding the queues_ lock
        // to prevent getData() from seeing a gap between erase and insert,
        // which would cause it to create a zombie placeholder queue.
        removedTasks_.withLock(
            [&](auto& removed) { removed.insert(taskIdStr); });
        // Serialize the matching intra-node tombstone with queue removal. This
        // gives initializeTask() and removeTask() one consistent lifecycle
        // order even when they race on a reused ID.
        IntraNodeTransferRegistry::getInstance()->cancelTask(taskId);
        return taskQueue;
      });
  VLOG(2) << "[QUEUE-MGR] removeTask=" << taskId
          << " queueExists=" << (queue != nullptr);
  if (queue != nullptr) {
    queue->terminate();
  }
}

std::shared_ptr<UcxOutputQueue> UcxOutputQueueManager::getQueueIfExists(
    std::string_view taskId) {
  std::string taskIdStr{taskId};
  return queues_.withLock([&](auto& queues) {
    auto it = queues.find(taskIdStr);
    return it == queues.end() ? nullptr : it->second;
  });
}

std::shared_ptr<UcxOutputQueue> UcxOutputQueueManager::getQueueIfActive(
    std::string_view taskId) {
  std::string taskIdStr{taskId};
  return queues_.withLock([&](auto& queues) -> std::shared_ptr<UcxOutputQueue> {
    if (auto it = queues.find(taskIdStr); it != queues.end()) {
      return it->second;
    }
    // Keep absence and its lifecycle classification in one queues_ critical
    // section. Otherwise initializeTask() can publish between two independent
    // lookups and make an active, reused task ID look unknown.
    const bool removed = removedTasks_.withLock(
        [&](auto& removedTasks) { return removedTasks.count(taskIdStr) > 0; });
    VELOX_CHECK(removed, "Output cudf queue for task not found: {}", taskId);
    return nullptr;
  });
}

std::shared_ptr<UcxOutputQueue> UcxOutputQueueManager::getQueue(
    std::string_view taskId) {
  std::string taskIdStr{taskId};
  return queues_.withLock([&](auto& queues) {
    auto it = queues.find(taskIdStr);
    VELOX_CHECK(
        it != queues.end(), "Output cudf queue for task not found: {}", taskId);
    return it->second;
  });
}

std::optional<exec::OutputBuffer::Stats> UcxOutputQueueManager::stats(
    const std::string& taskId) {
  auto queue = getQueueIfExists(taskId);
  if (queue != nullptr) {
    return queue->stats();
  }
  return std::nullopt;
}

bool UcxOutputQueueManager::updateNumDrivers(
    const std::string& taskId,
    uint32_t newNumDrivers) {
  if (auto queue = getQueueIfExists(taskId)) {
    queue->updateNumDrivers(newNumDrivers);
    return true;
  }
  return false;
}

std::optional<double> UcxOutputQueueManager::getUtilization(
    const std::string& taskId) {
  auto queue = getQueueIfExists(taskId);
  if (queue == nullptr) {
    return std::nullopt;
  }
  return queue->getUtilization();
}

std::optional<bool> UcxOutputQueueManager::isOverutilized(
    const std::string& taskId) {
  auto queue = getQueueIfExists(taskId);
  if (queue == nullptr) {
    return std::nullopt;
  }
  return queue->isOverutilized();
}

std::string UcxOutputQueueManager::toString(const std::string& taskId) {
  auto queue = getQueueIfExists(taskId);
  if (queue != nullptr) {
    return "UcxOutputQueue[" + taskId + "]";
  }
  return "UcxOutputQueue[" + taskId + " not found]";
}

} // namespace facebook::velox::ucx_exchange
