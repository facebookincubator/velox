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

#include <cudf/contiguous_split.hpp>
#include <folly/container/F14Map.h>
#include <velox/exec/OutputBufferManager.h>
#include <velox/exec/Task.h>
#include <chrono>
#include <functional>
#include <string_view>
#include "velox/experimental/ucx-exchange/UcxQueues.h"

namespace facebook::velox::ucx_exchange {

class UcxOutputQueueManager : public exec::OutputBufferManager {
 public:
  /// Returns the process-wide output queue manager used by UCX producers and
  /// exchange servers.
  static const std::shared_ptr<UcxOutputQueueManager>& getInstanceRef();

  /// How long a Pending output queue that no server waits on lives, after it
  /// was created, its last server left or a destination was Released, before
  /// the sweep of initializeTask() drops it.
  static constexpr std::chrono::milliseconds kPendingTimeout{60'000};

  // Public to match DefaultOutputBufferManager and support direct unit tests.
  // Production UcxPartitionedOutput operators require getInstanceRef().
  UcxOutputQueueManager() : UcxOutputQueueManager(kPendingTimeout) {}

  /// Creates a manager whose sweep drops Pending output queues idle for longer
  /// than 'pendingTimeout'. Tests shorten it.
  explicit UcxOutputQueueManager(std::chrono::milliseconds pendingTimeout)
      : pendingTimeout_(pendingTimeout) {}

  // no copy constructor.
  UcxOutputQueueManager(const UcxOutputQueueManager&) = delete;
  // no copy assignment.
  UcxOutputQueueManager& operator=(const UcxOutputQueueManager&) = delete;

  /// @brief Initializes a task and creates the output queue associated with
  /// it. Initializes the task's Pending output queue in place, of any age, or a
  /// new one if the task ID is absent or Removed. If the initialization throws,
  /// the output queue stays Pending and, once removed, lives as long as 'task'.
  /// First sweeps the output queues of other tasks: drops each Removed one
  /// whose Task is gone and that has no bound server, together with the task's
  /// cancellation in IntraNodeTransferRegistry, and each Pending one that has
  /// no bound server and has been idle for longer than the pending timeout
  /// (see kPendingTimeout), unless its initialization failed and its Task
  /// lives.
  /// @param task The task.
  /// @param kind The output mode (partitioned, broadcast, etc.)
  /// @param numDestinations The number of destinations (partitions) of this
  /// task.
  /// @param numDrivers The number of drivers that contribute data to the output
  /// queue. Used to recognize when the output is complete.
  /// @param transportOptions Opaque per-node transport configuration carried on
  /// the PartitionedOutputNode. Unused: UCX takes its settings from CudfConfig
  /// and the communicator, so there is nothing node-scoped to apply yet.
  void initializeTask(
      std::shared_ptr<exec::Task> task,
      core::PartitionedOutputNode::Kind kind,
      int numDestinations,
      int numDrivers,
      const std::string& transportOptions = {}) override;

  /// @brief Updates the number of destination buffers for a task.
  /// For broadcast mode, new destinations are backfilled with previously
  /// broadcast data.
  bool updateOutputBuffers(
      const std::string& taskId,
      int numBuffers,
      bool noMoreBuffers) override;

  /// @brief Enqueues a cudf packed column into the queue.
  /// @param taskId The unique task Id.
  /// @param destination The destination (partition, queue number) into which
  /// the data is queued.
  /// @param txData The data to enqueue.
  /// @param numRows The number of rows in the data. Supplied by the producer
  /// rather than read back from 'txData', which cannot report a row count once
  /// it has no columns.
  void enqueue(
      std::string_view taskId,
      int destination,
      std::unique_ptr<cudf::packed_columns> txData,
      vector_size_t numRows);

  /// @brief Checks if the queue for a task is over capacity.
  /// Should be called after enqueueing all partitions for a batch.
  /// @param taskId The unique task Id.
  /// @param future Output parameter - populated with a future if blocked.
  /// @return True if blocked (queue over capacity), false otherwise.
  bool checkBlocked(std::string_view taskId, ContinueFuture* future);

  /// @brief Indicates that no more data will be coming for this task.
  void noMoreData(std::string_view taskId);

  /// @returns true if noMoreData has been called and all the accumulated data
  /// have been fetched and acknowledged.
  bool isFinished(std::string_view taskId);

  /// Releases 'destination' without its consumer: a producer that discards its
  /// output, as UcxPartitionedOutput does on rmm::bad_alloc, decides a
  /// producer error for an Open or Unpublished destination, which its reader
  /// gets; the server calls it once the send of the end message completed,
  /// which leaves the Ended destination's clean end. Unlike
  /// OutputBuffer::deleteResults(), it is not how a consumer that is done
  /// leaves: that is consumerGone().
  void deleteResults(std::string_view taskId, int destination);

  /// @brief bindReader() followed by UcxOutputQueue::getData() for a remote
  /// reader. Never releases the reader it binds. Used by tests only.
  /// @param taskId The unique taskId.
  /// @param destination The destination.
  /// @param notify The callback function.
  void getData(std::string_view taskId, int destination, ReaderCallback notify);

  /// Finds or creates the output queue for 'taskId' and counts a bound reader.
  /// Never returns null: a Removed output queue is returned as is. A server
  /// binds once and sends every later call to that output queue, so that it
  /// never reaches a task that reuses the ID. Registers 'onReleased', if not
  /// null, with
  /// UcxOutputQueue::setOnReleased(). Does not throw, since it runs inside a
  /// UCX callback.
  std::shared_ptr<UcxOutputQueue> bindReader(
      std::string_view taskId,
      int destination,
      std::function<void()> onReleased);

  /// Releases 'destination' of task 'taskId' because its consumer sent the
  /// close message or its endpoint closed. The close can arrive before the
  /// handshake and before the task initializes, so for an unknown task it
  /// creates a Pending output queue with 'destination' Released. The task
  /// claims it when it initializes, a task that reuses the ID of a removed and
  /// swept task included; otherwise the sweep of initializeTask() drops it.
  void consumerGone(std::string_view taskId, int destination);

  /// Unbinds a reader. Erases a Pending output queue that has no bound reader
  /// left and no Released destination. A Pending output queue that must stay
  /// is dropped by a later sweep, once it has no bound reader and has been idle
  /// for longer than the pending timeout. Does not throw.
  void releaseReader(
      const std::shared_ptr<UcxOutputQueue>& outputQueue,
      int destination);

  /// Returns the number of servers bound to the output queue of 'taskId', or 0
  /// if the task has none. Used by tests only.
  int32_t numBoundReaders(std::string_view taskId);

  /// Returns true if the given task can use intra-node transfer.
  /// Returns false if the task is not yet initialized (a Pending output queue
  /// created by early sink connections) or if the task uses broadcast mode
  /// (broadcast shares packed_columns across destinations — the intra-node
  /// source's destructive move would corrupt data for other servers).
  bool canUseIntraNode(std::string_view taskId);

  /// Fails the producer task 'taskId' with 'error' if its output queue is
  /// Active on this worker; otherwise only logs 'error'. Calls
  /// failTaskOnExecutor() with no lock held.
  void failTask(std::string_view taskId, std::string_view error);

  /// Posts Task::setError(error) to the executor of the task's query and
  /// returns, so that the task's teardown, which Task::setError() runs
  /// synchronously, does not run on the caller's thread, such as the
  /// Communicator thread. The posted function holds 'task'. A producer
  /// task runs in parallel mode, so its query has an executor; without one this
  /// only logs 'error', and so does an executor that rejects the post: this
  /// must not throw inside a UCX callback.
  static void failTaskOnExecutor(
      std::shared_ptr<exec::Task> task,
      std::string error);

  /// @brief Makes the task's output queue Removed, creating it if absent, so
  /// that a later reader finds the removal. Reads the task's final state and
  /// error and passes them to UcxOutputQueue::remove(), which decides every
  /// destination's end, and then cancels the task in IntraNodeTransferRegistry
  /// with that outcome. Erases no other output queue: the sweep of
  /// initializeTask() does.
  void removeTask(const std::string& taskId) override;

  /// @brief Returns the queue statistics of the queue associated with the given
  /// task. Returns nullopt when the specified output queue doesn't exist.
  std::optional<exec::OutputBuffer::Stats> stats(
      const std::string& taskId) override;

  bool updateNumDrivers(const std::string& taskId, uint32_t newNumDrivers)
      override;

  std::optional<double> getUtilization(const std::string& taskId) override;

  std::optional<bool> isOverutilized(const std::string& taskId) override;

  std::string toString(const std::string& taskId) override;

 private:
  // Returns the Pending or Active output queue of a task, or null. Every method
  // that Velox calls looks up through it, so that a Removed task is absent to
  // Velox.
  std::shared_ptr<UcxOutputQueue> getQueueIfExists(std::string_view taskId);

  // Same as getQueueIfExists(), but throws if there is no such output queue.
  std::shared_ptr<UcxOutputQueue> getQueue(std::string_view taskId);

  using OutputQueueMap =
      folly::F14FastMap<std::string, std::shared_ptr<UcxOutputQueue>>;

  // Erases from 'outputQueues' the Removed output queues whose Task is gone and
  // that have no bound server, and the Pending ones with no bound server that
  // have been idle for longer than 'pendingTimeout_', except the output queue
  // of 'initializingTaskId'. Moves them to 'dropped' for the caller to destroy
  // after the manager's lock is released. Requires the manager's lock; checks
  // the state lock-free first, so that live output queues are never locked.
  void sweepLocked(
      OutputQueueMap& outputQueues,
      const std::string& initializingTaskId,
      std::vector<std::shared_ptr<UcxOutputQueue>>& dropped);

  // How long a Pending output queue with no bound server lives.
  const std::chrono::milliseconds pendingTimeout_;

  // One output queue per task ID, from the first contact to its erasure. The
  // lock only adds and erases output queues; it is taken before an output
  // queue's lock.
  folly::Synchronized<OutputQueueMap, std::mutex> outputQueues_;
};

} // namespace facebook::velox::ucx_exchange
