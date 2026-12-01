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

#include <string>
#include <string_view>

#include <folly/container/F14Map.h>
#include <folly/dynamic.h>

#include "velox/common/base/Exceptions.h"
#include "velox/common/base/RuntimeMetrics.h"

namespace facebook::velox::exec {

/// Control-plane interface for a task's receive side over one exchange
/// transport. Implementations own the set of producers a pipeline reads from
/// and provide the operations by which Task drives them.
///
/// Page data is transport-specific and deliberately absent from this
/// interface. ExchangeTransportRegistry pairs each client with an operator
/// factory that understands its data plane.
///
/// Control-plane operations must be thread-safe because Task adds remote tasks
/// while drivers consume data. Task may call addRemoteTaskId() and
/// noMoreRemoteTasks() while holding a Task lock, so they must not call back
/// into the Task synchronously. Status accessors provide best-effort snapshots
/// for diagnostics.
class ExchangeClient {
 public:
  virtual ~ExchangeClient() = default;

  /// Starts fetching data from the upstream task identified by 'remoteTaskId'.
  /// If close() has been called already, notifies the upstream task that its
  /// data is no longer needed. Repeated calls with the same 'remoteTaskId' are
  /// ignored.
  virtual void addRemoteTaskId(std::string_view remoteTaskId) = 0;

  /// Signals that all remote tasks have been added. A terminated task may still
  /// add remote tasks so the client can release them. Repeated calls are
  /// ignored. Must not throw.
  virtual void noMoreRemoteTasks() = 0;

  /// Releases the producers and unblocks consumers. Idempotent. Must not throw.
  virtual void close() = 0;

  /// Returns true if the client implements requestBarrier() and
  /// releaseBarrier().
  virtual bool supportsBarrier() const {
    return false;
  }

  /// Puts a barrier after the remote tasks added so far. Each consumer gets the
  /// barrier once, after all data of those remote tasks. Remote tasks added
  /// later, and noMoreRemoteTasks(), take effect at releaseBarrier(). Called
  /// under the Task lock.
  virtual void requestBarrier() {
    VELOX_UNSUPPORTED(
        "Barriers are not supported by exchange client: {}", toString());
  }

  /// Starts reading the remote tasks added since requestBarrier(). Called
  /// under the Task lock.
  virtual void releaseBarrier() {
    VELOX_UNSUPPORTED(
        "Barriers are not supported by exchange client: {}", toString());
  }

  /// Returns runtime statistics aggregated across all producers.
  /// Implementations are expected to report background CPU time as a metric
  /// named Operator::kBackgroundCpuTimeNanos.
  virtual folly::F14FastMap<std::string, RuntimeMetric> stats() const = 0;

  /// Returns a human-readable description of the producers, for logging.
  virtual std::string toString() const = 0;

  /// Returns the client state as JSON, for the task's /v1/task endpoint.
  virtual folly::dynamic toJson() const = 0;
};

} // namespace facebook::velox::exec
