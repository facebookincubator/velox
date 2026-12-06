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
#include <folly/Synchronized.h>
#include <ucxx/api.h>
#include <ucxx/utils/ucx.h>
#include <velox/exec/Task.h>
#include <velox/experimental/ucx-exchange/UcxOutputQueueManager.h>
#include <chrono>
#include <future>
#include <memory>
#include <mutex>
#include <string_view>
#include <tuple>
#include "velox/common/EnumDeclare.h"
#include "velox/common/EnumDefine.h"
#include "velox/experimental/ucx-exchange/CommElement.h"
#include "velox/experimental/ucx-exchange/EndpointRef.h"
#include "velox/experimental/ucx-exchange/PartitionKey.h"

namespace facebook::velox::ucx_exchange {

class UcxExchangeServer
    : public CommElement,
      public std::enable_shared_from_this<UcxExchangeServer> {
 public:
  // Public for logging, the VELOX_DEFINE_EMBEDDED_ENUM_NAME names map and
  // tests, which check getState().
  enum class ServerState : uint32_t {
    Created,
    ReadyToTransfer,
    WaitingForDataFromQueue,
    DataReady,
    WaitingForSendComplete,
    WaitingForIntraNodeRetrieve,
    Done,
  };

  VELOX_DECLARE_EMBEDDED_ENUM_NAME(ServerState);

  /// @brief Factory method to create a UcxExchangeServer.
  /// @param communicator The Communicator instance.
  /// @param endpointRef The endpoint reference for UCXX communication.
  /// @param key The partition key identifying the data to serve.
  /// @param isIntraNodeTransfer True if the source runs in this process: the
  ///        Acceptor found the handshake's worker ID equal to its own, with
  ///        cudf.intra_node_exchange on.
  /// @param channelId The channel ID that the source sent in its handshake,
  ///        the upper 32 bits of the metadata and data tags.
  static std::shared_ptr<UcxExchangeServer> create(
      const std::shared_ptr<Communicator> communicator,
      std::shared_ptr<EndpointRef> endpointRef,
      const PartitionKey& key,
      bool isIntraNodeTransfer,
      uint32_t channelId);

  void process() override;

  /// Releases the destination, since its consumer is gone, and closes. Called
  /// on the Communicator thread.
  void onEndpointClosed(std::string_view reason) override;

  /// Fails the producer task with 'error', as a failed send does, and closes.
  /// The consumer is still there and has not received the destination's
  /// results. Called on the Communicator thread.
  void onElementFailed(std::string_view error) override;

  /// Cancels the outstanding requests and the intra-node transfer that no
  /// source read, unbinds from the producer task's output queue
  /// and unregisters from the Communicator and the endpoint. Decides nothing
  /// about the destination. Called on the Communicator thread. A second call
  /// does nothing.
  void close();

  std::string toString();

  /// Returns the task and destination this server serves. Used by tests only.
  const PartitionKey& getPartitionKey() const {
    return partitionKey_;
  }

  /// @brief Returns true if this server detected same-node with the source.
  bool isIntraNodeTransfer() const {
    return isIntraNodeTransfer_;
  }

  /// Returns the state of this server. Public for tests, which wait for a
  /// server to reach a state.
  ServerState getState() const {
    return state_.load(std::memory_order_seq_cst);
  }

 private:
  explicit UcxExchangeServer(
      const std::shared_ptr<Communicator> communicator,
      std::shared_ptr<EndpointRef> endpointRef,
      const PartitionKey& key,
      bool isIntraNodeTransfer,
      uint32_t channelId);

  // @return A shared pointer to itself, or null if no shared pointer owns it.
  std::shared_ptr<UcxExchangeServer> getSelfPtr();

  // Holds a send's buffer until the send completes, and its status.
  struct MetaSendContext;
  struct DataSendContext;

  // @brief Sends metadata and data to the connected receiver.
  void sendData();

  // Acts on the statuses that the completions of the current sends recorded.
  // Called by process() in WaitingForSendComplete, with no lock held.
  void onSendsCompleted();

  // Reports a send that did not complete with UCS_OK to the output queue, by
  // its cause, and fails the producer task if the output queue says so. Called
  // by process() with no lock held.
  void onSendFailed(ucs_status_t status);

  // Returns true if the endpoint to the consumer is open.
  bool isEndpointAlive() const;

  // Acts once on the Release of the destination: by the consumer's close, a
  // lost handshake response, the deletion of its results, or an error. On the
  // UCX path with a live endpoint, the server lets the sends in flight
  // complete, and then sends the end message with the outcome that the output
  // queue decided. After a consumer's close, that end message acknowledges
  // the close, and the consumer drains its channel up to it. An intra-node
  // server, a server that is Done, and one whose endpoint is not alive close
  // at once. Returns false if the server closed. Called by process() with no
  // lock held.
  bool onDestinationReleased();

  // Frees the chunk taken but not sent, and makes the end message the next
  // send, with the outcome that the output queue decided for the Released
  // destination: clean after a consumer's close, the producer's error after a
  // Release with an error. Called with no lock held.
  void prepareCloseAck();

  // Releases the destination as for a send that failed while the endpoint
  // stayed open, and fails the producer task with an error that names
  // 'reason' if the output queue decides one. Called with no lock held.
  void failProducer(std::string_view reason);

  // @brief Completion handler for intra-node transfer after source retrieves
  // data.
  void onIntraNodeRetrieveComplete();

  // @brief Sets the new state of this exchange server using
  // sequential consistency. Logs transitions at VLOG(2).
  // @param newState the new state of the UcxExchangeServer.
  void setState(ServerState newState);

  const PartitionKey partitionKey_;

  // The channel ID that the source sent in its handshake, the upper 32 bits of
  // the metadata and data tags.
  const uint32_t channelId_;

  // True if the source runs in this process, as the Acceptor decided from the
  // handshake's worker ID. When true, data is passed via
  // IntraNodeTransferRegistry instead of UCXX transfer.
  bool isIntraNodeTransfer_{false};

  std::atomic<ServerState> state_;
  std::shared_ptr<cudf::packed_columns> dataPtr_{nullptr};
  // Logical rows in 'dataPtr_', taken from the output queue rather than from
  // the packed table, which reports zero rows when it has no columns.
  vector_size_t dataNumRows_{0};
  // How the output queue ended the channel. Sent in the end message once
  // 'dataPtr_' is null. Protected by dataMutex_.
  ChannelOutcome endOutcome_;
  // Protects dataPtr_, which the getData() callback sets on another thread.
  // UCX can complete a send inline, inside the tagSend() that sendData()
  // calls with this lock held, so send completions never take it.
  std::mutex dataMutex_;
  std::atomic<bool> closed_{false};

  // Set when the destination was Released, by a kStop step or the output
  // queue's onReleased callback, either of which may run on any thread.
  // process() then sends the end message or closes, and a step that arrives
  // later is dropped; close() leaves the sends in flight to complete.
  std::atomic<bool> released_{false};

  // True once process() acted on 'released_' by preparing the end message,
  // which acknowledges a consumer's close or carries the error of the Release:
  // it is the next send, or follows the sends in flight. A second Release or
  // close message changes nothing. Touched on the Communicator thread only.
  bool acknowledgingClose_{false};

  // The current sends: the metadata or end message, and the chunk's data. A
  // null 'dataContext_' while WaitingForSendComplete means the end message is
  // the only send. Touched on the Communicator thread only.
  std::shared_ptr<MetaSendContext> metaContext_;
  std::shared_ptr<DataSendContext> dataContext_;

  // Future for intra-node transfer - signaled when source retrieves data, or
  // when the transfer or the producer task is cancelled. Valid while the
  // transfer is published and not processed.
  std::future<void> intraNodeRetrieveFuture_;

  // For intra-node transfer: true if the last published entry was atEnd.
  bool intraNodeAtEndPublished_{false};

  uint32_t sequenceNumber_{0};
  uint32_t intraNodePollCount_{0};

  // The outstanding requests - there can only be one outstanding request
  // of each type at any point in time.
  // NOTE: The request owns/holds references to the upcall function
  // and must therefore exist until the upcall is done. A replaced request goes
  // to Communicator::deferRequestCleanup(), which frees it once it completed.
  std::shared_ptr<ucxx::Request> metaRequest_{nullptr};
  std::shared_ptr<ucxx::Request> dataRequest_{nullptr};

  std::chrono::time_point<std::chrono::high_resolution_clock> sendStart_;
  std::size_t bytes_{0};

  std::shared_ptr<UcxOutputQueueManager> queueMgr_;

  // The output queue of the producer task, bound once in create(). Every call
  // for the task's data goes to it, so that a task that reuses the ID is never
  // reached.
  std::shared_ptr<UcxOutputQueue> outputQueue_;
};

} // namespace facebook::velox::ucx_exchange
