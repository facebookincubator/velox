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

#include <folly/container/F14Map.h>
#include <folly/container/F14Set.h>
#include <folly/hash/Hash.h>
#include <ucxx/api.h>
#include <chrono>
#include <cstdint>
#include <functional>
#include <mutex>
#include <random>
#include <string>
#include <string_view>
#include <vector>
#include "velox/common/future/VeloxPromise.h"
#include "velox/experimental/ucx-exchange/Acceptor.h"
#include "velox/experimental/ucx-exchange/CommElement.h"
#include "velox/experimental/ucx-exchange/WorkQueue.h"

namespace facebook::velox::ucx_exchange {

struct HostPort {
  std::string hostname;
  uint16_t port = 0;

  // Default and parameterized constructors
  HostPort() = default;
  HostPort(std::string h, uint16_t p) : hostname(std::move(h)), port(p) {}

  bool operator==(HostPort const& other) const noexcept = default;
};

/// Hash of HostPort, for the F14 map of endpoints.
struct HostPortHash {
  size_t operator()(HostPort const& hostPort) const noexcept {
    return folly::hash::hash_combine(hostPort.hostname, hostPort.port);
  }
};

class Communicator {
 public:
  const ucxx::AmReceiverCallbackOwnerType kAmCallbackOwner = "velox";
  /// The active-message ID of the handshake from protocol version 1 on. A
  /// worker of version 0 does not know it and drops the handshake.
  static constexpr ucxx::AmReceiverCallbackIdType kAmCallbackId{124};
  /// The active-message ID of the handshake of protocol version 0, whose
  /// handler only rejects.
  static constexpr ucxx::AmReceiverCallbackIdType kLegacyAmCallbackId{123};

  /// @brief Method to initialize the communicator and get a reference to it.
  /// @param port The port to listen on.
  /// @param coordinatorURL The URL of the coordinator
  /// @param future An optional future that will be set when the communicator
  /// is running and ready to accept connections.
  [[nodiscard]] static std::shared_ptr<Communicator> initAndGet(
      uint16_t port,
      std::string_view coordinatorURL,
      ContinueFuture* future = nullptr);

  /// @brief Method to get the Communicator reference
  static std::shared_ptr<Communicator> getInstance();

  /// @brief Destructor.
  ~Communicator();

  /// @brief Starts the Communicator
  void run();

  /// @brief Stops the Communicator
  void stop();

  /// @brief Registers a communication element with the communicator.
  /// This also automatically puts the element into the work queue.
  /// @param comms The element to register.
  void registerCommElement(std::shared_ptr<CommElement> comms);

  /// @brief Adds an already registered communication element to the work queue
  /// such that "process" will be called on it.
  /// @param comms The element to be added to the work queue.
  void addToWorkQueue(std::shared_ptr<CommElement> comms);

  /// @brief Unregisters a communication element
  /// @brief comms The communication element.
  void unregister(std::shared_ptr<CommElement> comms);

  /// @brief Associates a CommElement with an endpoint that connects to the
  /// given host and port. If no endpoint exists, then a new connected endpoint
  /// is created.
  /// @param commElement The commElement that will be associated with the
  /// endpoint reference on success.
  /// @param hostPort Identifies and existing endpoint or is used to create a
  /// new endpoint if none exists for this host and port.
  /// @returns The endpoint reference or null if no connection was possible.
  [[nodiscard]] std::shared_ptr<EndpointRef> assocEndpointRef(
      std::shared_ptr<CommElement> commElement,
      HostPort hostPort);

  /// @brief Removes an endpoint from the communicator. This is required when
  /// the endpoint has become stale since the other side has disappeared.
  /// Must be called on the Communicator thread, which owns the Acceptor's
  /// handle map.
  /// NOTE: This should NOT be called from within a UCX callback. Use
  /// deferEndpointCleanup() instead.
  void removeEndpointRef(std::shared_ptr<EndpointRef> ep);

  /// @brief Defers endpoint cleanup to the main progress loop.
  /// This MUST be used instead of removeEndpointRef when called from
  /// within a UCX callback, because UCX callbacks cannot call progress
  /// functions (which closeBlocking() does internally).
  /// @param ep The endpoint to be cleaned up later.
  void deferEndpointCleanup(std::shared_ptr<EndpointRef> ep);

  /// @brief Defers cleanup of a replaced or abandoned UCXX request to the
  /// main loop. Holds the request, and the buffers it references via its arg,
  /// until it completed, and then drops it in the loop, outside every UCX
  /// callback. Safe to call from a request's own completion callback. Must
  /// only be called from the Communicator thread.
  ///
  /// Never cancel a send that is handed here: UCP cannot cancel a send, and
  /// UCXX reports a cancelled active-message send complete while UCP still
  /// holds its header and data. A send stays here until UCP completes it: once
  /// sent, or once its endpoint failed or closed. A receive may be cancelled
  /// first: UCP then completes it at once, unless a message matched it already
  /// or the transport offloads tag matching.
  void deferRequestCleanup(std::shared_ptr<ucxx::Request> request);

  /// Runs 'action' on the Communicator thread, at the top of a later
  /// iteration of run(), outside every UCX callback. Safe to call from any
  /// thread, including from a UCX callback. Use it for work that must not run
  /// inside UCX progress.
  void postToLoop(std::function<void()> action);

  /// Fails 'element' with 'error' through onElementFailed(), so that its query
  /// fails. Ends the worker process if that throws too: an element that is
  /// neither ended nor failed would hang its query until the query's time
  /// limit, since none of the query's tasks reports a failure to the
  /// coordinator. Called on the Communicator thread.
  static void failElement(
      CommElement& element,
      std::string_view error) noexcept;

  /// Returns a channel ID that no live source on this worker uses, for the
  /// tags of a new source's channel. IDs come from a 32-bit counter that skips
  /// the IDs in use and 0, so an ID returns only after 2^32 allocations, and a
  /// stale message for a closed source does not reach a new one. Safe to call
  /// from any thread.
  uint32_t allocateChannelId();

  /// Makes 'channelId', which allocateChannelId() returned, free for reuse.
  /// Safe to call from any thread.
  void releaseChannelId(uint32_t channelId);

  /// Returns the URL of the coordinator, as given to initAndGet(). Not used in
  /// production or by tests.
  [[nodiscard]] const std::string& getCoordinatorUrl();

  /// @brief Get the listener's bound IP address. Not used in production or by
  /// tests: the Acceptor detects an intra-node transfer by comparing worker
  /// IDs, see getWorkerId().
  /// @returns The IP address string from the UCXX listener, or empty if not
  /// initialized.
  [[nodiscard]] std::string getListenerIp() const;

  /// @brief Get the listener's bound port. Used by tests only, to connect to
  /// this worker.
  /// @returns The port number from the UCXX listener.
  [[nodiscard]] uint16_t getListenerPort() const;

  /// @brief Get the unique worker ID for this Communicator instance.
  /// Used for intra-process detection: if two endpoints share the same
  /// workerId, they are in the same process and can use
  /// IntraNodeTransferRegistry instead of UCXX.
  uint64_t getWorkerId() const {
    return workerId_;
  }

  /// Returns true if the receive of close messages is posted and has not
  /// completed. Used by tests only: the test environment calls it after run()
  /// returned to check that the receive was cancelled before the worker is
  /// destroyed.
  bool hasPendingCloseReceive() const;

  /// Looks up the EndpointRef associated with a raw UCP endpoint handle.
  /// Used by the Acceptor's active-message callback to resolve the endpoint
  /// that received a handshake request.
  /// @returns The EndpointRef or nullptr if no mapping exists for the handle.
  [[nodiscard]] std::shared_ptr<EndpointRef> findEndpointRefByHandle(
      ucp_ep_h handle);

 private:
  Communicator() =
      default; // Private constructor to prevent direct instantiation
  // delete some methods to make the Communicator a singleton.
  Communicator(const Communicator&) = delete; // Prevent copying
  Communicator& operator=(const Communicator&) = delete; // Prevent assignment

  // Invoked when a client connects to the listener.
  void listenerCallback(ucp_conn_request_h conn_request);

  // Wrapper to map the C-style callback to the listener method.
  static void cStyleListenerCallback(
      ucp_conn_request_h conn_request,
      void* arg);

  static std::once_flag onceFlag; // Flag for thread-safe initialization
  static std::shared_ptr<Communicator> instancePtr_;

  std::shared_ptr<ucxx::Context> context_;
  std::shared_ptr<ucxx::Worker> worker_;
  std::shared_ptr<ucxx::Listener> listener_;
  uint16_t port_;
  std::string coordinatorURL_;
  std::atomic<bool> running_;
  Acceptor acceptor_;
  ContinuePromise promise_{"Communicator::run"};

  // the set of elements known to the communicator.
  // The elements_ set makes sure that there exists a shared_ptr to
  // the senders and receivers as long as they are active and not unregistered.

  // Comparator that compares the stored raw pointers
  struct PtrAddressLess {
    bool operator()(
        std::shared_ptr<CommElement> const& a,
        std::shared_ptr<CommElement> const& b) const noexcept {
      return a.get() < b.get();
    }
  };
  // Comparison function is the raw pointer, not the shared pointer.
  std::set<std::shared_ptr<CommElement>, PtrAddressLess> elements_;
  // protect elements_ by a mutex. Needs to be mutable if called from a const
  // function.
  std::mutex elemMutex_;

  // The work queue for communication elements that need to do things on
  // the communicator thread.
  WorkQueue<CommElement> workQueue_;

  // Protects endpoints_. Must be recursive because removeEndpointRef() holds
  // the lock and calls closeBlocking(), which progresses the worker and can
  // fire listenerCallback() re-entrantly — that callback also locks this mutex.
  std::recursive_mutex endpointsMutex_;

  // Shared endpoints keyed by remote host:port.
  folly::F14FastMap<HostPort, std::shared_ptr<EndpointRef>, HostPortHash>
      endpoints_;

  // Signals the UCXX worker to wake up from a blocking
  // progressWorkerEvent() call. Thread-safe. No-op if worker_ is null
  // or if not in blocking progress mode.
  void signalWorker();

  // A random unique identifier for this Communicator instance (process).
  // Generated once at initialization. Used by the Acceptor to determine
  // if a connecting source is in the same process (intra-node transfer).
  uint64_t workerId_{0};

  // Queue of endpoints that need cleanup, populated by callbacks.
  // UCX callbacks cannot call progress functions (like closeBlocking),
  // so they defer cleanup to the main loop via this queue.
  WorkQueue<EndpointRef> deferredEndpointCleanup_;

  // The requests that deferRequestCleanup() holds until isCompleted() returns
  // true, so that the buffers they own via their arg shared_ptr are not freed
  // while UCX still uses them.
  std::vector<std::shared_ptr<ucxx::Request>> deferredRequests_;

  // Runs the actions that postToLoop() added. Called by run() only.
  void runPostedActions();

  // Posts 'closeReceive_', which matches the close message of every channel
  // on this worker. A post that fails leaves 'closeReceive_' null, and
  // handleCloseReceives() posts it again after a pause. Called by run() only.
  void postCloseReceive();

  // Hands each close message that 'closeReceive_' received to the output queue
  // of its task, and posts the receive again unless the Communicator is
  // stopping, also when an earlier post failed. Called by run() only, outside
  // every UCX callback.
  void handleCloseReceives();

  // Cancels 'closeReceive_' and progresses the worker until the receive
  // completes, for at most 3 seconds, so that UCX does not write into
  // 'closeBuffer_' after the worker is gone. Called by run() on every exit,
  // so it does not throw.
  void cancelCloseReceive() noexcept;

  // Protects postedActions_.
  std::mutex postedActionsMutex_;

  // Actions that postToLoop() added and run() has not run yet, in order. A
  // vector, which unlike a std::deque allocates nothing while empty: run()
  // swaps it out on every pass of the loop.
  std::vector<std::function<void()>> postedActions_;

  // The buffer 'closeReceive_' receives into, of kMaxControlMessageSize bytes.
  // The request owns it too, as its callback data. Declared before
  // 'closeReceive_', so that it is destroyed after it.
  std::shared_ptr<std::vector<uint8_t>> closeBuffer_;

  // The one receive of every close message on this worker. Used only on the
  // Communicator thread.
  std::shared_ptr<ucxx::Request> closeReceive_;

  // When handleCloseReceives() may post 'closeReceive_' again after a post
  // failed. Used only on the Communicator thread.
  std::chrono::steady_clock::time_point closeReceiveRetryTime_;

  // Protects nextChannelId_ and channelIdsInUse_.
  std::mutex channelIdMutex_;

  // The next channel ID to try.
  uint32_t nextChannelId_{1};

  // The channel IDs of the live sources on this worker.
  folly::F14FastSet<uint32_t> channelIdsInUse_;
};

} // namespace facebook::velox::ucx_exchange
