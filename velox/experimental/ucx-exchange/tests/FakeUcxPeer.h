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

#include <ucxx/api.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace facebook::velox::ucx_exchange {

/// A UCX peer that a test drives byte by byte, to play a producer or a consumer
/// of another protocol version. It has its own UCX context and worker, apart
/// from the Communicator, and progresses them on its own thread. Every UCX call
/// runs on that thread; the methods below hand their work to it and wait.
class FakeUcxPeer {
 public:
  /// Returns a fake producer that listens on 'port'. It accepts one connection
  /// and captures each handshake that arrives as an active message for the
  /// receiver callback of a version 1 handshake.
  static std::unique_ptr<FakeUcxPeer> listen(uint16_t port);

  /// Returns a fake consumer connected to the listener at 'host':'port'.
  static std::unique_ptr<FakeUcxPeer> connect(
      std::string_view host,
      uint16_t port);

  ~FakeUcxPeer();

  FakeUcxPeer(const FakeUcxPeer&) = delete;
  FakeUcxPeer& operator=(const FakeUcxPeer&) = delete;

  /// Returns the bytes of the next captured handshake, or no bytes if none
  /// arrives within 'timeout'.
  std::vector<uint8_t> waitForHandshake(std::chrono::milliseconds timeout);

  /// Sends 'size' bytes at 'data' as an active message for the UCX exchange's
  /// receiver callback 'callbackId', as a source sends its handshake: a source
  /// of version 0 under Communicator::kLegacyAmCallbackId, one of version 1 or
  /// later under Communicator::kAmCallbackId. Throws if the send fails or does
  /// not complete within a few seconds.
  void sendAm(
      const void* data,
      size_t size,
      ucxx::AmReceiverCallbackIdType callbackId);

  /// Sends 'size' bytes at 'data' with 'tag' on the connection. Returns the
  /// send's status, or UCS_ERR_TIMED_OUT if it does not complete within
  /// 'timeout'. A send that timed out is not cancelled, because UCP cannot
  /// cancel a send: the peer keeps it and its data until it is destroyed.
  ucs_status_t sendTag(
      uint64_t tag,
      const void* data,
      size_t size,
      std::chrono::milliseconds timeout);

  /// Sends 'size' bytes at 'data' with 'tag' as a synchronous send, which
  /// completes only once a receive on the other side matched it. Returns the
  /// send's status, or UCS_ERR_TIMED_OUT if it does not complete within
  /// 'timeout'. UCP cannot cancel a send, so one that timed out stays with the
  /// peer until its connection closes.
  ucs_status_t sendTagSync(
      uint64_t tag,
      const void* data,
      size_t size,
      std::chrono::milliseconds timeout);

  /// Receives a message with exactly 'tag' into a zero-filled buffer of
  /// 'bufferSize' bytes. Returns the receive's status and the whole buffer, or
  /// UCS_ERR_TIMED_OUT and no bytes after cancelling the receive if no message
  /// arrives within 'timeout'.
  std::pair<ucs_status_t, std::vector<uint8_t>> receiveTag(
      uint64_t tag,
      size_t bufferSize,
      std::chrono::milliseconds timeout);

 private:
  // A synchronous send and the buffer it sends from.
  struct SyncSend {
    std::vector<uint8_t> buffer;
    std::atomic<ucs_status_t> status{UCS_INPROGRESS};
  };

  FakeUcxPeer();

  static void onConnectionRequest(ucp_conn_request_h request, void* arg);

  // Captures the bytes of a handshake. Runs on the progress thread.
  void onActiveMessage(const std::shared_ptr<ucxx::Request>& request);

  // Starts the progress thread. Called once the worker, and the listener or
  // the endpoint, exist.
  void startProgressThread();

  void progressLoop();

  // Runs 'action' on the progress thread, waits for it and returns what it
  // returns. Rethrows what 'action' throws. Throws if the action does not run
  // within a few seconds; it may still run later, so it must not refer to the
  // caller's stack.
  std::shared_ptr<ucxx::Request> runOnProgressThread(
      std::function<std::shared_ptr<ucxx::Request>()> action);

  // A send that did not complete in time, and the buffer it sends from.
  struct TimedOutSend {
    std::shared_ptr<ucxx::Request> request;
    std::shared_ptr<std::vector<uint8_t>> buffer;
  };

  // Waits for 'request' to complete and returns its status, or
  // UCS_ERR_TIMED_OUT if it does not complete within 'timeout'. On a timeout, a
  // receive is cancelled. A send, which has 'sendBuffer', is kept with its
  // buffer in 'timedOutSends_' instead, since UCP cannot cancel it.
  ucs_status_t waitForRequest(
      const std::shared_ptr<ucxx::Request>& request,
      const std::shared_ptr<std::vector<uint8_t>>& sendBuffer,
      std::chrono::milliseconds timeout);

  std::shared_ptr<ucxx::Context> context_;
  std::shared_ptr<ucxx::Worker> worker_;
  std::shared_ptr<ucxx::Listener> listener_;

  // The connection: accepted by a fake producer, opened by a fake consumer.
  // Written and read only on the progress thread once it runs.
  std::shared_ptr<ucxx::Endpoint> endpoint_;

  std::mutex mutex_;
  std::condition_variable handshakeArrived_;
  // Guarded by 'mutex_'.
  std::deque<std::vector<uint8_t>> handshakes_;
  // Guarded by 'mutex_'.
  std::deque<std::function<void()>> actions_;

  // Every synchronous send, kept until the peer is destroyed: UCP completes
  // one that is still pending only when the connection closes. Touched only on
  // the progress thread, and by the destructor once that thread stopped.
  std::vector<std::shared_ptr<SyncSend>> syncSends_;

  // The sends that did not complete within their timeout, kept until the peer
  // closes its connection. Guarded by 'mutex_'.
  std::vector<TimedOutSend> timedOutSends_;

  std::atomic<bool> running_{true};
  std::thread progressThread_;
};

} // namespace facebook::velox::ucx_exchange
