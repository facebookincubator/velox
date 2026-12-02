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
#include "velox/experimental/ucx-exchange/Acceptor.h"

#include <fmt/format.h>
#include <algorithm>
#include <cstddef>
#include <cstring>
#include <limits>
#include <string_view>

#include "velox/common/testutil/TestValue.h"
#include "velox/experimental/cudf/CudfConfig.h"
#include "velox/experimental/ucx-exchange/Communicator.h"
#include "velox/experimental/ucx-exchange/EndpointRef.h"
#include "velox/experimental/ucx-exchange/UcxExchangeProtocol.h"
#include "velox/experimental/ucx-exchange/UcxExchangeServer.h"
#include "velox/experimental/ucx-exchange/UcxOutputQueueManager.h"

namespace facebook::velox::ucx_exchange {

namespace {

// The handshake of protocol version 0, which the reject-only handler reads.
struct LegacyHandshakeMsg {
  char taskId[256];
  uint32_t destination;
  uint32_t padding;
  uint64_t workerId;
};

static_assert(offsetof(LegacyHandshakeMsg, destination) == 256);
static_assert(offsetof(LegacyHandshakeMsg, workerId) == 264);
static_assert(sizeof(LegacyHandshakeMsg) == 272);

// Returns the received bytes of a handshake, or nullptr after logging why the
// handshake is dropped.
std::shared_ptr<ucxx::Buffer> receivedHandshake(
    const std::shared_ptr<ucxx::Request>& request) {
  if (request == nullptr || !request->isCompleted()) {
    LOG(ERROR) << "Dropping a UCX exchange handshake without a completed "
                  "request";
    return nullptr;
  }
  auto buffer =
      std::dynamic_pointer_cast<ucxx::Buffer>(request->getRecvBuffer());
  if (buffer == nullptr) {
    LOG(ERROR) << "Dropping a UCX exchange handshake without a receive buffer";
  }
  return buffer;
}

// Returns the partition key of a received task ID, which need not end in a NUL.
PartitionKey makeKey(const char (&taskId)[256], uint32_t destination) {
  return PartitionKey{
      std::string(taskId, strnlen(taskId, sizeof(taskId))), destination};
}

// Sends 'response' to the source of 'key' over 'epRef', with 'responseTag'.
// Does not wait for the send to complete. A send that is lost reports the
// destination's consumer gone through 'communicator'.
void sendHandshakeResponse(
    const std::shared_ptr<Communicator>& communicator,
    const std::shared_ptr<EndpointRef>& epRef,
    const PartitionKey& key,
    uint64_t responseTag,
    std::shared_ptr<HandshakeResponse> response) {
  VLOG(3) << "Sending HandshakeResponse to " << key.toString()
          << " status=" << static_cast<int>(response->status)
          << " isIntraNodeTransfer=" << response->isIntraNodeTransfer
          << " tag=" << std::hex << responseTag;

  [[maybe_unused]] auto sendRequest =
      epRef->endpoint_
          ->tagSendBuilder(
              response.get(), sizeof(*response), ucxx::Tag{responseTag})
          .callbackFunction(
              [weakCommunicator = std::weak_ptr<Communicator>(communicator),
               key](ucs_status_t status, std::shared_ptr<void> /*arg*/) {
                // Runs inside UCX progress, so it throws nothing and leaves the
                // output queue to the Communicator loop: releasing a
                // destination can finish the producer's Task.
                try {
                  common::testutil::TestValue::adjust(
                      "facebook::velox::ucx_exchange::Acceptor::"
                      "sendHandshakeResponse",
                      &status);
                  if (!Acceptor::isResponseLost(status, key)) {
                    return;
                  }
                  if (auto locked = weakCommunicator.lock()) {
                    locked->postToLoop([key] {
                      UcxOutputQueueManager::getInstanceRef()->consumerGone(
                          key.taskId, static_cast<int>(key.destination));
                    });
                  }
                } catch (const std::exception& e) {
                  LOG(ERROR) << "Cannot report the consumer of a lost "
                                "HandshakeResponse gone: "
                             << e.what();
                }
              })
          .callbackData(response)
          .build();
}

// Returns the error that names this worker's protocol version and
// 'peerVersion', the version of the consumer worker at the other end of
// 'epRef'.
std::string versionMismatchError(
    const EndpointRef& epRef,
    uint32_t peerVersion) {
  return fmt::format(
      "UCX exchange peers must run the same protocol version: this worker "
      "runs {}, consumer worker {} runs {}",
      kProtocolVersion,
      epRef.getPeerIp(),
      peerVersion);
}

// Sends a response of 'status', which rejects the handshake of channel
// 'channelId', on the tag of that channel. Does not wait for the send to
// complete. No server exists for the channel, so a lost response releases
// nothing.
void sendRejection(
    const std::shared_ptr<EndpointRef>& epRef,
    uint32_t channelId,
    HandshakeStatus status) {
  auto response = std::make_shared<HandshakeResponse>();
  response->status = status;
  [[maybe_unused]] auto sendRequest =
      epRef->endpoint_
          ->tagSendBuilder(
              response.get(),
              sizeof(*response),
              ucxx::Tag{getHandshakeResponseTag(channelId)})
          .callbackFunction(
              [channelId, status](
                  ucs_status_t sendStatus, std::shared_ptr<void> /*arg*/) {
                // Runs inside UCX progress, so it throws nothing.
                if (sendStatus != UCS_OK && sendStatus != UCS_ERR_CANCELED) {
                  VLOG(0) << "Failed to send the HandshakeResponse that "
                             "rejects the handshake on channel "
                          << channelId << " with status "
                          << static_cast<int>(status) << ": "
                          << ucs_status_string(sendStatus);
                }
              })
          .callbackData(response)
          .build();
}

// Refuses a handshake of protocol version 'peerVersion' from the prefix alone:
// sends a response that names this worker's version on the tag of
// 'channelId' and logs the mismatch. Creates no server and fails no task,
// since the rest of the handshake follows a layout this worker does not know.
// The consumer fails its query with the version error.
void rejectOtherVersion(
    const std::shared_ptr<EndpointRef>& epRef,
    uint32_t channelId,
    uint32_t peerVersion) {
  LOG(ERROR) << versionMismatchError(*epRef, peerVersion)
             << ". Channel: " << channelId;
  sendRejection(epRef, channelId, HandshakeStatus::kVersionMismatch);
}

// Refuses a malformed handshake of this worker's version, from the prefix
// alone: sends a response on the tag of 'channelId' and logs 'problem'. Creates
// no server and fails no task, since the rest of the handshake cannot name the
// partition reliably. The consumer fails its query at once, rather than after
// its handshake timeout.
void rejectMalformedHandshake(
    const std::shared_ptr<EndpointRef>& epRef,
    uint32_t channelId,
    std::string_view problem) {
  LOG(ERROR) << "Rejecting a malformed UCX exchange handshake of protocol "
                "version "
             << kProtocolVersion << ": " << problem << ", from "
             << epRef->getPeerIp() << ", channel " << channelId;
  sendRejection(epRef, channelId, HandshakeStatus::kMalformedHandshake);
}

// Refuses the handshake of 'key' from a consumer worker of protocol version 0:
// sends a response that names this worker's version on the tag that version 0
// expects, logs the mismatch and fails the producer task if it is Active on
// this worker. Creates no server.
void rejectLegacyHandshake(
    const std::shared_ptr<Communicator>& communicator,
    const std::shared_ptr<EndpointRef>& epRef,
    const PartitionKey& key) {
  auto response = std::make_shared<HandshakeResponse>();
  response->status = HandshakeStatus::kVersionMismatch;
  sendHandshakeResponse(
      communicator, epRef, key, getLegacyHandshakeResponseTag(key), response);
  std::string error = versionMismatchError(*epRef, /*peerVersion=*/0);
  LOG(ERROR) << error << ". Task: " << key.toString();
  // Leave the UCX callback first; the loop then posts Task::setError() to the
  // task's executor.
  communicator->postToLoop([taskId = key.taskId, error = std::move(error)] {
    UcxOutputQueueManager::getInstanceRef()->failTask(taskId, error);
  });
}

} // namespace

/*static*/
void Acceptor::cStyleAMCallback(
    std::shared_ptr<ucxx::Request> request,
    ucp_ep_h ep) {
  try {
    handleHandshake(request, ep);
  } catch (const std::exception& e) {
    LOG(ERROR) << "Cannot handle a UCX exchange handshake: " << e.what();
  }
}

/*static*/
void Acceptor::cStyleLegacyAMCallback(
    std::shared_ptr<ucxx::Request> request,
    ucp_ep_h ep) {
  try {
    handleLegacyHandshake(request, ep);
  } catch (const std::exception& e) {
    LOG(ERROR) << "Cannot handle a UCX exchange handshake of version 0: "
               << e.what();
  }
}

/*static*/
void Acceptor::handleHandshake(
    const std::shared_ptr<ucxx::Request>& request,
    ucp_ep_h ep) {
  auto buffer = receivedHandshake(request);
  if (buffer == nullptr) {
    return;
  }
  const size_t size = buffer->getSize();
  // Without the prefix, there is no channel to answer.
  if (size < kHandshakePrefixSize) {
    LOG(ERROR) << "Dropping a UCX exchange handshake shorter than its prefix "
                  "of "
               << kHandshakePrefixSize << " bytes: " << size;
    return;
  }

  std::shared_ptr<Communicator> communicator = Communicator::getInstance();
  auto epRef = communicator->findEndpointRefByHandle(ep);
  if (epRef == nullptr) {
    LOG(ERROR) << "Dropping a UCX exchange handshake from an unknown endpoint";
    return;
  }

  // Copy no more than was received. The copy is aligned, unlike the buffer.
  HandshakeMsg handshake{};
  std::memcpy(&handshake, buffer->data(), std::min(size, sizeof(handshake)));

  // Only the prefix is common to all versions.
  if (handshake.protocolVersion != kProtocolVersion) {
    rejectOtherVersion(epRef, handshake.channelId, handshake.protocolVersion);
    return;
  }
  // The prefix names the channel, but a handshake of another size cannot name
  // its partition reliably.
  if (size != sizeof(HandshakeMsg)) {
    rejectMalformedHandshake(
        epRef,
        handshake.channelId,
        fmt::format(
            "it must have {} bytes, has {}", sizeof(HandshakeMsg), size));
    return;
  }
  // Destinations are int32 on the producer, as in the close message.
  if (handshake.destination >
      static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
    rejectMalformedHandshake(
        epRef,
        handshake.channelId,
        fmt::format(
            "its destination must not exceed {}, is {}",
            std::numeric_limits<int32_t>::max(),
            handshake.destination));
    return;
  }
  const PartitionKey key = makeKey(handshake.taskId, handshake.destination);

  // Determine if this is an intra-process transfer by comparing the source's
  // workerId with our Communicator's workerId. A match means both source and
  // server are in the same Communicator singleton (same process), so
  // IntraNodeTransferRegistry (in-process std::promise/future) can be used.
  //
  // Previous approach used IP comparison (getLocalIpAddresses), which fails
  // when multiple Docker containers share the same host IP address.
  bool isIntraNodeTransfer =
      cudf_velox::CudfConfig::getInstance().intraNodeExchange &&
      (handshake.workerId == communicator->getWorkerId());

  // Disable intra-node when the task is not yet initialized (a Pending
  // output queue from sinks connecting before initializeTask) or when the task
  // uses broadcast mode (all destination servers share the same
  // packed_columns — the intra-node source's destructive move would
  // corrupt it for other servers).
  if (isIntraNodeTransfer) {
    if (!UcxOutputQueueManager::getInstanceRef()->canUseIntraNode(key.taskId)) {
      VLOG(2) << "[ACCEPTOR] Disabling intra-node for task " << key.taskId
              << " (not initialized or broadcast)";
      isIntraNodeTransfer = false;
    }
  }

  auto exchangeServer = UcxExchangeServer::create(
      communicator, epRef, key, isIntraNodeTransfer, handshake.channelId);

  // Add this exchangeServer to the endpoint reference.
  epRef->addCommElem(exchangeServer);

  // Register exchangeServer with communicator.
  communicator->registerCommElement(exchangeServer);
  VLOG(2) << "[ACCEPTOR] new server: " << exchangeServer->toString()
          << " peerIp=" << epRef->getPeerIp()
          << " isIntraNodeTransfer=" << isIntraNodeTransfer;

  // Send HandshakeResponse back to the source to inform about intra-node
  // transfer. This allows the source to bypass UCXX for all subsequent data
  // transfers.
  auto response = std::make_shared<HandshakeResponse>();
  response->status = HandshakeStatus::kAccepted;
  response->isIntraNodeTransfer = exchangeServer->isIntraNodeTransfer();
  sendHandshakeResponse(
      communicator,
      epRef,
      key,
      getHandshakeResponseTag(handshake.channelId),
      std::move(response));
}

/*static*/
void Acceptor::handleLegacyHandshake(
    const std::shared_ptr<ucxx::Request>& request,
    ucp_ep_h ep) {
  auto buffer = receivedHandshake(request);
  if (buffer == nullptr) {
    return;
  }
  const size_t size = buffer->getSize();
  if (size < sizeof(LegacyHandshakeMsg)) {
    LOG(ERROR) << "Dropping a UCX exchange handshake of version 0 shorter "
                  "than "
               << sizeof(LegacyHandshakeMsg) << " bytes: " << size;
    return;
  }

  std::shared_ptr<Communicator> communicator = Communicator::getInstance();
  auto epRef = communicator->findEndpointRefByHandle(ep);
  if (epRef == nullptr) {
    LOG(ERROR) << "Dropping a UCX exchange handshake from an unknown endpoint";
    return;
  }

  // The copy is aligned, unlike the buffer.
  LegacyHandshakeMsg handshake{};
  std::memcpy(&handshake, buffer->data(), sizeof(handshake));
  // A version 0 source receives its response on the tag of the hash of its
  // partition key, and its 8-byte receive of the 16-byte response fails.
  rejectLegacyHandshake(
      communicator, epRef, makeKey(handshake.taskId, handshake.destination));
}

void Acceptor::registerEndpointRef(
    ucp_ep_h handle,
    std::shared_ptr<EndpointRef> endpointRef) {
  auto [it, inserted] = handleToEndpointRef_.try_emplace(handle, endpointRef);
  if (!inserted) {
    LOG(WARNING) << "Replacing the UCX endpoint registered for a reused "
                    "endpoint handle";
    it->second = std::move(endpointRef);
  }
}

void Acceptor::unregisterEndpointRef(
    const std::shared_ptr<EndpointRef>& endpointRef) {
  // By value, not by handle: UCXX no longer reports the handle once the
  // endpoint is closed.
  folly::erase_if(handleToEndpointRef_, [&](const auto& entry) {
    return entry.second == endpointRef;
  });
}

std::shared_ptr<EndpointRef> Acceptor::findEndpointRef(ucp_ep_h handle) const {
  auto it = handleToEndpointRef_.find(handle);
  return it != handleToEndpointRef_.end() ? it->second : nullptr;
}

/*static*/
bool Acceptor::isResponseLost(ucs_status_t status, const PartitionKey& key) {
  if (status == UCS_OK) {
    VLOG(3) << "HandshakeResponse sent successfully to " << key.toString();
    return false;
  }
  if (status == UCS_ERR_CANCELED) {
    VLOG(1) << "HandshakeResponse to " << key.toString() << " cancelled";
    return false;
  }
  VLOG(0) << "Failed to send HandshakeResponse to " << key.toString() << ": "
          << ucs_status_string(status) << ", releasing the destination";
  return true;
}
} // namespace facebook::velox::ucx_exchange
