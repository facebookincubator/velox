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

#include <functional>
#include <limits>
#include <optional>
#include <thread>

#include <cudf/contiguous_split.hpp>
#include <folly/String.h>
#include <folly/Uri.h>
#include <folly/executors/InlineExecutor.h>
#include <folly/futures/Future.h>
#include <rmm/cuda_stream.hpp>
#include "velox/common/base/Exceptions.h"
#include "velox/common/testutil/TestValue.h"
#include "velox/experimental/cudf/CudfConfig.h"
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/exec/Utilities.h"
#include "velox/experimental/ucx-exchange/ExceptionMessage.h"
#include "velox/experimental/ucx-exchange/IntraNodeTransferRegistry.h"
#include "velox/experimental/ucx-exchange/UcxExchangeSource.h"

using namespace facebook::velox::exec;
namespace facebook::velox::ucx_exchange {

namespace {
// Returns the stream all remote receives allocate on. Only the Communicator
// thread uses it, and no operator ever gets it. It is non-blocking, like the
// cuDF pool streams: a blocking stream would also wait for all work on the
// legacy default stream. Leaked on purpose: destroying a stream at static
// destruction can run after the CUDA context is gone.
cuda::stream_ref receiveStream() {
  static auto* stream =
      new rmm::cuda_stream(rmm::cuda_stream::flags::non_blocking);
  return *stream;
}

const folly::F14FastMap<UcxExchangeSource::ReceiverState, std::string_view>&
receiverStateNames() {
  static const folly::F14FastMap<
      UcxExchangeSource::ReceiverState,
      std::string_view>
      kNames = {
          {UcxExchangeSource::ReceiverState::Created, "Created"},
          {UcxExchangeSource::ReceiverState::WaitingForHandshakeComplete,
           "WaitingForHandshakeComplete"},
          {UcxExchangeSource::ReceiverState::WaitingForHandshakeResponse,
           "WaitingForHandshakeResponse"},
          {UcxExchangeSource::ReceiverState::ReadyToReceive, "ReadyToReceive"},
          {UcxExchangeSource::ReceiverState::WaitingForMetadata,
           "WaitingForMetadata"},
          {UcxExchangeSource::ReceiverState::WaitingForData, "WaitingForData"},
          {UcxExchangeSource::ReceiverState::WaitingForIntraNodeData,
           "WaitingForIntraNodeData"},
          {UcxExchangeSource::ReceiverState::DrainingHandshakeResponse,
           "DrainingHandshakeResponse"},
          {UcxExchangeSource::ReceiverState::DrainingMetadata,
           "DrainingMetadata"},
          {UcxExchangeSource::ReceiverState::DrainingData, "DrainingData"},
          {UcxExchangeSource::ReceiverState::Done, "Done"},
      };
  return kNames;
}

// Returns true if a source in 'state' drains the channel that it closed.
bool isDraining(UcxExchangeSource::ReceiverState state) {
  return state == UcxExchangeSource::ReceiverState::DrainingHandshakeResponse ||
      state == UcxExchangeSource::ReceiverState::DrainingMetadata ||
      state == UcxExchangeSource::ReceiverState::DrainingData;
}

// A failed receive of the HandshakeResponse, both when the post fails and when
// the receive completes with an error.
constexpr std::string_view kHandshakeResponseFailure{
    "Failed to receive HandshakeResponse from"};
} // namespace

VELOX_DEFINE_EMBEDDED_ENUM_NAME(
    UcxExchangeSource,
    ReceiverState,
    receiverStateNames)

std::string UcxExchangeSource::formatError(
    std::string_view prefix,
    std::string_view detail) const {
  return fmt::format(
      "{} host {}:{}, task {}: {}",
      prefix,
      host_,
      port_,
      partitionKey_.toString(),
      detail);
}

void UcxExchangeSource::setState(ReceiverState newState) {
  auto oldState = state_.exchange(newState, std::memory_order_seq_cst);
  VLOG(2) << (isIntraNodeTransfer_ ? "[INTRA]" : "[REMOTE]") << " [ExSrc "
          << toString() << " seq=" << sequenceNumber_ << "] "
          << toName(oldState) << " -> " << toName(newState);
}

// This constructor is private.
UcxExchangeSource::UcxExchangeSource(
    const std::shared_ptr<Communicator> communicator,
    std::string_view taskId,
    std::string_view host,
    uint16_t port,
    const PartitionKey& partitionKey,
    const std::shared_ptr<UcxExchangeQueue> queue,
    UcxExchangeQueue::SourceId sourceId)
    : CommElement(communicator),
      host_(host),
      port_(port),
      taskId_(taskId),
      partitionKey_(partitionKey),
      channelId_(communicator->allocateChannelId()),
      queue_(std::move(queue)),
      sourceId_(sourceId) {
  setState(ReceiverState::Created);
}

UcxExchangeSource::~UcxExchangeSource() {
  communicator_->releaseChannelId(channelId_);
}

/*static*/
std::shared_ptr<UcxExchangeSource> UcxExchangeSource::create(
    std::string_view taskId,
    std::string_view url,
    const std::shared_ptr<UcxExchangeQueue>& queue,
    UcxExchangeQueue::SourceId sourceId) {
  folly::Uri uri(url);
  // Note that there is no distinct schema for the UCXX exchange.
  // The approach is to ignore the schema and not check for HTTP or HTTPS.
  // FIXME: Can't use the HTTP port as this conflicts with Prestissimo!
  // For the time being, the UCX port is the HTTP port plus a fixed offset.
  const std::string host = uri.host();
  int port = uri.port() + kListenerPortOffset;
  std::shared_ptr<Communicator> communicator = Communicator::getInstance();
  auto key = extractTaskAndDestinationId(uri.path());
  auto source = std::shared_ptr<UcxExchangeSource>(new UcxExchangeSource(
      communicator, taskId, host, port, key, queue, sourceId));
  // register the exchange source with the communicator. This makes sure that
  // "progress" is called.
  communicator->registerCommElement(source);
  VLOG(3) << source->toString()
          << " creating UcxExchangeSource for url: " << url;
  return source;
}

void UcxExchangeSource::process() {
  if (closed_.load(std::memory_order_acquire)) {
    processClosed();
    return;
  }

  switch (state_) {
    case ReceiverState::Created: {
      if (!connect()) {
        break;
      }
      setStateIf(
          ReceiverState::Created, ReceiverState::WaitingForHandshakeComplete);
      sendHandshake();
      communicator_->addToWorkQueue(getSelfPtr());
    } break;
    case ReceiverState::WaitingForHandshakeComplete:
      // Waiting for handshake send completion is handled by callback.
      if (handshakeDeadlineExpired_.load(std::memory_order_acquire)) {
        onHandshakeTimeout();
      }
      break;
    case ReceiverState::WaitingForHandshakeResponse:
      if (handshakeDeadlineExpired_.load(std::memory_order_acquire)) {
        onHandshakeTimeout();
        break;
      }
      // Posts the receive once; its callback handles the HandshakeResponse.
      receiveHandshakeResponse();
      break;
    case ReceiverState::ReadyToReceive: {
      // Backpressure: don't post the next receive if the consumer queue is
      // overloaded. The source goes dormant (not in work queue) and will be
      // woken by UcxExchangeClient::next() calling resumeFromBackpressure()
      // when the queue drains below the low water mark.
      //
      // This creates natural backpressure: the server's tagSend for data
      // will block at rendezvous until we post a matching tagRecv. For
      // intra-node: the server's publish future won't resolve until we poll.
      int32_t queueSize = queue_->size();
      if (queueSize > kBackpressureHighWaterMark) {
        common::testutil::TestValue::adjust(
            "facebook::velox::ucx_exchange::UcxExchangeSource::pauseForBackpressure",
            this);
        if (!backpressureActive_.exchange(true, std::memory_order_acq_rel)) {
          VLOG(1) << "[BACKPRESSURE] [ExSrc " << toString()
                  << "] pausing, queueSize=" << queueSize
                  << " > highWater=" << kBackpressureHighWaterMark;
        }
        // A consumer that drained the queue below the low water mark before
        // the flag was set saw no paused source and resumed none. Checked
        // under the queue's lock, which next() holds when it reads the size:
        // either this sees the drained queue, or next() sees the flag.
        bool drained{false};
        {
          std::lock_guard<std::mutex> l(queue_->mutex());
          drained = queue_->size() <= kBackpressureLowWaterMark;
        }
        bool paused{true};
        if (!drained ||
            !backpressureActive_.compare_exchange_strong(
                paused, false, std::memory_order_acq_rel)) {
          // Go dormant — do NOT re-enqueue into work queue.
          // UcxExchangeClient::next() will call resumeFromBackpressure(),
          // or already did and requeued this source.
          break;
        }
        VLOG(1) << "[BACKPRESSURE] [ExSrc " << toString()
                << "] resumed itself, queueSize=" << queue_->size();
      }

      if (isIntraNodeTransfer_) {
        // INTRA-NODE TRANSFER: Use registry instead of UCXX
        setStateIf(
            ReceiverState::ReadyToReceive,
            ReceiverState::WaitingForIntraNodeData);
        waitForIntraNodeData();
      } else {
        // REMOTE EXCHANGE: Use UCXX for metadata and data
        setStateIf(
            ReceiverState::ReadyToReceive, ReceiverState::WaitingForMetadata);
        getMetadata(ReceiverState::WaitingForMetadata);
      }
    } break;
    case ReceiverState::WaitingForMetadata:
      // Waiting for metadata is handled by an upcall from UCXX. Nothing to do
      break;
    case ReceiverState::WaitingForData:
      // Waiting for data is handled by an upcall from UCXX. Nothing to do.
      break;
    case ReceiverState::WaitingForIntraNodeData:
      // Poll for intra-node transfer data
      waitForIntraNodeData();
      break;
    case ReceiverState::DrainingHandshakeResponse:
    case ReceiverState::DrainingMetadata:
    case ReceiverState::DrainingData:
      VELOX_UNREACHABLE("Only a closed source drains its channel");
    case ReceiverState::Done:
      // The source may have ended after the consumer closed, and before
      // close() reached it.
      sendCloseIfOwed();
      // We need to call clean-up in this thread to remove any state
      cleanUp();
      break;
  }
}

void UcxExchangeSource::processClosed() {
  switch (getState()) {
    case ReceiverState::Created:
      // Connects only to send the close message: the producer's destination
      // for this source may be published and wait for a reader. A failed
      // connect ends the source, and the queue ignores the error of a Released
      // source. No handshake was sent, so no server acknowledges the close.
      if (!connect()) {
        return;
      }
      sendClose();
      setState(ReceiverState::Done);
      cleanUp();
      return;
    case ReceiverState::WaitingForHandshakeComplete:
    case ReceiverState::WaitingForHandshakeResponse:
      // The handshake may reach the producer's worker before or after the
      // close, or not at all. The close goes to the producer task's output
      // queue, which the producer's worker creates if it does not know the
      // task yet, and releases the destination whether or not a server exists.
      // A server that the handshake creates later sends its response and then
      // the end message that acknowledges the close.
      VLOG(1) << toString()
              << " closed during the handshake, sending the close";
      [[fallthrough]];
    case ReceiverState::ReadyToReceive:
    case ReceiverState::WaitingForMetadata:
    case ReceiverState::WaitingForData:
    case ReceiverState::WaitingForIntraNodeData:
      // The channel has not ended.
      if (isIntraNodeTransfer_) {
        // An intra-node server stops without an end message, and nothing of
        // the source is posted in UCX.
        sendClose();
        setState(ReceiverState::Done);
        cleanUp();
        return;
      }
      startDrain();
      postDrainReceive();
      return;
    case ReceiverState::DrainingHandshakeResponse:
    case ReceiverState::DrainingMetadata:
    case ReceiverState::DrainingData:
      if (drainDeadlineExpired_.load(std::memory_order_acquire)) {
        LOG(WARNING)
            << toString() << " got no acknowledgement of its close within "
            << cudf_velox::CudfConfig::getInstance().exchangeHandshakeTimeoutMs
            << " ms, ending its drain";
        endDrain(/*acknowledged=*/false);
        return;
      }
      postDrainReceive();
      return;
    case ReceiverState::Done:
      if (cleanedUp_) {
        // The source sent its close already, as after its drain, and a late
        // requeue, such as by the drain deadline, sends nothing.
        return;
      }
      // The source ended after the exchange queue decided that it tells the
      // server, as when a receive failed in between. Its receives failed or
      // its end arrived, so there is nothing to drain.
      sendCloseIfOwed();
      cleanUp();
      return;
  }
  VELOX_UNREACHABLE();
}

void UcxExchangeSource::startDrain() {
  sendClose();
  ReceiverState drainingState{ReceiverState::Done};
  switch (getState()) {
    case ReceiverState::WaitingForHandshakeComplete:
    case ReceiverState::WaitingForHandshakeResponse:
      drainingState = ReceiverState::DrainingHandshakeResponse;
      break;
    case ReceiverState::ReadyToReceive:
    case ReceiverState::WaitingForMetadata:
      drainingState = ReceiverState::DrainingMetadata;
      break;
    case ReceiverState::WaitingForData:
      drainingState = ReceiverState::DrainingData;
      break;
    default:
      VELOX_UNREACHABLE(
          "A source cannot start to drain in state {}", toName(getState()));
  }
  VLOG(1) << toString()
          << " drains its channel until the producer acknowledges the close";
  setState(drainingState);
  startTimer([](const std::shared_ptr<UcxExchangeSource>& self) {
    if (!isDraining(self->getState())) {
      return;
    }
    common::testutil::TestValue::adjust(
        "facebook::velox::ucx_exchange::UcxExchangeSource::drainDeadline",
        self.get());
    self->drainDeadlineExpired_.store(true, std::memory_order_release);
    self->communicator_->addToWorkQueue(self);
  });
}

void UcxExchangeSource::postDrainReceive() {
  switch (getState()) {
    case ReceiverState::DrainingHandshakeResponse:
      // Posts the receive once.
      receiveHandshakeResponse();
      return;
    case ReceiverState::DrainingMetadata:
      if (request_ == nullptr || request_->isCompleted()) {
        getMetadata(ReceiverState::DrainingMetadata);
      }
      return;
    case ReceiverState::DrainingData:
      if (request_ == nullptr || request_->isCompleted()) {
        const uint64_t dataTag = getDataTag(channelId_, sequenceNumber_);
        VLOG(3) << toString() << " dropping the data of chunk "
                << sequenceNumber_ << " using tag: " << std::hex << dataTag
                << std::dec;
        communicator_->deferRequestCleanup(std::move(request_));
        // A receive of 0 bytes: UCX completes it without moving the data, and
        // completes the producer's send too.
        request_ = endpointRef_->endpoint_
                       ->tagRecvBuilder(
                           nullptr, 0, ucxx::Tag{dataTag}, ucxx::TagMaskFull)
                       .callbackFunction(
                           completionCallback(&UcxExchangeSource::onData))
                       .build();
      }
      return;
    default:
      // The drain ended inside a post.
      return;
  }
}

void UcxExchangeSource::drainHandshakeResponse(
    ucs_status_t status,
    const std::shared_ptr<void>& arg) {
  if (status != UCS_OK) {
    VLOG(1) << toString() << " failed to receive the HandshakeResponse: "
            << ucs_status_string(status);
    endDrain(/*acknowledged=*/false);
    return;
  }
  const auto response = decodeHandshakeResponse(
      *std::static_pointer_cast<std::array<uint8_t, sizeof(HandshakeResponse)>>(
          arg));
  if (response.status != HandshakeStatus::kAccepted ||
      response.protocolVersion != kProtocolVersion) {
    VLOG(1) << toString() << " producer rejected the handshake";
    endDrain(/*acknowledged=*/false);
    return;
  }
  if (response.isIntraNodeTransfer) {
    // An intra-node server stops without an end message.
    endDrain(/*acknowledged=*/false);
    return;
  }
  setState(ReceiverState::DrainingMetadata);
  communicator_->addToWorkQueue(getSelfPtr());
}

void UcxExchangeSource::drainMetadata(
    ucs_status_t status,
    const std::shared_ptr<void>& arg) {
  if (status != UCS_OK) {
    VLOG(1) << toString() << " failed to receive a message to drain: "
            << ucs_status_string(status);
    endDrain(/*acknowledged=*/false);
    return;
  }
  const auto& buffer = *std::static_pointer_cast<std::vector<uint8_t>>(arg);
  ProducerMessage message;
  std::optional<std::string> decodeError;
  try {
    message = decodeProducerMessage(buffer.data(), kMaxMetaBufSize);
  } catch (...) {
    decodeError = exceptionMessage(std::current_exception());
  }
  if (decodeError.has_value()) {
    VLOG(1) << toString()
            << " cannot decode a message to drain: " << *decodeError;
    endDrain(/*acknowledged=*/false);
    return;
  }
  if (std::holds_alternative<ChannelOutcome>(message)) {
    // The end message acknowledges the close whatever its outcome: a server
    // whose destination was Released with an error sends that error.
    endDrain(/*acknowledged=*/true);
    return;
  }
  setState(ReceiverState::DrainingData);
  communicator_->addToWorkQueue(getSelfPtr());
}

void UcxExchangeSource::drainData(ucs_status_t status) {
  if (status != UCS_OK && status != UCS_ERR_MESSAGE_TRUNCATED) {
    VLOG(1) << toString() << " failed to drop the data of chunk "
            << sequenceNumber_ << ": " << ucs_status_string(status);
    endDrain(/*acknowledged=*/false);
    return;
  }
  ++numDroppedChunks_;
  ++sequenceNumber_;
  setState(ReceiverState::DrainingMetadata);
  communicator_->addToWorkQueue(getSelfPtr());
}

void UcxExchangeSource::endDrain(bool acknowledged) {
  VLOG(1) << toString() << " ends its drain "
          << (acknowledged ? "acknowledged" : "unacknowledged")
          << " after dropping " << numDroppedChunks_ << " chunks";
  DrainResult result{
      .numDroppedChunks = numDroppedChunks_, .acknowledged = acknowledged};
  common::testutil::TestValue::adjust(
      "facebook::velox::ucx_exchange::UcxExchangeSource::drainEnded", &result);
  setState(ReceiverState::Done);
  cleanUp();
}

ucxx::RequestCallbackUserFunction UcxExchangeSource::completionCallback(
    void (UcxExchangeSource::*handler)(ucs_status_t, std::shared_ptr<void>)) {
  // A weak pointer, so that a completion after the source is gone does
  // nothing.
  std::weak_ptr<UcxExchangeSource> weak = weak_from_this();
  return [weak, handler](ucs_status_t status, std::shared_ptr<void> arg) {
    auto self = weak.lock();
    if (self == nullptr) {
      return;
    }
    try {
      std::invoke(handler, *self, status, std::move(arg));
    } catch (...) {
      self->failCompletion(exceptionMessage(std::current_exception()));
    }
  };
}

void UcxExchangeSource::failCompletion(std::string_view error) noexcept {
  try {
    end(ChannelOutcome::transportError(formatError(
        "Failed to handle a UCX completion from producer,", error)));
  } catch (...) {
    endWorker(
        fmt::format(
            "{} cannot end after a failed UCX completion, its query would hang",
            toString()),
        std::current_exception(),
        error);
  }
}

void UcxExchangeSource::sendClose() {
  if (endpointRef_ == nullptr || endpointRef_->endpoint_ == nullptr) {
    return;
  }
  auto message =
      std::make_shared<std::vector<uint8_t>>(encodeCloseMessage(partitionKey_));
  VLOG(3) << toString() << " sending the close message";
  try {
    // The request holds 'message' until the send completes.
    auto request =
        endpointRef_->endpoint_
            ->tagSendBuilder(
                message->data(), message->size(), ucxx::Tag{getCloseTag()})
            .callbackFunction(
                [key = partitionKey_.toString()](
                    ucs_status_t status, std::shared_ptr<void> /*arg*/) {
                  if (status != UCS_OK) {
                    VLOG(1) << "Failed to send the close message for " << key
                            << ": " << ucs_status_string(status);
                  }
                })
            .callbackData(message)
            .build();
    communicator_->deferRequestCleanup(std::move(request));
  } catch (const std::exception& e) {
    // The producer then learns that its consumer is gone only when the
    // endpoint closes.
    LOG(WARNING) << toString()
                 << " cannot send the close message: " << e.what();
  }
}

void UcxExchangeSource::sendCloseIfOwed() {
  if (queue_->mustTellServer(sourceId_)) {
    sendClose();
  }
}

void UcxExchangeSource::cleanUp() {
  if (cleanedUp_) {
    return;
  }
  cleanedUp_ = true;
  // The unregister below may drop the last reference. Hold one to the end, so
  // that the object is not destroyed in the middle of this function. Empty if
  // no shared_ptr owns the object.
  auto self = weak_from_this().lock();
  uint32_t value = static_cast<uint32_t>(getState());
  if (value != static_cast<uint32_t>(ReceiverState::Done)) {
    // Unexpected cleanup
    VLOG(3) << toString()
            << " In UcxExchangeSource::cleanUp state == " << value;
  }

  // Cancel the outstanding receive. With weak_ptr callbacks, the callback
  // will safely no-op if we're destroyed before it completes. The handshake
  // send is not cancelled: UCP cannot cancel a send, and UCXX would report the
  // cancelled send complete while UCP still holds it, as when it waits for the
  // connection, and sends its header and data once the connection is up.
  if (request_ && !request_->isCompleted()) {
    request_->cancel();
  }

  // Move all requests to the Communicator's deferred list so the buffers they
  // reference (via their arg shared_ptr) stay alive until UCX completed them,
  // the handshake send once it was sent or its endpoint failed or closed.
  if (communicator_) {
    if (handshakeRequest_) {
      communicator_->deferRequestCleanup(std::move(handshakeRequest_));
    }
    if (request_) {
      communicator_->deferRequestCleanup(std::move(request_));
    }
  }

  if (endpointRef_) {
    endpointRef_->removeCommElem(getSelfPtr());
    endpointRef_ = nullptr;
  }
  if (communicator_) {
    communicator_->unregister(getSelfPtr());
  }
}

void UcxExchangeSource::close() {
  // This is called by the driver thread so we need to be careful to
  // indicate to the process thread that we are closing and
  // let it do the actual cleaning up.

  // Use memory_order_acq_rel to ensure proper synchronization with callbacks
  // that check closed_ with memory_order_acquire.
  bool expected = false;
  bool desired = true;
  if (!closed_.compare_exchange_strong(
          expected, desired, std::memory_order_acq_rel)) {
    return; // already closed.
  }

  VLOG(1) << toString() << " UcxExchangeSource::close called.";

  // Let the Communicator progress thread tell the server and clean up.
  communicator_->addToWorkQueue(getSelfPtr());
}

void UcxExchangeSource::onEndpointClosed(std::string_view reason) {
  end(ChannelOutcome::transportError(formatError(
      "Connection to producer closed before it sent all its data,", reason)));
}

void UcxExchangeSource::onElementFailed(std::string_view error) {
  end(ChannelOutcome::transportError(
      formatError("Exchange source failed to receive from producer,", error)));
}

void UcxExchangeSource::resumeFromBackpressure() {
  bool expected = true;
  if (backpressureActive_.compare_exchange_strong(
          expected, false, std::memory_order_acq_rel)) {
    VLOG(1) << "[BACKPRESSURE] [ExSrc " << toString()
            << "] resumed by consumer, queueSize=" << queue_->size();
    communicator_->addToWorkQueue(getSelfPtr());
  }
}

folly::F14FastMap<std::string, int64_t> UcxExchangeSource::stats() const {
  VELOX_UNREACHABLE();
}

folly::F14FastMap<std::string, RuntimeMetric> UcxExchangeSource::metrics()
    const {
  folly::F14FastMap<std::string, RuntimeMetric> map;

  // these metrics will be aggregated over all exchange sources of the same
  // exchange client.
  map["ucxExchangeSource.numPackedColumns"] = metrics_.numPackedColumns_;
  map["ucxExchangeSource.totalBytes"] = metrics_.totalBytes_;
  map["ucxExchangeSource.rttPerRequest"] = metrics_.rttPerRequest_;
  return map;
}

// private methods ---
PartitionKey UcxExchangeSource::extractTaskAndDestinationId(
    std::string_view path) {
  // The URL path has the form: /v1/task/<taskId>/results/<destinationId>"
  std::vector<folly::StringPiece> components;
  folly::split('/', path, components, true);

  VELOX_CHECK_EQ(components[0], "v1");
  VELOX_CHECK_EQ(components[1], "task");
  VELOX_CHECK_EQ(components[3], "results");

  uint32_t destinationId;
  try {
    destinationId = static_cast<uint32_t>(std::stoul(components[4].str()));
  } catch (const std::exception& e) {
    VELOX_UNSUPPORTED("Illegal destination in task URL: {}", path);
  }

  return PartitionKey{components[2].str(), destinationId};
}

std::shared_ptr<UcxExchangeSource> UcxExchangeSource::getSelfPtr() {
  // Null if no shared pointer owns the source, as during its destruction.
  return weak_from_this().lock();
}

void UcxExchangeSource::enqueue(PackedTableWithStreamPtr data) {
  std::vector<velox::ContinuePromise> queuePromises;
  if (!queue_->enqueueTable(sourceId_, data, queuePromises)) {
    // The consumer failed or closed. Free the table here, outside the queue's
    // lock.
    VLOG(3) << toString() << " exchange queue refused a table, freeing it";
    data.reset();
  }
  // wake up consumers of the UcxExchangeQueue
  for (auto& promise : queuePromises) {
    promise.setValue();
  }
}

void UcxExchangeSource::end(ChannelOutcome outcome) {
  if (isDraining(getState())) {
    // The exchange queue Released the source when the consumer closed, so the
    // outcome decides nothing.
    VLOG(1) << toString() << " drain ends: " << outcome.kind;
    endDrain(/*acknowledged=*/false);
    return;
  }
  // The queue logs the error if it decides it.
  VLOG(3) << toString() << " ends: " << outcome.kind;
  queue_->end(sourceId_, std::move(outcome));
  setState(ReceiverState::Done);
  communicator_->addToWorkQueue(getSelfPtr());
}

void UcxExchangeSource::endWithProducerOutcome(const ChannelOutcome& outcome) {
  if (outcome.kind == OutcomeKind::kProducerError) {
    // The producer ended early and its output is lost: fail the query rather
    // than end the stream as complete.
    end(ChannelOutcome::producerError(formatError(
        "Producer failed before sending all its data,", outcome.error)));
  } else {
    end(ChannelOutcome::clean());
  }
}

void UcxExchangeSource::setEndpoint(std::shared_ptr<EndpointRef> endpointRef) {
  endpointRef_ = std::move(endpointRef);
}

bool UcxExchangeSource::connect() {
  // Creating the endpoint throws when the address does not resolve; the
  // exception must not leave the Communicator thread.
  std::shared_ptr<EndpointRef> epRef;
  std::optional<std::string> connectError;
  try {
    epRef =
        communicator_->assocEndpointRef(getSelfPtr(), HostPort{host_, port_});
    if (epRef == nullptr) {
      connectError = "no endpoint";
    }
  } catch (...) {
    connectError = exceptionMessage(std::current_exception());
  }
  if (connectError.has_value()) {
    end(ChannelOutcome::transportError(
        formatError("Failed to connect to producer,", *connectError)));
    return false;
  }
  setEndpoint(std::move(epRef));
  return true;
}

void UcxExchangeSource::sendHandshake() {
  std::shared_ptr<HandshakeMsg> handshakeReq = std::make_shared<HandshakeMsg>();
  handshakeReq->destination = partitionKey_.destination;
  // Use sizeof(...) - 1 and explicitly null-terminate to prevent buffer
  // overread if taskId is longer than the destination buffer.
  strncpy(
      handshakeReq->taskId,
      partitionKey_.taskId.c_str(),
      sizeof(handshakeReq->taskId) - 1);
  handshakeReq->taskId[sizeof(handshakeReq->taskId) - 1] = '\0';
  handshakeReq->workerId = communicator_->getWorkerId();
  handshakeReq->protocolVersion = kProtocolVersion;
  handshakeReq->channelId = channelId_;

  VLOG(3) << toString() << " Sending handshake with initial value: "
          << partitionKey_.toString() << " on channel " << channelId_
          << " to server";

  // Create the handshake which will register client's existence with the server
  ucxx::AmReceiverCallbackInfo info(
      communicator_->kAmCallbackOwner, Communicator::kAmCallbackId);
  // Pass handshakeReq as the callback arg to keep the send buffer alive until
  // the async amSend completes. UCXX stores it as shared_ptr<void> but the
  // type-erased deleter still calls ~HandshakeMsg correctly.
  handshakeRequest_ =
      endpointRef_->endpoint_
          ->amSendBuilder(
              handshakeReq.get(), sizeof(*handshakeReq), UCS_MEMORY_TYPE_HOST)
          .receiverCallbackInfo(info)
          .callbackFunction(completionCallback(&UcxExchangeSource::onHandshake))
          .callbackData(handshakeReq)
          .build();
  startHandshakeTimer();
}

void UcxExchangeSource::startHandshakeTimer() {
  handshakeTimeout_ =
      startTimer([](const std::shared_ptr<UcxExchangeSource>& self) {
        const auto state = self->getState();
        if (state != ReceiverState::WaitingForHandshakeComplete &&
            state != ReceiverState::WaitingForHandshakeResponse) {
          return;
        }
        self->handshakeDeadlineExpired_.store(true, std::memory_order_release);
        self->communicator_->addToWorkQueue(self);
      });
}

std::chrono::milliseconds UcxExchangeSource::startTimer(
    void (*onExpired)(const std::shared_ptr<UcxExchangeSource>& self)) {
  const std::chrono::milliseconds timeout{
      cudf_velox::CudfConfig::getInstance().exchangeHandshakeTimeoutMs};
  // The timer fires on the Timekeeper's thread, so 'onExpired' only sets a
  // flag and requeues; the Communicator thread acts on it.
  std::weak_ptr<UcxExchangeSource> weak = weak_from_this();
  folly::futures::sleep(timeout)
      .via(&folly::InlineExecutor::instance())
      .thenTry([weak, onExpired](folly::Try<folly::Unit>&& result) {
        auto self = weak.lock();
        if (self == nullptr) {
          return;
        }
        if (result.hasException()) {
          LOG(WARNING) << self->toString()
                       << " cannot time its wait for the producer: "
                       << result.exception().what();
          return;
        }
        onExpired(self);
      });
  return timeout;
}

void UcxExchangeSource::onHandshakeTimeout() {
  VLOG(1) << toString() << " got no handshake response within "
          << handshakeTimeout_.count() << " ms, sending the close";
  // The producer's worker may have created a server whose response is lost or
  // late. The close goes to the producer task's output queue, if there is one,
  // which releases the destination whether or not that server exists. A
  // response that arrives later finds the source Done and is ignored.
  sendClose();
  end(ChannelOutcome::transportError(formatError(
      fmt::format(
          "No handshake response from producer within {} ms,",
          handshakeTimeout_.count()),
      "the producer may be unreachable, may have dropped the handshake, or may "
      "run an older UCX exchange protocol version")));
  cleanUp();
}

void UcxExchangeSource::onHandshake(
    ucs_status_t status,
    std::shared_ptr<void> /*arg*/) {
  // arg holds the HandshakeMsg that was sent — it is unused here because this
  // is a send completion callback (the outgoing data has already been
  // transmitted). The parameter exists only because UCXX uses it as a lifetime
  // handle; letting it go out of scope releases the send buffer.

  // A closed source that process() has not yet started to drain completes the
  // handshake too; process() then sends the close message and drains.
  const auto state = getState();
  if (state == ReceiverState::DrainingHandshakeResponse) {
    if (status != UCS_OK) {
      // No server sees the handshake, so none acknowledges the close.
      VLOG(1) << toString()
              << " failed to send the handshake: " << ucs_status_string(status);
      endDrain(/*acknowledged=*/false);
    }
    return;
  }
  // Ignore a completion that arrives after the source moved on.
  if (state != ReceiverState::WaitingForHandshakeComplete) {
    VLOG(2) << toString() << " onHandshake called in state "
            << toName(getState()) << ", ignoring";
    return;
  }
  common::testutil::TestValue::adjust(
      "facebook::velox::ucx_exchange::UcxExchangeSource::onHandshake", &status);
  if (status != UCS_OK) {
    end(ChannelOutcome::transportError(
        formatError("Failed to send handshake to", ucs_status_string(status))));
  } else {
    VLOG(3) << toString() << "+ onHandshake " << ucs_status_string(status);
    // process() posts the receive of the HandshakeResponse, outside the UCX
    // callback.
    setStateIf(
        ReceiverState::WaitingForHandshakeComplete,
        ReceiverState::WaitingForHandshakeResponse);
    communicator_->addToWorkQueue(getSelfPtr());
  }
}

void UcxExchangeSource::getMetadata(ReceiverState waitingState) {
  // Use kMaxMetaBufSize to support tables with many columns.
  // The sender allocates exact size needed; receiver pre-allocates max.
  auto metadataReq = std::make_shared<std::vector<uint8_t>>(kMaxMetaBufSize);
  common::testutil::TestValue::adjust(
      "facebook::velox::ucx_exchange::UcxExchangeSource::getMetadata",
      &metadataReq);
  uint64_t metadataTag = getMetadataTag(channelId_, sequenceNumber_);

  VLOG(3) << toString()
          << " waiting for metadata for chunk: " << sequenceNumber_
          << " using tag: " << std::hex << metadataTag << std::dec;

  communicator_->deferRequestCleanup(std::move(request_));
  auto request =
      endpointRef_->endpoint_
          ->tagRecvBuilder(
              reinterpret_cast<void*>(metadataReq->data()),
              kMaxMetaBufSize,
              ucxx::Tag{metadataTag},
              ucxx::TagMaskFull)
          .callbackFunction(completionCallback(&UcxExchangeSource::onMetadata))
          .callbackData(metadataReq)
          .build();
  // UCX completes the receive inside build() if the metadata arrived already.
  // onMetadata() then ran there and may have posted the data receive into
  // 'request_', which cleanUp() must find to cancel it.
  if (getState() == waitingState) {
    request_ = std::move(request);
  } else {
    communicator_->deferRequestCleanup(std::move(request));
  }
}

void UcxExchangeSource::onMetadata(
    ucs_status_t status,
    std::shared_ptr<void> arg) {
  if (getState() == ReceiverState::WaitingForMetadata &&
      closed_.load(std::memory_order_acquire)) {
    // close() came after the receive was posted, and process() has not acted
    // on it yet. The drain drops what arrived, without allocating.
    startDrain();
  }
  const auto state = getState();
  if (state == ReceiverState::DrainingMetadata) {
    drainMetadata(status, arg);
    return;
  }
  // Ignore a completion that arrives after the source moved on.
  if (state != ReceiverState::WaitingForMetadata) {
    VLOG(2) << toString() << " onMetadata called in state "
            << toName(getState()) << ", ignoring";
    return;
  }
  VLOG(3) << toString() << " + onMetadata " << ucs_status_string(status);

  if (status != UCS_OK) {
    end(ChannelOutcome::transportError(formatError(
        "Failed to receive metadata from", ucs_status_string(status))));
  } else {
    VELOX_CHECK_NOT_NULL(arg, "Didn't get metadata");

    // arg contains the actual serialized metadata, deserialize the metadata
    std::shared_ptr<std::vector<uint8_t>> metadataMsg =
        std::static_pointer_cast<std::vector<uint8_t>>(arg);

    ProducerMessage message;
    std::optional<std::string> decodeError;
    try {
      message = decodeProducerMessage(metadataMsg->data(), kMaxMetaBufSize);
    } catch (...) {
      decodeError = exceptionMessage(std::current_exception());
    }
    if (decodeError.has_value()) {
      end(ChannelOutcome::transportError(
          formatError("Cannot decode message from producer,", *decodeError)));
      return;
    }

    if (std::holds_alternative<ChannelOutcome>(message)) {
      endWithProducerOutcome(std::get<ChannelOutcome>(message));
      return;
    }

    auto ptr = std::make_shared<DataAndMetadata>();
    ptr->metadata = std::move(std::get<MetadataMsg>(message));

    VLOG(3) << toString()
            << " Datasize bytes == " << ptr->metadata.dataSizeBytes;

    // REMOTE EXCHANGE PATH: Allocate buffer and receive via UCXX.
    // The receive stream is never handed downstream, so the sync below waits
    // only for the exchange's own allocations, not for operator kernels.
    auto stream = receiveStream();
    // Store the stream in the DataAndMetadata struct so it can be used later
    // in onData() when creating the PackedTableWithStream.
    ptr->stream = stream;
    try {
      common::testutil::TestValue::adjust(
          "facebook::velox::ucx_exchange::UcxExchangeSource::allocateChunk",
          this);
      ptr->dataBuf = std::make_unique<rmm::device_buffer>(
          ptr->metadata.dataSizeBytes,
          stream,
          cudf::get_current_device_resource_ref());
    } catch (const rmm::bad_alloc& e) {
      VLOG(0) << toString() << " *** RMM  failed to allocate: " << e.what();
      end(ChannelOutcome::transportError(formatError(
          "Failed to allocate GPU memory for a chunk from producer,",
          fmt::format("{} bytes", ptr->metadata.dataSizeBytes))));
      return;
    }

    // sync after allocating.
    stream.sync();

    VLOG(3) << toString() << " Allocated " << ptr->metadata.dataSizeBytes
            << " bytes of device memory";

    // Initiate the transfer of the actual data from GPU-2-GPU
    uint64_t dataTag = getDataTag(channelId_, sequenceNumber_);
    VLOG(3) << toString() << " waiting for data for chunk: " << sequenceNumber_
            << " using tag: " << std::hex << dataTag << std::dec;

    if (!setStateIf(
            ReceiverState::WaitingForMetadata, ReceiverState::WaitingForData)) {
      VLOG(1) << toString() << " onMetadata Invalid previous state ";
      return;
    }
    // Called inside the completion callback of the request it replaces.
    communicator_->deferRequestCleanup(std::move(request_));
    request_ =
        endpointRef_->endpoint_
            ->tagRecvBuilder(
                ptr->dataBuf->data(),
                ptr->metadata.dataSizeBytes,
                ucxx::Tag{dataTag},
                ucxx::TagMaskFull)
            .callbackFunction(completionCallback(&UcxExchangeSource::onData))
            .callbackData(ptr)
            .build();
  }
}

void UcxExchangeSource::onData(ucs_status_t status, std::shared_ptr<void> arg) {
  if (getState() == ReceiverState::WaitingForData &&
      closed_.load(std::memory_order_acquire)) {
    // close() came after the receive was posted, and process() has not acted
    // on it yet. The drain drops the chunk.
    startDrain();
  }
  const auto state = getState();
  if (state == ReceiverState::DrainingData) {
    drainData(status);
    return;
  }
  // Ignore a completion that arrives after the source moved on.
  if (state != ReceiverState::WaitingForData) {
    VLOG(2) << toString() << " onData called in state " << toName(getState())
            << ", ignoring";
    return;
  }
  VLOG(3) << toString() << " + onData " << ucs_status_string(status);

  if (status != UCS_OK) {
    end(ChannelOutcome::transportError(
        formatError("Failed to receive data from", ucs_status_string(status))));
    return;
  }

  VLOG(3) << toString() << "+ onData " << ucs_status_string(status)
          << " got chunk: " << sequenceNumber_;

  this->sequenceNumber_++;

  std::shared_ptr<DataAndMetadata> ptr =
      std::static_pointer_cast<DataAndMetadata>(arg);

  metrics_.numPackedColumns_.addValue(1);
  metrics_.totalBytes_.addValue(ptr->metadata.dataSizeBytes);

  // Create packed_columns from the received metadata and data buffer
  cudf::packed_columns packedCols(
      std::move(ptr->metadata.cudfMetadata), std::move(ptr->dataBuf));

  // Unpack to get the table_view and create a packed_table
  cudf::table_view tableView = cudf::unpack(packedCols);
  auto packedTable = std::make_unique<cudf::packed_table>(
      cudf::packed_table{tableView, std::move(packedCols)});

  // Bundle the packed_table with the stream that was used for allocation
  // and the producer's row count, which the packed table cannot report for
  // itself when it has no columns.
  auto data = std::make_unique<PackedTableWithStream>(
      std::move(packedTable), ptr->stream, ptr->metadata.numRows);

  enqueue(std::move(data));
  setStateIf(ReceiverState::WaitingForData, ReceiverState::ReadyToReceive);
  communicator_->addToWorkQueue(getSelfPtr());
}

void UcxExchangeSource::receiveHandshakeResponse() {
  if (responseReceivePosted_) {
    return;
  }
  responseReceivePosted_ = true;
  // Zero-filled, because UCXX does not report a message shorter than the
  // buffer: a shorter response leaves the version at 0.
  auto responseBuffer =
      std::make_shared<std::array<uint8_t, sizeof(HandshakeResponse)>>();
  uint64_t responseTag = getHandshakeResponseTag(channelId_);

  VLOG(3) << toString()
          << " waiting for HandshakeResponse with tag: " << std::hex
          << responseTag << std::dec;

  communicator_->deferRequestCleanup(std::move(request_));
  // Called from process(), which must not throw out of the Communicator loop.
  std::optional<std::string> error;
  try {
    request_ = endpointRef_->endpoint_
                   ->tagRecvBuilder(
                       responseBuffer->data(),
                       responseBuffer->size(),
                       ucxx::Tag{responseTag},
                       ucxx::TagMaskFull)
                   .callbackFunction(completionCallback(
                       &UcxExchangeSource::onHandshakeResponse))
                   .callbackData(responseBuffer)
                   .build();
  } catch (const std::exception& e) {
    error = e.what();
  }
  if (error.has_value()) {
    end(ChannelOutcome::transportError(
        formatError(kHandshakeResponseFailure, *error)));
  }
}

void UcxExchangeSource::onHandshakeResponse(
    ucs_status_t status,
    std::shared_ptr<void> arg) {
  // A closed source that process() has not yet started to drain handles the
  // response as an open one does: process() then sends the close message, and
  // drains unless the response rejected the handshake.
  const auto state = getState();
  if (state == ReceiverState::DrainingHandshakeResponse) {
    drainHandshakeResponse(status, arg);
    return;
  }
  // Ignore a completion that arrives after the source moved on.
  if (state != ReceiverState::WaitingForHandshakeResponse) {
    VLOG(2) << toString() << " onHandshakeResponse called in state "
            << toName(getState()) << ", ignoring";
    return;
  }

  if (status != UCS_OK) {
    end(ChannelOutcome::transportError(
        formatError(kHandshakeResponseFailure, ucs_status_string(status))));
    return;
  }

  const auto response = decodeHandshakeResponse(
      *std::static_pointer_cast<std::array<uint8_t, sizeof(HandshakeResponse)>>(
          arg));

  // The status values are those of this worker's version only.
  if (response.protocolVersion == kProtocolVersion &&
      response.status == HandshakeStatus::kMalformedHandshake) {
    end(ChannelOutcome::transportError(formatError(
        "Producer rejected the handshake as malformed,",
        fmt::format(
            "this worker sent a handshake of {} bytes of protocol version {}",
            sizeof(HandshakeMsg),
            kProtocolVersion))));
    return;
  }

  // A server of another version, or one that rejects this source, will not
  // serve it. An unknown status is a rejection too.
  if (response.status != HandshakeStatus::kAccepted ||
      response.protocolVersion != kProtocolVersion) {
    end(ChannelOutcome::versionMismatch(
        fmt::format(
            "UCX exchange peers must run the same protocol version: this worker "
            "runs {}, producer worker {}:{} runs {}",
            kProtocolVersion,
            host_,
            port_,
            response.protocolVersion)));
    return;
  }

  queue_->sourceOpened(sourceId_);
  isIntraNodeTransfer_ = response.isIntraNodeTransfer;

  VLOG(3) << toString() << " + onHandshakeResponse isIntraNodeTransfer="
          << isIntraNodeTransfer_;

  setStateIf(
      ReceiverState::WaitingForHandshakeResponse,
      ReceiverState::ReadyToReceive);
  communicator_->addToWorkQueue(getSelfPtr());
}

void UcxExchangeSource::waitForIntraNodeData() {
  // Check if close() was called
  if (closed_.load(std::memory_order_acquire)) {
    VLOG(3) << toString()
            << " waitForIntraNodeData called after close, ignoring";
    return;
  }

  IntraNodeTransferKey key{
      partitionKey_.taskId, partitionKey_.destination, sequenceNumber_};

  auto result = IntraNodeTransferRegistry::getInstance()->poll(key);

  if (!result.has_value()) {
    // Data not ready yet, re-queue to try again
    ++intraNodePollCount_;
    if (intraNodePollCount_ % 100 == 0) {
      VLOG(2) << "[INTRA] [ExSrc " << toString() << " seq=" << sequenceNumber_
              << "] still polling for data, polls=" << intraNodePollCount_;
    }
    communicator_->addToWorkQueue(getSelfPtr());
    return;
  }

  intraNodePollCount_ = 0;
  onIntraNodeData(
      std::move(result->data), result->numRows, result->atEnd, result->outcome);
}

void UcxExchangeSource::onIntraNodeData(
    std::shared_ptr<cudf::packed_columns> data,
    vector_size_t numRows,
    bool atEnd,
    const ChannelOutcome& outcome) {
  // Check if close() was called
  if (closed_.load(std::memory_order_acquire)) {
    VLOG(3) << toString() << " onIntraNodeData called after close, ignoring";
    return;
  }

  if (atEnd) {
    VLOG(3) << toString() << " Intra-node transfer: end of stream";
    endWithProducerOutcome(outcome);
    return;
  }

  if (!data) {
    // Error - should not happen if atEnd is false
    end(ChannelOutcome::transportError(
        fmt::format(
            "Intra-node transfer data is null for task {}, dest {}, seq {}",
            partitionKey_.taskId,
            partitionKey_.destination,
            sequenceNumber_)));
    return;
  }

  VLOG(3) << toString()
          << " Intra-node transfer: received data for seq=" << sequenceNumber_
          << " size=" << data->gpu_data->size();

  metrics_.numPackedColumns_.addValue(1);
  metrics_.totalBytes_.addValue(data->gpu_data->size());

  // Convert packed_columns to PackedTableWithStream for the queue.
  // Create packed_columns from the shared data.
  cudf::packed_columns packedCols(
      std::move(data->metadata), std::move(data->gpu_data));

  // Unpack to get the table_view and create a packed_table
  cudf::table_view tableView = cudf::unpack(packedCols);
  auto packedTable = std::make_unique<cudf::packed_table>(
      cudf::packed_table{tableView, std::move(packedCols)});

  // The stream only tags the table: UcxExchange binds it to a stream of the
  // consumer's driver thread before it goes downstream. The producer already
  // synchronized before enqueuing, so the GPU data is ready.
  auto stream =
      facebook::velox::cudf_velox::cudfGlobalStreamPool().get_stream();
  auto tableWithStream = std::make_unique<PackedTableWithStream>(
      std::move(packedTable), stream, numRows);

  enqueue(std::move(tableWithStream));

  this->sequenceNumber_++;
  setStateIf(
      ReceiverState::WaitingForIntraNodeData, ReceiverState::ReadyToReceive);
  communicator_->addToWorkQueue(getSelfPtr());
}

bool UcxExchangeSource::setStateIf(
    UcxExchangeSource::ReceiverState expected,
    UcxExchangeSource::ReceiverState desired) {
  ReceiverState exp = expected;
  // since spurious failures can happen even if state_ == expected, we need
  // to do this in a loop.
  while (!state_.compare_exchange_strong(
      exp, desired, std::memory_order_acq_rel, std::memory_order_relaxed)) {
    if (exp != expected) {
      // no spurious failure, state isn't what we've expected.
      return false;
    }
    // spurious failure.
    exp = expected; // reset for the next try
  }
  VLOG(2) << (isIntraNodeTransfer_ ? "[INTRA]" : "[REMOTE]") << " [ExSrc "
          << toString() << " seq=" << sequenceNumber_ << "] "
          << toName(expected) << " -> " << toName(desired);
  return true;
}

} // namespace facebook::velox::ucx_exchange
