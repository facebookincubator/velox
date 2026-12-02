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
#include "velox/experimental/ucx-exchange/UcxChannelState.h"

#include <string_view>
#include <utility>

#include "folly/container/F14Map.h"
#include "velox/common/EnumDefine.h"
#include "velox/common/base/Exceptions.h"

namespace facebook::velox::ucx_exchange {

namespace {
const folly::F14FastMap<OutcomeKind, std::string_view>& outcomeKindNames() {
  static const folly::F14FastMap<OutcomeKind, std::string_view> kNames = {
      {OutcomeKind::kClean, "CLEAN"},
      {OutcomeKind::kProducerError, "PRODUCER_ERROR"},
      {OutcomeKind::kTransportError, "TRANSPORT_ERROR"},
      {OutcomeKind::kVersionMismatch, "VERSION_MISMATCH"},
  };
  return kNames;
}

const folly::F14FastMap<DestinationState, std::string_view>&
destinationStateNames() {
  static const folly::F14FastMap<DestinationState, std::string_view> kNames = {
      {DestinationState::kUnpublished, "UNPUBLISHED"},
      {DestinationState::kOpen, "OPEN"},
      {DestinationState::kEnded, "ENDED"},
      {DestinationState::kReleased, "RELEASED"},
  };
  return kNames;
}

const folly::F14FastMap<DestinationEvent, std::string_view>&
destinationEventNames() {
  static const folly::F14FastMap<DestinationEvent, std::string_view> kNames = {
      {DestinationEvent::kPublished, "PUBLISHED"},
      {DestinationEvent::kEndMarkerTaken, "END_MARKER_TAKEN"},
      {DestinationEvent::kRemoved, "REMOVED"},
      {DestinationEvent::kResultsDeleted, "RESULTS_DELETED"},
      {DestinationEvent::kConsumerGone, "CONSUMER_GONE"},
      {DestinationEvent::kSendFailed, "SEND_FAILED"},
  };
  return kNames;
}

const folly::F14FastMap<SourceState, std::string_view>& sourceStateNames() {
  static const folly::F14FastMap<SourceState, std::string_view> kNames = {
      {SourceState::kRegistered, "REGISTERED"},
      {SourceState::kOpen, "OPEN"},
      {SourceState::kEnded, "ENDED"},
      {SourceState::kReleased, "RELEASED"},
  };
  return kNames;
}

const folly::F14FastMap<SourceEvent, std::string_view>& sourceEventNames() {
  static const folly::F14FastMap<SourceEvent, std::string_view> kNames = {
      {SourceEvent::kResponseAccepted, "RESPONSE_ACCEPTED"},
      {SourceEvent::kEnded, "ENDED"},
      {SourceEvent::kClientClosed, "CLIENT_CLOSED"},
  };
  return kNames;
}
} // namespace

VELOX_DEFINE_ENUM_NAME(OutcomeKind, outcomeKindNames);
VELOX_DEFINE_ENUM_NAME(DestinationState, destinationStateNames);
VELOX_DEFINE_ENUM_NAME(DestinationEvent, destinationEventNames);
VELOX_DEFINE_ENUM_NAME(SourceState, sourceStateNames);
VELOX_DEFINE_ENUM_NAME(SourceEvent, sourceEventNames);

ChannelOutcome ChannelOutcome::clean() {
  return {};
}

ChannelOutcome ChannelOutcome::producerError(std::string error) {
  return {OutcomeKind::kProducerError, std::move(error)};
}

ChannelOutcome ChannelOutcome::transportError(std::string error) {
  return {OutcomeKind::kTransportError, std::move(error)};
}

ChannelOutcome ChannelOutcome::versionMismatch(std::string error) {
  return {OutcomeKind::kVersionMismatch, std::move(error)};
}

bool ChannelOutcome::isClean() const {
  return kind == OutcomeKind::kClean;
}

DestinationDecision decideDestination(
    DestinationState current,
    DestinationEvent event,
    const ChannelOutcome& candidate) {
  // Every pair is named. A late event happens in normal races and leaves the
  // state as it is. An impossible pair is a bug: Debug builds throw, and
  // Release builds keep the state, since the decisions run under locks and on
  // the Communicator thread.
  switch (event) {
    case DestinationEvent::kPublished:
      switch (current) {
        case DestinationState::kUnpublished:
          return {DestinationState::kOpen};
        case DestinationState::kOpen:
        case DestinationState::kEnded:
          VELOX_DCHECK(
              false,
              "Impossible UCX exchange destination event: state {}, event {}",
              current,
              event);
          return {current};
        case DestinationState::kReleased:
          // The consumer closed before the destination was published.
          return {current};
      }
      break;
    case DestinationEvent::kEndMarkerTaken:
      switch (current) {
        case DestinationState::kOpen:
          return {DestinationState::kEnded, ChannelOutcome::clean()};
        case DestinationState::kUnpublished:
        case DestinationState::kEnded:
        case DestinationState::kReleased:
          VELOX_DCHECK(
              false,
              "Impossible UCX exchange destination event: state {}, event {}",
              current,
              event);
          return {current};
      }
      break;
    case DestinationEvent::kRemoved:
      switch (current) {
        case DestinationState::kUnpublished:
        case DestinationState::kOpen:
          return {
              DestinationState::kEnded,
              candidate,
              /*freeChunks=*/true};
        case DestinationState::kEnded:
          // The server took the end marker first: the clean end stands.
          return {current};
        case DestinationState::kReleased:
          // The consumer closed first.
          return {current};
      }
      break;
    case DestinationEvent::kResultsDeleted:
      switch (current) {
        case DestinationState::kUnpublished:
          return {
              DestinationState::kReleased,
              candidate,
              /*freeChunks=*/true};
        case DestinationState::kOpen:
          return {
              DestinationState::kEnded,
              candidate,
              /*freeChunks=*/true};
        case DestinationState::kEnded:
          return {
              DestinationState::kReleased,
              std::nullopt,
              /*freeChunks=*/true};
        case DestinationState::kReleased:
          // A second deletion, or one after the consumer closed.
          return {current};
      }
      break;
    case DestinationEvent::kConsumerGone:
      switch (current) {
        case DestinationState::kUnpublished:
        case DestinationState::kOpen:
        case DestinationState::kEnded:
          return {
              DestinationState::kReleased,
              std::nullopt,
              /*freeChunks=*/true};
        case DestinationState::kReleased:
          // A close message after the endpoint closed.
          return {current};
      }
      break;
    case DestinationEvent::kSendFailed:
      switch (current) {
        case DestinationState::kUnpublished:
          // A server that failed before the destination is published, as
          // while the output queue is Pending. A later reader gets the error,
          // and the task fails, once it initializes if it has not yet.
          return {
              DestinationState::kReleased,
              candidate,
              /*freeChunks=*/true,
              /*failTask=*/true};
        case DestinationState::kOpen:
        case DestinationState::kEnded:
          return {
              DestinationState::kReleased,
              std::nullopt,
              /*freeChunks=*/true,
              /*failTask=*/true};
        case DestinationState::kReleased:
          // The destination was released while its last send was pending.
          return {current};
      }
      break;
  }
  VELOX_DCHECK(
      false,
      "Unknown UCX exchange destination state or event: state {}, event {}",
      current,
      event);
  return {current};
}

SourceDecision decideSource(
    SourceState current,
    SourceEvent event,
    const ChannelOutcome& outcome) {
  // Every pair is named. On the consumer side each pair that is not a
  // transition is a late event and leaves the state as it is.
  switch (event) {
    case SourceEvent::kResponseAccepted:
      switch (current) {
        case SourceState::kRegistered:
          return {SourceState::kOpen};
        case SourceState::kOpen:
        case SourceState::kEnded:
        case SourceState::kReleased:
          // A second response, or one after the source ended or closed.
          return {current};
      }
      break;
    case SourceEvent::kEnded:
      switch (current) {
        case SourceState::kRegistered:
        case SourceState::kOpen:
          return {SourceState::kEnded, outcome};
        case SourceState::kEnded:
        case SourceState::kReleased:
          // A second end, or an error after the client closed.
          return {current};
      }
      break;
    case SourceEvent::kClientClosed:
      switch (current) {
        case SourceState::kRegistered:
        case SourceState::kOpen:
          return {
              SourceState::kReleased,
              std::nullopt,
              /*tellServer=*/true};
        case SourceState::kEnded:
          return {SourceState::kReleased};
        case SourceState::kReleased:
          // A second close.
          return {current};
      }
      break;
  }
  VELOX_DCHECK(
      false,
      "Unknown UCX exchange source state or event: state {}, event {}",
      current,
      event);
  return {current};
}

std::string truncateProducerError(std::string error) {
  static constexpr std::string_view kTruncated{"...(truncated)"};
  if (error.size() > kMaxProducerErrorSize) {
    auto end = kMaxProducerErrorSize - kTruncated.size();
    // Back up to the start of a UTF-8 character.
    while (end > 0 && (static_cast<unsigned char>(error[end]) & 0xC0) == 0x80) {
      --end;
    }
    error.resize(end);
    error.append(kTruncated);
  }
  return error;
}

SendFailureCause classifySendFailure(bool closedByServer, bool endpointAlive) {
  if (closedByServer) {
    return SendFailureCause::kNone;
  }
  return endpointAlive ? SendFailureCause::kSendFailed
                       : SendFailureCause::kConsumerGone;
}

} // namespace facebook::velox::ucx_exchange
