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
#include "velox/experimental/ucx-exchange/UcxExchangeProtocol.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "velox/common/base/Exceptions.h"
#include "velox/common/base/tests/GTestUtils.h"
#include "velox/experimental/ucx-exchange/PartitionKey.h"
#include "velox/experimental/ucx-exchange/UcxChannelState.h"

namespace facebook::velox::ucx_exchange {
namespace {

// Byte offsets of the header fields: [magic u32][totalSize u32][kind u8].
constexpr size_t kTotalSizeOffset = 4;
constexpr size_t kKindOffset = 8;
constexpr size_t kHeaderSize = 9;
// The end body follows the header: [outcome u8][errorSize u32][error bytes].
constexpr size_t kOutcomeOffset = kHeaderSize;
constexpr size_t kErrorSizeOffset = kHeaderSize + 1;

MetadataMsg makeChunk() {
  MetadataMsg chunk;
  chunk.cudfMetadata =
      std::make_unique<std::vector<uint8_t>>(std::vector<uint8_t>{1, 2, 3});
  chunk.dataSizeBytes = 1'024;
  chunk.numRows = 7;
  return chunk;
}

std::vector<uint8_t> toBytes(
    const std::pair<std::shared_ptr<uint8_t>, size_t>& serialized) {
  return {serialized.first.get(), serialized.first.get() + serialized.second};
}

template <typename T>
void put(std::vector<uint8_t>& bytes, size_t offset, T value) {
  std::memcpy(bytes.data() + offset, &value, sizeof(value));
}

TEST(UcxExchangeProtocolTest, handshakePrefixIsFrozen) {
  // Every protocol version starts its handshake with these two fields.
  EXPECT_EQ(offsetof(HandshakeMsg, protocolVersion), 0);
  EXPECT_EQ(offsetof(HandshakeMsg, channelId), 4);
  EXPECT_EQ(HandshakeMsg{}.protocolVersion, kProtocolVersion);

  HandshakeMsg sent{};
  sent.channelId = 0xA1B2C3D4;
  sent.destination = 17;
  sent.workerId = 0x0102030405060708;
  std::strncpy(sent.taskId, "query.1.2.3", sizeof(sent.taskId) - 1);
  std::vector<uint8_t> bytes(sizeof(sent));
  std::memcpy(bytes.data(), &sent, sizeof(sent));

  uint32_t version{0};
  std::memcpy(&version, bytes.data(), sizeof(version));
  EXPECT_EQ(version, kProtocolVersion);
  uint32_t channelId{0};
  std::memcpy(&channelId, bytes.data() + 4, sizeof(channelId));
  EXPECT_EQ(channelId, 0xA1B2C3D4);

  HandshakeMsg received{};
  std::memcpy(&received, bytes.data(), bytes.size());
  EXPECT_EQ(received.protocolVersion, kProtocolVersion);
  EXPECT_EQ(received.channelId, 0xA1B2C3D4);
  EXPECT_EQ(received.destination, 17);
  EXPECT_EQ(received.workerId, 0x0102030405060708);
  EXPECT_STREQ(received.taskId, "query.1.2.3");
}

TEST(UcxExchangeProtocolTest, handshakeResponseIsSixteenBytes) {
  EXPECT_EQ(sizeof(HandshakeResponse), 16);
  EXPECT_EQ(offsetof(HandshakeResponse, protocolVersion), 8);
}

TEST(UcxExchangeProtocolTest, shortResponseReadsVersionZero) {
  // A response of 8 bytes, which no protocol version sends, leaves the 16-byte
  // buffer zero beyond them.
  std::array<uint8_t, sizeof(HandshakeResponse)> bytes{};
  bytes[0] = 1;

  const auto response = decodeHandshakeResponse(bytes);
  EXPECT_TRUE(response.isIntraNodeTransfer);
  EXPECT_EQ(response.protocolVersion, 0);
  EXPECT_EQ(response.status, HandshakeStatus::kAccepted);
}

TEST(UcxExchangeProtocolTest, currentResponseRoundTrips) {
  for (const auto& [status, wireValue] :
       {std::pair{HandshakeStatus::kAccepted, 0},
        std::pair{HandshakeStatus::kVersionMismatch, 1},
        std::pair{HandshakeStatus::kMalformedHandshake, 2}}) {
    SCOPED_TRACE(wireValue);
    HandshakeResponse sent;
    sent.status = status;
    std::array<uint8_t, sizeof(HandshakeResponse)> bytes{};
    std::memcpy(bytes.data(), &sent, sizeof(sent));
    EXPECT_EQ(bytes[offsetof(HandshakeResponse, status)], wireValue);

    const auto response = decodeHandshakeResponse(bytes);
    EXPECT_FALSE(response.isIntraNodeTransfer);
    EXPECT_EQ(response.status, status);
    EXPECT_EQ(response.protocolVersion, kProtocolVersion);
  }
}

// The close tag is the close operation with zero upper bits: the close
// message's body names its task and destination.
TEST(UcxExchangeProtocolTest, closeTagIsTheCloseOperationAlone) {
  const auto tag = getCloseTag();
  EXPECT_EQ(tag, CLOSE_TAG);
  EXPECT_EQ(tag >> 32, 0);
  EXPECT_EQ(tag & kOperationTagMask, CLOSE_TAG);
  EXPECT_EQ(tag & kSequenceNumberMask, 0);
  EXPECT_NE(tag, getHandshakeResponseTag(0));
  EXPECT_NE(tag, getMetadataTag(0, 0));
  EXPECT_NE(tag, getDataTag(0, 0));
}

TEST(UcxExchangeProtocolTest, tagsKeepTheSequenceNumberInItsField) {
  const uint32_t channelId = 7;
  // A sequence number above 24 bits must not reach the operation or channel
  // fields.
  const uint64_t wrapped = (1u << 24) + 5;
  EXPECT_EQ(getMetadataTag(channelId, wrapped), getMetadataTag(channelId, 5));
  EXPECT_EQ(getDataTag(channelId, wrapped), getDataTag(channelId, 5));
  EXPECT_NE(
      getMetadataTag(channelId, wrapped), getHandshakeResponseTag(channelId));
  EXPECT_NE(getDataTag(channelId, wrapped), getHandshakeResponseTag(channelId));
  // The largest sequence number keeps its operation and channel.
  const uint64_t last = kSequenceNumberMask;
  EXPECT_EQ(getMetadataTag(channelId, last) & kOperationTagMask, METADATA_TAG);
  EXPECT_EQ(getDataTag(channelId, last) & kOperationTagMask, DATA_TAG);
  EXPECT_EQ(getDataTag(channelId, last) >> 32, channelId);
}

TEST(UcxExchangeProtocolTest, channelTagsCarryTheChannelId) {
  const uint32_t channelId = 0xFEDCBA98;
  EXPECT_EQ(
      getHandshakeResponseTag(channelId),
      0xFEDCBA98'00000000 | HANDSHAKE_RESPONSE_TAG);
  EXPECT_EQ(
      getMetadataTag(channelId, 5), 0xFEDCBA98'00000000 | METADATA_TAG | 5);
  EXPECT_EQ(getDataTag(channelId, 5), 0xFEDCBA98'00000000 | DATA_TAG | 5);
}

TEST(UcxExchangeProtocolTest, legacyResponseTagCarriesTheKeyHash) {
  // A consumer of version 0 receives its response on this tag.
  const PartitionKey key{"query.1.2.3", 4};
  EXPECT_EQ(
      getLegacyHandshakeResponseTag(key),
      (uint64_t{fnv1a_32("query.1.2.3/4")} << 32) | HANDSHAKE_RESPONSE_TAG);
}

TEST(UcxExchangeProtocolTest, chunkRoundTrips) {
  auto chunk = makeChunk();
  const auto serialized = chunk.serialize();
  EXPECT_EQ(serialized.second, chunk.getSerializedSize());

  const auto message = decodeProducerMessage(
      serialized.first.get(), static_cast<size_t>(serialized.second));
  ASSERT_TRUE(std::holds_alternative<MetadataMsg>(message));
  const auto& decoded = std::get<MetadataMsg>(message);
  ASSERT_NE(decoded.cudfMetadata, nullptr);
  EXPECT_EQ(*decoded.cudfMetadata, (std::vector<uint8_t>{1, 2, 3}));
  EXPECT_EQ(decoded.dataSizeBytes, 1'024);
  EXPECT_EQ(decoded.numRows, 7);
}

// A chunk's metadata message is the header, the cuDF metadata with its size,
// the data size and the row count: 29 bytes and the cuDF metadata.
TEST(UcxExchangeProtocolTest, chunkSizeIsTheFixedPartPlusTheCudfMetadata) {
  constexpr size_t kFixedSize =
      kHeaderSize + sizeof(uint64_t) + sizeof(int64_t) + sizeof(int32_t);
  static_assert(kFixedSize == 29);
  for (const size_t cudfSize : {size_t{0}, size_t{3}, size_t{1'000}}) {
    SCOPED_TRACE(cudfSize);
    MetadataMsg chunk;
    chunk.cudfMetadata = std::make_unique<std::vector<uint8_t>>(cudfSize, 0xAB);
    chunk.dataSizeBytes = 1'024;
    chunk.numRows = 7;
    EXPECT_EQ(chunk.getSerializedSize(), kFixedSize + cudfSize);

    const auto bytes = toBytes(chunk.serialize());
    ASSERT_EQ(bytes.size(), kFixedSize + cudfSize);
    uint32_t totalSize{0};
    std::memcpy(&totalSize, bytes.data() + kTotalSizeOffset, sizeof(totalSize));
    EXPECT_EQ(totalSize, kFixedSize + cudfSize);
    // The row count is the last field.
    int32_t numRows{0};
    std::memcpy(
        &numRows,
        bytes.data() + bytes.size() - sizeof(numRows),
        sizeof(numRows));
    EXPECT_EQ(numRows, 7);
  }
}

TEST(UcxExchangeProtocolTest, chunkReadsFromALargerBuffer) {
  // The source receives into a buffer of kMaxMetaBufSize bytes, most of which
  // the message does not fill.
  auto chunk = makeChunk();
  const auto serialized = chunk.serialize();
  std::vector<uint8_t> buffer(kMaxMetaBufSize);
  std::memcpy(buffer.data(), serialized.first.get(), serialized.second);

  const auto message = decodeProducerMessage(buffer.data(), buffer.size());
  ASSERT_TRUE(std::holds_alternative<MetadataMsg>(message));
  EXPECT_EQ(std::get<MetadataMsg>(message).numRows, 7);
}

TEST(UcxExchangeProtocolTest, endRoundTripsClean) {
  const auto serialized = serializeEndMessage(ChannelOutcome::clean());
  EXPECT_LE(serialized.second, 16);

  const auto message =
      decodeProducerMessage(serialized.first.get(), serialized.second);
  ASSERT_TRUE(std::holds_alternative<ChannelOutcome>(message));
  EXPECT_EQ(std::get<ChannelOutcome>(message), ChannelOutcome::clean());
}

TEST(UcxExchangeProtocolTest, endRoundTripsProducerError) {
  const auto outcome =
      ChannelOutcome::producerError("Injected producer failure");
  const auto serialized = serializeEndMessage(outcome);

  const auto message =
      decodeProducerMessage(serialized.first.get(), serialized.second);
  ASSERT_TRUE(std::holds_alternative<ChannelOutcome>(message));
  EXPECT_EQ(std::get<ChannelOutcome>(message), outcome);
}

TEST(UcxExchangeProtocolTest, endRoundTripsLongestProducerError) {
  const auto outcome =
      ChannelOutcome::producerError(std::string(kMaxProducerErrorSize, 'x'));
  const auto serialized = serializeEndMessage(outcome);

  const auto message =
      decodeProducerMessage(serialized.first.get(), serialized.second);
  EXPECT_EQ(std::get<ChannelOutcome>(message), outcome);
}

// A producer error without a message still fails its consumer with one.
TEST(UcxExchangeProtocolTest, endWithEmptyProducerErrorDecodesAMessage) {
  const auto serialized =
      serializeEndMessage(ChannelOutcome::producerError(""));

  const auto message =
      decodeProducerMessage(serialized.first.get(), serialized.second);
  ASSERT_TRUE(std::holds_alternative<ChannelOutcome>(message));
  EXPECT_EQ(
      std::get<ChannelOutcome>(message),
      ChannelOutcome::producerError(
          "Producer failed without an error message"));
}

TEST(UcxExchangeProtocolTest, endRejectsOversizedError) {
  const auto oversized = ChannelOutcome::producerError(std::string(4'097, 'x'));
  VELOX_ASSERT_THROW(
      serializeEndMessage(oversized), "Producer error exceeds its bound");
}

TEST(UcxExchangeProtocolTest, endRejectsOutcomesThatDoNotTravel) {
  VELOX_ASSERT_THROW(
      serializeEndMessage(ChannelOutcome::transportError("Cannot send")),
      "Only a clean end or a producer error travels in an end message");
  VELOX_ASSERT_THROW(
      serializeEndMessage(ChannelOutcome::versionMismatch("Other version")),
      "Only a clean end or a producer error travels in an end message");
}

TEST(UcxExchangeProtocolTest, endRejectsCleanWithError) {
  ChannelOutcome outcome;
  outcome.kind = OutcomeKind::kClean;
  outcome.error = "Unexpected";
  VELOX_ASSERT_THROW(
      serializeEndMessage(outcome), "A clean end carries no error");
}

TEST(UcxExchangeProtocolTest, decodeRejectsShortBuffer) {
  const auto serialized = serializeEndMessage(ChannelOutcome::clean());
  VELOX_ASSERT_THROW(
      decodeProducerMessage(serialized.first.get(), kHeaderSize - 1),
      "Message shorter than its header");
}

TEST(UcxExchangeProtocolTest, decodeRejectsBadMagic) {
  auto bytes = toBytes(serializeEndMessage(ChannelOutcome::clean()));
  put<uint32_t>(bytes, 0, kMagicNumber + 1);
  VELOX_ASSERT_THROW(
      decodeProducerMessage(bytes.data(), bytes.size()),
      "Unexpected magic number");
}

TEST(UcxExchangeProtocolTest, decodeRejectsSizeBeyondBuffer) {
  auto bytes = toBytes(serializeEndMessage(ChannelOutcome::clean()));
  put<uint32_t>(
      bytes, kTotalSizeOffset, static_cast<uint32_t>(bytes.size() + 1));
  VELOX_ASSERT_THROW(
      decodeProducerMessage(bytes.data(), bytes.size()),
      "Message size exceeds the receive buffer");
}

TEST(UcxExchangeProtocolTest, decodeRejectsSizeBelowHeader) {
  auto bytes = toBytes(serializeEndMessage(ChannelOutcome::clean()));
  put<uint32_t>(
      bytes, kTotalSizeOffset, static_cast<uint32_t>(kHeaderSize - 1));
  VELOX_ASSERT_THROW(
      decodeProducerMessage(bytes.data(), bytes.size()),
      "Message shorter than its header");
}

TEST(UcxExchangeProtocolTest, decodeRejectsUnknownKind) {
  auto bytes = toBytes(serializeEndMessage(ChannelOutcome::clean()));
  put<uint8_t>(bytes, kKindOffset, 3);
  VELOX_ASSERT_THROW(
      decodeProducerMessage(bytes.data(), bytes.size()),
      "Unknown message kind");
  put<uint8_t>(bytes, kKindOffset, 0);
  VELOX_ASSERT_THROW(
      decodeProducerMessage(bytes.data(), bytes.size()),
      "Unknown message kind");
}

TEST(UcxExchangeProtocolTest, decodeRejectsTruncatedEnd) {
  auto bytes = toBytes(
      serializeEndMessage(ChannelOutcome::producerError("Injected failure")));
  // The error is longer than the bytes that remain in the message.
  auto longer = bytes;
  put<uint32_t>(longer, kErrorSizeOffset, 1'000);
  VELOX_ASSERT_THROW(
      decodeProducerMessage(longer.data(), longer.size()),
      "Truncated end message");

  // The message ends before the error size.
  auto cut = bytes;
  put<uint32_t>(
      cut, kTotalSizeOffset, static_cast<uint32_t>(kOutcomeOffset + 2));
  VELOX_ASSERT_THROW(
      decodeProducerMessage(cut.data(), cut.size()), "Truncated end message");
}

TEST(UcxExchangeProtocolTest, decodeRejectsInvalidEnd) {
  auto bytes = toBytes(serializeEndMessage(ChannelOutcome::clean()));
  put<uint8_t>(bytes, kOutcomeOffset, 2);
  VELOX_ASSERT_THROW(
      decodeProducerMessage(bytes.data(), bytes.size()),
      "Invalid end message outcome");

  // A clean end carries no error.
  auto withError = toBytes(
      serializeEndMessage(ChannelOutcome::producerError("Injected failure")));
  put<uint8_t>(withError, kOutcomeOffset, 0);
  VELOX_ASSERT_THROW(
      decodeProducerMessage(withError.data(), withError.size()),
      "Invalid end message outcome");
}

TEST(UcxExchangeProtocolTest, decodeRejectsOversizedError) {
  // Build the oversized message by hand: serializeEndMessage refuses it.
  const std::string error(kMaxProducerErrorSize + 1, 'x');
  std::vector<uint8_t> bytes(
      kErrorSizeOffset + sizeof(uint32_t) + error.size());
  put<uint32_t>(bytes, 0, kMagicNumber);
  put<uint32_t>(bytes, kTotalSizeOffset, static_cast<uint32_t>(bytes.size()));
  put<uint8_t>(
      bytes, kKindOffset, static_cast<uint8_t>(ProducerMessageKind::kEnd));
  put<uint8_t>(bytes, kOutcomeOffset, 1);
  put<uint32_t>(bytes, kErrorSizeOffset, static_cast<uint32_t>(error.size()));
  std::memcpy(
      bytes.data() + kErrorSizeOffset + sizeof(uint32_t),
      error.data(),
      error.size());
  VELOX_ASSERT_THROW(
      decodeProducerMessage(bytes.data(), bytes.size()),
      "Producer error exceeds its bound");
}

TEST(UcxExchangeProtocolTest, decodeRejectsTruncatedChunk) {
  auto chunk = makeChunk();
  const auto bytes = toBytes(chunk.serialize());

  // Each cut keeps a valid header and magic but ends inside a field.
  for (size_t cut = kHeaderSize; cut < bytes.size(); ++cut) {
    SCOPED_TRACE(cut);
    auto truncated = bytes;
    put<uint32_t>(truncated, kTotalSizeOffset, static_cast<uint32_t>(cut));
    VELOX_ASSERT_THROW(
        decodeProducerMessage(truncated.data(), truncated.size()),
        "Truncated chunk metadata");
  }
}

TEST(UcxExchangeProtocolTest, decodeRejectsChunkLengthsBeyondMessage) {
  auto chunk = makeChunk();
  const auto bytes = toBytes(chunk.serialize());

  // The cuDF metadata length is the first field of the body.
  auto metadata = bytes;
  put<uint64_t>(metadata, kHeaderSize, UINT64_MAX);
  VELOX_ASSERT_THROW(
      decodeProducerMessage(metadata.data(), metadata.size()),
      "Truncated chunk metadata");
}

TEST(UcxExchangeProtocolTest, closeMessageRoundTrip) {
  const PartitionKey key{"task.1.0.0.0", 3};
  const auto bytes = encodeCloseMessage(key);
  EXPECT_EQ(bytes.size(), kMaxControlMessageSize);
  EXPECT_EQ(sizeof(ControlMessageHeader), 8);
  EXPECT_EQ(sizeof(CloseBody), 260);
  const auto decoded = decodeControlMessage(bytes.data(), bytes.size());
  ASSERT_TRUE(std::holds_alternative<PartitionKey>(decoded));
  EXPECT_EQ(std::get<PartitionKey>(decoded), key);
}

TEST(UcxExchangeProtocolTest, closeMessageTruncatesLongTaskId) {
  const std::string taskId(300, 'a');
  const auto bytes = encodeCloseMessage({taskId, 9});
  ASSERT_EQ(bytes.size(), kMaxControlMessageSize);
  const auto decoded = decodeControlMessage(bytes.data(), bytes.size());
  ASSERT_TRUE(std::holds_alternative<PartitionKey>(decoded));
  EXPECT_EQ(
      std::get<PartitionKey>(decoded),
      (PartitionKey{std::string(sizeof(CloseBody::taskId) - 1, 'a'), 9}));
}

TEST(UcxExchangeProtocolTest, unknownControlTypeIsRejected) {
  auto bytes = encodeCloseMessage({"task.1.0.0.0", 3});
  const uint32_t type = 7;
  std::memcpy(bytes.data() + offsetof(ControlMessageHeader, type), &type, 4);
  const auto decoded = decodeControlMessage(bytes.data(), bytes.size());
  ASSERT_TRUE(std::holds_alternative<std::string>(decoded));
  EXPECT_NE(
      std::get<std::string>(decoded).find(
          "Unknown UCX exchange control message type: 7"),
      std::string::npos)
      << std::get<std::string>(decoded);
}

TEST(UcxExchangeProtocolTest, controlLengthMismatchIsRejected) {
  auto bytes = encodeCloseMessage({"task.1.0.0.0", 3});
  const uint32_t length = 100;
  std::memcpy(
      bytes.data() + offsetof(ControlMessageHeader, length), &length, 4);
  const auto decoded = decodeControlMessage(bytes.data(), bytes.size());
  ASSERT_TRUE(std::holds_alternative<std::string>(decoded));
  EXPECT_NE(std::get<std::string>(decoded).find("length"), std::string::npos)
      << std::get<std::string>(decoded);
}

TEST(UcxExchangeProtocolTest, closeForDestinationOutOfRangeIsRejected) {
  const auto bytes = encodeCloseMessage({"task.1.0.0.0", 0x8000'0000});
  const auto decoded = decodeControlMessage(bytes.data(), bytes.size());
  ASSERT_TRUE(std::holds_alternative<std::string>(decoded));
  EXPECT_NE(
      std::get<std::string>(decoded).find("destination"), std::string::npos)
      << std::get<std::string>(decoded);
  // The largest destination that a partition number can hold still decodes.
  const auto last = encodeCloseMessage({"task.1.0.0.0", 0x7FFF'FFFF});
  EXPECT_TRUE(
      std::holds_alternative<PartitionKey>(
          decodeControlMessage(last.data(), last.size())));
}

TEST(UcxExchangeProtocolTest, shortControlMessageIsRejected) {
  const auto bytes = encodeCloseMessage({"task.1.0.0.0", 3});
  EXPECT_TRUE(
      std::holds_alternative<std::string>(
          decodeControlMessage(bytes.data(), 4)));
  // A header whose body the buffer does not hold.
  EXPECT_TRUE(
      std::holds_alternative<std::string>(decodeControlMessage(
          bytes.data(), sizeof(ControlMessageHeader) + 10)));
}

} // namespace
} // namespace facebook::velox::ucx_exchange
