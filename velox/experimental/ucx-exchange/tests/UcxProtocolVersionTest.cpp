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

#include <cudf/contiguous_split.hpp>
#include <fmt/format.h>
#include <folly/ScopeGuard.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstring>
#include <future>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <variant>
#include <vector>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/exec/tests/utils/Ports.h"
#include "velox/exec/tests/utils/TaskMonitor.h"
#include "velox/experimental/cudf/CudfConfig.h"
#include "velox/experimental/ucx-exchange/Communicator.h"
#include "velox/experimental/ucx-exchange/PartitionKey.h"
#include "velox/experimental/ucx-exchange/UcxExchangeClient.h"
#include "velox/experimental/ucx-exchange/UcxExchangeProtocol.h"
#include "velox/experimental/ucx-exchange/tests/FakeUcxPeer.h"
#include "velox/experimental/ucx-exchange/tests/UcxExchangeTestBase.h"
#include "velox/experimental/ucx-exchange/tests/UcxTestHelpers.h"

using namespace std::chrono_literals;

namespace facebook::velox::ucx_exchange {
namespace {

// UcxExchangeSource connects to the split URL's port + 3.
constexpr uint16_t kSplitUrlPortOffset{3};

// The channel ID that a fake consumer sends in its handshake. The fake peer has
// its own worker, so no source of the Communicator competes for its tags.
constexpr uint32_t kChannelId{42};

// Returns the tag on which a producer answers the handshake of a version 0
// consumer of destination 0 of 'taskId'.
uint64_t legacyResponseTag(std::string_view taskId) {
  return getLegacyHandshakeResponseTag(PartitionKey{std::string(taskId), 0});
}

// Returns the first 'size' bytes of a handshake for destination 0 of 'taskId'
// on channel 'channelId' that says it runs 'protocolVersion'.
std::vector<uint8_t> makeHandshake(
    std::string_view taskId,
    uint32_t channelId,
    size_t size,
    uint32_t protocolVersion) {
  HandshakeMsg handshake{};
  handshake.protocolVersion = protocolVersion;
  handshake.channelId = channelId;
  std::memcpy(
      handshake.taskId,
      taskId.data(),
      std::min(taskId.size(), sizeof(handshake.taskId) - 1));
  handshake.destination = 0;
  const auto* bytes = reinterpret_cast<const uint8_t*>(&handshake);
  return std::vector<uint8_t>(bytes, bytes + size);
}

// Returns the 272-byte handshake of a version 0 consumer of destination 0 of
// 'taskId': the task ID at offset 0, the destination at offset 256 and the
// worker ID at offset 264.
std::vector<uint8_t> makeLegacyHandshake(std::string_view taskId) {
  std::vector<uint8_t> handshake(272, 0);
  std::memcpy(
      handshake.data(), taskId.data(), std::min<size_t>(taskId.size(), 255));
  return handshake;
}

// Returns the channel ID in 'handshake', which a source sent.
uint32_t channelIdOf(const std::vector<uint8_t>& handshake) {
  uint32_t channelId{0};
  std::memcpy(
      &channelId,
      handshake.data() + offsetof(HandshakeMsg, channelId),
      sizeof(channelId));
  return channelId;
}

// Returns the task ID in 'handshake', which a source sent.
std::string taskIdOf(const std::vector<uint8_t>& handshake) {
  const auto* taskId = reinterpret_cast<const char*>(
      handshake.data() + offsetof(HandshakeMsg, taskId));
  return std::string(taskId, strnlen(taskId, sizeof(HandshakeMsg::taskId)));
}

class UcxProtocolVersionTest : public UcxExchangeTestBase {
 protected:
  // Removes 'task' and waits until 'task' is its last reference, then releases
  // it. The Communicator thread and the task's executor hold a task while they
  // finish or fail it. The task must be destroyed here, before the fixture's
  // memory pool, which its plan's vectors were allocated from.
  void removeAndReleaseTask(std::shared_ptr<exec::Task>& task) {
    queueManager()->removeTask(task->taskId());
    const auto deadline = std::chrono::steady_clock::now() + 3s;
    while (task.use_count() > 1 &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(1ms);
    }
    EXPECT_EQ(task.use_count(), 1)
        << "Another thread still holds task " << task->taskId();
    task.reset();
  }

  // Returns the port the Communicator listens on.
  static uint16_t listenerPort() {
    return Communicator::getInstance()->getListenerPort();
  }

  // Returns a client that reads destination 0 of 'taskId' from the producer
  // listening on 'ucxPort'.
  static std::shared_ptr<UcxExchangeClient> makeClient(
      uint16_t ucxPort,
      std::string_view taskId) {
    auto client = std::make_shared<UcxExchangeClient>("consumer", 0, 1);
    client->addRemoteTaskId(
        fmt::format(
            "http://127.0.0.1:{}/v1/task/{}/results/0",
            ucxPort - kSplitUrlPortOffset,
            taskId));
    client->noMoreRemoteTasks();
    return client;
  }

  // Reads 'client' to its end and returns the number of rows. Throws the
  // client's error, or an error of its own if the end does not come in time.
  static int64_t drain(UcxExchangeClient& client) {
    int64_t numRows{0};
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    for (;;) {
      bool atEnd{false};
      ContinueFuture future = ContinueFuture::makeEmpty();
      auto data = client.next(0, &atEnd, &future);
      if (data != nullptr) {
        numRows += data->numRows;
        continue;
      }
      if (atEnd) {
        return numRows;
      }
      VELOX_CHECK(
          std::move(future).wait(
              std::chrono::duration_cast<std::chrono::microseconds>(
                  deadline - std::chrono::steady_clock::now())),
          "The UCX exchange client did not end in time");
    }
  }

  // Returns the message of the error that draining 'client' throws, or an
  // empty string if the drain ends without one.
  static std::string drainError(UcxExchangeClient& client) {
    try {
      drain(client);
    } catch (const VeloxException& e) {
      return e.message();
    }
    return "";
  }

  // Sends one chunk from a new producer task to a client of this worker and
  // checks that it arrives: the worker still serves queries after meeting a
  // bad peer.
  void expectOneChunkExchange() {
    constexpr vector_size_t kNumRows{100};
    const auto taskId = getUniqueTaskPrefix() + "afterBadPeer";
    auto task = makeProducerTask(taskId, pool_.get());
    queueManager()->initializeTask(
        task, core::PartitionedOutputNode::Kind::kPartitioned, 1, 1);
    SCOPE_EXIT {
      removeAndReleaseTask(task);
    };
    cuda::stream_ref stream{cudaStream_t{cudaStreamDefault}};
    auto table = makeTable(kNumRows, UcxTestData::kTestRowType, stream);
    auto data = std::make_unique<cudf::packed_columns>(
        cudf::pack(table->view(), stream));
    stream.sync();
    queueManager()->enqueue(taskId, 0, std::move(data), kNumRows);
    queueManager()->noMoreData(taskId);

    auto client = makeClient(listenerPort(), taskId);
    EXPECT_EQ(drain(*client), kNumRows);
    client->close();
  }
};

// A producer of version 0 does not know the active-message ID of a version 1
// handshake: it drops the handshake and never answers. The source fails its
// consumer after the handshake timeout, and sends its close, since its
// handshake was sent.
TEST_F(UcxProtocolVersionTest, silentProducerTimesOut) {
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto previousTimeout = config.exchangeHandshakeTimeoutMs;
  SCOPE_EXIT {
    config.exchangeHandshakeTimeoutMs = previousTimeout;
  };
  config.exchangeHandshakeTimeoutMs = 200;

  const auto taskId = getUniqueTaskPrefix() + "silentProducer";
  const PartitionKey key{taskId, 0};
  const auto port = exec::test::Ports::findFreePort();
  ASSERT_GT(port, kSplitUrlPortOffset);
  auto peer = FakeUcxPeer::listen(port);
  auto client = makeClient(port, taskId);

  const auto handshake = peer->waitForHandshake(3s);
  ASSERT_EQ(handshake.size(), sizeof(HandshakeMsg));
  EXPECT_EQ(taskIdOf(handshake), taskId);

  EXPECT_EQ(
      drainError(*client),
      fmt::format(
          "No handshake response from producer within 200 ms, host "
          "127.0.0.1:{}, task {}/0: the producer may be unreachable, may "
          "have dropped the handshake, or may run an older UCX exchange "
          "protocol version",
          port,
          taskId));
  // The close tag is the close operation alone.
  const auto [status, bytes] =
      peer->receiveTag(getCloseTag(), kMaxControlMessageSize, 3s);
  ASSERT_EQ(status, UCS_OK);
  EXPECT_EQ(
      decodeControlMessage(bytes.data(), bytes.size()),
      (std::variant<PartitionKey, std::string>{key}));
  client->close();
}

// A consumer of version 0 sends its handshake under the old active-message ID,
// whose handler only rejects: it answers on the version 0 response tag, fails
// the producer task and creates no server. The consumer's 8-byte receive of
// the 16-byte rejection fails with a truncation error, which fails it.
TEST_F(UcxProtocolVersionTest, olderConsumerIsRejected) {
  const auto taskId = getUniqueTaskPrefix() + "olderConsumer";
  const PartitionKey key{taskId, 0};
  auto task = makeProducerTask(taskId, pool_.get());
  queueManager()->initializeTask(
      task, core::PartitionedOutputNode::Kind::kPartitioned, 1, 1);
  SCOPE_EXIT {
    removeAndReleaseTask(task);
  };
  // A server would send this chunk.
  cuda::stream_ref stream{cudaStream_t{cudaStreamDefault}};
  auto table = makeTable(100, UcxTestData::kTestRowType, stream);
  auto data =
      std::make_unique<cudf::packed_columns>(cudf::pack(table->view(), stream));
  stream.sync();
  queueManager()->enqueue(taskId, 0, std::move(data), 100);
  {
    auto peer = FakeUcxPeer::connect("127.0.0.1", listenerPort());
    const auto handshake = makeLegacyHandshake(taskId);

    // As a consumer of version 0 receives the response.
    peer->sendAm(
        handshake.data(), handshake.size(), Communicator::kLegacyAmCallbackId);
    EXPECT_EQ(
        peer->receiveTag(legacyResponseTag(taskId), 8, 3s).first,
        UCS_ERR_MESSAGE_TRUNCATED);

    // The whole response.
    peer->sendAm(
        handshake.data(), handshake.size(), Communicator::kLegacyAmCallbackId);
    const auto [status, bytes] = peer->receiveTag(
        legacyResponseTag(taskId), sizeof(HandshakeResponse), 3s);
    ASSERT_EQ(status, UCS_OK);
    std::array<uint8_t, sizeof(HandshakeResponse)> responseBytes{};
    std::memcpy(responseBytes.data(), bytes.data(), responseBytes.size());
    const auto response = decodeHandshakeResponse(responseBytes);
    EXPECT_EQ(response.status, HandshakeStatus::kVersionMismatch);
    EXPECT_EQ(response.protocolVersion, 1u);

    // No server sends the chunk on the version 0 metadata tag, whose upper
    // bits are the hash.
    EXPECT_EQ(
        peer->receiveTag(
                getMetadataTag(fnv1a_32(key.toString()), 0),
                kMaxMetaBufSize,
                500ms)
            .first,
        UCS_ERR_TIMED_OUT);
  }

  ASSERT_TRUE(exec::test::TaskMonitor::waitForFailure(*task, 3'000'000));
  EXPECT_THAT(
      task->errorMessage(),
      testing::HasSubstr("this worker runs 1, consumer worker "));
  EXPECT_THAT(task->errorMessage(), testing::HasSubstr(" runs 0"));

  expectOneChunkExchange();
}

// Peers of versions 1 and later reject each other at once, in both directions,
// from the handshake's prefix alone. The producer's worker cannot name the task
// in a handshake of another layout, so it leaves the task running; the
// consumer's error fails the query.
TEST_F(UcxProtocolVersionTest, otherVersionIsRejected) {
  // A consumer of version 2.
  {
    const auto taskId = getUniqueTaskPrefix() + "otherVersionConsumer";
    auto task = makeProducerTask(taskId, pool_.get());
    queueManager()->initializeTask(
        task, core::PartitionedOutputNode::Kind::kPartitioned, 1, 1);
    SCOPE_EXIT {
      removeAndReleaseTask(task);
    };
    auto peer = FakeUcxPeer::connect("127.0.0.1", listenerPort());
    const auto handshake =
        makeHandshake(taskId, kChannelId, sizeof(HandshakeMsg), 2);
    peer->sendAm(
        handshake.data(), handshake.size(), Communicator::kAmCallbackId);

    // The rejection comes at once, on the tag of the channel ID.
    const auto [status, bytes] = peer->receiveTag(
        getHandshakeResponseTag(kChannelId), sizeof(HandshakeResponse), 3s);
    ASSERT_EQ(status, UCS_OK);
    std::array<uint8_t, sizeof(HandshakeResponse)> responseBytes{};
    std::memcpy(responseBytes.data(), bytes.data(), responseBytes.size());
    const auto response = decodeHandshakeResponse(responseBytes);
    EXPECT_EQ(response.status, HandshakeStatus::kVersionMismatch);
    EXPECT_EQ(response.protocolVersion, 1u);

    // A rejection that failed the task would post the failure to the loop,
    // which posts setError() to the task's executor. Actions posted to the
    // loop run in order, so once this one has run, such a failure is posted,
    // and once the executor is idle, it has run.
    auto loopPassed = std::make_shared<std::promise<void>>();
    auto future = loopPassed->get_future();
    Communicator::getInstance()->postToLoop(
        [loopPassed] { loopPassed->set_value(); });
    ASSERT_EQ(future.wait_for(3s), std::future_status::ready);
    ASSERT_TRUE(waitForTestExecutor(3s));
    EXPECT_EQ(task->state(), exec::TaskState::kRunning);
  }

  // A producer of version 2.
  {
    const auto taskId = getUniqueTaskPrefix() + "otherVersionProducer";
    const auto port = exec::test::Ports::findFreePort();
    ASSERT_GT(port, kSplitUrlPortOffset);
    auto peer = FakeUcxPeer::listen(port);
    auto client = makeClient(port, taskId);

    const auto handshake = peer->waitForHandshake(3s);
    ASSERT_EQ(handshake.size(), sizeof(HandshakeMsg));
    HandshakeResponse response{};
    response.status = HandshakeStatus::kVersionMismatch;
    response.protocolVersion = 2;
    ASSERT_EQ(
        peer->sendTag(
            getHandshakeResponseTag(channelIdOf(handshake)),
            &response,
            sizeof(response),
            3s),
        UCS_OK);

    EXPECT_EQ(
        drainError(*client),
        fmt::format(
            "UCX exchange peers must run the same protocol version: this "
            "worker runs 1, producer worker 127.0.0.1:{} runs 2",
            port));
    client->close();
  }
}

// A handshake of this worker's version whose size is not that of a handshake
// of the version is rejected at once, from its prefix alone, on the tag of its
// channel ID. The producer's worker cannot rely on the rest to name the task,
// so it creates no server and leaves the task running.
TEST_F(UcxProtocolVersionTest, malformedHandshakeIsRejected) {
  {
    const auto taskId = getUniqueTaskPrefix() + "malformedHandshakeConsumer";
    auto task = makeProducerTask(taskId, pool_.get());
    queueManager()->initializeTask(
        task, core::PartitionedOutputNode::Kind::kPartitioned, 1, 1);
    SCOPE_EXIT {
      removeAndReleaseTask(task);
    };
    // Just the prefix, shorter than a version 1 handshake, and longer.
    for (const size_t size :
         {kHandshakePrefixSize, size_t{100}, sizeof(HandshakeMsg) + 8}) {
      SCOPED_TRACE(size);
      auto peer = FakeUcxPeer::connect("127.0.0.1", listenerPort());
      auto handshake = makeHandshake(
          taskId,
          kChannelId,
          std::min(size, sizeof(HandshakeMsg)),
          kProtocolVersion);
      handshake.resize(size);
      peer->sendAm(
          handshake.data(), handshake.size(), Communicator::kAmCallbackId);

      // The rejection comes at once, on the tag of the channel ID.
      const auto [status, bytes] = peer->receiveTag(
          getHandshakeResponseTag(kChannelId), sizeof(HandshakeResponse), 3s);
      ASSERT_EQ(status, UCS_OK);
      std::array<uint8_t, sizeof(HandshakeResponse)> responseBytes{};
      std::memcpy(responseBytes.data(), bytes.data(), responseBytes.size());
      const auto response = decodeHandshakeResponse(responseBytes);
      EXPECT_EQ(response.status, HandshakeStatus::kMalformedHandshake);
      EXPECT_EQ(response.protocolVersion, 1u);
    }

    // A rejection that failed the task would post the failure to the loop,
    // which posts setError() to the task's executor. Actions posted to the
    // loop run in order, so once this one has run, such a failure is posted,
    // and once the executor is idle, it has run.
    auto loopPassed = std::make_shared<std::promise<void>>();
    auto future = loopPassed->get_future();
    Communicator::getInstance()->postToLoop(
        [loopPassed] { loopPassed->set_value(); });
    ASSERT_EQ(future.wait_for(3s), std::future_status::ready);
    ASSERT_TRUE(waitForTestExecutor(3s));
    EXPECT_EQ(task->state(), exec::TaskState::kRunning);
  }

  expectOneChunkExchange();
}

// Destinations are int32 on the producer, so a handshake for a destination
// above INT32_MAX is malformed: it is rejected on the tag of its channel ID and
// creates no server.
TEST_F(UcxProtocolVersionTest, handshakeForDestinationAboveInt32IsRejected) {
  const auto taskId = getUniqueTaskPrefix() + "destinationAboveInt32";
  auto task = makeProducerTask(taskId, pool_.get());
  queueManager()->initializeTask(
      task, core::PartitionedOutputNode::Kind::kPartitioned, 1, 1);
  SCOPE_EXIT {
    removeAndReleaseTask(task);
  };
  auto peer = FakeUcxPeer::connect("127.0.0.1", listenerPort());
  auto handshake =
      makeHandshake(taskId, kChannelId, sizeof(HandshakeMsg), kProtocolVersion);
  const uint32_t destination{0x8000'0000};
  std::memcpy(
      handshake.data() + offsetof(HandshakeMsg, destination),
      &destination,
      sizeof(destination));
  peer->sendAm(handshake.data(), handshake.size(), Communicator::kAmCallbackId);

  const auto [status, bytes] = peer->receiveTag(
      getHandshakeResponseTag(kChannelId), sizeof(HandshakeResponse), 3s);
  ASSERT_EQ(status, UCS_OK);
  std::array<uint8_t, sizeof(HandshakeResponse)> responseBytes{};
  std::memcpy(responseBytes.data(), bytes.data(), responseBytes.size());
  EXPECT_EQ(
      decodeHandshakeResponse(responseBytes).status,
      HandshakeStatus::kMalformedHandshake);
  EXPECT_EQ(queueManager()->numBoundReaders(taskId), 0);
}

// A source whose producer rejects its handshake as malformed fails its consumer
// at once, not after the handshake timeout.
TEST_F(UcxProtocolVersionTest, malformedHandshakeRejectionFailsSource) {
  const auto taskId = getUniqueTaskPrefix() + "malformedHandshakeProducer";
  const auto port = exec::test::Ports::findFreePort();
  ASSERT_GT(port, kSplitUrlPortOffset);
  auto peer = FakeUcxPeer::listen(port);
  auto client = makeClient(port, taskId);

  const auto handshake = peer->waitForHandshake(3s);
  ASSERT_EQ(handshake.size(), sizeof(HandshakeMsg));
  HandshakeResponse response{};
  response.status = HandshakeStatus::kMalformedHandshake;
  ASSERT_EQ(
      peer->sendTag(
          getHandshakeResponseTag(channelIdOf(handshake)),
          &response,
          sizeof(response),
          3s),
      UCS_OK);

  EXPECT_EQ(
      drainError(*client),
      fmt::format(
          "Producer rejected the handshake as malformed, host 127.0.0.1:{}, "
          "task {}/0: this worker sent a handshake of 280 bytes of protocol "
          "version 1",
          port,
          taskId));
  client->close();
}

TEST_F(UcxProtocolVersionTest, shortHandshakeIsDropped) {
  const auto taskId = getUniqueTaskPrefix() + "shortHandshake";
  // Shorter than the prefix.
  for (const size_t size : {4, 7}) {
    SCOPED_TRACE(size);
    auto peer = FakeUcxPeer::connect("127.0.0.1", listenerPort());
    const auto handshake =
        makeHandshake(taskId, kChannelId, size, kProtocolVersion);
    peer->sendAm(
        handshake.data(), handshake.size(), Communicator::kAmCallbackId);

    // The handshake is too short to name its channel, so nothing answers it.
    EXPECT_EQ(
        peer->receiveTag(
                getHandshakeResponseTag(kChannelId),
                sizeof(HandshakeResponse),
                1s)
            .first,
        UCS_ERR_TIMED_OUT);
  }

  expectOneChunkExchange();
}

TEST_F(UcxProtocolVersionTest, undecodableMessageFailsConsumer) {
  const auto taskId = getUniqueTaskPrefix() + "undecodable";
  const auto port = exec::test::Ports::findFreePort();
  ASSERT_GT(port, kSplitUrlPortOffset);
  auto peer = FakeUcxPeer::listen(port);
  auto client = makeClient(port, taskId);

  const auto handshake = peer->waitForHandshake(3s);
  ASSERT_EQ(handshake.size(), sizeof(HandshakeMsg));
  const auto channelId = channelIdOf(handshake);
  const HandshakeResponse response{};
  ASSERT_EQ(
      peer->sendTag(
          getHandshakeResponseTag(channelId), &response, sizeof(response), 3s),
      UCS_OK);
  std::array<uint8_t, 16> garbage;
  garbage.fill(0xFF);
  ASSERT_EQ(
      peer->sendTag(
          getMetadataTag(channelId, 0), garbage.data(), garbage.size(), 3s),
      UCS_OK);

  // The whole message, so that it cannot carry the decode error's stack trace.
  EXPECT_EQ(
      drainError(*client),
      fmt::format(
          "Cannot decode message from producer, host 127.0.0.1:{}, task {}/0: "
          "(4294967295 vs. 305419896) Unexpected magic number: 4294967295",
          port,
          taskId));
  client->close();
}

TEST_F(UcxProtocolVersionTest, listenOnUsedPortThrows) {
  // The Communicator listens on this port. A peer that cannot listen must
  // throw, not abort the test binary.
  try {
    FakeUcxPeer::listen(listenerPort());
    FAIL() << "Expected FakeUcxPeer::listen() to throw";
  } catch (const ucxx::BusyError& e) {
    EXPECT_STREQ(e.what(), "Device is busy");
  }
}

} // namespace
} // namespace facebook::velox::ucx_exchange
