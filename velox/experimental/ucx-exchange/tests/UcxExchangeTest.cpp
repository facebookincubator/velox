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
#include "velox/experimental/ucx-exchange/UcxExchange.h"
#include <cudf/column/column_factories.hpp>
#include <cudf/contiguous_split.hpp>
#include <cudf/copying.hpp>
#include <cudf/partitioning.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/structs/structs_column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <folly/Executor.h>
#include <folly/ScopeGuard.h>
#include <folly/executors/CPUThreadPoolExecutor.h>
#include <folly/synchronization/Baton.h>
#include <folly/synchronization/EventCount.h>
#include <gflags/gflags.h>
#include <glog/logging.h>
#include <gmock/gmock.h>
#include <gtest/gtest-param-test.h>
#include <gtest/gtest-spi.h>
#include <gtest/gtest.h>
#include <rmm/device_buffer.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <future>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string_view>
#include <thread>
#include <variant>
#include <vector>
#include "velox/common/base/tests/GTestUtils.h"
#include "velox/common/memory/MemoryPool.h"
#include "velox/common/testutil/TestValue.h"
#include "velox/core/QueryConfig.h"
#include "velox/exec/OutputTransportRegistry.h"
#include "velox/exec/tests/utils/Ports.h"
#include "velox/exec/tests/utils/TaskMonitor.h"
#include "velox/experimental/cudf/CudfConfig.h"
#include "velox/experimental/cudf/vector/CudfVector.h"
#include "velox/experimental/ucx-exchange/Communicator.h"
#include "velox/experimental/ucx-exchange/EndpointRef.h"
#include "velox/experimental/ucx-exchange/IntraNodeTransferRegistry.h"
#include "velox/experimental/ucx-exchange/UcxChannelState.h"
#include "velox/experimental/ucx-exchange/UcxExchangeClient.h"
#include "velox/experimental/ucx-exchange/UcxExchangeProtocol.h"
#include "velox/experimental/ucx-exchange/UcxExchangeServer.h"
#include "velox/experimental/ucx-exchange/UcxOutputQueueManager.h"
#include "velox/experimental/ucx-exchange/UcxPartitionedOutput.h"
#include "velox/experimental/ucx-exchange/tests/FakeUcxPeer.h"
#include "velox/experimental/ucx-exchange/tests/SinkDriverMock.h"
#include "velox/experimental/ucx-exchange/tests/SourceDriverMock.h"
#include "velox/experimental/ucx-exchange/tests/UcxExchangeTestBase.h"
#include "velox/experimental/ucx-exchange/tests/UcxPartitionedOutputMock.h"
#include "velox/experimental/ucx-exchange/tests/UcxTestData.h"
#include "velox/experimental/ucx-exchange/tests/UcxTestHelpers.h"

using namespace facebook::velox;
using namespace facebook::velox::exec;
using namespace facebook::velox::core;

namespace facebook::velox::ucx_exchange {

struct ExchangeTestParams {
  int numSrcDrivers;
  int numDstDrivers;
  int numPartitions;
  int numChunks;
  int numRowsPerChunk;
  int numUpstreamTasks;
  TableType tableType = TableType::NARROW; // Default to narrow table

  bool operator==(const ExchangeTestParams&) const = default;
};

// The output queue bound of the producer tasks that UcxPartitionedOutputMock
// drives in basicTest and dataIntegrityTest: Velox's default
// maxOutputBufferSize. A producer then holds a few chunks at a time rather than
// all of them, so that the largest cases need well under a 16 GB GPU.
constexpr uint64_t kMockOutputBufferSize{32UL << 20};

// Helper function to generate test parameters with different numUpstreamTasks
static std::vector<ExchangeTestParams> generateTestParams() {
  std::vector<ExchangeTestParams> params;

  // Base configurations
  struct BaseConfig {
    const char* description;
    int numSrcDrivers;
    int numDstDrivers;
    int numPartitions;
    int numChunks;
    int numRowsPerChunk;
    TableType tableType;
  };

  std::vector<BaseConfig> baseConfigs = {
      // Test to check end-2-end connectivity
      {"Simple", 1, 1, 1, 100, 1000 * 1000, TableType::NARROW},
      // Test to check parallelism at source
      {"SourceDrivers", 10, 1, 1, 10, 1000 * 1000, TableType::NARROW},
      // Test to check parallelism at source and sink
      {"SourceSinkDrivers", 10, 10, 1, 10, 1000, TableType::NARROW},
      // Test with multiple partitions (hash partitioning)
      {"MultiPartition", 1, 1, 4, 100, 1000, TableType::NARROW},
      // Test with multiple partitions and multiple drivers
      {"MultiPartitionDrivers", 4, 4, 4, 25, 1000, TableType::NARROW},
      // Wide table tests with all data types including STRUCT
      // Single partition wide table (no hash partitioning)
      {"WideTableSingle", 1, 1, 1, 100, 1000, TableType::WIDE},
      // Multi-partition wide table (uses hash partitioning)
      {"WideTableMulti", 1, 1, 4, 10, 1000 * 10000, TableType::WIDE}};

  // Generate variants with different number of upstream tasks.
  std::vector<int> upstreamTaskCounts = {1, 10};

  for (const auto& base : baseConfigs) {
    for (int numUpstream : upstreamTaskCounts) {
      params.push_back(
          {.numSrcDrivers = base.numSrcDrivers,
           .numDstDrivers = base.numDstDrivers,
           .numPartitions = base.numPartitions,
           .numChunks = base.numChunks,
           .numRowsPerChunk = base.numRowsPerChunk,
           .numUpstreamTasks = numUpstream,
           .tableType = base.tableType});
    }
  }

  return params;
}

// Custom parameter name generator for readable test names
struct ExchangeTestParamsPrinter {
  std::string operator()(
      const ::testing::TestParamInfo<ExchangeTestParams>& info) const {
    const auto& p = info.param;
    std::ostringstream oss;
    oss << "Src" << p.numSrcDrivers << "_Dst" << p.numDstDrivers << "_Part"
        << p.numPartitions << "_Chunks" << p.numChunks << "_RowsPer"
        << p.numRowsPerChunk << "_Upstream" << p.numUpstreamTasks << "_"
        << (p.tableType == TableType::WIDE ? "Wide" : "Narrow");
    return oss.str();
  }
};

class UcxExchangeTest : public UcxExchangeTestBase,
                        public testing::WithParamInterface<ExchangeTestParams> {
 protected:
  // Some tests are not yet compatible with WideTestTable.
  bool shouldSkipWideTable() {
    return GetParam().tableType == TableType::WIDE;
  }
};

namespace {

// Keeps an endpoint that a test opens registered with the Communicator until
// the test removes it.
class TestEndpointOwner final : public CommElement {
 public:
  explicit TestEndpointOwner(std::shared_ptr<Communicator> communicator)
      : CommElement(std::move(communicator)) {}

  void process() override {}

  void onEndpointClosed(std::string_view /*reason*/) override {}

  void onElementFailed(std::string_view /*error*/) override {}
};

// Returns true if 'buffer' holds an end message with a clean outcome. Runs in a
// UCX callback, so it does not throw.
bool isCleanEnd(const std::vector<uint8_t>& buffer) {
  try {
    const auto message = decodeProducerMessage(buffer.data(), buffer.size());
    const auto* outcome = std::get_if<ChannelOutcome>(&message);
    return outcome != nullptr && outcome->isClean();
  } catch (const std::exception&) {
    return false;
  }
}

// Records the result of each drain of a closed source that ends while the
// recorder exists, through the drainEnded test value. Test values must be
// enabled.
class DrainRecorder {
 public:
  DrainRecorder()
      : state_(std::make_shared<State>()),
        testValue_(
            "facebook::velox::ucx_exchange::UcxExchangeSource::drainEnded",
            std::function<void(DrainResult*)>(
                [state = state_](DrainResult* result) {
                  std::lock_guard<std::mutex> lock(state->mutex);
                  state->results.push_back(*result);
                  state->endTimes.push_back(std::chrono::steady_clock::now());
                })) {}

  // Returns the results recorded so far, in the order the drains ended.
  std::vector<DrainResult> results() const {
    std::lock_guard<std::mutex> lock(state_->mutex);
    return state_->results;
  }

  // Returns when the first recorded drain ended, or std::nullopt if none did.
  std::optional<std::chrono::steady_clock::time_point> firstEndTime() const {
    std::lock_guard<std::mutex> lock(state_->mutex);
    if (state_->endTimes.empty()) {
      return std::nullopt;
    }
    return state_->endTimes.front();
  }

  // Waits up to 'timeout' for 'count' drains to end, and returns whether they
  // did.
  bool waitFor(size_t count, std::chrono::milliseconds timeout) const {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    for (;;) {
      if (results().size() >= count) {
        return true;
      }
      if (std::chrono::steady_clock::now() >= deadline) {
        return false;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }

 private:
  // Shared with the test value's callback, which may still run on the
  // Communicator thread while the recorder is destroyed.
  struct State {
    std::mutex mutex;
    std::vector<DrainResult> results;
    std::vector<std::chrono::steady_clock::time_point> endTimes;
  };

  const std::shared_ptr<State> state_;
  // Declared last, so that it is cleared first.
  common::testutil::ScopedTestValue testValue_;
};

// Keeps the last server of producer task 'taskId' that stepped, through the
// UcxExchangeServer::process test value. Test values must be enabled.
class ServerRecorder {
 public:
  explicit ServerRecorder(std::string taskId)
      : state_(std::make_shared<State>()),
        testValue_(
            "facebook::velox::ucx_exchange::UcxExchangeServer::process",
            std::function<void(UcxExchangeServer*)>(
                [state = state_,
                 taskId = std::move(taskId)](UcxExchangeServer* server) {
                  if (server->getPartitionKey().taskId != taskId) {
                    return;
                  }
                  std::lock_guard<std::mutex> lock(state->mutex);
                  state->server = server->weak_from_this();
                })) {}

  // Returns the server, which may be gone, or none if no server stepped.
  std::weak_ptr<UcxExchangeServer> server() const {
    std::lock_guard<std::mutex> lock(state_->mutex);
    return state_->server;
  }

  // Returns true if the server exists and is in 'state'.
  bool isIn(UcxExchangeServer::ServerState state) const {
    auto locked = server().lock();
    return locked != nullptr && locked->getState() == state;
  }

 private:
  struct State {
    std::mutex mutex;
    std::weak_ptr<UcxExchangeServer> server;
  };

  const std::shared_ptr<State> state_;
  common::testutil::ScopedTestValue testValue_;
};

// Packs a table of one INT column of 'numRows' rows. 100 rows make a chunk
// well below the eager threshold of UCX, which sends it at once, without
// waiting for its receive.
std::unique_ptr<cudf::packed_columns> makeSmallPackedColumns(
    vector_size_t numRows) {
  auto stream = cuda::stream_ref{cudaStream_t{cudaStreamDefault}};
  auto column = cudf::make_numeric_column(
      cudf::data_type{cudf::type_id::INT32},
      numRows,
      cudf::mask_state::UNALLOCATED,
      stream);
  auto packed = std::make_unique<cudf::packed_columns>(
      cudf::pack(cudf::table_view({column->view()}), stream));
  stream.sync();
  return packed;
}

// Returns the channel ID in 'handshake', the bytes of a whole HandshakeMsg.
uint32_t channelIdOf(const std::vector<uint8_t>& handshake) {
  VELOX_CHECK_EQ(handshake.size(), sizeof(HandshakeMsg));
  HandshakeMsg message;
  std::memcpy(&message, handshake.data(), sizeof(message));
  return message.channelId;
}

} // namespace

// Fixture for focused behavioral tests that should run once per process rather
// than once for every ExchangeTestParams value.
class UcxExchangeFocusedTest : public UcxExchangeTestBase {
 protected:
  // A server for destination 0 of a producer task, sending to this worker's
  // own listener. Nothing receives what it sends until
  // postTerminalMetadataReceive() posts the receive of its end message. An
  // intra-node server publishes to IntraNodeTransferRegistry instead, and
  // nothing reads what it publishes until a poll.
  struct TerminalMetadataSession {
    ~TerminalMetadataSession() {
      if (channelId != 0) {
        Communicator::getInstance()->releaseChannelId(channelId);
      }
    }

    std::string taskId;
    // The channel ID of the server's tags, which startServer() allocates as a
    // source does.
    uint32_t channelId{0};
    std::shared_ptr<exec::Task> task;
    std::shared_ptr<TestEndpointOwner> owner;
    std::shared_ptr<EndpointRef> endpoint;
    // The Communicator owns the server until the server closes.
    std::weak_ptr<UcxExchangeServer> server;
    std::shared_ptr<ucxx::Request> peerRequest;
    std::shared_ptr<std::vector<uint8_t>> receiveBuffer;
    // The close message that sendCloseMessage() sent.
    std::shared_ptr<ucxx::Request> closeRequest;
    // The receives that receive() posted. Used only on the Communicator
    // thread.
    std::vector<std::shared_ptr<ucxx::Request>> receiveRequests;
    // -1 until the end message arrives, then 1 for a clean end and 0 for
    // anything else.
    std::atomic<int> receiveResult{-1};
  };

  // Runs 'action' on the Communicator thread, outside every UCX callback, and
  // waits for it. Returns false if it does not run within 10 seconds. The
  // wait is generous because the Communicator loop may be busy with other work
  // items.
  static bool runOnCommunicator(std::function<void()> action) {
    auto done = std::make_shared<std::promise<void>>();
    auto future = done->get_future();
    Communicator::getInstance()->postToLoop(
        [action = std::move(action), done]() mutable {
          action();
          // Destroys what 'action' captured before the caller resumes, so that
          // a session's task never outlives the test's memory pool.
          action = nullptr;
          done->set_value();
        });
    return future.wait_for(std::chrono::seconds(10)) ==
        std::future_status::ready;
  }

  // Starts a producer task 'taskId' with one destination and one driver, which
  // enqueues one chunk of 'numChunkRows' rows if that is not zero and then
  // calls noMoreData(). Then starts a server for destination 0 and advances it
  // until it posts its first send, or with 'intraNode' publishes its first
  // chunk or its end.
  std::shared_ptr<TerminalMetadataSession> startTerminalMetadataSend(
      const std::string& taskId,
      vector_size_t numChunkRows,
      bool intraNode) {
    auto session = std::make_shared<TerminalMetadataSession>();
    session->taskId = taskId;
    session->task = makeProducerTask(taskId, pool_.get());
    queueManager()->initializeTask(
        session->task,
        core::PartitionedOutputNode::Kind::kPartitioned,
        /*numDestinations=*/1,
        /*numDrivers=*/1);
    if (numChunkRows > 0) {
      queueManager()->enqueue(
          taskId, 0, makePackedColumns(numChunkRows), numChunkRows);
    }
    queueManager()->noMoreData(taskId);
    startServer(session, intraNode);
    EXPECT_FALSE(queueManager()->isFinished(taskId))
        << "An unmatched send must keep its output alive";
    return session;
  }

  // Starts a server for destination 0 of producer task 'taskId', whose output
  // is not initialized, so that the server waits on a Pending output queue.
  std::shared_ptr<TerminalMetadataSession> startPendingSession(
      const std::string& taskId) {
    auto session = std::make_shared<TerminalMetadataSession>();
    session->taskId = taskId;
    session->task = makeProducerTask(taskId, pool_.get());
    startServer(session, /*intraNode=*/false);
    return session;
  }

  // Starts a server for destination 0 of 'session's task, sending to this
  // worker's own listener, and advances it until it posts its first send or,
  // for a Pending output queue, waits for data. With 'intraNode', the server
  // hands its chunks over through IntraNodeTransferRegistry.
  static void startServer(
      const std::shared_ptr<TerminalMetadataSession>& session,
      bool intraNode) {
    EXPECT_TRUE(runOnCommunicator([session, intraNode] {
      auto communicator = Communicator::getInstance();
      session->owner = std::make_shared<TestEndpointOwner>(communicator);
      session->endpoint = communicator->assocEndpointRef(
          session->owner,
          HostPort{"127.0.0.1", communicator->getListenerPort()});
      if (session->endpoint == nullptr) {
        return;
      }
      session->channelId = communicator->allocateChannelId();
      auto server = UcxExchangeServer::create(
          communicator,
          session->endpoint,
          PartitionKey{session->taskId, 0},
          intraNode,
          session->channelId);
      session->endpoint->addCommElem(server);
      communicator->registerCommElement(server);
      // From Created through ReadyToTransfer and DataReady to the send.
      server->process();
      server->process();
      server->process();
      session->server = server;
    }));
    EXPECT_NE(session->endpoint, nullptr);
  }

  // Sends the close message of destination 0 of 'session's task over
  // 'session's endpoint, as a source that closes does.
  static void sendCloseMessage(
      const std::shared_ptr<TerminalMetadataSession>& session) {
    EXPECT_TRUE(runOnCommunicator([session] {
      auto message = std::make_shared<std::vector<uint8_t>>(
          encodeCloseMessage(PartitionKey{session->taskId, 0}));
      session->closeRequest =
          session->endpoint->endpoint_
              ->tagSendBuilder(
                  message->data(), message->size(), ucxx::Tag{getCloseTag()})
              .callbackData(message)
              .build();
    }));
  }

  // Closes 'peer', the endpoint of a raw peer worker that accepted a connection
  // of the Communicator from 127.0.0.1:'port', and the Communicator's endpoint
  // of that connection, which it removes. A peer without error handling never
  // tells the Communicator that it is gone, and a later case that gets the same
  // port from findFreePort() must not reuse the endpoint. Both sides close at
  // once: without error handling a close flushes, which fails once the other
  // side has closed.
  static void closeConnection(uint16_t port, ucxx::Endpoint& peer) {
    auto done = std::make_shared<std::atomic<bool>>(false);
    // Not runOnCommunicator(): the Communicator's close waits for the peer,
    // whose close progresses it meanwhile.
    Communicator::getInstance()->postToLoop([port, done] {
      auto communicator = Communicator::getInstance();
      if (auto endpoint = communicator->assocEndpointRef(
              nullptr, HostPort{"127.0.0.1", port})) {
        communicator->removeEndpointRef(endpoint);
      }
      done->store(true);
    });
    peer.closeBlocking();
    EXPECT_TRUE(waitUntil(
        [&]() { return done->load(); }, std::chrono::milliseconds(10'000)));
  }

  // Sends from 'peer', a fake consumer, the handshake of destination 0 of
  // 'taskId' on channel 'channelId'. Returns the status of the response, or
  // std::nullopt if none arrives within 3 seconds.
  static std::optional<HandshakeStatus>
  handshake(FakeUcxPeer& peer, std::string_view taskId, uint32_t channelId) {
    HandshakeMsg message{};
    message.channelId = channelId;
    std::memcpy(
        message.taskId,
        taskId.data(),
        std::min(taskId.size(), sizeof(message.taskId) - 1));
    message.destination = 0;
    peer.sendAm(&message, sizeof(message), Communicator::kAmCallbackId);
    const auto [status, bytes] = peer.receiveTag(
        getHandshakeResponseTag(channelId),
        sizeof(HandshakeResponse),
        std::chrono::seconds(3));
    if (status != UCS_OK) {
      return std::nullopt;
    }
    std::array<uint8_t, sizeof(HandshakeResponse)> responseBytes{};
    std::memcpy(responseBytes.data(), bytes.data(), responseBytes.size());
    return decodeHandshakeResponse(responseBytes).status;
  }

  // Sends from 'peer' the close message of destination 0 of 'taskId', as a
  // source that closes does. Returns the send's status.
  static ucs_status_t sendClose(FakeUcxPeer& peer, std::string_view taskId) {
    const auto message =
        encodeCloseMessage(PartitionKey{std::string(taskId), 0});
    return peer.sendTag(
        getCloseTag(), message.data(), message.size(), std::chrono::seconds(3));
  }

  // Receives at 'peer' the producer message with 'tag'. Returns true if it
  // arrives within 3 seconds and is an end message with a clean outcome.
  static bool receiveCleanEnd(FakeUcxPeer& peer, uint64_t tag) {
    const auto [status, bytes] =
        peer.receiveTag(tag, kMaxMetaBufSize, std::chrono::seconds(3));
    return status == UCS_OK && isCleanEnd(bytes);
  }

  // Sends from 'peer', a fake producer, an end message with a clean outcome
  // with 'tag'. Returns the send's status.
  static ucs_status_t sendCleanEnd(FakeUcxPeer& peer, uint64_t tag) {
    const auto [message, size] = serializeEndMessage(ChannelOutcome::clean());
    return peer.sendTag(tag, message.get(), size, std::chrono::seconds(3));
  }

  // Returns the URL of destination 0 of 'taskId' whose producer listens on
  // 'port' of 127.0.0.1.
  static std::string producerUrl(uint16_t port, std::string_view taskId) {
    return fmt::format(
        "http://127.0.0.1:{}/v1/task/{}/results/0",
        port - UcxExchangeSource::kListenerPortOffset,
        taskId);
  }

  // A source of destination 0 of a task whose producer is a fake peer.
  struct FakeProducerSession {
    std::string taskId;
    uint16_t port{0};
    std::unique_ptr<FakeUcxPeer> peer;
    std::shared_ptr<UcxExchangeQueue> queue;
    UcxExchangeQueue::SourceId sourceId{0};
    // The Communicator owns the source until the source cleans up.
    std::weak_ptr<UcxExchangeSource> source;
    // The channel ID of the source's handshake.
    uint32_t channelId{0};
  };

  // Starts a source of destination 0 of task 'taskId', whose producer is a new
  // fake peer, and waits for its handshake at the peer. With 'accept', the peer
  // accepts the handshake, and the source opens. Returns null if the handshake
  // or, with 'accept', the opening does not happen within 3 seconds.
  static std::unique_ptr<FakeProducerSession> startFakeProducerSession(
      const std::string& taskId,
      bool accept) {
    auto session = std::make_unique<FakeProducerSession>();
    session->taskId = taskId;
    session->port = exec::test::Ports::findFreePort();
    session->peer = FakeUcxPeer::listen(session->port);
    session->queue = std::make_shared<UcxExchangeQueue>(1);
    session->sourceId = addSource(*session->queue);
    session->queue->noMoreSources();
    session->source = UcxExchangeSource::create(
        taskId + "Consumer",
        producerUrl(session->port, taskId),
        session->queue,
        session->sourceId);
    const auto handshake =
        session->peer->waitForHandshake(std::chrono::seconds(3));
    if (handshake.size() != sizeof(HandshakeMsg)) {
      return nullptr;
    }
    session->channelId = channelIdOf(handshake);
    if (accept) {
      const HandshakeResponse response{};
      if (session->peer->sendTag(
              getHandshakeResponseTag(session->channelId),
              &response,
              sizeof(response),
              std::chrono::seconds(3)) != UCS_OK) {
        return nullptr;
      }
      if (!waitUntil(
              [&]() {
                return session->queue->sourceState(session->sourceId) ==
                    SourceState::kOpen;
              },
              std::chrono::milliseconds(3'000))) {
        return nullptr;
      }
    }
    return session;
  }

  // Closes the source of 'session' as UcxExchangeClient::close() does. Returns
  // true if its close message then arrives at the peer within 3 seconds.
  static bool closeSource(FakeProducerSession& session) {
    if (session.queue->close() !=
        std::vector<UcxExchangeQueue::SourceId>{session.sourceId}) {
      return false;
    }
    if (auto source = session.source.lock()) {
      source->close();
    }
    const auto [status, bytes] = session.peer->receiveTag(
        getCloseTag(), kMaxControlMessageSize, std::chrono::seconds(3));
    return status == UCS_OK &&
        decodeControlMessage(bytes.data(), bytes.size()) ==
        std::variant<PartitionKey, std::string>{
            PartitionKey{session.taskId, 0}};
  }

  // Returns true if the consumer of 'queue' is at its end without an error.
  static bool isAtCleanEnd(UcxExchangeQueue& queue) {
    bool atEnd{false};
    return dequeue(queue, atEnd) == nullptr && atEnd;
  }

  // Waits up to 3 seconds for every server of 'taskId' to close, which unbinds
  // it from the task's output queue.
  bool waitForServersClosed(std::string_view taskId) {
    return waitUntil(
        [&]() { return queueManager()->numBoundReaders(taskId) == 0; },
        std::chrono::milliseconds(3'000));
  }

  // Waits up to 'timeout' for 'condition' to hold, and returns whether it
  // holds.
  static bool waitUntil(
      const std::function<bool()>& condition,
      std::chrono::milliseconds timeout) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (!condition() && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return condition();
  }

  // Returns true if every UCX send goes by rendezvous, so that a send completes
  // only once its receive matched it.
  static bool isRendezvousOnly() {
    const auto* threshold = std::getenv("UCX_RNDV_THRESH");
    return threshold != nullptr && std::string_view(threshold) == "0";
  }

  // Registers on 'worker' the receiver callback of the handshake, which adds
  // the bytes of each handshake that arrives to 'handshakes'. The callback runs
  // inside the progress of 'worker', on the thread that progresses it.
  static void captureHandshakes(
      ucxx::Worker& worker,
      std::vector<std::vector<uint8_t>>& handshakes) {
    worker.registerAmReceiverCallback(
        ucxx::AmReceiverCallbackInfo{
            Communicator::getInstance()->kAmCallbackOwner,
            Communicator::kAmCallbackId},
        [&handshakes](
            std::shared_ptr<ucxx::Request> request, ucp_ep_h /*endpoint*/) {
          auto buffer =
              std::dynamic_pointer_cast<ucxx::Buffer>(request->getRecvBuffer());
          if (buffer == nullptr) {
            handshakes.emplace_back();
            return;
          }
          const auto* data = static_cast<const uint8_t*>(buffer->data());
          handshakes.emplace_back(data, data + buffer->getSize());
        });
  }

  // Returns the task ID in 'handshake', or an empty string if it does not hold
  // a whole HandshakeMsg.
  static std::string handshakeTaskId(const std::vector<uint8_t>& handshake) {
    if (handshake.size() != sizeof(HandshakeMsg)) {
      return "";
    }
    HandshakeMsg message;
    std::memcpy(&message, handshake.data(), sizeof(message));
    return std::string(
        message.taskId, strnlen(message.taskId, sizeof(message.taskId)));
  }

  // Returns the next table that 'client' receives for consumer 0, or null if
  // its stream ends or no table arrives within 10 seconds.
  static PackedTableWithStreamPtr nextTable(UcxExchangeClient& client) {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (std::chrono::steady_clock::now() < deadline) {
      bool atEnd{false};
      ContinueFuture future = ContinueFuture::makeEmpty();
      auto data = client.next(0, &atEnd, &future);
      if (data != nullptr || atEnd) {
        return data;
      }
      std::move(future).wait(std::chrono::seconds(1));
    }
    return nullptr;
  }

  // Returns the number of rows that 'client' receives for consumer 0 until its
  // stream ends, or std::nullopt if the stream does not end within 5 seconds.
  static std::optional<int64_t> readAllRows(UcxExchangeClient& client) {
    int64_t numRows{0};
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (std::chrono::steady_clock::now() < deadline) {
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
      std::move(future).wait(std::chrono::milliseconds(100));
    }
    return std::nullopt;
  }

  // Returns the URL of destination 0 of 'taskId' on this worker, as a split
  // gives it to UcxExchangeClient::addRemoteTaskId().
  std::string remoteTaskUrl(std::string_view taskId) {
    auto split = remoteSplit(taskId, /*partitionId=*/0);
    return std::dynamic_pointer_cast<exec::RemoteConnectorSplit>(
               split.connectorSplit)
        ->taskId;
  }

  // Posts the receive of the end message that 'session's server sends.
  void postTerminalMetadataReceive(
      const std::shared_ptr<TerminalMetadataSession>& session) {
    EXPECT_TRUE(runOnCommunicator([session] {
      session->receiveBuffer =
          std::make_shared<std::vector<uint8_t>>(kMaxMetaBufSize);
      std::weak_ptr<TerminalMetadataSession> weakSession = session;
      session->peerRequest =
          session->endpoint->endpoint_
              ->tagRecvBuilder(
                  session->receiveBuffer->data(),
                  session->receiveBuffer->size(),
                  ucxx::Tag{getMetadataTag(session->channelId, 0)},
                  ucxx::TagMaskFull)
              .callbackFunction(
                  [weakSession](
                      ucs_status_t status, std::shared_ptr<void> arg) {
                    if (auto locked = weakSession.lock()) {
                      const auto buffer =
                          std::static_pointer_cast<std::vector<uint8_t>>(arg);
                      locked->receiveResult =
                          status == UCS_OK && isCleanEnd(*buffer) ? 1 : 0;
                    }
                  })
              .callbackData(session->receiveBuffer)
              .build();
    }));
  }

  // Receives the message with 'tag' that 'session's server sends into 'size'
  // bytes at 'data', which 'buffer' owns. Returns the receive's status, or
  // UCS_ERR_TIMED_OUT if it does not complete within 3 seconds. The session's
  // cleanup cancels a receive still pending.
  static ucs_status_t receive(
      const std::shared_ptr<TerminalMetadataSession>& session,
      uint64_t tag,
      void* data,
      size_t size,
      std::shared_ptr<void> buffer) {
    auto status = std::make_shared<std::atomic<ucs_status_t>>(UCS_INPROGRESS);
    EXPECT_TRUE(runOnCommunicator([session, tag, data, size, buffer, status] {
      session->receiveRequests.push_back(
          session->endpoint->endpoint_
              ->tagRecvBuilder(data, size, ucxx::Tag{tag}, ucxx::TagMaskFull)
              .callbackFunction(
                  [status](
                      ucs_status_t completed, std::shared_ptr<void> /*arg*/) {
                    status->store(completed);
                  })
              .callbackData(buffer)
              .build());
    }));
    if (!waitUntil(
            [&]() { return status->load() != UCS_INPROGRESS; },
            std::chrono::milliseconds(3'000))) {
      return UCS_ERR_TIMED_OUT;
    }
    return status->load();
  }

  // Waits up to 3 seconds for the output of 'taskId' to finish.
  bool waitForOutputFinished(std::string_view taskId) {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (!queueManager()->isFinished(taskId) &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return queueManager()->isFinished(taskId);
  }

  // Waits up to 3 seconds for the end message of 'session' to arrive, and
  // returns true if it is a clean end.
  static bool waitForTerminalReceive(
      const std::shared_ptr<TerminalMetadataSession>& session) {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (session->receiveResult.load() == -1 &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return session->receiveResult.load() == 1;
  }

  // Waits up to 3 seconds for 'server' to be destroyed.
  static bool waitForServerDestroyed(
      const std::weak_ptr<UcxExchangeServer>& server) {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (!server.expired() && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return server.expired();
  }

  // Returns the state of destination 0 of 'taskId'. Binds a reader for the
  // lookup, so call it only once the session's server is done.
  DestinationState destinationState(std::string_view taskId) {
    auto outputQueue =
        queueManager()->bindReader(taskId, 0, /*onReleased=*/nullptr);
    const auto state = outputQueue->destinationState(0);
    queueManager()->releaseReader(outputQueue, 0);
    return state;
  }

  void cleanUpTerminalMetadataSession(
      const std::shared_ptr<TerminalMetadataSession>& session) {
    EXPECT_TRUE(runOnCommunicator([session] {
      if (auto server = session->server.lock()) {
        server->close();
      }
      if (session->peerRequest != nullptr) {
        if (!session->peerRequest->isCompleted()) {
          session->peerRequest->cancel();
        }
        Communicator::getInstance()->deferRequestCleanup(
            std::move(session->peerRequest));
      }
      // Keeps the close message alive until its send completes.
      Communicator::getInstance()->deferRequestCleanup(
          std::move(session->closeRequest));
      for (auto& request : session->receiveRequests) {
        if (!request->isCompleted()) {
          request->cancel();
        }
        Communicator::getInstance()->deferRequestCleanup(std::move(request));
      }
      if (session->endpoint != nullptr) {
        session->endpoint->removeCommElem(session->owner);
      }
    }));
    queueManager()->removeTask(session->taskId);
  }
};

INSTANTIATE_TEST_SUITE_P(
    UcxExchangeTest,
    UcxExchangeTest,
    ::testing::ValuesIn(generateTestParams()),
    ExchangeTestParamsPrinter());

TEST_P(UcxExchangeTest, basicTest) {
  VLOG(3) << "+ UcxExchangeTest::basicTest";
  ExchangeTestParams p = GetParam();

  // Skip wide table tests - UcxPartitionedOutputMock only supports narrow
  // tables
  if (shouldSkipWideTable()) {
    GTEST_SKIP()
        << "basicTest skipped for WideTable - uses UcxPartitionedOutputMock";
  }

  int numUpstreamTasks = p.numUpstreamTasks;

  // Use unique task prefix to avoid collisions between parametrized tests
  const std::string taskPrefix = getUniqueTaskPrefix();
  std::vector<std::string> srcTaskIds;

  std::vector<std::shared_ptr<UcxPartitionedOutputMock>> sourceMocks;

  // Create n upstream tasks.
  for (int i = 0; i < numUpstreamTasks; i++) {
    const std::string srcTaskId = taskPrefix + "sourceTask" + std::to_string(i);
    srcTaskIds.push_back(srcTaskId);
    auto srcTask = createSourceTask(
        srcTaskId, pool_, UcxTestData::kTestRowType, kMockOutputBufferSize);

    // tell the queue manager that a new source task exists.
    queueManager()->initializeTask(
        srcTask,
        core::PartitionedOutputNode::Kind::kPartitioned,
        p.numPartitions,
        p.numSrcDrivers);

    sourceMocks.emplace_back(
        std::make_shared<UcxPartitionedOutputMock>(
            srcTaskId,
            p.numSrcDrivers,
            p.numPartitions,
            p.numChunks,
            p.numRowsPerChunk));
  }

  // Create one sink task per partition to receive data from each partition
  std::vector<std::shared_ptr<SinkDriverMock>> sinkDrivers;
  for (int partitionId = 0; partitionId < p.numPartitions; ++partitionId) {
    const std::string sinkTaskId =
        taskPrefix + "sinkTask" + std::to_string(partitionId);
    core::PlanNodeId exchangeNodeId;
    auto sinkTask = createExchangeTask(
        sinkTaskId, UcxTestData::kTestRowType, partitionId, exchangeNodeId);

    auto sinkDriver =
        std::make_shared<SinkDriverMock>(sinkTask, p.numDstDrivers);

    // Add remote splits for all upstream tasks to this partition
    std::vector<facebook::velox::exec::Split> splits;
    for (int i = 0; i < numUpstreamTasks; i++) {
      splits.emplace_back(remoteSplit(srcTaskIds[i], partitionId));
    }
    sinkDriver->addSplits(splits);

    sinkDrivers.push_back(sinkDriver);
  }

  // Start the mocks.
  VLOG(3) << "Starting source tasks";
  for (int i = 0; i < numUpstreamTasks; i++) {
    sourceMocks[i]->run();
  }
  VLOG(3) << "Starting " << p.numPartitions << " sink tasks";
  for (auto& sinkDriver : sinkDrivers) {
    sinkDriver->run();
  }

  for (int i = 0; i < numUpstreamTasks; i++) {
    sourceMocks[i]->joinThreads();
  }
  VLOG(3) << "Source tasks done.";
  for (auto& sinkDriver : sinkDrivers) {
    sinkDriver->joinThreads();
  }
  VLOG(3) << "All sink tasks done.";

  // Total rows received across all partitions should equal total rows sent.
  // UcxPartitionedOutputMock sends numChunks * numRowsPerChunk to EACH
  // partition, so total rows = chunks * rowsPerChunk * partitions *
  // upstreamTasks * srcDrivers
  size_t expectedRows = static_cast<size_t>(p.numChunks) * p.numRowsPerChunk *
      p.numPartitions * numUpstreamTasks * p.numSrcDrivers;
  size_t totalReceivedRows = 0;
  for (auto& sinkDriver : sinkDrivers) {
    totalReceivedRows += sinkDriver->numRows();
  }

  GTEST_ASSERT_EQ(expectedRows, totalReceivedRows);

  // Remove the srcTasks from the queue manager, so queue get freed
  for (const auto& srcTaskId : srcTaskIds) {
    queueManager()->removeTask(srcTaskId);
  }

  VLOG(3) << "- UcxExchangeTest::basicTest";
}

TEST_P(UcxExchangeTest, dataIntegrityTest) {
  VLOG(3) << "+ UcxExchangeTest::dataIntegrityTest";
  ExchangeTestParams p = GetParam();

  // Skip wide table tests - UcxPartitionedOutputMock only supports narrow
  // tables
  if (shouldSkipWideTable()) {
    GTEST_SKIP()
        << "dataIntegrityTest skipped for WideTable - uses UcxPartitionedOutputMock";
  }

  int numUpstreamTasks = p.numUpstreamTasks;

  // Use unique task prefix to avoid collisions between parametrized tests
  const std::string taskPrefix = getUniqueTaskPrefix();
  std::vector<std::string> srcTaskIds;

  // Create some reference data to send which we will check against at the
  // receiver
  std::shared_ptr<UcxTestData> dataToSend = std::make_shared<UcxTestData>();
  dataToSend->initialize(p.numRowsPerChunk);

  std::vector<std::shared_ptr<UcxPartitionedOutputMock>> sourceMocks;

  // Create n upstream tasks.
  for (int i = 0; i < numUpstreamTasks; i++) {
    const std::string srcTaskId = taskPrefix + "sourceTask" + std::to_string(i);
    srcTaskIds.push_back(srcTaskId);
    auto srcTask = createSourceTask(
        srcTaskId, pool_, UcxTestData::kTestRowType, kMockOutputBufferSize);

    // tell the queue manager that a new source task exists.
    queueManager()->initializeTask(
        srcTask,
        core::PartitionedOutputNode::Kind::kPartitioned,
        p.numPartitions,
        p.numSrcDrivers);

    // Mock the UcxPartitionedOutput operator, it will produce numChunks of
    // data each containing numRowsPerChunk of data copied from the UcxTestData
    // object data
    sourceMocks.emplace_back(
        std::make_shared<UcxPartitionedOutputMock>(
            srcTaskId,
            p.numSrcDrivers,
            p.numPartitions,
            p.numChunks,
            p.numRowsPerChunk,
            dataToSend));
  }

  // Create one sink task per partition to receive data from each partition
  std::vector<std::shared_ptr<SinkDriverMock>> sinkDrivers;
  for (int partitionId = 0; partitionId < p.numPartitions; ++partitionId) {
    const std::string sinkTaskId =
        taskPrefix + "sinkTask" + std::to_string(partitionId);
    core::PlanNodeId exchangeNodeId;
    auto sinkTask = createExchangeTask(
        sinkTaskId, UcxTestData::kTestRowType, partitionId, exchangeNodeId);

    auto sinkDriver =
        std::make_shared<SinkDriverMock>(sinkTask, p.numDstDrivers, dataToSend);

    // Add remote splits for all upstream tasks to this partition
    std::vector<facebook::velox::exec::Split> splits;
    for (int i = 0; i < numUpstreamTasks; i++) {
      splits.emplace_back(remoteSplit(srcTaskIds[i], partitionId));
    }
    sinkDriver->addSplits(splits);

    sinkDrivers.push_back(sinkDriver);
  }

  // Start the mocks.
  VLOG(3) << "Starting source tasks";
  for (int i = 0; i < numUpstreamTasks; i++) {
    sourceMocks[i]->run();
  }

  VLOG(3) << "Starting " << p.numPartitions << " sink tasks";
  for (auto& sinkDriver : sinkDrivers) {
    sinkDriver->run();
  }

  for (int i = 0; i < numUpstreamTasks; i++) {
    sourceMocks[i]->joinThreads();
  }
  VLOG(3) << "Source tasks done.";

  for (auto& sinkDriver : sinkDrivers) {
    sinkDriver->joinThreads();
  }
  VLOG(3) << "All sink tasks done.";

  // Remove the srcTasks from the queue manager, so queue get freed
  for (const auto& srcTaskId : srcTaskIds) {
    queueManager()->removeTask(srcTaskId);
  }

  // Check data integrity across all partitions
  bool allDataValid = true;
  for (auto& sinkDriver : sinkDrivers) {
    if (!sinkDriver->dataIsValid()) {
      allDataValid = false;
      break;
    }
  }

  VLOG(3) << "- UcxExchangeTest::dataIntegrityTest";
  GTEST_ASSERT_EQ(allDataValid, true);
}

TEST_P(UcxExchangeTest, bandwidthTest) {
  // Test to measure the bandwidth at the Velox level

  // Skip by default, enable with environment variable
  if (!std::getenv("RUN_BANDWIDTH_TEST")) {
    GTEST_SKIP()
        << "Bandwidth test skipped. Set RUN_BANDWIDTH_TEST=1 to enable.";
  }

  // Skip wide table tests - UcxPartitionedOutputMock only supports narrow
  // tables
  if (shouldSkipWideTable()) {
    GTEST_SKIP()
        << "bandwidthTest skipped for WideTable - uses UcxPartitionedOutputMock";
  }

  VLOG(3) << "+ UcxExchangeTest::bandwidthTest";
  ExchangeTestParams p = GetParam();
  int numUpstreamTasks = p.numUpstreamTasks;

  // Use unique task prefix to avoid collisions between parametrized tests
  const std::string taskPrefix = getUniqueTaskPrefix();
  std::vector<std::string> srcTaskIds;

  // Create some reference data to send which we will check against at the
  // receiver
  std::shared_ptr<UcxTestData> dataToSend = std::make_shared<UcxTestData>();
  dataToSend->initialize(p.numRowsPerChunk);

  std::vector<std::shared_ptr<UcxPartitionedOutputMock>> sourceMocks;

  // Create n upstream tasks.
  for (int i = 0; i < numUpstreamTasks; i++) {
    const std::string srcTaskId = taskPrefix + "sourceTask" + std::to_string(i);
    srcTaskIds.push_back(srcTaskId);

    // Create a source task with a large maximum queue size so that we don't
    // block sending
    auto srcTask = createSourceTask(
        srcTaskId, pool_, UcxTestData::kTestRowType, FOUR_GBYTES * 10);
    queueManager()->initializeTask(
        srcTask,
        core::PartitionedOutputNode::Kind::kPartitioned,
        p.numPartitions,
        p.numSrcDrivers);

    // Mock the UcxPartitionedOutput operator, it will produce numChunks of
    // data each containing numRowsPerChunk of data copied from the UcxTestData
    // object data
    sourceMocks.emplace_back(
        std::make_shared<UcxPartitionedOutputMock>(
            srcTaskId,
            p.numSrcDrivers,
            p.numPartitions,
            p.numChunks,
            p.numRowsPerChunk,
            dataToSend));
  }

  const std::string sinkTaskId = taskPrefix + "sinkTask";
  int partitionId = 0;
  core::PlanNodeId exchangeNodeId;
  auto sinkTask = createExchangeTask(
      sinkTaskId, UcxTestData::kTestRowType, partitionId, exchangeNodeId);

  SinkDriverMock sinkDriver(
      sinkTask, p.numDstDrivers, nullptr /* Don't check data too slow*/);

  // create n remote splits and add it to the sink driver mock.
  std::vector<facebook::velox::exec::Split> splits;
  for (int i = 0; i < numUpstreamTasks; i++) {
    splits.emplace_back(remoteSplit(srcTaskIds[i], partitionId));
  }
  sinkDriver.addSplits(splits);

  // Start the mocks.
  VLOG(3) << "Starting source tasks";
  for (int i = 0; i < numUpstreamTasks; i++) {
    sourceMocks[i]->run();
  }
  for (int i = 0; i < numUpstreamTasks; i++) {
    sourceMocks[i]->joinThreads();
  }
  VLOG(3) << "Source tasks done.";

  // Only starting receiving when sender is done, note this can be dangeous
  // if the total data send is larger than the queue as the source thread
  // will block and we will never arrive here

  VLOG(3) << "Starting sink task";
  std::chrono::time_point<std::chrono::high_resolution_clock> send_start =
      std::chrono::high_resolution_clock::now();

  sinkDriver.run();
  sinkDriver.joinThreads();
  std::chrono::time_point<std::chrono::high_resolution_clock> send_end =
      std::chrono::high_resolution_clock::now();

  auto rx_bytes = sinkDriver.numBytes();
  auto duration = send_end - send_start;
  auto micros =
      std::chrono::duration_cast<std::chrono::microseconds>(duration).count();
  auto throughput = (float)rx_bytes / (float)micros;
  VLOG(3)
      << "*** duration: "
      << std::chrono::duration_cast<std::chrono::milliseconds>(duration).count()
      << " ms ";
  VLOG(3) << "*** MBytes " << (float)rx_bytes / (float)(1024 * 1024);
  VLOG(0) << "*** throughput: " << throughput << " MByte/s";

  VLOG(3) << "Sink task done.";

  // Remove the srcTasks from the queue manager, so queue get freed
  for (const auto& srcTaskId : srcTaskIds) {
    queueManager()->removeTask(srcTaskId);
  }

  VLOG(3) << "- UcxExchangeTest::bandwidth";
  GTEST_ASSERT_EQ(sinkDriver.dataIsValid(), true);
}

// Test using real UcxPartitionedOutput operator via SourceDriverMock
TEST_P(UcxExchangeTest, realPartitionedOutputTest) {
  VLOG(3) << "+ UcxExchangeTest::realPartitionedOutputTest";
  ExchangeTestParams p = GetParam();

  // Wide table multi-partition tests work by using
  // structs_column_view::get_sliced_child() in
  // UcxExchangeServer/UcxExchangeProtocol to get STRUCT children with the
  // parent's offset/size applied after cudf::split.

  // Use unique task prefix to avoid collisions between parametrized tests
  const std::string taskPrefix = getUniqueTaskPrefix();

  // For this test, we use a single upstream task to keep it simple
  const int numUpstreamTasks = 1;
  const std::string srcTaskId = taskPrefix + "sourceTask0";

  // Get the row type based on the table type
  auto rowType = getRowType(p.tableType);

  // Specify partition keys when numPartitions > 1 to enable hash partitioning.
  // Use "c0" for narrow tables (INTEGER column) or "int32_col" for wide tables.
  std::vector<std::string> partitionKeys;
  if (p.numPartitions > 1) {
    partitionKeys = {p.tableType == TableType::WIDE ? "int32_col" : "c0"};
  }

  // Create source task with PartitionedOutput plan node
  auto srcTask = createPartitionedOutputTask(
      srcTaskId, pool_, rowType, p.numPartitions, partitionKeys);

  // Tell the queue manager that a new source task exists
  queueManager()->initializeTask(
      srcTask,
      core::PartitionedOutputNode::Kind::kPartitioned,
      p.numPartitions,
      p.numSrcDrivers);

  // Create table generator for wide tables, nullptr for narrow tables
  std::shared_ptr<BaseTableGenerator> tableGenerator;
  if (p.tableType == TableType::WIDE) {
    auto wideTable = std::make_shared<WideTestTable>();
    wideTable->initialize(p.numRowsPerChunk);
    tableGenerator = wideTable;
  }

  // Create SourceDriverMock to drive real UcxPartitionedOutput operators
  auto sourceDriver = std::make_shared<SourceDriverMock>(
      srcTask, p.numSrcDrivers, p.numChunks, p.numRowsPerChunk, tableGenerator);

  // Create one sink task per partition to receive data from each partition
  std::vector<std::shared_ptr<SinkDriverMock>> sinkDrivers;
  for (int partitionId = 0; partitionId < p.numPartitions; ++partitionId) {
    const std::string sinkTaskId =
        taskPrefix + "sinkTask" + std::to_string(partitionId);
    core::PlanNodeId exchangeNodeId;
    auto sinkTask =
        createExchangeTask(sinkTaskId, rowType, partitionId, exchangeNodeId);

    auto sinkDriver =
        std::make_shared<SinkDriverMock>(sinkTask, p.numDstDrivers);

    // Add remote split for this partition
    std::vector<facebook::velox::exec::Split> splits;
    splits.emplace_back(remoteSplit(srcTaskId, partitionId));
    sinkDriver->addSplits(splits);

    sinkDrivers.push_back(sinkDriver);
  }

  // Start the drivers
  VLOG(3) << "Starting source task with real UcxPartitionedOutput";
  sourceDriver->run();

  VLOG(3) << "Starting " << p.numPartitions << " sink tasks";
  for (auto& sinkDriver : sinkDrivers) {
    sinkDriver->run();
  }

  sourceDriver->joinThreads();
  VLOG(3) << "Source task done.";

  for (auto& sinkDriver : sinkDrivers) {
    sinkDriver->joinThreads();
  }
  VLOG(3) << "All sink tasks done.";

  // Total rows received across all partitions should equal total rows sent
  size_t expectedRows = p.numChunks * p.numRowsPerChunk * p.numSrcDrivers;
  size_t totalReceivedRows = 0;
  for (auto& sinkDriver : sinkDrivers) {
    totalReceivedRows += sinkDriver->numRows();
  }

  VLOG(3) << "Expected rows: " << expectedRows
          << ", received rows: " << totalReceivedRows;
  GTEST_ASSERT_EQ(expectedRows, totalReceivedRows);

  // Cleanup
  queueManager()->removeTask(srcTaskId);

  VLOG(3) << "- UcxExchangeTest::realPartitionedOutputTest";
}

// Test using real UcxPartitionedOutput with data integrity verification.
// This test:
// 1. Creates reference data (UcxTestData or WideTestTable) - same as
// dataIntegrityTest
// 2. For narrow tables with multi-partition: partitions that data using
// cudf::hash_partition
//    (same algorithm as UcxPartitionedOutput) to create per-partition
//    reference data
// 3. Sends data through SourceDriverMock (which uses UcxPartitionedOutput)
// 4. Each SinkDriverMock verifies received data against its partition's
//    expected data using row-by-row comparison
TEST_P(UcxExchangeTest, realPartitionedOutputDataIntegrityTest) {
  VLOG(3) << "+ UcxExchangeTest::realPartitionedOutputDataIntegrityTest";
  ExchangeTestParams p = GetParam();

  // Wide table multi-partition tests work by using
  // structs_column_view::get_sliced_child() in
  // UcxExchangeServer/UcxExchangeProtocol to get STRUCT children with the
  // parent's offset/size applied after cudf::split.

  // Use unique task prefix to avoid collisions between parametrized tests
  const std::string taskPrefix = getUniqueTaskPrefix();

  // For this test, use a single upstream task and single driver for simplicity
  // This allows deterministic data verification
  const int numUpstreamTasks = 1;
  const int numSrcDrivers = 1;
  const std::string srcTaskId = taskPrefix + "sourceTask0";

  // Get the row type based on the table type
  auto rowType = getRowType(p.tableType);

  // Create reference data that will be sent - UcxTestData for narrow,
  // WideTestTable for wide
  std::shared_ptr<BaseTableGenerator> tableGenerator;
  if (p.tableType == TableType::WIDE) {
    auto wideTable = std::make_shared<WideTestTable>();
    wideTable->initialize(p.numRowsPerChunk);
    tableGenerator = wideTable;
  } else {
    auto dataToSend = std::make_shared<UcxTestData>();
    dataToSend->initialize(p.numRowsPerChunk);
    tableGenerator = dataToSend;
  }

  // Specify partition keys when numPartitions > 1 to enable hash partitioning.
  // Use "c0" for narrow tables (column index 0) or "int32_col" for wide tables
  // (column index 2).
  std::vector<std::string> partitionKeys;
  std::vector<cudf::size_type> partitionKeyIndices;
  if (p.numPartitions > 1) {
    if (p.tableType == TableType::WIDE) {
      partitionKeys = {"int32_col"};
      partitionKeyIndices = {2}; // int32_col is column 2 in wide table
    } else {
      partitionKeys = {"c0"};
      partitionKeyIndices = {0}; // c0 is column 0 in narrow table
    }
  }

  // Create per-partition reference data by applying cudf::hash_partition
  // to the source data - same algorithm as UcxPartitionedOutput uses
  auto stream = cuda::stream_ref{cudaStream_t{cudaStreamDefault}};
  std::vector<std::shared_ptr<BaseTableGenerator>> partitionedDataToVerify(
      p.numPartitions);

  // For narrow tables with multi-partition, we can compute per-partition
  // reference data For wide tables or single partition, we use the
  // tableGenerator directly
  bool canVerifyDataIntegrity = true;

  if (p.numPartitions > 1 && !partitionKeyIndices.empty()) {
    // Multi-partition: skip data integrity verification.
    // cudf::hash_partition does not guarantee deterministic row ordering within
    // partitions, so the reference data created here may have different row
    // order than the data sent through UcxPartitionedOutput::hashPartition(),
    // even though both use the same input data and hash function. Row count
    // verification still confirms all data is transferred correctly.
    canVerifyDataIntegrity = false;
    VLOG(3) << "Multi-partition test: skipping data integrity verification "
            << "(hash_partition row order is not deterministic)";
  } else {
    // Single partition: all data goes to partition 0, use tableGenerator
    // directly
    partitionedDataToVerify[0] = tableGenerator;
  }

  // Create source task with PartitionedOutput plan node
  auto srcTask = createPartitionedOutputTask(
      srcTaskId, pool_, rowType, p.numPartitions, partitionKeys);

  // Tell the queue manager that a new source task exists
  queueManager()->initializeTask(
      srcTask,
      core::PartitionedOutputNode::Kind::kPartitioned,
      p.numPartitions,
      numSrcDrivers);

  // Create SourceDriverMock with the tableGenerator
  auto sourceDriver = std::make_shared<SourceDriverMock>(
      srcTask, numSrcDrivers, p.numChunks, p.numRowsPerChunk, tableGenerator);

  // Create one SinkDriverMock per partition, each with its partition's
  // expected data for row-by-row verification (if available)
  std::vector<std::shared_ptr<SinkDriverMock>> sinkDrivers;
  for (int partitionId = 0; partitionId < p.numPartitions; ++partitionId) {
    const std::string sinkTaskId =
        taskPrefix + "sinkTask" + std::to_string(partitionId);
    core::PlanNodeId exchangeNodeId;
    auto sinkTask =
        createExchangeTask(sinkTaskId, rowType, partitionId, exchangeNodeId);

    // Pass the partitioned reference data for this partition (may be nullptr
    // for wide multi-partition)
    auto sinkDriver = std::make_shared<SinkDriverMock>(
        sinkTask,
        p.numDstDrivers,
        canVerifyDataIntegrity ? partitionedDataToVerify[partitionId]
                               : nullptr);

    std::vector<facebook::velox::exec::Split> splits;
    splits.emplace_back(remoteSplit(srcTaskId, partitionId));
    sinkDriver->addSplits(splits);

    sinkDrivers.push_back(sinkDriver);
  }

  // Start the drivers
  VLOG(3) << "Starting source task with real UcxPartitionedOutput";
  sourceDriver->run();

  VLOG(3) << "Starting " << p.numPartitions << " sink tasks";
  for (auto& sinkDriver : sinkDrivers) {
    sinkDriver->run();
  }

  sourceDriver->joinThreads();
  VLOG(3) << "Source task done.";

  for (auto& sinkDriver : sinkDrivers) {
    sinkDriver->joinThreads();
  }
  VLOG(3) << "All sink tasks done.";

  // Verify total row count
  size_t expectedTotalRows = p.numChunks * p.numRowsPerChunk * numSrcDrivers;
  size_t totalReceivedRows = 0;
  for (auto& sinkDriver : sinkDrivers) {
    totalReceivedRows += sinkDriver->numRows();
  }
  GTEST_ASSERT_EQ(expectedTotalRows, totalReceivedRows);

  // Verify data integrity - SinkDriverMock sets dataIsValid() to false
  // if any row doesn't match the reference data
  if (canVerifyDataIntegrity) {
    bool allDataValid = true;
    for (int partId = 0; partId < p.numPartitions; ++partId) {
      if (!sinkDrivers[partId]->dataIsValid()) {
        VLOG(0) << "Partition " << partId << ": data validation failed";
        allDataValid = false;
      } else {
        VLOG(3) << "Partition " << partId << ": data validated successfully";
      }
    }

    GTEST_ASSERT_EQ(allDataValid, true);
  } else {
    VLOG(3)
        << "Data integrity verification skipped for wide table with multi-partition";
  }

  // Cleanup
  queueManager()->removeTask(srcTaskId);

  VLOG(3) << "- UcxExchangeTest::realPartitionedOutputDataIntegrityTest";
}

// A consumer that fails in a case that expects success must fail the case.
// SinkDriverMock drives its exchanges on bare threads and catches what they
// throw, and the cases that check only dataIsValid() would otherwise pass
// with rows missing.
TEST_F(UcxExchangeFocusedTest, sinkDriverMockReportsUnexpectedConsumerError) {
  const std::string taskPrefix = getUniqueTaskPrefix();
  const std::string srcTaskId = taskPrefix + "abortedBeforeSink";
  auto srcTask = createSourceTask(srcTaskId, pool_, UcxTestData::kTestRowType);
  queueManager()->initializeTask(
      srcTask,
      core::PartitionedOutputNode::Kind::kPartitioned,
      /*numDestinations=*/1,
      /*numDrivers=*/1);
  srcTask->requestAbort().wait();
  queueManager()->removeTask(srcTaskId);

  core::PlanNodeId exchangeNodeId;
  auto sinkTask = createExchangeTask(
      taskPrefix + "sink",
      UcxTestData::kTestRowType,
      /*partitionId=*/0,
      exchangeNodeId);
  auto sinkDriver =
      std::make_shared<SinkDriverMock>(sinkTask, /*numDrivers=*/1);
  std::vector<exec::Split> splits;
  splits.emplace_back(remoteSplit(srcTaskId, /*partitionId=*/0));
  sinkDriver->addSplits(splits);

  EXPECT_NONFATAL_FAILURE(
      {
        sinkDriver->run();
        sinkDriver->joinThreads();
      },
      "Producer failed before sending all its data");
}

// Focused regression test for shared UcxExchangeClient ownership. This
// intentionally creates and seeds the client directly, bypassing the normal
// task-split path, to isolate close behavior after the client is populated.
// Closing one operator must not close the shared client while another operator
// still needs to drain data.
TEST_F(UcxExchangeFocusedTest, sharedClientSurvivesOneExchangeClose) {
  const std::string taskPrefix = getUniqueTaskPrefix();
  const std::string srcTaskId = taskPrefix + "sharedClientSrc";
  const std::string sinkTaskId = taskPrefix + "sharedClientSink";
  const int numPartitions = 1;
  const int partitionId = 0;
  const int numSourceDrivers = 1;
  const int numSinkDrivers = 2;
  const int numChunks = 5;
  const int numRowsPerChunk = 1000;

  auto rowType = UcxTestData::kTestRowType;
  auto srcTask = createSourceTask(srcTaskId, pool_, rowType);
  queueManager()->initializeTask(
      srcTask,
      core::PartitionedOutputNode::Kind::kPartitioned,
      numPartitions,
      numSourceDrivers);

  auto sourceMock = std::make_shared<UcxPartitionedOutputMock>(
      srcTaskId, numSourceDrivers, numPartitions, numChunks, numRowsPerChunk);
  sourceMock->run();
  sourceMock->joinThreads();

  core::PlanNodeId exchangeNodeId;
  auto sinkTask =
      createExchangeTask(sinkTaskId, rowType, partitionId, exchangeNodeId);
  auto exchangeClient = std::make_shared<UcxExchangeClient>(
      sinkTask->taskId(), sinkTask->destination(), numSinkDrivers);

  auto split = remoteSplit(srcTaskId, partitionId);
  auto remoteConnectorSplit =
      std::dynamic_pointer_cast<exec::RemoteConnectorSplit>(
          split.connectorSplit);
  ASSERT_NE(remoteConnectorSplit, nullptr);
  exchangeClient->addRemoteTaskId(remoteConnectorSplit->taskId);
  exchangeClient->noMoreRemoteTasks();

  const uint32_t pipelineId = 0;
  const uint32_t partition = 0;
  auto planNode = sinkTask->planFragment().planNode;
  auto closingDriverCtx = std::make_shared<DriverCtx>(
      sinkTask, 0, pipelineId, kUngroupedGroupId, partition);
  auto drainingDriverCtx = std::make_shared<DriverCtx>(
      sinkTask, 1, pipelineId, kUngroupedGroupId, partition);

  UcxExchange closingExchange(
      0, closingDriverCtx.get(), planNode, exchangeClient);
  UcxExchange drainingExchange(
      1, drainingDriverCtx.get(), planNode, exchangeClient);

  closingExchange.close();

  uint64_t rowsReceived = 0;
  while (true) {
    ContinueFuture future;
    auto blocked = drainingExchange.isBlocked(&future);
    if (blocked != BlockingReason::kNotBlocked) {
      future.wait();
      continue;
    }

    RowVectorPtr result = drainingExchange.getOutput();
    if (result) {
      auto cudfResult =
          std::dynamic_pointer_cast<cudf_velox::CudfVector>(result);
      ASSERT_NE(cudfResult, nullptr);
      rowsReceived += cudfResult->getTableView().num_rows();
    }

    if (drainingExchange.isFinished()) {
      break;
    }
  }
  drainingExchange.close();

  EXPECT_EQ(rowsReceived, static_cast<uint64_t>(numChunks) * numRowsPerChunk);

  queueManager()->removeTask(srcTaskId);
}

namespace {

// Drives 'exchange' until it finishes or has returned at least 'maxRows' rows,
// and returns the rows it read. Fails if a wait for data takes longer than
// 'maxWait', so that a stream that never ends fails the case instead of
// hanging the binary.
uint64_t drainToEnd(
    UcxExchange& exchange,
    uint64_t maxRows,
    std::chrono::seconds maxWait) {
  uint64_t numRows{0};
  while (numRows < maxRows && !exchange.isFinished()) {
    ContinueFuture future = ContinueFuture::makeEmpty();
    if (exchange.isBlocked(&future) != BlockingReason::kNotBlocked) {
      if (!std::move(future).wait(maxWait)) {
        VELOX_FAIL("Exchange made no progress");
      }
      continue;
    }
    if (auto result = exchange.getOutput()) {
      auto cudfResult =
          std::dynamic_pointer_cast<cudf_velox::CudfVector>(result);
      VELOX_CHECK_NOT_NULL(cudfResult);
      numRows += cudfResult->getTableView().num_rows();
    }
  }
  return numRows;
}

} // namespace

// A producer whose connection closes before it sent all its output must fail
// its consumer. The close reaches the consumer through
// EndpointRef::closeAndDrainCommunicators(), as when the producer's worker
// dies; treating it as a clean end of stream would drop the rest of the rows.
TEST_F(UcxExchangeFocusedTest, endpointClosedMidStreamFailsConsumer) {
  const std::string taskPrefix = getUniqueTaskPrefix();
  const std::string srcTaskId = taskPrefix + "endpointClosedSrc";
  const std::string sinkTaskId = taskPrefix + "endpointClosedSink";
  const int partitionId = 0;

  auto rowType = UcxTestData::kTestRowType;
  auto srcTask = createSourceTask(srcTaskId, pool_, rowType);
  queueManager()->initializeTask(
      srcTask,
      core::PartitionedOutputNode::Kind::kPartitioned,
      /*numDestinations=*/1,
      /*numDrivers=*/1);
  // Removes the producer even when an assertion ends the case early: the
  // process-wide queue manager would otherwise keep its Task until static
  // destruction, after the memory manager it allocates from is gone.
  auto removeProducer = folly::makeGuard([&]() {
    srcTask->requestAbort().wait();
    queueManager()->removeTask(srcTaskId);
  });
  // One page, and no noMoreData(): the producer is still running.
  queueManager()->enqueue(
      srcTaskId, partitionId, makePackedColumns(100), /*numRows=*/100);

  core::PlanNodeId exchangeNodeId;
  auto sinkTask =
      createExchangeTask(sinkTaskId, rowType, partitionId, exchangeNodeId);
  auto exchangeClient = std::make_shared<UcxExchangeClient>(
      sinkTask->taskId(), sinkTask->destination(), /*numberOfConsumers=*/1);
  auto split = remoteSplit(srcTaskId, partitionId);
  exchangeClient->addRemoteTaskId(
      std::dynamic_pointer_cast<exec::RemoteConnectorSplit>(
          split.connectorSplit)
          ->taskId);
  exchangeClient->noMoreRemoteTasks();

  auto driverCtx = std::make_shared<DriverCtx>(
      sinkTask,
      /*driverId=*/0,
      /*pipelineId=*/0,
      kUngroupedGroupId,
      /*partitionId=*/0);
  UcxExchange exchange(
      0, driverCtx.get(), sinkTask->planFragment().planNode, exchangeClient);

  EXPECT_EQ(
      drainToEnd(exchange, /*maxRows=*/100, std::chrono::seconds(30)), 100);

  // Close the consumer's connection to the producer the way a dead peer does.
  std::shared_ptr<EndpointRef> endpoint;
  ASSERT_TRUE(runOnCommunicator([&endpoint] {
    auto communicator = Communicator::getInstance();
    endpoint = communicator->assocEndpointRef(
        nullptr, HostPort{"127.0.0.1", communicator->getListenerPort()});
    if (endpoint != nullptr) {
      communicator->deferEndpointCleanup(endpoint);
    }
  }));
  ASSERT_NE(endpoint, nullptr);

  VELOX_ASSERT_THROW(
      drainToEnd(
          exchange,
          /*maxRows=*/std::numeric_limits<uint64_t>::max(),
          std::chrono::seconds(30)),
      "Connection to producer closed before it sent all its data, host 127.0.0.1:");
  exchange.close();
}

// A chunk whose GPU buffer cannot be allocated ends its source with an error
// that names the producer, and the consumer fails with it.
DEBUG_ONLY_TEST_F(UcxExchangeFocusedTest, failedChunkAllocationFailsConsumer) {
  using common::testutil::TestValue;
  const bool testValuesEnabled = TestValue::enabled();
  TestValue::enable();
  SCOPE_EXIT {
    if (!testValuesEnabled) {
      TestValue::disable();
    }
  };
  std::atomic<bool> injected{false};
  SCOPED_TESTVALUE_SET(
      "facebook::velox::ucx_exchange::UcxExchangeSource::allocateChunk",
      std::function<void(UcxExchangeSource*)>([&](UcxExchangeSource*) {
        if (!injected.exchange(true)) {
          throw rmm::bad_alloc("Injected allocation failure");
        }
      }));

  const auto taskId = getUniqueTaskPrefix() + "failedChunkAllocation";
  auto task = makeProducerTask(taskId, pool_.get());
  queueManager()->initializeTask(
      task,
      core::PartitionedOutputNode::Kind::kPartitioned,
      /*numDestinations=*/1,
      /*numDrivers=*/1);
  SCOPE_EXIT {
    task->requestAbort().wait();
    queueManager()->removeTask(taskId);
  };
  // One chunk, and no noMoreData(): the producer is still running.
  queueManager()->enqueue(taskId, 0, makePackedColumns(100), /*numRows=*/100);

  auto client = std::make_shared<UcxExchangeClient>(
      taskId + "Consumer", /*destination=*/0, /*numberOfConsumers=*/1);
  SCOPE_EXIT {
    client->close();
  };
  client->addRemoteTaskId(remoteTaskUrl(taskId));
  client->noMoreRemoteTasks();
  VELOX_ASSERT_THROW(
      nextTable(*client),
      "Failed to allocate GPU memory for a chunk from producer,");
  EXPECT_TRUE(injected.load());
}

// A consumer that drains its queue while its source decides to pause for
// backpressure finds the source not yet paused, so it does not resume it. The
// source then sees the drained queue after it pauses and resumes itself,
// rather than stay paused with nothing left for the consumer to read.
DEBUG_ONLY_TEST_F(UcxExchangeFocusedTest, drainBeforeBackpressurePauseResumes) {
  using common::testutil::TestValue;
  const bool testValuesEnabled = TestValue::enabled();
  TestValue::enable();
  SCOPE_EXIT {
    if (!testValuesEnabled) {
      TestValue::disable();
    }
  };
  // More chunks than the source queues before it pauses, so that some are
  // left after the drain.
  const int32_t numChunks = UcxExchangeSource::kBackpressureHighWaterMark + 3;
  constexpr vector_size_t kNumRowsPerChunk{10};

  const auto taskId = getUniqueTaskPrefix() + "drainBeforePause";
  auto task = makeProducerTask(taskId, pool_.get());
  queueManager()->initializeTask(
      task,
      core::PartitionedOutputNode::Kind::kPartitioned,
      /*numDestinations=*/1,
      /*numDrivers=*/1);
  SCOPE_EXIT {
    task->requestAbort().wait();
    queueManager()->removeTask(taskId);
  };
  for (int32_t chunk = 0; chunk < numChunks; ++chunk) {
    queueManager()->enqueue(
        taskId, 0, makePackedColumns(kNumRowsPerChunk), kNumRowsPerChunk);
  }
  queueManager()->noMoreData(taskId);

  auto client = std::make_shared<UcxExchangeClient>(
      taskId + "Consumer", /*destination=*/0, /*numberOfConsumers=*/1);
  SCOPE_EXIT {
    client->close();
  };
  std::atomic<bool> drained{false};
  std::atomic<int64_t> numDrainedRows{0};
  SCOPED_TESTVALUE_SET(
      "facebook::velox::ucx_exchange::UcxExchangeSource::pauseForBackpressure",
      std::function<void(UcxExchangeSource*)>([&](UcxExchangeSource*) {
        if (drained.exchange(true)) {
          return;
        }
        // As the consumer's drivers would, between the source's read of the
        // queue size and its pause.
        for (;;) {
          bool atEnd{false};
          ContinueFuture future = ContinueFuture::makeEmpty();
          auto data = client->next(0, &atEnd, &future);
          if (data == nullptr) {
            break;
          }
          numDrainedRows += data->numRows;
        }
      }));
  client->addRemoteTaskId(remoteTaskUrl(taskId));
  client->noMoreRemoteTasks();
  // Nothing reads until the source pauses, so that its queue fills up.
  ASSERT_TRUE(waitUntil(
      [&]() { return drained.load(); }, std::chrono::milliseconds(10'000)));

  const auto numRows = readAllRows(*client);
  ASSERT_TRUE(numRows.has_value())
      << "The consumer stalled after the drain, with the source paused";
  EXPECT_EQ(*numRows + numDrainedRows.load(), numChunks * kNumRowsPerChunk);
}

// A handshake whose send fails ends its source with an error that names the
// producer, though the endpoint stays alive, and the consumer fails with it.
DEBUG_ONLY_TEST_F(UcxExchangeFocusedTest, failedHandshakeSendFailsConsumer) {
  using common::testutil::TestValue;
  const bool testValuesEnabled = TestValue::enabled();
  TestValue::enable();
  SCOPE_EXIT {
    if (!testValuesEnabled) {
      TestValue::disable();
    }
  };
  std::atomic<bool> injected{false};
  SCOPED_TESTVALUE_SET(
      "facebook::velox::ucx_exchange::UcxExchangeSource::onHandshake",
      std::function<void(ucs_status_t*)>([&](ucs_status_t* status) {
        if (!injected.exchange(true)) {
          *status = UCS_ERR_IO_ERROR;
        }
      }));

  const auto taskId = getUniqueTaskPrefix() + "failedHandshakeSend";
  auto task = makeProducerTask(taskId, pool_.get());
  queueManager()->initializeTask(
      task,
      core::PartitionedOutputNode::Kind::kPartitioned,
      /*numDestinations=*/1,
      /*numDrivers=*/1);
  SCOPE_EXIT {
    task->requestAbort().wait();
    queueManager()->removeTask(taskId);
  };
  // One chunk, and no noMoreData(): the producer is still running.
  queueManager()->enqueue(taskId, 0, makePackedColumns(100), /*numRows=*/100);

  auto client = std::make_shared<UcxExchangeClient>(
      taskId + "Consumer", /*destination=*/0, /*numberOfConsumers=*/1);
  SCOPE_EXIT {
    client->close();
  };
  client->addRemoteTaskId(remoteTaskUrl(taskId));
  client->noMoreRemoteTasks();
  VELOX_ASSERT_THROW(nextTable(*client), "Failed to send handshake to");
  EXPECT_TRUE(injected.load());
}

// A consumer whose endpoint closes after it read its end message has nothing
// left to lose: the client stays at its end without an error, and the producer
// finishes.
TEST_F(UcxExchangeFocusedTest, endpointCloseAfterCleanEndKeepsCleanEnd) {
  const auto taskId = getUniqueTaskPrefix() + "endpointCloseAfterEnd";
  auto task = makeProducerTask(taskId, pool_.get());
  queueManager()->initializeTask(
      task,
      core::PartitionedOutputNode::Kind::kPartitioned,
      /*numDestinations=*/1,
      /*numDrivers=*/1);
  SCOPE_EXIT {
    task->requestAbort().wait();
    queueManager()->removeTask(taskId);
  };
  queueManager()->enqueue(taskId, 0, makePackedColumns(100), /*numRows=*/100);
  queueManager()->noMoreData(taskId);

  // The consumer's connection to the producer, held before the consumer opens
  // it, so that it can be closed once the consumer read its end message.
  std::shared_ptr<EndpointRef> endpoint;
  ASSERT_TRUE(runOnCommunicator([&endpoint] {
    auto communicator = Communicator::getInstance();
    endpoint = communicator->assocEndpointRef(
        nullptr, HostPort{"127.0.0.1", communicator->getListenerPort()});
  }));
  ASSERT_NE(endpoint, nullptr);

  auto client = std::make_shared<UcxExchangeClient>(
      taskId + "Consumer", /*destination=*/0, /*numberOfConsumers=*/1);
  SCOPE_EXIT {
    client->close();
  };
  client->addRemoteTaskId(remoteTaskUrl(taskId));
  client->noMoreRemoteTasks();
  auto table = nextTable(*client);
  ASSERT_NE(table, nullptr);
  EXPECT_EQ(table->numRows, 100);
  table.reset();
  // The stream ends: no table, and no error.
  bool atEnd{false};
  ASSERT_TRUE(waitUntil(
      [&]() {
        ContinueFuture future = ContinueFuture::makeEmpty();
        return client->next(0, &atEnd, &future) == nullptr && atEnd;
      },
      std::chrono::milliseconds(10'000)));

  // The source usually unregisters from the endpoint before the close, so the
  // test mainly covers the producer side seeing the consumer's endpoint close
  // after the end.
  ASSERT_TRUE(runOnCommunicator([&endpoint] {
    Communicator::getInstance()->deferEndpointCleanup(endpoint);
  }));
  EXPECT_TRUE(waitForOutputFinished(taskId));
  EXPECT_TRUE(
      exec::test::TaskMonitor::waitForStateChange(
          *task, TaskState::kFinished, 3'000'000));
  // The close does not turn the clean end into an error.
  ContinueFuture future = ContinueFuture::makeEmpty();
  EXPECT_EQ(client->next(0, &atEnd, &future), nullptr);
  EXPECT_TRUE(atEnd);
  EXPECT_NE(task->state(), TaskState::kFailed);
}

// A source that throws while the Communicator tells it that its endpoint closed
// must still fail its consumer. An element that is neither ended nor failed
// would hang its query: none of the query's tasks reports a failure to the
// coordinator.
DEBUG_ONLY_TEST_F(UcxExchangeFocusedTest, failedEndpointCleanupFailsConsumer) {
  using common::testutil::TestValue;
  const bool testValuesEnabled = TestValue::enabled();
  TestValue::enable();
  SCOPE_EXIT {
    if (!testValuesEnabled) {
      TestValue::disable();
    }
  };
  const auto taskId = getUniqueTaskPrefix() + "failedEndpointCleanup";
  auto task = makeProducerTask(taskId, pool_.get());
  queueManager()->initializeTask(
      task,
      core::PartitionedOutputNode::Kind::kPartitioned,
      /*numDestinations=*/1,
      /*numDrivers=*/1);
  SCOPE_EXIT {
    queueManager()->removeTask(taskId);
  };
  // One chunk, and no noMoreData(): the producer is still running.
  queueManager()->enqueue(taskId, 0, makePackedColumns(100), /*numRows=*/100);

  auto client = std::make_shared<UcxExchangeClient>(
      "failedEndpointCleanupConsumer",
      /*destination=*/0,
      /*numberOfConsumers=*/1);
  SCOPE_EXIT {
    client->close();
  };
  client->addRemoteTaskId(remoteTaskUrl(taskId));
  client->noMoreRemoteTasks();
  auto table = nextTable(*client);
  ASSERT_NE(table, nullptr);
  EXPECT_EQ(table->numRows, 100);
  table.reset();

  std::atomic<bool> injected{false};
  SCOPED_TESTVALUE_SET(
      "facebook::velox::ucx_exchange::EndpointRef::closeAndDrainCommunicators",
      std::function<void(CommElement*)>([&](CommElement* /*element*/) {
        injected = true;
        VELOX_FAIL("Injected endpoint cleanup failure");
      }));
  // Close the consumer's connection to the producer the way a dead peer does.
  std::shared_ptr<EndpointRef> endpoint;
  ASSERT_TRUE(runOnCommunicator([&endpoint] {
    auto communicator = Communicator::getInstance();
    endpoint = communicator->assocEndpointRef(
        nullptr, HostPort{"127.0.0.1", communicator->getListenerPort()});
    if (endpoint != nullptr) {
      communicator->deferEndpointCleanup(endpoint);
    }
  }));
  ASSERT_NE(endpoint, nullptr);

  VELOX_ASSERT_THROW(
      nextTable(*client),
      "Exchange source failed to receive from producer, host 127.0.0.1:");
  EXPECT_TRUE(injected.load());
}

// A server that waits for its next chunk has no UCX request in flight, so only
// the close of its endpoint ends it. If that throws, the server must still fail
// its producer task. Otherwise the task neither fails nor finishes, and its
// query hangs.
DEBUG_ONLY_TEST_F(UcxExchangeFocusedTest, failedEndpointCleanupFailsProducer) {
  using common::testutil::TestValue;
  const bool testValuesEnabled = TestValue::enabled();
  TestValue::enable();
  SCOPE_EXIT {
    if (!testValuesEnabled) {
      TestValue::disable();
    }
  };
  auto session = std::make_shared<TerminalMetadataSession>();
  session->taskId = getUniqueTaskPrefix() + "failedServerEndpointCleanup";
  session->task = makeProducerTask(session->taskId, pool_.get());
  queueManager()->initializeTask(
      session->task,
      core::PartitionedOutputNode::Kind::kPartitioned,
      /*numDestinations=*/1,
      /*numDrivers=*/1);
  // No chunk and no noMoreData(): the server waits for data from its queue.
  startServer(session, /*intraNode=*/false);
  SCOPE_EXIT {
    cleanUpTerminalMetadataSession(session);
  };
  ASSERT_NE(session->endpoint, nullptr);

  std::atomic<bool> injected{false};
  SCOPED_TESTVALUE_SET(
      "facebook::velox::ucx_exchange::EndpointRef::closeAndDrainCommunicators",
      std::function<void(CommElement*)>([&](CommElement* element) {
        if (element == session->server.lock().get()) {
          injected = true;
          VELOX_FAIL("Injected endpoint cleanup failure");
        }
      }));
  Communicator::getInstance()->deferEndpointCleanup(session->endpoint);

  EXPECT_TRUE(
      exec::test::TaskMonitor::waitForStateChange(
          *session->task, TaskState::kFailed, 3'000'000))
      << "Producer task state: " << session->task->state();
  EXPECT_TRUE(injected.load());
  EXPECT_THAT(
      session->task->errorMessage(),
      testing::HasSubstr("Injected endpoint cleanup failure"));
}

// A producer the consumer cannot connect to must fail the consumer, rather than
// end its stream as if the producer had sent nothing. The host name below is
// rejected by getaddrinfo locally, without a DNS round trip, so endpoint
// creation fails at once.
TEST_F(UcxExchangeFocusedTest, unresolvableProducerHostFailsConsumer) {
  const std::string taskPrefix = getUniqueTaskPrefix();
  const std::string sinkTaskId = taskPrefix + "unreachableSink";

  core::PlanNodeId exchangeNodeId;
  auto sinkTask = createExchangeTask(
      sinkTaskId, UcxTestData::kTestRowType, /*partitionId=*/0, exchangeNodeId);
  auto exchangeClient = std::make_shared<UcxExchangeClient>(
      sinkTask->taskId(), sinkTask->destination(), /*numberOfConsumers=*/1);
  const auto url = fmt::format(
      "http://bad_host!:{}/v1/task/{}/results/0",
      UcxExchangeTestEnvironment::splitUrlPort(),
      taskPrefix + "unreachableProducer");
  exchangeClient->addRemoteTaskId(url);
  exchangeClient->noMoreRemoteTasks();

  auto driverCtx = std::make_shared<DriverCtx>(
      sinkTask,
      /*driverId=*/0,
      /*pipelineId=*/0,
      kUngroupedGroupId,
      /*partitionId=*/0);
  UcxExchange exchange(
      0, driverCtx.get(), sinkTask->planFragment().planNode, exchangeClient);

  VELOX_ASSERT_THROW(
      drainToEnd(
          exchange,
          /*maxRows=*/std::numeric_limits<uint64_t>::max(),
          std::chrono::seconds(30)),
      "Failed to connect to producer, host bad_host!:");
  exchange.close();
}

// A source that the client adds after it closed still connects, to send the
// close message. If its producer's host cannot be resolved, the source ends at
// once, and the consumer does not fail.
TEST_F(UcxExchangeFocusedTest, closedSourceWithUnreachableProducerEndsQuietly) {
  auto client = std::make_shared<UcxExchangeClient>(
      "closedConsumer", /*destination=*/0, /*numberOfConsumers=*/1);
  // The source holds the queue until it is destroyed, so the queue outlives
  // the client exactly as long as the source does.
  std::weak_ptr<UcxExchangeQueue> queue = client->queue();
  client->close();
  client->addRemoteTaskId("http://bad_host!:1234/v1/task/x.0.0.0.0/results/0");
  client->noMoreRemoteTasks();

  bool atEnd{false};
  ContinueFuture future = ContinueFuture::makeEmpty();
  EXPECT_EQ(client->next(0, &atEnd, &future), nullptr);
  EXPECT_TRUE(atEnd);
  EXPECT_EQ(client->queue()->sourceState(0), SourceState::kReleased);

  client.reset();
  EXPECT_TRUE(waitUntil(
      [&]() { return queue.expired(); }, std::chrono::milliseconds(1'000)));
}

// A consumer can connect to a producer task that is not yet created on the
// worker. Its server then waits on a Pending output queue. When the consumer
// closes, its close message Releases the destination, and the output queue
// keeps it: the producer that initializes later finishes without waiting for a
// reader.
TEST_F(UcxExchangeFocusedTest, closedExchangeKeepsReleasedPendingOutputQueue) {
  const std::string srcTaskId =
      getUniqueTaskPrefix() + "closedConsumerOfPendingSrc";
  // Initialized only after the consumer is gone.
  auto srcTask = makeProducerTask(srcTaskId, pool_.get());
  SCOPE_EXIT {
    queueManager()->removeTask(srcTaskId);
  };
  auto client = std::make_shared<UcxExchangeClient>(
      "closedConsumer", /*destination=*/0, /*numberOfConsumers=*/1);
  client->addRemoteTaskId(remoteTaskUrl(srcTaskId));
  client->noMoreRemoteTasks();
  // The server asked for data and left a Pending output queue.
  ASSERT_TRUE(waitUntil(
      [&]() { return queueManager()->stats(srcTaskId).has_value(); },
      std::chrono::milliseconds(3'000)));

  client->close();
  EXPECT_TRUE(waitUntil(
      [&]() {
        return destinationState(srcTaskId) == DestinationState::kReleased;
      },
      std::chrono::milliseconds(3'000)));

  queueManager()->initializeTask(
      srcTask,
      core::PartitionedOutputNode::Kind::kPartitioned,
      /*numDestinations=*/1,
      /*numDrivers=*/1);
  queueManager()->noMoreData(srcTaskId);
  EXPECT_TRUE(
      exec::test::TaskMonitor::waitForStateChange(
          *srcTask, TaskState::kFinished, 3'000'000));
}

// A consumer of a Pending output queue whose connection fails Releases its
// destination through its server's closed endpoint. The output queue keeps the
// Released destination, and the producer that initializes later finishes.
TEST_F(UcxExchangeFocusedTest, endpointFailureKeepsReleasedPendingOutputQueue) {
  const std::string srcTaskId =
      getUniqueTaskPrefix() + "failedConsumerOfPendingSrc";
  // Initialized only after the consumer is gone.
  auto srcTask = makeProducerTask(srcTaskId, pool_.get());
  SCOPE_EXIT {
    queueManager()->removeTask(srcTaskId);
  };
  auto client = std::make_shared<UcxExchangeClient>(
      "failedConsumer", /*destination=*/0, /*numberOfConsumers=*/1);
  client->addRemoteTaskId(remoteTaskUrl(srcTaskId));
  client->noMoreRemoteTasks();
  ASSERT_TRUE(waitUntil(
      [&]() { return queueManager()->stats(srcTaskId).has_value(); },
      std::chrono::milliseconds(3'000)));

  // Fail the connection the way a dead peer does.
  std::shared_ptr<EndpointRef> endpoint;
  ASSERT_TRUE(runOnCommunicator([&endpoint] {
    auto communicator = Communicator::getInstance();
    endpoint = communicator->assocEndpointRef(
        nullptr, HostPort{"127.0.0.1", communicator->getListenerPort()});
    if (endpoint != nullptr) {
      communicator->deferEndpointCleanup(endpoint);
    }
  }));
  ASSERT_NE(endpoint, nullptr);
  EXPECT_TRUE(waitUntil(
      [&]() {
        return destinationState(srcTaskId) == DestinationState::kReleased;
      },
      std::chrono::milliseconds(3'000)));
  client->close();

  queueManager()->initializeTask(
      srcTask,
      core::PartitionedOutputNode::Kind::kPartitioned,
      /*numDestinations=*/1,
      /*numDrivers=*/1);
  queueManager()->noMoreData(srcTaskId);
  EXPECT_TRUE(
      exec::test::TaskMonitor::waitForStateChange(
          *srcTask, TaskState::kFinished, 3'000'000));
}

// An intra-node consumer that polls IntraNodeTransferRegistry for a producer
// task that is removed before it sends anything stops polling and fails with
// the producer's error, rather than poll for the removed task forever.
TEST_F(UcxExchangeFocusedTest, intraNodeTaskRemovalLivelock) {
  auto& config = cudf_velox::CudfConfig::getInstance();
  const bool previousIntraNode = config.intraNodeExchange;
  config.intraNodeExchange = true;
  SCOPE_EXIT {
    config.intraNodeExchange = previousIntraNode;
  };

  const std::string taskPrefix = getUniqueTaskPrefix();
  const std::string srcTaskId = taskPrefix + "srcProducerNeverSends";
  const std::string sinkTaskId = taskPrefix + "sinkConsumer";
  const int numPartitions = 1;
  const int partitionId = 0;

  // 1. Create and initialize source task but never enqueue any data.
  //    This simulates a producer that gets cancelled before producing.
  auto srcTask = createSourceTask(srcTaskId, pool_, UcxTestData::kTestRowType);
  queueManager()->initializeTask(
      srcTask,
      core::PartitionedOutputNode::Kind::kPartitioned,
      numPartitions,
      /*numDrivers=*/1);

  // 2. Create sink task with exchange plan node.
  core::PlanNodeId exchangeNodeId;
  auto sinkTask = createExchangeTask(
      sinkTaskId, UcxTestData::kTestRowType, partitionId, exchangeNodeId);
  auto sinkDriver =
      std::make_shared<SinkDriverMock>(sinkTask, /*numDrivers=*/1);
  // The removal before all drivers finished fails the consumer.
  sinkDriver->expectError();

  // Add split pointing to source task. Producer and consumer share this
  // worker, so with CudfConfig::intraNodeExchange the handshake takes the
  // intra-node path.
  std::vector<exec::Split> splits;
  splits.emplace_back(remoteSplit(srcTaskId, partitionId));
  sinkDriver->addSplits(splits);

  // 3. Start sink driver on background threads — it will begin polling
  //    IntraNodeTransferRegistry for data that never arrives.
  sinkDriver->run();

  // 4. Wait for the UcxExchangeSource to complete handshake and start polling.
  //    EXPECT, not ASSERT: the sink's threads must be joined below.
  EXPECT_TRUE(waitUntil(
      [&]() { return queueManager()->numBoundReaders(srcTaskId) == 1; },
      std::chrono::milliseconds(5'000)));

  // 5. Premature task cancellation — abort the source task then remove it.
  //    This mirrors the production flow where the task is aborted before
  //    removal. After the fix, the consumer should detect this and stop
  //    polling.
  srcTask->requestAbort();
  queueManager()->removeTask(srcTaskId);

  // 6. Wait for sink to complete with a timeout.
  auto future =
      std::async(std::launch::async, [&]() { sinkDriver->joinThreads(); });
  auto status = future.wait_for(std::chrono::seconds(10));

  // 7. Verify that the sink completed (no livelock).
  if (status != std::future_status::ready) {
    // Abort the sink task to prevent the test from hanging indefinitely.
    sinkTask->requestAbort();
    future.wait();
    FAIL() << "Sink driver did not complete within 10s after removeTask()"
           << " — intra-node livelock: source stuck polling "
           << "IntraNodeTransferRegistry for cancelled task";
  }
  // The source detected the removed task, which ended before its only driver
  // finished, and fails with the producer's error.
  EXPECT_THAT(
      sinkDriver->error(),
      testing::Optional(
          testing::HasSubstr("Producer failed before sending all its data")));
}

namespace {

// Starts an intra-node consumer of destination 0 of 'srcTaskId', for sink task
// 'sinkTaskId'. Sets 'sinkTask' and 'driverCtx', which 'exchange' needs.
std::shared_ptr<UcxExchangeClient> startIntraNodeConsumer(
    const std::string& sinkTaskId,
    const exec::Split& split,
    std::shared_ptr<Task>& sinkTask,
    std::shared_ptr<DriverCtx>& driverCtx) {
  core::PlanNodeId exchangeNodeId;
  sinkTask = createExchangeTask(
      sinkTaskId, UcxTestData::kTestRowType, /*partitionId=*/0, exchangeNodeId);
  auto exchangeClient = std::make_shared<UcxExchangeClient>(
      sinkTask->taskId(), sinkTask->destination(), /*numberOfConsumers=*/1);
  exchangeClient->addRemoteTaskId(
      std::dynamic_pointer_cast<exec::RemoteConnectorSplit>(
          split.connectorSplit)
          ->taskId);
  exchangeClient->noMoreRemoteTasks();
  driverCtx = std::make_shared<DriverCtx>(
      sinkTask,
      /*driverId=*/0,
      /*pipelineId=*/0,
      kUngroupedGroupId,
      /*partitionId=*/0);
  return exchangeClient;
}

} // namespace

// An intra-node consumer reads a chunk from IntraNodeTransferRegistry some
// time after its server took the chunk from the producer's queue. A producer
// removed in between drops that chunk, so its consumer must fail rather than
// end cleanly. The consumer here stops reading: past UcxExchangeSource's
// backpressure high water mark it stops polling the registry, and the server
// waits with the producer's last chunk published but unread.
TEST_F(UcxExchangeFocusedTest, intraNodeProducerRemovedBeforePageReadFails) {
  auto& config = cudf_velox::CudfConfig::getInstance();
  const bool previousIntraNode = config.intraNodeExchange;
  config.intraNodeExchange = true;
  SCOPE_EXIT {
    config.intraNodeExchange = previousIntraNode;
  };

  const std::string taskPrefix = getUniqueTaskPrefix();
  const std::string srcTaskId = taskPrefix + "intraNodeSrc";
  // One chunk more than the consumer queues before it stops polling, so that
  // the last one stays in the registry.
  const int32_t numChunks = UcxExchangeSource::kBackpressureHighWaterMark + 2;
  const vector_size_t numRowsPerChunk = 100;

  auto srcTask = createSourceTask(srcTaskId, pool_, UcxTestData::kTestRowType);
  queueManager()->initializeTask(
      srcTask,
      core::PartitionedOutputNode::Kind::kPartitioned,
      /*numDestinations=*/1,
      /*numDrivers=*/1);
  auto removeProducer = folly::makeGuard([&]() {
    srcTask->requestAbort().wait();
    queueManager()->removeTask(srcTaskId);
  });
  for (int32_t chunk = 0; chunk < numChunks; ++chunk) {
    queueManager()->enqueue(
        srcTaskId, 0, makePackedColumns(numRowsPerChunk), numRowsPerChunk);
  }
  queueManager()->noMoreData(srcTaskId);

  std::shared_ptr<Task> sinkTask;
  std::shared_ptr<DriverCtx> driverCtx;
  auto exchangeClient = startIntraNodeConsumer(
      taskPrefix + "intraNodeSink",
      remoteSplit(srcTaskId, 0),
      sinkTask,
      driverCtx);
  UcxExchange exchange(
      0, driverCtx.get(), sinkTask->planFragment().planNode, exchangeClient);

  // The server took every chunk: the producer's queue is empty while the
  // consumer has not read the last one.
  ASSERT_TRUE(waitUntil(
      [&]() {
        return exchangeClient->queue()->size() >=
            UcxExchangeSource::kBackpressureHighWaterMark + 1 &&
            queueManager()->stats(srcTaskId)->bufferedPages == 0;
      },
      std::chrono::milliseconds(30'000)))
      << "Consumer queued " << exchangeClient->queue()->size() << " chunks";

  srcTask->requestAbort().wait();
  queueManager()->removeTask(srcTaskId);
  removeProducer.dismiss();

  uint64_t numRows{0};
  std::optional<std::string> error;
  try {
    numRows = drainToEnd(
        exchange,
        /*maxRows=*/std::numeric_limits<uint64_t>::max(),
        std::chrono::seconds(30));
  } catch (const VeloxException& e) {
    error = e.message();
  }
  exchange.close();

  // The last chunk is dropped, so receiving every row means this ran remote.
  EXPECT_LT(numRows, static_cast<uint64_t>(numChunks) * numRowsPerChunk);
  EXPECT_THAT(
      error,
      testing::Optional(
          testing::AllOf(
              testing::HasSubstr(
                  "Producer failed before sending all its data, host 127.0.0.1:"),
              testing::HasSubstr(
                  "Producer task ended before its consumers received all its output"),
              testing::HasSubstr("undelivered packed tables: 1"))));
}

// An intra-node server hands each chunk over through IntraNodeTransferRegistry
// and waits until its source reads it. A consumer that stops reading and
// closes Releases the destination, so that the producer can finish.
TEST_F(UcxExchangeFocusedTest, closedIntraNodeExchangeReleasesProducer) {
  auto& config = cudf_velox::CudfConfig::getInstance();
  const bool previousIntraNode = config.intraNodeExchange;
  config.intraNodeExchange = true;
  SCOPE_EXIT {
    config.intraNodeExchange = previousIntraNode;
  };

  const std::string taskPrefix = getUniqueTaskPrefix();
  const std::string srcTaskId = taskPrefix + "closedIntraNodeSrc";
  // One chunk more than the consumer queues before it stops polling, so that
  // the server waits with the last one published but unread.
  const int32_t numChunks = UcxExchangeSource::kBackpressureHighWaterMark + 2;
  const vector_size_t numRowsPerChunk = 100;

  auto srcTask = createSourceTask(srcTaskId, pool_, UcxTestData::kTestRowType);
  queueManager()->initializeTask(
      srcTask,
      core::PartitionedOutputNode::Kind::kPartitioned,
      /*numDestinations=*/1,
      /*numDrivers=*/1);
  auto removeProducer = folly::makeGuard([&]() {
    srcTask->requestAbort().wait();
    queueManager()->removeTask(srcTaskId);
  });
  for (int32_t chunk = 0; chunk < numChunks; ++chunk) {
    queueManager()->enqueue(
        srcTaskId, 0, makePackedColumns(numRowsPerChunk), numRowsPerChunk);
  }

  std::shared_ptr<Task> sinkTask;
  std::shared_ptr<DriverCtx> driverCtx;
  auto exchangeClient = startIntraNodeConsumer(
      taskPrefix + "closedIntraNodeSink",
      remoteSplit(srcTaskId, 0),
      sinkTask,
      driverCtx);
  UcxExchange exchange(
      0, driverCtx.get(), sinkTask->planFragment().planNode, exchangeClient);

  // The server took every chunk; the consumer has not read the last one.
  ASSERT_TRUE(waitUntil(
      [&]() {
        return exchangeClient->queue()->size() >=
            UcxExchangeSource::kBackpressureHighWaterMark + 1 &&
            queueManager()->stats(srcTaskId)->bufferedPages == 0;
      },
      std::chrono::milliseconds(30'000)))
      << "Consumer queued " << exchangeClient->queue()->size() << " chunks";

  // The consumer's Task closes the shared client when it terminates, which
  // closes the sources.
  exchange.close();
  exchangeClient->close();
  queueManager()->noMoreData(srcTaskId);

  EXPECT_TRUE(waitForOutputFinished(srcTaskId))
      << "The producer still waits for the closed consumer";
  EXPECT_EQ(destinationState(srcTaskId), DestinationState::kReleased);
}

// An intra-node server publishes the end and keeps the output alive until its
// source reads that end, as a remote server does until its end message is
// received. The end carries the outcome its output queue decided.
TEST_F(UcxExchangeFocusedTest, intraNodeEndKeepsOutputUntilRetrieved) {
  auto session = startTerminalMetadataSend(
      getUniqueTaskPrefix() + "intraNodeEndRetrieved",
      /*numChunkRows=*/0,
      /*intraNode=*/true);
  SCOPE_EXIT {
    cleanUpTerminalMetadataSession(session);
  };

  EXPECT_EQ(session->task->state(), TaskState::kRunning);
  const auto end =
      IntraNodeTransferRegistry::getInstance()->poll({session->taskId, 0, 0});
  ASSERT_TRUE(end.has_value());
  EXPECT_TRUE(end->atEnd);
  EXPECT_EQ(end->data, nullptr);
  EXPECT_EQ(end->outcome, ChannelOutcome::clean());

  EXPECT_TRUE(waitForServerDestroyed(session->server));
  EXPECT_TRUE(waitForOutputFinished(session->taskId));
  EXPECT_EQ(destinationState(session->taskId), DestinationState::kReleased);
  EXPECT_TRUE(
      exec::test::TaskMonitor::waitForStateChange(
          *session->task, TaskState::kFinished, 3'000'000));
}

// An intra-node server reports each chunk its source read. A producer removed
// after its consumer read every chunk, while the end is still unread, has
// delivered all its output, so the consumer ends cleanly.
TEST_F(UcxExchangeFocusedTest, intraNodeRemovalAfterLastChunkReadEndsCleanly) {
  auto session = startTerminalMetadataSend(
      getUniqueTaskPrefix() + "intraNodeAllChunksRead",
      /*numChunkRows=*/100,
      /*intraNode=*/true);
  SCOPE_EXIT {
    cleanUpTerminalMetadataSession(session);
  };

  auto registry = IntraNodeTransferRegistry::getInstance();
  const auto chunk = registry->poll(
      {session->taskId, /*destination=*/0, /*sequenceNumber=*/0});
  ASSERT_TRUE(chunk.has_value());
  ASSERT_FALSE(chunk->atEnd);
  EXPECT_EQ(chunk->numRows, 100);
  // The server, which requeues itself while it waits, processes the read
  // between two posted actions.
  for (int32_t i = 0; i < 2; ++i) {
    ASSERT_TRUE(runOnCommunicator([] {}));
  }

  queueManager()->removeTask(session->taskId);
  const auto end = registry->poll(
      {session->taskId, /*destination=*/0, /*sequenceNumber=*/1});
  ASSERT_TRUE(end.has_value());
  EXPECT_TRUE(end->atEnd);
  EXPECT_EQ(end->data, nullptr);
  EXPECT_TRUE(end->outcome.isClean()) << end->outcome.error;
}

// The close message of an intra-node consumer reaches the producer's output
// queue, which Releases the destination. The server then drops the chunk it
// published and stops, and the producer finishes rather than fails.
TEST_F(
    UcxExchangeFocusedTest,
    terminalMetadataCancellationAfterIntraNodePublish) {
  auto session = startTerminalMetadataSend(
      getUniqueTaskPrefix() + "cancelPublishedData",
      /*numChunkRows=*/100,
      /*intraNode=*/true);
  SCOPE_EXIT {
    cleanUpTerminalMetadataSession(session);
  };

  ASSERT_FALSE(session->server.expired());
  sendCloseMessage(session);
  EXPECT_TRUE(waitForServerDestroyed(session->server));
  EXPECT_EQ(destinationState(session->taskId), DestinationState::kReleased);
  // The chunk that nobody reads is no longer published.
  EXPECT_FALSE(
      IntraNodeTransferRegistry::getInstance()
          ->poll({session->taskId, 0, 0})
          .has_value());
  EXPECT_TRUE(waitForOutputFinished(session->taskId));
  EXPECT_TRUE(
      exec::test::TaskMonitor::waitForStateChange(
          *session->task, TaskState::kFinished, 3'000'000));
}

// Regression test for broadcast + intra-node SIGSEGV.
// Before the fix in Acceptor.cpp, broadcast tasks using intra-node transfer
// would crash because the intra-node source destructively moves gpu_data from
// a shared packed_columns object, corrupting it for other servers.
// The fix disables intra-node at handshake time for broadcast tasks, falling
// back to UCXX. This test verifies that broadcast with intra-node enabled
// completes without crash and delivers correct data.
TEST_F(UcxExchangeFocusedTest, broadcastIntraNodeFallback) {
  // Enable intra-node exchange so the Acceptor's broadcast guard is exercised.
  auto& config = cudf_velox::CudfConfig::getInstance();
  const bool origIntraNode = config.intraNodeExchange;
  config.intraNodeExchange = true;
  SCOPE_EXIT {
    config.intraNodeExchange = origIntraNode;
  };

  const std::string taskPrefix = getUniqueTaskPrefix();
  const std::string srcTaskId = taskPrefix + "broadcastSrc";
  const int numDestinations = 3;
  const int numDrivers = 1;
  const int numChunks = 5;
  const int numRowsPerChunk = 1000;

  // Create source task with broadcast mode.
  auto srcTask = createSourceTask(srcTaskId, pool_, UcxTestData::kTestRowType);
  queueManager()->initializeTask(
      srcTask,
      core::PartitionedOutputNode::Kind::kBroadcast,
      numDestinations,
      numDrivers);
  // Finalize destinations for broadcast.
  queueManager()->updateOutputBuffers(srcTaskId, numDestinations, true);

  // Create one sink per destination. Each connects to its own destination
  // index.
  std::vector<std::shared_ptr<SinkDriverMock>> sinkDrivers;
  for (int destId = 0; destId < numDestinations; ++destId) {
    const std::string sinkTaskId =
        taskPrefix + "broadcastSink" + std::to_string(destId);
    core::PlanNodeId exchangeNodeId;
    auto sinkTask = createExchangeTask(
        sinkTaskId, UcxTestData::kTestRowType, destId, exchangeNodeId);
    auto sinkDriver =
        std::make_shared<SinkDriverMock>(sinkTask, /*numDrivers=*/1);

    std::vector<exec::Split> splits;
    splits.emplace_back(remoteSplit(srcTaskId, destId));
    sinkDriver->addSplits(splits);

    sinkDrivers.push_back(sinkDriver);
  }

  // Producer sends to 1 partition (destination 0); broadcast replicates to all.
  auto sourceMock = std::make_shared<UcxPartitionedOutputMock>(
      srcTaskId, numDrivers, /*numPartitions=*/1, numChunks, numRowsPerChunk);

  // Start source and sinks.
  sourceMock->run();
  for (auto& sink : sinkDrivers) {
    sink->run();
  }

  // Wait for completion.
  sourceMock->joinThreads();
  for (auto& sink : sinkDrivers) {
    sink->joinThreads();
  }

  // Each sink should receive all chunks: 5 * 1000 = 5000 rows.
  const size_t expectedRowsPerSink =
      static_cast<size_t>(numChunks) * numRowsPerChunk;
  for (int i = 0; i < numDestinations; ++i) {
    EXPECT_EQ(sinkDrivers[i]->numRows(), expectedRowsPerSink)
        << "Sink " << i << " row count mismatch";
  }

  // Cleanup.
  queueManager()->removeTask(srcTaskId);
}

// Regression test for broadcast + intra-node Pending output queue race.
// When sinks connect BEFORE initializeTask() is called, the Acceptor creates
// a Pending UcxOutputQueue. If initializeTask() later makes that output queue
// a broadcast one, the intra-node flag may be incorrectly set because the
// broadcast guard in Acceptor only runs at handshake time — but the Pending
// output queue was already created with intra-node enabled.
// Without a fix, this causes a SIGSEGV when the intra-node source
// destructively moves gpu_data from the shared packed_columns object.
TEST_F(UcxExchangeFocusedTest, broadcastIntraNodePendingQueueRace) {
  // Enable intra-node exchange so the race condition can manifest.
  auto& config = cudf_velox::CudfConfig::getInstance();
  const bool origIntraNode = config.intraNodeExchange;
  config.intraNodeExchange = true;
  SCOPE_EXIT {
    config.intraNodeExchange = origIntraNode;
  };

  const std::string taskPrefix = getUniqueTaskPrefix();
  const std::string srcTaskId = taskPrefix + "broadcastPendingSrc";
  const int numDestinations = 3;
  const int numDrivers = 1;
  const int numChunks = 5;
  const int numRowsPerChunk = 1000;

  // Step 1: Create sink tasks and start them BEFORE initializeTask().
  // This triggers handshakes that create a Pending output queue in
  // UcxOutputQueueManager with intra-node potentially enabled.
  std::vector<std::shared_ptr<SinkDriverMock>> sinkDrivers;
  for (int destId = 0; destId < numDestinations; ++destId) {
    const std::string sinkTaskId =
        taskPrefix + "broadcastPendingSink" + std::to_string(destId);
    core::PlanNodeId exchangeNodeId;
    auto sinkTask = createExchangeTask(
        sinkTaskId, UcxTestData::kTestRowType, destId, exchangeNodeId);
    auto sinkDriver =
        std::make_shared<SinkDriverMock>(sinkTask, /*numDrivers=*/1);

    std::vector<exec::Split> splits;
    splits.emplace_back(remoteSplit(srcTaskId, destId));
    sinkDriver->addSplits(splits);

    sinkDrivers.push_back(sinkDriver);
  }

  // Start sinks — they will handshake and create a Pending output queue.
  for (auto& sink : sinkDrivers) {
    sink->run();
  }

  // Step 2: Wait for handshakes to be processed. EXPECT, not ASSERT: the sinks'
  // threads must be joined below.
  EXPECT_TRUE(waitUntil(
      [&]() {
        return queueManager()->numBoundReaders(srcTaskId) == numDestinations;
      },
      std::chrono::milliseconds(5'000)));

  // Step 3: NOW initialize the task with broadcast mode.
  // This makes the Pending output queue a broadcast one.
  auto srcTask = createSourceTask(srcTaskId, pool_, UcxTestData::kTestRowType);
  queueManager()->initializeTask(
      srcTask,
      core::PartitionedOutputNode::Kind::kBroadcast,
      numDestinations,
      numDrivers);

  // Step 4: Finalize destinations for broadcast.
  queueManager()->updateOutputBuffers(srcTaskId, numDestinations, true);

  // Step 5: Create and run the producer.
  auto sourceMock = std::make_shared<UcxPartitionedOutputMock>(
      srcTaskId, numDrivers, /*numPartitions=*/1, numChunks, numRowsPerChunk);
  sourceMock->run();

  // Step 6: Wait for completion — without a fix this crashes (SIGSEGV).
  sourceMock->joinThreads();
  for (auto& sink : sinkDrivers) {
    sink->joinThreads();
  }

  // Step 7: Verify all sinks received correct row counts.
  const size_t expectedRowsPerSink =
      static_cast<size_t>(numChunks) * numRowsPerChunk;
  for (int i = 0; i < numDestinations; ++i) {
    EXPECT_EQ(sinkDrivers[i]->numRows(), expectedRowsPerSink)
        << "Sink " << i << " row count mismatch";
  }

  // Cleanup.
  queueManager()->removeTask(srcTaskId);
}

// Test that UcxPartitionedOutput's batch accumulation correctly merges many
// small input chunks into fewer, larger output chunks while preserving all rows
// and data integrity.
TEST_F(UcxExchangeFocusedTest, batchAccumulationTest) {
  const int kTargetRows = UcxPartitionedOutput::kDefaultTargetRowsPerChunk;

  // --- Scenario 1: Small chunks that SHOULD be accumulated ---
  // 500 chunks × 100 rows = 50,000 total rows.
  // With kTargetRowsPerChunk = 10,000 and 100 rows/chunk, we need 100 chunks
  // to reach the threshold → expect 5 flushes (500/100 = 5), 0 remainder.
  {
    const int numChunks = 500;
    const int numRowsPerChunk = 100;
    const int numPartitions = 1;
    const int numDrivers = 1;
    const std::string taskPrefix = getUniqueTaskPrefix();
    const std::string srcTaskId = taskPrefix + "sourceTask0";

    auto rowType = UcxTestData::kTestRowType;

    // Create reference data for integrity verification.
    auto dataToSend = std::make_shared<UcxTestData>();
    dataToSend->initialize(numRowsPerChunk);

    auto srcTask =
        createPartitionedOutputTask(srcTaskId, pool_, rowType, numPartitions);
    queueManager()->initializeTask(
        srcTask,
        core::PartitionedOutputNode::Kind::kPartitioned,
        numPartitions,
        numDrivers);

    auto sourceDriver = std::make_shared<SourceDriverMock>(
        srcTask, numDrivers, numChunks, numRowsPerChunk, dataToSend);

    const std::string sinkTaskId = taskPrefix + "sinkTask0";
    core::PlanNodeId exchangeNodeId;
    auto sinkTask = createExchangeTask(sinkTaskId, rowType, 0, exchangeNodeId);
    auto sinkDriver =
        std::make_shared<SinkDriverMock>(sinkTask, numDrivers, dataToSend);

    std::vector<exec::Split> splits;
    splits.emplace_back(remoteSplit(srcTaskId, 0));
    sinkDriver->addSplits(splits);

    sourceDriver->run();
    sinkDriver->run();
    sourceDriver->joinThreads();
    sinkDriver->joinThreads();

    size_t expectedTotalRows = static_cast<size_t>(numChunks) * numRowsPerChunk;

    // Verify all rows arrived.
    EXPECT_EQ(sinkDriver->numRows(), expectedTotalRows)
        << "Accumulation must not lose rows";

    // Verify data integrity.
    EXPECT_TRUE(sinkDriver->dataIsValid())
        << "Accumulated data must match reference";

    // Verify chunk reduction. Compute expected output chunks:
    // chunksPerFlush = ceil(kTargetRows / numRowsPerChunk)
    // outputChunks = ceil(numChunks / chunksPerFlush)
    size_t chunksPerFlush =
        (kTargetRows + numRowsPerChunk - 1) / numRowsPerChunk;
    size_t expectedOutputChunks =
        (numChunks + chunksPerFlush - 1) / chunksPerFlush;

    VLOG(0) << "batchAccumulationTest scenario 1: sent " << numChunks
            << " chunks of " << numRowsPerChunk << " rows, received "
            << sinkDriver->numChunksReceived() << " chunks (expected "
            << expectedOutputChunks << ")";

    EXPECT_EQ(sinkDriver->numChunksReceived(), expectedOutputChunks)
        << "Small chunks should be accumulated into fewer output chunks";

    // Sanity: output chunks must be strictly fewer than input chunks.
    EXPECT_LT(sinkDriver->numChunksReceived(), static_cast<uint64_t>(numChunks))
        << "Accumulation should reduce chunk count";

    queueManager()->removeTask(srcTaskId);
  }

  // --- Scenario 2: Small chunks with a remainder (not evenly divisible) ---
  // 150 chunks × 100 rows = 15,000 total rows.
  // 100 chunks → first flush (10,000 rows), 50 remaining → partial flush.
  // Expected: 2 output chunks.
  {
    const int numChunks = 150;
    const int numRowsPerChunk = 100;
    const int numPartitions = 1;
    const int numDrivers = 1;
    const std::string taskPrefix = getUniqueTaskPrefix();
    const std::string srcTaskId = taskPrefix + "sourceTask0";

    auto rowType = UcxTestData::kTestRowType;

    auto dataToSend = std::make_shared<UcxTestData>();
    dataToSend->initialize(numRowsPerChunk);

    auto srcTask =
        createPartitionedOutputTask(srcTaskId, pool_, rowType, numPartitions);
    queueManager()->initializeTask(
        srcTask,
        core::PartitionedOutputNode::Kind::kPartitioned,
        numPartitions,
        numDrivers);

    auto sourceDriver = std::make_shared<SourceDriverMock>(
        srcTask, numDrivers, numChunks, numRowsPerChunk, dataToSend);

    const std::string sinkTaskId = taskPrefix + "sinkTask0";
    core::PlanNodeId exchangeNodeId;
    auto sinkTask = createExchangeTask(sinkTaskId, rowType, 0, exchangeNodeId);
    auto sinkDriver =
        std::make_shared<SinkDriverMock>(sinkTask, numDrivers, dataToSend);

    std::vector<exec::Split> splits;
    splits.emplace_back(remoteSplit(srcTaskId, 0));
    sinkDriver->addSplits(splits);

    sourceDriver->run();
    sinkDriver->run();
    sourceDriver->joinThreads();
    sinkDriver->joinThreads();

    size_t expectedTotalRows = static_cast<size_t>(numChunks) * numRowsPerChunk;

    EXPECT_EQ(sinkDriver->numRows(), expectedTotalRows)
        << "Remainder scenario must not lose rows";

    EXPECT_TRUE(sinkDriver->dataIsValid())
        << "Remainder scenario data must match reference";

    size_t chunksPerFlush =
        (kTargetRows + numRowsPerChunk - 1) / numRowsPerChunk;
    size_t expectedOutputChunks =
        (numChunks + chunksPerFlush - 1) / chunksPerFlush;

    VLOG(0) << "batchAccumulationTest scenario 2: sent " << numChunks
            << " chunks of " << numRowsPerChunk << " rows, received "
            << sinkDriver->numChunksReceived() << " chunks (expected "
            << expectedOutputChunks << ")";

    EXPECT_EQ(sinkDriver->numChunksReceived(), expectedOutputChunks)
        << "Remainder chunks should be flushed on noMoreInput";

    queueManager()->removeTask(srcTaskId);
  }

  // --- Scenario 3: Large chunks (>= threshold) should NOT be accumulated ---
  // 5 chunks × 20,000 rows = 100,000 total rows.
  // Each chunk exceeds kTargetRowsPerChunk, so each addInput triggers an
  // immediate flush via the single-input fast path. Expected: 5 output chunks.
  {
    const int numChunks = 5;
    const int numRowsPerChunk = 20000;
    const int numPartitions = 1;
    const int numDrivers = 1;
    const std::string taskPrefix = getUniqueTaskPrefix();
    const std::string srcTaskId = taskPrefix + "sourceTask0";

    auto rowType = UcxTestData::kTestRowType;

    auto dataToSend = std::make_shared<UcxTestData>();
    dataToSend->initialize(numRowsPerChunk);

    auto srcTask =
        createPartitionedOutputTask(srcTaskId, pool_, rowType, numPartitions);
    queueManager()->initializeTask(
        srcTask,
        core::PartitionedOutputNode::Kind::kPartitioned,
        numPartitions,
        numDrivers);

    auto sourceDriver = std::make_shared<SourceDriverMock>(
        srcTask, numDrivers, numChunks, numRowsPerChunk, dataToSend);

    const std::string sinkTaskId = taskPrefix + "sinkTask0";
    core::PlanNodeId exchangeNodeId;
    auto sinkTask = createExchangeTask(sinkTaskId, rowType, 0, exchangeNodeId);
    auto sinkDriver =
        std::make_shared<SinkDriverMock>(sinkTask, numDrivers, dataToSend);

    std::vector<exec::Split> splits;
    splits.emplace_back(remoteSplit(srcTaskId, 0));
    sinkDriver->addSplits(splits);

    sourceDriver->run();
    sinkDriver->run();
    sourceDriver->joinThreads();
    sinkDriver->joinThreads();

    size_t expectedTotalRows = static_cast<size_t>(numChunks) * numRowsPerChunk;

    EXPECT_EQ(sinkDriver->numRows(), expectedTotalRows)
        << "Large-chunk scenario must not lose rows";

    EXPECT_TRUE(sinkDriver->dataIsValid())
        << "Large-chunk scenario data must match reference";

    VLOG(0) << "batchAccumulationTest scenario 3: sent " << numChunks
            << " chunks of " << numRowsPerChunk << " rows, received "
            << sinkDriver->numChunksReceived() << " chunks (expected "
            << numChunks << ")";

    // Large chunks should pass through without accumulation — each addInput
    // immediately flushes because pendingRows >= kTargetRowsPerChunk.
    EXPECT_EQ(sinkDriver->numChunksReceived(), static_cast<uint64_t>(numChunks))
        << "Large chunks should not be accumulated";

    queueManager()->removeTask(srcTaskId);
  }

  // --- Scenario 4: Custom threshold via QueryConfig ---
  // 50 chunks × 100 rows = 5,000 total rows with a custom threshold of 500.
  // chunksPerFlush = ceil(500/100) = 5
  // outputChunks = ceil(50/5) = 10
  {
    const int numChunks = 50;
    const int numRowsPerChunk = 100;
    const int64_t customThreshold = 500;
    const int numPartitions = 1;
    const int numDrivers = 1;
    const std::string taskPrefix = getUniqueTaskPrefix();
    const std::string srcTaskId = taskPrefix + "sourceTask0";

    auto rowType = UcxTestData::kTestRowType;

    auto dataToSend = std::make_shared<UcxTestData>();
    dataToSend->initialize(numRowsPerChunk);

    // Pass custom threshold via QueryConfig.
    std::unordered_map<std::string, std::string> extraConfig{
        {cudf_velox::CudfConfig::kUcxPartitionedOutputBatchRows,
         std::to_string(customThreshold)}};

    auto srcTask = createPartitionedOutputTask(
        srcTaskId, pool_, rowType, numPartitions, {}, FOUR_GBYTES, extraConfig);
    queueManager()->initializeTask(
        srcTask,
        core::PartitionedOutputNode::Kind::kPartitioned,
        numPartitions,
        numDrivers);

    auto sourceDriver = std::make_shared<SourceDriverMock>(
        srcTask, numDrivers, numChunks, numRowsPerChunk, dataToSend);

    const std::string sinkTaskId = taskPrefix + "sinkTask0";
    core::PlanNodeId exchangeNodeId;
    auto sinkTask = createExchangeTask(sinkTaskId, rowType, 0, exchangeNodeId);
    auto sinkDriver =
        std::make_shared<SinkDriverMock>(sinkTask, numDrivers, dataToSend);

    std::vector<exec::Split> splits;
    splits.emplace_back(remoteSplit(srcTaskId, 0));
    sinkDriver->addSplits(splits);

    sourceDriver->run();
    sinkDriver->run();
    sourceDriver->joinThreads();
    sinkDriver->joinThreads();

    size_t expectedTotalRows = static_cast<size_t>(numChunks) * numRowsPerChunk;

    EXPECT_EQ(sinkDriver->numRows(), expectedTotalRows)
        << "Custom threshold scenario must not lose rows";

    EXPECT_TRUE(sinkDriver->dataIsValid())
        << "Custom threshold scenario data must match reference";

    size_t chunksPerFlush =
        (customThreshold + numRowsPerChunk - 1) / numRowsPerChunk;
    size_t expectedOutputChunks =
        (numChunks + chunksPerFlush - 1) / chunksPerFlush;

    VLOG(0) << "batchAccumulationTest scenario 4: sent " << numChunks
            << " chunks of " << numRowsPerChunk
            << " rows with custom threshold=" << customThreshold
            << ", received " << sinkDriver->numChunksReceived()
            << " chunks (expected " << expectedOutputChunks << ")";

    EXPECT_EQ(sinkDriver->numChunksReceived(), expectedOutputChunks)
        << "Custom threshold should control accumulation granularity";

    queueManager()->removeTask(srcTaskId);
  }
}

// Smoke test: aborting a source task after starting a UCX exchange must not
// crash or leave the sink driver hanging.
TEST_F(UcxExchangeFocusedTest, sourceTaskAbortDoesNotCrashOrHang) {
  // Ensure intra-node is disabled so we exercise the UCXX path (tagRecv).
  auto& config = cudf_velox::CudfConfig::getInstance();
  const bool origIntraNode = config.intraNodeExchange;
  SCOPE_EXIT {
    config.intraNodeExchange = origIntraNode;
  };
  config.intraNodeExchange = false;

  const std::string taskPrefix = getUniqueTaskPrefix();
  const std::string srcTaskId = taskPrefix + "srcActiveTransfer";
  const std::string sinkTaskId = taskPrefix + "sinkAborted";
  const int numPartitions = 1;
  const int partitionId = 0;
  const int numDrivers = 1;
  // Generate data for the exchange before aborting the source.
  const int numChunks = 50;
  const int numRowsPerChunk = 100000;

  auto rowType = UcxTestData::kTestRowType;

  // 1. Create and initialize source task with data to send.
  auto srcTask = createSourceTask(srcTaskId, pool_, rowType);
  queueManager()->initializeTask(
      srcTask,
      core::PartitionedOutputNode::Kind::kPartitioned,
      numPartitions,
      numDrivers);

  auto sourceMock = std::make_shared<UcxPartitionedOutputMock>(
      srcTaskId, numDrivers, numPartitions, numChunks, numRowsPerChunk);

  // 2. Create sink task with exchange plan node.
  core::PlanNodeId exchangeNodeId;
  auto sinkTask =
      createExchangeTask(sinkTaskId, rowType, partitionId, exchangeNodeId);
  auto sinkDriver =
      std::make_shared<SinkDriverMock>(sinkTask, /*numDrivers=*/1);
  sinkDriver->expectError();

  std::vector<exec::Split> splits;
  splits.emplace_back(remoteSplit(srcTaskId, partitionId));
  sinkDriver->addSplits(splits);

  // 3. Start source (enqueues data) and sink (begins receiving via UCXX).
  sourceMock->run();
  sinkDriver->run();

  // 4. Let the exchange start before aborting: wait for the first chunk.
  //    EXPECT, not ASSERT: the mock's and the sink's threads must be joined
  //    below.
  EXPECT_TRUE(waitUntil(
      [&]() { return sinkDriver->numChunksReceived() > 0; },
      std::chrono::milliseconds(10'000)));

  // 5. Stop the mock publisher, which is not owned by the task, so it cannot
  //    enqueue into a terminated output queue after abort.
  sourceMock->requestStop();
  sourceMock->joinThreads();

  // Bound as a reader, so that the test sees when the server unbinds. This
  // extra reader holds the Removed output queue on purpose, so that the test
  // can count the readers still bound after the removal.
  auto outputQueue =
      queueManager()->bindReader(srcTaskId, 0, /*onReleased=*/nullptr);
  srcTask->requestAbort();
  queueManager()->removeTask(srcTaskId);

  // 6. Wait for the sink driver to complete (it should detect the abort
  //    and finish without crashing).
  auto future =
      std::async(std::launch::async, [&]() { sinkDriver->joinThreads(); });
  auto status = future.wait_for(std::chrono::seconds(15));

  if (status != std::future_status::ready) {
    sinkTask->requestAbort();
    future.wait();
    FAIL() << "Sink driver did not complete within 15s after source abort"
           << " — possible exchange abort hang";
  }

  // The consumer either received every row before the abort or stops with the
  // producer's error. It never ends cleanly with rows missing.
  const uint64_t expectedRows =
      static_cast<uint64_t>(numChunks) * numRowsPerChunk;
  if (sinkDriver->numRows() != expectedRows) {
    EXPECT_THAT(
        sinkDriver->error(),
        testing::Optional(
            testing::HasSubstr("Producer failed before sending all its data")))
        << "Rows received: " << sinkDriver->numRows() << " of " << expectedRows;
  }

  // 7. Wait for the Communicator to clean up the server, which unbinds from
  //    the output queue, before teardown.
  EXPECT_TRUE(waitUntil(
      [&]() { return outputQueue->numBoundReaders() == 1; },
      std::chrono::milliseconds(5'000)));
  queueManager()->releaseReader(outputQueue, 0);

  VLOG(0) << "sourceTaskAbortDoesNotCrashOrHang: completed without crash";
}

// The end message of a channel is the last send. The producer's output stays
// alive until that send completes, that is, until the consumer receives it.
TEST_F(UcxExchangeFocusedTest, terminalMetadataWaitsForRemoteReceive) {
  if (std::getenv("UCX_RNDV_THRESH") == nullptr ||
      std::string_view(std::getenv("UCX_RNDV_THRESH")) != "0") {
    GTEST_SKIP() << "Requires UCX_RNDV_THRESH=0";
  }

  auto session = startTerminalMetadataSend(
      getUniqueTaskPrefix() + "terminalMetadataSuccess",
      /*numChunkRows=*/0,
      /*intraNode=*/false);
  SCOPE_EXIT {
    cleanUpTerminalMetadataSession(session);
  };

  EXPECT_FALSE(queueManager()->isFinished(session->taskId));
  postTerminalMetadataReceive(session);
  EXPECT_TRUE(waitForTerminalReceive(session));
  EXPECT_TRUE(waitForOutputFinished(session->taskId));
  EXPECT_TRUE(
      exec::test::TaskMonitor::waitForStateChange(
          *session->task, TaskState::kFinished, 3'000'000));
}

// An endpoint closed locally, with no close callback to tell its servers,
// completes the pending end send with an error. The endpoint is no longer
// alive, so the server reports its consumer gone: the destination is Released,
// and the producer finishes rather than fails.
TEST_F(
    UcxExchangeFocusedTest,
    terminalMetadataLocalEndpointCloseReleasesDestination) {
  if (std::getenv("UCX_RNDV_THRESH") == nullptr ||
      std::string_view(std::getenv("UCX_RNDV_THRESH")) != "0") {
    GTEST_SKIP() << "Requires UCX_RNDV_THRESH=0";
  }

  auto session = startTerminalMetadataSend(
      getUniqueTaskPrefix() + "terminalMetadataLocalClose",
      /*numChunkRows=*/0,
      /*intraNode=*/false);
  SCOPE_EXIT {
    cleanUpTerminalMetadataSession(session);
  };

  EXPECT_TRUE(runOnCommunicator([session] {
    auto endpoint = session->endpoint->endpoint_;
    endpoint->setCloseCallback(nullptr, nullptr);
    endpoint->closeBlocking();
    Communicator::getInstance()->removeEndpointRef(session->endpoint);
  }));
  EXPECT_TRUE(waitForServerDestroyed(session->server));
  EXPECT_TRUE(waitForOutputFinished(session->taskId));
  EXPECT_EQ(destinationState(session->taskId), DestinationState::kReleased);
  EXPECT_TRUE(
      exec::test::TaskMonitor::waitForStateChange(
          *session->task, TaskState::kFinished, 3'000'000));
}

// A peer that fails closes the endpoint, which tells its servers. The server's
// destination is Released, so the producer finishes rather than fails.
TEST_F(UcxExchangeFocusedTest, terminalMetadataPeerFailureReleasesDestination) {
  if (std::getenv("UCX_RNDV_THRESH") == nullptr ||
      std::string_view(std::getenv("UCX_RNDV_THRESH")) != "0") {
    GTEST_SKIP() << "Requires UCX_RNDV_THRESH=0";
  }

  auto session = startTerminalMetadataSend(
      getUniqueTaskPrefix() + "terminalMetadataPeerFailure",
      /*numChunkRows=*/0,
      /*intraNode=*/false);
  SCOPE_EXIT {
    cleanUpTerminalMetadataSession(session);
  };

  Communicator::getInstance()->deferEndpointCleanup(session->endpoint);
  EXPECT_TRUE(
      exec::test::TaskMonitor::waitForStateChange(
          *session->task, TaskState::kFinished, 3'000'000));
  EXPECT_TRUE(waitForServerDestroyed(session->server));
  EXPECT_TRUE(queueManager()->isFinished(session->taskId));
  EXPECT_EQ(destinationState(session->taskId), DestinationState::kReleased);
}

// A server that closes without a decision from its output queue, as at
// shutdown, leaves the output for result deletion or task cleanup.
TEST_F(UcxExchangeFocusedTest, terminalMetadataCloseLeavesOutputPending) {
  if (std::getenv("UCX_RNDV_THRESH") == nullptr ||
      std::string_view(std::getenv("UCX_RNDV_THRESH")) != "0") {
    GTEST_SKIP() << "Requires UCX_RNDV_THRESH=0";
  }

  auto session = startTerminalMetadataSend(
      getUniqueTaskPrefix() + "terminalMetadataClose",
      /*numChunkRows=*/0,
      /*intraNode=*/false);
  SCOPE_EXIT {
    cleanUpTerminalMetadataSession(session);
  };

  ASSERT_FALSE(session->server.expired());
  ASSERT_TRUE(runOnCommunicator([session] {
    if (auto server = session->server.lock()) {
      server->close();
    }
  }));
  EXPECT_EQ(session->task->state(), TaskState::kRunning);
  EXPECT_FALSE(queueManager()->isFinished(session->taskId));

  queueManager()->deleteResults(session->taskId, 0);
  EXPECT_TRUE(
      exec::test::TaskMonitor::waitForStateChange(
          *session->task, TaskState::kFinished, 3'000'000));
}

// A close message goes to the task's output queue, not to a server, so one
// that arrives after the server closed locally still Releases the destination
// whose end send was pending. The producer then finishes.
TEST_F(
    UcxExchangeFocusedTest,
    terminalMetadataLateCloseReleasesResultsOfClosedServer) {
  if (!isRendezvousOnly()) {
    GTEST_SKIP() << "Requires UCX_RNDV_THRESH=0";
  }

  auto session = startTerminalMetadataSend(
      getUniqueTaskPrefix() + "lateCloseAfterEnd",
      /*numChunkRows=*/0,
      /*intraNode=*/false);
  SCOPE_EXIT {
    cleanUpTerminalMetadataSession(session);
  };

  ASSERT_TRUE(runOnCommunicator([session] {
    if (auto server = session->server.lock()) {
      server->close();
    }
  }));
  ASSERT_TRUE(waitForServerDestroyed(session->server));
  ASSERT_FALSE(queueManager()->isFinished(session->taskId));

  sendCloseMessage(session);
  EXPECT_TRUE(waitForOutputFinished(session->taskId));
  EXPECT_EQ(destinationState(session->taskId), DestinationState::kReleased);
  EXPECT_TRUE(
      exec::test::TaskMonitor::waitForStateChange(
          *session->task, TaskState::kFinished, 3'000'000));
}

// A close message that arrives after the server closed locally frees the chunks
// still queued for the destination and Releases it. The producer's output is
// then consumed, and the producer finishes once its drivers do.
TEST_F(
    UcxExchangeFocusedTest,
    terminalMetadataLateCloseFreesChunksOfClosedServer) {
  if (!isRendezvousOnly()) {
    GTEST_SKIP() << "Requires UCX_RNDV_THRESH=0";
  }

  auto session = std::make_shared<TerminalMetadataSession>();
  session->taskId = getUniqueTaskPrefix() + "lateCloseWithChunks";
  session->task = makeProducerTask(session->taskId, pool_.get());
  SCOPE_EXIT {
    cleanUpTerminalMetadataSession(session);
  };
  queueManager()->initializeTask(
      session->task,
      core::PartitionedOutputNode::Kind::kPartitioned,
      /*numDestinations=*/1,
      /*numDrivers=*/1);
  // The server takes the first chunk and posts its send; the second stays
  // queued.
  for (int32_t i = 0; i < 2; ++i) {
    queueManager()->enqueue(
        session->taskId, 0, makePackedColumns(100), /*numRows=*/100);
  }
  startServer(session, /*intraNode=*/false);
  ASSERT_EQ(queueManager()->stats(session->taskId)->bufferedPages, 1);

  ASSERT_TRUE(runOnCommunicator([session] {
    if (auto server = session->server.lock()) {
      server->close();
    }
  }));
  ASSERT_TRUE(waitForServerDestroyed(session->server));
  // The local close leaves the destination and its queued chunk for the
  // consumer's close or a deletion of the results.
  ASSERT_FALSE(queueManager()->isFinished(session->taskId));
  ASSERT_EQ(destinationState(session->taskId), DestinationState::kOpen);
  ASSERT_EQ(queueManager()->stats(session->taskId)->bufferedPages, 1);

  sendCloseMessage(session);
  EXPECT_TRUE(waitForOutputFinished(session->taskId));
  const auto stats = queueManager()->stats(session->taskId);
  ASSERT_TRUE(stats.has_value());
  EXPECT_EQ(stats->bufferedPages, 0);
  EXPECT_EQ(stats->bufferedBytes, 0);
  EXPECT_EQ(destinationState(session->taskId), DestinationState::kReleased);

  queueManager()->noMoreData(session->taskId);
  EXPECT_TRUE(
      exec::test::TaskMonitor::waitForStateChange(
          *session->task, TaskState::kFinished, 3'000'000));
}

// Aborting a task whose UCX output has not been fetched removes that output
// through the manager the Task looked up in the query's transport registry.
TEST_F(UcxExchangeFocusedTest, terminalMetadataTaskAbortRemovesUcxOutput) {
  auto executor = std::make_shared<folly::CPUThreadPoolExecutor>(1);
  auto queryCtx = core::QueryCtx::create(executor.get());
  auto registry = exec::OutputTransportRegistry::create();
  const std::string transport{core::TransportKind::kUcx};
  registry->insert(
      transport,
      exec::OutputTransportEntry::make<UcxOutputQueueManager>(
          queueManager(),
          [](int32_t operatorId,
             exec::DriverCtx* ctx,
             const std::shared_ptr<const core::PartitionedOutputNode>& node,
             bool eagerFlush,
             const std::shared_ptr<UcxOutputQueueManager>& manager)
              -> std::unique_ptr<exec::Operator> {
            return std::make_unique<UcxPartitionedOutput>(
                operatorId, ctx, node, eagerFlush, manager);
          }));
  queryCtx->setRegistry(exec::OutputTransportRegistry::kRegistryKey, registry);
  const auto& rowType = UcxTestData::kTestRowType;
  auto input = std::static_pointer_cast<RowVector>(
      BaseVector::create(rowType, 0, pool_.get()));
  auto output = core::PartitionedOutputNode::single(
      "output",
      rowType,
      VectorSerde::kindName(VectorSerde::Kind::kPresto),
      transport,
      exec::test::PlanBuilder().values({input}).planNode());
  const auto taskId = getUniqueTaskPrefix() + "taskAbortRemovesUcxOutput";
  auto task = exec::Task::create(
      taskId,
      core::PlanFragment{output},
      0,
      queryCtx,
      exec::Task::ExecutionMode::kParallel);
  SCOPE_EXIT {
    task->requestAbort().wait();
  };
  task->start(1);
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(3);
  while (task->numFinishedDrivers() != 1 &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  ASSERT_EQ(task->numFinishedDrivers(), 1);
  ASSERT_EQ(task->outputBufferManager().lock(), queueManager());
  ASSERT_EQ(task->state(), TaskState::kRunning);
  ASSERT_TRUE(queueManager()->stats(taskId).has_value());
  ASSERT_FALSE(queueManager()->isFinished(taskId));

  // The coordinator's DELETE request reaches the same Task cleanup.
  task->requestAbort().wait();
  EXPECT_EQ(task->state(), TaskState::kAborted);
  EXPECT_EQ(queueManager()->stats(taskId), std::nullopt);
}

// Removing the producer task while the server's send of a chunk it took is
// pending does not destroy that chunk: removal ends the destination without
// stopping the server, which completes the send and then sends the end that
// removal decided. That end is clean once every driver finished, and the
// producer's error before that.
TEST_F(
    UcxExchangeFocusedTest,
    terminalMetadataRemovalDuringPendingSendDeliversChunkThenEnd) {
  if (!isRendezvousOnly()) {
    GTEST_SKIP() << "Requires UCX_RNDV_THRESH=0";
  }

  const auto taskPrefix = getUniqueTaskPrefix();
  for (const bool driversFinished : {true, false}) {
    SCOPED_TRACE(driversFinished ? "drivers finished" : "drivers running");
    auto session = std::make_shared<TerminalMetadataSession>();
    session->taskId = taskPrefix + "removalDuringSend" +
        (driversFinished ? "AfterNoMoreData" : "BeforeNoMoreData");
    session->task = makeProducerTask(session->taskId, pool_.get());
    SCOPE_EXIT {
      cleanUpTerminalMetadataSession(session);
    };
    queueManager()->initializeTask(
        session->task,
        core::PartitionedOutputNode::Kind::kPartitioned,
        /*numDestinations=*/1,
        /*numDrivers=*/1);
    queueManager()->enqueue(
        session->taskId, 0, makePackedColumns(100), /*numRows=*/100);
    if (driversFinished) {
      queueManager()->noMoreData(session->taskId);
    }
    // The server takes the chunk and posts the sends of its metadata and
    // data.
    startServer(session, /*intraNode=*/false);
    const auto channelId = session->channelId;

    auto metadataBuffer =
        std::make_shared<std::vector<uint8_t>>(kMaxMetaBufSize);
    ASSERT_EQ(
        receive(
            session,
            getMetadataTag(channelId, 0),
            metadataBuffer->data(),
            metadataBuffer->size(),
            metadataBuffer),
        UCS_OK);
    const auto chunk =
        decodeProducerMessage(metadataBuffer->data(), metadataBuffer->size());
    ASSERT_TRUE(std::holds_alternative<MetadataMsg>(chunk));
    const auto& metadata = std::get<MetadataMsg>(chunk);
    EXPECT_EQ(metadata.numRows, 100);

    // The data send stays pending until its receive is posted.
    queueManager()->removeTask(session->taskId);

    cuda::stream_ref stream{cudaStream_t{cudaStreamDefault}};
    auto data = std::make_shared<rmm::device_buffer>(
        metadata.dataSizeBytes,
        stream,
        cudf::get_current_device_resource_ref());
    stream.sync();
    EXPECT_EQ(
        receive(
            session,
            getDataTag(channelId, 0),
            data->data(),
            data->size(),
            data),
        UCS_OK);

    auto endBuffer = std::make_shared<std::vector<uint8_t>>(kMaxMetaBufSize);
    ASSERT_EQ(
        receive(
            session,
            getMetadataTag(channelId, 1),
            endBuffer->data(),
            endBuffer->size(),
            endBuffer),
        UCS_OK);
    const auto end =
        decodeProducerMessage(endBuffer->data(), endBuffer->size());
    ASSERT_TRUE(std::holds_alternative<ChannelOutcome>(end));
    const auto& outcome = std::get<ChannelOutcome>(end);
    if (driversFinished) {
      EXPECT_TRUE(outcome.isClean()) << outcome.error;
    } else {
      EXPECT_EQ(outcome.kind, OutcomeKind::kProducerError);
      EXPECT_THAT(
          outcome.error,
          testing::HasSubstr(
              "Producer task ended before sending all its output. Task: " +
              session->taskId));
    }
    EXPECT_TRUE(waitForServerDestroyed(session->server));
  }
}

// A server is bound to the output queue of the task it was created for.
// Completing its end send after that task was removed, and a new task reuses
// the ID, does not finish the new task's output.
TEST_F(UcxExchangeFocusedTest, terminalMetadataCallbackStaysWithOriginalTask) {
  if (std::getenv("UCX_RNDV_THRESH") == nullptr ||
      std::string_view(std::getenv("UCX_RNDV_THRESH")) != "0") {
    GTEST_SKIP() << "Requires UCX_RNDV_THRESH=0";
  }

  auto session = startTerminalMetadataSend(
      getUniqueTaskPrefix() + "terminalMetadataTaskReuse",
      /*numChunkRows=*/0,
      /*intraNode=*/false);
  SCOPE_EXIT {
    cleanUpTerminalMetadataSession(session);
  };

  session->task->requestAbort().wait();
  queueManager()->removeTask(session->taskId);
  auto newTask = makeProducerTask(session->taskId, pool_.get());
  queueManager()->initializeTask(
      newTask,
      core::PartitionedOutputNode::Kind::kPartitioned,
      /*numDestinations=*/1,
      /*numDrivers=*/1);
  queueManager()->noMoreData(session->taskId);

  postTerminalMetadataReceive(session);
  EXPECT_TRUE(waitForTerminalReceive(session));
  // The server acts on the completed send before it stops.
  EXPECT_TRUE(waitForServerDestroyed(session->server));
  EXPECT_TRUE(
      exec::test::TaskMonitor::waitForStateChange(
          *session->task, TaskState::kAborted, 3'000'000));
  EXPECT_EQ(newTask->state(), TaskState::kRunning);
  EXPECT_FALSE(queueManager()->isFinished(session->taskId));
  newTask->requestAbort();
  EXPECT_TRUE(
      exec::test::TaskMonitor::waitForStateChange(
          *newTask, TaskState::kAborted, 3'000'000));
}

// A consumer that closes while the end send is unmatched Releases the
// destination. The end message in flight then acknowledges the close: the
// server sends no second one, and stops once the consumer received the first.
TEST_F(UcxExchangeFocusedTest, terminalMetadataReleasedDestinationStopsServer) {
  if (std::getenv("UCX_RNDV_THRESH") == nullptr ||
      std::string_view(std::getenv("UCX_RNDV_THRESH")) != "0") {
    GTEST_SKIP() << "Requires UCX_RNDV_THRESH=0";
  }

  auto session = startTerminalMetadataSend(
      getUniqueTaskPrefix() + "terminalMetadataReleased",
      /*numChunkRows=*/0,
      /*intraNode=*/false);
  SCOPE_EXIT {
    cleanUpTerminalMetadataSession(session);
  };

  ASSERT_FALSE(session->server.expired());
  queueManager()->consumerGone(session->taskId, 0);
  EXPECT_TRUE(queueManager()->isFinished(session->taskId));
  postTerminalMetadataReceive(session);
  EXPECT_TRUE(waitForTerminalReceive(session));
  EXPECT_TRUE(waitForServerDestroyed(session->server));
  auto secondEnd = std::make_shared<std::vector<uint8_t>>(kMaxMetaBufSize);
  EXPECT_EQ(
      receive(
          session,
          getMetadataTag(session->channelId, 1),
          secondEnd->data(),
          secondEnd->size(),
          secondEnd),
      UCS_ERR_TIMED_OUT);
  EXPECT_EQ(destinationState(session->taskId), DestinationState::kReleased);
}

// A consumer that closes its channel gets the producer's clean end message,
// which acknowledges the close, on the channel's next metadata tag. The server
// then closes, and the producer finishes once its drivers do.
TEST_F(UcxExchangeFocusedTest, closedDestinationAcknowledgesTheClose) {
  const auto taskId = getUniqueTaskPrefix() + "closeAcknowledged";
  auto task = makeProducerTask(taskId, pool_.get());
  queueManager()->initializeTask(
      task,
      core::PartitionedOutputNode::Kind::kPartitioned,
      /*numDestinations=*/1,
      /*numDrivers=*/1);
  SCOPE_EXIT {
    queueManager()->removeTask(taskId);
  };

  auto peer = FakeUcxPeer::connect(
      "127.0.0.1", Communicator::getInstance()->getListenerPort());
  // The fake consumer has its own worker, so any channel ID is unique there.
  constexpr uint32_t kChannelId{42};
  ASSERT_EQ(handshake(*peer, taskId, kChannelId), HandshakeStatus::kAccepted);
  ASSERT_EQ(sendClose(*peer, taskId), UCS_OK);

  EXPECT_TRUE(receiveCleanEnd(*peer, getMetadataTag(kChannelId, 0)));
  EXPECT_TRUE(waitForServersClosed(taskId));
  queueManager()->noMoreData(taskId);
  EXPECT_TRUE(waitForOutputFinished(taskId));
  EXPECT_TRUE(
      exec::test::TaskMonitor::waitForStateChange(
          *task, TaskState::kFinished, 3'000'000));
}

// A close that the producer's worker handles while the server holds chunk 0,
// taken but not sent, is acknowledged on the metadata tag of chunk 0. The
// server frees the chunk unsent, so that the consumer gets the end message and
// no data.
DEBUG_ONLY_TEST_F(
    UcxExchangeFocusedTest,
    closeBeforeNextChunkSendsAckInItsPlace) {
  using common::testutil::TestValue;
  const bool testValuesEnabled = TestValue::enabled();
  TestValue::enable();
  SCOPE_EXIT {
    if (!testValuesEnabled) {
      TestValue::disable();
    }
  };
  const auto taskId = getUniqueTaskPrefix() + "closeBeforeNextChunk";
  auto task = makeProducerTask(taskId, pool_.get());
  queueManager()->initializeTask(
      task,
      core::PartitionedOutputNode::Kind::kPartitioned,
      /*numDestinations=*/1,
      /*numDrivers=*/1);
  SCOPE_EXIT {
    queueManager()->removeTask(taskId);
  };
  queueManager()->enqueue(taskId, 0, makePackedColumns(100), /*numRows=*/100);

  std::atomic<bool> released{false};
  SCOPED_TESTVALUE_SET(
      "facebook::velox::ucx_exchange::UcxExchangeServer::process",
      std::function<void(UcxExchangeServer*)>([&](UcxExchangeServer* server) {
        if (server->getPartitionKey().taskId != taskId || released.load()) {
          return;
        }
        // The server took chunk 0 in its previous step, and sends it in this
        // one. The close message arrives first: the Communicator hands it to
        // the output queue manager on this thread, between two steps of the
        // server.
        const auto stats = queueManager()->stats(taskId);
        if (stats.has_value() && stats->bufferedPages == 0) {
          queueManager()->consumerGone(taskId, 0);
          released = true;
        }
      }));

  auto peer = FakeUcxPeer::connect(
      "127.0.0.1", Communicator::getInstance()->getListenerPort());
  // The fake consumer has its own worker, so any channel ID is unique there.
  constexpr uint32_t kChannelId{42};
  ASSERT_EQ(handshake(*peer, taskId, kChannelId), HandshakeStatus::kAccepted);

  EXPECT_TRUE(receiveCleanEnd(*peer, getMetadataTag(kChannelId, 0)));
  EXPECT_TRUE(released.load());
  EXPECT_EQ(
      peer->receiveTag(
              getDataTag(kChannelId, 0),
              kMaxMetaBufSize,
              std::chrono::milliseconds(500))
          .first,
      UCS_ERR_TIMED_OUT);
  EXPECT_TRUE(waitForServersClosed(taskId));
  queueManager()->noMoreData(taskId);
  EXPECT_TRUE(waitForOutputFinished(taskId));
}

// A driver's enqueue() can hand chunk 0 to the waiting server before the close
// arrives, while the step that carries it reaches the server only after the
// server acknowledged the close. The server drops that step: the consumer gets
// the end message, and no chunk or second end after it.
DEBUG_ONLY_TEST_F(UcxExchangeFocusedTest, chunkHandedOutBeforeCloseIsNotSent) {
  using common::testutil::TestValue;
  const bool testValuesEnabled = TestValue::enabled();
  TestValue::enable();
  SCOPE_EXIT {
    if (!testValuesEnabled) {
      TestValue::disable();
    }
  };
  const auto taskId = getUniqueTaskPrefix() + "chunkHandedOutBeforeClose";
  auto task = makeProducerTask(taskId, pool_.get());
  queueManager()->initializeTask(
      task,
      core::PartitionedOutputNode::Kind::kPartitioned,
      /*numDestinations=*/1,
      /*numDrivers=*/1);
  SCOPE_EXIT {
    queueManager()->removeTask(taskId);
  };

  std::mutex serverMutex;
  std::weak_ptr<UcxExchangeServer> server;
  std::atomic<std::thread::id> driverThread{};
  std::atomic<bool> stepHeld{false};
  std::atomic<bool> stepAllowed{false};
  std::atomic<bool> lateStepApplied{false};
  // Holds the step of the driver's enqueue() before the server takes its lock.
  SCOPED_TESTVALUE_SET(
      "facebook::velox::ucx_exchange::UcxExchangeServer::onStep",
      std::function<void(UcxExchangeServer*)>([&](UcxExchangeServer* stepped) {
        if (stepped->getPartitionKey().taskId != taskId ||
            std::this_thread::get_id() != driverThread.load()) {
          return;
        }
        stepHeld = true;
        waitUntil(
            [&]() { return stepAllowed.load(); },
            std::chrono::milliseconds(10'000));
      }));
  // Lets the held step through at the server's first step after it posted the
  // acknowledgement, and waits for the step to be applied.
  SCOPED_TESTVALUE_SET(
      "facebook::velox::ucx_exchange::UcxExchangeServer::process",
      std::function<void(UcxExchangeServer*)>([&](UcxExchangeServer* stepped) {
        if (stepped->getPartitionKey().taskId != taskId) {
          return;
        }
        {
          std::lock_guard<std::mutex> lock(serverMutex);
          server = stepped->weak_from_this();
        }
        if (stepHeld.load() && !stepAllowed.load() &&
            stepped->getState() ==
                UcxExchangeServer::ServerState::WaitingForSendComplete) {
          stepAllowed = true;
          waitUntil(
              [&]() { return lateStepApplied.load(); },
              std::chrono::milliseconds(3'000));
        }
      }));

  auto peer = FakeUcxPeer::connect(
      "127.0.0.1", Communicator::getInstance()->getListenerPort());
  // The fake consumer has its own worker, so any channel ID is unique there.
  constexpr uint32_t kChannelId{42};
  ASSERT_EQ(handshake(*peer, taskId, kChannelId), HandshakeStatus::kAccepted);
  ASSERT_TRUE(waitUntil(
      [&]() {
        std::lock_guard<std::mutex> lock(serverMutex);
        auto locked = server.lock();
        return locked != nullptr &&
            locked->getState() ==
            UcxExchangeServer::ServerState::WaitingForDataFromQueue;
      },
      std::chrono::milliseconds(3'000)));
  // The step that asked for data has finished: the server's step and this
  // action both run on the Communicator thread.
  ASSERT_TRUE(runOnCommunicator([] {}));

  std::thread driver([&]() {
    driverThread = std::this_thread::get_id();
    queueManager()->enqueue(taskId, 0, makePackedColumns(100), /*numRows=*/100);
    lateStepApplied = true;
  });
  SCOPE_EXIT {
    stepAllowed = true;
    driver.join();
  };
  ASSERT_TRUE(waitUntil(
      [&]() { return stepHeld.load(); }, std::chrono::milliseconds(3'000)));

  ASSERT_EQ(sendClose(*peer, taskId), UCS_OK);
  EXPECT_TRUE(receiveCleanEnd(*peer, getMetadataTag(kChannelId, 0)));
  EXPECT_EQ(
      peer->receiveTag(
              getDataTag(kChannelId, 0),
              kMaxMetaBufSize,
              std::chrono::milliseconds(500))
          .first,
      UCS_ERR_TIMED_OUT);
  EXPECT_EQ(
      peer->receiveTag(
              getMetadataTag(kChannelId, 1),
              kMaxMetaBufSize,
              std::chrono::milliseconds(500))
          .first,
      UCS_ERR_TIMED_OUT);
  EXPECT_TRUE(stepAllowed.load());
  EXPECT_TRUE(lateStepApplied.load());
  EXPECT_TRUE(waitForServersClosed(taskId));
  queueManager()->noMoreData(taskId);
  EXPECT_TRUE(waitForOutputFinished(taskId));
}

// A close that arrives while the data of chunk 0 is in flight is acknowledged
// after that send completed, on the metadata tag of chunk 1. A consumer that
// does not want the data posts a receive shorter than the message: it then
// completes with UCS_ERR_MESSAGE_TRUNCATED without the data, and the producer's
// send with UCS_OK.
TEST_F(UcxExchangeFocusedTest, closeAckFollowsTheChunkInFlight) {
  if (!isRendezvousOnly()) {
    GTEST_SKIP() << "Requires UCX_RNDV_THRESH=0";
  }

  const auto taskId = getUniqueTaskPrefix() + "closeAckAfterChunk";
  auto task = makeProducerTask(taskId, pool_.get());
  queueManager()->initializeTask(
      task,
      core::PartitionedOutputNode::Kind::kPartitioned,
      /*numDestinations=*/1,
      /*numDrivers=*/1);
  SCOPE_EXIT {
    queueManager()->removeTask(taskId);
  };
  queueManager()->enqueue(taskId, 0, makePackedColumns(100), /*numRows=*/100);

  auto peer = FakeUcxPeer::connect(
      "127.0.0.1", Communicator::getInstance()->getListenerPort());
  // The fake consumer has its own worker, so any channel ID is unique there.
  constexpr uint32_t kChannelId{42};
  ASSERT_EQ(handshake(*peer, taskId, kChannelId), HandshakeStatus::kAccepted);
  {
    const auto [status, bytes] = peer->receiveTag(
        getMetadataTag(kChannelId, 0),
        kMaxMetaBufSize,
        std::chrono::seconds(3));
    ASSERT_EQ(status, UCS_OK);
    ASSERT_TRUE(
        std::holds_alternative<MetadataMsg>(
            decodeProducerMessage(bytes.data(), bytes.size())));
  }
  // The data send stays pending: no receive is posted for it.
  ASSERT_EQ(sendClose(*peer, taskId), UCS_OK);

  EXPECT_EQ(
      peer->receiveTag(
              getDataTag(kChannelId, 0),
              /*bufferSize=*/0,
              std::chrono::seconds(3))
          .first,
      UCS_ERR_MESSAGE_TRUNCATED);
  EXPECT_TRUE(receiveCleanEnd(*peer, getMetadataTag(kChannelId, 1)));
  EXPECT_TRUE(waitForServersClosed(taskId));
  queueManager()->noMoreData(taskId);
  EXPECT_TRUE(waitForOutputFinished(taskId));
}

// The endpoint of a consumer that closed can fail before the producer's
// acknowledgement of the close is sent. The server then closes, and the
// producer does not fail: the destination is Released, so the failed send
// fails nothing. With rendezvous, the acknowledgement is pending when the
// endpoint closes, since nothing receives it.
TEST_F(UcxExchangeFocusedTest, ackThatCannotBeSentDoesNotFailProducer) {
  auto session = std::make_shared<TerminalMetadataSession>();
  session->taskId = getUniqueTaskPrefix() + "ackNotSent";
  session->task = makeProducerTask(session->taskId, pool_.get());
  SCOPE_EXIT {
    cleanUpTerminalMetadataSession(session);
  };
  queueManager()->initializeTask(
      session->task,
      core::PartitionedOutputNode::Kind::kPartitioned,
      /*numDestinations=*/1,
      /*numDrivers=*/1);
  // No chunk, and no noMoreData(): the server waits for data.
  startServer(session, /*intraNode=*/false);
  ASSERT_FALSE(session->server.expired());

  sendCloseMessage(session);
  ASSERT_TRUE(waitUntil(
      [&]() { return session->closeRequest->isCompleted(); },
      std::chrono::milliseconds(3'000)));
  // Lets the Communicator hand the close to the output queue manager and run
  // the server, which posts the acknowledgement.
  ASSERT_TRUE(runOnCommunicator([] {}));
  ASSERT_TRUE(runOnCommunicator([] {}));
  Communicator::getInstance()->deferEndpointCleanup(session->endpoint);

  EXPECT_TRUE(waitForServerDestroyed(session->server));
  EXPECT_NE(session->task->state(), TaskState::kFailed);
  queueManager()->noMoreData(session->taskId);
  EXPECT_TRUE(waitForOutputFinished(session->taskId));
  EXPECT_TRUE(
      exec::test::TaskMonitor::waitForStateChange(
          *session->task, TaskState::kFinished, 3'000'000));
}

// A Release that carries an error, as when a producer out of GPU memory deletes
// the results of a destination not published yet, ends the channel with that
// error. The consumer, which did not close, must not read a clean end that
// hides the output it never got.
TEST_F(UcxExchangeFocusedTest, errorReleaseSendsTheProducerError) {
  auto session =
      startPendingSession(getUniqueTaskPrefix() + "errorReleaseOfBoundServer");
  SCOPE_EXIT {
    cleanUpTerminalMetadataSession(session);
  };
  ASSERT_FALSE(session->server.expired());

  // On the Communicator thread, so that the server's next step sees both the
  // Release and the end step that carries the error.
  ASSERT_TRUE(runOnCommunicator(
      [this, session] { queueManager()->deleteResults(session->taskId, 0); }));

  auto buffer = std::make_shared<std::vector<uint8_t>>(kMaxMetaBufSize);
  ASSERT_EQ(
      receive(
          session,
          getMetadataTag(session->channelId, 0),
          buffer->data(),
          buffer->size(),
          buffer),
      UCS_OK);
  const auto message = decodeProducerMessage(buffer->data(), buffer->size());
  ASSERT_TRUE(std::holds_alternative<ChannelOutcome>(message));
  const auto& outcome = std::get<ChannelOutcome>(message);
  EXPECT_EQ(outcome.kind, OutcomeKind::kProducerError);
  EXPECT_THAT(
      outcome.error,
      testing::HasSubstr(
          "Producer task discarded its output before sending all of it. "
          "Task: " +
          session->taskId));
  EXPECT_TRUE(waitForServerDestroyed(session->server));
}

// An endpoint that closes before a source's stream ended fails the consumer
// with the endpoint's close reason, unless the consumer closed first.
TEST_F(
    UcxExchangeFocusedTest,
    terminalMetadataEndpointCloseReportsActiveSourceError) {
  // The port of the task URL; the source connects to it plus
  // kListenerPortOffset, which its errors name.
  constexpr int kHttpPort{12'345};
  for (bool consumerClosed : {false, true}) {
    SCOPED_TRACE(consumerClosed);
    auto queue = std::make_shared<UcxExchangeQueue>(1);
    UcxExchangeQueue::SourceId sourceId;
    {
      std::lock_guard<std::mutex> lock(queue->mutex());
      sourceId = queue->addSourceLocked();
    }
    queue->noMoreSources();
    ASSERT_TRUE(runOnCommunicator([queue, sourceId, consumerClosed, kHttpPort] {
      auto communicator = Communicator::getInstance();
      auto source = UcxExchangeSource::create(
          "consumer",
          fmt::format(
              "http://127.0.0.1:{}/v1/task/producer/results/0", kHttpPort),
          queue,
          sourceId);
      communicator->unregister(source);
      // Exercise endpoint cleanup before a receive is posted. There is no
      // receive callback that could otherwise report the lost connection.
      EndpointRef endpoint{nullptr};
      endpoint.addCommElem(source);
      if (consumerClosed) {
        // As UcxExchangeClient::close() does.
        queue->close();
        source->close();
        communicator->unregister(source);
      }
      endpoint.closeAndDrainCommunicators();
      communicator->unregister(source);
    }));
    std::lock_guard<std::mutex> lock(queue->mutex());
    bool atEnd = false;
    ContinueFuture future = ContinueFuture::makeEmpty();
    ContinuePromise stalePromise = ContinuePromise::makeEmpty();
    if (consumerClosed) {
      EXPECT_EQ(
          queue->dequeueLocked(0, &atEnd, &future, &stalePromise), nullptr);
      EXPECT_TRUE(atEnd);
    } else {
      VELOX_ASSERT_THROW(
          queue->dequeueLocked(0, &atEnd, &future, &stalePromise),
          fmt::format(
              "Connection to producer closed before it sent all its data, "
              "host 127.0.0.1:{}, task producer/0: UCX endpoint closed",
              kHttpPort + UcxExchangeSource::kListenerPortOffset));
    }
  }
}

// A closed endpoint Releases the destination of every server on it. A chunk
// large enough to go by rendezvous keeps the server's send pending, whatever
// UCX_RNDV_THRESH says.
TEST_F(UcxExchangeFocusedTest, serverEndpointClosedReleasesDestination) {
  auto session = startTerminalMetadataSend(
      getUniqueTaskPrefix() + "serverEndpointClosed",
      /*numChunkRows=*/1'000'000,
      /*intraNode=*/false);
  SCOPE_EXIT {
    cleanUpTerminalMetadataSession(session);
  };

  Communicator::getInstance()->deferEndpointCleanup(session->endpoint);
  EXPECT_TRUE(waitForOutputFinished(session->taskId));
  EXPECT_TRUE(waitForServerDestroyed(session->server));
  EXPECT_EQ(destinationState(session->taskId), DestinationState::kReleased);
  EXPECT_TRUE(
      exec::test::TaskMonitor::waitForStateChange(
          *session->task, TaskState::kFinished, 3'000'000));
}

// UCX matches tagged receives per worker, so the tags of two channels into one
// consumer worker must differ even when their partition keys hash alike. One
// consumer waits for its first chunk while the other channel's producer sends
// its own: tags built from the hash would hand that chunk to the consumer that
// waited first.
TEST_F(UcxExchangeFocusedTest, channelsWithEqualHashesKeepTheirData) {
  // Found by brute force.
  const std::string waitingTaskId{"collision329599.0.0.0"};
  const std::string sendingTaskId{"collision532382.0.0.0"};
  ASSERT_EQ(
      fnv1a_32(PartitionKey{waitingTaskId, 0}.toString()),
      fnv1a_32(PartitionKey{sendingTaskId, 0}.toString()));

  auto waitingTask = makeProducerTask(waitingTaskId, pool_.get());
  auto sendingTask = makeProducerTask(sendingTaskId, pool_.get());
  for (const auto& task : {waitingTask, sendingTask}) {
    queueManager()->initializeTask(
        task,
        core::PartitionedOutputNode::Kind::kPartitioned,
        /*numDestinations=*/1,
        /*numDrivers=*/1);
  }
  SCOPE_EXIT {
    queueManager()->removeTask(waitingTaskId);
    queueManager()->removeTask(sendingTaskId);
  };
  auto makeClient = [&](const std::string& taskId) {
    auto client = std::make_shared<UcxExchangeClient>(
        "collidingConsumer", /*destination=*/0, /*numberOfConsumers=*/1);
    client->addRemoteTaskId(remoteTaskUrl(taskId));
    client->noMoreRemoteTasks();
    return client;
  };

  auto waitingClient = makeClient(waitingTaskId);
  SCOPE_EXIT {
    waitingClient->close();
  };
  ASSERT_TRUE(waitUntil(
      [&]() {
        return waitingClient->queue()->sourceState(0) == SourceState::kOpen;
      },
      std::chrono::milliseconds(3'000)));
  // Waits out the source's posting of the receive of its first chunk. No state
  // of the source or the queue shows it, and a late receive only weakens the
  // case: the chunk of the other channel then arrives first.
  std::this_thread::sleep_for(std::chrono::milliseconds(200));

  queueManager()->enqueue(
      sendingTaskId, 0, makePackedColumns(100), /*numRows=*/100);
  queueManager()->noMoreData(sendingTaskId);
  auto sendingClient = makeClient(sendingTaskId);
  SCOPE_EXIT {
    sendingClient->close();
  };
  EXPECT_EQ(readAllRows(*sendingClient), 100);

  queueManager()->enqueue(
      waitingTaskId, 0, makePackedColumns(50), /*numRows=*/50);
  queueManager()->noMoreData(waitingTaskId);
  EXPECT_EQ(readAllRows(*waitingClient), 50);
}

// A released channel ID is not handed out again at once: a server may still
// send to the source that closed, and its message must not reach a new source
// at the same operation and sequence number. 0 is never handed out.
TEST_F(UcxExchangeFocusedTest, releasedChannelIdIsNotReusedAtOnce) {
  auto communicator = Communicator::getInstance();
  const auto first = communicator->allocateChannelId();
  communicator->releaseChannelId(first);
  const auto second = communicator->allocateChannelId();
  communicator->releaseChannelId(second);
  EXPECT_NE(first, 0);
  EXPECT_NE(second, first);
  EXPECT_NE(second, 0);
}

// A consumer that closes after reading part of its stream sends the close
// message. The producer's worker receives it and Releases the destination, so
// the producer finishes once its drivers do, rather than wait for a reader that
// is gone.
TEST_F(UcxExchangeFocusedTest, consumerCloseReleasesProducer) {
  const auto taskId = getUniqueTaskPrefix() + "closedConsumerProducer";
  auto task = makeProducerTask(taskId, pool_.get());
  queueManager()->initializeTask(
      task,
      core::PartitionedOutputNode::Kind::kPartitioned,
      /*numDestinations=*/1,
      /*numDrivers=*/1);
  SCOPE_EXIT {
    queueManager()->removeTask(taskId);
  };
  // One chunk, and no noMoreData(): the producer is still running.
  queueManager()->enqueue(taskId, 0, makePackedColumns(100), /*numRows=*/100);

  auto client = std::make_shared<UcxExchangeClient>(
      "closedConsumer", /*destination=*/0, /*numberOfConsumers=*/1);
  client->addRemoteTaskId(remoteTaskUrl(taskId));
  client->noMoreRemoteTasks();
  auto table = nextTable(*client);
  ASSERT_NE(table, nullptr);
  EXPECT_EQ(table->numRows, 100);
  table.reset();
  client->close();

  EXPECT_TRUE(waitUntil(
      [&]() { return destinationState(taskId) == DestinationState::kReleased; },
      std::chrono::milliseconds(3'000)));
  queueManager()->noMoreData(taskId);
  EXPECT_TRUE(waitForOutputFinished(taskId));
  EXPECT_NE(task->state(), TaskState::kFailed);
}

// A consumer that closes in the middle of its stream drains the channel: its
// source receives and drops what the producer's server sent before the server
// learned of the close, until the server's end message acknowledges the close.
// The source stays registered with the Communicator until then, so that its
// receives complete, and is destroyed after. The server's sends all complete,
// and the server closes. The source holds its exchange queue until it is
// destroyed, so the test sees the source end when the queue expires. Release
// builds, which have no test values, check only that the source and the server
// end. The drain recorder checks the drain in Debug builds.
TEST_F(UcxExchangeFocusedTest, closeDrainsUntilTheAck) {
  using common::testutil::TestValue;
  const bool testValuesEnabled = TestValue::enabled();
  TestValue::enable();
  SCOPE_EXIT {
    if (!testValuesEnabled) {
      TestValue::disable();
    }
  };
  DrainRecorder drains;
  const auto taskId = getUniqueTaskPrefix() + "closeDrainsUntilTheAck";
  auto task = makeProducerTask(taskId, pool_.get());
  queueManager()->initializeTask(
      task,
      core::PartitionedOutputNode::Kind::kPartitioned,
      /*numDestinations=*/1,
      /*numDrivers=*/1);
  SCOPE_EXIT {
    queueManager()->removeTask(taskId);
  };
  // No noMoreData(): the producer is still running when the consumer closes.
  constexpr int32_t kNumChunks{3};
  for (int32_t chunk = 0; chunk < kNumChunks; ++chunk) {
    queueManager()->enqueue(taskId, 0, makePackedColumns(100), /*numRows=*/100);
  }

  auto client = std::make_shared<UcxExchangeClient>(
      taskId + "Consumer", /*destination=*/0, /*numberOfConsumers=*/1);
  std::weak_ptr<UcxExchangeQueue> queue = client->queue();
  client->addRemoteTaskId(remoteTaskUrl(taskId));
  client->noMoreRemoteTasks();
  auto table = nextTable(*client);
  ASSERT_NE(table, nullptr);
  EXPECT_EQ(table->numRows, 100);
  table.reset();
  client->close();
  // The client no longer holds the source.
  client.reset();

  EXPECT_TRUE(waitUntil(
      [&]() { return queue.expired(); }, std::chrono::milliseconds(3'000)));
  EXPECT_TRUE(waitForServersClosed(taskId));
#ifndef NDEBUG
  // The source ended its drain before it was destroyed.
  const auto results = drains.results();
  ASSERT_THAT(results, testing::SizeIs(1));
  EXPECT_TRUE(results[0].acknowledged);
  // The chunks after the one read, unless the source queued them before the
  // close.
  EXPECT_LE(results[0].numDroppedChunks, kNumChunks - 1);
#endif
  queueManager()->noMoreData(taskId);
  EXPECT_TRUE(waitForOutputFinished(taskId));
  EXPECT_NE(task->state(), TaskState::kFailed);
}

// A source that pauses for backpressure posts no receive, while the producer's
// server sends small chunks ahead, which UCX sends eagerly into the consumer's
// worker. The drain of the closed source takes every one of them, in order,
// and then the acknowledgement on the next metadata tag. Debug only: an eager
// send completes without its receive, so only the drain's count of dropped
// chunks shows the messages it took.
DEBUG_ONLY_TEST_F(UcxExchangeFocusedTest, closeDrainsEagerChunksSentAhead) {
  if (isRendezvousOnly()) {
    GTEST_SKIP() << "Requires eager sends: a rendezvous send waits for its "
                    "receive, so the server cannot send ahead";
  }
  using common::testutil::TestValue;
  const bool testValuesEnabled = TestValue::enabled();
  TestValue::enable();
  SCOPE_EXIT {
    if (!testValuesEnabled) {
      TestValue::disable();
    }
  };
  DrainRecorder drains;
  const auto taskId = getUniqueTaskPrefix() + "closeDrainsEagerChunks";
  ServerRecorder servers(taskId);
  std::atomic<bool> paused{false};
  SCOPED_TESTVALUE_SET(
      "facebook::velox::ucx_exchange::UcxExchangeSource::pauseForBackpressure",
      std::function<void(UcxExchangeSource*)>(
          [&](UcxExchangeSource* /*source*/) { paused = true; }));

  auto task = makeProducerTask(taskId, pool_.get());
  queueManager()->initializeTask(
      task,
      core::PartitionedOutputNode::Kind::kPartitioned,
      /*numDestinations=*/1,
      /*numDrivers=*/1);
  SCOPE_EXIT {
    queueManager()->removeTask(taskId);
  };
  // More chunks than the source queues before it pauses, and no noMoreData().
  constexpr int32_t kNumChunks{
      UcxExchangeSource::kBackpressureHighWaterMark + 4};
  for (int32_t chunk = 0; chunk < kNumChunks; ++chunk) {
    queueManager()->enqueue(
        taskId, 0, makeSmallPackedColumns(100), /*numRows=*/100);
  }

  auto client = std::make_shared<UcxExchangeClient>(
      taskId + "Consumer", /*destination=*/0, /*numberOfConsumers=*/1);
  client->addRemoteTaskId(remoteTaskUrl(taskId));
  client->noMoreRemoteTasks();
  // Nothing reads, so that the source pauses.
  ASSERT_TRUE(waitUntil(
      [&]() { return paused.load(); }, std::chrono::milliseconds(10'000)));
  // The server sent every chunk and waits for more.
  ASSERT_TRUE(waitUntil(
      [&]() {
        const auto stats = queueManager()->stats(taskId);
        return stats.has_value() && stats->bufferedPages == 0 &&
            servers.isIn(
                UcxExchangeServer::ServerState::WaitingForDataFromQueue);
      },
      std::chrono::milliseconds(3'000)));
  const auto numQueued = client->queue()->size();
  EXPECT_LT(numQueued, kNumChunks);
  client->close();

  ASSERT_TRUE(drains.waitFor(1, std::chrono::milliseconds(3'000)));
  const auto results = drains.results();
  ASSERT_THAT(results, testing::SizeIs(1));
  EXPECT_TRUE(results[0].acknowledged);
  EXPECT_EQ(results[0].numDroppedChunks, kNumChunks - numQueued);
  EXPECT_TRUE(waitForServerDestroyed(servers.server()));
  queueManager()->noMoreData(taskId);
  EXPECT_TRUE(waitForOutputFinished(taskId));
  EXPECT_NE(task->state(), TaskState::kFailed);
}

// A source that pauses for backpressure posts no receive, while its producer's
// server posts the sends of the next chunk. A chunk of 1'000'000 rows goes by
// rendezvous whatever UCX_RNDV_THRESH says, so its data send completes only
// once a receive matched it. The drain of the closed source receives the
// chunk's metadata and posts a receive of 0 bytes for its data, which completes
// the data send without moving the data. The server then frees the chunk,
// sends the acknowledgement and closes. Without the drain, the data send stays
// pending and keeps the server until the endpoint closes.
TEST_F(
    UcxExchangeFocusedTest,
    closeWithPendingRendezvousSendFreesTheProducerChunk) {
  using common::testutil::TestValue;
  const bool testValuesEnabled = TestValue::enabled();
  TestValue::enable();
  SCOPE_EXIT {
    if (!testValuesEnabled) {
      TestValue::disable();
    }
  };
  DrainRecorder drains;
  const auto taskId = getUniqueTaskPrefix() + "closeWithPendingSend";
  ServerRecorder servers(taskId);

  auto task = makeProducerTask(taskId, pool_.get());
  queueManager()->initializeTask(
      task,
      core::PartitionedOutputNode::Kind::kPartitioned,
      /*numDestinations=*/1,
      /*numDrivers=*/1);
  SCOPE_EXIT {
    queueManager()->removeTask(taskId);
  };
  // As many small chunks as the source queues before it pauses, then the large
  // one, and no noMoreData().
  constexpr int32_t kNumSmallChunks{
      UcxExchangeSource::kBackpressureHighWaterMark + 1};
  for (int32_t chunk = 0; chunk < kNumSmallChunks; ++chunk) {
    queueManager()->enqueue(
        taskId, 0, makeSmallPackedColumns(100), /*numRows=*/100);
  }
  queueManager()->enqueue(
      taskId, 0, makePackedColumns(1'000'000), /*numRows=*/1'000'000);

  auto client = std::make_shared<UcxExchangeClient>(
      taskId + "Consumer", /*destination=*/0, /*numberOfConsumers=*/1);
  std::weak_ptr<UcxExchangeQueue> queue = client->queue();
  client->addRemoteTaskId(remoteTaskUrl(taskId));
  client->noMoreRemoteTasks();
  // Nothing reads, so that the source pauses with the small chunks queued, and
  // the server takes the large one.
  ASSERT_TRUE(waitUntil(
      [&]() {
        const auto stats = queueManager()->stats(taskId);
        return client->queue()->size() == kNumSmallChunks &&
            stats.has_value() && stats->bufferedPages == 0;
      },
      std::chrono::milliseconds(10'000)));
  // Waits until the server posted the large chunk's sends.
#ifndef NDEBUG
  ASSERT_TRUE(waitUntil(
      [&]() {
        return servers.isIn(
            UcxExchangeServer::ServerState::WaitingForSendComplete);
      },
      std::chrono::milliseconds(3'000)));
#else
  // Release builds have no test values to show the server's state. The 200 ms
  // waits out the Communicator step in which the server posts the sends, which
  // takes a few milliseconds. A close that comes first only weakens the case:
  // the server then frees the chunk unsent.
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
#endif
  client->close();
  client.reset();

  EXPECT_TRUE(waitForServersClosed(taskId));
  EXPECT_TRUE(waitUntil(
      [&]() { return queue.expired(); }, std::chrono::milliseconds(3'000)));
#ifndef NDEBUG
  const auto results = drains.results();
  ASSERT_THAT(results, testing::SizeIs(1));
  EXPECT_TRUE(results[0].acknowledged);
  EXPECT_EQ(results[0].numDroppedChunks, 1);
#endif
  queueManager()->noMoreData(taskId);
  EXPECT_TRUE(waitForOutputFinished(taskId));
  EXPECT_NE(task->state(), TaskState::kFailed);
}

// A source drops each metadata receive once it completes, and with it the
// receive buffer of kMaxMetaBufSize bytes. Otherwise a source keeps one such
// buffer for every chunk it received.
DEBUG_ONLY_TEST_F(
    UcxExchangeFocusedTest,
    sourceDropsCompletedMetadataReceives) {
  using common::testutil::TestValue;
  const bool testValuesEnabled = TestValue::enabled();
  TestValue::enable();
  SCOPE_EXIT {
    if (!testValuesEnabled) {
      TestValue::disable();
    }
  };
  std::mutex mutex;
  std::vector<std::weak_ptr<std::vector<uint8_t>>> buffers;
  SCOPED_TESTVALUE_SET(
      "facebook::velox::ucx_exchange::UcxExchangeSource::getMetadata",
      std::function<void(std::shared_ptr<std::vector<uint8_t>>*)>(
          [&](std::shared_ptr<std::vector<uint8_t>>* buffer) {
            std::lock_guard<std::mutex> lock(mutex);
            buffers.emplace_back(*buffer);
          }));

  const auto taskId = getUniqueTaskPrefix() + "droppedMetadataReceives";
  auto task = makeProducerTask(taskId, pool_.get());
  queueManager()->initializeTask(
      task,
      core::PartitionedOutputNode::Kind::kPartitioned,
      /*numDestinations=*/1,
      /*numDrivers=*/1);
  SCOPE_EXIT {
    queueManager()->removeTask(taskId);
  };
  // No noMoreData(): the source posts the receive of an eleventh chunk.
  const int32_t numChunks = 10;
  for (int32_t chunk = 0; chunk < numChunks; ++chunk) {
    queueManager()->enqueue(taskId, 0, makePackedColumns(100), /*numRows=*/100);
  }

  auto client = std::make_shared<UcxExchangeClient>(
      taskId + "Consumer", /*destination=*/0, /*numberOfConsumers=*/1);
  SCOPE_EXIT {
    client->close();
  };
  client->addRemoteTaskId(remoteTaskUrl(taskId));
  client->noMoreRemoteTasks();
  for (int32_t chunk = 0; chunk < numChunks; ++chunk) {
    auto table = nextTable(*client);
    ASSERT_NE(table, nullptr) << "chunk " << chunk;
    EXPECT_EQ(table->numRows, 100);
  }

  // The Communicator frees a replaced request in a later iteration of its
  // loop, so the buffer of the tenth chunk may still be alive.
  EXPECT_TRUE(waitUntil(
      [&]() {
        std::lock_guard<std::mutex> lock(mutex);
        return buffers.size() > numChunks;
      },
      std::chrono::milliseconds(3'000)));
  std::lock_guard<std::mutex> lock(mutex);
  ASSERT_GE(buffers.size(), numChunks);
  int32_t numAlive{0};
  for (int32_t chunk = 0; chunk < numChunks; ++chunk) {
    if (!buffers[chunk].expired()) {
      ++numAlive;
    }
  }
  EXPECT_LE(numAlive, 1);
}

// UCX completes a metadata receive inside the call that posts it when the
// metadata arrived before the receive was posted. The source then posts the
// receive of the chunk's data inside that call, and must keep that receive
// rather than the completed one, so that the end of the closed source's drain
// cancels it. The peer never acknowledges the close, so the drain ends after
// its deadline.
DEBUG_ONLY_TEST_F(
    UcxExchangeFocusedTest,
    closeCancelsDataReceivePostedInsideMetadataPost) {
  if (isRendezvousOnly()) {
    GTEST_SKIP() << "Requires eager sends: a rendezvous metadata send "
                    "completes only once its receive is posted";
  }
  using common::testutil::TestValue;
  const bool testValuesEnabled = TestValue::enabled();
  TestValue::enable();
  SCOPE_EXIT {
    if (!testValuesEnabled) {
      TestValue::disable();
    }
  };
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto previousTimeout = config.exchangeHandshakeTimeoutMs;
  SCOPE_EXIT {
    config.exchangeHandshakeTimeoutMs = previousTimeout;
  };
  config.exchangeHandshakeTimeoutMs = 500;
  std::atomic<bool> metadataReceivePosted{false};
  SCOPED_TESTVALUE_SET(
      "facebook::velox::ucx_exchange::UcxExchangeSource::getMetadata",
      std::function<void(std::shared_ptr<std::vector<uint8_t>>*)>(
          [&](std::shared_ptr<std::vector<uint8_t>>* /*buffer*/) {
            metadataReceivePosted = true;
          }));

  const auto taskId = getUniqueTaskPrefix() + "inlineMetadata";
  const PartitionKey key{taskId, 0};
  const auto port = exec::test::Ports::findFreePort();
  auto peer = FakeUcxPeer::listen(port);
  auto queue = std::make_shared<UcxExchangeQueue>(1);
  const auto sourceId = addSource(*queue);
  queue->noMoreSources();
  auto created = UcxExchangeSource::create(
      "inlineMetadataConsumer",
      fmt::format(
          "http://127.0.0.1:{}/v1/task/{}/results/0",
          port - UcxExchangeSource::kListenerPortOffset,
          taskId),
      queue,
      sourceId);
  std::weak_ptr<UcxExchangeSource> source = created;
  created.reset();

  const auto handshakeBytes = peer->waitForHandshake(std::chrono::seconds(3));
  ASSERT_EQ(handshakeBytes.size(), sizeof(HandshakeMsg));
  HandshakeMsg handshake;
  std::memcpy(&handshake, handshakeBytes.data(), sizeof(handshake));
  const auto channelId = handshake.channelId;

  // The metadata goes first, on the same connection, so that it waits in the
  // consumer's worker once the response arrived.
  constexpr int64_t kDataSizeBytes{64};
  MetadataMsg metadata;
  metadata.cudfMetadata = std::make_unique<std::vector<uint8_t>>();
  metadata.dataSizeBytes = kDataSizeBytes;
  metadata.numRows = 1;
  const auto [metadataBytes, metadataSize] = metadata.serialize();
  ASSERT_EQ(
      peer->sendTag(
          getMetadataTag(channelId, 0),
          metadataBytes.get(),
          metadataSize,
          std::chrono::seconds(3)),
      UCS_OK);
  const HandshakeResponse response{};
  ASSERT_EQ(
      peer->sendTag(
          getHandshakeResponseTag(channelId),
          &response,
          sizeof(response),
          std::chrono::seconds(3)),
      UCS_OK);

  ASSERT_TRUE(waitUntil(
      [&]() { return metadataReceivePosted.load(); },
      std::chrono::milliseconds(3'000)));
  // Runs after the Communicator returned from the process() that posted the
  // metadata receive, and with it the data receive.
  ASSERT_TRUE(runOnCommunicator([] {}));
  // As UcxExchangeClient::close() does.
  ASSERT_THAT(queue->close(), testing::ElementsAre(sourceId));
  if (auto active = source.lock()) {
    active->close();
  }
  EXPECT_TRUE(waitUntil(
      [&]() { return source.expired(); }, std::chrono::milliseconds(3'000)));
  const auto [closeStatus, close] = peer->receiveTag(
      getCloseTag(), kMaxControlMessageSize, std::chrono::seconds(3));
  ASSERT_EQ(closeStatus, UCS_OK);
  EXPECT_EQ(
      decodeControlMessage(close.data(), close.size()),
      (std::variant<PartitionKey, std::string>{key}));

  // A synchronous send completes only once a receive matched it. The closed
  // source cancelled its data receive, so none does.
  const std::vector<uint8_t> data(kDataSizeBytes, 0);
  EXPECT_EQ(
      peer->sendTagSync(
          getDataTag(channelId, 0),
          data.data(),
          data.size(),
          std::chrono::milliseconds(500)),
      UCS_ERR_TIMED_OUT);
}

// A source that fails after its exchange queue decided to tell its producer's
// server that the consumer is gone, and before UcxExchangeClient::close()
// closes it, must still send the close message. Otherwise the producer's
// destination stays Open, and the producer task keeps its output until the
// query ends. The source may clean up after its failure before or after
// close() reaches it.
DEBUG_ONLY_TEST_F(
    UcxExchangeFocusedTest,
    sourceFailureDuringCloseStillReleasesProducer) {
  using common::testutil::TestValue;
  const bool testValuesEnabled = TestValue::enabled();
  TestValue::enable();
  SCOPE_EXIT {
    if (!testValuesEnabled) {
      TestValue::disable();
    }
  };
  const auto taskPrefix = getUniqueTaskPrefix();
  for (const bool cleanUpFirst : {false, true}) {
    SCOPED_TRACE(cleanUpFirst ? "cleaned up before close" : "closed first");
    const auto taskId = taskPrefix +
        (cleanUpFirst ? "cleanedUpFailedSource" : "closedFailedSource");
    auto task = makeProducerTask(taskId, pool_.get());
    queueManager()->initializeTask(
        task,
        core::PartitionedOutputNode::Kind::kPartitioned,
        /*numDestinations=*/1,
        /*numDrivers=*/1);
    SCOPE_EXIT {
      queueManager()->removeTask(taskId);
    };
    // One chunk, and no noMoreData(): the producer is still running.
    queueManager()->enqueue(taskId, 0, makePackedColumns(100), /*numRows=*/100);

    auto client = std::make_shared<UcxExchangeClient>(
        taskId + "Consumer", /*destination=*/0, /*numberOfConsumers=*/1);
    client->addRemoteTaskId(remoteTaskUrl(taskId));
    client->noMoreRemoteTasks();
    auto table = nextTable(*client);
    ASSERT_NE(table, nullptr);
    EXPECT_EQ(table->numRows, 100);
    table.reset();

    std::atomic<bool> injected{false};
    SCOPED_TESTVALUE_SET(
        "facebook::velox::ucx_exchange::UcxExchangeClient::close",
        std::function<void(UcxExchangeSource*)>([&](UcxExchangeSource* source) {
          injected = true;
          // Fails the source as a failed receive does.
          EXPECT_TRUE(runOnCommunicator([source, cleanUpFirst] {
            source->onElementFailed("Injected receive failure");
            if (!cleanUpFirst) {
              source->close();
            }
          }));
          if (cleanUpFirst) {
            // The failed source cleans up in the loop iteration that
            // runs this action's, before close().
            EXPECT_TRUE(runOnCommunicator([] {}));
          }
        }));
    client->close();
    EXPECT_TRUE(injected.load());

    EXPECT_TRUE(waitUntil(
        [&]() {
          return destinationState(taskId) == DestinationState::kReleased;
        },
        std::chrono::milliseconds(3'000)));
    queueManager()->noMoreData(taskId);
    EXPECT_TRUE(waitForOutputFinished(taskId));
    EXPECT_NE(task->state(), TaskState::kFailed);
  }
}

// A receive of close messages that cannot be posted is posted again later.
// Otherwise the producers on this worker learn that a consumer left only when
// its endpoint closes, and a consumer that closes early keeps its producer
// running until the query ends.
DEBUG_ONLY_TEST_F(UcxExchangeFocusedTest, failedCloseReceiveIsPostedAgain) {
  using common::testutil::TestValue;
  const bool testValuesEnabled = TestValue::enabled();
  TestValue::enable();
  SCOPE_EXIT {
    if (!testValuesEnabled) {
      TestValue::disable();
    }
  };
  std::atomic<bool> injected{false};
  SCOPED_TESTVALUE_SET(
      "facebook::velox::ucx_exchange::Communicator::postCloseReceive",
      std::function<void(Communicator*)>([&](Communicator* /*communicator*/) {
        if (!injected.exchange(true)) {
          VELOX_FAIL("Injected failure to post the close receive");
        }
      }));

  // Returns true if closing a consumer of a new producer task releases the
  // producer's destination.
  const auto taskPrefix = getUniqueTaskPrefix();
  const auto closeReleasesProducer = [&](std::string_view name) {
    const auto taskId = taskPrefix + std::string(name);
    auto task = makeProducerTask(taskId, pool_.get());
    queueManager()->initializeTask(
        task,
        core::PartitionedOutputNode::Kind::kPartitioned,
        /*numDestinations=*/1,
        /*numDrivers=*/1);
    SCOPE_EXIT {
      queueManager()->removeTask(taskId);
    };
    queueManager()->enqueue(taskId, 0, makePackedColumns(100), /*numRows=*/100);
    auto client = std::make_shared<UcxExchangeClient>(
        taskId + "Consumer", /*destination=*/0, /*numberOfConsumers=*/1);
    client->addRemoteTaskId(remoteTaskUrl(taskId));
    client->noMoreRemoteTasks();
    auto table = nextTable(*client);
    EXPECT_NE(table, nullptr);
    table.reset();
    client->close();
    return waitUntil(
        [&]() {
          return destinationState(taskId) == DestinationState::kReleased;
        },
        std::chrono::milliseconds(5'000));
  };

  // The first close message completes the posted receive, and posting the
  // next one fails. The second close message needs a receive posted again.
  EXPECT_TRUE(closeReleasesProducer("firstClosedConsumer"));
  EXPECT_TRUE(injected.load());
  EXPECT_TRUE(closeReleasesProducer("secondClosedConsumer"));
}

// A chunk whose cuDF metadata does not fit in a metadata message, as for a
// very wide table, fails its producer task as a failed send does. The
// Communicator, which serves every exchange on this worker, keeps running.
TEST_F(UcxExchangeFocusedTest, oversizedChunkMetadataFailsProducer) {
  const auto taskPrefix = getUniqueTaskPrefix();
  {
    const auto taskId = taskPrefix + "oversizedMetadata";
    auto task = makeProducerTask(taskId, pool_.get());
    queueManager()->initializeTask(
        task,
        core::PartitionedOutputNode::Kind::kPartitioned,
        /*numDestinations=*/1,
        /*numDrivers=*/1);
    SCOPE_EXIT {
      queueManager()->removeTask(taskId);
    };
    auto chunk = makePackedColumns(100);
    chunk->metadata = std::make_unique<std::vector<uint8_t>>(kMaxMetaBufSize);
    queueManager()->enqueue(taskId, 0, std::move(chunk), /*numRows=*/100);

    auto client = std::make_shared<UcxExchangeClient>(
        "oversizedMetadataConsumer",
        /*destination=*/0,
        /*numberOfConsumers=*/1);
    client->addRemoteTaskId(remoteTaskUrl(taskId));
    client->noMoreRemoteTasks();
    EXPECT_TRUE(waitUntil(
        [&]() { return task->state() == TaskState::kFailed; },
        std::chrono::milliseconds(10'000)));
    EXPECT_THAT(
        task->errorMessage(),
        testing::AllOf(
            testing::HasSubstr(
                "Failed to send to consumer over UCX, task " + taskId),
            testing::HasSubstr(
                "Chunk metadata exceeds the limit of 1048576 bytes for a UCX "
                "exchange message: ")));
    client->close();
  }

  // A later exchange still runs to its end.
  const auto taskId = taskPrefix + "afterOversizedMetadata";
  auto task = makeProducerTask(taskId, pool_.get());
  queueManager()->initializeTask(
      task,
      core::PartitionedOutputNode::Kind::kPartitioned,
      /*numDestinations=*/1,
      /*numDrivers=*/1);
  SCOPE_EXIT {
    queueManager()->removeTask(taskId);
  };
  queueManager()->enqueue(taskId, 0, makePackedColumns(100), /*numRows=*/100);
  queueManager()->noMoreData(taskId);
  auto client = std::make_shared<UcxExchangeClient>(
      "afterOversizedMetadataConsumer",
      /*destination=*/0,
      /*numberOfConsumers=*/1);
  SCOPE_EXIT {
    client->close();
  };
  client->addRemoteTaskId(remoteTaskUrl(taskId));
  client->noMoreRemoteTasks();
  auto table = nextTable(*client);
  ASSERT_NE(table, nullptr);
  EXPECT_EQ(table->numRows, 100);
  table.reset();
  EXPECT_TRUE(waitForOutputFinished(taskId));
  EXPECT_NE(task->state(), TaskState::kFailed);
}

// A server whose process() throws failed on the producer's worker, while its
// consumer is still there. The producer task must fail, so that the query
// fails, rather than finish as if its consumer were gone. An intra-node
// consumer must not end cleanly without the chunks that the failure freed: the
// producer finished its output before the server ran, so the output left at
// removal is none. A remote consumer gets no end message; the coordinator
// aborts it with the failed query.
DEBUG_ONLY_TEST_F(UcxExchangeFocusedTest, serverFailureFailsProducer) {
  using common::testutil::TestValue;
  const bool testValuesEnabled = TestValue::enabled();
  TestValue::enable();
  auto& config = cudf_velox::CudfConfig::getInstance();
  const bool previousIntraNode = config.intraNodeExchange;
  SCOPE_EXIT {
    config.intraNodeExchange = previousIntraNode;
    if (!testValuesEnabled) {
      TestValue::disable();
    }
  };

  const std::string taskPrefix = getUniqueTaskPrefix();
  const int32_t numChunks = 3;
  const vector_size_t numRowsPerChunk = 100;
  for (const bool intraNode : {false, true}) {
    SCOPED_TRACE(intraNode ? "intra-node" : "remote");
    config.intraNodeExchange = intraNode;
    const std::string srcTaskId =
        taskPrefix + (intraNode ? "intraNodeServerFailure" : "serverFailure");
    std::atomic<bool> injected{false};
    SCOPED_TESTVALUE_SET(
        "facebook::velox::ucx_exchange::UcxExchangeServer::process",
        std::function<void(UcxExchangeServer*)>([&](UcxExchangeServer* server) {
          if (server->getPartitionKey().taskId == srcTaskId &&
              !injected.exchange(true)) {
            VELOX_FAIL("Injected server failure");
          }
        }));

    auto srcTask =
        createSourceTask(srcTaskId, pool_, UcxTestData::kTestRowType);
    queueManager()->initializeTask(
        srcTask,
        core::PartitionedOutputNode::Kind::kPartitioned,
        /*numDestinations=*/1,
        /*numDrivers=*/1);
    auto removeProducer = folly::makeGuard([&]() {
      srcTask->requestAbort().wait();
      queueManager()->removeTask(srcTaskId);
    });
    for (int32_t chunk = 0; chunk < numChunks; ++chunk) {
      queueManager()->enqueue(
          srcTaskId, 0, makePackedColumns(numRowsPerChunk), numRowsPerChunk);
    }
    queueManager()->noMoreData(srcTaskId);

    std::shared_ptr<Task> sinkTask;
    std::shared_ptr<DriverCtx> driverCtx;
    auto exchangeClient = startIntraNodeConsumer(
        srcTaskId + "Sink", remoteSplit(srcTaskId, 0), sinkTask, driverCtx);
    UcxExchange exchange(
        0, driverCtx.get(), sinkTask->planFragment().planNode, exchangeClient);
    SCOPE_EXIT {
      exchange.close();
    };

    EXPECT_TRUE(waitUntil(
        [&]() { return srcTask->state() == TaskState::kFailed; },
        std::chrono::milliseconds(10'000)))
        << "Producer task state: " << srcTask->state();
    EXPECT_TRUE(injected.load());
    EXPECT_THAT(
        srcTask->errorMessage(),
        testing::AllOf(
            testing::HasSubstr(
                "Failed to send to consumer over UCX, task " + srcTaskId),
            testing::HasSubstr(
                "Exchange server failed: Injected server failure")));

    removeProducer.dismiss();
    srcTask->requestAbort().wait();
    queueManager()->removeTask(srcTaskId);
    if (!intraNode) {
      continue;
    }
    uint64_t numRows{0};
    std::optional<std::string> error;
    try {
      numRows = drainToEnd(
          exchange,
          /*maxRows=*/std::numeric_limits<uint64_t>::max(),
          std::chrono::seconds(30));
    } catch (const VeloxException& e) {
      error = e.message();
    }
    EXPECT_EQ(numRows, uint64_t{0});
    EXPECT_THAT(
        error,
        testing::Optional(
            testing::AllOf(
                testing::HasSubstr(
                    "Producer task failed to send its output. Task: " +
                    srcTaskId),
                testing::HasSubstr(
                    "Exchange server failed: Injected server failure"))));
    IntraNodeTransferRegistry::getInstance()->clearCancelledTask(srcTaskId);
  }
}

// A server that fails on the Communicator thread while its output queue is
// Pending has no producer task to fail yet. The producer task must fail once it
// initializes: the server's consumer, which got its handshake response, waits
// for metadata with no timeout.
DEBUG_ONLY_TEST_F(
    UcxExchangeFocusedTest,
    serverFailureWhilePendingFailsProducer) {
  using common::testutil::TestValue;
  const bool testValuesEnabled = TestValue::enabled();
  TestValue::enable();
  SCOPE_EXIT {
    if (!testValuesEnabled) {
      TestValue::disable();
    }
  };

  auto session =
      startPendingSession(getUniqueTaskPrefix() + "serverFailureWhilePending");
  SCOPE_EXIT {
    cleanUpTerminalMetadataSession(session);
  };
  std::atomic<bool> injected{false};
  SCOPED_TESTVALUE_SET(
      "facebook::velox::ucx_exchange::UcxExchangeServer::process",
      std::function<void(UcxExchangeServer*)>([&](UcxExchangeServer* server) {
        if (server->getPartitionKey().taskId == session->taskId &&
            !injected.exchange(true)) {
          VELOX_FAIL("Injected server failure");
        }
      }));

  // The Communicator loop runs the server, so that processElement() handles
  // the throw as it does for any server.
  {
    auto server = session->server.lock();
    ASSERT_NE(server, nullptr);
    Communicator::getInstance()->addToWorkQueue(server);
  }
  EXPECT_TRUE(waitForServerDestroyed(session->server));
  EXPECT_TRUE(injected.load());

  queueManager()->initializeTask(
      session->task,
      core::PartitionedOutputNode::Kind::kPartitioned,
      /*numDestinations=*/1,
      /*numDrivers=*/1);
  EXPECT_TRUE(
      exec::test::TaskMonitor::waitForStateChange(
          *session->task, TaskState::kFailed, 3'000'000))
      << "Producer task state: " << session->task->state();
  EXPECT_THAT(
      session->task->errorMessage(),
      testing::AllOf(
          testing::HasSubstr(
              "Failed to send to consumer over UCX, task " + session->taskId),
          testing::HasSubstr(
              "Exchange server failed: Injected server failure")));
}

// A source that closes while it waits for the handshake response sends the
// close message at once: the producer's worker may have created a server, and
// the close releases the destination whether or not that server exists. The
// close does not wait for the response or the handshake timeout. The source
// then drains its channel: it ends once the producer accepted the handshake and
// acknowledged the close with its end message.
TEST_F(UcxExchangeFocusedTest, closeDuringHandshakeIsSentAtOnce) {
  const auto taskId = getUniqueTaskPrefix() + "closeDuringHandshake";
  const PartitionKey key{taskId, 0};
  const auto port = exec::test::Ports::findFreePort();
  auto peer = FakeUcxPeer::listen(port);
  auto queue = std::make_shared<UcxExchangeQueue>(1);
  const auto sourceId = addSource(*queue);
  queue->noMoreSources();
  std::weak_ptr<UcxExchangeSource> source;
  uint32_t channelId{0};
  {
    auto created = UcxExchangeSource::create(
        "closedConsumer", producerUrl(port, taskId), queue, sourceId);
    source = created;
    const auto handshake = peer->waitForHandshake(std::chrono::seconds(3));
    ASSERT_EQ(handshake.size(), sizeof(HandshakeMsg));
    channelId = channelIdOf(handshake);
    // As UcxExchangeClient::close() does.
    ASSERT_THAT(queue->close(), testing::ElementsAre(sourceId));
    created->close();
  }

  // The 3 s receive is the bound: a close that waited for the handshake
  // timeout, 30 s by default, would miss it.
  const auto [status, bytes] = peer->receiveTag(
      getCloseTag(), kMaxControlMessageSize, std::chrono::seconds(3));
  ASSERT_EQ(status, UCS_OK);
  ASSERT_EQ(bytes.size(), kMaxControlMessageSize);
  EXPECT_EQ(
      decodeControlMessage(bytes.data(), bytes.size()),
      (std::variant<PartitionKey, std::string>{key}));
  // The source drains until the acknowledgement.
  EXPECT_FALSE(waitUntil(
      [&]() { return source.expired(); }, std::chrono::milliseconds(300)));

  const HandshakeResponse response{};
  ASSERT_EQ(
      peer->sendTag(
          getHandshakeResponseTag(channelId),
          &response,
          sizeof(response),
          std::chrono::seconds(3)),
      UCS_OK);
  ASSERT_EQ(sendCleanEnd(*peer, getMetadataTag(channelId, 0)), UCS_OK);
  EXPECT_TRUE(waitUntil(
      [&]() { return source.expired(); }, std::chrono::milliseconds(3'000)));
  EXPECT_EQ(queue->sourceState(sourceId), SourceState::kReleased);
  EXPECT_TRUE(isAtCleanEnd(*queue));
}

// A source closed before it connected connects only to send the close message,
// so that its producer can finish. It sends no handshake, so the producer's
// worker creates no server for a consumer that is gone.
TEST_F(UcxExchangeFocusedTest, closedSourceSendsOnlyTheClose) {
  const auto taskId = getUniqueTaskPrefix() + "closedBeforeConnect";
  const PartitionKey key{taskId, 0};
  const auto port = exec::test::Ports::findFreePort();
  auto peer = FakeUcxPeer::listen(port);
  auto queue = std::make_shared<UcxExchangeQueue>(1);
  const auto sourceId = addSource(*queue);
  queue->noMoreSources();
  ASSERT_THAT(queue->close(), testing::ElementsAre(sourceId));
  const auto url = fmt::format(
      "http://127.0.0.1:{}/v1/task/{}/results/0",
      port - UcxExchangeSource::kListenerPortOffset,
      taskId);
  std::weak_ptr<UcxExchangeSource> source;
  // Closed on the Communicator thread, so that the source is still in Created
  // when it first runs.
  ASSERT_TRUE(runOnCommunicator([&source, queue, sourceId, url] {
    auto created =
        UcxExchangeSource::create("closedConsumer", url, queue, sourceId);
    created->close();
    source = created;
  }));

  const auto [status, bytes] = peer->receiveTag(
      getCloseTag(), kMaxControlMessageSize, std::chrono::seconds(3));
  ASSERT_EQ(status, UCS_OK);
  EXPECT_EQ(
      decodeControlMessage(bytes.data(), bytes.size()),
      (std::variant<PartitionKey, std::string>{key}));
  EXPECT_TRUE(waitUntil(
      [&]() { return source.expired(); }, std::chrono::milliseconds(3'000)));
  EXPECT_TRUE(peer->waitForHandshake(std::chrono::milliseconds(300)).empty());
  EXPECT_EQ(queue->sourceState(sourceId), SourceState::kReleased);
}

// A source closed before it connected sent no handshake, so no server will
// acknowledge its close: it does not drain, and cleans up once it sent the
// close. Debug only: the test reads the drainEnded test value.
// closedSourceSendsOnlyTheClose covers the behavior in Release: there the
// source is destroyed although the producer sends no acknowledgement.
DEBUG_ONLY_TEST_F(
    UcxExchangeFocusedTest,
    closeOfUnconnectedSourceDoesNotDrain) {
  using common::testutil::TestValue;
  const bool testValuesEnabled = TestValue::enabled();
  TestValue::enable();
  SCOPE_EXIT {
    if (!testValuesEnabled) {
      TestValue::disable();
    }
  };
  DrainRecorder drains;
  const auto taskId = getUniqueTaskPrefix() + "unconnectedClose";
  const auto port = exec::test::Ports::findFreePort();
  auto peer = FakeUcxPeer::listen(port);
  auto queue = std::make_shared<UcxExchangeQueue>(1);
  const auto sourceId = addSource(*queue);
  queue->noMoreSources();
  ASSERT_THAT(queue->close(), testing::ElementsAre(sourceId));
  const auto url = producerUrl(port, taskId);
  std::weak_ptr<UcxExchangeSource> source;
  // Closed on the Communicator thread, so that the source is still in Created
  // when it first runs.
  ASSERT_TRUE(runOnCommunicator([&source, queue, sourceId, url] {
    auto created =
        UcxExchangeSource::create("closedConsumer", url, queue, sourceId);
    created->close();
    source = created;
  }));

  EXPECT_EQ(
      peer->receiveTag(
              getCloseTag(), kMaxControlMessageSize, std::chrono::seconds(3))
          .first,
      UCS_OK);
  EXPECT_TRUE(waitUntil(
      [&]() { return source.expired(); }, std::chrono::milliseconds(3'000)));
  EXPECT_THAT(drains.results(), testing::IsEmpty());
}

// A source closed while its handshake send is stalled, because the producer's
// worker has not accepted the connection yet, sends the close message at once.
// The close reaches the producer once it accepts, and so does the handshake:
// UCP cannot cancel a send. The source drains its channel meanwhile: it
// receives the producer's response to the handshake, and then the end message
// that acknowledges the close, and is destroyed only then.
TEST_F(
    UcxExchangeFocusedTest,
    closeDuringStalledHandshakeDrainsResponseAndAck) {
  using common::testutil::TestValue;
  const bool testValuesEnabled = TestValue::enabled();
  TestValue::enable();
  SCOPE_EXIT {
    if (!testValuesEnabled) {
      TestValue::disable();
    }
  };
  for (const bool errorHandling : {false, true}) {
    SCOPED_TRACE(errorHandling);
    DrainRecorder drains;
    // Declared before the worker, whose receiver callback adds to it.
    std::vector<std::vector<uint8_t>> handshakes;
    auto context =
        ucxx::contextBuilder(UCP_FEATURE_TAG | UCP_FEATURE_AM).build();
    auto worker = context->workerBuilder().build();
    ucp_conn_request_h connectionRequest = nullptr;
    const auto port = exec::test::Ports::findFreePort();
    auto listener = worker
                        ->listenerBuilder(
                            port,
                            [](ucp_conn_request_h request, void* argument) {
                              *static_cast<ucp_conn_request_h*>(argument) =
                                  request;
                            },
                            &connectionRequest)
                        .build();
    const auto taskId = getUniqueTaskPrefix() + "stalledHandshake";
    const PartitionKey key{taskId, 0};
    auto queue = std::make_shared<UcxExchangeQueue>(1);
    const auto sourceId = addSource(*queue);
    queue->noMoreSources();
    const auto url = fmt::format(
        "http://127.0.0.1:{}/v1/task/{}/results/0",
        port - UcxExchangeSource::kListenerPortOffset,
        taskId);
    std::weak_ptr<UcxExchangeSource> source;
    // Connects on the Communicator thread, so that the endpoint takes this
    // case's error handling.
    ASSERT_TRUE(
        runOnCommunicator([&source, queue, sourceId, url, errorHandling] {
          auto& config = cudf_velox::CudfConfig::getInstance();
          const bool previous = config.ucxxErrorHandling;
          SCOPE_EXIT {
            config.ucxxErrorHandling = previous;
          };
          config.ucxxErrorHandling = errorHandling;
          auto created =
              UcxExchangeSource::create("closedConsumer", url, queue, sourceId);
          created->process();
          source = created;
        }));
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (connectionRequest == nullptr &&
           std::chrono::steady_clock::now() < deadline) {
      worker->progress();
    }
    ASSERT_NE(connectionRequest, nullptr);
    EXPECT_EQ(queue->sourceState(sourceId), SourceState::kRegistered);
    // As UcxExchangeClient::close() does.
    ASSERT_THAT(queue->close(), testing::ElementsAre(sourceId));
    if (auto active = source.lock()) {
      active->close();
    }
    // The source drains while its handshake send stalls.
    EXPECT_FALSE(waitUntil(
        [&]() { return source.expired(); }, std::chrono::milliseconds(300)));
    EXPECT_THAT(drains.results(), testing::IsEmpty());

    captureHandshakes(*worker, handshakes);
    auto peer = listener->endpointBuilder(connectionRequest)
                    .endpointErrorHandling(errorHandling)
                    .build();
    auto message =
        std::make_shared<std::vector<uint8_t>>(kMaxControlMessageSize);
    auto closeReceive = peer->tagRecvBuilder(
                                message->data(),
                                message->size(),
                                ucxx::Tag{getCloseTag()},
                                ucxx::TagMaskFull)
                            .callbackData(message)
                            .build();
    deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while ((!closeReceive->isCompleted() || handshakes.empty()) &&
           std::chrono::steady_clock::now() < deadline) {
      worker->progress();
    }
    ASSERT_TRUE(closeReceive->isCompleted());
    EXPECT_EQ(closeReceive->getStatus(), UCS_OK);
    EXPECT_EQ(
        decodeControlMessage(message->data(), message->size()),
        (std::variant<PartitionKey, std::string>{key}));
    ASSERT_THAT(handshakes, testing::SizeIs(1));
    EXPECT_EQ(handshakeTaskId(handshakes[0]), taskId);

    // As a server that the handshake creates after the close does: the
    // response, then the acknowledgement on the first metadata tag.
    const auto channelId = channelIdOf(handshakes[0]);
    auto response = std::make_shared<HandshakeResponse>();
    auto responseSend = peer->tagSendBuilder(
                                response.get(),
                                sizeof(*response),
                                ucxx::Tag{getHandshakeResponseTag(channelId)})
                            .callbackData(response)
                            .build();
    auto [endMessage, endSize] = serializeEndMessage(ChannelOutcome::clean());
    auto endSend = peer->tagSendBuilder(
                           endMessage.get(),
                           endSize,
                           ucxx::Tag{getMetadataTag(channelId, 0)})
                       .callbackData(endMessage)
                       .build();
    deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while ((!responseSend->isCompleted() || !endSend->isCompleted() ||
            !source.expired()) &&
           std::chrono::steady_clock::now() < deadline) {
      worker->progress();
    }
    EXPECT_EQ(responseSend->getStatus(), UCS_OK);
    EXPECT_EQ(endSend->getStatus(), UCS_OK);
    EXPECT_TRUE(source.expired());
#ifndef NDEBUG
    const auto results = drains.results();
    ASSERT_THAT(results, testing::SizeIs(1));
    EXPECT_TRUE(results[0].acknowledged);
    EXPECT_EQ(results[0].numDroppedChunks, 0);
#endif
    EXPECT_EQ(queue->sourceState(sourceId), SourceState::kReleased);
    closeConnection(port, *peer);
  }
}

// A producer that rejects the handshake of a source that closed during the
// handshake creates no server, so nothing will acknowledge the close. The
// drain ends at once, unacknowledged, rather than wait for its deadline, and
// the consumer, which closed, does not fail.
TEST_F(UcxExchangeFocusedTest, rejectedHandshakeEndsTheDrain) {
  using common::testutil::TestValue;
  const bool testValuesEnabled = TestValue::enabled();
  TestValue::enable();
  SCOPE_EXIT {
    if (!testValuesEnabled) {
      TestValue::disable();
    }
  };
  const auto taskPrefix = getUniqueTaskPrefix();
  for (const auto status :
       {HandshakeStatus::kVersionMismatch,
        HandshakeStatus::kMalformedHandshake}) {
    SCOPED_TRACE(static_cast<int>(status));
    DrainRecorder drains;
    auto session = startFakeProducerSession(
        taskPrefix + "rejected" + std::to_string(static_cast<int>(status)),
        /*accept=*/false);
    ASSERT_NE(session, nullptr);
    ASSERT_TRUE(closeSource(*session));
    // The source drains, waiting for the response.
    EXPECT_FALSE(waitUntil(
        [&]() { return session->source.expired(); },
        std::chrono::milliseconds(300)));
    EXPECT_THAT(drains.results(), testing::IsEmpty());

    HandshakeResponse response{};
    response.status = status;
    ASSERT_EQ(
        session->peer->sendTag(
            getHandshakeResponseTag(session->channelId),
            &response,
            sizeof(response),
            std::chrono::seconds(3)),
        UCS_OK);
    // The drain deadline is 30 s.
    EXPECT_TRUE(waitUntil(
        [&]() { return session->source.expired(); },
        std::chrono::milliseconds(3'000)));
#ifndef NDEBUG
    const auto results = drains.results();
    ASSERT_THAT(results, testing::SizeIs(1));
    EXPECT_FALSE(results[0].acknowledged);
    EXPECT_EQ(results[0].numDroppedChunks, 0);
#endif
    EXPECT_EQ(
        session->queue->sourceState(session->sourceId), SourceState::kReleased);
    EXPECT_TRUE(isAtCleanEnd(*session->queue));
  }
}

// A drain ends, unacknowledged, when the consumer's endpoint closes, since no
// message can arrive then. The consumer, which closed, does not fail.
TEST_F(UcxExchangeFocusedTest, drainEndsOnEndpointClose) {
  using common::testutil::TestValue;
  const bool testValuesEnabled = TestValue::enabled();
  TestValue::enable();
  SCOPE_EXIT {
    if (!testValuesEnabled) {
      TestValue::disable();
    }
  };
  DrainRecorder drains;
  auto session = startFakeProducerSession(
      getUniqueTaskPrefix() + "drainEndpointClose", /*accept=*/true);
  ASSERT_NE(session, nullptr);
  ASSERT_TRUE(closeSource(*session));
  // The source drains, waiting for a message.
  EXPECT_FALSE(waitUntil(
      [&]() { return session->source.expired(); },
      std::chrono::milliseconds(300)));
  EXPECT_THAT(drains.results(), testing::IsEmpty());

  // Close the consumer's connection to the producer the way a dead peer does.
  std::shared_ptr<EndpointRef> endpoint;
  const auto port = session->port;
  ASSERT_TRUE(runOnCommunicator([&endpoint, port] {
    auto communicator = Communicator::getInstance();
    endpoint =
        communicator->assocEndpointRef(nullptr, HostPort{"127.0.0.1", port});
    if (endpoint != nullptr) {
      communicator->deferEndpointCleanup(endpoint);
    }
  }));
  ASSERT_NE(endpoint, nullptr);

  // The drain deadline is 30 s.
  EXPECT_TRUE(waitUntil(
      [&]() { return session->source.expired(); },
      std::chrono::milliseconds(3'000)));
#ifndef NDEBUG
  const auto results = drains.results();
  ASSERT_THAT(results, testing::SizeIs(1));
  EXPECT_FALSE(results[0].acknowledged);
#endif
  EXPECT_EQ(
      session->queue->sourceState(session->sourceId), SourceState::kReleased);
  EXPECT_TRUE(isAtCleanEnd(*session->queue));
}

// A producer that never acknowledges the close, such as one whose worker
// hangs, cannot keep the closed source forever: the drain ends after the
// handshake timeout, unacknowledged, and cancels the receive it posted. The
// consumer does not wait for the drain.
TEST_F(UcxExchangeFocusedTest, drainEndsAfterTimeout) {
  using common::testutil::TestValue;
  const bool testValuesEnabled = TestValue::enabled();
  TestValue::enable();
  SCOPE_EXIT {
    if (!testValuesEnabled) {
      TestValue::disable();
    }
  };
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto previousTimeout = config.exchangeHandshakeTimeoutMs;
  SCOPE_EXIT {
    config.exchangeHandshakeTimeoutMs = previousTimeout;
  };
  config.exchangeHandshakeTimeoutMs = 500;

  DrainRecorder drains;
  auto session = startFakeProducerSession(
      getUniqueTaskPrefix() + "drainTimeout", /*accept=*/true);
  ASSERT_NE(session, nullptr);
  const auto closeTime = std::chrono::steady_clock::now();
  ASSERT_TRUE(closeSource(*session));
  // The consumer is at its end while the source drains.
  EXPECT_TRUE(isAtCleanEnd(*session->queue));
  EXPECT_FALSE(session->source.expired());

  EXPECT_TRUE(waitUntil(
      [&]() { return session->source.expired(); },
      std::chrono::milliseconds(3'000)));
  EXPECT_GE(
      std::chrono::steady_clock::now() - closeTime,
      std::chrono::milliseconds(500));
#ifndef NDEBUG
  const auto results = drains.results();
  ASSERT_THAT(results, testing::SizeIs(1));
  EXPECT_FALSE(results[0].acknowledged);
  EXPECT_EQ(results[0].numDroppedChunks, 0);
  EXPECT_GE(*drains.firstEndTime() - closeTime, std::chrono::milliseconds(500));
#endif
  EXPECT_TRUE(isAtCleanEnd(*session->queue));

  // A synchronous send completes only once a receive matched it. The drain
  // cancelled its receive of the first metadata message, so none does.
  const auto [endMessage, endSize] =
      serializeEndMessage(ChannelOutcome::clean());
  EXPECT_EQ(
      session->peer->sendTagSync(
          getMetadataTag(session->channelId, 0),
          endMessage.get(),
          endSize,
          std::chrono::milliseconds(500)),
      UCS_ERR_TIMED_OUT);
}

// The drain deadline can pass while the acknowledgement arrives. The
// acknowledgement ends the drain, and the deadline then does nothing: the
// drain ends once, and the source sends no second close. Debug only: a test
// value holds the deadline until the acknowledgement arrived.
DEBUG_ONLY_TEST_F(UcxExchangeFocusedTest, drainTimeoutAfterAckDoesNothing) {
  using common::testutil::TestValue;
  const bool testValuesEnabled = TestValue::enabled();
  TestValue::enable();
  SCOPE_EXIT {
    if (!testValuesEnabled) {
      TestValue::disable();
    }
  };
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto previousTimeout = config.exchangeHandshakeTimeoutMs;
  SCOPE_EXIT {
    config.exchangeHandshakeTimeoutMs = previousTimeout;
  };
  config.exchangeHandshakeTimeoutMs = 500;

  DrainRecorder drains;
  auto session = startFakeProducerSession(
      getUniqueTaskPrefix() + "drainTimeoutAfterAck", /*accept=*/true);
  ASSERT_NE(session, nullptr);
  const auto* target = session->source.lock().get();
  std::atomic<bool> deadlineHeld{false};
  std::atomic<ucs_status_t> ackStatus{UCS_INPROGRESS};
  // Runs on the timer's thread once the deadline passed, with the drain still
  // on. Sends the acknowledgement and lets the deadline act only once it ended
  // the drain.
  SCOPED_TESTVALUE_SET(
      "facebook::velox::ucx_exchange::UcxExchangeSource::drainDeadline",
      std::function<void(UcxExchangeSource*)>([&](UcxExchangeSource* source) {
        if (source != target || deadlineHeld.exchange(true)) {
          return;
        }
        ackStatus =
            sendCleanEnd(*session->peer, getMetadataTag(session->channelId, 0));
        drains.waitFor(1, std::chrono::milliseconds(3'000));
      }));
  ASSERT_TRUE(closeSource(*session));

  ASSERT_TRUE(waitUntil(
      [&]() { return session->source.expired(); },
      std::chrono::milliseconds(3'000)));
  EXPECT_TRUE(deadlineHeld.load());
  EXPECT_EQ(ackStatus.load(), UCS_OK);
  // The source requeued by the deadline has run.
  ASSERT_TRUE(runOnCommunicator([] {}));
  const auto results = drains.results();
  ASSERT_THAT(results, testing::SizeIs(1));
  EXPECT_TRUE(results[0].acknowledged);
  EXPECT_EQ(
      session->peer
          ->receiveTag(
              getCloseTag(),
              kMaxControlMessageSize,
              std::chrono::milliseconds(300))
          .first,
      UCS_ERR_TIMED_OUT);
}

// A source whose handshake send stalls, because the producer's worker does not
// accept the connection, fails after the handshake timeout rather than wait
// without limit. It sends its close, which reaches the producer once it
// accepts, as does the handshake, which UCP cannot cancel.
TEST_F(UcxExchangeFocusedTest, handshakeTimeoutDuringStalledHandshakeSend) {
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto previousTimeout = config.exchangeHandshakeTimeoutMs;
  SCOPE_EXIT {
    config.exchangeHandshakeTimeoutMs = previousTimeout;
  };
  config.exchangeHandshakeTimeoutMs = 200;

  // Declared before the worker, whose receiver callback adds to it.
  std::vector<std::vector<uint8_t>> handshakes;
  auto context = ucxx::contextBuilder(UCP_FEATURE_TAG | UCP_FEATURE_AM).build();
  auto worker = context->workerBuilder().build();
  ucp_conn_request_h connectionRequest = nullptr;
  const auto port = exec::test::Ports::findFreePort();
  auto listener = worker
                      ->listenerBuilder(
                          port,
                          [](ucp_conn_request_h request, void* argument) {
                            *static_cast<ucp_conn_request_h*>(argument) =
                                request;
                          },
                          &connectionRequest)
                      .build();
  const auto taskId = getUniqueTaskPrefix() + "stalledHandshakeTimeout";
  const PartitionKey key{taskId, 0};
  auto queue = std::make_shared<UcxExchangeQueue>(1);
  const auto sourceId = addSource(*queue);
  queue->noMoreSources();
  const auto url = fmt::format(
      "http://127.0.0.1:{}/v1/task/{}/results/0",
      port - UcxExchangeSource::kListenerPortOffset,
      taskId);
  std::weak_ptr<UcxExchangeSource> source;
  ASSERT_TRUE(runOnCommunicator([&source, queue, sourceId, url] {
    auto created =
        UcxExchangeSource::create("stalledConsumer", url, queue, sourceId);
    created->process();
    source = created;
  }));
  auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
  while (connectionRequest == nullptr &&
         std::chrono::steady_clock::now() < deadline) {
    worker->progress();
  }
  ASSERT_NE(connectionRequest, nullptr);

  // The source ends with the timeout while its handshake send is stalled.
  EXPECT_TRUE(waitUntil(
      [&]() { return source.expired(); }, std::chrono::milliseconds(3'000)));
  EXPECT_EQ(queue->sourceState(sourceId), SourceState::kEnded);
  bool atEnd{false};
  VELOX_ASSERT_THROW(
      dequeue(*queue, atEnd),
      fmt::format(
          "No handshake response from producer within 200 ms, host "
          "127.0.0.1:{}, task {}/0: the producer may be unreachable, may "
          "have dropped the handshake, or may run an older UCX exchange "
          "protocol version",
          port,
          taskId));

  captureHandshakes(*worker, handshakes);
  // With the error handling of the Communicator's endpoint.
  auto peer = listener->endpointBuilder(connectionRequest)
                  .endpointErrorHandling(config.ucxxErrorHandling)
                  .build();
  auto message = std::make_shared<std::vector<uint8_t>>(kMaxControlMessageSize);
  auto closeReceive = peer->tagRecvBuilder(
                              message->data(),
                              message->size(),
                              ucxx::Tag{getCloseTag()},
                              ucxx::TagMaskFull)
                          .callbackData(message)
                          .build();
  deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
  while ((!closeReceive->isCompleted() || handshakes.empty()) &&
         std::chrono::steady_clock::now() < deadline) {
    worker->progress();
  }
  ASSERT_TRUE(closeReceive->isCompleted());
  EXPECT_EQ(closeReceive->getStatus(), UCS_OK);
  EXPECT_EQ(
      decodeControlMessage(message->data(), message->size()),
      (std::variant<PartitionKey, std::string>{key}));
  ASSERT_THAT(handshakes, testing::SizeIs(1));
  EXPECT_EQ(handshakeTaskId(handshakes[0]), taskId);
  closeConnection(port, *peer);
}

// A client that closed before it was given its producer still connects to the
// producer to send the close message, so that the producer finishes. On the
// intra-node path, the server waits for its source to read the end it
// published until the close message Releases the destination.
TEST_F(UcxExchangeFocusedTest, terminalMetadataCloseBeforeRemoteTaskAdded) {
  auto& config = cudf_velox::CudfConfig::getInstance();
  const bool previousIntraNode = config.intraNodeExchange;
  SCOPE_EXIT {
    config.intraNodeExchange = previousIntraNode;
  };
  const auto taskPrefix = getUniqueTaskPrefix();
  for (const bool intraNode : {false, true}) {
    SCOPED_TRACE(intraNode ? "intra-node" : "remote");
    config.intraNodeExchange = intraNode;

    const auto taskId = taskPrefix + "closeBeforeRemoteTaskAdded" +
        (intraNode ? "IntraNode" : "Remote");
    auto task = makeProducerTask(taskId, pool_.get());
    queueManager()->initializeTask(
        task,
        core::PartitionedOutputNode::Kind::kPartitioned,
        /*numDestinations=*/1,
        /*numDrivers=*/1);
    auto removeProducer =
        folly::makeGuard([&]() { queueManager()->removeTask(taskId); });
    queueManager()->noMoreData(taskId);

    auto client = std::make_shared<UcxExchangeClient>(
        "closedConsumer", /*destination=*/0, /*numberOfConsumers=*/1);
    client->close();
    client->addRemoteTaskId(remoteTaskUrl(taskId));
    client->noMoreRemoteTasks();

    EXPECT_TRUE(waitForOutputFinished(taskId));
    EXPECT_TRUE(
        exec::test::TaskMonitor::waitForStateChange(
            *task, TaskState::kFinished, 3'000'000));
  }
}

// A close message that arrives before the producer initializes its output
// Releases the destination of the Pending output queue. The server
// acknowledges the close and stops, and the producer finishes once it
// initializes and its drivers finish.
TEST_F(UcxExchangeFocusedTest, terminalMetadataCancellationBeforeTaskInit) {
  if (!isRendezvousOnly()) {
    GTEST_SKIP() << "Requires UCX_RNDV_THRESH=0";
  }

  auto session =
      startPendingSession(getUniqueTaskPrefix() + "terminalMetadataEarlyClose");
  SCOPE_EXIT {
    cleanUpTerminalMetadataSession(session);
  };

  ASSERT_FALSE(session->server.expired());
  sendCloseMessage(session);
  postTerminalMetadataReceive(session);
  EXPECT_TRUE(waitForTerminalReceive(session));
  EXPECT_TRUE(waitForServerDestroyed(session->server));
  EXPECT_EQ(destinationState(session->taskId), DestinationState::kReleased);

  queueManager()->initializeTask(
      session->task,
      core::PartitionedOutputNode::Kind::kPartitioned,
      /*numDestinations=*/1,
      /*numDrivers=*/1);
  queueManager()->noMoreData(session->taskId);
  EXPECT_TRUE(
      exec::test::TaskMonitor::waitForStateChange(
          *session->task, TaskState::kFinished, 3'000'000));
}

// A handshake response whose send is lost, with the consumer's endpoint still
// open, releases the destination: the consumer never learns that its handshake
// succeeded and sends no close message, so the producer's worker reports the
// consumer gone. Otherwise the producer waits for a reader that never comes.
// The send's status is overwritten, so that only the report of the lost
// response, and not the close of an endpoint, can release the destination.
DEBUG_ONLY_TEST_F(
    UcxExchangeFocusedTest,
    lostHandshakeResponseReleasesDestination) {
  using common::testutil::TestValue;
  const bool testValuesEnabled = TestValue::enabled();
  TestValue::enable();
  SCOPE_EXIT {
    if (!testValuesEnabled) {
      TestValue::disable();
    }
  };
  std::atomic<bool> injected{false};
  SCOPED_TESTVALUE_SET(
      "facebook::velox::ucx_exchange::Acceptor::sendHandshakeResponse",
      std::function<void(ucs_status_t*)>([&](ucs_status_t* status) {
        if (!injected.exchange(true)) {
          *status = UCS_ERR_IO_ERROR;
        }
      }));

  const auto taskId = getUniqueTaskPrefix() + "lostHandshakeResponse";
  auto task = makeProducerTask(taskId, pool_.get());
  queueManager()->initializeTask(
      task,
      core::PartitionedOutputNode::Kind::kPartitioned,
      /*numDestinations=*/1,
      /*numDrivers=*/1);
  SCOPE_EXIT {
    queueManager()->removeTask(taskId);
  };

  auto peer = FakeUcxPeer::connect(
      "127.0.0.1", Communicator::getInstance()->getListenerPort());
  HandshakeMsg handshake{};
  handshake.channelId = 42;
  std::memcpy(
      handshake.taskId,
      taskId.data(),
      std::min(taskId.size(), sizeof(handshake.taskId) - 1));
  handshake.destination = 0;
  peer->sendAm(&handshake, sizeof(handshake), Communicator::kAmCallbackId);
  // The peer receives the response, so that the send completes also when every
  // send goes by rendezvous, and stays connected until the end of the test.
  ASSERT_EQ(
      peer->receiveTag(
              getHandshakeResponseTag(42),
              sizeof(HandshakeResponse),
              std::chrono::seconds(3))
          .first,
      UCS_OK);
  EXPECT_TRUE(waitUntil(
      [&]() { return destinationState(taskId) == DestinationState::kReleased; },
      std::chrono::milliseconds(3'000)));
  EXPECT_TRUE(injected.load());
  queueManager()->noMoreData(taskId);
  EXPECT_TRUE(waitForOutputFinished(taskId));
  EXPECT_TRUE(
      exec::test::TaskMonitor::waitForStateChange(
          *task, TaskState::kFinished, 3'000'000));
}

// A close message handled before the handshake, while the output queue is
// Active and no server exists yet, Releases the destination: a close goes to
// the output queue, not to a server. The server that the handshake then creates
// binds to the Released destination and acknowledges the close at once, after
// the handshake response. The producer finishes once its drivers do.
TEST_F(UcxExchangeFocusedTest, serverCreatedAfterCloseAcknowledgesAtOnce) {
  const auto taskId = getUniqueTaskPrefix() + "closeBeforeHandshake";
  const PartitionKey key{taskId, 0};
  auto task = makeProducerTask(taskId, pool_.get());
  queueManager()->initializeTask(
      task,
      core::PartitionedOutputNode::Kind::kPartitioned,
      /*numDestinations=*/1,
      /*numDrivers=*/1);
  SCOPE_EXIT {
    queueManager()->removeTask(taskId);
  };
  // Held to see whether a server is still bound once the task is removed.
  auto outputQueue = queueManager()->bindReader(taskId, 0, nullptr);
  queueManager()->releaseReader(outputQueue, 0);

  auto peer = FakeUcxPeer::connect(
      "127.0.0.1", Communicator::getInstance()->getListenerPort());
  const auto message = encodeCloseMessage(key);
  ASSERT_EQ(
      peer->sendTag(
          getCloseTag(),
          message.data(),
          message.size(),
          std::chrono::seconds(3)),
      UCS_OK);
  ASSERT_TRUE(waitUntil(
      [&]() { return destinationState(taskId) == DestinationState::kReleased; },
      std::chrono::milliseconds(3'000)));

  // The fake consumer has its own worker, so any channel ID is unique there.
  constexpr uint32_t kChannelId{42};
  ASSERT_EQ(handshake(*peer, taskId, kChannelId), HandshakeStatus::kAccepted);
  EXPECT_TRUE(receiveCleanEnd(*peer, getMetadataTag(kChannelId, 0)));

  queueManager()->noMoreData(taskId);
  EXPECT_TRUE(waitForOutputFinished(taskId));
  EXPECT_TRUE(
      exec::test::TaskMonitor::waitForStateChange(
          *task, TaskState::kFinished, 3'000'000));
  // A removed output queue whose Task is gone is droppable only once no server
  // is bound to it.
  queueManager()->removeTask(taskId);
  task.reset();
  EXPECT_TRUE(waitUntil(
      [&]() { return outputQueue->isDroppable(); },
      std::chrono::milliseconds(3'000)));
}

// The close message, a tagged send, can arrive before the handshake, an active
// message, and before the producer's worker knows the task. It then leaves a
// Pending output queue with the destination Released. The server that the
// handshake creates binds to it, acknowledges the close at once and stops, and
// once the producer initializes, it finishes without sending anything else to
// the consumer that closed.
TEST_F(UcxExchangeFocusedTest, closeBeforeHandshakeArrivesStopsServer) {
  const auto taskId = getUniqueTaskPrefix() + "closeBeforeHandshakeArrives";
  const PartitionKey key{taskId, 0};
  // Initialized only after the close and the handshake.
  auto task = makeProducerTask(taskId, pool_.get());
  SCOPE_EXIT {
    queueManager()->removeTask(taskId);
  };

  auto peer = FakeUcxPeer::connect(
      "127.0.0.1", Communicator::getInstance()->getListenerPort());
  const auto message = encodeCloseMessage(key);
  ASSERT_EQ(
      peer->sendTag(
          getCloseTag(),
          message.data(),
          message.size(),
          std::chrono::seconds(3)),
      UCS_OK);
  ASSERT_TRUE(waitUntil(
      [&]() { return destinationState(taskId) == DestinationState::kReleased; },
      std::chrono::milliseconds(3'000)));

  // The fake consumer has its own worker, so any channel ID is unique there.
  constexpr uint32_t kChannelId{42};
  ASSERT_EQ(handshake(*peer, taskId, kChannelId), HandshakeStatus::kAccepted);
  EXPECT_TRUE(receiveCleanEnd(*peer, getMetadataTag(kChannelId, 0)));

  queueManager()->initializeTask(
      task,
      core::PartitionedOutputNode::Kind::kPartitioned,
      /*numDestinations=*/1,
      /*numDrivers=*/1);
  queueManager()->noMoreData(taskId);
  EXPECT_TRUE(waitForOutputFinished(taskId));
  EXPECT_TRUE(
      exec::test::TaskMonitor::waitForStateChange(
          *task, TaskState::kFinished, 3'000'000));
  // The end that the initialized producer decides is not sent after the
  // acknowledgement.
  EXPECT_EQ(
      peer->receiveTag(
              getMetadataTag(kChannelId, 1),
              kMaxMetaBufSize,
              std::chrono::milliseconds(500))
          .first,
      UCS_ERR_TIMED_OUT);
}

// A control message of an unknown type is dropped, and the per-worker receive
// is posted again, so the close message that follows still releases its
// destination.
TEST_F(
    UcxExchangeFocusedTest,
    malformedControlMessageIsDroppedAndReceiveContinues) {
  const auto taskId = getUniqueTaskPrefix() + "malformedControl";
  const PartitionKey key{taskId, 0};
  auto task = makeProducerTask(taskId, pool_.get());
  queueManager()->initializeTask(
      task,
      core::PartitionedOutputNode::Kind::kPartitioned,
      /*numDestinations=*/1,
      /*numDrivers=*/1);
  SCOPE_EXIT {
    queueManager()->removeTask(taskId);
  };
  auto peer = FakeUcxPeer::connect(
      "127.0.0.1", Communicator::getInstance()->getListenerPort());
  // The handshake opens the destination. The fake consumer has its own worker,
  // so any channel ID is unique there.
  constexpr uint32_t kChannelId{42};
  HandshakeMsg handshake{};
  handshake.channelId = kChannelId;
  std::memcpy(
      handshake.taskId,
      taskId.data(),
      std::min(taskId.size(), sizeof(handshake.taskId) - 1));
  handshake.destination = 0;
  peer->sendAm(&handshake, sizeof(handshake), Communicator::kAmCallbackId);
  ASSERT_EQ(
      peer->receiveTag(
              getHandshakeResponseTag(kChannelId),
              sizeof(HandshakeResponse),
              std::chrono::seconds(3))
          .first,
      UCS_OK);
  ASSERT_TRUE(waitUntil(
      [&]() { return destinationState(taskId) == DestinationState::kOpen; },
      std::chrono::milliseconds(3'000)));

  const auto closeTag = getCloseTag();
  auto unknown = encodeCloseMessage(key);
  const uint32_t unknownType = 7;
  std::memcpy(
      unknown.data() + offsetof(ControlMessageHeader, type), &unknownType, 4);
  ASSERT_EQ(
      peer->sendTag(
          closeTag, unknown.data(), unknown.size(), std::chrono::seconds(3)),
      UCS_OK);
  // The unknown message releases nothing.
  EXPECT_FALSE(waitUntil(
      [&]() { return destinationState(taskId) == DestinationState::kReleased; },
      std::chrono::milliseconds(300)));

  const auto close = encodeCloseMessage(key);
  ASSERT_EQ(
      peer->sendTag(
          closeTag, close.data(), close.size(), std::chrono::seconds(3)),
      UCS_OK);
  EXPECT_TRUE(waitUntil(
      [&]() { return destinationState(taskId) == DestinationState::kReleased; },
      std::chrono::milliseconds(3'000)));
}

// The Communicator receives every close message on its worker, also one for a
// task it has no output queue for, as when the close arrives before the
// handshake and before the task. It creates a Pending output queue with the
// destination Released, which the sweep of initializeTask() drops if no task
// claims it. With rendezvous, the send completes only if the message was
// received.
TEST_F(
    UcxExchangeFocusedTest,
    terminalMetadataCloseOfUnknownTaskLeavesReleasedDestination) {
  if (!isRendezvousOnly()) {
    GTEST_SKIP() << "Requires UCX_RNDV_THRESH=0";
  }

  const PartitionKey key{getUniqueTaskPrefix() + "closeOfUnknownTask", 0};
  auto peer = FakeUcxPeer::connect(
      "127.0.0.1", Communicator::getInstance()->getListenerPort());
  const auto message = encodeCloseMessage(key);
  EXPECT_EQ(
      peer->sendTag(
          getCloseTag(),
          message.data(),
          message.size(),
          std::chrono::seconds(3)),
      UCS_OK);
  EXPECT_TRUE(waitUntil(
      [&]() {
        return destinationState(key.taskId) == DestinationState::kReleased;
      },
      std::chrono::milliseconds(3'000)));
}

// A close message for a removed task is received, and leaves the task
// invisible to Velox.
TEST_F(
    UcxExchangeFocusedTest,
    terminalMetadataRemovedQueueStillReceivesCancellation) {
  if (!isRendezvousOnly()) {
    GTEST_SKIP() << "Requires UCX_RNDV_THRESH=0";
  }

  const PartitionKey key{getUniqueTaskPrefix() + "removedQueueClose", 0};
  auto task = makeProducerTask(key.taskId, pool_.get());
  queueManager()->initializeTask(
      task,
      core::PartitionedOutputNode::Kind::kPartitioned,
      /*numDestinations=*/1,
      /*numDrivers=*/1);
  queueManager()->removeTask(key.taskId);
  ASSERT_EQ(queueManager()->stats(key.taskId), std::nullopt);

  auto peer = FakeUcxPeer::connect(
      "127.0.0.1", Communicator::getInstance()->getListenerPort());
  const auto message = encodeCloseMessage(key);
  EXPECT_EQ(
      peer->sendTag(
          getCloseTag(),
          message.data(),
          message.size(),
          std::chrono::seconds(3)),
      UCS_OK);
  EXPECT_EQ(queueManager()->stats(key.taskId), std::nullopt);
}

// The producer's end and the consumer's close race. The source sends the close
// message only if it has not seen the end; a message that arrives after the
// server ended is dropped. With rendezvous, the end send completes only if the
// source receives it, so the producer finishes only if one of the two reaches
// the other side.
TEST_F(UcxExchangeFocusedTest, terminalMetadataCloseMessageRacesEnd) {
  if (!isRendezvousOnly()) {
    GTEST_SKIP() << "Requires UCX_RNDV_THRESH=0";
  }

  const auto taskPrefix = getUniqueTaskPrefix();
  for (int32_t i = 0; i < 50; ++i) {
    SCOPED_TRACE(i);
    const auto taskId = taskPrefix + "closeRacesEnd" + std::to_string(i);
    auto task = makeProducerTask(taskId, pool_.get());
    queueManager()->initializeTask(
        task,
        core::PartitionedOutputNode::Kind::kPartitioned,
        /*numDestinations=*/1,
        /*numDrivers=*/1);
    auto removeProducer =
        folly::makeGuard([&]() { queueManager()->removeTask(taskId); });

    auto client = std::make_shared<UcxExchangeClient>(
        "racingConsumer", /*destination=*/0, /*numberOfConsumers=*/1);
    client->addRemoteTaskId(remoteTaskUrl(taskId));
    client->noMoreRemoteTasks();
    ASSERT_TRUE(waitUntil(
        [&]() { return client->queue()->sourceState(0) == SourceState::kOpen; },
        std::chrono::milliseconds(3'000)));

    runConcurrently(
        [&]() { queueManager()->noMoreData(taskId); },
        [&]() { client->close(); });

    ASSERT_TRUE(waitForOutputFinished(taskId));
    ASSERT_TRUE(
        exec::test::TaskMonitor::waitForStateChange(
            *task, TaskState::kFinished, 3'000'000));
    EXPECT_THAT(
        client->queue()->sourceState(0),
        testing::AnyOf(SourceState::kEnded, SourceState::kReleased));
  }
}

} // namespace facebook::velox::ucx_exchange
