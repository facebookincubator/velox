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

#include "velox/experimental/ucx-exchange/UcxExchangeClient.h"

#include <folly/ScopeGuard.h>
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <thread>

#include "velox/common/testutil/TestValue.h"
#include "velox/experimental/ucx-exchange/IntraNodeTransferRegistry.h"
#include "velox/experimental/ucx-exchange/tests/UcxTestData.h"

namespace facebook::velox::ucx_exchange {

// Construct dormant sources without posting network receives. This keeps the
// tests about the real client's count backpressure and lifecycle operations.
class UcxExchangeSourceTestPeer {
 public:
  static std::shared_ptr<UcxExchangeSource> attach(
      UcxExchangeClient& client,
      const PartitionKey& partitionKey = {"lifecycle-producer", 0}) {
    auto source = std::shared_ptr<UcxExchangeSource>(new UcxExchangeSource(
        Communicator::getInstance(),
        "lifecycle-client",
        "localhost",
        0,
        partitionKey,
        client.queue_));
    source->state_.store(UcxExchangeSource::ReceiverState::WaitingForMetadata);
    std::lock_guard<std::mutex> lock(client.queue_->mutex());
    client.sources_.push_back(source);
    client.queue_->addSourceLocked();
    source->setRegistered();
    return source;
  }

  static IntraNodeTransferKey setIntraNodeTransfer(
      UcxExchangeSource& source,
      uint32_t sequenceNumber) {
    source.isIntraNodeTransfer_ = true;
    source.sequenceNumber_ = sequenceNumber;
    return {
        source.partitionKey_.taskId,
        source.partitionKey_.destination,
        sequenceNumber};
  }

  static std::shared_ptr<UcxExchangeQueue> queue(UcxExchangeClient& client) {
    return client.queue_;
  }

  static bool pause(UcxExchangeSource& source) {
    return source.pauseForBackpressureIfNeeded();
  }

  static bool paused(const UcxExchangeSource& source) {
    return source.backpressureActive_.load(std::memory_order_acquire);
  }

  static bool started(UcxExchangeSource& source) {
    std::lock_guard<std::mutex> lock(source.lifecycleMutex_);
    return source.started_;
  }
};

namespace {

void fillPastHighWaterMark(const std::shared_ptr<UcxExchangeQueue>& queue) {
  std::vector<ContinuePromise> promises;
  std::lock_guard<std::mutex> lock(queue->mutex());
  for (int i = 0; i <= UcxExchangeSource::kBackpressureHighWaterMark; ++i) {
    queue->enqueueLocked(std::make_unique<PackedTableWithStream>(), promises);
  }
}

void drainClient(UcxExchangeClient& client) {
  bool atEnd = false;
  ContinueFuture future = ContinueFuture::makeEmpty();
  while (client.next(0, &atEnd, &future)) {
  }
}

TEST(UcxExchangeSourceTest, countBackpressureResumesAfterDrain) {
  UcxExchangeClient client{"count-client", 0, 1};
  auto source = UcxExchangeSourceTestPeer::attach(client);
  fillPastHighWaterMark(UcxExchangeSourceTestPeer::queue(client));
  EXPECT_TRUE(UcxExchangeSourceTestPeer::pause(*source));
  EXPECT_TRUE(UcxExchangeSourceTestPeer::paused(*source));
  drainClient(client);
  EXPECT_FALSE(UcxExchangeSourceTestPeer::paused(*source));
}

TEST(UcxExchangeSourceTest, emptyDequeueRetriesWakeup) {
  UcxExchangeClient client{"empty-client", 0, 1};
  auto source = UcxExchangeSourceTestPeer::attach(client);
  auto queue = UcxExchangeSourceTestPeer::queue(client);
  fillPastHighWaterMark(queue);
  ASSERT_TRUE(UcxExchangeSourceTestPeer::pause(*source));
  // Model data discarded by another close/error path. No successful dequeue
  // is available to trigger the old data != nullptr guarded wakeup.
  queue->close();
  bool atEnd = false;
  ContinueFuture future = ContinueFuture::makeEmpty();
  EXPECT_EQ(client.next(0, &atEnd, &future), nullptr);
  EXPECT_FALSE(atEnd);
  EXPECT_FALSE(UcxExchangeSourceTestPeer::paused(*source));
}

TEST(UcxExchangeSourceTest, closeBeforeStartNeverPublishes) {
  UcxExchangeClient client{"close-before-start", 0, 1};
  auto source = UcxExchangeSourceTestPeer::attach(client);
  client.noMoreRemoteTasks();
  source->close();
  source->close();
  source->start();
  EXPECT_FALSE(UcxExchangeSourceTestPeer::started(*source));
  bool atEnd = false;
  ContinueFuture future = ContinueFuture::makeEmpty();
  EXPECT_EQ(client.next(0, &atEnd, &future), nullptr);
  EXPECT_TRUE(atEnd);
}

TEST(UcxExchangeSourceTest, clientCloseReleasesPublishedIntraNodeGpuPayload) {
  UcxExchangeClient client{"payload-close-client", 0, 1};
  auto source =
      UcxExchangeSourceTestPeer::attach(client, {"payload-close-producer", 3});
  const auto key = UcxExchangeSourceTestPeer::setIntraNodeTransfer(*source, 7);
  auto registry = IntraNodeTransferRegistry::getInstance();
  registry->clearCancelledTask(key.taskId);
  SCOPE_EXIT {
    client.close();
    registry->cancelTask(key.taskId);
    registry->clearCancelledTask(key.taskId);
  };

  UcxTestData testData;
  testData.initialize(8);
  auto stream = cuda::stream_ref{cudaStream_t{cudaStreamDefault}};
  auto table = testData.makeTable(stream);
  auto payload =
      std::make_shared<cudf::packed_columns>(cudf::pack(table->view(), stream));
  stream.sync();
  table.reset();
  ASSERT_GT(payload->gpu_data->size(), 0);
  ASSERT_GT(payload->metadata->size(), 0);
  std::weak_ptr<cudf::packed_columns> weakPayload = payload;
  auto retrieved = registry->publish(key, payload, 8, false);
  payload.reset();
  ASSERT_FALSE(weakPayload.expired());
  ASSERT_EQ(
      retrieved.wait_for(std::chrono::seconds(0)), std::future_status::timeout);

  // Keep the source dormant so it cannot retrieve the page before close.
  // start() still performs real communicator registration, and client.close()
  // must schedule the production source cleanup that cancels this exact key.
  source->start();
  client.close();
  ASSERT_EQ(
      retrieved.wait_for(std::chrono::seconds(10)), std::future_status::ready);
  EXPECT_THROW(retrieved.get(), IntraNodeTransferCancelled);
  EXPECT_TRUE(weakPayload.expired());
  auto result = registry->poll(key);
  ASSERT_TRUE(result.has_value());
  EXPECT_TRUE(result->atEnd);
  EXPECT_EQ(result->data, nullptr);
}

#ifndef NDEBUG
TEST(UcxExchangeSourceTest, pauseDecisionAndDormantFlagExcludeConsumerDrain) {
  using common::testutil::TestValue;
  const bool wasEnabled = TestValue::enabled();
  TestValue::enable();
  SCOPE_EXIT {
    if (!wasEnabled) {
      TestValue::disable();
    }
  };

  UcxExchangeClient client{"race-client", 0, 1};
  auto source = UcxExchangeSourceTestPeer::attach(client);
  auto queue = UcxExchangeSourceTestPeer::queue(client);
  fillPastHighWaterMark(queue);
  bool hookRan = false;
  bool consumerEnteredGap = false;
  SCOPED_TESTVALUE_SET(
      "facebook::velox::ucx_exchange::UcxExchangeSource::backpressureCheck",
      std::function<void(UcxExchangeSource*)>([&](auto* checkedSource) {
        ASSERT_EQ(checkedSource, source.get());
        hookRan = true;
        // A nonblocking consumer attempt at the exact read/flag gap makes the
        // regression deterministic and cannot leave a deadlocked test thread.
        std::thread consumer([&] {
          std::unique_lock<std::mutex> lock(queue->mutex(), std::try_to_lock);
          consumerEnteredGap = lock.owns_lock();
          if (consumerEnteredGap) {
            lock.unlock();
            drainClient(client);
          }
        });
        consumer.join();
      }));
  EXPECT_TRUE(UcxExchangeSourceTestPeer::pause(*source));
  EXPECT_TRUE(hookRan);
  EXPECT_FALSE(consumerEnteredGap);
  EXPECT_GT(queue->size(), UcxExchangeSource::kBackpressureHighWaterMark);
  drainClient(client);
  EXPECT_FALSE(UcxExchangeSourceTestPeer::paused(*source));
}
#endif

} // namespace
} // namespace facebook::velox::ucx_exchange
