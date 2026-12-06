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
#include "velox/experimental/ucx-exchange/UcxExchangeQueue.h"
#include <cudf/contiguous_split.hpp>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <cuda/stream>
#include <memory>
#include <mutex>
#include <vector>
#include "velox/common/base/tests/GTestUtils.h"
#include "velox/experimental/ucx-exchange/UcxChannelState.h"
#include "velox/experimental/ucx-exchange/tests/UcxTestData.h"
#include "velox/experimental/ucx-exchange/tests/UcxTestHelpers.h"

namespace facebook::velox::ucx_exchange {

namespace {

// Returns a 'numRows'-row table as a source puts it into the exchange queue.
PackedTableWithStreamPtr makePackedTable(vector_size_t numRows) {
  auto packed = makePackedColumns(numRows);
  const auto view = cudf::unpack(*packed);
  return std::make_unique<PackedTableWithStream>(
      std::make_unique<cudf::packed_table>(
          cudf::packed_table{view, std::move(*packed)}),
      cuda::stream_ref{cudaStream_t{cudaStreamDefault}},
      numRows);
}

// Puts 'table' from source 'id' into 'queue' and wakes the consumers that
// enqueueTable() returns. Returns false if the queue refused the table, which
// then stays in 'table'.
bool enqueue(
    UcxExchangeQueue& queue,
    UcxExchangeQueue::SourceId id,
    PackedTableWithStreamPtr& table) {
  std::vector<ContinuePromise> promises;
  const bool taken = queue.enqueueTable(id, table, promises);
  for (auto& promise : promises) {
    promise.setValue();
  }
  return taken;
}

// The number of times each close race runs.
constexpr int32_t kNumRaceIterations{1'000};

} // namespace

// size() and empty() read a counter maintained under the queue's mutex rather
// than the deque, so that the Communicator progress thread can poll the depth
// lock-free. Covers that the counter stays in step with every mutation.
TEST(UcxExchangeQueueTest, sizeTracksQueuedTables) {
  UcxExchangeQueue queue{/*numberOfConsumers=*/1};
  const auto first = addSource(queue);
  const auto second = addSource(queue);
  queue.sourceOpened(first);
  queue.sourceOpened(second);
  EXPECT_EQ(queue.size(), 0);
  EXPECT_TRUE(queue.empty());

  for (int32_t expected = 1; expected <= 3; ++expected) {
    auto table = makePackedTable(100);
    ASSERT_TRUE(enqueue(queue, first, table));
    EXPECT_EQ(queue.size(), expected);
  }
  EXPECT_FALSE(queue.empty());

  bool atEnd{false};
  EXPECT_NE(dequeue(queue, atEnd), nullptr);
  EXPECT_FALSE(atEnd);
  EXPECT_EQ(queue.size(), 2);

  // A clean end leaves the queued tables to be read.
  queue.end(first, ChannelOutcome::clean());
  EXPECT_EQ(queue.size(), 2);

  // An error frees them, because a failed consumer reads nothing more.
  queue.end(second, ChannelOutcome::producerError("Producer failed"));
  EXPECT_EQ(queue.size(), 0);
  EXPECT_TRUE(queue.empty());
  EXPECT_EQ(queue.totalBytes(), 0);
}

TEST(UcxExchangeQueueTest, closeResetsSize) {
  UcxExchangeQueue queue{/*numberOfConsumers=*/1};
  const auto source = addSource(queue);
  queue.sourceOpened(source);
  for (int32_t i = 0; i < 2; ++i) {
    auto table = makePackedTable(100);
    ASSERT_TRUE(enqueue(queue, source, table));
  }
  EXPECT_EQ(queue.size(), 2);
  EXPECT_GT(queue.totalBytes(), 0);

  // close() discards whatever is still queued.
  queue.close();
  EXPECT_EQ(queue.size(), 0);
  EXPECT_TRUE(queue.empty());
  EXPECT_EQ(queue.totalBytes(), 0);
}

TEST(UcxExchangeQueueTest, cleanEndsFinishConsumer) {
  UcxExchangeQueue queue{/*numberOfConsumers=*/1};
  const auto first = addSource(queue);
  const auto second = addSource(queue);
  queue.sourceOpened(first);
  queue.sourceOpened(second);
  queue.end(first, ChannelOutcome::clean());
  queue.end(second, ChannelOutcome::clean());

  // More sources may still come.
  bool atEnd{true};
  EXPECT_EQ(dequeue(queue, atEnd), nullptr);
  EXPECT_FALSE(atEnd);

  queue.noMoreSources();
  EXPECT_EQ(dequeue(queue, atEnd), nullptr);
  EXPECT_TRUE(atEnd);
  EXPECT_EQ(queue.sourceState(first), SourceState::kEnded);
  EXPECT_EQ(queue.sourceState(second), SourceState::kEnded);
}

TEST(UcxExchangeQueueTest, noSourcesFinishesAtOnce) {
  UcxExchangeQueue queue{/*numberOfConsumers=*/1};
  queue.noMoreSources();
  bool atEnd{false};
  EXPECT_EQ(dequeue(queue, atEnd), nullptr);
  EXPECT_TRUE(atEnd);
}

TEST(UcxExchangeQueueTest, producerErrorFailsConsumer) {
  UcxExchangeQueue queue{/*numberOfConsumers=*/1};
  const auto source = addSource(queue);
  queue.noMoreSources();
  queue.sourceOpened(source);
  queue.end(source, ChannelOutcome::producerError("Injected producer error"));
  // A later end of the same source does not replace the first.
  queue.end(source, ChannelOutcome::clean());

  bool atEnd{false};
  VELOX_ASSERT_THROW(dequeue(queue, atEnd), "Injected producer error");
  EXPECT_TRUE(atEnd);
  EXPECT_EQ(queue.sourceState(source), SourceState::kEnded);
}

// A consumer that closed, for instance after a satisfied LIMIT, ignores the
// errors of the producers it no longer reads.
TEST(UcxExchangeQueueTest, errorAfterCloseIsIgnored) {
  UcxExchangeQueue queue{/*numberOfConsumers=*/1};
  const auto source = addSource(queue);
  queue.noMoreSources();
  queue.sourceOpened(source);
  queue.close();
  queue.end(source, ChannelOutcome::producerError("Injected producer error"));

  bool atEnd{false};
  EXPECT_EQ(dequeue(queue, atEnd), nullptr);
  EXPECT_TRUE(atEnd);
  EXPECT_EQ(queue.sourceState(source), SourceState::kReleased);
}

TEST(UcxExchangeQueueTest, terminalClientErrorIsNotMaskedByClose) {
  UcxExchangeQueue queue{/*numberOfConsumers=*/1};
  const auto source = addSource(queue);
  queue.sourceOpened(source);
  queue.end(
      source,
      ChannelOutcome::transportError(
          "downstream CUDA stream synchronization failed"));
  queue.close();

  bool atEnd{false};
  VELOX_ASSERT_THROW(
      dequeue(queue, atEnd), "downstream CUDA stream synchronization failed");
  EXPECT_TRUE(atEnd);
}

TEST(UcxExchangeQueueTest, closeTellsServersOfSourcesNotEnded) {
  UcxExchangeQueue queue{/*numberOfConsumers=*/1};
  const auto registered = addSource(queue);
  const auto open = addSource(queue);
  const auto ended = addSource(queue);
  queue.sourceOpened(open);
  queue.sourceOpened(ended);
  queue.end(ended, ChannelOutcome::clean());

  EXPECT_THAT(queue.close(), testing::ElementsAre(registered, open));
  EXPECT_TRUE(queue.isClosed());
  for (const auto source : {registered, open, ended}) {
    EXPECT_EQ(queue.sourceState(source), SourceState::kReleased);
  }
  // Every entry is Released already.
  EXPECT_THAT(queue.close(), testing::IsEmpty());

  // A source that fails after close() decided still tells its server.
  queue.end(open, ChannelOutcome::transportError("Injected receive failure"));
  EXPECT_TRUE(queue.mustTellServer(registered));
  EXPECT_TRUE(queue.mustTellServer(open));
  EXPECT_FALSE(queue.mustTellServer(ended));
}

TEST(UcxExchangeQueueTest, tableAfterCloseIsFreed) {
  UcxExchangeQueue queue{/*numberOfConsumers=*/1};
  const auto source = addSource(queue);
  queue.sourceOpened(source);
  queue.close();

  auto table = makePackedTable(100);
  EXPECT_FALSE(enqueue(queue, source, table));
  EXPECT_NE(table, nullptr);
  EXPECT_EQ(queue.size(), 0);
  EXPECT_EQ(queue.totalBytes(), 0);
}

TEST(UcxExchangeQueueTest, tableAfterOtherSourceFailedIsFreed) {
  UcxExchangeQueue queue{/*numberOfConsumers=*/1};
  const auto failed = addSource(queue);
  const auto running = addSource(queue);
  queue.sourceOpened(failed);
  queue.sourceOpened(running);
  queue.end(failed, ChannelOutcome::transportError("Injected receive error"));

  auto table = makePackedTable(100);
  EXPECT_FALSE(enqueue(queue, running, table));
  EXPECT_NE(table, nullptr);
  EXPECT_EQ(queue.size(), 0);
  EXPECT_EQ(queue.totalBytes(), 0);
}

TEST(UcxExchangeQueueTest, tableOfUnopenedSourceIsRefused) {
  UcxExchangeQueue queue{/*numberOfConsumers=*/1};
  {
    const auto source = addSource(queue);
    auto table = makePackedTable(100);
    EXPECT_FALSE(enqueue(queue, source, table));
    EXPECT_NE(table, nullptr);
  }
  {
    const auto source = addSource(queue);
    queue.sourceOpened(source);
    queue.end(source, ChannelOutcome::clean());
    auto table = makePackedTable(100);
    EXPECT_FALSE(enqueue(queue, source, table));
    EXPECT_NE(table, nullptr);
  }
  EXPECT_EQ(queue.size(), 0);
  EXPECT_EQ(queue.totalBytes(), 0);
}

// Only one of a clean end and a close is counted, and the consumer finishes
// without an error either way.
TEST(UcxExchangeQueueTest, cleanEndRacesClose) {
  for (int32_t i = 0; i < kNumRaceIterations; ++i) {
    UcxExchangeQueue queue{/*numberOfConsumers=*/1};
    const auto source = addSource(queue);
    queue.sourceOpened(source);
    queue.noMoreSources();

    runConcurrently(
        [&] { queue.end(source, ChannelOutcome::clean()); },
        [&] { queue.close(); });

    // close() releases an Ended entry, too.
    ASSERT_EQ(queue.sourceState(source), SourceState::kReleased);
    bool atEnd{false};
    ASSERT_EQ(dequeue(queue, atEnd), nullptr);
    ASSERT_TRUE(atEnd);
  }
}

// The first decision wins: an error decided before the close fails the
// consumer, and one that comes after it is ignored. Either way the consumer
// ends, and the source is Released.
TEST(UcxExchangeQueueTest, producerErrorRacesClose) {
  // Every dequeue that throws logs the error; keep the loop quiet.
  gflags::FlagSaver flagSaver;
  FLAGS_minloglevel = google::GLOG_FATAL;
  for (int32_t i = 0; i < kNumRaceIterations; ++i) {
    UcxExchangeQueue queue{/*numberOfConsumers=*/1};
    const auto source = addSource(queue);
    queue.sourceOpened(source);
    queue.noMoreSources();

    runConcurrently(
        [&] {
          queue.end(
              source, ChannelOutcome::producerError("Injected producer error"));
        },
        [&] { queue.close(); });

    ASSERT_EQ(queue.sourceState(source), SourceState::kReleased);
    bool atEnd{false};
    try {
      ASSERT_EQ(dequeue(queue, atEnd), nullptr);
    } catch (const VeloxException& e) {
      ASSERT_THAT(e.message(), testing::HasSubstr("Injected producer error"));
    }
    ASSERT_TRUE(atEnd);
  }
}

// A table that arrives as the consumer closes is either refused, and freed by
// its source, or taken and then freed by close().
TEST(UcxExchangeQueueTest, tableInFlightRacesClose) {
  for (int32_t i = 0; i < kNumRaceIterations; ++i) {
    UcxExchangeQueue queue{/*numberOfConsumers=*/1};
    const auto source = addSource(queue);
    queue.sourceOpened(source);
    queue.noMoreSources();

    auto table = makePackedTable(100);
    bool taken{false};
    bool keptByCaller{false};
    runConcurrently(
        [&] {
          taken = enqueue(queue, source, table);
          keptByCaller = table != nullptr;
          table.reset();
        },
        [&] { queue.close(); });

    ASSERT_NE(taken, keptByCaller);
    ASSERT_EQ(queue.size(), 0);
    ASSERT_EQ(queue.totalBytes(), 0);
    bool atEnd{false};
    ASSERT_EQ(dequeue(queue, atEnd), nullptr);
    ASSERT_TRUE(atEnd);
  }
}

// A source added after the close only tells its producer that the consumer is
// gone; the consumer does not wait for it.
TEST(UcxExchangeQueueTest, sourceAddedAfterCloseIsReleased) {
  UcxExchangeQueue queue{/*numberOfConsumers=*/1};
  const auto source = addSource(queue);
  queue.sourceOpened(source);
  queue.end(source, ChannelOutcome::clean());
  queue.noMoreSources();
  bool atEnd{false};
  EXPECT_EQ(dequeue(queue, atEnd), nullptr);
  EXPECT_TRUE(atEnd);

  queue.close();
  UcxExchangeQueue::SourceId lateSource;
  {
    std::lock_guard<std::mutex> l(queue.mutex());
    lateSource = queue.addReleasedSourceLocked();
  }
  EXPECT_EQ(queue.sourceState(lateSource), SourceState::kReleased);
  EXPECT_TRUE(queue.mustTellServer(lateSource));
  EXPECT_FALSE(queue.mustTellServer(source));
  atEnd = false;
  EXPECT_EQ(dequeue(queue, atEnd), nullptr);
  EXPECT_TRUE(atEnd);
}

} // namespace facebook::velox::ucx_exchange
