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

#include "velox/dwio/common/DirectBufferedInput.h"

#include <fmt/core.h>
#include <folly/executors/CPUThreadPoolExecutor.h>
#include <folly/executors/ManualExecutor.h>
#include <folly/io/IOBuf.h>
#include <folly/synchronization/Baton.h>
#include <gtest/gtest.h>
#include <thread>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/common/caching/FileIds.h"
#include "velox/common/file/tests/TestUtils.h"
#include "velox/common/io/IoStatistics.h"
#include "velox/common/io/Options.h"
#include "velox/common/testutil/TestValue.h"
#include "velox/dwio/common/PositionProvider.h"

using namespace facebook::velox;
using namespace facebook::velox::dwio::common;
using namespace facebook::velox::cache;
using namespace facebook::velox::memory;
using facebook::velox::common::testutil::TestValue;

namespace {

std::optional<std::string> getNext(SeekableInputStream& input) {
  const void* buf = nullptr;
  int32_t size;
  if (input.Next(&buf, &size)) {
    return std::string(
        static_cast<const char*>(buf), static_cast<size_t>(size));
  } else {
    return std::nullopt;
  }
}

// Serves IOBuf reads as chains of 'segmentSize'-byte segments, as Warm Storage
// does, and counts both kinds of reads.
class ChainedIOBufReadFile : public InMemoryReadFile {
 public:
  ChainedIOBufReadFile(
      const std::string& content,
      uint64_t segmentSize,
      bool zeroCopy)
      : InMemoryReadFile(content),
        content_(content),
        segmentSize_(segmentSize),
        zeroCopy_(zeroCopy) {}

  bool hasZeroCopyIOBufReads() const override {
    return zeroCopy_;
  }

  std::string_view pread(
      uint64_t offset,
      uint64_t length,
      void* buf,
      const FileIoContext& context = {}) const override {
    ++numCopyReads_;
    return InMemoryReadFile::pread(offset, length, buf, context);
  }

  uint64_t preadv(
      folly::Range<const common::Region*> regions,
      folly::Range<folly::IOBuf*> iobufs,
      const FileIoContext& /*context*/ = {}) const override {
    ++numIOBufReads_;
    uint64_t length = 0;
    for (size_t i = 0; i < regions.size(); ++i) {
      const auto& region = regions[i];
      folly::IOBuf chain;
      for (uint64_t pos = 0; pos < region.length; pos += segmentSize_) {
        auto segment = folly::IOBuf::copyBuffer(
            content_.data() + region.offset + pos,
            std::min(segmentSize_, region.length - pos));
        if (pos == 0) {
          chain = std::move(*segment);
        } else {
          chain.prependChain(std::move(segment));
        }
      }
      iobufs[i] = std::move(chain);
      length += region.length;
    }
    return length;
  }

  using InMemoryReadFile::pread;
  using InMemoryReadFile::preadv;

  uint64_t numCopyReads() const {
    return numCopyReads_;
  }

  uint64_t numIOBufReads() const {
    return numIOBufReads_;
  }

 private:
  const std::string content_;
  const uint64_t segmentSize_;
  const bool zeroCopy_;
  mutable std::atomic_uint64_t numCopyReads_{0};
  mutable std::atomic_uint64_t numIOBufReads_{0};
};

class DirectBufferedInputTest : public testing::Test {
 protected:
  static void SetUpTestCase() {
    TestValue::enable();
    MemoryManager::testingSetInstance(MemoryManager::Options{});
  }

  void SetUp() override {
    executor_ = std::make_unique<folly::CPUThreadPoolExecutor>(10);
    tracker_ = std::make_shared<ScanTracker>(
        "testTracker", nullptr, 256 << 10 /* 256KB */);
    rootPool_ = memoryManager()->addRootPool();
    pool_ = rootPool_->addLeafChild("DirectBufferedInputTest");
  }

  void TearDown() override {
    executor_.reset();
  }

  io::ReaderOptions makeReaderOptions(
      MemoryPool& pool,
      int32_t loadQuantum = io::ReaderOptions::kDefaultLoadQuantum) const {
    io::ReaderOptions options(&pool);
    options.setDataIoStats(dataIoStats_);
    options.setMetadataIoStats(metadataIoStats_);
    options.setLoadQuantum(loadQuantum);
    return options;
  }

  DirectBufferedInput makeInput(
      std::shared_ptr<ReadFile> readFile,
      const io::ReaderOptions& options,
      folly::Executor* executor,
      std::string_view fileName = "testFile",
      std::string_view groupName = "testGroup") const {
    auto& ids = fileIds();
    return DirectBufferedInput(
        std::move(readFile),
        MetricsLog::voidLog(),
        StringIdLease(ids, fileName),
        tracker_,
        StringIdLease(ids, groupName),
        options.dataIoStats(),
        nullptr,
        executor,
        options,
        FileIoContext{.pool = &options.memoryPool()});
  }

  const std::shared_ptr<IoStatistics> dataIoStats_{
      std::make_shared<IoStatistics>()};
  const std::shared_ptr<IoStatistics> metadataIoStats_{
      std::make_shared<IoStatistics>()};

  std::unique_ptr<folly::CPUThreadPoolExecutor> executor_;
  std::shared_ptr<MemoryPool> rootPool_;
  std::shared_ptr<MemoryPool> pool_;
  std::shared_ptr<ScanTracker> tracker_;
};

TEST_F(DirectBufferedInputTest, reset) {
  constexpr int32_t kContentSize = 4 << 20; // 4MB
  std::string content;
  content.resize(kContentSize);
  for (int32_t i = 0; i < kContentSize; ++i) {
    content[i] = static_cast<char>('a' + (i % 26));
  }

  // Test both tiny and non-tiny region sizes.
  for (const bool tinyRegion : {false, true}) {
    SCOPED_TRACE(fmt::format("tinyRegion: {}", tinyRegion));

    const uint64_t regionSize = tinyRegion
        ? DirectBufferedInput::kTinySize - 100
        : DirectBufferedInput::kTinySize + 1000;

    auto readFile = std::make_shared<InMemoryReadFile>(content);

    auto input = makeInput(
        readFile, makeReaderOptions(*pool_, 1 << 20), executor_.get());

    // First round: enqueue and load streams.
    auto stream1 = input.enqueue(common::Region{0, regionSize}, nullptr);
    auto stream2 =
        input.enqueue(common::Region{regionSize, regionSize}, nullptr);
    ASSERT_NE(stream1, nullptr);
    ASSERT_NE(stream2, nullptr);

    input.load(LogType::TEST);

    EXPECT_EQ(input.testingStreamToCoalescedLoadSize(), 2);
    EXPECT_EQ(input.testingCoalescedLoads().size(), 1);

    // Consume streams.
    auto next1 = getNext(*stream1);
    ASSERT_TRUE(next1.has_value());
    EXPECT_EQ(next1.value(), content.substr(0, regionSize));
    EXPECT_EQ(input.testingStreamToCoalescedLoadSize(), 1);
    EXPECT_EQ(input.testingCoalescedLoads().size(), 1);

    auto next2 = getNext(*stream2);
    ASSERT_TRUE(next2.has_value());
    EXPECT_EQ(next2.value(), content.substr(regionSize, regionSize));
    EXPECT_EQ(input.testingStreamToCoalescedLoadSize(), 0);
    EXPECT_EQ(input.testingCoalescedLoads().size(), 1);

    if (tinyRegion) {
      ASSERT_EQ(pool_->usedBytes(), 0);
    } else {
      ASSERT_GT(pool_->usedBytes(), 0);
    }

    stream1.reset();
    stream2.reset();

    EXPECT_EQ(input.testingStreamToCoalescedLoadSize(), 0);
    EXPECT_EQ(input.testingCoalescedLoads().size(), 1);
    ASSERT_EQ(pool_->usedBytes(), 0);

    // Reset the input.
    input.reset();
    EXPECT_EQ(input.testingStreamToCoalescedLoadSize(), 0);
    EXPECT_EQ(input.testingCoalescedLoads().size(), 0);
    ASSERT_EQ(pool_->usedBytes(), 0);

    // Second round: enqueue different regions after reset.
    auto stream3 =
        input.enqueue(common::Region{2 * regionSize, regionSize}, nullptr);
    auto stream4 =
        input.enqueue(common::Region{3 * regionSize, regionSize}, nullptr);
    ASSERT_NE(stream3, nullptr);
    ASSERT_NE(stream4, nullptr);

    input.load(LogType::TEST);

    EXPECT_EQ(input.testingStreamToCoalescedLoadSize(), 2);
    EXPECT_EQ(input.testingCoalescedLoads().size(), 1);

    auto next3 = getNext(*stream3);
    ASSERT_TRUE(next3.has_value());
    EXPECT_EQ(next3.value(), content.substr(2 * regionSize, regionSize));

    auto next4 = getNext(*stream4);
    ASSERT_TRUE(next4.has_value());
    EXPECT_EQ(next4.value(), content.substr(3 * regionSize, regionSize));

    if (tinyRegion) {
      ASSERT_EQ(pool_->usedBytes(), 0);
    } else {
      ASSERT_GT(pool_->usedBytes(), 0);
    }

    // Reset the input.
    input.reset();

    if (tinyRegion) {
      ASSERT_EQ(pool_->usedBytes(), 0);
    } else {
      ASSERT_GT(pool_->usedBytes(), 0);
    }

    EXPECT_EQ(input.testingStreamToCoalescedLoadSize(), 0);
    EXPECT_EQ(input.testingCoalescedLoads().size(), 0);

    stream3.reset();
    stream4.reset();
    ASSERT_EQ(pool_->usedBytes(), 0);
  }
}

TEST_F(DirectBufferedInputTest, queuedPrefetch) {
  folly::ManualExecutor executor;
  auto root = memoryManager()->addRootPool();
  auto leaf = root->addLeafChild("prefetch");
  std::weak_ptr<MemoryPool> weakRoot = root;
  std::weak_ptr<MemoryPool> weakLeaf = leaf;
  std::weak_ptr<CoalescedLoad> weakLoad;
  {
    auto readFile = std::make_shared<InMemoryReadFile>(std::string(4096, 'a'));
    auto input = makeInput(readFile, makeReaderOptions(*leaf), &executor);
    auto stream = input.enqueue(common::Region{0, 4096}, nullptr);
    input.load(LogType::TEST);
    ASSERT_EQ(1, input.testingCoalescedLoads().size());
    weakLoad = input.testingCoalescedLoads().front();
  }

  leaf.reset();
  root.reset();
  EXPECT_TRUE(weakLoad.expired());
  EXPECT_TRUE(weakLeaf.expired());
  EXPECT_TRUE(weakRoot.expired());
  EXPECT_EQ(1, executor.drain());
}

TEST_F(DirectBufferedInputTest, readAfterReset) {
  constexpr int32_t kContentSize = 4 << 20; // 4MB
  std::string content;
  content.resize(kContentSize);
  for (int32_t i = 0; i < kContentSize; ++i) {
    content[i] = static_cast<char>('a' + (i % 26));
  }

  // Test both tiny and non-tiny region sizes.
  for (const bool tinyRegion : {false, true}) {
    SCOPED_TRACE(fmt::format("tinyRegion: {}", tinyRegion));

    const uint64_t regionSize = tinyRegion
        ? DirectBufferedInput::kTinySize - 100
        : DirectBufferedInput::kTinySize + 1000;

    auto readFile = std::make_shared<InMemoryReadFile>(content);

    auto input = makeInput(
        readFile, makeReaderOptions(*pool_, 1 << 20), executor_.get());

    // Enqueue and load streams.
    auto stream1 = input.enqueue(common::Region{0, regionSize}, nullptr);
    auto stream2 =
        input.enqueue(common::Region{regionSize, regionSize}, nullptr);
    ASSERT_NE(stream1, nullptr);
    ASSERT_NE(stream2, nullptr);

    input.load(LogType::TEST);

    // Reset the input before reading from streams.
    input.reset();

    EXPECT_EQ(input.testingStreamToCoalescedLoadSize(), 0);
    EXPECT_EQ(input.testingCoalescedLoads().size(), 0);

    // Read from streams after reset - data should still be available.
    auto next1 = getNext(*stream1);
    ASSERT_TRUE(next1.has_value());
    EXPECT_EQ(next1.value(), content.substr(0, regionSize));
    if (tinyRegion) {
      ASSERT_EQ(pool_->usedBytes(), 0);
    } else {
      ASSERT_GT(pool_->usedBytes(), 0);
    }

    auto next2 = getNext(*stream2);
    ASSERT_TRUE(next2.has_value());
    EXPECT_EQ(next2.value(), content.substr(regionSize, regionSize));
    if (tinyRegion) {
      ASSERT_EQ(pool_->usedBytes(), 0);
    } else {
      ASSERT_GT(pool_->usedBytes(), 0);
    }

    stream1.reset();
    stream2.reset();
    while (pool_->usedBytes() > 0) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
  }
}

TEST_F(DirectBufferedInputTest, duplicateRegionsShareCoalescedRead) {
  constexpr int32_t kContentSize = 4 << 20; // 4MB
  std::string content;
  content.resize(kContentSize);
  for (int32_t i = 0; i < kContentSize; ++i) {
    content[i] = static_cast<char>(i % 251);
  }

  for (const bool tinyRegion : {false, true}) {
    SCOPED_TRACE(fmt::format("tinyRegion: {}", tinyRegion));

    const uint64_t regionSize = tinyRegion
        ? DirectBufferedInput::kTinySize - 100
        : DirectBufferedInput::kTinySize + 1000;
    auto readFile = std::make_shared<tests::utils::CountingReadFile>(content);

    auto input = makeInput(
        readFile,
        makeReaderOptions(*pool_, 1 << 20),
        /*executor=*/nullptr,
        fmt::format("duplicateRegions{}", tinyRegion),
        fmt::format("duplicateRegionsGroup{}", tinyRegion));

    auto stream1 = input.enqueue(common::Region{123, regionSize}, nullptr);
    auto stream2 = input.enqueue(common::Region{123, regionSize}, nullptr);
    ASSERT_NE(stream1, nullptr);
    ASSERT_NE(stream2, nullptr);

    const auto duplicateRegionsBefore = dataIoStats_->duplicateReadRegions();
    const auto duplicateBytesBefore = dataIoStats_->duplicateReadBytes();
    input.load(LogType::TEST);

    EXPECT_EQ(input.testingStreamToCoalescedLoadSize(), 2);
    EXPECT_EQ(input.testingCoalescedLoads().size(), 1);
    EXPECT_EQ(dataIoStats_->duplicateReadRegions() - duplicateRegionsBefore, 1);
    EXPECT_EQ(
        dataIoStats_->duplicateReadBytes() - duplicateBytesBefore, regionSize);

    auto next1 = getNext(*stream1);
    ASSERT_TRUE(next1.has_value());
    EXPECT_EQ(next1.value(), content.substr(123, regionSize));
    EXPECT_EQ(readFile->numReads(), 1);

    if (!tinyRegion) {
      auto* load = dynamic_cast<DirectCoalescedLoad*>(
          input.testingCoalescedLoads()[0].get());
      ASSERT_NE(load, nullptr);
      ASSERT_EQ(load->requests().size(), 2);
      EXPECT_EQ(load->requests()[0].buffer.sharedData, nullptr);
      EXPECT_GT(load->requests()[1].buffer.ownedData.numPages(), 0);
    }

    auto next2 = getNext(*stream2);
    ASSERT_TRUE(next2.has_value());
    EXPECT_EQ(next2.value(), content.substr(123, regionSize));
    EXPECT_EQ(readFile->numReads(), 1);
  }
}

// Shared-allocation path with a duplicate region: each region is read once and
// the duplicate shares the source's slice.
TEST_F(DirectBufferedInputTest, duplicateRegionsShareAllocationRead) {
  constexpr int32_t kContentSize = 4 << 20; // 4MB
  std::string content;
  content.resize(kContentSize);
  for (int32_t i = 0; i < kContentSize; ++i) {
    content[i] = static_cast<char>(i % 251);
  }

  // 32 regions just over a page each over-allocate ~128KB total, above the
  // shared-allocation floor.
  constexpr int32_t kNumRegions = 32;
  constexpr int32_t kRegionSize = 4'097;

  auto readFile = std::make_shared<tests::utils::CountingReadFile>(content);

  auto input = makeInput(
      readFile,
      makeReaderOptions(*pool_, 1 << 20),
      executor_.get(),
      "sharedAllocDup",
      "sharedAllocDupGroup");

  // Adjacent distinct regions, then a duplicate of region 0.
  std::vector<std::unique_ptr<SeekableInputStream>> streams;
  streams.reserve(kNumRegions);
  for (int32_t k = 0; k < kNumRegions; ++k) {
    streams.push_back(input.enqueue(
        common::Region{static_cast<uint64_t>(k) * kRegionSize, kRegionSize},
        nullptr));
    ASSERT_NE(streams.back(), nullptr);
  }
  auto dupStream = input.enqueue(common::Region{0, kRegionSize}, nullptr);
  ASSERT_NE(dupStream, nullptr);
  // Second duplicate of region 0: a 3-chain exercising the intermediate
  // duplicate (its predecessor is itself a duplicate).
  auto dupStream2 = input.enqueue(common::Region{0, kRegionSize}, nullptr);
  ASSERT_NE(dupStream2, nullptr);

  input.load(LogType::TEST);
  EXPECT_EQ(input.testingCoalescedLoads().size(), 1);

  // Source and its duplicates return the same bytes, read once.
  auto src = getNext(*streams[0]);
  ASSERT_TRUE(src.has_value());
  EXPECT_EQ(src.value(), content.substr(0, kRegionSize));
  auto dup = getNext(*dupStream);
  ASSERT_TRUE(dup.has_value());
  EXPECT_EQ(dup.value(), content.substr(0, kRegionSize));
  auto dup2 = getNext(*dupStream2);
  ASSERT_TRUE(dup2.has_value());
  EXPECT_EQ(dup2.value(), content.substr(0, kRegionSize));
  // Only the distinct regions are read; duplicates add none.
  EXPECT_EQ(readFile->numReads(), kNumRegions);

  // A non-duplicate shared-allocation stream still reads its own bytes.
  auto mid = getNext(*streams[5]);
  ASSERT_TRUE(mid.has_value());
  EXPECT_EQ(mid.value(), content.substr(5 * kRegionSize, kRegionSize));
  EXPECT_EQ(readFile->numReads(), kNumRegions);
}

TEST_F(DirectBufferedInputTest, largeDuplicateForcesSharedAllocation) {
  constexpr int32_t kRegionSize = 1 << 20;
  std::string content(kRegionSize, 'x');
  auto readFile = std::make_shared<tests::utils::CountingReadFile>(content);

  auto input = makeInput(
      readFile,
      makeReaderOptions(*pool_, kRegionSize),
      executor_.get(),
      "largeDuplicate",
      "largeDuplicateGroup");

  auto source = input.enqueue(common::Region{0, kRegionSize}, nullptr);
  auto duplicate = input.enqueue(common::Region{0, kRegionSize}, nullptr);
  ASSERT_NE(source, nullptr);
  ASSERT_NE(duplicate, nullptr);

  input.load(LogType::TEST);
  ASSERT_EQ(input.testingCoalescedLoads().size(), 1);

  EXPECT_EQ(getNext(*source), content);

  auto* load = dynamic_cast<DirectCoalescedLoad*>(
      input.testingCoalescedLoads()[0].get());
  ASSERT_NE(load, nullptr);
  ASSERT_EQ(load->requests().size(), 2);
  EXPECT_NE(load->requests()[0].buffer.sharedData, nullptr);
  EXPECT_TRUE(load->requests()[1].buffer.empty());

  EXPECT_EQ(getNext(*duplicate), content);
  EXPECT_EQ(readFile->numReads(), 1);
}

// A shared-allocation stream whose region exceeds loadQuantum reads the first
// quantum from the shared allocation and the rest into its own buffer,
// reproducing the region intact.
TEST_F(DirectBufferedInputTest, sharedAllocationStreamCrossesQuantum) {
  constexpr int32_t kContentSize = 4 << 20; // 4MB
  std::string content;
  content.resize(kContentSize);
  for (int32_t i = 0; i < kContentSize; ++i) {
    content[i] = static_cast<char>(i % 251);
  }

  // 32 non-tiny regions push overAllocatedBytes over the 64KB floor ->
  // useSharedAllocation.
  constexpr int32_t kNumSmall = 32;
  constexpr int32_t kSmallSize = 4'097;
  constexpr uint64_t kLoadQuantum = 1 << 20; // 1MB
  const uint64_t bigOffset = static_cast<uint64_t>(kNumSmall) * kSmallSize;
  constexpr uint64_t kBigSize = (1 << 20) + (512 << 10); // 1.5MB > quantum

  auto readFile = std::make_shared<tests::utils::CountingReadFile>(content);
  auto input = makeInput(
      readFile,
      makeReaderOptions(*pool_, kLoadQuantum),
      executor_.get(),
      "sharedAllocQuantum",
      "sharedAllocQuantumGroup");

  std::vector<std::unique_ptr<SeekableInputStream>> streams;
  streams.reserve(kNumSmall);
  for (int32_t k = 0; k < kNumSmall; ++k) {
    streams.push_back(input.enqueue(
        common::Region{static_cast<uint64_t>(k) * kSmallSize, kSmallSize},
        nullptr));
  }
  auto bigStream = input.enqueue(common::Region{bigOffset, kBigSize}, nullptr);
  ASSERT_NE(bigStream, nullptr);

  input.load(LogType::TEST);
  ASSERT_EQ(input.testingCoalescedLoads().size(), 1);

  // Read the whole region across the quantum boundary.
  std::string got;
  while (auto chunk = getNext(*bigStream)) {
    got += chunk.value();
  }
  EXPECT_EQ(got, content.substr(bigOffset, kBigSize));
}

// In a shared-allocation load, a tiny request is still served from its own
// 'tinyData' and a tiny duplicate gets its own copy.
TEST_F(DirectBufferedInputTest, sharedAllocationLoadServesTinyAndDuplicates) {
  constexpr int32_t kContentSize = 4 << 20; // 4MB
  std::string content;
  content.resize(kContentSize);
  for (int32_t i = 0; i < kContentSize; ++i) {
    content[i] = static_cast<char>(i % 251);
  }

  constexpr int32_t kNumSmall = 32;
  constexpr int32_t kSmallSize = 4'097; // non-tiny, drives useSharedAllocation
  constexpr int32_t kTinyLen = 100; // <= kTinySize
  const uint64_t tinyOffset = static_cast<uint64_t>(kNumSmall) * kSmallSize;

  auto readFile = std::make_shared<tests::utils::CountingReadFile>(content);
  auto input = makeInput(
      readFile,
      makeReaderOptions(*pool_, 1 << 20),
      executor_.get(),
      "sharedAllocTiny",
      "sharedAllocTinyGroup");

  std::vector<std::unique_ptr<SeekableInputStream>> streams;
  streams.reserve(kNumSmall);
  for (int32_t k = 0; k < kNumSmall; ++k) {
    streams.push_back(input.enqueue(
        common::Region{static_cast<uint64_t>(k) * kSmallSize, kSmallSize},
        nullptr));
  }
  // A tiny region plus a tiny duplicate of it, inside the shared-allocation
  // load.
  auto tinyStream =
      input.enqueue(common::Region{tinyOffset, kTinyLen}, nullptr);
  auto tinyDupStream =
      input.enqueue(common::Region{tinyOffset, kTinyLen}, nullptr);
  ASSERT_NE(tinyStream, nullptr);
  ASSERT_NE(tinyDupStream, nullptr);

  input.load(LogType::TEST);
  ASSERT_EQ(input.testingCoalescedLoads().size(), 1);

  // Non-tiny request reads from the shared allocation correctly.
  auto big = getNext(*streams[7]);
  ASSERT_TRUE(big.has_value());
  EXPECT_EQ(big.value(), content.substr(7 * kSmallSize, kSmallSize));

  // Tiny request and its duplicate both read the correct bytes from 'tinyData'.
  auto tiny = getNext(*tinyStream);
  ASSERT_TRUE(tiny.has_value());
  EXPECT_EQ(tiny.value(), content.substr(tinyOffset, kTinyLen));
  auto tinyDup = getNext(*tinyDupStream);
  ASSERT_TRUE(tinyDup.has_value());
  EXPECT_EQ(tinyDup.value(), content.substr(tinyOffset, kTinyLen));

  // Each distinct region is read once; the tiny duplicate shares its read.
  EXPECT_EQ(readFile->numReads(), kNumSmall + 1);
}

// 'useSharedAllocation' engages only when per-request page padding would waste
// more than the shared-allocation floor (kMinPages * kPageSize = 64KB). A 4097B
// region rounds to two pages, wasting ~4095B; ~16 such regions reach the floor.
TEST_F(DirectBufferedInputTest, useSharedAllocationThreshold) {
  constexpr int32_t kContentSize = 4 << 20; // 4MB
  std::string content;
  content.resize(kContentSize);
  for (int32_t i = 0; i < kContentSize; ++i) {
    content[i] = static_cast<char>(i % 251);
  }
  constexpr int32_t kRegionSize = 4'097; // non-tiny; ~4095B padding each

  auto firstRequestSharedAllocationBacked = [&](int32_t numRegions) {
    auto readFile = std::make_shared<tests::utils::CountingReadFile>(content);
    auto input = makeInput(
        readFile,
        makeReaderOptions(*pool_, 1 << 20),
        executor_.get(),
        fmt::format("sharedAllocFloor{}", numRegions),
        fmt::format("sharedAllocFloorGroup{}", numRegions));
    std::vector<std::unique_ptr<SeekableInputStream>> streams;
    streams.reserve(numRegions);
    for (int32_t k = 0; k < numRegions; ++k) {
      streams.push_back(input.enqueue(
          common::Region{static_cast<uint64_t>(k) * kRegionSize, kRegionSize},
          nullptr));
    }
    input.load(LogType::TEST);
    // Buffers are allocated on first access; touch a stream to force it.
    EXPECT_TRUE(getNext(*streams[0]).has_value());
    auto* load = dynamic_cast<DirectCoalescedLoad*>(
        input.testingCoalescedLoads()[0].get());
    EXPECT_NE(load, nullptr);
    return load->requests()[0].buffer.sharedData != nullptr;
  };

  EXPECT_FALSE(firstRequestSharedAllocationBacked(
      10)); // ~41KB over-allocated -> per-request
  EXPECT_TRUE(firstRequestSharedAllocationBacked(
      32)); // ~131KB over-allocated -> shared allocation
}

// A wide group bump-packs its non-tiny buffers into one shared allocation,
// costing far fewer pool allocations than one per request.
TEST_F(DirectBufferedInputTest, sharedAllocationReducesAllocations) {
  constexpr int32_t kContentSize = 4 << 20; // 4MB
  std::string content;
  content.resize(kContentSize);
  for (int32_t i = 0; i < kContentSize; ++i) {
    content[i] = static_cast<char>(i % 251);
  }
  constexpr int32_t kNumRegions = 32; // > shared-allocation floor
  constexpr int32_t kRegionSize = 4'097;

  auto readFile = std::make_shared<tests::utils::CountingReadFile>(content);
  auto input = makeInput(
      readFile,
      makeReaderOptions(*pool_, 1 << 20),
      executor_.get(),
      "sharedAllocs",
      "sharedAllocsGroup");

  std::vector<std::unique_ptr<SeekableInputStream>> streams;
  streams.reserve(kNumRegions);
  for (int32_t k = 0; k < kNumRegions; ++k) {
    streams.push_back(input.enqueue(
        common::Region{static_cast<uint64_t>(k) * kRegionSize, kRegionSize},
        nullptr));
  }

  const auto allocsBefore = pool_->stats().numAllocs;
  input.load(LogType::TEST);
  for (auto& stream : streams) {
    EXPECT_TRUE(getNext(*stream).has_value());
  }
  const auto allocsDelta = pool_->stats().numAllocs - allocsBefore;
  // 32 requests share one allocation -> far fewer than one allocation each.
  EXPECT_LT(allocsDelta, static_cast<uint64_t>(kNumRegions));
}

DEBUG_ONLY_TEST_F(DirectBufferedInputTest, resetInputWithBeforeLoading) {
  constexpr int32_t kContentSize = 4 << 20; // 4MB
  std::string content;
  content.resize(kContentSize);
  for (int32_t i = 0; i < kContentSize; ++i) {
    content[i] = static_cast<char>('a' + (i % 26));
  }

  // Test both tiny and non-tiny region sizes.
  for (const bool tinyRegion : {false, true}) {
    SCOPED_TRACE(fmt::format("tinyRegion: {}", tinyRegion));

    const uint64_t regionSize = tinyRegion
        ? DirectBufferedInput::kTinySize - 100
        : DirectBufferedInput::kTinySize + 1000;

    auto readFile = std::make_shared<InMemoryReadFile>(content);

    auto input = makeInput(
        readFile, makeReaderOptions(*pool_, 1 << 20), executor_.get());

    // Block the coalesced load to verify references are held.
    folly::Baton<> loadStarted;
    folly::Baton<> loadAllowed;

    SCOPED_TESTVALUE_SET(
        "facebook::velox::cache::CoalescedLoad::loadOrFuture",
        std::function<void(const CoalescedLoad*)>(
            [&](const CoalescedLoad* /*load*/) {
              loadStarted.post();
              loadAllowed.wait();
            }));

    // Enqueue and load streams.
    auto stream1 = input.enqueue(common::Region{0, regionSize}, nullptr);
    auto stream2 =
        input.enqueue(common::Region{regionSize, regionSize}, nullptr);
    ASSERT_NE(stream1, nullptr);
    ASSERT_NE(stream2, nullptr);

    ASSERT_EQ(pool_->usedBytes(), 0);
    input.load(LogType::TEST);
    ASSERT_EQ(pool_->usedBytes(), 0);

    // Wait for the load to start (but it's blocked).
    loadStarted.wait();
    ASSERT_EQ(pool_->usedBytes(), 0);

    // Verify coalesced load references are held.
    EXPECT_EQ(input.testingStreamToCoalescedLoadSize(), 2);
    EXPECT_EQ(input.testingCoalescedLoads().size(), 1);

    // Reset the input while load is pending.
    input.reset();
    ASSERT_EQ(pool_->usedBytes(), 0);

    // After reset, internal tracking should be cleared.
    EXPECT_EQ(input.testingStreamToCoalescedLoadSize(), 0);
    EXPECT_EQ(input.testingCoalescedLoads().size(), 0);

    // Allow the load to proceed but cancelled.
    loadAllowed.post();

    std::this_thread::sleep_for(std::chrono::seconds(1));
    ASSERT_EQ(pool_->usedBytes(), 0);

    // Read from streams - data should be available after load completes.
    auto next1 = getNext(*stream1);
    ASSERT_TRUE(next1.has_value());
    EXPECT_EQ(next1.value(), content.substr(0, regionSize));
    if (tinyRegion) {
      ASSERT_EQ(pool_->usedBytes(), 0);
    } else {
      ASSERT_GT(pool_->usedBytes(), 0);
    }

    auto next2 = getNext(*stream2);
    ASSERT_TRUE(next2.has_value());
    EXPECT_EQ(next2.value(), content.substr(regionSize, regionSize));
    if (tinyRegion) {
      ASSERT_EQ(pool_->usedBytes(), 0);
    } else {
      ASSERT_GT(pool_->usedBytes(), 0);
    }
    stream1.reset();
    stream2.reset();
    ASSERT_EQ(pool_->usedBytes(), 0);
  }
}

DEBUG_ONLY_TEST_F(DirectBufferedInputTest, resetInputWithAfterLoading) {
  constexpr int32_t kContentSize = 4 << 20; // 4MB
  std::string content;
  content.resize(kContentSize);
  for (int32_t i = 0; i < kContentSize; ++i) {
    content[i] = static_cast<char>('a' + (i % 26));
  }

  // Test both tiny and non-tiny region sizes.
  for (const bool tinyRegion : {false, true}) {
    SCOPED_TRACE(fmt::format("tinyRegion: {}", tinyRegion));

    const uint64_t regionSize = tinyRegion
        ? DirectBufferedInput::kTinySize - 100
        : DirectBufferedInput::kTinySize + 1000;

    auto readFile = std::make_shared<InMemoryReadFile>(content);

    auto input = makeInput(
        readFile, makeReaderOptions(*pool_, 1 << 20), executor_.get());

    // Block the coalesced load to verify references are held.
    folly::Baton<> loadStarted;
    folly::Baton<> loadAllowed;

    SCOPED_TESTVALUE_SET(
        "facebook::velox::cache::CoalescedLoad::loadOrFuture::loading",
        std::function<void(const CoalescedLoad*)>(
            [&](const CoalescedLoad* /*load*/) {
              loadStarted.post();
              loadAllowed.wait();
            }));

    // Enqueue and load streams.
    auto stream1 = input.enqueue(common::Region{0, regionSize}, nullptr);
    auto stream2 =
        input.enqueue(common::Region{regionSize, regionSize}, nullptr);
    ASSERT_NE(stream1, nullptr);
    ASSERT_NE(stream2, nullptr);

    ASSERT_EQ(pool_->usedBytes(), 0);
    input.load(LogType::TEST);
    ASSERT_EQ(pool_->usedBytes(), 0);

    // Wait for the load to start (but it's blocked).
    loadStarted.wait();
    ASSERT_EQ(pool_->usedBytes(), 0);

    // Verify coalesced load references are held.
    EXPECT_EQ(input.testingStreamToCoalescedLoadSize(), 2);
    EXPECT_EQ(input.testingCoalescedLoads().size(), 1);

    // Reset the input while load is pending.
    input.reset();
    ASSERT_EQ(pool_->usedBytes(), 0);

    // After reset, internal tracking should be cleared.
    EXPECT_EQ(input.testingStreamToCoalescedLoadSize(), 0);
    EXPECT_EQ(input.testingCoalescedLoads().size(), 0);

    // Allow the load to proceed without cancelling.
    loadAllowed.post();
    std::this_thread::sleep_for(std::chrono::seconds(1));

    // Read from streams - data should be available after load completes.
    auto next1 = getNext(*stream1);
    ASSERT_TRUE(next1.has_value());
    EXPECT_EQ(next1.value(), content.substr(0, regionSize));
    if (tinyRegion) {
      ASSERT_EQ(pool_->usedBytes(), 0);
    } else {
      ASSERT_GT(pool_->usedBytes(), 0);
    }

    auto next2 = getNext(*stream2);
    ASSERT_TRUE(next2.has_value());
    EXPECT_EQ(next2.value(), content.substr(regionSize, regionSize));
    if (tinyRegion) {
      ASSERT_EQ(pool_->usedBytes(), 0);
    } else {
      ASSERT_GT(pool_->usedBytes(), 0);
    }
    stream1.reset();
    stream2.reset();
    while (pool_->usedBytes() > 0) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
  }
}

TEST_F(DirectBufferedInputTest, preloadCalledTwice) {
  std::string content(1024, 'x');
  auto readFile = std::make_shared<InMemoryReadFile>(content);

  auto input = makeInput(
      readFile,
      makeReaderOptions(*pool_),
      executor_.get(),
      "preloadTwice",
      "preloadTwiceGroup");

  input.preload();
  ASSERT_TRUE(input.preloaded());
  VELOX_ASSERT_THROW(input.preload(), "preload() called more than once");
}

TEST_F(DirectBufferedInputTest, isBufferedWithPreload) {
  std::string content(1024, 'x');
  auto readFile = std::make_shared<InMemoryReadFile>(content);

  auto input = makeInput(
      readFile,
      makeReaderOptions(*pool_),
      executor_.get(),
      "isBufferedPreload",
      "isBufferedPreloadGroup");

  // Before preload, isBuffered should return false.
  EXPECT_FALSE(input.isBuffered(0, 100));

  input.preload();
  ASSERT_TRUE(input.preloaded());

  // After preload, isBuffered should return true.
  EXPECT_TRUE(input.isBuffered(0, 100));
  EXPECT_TRUE(input.isBuffered(500, 200));
}

TEST_F(DirectBufferedInputTest, enqueueSkipsRequestsWhenPreloaded) {
  std::string content(1024, 'x');
  auto readFile = std::make_shared<tests::utils::CountingReadFile>(content);

  auto input = makeInput(
      readFile,
      makeReaderOptions(*pool_),
      executor_.get(),
      "enqueueSkipsRequests",
      "enqueueSkipsRequestsGroup");

  ASSERT_EQ(readFile->numReads(), 0);

  input.preload();
  ASSERT_TRUE(input.preloaded());
  ASSERT_EQ(readFile->numReads(), 1);

  // After preload, enqueue should not add to requests or coalesced loads.
  auto stream = input.enqueue(common::Region{0, 100}, nullptr);
  ASSERT_NE(stream, nullptr);

  // Verify no coalesced loads were created (requests are skipped when
  // preloaded).
  EXPECT_EQ(input.testingCoalescedLoads().size(), 0);
  EXPECT_EQ(input.testingStreamToCoalescedLoadSize(), 0);

  // Stream should still be able to read data from preloaded content.
  auto next = getNext(*stream);
  ASSERT_TRUE(next.has_value());
  EXPECT_EQ(next.value(), content.substr(0, 100));

  // No additional file reads - all served from preloaded data.
  ASSERT_EQ(readFile->numReads(), 1);
}

TEST_F(DirectBufferedInputTest, preloadAfterEnqueue) {
  std::string content(1024, 'x');
  auto readFile = std::make_shared<InMemoryReadFile>(content);

  auto input = makeInput(
      readFile,
      makeReaderOptions(*pool_),
      executor_.get(),
      "preloadAfterEnqueue",
      "preloadAfterEnqueueGroup");

  input.enqueue({0, 100}, nullptr);
  VELOX_ASSERT_THROW(
      input.preload(), "preload() must be called before enqueue()");
}

TEST_F(DirectBufferedInputTest, preloadedDataWithoutPreload) {
  std::string content(1024, 'x');
  auto readFile = std::make_shared<InMemoryReadFile>(content);

  auto input = makeInput(
      readFile,
      makeReaderOptions(*pool_),
      executor_.get(),
      "preloadedDataNoPreload",
      "preloadedDataNoPreloadGroup");

  VELOX_ASSERT_THROW(
      input.preloadedData(0, 100), "preloadedData() called without preload");
}

TEST_F(DirectBufferedInputTest, preloadedDataOffsetOutOfRange) {
  std::string content(1024, 'x');
  auto readFile = std::make_shared<InMemoryReadFile>(content);

  auto input = makeInput(
      readFile,
      makeReaderOptions(*pool_),
      executor_.get(),
      "preloadedDataOOR",
      "preloadedDataOORGroup");

  input.preload();
  VELOX_ASSERT_THROW(
      input.preloadedData(1024, 100), "Offset exceeds preloaded size");
}

TEST_F(DirectBufferedInputTest, preload) {
  struct TestParam {
    uint64_t fileSize;
    std::string debugString() const {
      return fmt::format("fileSize {}", fileSize);
    }
  };
  std::vector<TestParam> testSettings = {
      // Tiny file (below kTinySize).
      {DirectBufferedInput::kTinySize - 100},
      // Non-tiny file (above kTinySize).
      {DirectBufferedInput::kTinySize + 1000},
      // Larger file.
      {1 << 20},
  };

  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());

    std::string content;
    content.resize(testData.fileSize);
    for (uint64_t i = 0; i < testData.fileSize; ++i) {
      content[i] = static_cast<char>('a' + (i % 26));
    }
    auto readFile = std::make_shared<tests::utils::CountingReadFile>(content);

    auto input = makeInput(
        readFile,
        makeReaderOptions(*pool_, 1 << 20),
        executor_.get(),
        fmt::format("preloadTest_{}", testData.fileSize),
        fmt::format("preloadGroup_{}", testData.fileSize));

    ASSERT_EQ(readFile->numReads(), 0);
    EXPECT_FALSE(input.preloaded());

    input.preload();

    EXPECT_TRUE(input.preloaded());

    ASSERT_EQ(readFile->numReads(), 1);

    // Enqueue sub-region streams and read from preloaded data.
    const uint64_t regionSize =
        std::min<uint64_t>(testData.fileSize / 2, testData.fileSize);
    auto stream1 = input.enqueue(common::Region{0, regionSize}, nullptr);
    ASSERT_NE(stream1, nullptr);

    auto next1 = getNext(*stream1);
    ASSERT_TRUE(next1.has_value());
    EXPECT_EQ(next1.value(), content.substr(0, regionSize));

    if (testData.fileSize > regionSize) {
      auto stream2 = input.enqueue(
          common::Region{regionSize, testData.fileSize - regionSize}, nullptr);
      ASSERT_NE(stream2, nullptr);

      auto next2 = getNext(*stream2);
      ASSERT_TRUE(next2.has_value());
      EXPECT_EQ(
          next2.value(),
          content.substr(regionSize, testData.fileSize - regionSize));
    }

    // No additional file reads after preload.
    ASSERT_EQ(readFile->numReads(), 1);
  }
}

TEST_F(DirectBufferedInputTest, preloadedData) {
  struct TestParam {
    uint64_t fileSize;
    uint64_t offset;
    uint64_t length;
    // Expected size of the returned range. For tiny files, this equals
    // min(length, fileSize - offset). For large files, it may be smaller
    // due to non-contiguous allocation run boundaries.
    bool expectTinyPath;
    std::string debugString() const {
      return fmt::format(
          "fileSize {}, offset {}, length {}, expectTinyPath {}",
          fileSize,
          offset,
          length,
          expectTinyPath);
    }
  };

  std::vector<TestParam> testSettings = {
      // Tiny file: read from beginning.
      {1000, 0, 500, true},
      // Tiny file: read from middle.
      {1000, 400, 200, true},
      // Tiny file: length exceeds remaining bytes.
      {1000, 800, 500, true},
      // Tiny file: length zero.
      {1000, 0, 0, true},
      // Tiny file: read last byte.
      {1000, 999, 100, true},
      // Tiny file: read entire file.
      {1000, 0, 1000, true},
      // Large file: read from beginning.
      {1 << 20, 0, 4096, false},
      // Large file: read from middle.
      {1 << 20, 100'000, 4096, false},
      // Large file: length exceeds remaining bytes.
      {1 << 20, (1 << 20) - 100, 4096, false},
      // Large file: length zero.
      {1 << 20, 0, 0, false},
      // Large file: read last byte.
      {1 << 20, (1 << 20) - 1, 100, false},
  };

  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());

    std::string content;
    content.resize(testData.fileSize);
    for (uint64_t i = 0; i < testData.fileSize; ++i) {
      content[i] = static_cast<char>('a' + (i % 26));
    }
    auto readFile = std::make_shared<tests::utils::CountingReadFile>(content);

    auto input = makeInput(
        readFile,
        makeReaderOptions(*pool_),
        executor_.get(),
        fmt::format(
            "preloadedData_{}_{}_{}",
            testData.fileSize,
            testData.offset,
            testData.length),
        fmt::format(
            "preloadedDataGroup_{}_{}_{}",
            testData.fileSize,
            testData.offset,
            testData.length));

    ASSERT_EQ(readFile->numReads(), 0);
    input.preload();
    ASSERT_EQ(readFile->numReads(), 1);

    const auto range = input.preloadedData(testData.offset, testData.length);

    // No additional file reads — preloadedData serves from memory.
    ASSERT_EQ(readFile->numReads(), 1);

    const auto expectedAvailable = std::min<uint64_t>(
        testData.length, testData.fileSize - testData.offset);

    if (testData.length == 0) {
      EXPECT_EQ(range.size(), 0);
      continue;
    }

    // For tiny files, the data is contiguous so we get all available bytes.
    // For large files, we may get fewer bytes due to allocation run boundaries.
    EXPECT_GT(range.size(), 0);
    EXPECT_LE(range.size(), expectedAvailable);
    if (testData.expectTinyPath) {
      EXPECT_EQ(range.size(), expectedAvailable);
    }

    // Verify data content matches original file.
    EXPECT_EQ(
        std::string_view(range.data(), range.size()),
        std::string_view(content.data() + testData.offset, range.size()));
  }
}

TEST_F(DirectBufferedInputTest, hasCache) {
  std::string content(1024, 'x');
  auto readFile = std::make_shared<InMemoryReadFile>(content);

  auto input = makeInput(readFile, makeReaderOptions(*pool_), executor_.get());

  ASSERT_FALSE(input.hasCache());
  VELOX_ASSERT_THROW(
      input.cacheRegion(0, 10, std::string_view("0123456789")),
      "cacheRegion requires a backing cache");
  VELOX_ASSERT_THROW(
      input.findCachedRegion(0), "findCachedRegion requires a backing cache");
}

TEST_F(DirectBufferedInputTest, fileIoContextWithIoStats) {
  io::ReaderOptions readerOptions(pool_.get());
  auto& ids = fileIds();
  auto ioStats = std::make_shared<IoStats>();
  FileIoContext fileIoContext;
  fileIoContext.ioStats = ioStats.get();

  VELOX_ASSERT_THROW(
      DirectBufferedInput(
          std::make_shared<InMemoryReadFile>(std::string("test")),
          MetricsLog::voidLog(),
          StringIdLease(ids, "testFile"),
          tracker_,
          StringIdLease(ids, "testGroup"),
          dataIoStats_,
          ioStats,
          executor_.get(),
          readerOptions,
          std::move(fileIoContext)),
      "FileIoContext ioStats must be null: the input takes ioStats as a parameter");
}

TEST_F(DirectBufferedInputTest, readGapTracking) {
  constexpr int32_t kContentSize = 1 << 20; // 1MB
  std::string content(kContentSize, 'x');
  auto readFile = std::make_shared<InMemoryReadFile>(content);

  struct TestCase {
    std::vector<common::Region> regions;
    uint64_t expectedGapCount;
    uint64_t expectedGapSum;
    uint64_t expectedGapMin;
    uint64_t expectedGapMax;
    std::string debugString() const {
      return fmt::format(
          "regions {}, expectedGapCount {}", regions.size(), expectedGapCount);
    }
  };

  std::vector<TestCase> testCases = {
      // Scattered regions: gaps of 9'900 and 39'900 bytes.
      {{{0, 100}, {10'000, 100}, {50'000, 100}}, 2, 49'800, 9'900, 39'900},
      // Contiguous regions: no gaps.
      {{{0, 100}, {100, 100}, {200, 100}},
       0,
       0,
       std::numeric_limits<uint64_t>::max(),
       0},
  };

  for (const auto& testCase : testCases) {
    SCOPED_TRACE(testCase.debugString());

    auto ioStats = std::make_shared<IoStatistics>();
    io::ReaderOptions readerOptions(pool_.get());
    readerOptions.setDataIoStats(ioStats);
    readerOptions.setMetadataIoStats(std::make_shared<IoStatistics>());
    readerOptions.setMaxCoalesceDistance(0);

    // Gaps are recorded synchronously in load(). Without an executor, no
    // prefetch outlives 'input'.
    auto input = makeInput(
        readFile,
        readerOptions,
        /*executor=*/nullptr,
        fmt::format("file_{}", testCase.expectedGapCount),
        fmt::format("group_{}", testCase.expectedGapCount));

    for (const auto& region : testCase.regions) {
      input.enqueue(region, nullptr);
    }
    input.load(LogType::TEST);

    EXPECT_EQ(ioStats->readGap().count(), testCase.expectedGapCount);
    EXPECT_EQ(ioStats->readGap().sum(), testCase.expectedGapSum);
    EXPECT_EQ(ioStats->readGap().min(), testCase.expectedGapMin);
    EXPECT_EQ(ioStats->readGap().max(), testCase.expectedGapMax);
  }
}

// Zero-copy loads hand out the file's IOBuf segments without copying them,
// charge them to the pool while they are alive, and serve duplicates, tiny
// regions and quanta past the first load from IOBufs too. Without both the
// option and file support, loads copy into pool memory as before.
TEST_F(DirectBufferedInputTest, zeroCopyIOBufReads) {
  constexpr int32_t kContentSize = 4 << 20; // 4MB
  std::string content;
  content.resize(kContentSize);
  for (int32_t i = 0; i < kContentSize; ++i) {
    content[i] = static_cast<char>(i % 251);
  }
  constexpr uint64_t kSegmentSize = 1'000;
  constexpr uint64_t kLoadQuantum = 1 << 20; // 1MB

  // The last region is longer than the quantum, so its second quantum is read
  // by the stream itself.
  const std::vector<common::Region> regions{
      {100, 500},
      {10'000, 20'000},
      {10'000, 20'000},
      {100'000, kLoadQuantum + (512 << 10)},
  };

  struct TestCase {
    bool option;
    bool fileSupport;
    folly::Executor* executor;
  };
  // The executor case runs last: it joins the executor so that no prefetch
  // still holds a load when the pool is checked.
  for (const auto& testCase : std::vector<TestCase>{
           {true, true, nullptr},
           {true, false, nullptr},
           {false, true, nullptr},
           {true, true, executor_.get()}}) {
    SCOPED_TRACE(
        fmt::format(
            "option: {}, fileSupport: {}, executor: {}",
            testCase.option,
            testCase.fileSupport,
            testCase.executor != nullptr));
    const bool zeroCopy = testCase.option && testCase.fileSupport;
    auto ioStats = std::make_shared<IoStatistics>();
    {
      auto readFile = std::make_shared<ChainedIOBufReadFile>(
          content, kSegmentSize, testCase.fileSupport);
      io::ReaderOptions readerOptions(pool_.get());
      readerOptions.setDataIoStats(ioStats);
      readerOptions.setMetadataIoStats(metadataIoStats_);
      readerOptions.setLoadQuantum(kLoadQuantum);
      readerOptions.setZeroCopyIOBufReads(testCase.option);
      auto& ids = fileIds();
      StringIdLease fileId(ids, "zeroCopyFile");
      StringIdLease groupId(ids, "zeroCopyGroup");
      DirectBufferedInput input(
          readFile,
          MetricsLog::voidLog(),
          std::move(fileId),
          tracker_,
          std::move(groupId),
          ioStats,
          nullptr,
          testCase.executor,
          readerOptions,
          FileIoContext{.pool = &readerOptions.memoryPool()});
      EXPECT_EQ(input.zeroCopyIOBufReads(), zeroCopy);

      std::vector<std::unique_ptr<SeekableInputStream>> streams;
      for (const auto& region : regions) {
        streams.push_back(input.enqueue(region, nullptr));
      }
      input.load(LogType::TEST);
      ASSERT_EQ(input.testingCoalescedLoads().size(), 1);

      // Each region reads back whole. Zero-copy runs end at segment
      // boundaries.
      for (size_t i = 0; i < regions.size(); ++i) {
        std::string got;
        while (auto run = getNext(*streams[i])) {
          if (zeroCopy) {
            EXPECT_LE(run->size(), kSegmentSize);
          }
          got += run.value();
        }
        EXPECT_EQ(got, content.substr(regions[i].offset, regions[i].length));
      }

      // Seeking back restarts the segment search from the head.
      std::vector<uint64_t> position{10};
      PositionProvider provider(position);
      streams[1]->seekToPosition(provider);
      const auto run = getNext(*streams[1]).value();
      EXPECT_EQ(run, content.substr(10'010, run.size()));
      if (zeroCopy) {
        EXPECT_EQ(run.size(), kSegmentSize - 10);
      }

      if (zeroCopy) {
        // One IOBuf read for the load and one for the second quantum.
        EXPECT_EQ(readFile->numCopyReads(), 0);
        EXPECT_EQ(readFile->numIOBufReads(), 2);

        // The duplicate is not read again.
        const uint64_t bigBytes = regions[3].length;
        const auto numSegments = [&](uint64_t bytes) {
          return (bytes + kSegmentSize - 1) / kSegmentSize;
        };
        EXPECT_EQ(
            ioStats->zeroCopySegmentBytes().sum(), 500 + 20'000 + bigBytes);
        EXPECT_EQ(
            ioStats->zeroCopySegmentBytes().count(),
            1 + 20 + numSegments(kLoadQuantum) +
                numSegments(bigBytes - kLoadQuantum));
        EXPECT_EQ(ioStats->rawBytesRead(), 500 + 20'000 + bigBytes);

        // The streams hold the load and the second quantum, both charged to
        // the pool.
        EXPECT_GE(pool_->usedBytes(), 500 + 20'000 + bigBytes);
      } else {
        EXPECT_GT(readFile->numCopyReads(), 0);
        EXPECT_EQ(readFile->numIOBufReads(), 0);
        EXPECT_EQ(ioStats->zeroCopySegmentBytes().count(), 0);
      }
      streams.clear();
    }
    if (testCase.executor != nullptr) {
      executor_->join();
    }
    EXPECT_EQ(pool_->usedBytes(), 0);
  }
}

} // namespace
