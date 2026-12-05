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

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/common/caching/FileIds.h"
#include "velox/common/caching/tests/CacheTestUtil.h"
#include "velox/common/file/FileSystems.h"
#include "velox/common/file/tests/FaultyFileSystem.h"
#include "velox/common/memory/Memory.h"
#include "velox/common/testutil/TempDirectoryPath.h"
#include "velox/common/testutil/TestValue.h"

#include <fcntl.h>
#include <atomic>
#include <thread>

#include <folly/executors/IOThreadPoolExecutor.h>
#include <folly/executors/QueuedImmediateExecutor.h>
#include <folly/synchronization/Baton.h>
#include <glog/logging.h>
#include <gtest/gtest.h>
#include <re2/re2.h>

using namespace facebook::velox;
using namespace facebook::velox::cache;
using namespace facebook::velox::common::testutil;
using namespace facebook::velox::tests::utils;

using facebook::velox::memory::MemoryAllocator;

DECLARE_bool(velox_ssd_odirect);
DECLARE_bool(velox_ssd_verify_write);

// Represents an entry written to SSD.
struct TestEntry {
  FileCacheKey key;
  uint64_t ssdOffset;
  int32_t size;

  TestEntry(FileCacheKey _key, uint64_t _ssdOffset, int32_t _size)
      : key(_key), ssdOffset(_ssdOffset), size(_size) {}
};

class SsdFileTest : public testing::Test {
 protected:
  static constexpr int64_t kMB = 1 << 20;

  void SetUp() override {
    TestValue::enable();
    filesystems::registerLocalFileSystem();
    registerFaultyFileSystem();
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
  }

  void TearDown() override {
    if (ssdFile_) {
      ssdFileHelper_->deleteFile();
    }
    if (cache_) {
      cache_->shutdown();
    }
    fileIds().testingReset();
  }

  void initializeCache(
      int64_t ssdBytes = 0,
      uint64_t checkpointIntervalBytes = 0,
      bool checksumEnabled = false,
      bool checksumReadVerificationEnabled = false,
      bool disableFileCow = false,
      bool enableFaultInjection = false) {
    // tmpfs does not support O_DIRECT, so turn this off for testing.
    FLAGS_velox_ssd_odirect = false;
    cache_ = AsyncDataCache::create(memory::memoryManager()->allocator());
    cacheHelper_ =
        std::make_unique<cache::test::AsyncDataCacheTestHelper>(cache_.get());
    fileName_ = StringIdLease(fileIds(), "fileInStorage");
    tempDirectory_ = TempDirectoryPath::create(enableFaultInjection);
    initializeSsdFile(
        ssdBytes,
        checkpointIntervalBytes,
        checksumEnabled,
        checksumReadVerificationEnabled,
        disableFileCow);
  }

  void initializeSsdFile(
      int64_t ssdBytes = 0,
      uint64_t checkpointIntervalBytes = 0,
      bool checksumEnabled = false,
      bool checksumReadVerificationEnabled = false,
      bool disableFileCow = false,
      uint64_t maxEntries = 0) {
    SsdFile::Config config(
        fmt::format("{}/ssdtest", tempDirectory_->getPath()),
        0, // shardId
        bits::roundUp(ssdBytes, SsdFile::kRegionSize) / SsdFile::kRegionSize,
        checkpointIntervalBytes,
        disableFileCow,
        checksumEnabled,
        checksumReadVerificationEnabled,
        maxEntries,
        ssdExecutor());
    ssdFile_ = std::make_unique<SsdFile>(config);
    if (ssdFile_ != nullptr) {
      ssdFileHelper_ =
          std::make_unique<cache::test::SsdFileTestHelper>(ssdFile_.get());
    }
  }

  // Corrupts the file by invalidate the last 1/10th of its content.
  void corruptSsdFile(const std::string& path) {
    const auto fd = ::open(path.c_str(), O_WRONLY);
    const auto size = ::lseek(fd, 0, SEEK_END);
    ASSERT_EQ(ftruncate(fd, size / 10 * 9), 0);
    ASSERT_EQ(ftruncate(fd, size), 0);
  }

  static void initializeContents(int64_t sequence, memory::Allocation& alloc) {
    bool first = true;
    for (int32_t i = 0; i < alloc.numRuns(); ++i) {
      memory::Allocation::PageRun run = alloc.runAt(i);
      int64_t* ptr = reinterpret_cast<int64_t*>(run.data());
      int32_t numWords =
          run.numPages() * memory::AllocationTraits::kPageSize / sizeof(void*);
      for (int32_t offset = 0; offset < numWords; offset++) {
        if (first) {
          ptr[offset] = sequence;
          first = false;
        } else {
          ptr[offset] = offset + sequence;
        }
      }
    }
  }

  // Checks that the contents are consistent with what is set in
  // initializeContents.
  static void checkContents(
      const memory::Allocation& alloc,
      int32_t numBytes,
      bool expectEqual = true) {
    bool first = true;
    int64_t sequence;
    int32_t bytesChecked = sizeof(int64_t);
    for (int32_t i = 0; i < alloc.numRuns(); ++i) {
      memory::Allocation::PageRun run = alloc.runAt(i);
      int64_t* ptr = reinterpret_cast<int64_t*>(run.data());
      int32_t numWords =
          run.numPages() * memory::AllocationTraits::kPageSize / sizeof(void*);
      for (int32_t offset = 0; offset < numWords; offset++) {
        if (first) {
          sequence = ptr[offset];
          first = false;
        } else {
          bytesChecked += sizeof(int64_t);
          if (bytesChecked >= numBytes) {
            return;
          }
          if (expectEqual) {
            ASSERT_EQ(ptr[offset], offset + sequence);
          } else {
            ASSERT_NE(ptr[offset], offset + sequence);
          }
        }
      }
    }
  }

  static folly::IOThreadPoolExecutor* ssdExecutor() {
    static std::unique_ptr<folly::IOThreadPoolExecutor> ssdExecutor =
        std::make_unique<folly::IOThreadPoolExecutor>(20);
    return ssdExecutor.get();
  }

  // Gets consecutive entries from file 'fileId' starting at 'startOffset' with
  // sizes between 'minSize' and 'maxSize'. Sizes start at 'minSize' and double
  // each time and go back to 'minSize' after exceeding 'maxSize'. This stops
  // after the total size has exceeded 'totalSize'. The entries are returned as
  // pins. The pins are exclusive for newly created entries and shared for
  // existing ones. New entries are deterministically initialized from 'fileId'
  // and the entry's offset.
  std::vector<CachePin> makePins(
      uint64_t fileId,
      uint64_t startOffset,
      int32_t minSize,
      int32_t maxSize,
      int64_t totalSize) {
    auto offset = startOffset;
    int64_t bytesFromCache = 0;
    auto size = minSize;
    std::vector<CachePin> pins;
    while (bytesFromCache < totalSize) {
      pins.push_back(
          cache_->findOrCreate(RawFileCacheKey{fileId, offset}, size));
      bytesFromCache += size;
      EXPECT_FALSE(pins.back().empty());
      auto entry = pins.back().entry();
      if (entry && entry->isExclusive()) {
        initializeContents(fileId + offset, entry->nonContiguousData());
      }
      offset += size;
      size *= 2;
      if (size > maxSize) {
        size = minSize;
      }
    }
    return pins;
  }

  std::vector<SsdPin> pinAllRegions(const std::vector<TestEntry>& entries) {
    std::vector<SsdPin> pins;
    int32_t lastRegion = -1;
    for (auto& entry : entries) {
      if (entry.ssdOffset / SsdFile::kRegionSize != lastRegion) {
        lastRegion = entry.ssdOffset / SsdFile::kRegionSize;
        pins.push_back(
            ssdFile_->find(RawFileCacheKey{fileName_.id(), entry.key.offset}));
        EXPECT_FALSE(pins.back().empty());
      }
    }
    return pins;
  }

  void readAndCheckPins(const std::vector<CachePin>& pins) {
    std::vector<SsdPin> ssdPins;
    ssdPins.reserve(pins.size());
    for (auto& pin : pins) {
      ssdPins.push_back(ssdFile_->find(
          RawFileCacheKey{
              pin.entry()->key().fileNum.id(), pin.entry()->key().offset}));
      EXPECT_FALSE(ssdPins.back().empty());
    }
    ssdFile_->load(ssdPins, pins);
    for (auto& pin : pins) {
      checkContents(pin.entry()->nonContiguousData(), pin.entry()->size());
    }
  }

  void checkEvictionBlocked(
      std::vector<TestEntry>& allEntries,
      uint64_t ssdSize) {
    auto ssdPins = pinAllRegions(allEntries);
    auto pins = makePins(fileName_.id(), ssdSize, 4096, 2048 * 1025, 62 * kMB);
    ssdFile_->write(pins);
    // Only Some pins get written because space cannot be cleared
    // because all regions are pinned. The file will not give out new
    // pins so that this situation is not continued
    EXPECT_TRUE(
        ssdFile_->find(RawFileCacheKey{fileName_.id(), ssdSize}).empty());
    int32_t numWritten = 0;
    for (auto& pin : pins) {
      if (pin.entry()->ssdFile()) {
        ++numWritten;
        allEntries.emplace_back(
            pin.entry()->key(), pin.entry()->ssdOffset(), pin.entry()->size());
      }
    }
    EXPECT_LT(numWritten, pins.size());
    // vector::clear() does not guarantee the release order; we need to clear
    // the pins in the correct order explicitly.
    for (auto& pin : ssdPins) {
      pin.clear();
    }
    ssdPins.clear();

    // The pins were cleared and the file is no longer suspended. Check that the
    // entry that was not found is found now.
    EXPECT_FALSE(
        ssdFile_->find(RawFileCacheKey{fileName_.id(), ssdSize}).empty());

    pins.erase(pins.cbegin(), pins.cbegin() + numWritten);
    ssdFile_->write(pins);
    for (auto& pin : pins) {
      if (pin.entry()->ssdFile()) {
        allEntries.emplace_back(
            pin.entry()->key(), pin.entry()->ssdOffset(), pin.entry()->size());
      }
    }
    // Clear the pins and read back. Clear must complete before
    // makePins so that there are no pre-existing exclusive pins for the same
    // key.
    pins.clear();
    pins = makePins(fileName_.id(), ssdSize, 4096, 2048 * 1025, 62 * kMB);
    readAndCheckPins(pins);
  }

  // Reads back the found entries and check their contents, return the number of
  // entries found.
  int32_t checkEntries(
      const std::vector<TestEntry>& entries,
      bool expectEqual = true) {
    int32_t numFound = 0;
    for (auto& entry : entries) {
      std::vector<CachePin> pins;
      pins.push_back(cache_->findOrCreate(
          RawFileCacheKey{entry.key.fileNum.id(), entry.key.offset},
          entry.size));
      if (pins.back().entry()->isExclusive()) {
        std::vector<SsdPin> ssdPins;
        ssdPins.push_back(ssdFile_->find(
            RawFileCacheKey{entry.key.fileNum.id(), entry.key.offset}));
        if (!ssdPins.back().empty()) {
          ++numFound;
          ssdFile_->load(ssdPins, pins);
          checkContents(
              pins[0].entry()->nonContiguousData(),
              pins[0].entry()->size(),
              expectEqual);
        }
      }
    }
    return numFound;
  }

  std::shared_ptr<TempDirectoryPath> tempDirectory_;

  std::shared_ptr<AsyncDataCache> cache_;
  std::unique_ptr<cache::test::AsyncDataCacheTestHelper> cacheHelper_;
  StringIdLease fileName_;

  std::unique_ptr<SsdFile> ssdFile_;
  std::unique_ptr<cache::test::SsdFileTestHelper> ssdFileHelper_;
};

TEST_F(SsdFileTest, writeAndRead) {
  constexpr int64_t kSsdSize = 16 * SsdFile::kRegionSize;
  std::vector<TestEntry> allEntries;
  initializeCache(kSsdSize);
  FLAGS_velox_ssd_verify_write = true;
  for (auto startOffset = 0; startOffset <= kSsdSize - SsdFile::kRegionSize;
       startOffset += SsdFile::kRegionSize) {
    auto pins =
        makePins(fileName_.id(), startOffset, 4096, 2048 * 1025, 62 * kMB);
    ssdFile_->write(pins);
    for (auto& pin : pins) {
      EXPECT_EQ(ssdFile_.get(), pin.entry()->ssdFile());
      allEntries.emplace_back(
          pin.entry()->key(), pin.entry()->ssdOffset(), pin.entry()->size());
    };
  }

  // The SsdFile is almost full and the memory cache has the last batch written
  // and a few entries from the batch before that.
  // We read back the same batches and check
  // contents.
  for (auto startOffset = 0; startOffset <= kSsdSize - SsdFile::kRegionSize;
       startOffset += SsdFile::kRegionSize) {
    auto pins =
        makePins(fileName_.id(), startOffset, 4096, 2048 * 1025, 62 * kMB);
    readAndCheckPins(pins);
  }
  checkEvictionBlocked(allEntries, kSsdSize);
  // We rewrite the cache with new entries.

  for (auto startOffset = kSsdSize + SsdFile::kRegionSize;
       startOffset <= kSsdSize * 2;
       startOffset += SsdFile::kRegionSize) {
    auto pins =
        makePins(fileName_.id(), startOffset, 4096, 2048 * 1025, 62 * kMB);
    ssdFile_->write(pins);
    for (auto& pin : pins) {
      EXPECT_EQ(ssdFile_.get(), pin.entry()->ssdFile());
      allEntries.emplace_back(
          pin.entry()->key(), pin.entry()->ssdOffset(), pin.entry()->size());
    }
  }

  // We check how many entries are found. The earliest writes will have been
  // evicted. We read back the found entries and check their contents.
  for (auto& entry : allEntries) {
    std::vector<CachePin> pins;

    pins.push_back(cache_->findOrCreate(
        RawFileCacheKey{fileName_.id(), entry.key.offset}, entry.size));
    if (pins.back().entry()->isExclusive()) {
      std::vector<SsdPin> ssdPins;

      ssdPins.push_back(
          ssdFile_->find(RawFileCacheKey{fileName_.id(), entry.key.offset}));
      if (!ssdPins.back().empty()) {
        ssdFile_->load(ssdPins, pins);
        checkContents(
            pins[0].entry()->nonContiguousData(), pins[0].entry()->size());
      }
    }
  }

  // Test cache writes with different iobufs sizes.
  for (int numPins : {0, 1, IOV_MAX - 1, IOV_MAX, IOV_MAX + 1}) {
    SCOPED_TRACE(fmt::format("numPins: {}", numPins));
    auto pins = makePins(fileName_.id(), 0, 4096, 4096, 4096 * numPins);
    EXPECT_EQ(pins.size(), numPins);
    ssdFile_->write(pins);
    readAndCheckPins(pins);
    pins.clear();
  }
}

// Reproduces the race between a write and region eviction. The disk write in
// SsdFile::write() runs outside of 'mutex_'. Without the region pinning in
// getSpace(), a concurrent writer can pick the in-flight region as an
// eviction candidate, clear it and write its own data into the same byte
// range, so the entries registered by one of the writers point at bytes
// overwritten by the other. The first writer is blocked between getSpace()
// and its disk write, while a second writer fails to fit in the region and
// triggers eviction. Checksum read verification turns the clobbered reads
// into errors.
DEBUG_ONLY_TEST_F(SsdFileTest, writeRacingWithEviction) {
  // A single region so that the second write can only proceed by evicting
  // the region the first write is using.
  constexpr int64_t kSsdSize = SsdFile::kRegionSize;
  initializeCache(
      kSsdSize,
      0,
      /*checksumEnabled=*/true,
      /*checksumReadVerificationEnabled=*/true);

  folly::Baton<> writerReached;
  folly::Baton<> evictionDone;
  std::atomic<bool> hookFired{false};
  SCOPED_TESTVALUE_SET(
      "facebook::velox::cache::SsdFile::write",
      std::function<void(const SsdFile*)>([&](const SsdFile*) {
        // Block only the first writer; the second write call must proceed.
        if (hookFired.exchange(true)) {
          return;
        }
        writerReached.post();
        evictionDone.wait();
      }));

  // The first batch nearly fills the region, leaving less space than the
  // second batch's smallest entry.
  auto firstPins = makePins(fileName_.id(), 0, 4096, 2048 * 1025, 62 * kMB);
  std::thread firstWriter([&]() { ssdFile_->write(firstPins); });
  writerReached.wait();

  // The first writer is now blocked after reserving space, before its disk
  // write. This batch does not fit in the region's remaining space, so the
  // write can only proceed by evicting the region under write.
  auto secondPins =
      makePins(fileName_.id(), 1024 * kMB, 4 * kMB, 4 * kMB, 8 * kMB);
  ssdFile_->write(secondPins);
  evictionDone.post();
  firstWriter.join();

  // Read back every entry that was registered on SSD. Without the region
  // pinning, the second batch's entries point at bytes overwritten by the
  // first writer and fail checksum verification.
  int32_t numCorruptions = 0;
  auto verifyPins = [&](std::vector<CachePin>& pins) {
    for (auto& pin : pins) {
      if (pin.entry()->ssdFile() == nullptr) {
        continue;
      }
      auto ssdPin = ssdFile_->find(
          RawFileCacheKey{
              pin.entry()->key().fileNum.id(), pin.entry()->key().offset});
      if (ssdPin.empty()) {
        continue;
      }
      std::vector<SsdPin> ssdPins;
      ssdPins.push_back(std::move(ssdPin));
      std::vector<CachePin> cachePins;
      cachePins.push_back(std::move(pin));
      try {
        ssdFile_->load(ssdPins, cachePins);
      } catch (const VeloxException&) {
        ++numCorruptions;
      }
    }
  };
  verifyPins(firstPins);
  verifyPins(secondPins);

  EXPECT_EQ(numCorruptions, 0);
  SsdCacheStats stats;
  ssdFile_->updateStats(stats);
  EXPECT_EQ(stats.readSsdCorruptions, 0);
}

TEST_F(SsdFileTest, checkpoint) {
  constexpr int64_t kSsdSize = 16 * SsdFile::kRegionSize;
  const uint64_t checkpointIntervalBytes = 5 * SsdFile::kRegionSize;
  const auto fileNameAlt = StringIdLease(fileIds(), "fileInStorageAlt");
  FLAGS_velox_ssd_verify_write = true;
  initializeCache(kSsdSize, checkpointIntervalBytes);

  std::vector<TestEntry> allEntries;
  for (auto startOffset = 0; startOffset <= kSsdSize - SsdFile::kRegionSize;
       startOffset += SsdFile::kRegionSize) {
    auto pins =
        makePins(fileName_.id(), startOffset, 4096, 2048 * 1025, 62 * kMB);
    // Each region has one entry from `fileNameAlt`.
    pins.push_back(cache_->findOrCreate(
        RawFileCacheKey{fileNameAlt.id(), (uint64_t)startOffset}, 1024));
    ssdFile_->write(pins);
    for (auto& pin : pins) {
      EXPECT_EQ(ssdFile_.get(), pin.entry()->ssdFile());
      allEntries.emplace_back(
          pin.entry()->key(), pin.entry()->ssdOffset(), pin.entry()->size());
    };
    readAndCheckPins(pins);
  }
  const auto originalRegionScores = ssdFileHelper_->copyScores();
  EXPECT_EQ(originalRegionScores.size(), 16);

  // Re-initialize SSD file from checkpoint.
  ssdFile_->checkpoint(true);
  initializeSsdFile(kSsdSize, checkpointIntervalBytes);
  const auto recoveredRegionScores = ssdFileHelper_->copyScores();
  EXPECT_EQ(recoveredRegionScores.size(), 16);
  EXPECT_EQ(originalRegionScores, recoveredRegionScores);

  // Reconstruct cache pins and check the recovered content from cache file.
  for (auto startOffset = 0; startOffset <= kSsdSize - SsdFile::kRegionSize;
       startOffset += SsdFile::kRegionSize) {
    auto pins =
        makePins(fileName_.id(), startOffset, 4096, 2048 * 1025, 62 * kMB);
    pins.push_back(cache_->findOrCreate(
        RawFileCacheKey{fileNameAlt.id(), (uint64_t)startOffset}, 1024));
    readAndCheckPins(pins);
  }
  // All entries can be found.
  auto numEntriesFound = checkEntries(allEntries);
  EXPECT_EQ(numEntriesFound, allEntries.size());

  // Test removeFileEntries.
  folly::F14FastSet<uint64_t> filesToRemove{fileName_.id()};
  folly::F14FastSet<uint64_t> filesRetained{};
  SsdCacheStats stats;
  ssdFile_->updateStats(stats);
  EXPECT_EQ(stats.entriesAgedOut, 0);
  EXPECT_EQ(stats.regionsAgedOut, 0);
  EXPECT_EQ(stats.regionsEvicted, 0);

  // Block eviction.
  auto ssdPins = pinAllRegions(allEntries);
  ssdFile_->removeFileEntries(filesToRemove, filesRetained);
  EXPECT_EQ(ssdFileHelper_->numWritableRegions(), 0);
  EXPECT_EQ(filesRetained.size(), 1);
  numEntriesFound = checkEntries(allEntries);
  EXPECT_EQ(numEntriesFound, allEntries.size());
  auto prevStats = stats;
  stats.clear();
  ssdFile_->updateStats(stats);
  EXPECT_EQ(stats.entriesAgedOut - prevStats.entriesAgedOut, 0);
  EXPECT_EQ(stats.regionsAgedOut - prevStats.regionsAgedOut, 0);
  EXPECT_EQ(stats.regionsEvicted - prevStats.regionsEvicted, 0);

  // Unblock eviction.
  ssdPins.clear();
  filesRetained.clear();
  ssdFile_->removeFileEntries(filesToRemove, filesRetained);
  // All regions have been evicted and marked as writable.
  EXPECT_EQ(ssdFileHelper_->numWritableRegions(), 16);
  EXPECT_EQ(filesRetained.size(), 0);
  numEntriesFound = checkEntries(allEntries);
  EXPECT_EQ(numEntriesFound, 0);
  prevStats = stats;
  stats.clear();
  ssdFile_->updateStats(stats);
  EXPECT_EQ(
      stats.entriesAgedOut - prevStats.entriesAgedOut, allEntries.size() - 16);
  EXPECT_EQ(stats.regionsAgedOut - prevStats.regionsAgedOut, 16);
  EXPECT_EQ(stats.regionsEvicted - prevStats.regionsEvicted, 16);

  // Re-initialize SSD file from checkpoint. Since all regions were evicted, no
  // entries should be found.
  initializeSsdFile(kSsdSize, checkpointIntervalBytes);
  numEntriesFound = checkEntries(allEntries);
  EXPECT_EQ(numEntriesFound, 0);
}

TEST_F(SsdFileTest, fileCorruption) {
  constexpr int64_t kSsdSize = 16 * SsdFile::kRegionSize;
  const uint64_t checkpointIntervalBytes = 5 * SsdFile::kRegionSize;
  FLAGS_velox_ssd_verify_write = true;

  const auto populateCache = [&](std::vector<TestEntry>& entries) {
    entries.clear();
    for (auto startOffset = 0; startOffset <= kSsdSize - SsdFile::kRegionSize;
         startOffset += SsdFile::kRegionSize) {
      auto pins =
          makePins(fileName_.id(), startOffset, 4096, 2048 * 1025, 62 * kMB);
      ssdFile_->write(pins);
      for (auto& pin : pins) {
        EXPECT_EQ(ssdFile_.get(), pin.entry()->ssdFile());
        entries.emplace_back(
            pin.entry()->key(), pin.entry()->ssdOffset(), pin.entry()->size());
      };
    }
  };

  // Initialize cache with checksum write enabled.
  initializeCache(kSsdSize, checkpointIntervalBytes, true, true);
  std::vector<TestEntry> allEntries;
  populateCache(allEntries);
  // All entries can be found.
  EXPECT_EQ(checkEntries(allEntries), allEntries.size());
  SsdCacheStats stats;
  ssdFile_->updateStats(stats);
  EXPECT_EQ(stats.readSsdCorruptions, 0);

  // Corrupt the SSD file, initialize the cache from checkpoint without read
  // verification.
  ssdFile_->checkpoint(true);
  corruptSsdFile(fmt::format("{}/ssdtest", tempDirectory_->getPath()));
  initializeSsdFile(kSsdSize, checkpointIntervalBytes, true, false);
  // Cache can be loaded but the data of the last part is corrupted.
  EXPECT_EQ(checkEntries({allEntries.begin(), allEntries.begin() + 100}), 100);
  EXPECT_EQ(
      checkEntries({allEntries.end() - 100, allEntries.end()}, false), 100);
  // Corrupt the SSD file, initialize the cache from checkpoint with read
  // verification enabled.
  ssdFile_->checkpoint(true);
  initializeSsdFile(kSsdSize, checkpointIntervalBytes, true, true);
  // Entries at the front are still loadable.
  EXPECT_EQ(checkEntries({allEntries.begin(), allEntries.begin() + 100}), 100);
  stats.clear();
  ssdFile_->updateStats(stats);
  EXPECT_EQ(stats.readSsdCorruptions, 0);
  // The last 1/10 entries are corrupted and cannot be loaded.
  VELOX_ASSERT_THROW(checkEntries(allEntries), "Corrupt SSD cache entry");
  stats.clear();
  ssdFile_->updateStats(stats);
  EXPECT_GT(stats.readSsdCorruptions, 0);
  // New entries can be written.
  populateCache(allEntries);

  // Corrupt the Checkpoint file. Cache cannot be recovered. All entries are
  // lost.
  ssdFile_->checkpoint(true);
  corruptSsdFile(ssdFile_->checkpointFilePath());
  stats.clear();
  ssdFile_->updateStats(stats);
  EXPECT_EQ(stats.readCheckpointErrors, 0);
  initializeSsdFile(kSsdSize, checkpointIntervalBytes, true, true);
  EXPECT_EQ(checkEntries(allEntries), 0);
  stats.clear();
  ssdFile_->updateStats(stats);
  EXPECT_EQ(stats.readCheckpointErrors, 1);
  // New entries can be written.
  populateCache(allEntries);
}

TEST_F(SsdFileTest, recoverFromCheckpointWithChecksum) {
  constexpr int64_t kSsdSize = 4 * SsdFile::kRegionSize;
  const uint64_t checkpointIntervalBytes = 3 * SsdFile::kRegionSize;
  FLAGS_velox_ssd_verify_write = true;

  // Test if cache data can be recovered with different settings.
  struct {
    bool writeEnabled;
    bool readVerificationEnabled;
    bool writeEnabledOnRecovery;
    bool readVerificationEnabledOnRecovery;
    bool expectedReadVerificationEnabled;
    bool expectedReadVerificationEnabledOnRecovery;
    bool expectedCheckpointOnRecovery;

    std::string debugString() const {
      return fmt::format(
          "writeEnabled {}, readVerificationEnabled {}, writeEnabledOnRecovery {}, readVerificationEnabledOnRecovery {}, expectedReadVerificationEnabled {}, expectedReadVerificationEnabledOnRecovery {}, expectedCheckpointOnRecovery {}",
          writeEnabled,
          readVerificationEnabled,
          writeEnabledOnRecovery,
          readVerificationEnabledOnRecovery,
          expectedReadVerificationEnabled,
          expectedReadVerificationEnabledOnRecovery,
          expectedCheckpointOnRecovery);
    }
  } testSettings[] = {
      {false, false, false, false, false, false, true},
      {false, false, false, true, false, false, true},
      {false, false, true, false, false, false, false},
      {false, false, true, true, false, true, false},
      {false, true, false, false, false, false, true},
      {false, true, false, true, false, false, true},
      {false, true, true, false, false, false, false},
      {false, true, true, true, false, true, false},
      {true, false, false, false, false, false, true},
      {true, false, false, true, false, false, true},
      {true, false, true, false, false, false, true},
      {true, false, true, true, false, true, true},
      {true, true, false, false, true, false, true},
      {true, true, false, true, true, false, true},
      {true, true, true, false, true, false, true},
      {true, true, true, true, true, true, true}};

  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    // Initialize cache with checksum write enabled/disabled.
    initializeCache(
        kSsdSize,
        checkpointIntervalBytes,
        testData.writeEnabled,
        testData.readVerificationEnabled);
    EXPECT_EQ(
        ssdFileHelper_->checksumReadVerificationEnabled(),
        testData.expectedReadVerificationEnabled);

    // Populate the cache with some entries.
    std::vector<TestEntry> allEntries;
    for (auto startOffset = 0; startOffset <= kSsdSize - SsdFile::kRegionSize;
         startOffset += SsdFile::kRegionSize) {
      auto pins =
          makePins(fileName_.id(), startOffset, 4096, 2048 * 1025, 62 * kMB);
      ssdFile_->write(pins);
      for (auto& pin : pins) {
        EXPECT_EQ(ssdFile_.get(), pin.entry()->ssdFile());
        allEntries.emplace_back(
            pin.entry()->key(), pin.entry()->ssdOffset(), pin.entry()->size());
      };
    }
    // All entries can be found.
    EXPECT_EQ(checkEntries(allEntries), allEntries.size());

    SsdCacheStats stats;
    ssdFile_->updateStats(stats);
    VELOX_CHECK_GT(stats.bytesCached, 0);
    VELOX_CHECK_GT(stats.regionsCached, 0);
    VELOX_CHECK_GT(stats.entriesCached, 0);

    // Try reinitializing cache from checkpoint with read verification
    // enabled/disabled.
    ssdFile_->checkpoint(true);

    SsdCacheStats statsAfterCheckpoint;
    ssdFile_->updateStats(statsAfterCheckpoint);
    ASSERT_EQ(statsAfterCheckpoint.bytesCached, stats.bytesCached);
    ASSERT_EQ(statsAfterCheckpoint.regionsCached, stats.regionsCached);
    ASSERT_EQ(statsAfterCheckpoint.entriesCached, stats.entriesCached);

    initializeSsdFile(
        kSsdSize,
        checkpointIntervalBytes,
        testData.writeEnabledOnRecovery,
        testData.readVerificationEnabledOnRecovery);

    SsdCacheStats statsAfterRecover;
    ssdFile_->updateStats(statsAfterRecover);
    if (testData.expectedCheckpointOnRecovery) {
      ASSERT_EQ(statsAfterRecover.bytesCached, stats.bytesCached);
      ASSERT_EQ(statsAfterRecover.regionsCached, stats.regionsCached);
      ASSERT_EQ(statsAfterRecover.entriesCached, stats.entriesCached);
    } else {
      ASSERT_EQ(statsAfterRecover.bytesCached, 0);
      ASSERT_EQ(statsAfterRecover.regionsCached, stats.regionsCached);
      ASSERT_EQ(statsAfterRecover.entriesCached, 0);
    }

    EXPECT_EQ(
        ssdFileHelper_->checksumReadVerificationEnabled(),
        testData.expectedReadVerificationEnabledOnRecovery);

    // Check if cache data is recoverable as expected.
    if (testData.expectedCheckpointOnRecovery) {
      EXPECT_EQ(checkEntries(allEntries), allEntries.size());
    } else {
      EXPECT_EQ(checkEntries(allEntries), 0);
    }
    cache_->shutdown();
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
  }
}

TEST_F(SsdFileTest, recoverWithEvictedEntries) {
  constexpr int64_t kSsdSize = 16 * SsdFile::kRegionSize;
  const uint64_t checkpointIntervalBytes = 5 * SsdFile::kRegionSize;
  const auto retainFile =
      StringIdLease(fileIds(), "recoverWithEvictedEntries.Retained");
  const auto evictFile =
      StringIdLease(fileIds(), "recoverWithEvictedEntries.Evicted");
  initializeCache(kSsdSize, checkpointIntervalBytes);

  std::vector<TestEntry> allEntries;
  uint32_t retainedCacheEntries{0};
  uint64_t retainedCacheSize{0};
  for (auto startOffset = 0; startOffset <= kSsdSize / 2 - SsdFile::kRegionSize;
       startOffset += SsdFile::kRegionSize) {
    auto pins = makePins(
        retainFile.id(),
        startOffset,
        4096,
        2048 * 1025,
        SsdFile::kRegionSize / 2);
    for (const auto& pin : pins) {
      ++retainedCacheEntries;
      retainedCacheSize += pin.entry()->size();
    }
    ssdFile_->write(pins);
    readAndCheckPins(pins);
  }

  uint32_t evictedCacheEntries{0};
  uint64_t evictedCacheSize{0};
  for (auto startOffset = kSsdSize / 2;
       startOffset <= kSsdSize - SsdFile::kRegionSize;
       startOffset += SsdFile::kRegionSize) {
    auto pins = makePins(
        evictFile.id(),
        startOffset + SsdFile::kRegionSize,
        4096,
        2048 * 1025,
        SsdFile::kRegionSize / 2);
    for (const auto& pin : pins) {
      ++evictedCacheEntries;
      evictedCacheSize += pin.entry()->size();
    }
    ssdFile_->write(pins);
    readAndCheckPins(pins);
  }

  SsdCacheStats stats;
  ssdFile_->updateStats(stats);
  ASSERT_EQ(stats.bytesCached, retainedCacheSize + evictedCacheSize);
  ASSERT_EQ(stats.regionsCached, 9);
  ASSERT_EQ(stats.entriesCached, retainedCacheEntries + evictedCacheEntries);

  // Remove one file from the ssd cache.
  folly::F14FastSet<uint64_t> retainedFileIds;
  ssdFile_->removeFileEntries({evictFile.id()}, retainedFileIds);
  ASSERT_TRUE(retainedFileIds.empty());

  stats.clear();
  ssdFile_->updateStats(stats);
  // NOTE: remove file entries might erase region which has space utilization
  // below certain threshold.
  ASSERT_LE(stats.bytesCached, retainedCacheSize);
  ASSERT_LE(stats.regionsCached, 9);
  ASSERT_LE(stats.entriesCached, retainedCacheEntries);

  // Re-initialize SSD file from checkpoint.
  ssdFile_->checkpoint(true);
  initializeSsdFile(kSsdSize, checkpointIntervalBytes);

  SsdCacheStats statsAfterRecovery;
  ssdFile_->updateStats(statsAfterRecovery);
  ASSERT_EQ(statsAfterRecovery.bytesCached, stats.bytesCached);
  ASSERT_EQ(statsAfterRecovery.regionsCached, stats.regionsCached);
  ASSERT_EQ(statsAfterRecovery.entriesCached, stats.entriesCached);
}

TEST_F(SsdFileTest, ssdReadWithoutChecksumCheck) {
  constexpr int64_t kSsdSize = 16 * SsdFile::kRegionSize;

  // Initialize cache with checksum read/write enabled.
  initializeCache(kSsdSize, 0, true, true);

  // Test with one SSD cache entry only.
  auto pins = makePins(fileName_.id(), 0, 4096, 4096, 4096);
  ssdFile_->write(pins);
  ASSERT_EQ(pins.size(), 1);
  pins.back().entry()->setExclusiveToShared();
  SsdCacheStats stats;
  ssdFile_->updateStats(stats);
  ASSERT_EQ(stats.readWithoutChecksumChecks, 0);

  std::vector<TestEntry> entries;
  for (auto& pin : pins) {
    ASSERT_EQ(ssdFile_.get(), pin.entry()->ssdFile());
    entries.emplace_back(
        pin.entry()->key(), pin.entry()->ssdOffset(), pin.entry()->size());
  };
  std::vector<TestEntry> shortEntries;
  for (auto& pin : pins) {
    ASSERT_EQ(ssdFile_.get(), pin.entry()->ssdFile());
    shortEntries.emplace_back(
        pin.entry()->key(), pin.entry()->ssdOffset(), pin.entry()->size() / 2);
  };

  pins.clear();
  cache_->clear();
  ASSERT_EQ(cache_->refreshStats().numEntries, 0);

  ASSERT_EQ(checkEntries(entries), entries.size());
  stats.clear();
  ssdFile_->updateStats(stats);
  ASSERT_EQ(stats.readWithoutChecksumChecks, 0);

  cache_->clear();
  ASSERT_EQ(cache_->refreshStats().numEntries, 0);

  stats.clear();
#ifndef NDEBUG
  VELOX_ASSERT_THROW(checkEntries(shortEntries), "");
  ssdFile_->updateStats(stats);
  ASSERT_EQ(stats.readWithoutChecksumChecks, 0);
#else
  ASSERT_EQ(checkEntries(shortEntries), shortEntries.size());
  ssdFile_->updateStats(stats);
  ASSERT_EQ(stats.readWithoutChecksumChecks, 1);
#endif
}

TEST_F(SsdFileTest, shortRead) {
  constexpr int64_t kSsdSize = 16 * SsdFile::kRegionSize;
  initializeCache(kSsdSize);

  // The SSD cache gets one 4 KiB entry.
  auto pins = makePins(
      fileName_.id(),
      /*startOffset=*/0,
      /*minSize=*/4096,
      /*maxSize=*/4096,
      /*totalSize=*/4096);
  ASSERT_EQ(pins.size(), 1);
  ssdFile_->write(pins);
  ASSERT_EQ(pins.front().entry()->ssdFile(), ssdFile_.get());
  const auto ssdOffset = pins.front().entry()->ssdOffset();

  // The RAM cache drops the entry. The next read must then load it from the
  // SSD cache.
  pins.front().entry()->setExclusiveToShared();
  pins.clear();
  cache_->clear();
  ASSERT_EQ(cache_->refreshStats().numEntries, 0);

  // The SSD cache file is truncated so that only the first 1 KiB of the 4 KiB
  // entry remains. The SSD cache still records the entry as 4 KiB.
  const auto ssdFilePath = fmt::format("{}/ssdtest", tempDirectory_->getPath());
  ASSERT_EQ(::truncate(ssdFilePath.c_str(), ssdOffset + 1024), 0);

  // The next read loads the entry from the SSD cache into a new RAM cache
  // entry. preadv() returns only 1 KiB of the 4 KiB.
  const RawFileCacheKey key{fileName_.id(), 0};
  pins.push_back(cache_->findOrCreate(key, 4096));
  ASSERT_TRUE(pins.front().entry()->isExclusive());
  std::vector<SsdPin> ssdPins;
  ssdPins.push_back(ssdFile_->find(key));
  ASSERT_FALSE(ssdPins.front().empty());
  VELOX_ASSERT_THROW(ssdFile_->load(ssdPins, pins), "Short SSD cache read");

  // SsdFile::read() counts the short read as an SSD read error.
  SsdCacheStats stats;
  ssdFile_->updateStats(stats);
  ASSERT_EQ(stats.readSsdErrors, 1);
}

TEST_F(SsdFileTest, writeInNoSpaceState) {
  constexpr int64_t kSsdSize = 16 * SsdFile::kRegionSize;
  initializeCache(kSsdSize);

  // Verify the initial state is kActive.
  EXPECT_EQ(ssdFileHelper_->state(), SsdFile::State::kActive);

  // Verify the cache write is successful in the initial kActiveState.
  auto pins = makePins(fileName_.id(), 0, 4096, 4096, 4096 * 10);
  ssdFile_->write(pins);
  SsdCacheStats statsBeforeNoSpace;
  ssdFile_->updateStats(statsBeforeNoSpace);
  EXPECT_GT(statsBeforeNoSpace.entriesWritten, 0);
  EXPECT_EQ(statsBeforeNoSpace.writeSsdDropped, 0);

  // Set the state to kNoSpace to simulate the SSD running out of space.
  ssdFileHelper_->setState(SsdFile::State::kNoSpace);
  EXPECT_EQ(ssdFileHelper_->state(), SsdFile::State::kNoSpace);

  // Verify that writes are dropped and no new entries are written in the
  // kNoSpace state.
  auto morePins = makePins(fileName_.id(), 4096 * 10, 4096, 4096, 4096 * 5);
  ssdFile_->write(morePins);
  SsdCacheStats statsAfterNoSpace;
  ssdFile_->updateStats(statsAfterNoSpace);
  EXPECT_GT(
      statsAfterNoSpace.writeSsdDropped, statsBeforeNoSpace.writeSsdDropped);
  EXPECT_EQ(
      statsAfterNoSpace.entriesWritten, statsBeforeNoSpace.entriesWritten);

  // Verify none of the new entries have ssdFile set.
  for (const auto& pin : morePins) {
    EXPECT_EQ(pin.entry()->ssdFile(), nullptr);
  }
}

TEST_F(SsdFileTest, checkpointInNoSpaceState) {
  constexpr int64_t kSsdSize = 4 * SsdFile::kRegionSize;
  const uint64_t checkpointIntervalBytes = 2 * SsdFile::kRegionSize;
  initializeCache(kSsdSize, checkpointIntervalBytes);

  // Write some entries to trigger checkpoint eligibility.
  auto pins = makePins(fileName_.id(), 0, 4096, 4096, 3 * SsdFile::kRegionSize);
  ssdFile_->write(pins);

  SsdCacheStats statsBeforeNoSpace;
  ssdFile_->updateStats(statsBeforeNoSpace);

  // Set the state to kNoSpace.
  ssdFileHelper_->setState(SsdFile::State::kNoSpace);
  EXPECT_EQ(ssdFileHelper_->state(), SsdFile::State::kNoSpace);

  // Verify checkpointing is skipped in the kNoSpace state.
  ssdFile_->checkpoint(true);

  SsdCacheStats statsAfterNoSpace;
  ssdFile_->updateStats(statsAfterNoSpace);
  EXPECT_EQ(
      statsAfterNoSpace.checkpointsWritten,
      statsBeforeNoSpace.checkpointsWritten);
}

TEST_F(SsdFileTest, growOrEvictBlockedInNoSpaceState) {
  constexpr int64_t kSsdSize = 4 * SsdFile::kRegionSize;
  const uint64_t checkpointIntervalBytes = kSsdSize;
  initializeCache(kSsdSize, checkpointIntervalBytes);

  // Fill up the SSD cache to trigger eviction on subsequent writes.
  for (auto startOffset = 0; startOffset <= kSsdSize - SsdFile::kRegionSize;
       startOffset += SsdFile::kRegionSize) {
    auto pins = makePins(
        fileName_.id(), startOffset, 4096, 4096, SsdFile::kRegionSize - 1024);
    ssdFile_->write(pins);
  }

  // The SSD cache is at max regins.
  SsdCacheStats statsBeforeNoSpace;
  ssdFile_->updateStats(statsBeforeNoSpace);
  EXPECT_EQ(statsBeforeNoSpace.regionsCached, ssdFileHelper_->maxRegions());

  ssdFileHelper_->setState(SsdFile::State::kNoSpace);
  EXPECT_EQ(ssdFileHelper_->state(), SsdFile::State::kNoSpace);

  // Verify the eviction should not happen since write was dropped before
  // eviction.
  auto newPins = makePins(fileName_.id(), kSsdSize * 2, 4096, 4096, 4096 * 5);
  ssdFile_->write(newPins);

  SsdCacheStats statsAfterNoSpace;
  ssdFile_->updateStats(statsAfterNoSpace);

  EXPECT_EQ(
      statsAfterNoSpace.regionsEvicted, statsBeforeNoSpace.regionsEvicted);
  EXPECT_GT(
      statsAfterNoSpace.writeSsdDropped, statsBeforeNoSpace.writeSsdDropped);
  EXPECT_EQ(
      statsAfterNoSpace.entriesWritten, statsBeforeNoSpace.entriesWritten);

  // Verify none of the new entries have ssdFile set.
  for (const auto& pin : newPins) {
    EXPECT_EQ(pin.entry()->ssdFile(), nullptr);
  }
}

TEST_F(SsdFileTest, dataFileErrorInjection) {
  constexpr int64_t kSsdSize = 16 * SsdFile::kRegionSize;
  initializeCache(kSsdSize, 0, false, false, false, true);

  auto faultyFs = faultyFileSystem();
  std::atomic_bool injectWriteError{true};
  std::atomic_bool injectReadError{true};
  faultyFs->setFileInjectionHook([&](FaultFileOperation* op) {
    if (injectWriteError && op->type == FaultFileOperation::Type::kWrite) {
      VELOX_FAIL("Inject hook write failure");
    }
    if (injectReadError && op->type == FaultFileOperation::Type::kReadv) {
      VELOX_FAIL("Inject hook read failure");
    }
  });

  // Write a set of cache entries.
  auto pins =
      makePins(fileName_.id(), 0, 4096, 2048 * 1025, SsdFile::kRegionSize / 2);
  ssdFile_->write(pins);

  // With write error injected, no entry has been written to SSD cache and the
  // error has recorded as a write ssd error.
  SsdCacheStats statsWithWriteErrorInjected;
  ssdFile_->updateStats(statsWithWriteErrorInjected);

  EXPECT_GT(statsWithWriteErrorInjected.writeSsdErrors, 0);
  EXPECT_EQ(statsWithWriteErrorInjected.entriesWritten, 0);

  // Without write error injected, the data was cached to SSD successfully.
  injectWriteError = false;
  ssdFile_->write(pins);

  SsdCacheStats statsWithoutWriteErrorInjected;
  ssdFile_->updateStats(statsWithoutWriteErrorInjected);

  EXPECT_EQ(
      statsWithoutWriteErrorInjected.writeSsdErrors,
      statsWithWriteErrorInjected.writeSsdErrors); // No new error occurred.
  EXPECT_GT(statsWithoutWriteErrorInjected.entriesWritten, 0);
  EXPECT_GT(
      statsWithoutWriteErrorInjected.regionsCached,
      statsWithWriteErrorInjected.regionsCached);

  // Load the ssd pins by reading the ssd cache.
  std::vector<SsdPin> ssdPins;
  ssdPins.reserve(pins.size());
  for (auto& pin : pins) {
    ssdPins.push_back(ssdFile_->find(
        RawFileCacheKey{
            pin.entry()->key().fileNum.id(), pin.entry()->key().offset}));
  }

  SsdCacheStats statsWithReadErrorInjected;
  ssdFile_->updateStats(statsWithReadErrorInjected);
  VELOX_ASSERT_THROW(ssdFile_->load(ssdPins, pins), "Inject hook read failure");
  VELOX_ASSERT_THROW(
      readAndCheckPins(pins), ""); // Cache pins have not been loaded.
  EXPECT_EQ(statsWithReadErrorInjected.entriesRead, 0); // No entry was loaded.

  injectReadError = false;
  ssdFile_->load(ssdPins, pins);
  readAndCheckPins(pins);
  SsdCacheStats statsWithoutReadErrorInjected;
  ssdFile_->updateStats(statsWithoutReadErrorInjected);
  EXPECT_GT(
      statsWithoutReadErrorInjected.entriesRead,
      0); // Read operations succeeded after clearing the injected error.
}

TEST_F(SsdFileTest, evictlogFileErrorInjection) {
  constexpr int64_t kSsdSize = 16 * SsdFile::kRegionSize;
  const uint64_t checkpointIntervalBytes = 5 * SsdFile::kRegionSize;
  const auto retainFile = StringIdLease(fileIds(), "faultyFiles.Retained");
  const auto evictFile = StringIdLease(fileIds(), "faultyFiles.Evicted");

  initializeCache(kSsdSize, checkpointIntervalBytes, false, false, false, true);

  auto faultyFs = faultyFileSystem();
  faultyFs->setFileInjectionHook([&](FaultFileOperation* op) {
    // Inject error on evict log file only.
    const std::string evictlogFileRe(".*log");
    if (RE2::FullMatch(op->path, evictlogFileRe)) {
      VELOX_FAIL("Inject hook read failure");
    }
  });

  // Fully populate ssd cache with two files.
  for (auto startOffset = 0; startOffset <= kSsdSize / 2 - SsdFile::kRegionSize;
       startOffset += SsdFile::kRegionSize) {
    auto pins = makePins(
        retainFile.id(),
        startOffset,
        4096,
        2048 * 1025,
        SsdFile::kRegionSize / 2);
    ssdFile_->write(pins);
  }

  for (auto startOffset = kSsdSize / 2;
       startOffset <= kSsdSize - SsdFile::kRegionSize;
       startOffset += SsdFile::kRegionSize) {
    auto pins = makePins(
        evictFile.id(),
        startOffset + SsdFile::kRegionSize,
        4096,
        2048 * 1025,
        SsdFile::kRegionSize / 2);
    ssdFile_->write(pins);
  }

  SsdCacheStats statsBeforeEviction;
  ssdFile_->updateStats(statsBeforeEviction);
  ASSERT_GT(statsBeforeEviction.entriesWritten, 0);

  // Remove one file from the ssd cache to trigger eviction.
  folly::F14FastSet<uint64_t> retainedFileIds;
  ssdFile_->removeFileEntries({evictFile.id()}, retainedFileIds);
  ASSERT_TRUE(retainedFileIds.empty());

  SsdCacheStats statsWithLogErrorInjected;
  ssdFile_->updateStats(statsWithLogErrorInjected);
  EXPECT_GT(
      statsWithLogErrorInjected.writeSsdErrors,
      statsBeforeEviction.writeSsdErrors);

  // Re-initialize SSD file from checkpoint.
  ssdFile_->checkpoint(true);
  initializeSsdFile(kSsdSize, checkpointIntervalBytes);

  SsdCacheStats statsAfterRecovery;
  ssdFile_->updateStats(statsAfterRecovery);
  ASSERT_GT(statsAfterRecovery.readCheckpointErrors, 0);
}

TEST_F(SsdFileTest, maxEntriesLimit) {
  constexpr int64_t kSsdSize = 16 * SsdFile::kRegionSize;
  constexpr uint64_t kMaxEntries = 100;
  FLAGS_velox_ssd_verify_write = true;

  initializeCache(kSsdSize);
  // Re-initialize SSD file with maxEntries limit
  initializeSsdFile(kSsdSize, 0, false, false, false, kMaxEntries);

  // Write more entries than the limit
  auto pins = makePins(fileName_.id(), 0, 4096, 2048 * 1025, 62 * kMB);
  ASSERT_GT(pins.size(), kMaxEntries);

  ssdFile_->write(pins);

  SsdCacheStats stats;
  ssdFile_->updateStats(stats);

  // The SSD file should have at most maxEntries
  EXPECT_LE(stats.entriesCached, kMaxEntries);
  // Some writes should have been dropped due to the entry limit
  EXPECT_GT(stats.writeSsdExceedEntryLimit, 0);
}

TEST_F(SsdFileTest, noWritesDroppedWithinMaxEntriesLimit) {
  constexpr int64_t kSsdSize = 16 * SsdFile::kRegionSize;
  constexpr uint64_t kMaxEntries = 200;
  FLAGS_velox_ssd_verify_write = true;

  initializeCache(kSsdSize);
  // Re-initialize SSD file with maxEntries limit
  initializeSsdFile(kSsdSize, 0, false, false, false, kMaxEntries);

  // Write fewer entries than the limit
  auto pins = makePins(fileName_.id(), 0, 4096, 4096, 4096 * 50);
  ASSERT_LT(pins.size(), kMaxEntries);
  const auto numPins = pins.size();

  ssdFile_->write(pins);

  SsdCacheStats stats;
  ssdFile_->updateStats(stats);

  // All entries should be cached since we're within the limit
  EXPECT_EQ(stats.entriesCached, numPins);
  // No writes should be dropped due to exceeding entry limit
  EXPECT_EQ(stats.writeSsdExceedEntryLimit, 0);
  // No writes should be dropped due to lack of space
  EXPECT_EQ(stats.writeSsdDropped, 0);
  // All entries should have been written
  EXPECT_EQ(stats.entriesWritten, numPins);

  // Verify all entries are readable
  for (auto& pin : pins) {
    EXPECT_EQ(ssdFile_.get(), pin.entry()->ssdFile());
  }
  readAndCheckPins(pins);
}

#ifdef VELOX_SSD_FILE_TEST_SET_NO_COW_FLAG
TEST_F(SsdFileTest, disabledCow) {
  constexpr int64_t kSsdSize = 16 * SsdFile::kRegionSize;
  initializeCache(kSsdSize, 0, false, false, true);
  EXPECT_TRUE(ssdFileHelper_->isCowDisabled());
}

TEST_F(SsdFileTest, notDisabledCow) {
  constexpr int64_t kSsdSize = 16 * SsdFile::kRegionSize;
  initializeCache(kSsdSize, 0, false, false, false);
  EXPECT_FALSE(ssdFileHelper_->isCowDisabled());
}
#endif // VELOX_SSD_FILE_TEST_SET_NO_COW_FLAG
