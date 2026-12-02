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

#pragma once

#include <folly/Executor.h>
#include <folly/Range.h>
#include <folly/io/IOBuf.h>

#include "velox/common/caching/AsyncDataCache.h"
#include "velox/common/caching/FileGroupStats.h"
#include "velox/common/caching/ScanTracker.h"
#include "velox/common/io/IoStatistics.h"
#include "velox/common/io/Options.h"
#include "velox/common/memory/AllocationPool.h"
#include "velox/dwio/common/BufferedInput.h"
#include "velox/dwio/common/CacheInputStream.h"
#include "velox/dwio/common/InputStream.h"

namespace facebook::velox::dwio::common {

/// Loaded bytes for one region. At most one of the four representations
/// below -- 'sharedData', 'iobuf', 'ownedData', 'tinyData' -- is ever set; all
/// four are unset until the region is loaded.
struct LoadedBuffer {
  /// Number of request bytes, or 0 if the region was not found.
  int32_t requestBytes{0};
  /// Borrowed read-only slice in the load's shared allocation. The consumer
  /// keeps the load alive while reading it.
  char* sharedData{nullptr};
  /// Borrowed IOBuf chain kept by a zero-copy load. The consumer keeps the load
  /// alive while reading it.
  const folly::IOBuf* iobuf{nullptr};
  /// Owned non-contiguous allocation, moved to the consumer.
  memory::Allocation ownedData{};
  /// Owned bytes for a tiny region, moved to the consumer.
  std::string tinyData{};

  /// True when no representation holds bytes, i.e. nothing has been loaded for
  /// this region yet.
  bool empty() const {
    return sharedData == nullptr && iobuf == nullptr &&
        ownedData.numPages() == 0 && tinyData.empty();
  }
};

struct LoadRequest {
  LoadRequest() = default;
  LoadRequest(velox::common::Region& _region, cache::TrackingId _trackingId)
      : region(_region), trackingId(_trackingId) {}

  bool operator<(const LoadRequest& other) const {
    return region.offset < other.region.offset ||
        (region.offset == other.region.offset &&
         region.length > other.region.length);
  }

  velox::common::Region region;
  cache::TrackingId trackingId;

  const SeekableInputStream* stream;

  /// Loaded bytes for this request; see LoadedBuffer.
  LoadedBuffer buffer;

  /// Bytes a zero-copy load read for this request, lent out as 'buffer.iobuf'.
  folly::IOBuf iobuf;

  /// Set once getData() moved 'buffer' out; lets it skip consumed duplicates.
  bool bufferConsumed{false};
};

/// Represents planned loads that should be performed as a single IO.
class DirectCoalescedLoad : public cache::CoalescedLoad {
 public:
  DirectCoalescedLoad(
      std::shared_ptr<ReadFileInputStream> input,
      std::shared_ptr<IoStatistics> ioStatistics,
      std::shared_ptr<velox::IoStats> ioStats,
      uint64_t /* groupId */,
      const std::vector<LoadRequest*>& requests,
      memory::MemoryPool* pool,
      int32_t loadQuantum,
      bool zeroCopyIOBufReads = false)
      : CoalescedLoad({}, {}),
        ioStatistics_(ioStatistics),
        ioStats_(ioStats),
        input_(std::move(input)),
        loadQuantum_(loadQuantum),
        zeroCopyIOBufReads_(zeroCopyIOBufReads),
        pool_(pool),
        sharedAllocation_(pool) {
    VELOX_DCHECK_NOT_NULL(pool_);
    VELOX_DCHECK(
        std::is_sorted(
            requests.cbegin(), requests.cend(), [](auto* x, auto* y) {
              return x->region.offset < y->region.offset;
            }));
    requests_.reserve(requests.size());
    for (auto i = 0; i < requests.size(); ++i) {
      requests_.push_back(std::move(*requests[i]));
    }
  };

  ~DirectCoalescedLoad() override;

  /// Loads the regions. Returns {} since no cache entries are made. The loaded
  /// data is retrieved with getData().
  std::vector<cache::CachePin> loadData(bool prefetch) override;

  /// Returns false since DirectCoalescedLoad reads from remote storage, not
  /// SSD.
  bool isSsdLoad() const override {
    return false;
  }

  /// Returns the loaded buffer for the request at 'offset'. 'offset' must match
  /// a region given to DirectBufferedInput::enqueue().
  LoadedBuffer getData(uint64_t offset);

  const std::vector<LoadRequest>& requests() {
    return requests_;
  }

  int64_t size() const override {
    int64_t size = 0;
    for (auto& request : requests_) {
      size += request.region.length;
    }
    return size;
  }

 private:
  // Sets each request's 'buffer.requestBytes' and returns the bytes that a
  // shared allocation would avoid in page padding and duplicate buffers.
  int64_t computeLoadSizes();

  // Allocates each non-duplicate request's buffer and returns the file-ordered
  // ranges for the coalesced read. Adds read bytes to 'size', gap bytes to
  // 'overread'; serves non-tiny buffers from the shared allocation when
  // 'useSharedAllocation' is set.
  std::vector<folly::Range<char*>>
  buildReadRanges(bool useSharedAllocation, int64_t& size, int64_t& overread);

  // Reads each non-duplicate request into the IOBufs the file returns, without
  // copying them. Duplicates share their source's IOBufs.
  void loadIOBufs(bool prefetch);

  // Gives each duplicate region its buffer after the read: a copy of the source
  // for tiny duplicates and for per-request allocations; duplicates backed by
  // the shared allocation share the source's slice and are left untouched.
  void fillDuplicates(bool useSharedAllocation);

  const std::shared_ptr<IoStatistics> ioStatistics_;
  const std::shared_ptr<velox::IoStats> ioStats_;
  const std::shared_ptr<ReadFileInputStream> input_;
  const int32_t loadQuantum_;
  // Keep the IOBufs the file returns instead of copying them into 'pool_'.
  const bool zeroCopyIOBufReads_;
  memory::MemoryPool* const pool_;
  // Shared allocation backing all non-tiny request buffers; bump-packs them
  // into a few allocations, freed as a unit on destruction.
  memory::AllocationPool sharedAllocation_;
  std::vector<LoadRequest> requests_;
  // Bytes of the kept IOBufs charged to 'pool_', released on destruction.
  int64_t iobufBytes_{0};
};

class DirectBufferedInput : public BufferedInput {
 public:
  static constexpr int32_t kTinySize = 2'000;

  /// Reads 'readFile' with 'fileIoContext', which must set 'pool' and must not
  /// set 'ioStats': 'ioStats' sets it, and is shared because loads scheduled on
  /// 'executor' can outlive this input.
  DirectBufferedInput(
      std::shared_ptr<ReadFile> readFile,
      const MetricsLogPtr& metricsLog,
      StringIdLease fileNum,
      std::shared_ptr<cache::ScanTracker> tracker,
      StringIdLease groupId,
      std::shared_ptr<IoStatistics> ioStatistics,
      std::shared_ptr<velox::IoStats> ioStats,
      folly::Executor* executor,
      const io::ReaderOptions& readerOptions,
      FileIoContext fileIoContext);

  ~DirectBufferedInput() override {
    for (auto& load : coalescedLoads_) {
      load->cancel();
    }
  }

  std::unique_ptr<SeekableInputStream> enqueue(
      velox::common::Region region,
      const StreamIdentifier* sid) override;

  void preload() override;

  bool preloaded() const override {
    return preloadData_.has_value();
  }

  void load(const LogType /*unused*/) override;

  bool isBuffered(uint64_t offset, uint64_t length) const override;

  bool shouldPreload(int32_t numPages = 0) override;

  bool shouldPrefetchStripes() const override {
    return false;
  }

  void setNumStripes(int32_t numStripes) override {
    auto* stats = tracker_->fileGroupStats();
    if (stats) {
      stats->recordFile(fileNum_.id(), groupId_.id(), numStripes);
    }
  }

  virtual std::unique_ptr<BufferedInput> clone() const override {
    return std::unique_ptr<DirectBufferedInput>(new DirectBufferedInput(
        input_,
        fileNum_,
        tracker_,
        groupId_,
        ioStatistics_,
        ioStats_,
        executor_,
        options_));
  }

  memory::MemoryPool* pool() const {
    return pool_;
  }

  /// True if loads keep the IOBufs the file returns instead of copying them.
  bool zeroCopyIOBufReads() const {
    return options_.zeroCopyIOBufReads() &&
        input_->getReadFile()->hasZeroCopyIOBufReads();
  }

  /// Returns the contiguous byte range of preloaded data at 'offset' in the
  /// file, up to 'length' bytes. Caller must call preload() first and ensure
  /// 'offset' < file size.
  folly::Range<const char*> preloadedData(uint64_t offset, uint64_t length)
      const;

  /// Returns the CoalescedLoad that contains the correlated loads for
  /// 'stream' or nullptr if none. Returns nullptr on all but first
  /// call for 'stream' since the load is to be triggered by the first
  /// access.
  std::shared_ptr<DirectCoalescedLoad> coalescedLoad(
      const SeekableInputStream* stream);

  std::unique_ptr<SeekableInputStream>
  read(uint64_t offset, uint64_t length, LogType logType) const override;

  folly::Executor* executor() const override {
    return executor_;
  }

  const std::vector<std::shared_ptr<cache::CoalescedLoad>>&
  testingCoalescedLoads() const {
    return coalescedLoads_;
  }

  size_t testingStreamToCoalescedLoadSize() const {
    return streamToCoalescedLoad_.rlock()->size();
  }

  uint64_t nextFetchSize() const override {
    VELOX_NYI();
  }

  /// Resets the buffered input for reuse across different operations.
  void reset() override;

 protected:
  // The constructor and some member variables are protected to allow custom
  // extended buffered inputs.
  // Constructor used by clone().
  DirectBufferedInput(
      std::shared_ptr<ReadFileInputStream> input,
      StringIdLease fileNum,
      std::shared_ptr<cache::ScanTracker> tracker,
      StringIdLease groupId,
      std::shared_ptr<IoStatistics> ioStatistics,
      std::shared_ptr<velox::IoStats> ioStats,
      folly::Executor* executor,
      const io::ReaderOptions& readerOptions)
      : BufferedInput(std::move(input), readerOptions.memoryPool()),
        fileNum_(std::move(fileNum)),
        tracker_(std::move(tracker)),
        groupId_(std::move(groupId)),
        ioStatistics_(std::move(ioStatistics)),
        ioStats_(std::move(ioStats)),
        executor_(executor),
        fileSize_(input_->getLength()),
        options_(readerOptions) {}

  // Regions that are candidates for loading.
  const StringIdLease fileNum_;
  const std::shared_ptr<cache::ScanTracker> tracker_;
  const StringIdLease groupId_;
  const std::shared_ptr<IoStatistics> ioStatistics_;
  const std::shared_ptr<velox::IoStats> ioStats_;
  folly::Executor* const executor_;
  const uint64_t fileSize_;
  const io::ReaderOptions options_;
  std::vector<LoadRequest> requests_;

  // Distinct coalesced loads in 'coalescedLoads_'.
  std::vector<std::shared_ptr<cache::CoalescedLoad>> coalescedLoads_;

 private:
  std::vector<int32_t> groupRequests(
      const std::vector<LoadRequest*>& requests,
      bool prefetch) const;

  // Makes a CoalescedLoad for 'requests' to be read together, coalescing IO if
  // appropriate. If 'prefetch' is set, schedules the CoalescedLoad on
  // 'executor_'. Links the CoalescedLoad  to all DirectInputStreams that it
  // covers.
  void readRegion(const std::vector<LoadRequest*>& requests, bool prefetch);

  // Read coalesced regions.  Regions are grouped together using `groupEnds'.
  // For example if there are 5 regions, 1 and 2 are coalesced together and 3,
  // 4, 5 are coalesced together, we will have {2, 5} in `groupEnds'.
  void readRegions(
      const std::vector<LoadRequest*>& requests,
      bool prefetch,
      const std::vector<int32_t>& groupEnds);

  // Coalesced loads spanning multiple streams in one IO.
  folly::Synchronized<folly::F14FastMap<
      const SeekableInputStream*,
      std::shared_ptr<DirectCoalescedLoad>>>
      streamToCoalescedLoad_;

  // Preloaded file data read in a single IO by preload(). Exactly one of
  // 'tinyData' or 'data' is populated: 'tinyData' when the file size <=
  // kTinySize, 'data' (non-contiguous allocation) otherwise.
  struct PreloadData {
    memory::Allocation data;
    std::string tinyData;
    uint64_t size;
  };
  std::optional<PreloadData> preloadData_;
};

} // namespace facebook::velox::dwio::common
