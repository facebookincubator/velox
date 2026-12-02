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

#include "velox/common/memory/Allocation.h"
#include "velox/common/testutil/TestValue.h"
#include "velox/dwio/common/DirectInputStream.h"

DECLARE_int32(cache_prefetch_min_pct);

using ::facebook::velox::common::Region;
using facebook::velox::common::testutil::TestValue;

namespace facebook::velox::dwio::common {

using cache::CoalescedLoad;
using cache::ScanTracker;
using cache::TrackingId;

DirectBufferedInput::DirectBufferedInput(
    std::shared_ptr<ReadFile> readFile,
    const MetricsLogPtr& metricsLog,
    StringIdLease fileNum,
    std::shared_ptr<cache::ScanTracker> tracker,
    StringIdLease groupId,
    std::shared_ptr<IoStatistics> ioStatistics,
    std::shared_ptr<velox::IoStats> ioStats,
    folly::Executor* executor,
    const io::ReaderOptions& readerOptions,
    FileIoContext fileIoContext)
    : BufferedInput(
          std::move(readFile),
          detail::withIoStats(std::move(fileIoContext), ioStats.get()),
          metricsLog,
          ioStatistics.get()),
      fileNum_(std::move(fileNum)),
      tracker_(std::move(tracker)),
      groupId_(std::move(groupId)),
      ioStatistics_(std::move(ioStatistics)),
      ioStats_(std::move(ioStats)),
      executor_(executor),
      fileSize_(input_->getLength()),
      options_(readerOptions) {}

std::unique_ptr<SeekableInputStream> DirectBufferedInput::enqueue(
    Region region,
    const StreamIdentifier* sid = nullptr) {
  if (!coalescedLoads_.empty()) {
    // Results of previous load are no more available here.
    coalescedLoads_.clear();
    streamToCoalescedLoad_.wlock()->clear();
  }
  if (region.length == 0) {
    return std::make_unique<SeekableArrayInputStream>(
        static_cast<const char*>(nullptr), 0);
  }

  TrackingId id;
  if (sid != nullptr) {
    id = TrackingId(sid->getId());
  }
  VELOX_CHECK_LE(region.offset + region.length, fileSize_);
  if (tracker_) {
    tracker_->recordReference(id, region.length, fileNum_.id(), groupId_.id());
  }
  auto stream = std::make_unique<DirectInputStream>(
      this,
      ioStatistics_.get(),
      region,
      input_,
      fileNum_.id(),
      tracker_,
      id,
      groupId_.id(),
      options_.loadQuantum());
  if (!preloaded()) {
    // Only track requests when not preloaded. Preloaded streams serve data
    // directly from preloadData_ without going through coalesced loads.
    requests_.emplace_back(region, id);
    requests_.back().stream = stream.get();
  }
  return stream;
}

bool DirectBufferedInput::isBuffered(uint64_t /*offset*/, uint64_t /*length*/)
    const {
  // When preloaded, the entire file content is already in memory, so any
  // region within the file is considered buffered and can be served without
  // additional I/O.
  return preloaded();
}

bool DirectBufferedInput::shouldPreload(int32_t numPages) {
  return false;
}

namespace {

// True if the percentage is high enough to warrant prefetch.
bool isPrefetchablePct(int32_t pct) {
  return pct >= FLAGS_cache_prefetch_min_pct;
}

bool lessThan(const LoadRequest* left, const LoadRequest* right) {
  return *left < *right;
}

} // namespace

void DirectBufferedInput::load(const LogType /*unused*/) {
  // After load, new requests cannot be merged into pre-load ones.
  auto requests = std::move(requests_);
  std::vector<LoadRequest*> storageLoad[2];
  for (auto& request : requests) {
    cache::TrackingData trackingData;
    const bool prefetchAnyway = request.trackingId.empty() ||
        request.trackingId.id() == StreamIdentifier::sequentialFile().id_;
    if (!prefetchAnyway && tracker_) {
      trackingData = tracker_->trackingData(request.trackingId);
    }
    const int loadIndex =
        (prefetchAnyway || isPrefetchablePct(adjustedReadPct(trackingData)))
        ? 1
        : 0;
    storageLoad[loadIndex].push_back(&request);
  }
  std::sort(storageLoad[1].begin(), storageLoad[1].end(), lessThan);
  std::sort(storageLoad[0].begin(), storageLoad[0].end(), lessThan);
  std::vector<int32_t> groupEnds[2];
  groupEnds[1] = groupRequests(storageLoad[1], true);
  moveCoalesced(
      storageLoad[1],
      groupEnds[1],
      storageLoad[0],
      [](auto* request) { return request->region.offset; },
      [](auto* request) {
        return request->region.offset + request->region.length;
      });
  groupEnds[0] = groupRequests(storageLoad[0], false);
  readRegions(storageLoad[1], true, groupEnds[1]);
  readRegions(storageLoad[0], false, groupEnds[0]);
}

std::vector<int32_t> DirectBufferedInput::groupRequests(
    const std::vector<LoadRequest*>& requests,
    bool prefetch) const {
  if (requests.empty() || (requests.size() < 2 && !prefetch)) {
    // A single request has no other requests to coalesce with and is not
    // eligible to prefetch. This will be loaded by itself on first use.
    return {};
  }
  const int32_t maxDistance = options_.maxCoalesceDistance();
  const auto loadQuantum = options_.loadQuantum();
  // If reading densely accessed, coalesce into large for best throughput, if
  // for sparse, coalesce to quantum to reduce overread. Not all sparse access
  // is correlated.
  const auto maxCoalesceBytes =
      prefetch ? options_.maxCoalesceBytes() : loadQuantum;

  // Combine adjacent short reads.
  int64_t coalescedBytes = 0;
  std::vector<int32_t> ends;
  ends.reserve(requests.size());
  std::vector<char> ranges;
  const auto stats = coalesceIo<LoadRequest*, char>(
      requests,
      maxDistance,
      // Break batches up. Better load more short ones i parallel.
      std::numeric_limits<int32_t>::max(), // limit coalesce by size, not
                                           // count.
      [&](int32_t index) { return requests[index]->region.offset; },
      [&](int32_t index) -> int32_t {
        auto size = requests[index]->region.length;
        if (size > loadQuantum) {
          coalescedBytes += loadQuantum;
          return loadQuantum;
        }
        coalescedBytes += size;
        return size;
      },
      [&](int32_t index) {
        if (coalescedBytes > maxCoalesceBytes) {
          coalescedBytes = 0;
          return kNoCoalesce;
        }
        return 1;
      },
      [&](LoadRequest* /*request*/, std::vector<char>& ranges) {
        // ranges.size() is used in coalesceIo so we cannot leave it empty.
        ranges.push_back(0);
      },
      [&](int32_t /*gap*/, std::vector<char> /*ranges*/) { /*no op*/ },
      [&](const std::vector<LoadRequest*>& /*requests*/,
          int32_t /*begin*/,
          int32_t end,
          uint64_t /*offset*/,
          const std::vector<char>& /*ranges*/) { ends.push_back(end); });
  ioStatistics_->readGap().merge(stats.gaps);
  ioStatistics_->incDuplicateRead(stats.duplicateRegions, stats.duplicateBytes);
  return ends;
}

void DirectBufferedInput::readRegion(
    const std::vector<LoadRequest*>& requests,
    bool prefetch) {
  if (requests.empty() || (requests.size() == 1 && !prefetch)) {
    return;
  }
  auto load = std::make_shared<DirectCoalescedLoad>(
      input_,
      ioStatistics_,
      ioStats_,
      groupId_.id(),
      requests,
      pool_,
      options_.loadQuantum(),
      zeroCopyIOBufReads());
  coalescedLoads_.push_back(load);
  streamToCoalescedLoad_.withWLock([&](auto& loads) {
    for (auto& request : requests) {
      loads[request->stream] = load;
    }
  });
}

void DirectBufferedInput::readRegions(
    const std::vector<LoadRequest*>& requests,
    bool prefetch,
    const std::vector<int32_t>& groupEnds) {
  int i = 0;
  std::vector<LoadRequest*> group;
  for (auto end : groupEnds) {
    while (i < end) {
      group.push_back(requests[i++]);
    }
    readRegion(group, prefetch);
    group.clear();
  }
  if (prefetch && executor_) {
    for (auto i = 0; i < coalescedLoads_.size(); ++i) {
      auto& load = coalescedLoads_[i];
      if (load->state() == CoalescedLoad::State::kPlanned) {
        executor_->add(
            [weakPool = pool_->weak_from_this(),
             weakLoad = std::weak_ptr<cache::CoalescedLoad>(load)]() {
              // Keep the pool alive until the load and its buffers are
              // released.
              auto pool = weakPool.lock();
              if (!pool) {
                return;
              }
              if (auto load = weakLoad.lock()) {
                load->loadOrFuture(nullptr);
              }
            });
      }
    }
  }
}

std::shared_ptr<DirectCoalescedLoad> DirectBufferedInput::coalescedLoad(
    const SeekableInputStream* stream) {
  return streamToCoalescedLoad_.withWLock(
      [&](auto& loads) -> std::shared_ptr<DirectCoalescedLoad> {
        auto it = loads.find(stream);
        if (it == loads.cend()) {
          return nullptr;
        }
        auto load = std::move(it->second);
        loads.erase(it);
        return load;
      });
}

void DirectBufferedInput::reset() {
  BufferedInput::reset();
  for (auto& load : coalescedLoads_) {
    load->cancel();
  }
  coalescedLoads_.clear();
  streamToCoalescedLoad_.wlock()->clear();
  requests_.clear();
}

namespace {
void appendRanges(
    const memory::Allocation& allocation,
    size_t length,
    std::vector<folly::Range<char*>>& buffers) {
  VELOX_CHECK_LE(
      length,
      memory::AllocationTraits::pageBytes(allocation.numPages()),
      "Length exceeds allocation size");
  buffers.reserve(buffers.size() + allocation.numRuns());
  uint64_t offsetInRuns = 0;
  for (int i = 0; i < allocation.numRuns(); ++i) {
    VELOX_CHECK_GE(length, offsetInRuns);
    auto run = allocation.runAt(i);
    const uint64_t bytes = memory::AllocationTraits::pageBytes(run.numPages());
    const uint64_t readSize = std::min(bytes, length - offsetInRuns);
    buffers.emplace_back(run.data<char>(), readSize);
    offsetInRuns += readSize;
    if (offsetInRuns >= length) {
      break;
    }
  }
}

bool duplicateRegion(const LoadRequest& source, const LoadRequest& duplicate) {
  return duplicate.region.offset == source.region.offset &&
      duplicate.region.length == source.region.length;
}

// Gives 'duplicate' its own copy of the source's bytes, unless it can share the
// source's slice of the shared allocation. Duplicates left uncopied resolve to
// the source's slice in getData(), which finds the first request at the offset.
// Gates on 'useSharedAllocation' rather than the source's 'sharedData' so a 3+
// duplicate chain still copies correctly.
void maybeCopyDuplicateRegion(
    const LoadRequest& source,
    LoadRequest& duplicate,
    memory::MemoryPool* pool,
    bool useSharedAllocation) {
  if (useSharedAllocation &&
      duplicate.region.length > DirectBufferedInput::kTinySize) {
    return;
  }
  VELOX_CHECK_EQ(source.buffer.requestBytes, duplicate.buffer.requestBytes);
  VELOX_CHECK(!source.buffer.empty(), "Duplicate region source is empty");
  VELOX_CHECK(
      duplicate.buffer.empty(), "Duplicate region destination is already set");
  if (source.buffer.ownedData.numPages() > 0) {
    const auto numPages =
        memory::AllocationTraits::numPages(duplicate.buffer.requestBytes);
    pool->allocateNonContiguous(numPages, duplicate.buffer.ownedData);
    memory::Allocation::copy(
        source.buffer.ownedData,
        duplicate.buffer.ownedData,
        duplicate.buffer.requestBytes);
  } else {
    VELOX_CHECK(
        !source.buffer.tinyData.empty(),
        "Duplicate tiny region source is empty");
    duplicate.buffer.tinyData = source.buffer.tinyData;
  }
}
} // namespace

void DirectBufferedInput::preload() {
  VELOX_CHECK(!preloadData_.has_value(), "preload() called more than once");
  VELOX_CHECK(requests_.empty(), "preload() must be called before enqueue()");
  preloadData_.emplace();
  preloadData_->size = fileSize_;
  uint64_t storageReadUs{0};
  {
    MicrosecondWallTimer timer(&storageReadUs);
    if (fileSize_ <= kTinySize) {
      preloadData_->tinyData.resize(fileSize_);
      input_->read(preloadData_->tinyData.data(), fileSize_, 0, LogType::FILE);
    } else {
      const auto numPages = memory::AllocationTraits::numPages(fileSize_);
      pool_->allocateNonContiguous(numPages, preloadData_->data);
      std::vector<folly::Range<char*>> buffers;
      appendRanges(preloadData_->data, fileSize_, buffers);
      input_->read(buffers, 0, LogType::FILE);
    }
  }
  ioStatistics_->read().increment(fileSize_);
  ioStatistics_->incRawBytesRead(fileSize_);
  ioStatistics_->queryThreadIoLatencyUs().increment(storageReadUs);
  ioStatistics_->storageReadLatencyUs().increment(storageReadUs);
  ioStatistics_->incTotalScanTimeNs(storageReadUs * 1'000);
}

folly::Range<const char*> DirectBufferedInput::preloadedData(
    uint64_t offset,
    uint64_t length) const {
  VELOX_CHECK(
      preloadData_.has_value(), "preloadedData() called without preload");
  VELOX_CHECK_LT(offset, preloadData_->size, "Offset exceeds preloaded size");
  const auto available =
      std::min<uint64_t>(length, preloadData_->size - offset);
  if (preloadData_->data.numPages() == 0) {
    return {preloadData_->tinyData.data() + offset, available};
  }
  int32_t runIndex;
  int32_t offsetInRun;
  preloadData_->data.findRun(offset, &runIndex, &offsetInRun);
  const auto run = preloadData_->data.runAt(runIndex);
  const auto runBytes = memory::AllocationTraits::pageBytes(run.numPages());
  const auto contiguousBytes =
      std::min<uint64_t>(available, runBytes - offsetInRun);
  return {run.data<const char>() + offsetInRun, contiguousBytes};
}

std::unique_ptr<SeekableInputStream> DirectBufferedInput::read(
    uint64_t offset,
    uint64_t length,
    LogType /*logType*/) const {
  VELOX_CHECK_LE(offset + length, fileSize_);
  return std::make_unique<DirectInputStream>(
      const_cast<DirectBufferedInput*>(this),
      ioStatistics_.get(),
      Region{offset, length},
      input_,
      fileNum_.id(),
      nullptr,
      TrackingId(),
      0,
      options_.loadQuantum());
}

DirectCoalescedLoad::~DirectCoalescedLoad() {
  if (iobufBytes_ > 0) {
    pool_->reportExternalFree(iobufBytes_);
  }
}

std::vector<cache::CachePin> DirectCoalescedLoad::loadData(bool prefetch) {
  const int64_t avoidableAllocationBytes = computeLoadSizes();

  // Zero-copy loads keep the file's IOBufs and allocate nothing from the pool.
  if (zeroCopyIOBufReads_) {
    loadIOBufs(prefetch);
    TestValue::adjust(
        "facebook::velox::cache::DirectCoalescedLoad::loadData", this);
    return {};
  }

  // The shared allocation has its own minimum run, so use it only when it
  // avoids more page padding and duplicate buffers than that minimum.
  constexpr int64_t kMinPaddingBytesToUseSharedAllocation =
      static_cast<int64_t>(memory::AllocationPool::kMinPages) *
      static_cast<int64_t>(memory::AllocationTraits::kPageSize);
  const bool useSharedAllocation =
      avoidableAllocationBytes > kMinPaddingBytesToUseSharedAllocation;

  int64_t size = 0;
  int64_t overread = 0;
  const auto buffers = buildReadRanges(useSharedAllocation, size, overread);

  uint64_t usecs{0};
  {
    MicrosecondWallTimer timer(&usecs);
    input_->read(buffers, requests_[0].region.offset, LogType::FILE);
  }

  ioStatistics_->read().increment(size + overread);
  ioStatistics_->incRawBytesRead(size);
  ioStatistics_->incTotalScanTimeNs(static_cast<int64_t>(usecs * 1'000));
  ioStatistics_->storageReadLatencyUs().increment(usecs);
  ioStatistics_->incRawOverreadBytes(overread);
  if (prefetch) {
    ioStatistics_->prefetch().increment(size + overread);
  }

  fillDuplicates(useSharedAllocation);

  TestValue::adjust(
      "facebook::velox::cache::DirectCoalescedLoad::loadData", this);
  return {};
}

void DirectCoalescedLoad::loadIOBufs(bool prefetch) {
  // One region per non-duplicate request; the gaps between them are not read.
  std::vector<Region> regions;
  std::vector<LoadRequest*> sources;
  regions.reserve(requests_.size());
  sources.reserve(requests_.size());
  int64_t size = 0;
  for (size_t i = 0; i < requests_.size(); ++i) {
    auto& request = requests_[i];
    if (i > 0 && duplicateRegion(requests_[i - 1], request)) {
      continue;
    }
    regions.push_back(
        Region{
            request.region.offset,
            static_cast<uint64_t>(request.buffer.requestBytes)});
    sources.push_back(&request);
    size += request.buffer.requestBytes;
  }

  // Charge the IOBufs to the pool before reading, as an allocation would be.
  if (size > 0) {
    pool_->reportExternalAllocation(size);
    iobufBytes_ = size;
  }

  // vread() counts the raw bytes and the scan time itself.
  std::vector<folly::IOBuf> iobufs(regions.size());
  uint64_t usecs{0};
  {
    MicrosecondWallTimer timer(&usecs);
    input_->vread(
        regions,
        folly::Range<folly::IOBuf*>(iobufs.data(), iobufs.size()),
        LogType::FILE);
  }

  // Keep each request's IOBufs and record how many segments they arrived in.
  for (size_t i = 0; i < sources.size(); ++i) {
    VELOX_CHECK_EQ(
        iobufs[i].computeChainDataLength(),
        regions[i].length,
        "IOBuf read returned a wrong number of bytes");
    for (const auto segment : iobufs[i]) {
      if (!segment.empty()) {
        ioStatistics_->zeroCopySegmentBytes().increment(segment.size());
      }
    }
    sources[i]->iobuf = std::move(iobufs[i]);
  }

  ioStatistics_->read().increment(size);
  ioStatistics_->storageReadLatencyUs().increment(usecs);
  if (prefetch) {
    ioStatistics_->prefetch().increment(size);
  }
}

int64_t DirectCoalescedLoad::computeLoadSizes() {
  int64_t avoidableAllocationBytes{0};
  for (size_t i = 0; i < requests_.size(); ++i) {
    auto& request = requests_[i];
    const auto& region = request.region;
    if (i > 0 && duplicateRegion(requests_[i - 1], request)) {
      request.buffer.requestBytes = requests_[i - 1].buffer.requestBytes;
      if (request.buffer.requestBytes > DirectBufferedInput::kTinySize) {
        avoidableAllocationBytes +=
            static_cast<int64_t>(memory::AllocationTraits::roundUpPageBytes(
                request.buffer.requestBytes));
      }
      continue;
    }
    if (region.length > DirectBufferedInput::kTinySize) {
      if (&request != &requests_.back()) {
        // Request is a little over quantum but is followed by another within
        // the max distance. Coalesce and read the whole region in one piece.
        // This is the only path that does not clamp to 'loadQuantum_', so it is
        // the only one where an oversized region could overflow the int32_t
        // 'requestBytes'. Fail loudly instead of truncating: a wrapped value
        // makes buildReadRanges() read fewer bytes than the region and hand the
        // stream silently wrong data.
        VELOX_CHECK_LE(
            region.length,
            static_cast<uint64_t>(std::numeric_limits<int32_t>::max()),
            "Coalesced region is too large to read in one piece");
        request.buffer.requestBytes = static_cast<int32_t>(region.length);
      } else {
        request.buffer.requestBytes = static_cast<int32_t>(
            std::min<uint64_t>(region.length, loadQuantum_));
      }
      const auto paddedBytes = memory::AllocationTraits::roundUpPageBytes(
          request.buffer.requestBytes);
      avoidableAllocationBytes +=
          static_cast<int64_t>(paddedBytes) - request.buffer.requestBytes;
    } else {
      request.buffer.requestBytes = static_cast<int32_t>(region.length);
    }
  }
  return avoidableAllocationBytes;
}

std::vector<folly::Range<char*>> DirectCoalescedLoad::buildReadRanges(
    bool useSharedAllocation,
    int64_t& size,
    int64_t& overread) {
  std::vector<folly::Range<char*>> buffers;
  uint64_t lastEnd = requests_[0].region.offset;
  for (size_t i = 0; i < requests_.size(); ++i) {
    auto& request = requests_[i];
    const auto& region = request.region;
    if (i > 0 && duplicateRegion(requests_[i - 1], request)) {
      // Shares the source's buffer; filled by fillDuplicates() after the read.
      continue;
    }
    if (region.offset > lastEnd) {
      buffers.emplace_back(
          nullptr,
          // NOLINTNEXTLINE(performance-no-int-to-ptr)
          reinterpret_cast<char*>(
              static_cast<uint64_t>(region.offset - lastEnd)));
      overread += static_cast<int64_t>(buffers.back().size());
    }

    if (region.length <= DirectBufferedInput::kTinySize) {
      request.buffer.tinyData.resize(region.length);
      buffers.emplace_back(request.buffer.tinyData.data(), region.length);
    } else if (useSharedAllocation) {
      request.buffer.sharedData =
          sharedAllocation_.allocateFixed(request.buffer.requestBytes);
      buffers.emplace_back(
          request.buffer.sharedData, request.buffer.requestBytes);
    } else {
      const auto numPages =
          memory::AllocationTraits::numPages(request.buffer.requestBytes);
      pool_->allocateNonContiguous(numPages, request.buffer.ownedData);
      appendRanges(
          request.buffer.ownedData, request.buffer.requestBytes, buffers);
    }
    lastEnd = region.offset + request.buffer.requestBytes;
    size += request.buffer.requestBytes;
  }
  return buffers;
}

void DirectCoalescedLoad::fillDuplicates(bool useSharedAllocation) {
  for (size_t i = 0; i < requests_.size(); ++i) {
    auto& request = requests_[i];
    if (i == 0 || !duplicateRegion(requests_[i - 1], request)) {
      continue;
    }
    maybeCopyDuplicateRegion(
        requests_[i - 1], request, pool_, useSharedAllocation);
  }
}

LoadedBuffer DirectCoalescedLoad::getData(uint64_t offset) {
  // A failed read may have partially filled the request buffers. Only publish
  // them after the complete coalesced load has succeeded.
  if (state() != CoalescedLoad::State::kLoaded) {
    return {};
  }
  auto it = std::lower_bound(
      requests_.begin(),
      requests_.end(),
      offset,
      [](const auto& request, uint64_t targetOffset) {
        return request.region.offset < targetOffset;
      });
  if (it == requests_.end() || it->region.offset != offset) {
    return {};
  }
  if (zeroCopyIOBufReads_) {
    // Lends the IOBufs of the first request at 'offset', which duplicates
    // share.
    return LoadedBuffer{
        .requestBytes = it->buffer.requestBytes,
        .iobuf = &it->iobuf,
    };
  }
  if (it->buffer.sharedData != nullptr) {
    // Duplicates backed by the shared allocation share one read-only slice;
    // nothing is moved.
    return LoadedBuffer{
        .requestBytes = it->buffer.requestBytes,
        .sharedData = it->buffer.sharedData,
    };
  }
  // Skip buffers already handed to earlier duplicate streams.
  while (it != requests_.end() && it->region.offset == offset &&
         it->bufferConsumed) {
    ++it;
  }
  if (it == requests_.end() || it->region.offset != offset) {
    return {};
  }
  it->bufferConsumed = true;
  return std::move(it->buffer);
}

} // namespace facebook::velox::dwio::common
