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

#include <folly/executors/QueuedImmediateExecutor.h>

#include "velox/common/time/Timer.h"
#include "velox/dwio/common/DirectBufferedInput.h"
#include "velox/dwio/common/DirectInputStream.h"

using ::facebook::velox::common::Region;

namespace facebook::velox::dwio::common {

using velox::cache::ScanTracker;
using velox::cache::TrackingId;
using velox::memory::MemoryAllocator;

DirectInputStream::DirectInputStream(
    DirectBufferedInput* bufferedInput,
    IoStatistics* ioStats,
    const Region& region,
    std::shared_ptr<ReadFileInputStream> input,
    uint64_t fileNum,
    std::shared_ptr<ScanTracker> tracker,
    TrackingId trackingId,
    uint64_t groupId,
    int32_t loadQuantum)
    : bufferedInput_(bufferedInput),
      ioStats_(ioStats),
      input_(std::move(input)),
      region_(region),
      fileNum_(fileNum),
      tracker_(std::move(tracker)),
      trackingId_(trackingId),
      groupId_(groupId),
      loadQuantum_(loadQuantum) {}

DirectInputStream::~DirectInputStream() {
  loadedData_.releaseOwnedIOBuf();
}

bool DirectInputStream::Next(const void** buffer, int32_t* size) {
  if (offsetInRegion_ >= region_.length) {
    *size = 0;
    return false;
  }
  loadPosition();

  *buffer = reinterpret_cast<const void**>(run_ + offsetInRun_);
  *size = runSize_ - offsetInRun_;
  if (offsetInRegion_ + *size > region_.length) {
    *size = region_.length - offsetInRegion_;
  }
  offsetInRun_ += *size;
  offsetInRegion_ += *size;

  if (tracker_) {
    tracker_->recordRead(trackingId_, *size, fileNum_, groupId_);
  }
  return true;
}

void DirectInputStream::BackUp(int32_t count) {
  VELOX_CHECK_GE(count, 0, "can't backup negative distances");

  const uint64_t unsignedCount = static_cast<uint64_t>(count);
  VELOX_CHECK_LE(unsignedCount, offsetInRun_, "Can't backup that much!");
  offsetInRegion_ -= unsignedCount;
}

bool DirectInputStream::SkipInt64(int64_t count) {
  if (count < 0) {
    return false;
  }
  const uint64_t unsignedCount = static_cast<uint64_t>(count);
  if (unsignedCount + offsetInRegion_ <= region_.length) {
    offsetInRegion_ += unsignedCount;
    return true;
  }
  offsetInRegion_ = region_.length;
  return false;
}

int64_t DirectInputStream::ByteCount() const {
  return static_cast<int64_t>(offsetInRegion_);
}

void DirectInputStream::seekToPosition(PositionProvider& seekPosition) {
  offsetInRegion_ = seekPosition.next();
  VELOX_CHECK_LE(offsetInRegion_, region_.length);
}

std::string DirectInputStream::getName() const {
  return fmt::format(
      "DirectInputStream {} of {}", offsetInRegion_, region_.length);
}

size_t DirectInputStream::positionSize() const {
  // not compressed, so only need 1 position (uncompressed position)
  return 1;
}

namespace {
std::vector<folly::Range<char*>>
makeRanges(size_t size, memory::Allocation& data, std::string& tinyData) {
  std::vector<folly::Range<char*>> buffers;
  if (data.numPages() > 0) {
    buffers.reserve(data.numRuns());
    uint64_t offsetInRuns = 0;
    for (int i = 0; i < data.numRuns(); ++i) {
      auto run = data.runAt(i);
      uint64_t bytes = memory::AllocationTraits::pageBytes(run.numPages());
      uint64_t readSize = std::min(bytes, size - offsetInRuns);
      buffers.push_back(folly::Range<char*>(run.data<char>(), readSize));
      offsetInRuns += readSize;
    }
  } else {
    buffers.push_back(folly::Range<char*>(tinyData.data(), size));
  }
  return buffers;
}
} // namespace

void DirectInputStream::LoadedData::set(
    LoadedBuffer&& loaded,
    std::shared_ptr<void> load) {
  // 'owned' must be empty; loadPosition() reaches set() once per stream under
  // 'loaded_'. Allocation's move assignment rebinds the runs without
  // returning the old ones to the pool, so overwriting a live allocation
  // loses its pages while the pool keeps counting them until teardown.
  // valid() below does not catch that: it counts live representations, and a
  // dropped one still reads as valid. Hard check, not a DCHECK, because the
  // failure is a silent leak; not repaired by freeing here, because a second
  // set() on one stream means the load lifecycle changed and needs review.
  VELOX_CHECK_EQ(owned.numPages(), 0, "set() would drop a live allocation");

  // Drop any previous slice first. Adopting 'loaded' must not leave a stale
  // borrowed pointer live alongside the new representation, since
  // loadPosition() dispatches on the shared slice ahead of the owned ones.
  resetShared();
  owned = std::move(loaded.ownedData);
  tiny = std::move(loaded.tinyData);
  if (loaded.sharedData != nullptr) {
    sharedPtr = loaded.sharedData;
    sharedHolder = std::move(load);
  } else if (loaded.iobuf != nullptr) {
    iobuf = loaded.iobuf;
    sharedHolder = std::move(load);
  }
  VELOX_CHECK(valid(), "Loaded data has multiple live representations");
}

bool DirectInputStream::LoadedData::valid() const {
  return (static_cast<int>(sharedPtr != nullptr) +
          static_cast<int>(iobuf != nullptr) +
          static_cast<int>(owned.numPages() > 0) +
          static_cast<int>(!tiny.empty())) <= 1;
}

void DirectInputStream::LoadedData::releaseOwnedIOBuf() {
  ownedIOBuf = folly::IOBuf();
  if (ownedIOBufBytes > 0) {
    iobufPool->reportExternalFree(ownedIOBufBytes);
    ownedIOBufBytes = 0;
  }
}

void DirectInputStream::LoadedData::resetShared() {
  sharedPtr = nullptr;
  sharedHolder.reset();
  iobuf = nullptr;
  segment = nullptr;
  segmentOffset = 0;
}

void DirectInputStream::loadSync() {
  // Zero-copy reads keep the file's IOBufs and allocate nothing from the pool.
  if (bufferedInput_->zeroCopyIOBufReads()) {
    loadIOBufSync();
    return;
  }

  if (region_.length < DirectBufferedInput::kTinySize &&
      loadedData_.owned.numPages() == 0) {
    loadedData_.tiny.resize(region_.length);
  } else {
    const auto numPages =
        memory::AllocationTraits::numPages(loadedRegion_.length);
    if (numPages > loadedData_.owned.numPages()) {
      bufferedInput_->pool()->allocateNonContiguous(
          numPages, loadedData_.owned);
    }
  }

  ioStats_->incRawBytesRead(loadedRegion_.length);
  auto ranges =
      makeRanges(loadedRegion_.length, loadedData_.owned, loadedData_.tiny);
  uint64_t usecs = 0;
  {
    MicrosecondWallTimer timer(&usecs);
    input_->read(ranges, loadedRegion_.offset, LogType::FILE);
  }
  ioStats_->read().increment(loadedRegion_.length);
  ioStats_->queryThreadIoLatencyUs().increment(usecs);
  ioStats_->storageReadLatencyUs().increment(usecs);
  ioStats_->incTotalScanTimeNs(usecs * 1'000);
}

void DirectInputStream::loadIOBufSync() {
  // Free the previous IOBufs and charge the new ones before reading, as an
  // allocation would be.
  loadedData_.releaseOwnedIOBuf();
  const auto length = static_cast<int64_t>(loadedRegion_.length);
  loadedData_.iobufPool = bufferedInput_->pool();
  loadedData_.iobufPool->reportExternalAllocation(length);
  loadedData_.ownedIOBufBytes = length;

  // vread() counts the raw bytes and the scan time itself.
  uint64_t usecs = 0;
  {
    MicrosecondWallTimer timer(&usecs);
    input_->vread(
        folly::Range<const Region*>(&loadedRegion_, 1),
        folly::Range<folly::IOBuf*>(&loadedData_.ownedIOBuf, 1),
        LogType::FILE);
  }
  VELOX_CHECK_EQ(
      loadedData_.ownedIOBuf.computeChainDataLength(),
      loadedRegion_.length,
      "IOBuf read returned a wrong number of bytes");
  for (const auto segment : loadedData_.ownedIOBuf) {
    if (!segment.empty()) {
      ioStats_->zeroCopySegmentBytes().increment(segment.size());
    }
  }
  loadedData_.iobuf = &loadedData_.ownedIOBuf;

  ioStats_->read().increment(length);
  ioStats_->queryThreadIoLatencyUs().increment(usecs);
  ioStats_->storageReadLatencyUs().increment(usecs);
}

void DirectInputStream::positionInIOBuf(uint64_t offsetInData) {
  // Restart from the head if the position is before the cached segment.
  auto& data = loadedData_;
  if (data.segment == nullptr || offsetInData < data.segmentOffset) {
    data.segment = data.iobuf;
    data.segmentOffset = 0;
  }

  // Walk forward to the segment holding the position. The chain holds exactly
  // 'loadedRegion_.length' bytes, so this stops before wrapping around.
  while (offsetInData >= data.segmentOffset + data.segment->length()) {
    data.segmentOffset += data.segment->length();
    data.segment = data.segment->next();
  }

  run_ = const_cast<uint8_t*>(data.segment->data());
  runSize_ = static_cast<uint32_t>(data.segment->length());
  offsetInRun_ = static_cast<int>(offsetInData - data.segmentOffset);
  offsetOfRun_ = data.segmentOffset;
}

void DirectInputStream::loadPosition() {
  VELOX_CHECK_LT(
      offsetInRegion_,
      region_.length,
      "Reading past the end of {} in file {}",
      region_.toString(),
      fileNum_);

  // Fast path: serve from preloaded whole-file data.
  if (bufferedInput_->preloaded()) {
    const auto range = bufferedInput_->preloadedData(
        region_.offset + offsetInRegion_, region_.length - offsetInRegion_);
    run_ = reinterpret_cast<uint8_t*>(const_cast<char*>(range.data()));
    runSize_ = range.size();
    offsetInRun_ = 0;
    offsetOfRun_ = 0;
    return;
  }

  if (!loaded_) {
    loaded_ = true;
    auto load = bufferedInput_->coalescedLoad(this);
    if (load != nullptr) {
      folly::SemiFuture<bool> waitFuture(false);
      uint64_t loadUs = 0;
      {
        MicrosecondWallTimer timer(&loadUs);
        if (!load->loadOrFuture(&waitFuture)) {
          waitFuture.wait();
        }
        loadedRegion_.offset = region_.offset;
        auto loaded = load->getData(region_.offset);
        loadedRegion_.length = loaded.requestBytes;
        loadedData_.set(std::move(loaded), load);
      }
      ioStats_->queryThreadIoLatencyUs().increment(loadUs);
      // DirectCoalescedLoad always reads from remote storage, not SSD.
      ioStats_->coalescedStorageLoadLatencyUs().increment(loadUs);
    } else {
      // Standalone stream, not part of coalesced load.
      loadedRegion_.offset = 0;
      loadedRegion_.length = 0;
    }
  }

  // Check if position outside of loaded bounds.
  if (loadedRegion_.length == 0 ||
      region_.offset + offsetInRegion_ < loadedRegion_.offset ||
      region_.offset + offsetInRegion_ >=
          loadedRegion_.offset + loadedRegion_.length) {
    // Outside the loaded range: drop the borrowed slice; loadSync() reloads
    // below.
    loadedData_.resetShared();
    loadedRegion_.offset = region_.offset + offsetInRegion_;
    loadedRegion_.length = (offsetInRegion_ + loadQuantum_ <= region_.length)
        ? loadQuantum_
        : (region_.length - offsetInRegion_);

    // Since the loadSync method updates the metric, but it is conditionally
    // executed, we also need to update the metric in the loadData method.
    loadSync();
  }

  VELOX_DCHECK(
      loadedData_.valid(),
      "DirectInputStream has multiple live buffer representations");

  const auto offsetInData =
      offsetInRegion_ - (loadedRegion_.offset - region_.offset);
  if (loadedData_.iobuf != nullptr) {
    positionInIOBuf(offsetInData);
  } else if (loadedData_.hasShared()) {
    run_ = reinterpret_cast<uint8_t*>(const_cast<char*>(loadedData_.sharedPtr));
    runSize_ = static_cast<uint32_t>(loadedRegion_.length);
    offsetInRun_ = static_cast<int>(offsetInData);
    offsetOfRun_ = 0;
  } else if (loadedData_.owned.numPages() == 0) {
    run_ = reinterpret_cast<uint8_t*>(loadedData_.tiny.data());
    runSize_ = static_cast<uint32_t>(loadedData_.tiny.size());
    offsetInRun_ = offsetInData;
    offsetOfRun_ = 0;
  } else {
    loadedData_.owned.findRun(offsetInData, &runIndex_, &offsetInRun_);
    offsetOfRun_ = offsetInData - offsetInRun_;
    auto run = loadedData_.owned.runAt(runIndex_);
    run_ = run.data();
    runSize_ = memory::AllocationTraits::pageBytes(run.numPages());
    if (offsetOfRun_ + runSize_ > loadedRegion_.length) {
      runSize_ = loadedRegion_.length - offsetOfRun_;
    }
  }
  VELOX_CHECK_LT(offsetInRun_, runSize_);
}

} // namespace facebook::velox::dwio::common
