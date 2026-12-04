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

#include "velox/experimental/cudf/CudfConfig.h"
#include "velox/experimental/cudf/CudfNoDefaults.h"
#include "velox/experimental/cudf/connectors/hive/CachingDataSource.h"

#include "velox/common/caching/AsyncDataCache.h"
#include "velox/common/caching/CacheTTLController.h"
#include "velox/common/caching/FileIds.h"
#include "velox/common/caching/SsdCache.h"
#include "velox/common/file/File.h"
#include "velox/common/io/IoStatistics.h"

#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/pinned_memory.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/device_buffer.hpp>

#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <folly/Conv.h>
#include <folly/executors/CPUThreadPoolExecutor.h>
#include <folly/executors/QueuedImmediateExecutor.h>
#include <folly/executors/thread_factory/NamedThreadFactory.h>
#include <glog/logging.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <string_view>
#include <unordered_map>
#include <vector>

// A cuDF datasource that serves every read (host_read, host_read_async,
// device_read and device_read_async) of a file from Velox's async data cache,
// and reads the bytes the cache lacks through KvikIO. It is meant mainly for
// remote files, where a cache hit saves a network read. Local files are
// supported as well.
//
// Terms used in this file:
//   - Range: the bytes one read asks for, given as a file offset and a size.
//   - Entry: one item in the async data cache. It holds consecutive bytes of
//     the file. Its key is (file, offset of its first byte).
//   - Piece: the part of a range that one entry serves. It is the start of
//     the entry: the whole entry, or less when the range ends first. A piece
//     the cache cannot hold is read without an entry.
//   - Block: one area of memory that holds an entry's bytes. An entry this
//     datasource creates is one block. An entry made by Velox's own file
//     readers can be split into several blocks, at separate memory addresses.
//   - Pin: a handle to an entry. The cache does not evict an entry while a pin
//     on it exists. Not related to pinned buffers.
//   - Pinned buffer: page-locked host memory, which the GPU can copy from
//     directly. Copies to the GPU go through one. Not related to pins.
//   - KvikIO read: a read of the file through KvikIO, from remote storage or
//     from a local disk.
//
// The requested byte range is served piece by piece, starting at its offset.
// Each piece comes from one async data cache entry, looked up by (file, offset
// of the piece):
//   - Entry found: copy its bytes. The entry may end before the end of the
//     range. The next piece then starts where this entry ends.
//   - No entry: fill a new entry with the bytes from this piece's offset to
//     the end of the range, then copy its bytes. The bytes come from the SSD
//     cache when it is enabled and holds them, otherwise from a KvikIO read.
//   - Entry being filled by another read: wait for it, then look it up again.
//   - The async data cache cannot hold the piece (not enough free memory for
//     it, or 2 GiB or more, the most an entry can hold): do a KvikIO read of
//     the bytes from this piece's offset to the end of the range, without the
//     async data cache.
//
// Device reads copy each cached piece to the GPU through pinned buffers, 16 MiB
// at a time. For bytes read without the async data cache, KvikIO downloads
// them into its own pinned buffers, then copies them to the GPU.
// device_read_async() uses two thread pools: a fill thread brings the range
// into the async data cache, waiting for its KvikIO reads, then a copy thread
// copies it to the GPU. The returned future is ready once the bytes are in GPU
// memory.

namespace facebook::velox::cudf_velox::connector::hive {
namespace {

// AsyncDataCache stores entry sizes in an int32_t. Larger pieces are read
// without the cache.
constexpr size_t kMaxCacheEntryBytes = std::numeric_limits<int32_t>::max();

// Size of each pinned buffer. A cached piece is copied to the GPU this many
// bytes at a time. 16 MiB is also KvikIO's default bounce buffer size.
constexpr size_t kPinnedBufferBytes = 16 << 20;

// Threads that put ranges in the cache. A fill thread waits while KvikIO reads
// a miss. The thread count equals KVIKIO_REMOTE_IO_MAX_CONCURRENT_REQUESTS
// (default 256), or 64 when that is 0 (concurrency unlimited).
folly::Executor* fillExecutor() {
  static auto* executor = [] {
    size_t threads = 256;
    if (const char* value =
            std::getenv("KVIKIO_REMOTE_IO_MAX_CONCURRENT_REQUESTS")) {
      threads = folly::to<size_t>(value);
    }
    if (threads == 0) {
      threads = 64;
    }
    return new folly::CPUThreadPoolExecutor(
        threads, std::make_shared<folly::NamedThreadFactory>("CudfCacheFill"));
  }();
  return executor;
}

// Threads that copy a range to the GPU, through pinned buffers from a shared
// pool. The thread count is cudf.kvikio_cache_copy_threads, kept low to limit
// pinned memory. A copy thread waits for a KvikIO read only for the part of a
// range that the async data cache cannot hold.
folly::Executor* copyExecutor() {
  static auto* executor = [] {
    const auto threads = CudfConfig::getInstance().kvikioCacheCopyThreads;
    return new folly::CPUThreadPoolExecutor(
        threads, std::make_shared<folly::NamedThreadFactory>("CudfCacheCopy"));
  }();
  return executor;
}

int deviceOf(cuda::stream_ref stream) {
  int device{};
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
  CUDF_CUDA_TRY(cudaStreamGetDevice(stream.get(), &device));
#else
  CUDF_CUDA_TRY(cudaGetDevice(&device));
#endif
  return device;
}

// Blocks until every copy queued on 'stream' has finished. The caller may then
// use or free the destination.
void waitForStream(cuda::stream_ref stream, int device) {
  const rmm::cuda_set_device_raii onDevice{rmm::cuda_device_id{device}};
  try {
    CUDF_CUDA_TRY(cudaStreamSynchronize(stream.get()));
  } catch (...) {
    // Make sure no copy still writes to the destination.
    if (const auto status = cudaDeviceSynchronize(); status != cudaSuccess) {
      LOG(FATAL) << "cudaDeviceSynchronize failed after stream sync error: "
                 << cudaGetErrorString(status);
    }
    throw;
  }
}

bool isPerThreadDefaultStream(cuda::stream_ref stream) {
#ifdef CUDA_API_PER_THREAD_DEFAULT_STREAM
  return stream.get() == cudaStreamPerThread || stream.get() == nullptr;
#else
  return stream.get() == cudaStreamPerThread;
#endif
}

// Returns cuDF's pinned memory resource. The first
// cudf::get_pinned_memory_resource() call in a process creates cuDF's pinned
// pool. PinnedBufferPool therefore calls this function only to allocate or free
// a buffer, so that a PinnedBufferPool that never lent a buffer allocates
// nothing.
rmm::host_device_async_resource_ref pinnedResource() {
  static const auto resource = cudf::get_pinned_memory_resource();
  return resource;
}

class PinnedBuffer;

// Pinned host memory used as a bounce buffer for copies from the async data
// cache to the GPU, shared by all threads. Every buffer holds
// kPinnedBufferBytes. get() lends a buffer, and the buffer puts its memory back
// into the pool when it is destroyed. No thread keeps the memory, so nothing
// is lost when folly retires an idle thread.
//
// The pool is created once and never destroyed, so it makes no CUDA call after
// main returns. freeCachingDataSourceBuffers() frees its memory before that.
class PinnedBufferPool {
 public:
  static PinnedBufferPool& instance() {
    static auto* pool = new PinnedBufferPool();
    return *pool;
  }

  // Lends a buffer for copies to 'device', which must be the current device.
  // Waits until the last copy out of its memory has finished, so the caller
  // can write to it.
  PinnedBuffer get(int device);

  // Frees the memory in the pool, after its last copies finish. Memory that
  // is lent out at the time is put back later and freed by the next call.
  void freeAll();

  struct Memory {
    int device{-1};
    uint8_t* data{nullptr};
    cudaEvent_t lastCopy{nullptr};
  };

  // Puts memory back on the free list of its device.
  void put(Memory memory);

 private:
  PinnedBufferPool() = default;

  std::mutex mutex_;
  // Free memory, one list per device.
  std::unordered_map<int, std::vector<Memory>> free_;
};

// Pinned memory lent by PinnedBufferPool::get(). Puts the memory back into the
// pool when destroyed, or when an exception is thrown.
class PinnedBuffer {
 public:
  explicit PinnedBuffer(PinnedBufferPool::Memory memory) : memory_(memory) {}

  ~PinnedBuffer() {
    PinnedBufferPool::instance().put(memory_);
  }

  // Not copyable or movable, so the memory is put back exactly once.
  PinnedBuffer(const PinnedBuffer&) = delete;
  PinnedBuffer& operator=(const PinnedBuffer&) = delete;
  PinnedBuffer(PinnedBuffer&&) = delete;
  PinnedBuffer& operator=(PinnedBuffer&&) = delete;

  uint8_t* data() const {
    return memory_.data;
  }

  // Queues a copy of the first 'bytes' bytes of the buffer to 'dst' on the GPU.
  void copyToGpu(size_t bytes, uint8_t* dst, cuda::stream_ref stream) {
    CUDF_CUDA_TRY(cudaMemcpyAsync(
        dst, memory_.data, bytes, cudaMemcpyHostToDevice, stream.get()));
    try {
      CUDF_CUDA_TRY(cudaEventRecord(memory_.lastCopy, stream.get()));
    } catch (...) {
      // In a rare case event recording fails, this ensures the copy finishes
      // using the bounce buffer
      waitForStream(stream, memory_.device);
      throw;
    }
  }

 private:
  PinnedBufferPool::Memory memory_;
};

PinnedBuffer PinnedBufferPool::get(int device) {
  Memory memory;
  memory.device = device;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = free_.find(device);
    if (it != free_.end() && !it->second.empty()) {
      memory = it->second.back();
      it->second.pop_back();
    }
  }
  try {
    if (memory.lastCopy == nullptr) {
      CUDF_CUDA_TRY(
          cudaEventCreateWithFlags(&memory.lastCopy, cudaEventDisableTiming));
    }
    // The memory may still be in use by its last copy to the GPU.
    CUDF_CUDA_TRY(cudaEventSynchronize(memory.lastCopy));
    if (memory.data == nullptr) {
      memory.data = static_cast<uint8_t*>(
          pinnedResource().allocate_sync(kPinnedBufferBytes));
    }
  } catch (...) {
    // Keep what is left of the memory for later use.
    put(memory);
    throw;
  }
  return PinnedBuffer(memory);
}

void PinnedBufferPool::put(Memory memory) {
  std::lock_guard<std::mutex> lock(mutex_);
  // Creates the free list of the device on its first memory.
  auto it = free_.try_emplace(memory.device).first;
  it->second.push_back(memory);
}

void PinnedBufferPool::freeAll() {
  std::lock_guard<std::mutex> lock(mutex_);
  for (auto& [device, memories] : free_) {
    const rmm::cuda_set_device_raii onDevice{rmm::cuda_device_id{device}};
    while (!memories.empty()) {
      const Memory memory = memories.back();
      memories.pop_back();
      if (memory.lastCopy != nullptr) {
        CUDF_CUDA_TRY(cudaEventSynchronize(memory.lastCopy));
        CUDF_CUDA_TRY(cudaEventDestroy(memory.lastCopy));
      }
      if (memory.data != nullptr) {
        pinnedResource().deallocate_sync(memory.data, kPinnedBufferBytes);
      }
    }
  }
}

// One device read: 'bytes' bytes at file 'offset' go to 'dst' on 'device',
// copied on 'stream'.
struct DeviceRead {
  size_t offset;
  size_t bytes;
  uint8_t* dst;
  cuda::stream_ref stream;
  int device;
};

// Holds the KvikIO source and does the reads. Async work keeps it alive, since
// cuDF may destroy the CachingDataSource before that work finishes.
class Reader {
 public:
  Reader(
      std::unique_ptr<cudf::io::datasource> source,
      std::string_view path,
      cache::AsyncDataCache* dataCache,
      std::shared_ptr<IoStats> stats,
      std::shared_ptr<io::IoStatistics> ioStatistics)
      : kvikioSource_(std::move(source)),
        cache_(dataCache),
        fileId_(fileIds(), path),
        ioStats_(std::move(stats)),
        ioStatistics_(std::move(ioStatistics)) {
    VELOX_CHECK_NOT_NULL(kvikioSource_);
    VELOX_CHECK_NOT_NULL(cache_);
    // Register the file with the cache TTL controller, if there is one, so
    // that TTL expiration also removes this file's cache entries. The
    // buffered-input reader does the same when it opens a file.
    if (auto* ttlController = cache::CacheTTLController::getInstance()) {
      ttlController->addOpenFileInfo(fileId_.id());
    }
  }

  size_t fileSize() const {
    return kvikioSource_->size();
  }

  bool supportsDeviceRead() const {
    return kvikioSource_->supports_device_read();
  }

  bool isDeviceReadPreferred(size_t bytes) const {
    return kvikioSource_->is_device_read_preferred(bytes);
  }

  // Returns how many of the 'bytes' bytes at 'offset' are inside the file.
  size_t trimToFile(size_t offset, size_t bytes) const {
    const auto fileSize = kvikioSource_->size();
    return offset < fileSize ? std::min(bytes, fileSize - offset) : 0;
  }

  // Puts the range from 'offset' in the cache, piece by piece, and returns a
  // pin per piece. Stops at the first piece that cannot be cached. The bytes
  // from that piece's offset to the end of the range are then read without the
  // cache.
  std::vector<cache::CachePin> cacheRange(size_t offset, size_t bytes) {
    std::vector<cache::CachePin> pins;
    size_t cached = 0;
    while (cached < bytes) {
      auto pin = cachePiece(offset + cached, bytes - cached);
      if (pin.empty()) {
        break;
      }
      cached += pieceSize(pin, bytes - cached);
      pins.push_back(std::move(pin));
    }
    return pins;
  }

  size_t readToHost(size_t offset, size_t size, uint8_t* dst) {
    const auto bytes = trimToFile(offset, size);
    if (bytes == 0) {
      return 0;
    }
    VELOX_CHECK_NOT_NULL(dst);
    size_t copied = 0;
    while (copied < bytes) {
      const auto wanted = bytes - copied;
      auto pin = cachePiece(offset + copied, wanted);
      if (pin.empty()) {
        // Keep the pieces already copied. Read only the rest.
        const auto bytesRead =
            kvikioSource_->host_read(offset + copied, wanted, dst + copied);
        countBytes(kCudfKvikioCacheBypassBytes, bytesRead);
        return copied + bytesRead;
      }
      const auto pieceBytes = pieceSize(pin, wanted);
      copyFromEntry(pin, pieceBytes, dst + copied);
      copied += pieceBytes;
    }
    return copied;
  }

  std::unique_ptr<cudf::io::datasource::buffer> readToHost(
      size_t offset,
      size_t size) {
    std::vector<uint8_t> bytes(trimToFile(offset, size));
    bytes.resize(readToHost(offset, bytes.size(), bytes.data()));
    return cudf::io::datasource::buffer::create(std::move(bytes));
  }

  // Queues the GPU copies of the cached pieces in 'pins', from cacheRange(),
  // then reads the bytes after the last cached piece, up to the end of the
  // range, without the cache. Returns the number of bytes queued.
  size_t copyRangeToGpu(
      std::vector<cache::CachePin> pins,
      const DeviceRead& read) {
    const rmm::cuda_set_device_raii onDevice{rmm::cuda_device_id{read.device}};
    size_t queued = 0;
    try {
      for (auto& pin : pins) {
        const auto pieceBytes = pieceSize(pin, read.bytes - queued);
        copyCachedPieceToGpu(
            std::move(pin), pieceBytes, read.dst + queued, read);
        queued += pieceBytes;
      }
      if (queued < read.bytes) {
        queued += copyUncachedToGpu(
            read.offset + queued, read.bytes - queued, read.dst + queued, read);
      }
      return queued;
    } catch (...) {
      // Wait for the copies already queued before rethrowing.
      waitForStream(read.stream, read.device);
      throw;
    }
  }

 private:
  void countBytes(std::string_view name, size_t bytes) {
    if (ioStats_) {
      ioStats_->addCounter(
          std::string(name),
          RuntimeCounter(bytes, RuntimeCounter::Unit::kBytes));
    }
  }

  void count(std::string_view name) {
    if (ioStats_) {
      ioStats_->addCounter(std::string(name), RuntimeCounter(1));
    }
  }

  // How many of the 'wanted' bytes the cache entry in 'pin' holds. An entry
  // may be shorter than the request.
  static size_t pieceSize(const cache::CachePin& pin, size_t wanted) {
    const auto entrySize = pin.checkedEntry()->size();
    VELOX_CHECK_GT(entrySize, 0, "A cache entry must hold at least one byte");
    return std::min<size_t>(wanted, entrySize);
  }

  // Whether a new entry of 'size' bytes can fit in the memory pool after the
  // cache drops every entry that no read is using right now (idle). The cache
  // shares the pool with queries and others:
  //
  //   |<--------------------------- capacity --------------------------->|
  //   |<------------------- usedBytes ------------------->|
  //   |<-- outsideCacheBytes -->|<------ cacheBytes ----->|<--- free --->|
  //   |                         |<- in use ->|<-- idle -->|              |
  //
  // An entry being filled or read is in use and cannot be dropped. When a new
  // entry is larger than 'idle + free', Velox drops the idle entries, then
  // fails anyway. Velox has no counter for the bytes in use. This check
  // therefore counts all of 'cacheBytes' as droppable, and lets through some
  // entries that cannot fit.
  //
  // The pool can also round an entry under 1 MiB up, for example from 5 pages
  // to 8. The extra pages count as outside the cache, and the check can then
  // turn away an entry that would fit.
  bool fitsInCache(size_t size) const {
    const auto* allocator = cache_->allocator();
    const uint64_t usedBytes = allocator->totalUsedBytes();
    const uint64_t cacheBytes =
        memory::AllocationTraits::pageBytes(cache_->cachedPages());
    // 'usedBytes' and 'cacheBytes' are separate counts, and 'cacheBytes' can be
    // the larger one:
    //   - A 2500-byte entry adds 2500 to 'usedBytes', but 4096 (one whole
    //     4 KiB page) to 'cacheBytes'.
    //   - When Velox drops entries, it can free their memory, which lowers
    //     'usedBytes', before it lowers 'cacheBytes'. A check in between still
    //     sees those entries in 'cacheBytes'.
    // In that case, count nothing as outside the cache.
    const uint64_t outsideCacheBytes =
        usedBytes > cacheBytes ? usedBytes - cacheBytes : 0;
    return size + outsideCacheBytes <= allocator->capacity();
  }

  // Finds the cache entry at 'offset', or creates an empty one. Returns:
  //   - a shared pin: the entry is filled and ready to read;
  //   - an exclusive pin: a new, empty entry that the caller must fill;
  //   - an empty pin: the cache cannot be used for this piece now.
  // When the empty pin is because another reader is filling the entry, and
  // 'otherReaderFill' is not null, it is set to wait for that reader.
  cache::CachePin findOrCreateEntry(
      size_t offset,
      size_t size,
      folly::SemiFuture<bool>* otherReaderFill) {
    const cache::RawFileCacheKey key{fileId_.id(), offset};
    cache::CachePin pin;
    // An entry exists: find() returns it whatever its size, or an empty pin
    // while another reader fills it. The entry may be shorter or longer than
    // 'size'. findOrCreate() would treat a shorter entry as stale and replace
    // it. It is therefore called only on a miss.
    if (auto found = cache_->find(key, otherReaderFill)) {
      pin = std::move(found.value());
    } else {
      // Cache miss.
      if (!fitsInCache(size)) {
        return {};
      }
      try {
        pin = cache_->findOrCreate(
            key, size, /*contiguous=*/true, otherReaderFill);
      } catch (const VeloxRuntimeError& error) {
        if (error.errorCode() != error_code::kNoCacheSpace) {
          throw;
        }
        // The cache has no room.
        return {};
      }
    }
    // The pin is empty when another reader is filling the entry.
    return pin;
  }

  // Returns a pin on a filled cache entry that starts at 'offset', reading the
  // bytes from KvikIO on a miss. The entry may hold fewer than 'size' bytes.
  // Returns an empty pin when the piece must be read without the cache.
  cache::CachePin cachePiece(size_t offset, size_t size) {
    // Too big for one async data cache entry.
    if (size > kMaxCacheEntryBytes) {
      return {};
    }
    auto otherReaderFill = folly::SemiFuture<bool>::makeEmpty();
    auto pin = findOrCreateEntry(offset, size, &otherReaderFill);
    // Another read is filling this entry. Wait for it, then look it up again.
    if (pin.empty() && otherReaderFill.valid()) {
      std::move(otherReaderFill)
          .via(&folly::QueuedImmediateExecutor::instance())
          .wait();
      pin = findOrCreateEntry(offset, size, nullptr);
    }
    // The async data cache cannot be used for this piece: no room, or the
    // entry is still being filled after the wait.
    if (pin.empty()) {
      return pin;
    }
    auto* entry = pin.checkedEntry();
    // Hit: the entry is already filled. It may hold fewer than 'size' bytes.
    if (!entry->isExclusive()) {
      const auto bytes = pieceSize(pin, size);
      countBytes(kCudfKvikioCacheHitBytes, bytes);
      if (ioStatistics_) {
        ioStatistics_->ramHit().increment(bytes);
      }
      if (bytes < size) {
        count(kCudfKvikioCacheReusedPrefixes);
        countBytes(kCudfKvikioCacheReusedPrefixBytes, bytes);
      }
      return pin;
    }
    // Miss: this read created a new, empty RAM entry. Fill it with the piece's
    // bytes, from the SSD cache if the SSD cache holds them, otherwise from the
    // file through KvikIO.
    if (fillEntryFromSsd(pin, offset)) {
      countBytes(kCudfKvikioCacheSsdBytes, size);
      if (ioStatistics_) {
        ioStatistics_->ssdRead().increment(size);
      }
    } else {
      const auto bytesRead = kvikioSource_->host_read(
          offset, size, reinterpret_cast<uint8_t*>(entry->contiguousData()));
      // Never make a partly filled entry readable.
      VELOX_CHECK_EQ(bytesRead, size, "Short KvikIO read while filling cache");
      countBytes(kCudfKvikioCacheMissBytes, size);
    }
    // An SSD cache entry holds at most 8 MiB. A larger entry is not saved to
    // the SSD cache. Velox's buffered input stays within the same limit (its
    // load quantum).
    const bool ssdSavable = size <= (1 << cache::SsdRun::kSizeBits);
    // Filled: make the entry readable by other reads (shared).
    entry->setExclusiveToShared(ssdSavable);
    return pin;
  }

  // Fills the new entry in 'pin', for the piece at 'offset', from the SSD
  // cache. Returns false when there is no SSD cache, when the SSD cache holds
  // no copy of exactly the piece's size, or when reading the SSD cache fails.
  bool fillEntryFromSsd(cache::CachePin& pin, size_t offset) {
    auto* ssdCache = cache_->ssdCache();
    if (ssdCache == nullptr) {
      return false;
    }
    auto& ssdFile = ssdCache->file(fileId_.id());
    auto ssdPin = ssdFile.find(cache::RawFileCacheKey{fileId_.id(), offset});
    if (ssdPin.empty()) {
      return false;
    }
    // The SSD cache's copy may differ in size from the piece. Read the piece
    // from KvikIO in this case.
    if (ssdPin.run().size() != pin.checkedEntry()->size()) {
      return false;
    }
    std::vector<cache::SsdPin> ssdPins;
    ssdPins.push_back(std::move(ssdPin));
    // load() takes vectors of pins. A pin on an entry being filled cannot be
    // copied. Move it into the vector, then back.
    std::vector<cache::CachePin> pins;
    pins.push_back(std::move(pin));
    try {
      ssdFile.load(ssdPins, pins);
    } catch (const std::exception& e) {
      LOG(ERROR) << "IOERR: Failed SSD cache load "
                 << pins[0].checkedEntry()->toString() << ": " << e.what();
      // Erase the unusable SSD cache entry. A later RAM miss then reads from
      // KvikIO, not from the SSD cache.
      ssdFile.erase(cache::RawFileCacheKey{fileId_.id(), offset});
      pin = std::move(pins[0]);
      return false;
    }
    pin = std::move(pins[0]);
    return true;
  }

  // Copies the first 'bytes' bytes of a cached piece to 'dst' in host memory.
  static void
  copyFromEntry(const cache::CachePin& pin, size_t bytes, uint8_t* dst) {
    // Loops over the entry's blocks. An entry this datasource creates has one
    // block. An entry made by Velox's own file readers can have several.
    for (const auto& block : pin.checkedEntry()->dataRanges(bytes)) {
      std::memcpy(dst, block.data(), block.size());
      dst += block.size();
    }
  }

  // Queues the GPU copy of the first 'bytes' bytes of a cached piece, through
  // pinned buffers from the shared pool.
  static void copyCachedPieceToGpu(
      cache::CachePin pin,
      size_t bytes,
      uint8_t* dst,
      const DeviceRead& read) {
    // Loops over the entry's blocks. An entry this datasource creates has one
    // block. An entry made by Velox's own file readers can have several.
    for (const auto& block : pin.checkedEntry()->dataRanges(bytes)) {
      // Copies the block kPinnedBufferBytes at a time, the size of a pinned
      // buffer.
      for (size_t copied = 0; copied < block.size();
           copied += kPinnedBufferBytes) {
        const auto bytesToCopy =
            std::min(kPinnedBufferBytes, block.size() - copied);
        auto buffer = PinnedBufferPool::instance().get(read.device);
        std::memcpy(buffer.data(), block.data() + copied, bytesToCopy);
        buffer.copyToGpu(bytesToCopy, dst, read.stream);
        dst += bytesToCopy;
      }
    }
  }

  // Reads 'bytes' bytes at 'offset' through KvikIO into GPU memory, without the
  // cache. KvikIO downloads them into its own pinned buffers, then copies them
  // to the GPU. cuDF's device_read() first waits for the copies already queued
  // on 'read.stream'. Returns the number of bytes read.
  size_t copyUncachedToGpu(
      size_t offset,
      size_t bytes,
      uint8_t* dst,
      const DeviceRead& read) {
    const auto bytesRead =
        kvikioSource_->device_read(offset, bytes, dst, read.stream);
    countBytes(kCudfKvikioCacheBypassBytes, bytesRead);
    return bytesRead;
  }

  std::unique_ptr<cudf::io::datasource> kvikioSource_;
  // The cache must outlive every read still queued on the fill and copy
  // threads.
  cache::AsyncDataCache* cache_;
  StringIdLease fileId_;
  std::shared_ptr<IoStats> ioStats_;
  std::shared_ptr<io::IoStatistics> ioStatistics_;
};

// The datasource cuDF reads from. The reads themselves are done by Reader.
class CachingDataSource final : public cudf::io::datasource {
 public:
  CachingDataSource(
      std::unique_ptr<cudf::io::datasource> kvikioSource,
      std::string_view path,
      cache::AsyncDataCache* cache,
      std::shared_ptr<IoStats> ioStats,
      std::shared_ptr<io::IoStatistics> ioStatistics)
      : reader_(
            std::make_shared<Reader>(
                std::move(kvikioSource),
                path,
                cache,
                std::move(ioStats),
                std::move(ioStatistics))) {}

  size_t size() const override {
    return reader_->fileSize();
  }

  bool supports_device_read() const override {
    return reader_->supportsDeviceRead();
  }

  bool is_device_read_preferred(size_t bytes) const override {
    return reader_->isDeviceReadPreferred(bytes);
  }

  std::unique_ptr<buffer> host_read(size_t offset, size_t bytes) override {
    return reader_->readToHost(offset, bytes);
  }

  size_t host_read(size_t offset, size_t bytes, uint8_t* dst) override {
    return reader_->readToHost(offset, bytes, dst);
  }

  // The host reads run when cuDF calls get(), on cuDF's thread.
  std::future<std::unique_ptr<buffer>> host_read_async(
      size_t offset,
      size_t bytes) override {
    return std::async(std::launch::deferred, [reader = reader_, offset, bytes] {
      return reader->readToHost(offset, bytes);
    });
  }

  std::future<size_t> host_read_async(size_t offset, size_t bytes, uint8_t* dst)
      override {
    return std::async(
        std::launch::deferred, [reader = reader_, offset, bytes, dst] {
          return reader->readToHost(offset, bytes, dst);
        });
  }

  std::future<size_t> device_read_async(
      size_t offset,
      size_t bytes,
      uint8_t* dst,
      cuda::stream_ref stream) override {
    // cudaStreamPerThread picks a different stream on each thread. The read
    // must run on the thread that passed it, not on a fill or copy thread.
    if (isPerThreadDefaultStream(stream)) {
      std::promise<size_t> result;
      try {
        result.set_value(device_read(offset, bytes, dst, stream));
      } catch (...) {
        result.set_exception(std::current_exception());
      }
      return result.get_future();
    }

    bytes = reader_->trimToFile(offset, bytes);
    if (bytes == 0) {
      std::promise<size_t> nothingToRead;
      nothingToRead.set_value(0);
      return nothingToRead.get_future();
    }
    VELOX_CHECK_NOT_NULL(dst);
    const DeviceRead read{offset, bytes, dst, stream, deviceOf(stream)};
    // Ready once the copy thread has queued every GPU copy of the read.
    auto copiesQueuedPromise = std::make_shared<std::promise<size_t>>();
    auto copiesQueued = copiesQueuedPromise->get_future();

    // The future has a deferred policy and will run on the thread that calls
    // get().
    auto bytesInGpu = std::async(
        std::launch::deferred,
        [copiesQueued = std::move(copiesQueued), read]() mutable {
          const auto bytes = copiesQueued.get();
          waitForStream(read.stream, read.device);
          return bytes;
        });

    // Put the range in the cache on a fill thread, then copy it to the GPU on
    // a copy thread.
    fillExecutor()->add([reader = reader_, read, copiesQueuedPromise] {
      try {
        auto pins = reader->cacheRange(read.offset, read.bytes);
        copyExecutor()->add([reader,
                             read,
                             copiesQueuedPromise,
                             pins = std::move(pins)]() mutable {
          try {
            copiesQueuedPromise->set_value(
                reader->copyRangeToGpu(std::move(pins), read));
          } catch (...) {
            copiesQueuedPromise->set_exception(std::current_exception());
          }
        });
      } catch (...) {
        copiesQueuedPromise->set_exception(std::current_exception());
      }
    });

    return bytesInGpu;
  }

  size_t device_read(
      size_t offset,
      size_t bytes,
      uint8_t* dst,
      cuda::stream_ref stream) override {
    bytes = reader_->trimToFile(offset, bytes);
    if (bytes == 0) {
      return 0;
    }
    VELOX_CHECK_NOT_NULL(dst);
    const DeviceRead read{offset, bytes, dst, stream, deviceOf(stream)};
    // Runs on the caller's thread, not on the two pools.
    const auto queued =
        reader_->copyRangeToGpu(reader_->cacheRange(offset, bytes), read);
    waitForStream(read.stream, read.device);
    return queued;
  }

  std::unique_ptr<buffer>
  device_read(size_t offset, size_t bytes, cuda::stream_ref stream) override {
    const auto readSize = reader_->trimToFile(offset, bytes);
    rmm::device_buffer result(readSize, stream, get_temp_mr());
    const auto bytesRead = device_read(
        offset, readSize, static_cast<uint8_t*>(result.data()), stream);
    result.resize(bytesRead, stream);
    return buffer::create(std::move(result));
  }

 private:
  std::shared_ptr<Reader> reader_;
};

} // namespace

std::unique_ptr<cudf::io::datasource> maybeCacheKvikioDataSource(
    std::unique_ptr<cudf::io::datasource> kvikioSource,
    std::string_view path,
    cache::AsyncDataCache* cache,
    bool cacheable,
    std::shared_ptr<IoStats> ioStats,
    std::shared_ptr<io::IoStatistics> ioStatistics) {
  if (cache == nullptr || !cacheable) {
    return kvikioSource;
  }
  return std::make_unique<CachingDataSource>(
      std::move(kvikioSource),
      path,
      cache,
      std::move(ioStats),
      std::move(ioStatistics));
}

void freeCachingDataSourceBuffers() {
  PinnedBufferPool::instance().freeAll();
}

} // namespace facebook::velox::cudf_velox::connector::hive
