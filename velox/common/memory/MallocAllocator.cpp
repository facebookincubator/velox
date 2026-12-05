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

#include "velox/common/memory/MallocAllocator.h"
#include <folly/memory/Malloc.h>
#include <folly/system/HardwareConcurrency.h>
#include "velox/common/memory/Memory.h"

#include <sys/mman.h>

DEFINE_bool(
    velox_enable_inplace_aligned_realloc,
    false,
    "If true, MallocAllocator grows allocations with alignment above 16 "
    "bytes in place with jemalloc xallocx() when the old size is at least "
    "--velox_inplace_aligned_realloc_min_bytes. Failed attempts fall back to "
    "allocate, copy and free.");

DEFINE_uint64(
    velox_inplace_aligned_realloc_min_bytes,
    16 << 10,
    "Smallest old size for --velox_enable_inplace_aligned_realloc.");

namespace facebook::velox::memory {
MallocAllocator::MallocAllocator(const Options& options)
    : kind_(MemoryAllocator::Kind::kMalloc),
      mallocContiguousEnabled_(options.mallocContiguousEnabled),
      capacity_(options.capacity),
      reservationByteLimit_(options.reservationByteLimit),
      reserveFunc_(
          [this](uint32_t& counter, uint32_t increment, std::mutex& lock) {
            return incrementUsageWithReservationFunc(counter, increment, lock);
          }),
      releaseFunc_(
          [&](uint32_t& counter, uint32_t decrement, std::mutex& lock) {
            decrementUsageWithReservationFunc(counter, decrement, lock);
            return true;
          }),
      reservations_(folly::available_concurrency()) {}

MallocAllocator::~MallocAllocator() {
  // TODO: Remove the check when memory leak issue is resolved.
  if (FLAGS_velox_memory_leak_check_enabled) {
    VELOX_CHECK(
        ((allocatedBytes_ - reservations_.read()) == 0) &&
            (numAllocated_ == 0) && (numMapped_ == 0),
        "{}",
        toString());
  }
}

bool MallocAllocator::allocateNonContiguousWithoutRetry(
    const SizeMix& sizeMix,
    Allocation& out) {
  freeNonContiguous(out);
  if (sizeMix.totalPages == 0) {
    return true;
  }
  const auto totalBytes = AllocationTraits::pageBytes(sizeMix.totalPages);
  if (testingHasInjectedFailure(InjectedFailure::kCap) ||
      !incrementUsage(totalBytes)) {
    const auto errorMsg = fmt::format(
        "Exceeded memory allocator limit when allocating {} new pages"
        ", the memory allocator capacity is {}, the allocated bytes is {}",
        sizeMix.totalPages,
        succinctBytes(capacity_),
        succinctBytes(allocatedBytes_));
    VELOX_MEM_LOG_EVERY_MS(WARNING, 1000) << errorMsg;
    setAllocatorFailureMessage(errorMsg);
    return false;
  }

  std::vector<void*> buffers;
  buffers.reserve(sizeMix.numSizes);
  for (int32_t i = 0; i < sizeMix.numSizes; ++i) {
    MachinePageCount numSizeClassPages =
        sizeMix.sizeCounts[i] * sizeClassSizes_[sizeMix.sizeIndices[i]];
    void* ptr = nullptr;
    // Trigger allocation failure by skipping malloc
    if (!testingHasInjectedFailure(InjectedFailure::kAllocate)) {
      stats_.recordAllocate(
          AllocationTraits::pageBytes(sizeClassSizes_[sizeMix.sizeIndices[i]]),
          sizeMix.sizeCounts[i],
          [&]() {
            ptr = ::malloc(
                AllocationTraits::pageBytes(numSizeClassPages)); // NOLINT
          });
    }
    if (ptr == nullptr) {
      // Failed to allocate memory from memory.
      const auto errorMsg = fmt::format(
          "Malloc failed to allocate {} of memory while allocating for "
          "non-contiguous allocation of {} pages",
          succinctBytes(AllocationTraits::pageBytes(numSizeClassPages)),
          sizeMix.totalPages);
      VELOX_MEM_LOG(WARNING) << errorMsg;
      setAllocatorFailureMessage(errorMsg);
      break;
    }
    buffers.push_back(ptr);
    out.append(reinterpret_cast<uint8_t*>(ptr), numSizeClassPages); // NOLINT
  }

  if (buffers.size() != sizeMix.numSizes) {
    // Failed to allocate memory using malloc. Free any malloced pages and
    // return false.
    for (auto* buffer : buffers) {
      ::free(buffer);
    }
    out.clear();
    VELOX_MEM_LOG(WARNING)
        << "Failed to allocate memory for non-contiguous allocation of "
        << sizeMix.totalPages << " pages";
    decrementUsage(totalBytes);
    return false;
  }

  // Successfully allocated all pages.
  numAllocated_.fetch_add(sizeMix.totalPages);
  return true;
}

bool MallocAllocator::allocateContiguousWithoutRetry(
    MachinePageCount numPages,
    Allocation* collateral,
    ContiguousAllocation& allocation,
    MachinePageCount maxPages) {
  bool result;
  stats_.recordAllocate(AllocationTraits::pageBytes(numPages), 1, [&]() {
    result = allocateContiguousImpl(numPages, collateral, allocation, maxPages);
  });
  return result;
}

bool MallocAllocator::allocateContiguousImpl(
    MachinePageCount numPages,
    Allocation* collateral,
    ContiguousAllocation& allocation,
    MachinePageCount maxPages) {
  if (maxPages == 0) {
    maxPages = numPages;
  } else {
    VELOX_CHECK_LE(numPages, maxPages);
  }
  if (collateral != nullptr) {
    freeNonContiguous(*collateral);
  }
  auto numContiguousCollateralPages = allocation.numPages();
  if (numContiguousCollateralPages > 0) {
    dispatchFreeContiguous(allocation);
    numMapped_.fetch_sub(numContiguousCollateralPages);
    numAllocated_.fetch_sub(numContiguousCollateralPages);
    numExternalMapped_.fetch_sub(numContiguousCollateralPages);
    decrementUsage(AllocationTraits::pageBytes(numContiguousCollateralPages));
    allocation.clear();
  }
  if (numPages == 0) {
    return true;
  }

  const auto totalBytes = AllocationTraits::pageBytes(numPages);
  if (testingHasInjectedFailure(InjectedFailure::kCap) ||
      !incrementUsage(totalBytes)) {
    const auto errorMsg = fmt::format(
        "Exceeded memory allocator limit when allocating {} new pages, the "
        "memory allocator capacity is {}",
        numPages,
        succinctBytes(capacity_));
    setAllocatorFailureMessage(errorMsg);
    VELOX_MEM_LOG_EVERY_MS(WARNING, 1000) << errorMsg;
    return false;
  }
  numAllocated_.fetch_add(numPages);
  numMapped_.fetch_add(numPages);
  numExternalMapped_.fetch_add(numPages);
  const auto maxBytes = AllocationTraits::pageBytes(maxPages);
  void* data = dispatchAllocateContiguous(maxBytes);
  if (data == nullptr) [[unlikely]] {
    numAllocated_.fetch_sub(numPages);
    numMapped_.fetch_sub(numPages);
    numExternalMapped_.fetch_sub(numPages);
    decrementUsage(static_cast<int64_t>(AllocationTraits::pageBytes(numPages)));
    const auto errorMsg = fmt::format(
        "Failed to allocate {} of contiguous memory", succinctBytes(maxBytes));
    VELOX_MEM_LOG(WARNING) << errorMsg;
    setAllocatorFailureMessage(errorMsg);
    return false;
  }
  allocation.set(data, AllocationTraits::pageBytes(numPages), maxBytes);
  if (!mallocContiguousEnabled_) {
    useHugePages(allocation, true);
  }
  return true;
}

int64_t MallocAllocator::freeNonContiguous(Allocation& allocation) {
  if (allocation.empty()) {
    return 0;
  }
  MachinePageCount freedPages{0};
  for (int32_t i = 0; i < allocation.numRuns(); ++i) {
    Allocation::PageRun run = allocation.runAt(i);
    void* ptr = run.data();
    const int64_t numPages = run.numPages();
    freedPages += numPages;
    stats_.recordFree(AllocationTraits::pageBytes(numPages), [&]() {
      ::free(ptr); // NOLINT
    });
  }

  const auto freedBytes = AllocationTraits::pageBytes(freedPages);
  decrementUsage(freedBytes);
  numAllocated_.fetch_sub(freedPages);
  allocation.clear();
  return freedBytes;
}

void MallocAllocator::freeContiguous(ContiguousAllocation& allocation) {
  stats_.recordFree(
      allocation.size(), [&]() { freeContiguousImpl(allocation); });
}

void MallocAllocator::freeContiguousImpl(ContiguousAllocation& allocation) {
  if (allocation.empty()) {
    return;
  }
  const auto bytes = allocation.size();
  const auto numPages = allocation.numPages();
  dispatchFreeContiguous(allocation);
  numMapped_.fetch_sub(numPages);
  numAllocated_.fetch_sub(numPages);
  numExternalMapped_.fetch_sub(numPages);
  decrementUsage(bytes);
  allocation.clear();
}

void* MallocAllocator::dispatchAllocateContiguous(size_t maxBytes) {
  if (testingHasInjectedFailure(InjectedFailure::kAllocate)) {
    return nullptr;
  }
  if (mallocContiguousEnabled_) {
    return ::aligned_alloc(AllocationTraits::kPageSize, maxBytes);
  }
  // TODO: add handling of MAP_FAILED.
  return ::mmap(
      nullptr,
      maxBytes,
      PROT_READ | PROT_WRITE,
      MAP_PRIVATE | MAP_ANONYMOUS,
      -1,
      0);
}

void MallocAllocator::dispatchFreeContiguous(ContiguousAllocation& allocation) {
  if (mallocContiguousEnabled_) {
    ::free(allocation.data());
  } else {
    useHugePages(allocation, false);
    if (::munmap(allocation.data(), allocation.maxSize()) < 0) {
      VELOX_MEM_LOG(ERROR) << "Error for munmap(" << allocation.data() << ", "
                           << succinctBytes(allocation.size()) << "): '"
                           << folly::errnoStr(errno) << "'";
    }
  }
}

bool MallocAllocator::growContiguousWithoutRetry(
    MachinePageCount increment,
    ContiguousAllocation& allocation) {
  if (!incrementUsage(AllocationTraits::pageBytes(increment))) {
    const auto errorMsg = fmt::format(
        "Exceeded memory allocator limit when allocating {} new pages for "
        "total allocation of {} pages, the memory allocator capacity is {}",
        increment,
        allocation.numPages(),
        succinctBytes(capacity_));
    setAllocatorFailureMessage(errorMsg);
    VELOX_MEM_LOG_EVERY_MS(WARNING, 1000) << errorMsg;
    return false;
  }
  numAllocated_ += increment;
  numMapped_ += increment;
  numExternalMapped_ += increment;
  allocation.set(
      allocation.data(),
      allocation.size() + AllocationTraits::kPageSize * increment,
      allocation.maxSize());
  return true;
}

void* MallocAllocator::allocateBytesWithoutRetry(
    uint64_t bytes,
    uint16_t alignment) {
  if (!incrementUsage(bytes)) {
    auto errorMsg = fmt::format(
        "Failed to allocateBytes {}: Exceeded memory allocator "
        "limit of {}",
        succinctBytes(bytes),
        succinctBytes(capacity_));
    VELOX_MEM_LOG_EVERY_MS(WARNING, 1000) << errorMsg;
    setAllocatorFailureMessage(errorMsg);
    return nullptr;
  }
  if (!isAlignmentValid(bytes, alignment)) {
    decrementUsage(bytes);
    VELOX_FAIL(
        "Alignment check failed, allocateBytes {}, alignmentBytes {}",
        bytes,
        alignment);
  }
  void* result = (alignment > kMinAlignment) ? ::aligned_alloc(alignment, bytes)
                                             : ::malloc(bytes);
  if (result == nullptr) [[unlikely]] {
    VELOX_MEM_LOG(ERROR) << "Failed to allocateBytes " << succinctBytes(bytes)
                         << " with " << alignment << " alignment";
  }
  return result;
}

void* MallocAllocator::allocateZeroFilledWithoutRetry(uint64_t bytes) {
  if (!incrementUsage(bytes)) {
    auto errorMsg = fmt::format(
        "Failed to allocateZeroFilled {}: Exceeded memory allocator "
        "limit of {}",
        succinctBytes(bytes),
        succinctBytes(capacity_));
    VELOX_MEM_LOG_EVERY_MS(WARNING, 1000) << errorMsg;
    setAllocatorFailureMessage(errorMsg);
    return nullptr;
  }
  void* result = std::calloc(1, bytes);
  if (result == nullptr) [[unlikely]] {
    VELOX_MEM_LOG(ERROR) << "Failed to allocateZeroFilled "
                         << succinctBytes(bytes);
  }
  return result;
}

void* FOLLY_NULLABLE MallocAllocator::reallocateBytesWithoutRetry(
    void* p,
    uint64_t oldSize,
    uint64_t newSize,
    uint16_t alignment) {
  if (alignment > kMinAlignment) {
    return growAlignedInPlace(p, oldSize, newSize, alignment);
  }
  if (p == nullptr || (reinterpret_cast<uintptr_t>(p) % alignment) != 0) {
    return nullptr;
  }
  if (!isAlignmentValid(newSize, alignment)) {
    VELOX_FAIL(
        "Alignment check failed, reallocateBytes {}, alignmentBytes {}",
        newSize,
        alignment);
  }
  const auto delta =
      static_cast<int64_t>(newSize) - static_cast<int64_t>(oldSize);
  if (delta > 0 && !incrementUsage(delta)) {
    reportReallocateLimitExceeded(oldSize, newSize);
    return nullptr;
  }
  void* result = ::realloc(p, newSize); // NOLINT
  if (result == nullptr) {
    // realloc failed. The original pointer is still valid.
    if (delta > 0) {
      decrementUsage(delta);
    }
    VELOX_MEM_LOG(ERROR) << "Failed to reallocateBytes from "
                         << succinctBytes(oldSize) << " to "
                         << succinctBytes(newSize);
    return nullptr;
  }
  // ::realloc() must return a pointer aligned to the requested alignment.
  // The C standard guarantees alignof(max_align_t), and we already enforced
  // alignment <= kMinAlignment above, so this should always hold for a
  // conformant allocator. Fail loudly if it doesn't (e.g., a non-conformant
  // LD_PRELOAD interposer).
  VELOX_CHECK_EQ(
      reinterpret_cast<uintptr_t>(result) % alignment,
      0,
      "::realloc returned a pointer not aligned to requested alignment: {}",
      alignment);
  if (delta < 0) {
    decrementUsage(-delta);
  }
  return result;
}

void MallocAllocator::reportReallocateLimitExceeded(
    uint64_t oldSize,
    uint64_t newSize) {
  auto errorMsg = fmt::format(
      "Failed to reallocate: exceeded memory allocator limit of {}. "
      "Old size: {}, new size: {}",
      succinctBytes(capacity_),
      succinctBytes(oldSize),
      succinctBytes(newSize));
  VELOX_MEM_LOG_EVERY_MS(WARNING, 1000) << errorMsg;
  setAllocatorFailureMessage(errorMsg);
}

void* FOLLY_NULLABLE MallocAllocator::growAlignedInPlace(
    void* p,
    uint64_t oldSize,
    uint64_t newSize,
    uint16_t alignment) {
  if (p == nullptr) {
    return nullptr;
  }
  // Rejects ineligible requests first so the default path costs no more than
  // the fallback alone. The fallback allocation validates 'newSize' itself.
  if (!FLAGS_velox_enable_inplace_aligned_realloc || newSize <= oldSize ||
      oldSize < FLAGS_velox_inplace_aligned_realloc_min_bytes ||
      !folly::usingJEMalloc()) {
    return nullptr;
  }
  VELOX_CHECK(
      isAlignmentValid(newSize, alignment),
      "Aligned reallocation size must be a multiple of the alignment. "
      "Size: {}, alignment: {}",
      newSize,
      alignment);
  // isAlignmentValid() guarantees 'alignment' is a power of two.
  const auto misalignment = reinterpret_cast<uintptr_t>(p) & (alignment - 1);
  VELOX_DCHECK_EQ(
      misalignment,
      0,
      "Pointer to reallocate must be aligned to the requested alignment: {}",
      alignment);
  // A misaligned pointer is a caller bug; release builds log it and take the
  // fallback.
  if (misalignment != 0) {
    VELOX_MEM_LOG_EVERY_MS(ERROR, 1000)
        << "Pointer to reallocate is not aligned to the requested alignment: "
        << alignment;
    return nullptr;
  }
  const auto delta = static_cast<int64_t>(newSize - oldSize);
  if (!incrementUsage(delta)) {
    reportReallocateLimitExceeded(oldSize, newSize);
    return nullptr;
  }
  // xallocx() never moves the block, so the original alignment holds.
  if (xallocx(p, newSize, 0, 0) >= newSize) {
    return p;
  }
  decrementUsage(delta);
  return nullptr;
}

void MallocAllocator::freeBytes(void* p, uint64_t bytes) noexcept {
  ::free(p); // NOLINT
  decrementUsage(bytes);
}

bool MallocAllocator::checkConsistency() const {
  const auto allocatedBytes = allocatedBytes_.load();
  return allocatedBytes >= 0 && allocatedBytes <= capacity_;
}

std::string MallocAllocator::toString() const {
  std::stringstream out;
  out << "Memory Allocator[" << kindString(kind_) << " capacity "
      << ((capacity_ == kMaxMemory) ? "UNLIMITED" : succinctBytes(capacity_))
      << " allocated bytes " << allocatedBytes_ << " allocated pages "
      << numAllocated_ << " mapped pages " << numMapped_ << "]";
  return out.str();
}
} // namespace facebook::velox::memory
