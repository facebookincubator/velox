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

#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
/// Contains wrappers for common Cuda objects. Wave does not directly
/// include Cuda headers because of interference with BitUtils.h and
/// SimdUtils.h.
namespace facebook::velox::wave {

struct Device {
  explicit Device(int32_t id) : deviceId(id) {}

  std::string toString() const;

  int32_t deviceId;

  /// Excerpt from device properties.
  std::string model;
  int32_t major;
  int32_t minor;
  int32_t globalMB;
  int32_t numSM;
  int32_t maxThreadsPerSM;
  int32_t sharedMemPerSM;
  int32_t L2Size;
  int32_t persistingL2MaxSize;
  int32_t float32To64Ratio{1};
};

/// Checks that the machine has the right capability and returns the device for
/// 'id'
Device* getDevice(int32_t id = 0);

/// Binds subsequent Cuda operations of the calling thread to 'device'.
void setDevice(Device* device);

/// Returns the device bound to te calling thread or nullptr if none.
Device* currentDevice();

struct StreamImpl;

/// Allocates 'size' bytes of pinned host memory that the device can address,
/// and sets 'deviceAddress' to the device's address for it.
void* allocateHostMapped(size_t size, void** deviceAddress);

/// Frees memory from allocateHostMapped.
void freeHostMapped(void* hostAddress);

/// Returns the end of the device allocation that contains 'address', or
/// nullptr if 'address' is not in a device allocation.
const char* deviceAllocationEnd(const void* address);

class Stream {
 public:
  Stream(std::unique_ptr<StreamImpl> impl);

  Stream();

  /// Creates a stream that does not implicitly synchronize with the legacy
  /// default stream. A default (blocking) stream waits for previously issued
  /// stream-0 work and stream 0 waits for it, so work on a blocking stream can
  /// never overlap work another thread issues to stream 0. Pass true only when
  /// the caller establishes the ordering it needs explicitly, with events.
  explicit Stream(bool nonBlocking);

  /// Returns a Stream wrapping an externally owned CUDA stream handle
  /// ('cudaStream_t' passed as void*; nullptr is the legacy default stream).
  /// Destroying the returned Stream does not destroy the underlying stream.
  /// Lets callers that cannot include the CUDA headers -- e.g. a
  /// CPU-configured translation unit -- record events on and wait for a stream
  /// they did not create, such as PyTorch's.
  static std::unique_ptr<Stream> external(void* handle);

  virtual ~Stream();

  /// Waits  until the stream is completed.
  void wait();

  /// Enqueus a memset on 'device'.
  void memset(void* address, int32_t value, size_t size);

  /// Enqueues a write of 'value' to 'deviceAddress', performed once all work
  /// enqueued before it on this stream has completed. With an address from
  /// allocateHostMapped, the host sees the stream's progress with a plain load.
  void writeValue64(void* deviceAddress, uint64_t value);

  /// Enqueus a prefetch. Prefetches to host if 'device' is nullptr, otherwise
  /// to 'device'.
  void prefetch(Device* device, void* address, size_t size);

  // Enqueues a copy from host to device.
  void
  hostToDeviceAsync(void* deviceAddress, const void* hostAddress, size_t size);

  // Enqueues a copy from device to host.
  void
  deviceToHostAsync(void* hostAddress, const void* deviceAddress, size_t size);

  // Enqueues a copy from device constant to host.
  void deviceConstantToHostAsync(
      void* hostAddress,
      const void* deviceAddress,
      size_t size);

  /// Adds a callback to be invoked after pending processing is done.
  void addCallback(std::function<void()> callback);

  auto stream() const {
    return stream_.get();
  }

  /// Mutable reference to arbitrary non-owned user data. Can be used for
  /// tagging streams when scheduling.
  void*& userData() {
    return userData_;
  }
  bool getAndClearIsTransfer() {
    auto flag = isTransfer_;
    isTransfer_ = false;
    return flag;
  }

 protected:
  std::unique_ptr<StreamImpl> stream_;
  void* userData_{nullptr};
  bool isTransfer_{false};
  // False for a Stream that only wraps a handle someone else created, so the
  // destructor leaves the underlying stream alone.
  bool owned_{true};

  friend class Event;
};

struct EventImpl;

/// Wrapper on Cuda Event.
class Event {
 public:
  Event(bool withTime = false);

  ~Event();

  ///  Records event on 'stream'. This must be called before other member
  ///  functions.
  void record(Stream&);

  /// Returns true if the work captured by 'this' is complete. Throws for Cuda
  /// error.
  bool query() const;

  /// Calling host thread waits  for work recorded by 'this' to complete.
  void wait();

  /// 'stream' will wait for the work recorded by 'this' to complete before
  /// executing work enqueued after this call to wait()..
  void wait(Stream& stream);

  /// Returns time in ms betweene 'this' and an earlier 'start'. Both events
  /// must enable timing.
  float elapsedTime(const Event& start) const;

  /// True once record() has been called. A pooled event that was never
  /// re-recorded must not be read back: cudaEventQuery reports success on it
  /// and cudaEventElapsedTime returns nonsense, so the caller has to track this
  /// rather than ask CUDA.
  bool recorded() const {
    return recorded_;
  }

  /// Clears recorded(), for an event going back to a pool. Re-recording a
  /// cudaEvent_t simply overwrites it, so there is nothing else to reset.
  void reset() {
    recorded_ = false;
  }

 private:
  std::unique_ptr<EventImpl> event_;
  const bool hasTiming_;
  bool recorded_{false};
};

// Abstract class wrapping device or universal address memory allocation.
class GpuAllocator {
 public:
  virtual ~GpuAllocator() = default;

  // Returns a pointer to at least 'bytes' of universal or device memory,
  // depending on specific allocator. The size can be rounded up. The alignment
  // is to 8 bytes.
  virtual void* allocate(size_t bytes) = 0;

  /// Frees a pointer from allocate(). 'size' must correspond to the size given
  /// to allocate(). A Memory must be freed to the same allocator it came from.
  virtual void free(void* ptr, size_t bytes) = 0;

  /// True if allocates host pinned memory.
  virtual bool isHost() const {
    return false;
  }

  /// True if allocates device side memory.
  virtual bool isDevice() const {
    return false;
  }

  class Deleter;

  template <typename T>
  using UniquePtr = std::unique_ptr<T, GpuAllocator::Deleter>;

  /// Convenient method to do allocation with automatic life cycle management.
  template <typename T>
  UniquePtr<T> allocate();

  /// Convenient method to do allocation with automatic life cycle management.
  template <typename T>
  UniquePtr<T[]> allocate(size_t n);
};

// Returns an allocator that produces unified memory.
GpuAllocator* getAllocator(Device* device);

// Returns an allocator that produces device memory on current device.
GpuAllocator* getDeviceAllocator(Device* device);

/// Returns an allocator that produces pinned host memory.
GpuAllocator* getHostAllocator(Device* device);

class GpuAllocator::Deleter {
 public:
  Deleter() = default;

  Deleter(GpuAllocator* allocator, size_t bytes)
      : allocator_(allocator), bytes_(bytes) {}

  void operator()(void* ptr) const {
    if (ptr) {
      allocator_->free(ptr, bytes_);
    }
  }

 private:
  GpuAllocator* allocator_;
  size_t bytes_;
};

template <typename T>
GpuAllocator::UniquePtr<T> GpuAllocator::allocate() {
  static_assert(std::is_trivially_destructible_v<T>);
  auto bytes = sizeof(T);
  T* ptr = static_cast<T*>(allocate(bytes));
  return UniquePtr<T>(ptr, Deleter(this, bytes));
}

template <typename T>
GpuAllocator::UniquePtr<T[]> GpuAllocator::allocate(size_t n) {
  static_assert(std::is_trivially_destructible_v<T>);
  auto bytes = n * sizeof(T);
  T* ptr = static_cast<T*>(allocate(bytes));
  return UniquePtr<T[]>(ptr, Deleter(this, bytes));
}

/// Bulk fill 'numWords' int64s starting at 'ptr' with deterministic
/// random from 'seed.' If 'isDevice' is true, 'ptr' is a device or
/// unified pointer and the fill is done on current device.
void fillMemory(uint64_t* ptr, int32_t numWords, int32_t seed, bool isDevice);

/// Info on kernel occupancy limits.
struct KernelInfo {
  int32_t numRegs{0};
  int32_t maxThreadsPerBlock;
  int32_t sharedMemory{0};
  int32_t localMemory{0};
  int32_t maxOccupancy0{0};
  int32_t maxOccupancy32{0};
  /// NVRTC compilation time in milliseconds.
  int64_t compileMs{0};

  std::string toString() const;
};

/// Specification of code to compile.
struct KernelSpec {
  std::string code;
  std::vector<std::string> entryPoints;
  std::string filePath;
  int32_t numHeaders{0};
  const char** headers{nullptr};
  const char** headerNames{nullptr};
  /// If non-empty, the compiled CUBIN is written to this path.
  std::string cubinPath;
  /// Mangled entry point names. Populated by create() after compilation.
  /// Must be set when using fromCubinPath.
  std::vector<std::string> loweredNames;
  /// If non-empty, loads a pre-compiled CUBIN from this path instead of
  /// compiling. loweredNames must be populated.
  std::string fromCubinPath;
  /// Called after compilation (or failure), before the kernel is added to the
  /// cache. On success, error is nullptr and loweredNames is populated. On
  /// failure, error holds the exception.
  std::function<void(KernelSpec& spec, std::exception_ptr error)> postCompile;
};

/// Represents the result of compilation. Wrapped accessed through
/// CompiledKernel.
struct CompiledModule {
  virtual ~CompiledModule() = default;

  static void initialize();

  /// Compiles 'spec' and returns the result. Populates spec.loweredNames.
  static std::shared_ptr<CompiledModule> create(KernelSpec& spec);

  /// Loads a pre-compiled CUBIN from 'cubinPath' using the mangled entry point
  /// names in 'spec.loweredNames'.
  static std::shared_ptr<CompiledModule> fromCubin(
      const std::string& cubinPath,
      const KernelSpec& spec);

  virtual void launch(
      int32_t kernelIdx,
      int32_t numBlocks,
      int32_t numThreads,
      int32_t shared,
      Stream* stream,
      void** args) = 0;

  /// Launches the kernel as a cooperative grid. All blocks are guaranteed
  /// to be resident simultaneously.
  virtual void launchCooperative(
      int32_t kernelIdx,
      int32_t numBlocks,
      int32_t numThreads,
      int32_t shared,
      Stream* stream,
      void** args) = 0;

  /// Returns resource utilization for 'kernelIdx'th entry point.
  virtual KernelInfo info(int32_t kernelIdx) = 0;

  /// Blocks of 'kernelIdx' that stay resident on one SM at 'numThreads' threads
  /// and 'dynamicSharedBytes' of dynamic shared memory, as the driver computes
  /// it. KernelInfo samples the same thing at two fixed points; a caller sizing
  /// a cooperative launch needs it at the shared memory that launch will
  /// actually ask for, since the driver refuses a cooperative grid that cannot
  /// be co-resident.
  virtual int32_t occupancy(
      int32_t kernelIdx,
      int32_t numThreads,
      int32_t dynamicSharedBytes) = 0;
};

using KernelGenFunc = std::function<KernelSpec()>;

/// Represents a run-time compiled kernel. These are returned
/// immediately from a kernel cache. The compilation takes place
/// in the background. The member functions block until a possibly
/// pending compilation completes.
class CompiledKernel {
 public:
  virtual ~CompiledKernel() = default;

  /// Initializes on demand compilation. Used for separating init time from
  /// measured compile times.
  static void initialize();

  /// Returns the compiled kernel for 'key'. Starts background compilation if
  /// 'key's kernel is not compiled. Returns lightweight reference to state
  /// owned by compiled kernel cache.
  static std::unique_ptr<CompiledKernel> getKernel(
      const std::string& key,
      KernelGenFunc func);

  /// Clears all entries from the kernel cache.
  static void clearCache();

  virtual void launch(
      int32_t idx,
      int32_t numBlocks,
      int32_t numThreads,
      int32_t shared,
      Stream* stream,
      void** args) = 0;

  virtual void launchCooperative(
      int32_t idx,
      int32_t numBlocks,
      int32_t numThreads,
      int32_t shared,
      Stream* stream,
      void** args) = 0;

  virtual KernelInfo info(int32_t kernelIdx) = 0;

  /// See CompiledModule::occupancy.
  virtual int32_t occupancy(
      int32_t kernelIdx,
      int32_t numThreads,
      int32_t dynamicSharedBytes) = 0;
};

KernelInfo getRegisteredKernelInfo(const char* name);

KernelInfo kernelInfo(const void* func);

std::unordered_map<std::string, KernelInfo>& kernelRegistry();
/// Prints summary of registered kernels.
void printKernels();

/// Registers an inline string as a header for use with KernelSpec and
/// CompiledModule. The first line is the header path, the rest is the text of
/// the header.
bool registerHeader(const char* text);

/// Returns the names and contents of headers registered with registerHeader().
void getRegisteredHeaders(
    std::vector<const char*>& names,
    std::vector<const char*>& text);

/// Returns a salt that namespaces the kernel cache key. It captures everything
/// that affects the compiled CUBIN but is NOT part of the generated kernel
/// source: the resolved header contents (system + registered headers), the
/// target GPU architecture, and the NVRTC compile flags (e.g. -G). Without it,
/// editing an included header's body leaves the generated source
/// byte-identical, so a stale CUBIN would be served from the on-disk cache.
///
/// The header + arch component is computed once (on first use, after NVRTC
/// init) and memoized; the flag component is mixed in on each call so flag
/// changes (e.g. toggling -G) are reflected. Requires a current device.
size_t kernelCacheSalt();

} // namespace facebook::velox::wave
