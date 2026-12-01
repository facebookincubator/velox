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

#include <cuda_runtime.h>
#include <fmt/format.h>
#include <iostream>
#include "velox/experimental/wave/common/Cuda.h"
#include "velox/experimental/wave/common/CudaUtil.cuh"
#include "velox/experimental/wave/common/Exception.h"
#include "velox/experimental/wave/common/HashTable.h"

#include <assert.h>
#include <atomic>
#include <cstring>
#include <mutex>
#include <sstream>
#include <unordered_map>
#include <vector>

namespace facebook::velox::wave {

void cuCheck(CUresult result, const char* file, int32_t line) {
  if (result != CUDA_SUCCESS) {
    const char* str;
    cuGetErrorString(result, &str);
    waveError(fmt::format("Cuda error: {}:{} {}", file, line, str));
  }
}

void cudaCheck(cudaError_t err, const char* file, int line) {
  if (err == cudaSuccess) {
    return;
  }
  waveError(
      fmt::format("Cuda error: {}:{} {}", file, line, cudaGetErrorString(err)));
}

void cudaCheckFatal(cudaError_t err, const char* file, int line) {
  if (err == cudaSuccess) {
    return;
  }
  auto error =
      fmt::format("Cuda error: {}:{} {}", file, line, cudaGetErrorString(err));
  std::cerr << err << std::endl;
  exit(1);
}

std::string Device::toString() const {
  return fmt::format(
      "Device {}: {} {}.{} global {}MB {} SMs, {}K shmem/SM, {}K L2",
      deviceId,
      model,
      major,
      minor,
      globalMB,
      numSM,
      sharedMemPerSM >> 10,
      L2Size >> 10);
}

namespace {
std::mutex ctxMutex;
std::atomic<bool> driverInited{false};

// A context for each device. Each is initialized on first use and made the
// primary context for the device.
std::vector<CUcontext> contexts;
// Device structs to 1:1 to contexts.
std::vector<std::unique_ptr<Device>> devices;

Device* setDriverDevice(int32_t deviceId) {
  std::lock_guard<std::mutex> l(ctxMutex);
  if (!driverInited) {
    CU_CHECK(cuInit(0));
    int32_t cnt;
    CU_CHECK(cuDeviceGetCount(&cnt));
    contexts.resize(cnt);
    devices.resize(cnt);
    if (cnt == 0) {
      waveError("No Cuda devices found");
    }
    driverInited = true;
  }
  if (deviceId >= contexts.size()) {
    waveError(fmt::format("Bad device id {}", deviceId));
  }
  if (contexts[deviceId] != nullptr) {
    cuCtxSetCurrent(contexts[deviceId]);
    return devices[deviceId].get();
  }
  CUdevice dev;
  CU_CHECK(cuDeviceGet(&dev, deviceId));
  CU_CHECK(cuDevicePrimaryCtxRetain(&contexts[deviceId], dev));
  devices[deviceId] = std::make_unique<Device>(deviceId);
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, deviceId));
  auto& device = devices[deviceId];
  device->model = prop.name;
  device->major = prop.major;
  device->minor = prop.minor;
  device->globalMB = prop.totalGlobalMem >> 20;
  device->numSM = prop.multiProcessorCount;
  device->maxThreadsPerSM = prop.maxThreadsPerMultiProcessor;
  device->sharedMemPerSM = prop.sharedMemPerMultiprocessor;
  device->L2Size = prop.l2CacheSize;
  device->persistingL2MaxSize = prop.persistingL2CacheMaxSize;
#if CUDART_VERSION < 13000
  // singleToDoublePrecisionPerfRatio is gone from cudaDeviceProp in CUDA 13, so
  // float32To64Ratio keeps its default of 1 there.
  device->float32To64Ratio = prop.singleToDoublePrecisionPerfRatio;
#endif
  CU_CHECK(cuCtxSetCurrent(contexts[deviceId]));
  return devices[deviceId].get();
}

} // namespace

Device* currentDevice() {
  CUcontext ctx;
  if (CUDA_SUCCESS != cuCtxGetCurrent(&ctx) || ctx == nullptr) {
    return nullptr;
  }
  std::lock_guard<std::mutex> l(ctxMutex);
  for (auto i = 0; i < contexts.size(); ++i) {
    if (contexts[i] == ctx) {
      return devices[i].get();
    }
  }
  return nullptr;
}

Device* getDevice(int32_t deviceId) {
  Device* save = nullptr;
  if (driverInited) {
    save = currentDevice();
  }
  auto* dev = setDriverDevice(deviceId);
  if (save) {
    setDevice(save);
  }
  return dev;
}

void setDevice(Device* device) {
  setDriverDevice(device->deviceId);
  CUDA_CHECK(cudaSetDevice(device->deviceId));
}

namespace {
class CudaManagedAllocator : public GpuAllocator {
 public:
  void* allocate(size_t size) override {
    void* ret;
    CUDA_CHECK(cudaMallocManaged(&ret, size));
    return ret;
  }

  void free(void* ptr, size_t /*size*/) override {
    cudaFree(ptr);
  }
};

class CudaDeviceAllocator : public GpuAllocator {
 public:
  void* allocate(size_t size) override {
    void* ret;
    CUDA_CHECK(cudaMalloc(&ret, size));
    return ret;
  }

  void free(void* ptr, size_t /*size*/) override {
    cudaFree(ptr);
  }
  bool isDevice() const override {
    return true;
  }
};

class CudaHostAllocator : public GpuAllocator {
 public:
  void* allocate(size_t size) override {
    void* ret;
    CUDA_CHECK(cudaMallocHost(&ret, size));
    return ret;
  }

  void free(void* ptr, size_t /*size*/) override {
    cudaFreeHost(ptr);
  };

  bool isHost() const override {
    return true;
  }
};

#if CUDART_VERSION >= 13000
// CUDA 13 replaced the device ordinal argument of the unified memory APIs with
// a cudaMemLocation.
cudaMemLocation memLocation(int32_t deviceId) {
  cudaMemLocation location;
  location.type = deviceId == cudaCpuDeviceId ? cudaMemLocationTypeHost
                                              : cudaMemLocationTypeDevice;
  location.id = deviceId;
  return location;
}
#endif

} // namespace

GpuAllocator* getAllocator(Device* /*device*/) {
  static auto* allocator = new CudaManagedAllocator();
  return allocator;
}

GpuAllocator* getDeviceAllocator(Device* /*device*/) {
  static auto* allocator = new CudaDeviceAllocator();
  return allocator;
}
GpuAllocator* getHostAllocator(Device* /*device*/) {
  static auto* allocator = new CudaHostAllocator();
  return allocator;
}

Stream::Stream(std::unique_ptr<StreamImpl> impl) : stream_(std::move(impl)) {}

Stream::Stream() {
  stream_ = std::make_unique<StreamImpl>();
  CUDA_CHECK(cudaStreamCreate(&stream_->stream));
}

Stream::Stream(bool nonBlocking) {
  stream_ = std::make_unique<StreamImpl>();
  CUDA_CHECK(cudaStreamCreateWithFlags(
      &stream_->stream,
      nonBlocking ? cudaStreamNonBlocking : cudaStreamDefault));
}

Stream::~Stream() {
  if (stream_->stream && owned_) {
    cudaStreamDestroy(stream_->stream);
  }
}

std::unique_ptr<Stream> Stream::external(void* handle) {
  auto impl = std::make_unique<StreamImpl>();
  impl->stream = static_cast<cudaStream_t>(handle);
  auto stream = std::make_unique<Stream>(std::move(impl));
  stream->owned_ = false;
  return stream;
}

void Stream::wait() {
  CUDA_CHECK(cudaStreamSynchronize(stream_->stream));
}

void Stream::prefetch(Device* device, void* ptr, size_t size) {
  const int32_t deviceId = device ? device->deviceId : cudaCpuDeviceId;
#if CUDART_VERSION >= 13000
  CUDA_CHECK(cudaMemPrefetchAsync(
      ptr, size, memLocation(deviceId), /*flags=*/0, stream_->stream));
#else
  CUDA_CHECK(cudaMemPrefetchAsync(ptr, size, deviceId, stream_->stream));
#endif
}

void Stream::memset(void* ptr, int32_t value, size_t size) {
  CUDA_CHECK(cudaMemsetAsync(ptr, value, size, stream_->stream));
}

void Stream::writeValue64(void* deviceAddress, uint64_t value) {
  CU_CHECK(cuStreamWriteValue64(
      reinterpret_cast<CUstream>(stream_->stream),
      reinterpret_cast<CUdeviceptr>(deviceAddress),
      value,
      CU_STREAM_WRITE_VALUE_DEFAULT));
}

void* allocateHostMapped(size_t size, void** deviceAddress) {
  void* host = nullptr;
  CU_CHECK(cuMemHostAlloc(
      &host, size, CU_MEMHOSTALLOC_DEVICEMAP | CU_MEMHOSTALLOC_PORTABLE));
  std::memset(host, 0, size);
  CUdeviceptr device = 0;
  CU_CHECK(cuMemHostGetDevicePointer(&device, host, 0));
  *deviceAddress = reinterpret_cast<void*>(device);
  return host;
}

void freeHostMapped(void* hostAddress) {
  cuMemFreeHost(hostAddress);
}

const char* deviceAllocationEnd(const void* address) {
  CUdeviceptr base;
  size_t size;
  if (cuMemGetAddressRange(
          &base, &size, reinterpret_cast<CUdeviceptr>(address)) !=
      CUDA_SUCCESS) {
    return nullptr;
  }
  return reinterpret_cast<const char*>(base) + size;
}

void Stream::hostToDeviceAsync(
    void* deviceAddress,
    const void* hostAddress,
    size_t size) {
  CUDA_CHECK(cudaMemcpyAsync(
      deviceAddress,
      hostAddress,
      size,
      cudaMemcpyHostToDevice,
      stream_->stream));
  isTransfer_ = true;
}

void Stream::deviceToHostAsync(
    void* hostAddress,
    const void* deviceAddress,
    size_t size) {
  CUDA_CHECK(cudaMemcpyAsync(
      hostAddress,
      deviceAddress,
      size,
      cudaMemcpyDeviceToHost,
      stream_->stream));
}

void Stream::deviceConstantToHostAsync(
    void* hostAddress,
    const void* deviceAddress,
    size_t size) {
  CUDA_CHECK(cudaMemcpyFromSymbolAsync(
      hostAddress,
      *reinterpret_cast<const char*>(deviceAddress),
      size,
      0,
      cudaMemcpyDeviceToHost,
      stream_->stream));
}

namespace {
struct CallbackData {
  CallbackData(std::function<void()> callback)
      : callback(std::move(callback)) {};
  std::function<void()> callback;
};

void readyCallback(void* voidData) {
  std::unique_ptr<CallbackData> data(reinterpret_cast<CallbackData*>(voidData));
  data->callback();
}
} // namespace

void Stream::addCallback(std::function<void()> callback) {
  auto cdata = new CallbackData(std::move(callback));
  CUDA_CHECK(cudaLaunchHostFunc(stream_->stream, readyCallback, cdata));
}

namespace {
// Events without timing, by device. Creating and destroying events takes a
// driver lock that the drivers of a query contend on, so they are reused.
class EventPool {
 public:
  cudaEvent_t get(int32_t device) {
    {
      std::lock_guard<std::mutex> l(mutex_);
      auto& events = events_[device];
      if (!events.empty()) {
        auto event = events.back();
        events.pop_back();
        return event;
      }
    }
    cudaEvent_t event;
    CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    return event;
  }

  void release(int32_t device, cudaEvent_t event) {
    std::lock_guard<std::mutex> l(mutex_);
    events_[device].push_back(event);
  }

 private:
  std::mutex mutex_;
  std::unordered_map<int32_t, std::vector<cudaEvent_t>> events_;
};

EventPool& eventPool() {
  static auto* pool = new EventPool();
  return *pool;
}
} // namespace

struct EventImpl {
  ~EventImpl() {
    if (pooled) {
      eventPool().release(device, event);
      return;
    }
    auto err = cudaEventDestroy(event);
    if (err != cudaSuccess) {
      // Do not throw because it can shadow other more important exceptions.  As
      // a rule of thumb, we should not throw in any destructors.
      LOG(ERROR) << "cudaEventDestroy: " << cudaGetErrorString(err);
    }
  }
  cudaEvent_t event;
  int32_t device{0};
  bool pooled{false};
};

Event::Event(bool withTime) : hasTiming_(withTime) {
  event_ = std::make_unique<EventImpl>();
  if (withTime) {
    CUDA_CHECK(cudaEventCreateWithFlags(&event_->event, 0));
    return;
  }
  CUDA_CHECK(cudaGetDevice(&event_->device));
  event_->event = eventPool().get(event_->device);
  event_->pooled = true;
}

Event::~Event() {}

void Event::record(Stream& stream) {
  CUDA_CHECK(cudaEventRecord(event_->event, stream.stream_->stream));
  recorded_ = true;
}

void Event::wait() {
  CUDA_CHECK(cudaEventSynchronize(event_->event));
}

bool Event::query() const {
  auto rc = cudaEventQuery(event_->event);
  if (rc == ::cudaErrorNotReady) {
    return false;
  }
  CUDA_CHECK(rc);
  return true;
}

void Event::wait(Stream& stream) {
  CUDA_CHECK(cudaStreamWaitEvent(stream.stream_->stream, event_->event));
}

/// Returns time in ms betweene 'this' and an earlier 'start'. Both events must
/// enable timing.
float Event::elapsedTime(const Event& start) const {
  float ms;
  if (!hasTiming_ || !start.hasTiming_) {
    waveError("Event timing not enabled");
  }
  CUDA_CHECK(cudaEventElapsedTime(&ms, start.event_->event, event_->event));
  return ms;
}
namespace {
struct KernelEntry {
  const char* name;
  const void* func;
};

void __global__ fillDevice(uint64_t* ptr, int32_t numWords, int32_t seed) {
  auto end = ptr + numWords;
  for (auto* address = ptr + threadIdx.x + blockIdx.x * blockDim.x;
       address < end;
       address += gridDim.x * blockDim.x) {
    *address = seed * reinterpret_cast<uint64_t>(address);
  }
  __syncthreads();
}

int32_t numKernelEntries = 0;
KernelEntry kernelEntries[200];
} // namespace

void fillMemory(uint64_t* ptr, int32_t numWords, int32_t seed, bool isDevice) {
  if (isDevice) {
    static std::unique_ptr<Stream> fillStream;
    static std::mutex initMutex;
    if (!fillStream) {
      std::lock_guard<std::mutex> l(initMutex);
      if (!fillStream) {
        fillStream = std::make_unique<Stream>();
      }
    }
    int32_t numBlocks = std::min<int32_t>(numWords / 32, 200);
    fillDevice<<<numBlocks, 256, 0, fillStream->stream()->stream>>>(
        ptr, numWords, seed);
    fillStream->wait();
  } else {
    for (auto i = 0; i < numWords; ++i) {
      ptr[i] = seed * reinterpret_cast<uint64_t>(ptr + i);
    }
  }
}

std::string AllocationRange::toString(int32_t rowSize) {
  return fmt::format(
      "<Range: {} Fixed cap={} rows fixd avail={} rows total cap={}B >",
      (fixedFull ? "full" : ""),
      (stringOffset - firstRowOffset) / rowSize,
      (rowLimit - rowOffset) / rowSize,
      capacity);
}

std::string HashPartitionAllocator::toString() {
  return fmt::format(
      "<allocator avail {} rows : {} {}>",
      availableFixed() / rowSize,
      ranges[0].toString(rowSize),
      ranges[1].toString(rowSize));
}

bool registerKernel(const char* name, const void* func) {
  kernelEntries[numKernelEntries].name = name;
  kernelEntries[numKernelEntries].func = func;
  ++numKernelEntries;
  if (numKernelEntries >= sizeof(kernelEntries) / sizeof(kernelEntries[0])) {
    LOG(ERROR) << "Reserve more space in kernelEntries";
    exit(1);
  }
  return true;
}

KernelInfo kernelInfo(const void* func) {
  cudaFuncAttributes attrs;
  CUDA_CHECK_FATAL(cudaFuncGetAttributes(&attrs, func));
  KernelInfo info;
  info.numRegs = attrs.numRegs;
  info.maxThreadsPerBlock = attrs.maxThreadsPerBlock;
  info.sharedMemory = attrs.sharedSizeBytes;
  info.localMemory = attrs.localSizeBytes;
  int max;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max, func, 256, 0);
  info.maxOccupancy0 = max;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max, func, 256, 256 * 32);
  info.maxOccupancy32 = max;

  return info;
}

std::string KernelInfo::toString() const {
  std::stringstream out;
  out << "NumRegs=" << numRegs << " maxThreadsPerBlock= " << maxThreadsPerBlock
      << " sharedMemory=" << sharedMemory << " localMemory=" << localMemory
      << " occupancy 256,  0=" << maxOccupancy0
      << " occupancy 256,32=" << maxOccupancy32 << " compileMs=" << compileMs;
  return out.str();
}

KernelInfo getRegisteredKernelInfo(const char* name) {
  for (auto i = 0; i < numKernelEntries; ++i) {
    if (strcmp(name, kernelEntries[i].name) == 0) {
      return kernelInfo(kernelEntries[i].func);
    }
  }
  return KernelInfo();
}

void printKernels() {
  for (auto i = 0; i < numKernelEntries; ++i) {
    std::cout << kernelEntries[i].name << " - "
              << getRegisteredKernelInfo(kernelEntries[i].name).toString()
              << std::endl;
  }
}

int32_t numRegisteredHeaders{0};
const char* registeredHeaders[100];
const char* registeredHeaderNames[100];
char nameString[5000];
int32_t nameStringFill{0};

bool registerHeader(const char* header) {
  assert(
      numRegisteredHeaders + 1 <
      sizeof(registeredHeaders) / sizeof(registeredHeaders[0]));
  auto newline = strchr(header, '\n');
  assert(newline != nullptr);
  registeredHeaderNames[numRegisteredHeaders] = &nameString[0] + nameStringFill;
  int32_t nameLength = newline - header;
  assert(sizeof(nameString) > nameLength + nameStringFill);
  memcpy(&nameString[0] + nameStringFill, header, nameLength);
  nameStringFill += nameLength + 1;

  registeredHeaders[numRegisteredHeaders++] = newline + 1;
  return true;
}

void getRegisteredHeaders(
    std::vector<const char*>& names,
    std::vector<const char*>& headers) {
  names.resize(numRegisteredHeaders);
  headers.resize(numRegisteredHeaders);
  for (auto i = 0; i < names.size(); ++i) {
    names[i] = registeredHeaderNames[i];
    headers[i] = registeredHeaders[i];
  }
}

} // namespace facebook::velox::wave
