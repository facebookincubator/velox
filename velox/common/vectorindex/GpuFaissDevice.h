/*
 * Copyright (c) Meta Platforms, Inc. and its affiliates.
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

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>

namespace faiss::gpu {
class StandardGpuResources;
} // namespace faiss::gpu

namespace facebook::velox::common::vectorindex {

/// The FAISS GPU resources of one CUDA device, shared by every FAISS GPU index
/// on it: those of the local vector index accelerator (see
/// GpuLocalVectorIndex.h) and those of Nimble vector indexes. FAISS allocates
/// device memory from the device's current RMM resource, which is cuDF's when
/// cuDF is registered, and frees it through the resource it came from.
class GpuFaissDevice {
 public:
  /// The scratch memory a device reserves from the RMM resource on first use.
  /// FAISS allocates larger requests from the resource as they come.
  static constexpr size_t kTempMemoryBytes{size_t{256} << 20};

  /// Returns the number of CUDA devices, or 0 if there is no usable CUDA
  /// driver.
  static int32_t numDevices();

  /// Returns the resources of CUDA device 'id', creating them on first use.
  /// Throws if 'id' is not a CUDA device.
  static std::shared_ptr<GpuFaissDevice> get(int32_t id);

  /// Destroys the resources of every device, so that none keeps memory or a
  /// handle from the RMM resource it allocated from. Throws if any index or
  /// accelerator still holds a device. get() creates them again.
  static void releaseAll();

  ~GpuFaissDevice();

  int32_t id() const {
    return id_;
  }

  /// Returns the FAISS resources. FAISS does not make them thread-safe, so
  /// hold mutex() while using them or an index made with them, including
  /// while destroying the index.
  faiss::gpu::StandardGpuResources& resources() {
    return *resources_;
  }

  std::mutex& mutex() {
    return mutex_;
  }

 private:
  explicit GpuFaissDevice(int32_t id);

  const int32_t id_;
  const std::unique_ptr<faiss::gpu::StandardGpuResources> resources_;
  std::mutex mutex_;
};

} // namespace facebook::velox::common::vectorindex
