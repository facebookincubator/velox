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

#include "velox/common/vectorindex/GpuFaissDevice.h"

#include <exception>
#include <vector>

#include <faiss/gpu/StandardGpuResources.h>
#include <faiss/gpu/utils/DeviceUtils.h>

#include "velox/common/base/Exceptions.h"

namespace facebook::velox::common::vectorindex {
namespace {

std::mutex& devicesMutex() {
  static std::mutex mutex;
  return mutex;
}

// Leaked so that resources still held by static indexes at exit are not
// destroyed after the CUDA runtime.
std::vector<std::shared_ptr<GpuFaissDevice>>& devices() {
  static auto* const devices = new std::vector<std::shared_ptr<GpuFaissDevice>>(
      GpuFaissDevice::numDevices());
  return *devices;
}

} // namespace

// static
int32_t GpuFaissDevice::numDevices() {
  try {
    return faiss::gpu::getNumDevices();
  } catch (const std::exception&) {
    return 0;
  }
}

// static
std::shared_ptr<GpuFaissDevice> GpuFaissDevice::get(int32_t id) {
  const std::lock_guard<std::mutex> lock(devicesMutex());
  auto& all = devices();
  VELOX_CHECK_GE(id, 0, "Invalid CUDA device for FAISS GPU indexes");
  VELOX_CHECK_LT(
      static_cast<size_t>(id),
      all.size(),
      "No such CUDA device for FAISS GPU indexes");
  auto& device = all[id];
  if (device == nullptr) {
    device.reset(new GpuFaissDevice(id));
  }
  return device;
}

// static
void GpuFaissDevice::releaseAll() {
  const std::lock_guard<std::mutex> lock(devicesMutex());
  for (auto& device : devices()) {
    if (device == nullptr) {
      continue;
    }
    VELOX_CHECK_EQ(
        device.use_count(),
        1,
        "FAISS GPU indexes on CUDA device {} are still in use",
        device->id());
    device.reset();
  }
}

GpuFaissDevice::GpuFaissDevice(int32_t id)
    : id_{id},
      resources_{std::make_unique<faiss::gpu::StandardGpuResources>()} {
  resources_->setTempMemory(kTempMemoryBytes);
}

GpuFaissDevice::~GpuFaissDevice() = default;

} // namespace facebook::velox::common::vectorindex
