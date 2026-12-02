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

#include "velox/experimental/cudf/tests/StreamDelay.h"

#include <cstdint>
#include <stdexcept>
#include <string>

namespace facebook::velox::cudf_velox {
namespace {

__device__ uint64_t globalTimerNanoseconds() {
  uint64_t nanoseconds;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(nanoseconds));
  return nanoseconds;
}

__global__ void spin(uint64_t nanoseconds) {
  const auto start = globalTimerNanoseconds();
  while (globalTimerNanoseconds() - start < nanoseconds) {
    __nanosleep(1'000);
  }
}

} // namespace

void delayStream(cudaStream_t stream, std::chrono::milliseconds duration) {
  spin<<<1, 1, 0, stream>>>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(duration).count());
  if (const auto error = cudaGetLastError(); error != cudaSuccess) {
    throw std::runtime_error(
        std::string("delayStream: ") + cudaGetErrorString(error));
  }
}

} // namespace facebook::velox::cudf_velox
