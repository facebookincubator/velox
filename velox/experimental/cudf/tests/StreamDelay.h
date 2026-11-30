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

#include <cuda_runtime_api.h>

#include <chrono>

namespace facebook::velox::cudf_velox {

/// Launches on `stream` a one-thread kernel that runs for about `duration`, so
/// that work queued behind it on `stream` runs that much later. Lets a test
/// make work that normally completes within microseconds observably pending.
/// Includes no Velox header, so a test compiled against the GPU shadows can
/// use it too.
void delayStream(cudaStream_t stream, std::chrono::milliseconds duration);

} // namespace facebook::velox::cudf_velox
