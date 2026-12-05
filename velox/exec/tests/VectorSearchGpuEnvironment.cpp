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

#include <gtest/gtest.h>

#include "velox/common/vectorindex/GpuFaissDevice.h"
#include "velox/common/vectorindex/GpuLocalVectorIndex.h"
#include "velox/exec/tests/VectorSearchTestAccelerator.h"

namespace facebook::velox::exec {
namespace test {

// Every local index the vector search tests build and read is built and
// searched on the GPU, so the tests check that the GPU gives the CPU's
// results.
std::shared_ptr<common::vectorindex::LocalVectorIndexAccelerator>
vectorSearchTestAccelerator() {
  static const auto accelerator =
      common::vectorindex::makeGpuLocalVectorIndexAccelerator({
          .minSearchSize = 0,
          .build = true,
          .minBuildSize = 0,
      });
  return accelerator;
}

} // namespace test

namespace {

class VectorSearchGpuEnvironment : public testing::Environment {
 public:
  void SetUp() override {
    if (common::vectorindex::GpuFaissDevice::numDevices() == 0) {
      GTEST_SKIP() << "No CUDA device";
    }
  }
};

const auto* const kEnvironment =
    testing::AddGlobalTestEnvironment(new VectorSearchGpuEnvironment());

} // namespace
} // namespace facebook::velox::exec
