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

#include <memory>

#include "velox/common/vectorindex/LocalVectorIndexAccelerator.h"
#include "velox/core/QueryCtx.h"

namespace facebook::velox::exec::test {

/// The accelerator that the vector search tests give each query, or null to
/// build and search local indexes on the CPU. Each test binary links one
/// definition.
std::shared_ptr<common::vectorindex::LocalVectorIndexAccelerator>
vectorSearchTestAccelerator();

/// Has 'queryCtx' build and search its local indexes with
/// vectorSearchTestAccelerator(), if not null.
inline void addVectorSearchTestAccelerator(core::QueryCtx& queryCtx) {
  if (auto accelerator = vectorSearchTestAccelerator()) {
    queryCtx.setRegistry(
        common::vectorindex::LocalVectorIndexAccelerator::kRegistryKey,
        std::move(accelerator));
  }
}

} // namespace facebook::velox::exec::test
