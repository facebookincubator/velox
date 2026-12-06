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

#include <cudf/column/column_view.hpp>
#include <cudf/types.hpp>

#include <rmm/resource_ref.hpp>

#include <cuda/stream>

#include <cstdint>
#include <vector>

namespace facebook::velox::cudf_velox::detail {

/**
 * Returns true for the column types serializedThetaSketch takes: those whose
 * values the CPU sketch_theta hashes as a 64-bit integer, a double or the
 * bytes of a string.
 *
 * @param type Type of a column.
 * @return Whether serializedThetaSketch takes a column of this type.
 */
bool isThetaSketchInputSupported(cudf::type_id type);

/**
 * Builds a Theta sketch over the rows of a null-free column and serializes it
 * as an ordered compact sketch. The bytes are those datasketches-cpp
 * serializes for the same values with the default lg_k and seed, which is
 * what Presto's sketch_theta returns. An empty column gives the empty sketch.
 *
 * @param input Column without nulls of a type isThetaSketchInputSupported
 *        accepts.
 * @param stream CUDA stream of the device work.
 * @param mr Allocates the sketch's temporary device storage.
 * @return The serialized sketch.
 */
std::vector<uint8_t> serializedThetaSketch(
    cudf::column_view const& input,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

/**
 * Merges the serialized Theta sketches in the rows of a null-free STRING
 * column and serializes their union as an ordered compact sketch. An empty
 * column gives the empty sketch.
 *
 * @param sketches Column without nulls; each row is an ordered compact sketch
 *        serialized with the default lg_k and seed.
 * @param stream CUDA stream of the device work.
 * @param mr Allocates the sketches' temporary device storage.
 * @return The serialized union.
 */
std::vector<uint8_t> mergeSerializedThetaSketches(
    cudf::column_view const& sketches,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

} // namespace facebook::velox::cudf_velox::detail
