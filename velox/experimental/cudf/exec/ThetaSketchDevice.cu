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

#include "velox/experimental/cudf/CudfNoDefaults.h"
#include "velox/experimental/cudf/exec/ThetaSketchDevice.h"

#include <cudf/detail/offsets_iterator_factory.cuh>
#include <cudf/detail/utilities/vector_factories.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/span.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <cuda/iterator>
#include <cuda/std/cstddef>
#include <cuda/std/span>
#include <thrust/copy.h>

#include <datasketches/cuda/theta.hpp>

#include <type_traits>

namespace facebook::velox::cudf_velox::detail {
namespace {

// A merged sketch holds hashes only, so its key type is not used.
using MergedSketch =
    datasketches::cuda::theta_sketch<int64_t, rmm::device_async_resource_ref>;

// Returns the bytes of one row of a strings column.
struct RowBytes {
  char const* chars;
  cudf::detail::input_offsetalator offsets;

  __device__ cuda::std::span<cuda::std::byte const> operator()(
      cudf::size_type row) const {
    return {
        reinterpret_cast<cuda::std::byte const*>(chars) + offsets[row],
        static_cast<size_t>(offsets[row + 1] - offsets[row])};
  }
};

// Adds the rows of a strings column to a sketch of byte-range keys.
template <typename Sketch>
void updateFromStrings(
    Sketch& sketch,
    cudf::column_view const& input,
    cuda::stream_ref stream) {
  if (input.is_empty()) {
    return;
  }
  cudf::strings_column_view const strings(input);
  auto const rows = cuda::make_transform_iterator(
      cuda::counting_iterator<cudf::size_type>{0},
      RowBytes{
          strings.chars_begin(stream),
          cudf::detail::offsetalator_factory::make_input_iterator(
              strings.offsets(), strings.offset())});
  sketch.update(stream, rows, rows + input.size());
}

// Calls 'f' with a value of the type the CPU function hashes for a column of
// 'type'. Returns false, without calling 'f', for a type that is not supported.
template <typename F>
bool dispatchHashedType(cudf::type_id type, F&& f) {
  switch (type) {
    case cudf::type_id::INT8:
      f(int8_t{});
      return true;
    case cudf::type_id::INT16:
      f(int16_t{});
      return true;
    case cudf::type_id::INT32:
    // A DATE is hashed as its 32-bit day count.
    case cudf::type_id::TIMESTAMP_DAYS:
      f(int32_t{});
      return true;
    case cudf::type_id::INT64:
    // A DECIMAL of up to 18 digits is hashed as its unscaled 64-bit value.
    case cudf::type_id::DECIMAL64:
      f(int64_t{});
      return true;
    case cudf::type_id::FLOAT32:
      f(float{});
      return true;
    case cudf::type_id::FLOAT64:
      f(double{});
      return true;
    // A string is hashed as its bytes, and an empty string is ignored.
    case cudf::type_id::STRING:
      f(cuda::std::span<cuda::std::byte const>{});
      return true;
    default:
      return false;
  }
}

} // namespace

bool isThetaSketchInputSupported(cudf::type_id type) {
  return dispatchHashedType(type, [](auto) {});
}

std::vector<uint8_t> serializedThetaSketch(
    cudf::column_view const& input,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  CUDF_EXPECTS(!input.has_nulls(), "Theta sketch input must not have nulls");
  std::vector<uint8_t> serialized;
  auto const supported =
      dispatchHashedType(input.type().id(), [&]<typename T>(T) {
        datasketches::cuda::theta_sketch<T, rmm::device_async_resource_ref>
            sketch(stream, mr);
        if constexpr (std::is_arithmetic_v<T>) {
          auto const* first = input.data<T>();
          sketch.update(stream, first, first + input.size());
        } else {
          updateFromStrings(sketch, input, stream);
        }
        serialized = sketch.serialize_compact(stream);
      });
  CUDF_EXPECTS(
      supported,
      "Unsupported Theta sketch input type: " +
          cudf::type_to_name(input.type()));
  return serialized;
}

std::vector<uint8_t> mergeSerializedThetaSketches(
    cudf::column_view const& sketches,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  CUDF_EXPECTS(
      !sketches.has_nulls(), "Serialized Theta sketches must not have nulls");
  MergedSketch merged(stream, mr);
  if (sketches.is_empty()) {
    return merged.serialize_compact(stream);
  }

  cudf::strings_column_view const strings(sketches);
  rmm::device_uvector<int64_t> deviceOffsets(sketches.size() + 1, stream, mr);
  thrust::copy_n(
      rmm::exec_policy_nosync(stream, mr),
      cudf::detail::offsetalator_factory::make_input_iterator(
          strings.offsets(), strings.offset()),
      deviceOffsets.size(),
      deviceOffsets.begin());
  auto const offsets = cudf::detail::make_std_vector(
      cudf::device_span<int64_t const>{deviceOffsets}, stream);
  auto const bytes = cudf::detail::make_std_vector(
      cudf::device_span<uint8_t const>{
          reinterpret_cast<uint8_t const*>(strings.chars_begin(stream)) +
              offsets.front(),
          static_cast<size_t>(offsets.back() - offsets.front())},
      stream);

  for (cudf::size_type i = 0; i < sketches.size(); ++i) {
    merged.merge(
        stream,
        MergedSketch::deserialize(
            stream,
            cuda::std::span<uint8_t const>{
                bytes.data() + (offsets[i] - offsets.front()),
                static_cast<size_t>(offsets[i + 1] - offsets[i])},
            mr));
  }
  return merged.serialize_compact(stream);
}

} // namespace facebook::velox::cudf_velox::detail
