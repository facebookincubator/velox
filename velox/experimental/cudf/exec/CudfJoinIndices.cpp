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
#include "velox/experimental/cudf/exec/CudfJoinIndices.h"

#include <cudf/filling.hpp>
#include <cudf/join/join.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table.hpp>
#include <cudf/utilities/span.hpp>

namespace facebook::velox::cudf_velox {

std::unique_ptr<cudf::column> CudfJoinIndices::sequence(
    cudf::size_type numRows,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  return cudf::sequence(
      numRows,
      cudf::numeric_scalar<cudf::size_type>(0, true, stream, tempMrs()),
      cudf::numeric_scalar<cudf::size_type>(1, true, stream, tempMrs()),
      stream,
      withTempMr(mr));
}

std::unique_ptr<cudf::column> CudfJoinIndices::fromMask(
    cudf::column_view mask,
    MaskType maskType,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  auto seq = sequence(mask.size(), stream, get_temp_mr());

  auto indicesTable = maskType == MaskType::kMatched
      ? cudf::apply_retention_mask(
            cudf::table_view{{seq->view()}}, mask, stream, withTempMr(mr))
      : cudf::apply_deletion_mask(
            cudf::table_view{{seq->view()}}, mask, stream, withTempMr(mr));

  return std::move(indicesTable->release().front());
}

cudf::column_view CudfJoinIndices::view(
    const rmm::device_uvector<cudf::size_type>& indices) {
  return cudf::column_view{cudf::device_span<cudf::size_type const>{indices}};
}

std::pair<
    std::unique_ptr<rmm::device_uvector<cudf::size_type>>,
    std::unique_ptr<rmm::device_uvector<cudf::size_type>>>
CudfJoinIndices::filter(
    cudf::table_view left,
    cudf::table_view right,
    cudf::column_view leftIndices,
    cudf::column_view rightIndices,
    const cudf::ast::expression& filter,
    cuda::stream_ref stream) {
  return cudf::filter_join_indices(
      left,
      right,
      leftIndices,
      rightIndices,
      filter,
      cudf::join_kind::INNER_JOIN,
      std::nullopt,
      stream,
      tempMrs());
}

} // namespace facebook::velox::cudf_velox
