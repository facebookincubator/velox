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

#include <cudf/ast/expressions.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda/stream>

#include <memory>
#include <utility>

namespace facebook::velox::cudf_velox {

/// Creates, selects and filters the row index columns that cuDF joins produce
/// and consume.
class CudfJoinIndices {
 public:
  /// Selects whether fromMask() keeps rows where the mask is true (kMatched)
  /// or where the mask is false (kUnmatched).
  enum class MaskType { kMatched, kUnmatched };

  /// Returns the INT32 column [0, 1, ..., numRows - 1].
  static std::unique_ptr<cudf::column> sequence(
      cudf::size_type numRows,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr);

  /// Returns the indices of the rows that mask selects, as a column of
  /// size_type.
  static std::unique_ptr<cudf::column> fromMask(
      cudf::column_view mask,
      MaskType maskType,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr);

  /// Returns a non-owning INT32 column view of join indices.
  static cudf::column_view view(
      const rmm::device_uvector<cudf::size_type>& indices);

  /// Keeps the (leftIndices[i], rightIndices[i]) pairs for which filter is true
  /// on rows of left and right (cudf::filter_join_indices with INNER_JOIN).
  static std::pair<
      std::unique_ptr<rmm::device_uvector<cudf::size_type>>,
      std::unique_ptr<rmm::device_uvector<cudf::size_type>>>
  filter(
      cudf::table_view left,
      cudf::table_view right,
      cudf::column_view leftIndices,
      cudf::column_view rightIndices,
      const cudf::ast::expression& filter,
      cuda::stream_ref stream);
};

} // namespace facebook::velox::cudf_velox
