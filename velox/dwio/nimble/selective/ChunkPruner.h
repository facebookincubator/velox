/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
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

#include <cstdint>
#include <vector>

#include "velox/dwio/nimble/common/RowRange.h"
#include "velox/dwio/nimble/index/ChunkStatsGroup.h"
#include "velox/type/Filter.h"
#include "velox/type/Type.h"

namespace facebook::nimble {

/// Finds stripe rows that a filter cannot match from chunk statistics, so a
/// reader can skip those rows without decoding them.
class ChunkPruner {
 public:
  /// Collects ranges that a filter proves cannot contain matching rows.
  /// Appends to 'ranges' the stripe rows of every chunk of 'streamIndex' whose
  /// statistics show that 'filter' rejects all of its rows. 'streamIndex'
  /// indexes the stream of a top-level scalar column of type 'columnType' in a
  /// stripe of 'numStripeRows' rows. Appends nothing when the stream's rows do
  /// not map one to one to stripe rows.
  static void addPrunedRanges(
      const index::StreamIndex& streamIndex,
      const velox::common::Filter* filter,
      const velox::TypePtr& columnType,
      uint32_t numStripeRows,
      std::vector<RowRange>& ranges);

  /// Merges overlapping ranges from independently filtered columns. Sorts
  /// 'ranges' by start row and merges overlapping or adjacent ranges in place.
  static void mergeRanges(std::vector<RowRange>& ranges);
};

} // namespace facebook::nimble
