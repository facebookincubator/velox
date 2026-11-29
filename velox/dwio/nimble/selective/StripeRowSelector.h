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
#include <memory>
#include <span>
#include <string_view>
#include <vector>

#include "velox/common/memory/RawVector.h"
#include "velox/dwio/common/ScanSpec.h"
#include "velox/dwio/common/Statistics.h"
#include "velox/dwio/common/TypeWithId.h"
#include "velox/dwio/nimble/common/RowRange.h"
#include "velox/dwio/nimble/common/SchemaUtils.h"
#include "velox/dwio/nimble/encodings/common/EncodingFactory.h"
#include "velox/dwio/nimble/index/ChunkStatsGroup.h"
#include "velox/type/Filter.h"
#include "velox/vector/ComplexVector.h"

namespace facebook::nimble {

/// Selects the rows of a stripe that pass a set of filters, and can read the
/// returned columns of those rows in the same pass. Reads the stripe from
/// streams already in memory with the selective column readers. Fields read
/// only for the filters are not kept.
///
/// A filter targets a column, or a struct field at any depth, by a path of
/// field names, such as "s.a" for field 'a' of struct column 's'. A filter on a
/// struct, array or map field itself can only test for null.
class StripeRowSelector {
 public:
  /// 'projection' describes the streams the caller loads for each stripe and
  /// must contain every filtered subfield. 'outputType', when not null, lists
  /// the returned columns, which 'projection' must contain, and lets select()
  /// read them. 'encodingOptions' must match the encodings of the file.
  StripeRowSelector(
      std::shared_ptr<const NimbleTypeProjection> projection,
      const velox::common::SubfieldFilters& filters,
      velox::RowTypePtr outputType,
      const Encoding::Options& encodingOptions,
      velox::memory::MemoryPool* pool);

  ~StripeRowSelector();

  /// Returns true if select() can read the returned columns.
  bool readsValues() const {
    return valuesScanSpec_ != nullptr;
  }

  /// Returns the projection whose streams select() takes.
  const std::shared_ptr<const NimbleTypeProjection>& projection() const {
    return projection_;
  }

  /// Checks that every filter of 'filters' targets a column, or a struct
  /// field at any depth, of 'schema'. Throws a user error for filters on map
  /// keys, map values or array elements, which remove entries instead of rows,
  /// and for filters on Hybrid FlatMap columns.
  static void validateFilters(
      const velox::common::SubfieldFilters& filters,
      const Type& schema);

  /// Appends to 'selectedRows', in ascending order, the rows of 'rowRanges'
  /// that pass every filter. 'streams' holds the stripe's loaded streams in
  /// projection order, with empty views for absent streams, and must stay
  /// alive during the call. 'rowRanges' are stripe-relative, sorted and
  /// disjoint. 'chunkStats', when not null, holds the chunk statistics of
  /// stripe 'stripe' of the file, which let readers seek to a chunk.
  ///
  /// 'values', when not null, requires readsValues() and receives the returned
  /// columns of the appended rows, one vector per read, in row order.
  void select(
      std::span<const std::string_view> streams,
      uint32_t stripe,
      std::shared_ptr<const index::ChunkStatsGroup> chunkStats,
      std::span<const RowRange> rowRanges,
      std::vector<uint32_t>& selectedRows,
      std::vector<velox::RowVectorPtr>* values);

 private:
  const std::shared_ptr<const NimbleTypeProjection> projection_;
  velox::memory::MemoryPool* const pool_;
  // Velox counterpart of the projected schema, which the readers are built on.
  const velox::RowTypePtr type_;
  const std::shared_ptr<const velox::dwio::common::TypeWithId> typeWithId_;
  // Reads the filtered fields only. Shared across stripes, so the selective
  // readers keep adapting the filter order to measured selectivity.
  const std::shared_ptr<velox::common::ScanSpec> scanSpec_;
  // Returned columns that select() reads at the selected rows. Null for a
  // selector that only selects rows.
  const velox::RowTypePtr outputType_;
  // Reads the filtered fields and returns the columns of 'outputType_'. Null
  // when 'outputType_' is.
  const std::shared_ptr<velox::common::ScanSpec> valuesScanSpec_;
  const EncodingFactory encodingFactory_;
  // Stream id, the descriptor offset in the projected schema, of each
  // projection position.
  const std::vector<uint32_t> streamIds_;
  // File stream id at each stream id, which keys the chunk statistics.
  const std::vector<uint32_t> fileStreamIds_;
  // Loaded stream views at each stream id, refilled for every stripe.
  std::vector<std::string_view> streamsById_;
  // Rows of the current read, relative to its first row. A raw_vector, since
  // the column readers load rows a full SIMD width at a time past the end.
  velox::raw_vector<velox::vector_size_t> rows_{pool_};
  velox::dwio::common::SplitStats splitStats_{
      velox::dwio::common::FileFormat::NIMBLE};
};

} // namespace facebook::nimble
