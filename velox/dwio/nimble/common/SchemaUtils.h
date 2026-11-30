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

#include <string_view>
#include <vector>

#include <folly/container/F14Map.h>
#include <folly/container/F14Set.h>

#include <cstdint>
#include <string>
#include "velox/dwio/common/TypeWithId.h"

#include "velox/dwio/nimble/common/SchemaReader.h"
#include "velox/dwio/nimble/common/SchemaTypes.h"
#include "velox/type/Subfield.h"
#include "velox/type/Type.h"

namespace facebook::nimble {

class TypeBuilder;

velox::TypePtr convertToVeloxType(const Type& type);

std::shared_ptr<const Type> convertToNimbleType(const velox::Type& type);

/// Returns the key kind of a Hybrid FlatMap for a MAP column whose keys are of
/// `keyType`, one that HybridFlatMap::supportedKeyKind() accepts. Throws
/// NimbleUserError when Hybrid FlatMap does not support keys of that type. The
/// writer picks a column's Hybrid FlatMap writer by this kind, so callers that
/// build a HybridFlatMap for the column use it to match the writer.
///
/// Example: BIGINT keys give ScalarKind::Int64; VARBINARY keys throw.
ScalarKind hybridFlatMapKeyKind(const velox::Type& keyType);

/// Returns the Hybrid FlatMap key kind of MAP column `columnName` of
/// `rowType`. Throws NimbleUserError when `rowType` has no such column, the
/// column is not a MAP, or Hybrid FlatMap does not support its key type.
ScalarKind hybridFlatMapKeyKind(
    const velox::RowType& rowType,
    std::string_view columnName);

/// Returns descriptor offsets in dense projected-stream order.
/// FlatMap value streams precede their corresponding in-map stream. When
/// `stringStreams` is not null, sets it to whether each of those streams, in
/// the same order, holds strings: the values of a String or Binary scalar.
std::vector<uint32_t> projectionStreamOffsets(
    const Type& type,
    std::vector<bool>* stringStreams);

/// Parses a Velox subfield path used to identify a value stream.
velox::common::Subfield parseValueStreamSubfield(std::string_view fieldPath);

/// Resolves a parsed value-stream path against a Velox schema tree.
const velox::dwio::common::TypeWithId& resolveValueStreamSubfield(
    const velox::dwio::common::TypeWithId& root,
    const velox::common::Subfield& subfield);

/// Resolves a parsed value-stream path against a Nimble schema-builder tree.
const TypeBuilder& resolveValueStreamSubfield(
    const TypeBuilder& root,
    const velox::common::Subfield& subfield);

/// Encoding types for top-level columns extracted from a nimble file schema.
/// Records which columns use encoding-specific types (ArrayWithOffsets,
/// SlidingWindowArray, SlidingWindowMap, FlatMap), enabling the Serializer
/// to produce output consistent with the file's encoding. A FlatMap column
/// that is also in dictionaryArrayColumns, slidingWindowArrayColumns or
/// deduplicatedMapColumns holds ArrayWithOffsets, SlidingWindowArray or
/// SlidingWindowMap values under every key.
struct ColumnEncodings {
  folly::F14FastSet<std::string> dictionaryArrayColumns;
  /// Array columns, or FlatMap columns of arrays, written with
  /// WriterOptions::slidingWindowArrayColumns.
  folly::F14FastSet<std::string> slidingWindowArrayColumns;
  folly::F14FastSet<std::string> deduplicatedMapColumns;
  folly::F14FastSet<std::string> flatMapColumns;
};

/// Non-owning projection plan for one top-level Hybrid FlatMap column.
struct ProjectedHybridFlatMap {
  /// Source Hybrid FlatMap. It must outlive this projection plan. The projected
  /// schema builder views its group keys.
  const HybridFlatMapType* source;

  /// Selected group indices in source-schema order. Empty when every requested
  /// key is in no group; the column then projects as a keyless Default group
  /// that maps to no source stream.
  std::vector<size_t> groupIndices;
};

/// Maps each top-level column index to the source Hybrid FlatMap and its
/// selected physical groups, which are not represented by the Velox Map view.
using ProjectedHybridFlatMaps =
    folly::F14FastMap<size_t, ProjectedHybridFlatMap>;

/// Converts a projected velox RowType to a nimble schema, including only the
/// projected columns. Supports arbitrary-depth subfield projections:
/// - Full column projection: subfield is just the column name (e.g., "col").
/// - FlatMap key projection: subfield has a subscript (e.g., "map[\"key\"]").
/// - Row child projection: subfield has a nested field (e.g., "struct.field").
/// - Deep projection: "struct.nested_struct.field", "map[\"key\"].field", etc.
///
/// When columnEncodings is provided, creates encoding-specific nimble types
/// (ArrayWithOffsets, SlidingWindowArray, SlidingWindowMap, FlatMap) to match
/// data serialized with these encodings. When empty (default), uses plain
/// nimble types. Projected Hybrid FlatMap nodes read their groups with `pool`,
/// which they require (SchemaReader::getSchema()).
std::shared_ptr<const Type> buildProjectedNimbleType(
    const velox::RowType& type,
    const std::vector<velox::common::Subfield>& projectedSubfields,
    const ColumnEncodings& columnEncodings = {},
    const ProjectedHybridFlatMaps& projectedHybridFlatMaps = {},
    velox::memory::MemoryPool* pool = nullptr);

/// Contains a projected Nimble schema and its mapping to source streams.
struct NimbleTypeProjection {
  std::shared_ptr<const Type> nimbleType;
  std::vector<uint32_t> streamOffsets;
  /// Marks streams whose presence requires retaining the input decode barrier.
  /// This includes Row/FlatMap null streams, Hybrid FlatMap group key streams,
  /// the offsets and lengths streams of ArrayWithOffsets and SlidingWindowMap,
  /// whose offsets index the distinct values of their own stripe, and those of
  /// SlidingWindowArray, whose offsets are positions in the elements of their
  /// own stripe.
  std::vector<bool> barrierStreams;
};

/// Builds a projected Nimble schema and its source-stream mapping. A projected
/// Hybrid FlatMap contains only selected physical groups and compacts their
/// descriptors into the response-local stream namespace. A requested key in no
/// group selects no group, unless batches list their Default keys
/// (HybridFlatMap::KeyPresenceMode::kKeyList): then a key in no configured
/// group selects the whole Default group and callers filter its keys. A column
/// with no selected group holds a keyless Default group whose streams map to no
/// source stream, so non-null rows decode as empty maps and null rows stay
/// null. Hybrid FlatMap nodes read their groups with `pool`, which they
/// require.
NimbleTypeProjection buildProjectedNimbleType(
    const Type* type,
    const std::vector<velox::common::Subfield>& projectedSubfields,
    velox::memory::MemoryPool* pool = nullptr);

} // namespace facebook::nimble
