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

#include "velox/type/Filter.h"
#include "velox/type/Subfield.h"
#include "velox/type/Type.h"

#include <cudf/ast/expressions.hpp>
#include <cudf/scalar/scalar.hpp>

#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace cudf {
namespace ast {
class tree;
}
} // namespace cudf

namespace facebook::velox::cudf_velox {

struct SubfieldFilterDecimalType {
  cudf::type_id type;
  int32_t scale;
};

// Physical cuDF storage type and scale for each top-level decimal input field.
using SubfieldFilterDecimalTypes =
    std::unordered_map<std::string, SubfieldFilterDecimalType>;

/// cuDF timestamp type each top-level TIMESTAMP input field is read as.
using SubfieldFilterTimestampTypes =
    std::unordered_map<std::string, cudf::type_id>;

/// Physical cuDF types of the filtered input fields where they differ from
/// their Velox types.
struct SubfieldFilterPhysicalTypes {
  /// Storage types of decimal fields. Absent fields use their Velox types.
  const SubfieldFilterDecimalTypes* decimalTypes{nullptr};
  /// Types of TIMESTAMP fields read from a file. Absent fields, e.g. injected
  /// Iceberg columns, use 'timestampType'.
  const SubfieldFilterTimestampTypes* timestampTypes{nullptr};
  /// Type of the other TIMESTAMP fields. A TimestampRange filter on such a
  /// field requires it.
  std::optional<cudf::type_id> timestampType{std::nullopt};
};

bool hasDecimalSubfieldFilter(
    const common::SubfieldFilters& subfieldFilters,
    const RowTypePtr& inputRowSchema);

/// Returns whether a subfield filter compares a TIMESTAMP field to a value,
/// whose AST then depends on the unit the field is read at.
bool hasTimestampSubfieldFilter(
    const common::SubfieldFilters& subfieldFilters,
    const RowTypePtr& inputRowSchema);

/// Returns whether createAstFromSubfieldFilter() converts 'filter' on
/// 'subfield'. It converts filters on top-level columns only. A scan with a
/// filter it cannot convert must run on the CPU. Timestamp ranges are eligible
/// here; conversion requires the reader's timestamp type.
bool canCreateAstFromSubfieldFilter(
    const common::Subfield& subfield,
    const common::Filter& filter);

/// Converts 'filter' on 'subfield' to a cuDF AST over fields with
/// 'physicalTypes'.
cudf::ast::expression const& createAstFromSubfieldFilter(
    const common::Subfield& subfield,
    const common::Filter& filter,
    cudf::ast::tree& tree,
    std::vector<std::unique_ptr<cudf::scalar>>& scalars,
    const RowTypePtr& inputRowSchema,
    const SubfieldFilterPhysicalTypes& physicalTypes = {});

/// Builds a single AST expression representing logical AND of all filters in
/// 'subfieldFilters', over fields with 'physicalTypes'. The resulting
/// expression reference is owned by the passed 'tree'.
cudf::ast::expression const& createAstFromSubfieldFilters(
    const common::SubfieldFilters& subfieldFilters,
    cudf::ast::tree& tree,
    std::vector<std::unique_ptr<cudf::scalar>>& scalars,
    const RowTypePtr& inputRowSchema,
    const SubfieldFilterPhysicalTypes& physicalTypes = {});

} // namespace facebook::velox::cudf_velox
