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

#include "velox/core/Expressions.h"
#include "velox/type/Filter.h"
#include "velox/type/Subfield.h"
#include "velox/type/Timestamp.h"
#include "velox/type/Type.h"
#include "velox/type/Variant.h"
#include "velox/vector/BaseVector.h"

#include <cudf/types.hpp>

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace facebook::velox::cudf_velox {

/// Returns the number of fractional second digits for a cuDF timestamp unit
/// (0 for s, 3 for ms, 6 for us, 9 for ns).
uint8_t timestampUnitPrecisionDigits(cudf::type_id unit);

/// Returns the config string name ("s", "ms", "us", "ns") for a cuDF timestamp
/// unit.
std::string_view timestampUnitName(cudf::type_id unit);

/// Returns true if the CPU reader timestamp precision (3=ms, 6=us, 9=ns) is
/// finer than the configured cuDF timestamp unit.
bool isReaderTimestampPrecisionFinerThanUnit(
    uint8_t readerPrecision,
    cudf::type_id unit);

/// Returns true if 'value' has non-zero sub-unit fractional digits that would
/// be lost when represented in 'unit'.
bool hasSubUnitTimestampDigits(Timestamp value, cudf::type_id unit);

/// Returns true if 'value' fits within the int64 tick range of 'unit'.
bool isTimestampInRange(Timestamp value, cudf::type_id unit);

/// Returns true if 'value' can be represented exactly in 'unit' (both in range
/// and with no sub-unit digits).
bool isTimestampRepresentable(Timestamp value, cudf::type_id unit);

/// Returns true if 'type' is TIMESTAMP or contains a TIMESTAMP leaf at any
/// nesting depth.
bool typeContainsTimestamp(const TypePtr& type);

/// Returns true if 'expr' or any of its inputs has a type containing TIMESTAMP.
bool exprContainsTimestamp(const core::TypedExprPtr& expr);

/// Returns true if any subfield filter in 'subfieldFilters' targets a
/// TIMESTAMP column (or is a TimestampRange filter).
bool subfieldFiltersReferenceTimestamp(
    const common::SubfieldFilters& subfieldFilters,
    const RowTypePtr& dataColumns);

/// Returns true if 'filter' contains a TimestampRange with a finite bound that
/// has sub-microsecond digits (excluding the +1ns / -1ns shift Velox applies to
/// strict '>' / '<' on microsecond-aligned bounds).
bool hasSubMicrosecondTimestampRangeBound(const common::Filter& filter);

/// Returns a description of the first non-null TIMESTAMP in 'vector' (at any
/// nesting depth) that cannot be represented in 'unit' (or an unsupported
/// encoding carrying TIMESTAMP), or std::nullopt if all values are
/// representable. When 'checkRange' is false, only sub-unit digits are checked.
std::optional<std::string> findFirstUnrepresentableTimestamp(
    const BaseVector& vector,
    cudf::type_id unit,
    bool checkRange = true);

/// Returns a description of the first non-null TIMESTAMP in 'value' (at any
/// nesting depth) that cannot be represented in 'unit', or std::nullopt if all
/// values are representable.
std::optional<std::string> findFirstUnrepresentableTimestamp(
    const variant& value,
    const TypePtr& type,
    cudf::type_id unit);

/// Returns a description of the first unrepresentable TIMESTAMP in a
/// ConstantTypedExpr, or std::nullopt if representable.
std::optional<std::string> findFirstUnrepresentableTimestamp(
    const core::ConstantTypedExpr& expr,
    cudf::type_id unit);

/// Recursively inspects 'expr' for any ConstantTypedExpr containing a TIMESTAMP
/// not representable in 'unit'.
std::optional<std::string> findUnrepresentableTimestampConstant(
    const core::TypedExprPtr& expr,
    cudf::type_id unit);

} // namespace facebook::velox::cudf_velox
