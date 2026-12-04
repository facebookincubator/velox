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
#include "velox/vector/BaseVector.h"

#include <cudf/types.hpp>

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace facebook::velox::cudf_velox {

/// Validates TIMESTAMP values, vectors, and expressions against a target cuDF
/// timestamp unit (s, ms, us, or ns).
class TimestampValidator {
 public:
  explicit TimestampValidator(cudf::type_id unit) : unit_(unit) {}

  cudf::type_id unit() const {
    return unit_;
  }

  /// Number of fractional second digits for the target unit (0, 3, 6, or 9).
  uint8_t precisionDigits() const;

  /// Config string name ("s", "ms", "us", "ns") for the target unit.
  std::string_view name() const;

  /// True if the CPU reader timestamp precision (3=ms, 6=us, 9=ns) is finer
  /// than the target unit.
  bool isReaderPrecisionFiner(uint8_t readerPrecision) const;

  /// True if 'value' can be represented exactly in the target unit (in range
  /// and with no sub-unit fractional digits).
  bool isRepresentable(Timestamp value) const;

  /// Returns a description of the first non-null TIMESTAMP in 'vector' (at any
  /// nesting depth) not representable in the target unit (or an unsupported
  /// encoding carrying TIMESTAMP), or std::nullopt if all values are
  /// representable. When 'checkRange' is false, only sub-unit digits are
  /// checked.
  std::optional<std::string> findUnrepresentable(
      const BaseVector& vector,
      bool checkRange = true) const;

  /// Recursively inspects 'expr' for any ConstantTypedExpr containing a
  /// TIMESTAMP not representable in the target unit.
  std::optional<std::string> findUnrepresentableConstant(
      const core::TypedExprPtr& expr) const;

 private:
  cudf::type_id unit_;
};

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

} // namespace facebook::velox::cudf_velox
