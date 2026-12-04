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

#include "velox/common/base/Exceptions.h"
#include "velox/core/Expressions.h"
#include "velox/type/Filter.h"
#include "velox/type/Subfield.h"
#include "velox/type/Timestamp.h"
#include "velox/type/Type.h"
#include "velox/type/Variant.h"
#include "velox/vector/BaseVector.h"
#include "velox/vector/ComplexVector.h"
#include "velox/vector/ConstantVector.h"
#include "velox/vector/FlatMapVector.h"
#include "velox/vector/FlatVector.h"

#include <cudf/types.hpp>

#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>

namespace facebook::velox::cudf_velox {

/// Returns the number of fractional second digits for a cuDF timestamp unit
/// (0 for s, 3 for ms, 6 for us, 9 for ns).
inline uint8_t timestampUnitPrecisionDigits(cudf::type_id unit) {
  switch (unit) {
    case cudf::type_id::TIMESTAMP_SECONDS:
      return 0;
    case cudf::type_id::TIMESTAMP_MILLISECONDS:
      return 3;
    case cudf::type_id::TIMESTAMP_MICROSECONDS:
      return 6;
    case cudf::type_id::TIMESTAMP_NANOSECONDS:
      return 9;
    default:
      VELOX_FAIL("Unsupported timestamp unit: {}", static_cast<int32_t>(unit));
  }
}

/// Returns the config string name ("s", "ms", "us", "ns") for a cuDF timestamp
/// unit.
inline std::string_view timestampUnitName(cudf::type_id unit) {
  switch (unit) {
    case cudf::type_id::TIMESTAMP_SECONDS:
      return "s";
    case cudf::type_id::TIMESTAMP_MILLISECONDS:
      return "ms";
    case cudf::type_id::TIMESTAMP_MICROSECONDS:
      return "us";
    case cudf::type_id::TIMESTAMP_NANOSECONDS:
      return "ns";
    default:
      VELOX_FAIL("Unsupported timestamp unit: {}", static_cast<int32_t>(unit));
  }
}

/// Returns true if the CPU reader timestamp precision (3=ms, 6=us, 9=ns) is
/// finer than the configured cuDF timestamp unit.
inline bool isReaderTimestampPrecisionFinerThanUnit(
    uint8_t readerPrecision,
    cudf::type_id unit) {
  return readerPrecision > timestampUnitPrecisionDigits(unit);
}

/// Returns true if 'value' has non-zero sub-unit fractional digits that would
/// be lost when represented in 'unit'.
inline bool hasSubUnitTimestampDigits(Timestamp value, cudf::type_id unit) {
  switch (unit) {
    case cudf::type_id::TIMESTAMP_SECONDS:
      return value.getNanos() != 0;
    case cudf::type_id::TIMESTAMP_MILLISECONDS:
      return value.getNanos() % 1'000'000 != 0;
    case cudf::type_id::TIMESTAMP_MICROSECONDS:
      return value.getNanos() % 1'000 != 0;
    case cudf::type_id::TIMESTAMP_NANOSECONDS:
      return false;
    default:
      VELOX_FAIL("Unsupported timestamp unit: {}", static_cast<int32_t>(unit));
  }
}

/// Returns true if 'value' fits within the int64 tick range of 'unit'.
inline bool isTimestampInRange(Timestamp value, cudf::type_id unit) {
  constexpr __int128_t kMin = std::numeric_limits<int64_t>::min();
  constexpr __int128_t kMax = std::numeric_limits<int64_t>::max();
  switch (unit) {
    case cudf::type_id::TIMESTAMP_SECONDS:
      return true;
    case cudf::type_id::TIMESTAMP_MILLISECONDS: {
      const __int128_t ticks =
          static_cast<__int128_t>(value.getSeconds()) * 1'000 +
          static_cast<int64_t>(value.getNanos() / 1'000'000);
      return ticks >= kMin && ticks <= kMax;
    }
    case cudf::type_id::TIMESTAMP_MICROSECONDS: {
      const __int128_t ticks =
          static_cast<__int128_t>(value.getSeconds()) * 1'000'000 +
          static_cast<int64_t>(value.getNanos() / 1'000);
      return ticks >= kMin && ticks <= kMax;
    }
    case cudf::type_id::TIMESTAMP_NANOSECONDS: {
      const __int128_t ticks =
          static_cast<__int128_t>(value.getSeconds()) * 1'000'000'000 +
          static_cast<int64_t>(value.getNanos());
      return ticks >= kMin && ticks <= kMax;
    }
    default:
      VELOX_FAIL("Unsupported timestamp unit: {}", static_cast<int32_t>(unit));
  }
}

/// Returns true if 'value' can be represented exactly in 'unit' (both in range
/// and with no sub-unit digits).
inline bool isTimestampRepresentable(Timestamp value, cudf::type_id unit) {
  return !hasSubUnitTimestampDigits(value, unit) &&
      isTimestampInRange(value, unit);
}

/// Returns true if 'type' is TIMESTAMP or contains a TIMESTAMP leaf at any
/// nesting depth.
inline bool typeContainsTimestamp(const TypePtr& type) {
  if (!type) {
    return false;
  }
  if (type->isTimestamp()) {
    return true;
  }
  for (uint32_t i = 0; i < type->size(); ++i) {
    if (typeContainsTimestamp(type->childAt(i))) {
      return true;
    }
  }
  return false;
}

/// Returns true if 'expr' or any of its inputs has a type containing TIMESTAMP.
inline bool exprContainsTimestamp(const core::TypedExprPtr& expr) {
  if (!expr) {
    return false;
  }
  if (typeContainsTimestamp(expr->type())) {
    return true;
  }
  for (const auto& input : expr->inputs()) {
    if (exprContainsTimestamp(input)) {
      return true;
    }
  }
  return false;
}

/// Returns true if any subfield filter in 'subfieldFilters' targets a
/// TIMESTAMP column (or is a TimestampRange filter).
inline bool subfieldFiltersReferenceTimestamp(
    const common::SubfieldFilters& subfieldFilters,
    const RowTypePtr& dataColumns) {
  for (const auto& [subfield, filter] : subfieldFilters) {
    if (filter && filter->kind() == common::FilterKind::kTimestampRange) {
      return true;
    }
    if (dataColumns && !subfield.path().empty()) {
      if (const auto* field =
              dynamic_cast<const common::Subfield::NestedField*>(
                  subfield.path().front().get())) {
        const auto idx = dataColumns->getChildIdxIfExists(field->name());
        if (idx.has_value() &&
            typeContainsTimestamp(dataColumns->childAt(*idx))) {
          return true;
        }
      }
    }
  }
  return false;
}

/// Returns true if 'filter' contains a TimestampRange with a finite bound that
/// has sub-microsecond digits (excluding the +1ns / -1ns shift Velox applies to
/// strict '>' / '<' on microsecond-aligned bounds).
inline bool hasSubMicrosecondTimestampRangeBound(const common::Filter& filter) {
  if (filter.kind() == common::FilterKind::kTimestampRange) {
    const auto& range = static_cast<const common::TimestampRange&>(filter);
    const bool lowerSubMicro = range.lower() != Timestamp::min() &&
        range.lower().getNanos() % 1'000 != 0 &&
        range.lower().getNanos() % 1'000 != 1;
    const bool upperSubMicro = range.upper() != Timestamp::max() &&
        range.upper().getNanos() % 1'000 != 0 &&
        range.upper().getNanos() % 1'000 != 999;
    return lowerSubMicro || upperSubMicro;
  }
  if (filter.kind() == common::FilterKind::kMultiRange) {
    const auto& multi = static_cast<const common::MultiRange&>(filter);
    for (const auto& sub : multi.filters()) {
      if (sub && hasSubMicrosecondTimestampRangeBound(*sub)) {
        return true;
      }
    }
  }
  return false;
}

namespace timestamp_detail {

inline bool checkTimestampValue(
    Timestamp value,
    cudf::type_id unit,
    bool checkRange) {
  if (hasSubUnitTimestampDigits(value, unit)) {
    return false;
  }
  return !checkRange || isTimestampInRange(value, unit);
}

inline std::optional<std::string> findFirstUnrepresentableTimestampSlice(
    const BaseVector& vector,
    vector_size_t start,
    vector_size_t count,
    cudf::type_id unit,
    bool checkRange) {
  if (count <= 0 || !typeContainsTimestamp(vector.type())) {
    return std::nullopt;
  }
  const BaseVector* loaded = vector.loadedVector();
  const auto encoding = loaded->encoding();

  switch (encoding) {
    case VectorEncoding::Simple::CONSTANT: {
      if (loaded->isNullAt(0)) {
        return std::nullopt;
      }
      if (loaded->type()->isTimestamp()) {
        const auto ts = loaded->as<ConstantVector<Timestamp>>()->valueAt(0);
        return checkTimestampValue(ts, unit, checkRange)
            ? std::nullopt
            : std::make_optional(ts.toString());
      }
      const auto* constVec = loaded->as<ConstantVector<ComplexType>>();
      return findFirstUnrepresentableTimestampSlice(
          *constVec->valueVector(), constVec->index(), 1, unit, checkRange);
    }

    case VectorEncoding::Simple::DICTIONARY: {
      const auto* indices = loaded->wrapInfo()->as<vector_size_t>();
      const auto& valueVec = *loaded->valueVector();
      for (vector_size_t i = start; i < start + count; ++i) {
        if (!loaded->isNullAt(i)) {
          if (auto bad = findFirstUnrepresentableTimestampSlice(
                  valueVec, indices[i], 1, unit, checkRange)) {
            return bad;
          }
        }
      }
      return std::nullopt;
    }

    case VectorEncoding::Simple::FLAT: {
      if (!loaded->type()->isTimestamp()) {
        return std::nullopt;
      }
      const auto* flat = loaded->as<FlatVector<Timestamp>>();
      for (vector_size_t i = start; i < start + count; ++i) {
        if (!flat->isNullAt(i)) {
          const auto ts = flat->valueAtFast(i);
          if (!checkTimestampValue(ts, unit, checkRange)) {
            return ts.toString();
          }
        }
      }
      return std::nullopt;
    }

    case VectorEncoding::Simple::ROW: {
      const auto* row = loaded->as<RowVector>();
      if (!row->mayHaveNulls()) {
        for (const auto& child : row->children()) {
          if (child) {
            if (auto bad = findFirstUnrepresentableTimestampSlice(
                    *child, start, count, unit, checkRange)) {
              return bad;
            }
          }
        }
        return std::nullopt;
      }
      for (vector_size_t i = start; i < start + count; ++i) {
        if (!row->isNullAt(i)) {
          for (const auto& child : row->children()) {
            if (child) {
              if (auto bad = findFirstUnrepresentableTimestampSlice(
                      *child, i, 1, unit, checkRange)) {
                return bad;
              }
            }
          }
        }
      }
      return std::nullopt;
    }

    case VectorEncoding::Simple::ARRAY: {
      const auto* arr = loaded->as<ArrayVector>();
      const auto& elements = arr->elements();
      if (!elements || !typeContainsTimestamp(elements->type())) {
        return std::nullopt;
      }
      for (vector_size_t i = start; i < start + count; ++i) {
        if (!arr->isNullAt(i)) {
          const auto elemSize = arr->sizeAt(i);
          if (elemSize > 0) {
            if (auto bad = findFirstUnrepresentableTimestampSlice(
                    *elements, arr->offsetAt(i), elemSize, unit, checkRange)) {
              return bad;
            }
          }
        }
      }
      return std::nullopt;
    }

    case VectorEncoding::Simple::MAP: {
      const auto* map = loaded->as<MapVector>();
      const auto& keys = map->mapKeys();
      const auto& vals = map->mapValues();
      const bool checkKeys = keys && typeContainsTimestamp(keys->type());
      const bool checkVals = vals && typeContainsTimestamp(vals->type());
      if (!checkKeys && !checkVals) {
        return std::nullopt;
      }
      for (vector_size_t i = start; i < start + count; ++i) {
        if (!map->isNullAt(i)) {
          const auto mapSize = map->sizeAt(i);
          if (mapSize > 0) {
            const auto offset = map->offsetAt(i);
            if (checkKeys) {
              if (auto bad = findFirstUnrepresentableTimestampSlice(
                      *keys, offset, mapSize, unit, checkRange)) {
                return bad;
              }
            }
            if (checkVals) {
              if (auto bad = findFirstUnrepresentableTimestampSlice(
                      *vals, offset, mapSize, unit, checkRange)) {
                return bad;
              }
            }
          }
        }
      }
      return std::nullopt;
    }

    case VectorEncoding::Simple::FLAT_MAP: {
      const auto* flatMap = loaded->as<FlatMapVector>();
      const auto numKeys = flatMap->numDistinctKeys();
      const auto& distinctKeys = flatMap->distinctKeys();
      const bool checkKeys =
          distinctKeys && typeContainsTimestamp(distinctKeys->type());
      for (column_index_t channel = 0; channel < numKeys; ++channel) {
        const auto& valVec = flatMap->mapValuesAt(channel);
        const bool checkVals = valVec && typeContainsTimestamp(valVec->type());
        if (!checkKeys && !checkVals) {
          continue;
        }
        bool checkedKey = false;
        for (vector_size_t i = start; i < start + count; ++i) {
          if (!flatMap->isNullAt(i) && flatMap->isInMap(channel, i)) {
            if (checkKeys && !checkedKey) {
              checkedKey = true;
              if (auto bad = findFirstUnrepresentableTimestampSlice(
                      *distinctKeys, channel, 1, unit, checkRange)) {
                return bad;
              }
            }
            if (checkVals) {
              if (auto bad = findFirstUnrepresentableTimestampSlice(
                      *valVec, i, 1, unit, checkRange)) {
                return bad;
              }
            }
          }
        }
      }
      return std::nullopt;
    }

    default: {
      // Conservatively decline unsupported encodings (e.g. SEQUENCE, BIASED)
      // carrying TIMESTAMP without invoking DecodedVector, which throws on
      // SEQUENCE.
      return fmt::format(
          "unsupported vector encoding {}",
          VectorEncoding::mapSimpleToName(encoding));
    }
  }
}

} // namespace timestamp_detail

/// Returns a description of the first non-null TIMESTAMP in 'vector' (at any
/// nesting depth) that cannot be represented in 'unit' (or an unsupported
/// encoding carrying TIMESTAMP), or std::nullopt if all values are
/// representable. When 'checkRange' is false, only sub-unit digits are checked.
inline std::optional<std::string> findFirstUnrepresentableTimestamp(
    const BaseVector& vector,
    cudf::type_id unit,
    bool checkRange = true) {
  return timestamp_detail::findFirstUnrepresentableTimestampSlice(
      vector, 0, vector.size(), unit, checkRange);
}

/// Returns a description of the first non-null TIMESTAMP in 'value' (at any
/// nesting depth) that cannot be represented in 'unit', or std::nullopt if all
/// values are representable.
inline std::optional<std::string> findFirstUnrepresentableTimestamp(
    const variant& value,
    const TypePtr& type,
    cudf::type_id unit) {
  if (value.isNull() || !typeContainsTimestamp(type)) {
    return std::nullopt;
  }
  switch (type->kind()) {
    case TypeKind::TIMESTAMP: {
      const auto ts = value.value<TypeKind::TIMESTAMP>();
      return isTimestampRepresentable(ts, unit)
          ? std::nullopt
          : std::make_optional(ts.toString());
    }
    case TypeKind::ARRAY: {
      const auto& elemType = type->childAt(0);
      for (const auto& elem : value.array()) {
        if (auto bad =
                findFirstUnrepresentableTimestamp(elem, elemType, unit)) {
          return bad;
        }
      }
      return std::nullopt;
    }
    case TypeKind::MAP: {
      const auto& keyType = type->childAt(0);
      const auto& valType = type->childAt(1);
      for (const auto& [k, v] : value.map()) {
        if (auto bad = findFirstUnrepresentableTimestamp(k, keyType, unit)) {
          return bad;
        }
        if (auto bad = findFirstUnrepresentableTimestamp(v, valType, unit)) {
          return bad;
        }
      }
      return std::nullopt;
    }
    case TypeKind::ROW: {
      const auto& row = value.row();
      for (size_t i = 0; i < row.size() && i < type->size(); ++i) {
        if (auto bad = findFirstUnrepresentableTimestamp(
                row[i], type->childAt(i), unit)) {
          return bad;
        }
      }
      return std::nullopt;
    }
    default:
      return std::nullopt;
  }
}

/// Returns a description of the first unrepresentable TIMESTAMP in a
/// ConstantTypedExpr, or std::nullopt if representable.
inline std::optional<std::string> findFirstUnrepresentableTimestamp(
    const core::ConstantTypedExpr& expr,
    cudf::type_id unit) {
  if (!typeContainsTimestamp(expr.type())) {
    return std::nullopt;
  }
  if (expr.hasValueVector()) {
    return findFirstUnrepresentableTimestamp(*expr.valueVector(), unit);
  }
  return findFirstUnrepresentableTimestamp(expr.value(), expr.type(), unit);
}

/// Recursively inspects 'expr' for any ConstantTypedExpr containing a TIMESTAMP
/// not representable in 'unit'.
inline std::optional<std::string> findUnrepresentableTimestampConstant(
    const core::TypedExprPtr& expr,
    cudf::type_id unit) {
  if (!expr) {
    return std::nullopt;
  }
  if (const auto* constant =
          dynamic_cast<const core::ConstantTypedExpr*>(expr.get())) {
    return findFirstUnrepresentableTimestamp(*constant, unit);
  }
  for (const auto& input : expr->inputs()) {
    if (auto bad = findUnrepresentableTimestampConstant(input, unit)) {
      return bad;
    }
  }
  return std::nullopt;
}

} // namespace facebook::velox::cudf_velox
