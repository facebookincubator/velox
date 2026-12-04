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

#include "velox/experimental/cudf/expression/TimestampValidation.h"

#include "velox/common/base/Exceptions.h"
#include "velox/type/Variant.h"
#include "velox/vector/ComplexVector.h"
#include "velox/vector/ConstantVector.h"
#include "velox/vector/FlatMapVector.h"
#include "velox/vector/FlatVector.h"

#include <limits>

namespace facebook::velox::cudf_velox {

namespace {

bool hasSubUnitDigits(Timestamp value, cudf::type_id unit) {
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

bool isInRange(Timestamp value, cudf::type_id unit) {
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

bool checkTimestampValue(Timestamp value, cudf::type_id unit, bool checkRange) {
  if (hasSubUnitDigits(value, unit)) {
    return false;
  }
  return !checkRange || isInRange(value, unit);
}

std::optional<std::string> findUnrepresentableSlice(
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
      return findUnrepresentableSlice(
          *constVec->valueVector(), constVec->index(), 1, unit, checkRange);
    }

    case VectorEncoding::Simple::DICTIONARY: {
      const auto* indices = loaded->wrapInfo()->as<vector_size_t>();
      const auto& valueVec = *loaded->valueVector();
      for (vector_size_t i = start; i < start + count; ++i) {
        if (!loaded->isNullAt(i)) {
          if (auto bad = findUnrepresentableSlice(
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
            if (auto bad = findUnrepresentableSlice(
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
              if (auto bad = findUnrepresentableSlice(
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
            if (auto bad = findUnrepresentableSlice(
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
              if (auto bad = findUnrepresentableSlice(
                      *keys, offset, mapSize, unit, checkRange)) {
                return bad;
              }
            }
            if (checkVals) {
              if (auto bad = findUnrepresentableSlice(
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
              if (auto bad = findUnrepresentableSlice(
                      *distinctKeys, channel, 1, unit, checkRange)) {
                return bad;
              }
            }
            if (checkVals) {
              if (auto bad = findUnrepresentableSlice(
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

std::optional<std::string> findUnrepresentableVariant(
    const variant& value,
    const TypePtr& type,
    const TimestampValidator& validator) {
  if (value.isNull() || !typeContainsTimestamp(type)) {
    return std::nullopt;
  }
  switch (type->kind()) {
    case TypeKind::TIMESTAMP: {
      const auto ts = value.value<TypeKind::TIMESTAMP>();
      return validator.isRepresentable(ts) ? std::nullopt
                                           : std::make_optional(ts.toString());
    }
    case TypeKind::ARRAY: {
      const auto& elemType = type->childAt(0);
      for (const auto& elem : value.array()) {
        if (auto bad = findUnrepresentableVariant(elem, elemType, validator)) {
          return bad;
        }
      }
      return std::nullopt;
    }
    case TypeKind::MAP: {
      const auto& keyType = type->childAt(0);
      const auto& valType = type->childAt(1);
      for (const auto& [k, v] : value.map()) {
        if (auto bad = findUnrepresentableVariant(k, keyType, validator)) {
          return bad;
        }
        if (auto bad = findUnrepresentableVariant(v, valType, validator)) {
          return bad;
        }
      }
      return std::nullopt;
    }
    case TypeKind::ROW: {
      const auto& row = value.row();
      for (size_t i = 0; i < row.size() && i < type->size(); ++i) {
        if (auto bad = findUnrepresentableVariant(
                row[i], type->childAt(i), validator)) {
          return bad;
        }
      }
      return std::nullopt;
    }
    default:
      return std::nullopt;
  }
}

} // namespace

uint8_t TimestampValidator::precisionDigits() const {
  switch (unit_) {
    case cudf::type_id::TIMESTAMP_SECONDS:
      return 0;
    case cudf::type_id::TIMESTAMP_MILLISECONDS:
      return 3;
    case cudf::type_id::TIMESTAMP_MICROSECONDS:
      return 6;
    case cudf::type_id::TIMESTAMP_NANOSECONDS:
      return 9;
    default:
      VELOX_FAIL("Unsupported timestamp unit: {}", static_cast<int32_t>(unit_));
  }
}

std::string_view TimestampValidator::name() const {
  switch (unit_) {
    case cudf::type_id::TIMESTAMP_SECONDS:
      return "s";
    case cudf::type_id::TIMESTAMP_MILLISECONDS:
      return "ms";
    case cudf::type_id::TIMESTAMP_MICROSECONDS:
      return "us";
    case cudf::type_id::TIMESTAMP_NANOSECONDS:
      return "ns";
    default:
      VELOX_FAIL("Unsupported timestamp unit: {}", static_cast<int32_t>(unit_));
  }
}

bool TimestampValidator::isReaderPrecisionFiner(uint8_t readerPrecision) const {
  return readerPrecision > precisionDigits();
}

bool TimestampValidator::isRepresentable(Timestamp value) const {
  return !hasSubUnitDigits(value, unit_) && isInRange(value, unit_);
}

std::optional<std::string> TimestampValidator::findUnrepresentable(
    const BaseVector& vector,
    bool checkRange) const {
  return findUnrepresentableSlice(vector, 0, vector.size(), unit_, checkRange);
}

std::optional<std::string> TimestampValidator::findUnrepresentableConstant(
    const core::TypedExprPtr& expr) const {
  if (!expr) {
    return std::nullopt;
  }
  if (const auto* constant =
          dynamic_cast<const core::ConstantTypedExpr*>(expr.get())) {
    if (!typeContainsTimestamp(constant->type())) {
      return std::nullopt;
    }
    if (constant->hasValueVector()) {
      return findUnrepresentable(*constant->valueVector());
    }
    return findUnrepresentableVariant(
        constant->value(), constant->type(), *this);
  }
  for (const auto& input : expr->inputs()) {
    if (auto bad = findUnrepresentableConstant(input)) {
      return bad;
    }
  }
  return std::nullopt;
}

bool typeContainsTimestamp(const TypePtr& type) {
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

bool exprContainsTimestamp(const core::TypedExprPtr& expr) {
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

bool subfieldFiltersReferenceTimestamp(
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

} // namespace facebook::velox::cudf_velox
