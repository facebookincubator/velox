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

#include "velox/experimental/cudf/CudfConfig.h"
#include "velox/experimental/cudf/CudfNoDefaults.h"
#include "velox/experimental/cudf/exec/GpuResources.h"

#include "velox/core/Expressions.h"
#include "velox/type/Timestamp.h"
#include "velox/type/Type.h"
#include "velox/vector/BaseVector.h"
#include "velox/vector/ConstantVector.h"
#include "velox/vector/SimpleVector.h"
#include "velox/vector/VectorTypeUtils.h"

#include <cudf/ast/expressions.hpp>
#include <cudf/fixed_point/fixed_point.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <algorithm>
#include <optional>

namespace facebook::velox::cudf_velox {

template <typename T>
cudf::ast::literal makeLiteralFromScalar(
    cudf::scalar& scalar,
    const TypePtr& type) {
  if constexpr (cudf::is_fixed_width<T>()) {
    if (type->isDecimal()) {
      switch (scalar.type().id()) {
        case cudf::type_id::DECIMAL32: {
          using CudfScalarType = cudf::fixed_point_scalar<numeric::decimal32>;
          return cudf::ast::literal{*static_cast<CudfScalarType*>(&scalar)};
        }
        case cudf::type_id::DECIMAL64: {
          using CudfScalarType = cudf::fixed_point_scalar<numeric::decimal64>;
          return cudf::ast::literal{*static_cast<CudfScalarType*>(&scalar)};
        }
        case cudf::type_id::DECIMAL128: {
          using CudfScalarType = cudf::fixed_point_scalar<numeric::decimal128>;
          return cudf::ast::literal{*static_cast<CudfScalarType*>(&scalar)};
        }
        default:
          VELOX_CHECK(
              cudf::is_integral(scalar.type()),
              "Invalid cuDF decimal scalar type: {}",
              static_cast<int32_t>(scalar.type().id()));
          return cudf::type_dispatcher<cudf::dispatch_storage_type>(
              scalar.type(), [&]<typename U>() -> cudf::ast::literal {
                if constexpr (std::is_integral_v<U>) {
                  return cudf::ast::literal{
                      *static_cast<cudf::numeric_scalar<U>*>(&scalar)};
                }
                VELOX_UNREACHABLE();
              });
      }
    } else if (type->isIntervalDayTime()) {
      using CudfDurationType = cudf::duration_ms;
      if constexpr (std::is_same_v<T, CudfDurationType::rep>) {
        using CudfScalarType = cudf::duration_scalar<CudfDurationType>;
        return cudf::ast::literal{*static_cast<CudfScalarType*>(&scalar)};
      }
    } else if (type->isDate()) {
      using CudfDateType = cudf::timestamp_D;
      if constexpr (std::is_same_v<T, CudfDateType::rep>) {
        using CudfScalarType = cudf::timestamp_scalar<CudfDateType>;
        return cudf::ast::literal{*static_cast<CudfScalarType*>(&scalar)};
      }
    } else {
      // Create a numeric scalar of type T, store it in the scalars vector,
      // and use its reference in the literal expression.
      using CudfScalarType = cudf::numeric_scalar<T>;
      return cudf::ast::literal{*static_cast<CudfScalarType*>(&scalar)};
    }
    VELOX_FAIL("Unsupported base type for literal");
  } else if (type->kind() == TypeKind::VARCHAR) {
    return cudf::ast::literal{*static_cast<cudf::string_scalar*>(&scalar)};
  } else {
    // TODO for non-numeric types too.
    VELOX_NYI(
        "Non-numeric types not yet implemented for type {}", type->toString());
  }
}

template <TypeKind kind>
variant getVariant(const VectorPtr& vector, size_t atIndex = 0) {
  using T = typename facebook::velox::KindToFlatVector<kind>::WrapperType;
  if constexpr (!std::is_same_v<T, ComplexType>) {
    return vector->as<SimpleVector<T>>()->valueAt(atIndex);
  } else {
    return Variant();
  }
}

template <typename T>
std::unique_ptr<cudf::scalar> makeScalarFromValue(
    const TypePtr& type,
    T value,
    bool isNull,
    std::optional<cudf::type_id> toType = std::nullopt,
    std::optional<int32_t> toScale = std::nullopt,
    cuda::stream_ref stream = getDefaultStreamForCurrentThread()) {
  auto mr = get_temp_mr();

  // Synchronize before returning as scalar construction can enqueue an
  // asynchronous copy from the caller's host value.
  if constexpr (std::is_same_v<T, Timestamp>) {
    // A timestamp target type sets the unit; otherwise the configured one
    // applies.
    const auto unit =
        toType.has_value() && cudf::is_timestamp(cudf::data_type{*toType})
        ? *toType
        : CudfConfig::getInstance().timestampUnit;
    if (unit == cudf::type_id::TIMESTAMP_MICROSECONDS) {
      using CudfTimestampType = cudf::timestamp_us;
      auto micros = isNull ? 0 : value.toMicros();
      auto scalar = std::make_unique<cudf::timestamp_scalar<CudfTimestampType>>(
          CudfTimestampType{cudf::duration_us{micros}},
          !isNull,
          stream,
          withTempMr(mr));
      stream.sync();
      return scalar;
    } else if (unit == cudf::type_id::TIMESTAMP_NANOSECONDS) {
      using CudfTimestampType = cudf::timestamp_ns;
      auto nanos = isNull ? 0 : value.toNanos();
      auto scalar = std::make_unique<cudf::timestamp_scalar<CudfTimestampType>>(
          CudfTimestampType{cudf::duration_ns{nanos}},
          !isNull,
          stream,
          withTempMr(mr));
      stream.sync();
      return scalar;
    } else if (unit == cudf::type_id::TIMESTAMP_MILLISECONDS) {
      using CudfTimestampType = cudf::timestamp_ms;
      auto millis = isNull ? 0 : value.toMillis();
      auto scalar = std::make_unique<cudf::timestamp_scalar<CudfTimestampType>>(
          CudfTimestampType{cudf::duration_ms{millis}},
          !isNull,
          stream,
          withTempMr(mr));
      stream.sync();
      return scalar;
    } else if (unit == cudf::type_id::TIMESTAMP_SECONDS) {
      using CudfTimestampType = cudf::timestamp_s;
      auto seconds = isNull ? 0 : value.getSeconds();
      auto scalar = std::make_unique<cudf::timestamp_scalar<CudfTimestampType>>(
          CudfTimestampType{cudf::duration_s{seconds}},
          !isNull,
          stream,
          withTempMr(mr));
      stream.sync();
      return scalar;
    } else {
      VELOX_FAIL("Unsupported timestamp unit: {}", static_cast<int32_t>(unit));
    }
  } else if constexpr (cudf::is_fixed_width<T>()) {
    if (type->isDecimal()) {
      // Velox DECIMAL scale is positive for fractional digits
      // cuDF scale is negative for fractional digits
      // @TODO check the bigger picture here!
      numeric::scale_type cudfScale{0};
      cudf::type_id defaultType{cudf::type_id::EMPTY};
      if (type->kind() == TypeKind::BIGINT) {
        auto const decimalType =
            std::dynamic_pointer_cast<const ShortDecimalType>(type);
        VELOX_CHECK(decimalType, "Invalid Decimal Type (failed dynamic_cast)");
        cudfScale = numeric::scale_type{-decimalType->scale()};
        defaultType = cudf::type_id::DECIMAL64;
      } else if (type->kind() == TypeKind::HUGEINT) {
        auto const decimalType =
            std::dynamic_pointer_cast<const LongDecimalType>(type);
        VELOX_CHECK(decimalType, "Invalid Decimal Type (failed dynamic_cast)");
        cudfScale = numeric::scale_type{-decimalType->scale()};
        defaultType = cudf::type_id::DECIMAL128;
      } else {
        VELOX_UNREACHABLE(
            "Invalid Decimal Type (bad TypeKind: {})", type->kind());
      }

      if (toScale.has_value()) {
        cudfScale = numeric::scale_type{-*toScale};
      }
      std::unique_ptr<cudf::scalar> scalar;
      const auto targetType = toType.value_or(defaultType);
      switch (targetType) {
        case cudf::type_id::DECIMAL32:
          scalar =
              std::make_unique<cudf::fixed_point_scalar<numeric::decimal32>>(
                  static_cast<int32_t>(value),
                  cudfScale,
                  !isNull,
                  stream,
                  withTempMr(mr));
          break;
        case cudf::type_id::DECIMAL64:
          scalar =
              std::make_unique<cudf::fixed_point_scalar<numeric::decimal64>>(
                  static_cast<int64_t>(value),
                  cudfScale,
                  !isNull,
                  stream,
                  withTempMr(mr));
          break;
        case cudf::type_id::DECIMAL128:
          scalar =
              std::make_unique<cudf::fixed_point_scalar<numeric::decimal128>>(
                  static_cast<int128_t>(value),
                  cudfScale,
                  !isNull,
                  stream,
                  withTempMr(mr));
          break;
        default:
          VELOX_CHECK(
              cudf::is_integral(cudf::data_type{targetType}),
              "Invalid target cuDF decimal type: {}",
              static_cast<int32_t>(targetType));
          scalar = cudf::type_dispatcher<cudf::dispatch_storage_type>(
              cudf::data_type{targetType},
              [&]<typename U>() -> std::unique_ptr<cudf::scalar> {
                if constexpr (std::is_integral_v<U>) {
                  return std::make_unique<cudf::numeric_scalar<U>>(
                      static_cast<U>(value), !isNull, stream, withTempMr(mr));
                }
                VELOX_UNREACHABLE();
              });
      }
      stream.sync();
      return scalar;
    } else if (type->isIntervalYearMonth()) {
      // A count of months as the plain integer it is stored as: cuDF has no
      // month interval.
      if constexpr (std::is_same_v<T, int32_t>) {
        auto scalar = std::make_unique<cudf::numeric_scalar<T>>(
            value, !isNull, stream, withTempMr(mr));
        stream.sync();
        return scalar;
      }
    } else if (type->isIntervalDayTime()) {
      using CudfDurationType = cudf::duration_ms;
      if constexpr (std::is_same_v<T, CudfDurationType::rep>) {
        auto scalar = std::make_unique<cudf::duration_scalar<CudfDurationType>>(
            value, !isNull, stream, withTempMr(mr));
        stream.sync();
        return scalar;
      }
    } else if (type->isDate()) {
      using CudfDateType = cudf::timestamp_D;
      if constexpr (std::is_same_v<T, CudfDateType::rep>) {
        auto scalar = std::make_unique<cudf::timestamp_scalar<CudfDateType>>(
            value, !isNull, stream, withTempMr(mr));
        stream.sync();
        return scalar;
      }
    } else if (toType.has_value()) {
      if (toType == cudf::type_id::DURATION_DAYS) {
        auto scalar = std::make_unique<cudf::duration_scalar<cudf::duration_D>>(
            value, !isNull, stream, withTempMr(mr));
        stream.sync();
        return scalar;
      }
      VELOX_FAIL(
          "Unsupported result type {}", static_cast<int32_t>(toType.value()));
    } else {
      auto scalar = std::make_unique<cudf::numeric_scalar<T>>(
          value, !isNull, stream, withTempMr(mr));
      stream.sync();
      return scalar;
    }
    VELOX_FAIL("Unsupported fixed-width scalar type");
  } else if constexpr (
      std::is_same_v<T, StringView> || std::is_same_v<T, std::string_view> ||
      std::is_same_v<T, std::string>) {
    auto scalar = std::make_unique<cudf::string_scalar>(
        std::string_view(value.data(), value.size()),
        !isNull,
        stream,
        withTempMr(mr));
    stream.sync();
    return scalar;
  }
  VELOX_NYI("Scalar creation not implemented for type {}", type->toString());
}

template <TypeKind Kind>
static std::unique_ptr<cudf::scalar> createCudfScalar(
    const core::ConstantTypedExpr& value,
    memory::MemoryPool* pool,
    std::optional<cudf::type_id> toType = std::nullopt,
    cuda::stream_ref stream = getDefaultStreamForCurrentThread()) {
  using T = typename TypeTraits<Kind>::NativeType;
  const auto valueVector = value.hasValueVector()
      ? value.valueVector()
      : value.toConstantVector(pool);
  auto vector = valueVector->as<velox::ConstantVector<T>>();
  return makeScalarFromValue<T>(
      vector->type(),
      vector->value(),
      vector->isNullAt(0),
      toType,
      std::nullopt,
      stream);
}

inline std::unique_ptr<cudf::scalar> makeScalarFromConstantExpr(
    const core::TypedExprPtr& expr,
    memory::MemoryPool* pool,
    std::optional<cudf::type_id> toType = std::nullopt,
    cuda::stream_ref stream = getDefaultStreamForCurrentThread()) {
  auto constExpr =
      std::dynamic_pointer_cast<const core::ConstantTypedExpr>(expr);
  VELOX_CHECK_NOT_NULL(constExpr);
  return VELOX_DYNAMIC_SCALAR_TYPE_DISPATCH(
      createCudfScalar,
      constExpr->type()->kind(),
      *constExpr,
      pool,
      toType,
      stream);
}

// Returns the constant VARCHAR value of expr, or nullopt if expr is not a
// non-null constant VARCHAR. The returned StringView points into storage owned
// by expr (its value vector or Variant), so it is valid only while expr is
// alive.
inline std::optional<StringView> constantVarcharValue(
    const core::TypedExprPtr& expr) {
  if (expr == nullptr || !expr->isConstantKind() ||
      !expr->type()->isVarchar()) {
    return std::nullopt;
  }
  const auto* constExpr = expr->asUnchecked<core::ConstantTypedExpr>();
  if (constExpr->hasValueVector()) {
    const auto& vector = constExpr->valueVector();
    if (vector->isNullAt(0)) {
      return std::nullopt;
    }
    return vector->as<SimpleVector<StringView>>()->valueAt(0);
  }
  const auto& value = constExpr->value();
  if (value.isNull()) {
    return std::nullopt;
  }
  return StringView(value.value<TypeKind::VARCHAR>());
}

template <TypeKind kind>
cudf::ast::literal makeScalarAndLiteral(
    const TypePtr& type,
    const variant& var,
    bool isNull,
    std::vector<std::unique_ptr<cudf::scalar>>& scalars,
    std::optional<cudf::type_id> toType = std::nullopt,
    std::optional<int32_t> toScale = std::nullopt) {
  using T = typename TypeTraits<kind>::NativeType;
  if constexpr (cudf::is_fixed_width<T>() || kind == TypeKind::VARCHAR) {
    if (isNull) {
      auto scalar = makeScalarFromValue<T>(type, T{}, true, toType, toScale);
      scalars.emplace_back(std::move(scalar));
      return makeLiteralFromScalar<T>(*(scalars.back()), type);
    }
    auto value = var.value<T>();
    auto scalar = makeScalarFromValue(type, value, false, toType, toScale);
    scalars.emplace_back(std::move(scalar));
    return makeLiteralFromScalar<T>(*(scalars.back()), type);
  }
  VELOX_NYI("Scalar creation not implemented for type {}", type->toString());
}

template <TypeKind kind>
cudf::ast::literal makeScalarAndLiteral(
    const TypePtr& type,
    const variant& var,
    std::vector<std::unique_ptr<cudf::scalar>>& scalars,
    std::optional<cudf::type_id> toType = std::nullopt,
    std::optional<int32_t> toScale = std::nullopt) {
  return makeScalarAndLiteral<kind>(type, var, false, scalars, toType, toScale);
}

/// Returns true if expr is non-null and its output type is one the AST/JIT
/// evaluator does not support: TIMESTAMP, DECIMAL, and every type whose values
/// compare through custom functions (TIMESTAMP WITH TIME ZONE, TIME WITH TIME
/// ZONE, IPADDRESS). cuDF holds the latter as the integer that packs them, so
/// an AST operator would compare or cast the packed bits as a number.
inline bool isAstUnsupportedType(const core::TypedExprPtr& expr) {
  return expr && expr->type() &&
      (expr->type()->isTimestamp() || expr->type()->isDecimal() ||
       expr->type()->providesCustomComparison());
}

/// Returns true if expr yields, or takes as a direct input, a type whose values
/// compare through custom functions. Only an evaluator that binds the logical
/// type, as GPU SFI does through the function signature, may claim such a
/// node; the others decline it so the operator stays on the CPU.
inline bool hasCustomComparisonOperand(const core::TypedExprPtr& expr) {
  if (expr->type()->providesCustomComparison()) {
    return true;
  }
  return std::any_of(
      expr->inputs().begin(), expr->inputs().end(), [](const auto& input) {
        return input->type()->providesCustomComparison();
      });
}

/// Returns true if expr's own output type or any direct input type is one
/// the AST/JIT evaluator does not support. Intentionally shallow: callers
/// that recurse over subexpressions (e.g. pushExprToTree) re-check at every
/// level, so a deep walk here would be wasted work.
inline bool containsAstUnsupportedType(const core::TypedExprPtr& expr) {
  if (isAstUnsupportedType(expr)) {
    return true;
  }
  if (expr) {
    for (const auto& input : expr->inputs()) {
      if (isAstUnsupportedType(input)) {
        return true;
      }
    }
  }
  return false;
}

} // namespace facebook::velox::cudf_velox
