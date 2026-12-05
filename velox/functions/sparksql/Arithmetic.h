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

#include <bit>
#include <bitset>
#include <cmath>
#include <limits>
#include <system_error>
#include <type_traits>

#include "velox/common/base/CheckedArithmetic.h"
#include "velox/common/base/Doubles.h"
#include "velox/common/base/Status.h"
#include "velox/functions/Macros.h"
#include "velox/functions/lib/ToHex.h"
#include "velox/functions/sparksql/SparkErrors.h"
#include "velox/functions/sparksql/SparkQueryConfig.h"
#include "velox/type/DecimalArithmetic.h"

namespace facebook::velox::functions::sparksql {

/// Rounds integral values using HALF_UP and the session's overflow policy.
/// Unlike Spark's JVM evaluator, extreme negative scales return zero without
/// constructing large powers of ten, and nonnegative scales return the input.
/// Spark can throw at INTEGER scale extremes, with interpreted and generated
/// execution differing. Scale columns are a native extension; Spark requires a
/// foldable scale. Integrations must guard offload to preserve Spark behavior.
template <typename TExec>
struct IntegralRoundFunction {
  template <typename T>
  void initialize(
      const std::vector<TypePtr>& inputTypes,
      const core::QueryConfig& config,
      const T* value) {
    initialize(inputTypes, config, value, nullptr);
  }

  template <typename T>
  void initialize(
      const std::vector<TypePtr>& /*inputTypes*/,
      const core::QueryConfig& config,
      const T* /*value*/,
      const int32_t* /*scale*/) {
    ansiEnabled_ = SparkQueryConfig{config}.ansiEnabled();
  }

  template <typename T>
  FOLLY_ALWAYS_INLINE Status
  call(T& result, const T& value, const int32_t scale = 0) {
    if (scale >= 0) {
      result = value;
      return Status::OK();
    }
    const auto digitsToDrop = -static_cast<int64_t>(scale);
    if (digitsToDrop > std::numeric_limits<T>::digits10 + 1) {
      result = 0;
      return Status::OK();
    }

    // The divisor is at most 10^19, so division and rounding fit in int128_t.
    const auto divisor = DecimalArithmetic::kPowersOfTen[digitsToDrop];
    int128_t rounded;
    DecimalArithmetic::divideWithRoundUp<int128_t, T, int128_t>(
        rounded, value, divisor, false, 0, 0);
    rounded *= divisor;
    if (ansiEnabled_ &&
        (rounded < std::numeric_limits<T>::min() ||
         rounded > std::numeric_limits<T>::max())) {
      if (threadSkipErrorDetails()) {
        return Status::UserError();
      }
      return Status::UserError(
          "Arithmetic overflow: round({}, {})",
          static_cast<int64_t>(value),
          scale);
    }

    // Unsigned conversion followed by bit_cast gives Java's two's-complement
    // narrowing without signed overflow.
    result = std::bit_cast<T>(static_cast<std::make_unsigned_t<T>>(rounded));
    return Status::OK();
  }

 private:
  bool ansiEnabled_{false};
};

// The abs implementation is used for primitive types except for decimal type.
template <typename TExec>
struct AbsFunction {
  template <typename T>
  FOLLY_ALWAYS_INLINE void initialize(
      const std::vector<TypePtr>& /*inputTypes*/,
      const core::QueryConfig& config,
      const T* /*a*/) {
    ansiEnabled_ = SparkQueryConfig{config}.ansiEnabled();
  }

  template <typename T>
  FOLLY_ALWAYS_INLINE Status call(T& result, const T& a) {
    if constexpr (std::is_integral_v<T>) {
      if (a == std::numeric_limits<T>::min()) [[unlikely]] {
        if (ansiEnabled_) {
          // In ANSI mode, returns an overflow error.
          if (threadSkipErrorDetails()) {
            return Status::UserError();
          }
          return Status::UserError("Arithmetic overflow: abs({})", a);
        }
        // In ANSI off mode, returns the same negative minimum value.
        result = a;
        return Status::OK();
      }
    }
    result = std::abs(a);
    return Status::OK();
  }

 private:
  bool ansiEnabled_ = false;
};

template <typename T>
struct RemainderFunction {
  template <typename TInput>
  FOLLY_ALWAYS_INLINE void initialize(
      const std::vector<TypePtr>& /*inputTypes*/,
      const core::QueryConfig& config,
      const TInput* /*a*/,
      const TInput* /*n*/) {
    ansiEnabled_ = SparkQueryConfig{config}.ansiEnabled();
  }

  template <
      typename TInput,
      typename std::enable_if_t<!std::is_floating_point_v<TInput>, int> = 0>
  FOLLY_ALWAYS_INLINE bool
  call(TInput& result, const TInput a, const TInput n) {
    if (UNLIKELY(n == 0)) {
      if (ansiEnabled_) {
        VELOX_USER_FAIL("Division by zero");
      }
      return false;
    }
    // std::numeric_limits<int64_t>::min() % -1 could crash the program since
    // abs(std::numeric_limits<int64_t>::min()) can not be represented in
    // int64_t.
    if (UNLIKELY(n == 1 || n == -1)) {
      result = 0;
    } else {
      result = a % n;
    }
    return true;
  }

  // Specialization for floating point types.
  template <
      typename TInput,
      typename std::enable_if_t<std::is_floating_point_v<TInput>, int> = 0>
  FOLLY_ALWAYS_INLINE bool
  call(TInput& result, const TInput a, const TInput n) {
    if (UNLIKELY(n == 0)) {
      if (ansiEnabled_) {
        VELOX_USER_FAIL("Division by zero");
      }
      return false;
    }
    // If either the dividend or the divisor is NaN, or if the dividend is
    // infinity, the result is set to NaN.
    if (UNLIKELY(std::isnan(a) || std::isnan(n) || std::isinf(a))) {
      result = std::numeric_limits<TInput>::quiet_NaN();
    }
    // If the divisor is infinity, the result is equal to the dividend.
    else if (UNLIKELY(std::isinf(n))) {
      result = a;
    } else {
      result = std::fmod(a, n);
    }
    return true;
  }

 private:
  bool ansiEnabled_ = false;
};

/// Computes primitive PMOD using the query's ANSI mode at initialization.
template <typename T>
struct PmodFunction : public RemainderFunction<T> {
  template <typename TInput>
  FOLLY_ALWAYS_INLINE bool
  call(TInput& result, const TInput dividend, const TInput divisor) {
    TInput remainder;
    if (!RemainderFunction<T>::call(remainder, dividend, divisor)) {
      return false;
    }

    if constexpr (std::is_floating_point_v<TInput>) {
      if (remainder < 0) {
        const TInput adjusted = remainder + divisor;
        result = std::fmod(adjusted, divisor);
      } else {
        // Preserve signed zero and NaN.
        result = remainder;
      }
    } else {
      if (remainder >= 0) {
        result = remainder;
        return true;
      }
      if constexpr (sizeof(TInput) < sizeof(int32_t)) {
        // Java promotes byte and short arithmetic to int before narrowing.
        result = (remainder + divisor) % divisor;
      } else {
        // Java int and long addition wraps, including in ANSI PMOD.
        using Unsigned = std::make_unsigned_t<TInput>;
        const Unsigned adjusted =
            static_cast<Unsigned>(remainder) + static_cast<Unsigned>(divisor);
        result = std::bit_cast<TInput>(adjusted) % divisor;
      }
    }
    return true;
  }
};

template <typename T>
struct UnaryMinusFunction {
  template <typename TInput>
  FOLLY_ALWAYS_INLINE void initialize(
      const std::vector<TypePtr>& inputTypes,
      const core::QueryConfig& config,
      const TInput* /*a*/) {
    VELOX_DCHECK(!inputTypes.empty());
    const auto& inputType = inputTypes.front();
    // Spark's ANSI interval types always use exact arithmetic, independent of
    // spark.sql.ansi.enabled.
    failOnError_ = inputType->isIntervalDayTime() ||
        inputType->isIntervalYearMonth() ||
        SparkQueryConfig{config}.ansiEnabled();
  }

  template <typename TInput>
  FOLLY_ALWAYS_INLINE Status call(TInput& result, const TInput a) {
    if constexpr (std::is_integral_v<TInput>) {
      if (a == std::numeric_limits<TInput>::min()) [[unlikely]] {
        if (failOnError_) {
          if (threadSkipErrorDetails()) {
            return Status::UserError();
          }
          return Status::UserError("Arithmetic overflow: -({})", a);
        }
        // In non-ANSI mode, return the minimum value unchanged.
        result = a;
        return Status::OK();
      }
    }
    result = -a;
    return Status::OK();
  }

 private:
  bool failOnError_ = false;
};

/// Spark's operator / for DOUBLE inputs. Division by zero is NULL, or an error
/// when Spark ANSI mode is enabled in the query config.
template <typename T>
struct DivideFunction {
  FOLLY_ALWAYS_INLINE void initialize(
      const std::vector<TypePtr>& /*inputTypes*/,
      const core::QueryConfig& config,
      const double* /*num*/,
      const double* /*denom*/) {
    ansiEnabled_ = SparkQueryConfig{config}.ansiEnabled();
  }

  FOLLY_ALWAYS_INLINE bool
  call(double& result, const double num, const double denom) {
    if (UNLIKELY(denom == 0)) {
      if (ansiEnabled_) {
        VELOX_USER_FAIL("Division by zero");
      }
      return false;
    }
    result = num / denom;
    return true;
  }

 private:
  bool ansiEnabled_ = false;
};

/*
  In Spark both ceil and floor must return Long type
  sql/catalyst/src/main/scala/org/apache/spark/sql/catalyst/expressions/mathExpressions.scala
*/
template <typename T>
int64_t safeDoubleToInt64(const T& /*value*/) {
  throw std::runtime_error("Invalid input for floor/ceil");
}

template <>
inline int64_t safeDoubleToInt64(const double& arg) {
  if (std::isnan(arg)) {
    return 0;
  }
  static const int64_t kMax = std::numeric_limits<int64_t>::max();
  static const int64_t kMin = std::numeric_limits<int64_t>::min();

  if (arg >= kMinDoubleAboveInt64Max) {
    return kMax;
  }
  if (arg < kMin) {
    return kMin;
  }
  return arg;
}

template <>
inline int64_t safeDoubleToInt64(const int64_t& arg) {
  return arg;
}

namespace detail {

// Converts the rounded double 'value' to BIGINT like Spark's ceil and floor
// on DOUBLE input: NaN maps to 0 and a value outside the BIGINT range
// saturates to the BIGINT limits, or is an error when Spark ANSI mode is
// enabled. 'functionName' names the function in the error message. A double
// outside the BIGINT range is already an integer, so 'value' equals the input
// of the function whenever the error is raised.
FOLLY_ALWAYS_INLINE Status doubleToInt64(
    const char* functionName,
    const double value,
    const bool ansiEnabled,
    int64_t& result) {
  if (ansiEnabled && !std::isnan(value) &&
      (value >= kMinDoubleAboveInt64Max ||
       value < static_cast<double>(std::numeric_limits<int64_t>::min()))) {
    if (threadSkipErrorDetails()) {
      return Status::UserError();
    }
    return Status::UserError(
        "Arithmetic overflow: {}({})", functionName, value);
  }
  result = safeDoubleToInt64(value);
  return Status::OK();
}

} // namespace detail

template <typename T>
struct CeilFunction {
  template <typename TInput>
  FOLLY_ALWAYS_INLINE void initialize(
      const std::vector<TypePtr>& /*inputTypes*/,
      const core::QueryConfig& config,
      const TInput* /*value*/) {
    ansiEnabled_ = SparkQueryConfig{config}.ansiEnabled();
  }

  template <typename TInput>
  FOLLY_ALWAYS_INLINE Status call(int64_t& result, const TInput value) {
    if constexpr (std::is_integral_v<TInput>) {
      result = value;
      return Status::OK();
    } else {
      return detail::doubleToInt64(
          "ceil", std::ceil(value), ansiEnabled_, result);
    }
  }

 private:
  bool ansiEnabled_ = false;
};

template <typename T>
struct FloorFunction {
  template <typename TInput>
  FOLLY_ALWAYS_INLINE void initialize(
      const std::vector<TypePtr>& /*inputTypes*/,
      const core::QueryConfig& config,
      const TInput* /*value*/) {
    ansiEnabled_ = SparkQueryConfig{config}.ansiEnabled();
  }

  template <typename TInput>
  FOLLY_ALWAYS_INLINE Status call(int64_t& result, const TInput value) {
    if constexpr (std::is_integral_v<TInput>) {
      result = value;
      return Status::OK();
    } else {
      return detail::doubleToInt64(
          "floor", std::floor(value), ansiEnabled_, result);
    }
  }

 private:
  bool ansiEnabled_ = false;
};

template <typename T>
struct AcoshFunction {
  template <typename TInput>
  FOLLY_ALWAYS_INLINE void call(TInput& result, TInput a) {
    result = std::acosh(a);
  }
};

template <typename T>
struct AsinhFunction {
  template <typename TInput>
  FOLLY_ALWAYS_INLINE void call(TInput& result, TInput a) {
    result = std::asinh(a);
  }
};

template <typename T>
struct AtanhFunction {
  template <typename TInput>
  FOLLY_ALWAYS_INLINE void call(TInput& result, TInput a) {
    result = std::atanh(a);
  }
};

template <typename T>
struct SecFunction {
  template <typename TInput>
  FOLLY_ALWAYS_INLINE void call(TInput& result, TInput a) {
    result = 1 / std::cos(a);
  }
};

template <typename T>
struct CscFunction {
  template <typename TInput>
  FOLLY_ALWAYS_INLINE void call(TInput& result, TInput a) {
    result = 1 / std::sin(a);
  }
};

template <typename T>
struct CoshFunction {
  template <typename TInput>
  FOLLY_ALWAYS_INLINE void call(TInput& result, TInput a) {
    result = std::cosh(a);
  }
};

template <typename T>
struct ToBinaryStringFunction {
  VELOX_DEFINE_FUNCTION_TYPES(T);

  FOLLY_ALWAYS_INLINE
  void call(out_type<Varchar>& result, const arg_type<int64_t>& input) {
    auto str = std::bitset<64>(input).to_string();
    str.erase(0, std::min(str.find_first_not_of('0'), str.size() - 1));
    result = str;
  }
};

template <typename T>
struct SinhFunction {
  template <typename TInput>
  FOLLY_ALWAYS_INLINE void call(TInput& result, TInput a) {
    result = std::sinh(a);
  }
};

template <typename T>
struct HypotFunction {
  FOLLY_ALWAYS_INLINE void call(double& result, double a, double b) {
    result = std::hypot(a, b);
  }
};

template <typename T>
struct Log2Function {
  FOLLY_ALWAYS_INLINE bool call(double& result, double a) {
    if (a <= 0.0) {
      return false;
    }
    result = std::log2(a);
    return true;
  }
};

template <typename T>
struct LnFunction {
  // Returns NULL (rather than NaN or -Infinity) when the argument is at or
  // below the zero asymptote. This matches Spark's UnaryLogExpression, which
  // inherits the convention from Hive.
  FOLLY_ALWAYS_INLINE bool call(double& result, double a) {
    if (a <= 0.0) {
      return false;
    }
    result = std::log(a);
    return true;
  }
};

template <typename T>
struct Log1pFunction {
  FOLLY_ALWAYS_INLINE bool call(double& result, double a) {
    if (a <= -1) {
      return false;
    }
    result = std::log1p(a);
    return true;
  }
};

template <typename T>
struct LogarithmFunction {
  FOLLY_ALWAYS_INLINE bool call(double& result, double a, double b) {
    if (a <= 0 || b <= 0) {
      return false;
    }
    result = std::log(b) / std::log(a);
    return true;
  }
};

template <typename T>
struct Expm1Function {
  FOLLY_ALWAYS_INLINE void call(double& result, double a) {
    // The std::expm1 is more accurate than the expression std::exp(num) - 1.0
    // if num is close to zero. This matches Spark's implementation that uses
    // java.lang.StrictMath.expm1 as below. Ref:
    // https://docs.oracle.com/javase/8/docs/api/java/lang/StrictMath.html#expm1-double-.
    result = std::expm1(a);
  }
};

template <typename T>
struct CotFunction {
  FOLLY_ALWAYS_INLINE void call(double& result, double a) {
    result = 1 / std::tan(a);
  }
};

template <typename T>
struct Atan2Function {
  FOLLY_ALWAYS_INLINE void call(double& result, double y, double x) {
    // Spark (as of Spark 3.5)'s atan2 SQL function is internally calculated by
    // Math.atan2(y + 0.0, x + 0.0). We do the same here for compatibility.
    //
    // The sign (+/-) for 0.0 matters because it could make atan2 output
    // different results. For example:

    // * std::atan2(0.0, 0.0) = 0
    // * std::atan2(0.0, -0.0) = 3.1415926535897931
    // * std::atan2(-0.0, -0.0) = -3.1415926535897931
    // * std::atan2(-0.0, 0.0) = 0

    // By doing x + 0.0 or y + 0.0, we make sure all the -0s have been
    // replaced by 0s before sending to atan2 function. So the function
    // will always return atan2(0.0, 0.0) = 0 for atan2(+0.0/-0.0, +0.0/-0.0).
    result = std::atan2(y + 0.0, x + 0.0);
  }
};

template <typename T>
struct Log10Function {
  FOLLY_ALWAYS_INLINE bool call(double& result, double a) {
    if (a <= 0.0) {
      return false;
    }
    result = std::log10(a);
    return true;
  }
};

template <typename T>
struct IsNanFunction {
  template <typename TInput>
  FOLLY_ALWAYS_INLINE void call(bool& result, TInput a) {
    result = std::isnan(a);
  }

  template <typename TInput>
  FOLLY_ALWAYS_INLINE void callNullable(bool& result, const TInput* a) {
    if (a) {
      call(result, *a);
    } else {
      result = false;
    }
  }
};

/// Spark's NormalizeNaNAndZero, which the optimizer inserts before operations
/// that compare floating-point values by their bits, e.g. join and grouping
/// keys and array set operations. Maps -0.0 to 0.0 and every NaN to the
/// canonical NaN, so values that are equal in Spark have the same bits.
template <typename T>
struct NormalizeNaNAndZeroFunction {
  template <typename TInput>
  FOLLY_ALWAYS_INLINE void call(TInput& result, TInput value) {
    if (std::isnan(value)) {
      result = std::numeric_limits<TInput>::quiet_NaN();
    } else if (value == TInput(0)) {
      result = TInput(0);
    } else {
      result = value;
    }
  }
};

template <typename T>
struct ToHexVarbinaryFunction {
  VELOX_DEFINE_FUNCTION_TYPES(T);

  FOLLY_ALWAYS_INLINE void call(
      out_type<Varchar>& result,
      const arg_type<Varbinary>& input) {
    ToHexUtil::toHex(input, result);
  }
};

template <typename T>
struct ToHexVarcharFunction {
  VELOX_DEFINE_FUNCTION_TYPES(T);

  FOLLY_ALWAYS_INLINE void call(
      out_type<Varchar>& result,
      const arg_type<Varchar>& input) {
    ToHexUtil::toHex(input, result);
  }
};

template <typename T>
struct ToHexBigintFunction {
  VELOX_DEFINE_FUNCTION_TYPES(T);

  FOLLY_ALWAYS_INLINE void call(
      out_type<Varchar>& result,
      const arg_type<int64_t>& input) {
    ToHexUtil::toHex(input, result);
  }
};

namespace detail {
FOLLY_ALWAYS_INLINE static int8_t fromHex(char c) {
  if (c >= '0' && c <= '9') {
    return c - '0';
  }

  if (c >= 'A' && c <= 'F') {
    return 10 + c - 'A';
  }

  if (c >= 'a' && c <= 'f') {
    return 10 + c - 'a';
  }
  return -1;
}
} // namespace detail

template <typename T>
struct WidthBucketFunction {
  FOLLY_ALWAYS_INLINE bool call(
      int64_t& result,
      double value,
      double bound1,
      double bound2,
      int64_t numBuckets) {
    // NULL would be returned if the input arguments don't follow conditions
    // listed below:
    // - `numBuckets` must be greater than zero and be less than Long.MaxValue.
    // - `value`, `bound1`, and `bound2` cannot be NaN.
    // - `bound1` bound cannot equal `bound2`.
    // - `bound1` and `bound2` must be finite.
    if (shouldReturnNull(value, bound1, bound2, numBuckets)) {
      return false;
    }

    result = computeBucketNumber(value, bound1, bound2, numBuckets);
    return true;
  }

 private:
  static FOLLY_ALWAYS_INLINE bool shouldReturnNull(
      double value,
      double bound1,
      double bound2,
      int64_t numBuckets) {
    return numBuckets <= 0 ||
        numBuckets == std::numeric_limits<int64_t>::max() ||
        std::isnan(value) || bound1 == bound2 || !std::isfinite(bound1) ||
        !std::isfinite(bound2);
  }

  static FOLLY_ALWAYS_INLINE int64_t computeBucketNumber(
      double value,
      double bound1,
      double bound2,
      int64_t numBuckets) {
    if (bound1 < bound2) {
      if (value < bound1) {
        return 0;
      }

      if (value >= bound2) {
        return numBuckets + 1;
      }
    } else { // bound1 > bound2 case
      if (value > bound1) {
        return 0;
      }
      if (value <= bound2) {
        return numBuckets + 1;
      }
    }
    int64_t bucket;
    addWithOverflow(
        safeDoubleToInt64(numBuckets * (value - bound1) / (bound2 - bound1)),
        int64_t{1},
        &bucket);
    return bucket;
  }
};

template <typename T>
struct UnHexFunction {
  VELOX_DEFINE_FUNCTION_TYPES(T);

  FOLLY_ALWAYS_INLINE bool call(
      out_type<Varbinary>& result,
      const arg_type<Varchar>& input) {
    const auto resultSize = (input.size() + 1) >> 1;
    result.resize(resultSize);
    const char* inputBuffer = input.data();
    char* resultBuffer = result.data();

    int32_t i = 0;
    if ((input.size() & 0x01) != 0) {
      const auto v = detail::fromHex(inputBuffer[0]);
      if (v == -1) {
        return false;
      }
      resultBuffer[0] = v;
      i += 1;
    }

    while (i < input.size()) {
      const auto first = detail::fromHex(inputBuffer[i]);
      const auto second = detail::fromHex(inputBuffer[i + 1]);
      if (first == -1 || second == -1) {
        return false;
      }
      resultBuffer[(i + 1) / 2] = (first << 4) | second;
      i += 2;
    }
    return true;
  }
};

template <typename T>
struct RIntFunction {
  VELOX_DEFINE_FUNCTION_TYPES(T);

  FOLLY_ALWAYS_INLINE void call(double& result, double input) {
    result = std::rint(input);
  }
};

template <typename TExec>
struct CheckedAddFunction {
  template <typename T>
  FOLLY_ALWAYS_INLINE Status call(T& result, const T& a, const T& b) {
    if constexpr (std::is_integral_v<T>) {
      T res;
      VELOX_USER_RETURN(
          __builtin_add_overflow(a, b, &res),
          "Arithmetic overflow: {} + {}",
          a,
          b);
      result = res;
    } else {
      result = a + b;
    }
    return Status::OK();
  }
};

template <typename TExec>
struct CheckedSubtractFunction {
  template <typename T>
  FOLLY_ALWAYS_INLINE Status call(T& result, const T& a, const T& b) {
    if constexpr (std::is_integral_v<T>) {
      VELOX_USER_RETURN(
          __builtin_sub_overflow(a, b, &result),
          "Arithmetic overflow: {} - {}",
          a,
          b);
    } else {
      result = a - b;
    }
    return Status::OK();
  }
};

template <typename TExec>
struct CheckedMultiplyFunction {
  template <typename T>
  FOLLY_ALWAYS_INLINE Status call(T& result, const T& a, const T& b) {
    if constexpr (std::is_integral_v<T>) {
      VELOX_USER_RETURN(
          __builtin_mul_overflow(a, b, &result),
          "Arithmetic overflow: {} * {}",
          a,
          b);
    } else {
      result = a * b;
    }
    return Status::OK();
  }
};

/// Returns NULL on integral overflow. Corresponds to Spark's try_add. Errors
/// from the arguments are not turned into NULL, which try(checked_add(...))
/// would do.
template <typename TExec>
struct TryAddFunction {
  template <typename T>
  FOLLY_ALWAYS_INLINE bool call(T& result, const T& a, const T& b) {
    if constexpr (std::is_integral_v<T>) {
      return !__builtin_add_overflow(a, b, &result);
    } else {
      result = a + b;
      return true;
    }
  }
};

/// Returns NULL on integral overflow. Corresponds to Spark's try_subtract.
template <typename TExec>
struct TrySubtractFunction {
  template <typename T>
  FOLLY_ALWAYS_INLINE bool call(T& result, const T& a, const T& b) {
    if constexpr (std::is_integral_v<T>) {
      return !__builtin_sub_overflow(a, b, &result);
    } else {
      result = a - b;
      return true;
    }
  }
};

/// Returns NULL on integral overflow. Corresponds to Spark's try_multiply.
template <typename TExec>
struct TryMultiplyFunction {
  template <typename T>
  FOLLY_ALWAYS_INLINE bool call(T& result, const T& a, const T& b) {
    if constexpr (std::is_integral_v<T>) {
      return !__builtin_mul_overflow(a, b, &result);
    } else {
      result = a * b;
      return true;
    }
  }
};

/// Spark's operator + for numeric inputs. Integral overflow wraps around, or
/// is an error when Spark ANSI mode is enabled in the query config. Interval
/// inputs are registered with CheckedAddFunction instead, because Spark always
/// uses exact arithmetic for them.
template <typename TExec>
struct AddFunction {
  template <typename T>
  FOLLY_ALWAYS_INLINE void initialize(
      const std::vector<TypePtr>& /*inputTypes*/,
      const core::QueryConfig& config,
      const T* /*a*/,
      const T* /*b*/) {
    ansiEnabled_ = SparkQueryConfig{config}.ansiEnabled();
  }

  template <typename T>
  FOLLY_ALWAYS_INLINE Status call(T& result, const T& a, const T& b) {
    if constexpr (std::is_integral_v<T>) {
      // The builtin stores the wrapped-around result on overflow.
      const bool overflow = __builtin_add_overflow(a, b, &result);
      VELOX_USER_RETURN(
          overflow && ansiEnabled_, "Arithmetic overflow: {} + {}", a, b);
    } else {
      result = a + b;
    }
    return Status::OK();
  }

 private:
  bool ansiEnabled_ = false;
};

/// Spark's operator - for numeric inputs. Integral overflow wraps around, or
/// is an error when Spark ANSI mode is enabled in the query config. Interval
/// inputs are registered with CheckedSubtractFunction instead.
template <typename TExec>
struct SubtractFunction {
  template <typename T>
  FOLLY_ALWAYS_INLINE void initialize(
      const std::vector<TypePtr>& /*inputTypes*/,
      const core::QueryConfig& config,
      const T* /*a*/,
      const T* /*b*/) {
    ansiEnabled_ = SparkQueryConfig{config}.ansiEnabled();
  }

  template <typename T>
  FOLLY_ALWAYS_INLINE Status call(T& result, const T& a, const T& b) {
    if constexpr (std::is_integral_v<T>) {
      const bool overflow = __builtin_sub_overflow(a, b, &result);
      VELOX_USER_RETURN(
          overflow && ansiEnabled_, "Arithmetic overflow: {} - {}", a, b);
    } else {
      result = a - b;
    }
    return Status::OK();
  }

 private:
  bool ansiEnabled_ = false;
};

/// Spark's operator * for numeric inputs. Integral overflow wraps around, or
/// is an error when Spark ANSI mode is enabled in the query config.
template <typename TExec>
struct MultiplyFunction {
  template <typename T>
  FOLLY_ALWAYS_INLINE void initialize(
      const std::vector<TypePtr>& /*inputTypes*/,
      const core::QueryConfig& config,
      const T* /*a*/,
      const T* /*b*/) {
    ansiEnabled_ = SparkQueryConfig{config}.ansiEnabled();
  }

  template <typename T>
  FOLLY_ALWAYS_INLINE Status call(T& result, const T& a, const T& b) {
    if constexpr (std::is_integral_v<T>) {
      const bool overflow = __builtin_mul_overflow(a, b, &result);
      VELOX_USER_RETURN(
          overflow && ansiEnabled_, "Arithmetic overflow: {} * {}", a, b);
    } else {
      result = a * b;
    }
    return Status::OK();
  }

 private:
  bool ansiEnabled_ = false;
};

template <typename TExec>
struct CheckedDivideFunction {
  template <typename T>
  FOLLY_ALWAYS_INLINE Status call(T& result, const T& a, const T& b) {
    SPARK_USER_RETURN_EQ(kDivideByZero, b, 0, "division by zero");
    if constexpr (std::is_integral_v<T>) {
      VELOX_USER_RETURN(
          a == std::numeric_limits<T>::min() && b == -1,
          "Arithmetic overflow: {} / {}",
          a,
          b);
    }
    result = a / b;
    return Status::OK();
  }
};

/// Spark's operator div: integral division with truncation towards zero.
/// Division by zero is NULL and BIGINT overflow wraps around, or both are an
/// error when Spark ANSI mode is enabled in the query config.
template <typename TExec>
struct IntegralDivideFunction {
  template <typename T>
  FOLLY_ALWAYS_INLINE void initialize(
      const std::vector<TypePtr>& /*inputTypes*/,
      const core::QueryConfig& config,
      const T* /*a*/,
      const T* /*b*/) {
    ansiEnabled_ = SparkQueryConfig{config}.ansiEnabled();
  }

  template <typename T>
  FOLLY_ALWAYS_INLINE bool call(int64_t& result, const T& a, const T& b) {
    if (b == 0) {
      if (ansiEnabled_) {
        VELOX_USER_FAIL("Division by zero");
      }
      return false;
    }
    // In Java, Long.MIN_VALUE is -2^63 and Long.MAX_VALUE is 2^63 - 1.
    // Dividing Long.MIN_VALUE by -1 overflows because the positive
    // result (+2^63) cannot be represented in a signed 64-bit integer.
    // Java integer arithmetic wraps around on overflow (two's complement),
    // so Long.MIN_VALUE / -1 evaluates to Long.MIN_VALUE itself, or is an
    // error in ANSI mode.
    if (a == std::numeric_limits<int64_t>::min() && b == -1) {
      if (ansiEnabled_) {
        VELOX_USER_FAIL("Overflow in integral divide");
      }
      result = a;
      return true;
    }
    // Divide as BIGINT so that INT32 min / -1 does not trap.
    result = static_cast<int64_t>(a) / static_cast<int64_t>(b);
    return true;
  }

 private:
  bool ansiEnabled_ = false;
};

/// Implements integral division with truncation towards zero.
/// Returns Error if divisor is 0 or overflow.
template <typename TExec>
struct CheckedIntegralDivideFunction {
  template <typename T>
  FOLLY_ALWAYS_INLINE Status call(int64_t& result, const T& a, const T& b) {
    VELOX_USER_RETURN_EQ(b, 0, "Division by zero");
    VELOX_USER_RETURN(
        a == std::numeric_limits<int64_t>::min() && b == -1,
        "Overflow in integral divide");
    result = static_cast<int64_t>(a) / static_cast<int64_t>(b);
    return Status::OK();
  }
};

} // namespace facebook::velox::functions::sparksql
