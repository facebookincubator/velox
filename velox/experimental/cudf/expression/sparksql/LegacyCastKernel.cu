/*
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights
 * reserved. Copyright (c) Facebook, Inc. and its affiliates.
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

#include "velox/experimental/cudf/expression/sparksql/LegacyCastKernel.h"

#include <cudf/column/column_factories.hpp>
#include <cudf/fixed_point/fixed_point.hpp>

// The conversion helpers require the fixed-point types and powers above.
#include <cudf/fixed_point/detail/floating_conversion.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/error.hpp>

#include <cuda/std/cmath>
#include <cuda/std/limits>
#include <cuda/std/type_traits>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace facebook::velox::cudf_velox::sparksql {
namespace {

// Exact floating-point-to-decimal conversion.
// Decimal casts only need the finite interval [1e-39, 1e38). Smaller values
// round to zero at every supported scale; larger values overflow precision 38.
// Exact digit generation in this interval needs fewer than 256 bits, including
// the numerator, denominator, rounding margins, and at most 18 output digits.
// This deliberately small integer type implements only those operations.
struct CastUInt256 {
  uint64_t words[4]{};

  __device__ explicit CastUInt256(uint64_t value = 0) {
    words[0] = value;
  }

  __device__ int32_t compare(const CastUInt256& other) const {
    for (int32_t i = 3; i >= 0; --i) {
      if (words[i] != other.words[i]) {
        return words[i] < other.words[i] ? -1 : 1;
      }
    }
    return 0;
  }

  __device__ void multiply(uint32_t factor) {
    unsigned __int128 carry = 0;
    for (auto& word : words) {
      const unsigned __int128 product =
          static_cast<unsigned __int128>(word) * factor + carry;
      word = static_cast<uint64_t>(product);
      carry = product >> 64;
    }
  }

  __device__ void add(const CastUInt256& other) {
    unsigned __int128 carry = 0;
    for (int32_t i = 0; i < 4; ++i) {
      const unsigned __int128 sum =
          static_cast<unsigned __int128>(words[i]) + other.words[i] + carry;
      words[i] = static_cast<uint64_t>(sum);
      carry = sum >> 64;
    }
  }

  __device__ void subtract(const CastUInt256& other) {
    uint64_t borrow = 0;
    for (int32_t i = 0; i < 4; ++i) {
      const uint64_t subtrahend = other.words[i] + borrow;
      const bool nextBorrow =
          subtrahend < other.words[i] || words[i] < subtrahend;
      words[i] -= subtrahend;
      borrow = nextBorrow;
    }
  }

  __device__ void shiftLeft(int32_t bits) {
    CastUInt256 shifted;
    const int32_t whole = bits / 64;
    const int32_t partial = bits % 64;
    for (int32_t i = whole; i < 4; ++i) {
      shifted.words[i] = words[i - whole] << partial;
      if (partial != 0 && i > whole) {
        shifted.words[i] |= words[i - whole - 1] >> (64 - partial);
      }
    }
    *this = shifted;
  }

  __device__ void shiftRight(int32_t bits) {
    CastUInt256 shifted;
    const int32_t whole = bits / 64;
    const int32_t partial = bits % 64;
    for (int32_t i = 0; i + whole < 4; ++i) {
      shifted.words[i] = words[i + whole] >> partial;
      if (partial != 0 && i + whole + 1 < 4) {
        shifted.words[i] |= words[i + whole + 1] << (64 - partial);
      }
    }
    *this = shifted;
  }

  __device__ int32_t bitWidth() const {
    for (int32_t i = 3; i >= 0; --i) {
      if (words[i] != 0) {
#ifdef __CUDA_ARCH__
        return i * 64 + 64 - __clzll(words[i]);
#else
        return i * 64 + 64 - __builtin_clzll(words[i]);
#endif
      }
    }
    return 0;
  }

  __device__ int32_t trailingZeros() const {
    for (int32_t i = 0; i < 4; ++i) {
      if (words[i] != 0) {
#ifdef __CUDA_ARCH__
        return i * 64 + __ffsll(static_cast<long long>(words[i])) - 1;
#else
        return i * 64 + __builtin_ctzll(words[i]);
#endif
      }
    }
    return 256;
  }
};

struct CastFloatingDecimal {
  uint64_t significand;
  int32_t exponent;
};

__device__ inline void scaledFraction(
    uint64_t significand,
    int32_t exponent,
    int32_t decimalExponent,
    CastUInt256& numerator,
    CastUInt256& denominator,
    CastUInt256& margin) {
  numerator = CastUInt256(significand);
  numerator.shiftLeft(2);
  denominator = CastUInt256(1);
  // Java 8/11/17 uses the narrower spacing at powers of two on both sides of
  // the conversion interval. Other normal doubles have equal adjacent spacing.
  margin = CastUInt256(significand == (uint64_t{1} << 52) ? 1 : 2);
  if (exponent >= 0) {
    numerator.shiftLeft(exponent);
    margin.shiftLeft(exponent);
  } else {
    denominator.shiftLeft(-exponent);
  }
  if (decimalExponent >= 0) {
    for (int32_t i = 0; i < decimalExponent; ++i) {
      denominator.multiply(10);
    }
  } else {
    for (int32_t i = 0; i < -decimalExponent; ++i) {
      numerator.multiply(10);
      margin.multiply(10);
    }
  }
}

// Generate the decimal significand used by Java 8/11/17 Double.toString, which
// Spark feeds to BigDecimal before applying the requested decimal scale. This
// is integer interval digit generation, not binary rounding at the final scale.
// In particular, 1.2344499999999998 must not first become 1.23445, and 1e23's
// binary double is represented as 9.999999999999999e22 on these Java versions.
__device__ inline CastFloatingDecimal floatingDecimal(uint64_t absoluteBits) {
  const auto binaryExponent = static_cast<int32_t>(absoluteBits >> 52) - 1023;
  const uint64_t significand =
      (absoluteBits & 0xfffffffffffffULL) | (uint64_t{1} << 52);
  const int32_t valueExponent = binaryExponent - 52;

  // Java's integer conversion path preserves more digits than a shortest
  // representation. Above 2^58 and 2^61 it rounds off one and two decimal
  // places, respectively. The exact integer and its rounding fit uint64.
  if (binaryExponent >= 0 && binaryExponent <= 62 &&
      (valueExponent >= 0 ||
       (significand & ((uint64_t{1} << -valueExponent) - 1)) == 0)) {
    const uint64_t integer = valueExponent >= 0 ? significand << valueExponent
                                                : significand >> -valueExponent;
    const int32_t dropped =
        binaryExponent >= 61 ? 2 : (binaryExponent >= 58 ? 1 : 0);
    const uint64_t divisor = dropped == 2 ? 100 : (dropped == 1 ? 10 : 1);
    return {(integer + divisor / 2) / divisor, dropped};
  }

  // Integer approximation of floor(log10(2^binaryExponent)); normalization
  // below makes the decimal exponent exact without floating-point log/pow.
  const int32_t scaledExponent = binaryExponent * 78913;
  int32_t decimalExponent = scaledExponent / 262144;
  if (scaledExponent < 0 && scaledExponent % 262144 != 0) {
    --decimalExponent;
  }
  const int32_t exponent = valueExponent - 2;
  CastUInt256 numerator;
  CastUInt256 denominator;
  CastUInt256 margin;
  scaledFraction(
      significand, exponent, decimalExponent, numerator, denominator, margin);
  auto tenDenominator = denominator;
  tenDenominator.multiply(10);
  if (numerator.compare(tenDenominator) >= 0) {
    ++decimalExponent;
    scaledFraction(
        significand, exponent, decimalExponent, numerator, denominator, margin);
  } else if (numerator.compare(denominator) < 0) {
    --decimalExponent;
    scaledFraction(
        significand, exponent, decimalExponent, numerator, denominator, margin);
  }

  const int32_t denominatorZeros = denominator.trailingZeros();
  const int32_t marginZeros = margin.trailingZeros();
  const int32_t cancelled =
      denominatorZeros < marginZeros ? denominatorZeros : marginZeros;
  numerator.shiftRight(cancelled);
  denominator.shiftRight(cancelled);
  margin.shiftRight(cancelled);
  tenDenominator = denominator;
  tenDenominator.multiply(10);

  // Preserve the legacy Java small-integer interval decisions. Its signed
  // 32/64-bit addition can wrap when testing the upper rounding margin. These
  // decisions affect observable decimal digits (e.g. around 2.4e25), so doing
  // every comparison in unlimited precision would not reproduce Spark's input
  // to BigDecimal. Unsigned arithmetic below makes wraparound well-defined.
  int32_t numeratorBits = 55 + (exponent > 0 ? exponent : 0) - cancelled;
  if (decimalExponent < 0) {
    CastUInt256 powerOfFive(1);
    for (int32_t i = 0; i < -decimalExponent; ++i) {
      powerOfFive.multiply(5);
    }
    numeratorBits += -decimalExponent + powerOfFive.bitWidth();
  }
  const int32_t tenDenominatorBits = tenDenominator.bitWidth();
  const int32_t comparisonBits = numeratorBits < 32 && tenDenominatorBits < 32
      ? 32
      : (numeratorBits < 64 && tenDenominatorBits < 64 ? 64 : 0);

  uint64_t digits = 0;
  int32_t count = 0;
  for (;;) {
    uint32_t digit = 0;
    while (numerator.compare(denominator) >= 0) {
      numerator.subtract(denominator);
      ++digit;
    }
    digits = digits * 10 + digit;
    ++count;

    bool low = numerator.compare(margin) < 0;
    auto upper = numerator;
    upper.add(margin);
    bool high = upper.compare(denominator) > 0;
    if (comparisonBits != 0) {
      const uint64_t mask = comparisonBits == 32 ? 0xffffffffULL : ~uint64_t{0};
      const uint64_t sign = uint64_t{1} << (comparisonBits - 1);
      const uint64_t scaledMargin = (margin.words[0] * 10) & mask;
      const uint64_t remainder = (numerator.words[0] * 10) & mask;
      if (scaledMargin != 0 && (scaledMargin & sign) == 0) {
        low = remainder < scaledMargin;
        const uint64_t sum = (remainder + scaledMargin) & mask;
        high = (sum & sign) == 0 && sum > tenDenominator.words[0];
      } else {
        low = true;
        high = true;
      }
    }
    if (low || high) {
      auto twiceRemainder = numerator;
      twiceRemainder.multiply(2);
      const int32_t distance = twiceRemainder.compare(denominator);
      if (high && (!low || distance > 0 || (distance == 0 && (digits & 1)))) {
        ++digits;
      }
      return {digits, decimalExponent - count + 1};
    }
    numerator.multiply(10);
    margin.multiply(10);
  }
}

__device__ inline bool floatingPointToDecimalExact(
    double input,
    unsigned __int128 maxValue,
    int32_t scale,
    __int128& output) {
  uint64_t bits;
#ifdef __CUDA_ARCH__
  bits = static_cast<uint64_t>(__double_as_longlong(input));
#else
  std::memcpy(&bits, &input, sizeof(bits));
#endif
  const uint64_t absoluteBits = bits & 0x7fffffffffffffffULL;
  if ((absoluteBits >> 52) == 0x7ff) {
    return false;
  }
  const double absolute = input < 0 ? -input : input;
  if (absolute >= 1e38) {
    return false;
  }
  if (absolute < 1e-39) {
    output = 0;
    return true;
  }
  const auto decimal = floatingDecimal(absoluteBits);
  unsigned __int128 value = decimal.significand;
  const int32_t delta = scale + decimal.exponent;
  if (delta >= 0) {
    if (delta > 38) {
      return false;
    }
    unsigned __int128 factor = 1;
    for (int32_t i = 0; i < delta; ++i) {
      factor *= 10;
    }
    if (value > maxValue / factor) {
      return false;
    }
    value *= factor;
  } else if (delta < -19) {
    value = 0;
  } else {
    unsigned __int128 factor = 1;
    for (int32_t i = 0; i < -delta; ++i) {
      factor *= 10;
    }
    value = value / factor + (value % factor >= factor / 2);
  }
  if (value > maxValue) {
    return false;
  }
  output = static_cast<__int128>(value);
  if (bits >> 63) {
    output = -output;
  }
  return true;
}

// Return true when every decimal value in a conservative interval around the
// input rounds to the same unscaled integer. In that case, valid reports
// whether the integer fits the requested precision. Otherwise, use exact digit
// generation.
__device__ inline bool tryFloatingPointToDecimalFastPath(
    double input,
    unsigned __int128 maxValue,
    int32_t scale,
    double factor,
    __int128& output,
    bool& valid) {
  if (!cuda::std::isfinite(input) || scale > 18) {
    return false;
  }
  // Powers of ten through 10^18 are represented exactly in binary64.
  // The caller computes factor once for the column.
  const double magnitude = cuda::std::fabs(input);
  const double scaled = magnitude * factor;
  if (!cuda::std::isfinite(scaled) || scaled >= 0x1p52) {
    return false;
  }
  // Java's round-tripping decimal lies between the adjacent binary64 values.
  // Expand the scaled endpoints outward to account for multiplication rounding.
  const auto infinity = cuda::std::numeric_limits<double>::infinity();
  const double lower =
      cuda::std::nextafter(cuda::std::nextafter(magnitude, 0.0) * factor, 0.0);
  const double upper = cuda::std::nextafter(
      cuda::std::nextafter(magnitude, infinity) * factor, infinity);
  const double lowerRounded = cuda::std::round(lower);
  const double upperRounded = cuda::std::round(upper);
  if (lowerRounded != upperRounded) {
    return false;
  }
  const auto value = static_cast<unsigned __int128>(lowerRounded);
  valid = value <= maxValue;
  if (valid) {
    output = static_cast<__int128>(value);
    if (cuda::std::signbit(input)) {
      output = -output;
    }
  }
  return true;
}

__device__ inline bool floatingPointToDecimal(
    double input,
    unsigned __int128 maxValue,
    int32_t scale,
    double factor,
    __int128& output) {
  bool valid;
  if (tryFloatingPointToDecimalFastPath(
          input, maxValue, scale, factor, output, valid)) {
    return valid;
  }
  return floatingPointToDecimalExact(input, maxValue, scale, output);
}

// Optional numeric floating-point-to-decimal conversion.
// Adapted from scaled_round in NVIDIA/cudf-spark-jni's decimal_utils.cu:
// https://github.com/NVIDIA/cudf-spark-jni/blob/
// 761c184ff0a0dc5b678b1f5f163c579068beb133/src/main/cpp/src/decimal_utils.cu
// This opt-in conversion uses binary-significand rounding, not Java decimal
// digit generation. Unlike the original, it checks storage bounds before
// conversion and keeps the result unsigned and wide until checking precision.
template <typename Input>
__device__ inline bool numericFloatingPointToDecimal(
    Input input,
    unsigned __int128 maxValue,
    int32_t scale,
    double factor,
    __int128& output) {
  static_assert(
      cuda::std::is_same_v<Input, float> ||
      cuda::std::is_same_v<Input, double>);
  using UInt128 = unsigned __int128;
  using Converter = numeric::detail::floating_converter<double>;

  const double value = static_cast<double>(input);
  if (!cuda::std::isfinite(value) || scale < 0 || scale > 38) {
    return false;
  }
  const double absolute = cuda::std::fabs(value);
  const double scaled = absolute * factor;
  // A valid DECIMAL(38, s) magnitude is below 10^38, well below 2^127.
  // This loose bound leaves room for floating multiplication error and prevents
  // overflow in the unsigned 128-bit shifting algorithm. The exact precision
  // check happens after rounding, before any narrowing or signed conversion.
  if (!cuda::std::isfinite(scaled) || scaled >= 0x1p127) {
    return false;
  }

  const auto bits = Converter::bit_cast_to_integer(value);
  if (Converter::is_zero(bits)) {
    output = 0;
    return true;
  }
  const auto [significand, floatingPow2] =
      Converter::get_significand_and_pow2(bits);
  const bool wholeNumber = cuda::std::floor(value) == value;
  // Add half a binary64 unit only for fractional DOUBLE inputs. REAL
  // retains its original type even though the shifting arithmetic uses DOUBLE.
  const uint64_t base2Value = (significand << 1) +
      static_cast<uint64_t>(cuda::std::is_same_v<Input, double> &&
                            !wholeNumber);
  const int32_t pow2 = floatingPow2 - 1;
  // Keep multiplication order stable at the extra-digit storage boundary.
  const bool canRound = 10.0 * absolute * factor < 0x1p127;
  const int32_t shiftingPow10 = -scale - static_cast<int32_t>(canRound);
  UInt128 magnitude =
      numeric::detail::convert_floating_to_integral_shifting<__int128, double>(
          base2Value, shiftingPow10, pow2);

  const bool roundUp = cuda::std::is_same_v<Input, double> &&
      absolute > static_cast<double>(cuda::std::numeric_limits<int64_t>::max());
  const int32_t floorPow10 =
      (3 * pow2 + 10 * scale + 9 * static_cast<int32_t>(roundUp)) / 10;
  constexpr UInt128 kUnsignedMax = ~UInt128{0};
  if (canRound) {
    if (floorPow10 < 0) {
      if (magnitude > kUnsignedMax - 5) {
        return false;
      }
      magnitude = (magnitude + 5) / 10;
    } else {
      // The storage guard bounds this exponent below 38. Keep the check here
      // to protect the power-of-ten helpers if the accepted range changes.
      if (floorPow10 >= 38) {
        return false;
      }
      if (cuda::std::is_same_v<Input, float> || wholeNumber) {
        const auto increment =
            numeric::detail::multiply_power10<__int128>(UInt128{5}, floorPow10);
        if (magnitude > kUnsignedMax - increment) {
          return false;
        }
        magnitude += increment;
      }
      const auto truncated =
          numeric::detail::divide_power10<__int128>(magnitude, floorPow10 + 1);
      magnitude =
          numeric::detail::multiply_power10<__int128>(truncated, floorPow10);
    }
  } else if (floorPow10 > 0) {
    if (floorPow10 > 38) {
      return false;
    }
    const auto truncated =
        numeric::detail::divide_power10<__int128>(magnitude, floorPow10);
    magnitude =
        numeric::detail::multiply_power10<__int128>(truncated, floorPow10);
  }

  if (magnitude > maxValue || magnitude > (kUnsignedMax >> 1)) {
    return false;
  }
  output = static_cast<__int128>(magnitude);
  if (Converter::get_is_negative(bits)) {
    output = -output;
  }
  return true;
}

// Shared numeric cast kernels.
using UInt128 = unsigned __int128;
using Int128 = __int128;

constexpr int32_t kBlockSize = 256;
constexpr int32_t kWarpSize = 32;

__device__ UInt128 powerOfTen(int32_t exponent) {
  UInt128 result = 1;
  for (int32_t i = 0; i < exponent; ++i) {
    result *= 10;
  }
  return result;
}

__device__ UInt128 magnitude(Int128 value) {
  // Unsigned negation also handles INT128_MIN without signed overflow.
  const auto unsignedValue = static_cast<UInt128>(value);
  return value < 0 ? -unsignedValue : unsignedValue;
}

// Apply HALF_UP rescaling in unsigned space. Checking against the declared
// precision before multiplying prevents both storage and intermediate overflow.
__device__ bool rescaleMagnitude(
    UInt128& value,
    int32_t sourceScale,
    int32_t targetScale,
    UInt128 maxValue) {
  const int32_t delta = targetScale - sourceScale;
  if (delta > 0) {
    const UInt128 multiplier = powerOfTen(delta);
    if (value > maxValue / multiplier) {
      return false;
    }
    value *= multiplier;
  } else if (delta < 0) {
    const UInt128 divisor = powerOfTen(-delta);
    const UInt128 remainder = value % divisor;
    value = value / divisor + (remainder >= divisor / 2);
  }
  return value <= maxValue;
}

template <typename Input, typename Output, bool kNumericFloatToDecimal>
struct DecimalCast {
  int32_t sourceScale;
  int32_t targetScale;
  UInt128 maxValue;
  double floatingScaleFactor;

  __device__ bool operator()(Input input, Output& output) const {
    if constexpr (std::is_floating_point_v<Input>) {
      Int128 value;
      if constexpr (kNumericFloatToDecimal) {
        // Preserve Input: numeric conversion uses different rounding for REAL
        // and DOUBLE.
        if (!numericFloatingPointToDecimal(
                input, maxValue, targetScale, floatingScaleFactor, value)) {
          return false;
        }
      } else {
        // Spark promotes REAL to DOUBLE before constructing its decimal. Use
        // the decimal representation of that double, not a 7/15-digit binary
        // normalization that can move values across decimal halfway points.
        if (!floatingPointToDecimal(
                static_cast<double>(input),
                maxValue,
                targetScale,
                floatingScaleFactor,
                value)) {
          return false;
        }
      }
      output = static_cast<Output>(value);
      return true;
    } else {
      UInt128 value = magnitude(static_cast<Int128>(input));
      if (!rescaleMagnitude(value, sourceScale, targetScale, maxValue)) {
        return false;
      }
      const Int128 signedValue = static_cast<Int128>(value);
      output = static_cast<Output>(input < 0 ? -signedValue : signedValue);
      return true;
    }
  }
};

template <typename Input, typename Output>
struct FloatingToIntegralCast {
  __device__ bool operator()(Input input, Output& output) const {
    // Java narrows float/double to byte and short through int. Saturating to
    // byte/short limits directly would incorrectly turn 129.9 into 127.
    using Intermediate =
        std::conditional_t<(sizeof(Output) < sizeof(int32_t)), int32_t, Output>;
    constexpr auto kMin = cuda::std::numeric_limits<Intermediate>::min();
    constexpr auto kMax = cuda::std::numeric_limits<Intermediate>::max();
    Intermediate value;
    if (isnan(input)) {
      value = 0;
    } else if (input >= static_cast<Input>(kMax)) {
      value = kMax;
    } else if (input <= static_cast<Input>(kMin)) {
      value = kMin;
    } else {
      value = static_cast<Intermediate>(input);
    }
    output = static_cast<Output>(value);
    return true;
  }
};

template <typename Input, typename Output, typename Cast>
__global__ void castKernel(
    const Input* input,
    const cudf::bitmask_type* inputMask,
    cudf::size_type inputOffset,
    Output* output,
    cudf::bitmask_type* outputMask,
    cudf::size_type size,
    Cast cast) {
  const auto row =
      static_cast<cudf::size_type>(blockIdx.x * blockDim.x + threadIdx.x);
  bool valid = row < size &&
      (inputMask == nullptr || cudf::bit_is_set(inputMask, row + inputOffset));
  if (valid) {
    valid = cast(input[row], output[row]);
  }
  // One lane writes each complete mask word. All lanes participate, including
  // the tail beyond size, so no atomics or initialized mask are needed.
  const auto validity = __ballot_sync(0xffffffffU, valid);
  if (threadIdx.x % kWarpSize == 0 && row < size) {
    outputMask[row / kWarpSize] = validity;
  }
}

template <typename Input, typename Output, typename Cast>
void launchCast(
    cudf::column_view input,
    cudf::mutable_column_view output,
    Cast cast,
    cuda::stream_ref stream) {
  const auto blocks =
      (static_cast<int64_t>(input.size()) + kBlockSize - 1) / kBlockSize;
  castKernel<<<blocks, kBlockSize, 0, stream.get()>>>(
      input.data<Input>(),
      input.null_mask(),
      input.offset(),
      output.data<Output>(),
      output.null_mask(),
      input.size(),
      cast);
  CUDF_CUDA_TRY(cudaPeekAtLastError());
}

template <typename Input>
void dispatchIntegralOutput(
    cudf::column_view input,
    cudf::mutable_column_view output,
    cuda::stream_ref stream) {
  switch (output.type().id()) {
    case cudf::type_id::INT8:
      return launchCast<Input, int8_t>(
          input, output, FloatingToIntegralCast<Input, int8_t>{}, stream);
    case cudf::type_id::INT16:
      return launchCast<Input, int16_t>(
          input, output, FloatingToIntegralCast<Input, int16_t>{}, stream);
    case cudf::type_id::INT32:
      return launchCast<Input, int32_t>(
          input, output, FloatingToIntegralCast<Input, int32_t>{}, stream);
    case cudf::type_id::INT64:
      return launchCast<Input, int64_t>(
          input, output, FloatingToIntegralCast<Input, int64_t>{}, stream);
    default:
      CUDF_FAIL("Unsupported Spark legacy integral cast target");
  }
}

template <typename Input, bool kNumericFloatToDecimal = false>
void dispatchDecimalOutput(
    cudf::column_view input,
    cudf::mutable_column_view output,
    int32_t targetPrecision,
    cuda::stream_ref stream) {
  const bool sourceIsDecimal = input.type().id() == cudf::type_id::DECIMAL64 ||
      input.type().id() == cudf::type_id::DECIMAL128;
  const int32_t sourceScale = sourceIsDecimal ? -input.type().scale() : 0;
  const int32_t targetScale = -output.type().scale();
  UInt128 maxValue = 1;
  for (int32_t i = 0; i < targetPrecision; ++i) {
    maxValue *= 10;
  }
  --maxValue;
  double floatingScaleFactor = 1;
  if constexpr (std::is_floating_point_v<Input>) {
    // The guarded fast path only uses exact binary64 powers through 10^18.
    // The numeric candidate also uses larger, rounded powers for a storage
    // guard.
    if (kNumericFloatToDecimal || targetScale <= 18) {
      UInt128 factor = 1;
      for (int32_t i = 0; i < targetScale; ++i) {
        factor *= 10;
      }
      floatingScaleFactor = static_cast<double>(factor);
    }
  }

  if (output.type().id() == cudf::type_id::DECIMAL64) {
    launchCast<Input, int64_t>(
        input,
        output,
        DecimalCast<Input, int64_t, kNumericFloatToDecimal>{
            sourceScale, targetScale, maxValue, floatingScaleFactor},
        stream);
  } else {
    launchCast<Input, Int128>(
        input,
        output,
        DecimalCast<Input, Int128, kNumericFloatToDecimal>{
            sourceScale, targetScale, maxValue, floatingScaleFactor},
        stream);
  }
}

void dispatchDecimalInput(
    cudf::column_view input,
    cudf::mutable_column_view output,
    int32_t targetPrecision,
    cuda::stream_ref stream,
    bool numericFloatToDecimalEnabled) {
  switch (input.type().id()) {
    case cudf::type_id::BOOL8:
      return dispatchDecimalOutput<bool>(
          input, output, targetPrecision, stream);
    case cudf::type_id::INT8:
      return dispatchDecimalOutput<int8_t>(
          input, output, targetPrecision, stream);
    case cudf::type_id::INT16:
      return dispatchDecimalOutput<int16_t>(
          input, output, targetPrecision, stream);
    case cudf::type_id::INT32:
      return dispatchDecimalOutput<int32_t>(
          input, output, targetPrecision, stream);
    case cudf::type_id::INT64:
    case cudf::type_id::DECIMAL64:
      return dispatchDecimalOutput<int64_t>(
          input, output, targetPrecision, stream);
    case cudf::type_id::DECIMAL128:
      return dispatchDecimalOutput<Int128>(
          input, output, targetPrecision, stream);
    case cudf::type_id::FLOAT32:
      if (numericFloatToDecimalEnabled) {
        return dispatchDecimalOutput<float, true>(
            input, output, targetPrecision, stream);
      }
      return dispatchDecimalOutput<float>(
          input, output, targetPrecision, stream);
    case cudf::type_id::FLOAT64:
      if (numericFloatToDecimalEnabled) {
        return dispatchDecimalOutput<double, true>(
            input, output, targetPrecision, stream);
      }
      return dispatchDecimalOutput<double>(
          input, output, targetPrecision, stream);
    default:
      CUDF_FAIL("Unsupported Spark legacy decimal cast source");
  }
}

} // namespace

std::unique_ptr<cudf::column> legacyCastNumeric(
    cudf::column_view input,
    cudf::data_type targetType,
    int32_t targetPrecision,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr,
    bool numericFloatToDecimalEnabled) {
  const bool targetIsDecimal = targetType.id() == cudf::type_id::DECIMAL64 ||
      targetType.id() == cudf::type_id::DECIMAL128;
  if (targetIsDecimal) {
    const int32_t maxPrecision =
        targetType.id() == cudf::type_id::DECIMAL64 ? 18 : 38;
    CUDF_EXPECTS(
        targetPrecision >= 1 && targetPrecision <= maxPrecision &&
            targetType.scale() <= 0 && -targetType.scale() <= targetPrecision,
        "Invalid Spark decimal cast precision or scale");
    if (input.type().id() == cudf::type_id::DECIMAL64 ||
        input.type().id() == cudf::type_id::DECIMAL128) {
      CUDF_EXPECTS(
          input.type().scale() >= -38 && input.type().scale() <= 0,
          "Invalid Spark decimal cast source scale");
    }
  } else {
    CUDF_EXPECTS(
        input.type().id() == cudf::type_id::FLOAT32 ||
            input.type().id() == cudf::type_id::FLOAT64,
        "Spark legacy integral kernel requires floating point input");
  }

  auto result = cudf::make_fixed_width_column(
      targetType, input.size(), cudf::mask_state::UNINITIALIZED, stream, mr);
  if (input.is_empty()) {
    result->set_null_count(0);
    return result;
  }

  if (targetIsDecimal) {
    dispatchDecimalInput(
        input,
        result->mutable_view(),
        targetPrecision,
        stream,
        numericFloatToDecimalEnabled);
  } else if (input.type().id() == cudf::type_id::FLOAT32) {
    dispatchIntegralOutput<float>(input, result->mutable_view(), stream);
  } else {
    dispatchIntegralOutput<double>(input, result->mutable_view(), stream);
  }
  result->set_null_count(
      cudf::null_count(result->view().null_mask(), 0, input.size(), stream));
  return result;
}

} // namespace facebook::velox::cudf_velox::sparksql
