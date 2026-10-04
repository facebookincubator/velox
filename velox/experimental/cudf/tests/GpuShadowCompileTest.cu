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

// Compile-only test. Checks that nvcc, with gpu_shadows/ ahead of the Velox
// source root, --diag-error=20011 and --diag-error=940, compiles each mechanism
// a Velox simple function relies on when it runs on the GPU: one probe per
// shadowed header or annotation. Registration compiles every registered
// function's call() as a kernel under the same flags, so there are no
// per-function probes here. nvcc compiles device code only for what a kernel
// reaches, so probeKernel must call every probe or it checks nothing. A clean
// compile does not prove the device code is correct, because nvcc can drop a
// call without a diagnostic. DecimalArithmeticDeviceTest.cu runs its code on
// the GPU and checks results.

#include "velox/experimental/cudf/functions/GpuExec.h"

#include "velox/common/base/Exceptions.h"
#include "velox/functions/Macros.h"
#include "velox/functions/prestosql/Arithmetic.h"
#include "velox/functions/prestosql/Bitwise.h"
#include "velox/functions/prestosql/Comparisons.h"
#include "velox/functions/prestosql/DateTimeCalendarFunctions.h"
#include "velox/type/FloatingPointUtil.h"
// Included here so the SimpleFunctionApi.h shadow is reached whatever the
// headers above include.
#include "velox/type/SimpleFunctionApi.h"

// Not covered: sparksql/Arithmetic.h needs the host-only ToHexUtil,
// sparksql/Comparisons.h mixes in VectorFunction factories, and
// prestosql/StringFunctions.h includes Udf.h and reaches host SIMD through
// StringImpl.h.

namespace {

using namespace facebook::velox;
using cudf_velox::gpu_sfi::GpuExec;

// A VELOX_GPU_COMPATIBLE call() from a Velox function header, instantiated
// with TExec = GpuExec. truncate(x, n) also indexes DoubleUtil::powerOfTen()'s
// device table with a runtime digit count.
__device__ double verifyVeloxCall(double value, int32_t digits) {
  double result{};
  functions::TruncateFunction<GpuExec>{}.call(result, value, digits);
  return result;
}

// Bitwise.h: bitwise_arithmetic_shift_right's shift check reduces to the
// Exceptions.h shadow; the result feeds a second body.
__device__ int64_t verifyBitwise(int64_t value, int64_t shift) {
  int64_t shifted{};
  functions::BitwiseArithmeticShiftRightFunction<GpuExec>{}.call(
      shifted, value, shift);
  int64_t masked{};
  functions::BitwiseAndFunction<GpuExec>{}.call(masked, value, shifted);
  return masked;
}

// Comparisons.h: the floating-point branch of a generated comparison, which
// reaches the NaN-aware comparators in FloatingPointUtil.h.
__device__ bool verifyComparison(double lhs, double rhs) {
  bool result{};
  functions::LtFunction<GpuExec>{}.call(result, lhs, rhs);
  return result;
}

// nvcc evaluates this in its device pass too, where powerOfTen() reads
// detail::kDeviceDoublePowersOfTen, so it proves that the device copy is
// constant-initialized and readable during that pass. The values cannot differ
// unless its initializer stops copying kDoublePowersOfTen.
constexpr bool devicePowersOfTenMatchHost() {
  for (int32_t i = 0; i < DoubleUtil::kNumPowersOfTen; ++i) {
    if (DoubleUtil::powerOfTen(i) !=
        facebook::velox::detail::kDoublePowersOfTen.values[i]) {
      return false;
    }
  }
  return true;
}
static_assert(devicePowersOfTenMatchHost());

// The Exceptions.h shadow records a failed check's row and ends its thread, so
// a check site compiles with nothing passed to it.
__device__ void verifyChecks(int64_t value, const uint64_t* bits) {
  VELOX_USER_CHECK_GE(value, 0, "Value must not be negative: {}", value);
  VELOX_CHECK_LT(value, 100);
  VELOX_USER_CHECK_NULL(bits, "Bits must be null");
  VELOX_DCHECK_NULL(bits);
  VELOX_USER_FAIL("Unsupported value: {}", value);
}

// VELOX_UNREACHABLE ends its thread, so it still ends a function that returns
// a value.
__device__ int64_t verifyUnreachable(int64_t value) {
  if (value >= 0) {
    return value;
  }
  VELOX_UNREACHABLE();
}

// Resolves the Date and Timestamp tags through GpuExec: a DATE arrives as its
// day count and a TIMESTAMP as Velox's own Timestamp, whose constructors and
// comparisons run on the device.
template <typename TExec>
struct LaterThanFunction {
  VELOX_DEFINE_FUNCTION_TYPES(TExec);

  VELOX_GPU_COMPATIBLE void call(
      out_type<bool>& result,
      const arg_type<Timestamp>& timestamp,
      const arg_type<Date>& date) {
    result = timestamp > Timestamp::fromDate(date);
  }
};

__device__ bool verifyTypeTags(int64_t seconds, int32_t date) {
  bool result{};
  LaterThanFunction<GpuExec>{}.call(result, Timestamp(seconds, 0), date);
  return result;
}

// Instantiates one of Velox's calendar functions for the device, over the
// real Timestamp and the shadowed time zone: a core change that no longer
// parses behind the shadow, or that reaches a host-only call, fails here
// before any registration does.
__device__ int64_t verifyCalendar(const Timestamp& timestamp) {
  int64_t result{};
  functions::YearFunction<GpuExec>{}.call(result, timestamp);
  return result;
}

} // namespace

// Reaches every probe above and sinks the results, so nothing is optimized
// away before it is type-checked.
__global__ void probeKernel(double* sink, const uint64_t* bits) {
  const auto value = static_cast<int64_t>(bits[0]);
  verifyChecks(value, bits);
  *sink = verifyVeloxCall(sink[0], static_cast<int32_t>(value)) +
      static_cast<double>(verifyUnreachable(value)) +
      (verifyTypeTags(value, static_cast<int32_t>(bits[1])) ? 1.0 : 0.0) +
      static_cast<double>(verifyCalendar(Timestamp(value, 0))) +
      static_cast<double>(verifyBitwise(value, static_cast<int64_t>(bits[1]))) +
      (verifyComparison(sink[0], sink[1]) ? 1.0 : 0.0);
}
