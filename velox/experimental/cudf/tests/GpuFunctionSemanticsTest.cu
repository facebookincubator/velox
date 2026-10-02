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

// Runs GPU-registered functions on the device and checks their results.
// Compiled with gpu_shadows/ ahead of the Velox source root, so it instantiates
// the same functions GpuPrestoFunctions.cu registers.

#include "velox/experimental/cudf/functions/GpuLogicalFunctions.cuh"
#include "velox/experimental/cudf/functions/GpuSimpleFunctionAdapter.cuh"
#include "velox/experimental/cudf/tests/MapOnDevice.h"
#include "velox/experimental/cudf/tests/StreamDelay.h"

// For FOLLY_ALWAYS_INLINE, which the checked-arithmetic structs carry.
#include "folly/CPortability.h"
// Bitwise.h calls bits::countBits without including BitUtil.h.
#include "velox/common/base/BitUtil.h"
#include "velox/common/base/Exceptions.h"
#include "velox/common/base/Macros.h"
#include "velox/functions/lib/CheckedArithmetic.h"
#include "velox/functions/prestosql/Arithmetic.h"
#include "velox/functions/prestosql/Bitwise.h"

#include <cudf/detail/utilities/vector_factories.hpp>
#include <cudf/unary.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/device_uvector.hpp>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace facebook::velox::cudf_velox::gpu_sfi {
namespace {

using facebook::velox::cudf_velox::gpu_sfi::GpuExec;

// ---------------------------------------------------------------------------
// Kleene logic
// ---------------------------------------------------------------------------

/// -1 null, 0 false, 1 true, for both inputs and results.
struct Tristate {
  int8_t terms[3];
};

struct Conjunctions {
  int8_t conjunction;
  int8_t disjunction;
};

__global__ void
evaluateLogical(const Tristate* cases, Conjunctions* out, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) {
    return;
  }
  // Three one-row columns, held per thread because each thread evaluates its
  // own combination.
  bool values[3];
  cudf::bitmask_type masks[3];
  GpuArgView arguments[3];
  for (int term = 0; term < 3; ++term) {
    values[term] = cases[i].terms[term] == 1;
    // Validity is carried by the mask, as in a cudf column.
    masks[term] = cases[i].terms[term] >= 0 ? 1u : 0u;
    arguments[term] =
        GpuArgView{&values[term], &masks[term], 0, /*isConstant=*/true};
  }

  GpuVariadicView<bool> terms{arguments, 3, 0};

  bool result{};
  out[i].conjunction =
      GpuAndFunction<GpuExec>{}.callNullable(result, terms) ? result : -1;
  out[i].disjunction =
      GpuOrFunction<GpuExec>{}.callNullable(result, terms) ? result : -1;
}

// Covers every true/false/null combination, including those where an input is
// null and the result is not: a single false decides a conjunction.
TEST(GpuFunctionSemanticsTest, kleeneLogicOverAllTristateCombinations) {
  std::vector<Tristate> cases;
  for (int8_t a = -1; a <= 1; ++a) {
    for (int8_t b = -1; b <= 1; ++b) {
      for (int8_t c = -1; c <= 1; ++c) {
        cases.push_back(Tristate{{a, b, c}});
      }
    }
  }
  ASSERT_EQ(cases.size(), 27u);

  const auto got = mapOnDevice<Tristate, Conjunctions>(
      cases, [](const Tristate* in, Conjunctions* out, int count) {
        evaluateLogical<<<1, 32>>>(in, out, count);
      });

  for (size_t i = 0; i < cases.size(); ++i) {
    const auto& terms = cases[i].terms;
    SCOPED_TRACE(fmt::format("({}, {}, {})", terms[0], terms[1], terms[2]));

    bool sawNull = false;
    bool sawFalse = false;
    bool sawTrue = false;
    for (int8_t term : terms) {
      sawNull |= term < 0;
      sawFalse |= term == 0;
      sawTrue |= term == 1;
    }

    const int8_t expectedAnd = sawFalse ? 0 : (sawNull ? -1 : 1);
    const int8_t expectedOr = sawTrue ? 1 : (sawNull ? -1 : 0);
    EXPECT_EQ(got[i].conjunction, expectedAnd);
    EXPECT_EQ(got[i].disjunction, expectedOr);
  }
}

// ---------------------------------------------------------------------------
// round and truncate
// ---------------------------------------------------------------------------

struct RoundCase {
  double value;
  int32_t decimals;
};

struct RoundResults {
  double rounded;
  double truncated;
};

__global__ void
roundAndTruncate(const RoundCase* cases, RoundResults* out, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) {
    return;
  }
  functions::RoundFunction<void>{}.call(
      out[i].rounded, cases[i].value, cases[i].decimals);
  functions::TruncateFunction<void>{}.call(
      out[i].truncated, cases[i].value, cases[i].decimals);
}

// Both sides run the same Velox source, so this tests the floating-point
// environment: a device libm one ulp off, or a contracted multiply-add, would
// make the GPU disagree with the CPU. Results must be bit-identical.
TEST(GpuFunctionSemanticsTest, roundAndTruncateAgreeWithHostBitForBit) {
  std::vector<RoundCase> cases;
  for (double value :
       {0.0,
        -0.0,
        0.5,
        -0.5,
        1.5,
        2.5,
        -2.5,
        1.005,
        2.675,
        123.456789,
        -123.456789,
        0.000001234,
        1e15,
        -1e15,
        // Either side of the threshold where round() switches
        // from the factor path to splitting the number.
        17592186044415.5,
        17592186044416.5,
        1e300,
        3.14159265358979,
        -9.99999999}) {
    for (int32_t decimals : {-3, -1, 0, 1, 2, 3, 7, 15}) {
      cases.push_back(RoundCase{value, decimals});
    }
  }

  const auto got = mapOnDevice<RoundCase, RoundResults>(
      cases, [](const RoundCase* in, RoundResults* out, int count) {
        roundAndTruncate<<<(count + 127) / 128, 128>>>(in, out, count);
      });

  // Compared as bits, so -0.0 and NaN must match exactly too.
  auto bits = [](double value) {
    uint64_t pattern{};
    std::memcpy(&pattern, &value, sizeof(pattern));
    return pattern;
  };

  for (size_t i = 0; i < cases.size(); ++i) {
    SCOPED_TRACE(
        fmt::format("round({}, {})", cases[i].value, cases[i].decimals));

    double expectedRound{};
    functions::RoundFunction<void>{}.call(
        expectedRound, cases[i].value, cases[i].decimals);
    double expectedTruncate{};
    functions::TruncateFunction<void>{}.call(
        expectedTruncate, cases[i].value, cases[i].decimals);

    EXPECT_EQ(bits(got[i].rounded), bits(expectedRound));
    EXPECT_EQ(bits(got[i].truncated), bits(expectedTruncate));
  }
}

// ---------------------------------------------------------------------------
// Adapter
// ---------------------------------------------------------------------------

// The grid is sized in 64 bits: rounding the largest row count cudf allows up
// to whole blocks overflows a 32-bit sum.
TEST(GpuFunctionSemanticsTest, gridSizeForLargestRowCount) {
  EXPECT_EQ(
      detail::gridSize(std::numeric_limits<cudf::size_type>::max()), 8'388'608);
}

// launch() borrows the caller's argument descriptors only for the call, so it
// has to have read them by the time it returns. On CUDA 13 cudf copies from
// host memory in stream order, which a busy stream delays past the return.
TEST(GpuFunctionSemanticsTest, launchReadsArgumentsBeforeReturning) {
  using Holder =
      GpuUDFHolder<functions::NegateFunction<GpuExec>, double, double>;
  using Adapter = GpuSimpleFunctionAdapter<Holder, double, double>;

  const std::vector<double> values{1.5, -2.25, 0.5, 8.0};
  const std::vector<double> otherValues{100.0, 200.0, 300.0, 400.0};
  rmm::cuda_stream stream;
  auto mr = cudf::get_current_device_resource_ref();
  auto input = cudf::detail::make_device_uvector(values, stream, mr);
  auto other = cudf::detail::make_device_uvector(otherValues, stream, mr);

  std::vector<GpuArgView> arguments{
      GpuArgView{input.data(), nullptr, 0, /*isConstant=*/false}};
  delayStream(stream.value(), std::chrono::milliseconds{200});
  auto result = Adapter::launch(
      arguments,
      GpuFunctionInstance{},
      static_cast<cudf::size_type>(values.size()),
      cudf::data_type{cudf::type_id::FLOAT64},
      /*declinedRows=*/nullptr,
      stream,
      mr);
  // The caller may reuse its descriptors as soon as launch() returns.
  arguments[0].data = other.data();

  const auto got = cudf::detail::make_std_vector(
      cudf::device_span<const double>{
          result->view().data<double>(), values.size()},
      stream);
  EXPECT_THAT(got, testing::ElementsAre(-1.5, 2.25, -0.5, -8.0));
}

// Declares an initialize() that the registered types do not match, so Velox
// runs none.
struct WithUnmatchedInitialize {
  void initialize(int32_t /*unused*/) {}

  void call(double& result, double input) {
    result = input;
  }
};

// Declares only the initialize() overload that takes a MemoryPool*.
struct WithPoolInitialize {
  void initialize(
      const std::vector<TypePtr>& /*inputTypes*/,
      const core::QueryConfig& /*config*/,
      memory::MemoryPool* /*pool*/,
      const double* /*input*/) {}

  void call(double& result, double input) {
    result = input;
  }
};

// Registration runs the initialize() Velox runs without a pool, and rejects a
// function whose only match is the overload that takes a MemoryPool*. Velox
// runs none for an arity that no initialize() matches, such as round(x) over
// DOUBLE. Over INTEGER, RoundFunction's template deduces MemoryPool for its
// number, which is no pool overload, and round() returns an integer unchanged.
TEST(GpuFunctionSemanticsTest, detectsInitialize) {
  using Round =
      GpuUDFHolder<functions::RoundFunction<GpuExec>, double, double, int32_t>;
  static_assert(Round::hasInitialize);
  static_assert(!Round::hasPoolInitialize);

  using UnaryRound =
      GpuUDFHolder<functions::RoundFunction<GpuExec>, double, double>;
  static_assert(!UnaryRound::hasInitialize);
  static_assert(!UnaryRound::hasPoolInitialize);

  using UnaryIntegerRound =
      GpuUDFHolder<functions::RoundFunction<GpuExec>, int32_t, int32_t>;
  static_assert(!UnaryIntegerRound::hasInitialize);
  static_assert(!UnaryIntegerRound::hasPoolInitialize);

  using Unmatched = GpuUDFHolder<WithUnmatchedInitialize, double, double>;
  static_assert(!Unmatched::hasInitialize);
  static_assert(!Unmatched::hasPoolInitialize);

  using Pool = GpuUDFHolder<WithPoolInitialize, double, double>;
  static_assert(!Pool::hasInitialize);
  static_assert(Pool::hasPoolInitialize);

  using Negate =
      GpuUDFHolder<functions::NegateFunction<GpuExec>, double, double>;
  static_assert(!Negate::hasInitialize);
  static_assert(!Negate::hasPoolInitialize);
}

// A scale a host routine accepts. A negative one fails a VELOX_USER_CHECK, and
// one past 38 reaches the VELOX_FAIL that ends a value-returning path, as in
// Velox's helpers.
int32_t acceptedScale(int32_t scale) {
  VELOX_USER_CHECK_GE(scale, 0, "Scale must not be negative: {}", scale);
  if (scale <= 38) {
    return scale;
  }
  VELOX_FAIL("Scale must not exceed 38: {}", scale);
}

// In host code, where initialize() runs, a failed check throws
// GpuHostFailureStop with its class for the caller of initialize() to catch,
// so nothing after it runs, as after the real macro's throw.
TEST(GpuFunctionSemanticsTest, aFailedCheckStopsHostCode) {
  const auto failureOf = [](int32_t scale) {
    try {
      acceptedScale(scale);
    } catch (const GpuHostFailureStop& failure) {
      return failure.kind;
    }
    return GpuErrorKind::kNone;
  };
  EXPECT_EQ(failureOf(2), GpuErrorKind::kNone);
  EXPECT_EQ(failureOf(-1), GpuErrorKind::kUserError);
  EXPECT_EQ(failureOf(39), GpuErrorKind::kRuntimeError);
}

// ---------------------------------------------------------------------------
// A check that fails
// ---------------------------------------------------------------------------

// An INT64 result read back to the host, with the class each row was declined
// with when the launch collected.
struct Int64Result {
  std::vector<int64_t> values;
  std::vector<uint8_t> isNull;
  std::vector<uint8_t> declined;
};

// Launches Adapter over INT64 columns without nulls and reads the result back.
// `collect` passes a zeroed per-row buffer for declined rows, as an operator
// does.
template <typename Adapter>
Int64Result launchOverInt64Columns(
    const std::vector<std::vector<int64_t>>& columns,
    bool collect) {
  rmm::cuda_stream stream;
  auto mr = cudf::get_current_device_resource_ref();
  const auto numRows = columns.front().size();

  std::vector<rmm::device_uvector<int64_t>> deviceColumns;
  std::vector<GpuArgView> arguments;
  for (const auto& column : columns) {
    deviceColumns.push_back(
        cudf::detail::make_device_uvector(column, stream, mr));
    arguments.push_back(
        GpuArgView{
            deviceColumns.back().data(), nullptr, 0, /*isConstant=*/false});
  }
  rmm::device_uvector<uint8_t> declined(collect ? numRows : 0, stream, mr);
  EXPECT_EQ(
      cudaMemsetAsync(declined.data(), 0, declined.size(), stream.value()),
      cudaSuccess);

  const auto result = Adapter::launch(
      arguments,
      GpuFunctionInstance{},
      static_cast<cudf::size_type>(numRows),
      cudf::data_type{cudf::type_id::INT64},
      collect ? declined.data() : nullptr,
      stream,
      mr);
  const auto isNull = cudf::is_null(result->view(), stream, mr);

  Int64Result got;
  got.values = cudf::detail::make_std_vector(
      cudf::device_span<const int64_t>{
          result->view().template data<int64_t>(), numRows},
      stream);
  got.isNull = cudf::detail::make_std_vector(
      cudf::device_span<const uint8_t>{isNull->view().data<uint8_t>(), numRows},
      stream);
  got.declined = cudf::detail::make_std_vector(
      cudf::device_span<const uint8_t>{declined.data(), declined.size()},
      stream);
  return got;
}

// An overflow inside checkedPlus reaches VELOX_ARITHMETIC_ERROR, a user error
// on the CPU, so a TRY may swallow it. On the device it declines the row as a
// user error and leaves it null; a clean row is not declined by its
// neighbour's failure.
TEST(GpuFunctionSemanticsTest, aFailedCheckIsRecordedPerRow) {
  using Holder = GpuUDFHolder<
      functions::CheckedPlusFunction<GpuExec>,
      int64_t,
      int64_t,
      int64_t>;
  using Adapter = GpuSimpleFunctionAdapter<Holder, int64_t, int64_t, int64_t>;
  constexpr int64_t kMax = std::numeric_limits<int64_t>::max();
  constexpr int64_t kMin = std::numeric_limits<int64_t>::min();
  const std::vector<int64_t> left{1, kMax, 3, kMin, kMax, -1};
  const std::vector<int64_t> right{2, 1, 4, -1, 0, -1};

  const auto got =
      launchOverInt64Columns<Adapter>({left, right}, /*collect=*/true);

  for (size_t i = 0; i < left.size(); ++i) {
    SCOPED_TRACE(fmt::format("row {}: {} + {}", i, left[i], right[i]));
    // The host's overflow test decides which rows must be declined.
    int64_t sum{};
    if (__builtin_add_overflow(left[i], right[i], &sum)) {
      EXPECT_EQ(
          got.declined[i], static_cast<uint8_t>(GpuErrorKind::kUserError));
      EXPECT_TRUE(got.isNull[i]);
    } else {
      EXPECT_EQ(got.declined[i], static_cast<uint8_t>(GpuErrorKind::kNone));
      EXPECT_FALSE(got.isNull[i]);
      EXPECT_EQ(got.values[i], sum);
    }
  }
}

// Seconds per unit, for unit 0 (a second) or 1 (a minute). Each failure ends a
// value-returning path, as in Velox's date and time helpers, which nvcc
// rejects under --diag-error=940 unless the failure does not return.
VELOX_GPU_COMPATIBLE int64_t secondsPerUnit(int64_t unit) {
  switch (unit) {
    case 0:
      return 1;
    case 1:
      return 60;
    case -1:
      VELOX_UNREACHABLE();
    default:
      VELOX_USER_FAIL("Unsupported unit: {}", unit);
  }
}

struct SecondsPerUnitFunction {
  VELOX_GPU_COMPATIBLE void call(int64_t& result, int64_t unit) {
    result = secondsPerUnit(unit);
  }
};

// An unconditional failure ends only its own thread: its row is declined with
// the failure's class and is null, the rows around it in every block keep
// their values, and later launches run normally.
TEST(GpuFunctionSemanticsTest, unconditionalFailureEndsOnlyItsRow) {
  using Holder = GpuUDFHolder<SecondsPerUnitFunction, int64_t, int64_t>;
  using Adapter = GpuSimpleFunctionAdapter<Holder, int64_t, int64_t>;
  constexpr auto kNone = static_cast<uint8_t>(GpuErrorKind::kNone);
  constexpr auto kUserError = static_cast<uint8_t>(GpuErrorKind::kUserError);
  constexpr auto kRuntimeError =
      static_cast<uint8_t>(GpuErrorKind::kRuntimeError);

  {
    // Spans several blocks, so each block records into its own rows.
    const std::vector<int64_t> cycle{0, 1, 7, -1};
    const std::vector<uint8_t> declinedCycle{
        kNone, kNone, kUserError, kRuntimeError};
    std::vector<int64_t> units;
    std::vector<uint8_t> expectedDeclined;
    for (int32_t i = 0; i < 1'000; ++i) {
      units.push_back(cycle[i % cycle.size()]);
      expectedDeclined.push_back(declinedCycle[i % cycle.size()]);
    }

    const auto got = launchOverInt64Columns<Adapter>({units}, /*collect=*/true);

    EXPECT_EQ(got.declined, expectedDeclined);
    for (size_t i = 0; i < units.size(); ++i) {
      SCOPED_TRACE(fmt::format("row {}: unit {}", i, units[i]));
      EXPECT_EQ(got.isNull[i], expectedDeclined[i] != kNone);
      if (expectedDeclined[i] == kNone) {
        EXPECT_EQ(got.values[i], units[i] == 0 ? 1 : 60);
      }
    }
  }

  {
    // Without a collector nothing raises the error, and the row is still null,
    // since the body produced no value for it.
    const auto got =
        launchOverInt64Columns<Adapter>({{7, 0}}, /*collect=*/false);
    EXPECT_THAT(got.isNull, testing::ElementsAre(1, 0));
    EXPECT_EQ(got.values[1], 1);
  }

  {
    const auto got =
        launchOverInt64Columns<Adapter>({{1, 0}}, /*collect=*/true);
    EXPECT_THAT(got.values, testing::ElementsAre(60, 1));
    EXPECT_THAT(got.isNull, testing::ElementsAre(0, 0));
    EXPECT_THAT(got.declined, testing::ElementsAre(kNone, kNone));
  }
}

// bit_count checks its width before counting that many bits of the one word
// that holds the number. A width outside 2..64 declines the row as a user
// error, as the CPU raises one, and leaves it null with or without a
// collector: nothing is counted past the failed check.
TEST(GpuFunctionSemanticsTest, bitCountStopsAtAFailedWidthCheck) {
  using Holder = GpuUDFHolder<
      functions::BitCountFunction<GpuExec>,
      int64_t,
      int64_t,
      int64_t>;
  using Adapter = GpuSimpleFunctionAdapter<Holder, int64_t, int64_t, int64_t>;
  constexpr auto kNone = static_cast<uint8_t>(GpuErrorKind::kNone);
  constexpr auto kUserError = static_cast<uint8_t>(GpuErrorKind::kUserError);
  const std::vector<int64_t> numbers{9, 9, 9, -1, 9, 9};
  const std::vector<int64_t> widths{8, 100, 64, 64, 1, 65};
  const std::vector<uint8_t> expectedDeclined{
      kNone, kUserError, kNone, kNone, kUserError, kUserError};
  const std::vector<int64_t> expectedCounts{2, 0, 2, 64, 0, 0};

  for (const bool collect : {true, false}) {
    SCOPED_TRACE(collect ? "collecting" : "not collecting");
    const auto got =
        launchOverInt64Columns<Adapter>({numbers, widths}, collect);
    if (collect) {
      EXPECT_EQ(got.declined, expectedDeclined);
    }
    for (size_t i = 0; i < numbers.size(); ++i) {
      SCOPED_TRACE(fmt::format("bit_count({}, {})", numbers[i], widths[i]));
      EXPECT_EQ(got.isNull[i], expectedDeclined[i] != kNone);
      if (expectedDeclined[i] == kNone) {
        EXPECT_EQ(got.values[i], expectedCounts[i]);
      }
    }
  }
}

} // namespace
} // namespace facebook::velox::cudf_velox::gpu_sfi
