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
#include <bit>
#include <cstdint>
#include <limits>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/functions/sparksql/SparkErrorCodes.h"
#include "velox/functions/sparksql/tests/SparkFunctionBaseTest.h"

namespace facebook::velox::functions::sparksql::test {
namespace {

class PmodTest : public SparkFunctionBaseTest {
 protected:
  void setAnsi(bool enabled) {
    queryCtx_->testingOverrideConfigUnsafe(
        {{SparkQueryConfig::qualify(SparkQueryConfig::kAnsiEnabled),
          enabled ? "true" : "false"}});
  }

  template <typename T>
  std::optional<T> pmod(std::optional<T> a, std::optional<T> n) {
    return evaluateOnce<T>("pmod(c0, c1)", a, n);
  };
};

TEST_F(PmodTest, int8) {
  EXPECT_EQ(1, pmod<int8_t>(1, 3));
  EXPECT_EQ(2, pmod<int8_t>(-1, 3));
  EXPECT_EQ(1, pmod<int8_t>(3, -2));
  EXPECT_EQ(-1, pmod<int8_t>(-1, -3));
  EXPECT_EQ(std::nullopt, pmod<int8_t>(1, 0));
  EXPECT_EQ(std::nullopt, pmod<int8_t>(std::nullopt, 3));
  EXPECT_EQ(INT8_MAX, pmod<int8_t>(INT8_MAX, INT8_MIN));
  EXPECT_EQ(INT8_MAX - 1, pmod<int8_t>(INT8_MIN, INT8_MAX));
  EXPECT_EQ(0, pmod<int8_t>(INT8_MIN, -1));
  EXPECT_EQ(-1, pmod<int8_t>(-1, INT8_MIN));

  setAnsi(true);
  VELOX_ASSERT_THROW(pmod<int8_t>(1, 0), "Division by zero");
}

TEST_F(PmodTest, int16) {
  EXPECT_EQ(0, pmod<int16_t>(23286, 3881));
  EXPECT_EQ(1026, pmod<int16_t>(-15892, 8459));
  EXPECT_EQ(127, pmod<int16_t>(7849, -297));
  EXPECT_EQ(-8, pmod<int16_t>(-1052, -12));
  EXPECT_EQ(INT16_MAX, pmod<int16_t>(INT16_MAX, INT16_MIN));
  EXPECT_EQ(INT16_MAX - 1, pmod<int16_t>(INT16_MIN, INT16_MAX));
  EXPECT_EQ(0, pmod<int16_t>(INT16_MIN, -1));
  EXPECT_EQ(-1, pmod<int16_t>(-1, INT16_MIN));

  setAnsi(true);
  VELOX_ASSERT_THROW(pmod<int16_t>(1, 0), "Division by zero");
}

TEST_F(PmodTest, int32) {
  EXPECT_EQ(2095, pmod<int32_t>(391819, 8292));
  EXPECT_EQ(8102, pmod<int32_t>(-16848948, 48163));
  EXPECT_EQ(726, pmod<int32_t>(2145613151, -925));
  EXPECT_EQ(-11, pmod<int32_t>(-15181535, -12));
  EXPECT_EQ(INT32_MAX, pmod<int32_t>(INT32_MAX, INT32_MIN));
  EXPECT_EQ(INT32_MAX - 1, pmod<int32_t>(INT32_MIN, INT32_MAX));
  EXPECT_EQ(0, pmod<int32_t>(INT32_MIN, -1));
  EXPECT_EQ(INT32_MAX, pmod<int32_t>(-1, INT32_MIN));

  setAnsi(true);
  EXPECT_EQ(INT32_MAX, pmod<int32_t>(-1, INT32_MIN));
  VELOX_ASSERT_THROW(pmod<int32_t>(1, 0), "Division by zero");
  EXPECT_EQ(std::nullopt, pmod<int32_t>(std::nullopt, 0));
}

TEST_F(PmodTest, int64) {
  EXPECT_EQ(0, pmod<int64_t>(4611791058295013614, 2147532562));
  EXPECT_EQ(10807, pmod<int64_t>(-3828032596, 48163));
  EXPECT_EQ(673, pmod<int64_t>(4293096798, -925));
  EXPECT_EQ(-5, pmod<int64_t>(-15181561541535, -23));
  EXPECT_EQ(INT64_MAX, pmod<int64_t>(INT64_MAX, INT64_MIN));
  EXPECT_EQ(INT64_MAX - 1, pmod<int64_t>(INT64_MIN, INT64_MAX));
  EXPECT_EQ(0, pmod<int64_t>(INT64_MIN, -1));
  EXPECT_EQ(INT64_MAX, pmod<int64_t>(-1, INT64_MIN));

  setAnsi(true);
  EXPECT_EQ(INT64_MAX, pmod<int64_t>(-1, INT64_MIN));
  VELOX_ASSERT_THROW(pmod<int64_t>(1, 0), "Division by zero");
}

TEST_F(PmodTest, float) {
  EXPECT_FLOAT_EQ(0.2, pmod<float>(0.5, 0.3).value());
  EXPECT_FLOAT_EQ(0.9, pmod<float>(-1.1, 2).value());
  EXPECT_EQ(std::nullopt, pmod<float>(2.14159, 0.0));
  EXPECT_FLOAT_EQ(0x1.99999p-4f, pmod<float>(0.7f, -0.3f).value());
  EXPECT_TRUE(std::signbit(pmod<float>(-0.0f, 3).value()));
  EXPECT_TRUE(std::signbit(pmod<float>(-6, -3).value()));
  EXPECT_FALSE(std::signbit(pmod<float>(6, -3).value()));
  EXPECT_EQ(0, pmod<float>(0, std::numeric_limits<float>::infinity()));
  EXPECT_TRUE(
      std::isnan(
          pmod<float>(-1, std::numeric_limits<float>::infinity()).value()));
  EXPECT_EQ(1, pmod<float>(1, -std::numeric_limits<float>::infinity()).value());

  setAnsi(true);
  VELOX_ASSERT_THROW(pmod<float>(1, -0.0f), "Division by zero");
}

TEST_F(PmodTest, double) {
  EXPECT_DOUBLE_EQ(0.2, pmod<double>(0.5, 0.3).value());
  EXPECT_DOUBLE_EQ(0.9, pmod<double>(-1.1, 2).value());
  EXPECT_EQ(std::nullopt, pmod<double>(2.14159, 0.0));
  EXPECT_DOUBLE_EQ(0.1, pmod<double>(0.7, -0.3).value());
  EXPECT_TRUE(std::signbit(pmod<double>(-0.0, 3).value()));
  EXPECT_TRUE(std::signbit(pmod<double>(-6, -3).value()));
  EXPECT_FALSE(std::signbit(pmod<double>(6, -3).value()));
  EXPECT_EQ(0, pmod<double>(0, std::numeric_limits<double>::infinity()));
  EXPECT_TRUE(
      std::isnan(
          pmod<double>(-1, std::numeric_limits<double>::infinity()).value()));
  EXPECT_EQ(
      1, pmod<double>(1, -std::numeric_limits<double>::infinity()).value());

  setAnsi(true);
  VELOX_ASSERT_THROW(pmod<double>(1, -0.0), "Division by zero");
}

class RemainderTest : public SparkFunctionBaseTest {
 protected:
  template <typename T>
  std::optional<T> remainder(std::optional<T> a, std::optional<T> n) {
    return evaluateOnce<T>("remainder(c0, c1)", a, n);
  };

  template <typename T>
  T remainderValue(std::optional<T> a, std::optional<T> n) {
    return remainder<T>(a, n).value();
  }
};

TEST_F(RemainderTest, int8) {
  EXPECT_EQ(1, remainder<int8_t>(1, 3));
  EXPECT_EQ(-1, remainder<int8_t>(-1, 3));
  EXPECT_EQ(1, remainder<int8_t>(3, -2));
  EXPECT_EQ(-1, remainder<int8_t>(-1, -3));
  EXPECT_EQ(std::nullopt, remainder<int8_t>(1, 0));
  EXPECT_EQ(std::nullopt, remainder<int8_t>(std::nullopt, 3));
  EXPECT_EQ(INT8_MAX, remainder<int8_t>(INT8_MAX, INT8_MIN));
  EXPECT_EQ(-1, remainder<int8_t>(INT8_MIN, INT8_MAX));
}

TEST_F(RemainderTest, int16) {
  EXPECT_EQ(0, remainder<int16_t>(23286, 3881));
  EXPECT_EQ(-7433, remainder<int16_t>(-15892, 8459));
  EXPECT_EQ(127, remainder<int16_t>(7849, -297));
  EXPECT_EQ(-8, remainder<int16_t>(-1052, -12));
  EXPECT_EQ(INT16_MAX, remainder<int16_t>(INT16_MAX, INT16_MIN));
  EXPECT_EQ(-1, remainder<int16_t>(INT16_MIN, INT16_MAX));
}

TEST_F(RemainderTest, int32) {
  EXPECT_EQ(2095, remainder<int32_t>(391819, 8292));
  EXPECT_EQ(-40061, remainder<int32_t>(-16848948, 48163));
  EXPECT_EQ(726, remainder<int32_t>(2145613151, -925));
  EXPECT_EQ(-11, remainder<int32_t>(-15181535, -12));
  EXPECT_EQ(INT32_MAX, remainder<int32_t>(INT32_MAX, INT32_MIN));
  EXPECT_EQ(-1, remainder<int32_t>(INT32_MIN, INT32_MAX));
  EXPECT_EQ(0, remainder<int32_t>(-15181535, -1));
  EXPECT_EQ(0, remainder<int32_t>(INT32_MIN, -1));
}

TEST_F(RemainderTest, int64) {
  EXPECT_EQ(0, remainder<int64_t>(4611791058295013614, 2147532562));
  EXPECT_EQ(-37356, remainder<int64_t>(-3828032596, 48163));
  EXPECT_EQ(673, remainder<int64_t>(4293096798, -925));
  EXPECT_EQ(-5, remainder<int64_t>(-15181561541535, -23));
  EXPECT_EQ(INT64_MAX, remainder<int64_t>(INT64_MAX, INT64_MIN));
  EXPECT_EQ(-1, remainder<int64_t>(INT64_MIN, INT64_MAX));
}

TEST_F(RemainderTest, double) {
  constexpr double kInf = std::numeric_limits<double>::infinity();
  constexpr double kNan = std::numeric_limits<double>::quiet_NaN();

  EXPECT_DOUBLE_EQ(0.0, remainderValue<double>(2.0, 1.0));
  EXPECT_DOUBLE_EQ(1.0, remainderValue<double>(5.0, 2.0));
  EXPECT_DOUBLE_EQ(-1.0, remainderValue<double>(-5.0, 2.0));
  EXPECT_DOUBLE_EQ(0.5, remainderValue<double>(1.5, 1.0));
  EXPECT_DOUBLE_EQ(0.0, remainderValue<double>(0.0, 1.0));
  EXPECT_DOUBLE_EQ(2.0, remainderValue<double>(2.0, kInf));

  EXPECT_EQ(std::nullopt, remainder<double>(2.0, 0.0));
  EXPECT_TRUE(std::isnan(remainderValue<double>(kNan, 1.0)));
  EXPECT_TRUE(std::isnan(remainderValue<double>(1.0, kNan)));
  EXPECT_TRUE(std::isnan(remainderValue<double>(kInf, 1.0)));
  EXPECT_TRUE(std::isnan(remainderValue<double>(-kInf, 1.0)));
  EXPECT_TRUE(std::isnan(remainderValue<double>(kInf, kInf)));
}

TEST_F(RemainderTest, float) {
  constexpr float kInf = std::numeric_limits<float>::infinity();
  constexpr float kNan = std::numeric_limits<float>::quiet_NaN();

  EXPECT_FLOAT_EQ(0.0f, remainderValue<float>(2.0f, 1.0f));
  EXPECT_FLOAT_EQ(1.0f, remainderValue<float>(5.0f, 2.0f));
  EXPECT_FLOAT_EQ(-1.0f, remainderValue<float>(-5.0f, 2.0f));
  EXPECT_FLOAT_EQ(0.5f, remainderValue<float>(1.5f, 1.0f));
  EXPECT_FLOAT_EQ(0.0f, remainderValue<float>(0.0f, 1.0f));
  EXPECT_FLOAT_EQ(2.0f, remainderValue<float>(2.0f, kInf));

  EXPECT_EQ(std::nullopt, remainder<float>(2.0f, 0.0f));
  EXPECT_TRUE(std::isnan(remainderValue<float>(kNan, 1.0f)));
  EXPECT_TRUE(std::isnan(remainderValue<float>(1.0f, kNan)));
  EXPECT_TRUE(std::isnan(remainderValue<float>(kInf, 1.0f)));
  EXPECT_TRUE(std::isnan(remainderValue<float>(-kInf, 1.0f)));
  EXPECT_TRUE(std::isnan(remainderValue<float>(kInf, kInf)));
}

TEST_F(RemainderTest, divisionByZeroAnsi) {
  // Test remainder with ANSI off (default behavior): division by zero
  // returns NULL.
  queryCtx_->testingOverrideConfigUnsafe(
      {{SparkQueryConfig::qualify(SparkQueryConfig::kAnsiEnabled), "false"}});

  EXPECT_EQ(std::nullopt, remainder<int8_t>(1, 0));
  EXPECT_EQ(std::nullopt, remainder<int16_t>(1, 0));
  EXPECT_EQ(std::nullopt, remainder<int32_t>(1, 0));
  EXPECT_EQ(std::nullopt, remainder<int64_t>(10, 0));
  EXPECT_EQ(std::nullopt, remainder<float>(1.0f, 0.0f));
  EXPECT_EQ(std::nullopt, remainder<double>(1.0, 0.0));

  // Test remainder with ANSI on: division by zero throws.
  queryCtx_->testingOverrideConfigUnsafe(
      {{SparkQueryConfig::qualify(SparkQueryConfig::kAnsiEnabled), "true"}});

  VELOX_ASSERT_THROW(remainder<int8_t>(1, 0), "Division by zero");
  VELOX_ASSERT_THROW(remainder<int16_t>(1, 0), "Division by zero");
  VELOX_ASSERT_THROW(remainder<int32_t>(1, 0), "Division by zero");
  VELOX_ASSERT_THROW(remainder<int64_t>(10, 0), "Division by zero");
  VELOX_ASSERT_THROW(remainder<float>(1.0f, 0.0f), "Division by zero");
  VELOX_ASSERT_THROW(remainder<double>(1.0, 0.0), "Division by zero");
}

class ArithmeticTest : public SparkFunctionBaseTest {
 protected:
  template <typename T>
  std::optional<T> unaryminus(std::optional<T> arg) {
    return evaluateOnce<T>("unaryminus(c0)", arg);
  }

  std::optional<double> divide(
      std::optional<double> numerator,
      std::optional<double> denominator) {
    return evaluateOnce<double>("divide(c0, c1)", numerator, denominator);
  }

  template <typename T>
  std::optional<int64_t> div(
      std::optional<T> numerator,
      std::optional<T> denominator) {
    return evaluateOnce<int64_t>("div(c0, c1)", numerator, denominator);
  }

  template <typename T>
  std::optional<T> checkedAdd(
      const std::optional<T> a,
      const std::optional<T> b) {
    return evaluateOnce<T>("checked_add(c0, c1)", a, b);
  }

  template <typename T>
  std::optional<T> checkedDivide(
      const std::optional<T> a,
      const std::optional<T> b) {
    return evaluateOnce<T>("checked_divide(c0, c1)", a, b);
  }

  template <typename T>
  std::optional<T> checkedMultiply(
      const std::optional<T> a,
      const std::optional<T> b) {
    return evaluateOnce<T>("checked_multiply(c0, c1)", a, b);
  }

  template <typename T>
  std::optional<T> checkedSubtract(
      const std::optional<T> a,
      const std::optional<T> b) {
    return evaluateOnce<T>("checked_subtract(c0, c1)", a, b);
  }

  template <typename T>
  std::optional<T> tryArithmetic(
      const std::string& func,
      const std::optional<T> a,
      const std::optional<T> b) {
    return evaluateOnce<T>(fmt::format("{}(c0, c1)", func), a, b);
  }

  template <typename T>
  std::optional<int64_t> checkedDiv(
      std::optional<T> numerator,
      std::optional<T> denominator) {
    return evaluateOnce<int64_t>("checked_div(c0, c1)", numerator, denominator);
  }

  template <typename T>
  std::optional<T> abs(const std::optional<T> input) {
    return evaluateOnce<T>("abs(c0)", input);
  }

  template <typename T>
  void assertErrorForCheckedArithmetic(
      const std::string& func,
      const std::optional<T> a,
      const std::optional<T> b,
      const std::string& errorMessage,
      std::string_view errorCode = error_code::kInvalidArgument.c_str()) {
    auto res = evaluateOnce<T>(fmt::format("try({}(c0, c1))", func), a, b);
    ASSERT_TRUE(!res.has_value());
    VELOX_ASSERT_USER_THROW_CODE(
        evaluateOnce<T>(fmt::format("{}(c0, c1)", func), a, b),
        errorCode,
        errorMessage);
  }

  template <typename T>
  void assertErrorForCheckedAdd(
      const std::optional<T> a,
      const std::optional<T> b,
      const std::string& errorMessage) {
    assertErrorForCheckedArithmetic("checked_add", a, b, errorMessage);
  }

  template <typename T>
  void assertErrorForCheckedDivide(
      const std::optional<T> a,
      const std::optional<T> b,
      const std::string& errorMessage,
      std::string_view errorCode = error_code::kInvalidArgument.c_str()) {
    assertErrorForCheckedArithmetic(
        "checked_divide", a, b, errorMessage, errorCode);
  }

  template <typename T>
  void assertErrorForCheckedMultiply(
      const std::optional<T> a,
      const std::optional<T> b,
      const std::string& errorMessage) {
    assertErrorForCheckedArithmetic("checked_multiply", a, b, errorMessage);
  }

  template <typename T>
  void assertErrorForCheckedSubtract(
      const std::optional<T> a,
      const std::optional<T> b,
      const std::string& errorMessage) {
    assertErrorForCheckedArithmetic("checked_subtract", a, b, errorMessage);
  }

  template <typename T>
  void assertErrorForCheckedDiv(
      const std::optional<T> a,
      const std::optional<T> b,
      const std::string& errorMessage) {
    assertErrorForCheckedArithmetic("checked_div", a, b, errorMessage);
  }

  static constexpr float kNan = std::numeric_limits<float>::quiet_NaN();
  static constexpr double kNanDouble = std::numeric_limits<double>::quiet_NaN();
  static constexpr float kInf = std::numeric_limits<float>::infinity();
  static constexpr double kInfDouble = std::numeric_limits<double>::infinity();
};

TEST_F(ArithmeticTest, unaryMinus) {
  EXPECT_EQ(unaryminus<int8_t>(1), -1);
  EXPECT_EQ(unaryminus<int16_t>(2), -2);
  EXPECT_EQ(unaryminus<int32_t>(3), -3);
  EXPECT_EQ(unaryminus<int64_t>(4), -4);
  EXPECT_EQ(unaryminus<float>(5), -5);
  EXPECT_EQ(unaryminus<double>(6), -6);
}

TEST_F(ArithmeticTest, unaryMinusFloatEdgeCases) {
  EXPECT_EQ(unaryminus<float>(-kInf), kInf);
  EXPECT_TRUE(std::isnan(unaryminus<float>(kNan).value_or(0)));
  EXPECT_EQ(unaryminus<double>(-kInf), kInf);
  EXPECT_TRUE(std::isnan(unaryminus<double>(kNan).value_or(0)));
}

TEST_F(ArithmeticTest, unaryMinusAnsi) {
  // Test unaryminus with ANSI off: negating MIN_VALUE returns MIN_VALUE.
  queryCtx_->testingOverrideConfigUnsafe(
      {{SparkQueryConfig::qualify(SparkQueryConfig::kAnsiEnabled), "false"}});

  EXPECT_EQ(unaryminus<int8_t>(INT8_MIN), INT8_MIN);
  EXPECT_EQ(unaryminus<int16_t>(INT16_MIN), INT16_MIN);
  EXPECT_EQ(unaryminus<int32_t>(INT32_MIN), INT32_MIN);
  EXPECT_EQ(unaryminus<int64_t>(INT64_MIN), INT64_MIN);

  // Test unaryminus with ANSI on: negating MIN_VALUE throws.
  queryCtx_->testingOverrideConfigUnsafe(
      {{SparkQueryConfig::qualify(SparkQueryConfig::kAnsiEnabled), "true"}});

  VELOX_ASSERT_THROW(unaryminus<int8_t>(INT8_MIN), "Arithmetic overflow");
  VELOX_ASSERT_THROW(unaryminus<int16_t>(INT16_MIN), "Arithmetic overflow");
  VELOX_ASSERT_THROW(unaryminus<int32_t>(INT32_MIN), "Arithmetic overflow");
  VELOX_ASSERT_THROW(unaryminus<int64_t>(INT64_MIN), "Arithmetic overflow");
}

TEST_F(ArithmeticTest, divide) {
  // Null cases.
  EXPECT_EQ(divide(std::nullopt, std::nullopt), std::nullopt);
  EXPECT_EQ(divide(std::nullopt, 1), std::nullopt);
  EXPECT_EQ(divide(1, std::nullopt), std::nullopt);
  // Division by zero is always null.
  EXPECT_EQ(divide(1, 0), std::nullopt);
  EXPECT_EQ(divide(0, 0), std::nullopt);
  EXPECT_EQ(divide(kNan, 0), std::nullopt);
  EXPECT_EQ(divide(kInf, 0), std::nullopt);
  EXPECT_EQ(divide(-kInf, 0), std::nullopt);
  // Division by NaN is always NaN.
  EXPECT_TRUE(std::isnan(divide(1, kNan).value_or(0)));
  EXPECT_TRUE(std::isnan(divide(0, kNan).value_or(0)));
  EXPECT_TRUE(std::isnan(divide(kNan, kNan).value_or(0)));
  EXPECT_TRUE(std::isnan(divide(kInf, kNan).value_or(0)));
  EXPECT_TRUE(std::isnan(divide(-kInf, kNan).value_or(0)));
  // Division by infinity is zero except when dividing infinity, when it is
  // NaN.
  EXPECT_EQ(divide(std::numeric_limits<double>::max(), kInf), 0);
  EXPECT_EQ(divide(0, kInf), 0);
  EXPECT_EQ(divide(0, -kInf), 0); // Actually -0, but it should compare equal.
  EXPECT_TRUE(std::isnan(divide(kInf, kInf).value_or(0)));
  EXPECT_TRUE(std::isnan(divide(-kInf, kInf).value_or(0)));
  EXPECT_TRUE(std::isnan(divide(kInf, -kInf).value_or(0)));
}

TEST_F(ArithmeticTest, div) {
  // Division by zero is always null.
  EXPECT_EQ(div<int64_t>(1, 0), std::nullopt);
  EXPECT_EQ(div<int64_t>(0, 0), std::nullopt);
  EXPECT_EQ(div<int64_t>(INT64_MIN, 0), std::nullopt);

  EXPECT_EQ(div<int64_t>(INT64_MIN, -1), INT64_MIN);
  EXPECT_EQ(div<int32_t>(INT32_MIN, -1), 2147483648);

  EXPECT_EQ(div<int8_t>(INT8_MAX, INT8_MIN), 0);
  EXPECT_EQ(div<int16_t>(INT16_MIN, INT16_MAX), -1);
  EXPECT_EQ(div<int32_t>(INT32_MAX, INT32_MIN), 0);
  EXPECT_EQ(div<int64_t>(INT64_MIN, INT64_MAX), -1);

  EXPECT_EQ(div<int64_t>(2, 3), 0);
  EXPECT_EQ(div<int64_t>(3, 2), 1);
}

TEST_F(ArithmeticTest, acosh) {
  const auto acosh = [&](std::optional<double> a) {
    return evaluateOnce<double>("acosh(c0)", a);
  };

  EXPECT_EQ(acosh(1), 0);
  EXPECT_TRUE(std::isnan(acosh(0).value_or(0)));
  EXPECT_EQ(acosh(kInf), kInf);
  EXPECT_EQ(acosh(std::nullopt), std::nullopt);
  EXPECT_TRUE(std::isnan(acosh(kNan).value_or(0)));
}

TEST_F(ArithmeticTest, asinh) {
  const auto asinh = [&](std::optional<double> a) {
    return evaluateOnce<double>("asinh(c0)", a);
  };

  EXPECT_EQ(asinh(0), 0);
  EXPECT_EQ(asinh(kInf), kInf);
  EXPECT_EQ(asinh(-kInf), -kInf);
  EXPECT_EQ(asinh(std::nullopt), std::nullopt);
  EXPECT_TRUE(std::isnan(asinh(kNan).value_or(0)));
}

TEST_F(ArithmeticTest, atanh) {
  const auto atanh = [&](std::optional<double> a) {
    return evaluateOnce<double>("atanh(c0)", a);
  };

  EXPECT_EQ(atanh(0), 0);
  EXPECT_EQ(atanh(1), kInf);
  EXPECT_EQ(atanh(-1), -kInf);
  EXPECT_TRUE(std::isnan(atanh(1.1).value_or(0)));
  EXPECT_TRUE(std::isnan(atanh(-1.1).value_or(0)));
  EXPECT_EQ(atanh(std::nullopt), std::nullopt);
  EXPECT_TRUE(std::isnan(atanh(kNan).value_or(0)));
}

TEST_F(ArithmeticTest, sec) {
  const auto sec = [&](std::optional<double> a) {
    return evaluateOnce<double>("sec(c0)", a);
  };

  EXPECT_EQ(sec(0), 1);
  EXPECT_EQ(sec(std::nullopt), std::nullopt);
  EXPECT_TRUE(std::isnan(sec(kNan).value_or(0)));
}

TEST_F(ArithmeticTest, csc) {
  const auto csc = [&](std::optional<double> a) {
    return evaluateOnce<double>("csc(c0)", a);
  };

  EXPECT_EQ(csc(0), kInf);
  EXPECT_EQ(csc(std::nullopt), std::nullopt);
  EXPECT_TRUE(std::isnan(csc(kNan).value_or(0)));
}

TEST_F(ArithmeticTest, cosh) {
  const auto cosh = [&](std::optional<double> a) {
    return evaluateOnce<double>("cosh(c0)", a);
  };

  EXPECT_EQ(cosh(0), 1);
  EXPECT_EQ(cosh(kInf), kInf);
  EXPECT_EQ(cosh(-kInf), kInf);
  EXPECT_EQ(cosh(std::nullopt), std::nullopt);
  EXPECT_TRUE(std::isnan(cosh(kNan).value_or(0)));
}

TEST_F(ArithmeticTest, rint) {
  const auto rint = [&](double a) {
    return evaluateOnce<double>("rint(c0)", std::optional(a)).value();
  };

  EXPECT_EQ(rint(2.3), 2.0);
  EXPECT_EQ(rint(3.8), 4.0);
  EXPECT_EQ(rint(-2.3), -2.0);
  EXPECT_EQ(rint(-3.8), -4.0);

  EXPECT_EQ(rint(2.5), 2.0);

  EXPECT_TRUE(std::isnan(rint(kNanDouble)));
  EXPECT_EQ(rint(kInfDouble), kInfDouble);
  EXPECT_EQ(rint(-kInfDouble), -kInfDouble);
  EXPECT_EQ(rint(0.0), 0.0);
  EXPECT_EQ(rint(-0.0), -0.0);

  EXPECT_EQ(rint(std::nextafter(1.0, 0.0)), 1.0);
  EXPECT_EQ(rint(std::nextafter(1.0, 2.0)), 1.0);
  EXPECT_EQ(rint(std::nextafter(1e+16, kInfDouble)), 1e+16 + 2);
}

TEST_F(ArithmeticTest, unhex) {
  const auto unhex = [&](std::optional<std::string> a) {
    return evaluateOnce<std::string>("unhex(c0)", a);
  };

  EXPECT_EQ(unhex("737472696E67"), "string");
  EXPECT_EQ(unhex(""), "");
  EXPECT_EQ(unhex("23"), "#");
  EXPECT_EQ(unhex("123"), "\x01#");
  EXPECT_EQ(unhex("b23"), "\x0B#");
  EXPECT_EQ(unhex("b2323"), "\x0B##");
  EXPECT_EQ(unhex("F"), "\x0F");
  EXPECT_EQ(unhex("ff"), "\xFF");
  EXPECT_EQ(unhex("G"), std::nullopt);
  EXPECT_EQ(unhex("GG"), std::nullopt);
  EXPECT_EQ(unhex("G23"), std::nullopt);
  EXPECT_EQ(unhex("E4B889E9878DE79A84"), "\u4E09\u91CD\u7684");
}

class CeilFloorTest : public SparkFunctionBaseTest {
 protected:
  template <typename T>
  std::optional<int64_t> ceil(std::optional<T> a) {
    return evaluateOnce<int64_t>("ceil(c0)", a);
  }
  template <typename T>
  std::optional<int64_t> floor(std::optional<T> a) {
    return evaluateOnce<int64_t>("floor(c0)", a);
  }
};

TEST_F(CeilFloorTest, limits) {
  EXPECT_EQ(1, ceil<int64_t>(1));
  EXPECT_EQ(-1, ceil<int64_t>(-1));
  EXPECT_EQ(3, ceil<double>(2.878));
  EXPECT_EQ(2, floor<double>(2.878));
  EXPECT_EQ(1, floor<double>(1.5678));
  EXPECT_EQ(
      std::numeric_limits<int64_t>::max(),
      floor<int64_t>(std::numeric_limits<int64_t>::max()));
  EXPECT_EQ(
      std::numeric_limits<int64_t>::min(),
      floor<int64_t>(std::numeric_limits<int64_t>::min()));

  // Very large double values are truncated to int64_t::max/min.
  EXPECT_EQ(
      std::numeric_limits<int64_t>::max(),
      ceil<double>(std::numeric_limits<double>::infinity()));
  EXPECT_EQ(
      std::numeric_limits<int64_t>::max(),
      floor<double>(std::numeric_limits<double>::infinity()));

  EXPECT_EQ(
      std::numeric_limits<int64_t>::min(),
      ceil<double>(-std::numeric_limits<double>::infinity()));
  EXPECT_EQ(
      std::numeric_limits<int64_t>::min(),
      floor<double>(-std::numeric_limits<double>::infinity()));

  // NaN maps to 0 (matches Spark's math.ceil(NaN).toLong behavior).
  EXPECT_EQ(0, ceil<double>(std::numeric_limits<double>::quiet_NaN()));
  EXPECT_EQ(0, floor<double>(std::numeric_limits<double>::quiet_NaN()));

  // Null propagation.
  EXPECT_EQ(std::nullopt, ceil<double>(std::nullopt));
  EXPECT_EQ(std::nullopt, ceil<int64_t>(std::nullopt));
  EXPECT_EQ(std::nullopt, floor<double>(std::nullopt));
  EXPECT_EQ(std::nullopt, floor<int64_t>(std::nullopt));
}

TEST_F(CeilFloorTest, ansiOverflow) {
  queryCtx_->testingOverrideConfigUnsafe(
      {{SparkQueryConfig::qualify(SparkQueryConfig::kAnsiEnabled), "true"}});
  constexpr auto kInt64Max = std::numeric_limits<int64_t>::max();
  constexpr auto kInt64Min = std::numeric_limits<int64_t>::min();
  constexpr auto kInfinity = std::numeric_limits<double>::infinity();

  // Values in the BIGINT range are unchanged.
  EXPECT_EQ(3, ceil<double>(2.878));
  EXPECT_EQ(2, floor<double>(2.878));
  EXPECT_EQ(-2, ceil<double>(-2.878));
  EXPECT_EQ(-3, floor<double>(-2.878));
  EXPECT_EQ(kInt64Min, floor<double>(-9223372036854775808.0));
  EXPECT_EQ(kInt64Min, ceil<double>(-9223372036854775808.0));
  EXPECT_EQ(std::nullopt, ceil<double>(std::nullopt));
  EXPECT_EQ(std::nullopt, floor<double>(std::nullopt));

  // BIGINT input cannot overflow.
  EXPECT_EQ(kInt64Max, ceil<int64_t>(kInt64Max));
  EXPECT_EQ(kInt64Min, floor<int64_t>(kInt64Min));

  // NaN is not an overflow in Spark: it maps to 0.
  EXPECT_EQ(0, ceil<double>(std::numeric_limits<double>::quiet_NaN()));
  EXPECT_EQ(0, floor<double>(std::numeric_limits<double>::quiet_NaN()));

  // Values outside the BIGINT range throw instead of saturating.
  VELOX_ASSERT_USER_THROW(
      ceil<double>(1e30), "Arithmetic overflow: ceil(1e+30)");
  VELOX_ASSERT_USER_THROW(
      floor<double>(1e30), "Arithmetic overflow: floor(1e+30)");
  VELOX_ASSERT_USER_THROW(
      ceil<double>(-1e30), "Arithmetic overflow: ceil(-1e+30)");
  VELOX_ASSERT_USER_THROW(
      floor<double>(-1e30), "Arithmetic overflow: floor(-1e+30)");
  VELOX_ASSERT_USER_THROW(
      ceil<double>(kInfinity), "Arithmetic overflow: ceil(inf)");
  VELOX_ASSERT_USER_THROW(
      floor<double>(-kInfinity), "Arithmetic overflow: floor(-inf)");
  // 2^63 is the smallest double above the BIGINT range, like Spark's
  // `value >= Long.MaxValue.toDouble`.
  VELOX_ASSERT_USER_THROW(
      ceil<double>(9223372036854775808.0),
      "Arithmetic overflow: ceil(9.223372036854776e+18)");
  VELOX_ASSERT_USER_THROW(
      floor<double>(9223372036854775808.0),
      "Arithmetic overflow: floor(9.223372036854776e+18)");

  // try() turns the error into NULL.
  EXPECT_EQ(
      std::nullopt,
      evaluateOnce<int64_t>("try(ceil(c0))", std::optional<double>(1e30)));
  EXPECT_EQ(
      std::nullopt,
      evaluateOnce<int64_t>("try(floor(c0))", std::optional<double>(-1e30)));
}

TEST_F(ArithmeticTest, sinh) {
  const auto sinh = [&](std::optional<double> a) {
    return evaluateOnce<double>("sinh(c0)", a);
  };

  EXPECT_EQ(sinh(0), 0);
  EXPECT_EQ(sinh(kInf), kInf);
  EXPECT_EQ(sinh(-kInf), -kInf);
  EXPECT_EQ(sinh(std::nullopt), std::nullopt);
  EXPECT_TRUE(std::isnan(sinh(kNan).value_or(0)));
}

TEST_F(ArithmeticTest, sin) {
  const auto sin = [&](std::optional<double> a) {
    return evaluateOnce<double>("sin(c0)", a);
  };

  EXPECT_EQ(sin(0), 0);
  EXPECT_EQ(sin(std::nullopt), std::nullopt);
  EXPECT_TRUE(std::isnan(sin(kInf).value_or(0)));
  EXPECT_TRUE(std::isnan(sin(-kInf).value_or(0)));
  EXPECT_TRUE(std::isnan(sin(kNan).value_or(0)));
}

TEST_F(ArithmeticTest, tan) {
  const auto tan = [&](std::optional<double> a) {
    return evaluateOnce<double>("tan(c0)", a);
  };

  EXPECT_EQ(tan(0), 0);
  EXPECT_EQ(tan(std::nullopt), std::nullopt);
  EXPECT_TRUE(std::isnan(tan(kInf).value_or(0)));
  EXPECT_TRUE(std::isnan(tan(-kInf).value_or(0)));
  EXPECT_TRUE(std::isnan(tan(kNan).value_or(0)));
}

TEST_F(ArithmeticTest, tanh) {
  const auto tanh = [&](std::optional<double> a) {
    return evaluateOnce<double>("tanh(c0)", a);
  };

  EXPECT_EQ(tanh(0), 0);
  EXPECT_EQ(tanh(kInf), 1);
  EXPECT_EQ(tanh(-kInf), -1);
  EXPECT_EQ(tanh(std::nullopt), std::nullopt);
  EXPECT_TRUE(std::isnan(tanh(kNan).value_or(0)));
}

TEST_F(ArithmeticTest, radians) {
  const auto radians = [&](std::optional<double> a) {
    return evaluateOnce<double>("radians(c0)", a);
  };

  EXPECT_EQ(radians(0), 0);
  EXPECT_DOUBLE_EQ(radians(180).value(), M_PI);
  EXPECT_DOUBLE_EQ(radians(-180).value(), -M_PI);
  EXPECT_DOUBLE_EQ(radians(360).value(), 2 * M_PI);
  EXPECT_EQ(radians(kInf), kInf);
  EXPECT_EQ(radians(-kInf), -kInf);
  EXPECT_EQ(radians(std::nullopt), std::nullopt);
  EXPECT_TRUE(std::isnan(radians(kNan).value_or(0)));
}

TEST_F(ArithmeticTest, log1p) {
  const double kE = std::exp(1);

  static const auto log1p = [&](std::optional<double> a) {
    return evaluateOnce<double>("log1p(c0)", a);
  };

  EXPECT_EQ(log1p(0), 0);
  EXPECT_EQ(log1p(kE - 1), 1);
  EXPECT_EQ(log1p(kInf), kInf);
  EXPECT_TRUE(std::isnan(log1p(kNan).value_or(0)));
}

TEST_F(ArithmeticTest, expm1) {
  static const auto expm1 = [&](std::optional<double> a) {
    return evaluateOnce<double>("expm1(c0)", a);
  };

  const double kE = std::exp(1);

  // If the argument is NaN, the result is NaN.
  // If the argument is positive infinity, then the result is positive infinity.
  // If the argument is negative infinity, then the result is -1.0.
  // If the argument is zero, then the result is a zero with the same sign as
  // the argument.
  EXPECT_TRUE(std::isnan(expm1(kNan).value_or(0)));
  EXPECT_EQ(expm1(kInf), kInf);
  EXPECT_EQ(expm1(-kInf), -1);
  EXPECT_EQ(expm1(0), 0);
  EXPECT_EQ(expm1(1), kE - 1);
  // As this is only for high accuracy of little number, we use a little number
  // 1e-12 which can give the difference. If you use std::exp(x) - 1, the value
  // may be 1.000009e-12, while the true value should be
  // below 1.000000000000005e-12.
  EXPECT_LT(expm1(1e-12), 1.00009e-12);
}

class BinTest : public SparkFunctionBaseTest {
 protected:
  std::optional<std::string> bin(std::optional<std::int64_t> arg) {
    return evaluateOnce<std::string>("bin(c0)", arg);
  }
};

TEST_F(BinTest, bin) {
  EXPECT_EQ(bin(std::nullopt), std::nullopt);
  EXPECT_EQ(bin(13), "1101");
  EXPECT_EQ(
      bin(-13),
      "1111111111111111111111111111111111111111111111111111111111110011");
  EXPECT_EQ(
      bin(std::numeric_limits<int64_t>::max()),
      "111111111111111111111111111111111111111111111111111111111111111");
  EXPECT_EQ(bin(0), "0");
  auto result = evaluateOnce<std::string, int64_t>(
      "bin(row_constructor(c0).c1)", std::make_optional(13L));
  EXPECT_EQ(result, "1101");
}

TEST_F(ArithmeticTest, hypot) {
  const auto hypot = [&](std::optional<double> a, std::optional<double> b) {
    return evaluateOnce<double>("hypot(c0, c1)", a, b);
  };

  EXPECT_EQ(hypot(3, 4), 5);
  EXPECT_EQ(hypot(-3, -4), 5);
  EXPECT_EQ(hypot(3.0, -4.0), 5.0);
  EXPECT_DOUBLE_EQ(5.70087712549569, hypot(3.5, 4.5).value());
  EXPECT_DOUBLE_EQ(5.70087712549569, hypot(3.5, -4.5).value());
}

TEST_F(ArithmeticTest, cot) {
  const auto cot = [&](std::optional<double> a) {
    return evaluateOnce<double>("cot(c0)", a);
  };

  EXPECT_EQ(cot(0), kInf);
  EXPECT_TRUE(std::isnan(cot(kNan).value_or(0)));
  EXPECT_EQ(cot(1), 1 / std::tan(1));
  EXPECT_EQ(cot(-1), 1 / std::tan(-1));
  EXPECT_EQ(cot(0), 1 / std::tan(0));
}

TEST_F(ArithmeticTest, atan2) {
  const auto atan2 = [&](std::optional<double> y, std::optional<double> x) {
    return evaluateOnce<double>("atan2(c0, c1)", y, x);
  };

  EXPECT_EQ(atan2(0.0, 0.0), 0.0);
  EXPECT_EQ(atan2(-0.0, -0.0), 0.0);
  EXPECT_EQ(atan2(0.0, -0.0), 0.0);
  EXPECT_EQ(atan2(-0.0, 0.0), 0.0);
  EXPECT_EQ(atan2(-1.0, 1.0), std::atan2(-1.0, 1.0));
  EXPECT_EQ(atan2(1.0, 1.0), std::atan2(1.0, 1.0));
  EXPECT_EQ(atan2(1.0, -1.0), std::atan2(1.0, -1.0));
  EXPECT_EQ(atan2(-1.0, -1.0), std::atan2(-1.0, -1.0));
}

TEST_F(ArithmeticTest, isNanFloat) {
  const auto isNan = [&](std::optional<float> a) {
    return evaluateOnce<bool>("isnan(c0)", a);
  };

  EXPECT_EQ(false, isNan(0.0f));
  EXPECT_EQ(true, isNan(kNan));
  EXPECT_EQ(true, isNan(0.0f / 0.0f));
  EXPECT_EQ(false, isNan(std::nullopt));
}

TEST_F(ArithmeticTest, isNanDouble) {
  const auto isNan = [&](std::optional<double> a) {
    return evaluateOnce<bool>("isnan(c0)", a);
  };

  EXPECT_EQ(false, isNan(0.0));
  EXPECT_EQ(true, isNan(kNanDouble));
  EXPECT_EQ(true, isNan(0.0 / 0.0));
  EXPECT_EQ(false, isNan(std::nullopt));
}

TEST_F(ArithmeticTest, normalizeNaNAndZero) {
  const auto testNormalize = [&]<typename T, typename TBits>(
                                 T input, TBits expectedBits) {
    SCOPED_TRACE(fmt::format("input bits: {:#x}", std::bit_cast<TBits>(input)));
    const auto result =
        evaluateOnce<T>("normalize_nan_and_zero(c0)", std::optional<T>(input));
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(expectedBits, std::bit_cast<TBits>(result.value()));
  };

  // Cases shared by REAL and DOUBLE. 'canonicalNaN' is the bit pattern of
  // Java's Float.NaN or Double.NaN.
  const auto testSharedCases = [&]<typename T, typename TBits>(
                                   T /*type*/, TBits canonicalNaN) {
    using Limits = std::numeric_limits<T>;
    const auto bits = [](T value) { return std::bit_cast<TBits>(value); };
    testNormalize(T(-0.0), TBits{0});
    testNormalize(T(0.0), TBits{0});
    testNormalize(T(1.5), bits(T(1.5)));
    testNormalize(T(-1.5), bits(T(-1.5)));
    testNormalize(Limits::infinity(), bits(Limits::infinity()));
    testNormalize(-Limits::infinity(), bits(-Limits::infinity()));
    testNormalize(Limits::denorm_min(), bits(Limits::denorm_min()));
    testNormalize(Limits::quiet_NaN(), canonicalNaN);
    testNormalize(-Limits::quiet_NaN(), canonicalNaN);
    EXPECT_EQ(
        std::nullopt,
        evaluateOnce<T>("normalize_nan_and_zero(c0)", std::optional<T>()));
  };

  constexpr uint64_t kDoubleNaN = 0x7ff8000000000000;
  constexpr uint32_t kFloatNaN = 0x7fc00000;
  testSharedCases(double{}, kDoubleNaN);
  testSharedCases(float{}, kFloatNaN);

  // Signaling and payload NaNs.
  testNormalize(
      std::bit_cast<double>(uint64_t{0x7ff0000000000001}), kDoubleNaN);
  testNormalize(
      std::bit_cast<double>(uint64_t{0xfff8dead0000beef}), kDoubleNaN);
  testNormalize(std::bit_cast<float>(uint32_t{0x7f800001}), kFloatNaN);
  testNormalize(std::bit_cast<float>(uint32_t{0xffc0beef}), kFloatNaN);
}

TEST_F(ArithmeticTest, hexWithBigint) {
  const auto toHex = [&](std::optional<int64_t> value) {
    return evaluateOnce<std::string>("hex(c0)", value);
  };
  EXPECT_EQ("11", toHex(17));
  EXPECT_EQ("FFFFFFFFFFFFFFEF", toHex(-17));
  EXPECT_EQ("0", toHex(0));
  EXPECT_EQ("FFFFFFFFFFFFFFFF", toHex(-1));
  EXPECT_EQ("7FFFFFFFFFFFFFFF", toHex(INT64_MAX));
  EXPECT_EQ("8000000000000000", toHex(INT64_MIN));
}

TEST_F(ArithmeticTest, hexWithVarbinaryAndVarchar) {
  const auto toHex = [&](std::optional<std::string> value) {
    auto varbinaryResult =
        evaluateOnce<std::string>("hex(cast(c0 as varbinary))", value);
    auto varcharResult = evaluateOnce<std::string>("hex(c0)", value);

    EXPECT_TRUE(varbinaryResult.has_value());
    EXPECT_TRUE(varcharResult.has_value());
    EXPECT_EQ(varbinaryResult.value(), varcharResult.value());

    return varcharResult.value();
  };
  ASSERT_EQ(toHex(""), "");
  ASSERT_EQ(toHex("Spark SQL"), "537061726B2053514C");
  ASSERT_EQ(toHex("Spark\x65\x21SQL"), "537061726B652153514C");
  ASSERT_EQ(toHex("Spark\u6570\u636ESQL"), "537061726BE695B0E68DAE53514C");
}

TEST_F(ArithmeticTest, widthBucket) {
  constexpr int64_t kMaxInt64 = std::numeric_limits<int64_t>::max();
  constexpr int64_t kMinInt64 = std::numeric_limits<int64_t>::min();

  const auto widthBucket = [&](std::optional<double> value,
                               std::optional<double> min,
                               std::optional<double> max,
                               std::optional<int64_t> numBucket) {
    return evaluateOnce<int64_t>(
        "width_bucket(c0, c1, c2, c3)", value, min, max, numBucket);
  };

  // min < max
  EXPECT_EQ(3, widthBucket(3.14, 0, 4, 3));
  EXPECT_EQ(2, widthBucket(2, 0, 4, 3));
  EXPECT_EQ(4, widthBucket(kInf, 0, 4, 3));
  EXPECT_EQ(0, widthBucket(-1, 0, 3.2, 4));

  // min > max
  EXPECT_EQ(1, widthBucket(3.14, 4, 0, 3));
  EXPECT_EQ(2, widthBucket(2, 4, 0, 3));
  EXPECT_EQ(0, widthBucket(kInf, 4, 0, 3));
  EXPECT_EQ(5, widthBucket(-1, 3.2, 0, 4));

  // max - min + 1 > Long.MaxValue
  EXPECT_EQ(widthBucket(5.3, 0, 9223372036854775807, 10), 1);

  // Intermediate arithmetic overflows to NaN. Spark converts NaN to zero
  // before adding one.
  EXPECT_EQ(1, widthBucket(0, -1e308, 1e308, 10));
  EXPECT_EQ(1, widthBucket(0, 1e308, -1e308, 10));

  // Intermediate arithmetic overflows to infinity. Spark converts infinity
  // to Long.MaxValue, then adding one wraps to Long.MinValue.
  EXPECT_EQ(kMinInt64, widthBucket(-5e307, -1e308, 0, kMaxInt64 - 1));
  EXPECT_EQ(kMinInt64, widthBucket(-5e307, 0, -1e308, kMaxInt64 - 1));

  // Cases to get null result.
  EXPECT_EQ(widthBucket(3.14, 0, 4, 0), std::nullopt);
  EXPECT_EQ(widthBucket(kNan, 0, 4, 10), std::nullopt);
  EXPECT_EQ(widthBucket(3.14, kNan, 0, 10), std::nullopt);
  EXPECT_EQ(widthBucket(3.14, kInf, 0, 10), std::nullopt);
  EXPECT_EQ(widthBucket(3.14, 0, kNan, 10), std::nullopt);
  EXPECT_EQ(widthBucket(3.14, 0, kInf, 10), std::nullopt);
  EXPECT_EQ(widthBucket(3.14, 0, 0, 10), std::nullopt);
  EXPECT_EQ(widthBucket(kInf, 0, 4, kMaxInt64), std::nullopt);
  EXPECT_EQ(widthBucket(kInf, 4, 0, kMaxInt64), std::nullopt);
  EXPECT_EQ(widthBucket(5.3, 0.2, 10.6, 9223372036854775807), std::nullopt);

  // value is infinite.
  EXPECT_EQ(widthBucket(kInf, 0, 4, 3), 4);
  EXPECT_EQ(widthBucket(-kInf, 0, 4, 3), 0);
}

TEST_F(ArithmeticTest, checkedAdd) {
  assertErrorForCheckedAdd<int8_t>(INT8_MAX, 1, "Arithmetic overflow: 127 + 1");
  assertErrorForCheckedAdd<int16_t>(
      INT16_MAX, 1, "Arithmetic overflow: 32767 + 1");
  assertErrorForCheckedAdd<int32_t>(
      INT32_MAX, 1, "Arithmetic overflow: 2147483647 + 1");
  assertErrorForCheckedAdd<int64_t>(
      INT64_MAX, 1, "Arithmetic overflow: 9223372036854775807 + 1");
  EXPECT_EQ(checkedAdd<float>(kInf, 1), kInf);
  EXPECT_EQ(checkedAdd<double>(kInfDouble, 1), kInfDouble);
}

TEST_F(ArithmeticTest, checkedSubtract) {
  assertErrorForCheckedSubtract<int8_t>(
      INT8_MIN, 1, "Arithmetic overflow: -128 - 1");
  assertErrorForCheckedSubtract<int16_t>(
      INT16_MIN, 1, "Arithmetic overflow: -32768 - 1");
  assertErrorForCheckedSubtract<int32_t>(
      INT32_MIN, 1, "Arithmetic overflow: -2147483648 - 1");
  assertErrorForCheckedSubtract<int64_t>(
      INT64_MIN, 1, "Arithmetic overflow: -9223372036854775808 - 1");
  EXPECT_EQ(checkedSubtract<float>(kInf, 1), kInf);
  EXPECT_EQ(checkedSubtract<double>(kInfDouble, 1), kInfDouble);
}

TEST_F(ArithmeticTest, checkedMultiply) {
  assertErrorForCheckedMultiply<int8_t>(
      INT8_MAX, 2, "Arithmetic overflow: 127 * 2");
  assertErrorForCheckedMultiply<int16_t>(
      INT16_MAX, 2, "Arithmetic overflow: 32767 * 2");
  assertErrorForCheckedMultiply<int32_t>(
      INT32_MAX, 2, "Arithmetic overflow: 2147483647 * 2");
  assertErrorForCheckedMultiply<int64_t>(
      INT64_MAX, 2, "Arithmetic overflow: 9223372036854775807 * 2");
  EXPECT_EQ(checkedMultiply<float>(kInf, 1), kInf);
  EXPECT_EQ(checkedMultiply<double>(kInfDouble, 1), kInfDouble);
}

TEST_F(ArithmeticTest, tryAdd) {
  EXPECT_EQ(tryArithmetic<int8_t>("try_add", INT8_MAX, 1), std::nullopt);
  EXPECT_EQ(tryArithmetic<int16_t>("try_add", INT16_MAX, 1), std::nullopt);
  EXPECT_EQ(tryArithmetic<int32_t>("try_add", INT32_MAX, 1), std::nullopt);
  EXPECT_EQ(tryArithmetic<int64_t>("try_add", INT64_MAX, 1), std::nullopt);
  EXPECT_EQ(tryArithmetic<int64_t>("try_add", INT64_MIN, -1), std::nullopt);
  EXPECT_EQ(tryArithmetic<int32_t>("try_add", 1, 2), 3);
  EXPECT_EQ(tryArithmetic<int32_t>("try_add", std::nullopt, 2), std::nullopt);
  EXPECT_EQ(tryArithmetic<float>("try_add", kInf, 1), kInf);
  EXPECT_EQ(tryArithmetic<double>("try_add", kInfDouble, 1), kInfDouble);
}

TEST_F(ArithmeticTest, trySubtract) {
  EXPECT_EQ(tryArithmetic<int8_t>("try_subtract", INT8_MIN, 1), std::nullopt);
  EXPECT_EQ(tryArithmetic<int16_t>("try_subtract", INT16_MIN, 1), std::nullopt);
  EXPECT_EQ(tryArithmetic<int32_t>("try_subtract", INT32_MIN, 1), std::nullopt);
  EXPECT_EQ(tryArithmetic<int64_t>("try_subtract", INT64_MIN, 1), std::nullopt);
  EXPECT_EQ(
      tryArithmetic<int32_t>("try_subtract", INT32_MAX, -1), std::nullopt);
  EXPECT_EQ(
      tryArithmetic<int64_t>("try_subtract", INT64_MAX, -1), std::nullopt);
  EXPECT_EQ(tryArithmetic<int32_t>("try_subtract", 5, 2), 3);
  EXPECT_EQ(
      tryArithmetic<int32_t>("try_subtract", 5, std::nullopt), std::nullopt);
  EXPECT_EQ(tryArithmetic<double>("try_subtract", kInfDouble, 1), kInfDouble);
}

TEST_F(ArithmeticTest, tryMultiply) {
  EXPECT_EQ(tryArithmetic<int8_t>("try_multiply", INT8_MAX, 2), std::nullopt);
  EXPECT_EQ(tryArithmetic<int16_t>("try_multiply", INT16_MAX, 2), std::nullopt);
  EXPECT_EQ(tryArithmetic<int32_t>("try_multiply", INT32_MAX, 2), std::nullopt);
  EXPECT_EQ(
      tryArithmetic<int64_t>("try_multiply", INT64_MIN, -1), std::nullopt);
  EXPECT_EQ(tryArithmetic<int32_t>("try_multiply", 3, -4), -12);
  EXPECT_EQ(
      tryArithmetic<int32_t>("try_multiply", std::nullopt, 2), std::nullopt);
  EXPECT_EQ(tryArithmetic<double>("try_multiply", kInfDouble, 2), kInfDouble);
}

// Unlike try(checked_add(...)), the try_ functions return NULL only for their
// own overflow. An error from an argument is still thrown.
TEST_F(ArithmeticTest, tryArithmeticKeepsArgumentErrors) {
  const std::optional<int32_t> max = INT32_MAX;
  const std::optional<int32_t> one = 1;
  EXPECT_EQ(
      evaluateOnce<int32_t>(
          "try(checked_add(checked_add(c0, c1), c1))", max, one),
      std::nullopt);
  for (const auto& func : {"try_add", "try_subtract", "try_multiply"}) {
    SCOPED_TRACE(func);
    VELOX_ASSERT_THROW(
        evaluateOnce<int32_t>(
            fmt::format("{}(checked_add(c0, c1), c1)", func), max, one),
        "Arithmetic overflow: 2147483647 + 1");
  }
}

TEST_F(ArithmeticTest, checkedDivide) {
  // Division by zero reports the Spark error condition as the error code.
  // Overflow is not mapped to a Spark condition and keeps the default code.
  assertErrorForCheckedDivide<int32_t>(
      1, 0, "division by zero", spark_error_code::kDivideByZero);
  assertErrorForCheckedDivide<double>(
      1.0, 0.0, "division by zero", spark_error_code::kDivideByZero);
  assertErrorForCheckedDivide<int8_t>(
      INT8_MIN, -1, "Arithmetic overflow: -128 / -1");
  assertErrorForCheckedDivide<int16_t>(
      INT16_MIN, -1, "Arithmetic overflow: -32768 / -1");
  assertErrorForCheckedDivide<int32_t>(
      INT32_MIN, -1, "Arithmetic overflow: -2147483648 / -1");
  assertErrorForCheckedDivide<int64_t>(
      INT64_MIN, -1, "Arithmetic overflow: -9223372036854775808 / -1");
  EXPECT_EQ(checkedDivide<float>(kInf, 1), kInf);
  EXPECT_EQ(checkedDivide<double>(kInfDouble, 1), kInfDouble);

  // AND evaluates checked_divide with errors captured and raises the captured
  // error when no other conjunct is false. The captured error keeps the code.
  const std::optional<int32_t> one = 1;
  const std::optional<int32_t> zero = 0;
  const std::optional<bool> isTrue = true;
  VELOX_ASSERT_USER_THROW_CODE(
      evaluateOnce<bool>(
          "equalto(checked_divide(c0, c1), c0) and c2", one, zero, isTrue),
      spark_error_code::kDivideByZero,
      "division by zero");
}

TEST_F(ArithmeticTest, checkedDiv) {
  EXPECT_EQ(checkedDiv<int8_t>(INT8_MAX, INT8_MIN), 0);
  EXPECT_EQ(checkedDiv<int16_t>(INT16_MIN, INT16_MAX), -1);
  EXPECT_EQ(checkedDiv<int32_t>(INT32_MAX, INT32_MIN), 0);
  EXPECT_EQ(checkedDiv<int64_t>(INT64_MIN, INT64_MAX), -1);

  EXPECT_EQ(checkedDiv<int64_t>(2, 3), 0);
  EXPECT_EQ(checkedDiv<int64_t>(3, 2), 1);
  EXPECT_EQ(checkedDiv<int32_t>(INT32_MIN, -1), 2147483648);
  // Division by zero is always null.
  assertErrorForCheckedDiv<int64_t>(1, 0, "Division by zero");
  // Division overflow.
  assertErrorForCheckedDiv<int64_t>(
      INT64_MIN, -1, "Overflow in integral divide");
}

// add, subtract and multiply read spark.ansi_enabled: integral overflow wraps
// around with ANSI mode off and is an error with it on.
TEST_F(ArithmeticTest, arithmeticAnsi) {
  const std::string kAnsiEnabled =
      SparkQueryConfig::qualify(SparkQueryConfig::kAnsiEnabled);

  queryCtx_->testingOverrideConfigUnsafe({{kAnsiEnabled, "false"}});
  EXPECT_EQ(tryArithmetic<int8_t>("add", INT8_MAX, 1), INT8_MIN);
  EXPECT_EQ(tryArithmetic<int16_t>("add", INT16_MAX, 1), INT16_MIN);
  EXPECT_EQ(tryArithmetic<int32_t>("add", INT32_MAX, 1), INT32_MIN);
  EXPECT_EQ(tryArithmetic<int64_t>("add", INT64_MAX, 1), INT64_MIN);
  EXPECT_EQ(tryArithmetic<int32_t>("subtract", INT32_MIN, 1), INT32_MAX);
  EXPECT_EQ(tryArithmetic<int64_t>("subtract", INT64_MIN, 1), INT64_MAX);
  EXPECT_EQ(tryArithmetic<int32_t>("multiply", INT32_MAX, 2), -2);
  EXPECT_EQ(tryArithmetic<int64_t>("multiply", INT64_MIN, -1), INT64_MIN);
  EXPECT_EQ(tryArithmetic<int32_t>("add", 1, 2), 3);
  EXPECT_EQ(tryArithmetic<double>("add", kInfDouble, 1), kInfDouble);
  EXPECT_EQ(tryArithmetic<float>("multiply", kInf, 2), kInf);

  queryCtx_->testingOverrideConfigUnsafe({{kAnsiEnabled, "true"}});
  EXPECT_EQ(tryArithmetic<int32_t>("add", 1, 2), 3);
  EXPECT_EQ(tryArithmetic<int32_t>("subtract", 5, 2), 3);
  EXPECT_EQ(tryArithmetic<int32_t>("multiply", 3, -4), -12);
  EXPECT_EQ(tryArithmetic<int32_t>("add", std::nullopt, 2), std::nullopt);
  EXPECT_EQ(tryArithmetic<double>("add", kInfDouble, 1), kInfDouble);
  EXPECT_EQ(tryArithmetic<float>("multiply", kInf, 2), kInf);
  VELOX_ASSERT_THROW(
      tryArithmetic<int8_t>("add", INT8_MAX, 1),
      "Arithmetic overflow: 127 + 1");
  VELOX_ASSERT_THROW(
      tryArithmetic<int16_t>("add", INT16_MAX, 1),
      "Arithmetic overflow: 32767 + 1");
  VELOX_ASSERT_THROW(
      tryArithmetic<int32_t>("add", INT32_MAX, 1),
      "Arithmetic overflow: 2147483647 + 1");
  VELOX_ASSERT_THROW(
      tryArithmetic<int64_t>("add", INT64_MAX, 1),
      "Arithmetic overflow: 9223372036854775807 + 1");
  VELOX_ASSERT_THROW(
      tryArithmetic<int32_t>("subtract", INT32_MIN, 1),
      "Arithmetic overflow: -2147483648 - 1");
  VELOX_ASSERT_THROW(
      tryArithmetic<int64_t>("subtract", INT64_MIN, 1),
      "Arithmetic overflow: -9223372036854775808 - 1");
  VELOX_ASSERT_THROW(
      tryArithmetic<int32_t>("multiply", INT32_MAX, 2),
      "Arithmetic overflow: 2147483647 * 2");
  VELOX_ASSERT_THROW(
      tryArithmetic<int64_t>("multiply", INT64_MIN, -1),
      "Arithmetic overflow: -9223372036854775808 * -1");
  // try() turns the error into NULL.
  const std::optional<int32_t> max = INT32_MAX;
  const std::optional<int32_t> one = 1;
  EXPECT_EQ(evaluateOnce<int32_t>("try(add(c0, c1))", max, one), std::nullopt);
}

// divide reads spark.ansi_enabled: division by zero is NULL with ANSI mode
// off and an error with it on.
TEST_F(ArithmeticTest, divideAnsi) {
  const std::string kAnsiEnabled =
      SparkQueryConfig::qualify(SparkQueryConfig::kAnsiEnabled);

  queryCtx_->testingOverrideConfigUnsafe({{kAnsiEnabled, "false"}});
  EXPECT_EQ(divide(1, 0), std::nullopt);
  EXPECT_EQ(divide(kNan, 0), std::nullopt);

  queryCtx_->testingOverrideConfigUnsafe({{kAnsiEnabled, "true"}});
  EXPECT_EQ(divide(3, 2), 1.5);
  EXPECT_EQ(divide(std::nullopt, 0), std::nullopt);
  EXPECT_TRUE(std::isnan(divide(1, kNan).value_or(0)));
  EXPECT_EQ(divide(1, kInf), 0);
  VELOX_ASSERT_THROW(divide(1, 0), "Division by zero");
  VELOX_ASSERT_THROW(divide(0, 0), "Division by zero");
  VELOX_ASSERT_THROW(divide(kNan, 0), "Division by zero");
  VELOX_ASSERT_THROW(divide(kInf, 0), "Division by zero");
  const std::optional<double> one = 1;
  const std::optional<double> zero = 0;
  EXPECT_EQ(
      evaluateOnce<double>("try(divide(c0, c1))", one, zero), std::nullopt);
}

// div reads spark.ansi_enabled: division by zero is NULL and BIGINT overflow
// wraps around with ANSI mode off; both are errors with it on.
TEST_F(ArithmeticTest, divAnsi) {
  const std::string kAnsiEnabled =
      SparkQueryConfig::qualify(SparkQueryConfig::kAnsiEnabled);

  queryCtx_->testingOverrideConfigUnsafe({{kAnsiEnabled, "false"}});
  EXPECT_EQ(div<int64_t>(1, 0), std::nullopt);
  EXPECT_EQ(div<int64_t>(INT64_MIN, -1), INT64_MIN);

  queryCtx_->testingOverrideConfigUnsafe({{kAnsiEnabled, "true"}});
  EXPECT_EQ(div<int64_t>(3, 2), 1);
  EXPECT_EQ(div<int8_t>(INT8_MAX, INT8_MIN), 0);
  EXPECT_EQ(div<int32_t>(INT32_MIN, -1), 2147483648);
  EXPECT_EQ(div<int64_t>(std::nullopt, 0), std::nullopt);
  VELOX_ASSERT_THROW(div<int8_t>(1, 0), "Division by zero");
  VELOX_ASSERT_THROW(div<int16_t>(1, 0), "Division by zero");
  VELOX_ASSERT_THROW(div<int32_t>(1, 0), "Division by zero");
  VELOX_ASSERT_THROW(div<int64_t>(1, 0), "Division by zero");
  VELOX_ASSERT_THROW(div<int64_t>(0, 0), "Division by zero");
  VELOX_ASSERT_THROW(
      div<int64_t>(INT64_MIN, -1), "Overflow in integral divide");
  const std::optional<int64_t> one = 1;
  const std::optional<int64_t> zero = 0;
  EXPECT_EQ(evaluateOnce<int64_t>("try(div(c0, c1))", one, zero), std::nullopt);
}

TEST_F(ArithmeticTest, abs) {
  for (const auto& ansiEnabled : {"false", "true"}) {
    queryCtx_->testingOverrideConfigUnsafe(
        {{SparkQueryConfig::qualify(SparkQueryConfig::kAnsiEnabled),
          ansiEnabled}});

    EXPECT_EQ(abs<int8_t>(-127), 127);
    EXPECT_EQ(abs<int16_t>(-32767), 32767);
    EXPECT_EQ(abs<int32_t>(-2147483647), 2147483647);
    EXPECT_EQ(abs<int64_t>(-9223372036854775807), 9223372036854775807);

    EXPECT_EQ(abs<float>(-99999.9999f), 99999.9999f);
    EXPECT_EQ(
        abs<float>(std::numeric_limits<float>::lowest()),
        std::numeric_limits<float>::max());
    EXPECT_EQ(abs<double>(-99999.9999), 99999.9999);
    EXPECT_EQ(
        abs<double>(std::numeric_limits<double>::lowest()),
        std::numeric_limits<double>::max());
  }
}

TEST_F(ArithmeticTest, absMinValueOverflow) {
  // Test abs with ANSI off.
  queryCtx_->testingOverrideConfigUnsafe(
      {{SparkQueryConfig::qualify(SparkQueryConfig::kAnsiEnabled), "false"}});

  EXPECT_EQ(
      abs<int8_t>(std::numeric_limits<int8_t>::min()),
      std::numeric_limits<int8_t>::min());
  EXPECT_EQ(
      abs<int16_t>(std::numeric_limits<int16_t>::min()),
      std::numeric_limits<int16_t>::min());
  EXPECT_EQ(
      abs<int32_t>(std::numeric_limits<int32_t>::min()),
      std::numeric_limits<int32_t>::min());
  EXPECT_EQ(
      abs<int64_t>(std::numeric_limits<int64_t>::min()),
      std::numeric_limits<int64_t>::min());

  // Test abs with ANSI on.
  queryCtx_->testingOverrideConfigUnsafe(
      {{SparkQueryConfig::qualify(SparkQueryConfig::kAnsiEnabled), "true"}});

  VELOX_ASSERT_THROW(
      abs<int8_t>(std::numeric_limits<int8_t>::min()), "Arithmetic overflow");
  VELOX_ASSERT_THROW(
      abs<int16_t>(std::numeric_limits<int16_t>::min()), "Arithmetic overflow");
  VELOX_ASSERT_THROW(
      abs<int32_t>(std::numeric_limits<int32_t>::min()), "Arithmetic overflow");
  VELOX_ASSERT_THROW(
      abs<int64_t>(std::numeric_limits<int64_t>::min()), "Arithmetic overflow");
}

class LogNTest : public SparkFunctionBaseTest {
 protected:
  static constexpr double kInf = std::numeric_limits<double>::infinity();
  static constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
};

TEST_F(LogNTest, log2) {
  const auto log2 = [&](std::optional<double> a) {
    return evaluateOnce<double>("log2(c0)", a);
  };
  EXPECT_EQ(log2(8), 3.0);
  EXPECT_EQ(log2(-1.0), std::nullopt);
  EXPECT_EQ(log2(0.0), std::nullopt);
  EXPECT_EQ(log2(kInf), kInf);
}

TEST_F(LogNTest, ln) {
  const auto ln = [&](std::optional<double> a) {
    return evaluateOnce<double>("ln(c0)", a);
  };
  EXPECT_EQ(ln(1.0), 0.0);
  EXPECT_DOUBLE_EQ(ln(std::exp(1)).value(), 1.0);
  EXPECT_EQ(ln(0.0), std::nullopt);
  EXPECT_EQ(ln(-1.0), std::nullopt);
  EXPECT_EQ(ln(kInf), kInf);
  EXPECT_TRUE(std::isnan(ln(kNan).value_or(0)));
}

TEST_F(LogNTest, log10) {
  const auto log10 = [&](std::optional<double> a) {
    return evaluateOnce<double>("log10(c0)", a);
  };
  EXPECT_EQ(log10(100), 2.0);
  EXPECT_EQ(log10(0.0), std::nullopt);
  EXPECT_EQ(log10(-1.0), std::nullopt);
  EXPECT_EQ(log10(kInf), kInf);
}

TEST_F(LogNTest, log) {
  const auto log = [&](std::optional<double> a, std::optional<double> b) {
    return evaluateOnce<double>("log(c0, c1)", a, b);
  };
  const auto isNan = [&](std::optional<double> res) {
    return std::isnan(res.value());
  };
  EXPECT_EQ(log(10, 100), 2.0);

  EXPECT_EQ(log(0.0, 1.0), std::nullopt);
  EXPECT_EQ(log(1.0, 0.0), std::nullopt);
  EXPECT_EQ(log(-1.0, 1.0), std::nullopt);
  EXPECT_EQ(log(1.0, -1.0), std::nullopt);

  EXPECT_EQ(log(1.0, 3.0), kInf);

  EXPECT_TRUE(isNan(log(kNan, kNan)));
  EXPECT_TRUE(isNan(log(kInf, kNan)));
  EXPECT_TRUE(isNan(log(kNan, kInf)));
  EXPECT_TRUE(isNan(log(kInf, kInf)));

  EXPECT_EQ(log(kInf, -kInf), std::nullopt);
  EXPECT_EQ(log(-kInf, kInf), std::nullopt);
}

class SqrtTest : public SparkFunctionBaseTest {
 protected:
  std::optional<double> sqrt(std::optional<double> a) {
    return evaluateOnce<double>("sqrt(c0)", a);
  }
};

TEST_F(SqrtTest, sqrt) {
  const double kInf = std::numeric_limits<double>::infinity();
  EXPECT_EQ(sqrt(std::nullopt), std::nullopt);
  EXPECT_EQ(sqrt(4), 2.0);
  EXPECT_EQ(sqrt(0), 0.0);
  EXPECT_EQ(sqrt(kInf), kInf);
  EXPECT_TRUE(std::isnan(sqrt(-1).value()));
}

class CbrtTest : public SparkFunctionBaseTest {
 protected:
  std::optional<double> cbrt(std::optional<double> a) {
    return evaluateOnce<double>("cbrt(c0)", a);
  }
};

TEST_F(CbrtTest, cbrt) {
  const double kInf = std::numeric_limits<double>::infinity();
  const double kNan = std::numeric_limits<double>::quiet_NaN();

  EXPECT_EQ(cbrt(std::nullopt), std::nullopt);
  EXPECT_EQ(cbrt(8), 2.0);
  EXPECT_EQ(cbrt(-8), -2.0);
  EXPECT_EQ(cbrt(0), 0.0);
  EXPECT_EQ(cbrt(kInf), kInf);
  EXPECT_EQ(cbrt(-kInf), -kInf);
  EXPECT_TRUE(std::isnan(cbrt(kNan).value()));
}

} // namespace
} // namespace facebook::velox::functions::sparksql::test
