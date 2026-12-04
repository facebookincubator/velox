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

#include <algorithm>
#include <string_view>
#include <vector>

#include <fmt/ranges.h>

#include "velox/functions/sparksql/tests/SparkFunctionBaseTest.h"

namespace facebook::velox::functions::sparksql::test {
namespace {

using facebook::velox::test::assertEqualVectors;

class LeastGreatestTest : public SparkFunctionBaseTest {
 protected:
  // Returns 'function' (least or greatest) of 'args', which have 'type'.
  template <typename T, typename... TArgs>
  std::optional<T>
  call(std::string_view function, const TypePtr& type, TArgs... args) {
    auto input = makeRowVector({makeNullableFlatVector<T>(
        std::vector<std::optional<T>>{std::optional<T>(args)}, type)...});
    return evaluateOnce<T>(
        fmt::format(
            "{}({})", function, fmt::join(input->rowType()->names(), ", ")),
        input);
  }

  template <typename T, typename... TArgs>
  std::optional<T> least(TArgs... args) {
    return call<T>("least", CppToType<T>::create(), args...);
  }

  template <typename T, typename... TArgs>
  std::optional<T> greatest(TArgs... args) {
    return call<T>("greatest", CppToType<T>::create(), args...);
  }

  // A value of column 'column' at 'row'. The columns' order differs from row
  // to row, so both functions pick values from every column.
  template <typename T>
  static T columnValue(int32_t column, vector_size_t row) {
    return T(((row + 7 * column) * 13) % 17);
  }

  // Checks both functions over three columns of 'type', in several argument
  // orders. Column 0 is null in two rows out of three, column 1 in one.
  template <typename T>
  void flat(const TypePtr& type = CppToType<T>::create()) {
    constexpr vector_size_t kSize = 20;
    auto data = makeRowVector({
        makeFlatVector<T>(
            kSize,
            [](vector_size_t row) { return columnValue<T>(0, row); },
            [](vector_size_t row) { return row % 3 != 0; },
            type),
        makeFlatVector<T>(
            kSize,
            [](vector_size_t row) { return columnValue<T>(1, row); },
            nullEvery(3, 2),
            type),
        makeFlatVector<T>(
            kSize,
            [](vector_size_t row) { return columnValue<T>(2, row); },
            nullptr,
            type),
    });

    for (const std::string_view function : {"least", "greatest"}) {
      for (const std::string_view arguments :
           {"c0, c1, c2", "c2, c1, c0", "c1, c0, c2"}) {
        SCOPED_TRACE(fmt::format("{}({})", function, arguments));
        auto result = evaluate<FlatVector<T>>(
            fmt::format("{}({})", function, arguments), data);
        for (vector_size_t row = 0; row < kSize; ++row) {
          std::vector<T> values{columnValue<T>(2, row)};
          if (row % 3 == 0) {
            values.push_back(columnValue<T>(0, row));
          }
          if (row % 3 != 2) {
            values.push_back(columnValue<T>(1, row));
          }
          EXPECT_EQ(
              result->valueAt(row),
              function == "least" ? std::ranges::min(values)
                                  : std::ranges::max(values))
              << "at " << row;
        }
      }
    }
  }

  // Checks both functions over a column of 'type', null in two rows out of
  // three, and the constant 9.
  template <typename T>
  void constant(const TypePtr& type = CppToType<T>::create()) {
    constexpr vector_size_t kSize = 20;
    auto data = makeRowVector({
        makeFlatVector<T>(
            kSize,
            [](vector_size_t row) { return columnValue<T>(0, row); },
            [](vector_size_t row) { return row % 3 != 0; },
            type),
        makeConstant<T>(T(9), kSize, type),
    });

    for (const std::string_view function : {"least", "greatest"}) {
      SCOPED_TRACE(function);
      auto result =
          evaluate<FlatVector<T>>(fmt::format("{}(c0, c1)", function), data);
      for (vector_size_t row = 0; row < kSize; ++row) {
        const T nine{9};
        const T expected = row % 3 != 0 ? nine
            : function == "least"       ? std::min(nine, columnValue<T>(0, row))
                                  : std::max(nine, columnValue<T>(0, row));
        EXPECT_EQ(result->valueAt(row), expected) << "at " << row;
      }
    }
  }
};

TEST_F(LeastGreatestTest, integral) {
  flat<int16_t>();
  constant<int16_t>();

  flat<int32_t>();
  constant<int32_t>();

  flat<int64_t>();
  constant<int64_t>();

  flat<int32_t>(DATE());
  constant<int32_t>(DATE());
}

TEST_F(LeastGreatestTest, floating) {
  flat<float>();
  constant<float>();

  flat<double>();
  constant<double>();
}

TEST_F(LeastGreatestTest, edgeCases) {
  // All inputs are null.
  std::optional<int32_t> null;
  EXPECT_EQ(least<int32_t>(null, null, null), null);
  EXPECT_EQ(greatest<int32_t>(null, null, null), null);

  // Spark orders NaN above every other value, infinity included.
  constexpr float inf = std::numeric_limits<float>::infinity();
  constexpr float nan = std::numeric_limits<float>::quiet_NaN();

  EXPECT_EQ(least<float>(inf, nan, -inf, 0.f), -inf);
  EXPECT_TRUE(std::isnan(greatest<float>(inf, nan, -inf, 0.f).value()));

  EXPECT_EQ(least<float>(nan, inf, 0.f), 0.f);
  EXPECT_TRUE(std::isnan(greatest<float>(nan, inf, 0.f).value()));

  EXPECT_EQ(least<float>(nan, nan, inf), inf);
  EXPECT_TRUE(std::isnan(greatest<float>(nan, nan, inf).value()));

  EXPECT_TRUE(std::isnan(least<float>(nan, nan, nan).value()));
  EXPECT_TRUE(std::isnan(greatest<float>(nan, nan, nan).value()));

  EXPECT_EQ(least<float>(0.f, -inf, inf), -inf);
  EXPECT_EQ(greatest<float>(0.f, -inf, inf), inf);

  EXPECT_EQ(least<float>(-inf, -inf, 0.f), -inf);
  EXPECT_EQ(greatest<float>(-inf, -inf, 0.f), 0.f);

  EXPECT_EQ(least<float>(-inf, -inf, -inf), -inf);
  EXPECT_EQ(greatest<float>(-inf, -inf, -inf), -inf);
}

TEST_F(LeastGreatestTest, boolean) {
  EXPECT_EQ(least<bool>(true, false, false), false);
  EXPECT_EQ(greatest<bool>(true, false, false), true);
}

TEST_F(LeastGreatestTest, string) {
  EXPECT_EQ(least<std::string>("b", "abcde", "abcdefg"), "abcde");
  EXPECT_EQ(greatest<std::string>("b", "abcde", "abcdefg"), "b");
}

TEST_F(LeastGreatestTest, timestamp) {
  const Timestamp first(1569, 25);
  const Timestamp second(4859, 482);
  const Timestamp third(581, 1651);
  EXPECT_EQ(least<Timestamp>(first, second, third), third);
  EXPECT_EQ(greatest<Timestamp>(first, second, third), second);
}

TEST_F(LeastGreatestTest, timestampUtc) {
  auto data = makeRowVector({
      makeFlatVector<Timestamp>(
          {Timestamp(1569, 25), Timestamp(581, 1651)}, TIMESTAMP_UTC()),
      makeFlatVector<Timestamp>(
          {Timestamp(4859, 482), Timestamp(4859, 482)}, TIMESTAMP_UTC()),
      makeFlatVector<Timestamp>(
          {Timestamp(581, 1651), Timestamp(1569, 25)}, TIMESTAMP_UTC()),
  });
  assertEqualVectors(
      makeFlatVector<Timestamp>(
          {Timestamp(581, 1651), Timestamp(581, 1651)}, TIMESTAMP_UTC()),
      evaluate("least(c0, c1, c2)", data));
  assertEqualVectors(
      makeFlatVector<Timestamp>(
          {Timestamp(4859, 482), Timestamp(4859, 482)}, TIMESTAMP_UTC()),
      evaluate("greatest(c0, c1, c2)", data));
}

TEST_F(LeastGreatestTest, date) {
  EXPECT_EQ(call<int32_t>("least", DATE(), 100, 1'000, 10'000), 100);
  EXPECT_EQ(call<int32_t>("greatest", DATE(), 100, 1'000, 10'000), 10'000);
}

TEST_F(LeastGreatestTest, decimal) {
  flat<int64_t>(DECIMAL(6, 2));
  constant<int64_t>(DECIMAL(6, 2));

  flat<int128_t>(DECIMAL(28, 12));
  constant<int128_t>(DECIMAL(28, 12));
}

// Arrays compare element by element and structs field by field, with a null
// element or field smaller than any non-null one, and an array smaller than a
// longer one it is a prefix of. Null arguments are skipped.
TEST_F(LeastGreatestTest, complexTypes) {
  auto arrays = makeRowVector({
      makeArrayVectorFromJson<int64_t>(
          {"[1, 2]", "[1, null]", "null", "[3]", "null"}),
      makeArrayVectorFromJson<int64_t>(
          {"[1, 3]", "[1, 0]", "[5]", "[3, 1]", "null"}),
      makeArrayVectorFromJson<int64_t>(
          {"[0, 9]", "null", "[6]", "[3, 0]", "null"}),
  });
  assertEqualVectors(
      makeArrayVectorFromJson<int64_t>(
          {"[0, 9]", "[1, null]", "[5]", "[3]", "null"}),
      evaluate("least(c0, c1, c2)", arrays));
  assertEqualVectors(
      makeArrayVectorFromJson<int64_t>(
          {"[1, 3]", "[1, 0]", "[6]", "[3, 1]", "null"}),
      evaluate("greatest(c0, c1, c2)", arrays));

  auto structs = makeRowVector({
      makeRowVectorFromJson<int64_t>({"[1, 5]", "[2, null]", "null"}),
      makeRowVectorFromJson<int64_t>({"[1, 4]", "[2, 1]", "null"}),
      makeRowVectorFromJson<int64_t>({"null", "[3, 0]", "null"}),
  });
  assertEqualVectors(
      makeRowVectorFromJson<int64_t>({"[1, 4]", "[2, null]", "null"}),
      evaluate("least(c0, c1, c2)", structs));
  assertEqualVectors(
      makeRowVectorFromJson<int64_t>({"[1, 5]", "[3, 0]", "null"}),
      evaluate("greatest(c0, c1, c2)", structs));
}

// Orderable types the vector functions don't take, such as intervals, are
// supported too.
TEST_F(LeastGreatestTest, intervals) {
  auto data = makeRowVector({
      makeFlatVector<int64_t>({1, 5}, INTERVAL_DAY_TIME()),
      makeFlatVector<int64_t>({3, 2}, INTERVAL_DAY_TIME()),
  });
  assertEqualVectors(
      makeFlatVector<int64_t>({1, 2}, INTERVAL_DAY_TIME()),
      evaluate("least(c0, c1)", data));
  assertEqualVectors(
      makeFlatVector<int64_t>({3, 5}, INTERVAL_DAY_TIME()),
      evaluate("greatest(c0, c1)", data));
}

} // namespace
} // namespace facebook::velox::functions::sparksql::test
