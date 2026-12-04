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
#include "velox/functions/sparksql/types/CalendarInterval.h"

#include <folly/ScopeGuard.h>
#include <array>
#include <future>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/core/Expressions.h"
#include "velox/expression/CastExpr.h"
#include "velox/expression/ConstantExpr.h"
#include "velox/expression/Expr.h"
#include "velox/expression/SpecialFormRegistry.h"
#include "velox/expression/VectorReaders.h"
#include "velox/row/UnsafeRowFast.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

namespace facebook::velox {
namespace {

class CalendarIntervalInteropTest : public testing::Test,
                                    public test::VectorTestBase {
 protected:
  static void SetUpTestSuite() {
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
    registerCalendarIntervalType();
  }

  void testUnsafeRow(const RowVectorPtr& input) {
    row::UnsafeRowFast serializer(input);
    std::vector<std::vector<char>> storage(input->size());
    std::vector<char*> rows;
    for (vector_size_t i = 0; i < input->size(); ++i) {
      storage[i].resize(serializer.rowSize(i), 0);
      EXPECT_EQ(serializer.serialize(i, storage[i].data()), storage[i].size());
      rows.push_back(storage[i].data());
    }
    test::assertEqualVectors(
        input,
        row::UnsafeRowFast::deserialize(
            rows, asRowType(input->type()), pool()));
  }
};

TEST_F(CalendarIntervalInteropTest, concurrentTypeRegistration) {
  ASSERT_TRUE(unregisterCustomType("INTERVAL"));
  std::promise<void> start;
  const auto ready = start.get_future().share();
  std::array<std::future<void>, 8> registrations;
  for (auto& registration : registrations) {
    registration = std::async(std::launch::async, [ready] {
      ready.wait();
      registerCalendarIntervalType();
    });
  }
  start.set_value();
  for (auto& registration : registrations) {
    EXPECT_NO_THROW(registration.get());
  }
  EXPECT_EQ(getCustomType("INTERVAL", {}), CALENDAR_INTERVAL());
  EXPECT_NE(getCustomTypeCastOperator("INTERVAL"), nullptr);
}

TEST_F(CalendarIntervalInteropTest, formattingThroughBaseType) {
  const auto value = CalendarInterval(14, -5, 3'723'000'001).pack();
  const std::string sparkExpected =
      "1 years 2 months -5 days 1 hours 2 minutes 3.000001 seconds";
  const std::string nativeExpected = "68677228223314148792312266766";
  TypePtr type = CALENDAR_INTERVAL();
  EXPECT_EQ(type->valueToString<int128_t>(value), nativeExpected);
  EXPECT_EQ(Variant(value).toString(type), nativeExpected);
  EXPECT_EQ(Variant(value).toJson(*type), nativeExpected);
  EXPECT_EQ(Variant(value).toJsonUnsafe(type), nativeExpected);
  auto flat = makeFlatVector<int128_t>({value}, type);
  EXPECT_EQ(flat->toString(0), nativeExpected);
  auto constant = BaseVector::wrapInConstant(3, 0, flat);
  EXPECT_EQ(constant->toString(1), nativeExpected);
  EXPECT_EQ(
      exec::ConstantExpr(constant).toSql(),
      "'" + nativeExpected + "'::INTERVAL");
  EXPECT_EQ(HUGEINT()->valueToString<int128_t>(123), "123");
  EXPECT_EQ(DECIMAL(18, 2)->valueToString<int128_t>(123), "1.23");
  EXPECT_EQ(DECIMAL(20, 2)->valueToString<int128_t>(123), "1.23");
  EXPECT_EQ(Variant(int128_t{123}).toString(HUGEINT()), "123");
  EXPECT_EQ(Variant(int128_t{123}).toJson(*DECIMAL(20, 2)), "1.23");
  EXPECT_EQ(CalendarInterval::unpack(value).toString(), sparkExpected);
}

TEST_F(CalendarIntervalInteropTest, customCast) {
  auto values = makeFlatVector<int128_t>(
      {CalendarInterval(0, 0, 0).pack(),
       CalendarInterval(14, 5, 3'723'000'000).pack(),
       CalendarInterval(-14, 0, -1'500'000).pack()},
      CALENDAR_INTERVAL());
  core::ExecCtx execCtx(pool(), nullptr);
  exec::EvalCtx context(&execCtx);
  SelectivityVector rows(values->size());
  VectorPtr result;
  auto cast = getCustomTypeCastOperator("INTERVAL");
  ASSERT_NE(cast, nullptr);
  cast->castFrom(*values, context, rows, VARCHAR(), result);
  test::assertEqualVectors(
      makeFlatVector<std::string>({
          "0 seconds",
          "1 years 2 months 5 days 1 hours 2 minutes 3 seconds",
          "-1 years -2 months -1.5 seconds",
      }),
      result);
  VELOX_ASSERT_THROW(
      cast->castFrom(*values, context, rows, BIGINT(), result),
      "Cast from INTERVAL to BIGINT is not supported");
  VELOX_ASSERT_THROW(
      cast->castTo(*result, context, rows, CALENDAR_INTERVAL(), result),
      "to INTERVAL is not supported");
}

TEST_F(CalendarIntervalInteropTest, nativeConstantSqlFormatting) {
  const auto toSql = [](const VectorPtr& vector) {
    return exec::ConstantExpr(BaseVector::wrapInConstant(1, 0, vector)).toSql();
  };
  EXPECT_EQ(toSql(makeFlatVector<int8_t>({23})), "'23'::TINYINT");
  EXPECT_EQ(toSql(makeFlatVector<int16_t>({23})), "'23'::SMALLINT");
  EXPECT_EQ(toSql(makeFlatVector<int64_t>({23})), "'23'::BIGINT");
  EXPECT_EQ(
      toSql(makeFlatVector<int64_t>({123}, DECIMAL(18, 2))),
      "'1.23'::DECIMAL(18, 2)");
  EXPECT_EQ(toSql(makeFlatVector<int128_t>({23})), "'23'::HUGEINT");
  EXPECT_EQ(
      toSql(makeFlatVector<int128_t>({123}, DECIMAL(38, 2))),
      "'1.23'::DECIMAL(38, 2)");
}

TEST_F(CalendarIntervalInteropTest, registeredCast) {
  exec::registerFunctionCallToSpecialForm(
      "cast", std::make_unique<exec::CastCallToSpecialForm>());
  auto values = makeNullableFlatVector<int128_t>(
      {CalendarInterval(14, -5, 3'000'001).pack(), std::nullopt},
      CALENDAR_INTERVAL());
  const auto evaluateCast = [&](const VectorPtr& column, const TypePtr& type) {
    auto input = makeRowVector({"c0"}, {column});
    auto field =
        std::make_shared<core::FieldAccessTypedExpr>(column->type(), "c0");
    auto cast = std::make_shared<core::CastTypedExpr>(type, field, false);
    auto queryCtx = core::QueryCtx::Builder().build();
    core::ExecCtx execCtx(pool(), queryCtx.get());
    exec::ExprSet expressions({cast}, &execCtx);
    exec::EvalCtx context(&execCtx, &expressions, input.get());
    std::vector<VectorPtr> results(1);
    expressions.eval(SelectivityVector(input->size()), context, results);
    return results[0];
  };
  const auto expected = makeNullableFlatVector<std::string>(
      {"1 years 2 months -5 days 3.000001 seconds", std::nullopt});
  test::assertEqualVectors(expected, evaluateCast(values, VARCHAR()));
  auto indices = makeIndices({1, 0, 1, 0});
  auto dictionary = BaseVector::wrapInDictionary(nullptr, indices, 4, values);
  test::assertEqualVectors(
      BaseVector::wrapInDictionary(nullptr, indices, 4, expected),
      evaluateCast(dictionary, VARCHAR()));
  VELOX_ASSERT_THROW(
      evaluateCast(dictionary, BIGINT()), "Cannot cast INTERVAL to BIGINT");
}

TEST_F(CalendarIntervalInteropTest, unsafeRowNestedValues) {
  auto values = makeNullableFlatVector<int128_t>(
      {CalendarInterval(14, 5, 5'400'000'000).pack(),
       CalendarInterval(0, 0, 0).pack(),
       std::nullopt,
       CalendarInterval(-3, -10, -7'200'000'000).pack(),
       CalendarInterval(
           std::numeric_limits<int32_t>::min(),
           std::numeric_limits<int32_t>::max(),
           std::numeric_limits<int64_t>::min())
           .pack()},
      CALENDAR_INTERVAL());
  auto arrays = makeArrayVector({0, 2, 2, 3, 4}, values, {1});
  auto maps = makeMapVector(
      {0, 2, 2, 3, 4}, makeFlatVector<int32_t>({1, 2, 3, 4, 5}), values, {1});
  auto structs = makeRowVector({values});
  structs->setNull(2, true);
  auto nested = makeArrayVector({0, 2, 2, 3, 4}, structs);
  auto decimals = makeNullableFlatVector<int128_t>(
      {123, -456, std::nullopt, 0, DecimalUtil::kLongDecimalMin},
      DECIMAL(38, 0));
  auto decimalArrays = makeArrayVector({0, 2, 2, 3, 4}, decimals);
  testUnsafeRow(makeRowVector({values, arrays, maps, nested, decimalArrays}));
  testUnsafeRow(makeRowVector({
      BaseVector::wrapInDictionary(
          nullptr, makeIndices(5, [](auto i) { return 4 - i; }), 5, values),
  }));
}

TEST_F(CalendarIntervalInteropTest, unsafeRowWireLayout) {
  auto input = makeRowVector({
      makeFlatVector<int128_t>(
          {CalendarInterval(-3, 5, -7'200'000'000).pack()},
          CALENDAR_INTERVAL()),
  });
  row::UnsafeRowFast serializer(input);
  EXPECT_FALSE(row::UnsafeRowFast::fixedRowSize(asRowType(input->type())));
  std::vector<char> bytes(serializer.rowSize(0), 0);
  ASSERT_EQ(serializer.serialize(0, bytes.data()), 32);
  uint64_t sizeAndOffset;
  memcpy(&sizeAndOffset, bytes.data() + 8, 8);
  EXPECT_EQ(sizeAndOffset, (uint64_t{16} << 32) | 16);
  int32_t months;
  int32_t days;
  int64_t micros;
  memcpy(&months, bytes.data() + 16, 4);
  memcpy(&days, bytes.data() + 20, 4);
  memcpy(&micros, bytes.data() + 24, 8);
  EXPECT_EQ(months, -3);
  EXPECT_EQ(days, 5);
  EXPECT_EQ(micros, -7'200'000'000);
}

} // namespace
} // namespace facebook::velox
