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

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/core/Expressions.h"
#include "velox/expression/CastExpr.h"
#include "velox/expression/Expr.h"
#include "velox/expression/SpecialFormRegistry.h"
#include "velox/functions/sparksql/types/CalendarIntervalRegistration.h"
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
};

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
  VELOX_ASSERT_RUNTIME_THROW(
      cast->castFrom(*values, context, rows, BIGINT(), result),
      "Cast from INTERVAL to BIGINT is not supported");
  VELOX_ASSERT_RUNTIME_THROW(
      cast->castTo(*result, context, rows, CALENDAR_INTERVAL(), result),
      "to INTERVAL is not supported");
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

} // namespace
} // namespace facebook::velox
