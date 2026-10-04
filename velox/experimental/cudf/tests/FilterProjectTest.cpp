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
#include "velox/experimental/cudf/CudfConfig.h"
#include "velox/experimental/cudf/exec/CudfConversion.h"
#include "velox/experimental/cudf/exec/ToCudf.h"
#include "velox/experimental/cudf/expression/ExpressionEvaluatorRegistry.h"
#include "velox/experimental/cudf/expression/PrestoFunctions.h"
#include "velox/experimental/cudf/tests/CudfFunctionBaseTest.h"
#include "velox/experimental/cudf/tests/GpuTestFunctions.h"
#include "velox/experimental/cudf/tests/utils/CpuErrorParity.h"
#include "velox/experimental/cudf/tests/utils/PreferGpuSfi.h"

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/core/Expressions.h"
#include "velox/dwio/common/tests/utils/BatchMaker.h"
#include "velox/exec/tests/utils/AssertQueryBuilder.h"
#include "velox/exec/tests/utils/OperatorTestBase.h"
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/functions/prestosql/aggregates/RegisterAggregateFunctions.h"
#include "velox/functions/prestosql/registration/RegistrationFunctions.h"
#include "velox/functions/prestosql/types/JsonType.h"
#include "velox/functions/prestosql/types/TimestampWithTimeZoneType.h"
#include "velox/parse/TypeResolver.h"
#include "velox/type/DecimalUtil.h"
#include "velox/type/Time.h"
#include "velox/type/tz/TimeZoneMap.h"

#include <cudf/table/table.hpp>
#include <cudf/unary.hpp>

#include <fmt/format.h>
#include <folly/ScopeGuard.h>
#include <gmock/gmock.h>

#include <algorithm>
#include <atomic>
#include <limits>
#include <string_view>
#include <unordered_map>

using namespace facebook::velox;
using namespace facebook::velox::exec;
using namespace facebook::velox::exec::test;
using namespace facebook::velox::common::testutil;

namespace {

template <typename T>
T getColValue(const std::vector<RowVectorPtr>& input, int col, int32_t index) {
  return input[0]->as<RowVector>()->childAt(col)->as<FlatVector<T>>()->valueAt(
      index);
}

class CudfFilterProjectTest : public OperatorTestBase {
 protected:
  void SetUp() override {
    OperatorTestBase::SetUp();
    filesystems::registerLocalFileSystem();
    cudf_velox::CudfConfig::getInstance().allowCpuFallback = false;
    cudf_velox::registerCudf();
    cudf_velox::registerPrestoFunctions(
        cudf_velox::CudfConfig::getInstance().functionNamePrefix);
    rng_.seed(123);

    rowType_ = ROW({{"c0", INTEGER()}, {"c1", DOUBLE()}, {"c2", VARCHAR()}});
  }

  void TearDown() override {
    cudf_velox::unregisterFunctions();
    cudf_velox::unregisterCudf();
    OperatorTestBase::TearDown();
  }

  void testMultiplyOperation(const std::vector<RowVectorPtr>& input) {
    // Create a plan with a multiply operation
    auto plan =
        PlanBuilder().values(input).project({"1.0 * c1 AS result"}).planNode();

    // Run the test
    runTest(plan, "SELECT 1.0 * c1 AS result FROM tmp");
  }

  void testDivideOperation(const std::vector<RowVectorPtr>& input) {
    // Create a plan with a divide operation
    auto plan =
        PlanBuilder().values(input).project({"c0 / c1 AS result"}).planNode();

    // Run the test
    runTest(plan, "SELECT c0 / c1 AS result FROM tmp");
  }

  void testMultiplyAndMinusOperation(const std::vector<RowVectorPtr>& input) {
    // Create a plan with a multiply and minus operation
    auto plan = PlanBuilder()
                    .values(input)
                    .project({"c0 * (1.0 - c1) AS result"})
                    .planNode();

    // Run the test
    runTest(plan, "SELECT c0 * (1.0 - c1) AS result FROM tmp");
  }

  void testStringEqualOperation(const std::vector<RowVectorPtr>& input) {
    // Create a plan with a string equal operation
    auto c2Value = input[0]
                       ->as<RowVector>()
                       ->childAt(2)
                       ->as<FlatVector<StringView>>()
                       ->valueAt(1)
                       .str();
    auto plan = PlanBuilder()
                    .values(input)
                    .project({"c2 = '" + c2Value + "' AS result"})
                    .planNode();

    // Run the test
    runTest(plan, "SELECT c2 = '" + c2Value + "' AS result FROM tmp");
  }

  void testStringNotEqualOperation(const std::vector<RowVectorPtr>& input) {
    // Create a plan with a string not equal operation
    auto c2Value = input[0]
                       ->as<RowVector>()
                       ->childAt(2)
                       ->as<FlatVector<StringView>>()
                       ->valueAt(1)
                       .str();
    auto plan = PlanBuilder()
                    .values(input)
                    .project({"c2 <> '" + c2Value + "' AS result"})
                    .planNode();

    // Run the test
    runTest(plan, "SELECT c2 <> '" + c2Value + "' AS result FROM tmp");
  }

  void testAndOperation(const std::vector<RowVectorPtr>& input) {
    // Create a plan with AND operation
    auto plan = PlanBuilder()
                    .values(input)
                    .project({"c0 = 1 AND c1 = 2.0 AS result"})
                    .planNode();

    // Run the test
    runTest(plan, "SELECT c0 = 1 AND c1 = 2.0 AS result FROM tmp");
  }

  void testOrOperation(const std::vector<RowVectorPtr>& input) {
    // Create a plan with OR operation
    auto plan = PlanBuilder()
                    .values(input)
                    .project({"c0 = 1 OR c1 = 2.0 AS result"})
                    .planNode();

    // Run the test
    runTest(plan, "SELECT c0 = 1 OR c1 = 2.0 AS result FROM tmp");
  }

  void testLogicalShortCircuitWithLiterals(
      const std::vector<RowVectorPtr>& input) {
    // Constant false as first conjunct: LogicalFunction short-circuits to
    // false.
    auto plan = PlanBuilder()
                    .values(input)
                    .project({"false AND (c0 = 1) AS result"})
                    .planNode();
    runTest(plan, "SELECT false AND (c0 = 1) AS result FROM tmp");

    // Constant true as first disjunct: LogicalFunction short-circuits to true.
    plan = PlanBuilder()
               .values(input)
               .project({"true OR (c0 = 1) AS result"})
               .planNode();
    runTest(plan, "SELECT true OR (c0 = 1) AS result FROM tmp");
  }

  void testLogicalAndOrLiteralsAndMixed(
      const std::vector<RowVectorPtr>& input) {
    // Literal-only (exercises LogicalFunction scalar/scalar and broadcast
    // paths).
    auto plan = PlanBuilder()
                    .values(input)
                    .project({"true AND false AS r1", "true OR false AS r2"})
                    .planNode();
    runTest(plan, "SELECT true AND false AS r1, true OR false AS r2 FROM tmp");

    plan = PlanBuilder()
               .values(input)
               .project(
                   {"false AND true AS r1",
                    "false OR true AS r2",
                    "true AND true AS r3",
                    "false OR false AS r4"})
               .planNode();
    runTest(
        plan,
        "SELECT false AND true AS r1, false OR true AS r2, true AND true AS r3, false OR false AS r4 FROM tmp");

    // Literal on the left or right of a column predicate.
    plan = PlanBuilder()
               .values(input)
               .project(
                   {"(c0 = 1) AND true AS r1",
                    "true AND (c0 = 1) AS r2",
                    "(c0 = 1) OR false AS r3",
                    "false OR (c0 = 1) AS r4"})
               .planNode();
    runTest(
        plan,
        "SELECT (c0 = 1) AND true AS r1, true AND (c0 = 1) AS r2, (c0 = 1) OR false AS r3, false OR (c0 = 1) AS r4 FROM tmp");

    // Three-way mix: literals and columns interleaved.
    plan = PlanBuilder()
               .values(input)
               .project(
                   {"(c0 = 1) AND true AND (c1 = 2.0) AS r1",
                    "false OR (c0 = 1) OR (c1 = 2.0) AS r2"})
               .planNode();
    runTest(
        plan,
        "SELECT (c0 = 1) AND true AND (c1 = 2.0) AS r1, false OR (c0 = 1) OR (c1 = 2.0) AS r2 FROM tmp");
  }

  void testYearFunction(const std::vector<RowVectorPtr>& input) {
    // Create a plan with YEAR function
    auto plan =
        PlanBuilder().values(input).project({"YEAR(c2) AS result"}).planNode();

    // Run the test
    runTest(plan, "SELECT YEAR(c2) AS result FROM tmp");
  }

  void testLengthFunction(const std::vector<RowVectorPtr>& input) {
    // Create a plan with LENGTH function
    auto plan = PlanBuilder()
                    .values(input)
                    .project({"LENGTH(c2) AS result"})
                    .planNode();

    // Run the test
    runTest(plan, "SELECT LENGTH(c2) AS result FROM tmp");
  }

  void testCaseWhenOperation(const std::vector<RowVectorPtr>& input) {
    // Create a plan with a CASE WHEN operation
    auto plan =
        PlanBuilder()
            .values(input)
            .project({"CASE WHEN c0 = 0 THEN 1.0 ELSE 0.0 END AS result"})
            .planNode();

    // Run the test
    runTest(
        plan,
        "SELECT CASE WHEN c0 = 0 THEN 1.0 ELSE 0.0 END AS result FROM tmp");
  }

  void testSubstrOperation(const std::vector<RowVectorPtr>& input) {
    // Create a plan with a substr operation
    auto plan = PlanBuilder()
                    .values(input)
                    .project({"substr(c2, 1, 3) AS result"})
                    .planNode();

    // Run the test
    runTest(plan, "SELECT substr(c2, 1, 3) AS result FROM tmp");
  }

  void testLikeOperation(const std::vector<RowVectorPtr>& input) {
    // Create a plan with a like operation
    auto plan = PlanBuilder()
                    .values(input)
                    .project({"c2 LIKE '%test%' AS result"})
                    .planNode();

    // Run the test
    runTest(plan, "SELECT c2 LIKE '%test%' AS result FROM tmp");
  }

  void testAddOperation(const std::vector<RowVectorPtr>& input) {
    auto plan =
        PlanBuilder().values(input).project({"c0 + c1 AS result"}).planNode();
    runTest(plan, "SELECT c0 + c1 AS result FROM tmp");

    plan =
        PlanBuilder().values(input).project({"1.0 + c1 AS result"}).planNode();
    runTest(plan, "SELECT 1.0 + c1 AS result FROM tmp");
  }

  void testSubtractOperation(const std::vector<RowVectorPtr>& input) {
    auto plan =
        PlanBuilder().values(input).project({"c0 - c1 AS result"}).planNode();
    runTest(plan, "SELECT c0 - c1 AS result FROM tmp");

    plan =
        PlanBuilder().values(input).project({"c1 - 1.0 AS result"}).planNode();
    runTest(plan, "SELECT c1 - 1.0 AS result FROM tmp");
  }

  void testMultiplyColumnColumn(const std::vector<RowVectorPtr>& input) {
    auto plan =
        PlanBuilder().values(input).project({"c0 * c1 AS result"}).planNode();
    runTest(plan, "SELECT c0 * c1 AS result FROM tmp");

    plan =
        PlanBuilder().values(input).project({"c1 * 2.0 AS result"}).planNode();
    runTest(plan, "SELECT c1 * 2.0 AS result FROM tmp");
  }

  void testDivideScalarVariants(const std::vector<RowVectorPtr>& input) {
    auto plan =
        PlanBuilder().values(input).project({"c1 / 2.0 AS result"}).planNode();
    runTest(plan, "SELECT c1 / 2.0 AS result FROM tmp");

    plan = PlanBuilder()
               .values(input)
               .project({"100.0 / c1 AS result"})
               .planNode();
    runTest(plan, "SELECT 100.0 / c1 AS result FROM tmp");
  }

  void testModuloOperation(const std::vector<RowVectorPtr>& input) {
    auto plan =
        PlanBuilder().values(input).project({"c0 % 10 AS result"}).planNode();
    runTest(plan, "SELECT c0 % 10 AS result FROM tmp");
  }

  void testLessThanOperation(const std::vector<RowVectorPtr>& input) {
    auto plan =
        PlanBuilder().values(input).project({"c0 < c1 AS result"}).planNode();
    runTest(plan, "SELECT c0 < c1 AS result FROM tmp");

    plan = PlanBuilder().values(input).project({"c0 < 1 AS result"}).planNode();
    runTest(plan, "SELECT c0 < 1 AS result FROM tmp");

    plan = PlanBuilder().values(input).project({"1 < c0 AS result"}).planNode();
    runTest(plan, "SELECT 1 < c0 AS result FROM tmp");
  }

  void testGreaterThanOperation(const std::vector<RowVectorPtr>& input) {
    auto plan =
        PlanBuilder().values(input).project({"c0 > c1 AS result"}).planNode();
    runTest(plan, "SELECT c0 > c1 AS result FROM tmp");

    plan = PlanBuilder().values(input).project({"c0 > 1 AS result"}).planNode();
    runTest(plan, "SELECT c0 > 1 AS result FROM tmp");

    plan = PlanBuilder().values(input).project({"1 > c0 AS result"}).planNode();
    runTest(plan, "SELECT 1 > c0 AS result FROM tmp");
  }

  void testLessThanEqualOperation(const std::vector<RowVectorPtr>& input) {
    auto plan =
        PlanBuilder().values(input).project({"c0 <= c1 AS result"}).planNode();
    runTest(plan, "SELECT c0 <= c1 AS result FROM tmp");

    plan =
        PlanBuilder().values(input).project({"c0 <= 1 AS result"}).planNode();
    runTest(plan, "SELECT c0 <= 1 AS result FROM tmp");

    plan =
        PlanBuilder().values(input).project({"1 <= c0 AS result"}).planNode();
    runTest(plan, "SELECT 1 <= c0 AS result FROM tmp");
  }

  void testGreaterThanEqualOperation(const std::vector<RowVectorPtr>& input) {
    auto plan =
        PlanBuilder().values(input).project({"c0 >= c1 AS result"}).planNode();
    runTest(plan, "SELECT c0 >= c1 AS result FROM tmp");

    plan =
        PlanBuilder().values(input).project({"c0 >= 1 AS result"}).planNode();
    runTest(plan, "SELECT c0 >= 1 AS result FROM tmp");

    plan =
        PlanBuilder().values(input).project({"1 >= c0 AS result"}).planNode();
    runTest(plan, "SELECT 1 >= c0 AS result FROM tmp");
  }

  void testEqualScalarLeft(const std::vector<RowVectorPtr>& input) {
    auto plan =
        PlanBuilder().values(input).project({"1 = c0 AS result"}).planNode();
    runTest(plan, "SELECT 1 = c0 AS result FROM tmp");
  }

  void testNotEqualScalarLeft(const std::vector<RowVectorPtr>& input) {
    auto plan =
        PlanBuilder().values(input).project({"1 <> c0 AS result"}).planNode();
    runTest(plan, "SELECT 1 <> c0 AS result FROM tmp");
  }

  void testNotOperation(const std::vector<RowVectorPtr>& input) {
    // Create a plan with a NOT operation
    auto plan = PlanBuilder()
                    .values(input)
                    .project({"NOT (c0 = 1) AS result"})
                    .planNode();

    // Run the test
    runTest(plan, "SELECT NOT (c0 = 1) AS result FROM tmp");
  }

  void testBetweenOperation(const std::vector<RowVectorPtr>& input) {
    // Create a plan with a BETWEEN operation
    auto plan = PlanBuilder()
                    .values(input)
                    .project({"c0 BETWEEN 1 AND 100 AS result"})
                    .planNode();

    // Run the test
    runTest(plan, "SELECT c0 BETWEEN 1 AND 100 AS result FROM tmp");
  }

  void testMultiInputAndOperation(const std::vector<RowVectorPtr>& input) {
    // Create a plan with multiple AND operations
    auto c2Value = getColValue<StringView>(input, 2, 1).str();
    auto plan = PlanBuilder()
                    .values(input)
                    .project(
                        {"c0 > 1000 AND c0 < 20000 AND c2 = '" + c2Value +
                         "' AS result"})
                    .planNode();

    // Run the test
    runTest(
        plan,
        "SELECT c0 > 1000 AND c0 < 20000 AND c2 = '" + c2Value +
            "' AS result FROM tmp");
  }

  void testMultiInputOrOperation(const std::vector<RowVectorPtr>& input) {
    // Create a plan with multiple OR operations
    auto c2Value = getColValue<StringView>(input, 2, 1).str();
    auto plan = PlanBuilder()
                    .values(input)
                    .project(
                        {"c0 > 16000 OR c0 < 8000 OR c1 = 2.0 OR c2 = '" +
                         c2Value + "' AS result"})
                    .planNode();

    // Run the test
    runTest(
        plan,
        "SELECT c0 > 16000 OR c0 < 8000 OR c1 = 2.0 OR c2 = '" + c2Value +
            "' AS result FROM tmp");
  }

  void testIntegerInOperation(const std::vector<RowVectorPtr>& input) {
    // Create a plan with an IN operation for integers
    std::vector<int32_t> c0Values;
    for (int32_t i = 0; i < 5; i++) {
      c0Values.push_back(getColValue<int32_t>(input, 0, i));
    }
    std::string c0ValuesStr;
    for (size_t i = 0; i < c0Values.size(); ++i) {
      c0ValuesStr += std::to_string(c0Values[i]) + ",";
    }
    c0ValuesStr.pop_back();
    auto plan = PlanBuilder(pool_.get())
                    .values(input)
                    .project({"c0 IN (" + c0ValuesStr + ") AS result"})
                    .planNode();

    // Run the test
    runTest(plan, "SELECT c0 IN (" + c0ValuesStr + ") AS result FROM tmp");
  }

  void testDoubleInOperation(const std::vector<RowVectorPtr>& input) {
    // Create a plan with an IN operation for doubles
    std::vector<double> c1Values;
    for (int32_t i = 0; i < 4; i++) {
      c1Values.push_back(getColValue<double>(input, 1, i));
    }
    std::string c1ValuesStr;
    for (size_t i = 0; i < c1Values.size(); ++i) {
      c1ValuesStr += std::to_string(c1Values[i]) + ",";
    }
    c1ValuesStr.pop_back();
    auto plan = PlanBuilder(pool_.get())
                    .values(input)
                    .project({"c1 IN (" + c1ValuesStr + ") AS result"})
                    .planNode();

    // Run the test
    runTest(plan, "SELECT c1 IN (" + c1ValuesStr + ") AS result FROM tmp");
  }

  void testStringInOperation(const std::vector<RowVectorPtr>& input) {
    // Create a plan with an IN operation for strings
    std::vector<StringView> c2Values;
    for (int32_t i = 0; i < 3; i++) {
      c2Values.push_back(getColValue<StringView>(input, 2, i));
    }
    std::string c2ValuesStr;
    for (size_t i = 0; i < c2Values.size(); ++i) {
      c2ValuesStr += "'" + c2Values[i].str() + "',";
    }
    c2ValuesStr.pop_back();
    auto plan = PlanBuilder(pool_.get())
                    .values(input)
                    .project({"c2 IN (" + c2ValuesStr + ") AS result"})
                    .planNode();

    // Run the test
    runTest(plan, "SELECT c2 IN (" + c2ValuesStr + ") AS result FROM tmp");
  }

  void testMixedInOperation(const std::vector<RowVectorPtr>& input) {
    // Create a plan that combines multiple IN operations
    auto plan =
        PlanBuilder(pool_.get())
            .values(input)
            .project(
                {"c0 IN (1, 2, 3) OR c1 IN (1.5, 2.5) OR c2 IN ('test1', 'test2') AS result"})
            .planNode();

    // Run the test
    runTest(
        plan,
        "SELECT c0 IN (1, 2, 3) OR c1 IN (1.5, 2.5) OR c2 IN ('test1', 'test2') AS result FROM tmp");
  }

  // Asserts that 'c0 IN <inListConstant>' evaluates to NULL on every input
  // row. Built directly via TypedExpr because DuckDB cannot serve as the
  // reference for either an in-list of `CAST(NULL AS INTEGER)` or a null
  // array literal.
  void assertInListYieldsAllNull(
      const std::vector<RowVectorPtr>& input,
      const VectorPtr& inListConstant) {
    auto inListExpr = std::make_shared<core::ConstantTypedExpr>(inListConstant);
    auto field = std::make_shared<core::FieldAccessTypedExpr>(INTEGER(), "c0");
    auto inExpr = std::make_shared<core::CallTypedExpr>(
        BOOLEAN(), std::vector<core::TypedExprPtr>{field, inListExpr}, "in");

    auto plan = PlanBuilder(pool_.get())
                    .values(input)
                    .addNode([&](auto id, auto source) {
                      return std::make_shared<core::ProjectNode>(
                          id,
                          std::vector<std::string>{"result"},
                          std::vector<core::TypedExprPtr>{inExpr},
                          source);
                    })
                    .planNode();

    vector_size_t totalRows = 0;
    for (const auto& batch : input) {
      totalRows += batch->size();
    }
    auto expected = makeNamedRowVector(
        "result", BaseVector::createNullConstant(BOOLEAN(), totalRows, pool()));
    AssertQueryBuilder(plan).assertResults(expected);
  }

  void testStringLiteralExpansion(const std::vector<RowVectorPtr>& input) {
    // Test VARCHAR literal as standalone expression (needs special handling)
    auto plan = PlanBuilder()
                    .values(input)
                    .project({"'literal_value' AS result"})
                    .planNode();

    runTest(plan, "SELECT 'literal_value' AS result FROM tmp");
  }

  void testStringLiteralInComparison(const std::vector<RowVectorPtr>& input) {
    // Test VARCHAR literal within comparison (should work normally)
    auto plan = PlanBuilder()
                    .values(input)
                    .project({"c2 = 'test_value' AS result"})
                    .planNode();

    runTest(plan, "SELECT c2 = 'test_value' AS result FROM tmp");
  }

  void testStringLowerOperation(const std::vector<RowVectorPtr>& input) {
    // Test VARCHAR lower
    auto plan = PlanBuilder()
                    .values(input)
                    .project({"LOWER(c2) = 'test_value' AS result"})
                    .planNode();

    runTest(plan, "SELECT LOWER(c2) = 'test_value' AS result FROM tmp");
  }

  void testStringUpperOperation(const std::vector<RowVectorPtr>& input) {
    // Test VARCHAR upper
    auto plan = PlanBuilder()
                    .values(input)
                    .project({"UPPER(c2) = 'TEST_VALUE' AS result"})
                    .planNode();

    runTest(plan, "SELECT UPPER(c2) = 'TEST_VALUE' AS result FROM tmp");
  }

  void testMixedLiteralProjection(const std::vector<RowVectorPtr>& input) {
    // Test mixing standalone literals with expressions containing literals
    auto plan = PlanBuilder()
                    .values(input)
                    .project(
                        {"'standalone_string' AS str_literal",
                         "42 AS int_literal",
                         "c2 = 'comparison_string' AS bool_result"})
                    .planNode();

    runTest(
        plan,
        "SELECT 'standalone_string' AS str_literal, 42 AS int_literal, c2 = 'comparison_string' AS bool_result FROM tmp");
  }

  void assertFilterIds(
      const std::vector<RowVectorPtr>& input,
      const std::string& filter,
      const std::vector<int32_t>& expectedIds) {
    auto plan = PlanBuilder()
                    .values(input)
                    .filter(filter)
                    .project({"event_id"})
                    .planNode();
    auto expected = makeRowVector({makeFlatVector<int32_t>(expectedIds)});
    assertQuery(plan, expected);
  }

  int32_t toDateDays(const std::string& dateStr) const {
    return DATE()->toDays(dateStr);
  }

  RowVectorPtr runFilterPlan(
      const std::vector<RowVectorPtr>& input,
      const std::string& filter,
      const std::vector<std::string>& projections) {
    auto plan = PlanBuilder()
                    .values(input)
                    .filter(filter)
                    .project(projections)
                    .planNode();
    return AssertQueryBuilder(plan).copyResults(pool());
  }

  void assertFilterMatchesVelox(
      const std::vector<RowVectorPtr>& input,
      const std::string& filter,
      const std::vector<std::string>& projections = {"event_id"}) {
    auto cudfResult = runFilterPlan(input, filter, projections);

    cudf_velox::unregisterCudf();
    auto veloxResult = runFilterPlan(input, filter, projections);
    cudf_velox::registerCudf();
    facebook::velox::test::assertEqualVectors(cudfResult, veloxResult);
  }

  RowVectorPtr runPlan(const core::PlanNodePtr& plan) {
    return AssertQueryBuilder(plan).copyResults(pool());
  }

  void assertPlanMatchesVelox(const core::PlanNodePtr& plan) {
    auto cudfResult = runPlan(plan);
    cudf_velox::unregisterCudf();
    auto veloxResult = runPlan(plan);
    cudf_velox::registerCudf();
    facebook::velox::test::assertEqualVectors(cudfResult, veloxResult);
  }

  void assertProjectMatchesVelox(
      const std::vector<RowVectorPtr>& input,
      const std::vector<std::string>& projections) {
    auto plan = PlanBuilder().values(input).project(projections).planNode();
    assertPlanMatchesVelox(plan);
  }

  // Runs `plan` under `configs` on the CPU and on the GPU and requires the
  // same error of the same class, with `message` in it. A declined batch is
  // re-evaluated through Velox, so the GPU's error is Velox's own.
  void assertGpuRaisesCpuError(
      const core::PlanNodePtr& plan,
      const std::unordered_map<std::string, std::string>& configs,
      const std::string& message) {
    struct Raised {
      std::string message;
      bool userError;
    };
    const auto run = [&]() -> Raised {
      try {
        AssertQueryBuilder(plan).configs(configs).copyResults(pool());
      } catch (const VeloxException& error) {
        return {error.message(), error.isUserError()};
      }
      ADD_FAILURE() << "Expected an error";
      return {"", false};
    };
    cudf_velox::unregisterCudf();
    const auto cpu = run();
    cudf_velox::registerCudf();
    EXPECT_THAT(cpu.message, testing::HasSubstr(message));
    const auto gpu = run();
    EXPECT_EQ(gpu.message, cpu.message);
    EXPECT_EQ(gpu.userError, cpu.userError);
  }

  void runTest(core::PlanNodePtr planNode, const std::string& duckDbSql) {
    SCOPED_TRACE("run without spilling");
    assertQuery(planNode, duckDbSql);
  }

  // Two TIMESTAMP WITH TIME ZONE columns: the same instants in two zones, in
  // both orders since the zone keys sort one way, one row where the instants
  // differ, and a null.
  RowVectorPtr makeTimestampWithTimeZonePairs() {
    const auto losAngeles = tz::getTimeZoneID("America/Los_Angeles");
    const auto utc = tz::getTimeZoneID("UTC");
    return makeRowVector(
        {"c0", "c1"},
        {makeNullableFlatVector<int64_t>(
             {pack(0, losAngeles),
              pack(1'000, losAngeles),
              pack(-1'000, losAngeles),
              pack(1'700'000'000'000, losAngeles),
              pack(5'000, utc),
              pack(1'000, losAngeles),
              std::nullopt},
             TIMESTAMP_WITH_TIME_ZONE()),
         makeNullableFlatVector<int64_t>(
             {pack(0, utc),
              pack(1'000, utc),
              pack(-1'000, utc),
              pack(1'700'000'000'000, utc),
              pack(5'000, losAngeles),
              pack(2'000, utc),
              pack(0, utc)},
             TIMESTAMP_WITH_TIME_ZONE())});
  }

  std::vector<RowVectorPtr> makeVectors(
      const RowTypePtr& rowType,
      int32_t numVectors,
      int32_t rowsPerVector) {
    std::vector<RowVectorPtr> vectors;
    for (int32_t i = 0; i < numVectors; ++i) {
      auto vector = std::dynamic_pointer_cast<RowVector>(
          facebook::velox::test::BatchMaker::createBatch(
              rowType, rowsPerVector, *pool_));
      vectors.push_back(vector);
    }
    return vectors;
  }

  std::vector<RowVectorPtr> makeTimestampExtractVectors() {
    std::vector<std::optional<Timestamp>> timestamps = {
        Timestamp(-14400, 0), // 1969-12-31 20:00:00
        Timestamp(1609459199, 0), // 2020-12-31 23:59:59
        Timestamp(1609459200, 0), // 2021-01-01 00:00:00
        Timestamp(1609718400, 0), // 2021-01-04 00:00:00
        Timestamp(1709183167, 0), // 2024-02-29 05:06:07
        Timestamp(1736942461, 123000000), // 2025-01-15 12:01:01.123
        Timestamp(1738367999, 999000000), // 2025-01-31 23:59:59.999
        std::nullopt};

    std::vector<std::optional<int32_t>> dates = {
        toDateDays("1969-12-31"),
        toDateDays("2020-12-31"),
        toDateDays("2021-01-01"),
        toDateDays("2021-01-04"),
        toDateDays("2024-02-29"),
        toDateDays("2025-01-15"),
        toDateDays("2025-01-31"),
        std::nullopt};

    auto data = makeRowVector(
        {"event_id", "event_ts", "event_date"},
        {makeFlatVector<int32_t>({1, 2, 3, 4, 5, 6, 7, 8}),
         makeNullableFlatVector<Timestamp>(timestamps, TIMESTAMP()),
         makeNullableFlatVector<int32_t>(dates, DATE())});
    return {data};
  }

  folly::Random::DefaultGenerator rng_;
  RowTypePtr rowType_;
};

TEST_F(CudfFilterProjectTest, multiplyOperation) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testMultiplyOperation(vectors);
}

TEST_F(CudfFilterProjectTest, divideOperation) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testDivideOperation(vectors);
}

TEST_F(CudfFilterProjectTest, multiplyAndMinusOperation) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testMultiplyAndMinusOperation(vectors);
}

TEST_F(CudfFilterProjectTest, addOperation) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testAddOperation(vectors);
}

TEST_F(CudfFilterProjectTest, subtractOperation) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testSubtractOperation(vectors);
}

TEST_F(CudfFilterProjectTest, multiplyColumnColumn) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testMultiplyColumnColumn(vectors);
}

TEST_F(CudfFilterProjectTest, divideScalarVariants) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testDivideScalarVariants(vectors);
}

TEST_F(CudfFilterProjectTest, moduloOperation) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testModuloOperation(vectors);
}

TEST_F(CudfFilterProjectTest, equalScalarLeft) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testEqualScalarLeft(vectors);
}

TEST_F(CudfFilterProjectTest, notEqualScalarLeft) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testNotEqualScalarLeft(vectors);
}

TEST_F(CudfFilterProjectTest, stringEqualOperation) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testStringEqualOperation(vectors);
}

TEST_F(CudfFilterProjectTest, stringNotEqualOperation) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testStringNotEqualOperation(vectors);
}

TEST_F(CudfFilterProjectTest, andOperation) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testAndOperation(vectors);
}

TEST_F(CudfFilterProjectTest, orOperation) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testOrOperation(vectors);
}

TEST_F(CudfFilterProjectTest, logicalShortCircuitWithLiterals) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testLogicalShortCircuitWithLiterals(vectors);
}

TEST_F(CudfFilterProjectTest, logicalAndOrLiteralsAndMixed) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testLogicalAndOrLiteralsAndMixed(vectors);
}

TEST_F(CudfFilterProjectTest, lengthFunction) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testLengthFunction(vectors);
}

// GPU SFI reads a child's result as the type the plan gives it, so the child
// has to finalize that result: length() counts characters into INT32 and casts
// to its BIGINT result type only on finalize.
TEST_F(CudfFilterProjectTest, gpuSfiOverLength) {
  auto data = makeRowVector({makeNullableFlatVector<std::string>(
      {"", "a", "abc", std::nullopt, "hello, world"})});
  auto plan = PlanBuilder()
                  .values({data})
                  .project({"bitwise_not(length(c0))"})
                  .planNode();
  auto expected = makeRowVector(
      {makeNullableFlatVector<int64_t>({-1, -2, -4, std::nullopt, -13})});
  AssertQueryBuilder(plan).assertResults(expected);
}

TEST_F(CudfFilterProjectTest, yearFunction) {
  // Update row type to use TIMESTAMP directly
  auto rowType =
      ROW({{"c0", INTEGER()}, {"c1", DOUBLE()}, {"c2", TIMESTAMP()}});

  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType, 2, batchSize);

  // Set timestamp values directly
  for (auto& vector : vectors) {
    auto timestampVector = vector->childAt(2)->asFlatVector<Timestamp>();
    for (vector_size_t i = 0; i < batchSize; ++i) {
      // Set to 2024-03-14 12:34:56
      Timestamp ts(1710415496, 0); // seconds, nanos
      timestampVector->set(i, ts);
    }
  }

  createDuckDbTable(vectors);
  testYearFunction(vectors);
}

TEST_F(CudfFilterProjectTest, timestampLiteralFilter) {
  std::vector<Timestamp> timestamps = {
      Timestamp(1735689599, 0), // 2024-12-31 23:59:59
      Timestamp(1735689600, 0), // 2025-01-01 00:00:00
      Timestamp(1736942400, 0), // 2025-01-15 12:00:00
      Timestamp(1738367999, 0), // 2025-01-31 23:59:59
      Timestamp(1738368000, 0), // 2025-02-01 00:00:00
      Timestamp(1738454400, 0) // 2025-02-02 00:00:00
  };

  auto data = makeRowVector(
      {"event_id", "event_ts"},
      {makeFlatVector<int32_t>({1, 2, 3, 4, 5, 6}),
       makeFlatVector<Timestamp>(timestamps, TIMESTAMP())});
  std::vector<RowVectorPtr> vectors{data};

  auto plan =
      PlanBuilder()
          .values(vectors)
          .filter(
              "event_ts >= TIMESTAMP '2025-01-01 00:00:00' AND event_ts < TIMESTAMP '2025-02-01 00:00:00'")
          .project({"event_id"})
          .planNode();

  auto expected = makeRowVector({makeFlatVector<int32_t>({2, 3, 4})});
  assertQuery(plan, expected);
}

TEST_F(CudfFilterProjectTest, timestampLiteralComparisons) {
  std::vector<Timestamp> timestamps = {
      Timestamp(1735689599, 0), // 2024-12-31 23:59:59
      Timestamp(1735689600, 0), // 2025-01-01 00:00:00
      Timestamp(1736942400, 0), // 2025-01-15 12:00:00
      Timestamp(1738367999, 0), // 2025-01-31 23:59:59
      Timestamp(1738368000, 0), // 2025-02-01 00:00:00
      Timestamp(1738454400, 0) // 2025-02-02 00:00:00
  };

  auto data = makeRowVector(
      {"event_id", "event_ts"},
      {makeFlatVector<int32_t>({1, 2, 3, 4, 5, 6}),
       makeFlatVector<Timestamp>(timestamps, TIMESTAMP())});
  std::vector<RowVectorPtr> vectors{data};

  struct Case {
    std::string filter;
    std::vector<int32_t> expectedIds;
  };
  const std::vector<Case> cases{
      {"event_ts = TIMESTAMP '2025-01-01 00:00:00'", {2}},
      {"event_ts <> TIMESTAMP '2025-01-01 00:00:00'", {1, 3, 4, 5, 6}},
      {"event_ts < TIMESTAMP '2025-01-01 00:00:00'", {1}},
      {"event_ts <= TIMESTAMP '2025-01-01 00:00:00'", {1, 2}},
      {"event_ts > TIMESTAMP '2025-01-31 23:59:59'", {5, 6}},
      {"event_ts >= TIMESTAMP '2025-01-31 23:59:59'", {4, 5, 6}}};

  for (const auto& testCase : cases) {
    SCOPED_TRACE(testCase.filter);
    assertFilterIds(vectors, testCase.filter, testCase.expectedIds);
  }
}

// Comparing a timestamp column against a timestamp literal must work under
// every value cudf.timestamp_unit accepts. Regression test for the
// millisecond and second units, whose constant scalars previously fell
// through to VELOX_FAIL("Unsupported timestamp unit").
TEST_F(CudfFilterProjectTest, timestampLiteralComparisonsAcrossUnits) {
  std::vector<Timestamp> timestamps = {
      Timestamp(1735689599, 0), // 2024-12-31 23:59:59
      Timestamp(1735689600, 0), // 2025-01-01 00:00:00
      Timestamp(1736942400, 0), // 2025-01-15 12:00:00
      Timestamp(1738367999, 0), // 2025-01-31 23:59:59
      Timestamp(1738368000, 0), // 2025-02-01 00:00:00
      Timestamp(1738454400, 0) // 2025-02-02 00:00:00
  };

  auto data = makeRowVector(
      {"event_id", "event_ts"},
      {makeFlatVector<int32_t>({1, 2, 3, 4, 5, 6}),
       makeFlatVector<Timestamp>(timestamps, TIMESTAMP())});
  std::vector<RowVectorPtr> vectors{data};

  struct Case {
    std::string filter;
    std::vector<int32_t> expectedIds;
  };
  const std::vector<Case> cases{
      {"event_ts = TIMESTAMP '2025-01-01 00:00:00'", {2}},
      {"event_ts <> TIMESTAMP '2025-01-01 00:00:00'", {1, 3, 4, 5, 6}},
      {"event_ts < TIMESTAMP '2025-01-01 00:00:00'", {1}},
      {"event_ts <= TIMESTAMP '2025-01-01 00:00:00'", {1, 2}},
      {"event_ts > TIMESTAMP '2025-01-31 23:59:59'", {5, 6}},
      {"event_ts >= TIMESTAMP '2025-01-31 23:59:59'", {4, 5, 6}}};

  struct Unit {
    cudf::type_id id;
    std::string name;
  };
  // event_ts and the literals are whole seconds, so the coarsest unit
  // (seconds) is lossless and the expected result is identical for all units.
  const std::vector<Unit> units{
      {cudf::type_id::TIMESTAMP_SECONDS, "s"},
      {cudf::type_id::TIMESTAMP_MILLISECONDS, "ms"},
      {cudf::type_id::TIMESTAMP_MICROSECONDS, "us"},
      {cudf::type_id::TIMESTAMP_NANOSECONDS, "ns"}};

  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto originalUnit = config.timestampUnit;
  SCOPE_EXIT {
    config.timestampUnit = originalUnit;
  };

  for (const auto& unit : units) {
    config.timestampUnit = unit.id;
    for (const auto& testCase : cases) {
      SCOPED_TRACE("unit=" + unit.name + " filter=" + testCase.filter);
      assertFilterIds(vectors, testCase.filter, testCase.expectedIds);
    }
  }
}

// TIMESTAMP WITH TIME ZONE packs UTC millis over a zone key in one int64, and
// two values naming the same instant in different zones compare equal. cuDF
// sees the column as INT64, so only GPU SFI, which unpacks the instant, may
// compare it. The fixture forbids CPU fallback, so these run on the GPU or
// fail.
TEST_F(CudfFilterProjectTest, timestampWithTimeZoneComparisonsRunOnGpu) {
  auto data = makeTimestampWithTimeZonePairs();

  for (const auto& projection :
       {"c0 = c1",
        "c0 <> c1",
        "c0 < c1",
        "c0 <= c1",
        "c0 > c1",
        "c0 >= c1",
        "c0 between c1 and c1"}) {
    SCOPED_TRACE(projection);
    assertProjectMatchesVelox({data}, {projection});
  }

  for (const auto& filter : {"c0 = c1", "c0 between c1 and c1"}) {
    SCOPED_TRACE(filter);
    assertFilterMatchesVelox({data}, filter, {"c0", "c1"});
  }
}

// Numeric equality on GPU SFI follows Velox: NaN equals NaN, and 0.0 equals
// -0.0.
TEST_F(CudfFilterProjectTest, numericEqualityRunsOnGpuSfi) {
  // Comparisons would otherwise go to the AST evaluator.
  cudf_velox::test_utils::PreferGpuSfi preferGpuSfi;
  constexpr auto kNaN = std::numeric_limits<double>::quiet_NaN();
  auto doubles = makeRowVector({
      makeNullableFlatVector<double>({kNaN, kNaN, 0.0, 1.5, std::nullopt}),
      makeNullableFlatVector<double>({kNaN, 1.0, -0.0, 1.5, 1.0}),
  });
  auto integers = makeRowVector({
      makeNullableFlatVector<int64_t>(
          {std::numeric_limits<int64_t>::min(), 1, 2, std::nullopt}),
      makeNullableFlatVector<int64_t>(
          {std::numeric_limits<int64_t>::min(), 2, 2, 0}),
  });
  for (const auto& data : {doubles, integers}) {
    for (const auto& projection : {"c0 = c1", "c0 <> c1"}) {
      SCOPED_TRACE(projection);
      assertProjectMatchesVelox({data}, {projection});
    }
  }
}

// A cast of TIMESTAMP WITH TIME ZONE would read the packed bits as a number,
// so casts stay on the CPU.
TEST_F(CudfFilterProjectTest, timestampWithTimeZoneCastsRunOnCpu) {
  auto data = makeTimestampWithTimeZonePairs();

  // The operator declines these expressions at plan time, which is observable
  // only when the plan may continue on the CPU.
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto previousFallback = config.allowCpuFallback;
  SCOPE_EXIT {
    config.allowCpuFallback = previousFallback;
  };
  config.allowCpuFallback = true;

  for (const auto& projection :
       {"cast(c0 as varchar)", "cast(c0 as timestamp)"}) {
    SCOPED_TRACE(projection);
    assertProjectMatchesVelox({data}, {projection});
  }

  // Presto has no cast from TIMESTAMP WITH TIME ZONE to BIGINT, so the plan
  // reports the CPU's error rather than handing back the packed bits.
  auto plan =
      PlanBuilder().values({data}).project({"cast(c0 as bigint)"}).planNode();
  VELOX_ASSERT_THROW(
      runPlan(plan), "Cannot cast TIMESTAMP WITH TIME ZONE to BIGINT");
}

// A zone id the Velox database never assigned. Twelve bits can name one, and
// nothing stops a packed value from carrying it.
int16_t absentTimeZoneId() {
  const auto ids = tz::getTimeZoneIDs();
  for (int16_t id = 1; id < ids.back(); ++id) {
    if (!std::binary_search(ids.begin(), ids.end(), id)) {
      return id;
    }
  }
  ADD_FAILURE() << "The Velox time zone database has no hole";
  return -1;
}

// Every check a TIMESTAMP WITH TIME ZONE function can fail on the device
// raises the CPU's error, as a declined row is re-evaluated through Velox:
// tz::locateZone(id) raises a runtime error for a hole, which a TRY must not
// swallow; pack() rejects millis past the twelve-bit shift;
// tz::getTimeZoneID(int32_t) rejects an offset beyond fourteen hours, per row
// and once in initialize() for the constant form; tz::getTimeZoneID(name)
// rejects an unknown name; getTimestampUnit() rejects the unit once, in
// initialize() on the host, where a failed check throws as it does on the CPU.
TEST_F(CudfFilterProjectTest, timestampWithTimeZoneChecksRaiseTheCpuError) {
  const auto hole = absentTimeZoneId();
  const auto utc = tz::getTimeZoneID("UTC");

  // The second row of each pair fails, next to a clean first row.
  auto absentZone = makeRowVector({makeFlatVector<int64_t>(
      {pack(0, utc), pack(1'000, hole)}, TIMESTAMP_WITH_TIME_ZONE())});
  auto doubles = makeRowVector({makeFlatVector<double>({0.0, 1e300})});
  auto offsets = makeRowVector({
      makeFlatVector<double>({0.0, 1.0}),
      makeFlatVector<int64_t>({5, 15}),
      makeFlatVector<int64_t>({30, 0}),
  });
  auto overflowingOffsets = makeRowVector({
      makeFlatVector<double>({0.0, 1.0}),
      makeFlatVector<int64_t>({5, std::numeric_limits<int64_t>::max()}),
      makeFlatVector<int64_t>({30, 0}),
  });

  struct Case {
    RowVectorPtr data;
    const char* projection;
    const char* message;
    bool userError;
  };
  const auto absentMessage =
      fmt::format("Unable to resolve timeZoneID '{}'", hole);
  const std::string overflow{"TimestampWithTimeZone overflow"};
  const std::string offsetRange{"Invalid timezone offset minutes: 900"};
  const std::string unknown{"Unknown time zone: 'Mars/Olympus_Mons'"};
  const std::vector<Case> cases{
      {absentZone, "year(c0)", absentMessage.c_str(), false},
      {absentZone, "second(c0)", absentMessage.c_str(), false},
      {absentZone, "timezone_hour(c0)", absentMessage.c_str(), false},
      {absentZone, "timezone_minute(c0)", absentMessage.c_str(), false},
      {doubles, "from_unixtime(c0, 'UTC')", overflow.c_str(), true},
      {offsets, "from_unixtime(c0, c1, c2)", offsetRange.c_str(), true},
      {doubles, "from_unixtime(c0, 15, 0)", offsetRange.c_str(), true},
      {overflowingOffsets,
       "from_unixtime(c0, c1, c2)",
       "integer overflow: ",
       true},
      {doubles,
       "from_unixtime(c0, 'Mars/Olympus_Mons')",
       unknown.c_str(),
       true},
      {absentZone,
       "at_timezone(c0, 'Mars/Olympus_Mons')",
       unknown.c_str(),
       true},
      {absentZone,
       "date_trunc('millisecond', c0)",
       "millisecond is not a valid TIMESTAMP field",
       true},
  };
  for (const auto& testCase : cases) {
    SCOPED_TRACE(fmt::format("{}: {}", testCase.projection, testCase.message));
    auto plan = PlanBuilder()
                    .values({testCase.data})
                    .project({fmt::format("{} AS out", testCase.projection)})
                    .planNode();
    if (testCase.userError) {
      VELOX_ASSERT_USER_THROW(
          AssertQueryBuilder(plan).copyResults(pool()), testCase.message);
    } else {
      VELOX_ASSERT_RUNTIME_THROW(
          AssertQueryBuilder(plan).copyResults(pool()), testCase.message);
    }
  }

  // Rendered in the session zone, the embedded id is consulted only by the
  // offset functions.
  auto plan = PlanBuilder()
                  .values({absentZone})
                  .project({"year(c0) AS out", "timezone_hour(c0) AS tz"})
                  .planNode();
  VELOX_ASSERT_RUNTIME_THROW(
      AssertQueryBuilder(plan)
          .config(core::QueryConfig::kIgnoreTimeZoneLabel, "true")
          .copyResults(pool()),
      absentMessage);
  auto rendered = PlanBuilder()
                      .values({absentZone})
                      .project({"year(c0) AS out", "hour(c0) AS h"})
                      .planNode();
  AssertQueryBuilder(rendered)
      .config(core::QueryConfig::kIgnoreTimeZoneLabel, "true")
      .config(core::QueryConfig::kSessionTimezone, "Asia/Kathmandu")
      .assertResults(makeRowVector(
          {makeFlatVector<int64_t>({1970, 1970}),
           makeFlatVector<int64_t>({5, 5})}));
}

// The checks the date arithmetic can fail each raise the CPU's error for a
// declined row: a truncation whose local day begins in a gap and a month onto
// a skipped local time (America/Sao_Paulo moved its clocks forward at the
// midnight of 2018-11-04; the interval operators do not move past a gap as
// date_add does), an unknown unit, a unit the overload rejects, a count beyond
// int32 and a result past the type's range.
TEST_F(CudfFilterProjectTest, dateArithmeticChecksRaiseTheCpuError) {
  // 2018-11-04T03:00:00Z, when Sao_Paulo's clocks moved from midnight to one,
  // and the local midnight a month before it.
  constexpr int64_t kSkippedMidnight = 1'541'300'400;
  constexpr int64_t kMonthBefore = 1'538'622'000;
  const std::unordered_map<std::string, std::string> saoPaulo{
      {core::QueryConfig::kSessionTimezone, "America/Sao_Paulo"},
      {core::QueryConfig::kAdjustTimestampToTimezone, "true"},
  };
  const auto utc = tz::getTimeZoneID("UTC");
  // The second row of each input fails, next to a clean first row.
  const auto timestamps = [&](int64_t seconds) {
    return makeRowVector(
        {makeFlatVector<Timestamp>({Timestamp(0, 0), Timestamp(seconds, 0)})});
  };
  auto afterTheGap = timestamps(kSkippedMidnight + 1);
  auto monthBefore = timestamps(kMonthBefore);
  auto ts = timestamps(1'700'000'000);
  auto dates = makeRowVector({makeFlatVector<int32_t>({0, 18'262}, DATE())});
  auto zoned = makeRowVector({makeFlatVector<int64_t>(
      {pack(0, utc), pack(1'000, utc)}, TIMESTAMP_WITH_TIME_ZONE())});
  auto longIntervals = makeRowVector({
      makeFlatVector<int64_t>(
          {pack(0, utc), pack(0, utc)}, TIMESTAMP_WITH_TIME_ZONE()),
      makeFlatVector<int64_t>({1, 4'000'000'000'000'000}, INTERVAL_DAY_TIME()),
  });

  struct Case {
    RowVectorPtr data;
    const char* projection;
    std::unordered_map<std::string, std::string> configs;
    const char* message;
  };
  const std::vector<Case> cases{
      {afterTheGap, "date_trunc('day', c0)", saoPaulo, "is in a gap"},
      {monthBefore, "c0 + INTERVAL 1 MONTH", saoPaulo, "is in a gap"},
      {ts, "date_add('fortnight', 1, c0)", {}, "Unsupported datetime unit"},
      {ts, "date_diff('fortnight', c0, c0)", {}, "Unsupported datetime unit"},
      {ts, "date_trunc('millisecond', c0)", {}, "not a valid TIMESTAMP field"},
      {dates, "date_trunc('hour', c0)", {}, "not a valid DATE field"},
      {dates, "date_add('hour', 1, c0)", {}, "not a valid DATE field"},
      {dates, "date_diff('minute', c0, c0)", {}, "not a valid DATE field"},
      {ts, "date_add('day', 2147483648, c0)", {}, "Value should be in range"},
      {ts, "date_add('year', 2147483647, c0)", {}, "Year is out of range"},
      {zoned, "date_add('year', 2147483647, c0)", {}, "Year is out of range"},
      {dates, "date_add('day', 2147483647, c0)", {}, "Date is out of range"},
      {longIntervals, "c0 + c1", {}, "TimestampWithTimeZone overflow"},
  };
  for (const auto& testCase : cases) {
    SCOPED_TRACE(testCase.projection);
    auto plan = PlanBuilder()
                    .values({testCase.data})
                    .project({fmt::format("{} AS out", testCase.projection)})
                    .planNode();
    assertGpuRaisesCpuError(plan, testCase.configs, testCase.message);
  }
}

// A planner delivers `c0 + INTERVAL 1 MONTH` as a literal of INTERVAL YEAR TO
// MONTH, which GPU SFI reads through a one-row column as it reads any
// literal; a column of the type cannot cross to cuDF, which has no month
// interval. The fixture forbids CPU fallback, so these run on the GPU or fail.
TEST_F(CudfFilterProjectTest, intervalLiteralsRunOnGpu) {
  // 2024-01-31, 2024-02-29 and the epoch, where the end-of-month rules act.
  const auto losAngeles = tz::getTimeZoneID("America/Los_Angeles");
  const std::vector<VectorPtr> columns{
      makeNullableFlatVector<Timestamp>(
          {Timestamp(1'706'659'200, 0),
           Timestamp(1'709'164'800, 123'000'000),
           Timestamp(0, 0),
           std::nullopt}),
      makeNullableFlatVector<int64_t>(
          {pack(1'706'659'200'000, losAngeles),
           pack(1'709'164'800'123, losAngeles),
           pack(0, losAngeles),
           std::nullopt},
          TIMESTAMP_WITH_TIME_ZONE()),
  };
  for (const auto& column : columns) {
    SCOPED_TRACE(column->type()->toString());
    assertPlanMatchesVelox(
        PlanBuilder()
            .values({makeRowVector({column})})
            .project(
                {"c0 + INTERVAL 1 MONTH",
                 "INTERVAL 13 MONTH + c0",
                 "c0 - INTERVAL 12 MONTH",
                 "c0 + INTERVAL 1 DAY",
                 "c0 - INTERVAL 1 MILLISECOND"})
            .planNode());
  }
}

// A TIMESTAMP result the output column's unit cannot hold is declined on the
// device, so the CPU's value stands for the row: from_unixtime(1e18) clamps to
// the last millisecond a Timestamp holds, far past the nanosecond column's
// range. That value then meets the error every out-of-range Timestamp meets on
// its way into a cuDF column, rather than being handed back as other bits.
TEST_F(CudfFilterProjectTest, timestampResultBeyondTheColumnUnitIsTheCpus) {
  auto data = makeRowVector({makeFlatVector<double>({0.0, 1e18, 1.5})});
  auto plan = PlanBuilder()
                  .values({data})
                  .project({"from_unixtime(c0) AS out"})
                  .planNode();
  VELOX_ASSERT_USER_THROW(
      AssertQueryBuilder(plan).copyResults(pool()),
      "Could not convert Timestamp(9223372036854775, 807000000) to "
      "nanoseconds");
}

TEST_F(CudfFilterProjectTest, dateLiteralComparisons) {
  std::vector<int32_t> dates = {
      toDateDays("2024-12-31"),
      toDateDays("2025-01-01"),
      toDateDays("2025-01-15"),
      toDateDays("2025-01-31"),
      toDateDays("2025-02-01"),
  };

  auto data = makeRowVector(
      {"event_id", "event_date"},
      {makeFlatVector<int32_t>({1, 2, 3, 4, 5}),
       makeFlatVector<int32_t>(dates, DATE())});
  std::vector<RowVectorPtr> vectors{data};

  struct Case {
    std::string filter;
    std::vector<int32_t> expectedIds;
  };
  const std::vector<Case> cases{
      {"event_date = DATE '2025-01-01'", {2}},
      {"event_date <> DATE '2025-01-01'", {1, 3, 4, 5}},
      {"event_date < DATE '2025-01-01'", {1}},
      {"event_date <= DATE '2025-01-01'", {1, 2}},
      {"event_date > DATE '2025-01-31'", {5}},
      {"event_date >= DATE '2025-01-31'", {4, 5}},
      {"event_date >= DATE '2025-01-01' AND event_date < DATE '2025-02-01'",
       {2, 3, 4}}};

  for (const auto& testCase : cases) {
    SCOPED_TRACE(testCase.filter);
    assertFilterIds(vectors, testCase.filter, testCase.expectedIds);
  }
}

TEST_F(CudfFilterProjectTest, timestampBetweenAndNullSemantics) {
  std::vector<std::optional<Timestamp>> timestamps = {
      Timestamp(1735689599, 0), // 2024-12-31 23:59:59
      std::nullopt,
      Timestamp(1735689600, 0), // 2025-01-01 00:00:00
      Timestamp(1736942400, 0), // 2025-01-15 12:00:00
      std::nullopt,
      Timestamp(1738367999, 0) // 2025-01-31 23:59:59
  };

  auto data = makeRowVector(
      {"event_id", "event_ts"},
      {makeFlatVector<int32_t>({1, 2, 3, 4, 5, 6}),
       makeNullableFlatVector<Timestamp>(timestamps, TIMESTAMP())});
  std::vector<RowVectorPtr> vectors{data};

  const std::vector<std::string> filters{
      "event_ts BETWEEN TIMESTAMP '2025-01-01 00:00:00' AND TIMESTAMP '2025-01-31 23:59:59'",
      "event_ts NOT BETWEEN TIMESTAMP '2025-01-01 00:00:00' AND TIMESTAMP '2025-01-31 23:59:59'",
      "event_ts IS NULL",
      "event_ts IS NOT NULL",
      "event_ts < TIMESTAMP '2025-01-01 00:00:00'",
      "event_ts >= TIMESTAMP '2025-01-15 12:00:00'"};

  for (const auto& filter : filters) {
    SCOPED_TRACE(filter);
    assertFilterMatchesVelox(vectors, filter);
  }
}

TEST_F(CudfFilterProjectTest, dateBetweenAndNullSemantics) {
  std::vector<std::optional<int32_t>> dates = {
      toDateDays("2024-12-31"),
      std::nullopt,
      toDateDays("2025-01-01"),
      toDateDays("2025-01-15"),
      std::nullopt,
      toDateDays("2025-01-31"),
  };

  auto data = makeRowVector(
      {"event_id", "event_date"},
      {makeFlatVector<int32_t>({1, 2, 3, 4, 5, 6}),
       makeNullableFlatVector<int32_t>(dates, DATE())});
  std::vector<RowVectorPtr> vectors{data};

  const std::vector<std::string> filters{
      "event_date BETWEEN DATE '2025-01-01' AND DATE '2025-01-31'",
      "event_date NOT BETWEEN DATE '2025-01-01' AND DATE '2025-01-31'",
      "event_date IS NULL",
      "event_date IS NOT NULL",
      "event_date < DATE '2025-01-01'",
      "event_date >= DATE '2025-01-15'"};

  for (const auto& filter : filters) {
    SCOPED_TRACE(filter);
    assertFilterMatchesVelox(vectors, filter);
  }
}

TEST_F(CudfFilterProjectTest, datePlusIntervalOneDay) {
  auto data = makeRowVector(
      {"event_date", "interval_val"},
      {makeFlatVector<int32_t>(
           {toDateDays("2025-01-01"),
            toDateDays("2025-02-28"),
            toDateDays("2024-02-29")},
           DATE()),
       makeConstant<int64_t>(kMillisInDay, 3, INTERVAL_DAY_TIME())});
  std::vector<RowVectorPtr> vectors{data};

  auto plan = PlanBuilder()
                  .values(vectors)
                  .project({"plus(event_date, interval_val) AS result"})
                  .planNode();

  auto expected = makeRowVector({makeFlatVector<int32_t>(
      {toDateDays("2025-01-02"),
       toDateDays("2025-03-01"),
       toDateDays("2024-03-01")},
      DATE())});
  assertQuery(plan, expected);
}

TEST_F(CudfFilterProjectTest, datePlusIntervalMultipleDays) {
  auto data = makeRowVector(
      {"event_date", "interval_val"},
      {makeFlatVector<int32_t>(
           {toDateDays("2025-01-01"), toDateDays("2024-02-29")}, DATE()),
       makeConstant<int64_t>(365 * kMillisInDay, 2, INTERVAL_DAY_TIME())});
  std::vector<RowVectorPtr> vectors{data};

  auto plan = PlanBuilder()
                  .values(vectors)
                  .project({"plus(event_date, interval_val) AS result"})
                  .planNode();

  auto expected = makeRowVector({makeFlatVector<int32_t>(
      {toDateDays("2026-01-01"), toDateDays("2025-02-28")}, DATE())});
  assertQuery(plan, expected);
}

TEST_F(CudfFilterProjectTest, datePlusIntervalNegative) {
  auto data = makeRowVector(
      {"event_date", "interval_val"},
      {makeFlatVector<int32_t>(
           {toDateDays("2025-01-10"), toDateDays("2025-03-01")}, DATE()),
       makeConstant<int64_t>(-3 * kMillisInDay, 2, INTERVAL_DAY_TIME())});
  std::vector<RowVectorPtr> vectors{data};

  auto plan = PlanBuilder()
                  .values(vectors)
                  .project({"plus(event_date, interval_val) AS result"})
                  .planNode();

  auto expected = makeRowVector({makeFlatVector<int32_t>(
      {toDateDays("2025-01-07"), toDateDays("2025-02-26")}, DATE())});
  assertQuery(plan, expected);
}

TEST_F(CudfFilterProjectTest, datePlusIntervalZero) {
  auto data = makeRowVector(
      {"event_date", "interval_val"},
      {makeFlatVector<int32_t>({toDateDays("2025-06-15")}, DATE()),
       makeConstant<int64_t>(0, 1, INTERVAL_DAY_TIME())});
  std::vector<RowVectorPtr> vectors{data};

  auto plan = PlanBuilder()
                  .values(vectors)
                  .project({"plus(event_date, interval_val) AS result"})
                  .planNode();

  auto expected = makeRowVector(
      {makeFlatVector<int32_t>({toDateDays("2025-06-15")}, DATE())});
  assertQuery(plan, expected);
}

TEST_F(CudfFilterProjectTest, datePlusIntervalNullHandling) {
  auto data = makeRowVector(
      {"event_date", "interval_val"},
      {makeNullableFlatVector<int32_t>(
           {toDateDays("2025-01-01"), std::nullopt, toDateDays("2025-03-01")},
           DATE()),
       makeNullableFlatVector<int64_t>(
           {kMillisInDay, kMillisInDay, std::nullopt}, INTERVAL_DAY_TIME())});
  std::vector<RowVectorPtr> vectors{data};

  auto plan = PlanBuilder()
                  .values(vectors)
                  .project({"plus(event_date, interval_val) AS result"})
                  .planNode();

  auto expected = makeRowVector({makeNullableFlatVector<int32_t>(
      {toDateDays("2025-01-02"), std::nullopt, std::nullopt}, DATE())});
  assertQuery(plan, expected);
}

// Regression test for the literal-null interval path. Constructing
// DatePlusIntervalFunction with a constant-null interval used to silently
// treat it as +0 days (the validity bit was unconditionally set to true), so
// the row-wise output came back as the input dates instead of NULL.
TEST_F(CudfFilterProjectTest, datePlusIntervalNullLiteral) {
  auto data = makeNamedRowVector(
      "event_date",
      makeFlatVector<int32_t>(
          {toDateDays("2020-01-01"), toDateDays("2020-12-31")}, DATE()));
  std::vector<RowVectorPtr> vectors{data};

  auto plan =
      PlanBuilder()
          .values(vectors)
          .project(
              {"plus(event_date, CAST(NULL AS INTERVAL DAY TO SECOND)) AS result"})
          .planNode();

  auto expected = makeRowVector(
      {makeNullableFlatVector<int32_t>({std::nullopt, std::nullopt}, DATE())});
  assertQuery(plan, expected);
}

TEST_F(CudfFilterProjectTest, datePlusIntervalRejectsSubDayInterval) {
  auto data = makeRowVector(
      {"event_date", "interval_val"},
      {makeFlatVector<int32_t>({toDateDays("2025-01-01")}, DATE()),
       makeConstant<int64_t>(
           kMillisInDay + 12 * kMillisInHour, 1, INTERVAL_DAY_TIME())});
  std::vector<RowVectorPtr> vectors{data};

  auto plan = PlanBuilder()
                  .values(vectors)
                  .project({"plus(event_date, interval_val) AS result"})
                  .planNode();
  VELOX_ASSERT_THROW(
      AssertQueryBuilder(plan).copyResults(pool()),
      "Cannot add hours, minutes, seconds or milliseconds to a date");
}

TEST_F(CudfFilterProjectTest, dateAddDateConstantValue) {
  auto data = makeNamedRowVector(
      "event_date",
      makeNullableFlatVector<int32_t>(
          {toDateDays("2019-02-28"),
           toDateDays("2019-01-30"),
           toDateDays("2019-11-30"),
           toDateDays("2020-02-29"),
           std::nullopt},
          DATE()));
  std::vector<RowVectorPtr> vectors{data};

  const std::vector<std::string> projections{
      "date_add('day', 1, event_date) AS plus_day",
      "date_add('week', 1, event_date) AS plus_week",
      "date_add('month', 13, event_date) AS plus_month",
      "date_add('quarter', 1, event_date) AS plus_quarter",
      "date_add('year', 1, event_date) AS plus_year",
      "date_add('day', -366, event_date) AS minus_day"};

  assertProjectMatchesVelox(vectors, projections);
}

TEST_F(CudfFilterProjectTest, dateAddDateColumnValue) {
  auto data = makeRowVector(
      {"event_date", "amount"},
      {makeNullableFlatVector<int32_t>(
           {toDateDays("2019-02-28"),
            toDateDays("2019-01-30"),
            toDateDays("2020-02-29"),
            std::nullopt,
            toDateDays("2025-01-15")},
           DATE()),
       makeNullableFlatVector<int64_t>({1, 13, -1, 2, std::nullopt})});
  std::vector<RowVectorPtr> vectors{data};

  const std::vector<std::string> projections{
      "date_add('day', amount, event_date) AS plus_day",
      "date_add('week', amount, event_date) AS plus_week",
      "date_add('month', amount, event_date) AS plus_month",
      "date_add('quarter', amount, event_date) AS plus_quarter",
      "date_add('year', amount, event_date) AS plus_year",
      "date_add('week', amount, DATE '2020-01-31') AS literal_date_week",
      "date_add('month', amount, DATE '2020-01-31') AS literal_date_month"};

  assertProjectMatchesVelox(vectors, projections);
}

TEST_F(CudfFilterProjectTest, dateAddDateNullLiteralValue) {
  auto data = makeNamedRowVector(
      "event_date",
      makeFlatVector<int32_t>(
          {toDateDays("2020-01-01"),
           toDateDays("2020-06-15"),
           toDateDays("2020-12-31")},
          DATE()));
  std::vector<RowVectorPtr> vectors{data};

  const std::vector<std::string> projections{
      "date_add('day', CAST(NULL AS BIGINT), event_date) AS plus_day",
      "date_add('year', CAST(NULL AS BIGINT), event_date) AS plus_year"};

  assertProjectMatchesVelox(vectors, projections);
}

TEST_F(CudfFilterProjectTest, dateAddDateNullLiteralDate) {
  auto data =
      makeNamedRowVector("amount", makeFlatVector<int64_t>({1, 13, -1}));
  std::vector<RowVectorPtr> vectors{data};

  const std::vector<std::string> projections{
      "date_add('day', amount, CAST(NULL AS DATE)) AS plus_day",
      "date_add('month', amount, CAST(NULL AS DATE)) AS plus_month"};

  assertProjectMatchesVelox(vectors, projections);
}

// A count beyond int32 raises Velox's own error, whether the count is a
// literal or a column: the GPU declines the row and the CPU reports it.
TEST_F(CudfFilterProjectTest, dateAddDateLiteralValueOutOfRange) {
  auto data = makeNamedRowVector(
      "event_date",
      makeFlatVector<int32_t>({toDateDays("2020-01-01")}, DATE()));

  assertGpuRaisesCpuError(
      PlanBuilder()
          .values({data})
          .project({"date_add('day', 2147483648, event_date) AS r"})
          .planNode(),
      {},
      "Value should be in range");
}

TEST_F(CudfFilterProjectTest, dateAddDateColumnValueOutOfRange) {
  auto data = makeRowVector(
      {"event_date", "amount"},
      {makeFlatVector<int32_t>(
           {toDateDays("2020-01-01"), toDateDays("2020-12-31")}, DATE()),
       makeFlatVector<int64_t>({1, std::numeric_limits<int64_t>::max()})});

  assertGpuRaisesCpuError(
      PlanBuilder()
          .values({data})
          .project({"date_add('day', amount, event_date) AS r"})
          .planNode(),
      {},
      "Value should be in range");
}

TEST_F(CudfFilterProjectTest, dateAddDateNullDateSkipsValueRangeCheck) {
  auto data = makeRowVector(
      {"event_date", "amount"},
      {makeNullableFlatVector<int32_t>(
           {toDateDays("2020-01-01"), std::nullopt, std::nullopt}, DATE()),
       makeFlatVector<int64_t>(
           {1,
            std::numeric_limits<int64_t>::max(),
            std::numeric_limits<int64_t>::min()})});
  std::vector<RowVectorPtr> vectors{data};

  const std::vector<std::string> projections{
      "date_add('day', amount, event_date) AS plus_day",
      "date_add('month', amount, event_date) AS plus_month"};
  assertProjectMatchesVelox(vectors, projections);
}

// A count of weeks that fits an int32 while the days it adds do not: Velox
// raises for the date that leaves the type's range, and so must the GPU.
TEST_F(CudfFilterProjectTest, dateAddDateScaledOverflowRaisesTheCpuError) {
  constexpr int64_t kPositiveWeekOverflow =
      std::numeric_limits<int32_t>::max() / 7LL + 1;
  constexpr int64_t kNegativeWeekOverflow =
      std::numeric_limits<int32_t>::min() / 7LL - 1;

  auto data = makeRowVector(
      {"event_date", "amount"},
      {makeFlatVector<int32_t>({0, 0}, DATE()),
       makeFlatVector<int64_t>(
           {kPositiveWeekOverflow, kNegativeWeekOverflow})});

  for (const auto& projection :
       {"date_add('week', amount, event_date) AS column_value",
        "date_add('week', 306783379, event_date) AS positive_literal",
        "date_add('week', -306783379, event_date) AS negative_literal"}) {
    SCOPED_TRACE(projection);
    assertGpuRaisesCpuError(
        PlanBuilder().values({data}).project({projection}).planNode(),
        {},
        "Date is out of range after arithmetic");
  }
}

TEST_F(CudfFilterProjectTest, dateTruncTimestampUnits) {
  auto vectors = makeTimestampExtractVectors();
  const std::vector<std::string> projections{
      "date_trunc('second', event_ts) AS second",
      "date_trunc('minute', event_ts) AS minute",
      "date_trunc('hour', event_ts) AS hour",
      "date_trunc('day', event_ts) AS day",
      "date_trunc('week', event_ts) AS week",
      "date_trunc('month', event_ts) AS month",
      "date_trunc('quarter', event_ts) AS quarter",
      "date_trunc('year', event_ts) AS year"};

  assertProjectMatchesVelox(vectors, projections);
}

TEST_F(CudfFilterProjectTest, dateTruncDateUnits) {
  auto vectors = makeTimestampExtractVectors();
  const std::vector<std::string> projections{
      "date_trunc('day', event_date) AS day",
      "date_trunc('week', event_date) AS week",
      "date_trunc('month', event_date) AS month",
      "date_trunc('quarter', event_date) AS quarter",
      "date_trunc('year', event_date) AS year"};

  assertProjectMatchesVelox(vectors, projections);
}

TEST_F(CudfFilterProjectTest, dateTruncGroupByOrderBy) {
  auto vectors = makeTimestampExtractVectors();
  const std::vector<std::string> projections{
      "date_trunc('day', event_ts) AS day",
      "date_trunc('month', event_ts) AS month",
      "date_trunc('year', event_ts) AS year"};
  const std::vector<std::string> groupingKeys{"year", "month", "day"};
  const std::vector<std::string> orderByKeys{
      "year ASC NULLS LAST", "month ASC NULLS LAST", "day ASC NULLS LAST"};

  auto plan = PlanBuilder()
                  .values(vectors)
                  .project(projections)
                  .singleAggregation(groupingKeys, {"count(1) AS events"})
                  .orderBy(orderByKeys, false)
                  .planNode();

  assertPlanMatchesVelox(plan);
}

TEST_F(CudfFilterProjectTest, fromUnixtimeMatchesVelox) {
  // Whole seconds, fractions that round down and up, the half-millisecond,
  // the fraction that rolls into the next second, negatives, NaN and NULL,
  // under every unit that holds a millisecond.
  auto input = makeNamedRowVector(
      "seconds",
      makeNullableFlatVector<double>({
          0.0,
          1.0,
          -1.0,
          1736942461.123,
          0.5,
          0.0005,
          0.9995,
          -0.5,
          -1.0005,
          0.0001,
          std::numeric_limits<double>::quiet_NaN(),
          std::nullopt,
      }));
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto originalUnit = config.timestampUnit;
  SCOPE_EXIT {
    config.timestampUnit = originalUnit;
  };
  for (const auto unit :
       {cudf::type_id::TIMESTAMP_MILLISECONDS,
        cudf::type_id::TIMESTAMP_MICROSECONDS,
        cudf::type_id::TIMESTAMP_NANOSECONDS}) {
    SCOPED_TRACE("unit=" + std::to_string(static_cast<int32_t>(unit)));
    config.timestampUnit = unit;
    assertProjectMatchesVelox(
        {input},
        {"from_unixtime(seconds) AS ts",
         "to_unixtime(from_unixtime(seconds)) AS round_trip"});
  }
}

TEST_F(CudfFilterProjectTest, fromUnixtimeBeyondRange) {
  // The millisecond unit holds every CPU result. The microsecond and
  // nanosecond units hold less: a row inside the range matches the CPU, and a
  // row past it fails with a user error. The nanosecond rows are the last
  // millisecond in range and the first past it; the microsecond rows sit a
  // second on either side, since doubles there are 2 ms apart.
  constexpr double kInfinity = std::numeric_limits<double>::infinity();
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto originalUnit = config.timestampUnit;
  SCOPE_EXIT {
    config.timestampUnit = originalUnit;
  };
  auto makeInput = [&](const std::vector<double>& seconds) {
    return makeNamedRowVector("seconds", makeFlatVector<double>(seconds));
  };
  // A null row never reaches the kernel, whatever value its slot holds.
  auto nullSlotPastRange = makeFlatVector<double>({1e300, 0.0});
  nullSlotPastRange->setNull(0, true);
  auto nullRowInput = makeNamedRowVector("seconds", nullSlotPastRange);
  auto assertOutOfRange = [&](double seconds, std::string_view unitName) {
    SCOPED_TRACE(fmt::format("unit={} seconds={}", unitName, seconds));
    auto input = makeNamedRowVector(
        "seconds",
        makeNullableFlatVector<double>({std::nullopt, 0.0, seconds}));
    auto plan = PlanBuilder()
                    .values({input})
                    .project({"from_unixtime(seconds) AS ts"})
                    .planNode();
    // GPU SFI runs Velox's own from_unixtime; storing its result in the cuDF
    // column raises Velox's own error for a value the unit cannot hold.
    VELOX_ASSERT_USER_THROW(
        AssertQueryBuilder(plan).copyResults(pool()),
        fmt::format(") to {}", unitName));
  };

  config.timestampUnit = cudf::type_id::TIMESTAMP_MILLISECONDS;
  assertProjectMatchesVelox(
      {makeInput(
           {kInfinity,
            -kInfinity,
            1e300,
            -1e300,
            1e10,
            9'223'372'036'855.0,
            -9'223'372'036'855.0}),
       nullRowInput},
      {"from_unixtime(seconds) AS ts"});

  config.timestampUnit = cudf::type_id::TIMESTAMP_MICROSECONDS;
  assertProjectMatchesVelox(
      {makeInput({9'223'372'036'854.0, -9'223'372'036'854.0, 1e10}),
       nullRowInput},
      {"from_unixtime(seconds) AS ts"});
  for (const double seconds :
       {9'223'372'036'855.0,
        -9'223'372'036'855.0,
        1e300,
        -1e300,
        kInfinity,
        -kInfinity}) {
    assertOutOfRange(seconds, "microseconds");
  }

  config.timestampUnit = cudf::type_id::TIMESTAMP_NANOSECONDS;
  assertProjectMatchesVelox(
      {makeInput({9'223'372'036.854, -9'223'372'036.854}), nullRowInput},
      {"from_unixtime(seconds) AS ts"});
  for (const double seconds :
       {9'223'372'036.855,
        -9'223'372'036.855,
        1e10,
        1e300,
        -1e300,
        kInfinity,
        -kInfinity}) {
    assertOutOfRange(seconds, "nanoseconds");
  }
}

TEST_F(CudfFilterProjectTest, fromUnixtimeSecondsUnit) {
  // The seconds unit keeps the floor of the seconds of the CPU's millisecond
  // timestamp, so a fraction is dropped after the rounding and the rollover,
  // and the pinned extremes are Timestamp::kMaxSeconds and kMinSeconds.
  constexpr double kInfinity = std::numeric_limits<double>::infinity();
  auto input = makeNamedRowVector(
      "seconds",
      makeNullableFlatVector<double>({
          0.0,
          1.0,
          -1.0,
          1.5,
          -0.5,
          0.9995,
          std::numeric_limits<double>::quiet_NaN(),
          kInfinity,
          -kInfinity,
          1e300,
          std::nullopt,
      }));
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto originalUnit = config.timestampUnit;
  SCOPE_EXIT {
    config.timestampUnit = originalUnit;
  };
  config.timestampUnit = cudf::type_id::TIMESTAMP_SECONDS;
  auto expected = makeRowVector({makeNullableFlatVector<Timestamp>(
      {Timestamp(0, 0),
       Timestamp(1, 0),
       Timestamp(-1, 0),
       Timestamp(1, 0),
       Timestamp(-1, 0),
       Timestamp(1, 0),
       Timestamp(0, 0),
       Timestamp(Timestamp::kMaxSeconds, 0),
       Timestamp(Timestamp::kMinSeconds, 0),
       Timestamp(Timestamp::kMaxSeconds, 0),
       std::nullopt},
      TIMESTAMP())});
  auto plan = PlanBuilder()
                  .values({input})
                  .project({"from_unixtime(seconds) AS ts"})
                  .planNode();
  AssertQueryBuilder(plan).assertResults(expected);
}

TEST_F(CudfFilterProjectTest, toUnixtimeMatchesVelox) {
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto originalUnit = config.timestampUnit;
  SCOPE_EXIT {
    config.timestampUnit = originalUnit;
  };

  // Whole seconds, which every unit carries exactly.
  auto wholeSeconds = makeNamedRowVector(
      "event_ts",
      makeNullableFlatVector<Timestamp>(
          {Timestamp(-14400, 0),
           Timestamp(-1, 0),
           Timestamp(0, 0),
           Timestamp(1609459200, 0),
           std::nullopt},
          TIMESTAMP()));
  for (const auto unit :
       {cudf::type_id::TIMESTAMP_SECONDS,
        cudf::type_id::TIMESTAMP_MILLISECONDS,
        cudf::type_id::TIMESTAMP_MICROSECONDS,
        cudf::type_id::TIMESTAMP_NANOSECONDS}) {
    SCOPED_TRACE("unit=" + std::to_string(static_cast<int32_t>(unit)));
    config.timestampUnit = unit;
    assertProjectMatchesVelox(
        {wholeSeconds}, {"to_unixtime(event_ts) AS seconds"});
  }

  // The fixture timestamps are whole milliseconds, which the millisecond and
  // finer units carry exactly.
  auto vectors = makeTimestampExtractVectors();
  for (const auto unit :
       {cudf::type_id::TIMESTAMP_MILLISECONDS,
        cudf::type_id::TIMESTAMP_MICROSECONDS,
        cudf::type_id::TIMESTAMP_NANOSECONDS}) {
    SCOPED_TRACE("unit=" + std::to_string(static_cast<int32_t>(unit)));
    config.timestampUnit = unit;
    assertProjectMatchesVelox(vectors, {"to_unixtime(event_ts) AS seconds"});
  }
}

TEST_F(CudfFilterProjectTest, toUnixtimeNanosecondFractions) {
  // Under the nanosecond unit a sub-millisecond fraction reaches the GPU.
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto originalUnit = config.timestampUnit;
  SCOPE_EXIT {
    config.timestampUnit = originalUnit;
  };
  config.timestampUnit = cudf::type_id::TIMESTAMP_NANOSECONDS;
  auto input = makeNamedRowVector(
      "ts",
      makeNullableFlatVector<Timestamp>(
          {Timestamp(1, 999'999'999),
           Timestamp(-1, 1),
           Timestamp(0, 1),
           Timestamp(-1, 999'999'999),
           std::nullopt},
          TIMESTAMP()));
  assertProjectMatchesVelox({input}, {"to_unixtime(ts) AS seconds"});
}

TEST_F(CudfFilterProjectTest, extractTimestampComponents) {
  auto vectors = makeTimestampExtractVectors();
  const std::vector<std::string> projections{
      "year(event_ts) AS year",
      "quarter(event_ts) AS quarter",
      "month(event_ts) AS month",
      "week(event_ts) AS week",
      "week_of_year(event_ts) AS week_of_year",
      "day(event_ts) AS day",
      "day_of_week(event_ts) AS day_of_week",
      "dow(event_ts) AS dow",
      "day_of_year(event_ts) AS day_of_year",
      "doy(event_ts) AS doy",
      "year_of_week(event_ts) AS year_of_week",
      "yow(event_ts) AS yow",
      "hour(event_ts) AS hour",
      "minute(event_ts) AS minute",
      "second(event_ts) AS second",
      "millisecond(event_ts) AS millisecond"};

  assertProjectMatchesVelox(vectors, projections);
}

TEST_F(CudfFilterProjectTest, extractDateComponents) {
  auto vectors = makeTimestampExtractVectors();
  const std::vector<std::string> projections{
      "year(event_date) AS year",
      "quarter(event_date) AS quarter",
      "month(event_date) AS month",
      "week(event_date) AS week",
      "week_of_year(event_date) AS week_of_year",
      "day(event_date) AS day",
      "day_of_week(event_date) AS day_of_week",
      "dow(event_date) AS dow",
      "day_of_year(event_date) AS day_of_year",
      "doy(event_date) AS doy",
      "year_of_week(event_date) AS year_of_week",
      "yow(event_date) AS yow",
      "hour(event_date) AS hour",
      "minute(event_date) AS minute",
      "second(event_date) AS second",
      "millisecond(event_date) AS millisecond"};

  assertProjectMatchesVelox(vectors, projections);
}

TEST_F(CudfFilterProjectTest, extractGroupByOrderBy) {
  auto vectors = makeTimestampExtractVectors();
  const std::vector<std::string> projections{
      "year(event_ts) AS year",
      "quarter(event_ts) AS quarter",
      "month(event_ts) AS month",
      "week(event_ts) AS week",
      "day(event_ts) AS day",
      "day_of_week(event_ts) AS dow",
      "day_of_year(event_ts) AS doy",
      "year_of_week(event_ts) AS yow",
      "hour(event_ts) AS hour",
      "minute(event_ts) AS minute",
      "second(event_ts) AS second",
      "millisecond(event_ts) AS millisecond"};

  const std::vector<std::string> groupingKeys{
      "year",
      "quarter",
      "month",
      "week",
      "day",
      "dow",
      "doy",
      "yow",
      "hour",
      "minute",
      "second",
      "millisecond"};

  std::vector<std::string> orderByKeys;
  orderByKeys.reserve(groupingKeys.size());
  for (const auto& key : groupingKeys) {
    orderByKeys.push_back(key + " ASC NULLS LAST");
  }

  auto plan = PlanBuilder()
                  .values(vectors)
                  .project(projections)
                  .singleAggregation(groupingKeys, {"count(1) AS events"})
                  .orderBy(orderByKeys, false)
                  .planNode();

  assertPlanMatchesVelox(plan);
}

// The result mismatches.
TEST_F(CudfFilterProjectTest, caseWhenOperation) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testCaseWhenOperation(vectors);
}

TEST_F(CudfFilterProjectTest, substrOperation) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testSubstrOperation(vectors);
}

TEST_F(CudfFilterProjectTest, likeOperation) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testLikeOperation(vectors);
}

TEST_F(CudfFilterProjectTest, lessThanOperation) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testLessThanOperation(vectors);
}

TEST_F(CudfFilterProjectTest, greaterThanOperation) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testGreaterThanOperation(vectors);
}

TEST_F(CudfFilterProjectTest, lessThanEqualOperation) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testLessThanEqualOperation(vectors);
}

TEST_F(CudfFilterProjectTest, greaterThanEqualOperation) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testGreaterThanEqualOperation(vectors);
}

TEST_F(CudfFilterProjectTest, notOperation) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testNotOperation(vectors);
}

TEST_F(CudfFilterProjectTest, betweenOperation) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testBetweenOperation(vectors);
}

TEST_F(CudfFilterProjectTest, betweenLiteralAndColumnBounds) {
  auto input = makeRowVector(
      {"value", "lower_bound", "upper_bound"},
      {makeNullableFlatVector<double>({0, 1, 5, 9, 10, std::nullopt, 5, 5}),
       makeNullableFlatVector<double>({1, 1, 1, 1, 1, 1, std::nullopt, 1}),
       makeNullableFlatVector<double>({9, 9, 9, 9, 9, 9, 9, std::nullopt})});
  // Exercise BetweenFunction rather than the AST or JIT evaluator.
  cudf_velox::ensureBuiltinExpressionEvaluatorsRegistered();
  auto& registry = cudf_velox::getCudfExpressionEvaluatorRegistry();
  auto& functionEntry = registry.at("function");
  const auto previousEntry = functionEntry;
  std::atomic<size_t> betweenCreations{0};
  SCOPE_EXIT {
    functionEntry = previousEntry;
  };
  functionEntry.create = [create = previousEntry.create, &betweenCreations](
                             const core::TypedExprPtr& expr,
                             const RowTypePtr& rowType,
                             memory::MemoryPool* pool,
                             const core::QueryConfig& config) {
    auto evaluator = create(expr, rowType, pool, config);
    if (expr->isCallKind() &&
        expr->asUnchecked<core::CallTypedExpr>()->name() == "between") {
      ++betweenCreations;
    }
    return evaluator;
  };
  auto highestPriority = functionEntry.priority;
  for (const auto& [name, entry] : registry) {
    if (entry.priority > highestPriority) {
      highestPriority = entry.priority;
    }
  }
  ASSERT_LT(highestPriority, std::numeric_limits<int>::max());
  functionEntry.priority = highestPriority + 1;

  for (const bool literalLower : {true, false}) {
    for (const bool literalUpper : {true, false}) {
      const auto sql = fmt::format(
          "value BETWEEN {} AND {}",
          literalLower ? "1.0" : "lower_bound",
          literalUpper ? "9.0" : "upper_bound");
      SCOPED_TRACE(sql);
      auto plan = PlanBuilder().values({input}).project({sql}).planNode();
      std::vector<std::optional<bool>> expected{
          false, true, true, true, false, std::nullopt, true, true};
      if (!literalLower) {
        expected[6] = std::nullopt;
      }
      if (!literalUpper) {
        expected[7] = std::nullopt;
      }
      betweenCreations = 0;
      AssertQueryBuilder(plan).assertResults(
          makeRowVector({makeNullableFlatVector<bool>(expected)}));
      ASSERT_GT(betweenCreations.load(), 0);
    }
  }
}

TEST_F(CudfFilterProjectTest, multiInputAndOperation) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testMultiInputAndOperation(vectors);
}

TEST_F(CudfFilterProjectTest, multiInputOrOperation) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testMultiInputOrOperation(vectors);
}

TEST_F(CudfFilterProjectTest, integerInOperation) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testIntegerInOperation(vectors);
}

TEST_F(CudfFilterProjectTest, doubleInOperation) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testDoubleInOperation(vectors);
}

TEST_F(CudfFilterProjectTest, stringInOperation) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testStringInOperation(vectors);
}

TEST_F(CudfFilterProjectTest, mixedInOperation) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testMixedInOperation(vectors);
}

TEST_F(CudfFilterProjectTest, nullOnlyInList) {
  auto vectors = makeVectors(rowType_, 2, 1000);
  auto elements = makeNullableFlatVector<int32_t>(
      std::vector<std::optional<int32_t>>{std::nullopt});
  auto inListConstant =
      BaseVector::wrapInConstant(1, 0, makeArrayVector({0}, elements));
  assertInListYieldsAllNull(vectors, inListConstant);
}

TEST_F(CudfFilterProjectTest, nullArrayInList) {
  auto vectors = makeVectors(rowType_, 2, 1000);
  assertInListYieldsAllNull(
      vectors, BaseVector::createNullConstant(ARRAY(INTEGER()), 1, pool()));
}

TEST_F(CudfFilterProjectTest, nullInListDownstreamAggregation) {
  auto vectors = makeVectors(rowType_, 2, 1000);

  auto elements = makeNullableFlatVector<int32_t>(
      std::vector<std::optional<int32_t>>{std::nullopt});
  auto inListConstant =
      BaseVector::wrapInConstant(1, 0, makeArrayVector({0}, elements));
  auto inListExpr = std::make_shared<core::ConstantTypedExpr>(inListConstant);
  auto field = std::make_shared<core::FieldAccessTypedExpr>(INTEGER(), "c0");
  auto inExpr = std::make_shared<core::CallTypedExpr>(
      BOOLEAN(), std::vector<core::TypedExprPtr>{field, inListExpr}, "in");

  auto plan = PlanBuilder(pool_.get())
                  .values(vectors)
                  .addNode([&](auto id, auto source) {
                    return std::make_shared<core::ProjectNode>(
                        id,
                        std::vector<std::string>{"result"},
                        std::vector<core::TypedExprPtr>{inExpr},
                        source);
                  })
                  .singleAggregation({}, {"count(result)"})
                  .planNode();

  auto expected = makeNamedRowVector(
      "a0", makeFlatVector<int64_t>(std::vector<int64_t>{0}));
  AssertQueryBuilder(plan).assertResults(expected);
}

TEST_F(CudfFilterProjectTest, untypedNullInList) {
  auto vectors = makeVectors(rowType_, 2, 1000);
  // `c0 IN (NULL)` parses to an in-list of type ARRAY<UNKNOWN> because the NULL
  // is untyped. This is a null-only list and must yield NULL on every row, the
  // same as an explicitly typed all-null list.
  auto plan = PlanBuilder(pool_.get())
                  .values(vectors)
                  .project({"c0 IN (NULL) AS result"})
                  .planNode();

  vector_size_t totalRows = 0;
  for (const auto& batch : vectors) {
    totalRows += batch->size();
  }
  auto expected = makeNamedRowVector(
      "result", BaseVector::createNullConstant(BOOLEAN(), totalRows, pool()));
  AssertQueryBuilder(plan).assertResults(expected);
}

TEST_F(CudfFilterProjectTest, emptyInList) {
  auto vectors = makeVectors(rowType_, 2, 1000);
  // A genuinely empty in-list is a user error on the CPU path
  // (InPredicate::create). The cuDF path must reject it the same way rather
  // than silently returning NULL.
  auto emptyElements = makeFlatVector<int32_t>(std::vector<int32_t>{});
  auto inListConstant =
      BaseVector::wrapInConstant(1, 0, makeArrayVector({0}, emptyElements));
  auto inListExpr = std::make_shared<core::ConstantTypedExpr>(inListConstant);
  auto field = std::make_shared<core::FieldAccessTypedExpr>(INTEGER(), "c0");
  auto inExpr = std::make_shared<core::CallTypedExpr>(
      BOOLEAN(), std::vector<core::TypedExprPtr>{field, inListExpr}, "in");

  auto plan = PlanBuilder(pool_.get())
                  .values(vectors)
                  .addNode([&](auto id, auto source) {
                    return std::make_shared<core::ProjectNode>(
                        id,
                        std::vector<std::string>{"result"},
                        std::vector<core::TypedExprPtr>{inExpr},
                        source);
                  })
                  .planNode();

  VELOX_ASSERT_THROW(
      AssertQueryBuilder(plan).copyResults(pool()),
      "IN list must not be empty");
}

TEST_F(CudfFilterProjectTest, round) {
  auto data = makeRowVector({makeFlatVector<int64_t>({4123, 456789098})});
  parse::ParseOptions options;
  options.parseIntegerAsBigint = false;
  auto plan = PlanBuilder()
                  .setParseOptions(options)
                  .values({data})
                  .project({"round(c0, 2) as c1"})
                  .planNode();
  AssertQueryBuilder(plan).assertResults(data);
  plan = PlanBuilder()
             .setParseOptions(options)
             .values({data})
             .project({"round(c0) as c1"})
             .planNode();
  AssertQueryBuilder(plan).assertResults(data);

  // Velox's round returns an integral argument unchanged for negative digits,
  // and GPU SFI runs Velox's own body.
  plan = PlanBuilder()
             .setParseOptions(options)
             .values({data})
             .project({"round(c0, -3) as c1"})
             .planNode();
  AssertQueryBuilder(plan).assertResults(data);
}

TEST_F(CudfFilterProjectTest, roundDecimal) {
  parse::ParseOptions options;
  options.parseIntegerAsBigint = false;

  // Note that the underlying cudf::round_decimal function returns
  // a value with the specified scale, and rounds the internal integer
  // value accordingly, e.g. rounding 41.2389 to 2 decimal places
  // results in an internal integer value of 4124 with a scale of 2.
  //
  // When the specified scale is non-zero, Velox inserts extra casts
  // to restore the original scale. However, when the specified scale
  // is zero, Velox does NOT do that, and the result has a scale of 0.

  // Input values 41.2389 and -45.6789 as DECIMAL(10, 4).
  auto decimalData = makeRowVector(
      {makeFlatVector<int64_t>({412389, -456789}, DECIMAL(10, 4))});

  // Round to 2 decimal places.
  // Expected values are 41.24 and -45.68 as DECIMAL(11, 4).
  auto plan = PlanBuilder()
                  .setParseOptions(options)
                  .values({decimalData})
                  .project({"round(c0, 2) as c1"})
                  .planNode();
  auto decimalExpected = makeRowVector(
      {makeFlatVector<int64_t>({412400, -456800}, DECIMAL(11, 4))});
  AssertQueryBuilder(plan).assertResults(decimalExpected);

  // Round to 0 decimal places.
  // Expected values are 41.0 and -46.0 as DECIMAL(7, 0).
  plan = PlanBuilder()
             .setParseOptions(options)
             .values({decimalData})
             .project({"round(c0) as c1"})
             .planNode();
  decimalExpected =
      makeRowVector({makeFlatVector<int64_t>({41, -46}, DECIMAL(7, 0))});
  AssertQueryBuilder(plan).assertResults(decimalExpected);

  // Round to -1 decimal places.
  // Expected values are 40.0 and -50.0 as DECIMAL(11, 4).
  plan = PlanBuilder()
             .setParseOptions(options)
             .values({decimalData})
             .project({"round(c0, -1) as c1"})
             .planNode();
  decimalExpected = makeRowVector(
      {makeFlatVector<int64_t>({400000, -500000}, DECIMAL(11, 4))});
  AssertQueryBuilder(plan).assertResults(decimalExpected);
}

TEST_F(CudfFilterProjectTest, simpleFilter) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  // Create a plan with a simple filter
  auto plan = PlanBuilder()
                  .values(vectors)
                  .filter("c0 > 500")
                  .project({"c0", "c1", "c2"})
                  .planNode();

  // Run the test
  assertQuery(plan, "SELECT c0, c1, c2 FROM tmp WHERE c0 > 500");
}

TEST_F(CudfFilterProjectTest, filterWithProject) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  // Create a plan with filter and project
  auto plan =
      PlanBuilder()
          .values(vectors)
          .filter("c0 > 500")
          .project({"c0 + 2 as doubled", "c1 + 1.0 as incremented", "c2"})
          .planNode();

  // Run the test
  assertQuery(
      plan,
      "SELECT c0 + 2 as doubled, c1 + 1.0 as incremented, c2 FROM tmp WHERE c0 > 500");
}

TEST_F(CudfFilterProjectTest, complexFilter) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  // Create a plan with a complex filter condition
  auto plan = PlanBuilder()
                  .values(vectors)
                  .filter("c0 > 500 AND c1 < 0.5 AND c2 LIKE '%test%'")
                  .project({"c0", "c1", "c2"})
                  .planNode();

  // Run the test
  assertQuery(
      plan,
      "SELECT c0, c1, c2 FROM tmp WHERE c0 > 500 AND c1 < 0.5 AND c2 LIKE '%test%'");
}

TEST_F(CudfFilterProjectTest, filterWithNullValues) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);

  // Add some null values to the vectors
  for (auto& vector : vectors) {
    auto c0Vector = vector->childAt(0)->asFlatVector<int32_t>();
    auto c1Vector = vector->childAt(1)->asFlatVector<double>();
    for (vector_size_t i = 0; i < batchSize; i += 10) {
      c0Vector->setNull(i, true);
      c1Vector->setNull(i, true);
    }
  }

  createDuckDbTable(vectors);

  // Create a plan with filter that handles null values
  auto plan = PlanBuilder()
                  .values(vectors)
                  .filter("c0 IS NOT NULL AND c1 IS NOT NULL")
                  .project({"c0", "c1", "c2"})
                  .planNode();

  // Run the test
  assertQuery(
      plan,
      "SELECT c0, c1, c2 FROM tmp WHERE c0 IS NOT NULL AND c1 IS NOT NULL");
}

TEST_F(CudfFilterProjectTest, filterWithOrCondition) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  // Create a plan with OR condition in filter
  auto plan = PlanBuilder()
                  .values(vectors)
                  .filter("c0 > 500 OR c1 < 0.5")
                  .project({"c0", "c1", "c2"})
                  .planNode();

  // Run the test
  assertQuery(plan, "SELECT c0, c1, c2 FROM tmp WHERE c0 > 500 OR c1 < 0.5");
}

TEST_F(CudfFilterProjectTest, filterWithInCondition) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  // Create a plan with IN condition in filter
  auto plan = PlanBuilder(pool_.get())
                  .values(vectors)
                  .filter("c0 IN (100, 200, 300, 400, 500)")
                  .project({"c0", "c1", "c2"})
                  .planNode();

  // Run the test
  assertQuery(
      plan, "SELECT c0, c1, c2 FROM tmp WHERE c0 IN (100, 200, 300, 400, 500)");
}

TEST_F(CudfFilterProjectTest, filterWithBetweenCondition) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  // Create a plan with BETWEEN condition in filter
  auto plan = PlanBuilder()
                  .values(vectors)
                  .filter("c0 BETWEEN 100 AND 500")
                  .project({"c0", "c1", "c2"})
                  .planNode();

  // Run the test
  assertQuery(plan, "SELECT c0, c1, c2 FROM tmp WHERE c0 BETWEEN 100 AND 500");
}

TEST_F(CudfFilterProjectTest, filterWithStringOperations) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  // Create a plan with string operations in filter
  auto plan = PlanBuilder()
                  .values(vectors)
                  .filter("LENGTH(c2) > 5")
                  .project({"c0", "c1", "c2"})
                  .planNode();

  // Run the test
  assertQuery(plan, "SELECT c0, c1, c2 FROM tmp WHERE LENGTH(c2) > 5");
}

TEST_F(CudfFilterProjectTest, filterWithoutProject) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  // Create a plan with only filter (no projection)
  auto plan =
      PlanBuilder().values(vectors).filter("c0 > 500 AND c1 < 0.5").planNode();

  // Run the test - should return all columns without modification
  assertQuery(plan, "SELECT c0, c1, c2 FROM tmp WHERE c0 > 500 AND c1 < 0.5");
}

TEST_F(CudfFilterProjectTest, filterWithEmptyResult) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  // Create a plan with a filter that should return no rows
  auto plan = PlanBuilder()
                  .values(vectors)
                  .filter("c0 < 0 AND c0 > 1000") // Impossible condition
                  .planNode();

  // Run the test - should return empty result
  assertQuery(plan, "SELECT c0, c1, c2 FROM tmp WHERE c0 < 0 AND c0 > 1000");
}

TEST_F(CudfFilterProjectTest, stringLiteralExpansion) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testStringLiteralExpansion(vectors);
}

TEST_F(CudfFilterProjectTest, stringLiteralInComparison) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testStringLiteralInComparison(vectors);
}

TEST_F(CudfFilterProjectTest, stringLowerOperation) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testStringLowerOperation(vectors);
}

TEST_F(CudfFilterProjectTest, stringUpperOperation) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testStringUpperOperation(vectors);
}

TEST_F(CudfFilterProjectTest, replaceConstantSearchAndReplacement) {
  // Column string with constant search and replacement, including the
  // replace(s, '-', '') shape: matches present, absent, repeated, an empty
  // string row, and a null string row.
  auto data = makeNamedRowVector(
      "s",
      makeNullableFlatVector<std::string>(
          {"2021-01-31",
           "no dashes here",
           "a-b-c-d",
           "-leading-and-trailing-",
           "",
           std::nullopt}));
  std::vector<RowVectorPtr> vectors{data};

  const std::vector<std::string> projections{
      "replace(s, '-', '') AS removed",
      "replace(s, '-', '/') AS slashed",
      "replace(s, 'zzz', 'x') AS absent"};

  assertProjectMatchesVelox(vectors, projections);
}

TEST_F(CudfFilterProjectTest, replaceTwoArgumentRemovesSearch) {
  // The 2-argument form removes every occurrence of the search.
  auto data = makeNamedRowVector(
      "s",
      makeNullableFlatVector<std::string>(
          {"a-b-c", "abc", "---", std::nullopt}));
  std::vector<RowVectorPtr> vectors{data};

  const std::vector<std::string> projections{"replace(s, '-') AS result"};

  assertProjectMatchesVelox(vectors, projections);
}

TEST_F(CudfFilterProjectTest, replaceNullSearchOrReplacement) {
  // A null constant search or replacement yields an all-null result.
  auto data = makeNamedRowVector(
      "s", makeNullableFlatVector<std::string>({"a-b-c", "abc", std::nullopt}));
  std::vector<RowVectorPtr> vectors{data};

  const std::vector<std::string> projections{
      "replace(s, CAST(NULL AS VARCHAR), 'x') AS null_search",
      "replace(s, '-', CAST(NULL AS VARCHAR)) AS null_replacement",
      "replace(s, CAST(NULL AS VARCHAR)) AS null_search_two_arg"};

  assertProjectMatchesVelox(vectors, projections);
}

TEST_F(CudfFilterProjectTest, replaceMultiByteUtf8) {
  // Multi-byte (UTF-8) search and replacement, including a replacement that
  // changes the byte length and a null string row.
  auto data = makeNamedRowVector(
      "s",
      makeNullableFlatVector<std::string>(
          {"café-au-lait",
           "a€b€c",
           "naïve",
           "no multibyte here",
           std::nullopt}));
  std::vector<RowVectorPtr> vectors{data};

  const std::vector<std::string> projections{
      "replace(s, 'é', 'e') AS deaccent",
      "replace(s, '€', 'EUR') AS money",
      "replace(s, 'ï', 'i') AS naive"};

  assertProjectMatchesVelox(vectors, projections);
}

TEST_F(CudfFilterProjectTest, replaceReplacementContainsSearch) {
  // The replacement contains the search: a single left-to-right pass must not
  // re-scan the inserted text.
  auto data = makeNamedRowVector(
      "s",
      makeNullableFlatVector<std::string>(
          {"aaa", "banana", "a", std::nullopt}));
  std::vector<RowVectorPtr> vectors{data};

  const std::vector<std::string> projections{
      "replace(s, 'a', 'aa') AS doubled", "replace(s, 'ana', 'anana') AS grow"};

  assertProjectMatchesVelox(vectors, projections);
}

TEST_F(CudfFilterProjectTest, strposConstantSubstring) {
  // Column string, constant substring: found -> 1-based position, absent ->
  // 0, null string -> null.
  auto data = makeRowVector(
      {"s"},
      {makeNullableFlatVector<std::string>(
          {"database services",
           "no match here",
           "the database",
           "DATABASE",
           std::nullopt})});
  std::vector<RowVectorPtr> vectors{data};

  const std::vector<std::string> projections{
      "strpos(s, 'database') AS pos_found",
      "strpos(s, 'zzz') AS pos_absent",
      "strpos(s, '') AS pos_empty"};

  assertProjectMatchesVelox(vectors, projections);
}

TEST_F(CudfFilterProjectTest, strposColumnSubstring) {
  // Both operands are columns; nulls on either side propagate to null.
  auto data = makeRowVector(
      {"s", "sub"},
      {makeNullableFlatVector<std::string>(
           {"alpha beta gamma",
            "gamma",
            "delta",
            std::nullopt,
            "epsilon zeta"}),
       makeNullableFlatVector<std::string>(
           {"beta", "gamma", "xyz", "delta", std::nullopt})});
  std::vector<RowVectorPtr> vectors{data};

  const std::vector<std::string> projections{"strpos(s, sub) AS result"};

  assertProjectMatchesVelox(vectors, projections);
}

TEST_F(CudfFilterProjectTest, strposConstantString) {
  // Constant string, column substring: exercises the make_column_from_scalar
  // path that sizes the constant string column to the substring column's
  // rows.
  auto data = makeRowVector(
      {"sub"},
      {makeNullableFlatVector<std::string>(
          {"world", "hello", "zzz", std::nullopt})});
  std::vector<RowVectorPtr> vectors{data};

  const std::vector<std::string> projections{
      "strpos('hello world', sub) AS result"};

  assertProjectMatchesVelox(vectors, projections);
}

TEST_F(CudfFilterProjectTest, strposNullConstantSubstring) {
  // Constant NULL substring with a column string: strpos(x, NULL) is NULL for
  // every row. The row count comes from the string column.
  auto data = makeRowVector(
      {"s"}, {makeFlatVector<std::string>({"anything", "here", "goes"})});
  std::vector<RowVectorPtr> vectors{data};

  const std::vector<std::string> projections{
      "strpos(s, CAST(NULL AS VARCHAR)) AS result"};

  assertProjectMatchesVelox(vectors, projections);
}

TEST_F(CudfFilterProjectTest, strposMultibyte) {
  // Positions are character (code-point) based, not byte based, on both the
  // GPU and CPU paths; multi-byte UTF-8 input must agree.
  auto data = makeRowVector(
      {"s"},
      {makeFlatVector<std::string>(
          {"caf\xC3\xA9 latte", // "café latte"
           "na\xC3\xAFve city", // "naïve city"
           "\xE2\x82\xAC"
           "100 note"})}); // "€100 note"
  std::vector<RowVectorPtr> vectors{data};

  const std::vector<std::string> projections{
      "strpos(s, 'latte') AS pos_latte",
      "strpos(s, 'city') AS pos_city",
      "strpos(s, '100') AS pos_100"};

  assertProjectMatchesVelox(vectors, projections);
}

TEST_F(CudfFilterProjectTest, strposLongStrings) {
  // cudf::strings::find searches with one warp per string when the strings
  // average more than 64 bytes, and with one thread per string otherwise.
  const std::string padding(100, 'x');
  auto data = makeRowVector(
      {"s", "sub"},
      {makeNullableFlatVector<std::string>(
           {padding + "needle" + padding,
            padding + "caf\xC3\xA9" + padding, // "café"
            padding,
            std::nullopt}),
       makeFlatVector<std::string>({"needle", "\xC3\xA9", "zzz", "x"})});
  std::vector<RowVectorPtr> vectors{data};

  const std::vector<std::string> projections{
      "strpos(s, sub) AS column_substring",
      "strpos(s, 'needle') AS constant_substring",
      "strpos(s, '') AS empty_substring"};

  assertProjectMatchesVelox(vectors, projections);
}

TEST_F(CudfFilterProjectTest, strposNullConstantString) {
  // Constant NULL string with a column substring: strpos(NULL, x) is NULL for
  // every row. The row count comes from the substring column.
  auto data = makeRowVector(
      {"sub"},
      {makeNullableFlatVector<std::string>({"world", "hello", std::nullopt})});
  std::vector<RowVectorPtr> vectors{data};

  const std::vector<std::string> projections{
      "strpos(CAST(NULL AS VARCHAR), sub) AS result"};

  assertProjectMatchesVelox(vectors, projections);
}

TEST_F(CudfFilterProjectTest, strposAllNullStringColumnSubstring) {
  // Every string is null and the substring is a column, so every result is
  // null (https://github.com/NVIDIA/cudf/issues/25231).
  auto data = makeRowVector(
      {"s", "sub"},
      {makeNullableFlatVector<std::string>({std::nullopt, std::nullopt}),
       makeFlatVector<std::string>({"a", "b"})});
  std::vector<RowVectorPtr> vectors{data};

  const std::vector<std::string> projections{"strpos(s, sub) AS result"};

  assertProjectMatchesVelox(vectors, projections);
}

TEST_F(CudfFilterProjectTest, strposEmptyColumnSubstring) {
  // Every non-null substring is empty, so the substring column holds no
  // characters; an empty substring is found at position 1
  // (https://github.com/NVIDIA/cudf/issues/25231).
  auto data = makeRowVector(
      {"s", "empty", "empty_or_null"},
      {makeNullableFlatVector<std::string>({"abc", "x", "", std::nullopt}),
       makeFlatVector<std::string>({"", "", "", ""}),
       makeNullableFlatVector<std::string>({"", std::nullopt, "", ""})});
  std::vector<RowVectorPtr> vectors{data};

  const std::vector<std::string> projections{
      "strpos(s, empty) AS column_string",
      "strpos(s, empty_or_null) AS with_null_substring",
      "strpos('caf\xC3\xA9', empty) AS constant_string"};

  assertProjectMatchesVelox(vectors, projections);
}

TEST_F(CudfFilterProjectTest, mixedLiteralProjection) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testMixedLiteralProjection(vectors);
}

TEST_F(CudfFilterProjectTest, dereference) {
  auto rowType = ROW(
      {"c0", "c1", "c2", "c3"}, {BIGINT(), INTEGER(), SMALLINT(), DOUBLE()});
  auto vectors = makeVectors(rowType, 10, 100);
  createDuckDbTable(vectors);

  auto plan = PlanBuilder()
                  .values(vectors)
                  .project({"row_constructor(c1, c2) AS c1_c2"})
                  .project({"c1_c2.c1", "c1_c2.c2"})
                  .planNode();
  assertQuery(plan, "SELECT c1, c2 FROM tmp");

  plan = PlanBuilder()
             .values(vectors)
             .project({"row_constructor(c1, c2) AS c1_c2"})
             .filter("c1_c2.c1 % 10 = 5")
             .project({"c1_c2.c1", "c1_c2.c2"})
             .planNode();
  assertQuery(plan, "SELECT c1, c2 FROM tmp WHERE c1 % 10 = 5");
}

TEST_F(CudfFilterProjectTest, dereferenceWithLiteralAndNullFields) {
  vector_size_t batchSize = 128;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  auto plan =
      PlanBuilder()
          .values(vectors)
          .project({"row_constructor(c0, cast(null as integer), 'x') AS r"})
          .project({"r.c1", "r.c2", "r.c3"})
          .planNode();

  assertQuery(plan, "SELECT c0, CAST(NULL AS INTEGER), 'x' FROM tmp");
}

TEST_F(CudfFilterProjectTest, cardinality) {
  auto input = makeArrayVector<int64_t>({{1, 2, 3}, {1, 2}, {}});
  auto data = makeRowVector({input});
  auto plan = PlanBuilder()
                  .values({data})
                  .project({"cardinality(c0) AS result"})
                  .planNode();
  auto expected = makeRowVector({makeFlatVector<int64_t>({3, 2, 0})});
  AssertQueryBuilder(plan).assertResults({expected});
}

TEST_F(CudfFilterProjectTest, split) {
  auto input = makeFlatVector<std::string>(
      {"hello world", "hello world2", "hello hello"});
  auto data = makeRowVector({input});
  createDuckDbTable({data});
  auto plan = PlanBuilder()
                  .values({data})
                  .project({"split(c0, 'hello', 2) AS result"})
                  .planNode();
  auto splitResults = AssertQueryBuilder(plan).copyResults(pool());

  auto calculatedSplitResults = makeRowVector({
      makeArrayVector<std::string>({
          {"", " world"},
          {"", " world2"},
          {"", " hello"},
      }),
  });
  facebook::velox::test::assertEqualVectors(
      splitResults, calculatedSplitResults);
}

TEST_F(CudfFilterProjectTest, cardinalityAndSplitOneByOne) {
  auto input = makeFlatVector<std::string>(
      {"hello world", "hello world2", "hello hello", "does not contain it"});
  auto data = makeRowVector({input});
  auto splitPlan = PlanBuilder()
                       .values({data})
                       .project({"split(c0, 'hello', 2) AS c0"})
                       .planNode();
  auto splitResults = AssertQueryBuilder(splitPlan).copyResults(pool());

  auto calculatedSplitResults = makeRowVector({
      makeArrayVector<std::string>({
          {"", " world"},
          {"", " world2"},
          {"", " hello"},
          {"does not contain it"},
      }),
  });
  facebook::velox::test::assertEqualVectors(
      splitResults, calculatedSplitResults);
  auto cardinalityPlan = PlanBuilder()
                             .values({splitResults})
                             .project({"cardinality(c0) AS result"})
                             .planNode();
  auto expected = makeRowVector({makeFlatVector<int64_t>({2, 2, 2, 1})});
  AssertQueryBuilder(cardinalityPlan).assertResults({expected});
}

// TODO: Requires a fix for the expression evaluator to handle function nesting.
TEST_F(CudfFilterProjectTest, cardinalityAndSplitFused) {
  auto input = makeFlatVector<std::string>(
      {"hello world", "hello world2", "hello hello", "does not contain it"});
  auto data = makeRowVector({input});
  auto plan = PlanBuilder()
                  .values({data})
                  .project({"cardinality(split(c0, 'hello', 2)) AS c0"})
                  .planNode();
  auto expected = makeRowVector({makeFlatVector<int64_t>({2, 2, 2, 1})});
  AssertQueryBuilder(plan).assertResults({expected});
}

// array_join runs inside CudfFilterProject on an array column; CPU fallback
// is off, so the GPU has to produce the rows.
TEST_F(CudfFilterProjectTest, arrayJoin) {
  using Elements = std::vector<std::optional<std::string>>;
  auto input = makeRowVector({makeNullableArrayVector<std::string>({
      Elements{"a", "b", "c"},
      Elements{},
      Elements{"", "d"},
      Elements{"e", std::nullopt},
      std::nullopt,
  })});
  auto plan = PlanBuilder()
                  .values({input})
                  .project({"array_join(c0, ', ') AS joined"})
                  .planNode();
  auto expected = makeRowVector({makeNullableFlatVector<std::string>(
      {"a, b, c", "", ", d", "e", std::nullopt})});
  AssertQueryBuilder(plan).assertResults(expected);
}

TEST_F(CudfFilterProjectTest, negativeSubstr) {
  auto input =
      makeFlatVector<std::string>({"hellobutlonghello", "secondstring"});
  auto data = makeRowVector({input});
  auto negativeSubstrPlan =
      PlanBuilder().values({data}).project({"substr(c0, -2) AS c0"}).planNode();
  auto negativeSubstrResults =
      AssertQueryBuilder(negativeSubstrPlan).copyResults(pool());

  auto calculatedNegativeSubstrResults = makeRowVector({
      makeFlatVector<std::string>({
          "lo",
          "ng",
      }),
  });
  facebook::velox::test::assertEqualVectors(
      negativeSubstrResults, calculatedNegativeSubstrResults);
}

TEST_F(CudfFilterProjectTest, negativeSubstrWithLength) {
  auto input =
      makeFlatVector<std::string>({"hellobutlonghello", "secondstring"});
  auto data = makeRowVector({input});
  auto negativeSubstrWithLengthPlan = PlanBuilder()
                                          .values({data})
                                          .project({"substr(c0, -6, 3) AS c0"})
                                          .planNode();
  auto negativeSubstrWithLengthResults =
      AssertQueryBuilder(negativeSubstrWithLengthPlan).copyResults(pool());

  auto calculatedNegativeSubstrWithLengthResults = makeRowVector({
      makeFlatVector<std::string>({
          "ghe",
          "str",
      }),
  });
  facebook::velox::test::assertEqualVectors(
      negativeSubstrWithLengthResults,
      calculatedNegativeSubstrWithLengthResults);
}

TEST_F(CudfFilterProjectTest, substrWithLength) {
  auto input =
      makeFlatVector<std::string>({"hellobutlonghello", "secondstring"});
  auto data = makeRowVector({input});
  auto substrPlan = PlanBuilder()
                        .values({data})
                        .project({"substr(c0, 1, 3) AS c0"})
                        .planNode();
  auto substrResults = AssertQueryBuilder(substrPlan).copyResults(pool());

  auto calculatedSubstrResults = makeRowVector({
      makeFlatVector<std::string>({
          "hel",
          "sec",
      }),
  });
  facebook::velox::test::assertEqualVectors(
      substrResults, calculatedSubstrResults);
}

TEST_F(CudfFilterProjectTest, coalesceColumnWithLiteral) {
  vector_size_t batchSize = 100;
  auto vectors = makeVectors(rowType_, 1, batchSize);
  // Introduce nulls into c0 to exercise replacement
  auto& vec = vectors[0];
  auto c0Vector = vec->childAt(0)->asFlatVector<int32_t>();
  for (vector_size_t i = 0; i < batchSize; i += 3) {
    c0Vector->setNull(i, true);
  }

  createDuckDbTable(vectors);

  auto plan = PlanBuilder()
                  .values(vectors)
                  .project({"coalesce(c0, 5::INTEGER) AS result"})
                  .planNode();

  runTest(plan, "SELECT coalesce(c0, 5) AS result FROM tmp");
}

TEST_F(CudfFilterProjectTest, coalesceLiteralFirst) {
  vector_size_t batchSize = 100;
  auto vectors = makeVectors(rowType_, 1, batchSize);
  createDuckDbTable(vectors);

  // Literal appears before any column; result should be a constant column.
  auto plan = PlanBuilder()
                  .values(vectors)
                  .project({"coalesce(5::INTEGER, c0) AS result"})
                  .planNode();

  runTest(plan, "SELECT coalesce(5, c0) AS result FROM tmp");
}

TEST_F(CudfFilterProjectTest, coalesceStopsAtFirstLiteral) {
  // Use two integer columns to validate that columns after the literal are
  // ignored.
  auto rowType = ROW({{"c0", INTEGER()}, {"c1", INTEGER()}});
  auto vectors = makeVectors(rowType, 1, 50);
  // Make some c0 nulls to exercise the GPU replace_nulls path.
  auto& vec = vectors[0];
  auto c0 = vec->childAt(0)->asFlatVector<int32_t>();
  for (vector_size_t i = 1; i < vec->size(); i += 4) {
    c0->setNull(i, true);
  }

  createDuckDbTable(vectors);

  // With expression coalesce(c0, 100, c1), rows with null c0 should become 100,
  // regardless of c1. This also verifies we stop at the first literal.
  auto plan = PlanBuilder()
                  .values(vectors)
                  .project({"coalesce(c0, 100::INTEGER, c1) AS result"})
                  .planNode();

  runTest(plan, "SELECT coalesce(c0, 100, c1) AS result FROM tmp");
}

TEST_F(CudfFilterProjectTest, datePlusIntervalColumn) {
  auto data = makeRowVector(
      {"event_date", "interval_val"},
      {makeFlatVector<int32_t>(
           {toDateDays("2025-01-01"),
            toDateDays("2025-02-28"),
            toDateDays("2024-02-29")},
           DATE()),
       makeFlatVector<int64_t>(
           {1 * kMillisInDay, 5 * kMillisInDay, 30 * kMillisInDay},
           INTERVAL_DAY_TIME())});
  std::vector<RowVectorPtr> vectors{data};

  auto plan = PlanBuilder()
                  .values(vectors)
                  .project({"plus(event_date, interval_val) AS result"})
                  .planNode();

  auto expected = makeRowVector({makeFlatVector<int32_t>(
      {toDateDays("2025-01-02"),
       toDateDays("2025-03-05"),
       toDateDays("2024-03-30")},
      DATE())});
  assertQuery(plan, expected);
}

TEST_F(CudfFilterProjectTest, datePlusIntervalConstantLiteral) {
  auto data = makeNamedRowVector(
      "event_date",
      makeFlatVector<int32_t>(
          {toDateDays("2025-01-01"),
           toDateDays("2025-02-28"),
           toDateDays("2024-02-29")},
          DATE()));
  std::vector<RowVectorPtr> vectors{data};

  // Build expression tree programmatically with a constant interval literal,
  // matching how a query planner delivers date + INTERVAL '1' DAY.
  auto dateField =
      std::make_shared<core::FieldAccessTypedExpr>(DATE(), "event_date");
  auto intervalConst = std::make_shared<core::ConstantTypedExpr>(
      INTERVAL_DAY_TIME(), variant(static_cast<int64_t>(kMillisInDay)));
  auto plusExpr = std::make_shared<core::CallTypedExpr>(
      DATE(),
      std::vector<core::TypedExprPtr>{dateField, intervalConst},
      "plus");

  auto plan = PlanBuilder()
                  .values(vectors)
                  .addNode([&](auto nodeId, auto source) {
                    return std::make_shared<core::ProjectNode>(
                        nodeId,
                        std::vector<std::string>{"result"},
                        std::vector<core::TypedExprPtr>{plusExpr},
                        source);
                  })
                  .planNode();

  auto expected = makeRowVector({makeFlatVector<int32_t>(
      {toDateDays("2025-01-02"),
       toDateDays("2025-03-01"),
       toDateDays("2024-03-01")},
      DATE())});
  assertQuery(plan, expected);
}

TEST_F(CudfFilterProjectTest, switchExpr) {
  auto data = makeRowVector(
      {makeFlatVector<double>({45676567.78, 6789098767.90876, -2.34}),
       makeFlatVector<double>({123.4, 124.5, 1678})});
  auto plan =
      PlanBuilder()
          .values({data})
          .project(
              {"CASE WHEN c0 > 0.0 THEN c0 / c1 ELSE cast(null as double) END AS result"})
          .planNode();
  auto result = AssertQueryBuilder(plan).copyResults(pool());

  auto expected = makeRowVector({
      makeNullableFlatVector<double>(
          {45676567.78 / 123.4, 6789098767.90876 / 124.5, std::nullopt}),
  });
  facebook::velox::test::assertEqualVectors(expected, result);
}

TEST_F(CudfFilterProjectTest, switchWithoutElse) {
  // The fixture disables CPU fallback, so these projections must run on GPU.
  auto data = makeRowVector(
      {"flag", "value", "string_value", "decimal_value"},
      {makeNullableFlatVector<bool>({true, false, std::nullopt, true}),
       makeNullableFlatVector<int64_t>({10, 20, 30, std::nullopt}),
       makeNullableFlatVector<std::string>(
           {"one", "two", "three", std::nullopt}),
       makeNullableFlatVector<int64_t>(
           {123, 456, 789, std::nullopt}, DECIMAL(7, 2))});
  auto assertWithoutElse =
      [&](const std::string& thenSql,
          const core::TypedExprPtr& thenExpr,
          const std::vector<std::optional<int64_t>>& values) {
        SCOPED_TRACE(thenSql);
        auto expected =
            makeRowVector({makeNullableFlatVector<int64_t>(values)});
        auto casePlan =
            PlanBuilder()
                .values({data})
                .project({fmt::format("CASE WHEN flag THEN {} END", thenSql)})
                .planNode();
        AssertQueryBuilder(casePlan).assertResults(expected);

        // DuckDB's SQL parser rejects two-argument IF; construct the typed
        // call.
        auto ifExpr = std::make_shared<core::CallTypedExpr>(
            BIGINT(),
            std::vector<core::TypedExprPtr>{
                std::make_shared<core::FieldAccessTypedExpr>(BOOLEAN(), "flag"),
                thenExpr},
            "if");
        auto ifPlan = PlanBuilder()
                          .values({data})
                          .addNode([&](auto nodeId, auto source) {
                            return std::make_shared<core::ProjectNode>(
                                nodeId,
                                std::vector<std::string>{"result"},
                                std::vector<core::TypedExprPtr>{ifExpr},
                                source);
                          })
                          .planNode();
        AssertQueryBuilder(ifPlan).assertResults(expected);
      };

  assertWithoutElse(
      "value",
      std::make_shared<core::FieldAccessTypedExpr>(BIGINT(), "value"),
      {10, std::nullopt, std::nullopt, std::nullopt});
  assertWithoutElse(
      "CAST(7 AS BIGINT)",
      std::make_shared<core::ConstantTypedExpr>(BIGINT(), variant(int64_t{7})),
      {7, std::nullopt, std::nullopt, 7});
  assertWithoutElse(
      "CAST(NULL AS BIGINT)",
      std::make_shared<core::ConstantTypedExpr>(
          BIGINT(), variant::null(TypeKind::BIGINT)),
      {std::nullopt, std::nullopt, std::nullopt, std::nullopt});

  auto typedPlan = PlanBuilder()
                       .values({data})
                       .project({
                           "CASE WHEN flag THEN string_value END",
                           "CASE WHEN flag THEN decimal_value END",
                       })
                       .planNode();
  auto typedExpected = makeRowVector({
      makeNullableFlatVector<std::string>(
          {"one", std::nullopt, std::nullopt, std::nullopt}),
      makeNullableFlatVector<int64_t>(
          {123, std::nullopt, std::nullopt, std::nullopt}, DECIMAL(7, 2)),
  });
  AssertQueryBuilder(typedPlan).assertResults(typedExpected);

  auto plan =
      PlanBuilder()
          .values({data})
          .project({"CASE WHEN flag THEN value ELSE CAST(NULL AS BIGINT) END"})
          .planNode();
  auto expected = makeRowVector({makeNullableFlatVector<int64_t>(
      {10, std::nullopt, std::nullopt, std::nullopt})});
  AssertQueryBuilder(plan).assertResults(expected);
}

TEST_F(CudfFilterProjectTest, switchWithoutElseNestedTypes) {
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto previousFallback = config.allowCpuFallback;
  SCOPE_EXIT {
    config.allowCpuFallback = previousFallback;
  };
  config.allowCpuFallback = true;

  auto data = makeRowVector(
      {"flag", "values", "pair"},
      {makeNullableFlatVector<bool>({true, false, std::nullopt}),
       makeArrayVector<int64_t>({{1, 2}, {3}, {}}),
       makeRowVector({makeFlatVector<int64_t>({10, 20, 30})})});
  auto plan = PlanBuilder()
                  .values({data})
                  .project({
                      "CASE WHEN flag THEN values END AS a",
                      "CASE WHEN flag THEN pair END AS r",
                  })
                  .planNode();

  cudf_velox::unregisterCudf();
  auto cpuResult = AssertQueryBuilder(plan).copyResults(pool());
  cudf_velox::registerCudf();
  auto fallbackResult = AssertQueryBuilder(plan).copyResults(pool());
  facebook::velox::test::assertEqualVectors(cpuResult, fallbackResult);
}

// cast_string_to_floating_point_lenient_inf_nan admits inf and nan in any
// letter case. CastFunction parses the Presto spellings only, so the project
// runs on the CPU under the config.
TEST_F(CudfFilterProjectTest, castFromVarcharLenientInfNanFallsBackToCpu) {
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto previousFallback = config.allowCpuFallback;
  SCOPE_EXIT {
    config.allowCpuFallback = previousFallback;
  };
  config.allowCpuFallback = true;

  auto data = makeRowVector(
      {makeFlatVector<std::string>({"inf", "-Infinity", "nan", "1.5"})});
  auto plan = PlanBuilder()
                  .values({data})
                  .project({"cast(c0 as double) AS result"})
                  .planNode();
  VELOX_ASSERT_USER_THROW(
      AssertQueryBuilder(plan).copyResults(pool()),
      "Cannot cast VARCHAR 'inf' to DOUBLE.");

  constexpr double kInfinity = std::numeric_limits<double>::infinity();
  auto expected = makeRowVector({makeFlatVector<double>(
      {kInfinity, -kInfinity, std::numeric_limits<double>::quiet_NaN(), 1.5})});
  AssertQueryBuilder(plan)
      .config(
          core::QueryConfig::kCastStringToFloatingPointLenientInfNan, "true")
      .assertResults(expected);
}

TEST_F(CudfFilterProjectTest, greatestLeastAllColumns) {
  auto data = makeRowVector({
      makeFlatVector<double>({1.0, 5.0, -3.0}),
      makeFlatVector<double>({4.0, 2.0, -1.0}),
      makeFlatVector<double>({3.0, 3.0, -2.0}),
  });
  createDuckDbTable({data});
  auto plan =
      PlanBuilder()
          .values({data})
          .project({"greatest(c0, c1, c2) AS g", "least(c0, c1, c2) AS l"})
          .planNode();
  assertQuery(plan, "SELECT greatest(c0, c1, c2), least(c0, c1, c2) FROM tmp");
}

TEST_F(CudfFilterProjectTest, greatestLeastMixed) {
  auto data = makeRowVector({
      makeFlatVector<double>({1.0, 10.0, -3.0}),
      makeFlatVector<double>({4.0, 2.0, -1.0}),
  });
  createDuckDbTable({data});
  auto plan =
      PlanBuilder()
          .values({data})
          .project({"greatest(c0, 5.0, c1) AS g", "least(c0, 0.0, c1) AS l"})
          .planNode();
  assertQuery(
      plan, "SELECT greatest(c0, 5.0, c1), least(c0, 0.0, c1) FROM tmp");
}

TEST_F(CudfFilterProjectTest, greatestLeastAllLiterals) {
  auto data = makeRowVector({makeFlatVector<double>({0.0})});
  auto plan =
      PlanBuilder()
          .values({data})
          .project(
              {"greatest(1.0, 3.0, 2.0) AS g", "least(1.0, 3.0, 2.0) AS l"})
          .planNode();
  auto expected = makeRowVector({
      makeFlatVector<double>({3.0}),
      makeFlatVector<double>({1.0}),
  });
  AssertQueryBuilder(plan).assertResults(expected);
}

TEST_F(CudfFilterProjectTest, greatestLeastWithNulls) {
  auto data = makeRowVector({
      makeNullableFlatVector<double>({1.0, std::nullopt, std::nullopt}),
      makeNullableFlatVector<double>({std::nullopt, 2.0, std::nullopt}),
      makeNullableFlatVector<double>({3.0, std::nullopt, std::nullopt}),
  });
  createDuckDbTable({data});
  auto plan =
      PlanBuilder()
          .values({data})
          .project({"greatest(c0, c1, c2) AS g", "least(c0, c1, c2) AS l"})
          .planNode();
  assertQuery(plan, "SELECT greatest(c0, c1, c2), least(c0, c1, c2) FROM tmp");
}

TEST_F(CudfFilterProjectTest, betweenDouble) {
  auto data = makeRowVector({
      makeFlatVector<double>({-1.0, 0.5, 1.5, 3.0}),
  });
  createDuckDbTable({data});
  auto plan = PlanBuilder()
                  .values({data})
                  .project({"c0 BETWEEN 0.0 AND 2.0 AS result"})
                  .planNode();
  assertQuery(plan, "SELECT c0 BETWEEN 0.0 AND 2.0 AS result FROM tmp");
}

// The AST has no 32-bit cast, so a cast to INTEGER must keep INTEGER type
// next to INTEGER literals and columns.
TEST_F(CudfFilterProjectTest, castToIntegerInAst) {
  auto data = makeRowVector(
      {"event_id", "c_bigint", "c_smallint", "c_int"},
      {makeFlatVector<int32_t>({1, 2, 3, 4, 5}),
       makeNullableFlatVector<int64_t>({5, std::nullopt, -5, 5, 7}),
       makeNullableFlatVector<int16_t>({1, 2, std::nullopt, -3, 4}),
       makeNullableFlatVector<int32_t>({1, 4, 2, std::nullopt, 0})});
  parse::ParseOptions options;
  options.parseIntegerAsBigint = false;
  assertPlanMatchesVelox(
      PlanBuilder()
          .setParseOptions(options)
          .values({data})
          .filter("cast(c_bigint AS INTEGER) = 5")
          .project({"event_id"})
          .planNode());
  assertPlanMatchesVelox(
      PlanBuilder()
          .setParseOptions(options)
          .values({data})
          .project(
              {"cast(c_smallint AS INTEGER) + 1 AS a",
               "cast(c_smallint AS INTEGER) + 1 > c_int AS b"})
          .planNode());
}

class CudfSimpleFilterProjectTest : public cudf_velox::CudfFunctionBaseTest {
 protected:
  static void SetUpTestCase() {
    parse::registerTypeResolver();
    functions::prestosql::registerAllScalarFunctions();
    aggregate::prestosql::registerAllAggregateFunctions();
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
    cudf_velox::CudfConfig::getInstance().allowCpuFallback = false;
    cudf_velox::registerCudf();
  }

  static void TearDownTestCase() {
    cudf_velox::unregisterCudf();
  }

  void assertExpressionMatchesCpu(
      const std::string& expr,
      const RowVectorPtr& input,
      const RowTypePtr& rowType) {
    auto exprSet = compileExpression(expr, rowType);
    auto expected =
        functions::test::FunctionBaseTest::evaluate(*exprSet, input);
    // Evaluate the typed expression directly (no exec::Expr SQL round-trip) so
    // computed-ROW dereferences and unnamed ROW fields are preserved.
    auto actual = evaluate(makeTypedExpr(expr, rowType), input);
    facebook::velox::test::assertEqualVectors(expected, actual);
  }

  // Checks that the GPU agrees with the CPU on CAST and TRY_CAST to 'target'
  // of a VARCHAR column holding 'values'.
  void assertCastFromVarcharMatchesCpu(
      const std::string& target,
      const std::vector<std::optional<std::string>>& values) {
    const auto rowType = ROW({{"c0", VARCHAR()}});
    const auto input =
        makeRowVector({makeNullableFlatVector<std::string>(values)});
    assertExpressionMatchesCpu(
        fmt::format("cast(c0 as {})", target), input, rowType);
    assertExpressionMatchesCpu(
        fmt::format("try_cast(c0 as {})", target), input, rowType);
  }

  // Checks that no string in 'values' is a 'target' value: CAST fails on the
  // CPU and on the GPU with an error naming the string, and TRY_CAST gives
  // NULL on both.
  void assertCastFromVarcharRejects(
      const std::string& target,
      const std::vector<std::string>& values) {
    const auto rowType = ROW({{"c0", VARCHAR()}});
    const auto castExpr = fmt::format("cast(c0 as {})", target);
    const auto targetName =
        makeTypedExpr(castExpr, rowType)->type()->toString();
    for (const auto& value : values) {
      SCOPED_TRACE(value);
      const auto input = makeRowVector({makeFlatVector<std::string>({value})});
      const auto message =
          fmt::format("Cannot cast VARCHAR '{}' to {}.", value, targetName);
      auto exprSet = compileExpression(castExpr, rowType);
      VELOX_ASSERT_USER_THROW(
          functions::test::FunctionBaseTest::evaluate(*exprSet, input),
          message);
      VELOX_ASSERT_USER_THROW(
          evaluate(makeTypedExpr(castExpr, rowType), input), message);
    }
    assertExpressionMatchesCpu(
        fmt::format("try_cast(c0 as {})", target),
        makeRowVector({makeNullableFlatVector<std::string>(
            std::vector<std::optional<std::string>>(
                values.begin(), values.end()))}),
        rowType);
  }
};

// Registers the Presto functions on top of the built-in ones for the suite
// and clears them afterwards, so the registry of the next suite starts clean.
class CudfPrestoFunctionTest : public CudfSimpleFilterProjectTest {
 protected:
  static void SetUpTestCase() {
    CudfSimpleFilterProjectTest::SetUpTestCase();
    cudf_velox::registerPrestoFunctions("");
  }

  static void TearDownTestCase() {
    cudf_velox::unregisterFunctions();
    CudfSimpleFilterProjectTest::TearDownTestCase();
  }
};

// Every shape of an array row, joined by a plain, an empty and a multi-byte
// separator, must match the CPU: a null element is skipped, an empty or
// all-null array joins to an empty string and a null array stays null.
TEST_F(CudfPrestoFunctionTest, arrayJoinMatchesCpu) {
  using Elements = std::vector<std::optional<std::string>>;
  auto rowType = ROW({{"c0", ARRAY(VARCHAR())}});
  auto input = makeRowVector({makeNullableArrayVector<std::string>({
      Elements{"a", "b", "c"},
      Elements{},
      Elements{"", "d"},
      Elements{"e", std::nullopt},
      Elements{std::nullopt, "f"},
      Elements{std::nullopt},
      std::nullopt,
      Elements{"g"},
      Elements{"h", "", std::nullopt, "i"},
      Elements{"héllo", std::nullopt, std::nullopt, "longer than twelve bytes"},
  })});
  for (const auto* expr :
       {"array_join(c0, ', ')",
        "array_join(c0, '')",
        "array_join(c0, ' — ')"}) {
    SCOPED_TRACE(expr);
    assertExpressionMatchesCpu(expr, input, rowType);
  }
}

TEST_F(CudfSimpleFilterProjectTest, castToSmallInt) {
  auto castValue = evaluateOnce<int16_t, int32_t>("cast(c0 as smallint)", 12);
  EXPECT_EQ(castValue, 12);
  auto tryCast =
      evaluateOnce<int16_t, int32_t>("try_cast(c0 as smallint)", -214);
  EXPECT_EQ(tryCast, -214);
}

// The GPU casts that follow Presto's rules, from VARCHAR and from TIMESTAMP to
// VARCHAR, are on in a session with the Presto functions registered, and off
// again for the suites that follow once this one unregisters them.
class CudfPrestoCastTest : public CudfSimpleFilterProjectTest {
 protected:
  static void SetUpTestCase() {
    CudfSimpleFilterProjectTest::SetUpTestCase();
    cudf_velox::registerPrestoFunctions(
        cudf_velox::CudfConfig::getInstance().functionNamePrefix);
  }

  static void TearDownTestCase() {
    cudf_velox::unregisterFunctions();
    CudfSimpleFilterProjectTest::TearDownTestCase();
  }

  // Evaluates 'expr' over 'input', a TIMESTAMP column, with the column stored
  // at day resolution, cuDF's TIMESTAMP_DAYS, the way a reader set to that
  // unit stores it.
  VectorPtr evaluateOverDays(
      const std::string& expr,
      const RowVectorPtr& input) {
    auto& config = cudf_velox::CudfConfig::getInstance();
    const auto originalUnit = config.timestampUnit;
    SCOPE_EXIT {
      config.timestampUnit = originalUnit;
    };
    config.timestampUnit = cudf::type_id::TIMESTAMP_SECONDS;
    auto stream = cudf_velox::cudfGlobalStreamPool().get_stream();
    auto mr = cudf_velox::get_output_mr();
    auto columns =
        cudf_velox::with_arrow::toCudfTable(input, pool_.get(), stream, mr)
            ->release();
    columns.front() = cudf::cast(
        columns.front()->view(),
        cudf::data_type{cudf::type_id::TIMESTAMP_DAYS},
        stream,
        mr);
    return evaluate(
        makeTypedExpr(expr, input->rowType()),
        input->rowType(),
        std::make_unique<cudf::table>(std::move(columns)),
        stream);
  }
};

// A DATE or TIMESTAMP cast to VARCHAR prints as the CPU prints it. cuDF's %Y
// covers the years 0 to 9999, so a batch holding a year outside that range,
// negative or five digits long, takes the path that formats the year apart,
// and a day past the calendar cuDF places a day on fails the cast.
TEST_F(CudfPrestoCastTest, castTemporalToVarchar) {
  const auto check = [&](const VectorPtr& values) {
    const auto rowType = ROW("c0", values->type());
    for (const auto* expr :
         {"cast(c0 as varchar)", "try_cast(c0 as varchar)"}) {
      SCOPED_TRACE(expr);
      assertExpressionMatchesCpu(expr, makeRowVector({values}), rowType);
    }
  };

  // Under the default nanosecond unit: 1970-01-01 00:00:00.000, 1969-12-31
  // 23:59:59.999 and 2026-01-02 00:45:00.123, the fraction cut to
  // milliseconds.
  check(
      makeNullableFlatVector<Timestamp>(
          {
              Timestamp(0, 0),
              Timestamp(-1, 999'999'999),
              Timestamp(1'767'314'700, 123'456'789),
              std::nullopt,
          },
          TIMESTAMP()));

  // The years past the nanosecond range take the coarser units the cuDF
  // Parquet reader and cudf.timestamp_unit produce.
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto originalUnit = config.timestampUnit;
  SCOPE_EXIT {
    config.timestampUnit = originalUnit;
  };
  for (const auto unit : {
           cudf::type_id::TIMESTAMP_SECONDS,
           cudf::type_id::TIMESTAMP_MILLISECONDS,
           cudf::type_id::TIMESTAMP_MICROSECONDS,
       }) {
    SCOPED_TRACE(static_cast<int>(unit));
    config.timestampUnit = unit;
    // 0000-01-01, 0001-01-01 and 9999-12-31 23:59:59 all fit %Y.
    check(
        makeNullableFlatVector<Timestamp>(
            {
                Timestamp(-62'167'219'200, 0),
                Timestamp(-62'135'596'800, 0),
                std::nullopt,
                Timestamp(253'402'300'799, 0),
            },
            TIMESTAMP()));
    // 10000-01-01 and -0001-01-01 beside an ordinary row.
    check(
        makeNullableFlatVector<Timestamp>(
            {
                Timestamp(253'402'300'800, 0),
                Timestamp(0, 0),
                std::nullopt,
                Timestamp(-62'198'755'200, 0),
            },
            TIMESTAMP()));
    // 10000-01-01 beside 0001-01-01 leaves the %Y range at the top alone, and
    // -0001-12-31 23:59:59 beside an ordinary row at the bottom alone.
    check(
        makeNullableFlatVector<Timestamp>(
            {
                Timestamp(253'402'300'800, 0),
                Timestamp(-62'135'596'800, 0),
                Timestamp(0, 0),
                std::nullopt,
            },
            TIMESTAMP()));
    check(
        makeNullableFlatVector<Timestamp>(
            {
                Timestamp(-62'167'219'201, 0),
                Timestamp(0, 0),
                std::nullopt,
            },
            TIMESTAMP()));
    // -32768-01-01 and 32767-12-31 are the first and last days of cuDF's
    // 16-bit calendar year; -32769-12-31 23:59:59 and 32768-01-01 lie past it.
    check(
        makeNullableFlatVector<Timestamp>(
            {
                Timestamp(-1'096'225'401'600, 0),
                Timestamp(0, 0),
                std::nullopt,
                Timestamp(971'890'876'800, 0),
                Timestamp(-1'096'225'401'601, 0),
                Timestamp(971'890'963'200, 0),
            },
            TIMESTAMP()));
  }

  // The seconds and milliseconds units reach the edges of the calendar cuDF
  // places a day on: -5877641-06-23, day -2^31, and 5879610-09-09 23:59:59,
  // the last second of day 2^31 - 719469, print as on the CPU, and the second
  // before the first and the day after the last fail the cast.
  for (const auto unit :
       {cudf::type_id::TIMESTAMP_SECONDS,
        cudf::type_id::TIMESTAMP_MILLISECONDS}) {
    SCOPED_TRACE(static_cast<int>(unit));
    config.timestampUnit = unit;
    check(
        makeNullableFlatVector<Timestamp>(
            {
                Timestamp(-185'542'587'187'200, 0),
                Timestamp(0, 0),
                std::nullopt,
                Timestamp(185'480'425'151'999, 0),
            },
            TIMESTAMP()));
    for (const int64_t seconds : {-185'542'587'187'201, 185'480'425'152'000}) {
      SCOPED_TRACE(seconds);
      VELOX_ASSERT_UNSUPPORTED_THROW(
          evaluate(
              makeTypedExpr("cast(c0 as varchar)", ROW("c0", TIMESTAMP())),
              makeRowVector({makeFlatVector<Timestamp>(
                  {Timestamp(seconds, 0), Timestamp(0, 0)})})),
          "Cast to VARCHAR of a TIMESTAMP before day -2147483648 or after "
          "day 2146764179 of 1970-01-01 is not supported on the GPU "
          "(https://github.com/facebookincubator/velox/issues/19785)");
    }
  }

  // Under the microsecond unit the fraction is cut to milliseconds as well:
  // 2026-01-02 00:45:00.123 and 1970-01-01 00:00:00.999.
  config.timestampUnit = cudf::type_id::TIMESTAMP_MICROSECONDS;
  check(
      makeNullableFlatVector<Timestamp>(
          {
              Timestamp(1'767'314'700, 123'456'000),
              Timestamp(0, 999'999'000),
              std::nullopt,
          },
          TIMESTAMP()));

  // 1970-01-01, 1969-12-31, 2026-01-02, 0000-01-01, 0001-01-01 and 9999-12-31.
  const auto dates = makeNullableFlatVector<int32_t>(
      {
          0,
          -1,
          DATE()->toDays("2026-01-02"),
          std::nullopt,
          -719'528,
          -719'162,
          2'932'896,
      },
      DATE());
  check(dates);
  // A batch of nulls spans no year.
  check(makeNullableFlatVector<int32_t>({std::nullopt, std::nullopt}, DATE()));
  // 10000-01-01 and -0001-01-01 beside an ordinary row.
  check(
      makeNullableFlatVector<int32_t>(
          {
              2'932'897,
              0,
              std::nullopt,
              -719'893,
          },
          DATE()));
  // 10000-01-01 beside 0001-01-01 leaves the %Y range at the top alone, and
  // -0001-12-31 beside an ordinary row at the bottom alone.
  check(
      makeNullableFlatVector<int32_t>(
          {2'932'897, -719'162, 0, std::nullopt}, DATE()));
  check(makeNullableFlatVector<int32_t>({-719'529, 0, std::nullopt}, DATE()));
  // -32768-01-01 and 32767-12-31 are the first and last days of cuDF's 16-bit
  // calendar year; -32769-12-31, 32768-01-01 and 33000-01-01 lie past it.
  check(
      makeNullableFlatVector<int32_t>(
          {
              -12'687'794,
              0,
              std::nullopt,
              11'248'737,
              -12'687'795,
              11'248'738,
              11'333'475,
          },
          DATE()));
  // The first day a DATE can hold, -5877641-06-23, and the last day cuDF
  // places on the calendar, 5879610-09-09, print as on the CPU; the day after
  // the latter and the last day a DATE can hold fail the cast.
  check(
      makeNullableFlatVector<int32_t>(
          {
              std::numeric_limits<int32_t>::min(),
              0,
              std::nullopt,
              2'146'764'179,
          },
          DATE()));
  for (const int32_t day :
       {2'146'764'180, std::numeric_limits<int32_t>::max()}) {
    SCOPED_TRACE(day);
    VELOX_ASSERT_UNSUPPORTED_THROW(
        evaluate(
            makeTypedExpr("cast(c0 as varchar)", ROW("c0", DATE())),
            makeRowVector({makeFlatVector<int32_t>({day, 0}, DATE())})),
        "Cast to VARCHAR of a DATE before day -2147483648 or after day "
        "2146764179 of 1970-01-01 is not supported on the GPU "
        "(https://github.com/facebookincubator/velox/issues/19785)");
  }

  // A DATE prints the same under legacy_cast and under a session time zone.
  setLegacyCast(true);
  check(dates);
  setTimezone("Asia/Kolkata");
  check(dates);
}

// A TIMESTAMP column a reader stores at day resolution shares cuDF's
// TIMESTAMP_DAYS with DATE and still prints as a TIMESTAMP.
TEST_F(CudfPrestoCastTest, castTimestampStoredAsDaysToVarchar) {
  // 2026-01-02, 1969-12-31, 0000-01-01 and 10000-01-01 at midnight: whole
  // days, which day resolution holds exactly.
  const auto input = makeRowVector({makeNullableFlatVector<Timestamp>(
      {Timestamp(1'767'312'000, 0),
       Timestamp(-86'400, 0),
       std::nullopt,
       Timestamp(-62'167'219'200, 0),
       Timestamp(253'402'300'800, 0)},
      TIMESTAMP())});
  for (const auto* expr : {"cast(c0 as varchar)", "try_cast(c0 as varchar)"}) {
    SCOPED_TRACE(expr);
    auto exprSet = compileExpression(expr, input->rowType());
    facebook::velox::test::assertEqualVectors(
        functions::test::FunctionBaseTest::evaluate(*exprSet, input),
        evaluateOverDays(expr, input));
  }
}

// The DATE and TIMESTAMP casts to VARCHAR run on the GPU unless the session
// changes the TIMESTAMP's text: legacy_cast prints it with a 'T' separator and
// an unpadded year, and adjust_timestamp_to_session_timezone with a session
// time zone prints it in that zone. A DATE prints the same under both.
TEST_F(CudfPrestoCastTest, castTemporalToVarcharRunsOnGpu) {
  const auto rowType = ROW(
      {{"ts", TIMESTAMP()},
       {"d", DATE()},
       {"zoned", TIMESTAMP_WITH_TIME_ZONE()}});
  const auto runsOnGpu = [&](const std::string& expr,
                             core::QueryCtx* queryCtx) {
    return cudf_velox::canExprRunOnGpu(
        makeTypedExpr(expr, rowType), queryCtx, execCtx_.pool());
  };

  auto* defaults = execCtx_.queryCtx();
  EXPECT_TRUE(runsOnGpu("cast(ts as varchar)", defaults));
  EXPECT_TRUE(runsOnGpu("try_cast(ts as varchar)", defaults));
  EXPECT_TRUE(runsOnGpu("cast(d as varchar)", defaults));
  EXPECT_TRUE(runsOnGpu("length(cast(ts as varchar)) = 23", defaults));
  // JSON is a VARCHAR under another name with its own cast, which quotes the
  // text.
  EXPECT_FALSE(runsOnGpu("cast(ts as json)", defaults));
  EXPECT_FALSE(runsOnGpu("cast(d as json)", defaults));
  // TIMESTAMP WITH TIME ZONE has no cuDF type, so its cast stays on the CPU
  // before any rule below applies.
  EXPECT_FALSE(runsOnGpu("cast(zoned as varchar)", defaults));

  const auto legacy = core::QueryCtx::create(
      nullptr, core::QueryConfig({{core::QueryConfig::kLegacyCast, "true"}}));
  EXPECT_FALSE(runsOnGpu("cast(ts as varchar)", legacy.get()));
  EXPECT_FALSE(runsOnGpu("length(cast(ts as varchar)) = 23", legacy.get()));
  EXPECT_TRUE(runsOnGpu("cast(d as varchar)", legacy.get()));

  const auto zoned = core::QueryCtx::create(
      nullptr,
      core::QueryConfig(
          {{core::QueryConfig::kAdjustTimestampToTimezone, "true"},
           {core::QueryConfig::kSessionTimezone, "Asia/Kolkata"}}));
  EXPECT_FALSE(runsOnGpu("cast(ts as varchar)", zoned.get()));
  EXPECT_TRUE(runsOnGpu("cast(d as varchar)", zoned.get()));

  // Without a session time zone there is nothing to adjust to.
  const auto unzoned = core::QueryCtx::create(
      nullptr,
      core::QueryConfig(
          {{core::QueryConfig::kAdjustTimestampToTimezone, "true"}}));
  EXPECT_TRUE(runsOnGpu("cast(ts as varchar)", unzoned.get()));
}

// A cast from VARCHAR runs on the GPU for the targets CastFunction parses and
// stays on the CPU for the others.
TEST_F(CudfPrestoCastTest, castFromVarcharRunsOnGpu) {
  const auto rowType = ROW({{"c0", VARCHAR()}});
  const auto runsOnGpu = [&](const std::string& expr) {
    return cudf_velox::canExprRunOnGpu(
        makeTypedExpr(expr, rowType), execCtx_.queryCtx(), execCtx_.pool());
  };
  for (const auto* target :
       {"tinyint",
        "smallint",
        "integer",
        "bigint",
        "real",
        "double",
        "boolean"}) {
    SCOPED_TRACE(target);
    EXPECT_TRUE(runsOnGpu(fmt::format("cast(c0 as {})", target)));
    EXPECT_TRUE(runsOnGpu(fmt::format("try_cast(c0 as {})", target)));
    EXPECT_TRUE(runsOnGpu(fmt::format("cast(c0 as {}) is null", target)));
  }
  for (const auto* target :
       {"date", "timestamp", "decimal(10, 2)", "interval day to second"}) {
    SCOPED_TRACE(target);
    EXPECT_FALSE(runsOnGpu(fmt::format("cast(c0 as {})", target)));
  }
  // A cast of a constant folds to a literal unless it fails; a failing one is
  // left to the CPU, which raises its error.
  EXPECT_TRUE(runsOnGpu("cast('1.5' as real)"));
  EXPECT_FALSE(runsOnGpu("cast('abc' as real)"));

  // On the CPU a CAST error never surfaces on a row the rest of the expression
  // settles without the cast, so a CAST beside another non-constant argument
  // stays on the CPU, whichever argument holds the cast, a branch of if or
  // switch included. A TRY_CAST there and a CAST with only non-null constants
  // beside it run on the GPU.
  const auto twoColumns = ROW({{"c0", VARCHAR()}, {"c1", DOUBLE()}});
  const auto runsOnGpuWith = [&](const std::string& expr) {
    return cudf_velox::canExprRunOnGpu(
        makeTypedExpr(expr, twoColumns), execCtx_.queryCtx(), execCtx_.pool());
  };
  EXPECT_FALSE(runsOnGpu("c0 <> '' and cast(c0 as integer) > 0"));
  EXPECT_FALSE(runsOnGpu("cast(c0 as integer) > 0 or c0 = ''"));
  EXPECT_FALSE(
      runsOnGpu("coalesce(try_cast(c0 as integer), cast(c0 as integer))"));
  EXPECT_FALSE(runsOnGpuWith("cast(c0 as double) > c1"));
  EXPECT_FALSE(runsOnGpuWith("cast(c0 as double) + c1 > 0.0"));
  EXPECT_FALSE(runsOnGpuWith("if(cast(c0 as boolean), c1, 0.0)"));
  EXPECT_FALSE(runsOnGpu("if(c0 <> '', cast(c0 as bigint), 0)"));
  EXPECT_FALSE(runsOnGpuWith("if(c1 > 0.0, cast(c0 as double), c1)"));
  EXPECT_FALSE(
      runsOnGpu("if(c0 is null, 0, cast(coalesce(c0, 'x') as bigint))"));
  // DuckDB's parser turns a CASE with one WHEN into if, so the switch node is
  // built by hand.
  const auto parsedIf =
      makeTypedExpr("if(c0 = '', 0, cast(c0 as bigint))", rowType);
  EXPECT_FALSE(
      cudf_velox::canExprRunOnGpu(
          std::make_shared<core::CallTypedExpr>(
              parsedIf->type(), parsedIf->inputs(), "switch"),
          execCtx_.queryCtx(),
          execCtx_.pool()));
  EXPECT_TRUE(runsOnGpu("cast(c0 as double) > 0.0"));
  EXPECT_TRUE(runsOnGpu("cast(c0 as double) is null"));
  EXPECT_TRUE(runsOnGpu("if(cast(c0 as boolean), 1, 0)"));
  EXPECT_TRUE(runsOnGpu("c0 <> '' and try_cast(c0 as integer) > 0"));
  EXPECT_TRUE(runsOnGpuWith("try_cast(c0 as double) > c1"));
  EXPECT_TRUE(runsOnGpu("if(c0 <> '', try_cast(c0 as bigint), 0)"));

  // A NULL constant beside the cast keeps it on the CPU as well: a default-null
  // function returns NULL there and drops any error the cast raised. A non-null
  // constant does not.
  EXPECT_FALSE(runsOnGpu("cast(null as bigint) + cast(c0 as bigint) > 0"));
  EXPECT_FALSE(runsOnGpu("cast(c0 as bigint) + cast(null as bigint) > 0"));
  EXPECT_TRUE(runsOnGpu("cast(c0 as bigint) + 1 > 0"));
  EXPECT_TRUE(runsOnGpu("1 + cast(c0 as bigint) > 0"));

  // A join filter is optimized before its check, so a cast of a literal folds
  // away; a CAST of a column keeps the join on the CPU and a TRY_CAST does not.
  const auto joinFilterRunsOnGpu = [&](const std::string& expr) {
    return cudf_velox::canJoinFilterRunOnGpu(
        makeTypedExpr(expr, twoColumns), execCtx_.queryCtx(), execCtx_.pool());
  };
  EXPECT_TRUE(joinFilterRunsOnGpu("c1 > cast('1.5' as double)"));
  EXPECT_FALSE(joinFilterRunsOnGpu("cast(c0 as double) > c1"));
  EXPECT_TRUE(joinFilterRunsOnGpu("try_cast(c0 as double) > c1"));

  // JSON is of VARCHAR kind but has its own cast operator on the CPU.
  const auto jsonRowType = ROW({{"c0", JSON()}});
  for (const auto* target : {"bigint", "double", "boolean"}) {
    SCOPED_TRACE(target);
    EXPECT_FALSE(
        cudf_velox::canExprRunOnGpu(
            makeTypedExpr(fmt::format("cast(c0 as {})", target), jsonRowType),
            execCtx_.queryCtx(),
            execCtx_.pool()));
  }

  // legacy_cast selects rules CastFunction does not implement.
  auto legacyQueryCtx = core::QueryCtx::create(
      nullptr, core::QueryConfig({{core::QueryConfig::kLegacyCast, "true"}}));
  EXPECT_FALSE(
      cudf_velox::canExprRunOnGpu(
          makeTypedExpr("cast(c0 as integer)", rowType),
          legacyQueryCtx.get(),
          execCtx_.pool()));

  // cast_string_to_floating_point_lenient_inf_nan admits spellings of infinity
  // and NaN that CastFunction rejects; it changes only the casts to REAL and
  // DOUBLE.
  auto lenientQueryCtx = core::QueryCtx::create(
      nullptr,
      core::QueryConfig(
          {{core::QueryConfig::kCastStringToFloatingPointLenientInfNan,
            "true"}}));
  const auto runsOnGpuLenient = [&](const std::string& expr) {
    return cudf_velox::canExprRunOnGpu(
        makeTypedExpr(expr, rowType), lenientQueryCtx.get(), execCtx_.pool());
  };
  EXPECT_FALSE(runsOnGpuLenient("cast(c0 as real)"));
  EXPECT_FALSE(runsOnGpuLenient("cast(c0 as double)"));
  EXPECT_FALSE(runsOnGpuLenient("try_cast(c0 as double) is null"));
  EXPECT_TRUE(runsOnGpuLenient("cast(c0 as integer)"));
  EXPECT_TRUE(runsOnGpuLenient("try_cast(c0 as boolean)"));
}

TEST_F(CudfPrestoCastTest, castFromVarcharToIntegral) {
  // An optional sign and digits, around which Velox trims ASCII whitespace and
  // control characters.
  const std::vector<std::optional<std::string>> values = {
      "7",
      "-8",
      "+5",
      "0",
      "-0",
      "00012",
      "127",
      "-128",
      " 12 ",
      "\t7\n",
      "\x01"
      "9"
      "\x1f",
      std::nullopt};
  for (const auto* target : {"tinyint", "smallint", "integer", "bigint"}) {
    SCOPED_TRACE(target);
    assertCastFromVarcharMatchesCpu(target, values);
  }
  assertCastFromVarcharMatchesCpu("smallint", {"128", "32767", "-32768"});
  assertCastFromVarcharMatchesCpu(
      "integer", {"32768", "2147483647", "-2147483648"});
  assertCastFromVarcharMatchesCpu(
      "bigint", {"2147483648", "9223372036854775807", "-9223372036854775808"});

  // Fractions and exponents, other characters, nothing but whitespace, and
  // anything non-ASCII, Unicode spaces included.
  const std::vector<std::string> rejected = {
      "1.5",
      "1.",
      "1e3",
      "abc",
      "",
      " ",
      "12abc",
      "1 2",
      "+",
      "-",
      "++5",
      "0x1A",
      "1,000",
      "1_000",
      "\u00a0"
      "12",
      "\u2003"
      "42"
      "\u2029",
      "１２",
      "12 "
      "\x80",
      "12\t"
      "\x80",
      "12 "
      "\x80"
      " "};
  for (const auto* target : {"tinyint", "smallint", "integer", "bigint"}) {
    SCOPED_TRACE(target);
    assertCastFromVarcharRejects(target, rejected);
  }
  // Out of range, including a magnitude that begins with the type's minimum.
  assertCastFromVarcharRejects("tinyint", {"128", "-129", "-1280", "-1281"});
  assertCastFromVarcharRejects("smallint", {"32768", "-32769", "-327681"});
  assertCastFromVarcharRejects(
      "integer", {"2147483648", "-2147483649", "-21474836481"});
  assertCastFromVarcharRejects(
      "bigint",
      {"9223372036854775808", "-9223372036854775809", "-92233720368547758081"});
}

TEST_F(CudfPrestoCastTest, castFromVarcharToFloatingPoint) {
  // Decimal and scientific literals with the ASCII whitespace Presto skips
  // around them, the exact spellings Infinity and NaN, and values beyond the
  // range of the type.
  const std::vector<std::optional<std::string>> values = {
      "1.5",
      "-2",
      "0",
      "-0",
      "+5",
      "1.",
      ".5",
      "+.5",
      "1.e2",
      "007.5",
      "0.1",
      "2.675",
      "123456.789",
      "1e3",
      "1E3",
      "1e-3",
      "1.25E+2",
      "-100",
      " 1.5 ",
      "\t2\n",
      "\x1c"
      "3"
      "\x1f",
      "1e400",
      "-1e400",
      "1e-400",
      "Infinity",
      "+Infinity",
      "-Infinity",
      "NaN",
      "+NaN",
      "-NaN",
      std::nullopt};
  assertCastFromVarcharMatchesCpu("real", values);
  assertCastFromVarcharMatchesCpu("double", values);
  // Beyond the range of REAL.
  assertCastFromVarcharMatchesCpu("real", {"1.7E308", "4e38", "-4e38"});

  // Other spellings of infinity and NaN, letters, missing digits, and the
  // control characters and Unicode spaces that only the integral cast trims.
  const std::vector<std::string> rejected = {
      "abc",
      "",
      " ",
      "1.2f",
      "1.2d",
      "1.2.3",
      "1e",
      "1e+",
      "e5",
      ".e5",
      ".",
      "+",
      "-",
      "+-1",
      "0x1A",
      "1,000",
      "1_000",
      "1 2",
      "12abc",
      "inf",
      "-inf",
      "Inf",
      "infinity",
      "INFINITY",
      "InfiNiTy",
      "nan",
      "NAN",
      "\u00a0"
      "1.5",
      "\x01"
      "1.5",
      "\u2003"
      "1.5",
      "１.５",
      "1.5 "
      "\x80",
      "1.5\t"
      "\x80"};
  assertCastFromVarcharRejects("real", rejected);
  assertCastFromVarcharRejects("double", rejected);
}

// CAST names the first string, in row order, that spells no value.
TEST_F(CudfPrestoCastTest, castFromVarcharNamesFirstOffendingRow) {
  const auto rowType = ROW({{"c0", VARCHAR()}});
  const auto input = makeRowVector({makeNullableFlatVector<std::string>(
      {"1", std::nullopt, "abc", "xyz", "0"})});
  for (const auto& [target, name] :
       {std::pair{"double", "DOUBLE"},
        std::pair{"bigint", "BIGINT"},
        std::pair{"boolean", "BOOLEAN"}}) {
    SCOPED_TRACE(target);
    const auto castExpr = fmt::format("cast(c0 as {})", target);
    const auto message = fmt::format("Cannot cast VARCHAR 'abc' to {}.", name);
    auto exprSet = compileExpression(castExpr, rowType);
    VELOX_ASSERT_USER_THROW(
        functions::test::FunctionBaseTest::evaluate(*exprSet, input), message);
    VELOX_ASSERT_USER_THROW(
        evaluate(makeTypedExpr(castExpr, rowType), input), message);
  }
}

// The evaluator hands a branch of if its inputs with the other rows nulled, so
// a cast of a column in a branch raises on no string the condition excludes.
// The validator keeps such an if on the CPU all the same, see
// castFromVarcharRunsOnGpu.
TEST_F(CudfPrestoCastTest, castFromVarcharUnderIf) {
  const auto rowType = ROW({{"c0", VARCHAR()}});
  const auto input = makeRowVector(
      {makeNullableFlatVector<std::string>({"1", "x", std::nullopt, "3", ""})});
  assertExpressionMatchesCpu(
      "if(c0 <> 'x' and c0 <> '', cast(c0 as bigint), 0)", input, rowType);
  assertExpressionMatchesCpu(
      "if(c0 = 'x' or c0 = '', 0, cast(c0 as bigint))", input, rowType);
}

TEST_F(CudfPrestoCastTest, castFromVarcharToBoolean) {
  // t, f, 1, 0, true and false in any case; nothing is trimmed.
  assertCastFromVarcharMatchesCpu(
      "boolean",
      {"t",
       "T",
       "f",
       "F",
       "1",
       "0",
       "true",
       "TRUE",
       "True",
       "tRuE",
       "false",
       "FALSE",
       "False",
       std::nullopt});
  assertCastFromVarcharRejects(
      "boolean",
      {" true",
       "true ",
       "tru",
       "truee",
       "yes",
       "no",
       "on",
       "off",
       "y",
       "n",
       "2",
       "-1",
       "01",
       "",
       "nan"});
}

// A cast from VARCHAR inside an expression the AST evaluates is precomputed by
// CastFunction, since the AST has no cast from strings.
TEST_F(CudfPrestoCastTest, castFromVarcharInsideAstExpression) {
  const auto rowType = ROW({{"c0", VARCHAR()}, {"c1", DOUBLE()}});
  const auto input = makeRowVector(
      {makeNullableFlatVector<std::string>(
           {"1.5", "-2", "0", "1e3", std::nullopt, "x"}),
       makeFlatVector<double>({1.0, -3.0, 0.5, 999.0, 2.0, 3.0})});
  assertExpressionMatchesCpu("try_cast(c0 as double) < 0.0", input, rowType);
  assertExpressionMatchesCpu("try_cast(c0 as double) > c1", input, rowType);
  assertExpressionMatchesCpu("try_cast(c0 as double) + c1", input, rowType);
  assertExpressionMatchesCpu("try_cast(c0 as bigint) < 0", input, rowType);
  assertExpressionMatchesCpu(
      "try_cast(c0 as real) is null and c1 > 0.0", input, rowType);

  const auto valid = makeRowVector(
      {makeNullableFlatVector<std::string>({"1.5", "-2", std::nullopt, "1e3"}),
       makeFlatVector<double>({1.0, -3.0, 0.5, 999.0})});
  assertExpressionMatchesCpu("cast(c0 as double) < 0.0", valid, rowType);
  assertExpressionMatchesCpu("cast(c0 as double) > c1", valid, rowType);
}

TEST_F(CudfSimpleFilterProjectTest, rowConstructorAndDereference) {
  auto rowType = ROW({{"c0", INTEGER()}, {"c1", VARCHAR()}});
  auto c0 = makeNullableFlatVector<int32_t>({1, std::nullopt, 3});
  auto c1 = makeNullableFlatVector<std::string>({"x", "y", std::nullopt});
  auto input = makeRowVector({c0, c1});

  assertExpressionMatchesCpu("row_constructor(c0, c1).c1", input, rowType);
  assertExpressionMatchesCpu("row_constructor(c0, c1).c2", input, rowType);
  assertExpressionMatchesCpu("row_constructor(c0, 1).c2", input, rowType);
  assertExpressionMatchesCpu(
      "row_constructor(c0, cast(null as varchar)).c1", input, rowType);
  assertExpressionMatchesCpu(
      "row_constructor(c0, cast(null as varchar)).c2", input, rowType);
  assertExpressionMatchesCpu(
      "row_constructor(cast(null as integer), c1).c1", input, rowType);
  assertExpressionMatchesCpu(
      "row_constructor(cast(null as integer), c1).c2", input, rowType);
  assertExpressionMatchesCpu("row_constructor(c0, 'z').c2", input, rowType);
  assertExpressionMatchesCpu(
      "row_constructor(row_constructor(c0, c1), cast(null as integer)).c1.c1",
      input,
      rowType);
  assertExpressionMatchesCpu(
      "row_constructor(row_constructor(c0, c1), cast(null as integer)).c1.c2",
      input,
      rowType);
  assertExpressionMatchesCpu(
      "row_constructor(row_constructor(c0, cast(null as varchar)), 1).c1.c2",
      input,
      rowType);
}

TEST_F(CudfSimpleFilterProjectTest, nullableStructDereference) {
  auto rowType = ROW({{"r", ROW({{"a", INTEGER()}, {"b", VARCHAR()}})}});
  auto a = makeNullableFlatVector<int32_t>({1, 2, std::nullopt, 4});
  auto b = makeNullableFlatVector<std::string>({"x", std::nullopt, "z", "w"});
  auto nullableStruct = makeRowVector({"a", "b"}, {a, b}, nullEvery(2));
  auto input = makeNamedRowVector("r", nullableStruct);

  assertExpressionMatchesCpu("r.a", input, rowType);
  assertExpressionMatchesCpu("r.b", input, rowType);
}

TEST_F(CudfSimpleFilterProjectTest, rowConstructorDereferenceByIndex) {
  auto c0 = makeNullableFlatVector<int32_t>({1, std::nullopt, 3});
  auto c1 = makeNullableFlatVector<std::string>({"x", "y", std::nullopt});
  auto input = makeRowVector({c0, c1});

  auto unnamedRowType = ROW({{"", INTEGER()}, {"", VARCHAR()}});
  auto typed = std::make_shared<core::DereferenceTypedExpr>(
      VARCHAR(),
      std::make_shared<core::CallTypedExpr>(
          unnamedRowType,
          std::vector<core::TypedExprPtr>{
              std::make_shared<core::FieldAccessTypedExpr>(INTEGER(), "c0"),
              std::make_shared<core::FieldAccessTypedExpr>(VARCHAR(), "c1"),
          },
          "row_constructor"),
      1);
  exec::ExprSet exprSet({typed}, &execCtx_, /*enableConstantFolding*/ false);

  auto expected = functions::test::FunctionBaseTest::evaluate(exprSet, input);
  auto actual = evaluate(typed, input);
  facebook::velox::test::assertEqualVectors(expected, actual);
}

TEST_F(CudfSimpleFilterProjectTest, rowConstructorDereferenceByName) {
  auto c0 = makeNullableFlatVector<int32_t>({1, std::nullopt, 3});
  auto c1 = makeNullableFlatVector<std::string>({"x", "y", std::nullopt});
  auto input = makeRowVector({c0, c1});

  auto namedRowType = ROW({{"left", INTEGER()}, {"right", VARCHAR()}});
  auto typed = std::make_shared<core::FieldAccessTypedExpr>(
      VARCHAR(),
      std::make_shared<core::CallTypedExpr>(
          namedRowType,
          std::vector<core::TypedExprPtr>{
              std::make_shared<core::FieldAccessTypedExpr>(INTEGER(), "c0"),
              std::make_shared<core::FieldAccessTypedExpr>(VARCHAR(), "c1"),
          },
          "row_constructor"),
      "right");
  exec::ExprSet exprSet({typed}, &execCtx_, /*enableConstantFolding*/ false);

  auto expected = functions::test::FunctionBaseTest::evaluate(exprSet, input);
  auto actual = evaluate(typed, input);
  facebook::velox::test::assertEqualVectors(expected, actual);
}

// Test unary math functions
TEST_F(CudfSimpleFilterProjectTest, unaryMathFunctions) {
  auto testUnaryFunction =
      [&](std::string expr, double input, double expected) {
        auto valueOpt = evaluateOnce<double, double>(expr, input);
        EXPECT_DOUBLE_EQ(valueOpt.value(), expected);
      };
  // Trigonometric functions (use 0.0 where stable/clean)
  testUnaryFunction("sin(c0)", 0.0, 0.0);
  testUnaryFunction("cos(c0)", 0.0, 1.0);
  testUnaryFunction("tan(c0)", 0.0, 0.0);

  // Inverse trig (use stable inputs)
  testUnaryFunction("asin(c0)", 0.0, 0.0);
  testUnaryFunction("acos(c0)", 1.0, 0.0);
  testUnaryFunction("atan(c0)", 0.0, 0.0);

  // Hyperbolic functions
  testUnaryFunction("cosh(c0)", 0.0, 1.0);
  testUnaryFunction("tanh(c0)", 0.0, 0.0);

  // Exponential / log / roots
  testUnaryFunction("exp(c0)", 0.0, 1.0);
  testUnaryFunction("ln(c0)", 1.0, 0.0);
  testUnaryFunction("sqrt(c0)", 4.0, 2.0);
  testUnaryFunction("cbrt(c0)", 8.0, 2.0);

  // Absolute value
  testUnaryFunction("abs(c0)", -5.5, 5.5);
}

TEST_F(CudfSimpleFilterProjectTest, nullLogicalAnd) {
  const auto rowType = ROW({{"c0", BOOLEAN()}, {"c1", BOOLEAN()}});
  // All 9 combinations of {true, false, null} x {true, false, null}.
  auto c0 = makeNullableFlatVector<bool>({
      true,
      true,
      true,
      false,
      false,
      false,
      std::nullopt,
      std::nullopt,
      std::nullopt,
  });
  auto c1 = makeNullableFlatVector<bool>({
      true,
      false,
      std::nullopt,
      true,
      false,
      std::nullopt,
      true,
      false,
      std::nullopt,
  });
  auto input = makeRowVector({c0, c1});
  assertExpressionMatchesCpu("c0 AND c1", input, rowType);
}

TEST_F(CudfSimpleFilterProjectTest, nullLogicalOr) {
  const auto rowType = ROW({{"c0", BOOLEAN()}, {"c1", BOOLEAN()}});
  auto c0 = makeNullableFlatVector<bool>({
      true,
      true,
      true,
      false,
      false,
      false,
      std::nullopt,
      std::nullopt,
      std::nullopt,
  });
  auto c1 = makeNullableFlatVector<bool>({
      true,
      false,
      std::nullopt,
      true,
      false,
      std::nullopt,
      true,
      false,
      std::nullopt,
  });
  auto input = makeRowVector({c0, c1});
  assertExpressionMatchesCpu("c0 OR c1", input, rowType);
}

TEST_F(CudfSimpleFilterProjectTest, nullLogicalAndThreeArg) {
  const auto rowType =
      ROW({{"c0", BOOLEAN()}, {"c1", BOOLEAN()}, {"c2", BOOLEAN()}});
  // (true AND null) AND false -> false; (null AND true) AND false -> false.
  auto c0 = makeNullableFlatVector<bool>({true, std::nullopt, false});
  auto c1 = makeNullableFlatVector<bool>({std::nullopt, true, true});
  auto c2 = makeNullableFlatVector<bool>({false, false, true});
  auto input = makeRowVector({c0, c1, c2});
  assertExpressionMatchesCpu("c0 AND c1 AND c2", input, rowType);
}

TEST_F(CudfSimpleFilterProjectTest, nullLogicalOrThreeArg) {
  const auto rowType =
      ROW({{"c0", BOOLEAN()}, {"c1", BOOLEAN()}, {"c2", BOOLEAN()}});
  // (false OR null) OR true -> true; (null OR false) OR true -> true.
  auto c0 = makeNullableFlatVector<bool>({false, std::nullopt, std::nullopt});
  auto c1 = makeNullableFlatVector<bool>({std::nullopt, false, false});
  auto c2 = makeNullableFlatVector<bool>({true, true, true});
  auto input = makeRowVector({c0, c1, c2});
  assertExpressionMatchesCpu("c0 OR c1 OR c2", input, rowType);
}

TEST_F(CudfSimpleFilterProjectTest, logicalAndAllLiterals) {
  const auto rowType = ROW({{"c0", BOOLEAN()}});
  auto input = makeRowVector({makeFlatVector<bool>({true})});
  for (const auto& expr :
       {"true AND true",
        "true AND false",
        "false AND true",
        "false AND false"}) {
    assertExpressionMatchesCpu(expr, input, rowType);
  }
}

TEST_F(CudfSimpleFilterProjectTest, logicalOrAllLiterals) {
  const auto rowType = ROW({{"c0", BOOLEAN()}});
  auto input = makeRowVector({makeFlatVector<bool>({true})});
  for (const auto& expr :
       {"true OR true", "true OR false", "false OR true", "false OR false"}) {
    assertExpressionMatchesCpu(expr, input, rowType);
  }
}

TEST_F(CudfSimpleFilterProjectTest, logicalAndColumnWithLiteral) {
  const auto rowType = ROW({{"c0", BOOLEAN()}});
  auto c0 =
      makeNullableFlatVector<bool>({true, false, std::nullopt, std::nullopt});
  auto input = makeRowVector({c0});
  for (const auto& expr :
       {"c0 AND true", "true AND c0", "c0 AND false", "false AND c0"}) {
    assertExpressionMatchesCpu(expr, input, rowType);
  }
}

TEST_F(CudfSimpleFilterProjectTest, logicalOrColumnWithLiteral) {
  const auto rowType = ROW({{"c0", BOOLEAN()}});
  auto c0 =
      makeNullableFlatVector<bool>({true, false, std::nullopt, std::nullopt});
  auto input = makeRowVector({c0});
  for (const auto& expr :
       {"c0 OR true", "true OR c0", "c0 OR false", "false OR c0"}) {
    assertExpressionMatchesCpu(expr, input, rowType);
  }
}

TEST_F(CudfSimpleFilterProjectTest, logicalAndThreeArgLiteralsMixed) {
  const auto rowType = ROW({{"c0", BOOLEAN()}, {"c1", BOOLEAN()}});
  auto c0 = makeNullableFlatVector<bool>({true, false, std::nullopt});
  auto c1 = makeNullableFlatVector<bool>({false, true, true});
  auto input = makeRowVector({c0, c1});
  for (const auto& expr :
       {"c0 AND true AND c1",
        "true AND c0 AND c1",
        "c0 AND c1 AND false",
        "false AND c0 AND c1"}) {
    assertExpressionMatchesCpu(expr, input, rowType);
  }
}

TEST_F(CudfSimpleFilterProjectTest, logicalOrThreeArgLiteralsMixed) {
  const auto rowType = ROW({{"c0", BOOLEAN()}, {"c1", BOOLEAN()}});
  auto c0 = makeNullableFlatVector<bool>({false, true, std::nullopt});
  auto c1 = makeNullableFlatVector<bool>({false, false, true});
  auto input = makeRowVector({c0, c1});
  for (const auto& expr :
       {"c0 OR false OR c1",
        "false OR c0 OR c1",
        "c0 OR c1 OR true",
        "true OR c0 OR c1"}) {
    assertExpressionMatchesCpu(expr, input, rowType);
  }
}

TEST_F(CudfFilterProjectTest, andAndAndExpr) {
  auto data = makeRowVector(
      {makeFlatVector<int64_t>({100, 100, 100, 100}, DECIMAL(17, 2)),
       makeFlatVector<int64_t>({100, -100, 100, 100}, DECIMAL(17, 2)),
       makeFlatVector<int64_t>({100, -100, -100, 100}, DECIMAL(17, 2)),
       makeFlatVector<int64_t>({100, -100, -100, -100}, DECIMAL(17, 2))});
  auto plan =
      PlanBuilder()
          .values({data})
          .project(
              {"(c0 > CAST(0.0 AS DECIMAL(17, 2))) AND (c1 > CAST(0.0 AS DECIMAL(17, 2))) AND (c2 > CAST(0.0 AS DECIMAL(17, 2))) AND (c3 > CAST(0.0 AS DECIMAL(17, 2))) AS result"})
          .planNode();
  auto result = AssertQueryBuilder(plan).copyResults(pool());

  auto expected = makeRowVector({
      makeNullableFlatVector<bool>({true, false, false, false}),
  });
  facebook::velox::test::assertEqualVectors(expected, result);
}

TEST_F(CudfFilterProjectTest, andAndAndWithDecimalDivideBelowExpr) {
  auto data = makeRowVector(
      {makeFlatVector<int64_t>({100, 100, 100, 100}, DECIMAL(17, 2)),
       makeFlatVector<int64_t>({100, -100, 100, 100}, DECIMAL(17, 2)),
       makeFlatVector<int64_t>({100, -100, -100, 100}, DECIMAL(17, 2)),
       makeFlatVector<int64_t>({100, -100, -100, -100}, DECIMAL(17, 2))});
  auto plan =
      PlanBuilder()
          .values({data})
          .project(
              {"(CAST((c0 / CAST(3.0 AS DECIMAL(17,2))) AS DECIMAL(17, 2)) > CAST(0.0 AS DECIMAL(17, 2))) AND (c1 > CAST(0.0 AS DECIMAL(17, 2))) AND (c2 > CAST(0.0 AS DECIMAL(17, 2))) AND (c3 > CAST(0.0 AS DECIMAL(17, 2))) AS result"})
          .planNode();
  auto result = AssertQueryBuilder(plan).copyResults(pool());

  auto expected = makeRowVector({
      makeNullableFlatVector<bool>({true, false, false, false}),
  });
  facebook::velox::test::assertEqualVectors(expected, result);
}

TEST_F(CudfSimpleFilterProjectTest, roundDouble) {
  parse::ParseOptions options;
  options.parseIntegerAsBigint = false;

  // round(double) with no scale (defaults to 0)
  auto data = makeRowVector(
      {makeFlatVector<double>({3.14159, 2.71828, -1.5, 0.5, 100.999})});
  auto plan = PlanBuilder()
                  .setParseOptions(options)
                  .values({data})
                  .project({"round(c0) as c1"})
                  .planNode();
  auto expected =
      makeRowVector({makeFlatVector<double>({3.0, 3.0, -2.0, 1.0, 101.0})});
  AssertQueryBuilder(plan).assertResults(expected);

  // round(double, 2)
  plan = PlanBuilder()
             .setParseOptions(options)
             .values({data})
             .project({"round(c0, 2) as c1"})
             .planNode();
  expected =
      makeRowVector({makeFlatVector<double>({3.14, 2.72, -1.5, 0.5, 101.0})});
  AssertQueryBuilder(plan).assertResults(expected);

  // Compare equality results so approximate vector comparison cannot hide a
  // one-ULP difference at a fine positive scale.
  data = makeRowVector(
      {makeFlatVector<double>({0.21472736303011786, -0.21472736303011786})});
  assertExpressionMatchesCpu(
      "round(c0, cast(17 as integer)) = c0", data, data->rowType());

  // round(double, -1) — round to nearest 10
  data =
      makeRowVector({makeFlatVector<double>({123.456, -987.654, 55.0, 5.0})});
  plan = PlanBuilder()
             .setParseOptions(options)
             .values({data})
             .project({"round(c0, -1) as c1"})
             .planNode();
  expected =
      makeRowVector({makeFlatVector<double>({120.0, -990.0, 60.0, 10.0})});
  AssertQueryBuilder(plan).assertResults(expected);

  // round(double, -3) — round to nearest 1000
  data = makeRowVector({makeFlatVector<double>({4123.0, 456789098.0})});
  plan = PlanBuilder()
             .setParseOptions(options)
             .values({data})
             .project({"round(c0, -3) as c1"})
             .planNode();
  expected = makeRowVector({makeFlatVector<double>({4000.0, 456789000.0})});
  AssertQueryBuilder(plan).assertResults(expected);

  // Large values
  data = makeRowVector({makeFlatVector<double>({1e15 + 0.5, -1e15 - 0.5})});
  plan = PlanBuilder()
             .setParseOptions(options)
             .values({data})
             .project({"round(c0) as c1"})
             .planNode();
  expected = makeRowVector({makeFlatVector<double>({1e15 + 1.0, -1e15 - 1.0})});
  AssertQueryBuilder(plan).assertResults(expected);

  // Corner cases: IEEE-754 half-way values and representation artifacts.
  // The FLOAT64 round path JIT-compiles Velox CPU's round algorithm
  // (std::round(x * factor) / factor), so the result depends on the actual
  // binary value of the input and on any rounding introduced by the factor
  // multiply. For example, 2.675 is stored as 2.6749999999999998 but
  // multiplied by 100 lands on the exactly-representable 267.5 tie, which
  // std::round rounds away from zero to 268 -> 2.68. By contrast, 1.005 is
  // stored as 1.0049999999999999 and multiplied by 100 falls just below
  // 100.5, which rounds down to 100 -> 1.00.
  data = makeRowVector({makeFlatVector<double>({
      // HALF_UP ties at integer magnitudes.
      2.5,
      3.5,
      -2.5,
      -3.5,
      2.675,
      0.1,
      0.3,
      1.005,
      1.0000000000000002,
      0.0,
      0.5,
      -0.5,
      -1.5,
      -2.675,
      -1.6,
      -1.645,
      0.125,
      1e-10,
      999999999999999.5,
  })});
  plan = PlanBuilder()
             .setParseOptions(options)
             .values({data})
             .project({"round(c0) as c1"})
             .planNode();
  expected = makeRowVector({makeFlatVector<double>({
      3.0, 4.0,  -3.0, -4.0, 3.0,  0.0,  0.0, 1.0, 1.0,  0.0,
      1.0, -1.0, -2.0, -3.0, -2.0, -2.0, 0.0, 0.0, 1e15,
  })});
  AssertQueryBuilder(plan).assertResults(expected);

  plan = PlanBuilder()
             .setParseOptions(options)
             .values({data})
             .project({"round(c0, 2) as c1"})
             .planNode();
  expected = makeRowVector({makeFlatVector<double>({
      2.5,
      3.5,
      -2.5,
      -3.5,
      2.68,
      0.1,
      0.3,
      1.0,
      1.0,
      0.0,
      0.5,
      -0.5,
      -1.5,
      -2.68,
      -1.6,
      -1.65,
      0.13,
      0.0,
      999999999999999.5,
  })});
  AssertQueryBuilder(plan).assertResults(expected);
}

// Constant projections over a zero-column input are filled to the row count of
// each batch: here the first and third batches, which the filter cuts to 3 and
// 2 rows. The second batch, which the filter empties, never reaches the
// projection.
TEST_F(CudfFilterProjectTest, constantProjectionsOverZeroColumns) {
  const std::vector<RowVectorPtr> batches = {
      makeRowVector({makeFlatVector<int64_t>({1, 2, 3, 4})}),
      makeRowVector({makeFlatVector<int64_t>({0, 1})}),
      makeRowVector({makeFlatVector<int64_t>({5, 0, 6})}),
  };
  const auto constant = [](const TypePtr& type,
                           const Variant& value) -> core::TypedExprPtr {
    return std::make_shared<core::ConstantTypedExpr>(type, value);
  };
  auto plan =
      PlanBuilder()
          .values(batches)
          .filter("c0 > 1")
          .project({})
          .projectExpressions(
              {constant(VARCHAR(), "abc"),
               constant(BIGINT(), int64_t(42)),
               constant(DOUBLE(), 1.5),
               constant(BOOLEAN(), true),
               constant(DATE(), int32_t(20'454)),
               constant(INTERVAL_DAY_TIME(), int64_t(86'400'000)),
               constant(BIGINT(), Variant::null(TypeKind::BIGINT)),
               constant(VARCHAR(), Variant::null(TypeKind::VARCHAR)),
               constant(INTERVAL_DAY_TIME(), Variant::null(TypeKind::BIGINT))})
          .planNode();

  const vector_size_t numRows = 5;
  auto expected = makeRowVector(
      {makeConstant(StringView("abc"), numRows),
       makeConstant<int64_t>(42, numRows),
       makeConstant(1.5, numRows),
       makeConstant(true, numRows),
       makeConstant<int32_t>(20'454, numRows, DATE()),
       makeConstant<int64_t>(86'400'000, numRows, INTERVAL_DAY_TIME()),
       makeNullConstant(TypeKind::BIGINT, numRows),
       makeNullConstant(TypeKind::VARCHAR, numRows),
       BaseVector::createNullConstant(INTERVAL_DAY_TIME(), numRows, pool())});
  // Each Values batch reaches the GPU on its own.
  AssertQueryBuilder(plan)
      .config(cudf_velox::CudfFromVelox::kGpuBatchSizeRows, "1")
      .assertResults(expected);
}

// Integral arithmetic and the checked bitwise functions on GPU SFI return the
// CPU's result when every check passes, and when a check fails only in a branch
// the condition excludes: a GPU conditional computes both branches for every
// row, so `c0 + c0` overflows on the device for the excluded row, and
// re-running the whole expression through Velox, not the subtree, returns the
// CPU's answer.
TEST_F(CudfFilterProjectTest, deviceChecksDoNotRaiseWhereTheCpuDoesNot) {
  // Integral arithmetic would otherwise go to the AST evaluator, which carries
  // no checks.
  cudf_velox::test_utils::PreferGpuSfi preferGpuSfi;
  constexpr auto kMax = std::numeric_limits<int64_t>::max();
  // Number, shift and width: a negative number inside the width, then a shift
  // that reaches the width and the full 64 bits, which pass every check.
  auto bitwise = makeRowVector({
      makeFlatVector<int64_t>({-9, 9}),
      makeFlatVector<int64_t>({3, 63}),
      makeFlatVector<int64_t>({8, 64}),
  });
  struct Case {
    const char* what;
    RowVectorPtr data;
    const char* projection;
  };
  const std::vector<Case> cases{
      {"clean rows",
       makeRowVector({makeFlatVector<int64_t>({1, 2, 3})}),
       "c0 + c0 AS c1"},
      {"masked overflow",
       makeRowVector({makeFlatVector<int64_t>({1, kMax})}),
       "if(c0 = 1, c0 + c0, c0) AS c1"},
      {"bit_count", bitwise, "bit_count(c0, c2) AS out"},
      {"arithmetic shift right",
       bitwise,
       "bitwise_arithmetic_shift_right(c0, c1) AS out"},
      {"shift left", bitwise, "bitwise_shift_left(c0, c1, c2) AS out"},
      {"logical shift right",
       bitwise,
       "bitwise_logical_shift_right(c0, c1, c2) AS out"},
  };
  for (const auto& testCase : cases) {
    SCOPED_TRACE(testCase.what);
    assertProjectMatchesVelox({testCase.data}, {testCase.projection});
  }
}

// No cuDF evaluator claims "try", so a tree containing it stays on the CPU and
// TRY behaves as Velox's. If an evaluator ever claims it, a declined row must
// become a null rather than an error, and this test fails first.
TEST_F(CudfFilterProjectTest, tryIsNotGpuEligible) {
  auto data = makeRowVector({
      makeFlatVector<int64_t>({100, 200}, DECIMAL(10, 2)),
      makeFlatVector<int64_t>({5, 0}, DECIMAL(10, 2)),
  });

  auto plan =
      PlanBuilder().values({data}).project({"try(c0 / c1) AS c2"}).planNode();

  // The fixture forbids CPU fallback, so a plan the GPU cannot take fails.
  VELOX_ASSERT_THROW(
      AssertQueryBuilder(plan).copyResults(pool()),
      "Replacement with cuDF operator failed");

  // With fallback, Velox runs it: 1.00 / 0.05 = 20.00 and the division by zero
  // becomes a null. Re-registered because the adapter reads the flag then.
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto previousFallback = config.allowCpuFallback;
  SCOPE_EXIT {
    cudf_velox::unregisterCudf();
    config.allowCpuFallback = previousFallback;
    cudf_velox::registerCudf();
  };
  cudf_velox::unregisterCudf();
  config.allowCpuFallback = true;
  cudf_velox::registerCudf();

  auto expected = makeRowVector(
      {makeNullableFlatVector<int64_t>({2000, std::nullopt}, DECIMAL(12, 2))});
  AssertQueryBuilder(plan).assertResults(expected);
}

// Every reachable check in the registered functions, the Checked* integral
// operators, the checked bitwise functions and the decimal operators, raises
// Velox's own user error, message included, in a projection and in a filter,
// where the failure is detected before the declined row is dropped.
TEST_F(CudfFilterProjectTest, deviceChecksRaiseTheCpuError) {
  // Integral arithmetic would otherwise go to the AST evaluator, which carries
  // no checks.
  cudf_velox::test_utils::PreferGpuSfi preferGpuSfi;

  constexpr auto kMax = std::numeric_limits<int64_t>::max();
  constexpr auto kMin = std::numeric_limits<int64_t>::min();

  // The second row of each pair fails, next to a clean first row.
  auto integral = makeRowVector({
      makeFlatVector<int64_t>({1, kMax}),
      makeFlatVector<int64_t>({1, 0}),
  });
  auto extremes = makeRowVector({
      makeFlatVector<int64_t>({1, kMin}),
      makeFlatVector<int64_t>({1, 1}),
  });
  // Number, shift and width, each failing row tripping one check only: a
  // negative shift, with a number that 8 bits cannot hold for bit_count, and a
  // width outside 2..64 with a clean shift.
  auto negativeShift = makeRowVector({
      makeFlatVector<int64_t>({9, 200}),
      makeFlatVector<int64_t>({3, -1}),
      makeFlatVector<int64_t>({8, 8}),
  });
  auto narrowBits = makeRowVector({
      makeFlatVector<int64_t>({9, 9}),
      makeFlatVector<int64_t>({3, 3}),
      makeFlatVector<int64_t>({8, 1}),
  });
  auto decimals = makeRowVector({
      makeFlatVector<int64_t>({100, 200}, DECIMAL(10, 2)),
      makeFlatVector<int64_t>({5, 0}, DECIMAL(10, 2)),
  });
  // A short and a long decimal column, for the storage-width combinations
  // with a short result from a long operand, and a long constant over the
  // short column, with a long result.
  auto mixedWidthDecimals = makeRowVector({
      makeFlatVector<int64_t>({1'000, 0}, DECIMAL(7, 2)),
      makeFlatVector<int128_t>({2'000, 0}, DECIMAL(20, 3)),
  });
  auto wideDecimals = makeRowVector({
      makeFlatVector<int128_t>(
          {1, DecimalUtil::kLongDecimalMax}, DECIMAL(38, 0)),
      // Negated, so that subtracting it overflows the same way adding the
      // positive one does.
      makeFlatVector<int128_t>(
          {1, -DecimalUtil::kLongDecimalMax}, DECIMAL(38, 0)),
  });

  auto nearLimit = makeRowVector({
      makeFlatVector<int128_t>(
          {1, static_cast<int128_t>(6) * DecimalUtil::kPowersOfTen[37]},
          DECIMAL(38, 0)),
      makeFlatVector<int128_t>({1, 2}, DECIMAL(38, 0)),
  });

  struct Case {
    const char* what;
    RowVectorPtr data;
    const char* expression;
    bool isFilter;
  };

  const std::vector<Case> cases{
      {"checkedPlus", integral, "c0 + c0", false},
      {"checkedMinus", extremes, "c0 - c1", false},
      {"checkedMultiply", integral, "c0 * c0", false},
      {"checkedDivide", integral, "c0 / c1", false},
      {"checkedModulus", integral, "c0 % c1", false},
      {"checkedNegate", extremes, "negate(c0)", false},
      // abs rejects the minimum value of its type.
      {"abs", extremes, "abs(c0)", false},
      // The decimal operators. At scale 0, plus and minus overflow in
      // checkedPlus rather than in their own "Decimal overflow" branch, and
      // checkedMultiply fires first when the product leaves int128 entirely.
      {"decimalPlus", wideDecimals, "c0 + c0", false},
      {"decimalMinus", wideDecimals, "c0 - c1", false},
      {"decimalMultiply", wideDecimals, "c0 * c0", false},
      // 6e37 * 2 fits int128 but not decimal(38,0), so valueInRange fails.
      {"decimalMultiplyRange", nearLimit, "c0 * c1", false},
      {"decimalDivide", decimals, "c0 / c1", false},
      {"decimalDivideMixedWidths",
       mixedWidthDecimals,
       "CAST('2.000' AS DECIMAL(20, 3)) / c0",
       false},
      {"decimalDivideShortByLong", mixedWidthDecimals, "c0 / c1", false},
      {"decimalModulus", decimals, "mod(c0, c1)", false},
      {"decimalModulusShortByLong", mixedWidthDecimals, "mod(c0, c1)", false},
      {"decimalModulusLongByShort", mixedWidthDecimals, "mod(c1, c0)", false},
      {"filter", integral, "c0 / c1 > 1", true},
      {"bitCountNumber", negativeShift, "bit_count(c0, c2)", false},
      {"bitCountBits", narrowBits, "bit_count(c0, c2)", false},
      // Widths past the one word a number occupies, as a constant so every
      // row fails: the device must stop at the width check, before anything
      // reads past the number.
      {"bitCountOneWordPast", narrowBits, "bit_count(c0, 65)", false},
      {"bitCountFarPast", narrowBits, "bit_count(c0, 1048576)", false},
      {"bitCountMaxWidth", narrowBits, "bit_count(c0, 2147483647)", false},
      {"arithmeticShiftRightShift",
       negativeShift,
       "bitwise_arithmetic_shift_right(c0, c1)",
       false},
      {"shiftLeftShift",
       negativeShift,
       "bitwise_shift_left(c0, c1, c2)",
       false},
      {"shiftLeftBits", narrowBits, "bitwise_shift_left(c0, c1, c2)", false},
      {"logicalShiftRightShift",
       negativeShift,
       "bitwise_logical_shift_right(c0, c1, c2)",
       false},
      {"logicalShiftRightBits",
       narrowBits,
       "bitwise_logical_shift_right(c0, c1, c2)",
       false},
  };

  for (const auto& testCase : cases) {
    SCOPED_TRACE(testCase.what);
    auto builder = PlanBuilder().values({testCase.data});
    auto plan = testCase.isFilter
        ? builder.filter(testCase.expression).planNode()
        : builder.project({fmt::format("{} AS out", testCase.expression)})
              .planNode();
    cudf_velox::test_utils::assertGpuRaisesCpuError(plan, pool());
  }
}

// A literal argument's value reaches the function's initialize(), and a column
// in the same position does not. The test function answers with what
// initialize() saw, so the kernel's output is the only evidence. Built as typed
// expressions because the CPU has no such function to parse against.
TEST_F(CudfFilterProjectTest, literalArgumentsReachInitialize) {
  cudf_velox::gpu_sfi::registerGpuTestFunctions();
  auto data = makeRowVector(
      {makeFlatVector<int64_t>({1, 2, 3}), makeFlatVector<int64_t>({7, 8, 9})});

  auto column = [](const std::string& name) {
    return std::make_shared<core::FieldAccessTypedExpr>(BIGINT(), name);
  };
  auto call = [](std::vector<core::TypedExprPtr> inputs) {
    return std::make_shared<core::CallTypedExpr>(
        BIGINT(), std::move(inputs), "test_initialize_constant");
  };

  auto withLiteral = PlanBuilder()
                         .values({data})
                         .projectExpressions({call(
                             {column("c0"),
                              std::make_shared<core::ConstantTypedExpr>(
                                  BIGINT(), Variant(int64_t{42}))})})
                         .planNode();
  AssertQueryBuilder(withLiteral)
      .assertResults(makeRowVector({makeFlatVector<int64_t>({42, 42, 42})}));

  auto withColumn =
      PlanBuilder()
          .values({data})
          .projectExpressions({call({column("c0"), column("c1")})})
          .planNode();
  AssertQueryBuilder(withColumn)
      .assertResults(makeRowVector({makeFlatVector<int64_t>({-1, -1, -1})}));
}

} // namespace
