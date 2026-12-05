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
#include "velox/experimental/cudf/exec/ToCudf.h"
#include "velox/experimental/cudf/expression/AstExpression.h"
#include "velox/experimental/cudf/expression/ExpressionEvaluator.h"
#include "velox/experimental/cudf/expression/JitExpression.h"
#include "velox/experimental/cudf/expression/PrestoFunctions.h"
#include "velox/experimental/cudf/expression/SparkFunctions.h"
#include "velox/experimental/cudf/tests/utils/ExpressionTestUtil.h"

#include "velox/common/memory/Memory.h"
#include "velox/core/Expressions.h"
#include "velox/core/QueryCtx.h"
#include "velox/expression/Expr.h"
#include "velox/functions/prestosql/registration/RegistrationFunctions.h"
#include "velox/functions/sparksql/registration/Register.h"
#include "velox/type/Type.h"

#include <folly/ScopeGuard.h>
#include <gtest/gtest.h>

using namespace facebook::velox;
using namespace facebook::velox::cudf_velox;
using namespace facebook::velox::cudf_velox::test_utils;

namespace {

// Selection coverage for the Spark functions cuDF supports. The Presto and
// type-system cases live in tests/ExpressionEvaluatorSelectionTest.cpp, which
// builds without Spark; this target is only added when
// VELOX_ENABLE_SPARK_FUNCTIONS is on.
class CudfSparkExpressionSelectionTest : public ::testing::Test {
 protected:
  static void SetUpTestCase() {
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
    facebook::velox::functions::sparksql::registerFunctions();
    facebook::velox::functions::prestosql::registerAllScalarFunctions();
  }

  void SetUp() override {
    pool_ = memory::memoryManager()->addLeafPool("", false);
    queryCtx_ = core::QueryCtx::create();
    execCtx_ = std::make_unique<core::ExecCtx>(pool_.get(), queryCtx_.get());
    cudf_velox::CudfConfig::getInstance().allowCpuFallback = false;
    cudf_velox::registerCudf();
    cudf_velox::registerPrestoFunctions("");
    cudf_velox::registerSparkFunctions("");
    rowType_ = ROW({
        {"a", BIGINT()},
        {"b", BIGINT()},
        {"c", INTEGER()},
        {"name", VARCHAR()},
        {"date", DATE()},
        {"c", INTEGER()},
    });

    parse::registerTypeResolver();
  }

  void TearDown() override {
    cudf_velox::unregisterFunctions();
    cudf_velox::unregisterCudf();
    execCtx_.reset();
    queryCtx_.reset();
    pool_.reset();
  }

  std::shared_ptr<memory::MemoryPool> pool_;
  std::shared_ptr<core::QueryCtx> queryCtx_;
  std::unique_ptr<core::ExecCtx> execCtx_;
  RowTypePtr rowType_;
};

// Disabled because this test segfaults in CI while building the typed
// not use cudf code.
TEST_F(
    CudfSparkExpressionSelectionTest,
    DISABLED_functionTopLevelWithNestedAst) {
  auto expr = optimizeTypedExpr(
      "hash_with_seed(42, add(a, b))",
      rowType_,
      queryCtx_.get(),
      execCtx_.get(),
      {.parseIntegerAsBigint = false, .functionPrefix = ""});
  auto cudfExpr = createCudfExpression(
      expr, rowType_, pool_.get(), queryCtx_->queryConfig());
  auto* functionExpr = dynamic_cast<FunctionExpression*>(cudfExpr.get());
  ASSERT_NE(functionExpr, nullptr);
}

TEST_F(CudfSparkExpressionSelectionTest, isNull) {
  auto& config = CudfConfig::getInstance();
  const auto originalPrefix = config.functionNamePrefix;
  SCOPE_EXIT {
    config.functionNamePrefix = originalPrefix;
  };
  for (const std::string prefix : {"", "test_"}) {
    SCOPED_TRACE(prefix);
    config.functionNamePrefix = prefix;
    registerBuiltinFunctions(prefix);
    registerSparkFunctions(prefix);
    for (const auto& type : std::vector<TypePtr>{INTEGER(), DECIMAL(18, 2)}) {
      SCOPED_TRACE(type->toString());
      auto inputType = ROW({{"value", type}});
      auto expression = std::make_shared<core::CallTypedExpr>(
          BOOLEAN(),
          std::vector<core::TypedExprPtr>{
              std::make_shared<core::FieldAccessTypedExpr>(type, "value")},
          prefix + "isnull");

      ASSERT_TRUE(
          FunctionExpression::canEvaluate(
              expression, queryCtx_->queryConfig()));
      ASSERT_EQ(ASTExpression::canEvaluate(expression), !type->isDecimal());
      ASSERT_TRUE(canExprRunOnGpu(expression, nullptr, nullptr));
      auto evaluator = createCudfExpression(
          expression, inputType, pool_.get(), queryCtx_->queryConfig());
      if (type->isDecimal()) {
        ASSERT_NE(dynamic_cast<FunctionExpression*>(evaluator.get()), nullptr);
      } else {
        ASSERT_NE(dynamic_cast<JitExpression*>(evaluator.get()), nullptr);
      }
    }
  }
}

TEST_F(CudfSparkExpressionSelectionTest, isNullDialectRegistration) {
  for (const std::string prefix : {"", "test_"}) {
    SCOPED_TRACE(prefix);
    auto check = [&](const std::string& name, bool expected) {
      SCOPED_TRACE(name);
      auto expression = std::make_shared<core::CallTypedExpr>(
          BOOLEAN(),
          std::vector<core::TypedExprPtr>{
              std::make_shared<core::FieldAccessTypedExpr>(INTEGER(), "value")},
          name);
      EXPECT_EQ(
          FunctionExpression::canEvaluate(expression, queryCtx_->queryConfig()),
          expected);
      EXPECT_EQ(
          createCudfFunction(
              name, expression, pool_.get(), queryCtx_->queryConfig()) !=
              nullptr,
          expected);
    };

    unregisterFunctions();
    registerBuiltinFunctions(prefix);
    check(prefix + "isnull", false);
    check("is_null", false);

    unregisterFunctions();
    registerSparkFunctions(prefix);
    check(prefix + "isnull", true);
    check("is_null", false);

    unregisterFunctions();
    registerPrestoFunctions(prefix);
    check(prefix + "isnull", false);
    check("is_null", true);
    if (!prefix.empty()) {
      check(prefix + "is_null", false);
    }
  }
}

// Spark trims spaces only, and its split takes a regular expression, so the
// builtin and Spark registrations must not include the cuDF Presto versions.
TEST_F(CudfSparkExpressionSelectionTest, sparkTrimAndSplitStayOnCpu) {
  auto canRunOnGpu = [&](const char* sql) {
    auto expr = parseAndInferTypedExpr(
        sql,
        rowType_,
        execCtx_.get(),
        {.parseIntegerAsBigint = false, .functionPrefix = ""});
    return canExprRunOnGpu(expr, queryCtx_.get(), pool_.get());
  };
  // SetUp() registers the Presto functions, which run these on the GPU.
  EXPECT_TRUE(canRunOnGpu("trim(name)"));
  EXPECT_TRUE(canRunOnGpu("split(name, ',')"));

  unregisterFunctions();
  registerBuiltinFunctions("");
  registerSparkFunctions("");
  for (const auto* sql :
       {"trim(name)",
        "ltrim(name)",
        "rtrim(name)",
        "split(name, ',')",
        "split(name, ',', 2)",
        "split(name, ',+', 2)",
        "split(name, ',+', -1)",
        "split(name, ',+', 0)"}) {
    SCOPED_TRACE(sql);
    EXPECT_FALSE(canRunOnGpu(sql));
  }
}

TEST_F(CudfSparkExpressionSelectionTest, signatureAllowsColumnArgsStartswith) {
  // OK: pattern is a constant
  auto ok = optimizeTypedExpr(
      "startswith(name, 'ab')", rowType_, queryCtx_.get(), execCtx_.get());
  ASSERT_TRUE(canExprRunOnGpu(ok, queryCtx_.get(), pool_.get()));

  // OK: null pattern is still a constant and should remain on the cuDF path.
  auto okNull = optimizeTypedExpr(
      "startswith(name, cast(null as varchar))",
      rowType_,
      queryCtx_.get(),
      execCtx_.get());
  ASSERT_TRUE(canExprRunOnGpu(okNull, queryCtx_.get(), pool_.get()));

  // OK: pattern can also come from a column.
  auto okColumn = optimizeTypedExpr(
      "startswith(name, name)", rowType_, queryCtx_.get(), execCtx_.get());
  ASSERT_TRUE(canExprRunOnGpu(okColumn, queryCtx_.get(), pool_.get()));
}

TEST_F(CudfSparkExpressionSelectionTest, signatureAllowsColumnArgsContains) {
  // OK: pattern is a constant
  auto ok = optimizeTypedExpr(
      "contains(name, 'ab')", rowType_, queryCtx_.get(), execCtx_.get());
  ASSERT_TRUE(canExprRunOnGpu(ok, queryCtx_.get(), pool_.get()));

  // OK: the input can also be a constant.
  auto okConstantInput = optimizeTypedExpr(
      "contains('ab', name)", rowType_, queryCtx_.get(), execCtx_.get());
  ASSERT_TRUE(canExprRunOnGpu(okConstantInput, queryCtx_.get(), pool_.get()));

  // OK: null pattern is still a constant and should remain on the cuDF path.
  auto okNull = optimizeTypedExpr(
      "contains(name, cast(null as varchar))",
      rowType_,
      queryCtx_.get(),
      execCtx_.get());
  ASSERT_TRUE(canExprRunOnGpu(okNull, queryCtx_.get(), pool_.get()));

  // OK: pattern can also come from a column.
  auto okColumn = optimizeTypedExpr(
      "contains(name, name)", rowType_, queryCtx_.get(), execCtx_.get());
  ASSERT_TRUE(canExprRunOnGpu(okColumn, queryCtx_.get(), pool_.get()));
}

TEST_F(CudfSparkExpressionSelectionTest, signatureAllowsColumnArgsEndswith) {
  // OK: pattern is a constant
  auto ok = optimizeTypedExpr(
      "endswith(name, 'ab')", rowType_, queryCtx_.get(), execCtx_.get());
  ASSERT_TRUE(canExprRunOnGpu(ok, queryCtx_.get(), pool_.get()));

  // OK: the input can also be a constant.
  auto okConstantInput = optimizeTypedExpr(
      "endswith('ab', name)", rowType_, queryCtx_.get(), execCtx_.get());
  ASSERT_TRUE(canExprRunOnGpu(okConstantInput, queryCtx_.get(), pool_.get()));

  // OK: null pattern is still a constant and should remain on the cuDF path.
  auto okNull = optimizeTypedExpr(
      "endswith(name, cast(null as varchar))",
      rowType_,
      queryCtx_.get(),
      execCtx_.get());
  ASSERT_TRUE(canExprRunOnGpu(okNull, queryCtx_.get(), pool_.get()));

  // OK: pattern can also come from a column.
  auto okColumn = optimizeTypedExpr(
      "endswith(name, name)", rowType_, queryCtx_.get(), execCtx_.get());
  ASSERT_TRUE(canExprRunOnGpu(okColumn, queryCtx_.get(), pool_.get()));
}

TEST_F(CudfSparkExpressionSelectionTest, signatureArityAndConstantsSubstring) {
  // Spark substring registers integer positions and lengths, where the
  // Presto-compatible substr covered in the common test takes bigint.
  parse::ParseOptions sparkLiteralOptions;
  sparkLiteralOptions.parseIntegerAsBigint = false;
  auto okSparkLiteralArgs = optimizeTypedExpr(
      "substring(name, 1, 5)",
      rowType_,
      queryCtx_.get(),
      execCtx_.get(),
      sparkLiteralOptions);
  ASSERT_TRUE(
      canExprRunOnGpu(okSparkLiteralArgs, queryCtx_.get(), pool_.get()));

  // OK: Spark substring supports integer start and length columns. This also
  // verifies that the cuDF `substr` function name routes to Spark semantics
  // when Spark functions are registered.
  auto okStartColumn = optimizeTypedExpr(
      "substr(name, c)", rowType_, queryCtx_.get(), execCtx_.get());
  ASSERT_TRUE(canExprRunOnGpu(okStartColumn, queryCtx_.get(), pool_.get()));

  auto okStartAndLengthColumns = optimizeTypedExpr(
      "substring(name, c, c)", rowType_, queryCtx_.get(), execCtx_.get());
  ASSERT_TRUE(
      canExprRunOnGpu(okStartAndLengthColumns, queryCtx_.get(), pool_.get()));
}

TEST_F(CudfSparkExpressionSelectionTest, signatureArrayAccessGet) {
  auto arrayRowType = ROW({
      {"arr", ARRAY(INTEGER())},
      {"idx_bigint", BIGINT()},
      {"idx_integer", INTEGER()},
  });

  auto bigintExpr = parseAndInferTypedExpr(
      "get(arr, idx_bigint)", arrayRowType, execCtx_.get());
  ASSERT_TRUE(canExprRunOnGpu(bigintExpr, queryCtx_.get(), pool_.get()));

  auto integerExpr = parseAndInferTypedExpr(
      "get(arr, idx_integer)", arrayRowType, execCtx_.get());
  ASSERT_TRUE(canExprRunOnGpu(integerExpr, queryCtx_.get(), pool_.get()));
}

TEST_F(CudfSparkExpressionSelectionTest, signatureGetSmallIntegralIndices) {
  auto arrayRowType = ROW({
      {"arr", ARRAY(INTEGER())},
      {"idx_tinyint", TINYINT()},
      {"idx_smallint", SMALLINT()},
  });

  auto tinyintExpr = parseAndInferTypedExpr(
      "get(arr, idx_tinyint)", arrayRowType, execCtx_.get());
  ASSERT_TRUE(canExprRunOnGpu(tinyintExpr, queryCtx_.get(), pool_.get()));

  auto smallintExpr = parseAndInferTypedExpr(
      "get(arr, idx_smallint)", arrayRowType, execCtx_.get());
  ASSERT_TRUE(canExprRunOnGpu(smallintExpr, queryCtx_.get(), pool_.get()));
}

TEST_F(CudfSparkExpressionSelectionTest, signatureVarargsHashWithSeed) {
  // canExprRunOnGpu reads these settings directly; no driver re-registration is
  // needed.
  auto& config = CudfConfig::getInstance();
  const auto originalUnit = config.timestampUnit;
  config.allowCpuFallback = true;
  SCOPE_EXIT {
    config.allowCpuFallback = false;
    config.timestampUnit = originalUnit;
  };

  auto multiCol = optimizeTypedExpr(
      "hash_with_seed(42, a, b)",
      rowType_,
      queryCtx_.get(),
      execCtx_.get(),
      {.parseIntegerAsBigint = false, .functionPrefix = ""});
  ASSERT_TRUE(canExprRunOnGpu(multiCol, queryCtx_.get(), pool_.get()));

  auto inputType = ROW({
      {"a", BIGINT()},
      {"ts", TIMESTAMP()},
      {"row_ts", ROW({{"ts", TIMESTAMP()}})},
      {"arr_row", ARRAY(ROW({{"x", INTEGER()}}))},
  });

  // Under the default microsecond unit, Spark hash on TIMESTAMP runs on GPU.
  auto defaultMicrosTs = optimizeTypedExpr(
      "hash_with_seed(42, ts)",
      inputType,
      queryCtx_.get(),
      execCtx_.get(),
      {.parseIntegerAsBigint = false, .functionPrefix = ""});
  ASSERT_TRUE(canExprRunOnGpu(defaultMicrosTs, queryCtx_.get(), pool_.get()));

  // cuDF's Spark hash rejects non-microsecond timestamps at any nesting depth
  // and arrays of rows. The GPU evaluator receives no column for a constant
  // data argument.
  config.timestampUnit = cudf::type_id::TIMESTAMP_NANOSECONDS;
  for (const auto* sql : {
           "hash_with_seed(42, ts)",
           "hash_with_seed(42, row_ts)",
           "hash_with_seed(42, arr_row)",
           "hash_with_seed(42, a, 7)",
       }) {
    SCOPED_TRACE(sql);
    auto expr = optimizeTypedExpr(
        sql,
        inputType,
        queryCtx_.get(),
        execCtx_.get(),
        {.parseIntegerAsBigint = false, .functionPrefix = ""});
    ASSERT_FALSE(canExprRunOnGpu(expr, queryCtx_.get(), pool_.get()));
  }

  config.timestampUnit = cudf::type_id::TIMESTAMP_MICROSECONDS;
  auto microsTs = optimizeTypedExpr(
      "hash_with_seed(42, ts)",
      inputType,
      queryCtx_.get(),
      execCtx_.get(),
      {.parseIntegerAsBigint = false, .functionPrefix = ""});
  ASSERT_TRUE(canExprRunOnGpu(microsTs, queryCtx_.get(), pool_.get()));

  // Single-column hash_with_seed is supported.
  auto singleCol = optimizeTypedExpr(
      "hash_with_seed(42, a)",
      rowType_,
      queryCtx_.get(),
      execCtx_.get(),
      {.parseIntegerAsBigint = false, .functionPrefix = ""});
  ASSERT_TRUE(canExprRunOnGpu(singleCol, queryCtx_.get(), pool_.get()));

  // Bad: first arg must be constant seed
  try {
    auto bad = optimizeTypedExpr(
        "hash_with_seed(c, b)",
        rowType_,
        queryCtx_.get(),
        execCtx_.get(),
        {.parseIntegerAsBigint = false, .functionPrefix = ""});
    // If compilation succeeds, the compiled check must fail.
    ASSERT_FALSE(canExprRunOnGpu(bad, queryCtx_.get(), pool_.get()));
  } catch (const VeloxUserError&) {
    // Treat compile-time validation failure as unsupported.
    SUCCEED();
  }
}

} // namespace
