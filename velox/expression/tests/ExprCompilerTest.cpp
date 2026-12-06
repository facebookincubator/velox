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
#include "gtest/gtest.h"
#include "velox/common/base/tests/GTestUtils.h"
#include "velox/core/Expressions.h"
#include "velox/expression/ConstantExpr.h"
#include "velox/expression/Expr.h"
#include "velox/expression/FieldReference.h"
#include "velox/expression/VectorFunctionListener.h"
#include "velox/functions/prestosql/registration/RegistrationFunctions.h"
#include "velox/functions/prestosql/types/JsonType.h"
#include "velox/parse/ExpressionsParser.h"
#include "velox/parse/TypeResolver.h"
#include "velox/vector/VectorSaver.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

namespace facebook::velox::exec::test {

class ExprCompilerTest : public testing::Test,
                         public velox::test::VectorTestBase {
 protected:
  static void SetUpTestCase() {
    parse::registerTypeResolver();
    functions::prestosql::registerAllScalarFunctions();
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
  }

  void SetUp() override {
    functions::prestosql::registerAllScalarFunctions();
  }

  core::TypedExprPtr makeTypedExpr(
      const std::string& text,
      const RowTypePtr& rowType) {
    auto untyped = parse::DuckSqlExpressionsParser().parseExpr(text);
    return core::Expressions::inferTypes(untyped, rowType, execCtx_->pool());
  }

  core::TypedExprPtr andCall(
      const core::TypedExprPtr& a,
      const core::TypedExprPtr& b) {
    return std::make_shared<core::CallTypedExpr>(BOOLEAN(), "and", a, b);
  }

  core::TypedExprPtr orCall(
      const core::TypedExprPtr& a,
      const core::TypedExprPtr& b) {
    return std::make_shared<core::CallTypedExpr>(BOOLEAN(), "or", a, b);
  }

  core::TypedExprPtr concatCall(
      const std::vector<core::TypedExprPtr>& args,
      TypePtr returnType = nullptr) {
    VELOX_CHECK_GE(args.size(), 2);
    if (!returnType) {
      returnType = args[0]->type();
    }
    return std::make_shared<core::CallTypedExpr>(returnType, args, "concat");
  }

  core::TypedExprPtr call(
      const std::string& name,
      const std::vector<core::TypedExprPtr>& args) {
    std::vector<TypePtr> argTypes;
    for (auto& arg : args) {
      argTypes.push_back(arg->type());
    }
    auto returnType = parse::resolveScalarFunctionType(name, argTypes);
    return std::make_shared<core::CallTypedExpr>(returnType, args, name);
  }

  core::TypedExprPtr bigint(int64_t value) {
    return std::make_shared<core::ConstantTypedExpr>(BIGINT(), value);
  }

  core::TypedExprPtr varchar(const std::string& value) {
    return std::make_shared<core::ConstantTypedExpr>(VARCHAR(), variant(value));
  }

  core::TypedExprPtr double_(double value) {
    return std::make_shared<core::ConstantTypedExpr>(DOUBLE(), value);
  }

  std::function<core::TypedExprPtr(const std::string& name)> makeField(
      const RowTypePtr& rowType) {
    return [&](const std::string& name) -> core::TypedExprPtr {
      auto type = rowType->findChild(name);
      return std::make_shared<core::FieldAccessTypedExpr>(type, name);
    };
  }

  std::unique_ptr<ExprSet> compile(const core::TypedExprPtr& expr) {
    return std::make_unique<ExprSet>(
        std::vector<core::TypedExprPtr>{expr}, execCtx_.get());
  }

  std::shared_ptr<core::QueryCtx> queryCtx_{velox::core::QueryCtx::create()};
  std::unique_ptr<core::ExecCtx> execCtx_{
      std::make_unique<core::ExecCtx>(pool_.get(), queryCtx_.get())};
};

TEST_F(ExprCompilerTest, constantFolding) {
  auto rowType = ROW({"a"}, {BIGINT()});

  auto field = makeField(rowType);

  // a + (1 + 5) => a + 6
  auto expression =
      call("plus", {field("a"), call("plus", {bigint(1), bigint(5)})});
  ASSERT_EQ("plus(a, 6:BIGINT)", compile(expression)->toString());

  // (a + 1) + 5 is not folded.
  expression = call("plus", {call("plus", {field("a"), bigint(1)}), bigint(5)});
  ASSERT_EQ(
      "plus(plus(a, 1:BIGINT), 5:BIGINT)", compile(expression)->toString());
}

TEST_F(ExprCompilerTest, andFlattening) {
  auto rowType =
      ROW({"a", "b", "c", "d"}, {BOOLEAN(), BOOLEAN(), BOOLEAN(), BOOLEAN()});

  auto field = makeField(rowType);

  auto expression =
      andCall(field("a"), andCall(field("b"), andCall(field("c"), field("d"))));
  ASSERT_EQ("and(a, b, c, d)", compile(expression)->toString());

  expression =
      andCall(andCall(andCall(field("a"), field("b")), field("c")), field("d"));
  ASSERT_EQ("and(a, b, c, d)", compile(expression)->toString());

  expression =
      andCall(andCall(field("a"), field("b")), andCall(field("c"), field("d")));
  ASSERT_EQ("and(a, b, c, d)", compile(expression)->toString());

  expression =
      orCall(field("a"), andCall(field("b"), andCall(field("c"), field("d"))));
  ASSERT_EQ("or(a, and(b, c, d))", compile(expression)->toString());

  // Verify no flattening happens when AND is mixed with OR.
  expression =
      andCall(field("a"), orCall(field("b"), andCall(field("c"), field("d"))));
  ASSERT_EQ("and(a, or(b, and(c, d)))", compile(expression)->toString());
}

TEST_F(ExprCompilerTest, orFlattening) {
  auto rowType =
      ROW({"a", "b", "c", "d"}, {BOOLEAN(), BOOLEAN(), BOOLEAN(), BOOLEAN()});

  auto field = makeField(rowType);

  auto expression =
      orCall(field("a"), orCall(field("b"), orCall(field("c"), field("d"))));
  ASSERT_EQ("or(a, b, c, d)", compile(expression)->toString());

  expression =
      orCall(orCall(orCall(field("a"), field("b")), field("c")), field("d"));
  ASSERT_EQ("or(a, b, c, d)", compile(expression)->toString());

  expression =
      orCall(orCall(field("a"), field("b")), orCall(field("c"), field("d")));
  ASSERT_EQ("or(a, b, c, d)", compile(expression)->toString());

  expression =
      andCall(field("a"), orCall(field("b"), orCall(field("c"), field("d"))));
  ASSERT_EQ("and(a, or(b, c, d))", compile(expression)->toString());
}

TEST_F(ExprCompilerTest, concatStringFlattening) {
  auto rowType =
      ROW({"a", "b", "c", "d"}, {VARCHAR(), VARCHAR(), VARCHAR(), VARCHAR()});

  auto field = makeField(rowType);

  auto expression = concatCall(
      {field("a"),
       concatCall({field("b"), concatCall({field("c"), field("d")})})});
  ASSERT_EQ("concat(a, b, c, d)", compile(expression)->toString());

  expression = concatCall(
      {concatCall({field("a"), field("b"), field("c")}),
       field("a"),
       concatCall({field("d"), field("d")})});
  ASSERT_EQ("concat(a, b, c, a, d, d)", compile(expression)->toString());

  expression = concatCall(
      {field("a"), concatCall({field("b"), field("c")}), field("d")});
  ASSERT_EQ("concat(a, b, c, d)", compile(expression)->toString());

  // Inner concatCall is constant folded during expression compilation.
  expression = concatCall(
      {field("a"), concatCall({varchar("---"), varchar("...")}), field("b")});
  ASSERT_EQ("concat(a, ---...:VARCHAR, b)", compile(expression)->toString());
}

TEST_F(ExprCompilerTest, concatArrayFlattening) {
  // Verify that array concat is flattened only if all its inputs are of the
  // same type.
  auto rowType =
      ROW({"array1", "array2", "intVal"},
          {ARRAY(INTEGER()), ARRAY(INTEGER()), INTEGER()});

  auto field = makeField(rowType);

  // concat(array1, concat(array2, array2)) => concat(array1, array2, array2)
  auto expression = concatCall(
      {field("array1"), concatCall({field("array2"), field("array2")})});
  ASSERT_EQ("concat(array1, array2, array2)", compile(expression)->toString());

  // concat(array1, concat(array2, concat(array2, intVal)))
  // => concat(array1, array2, concat(array2, intVal))
  expression = concatCall(
      {field("array1"),
       concatCall(
           {field("array2"), concatCall({field("array2"), field("intVal")})})});
  ASSERT_EQ(
      "concat(array1, array2, concat(array2, intVal))",
      compile(expression)->toString());

  // concat(intVal, concat(array2, concat(array2, array1)))
  // => concat(intVal, concat(array2, array2, array1))
  expression = concatCall(
      {field("intVal"),
       concatCall(
           {field("array2"), concatCall({field("array2"), field("array1")})})},
      ARRAY(INTEGER()));
  ASSERT_EQ(
      "concat(intVal, concat(array2, array2, array1))",
      compile(expression)->toString());

  // concat(concat(array2, concat(array2, array1)), intVal)
  // => concat(concat(array2, array2, array1), intVal, )
  expression = concatCall(
      {concatCall(
           {field("array2"), concatCall({field("array2"), field("array1")})}),
       field("intVal")},
      ARRAY(INTEGER()));
  ASSERT_EQ(
      "concat(concat(array2, array2, array1), intVal)",
      compile(expression)->toString());
}

TEST_F(ExprCompilerTest, functionNameNotRegistered) {
  auto expression = std::make_shared<core::CallTypedExpr>(
      VARCHAR(), "not_registered_function", varchar("---"), varchar("..."));

  VELOX_ASSERT_THROW(
      compile(expression),
      "Scalar function name not registered: not_registered_function, "
      "called with arguments: (VARCHAR, VARCHAR).");
}

TEST_F(ExprCompilerTest, functionSignatureNotRegistered) {
  // Concat of two integers isn't supported.
  auto expression = concatCall({bigint(1), bigint(2)});

  VELOX_ASSERT_THROW(
      compile(expression),
      "Scalar function concat not registered with arguments: (BIGINT, BIGINT)");
}

TEST_F(ExprCompilerTest, constantFromFlatVector) {
  auto expression = std::make_shared<core::ConstantTypedExpr>(
      makeFlatVector<int64_t>({137, 23, -10}));

  ASSERT_TRUE(expression->valueVector()->isConstantEncoding());

  auto exprSet = compile(expression);
  ASSERT_EQ("137:BIGINT", compile(expression)->toString());
}

TEST_F(ExprCompilerTest, complexConstantCopy) {
  // Returns the value of the ConstantExpr compiled from plan constant 'value'.
  auto compiledValue = [](const VectorPtr& value, core::ExecCtx* execCtx) {
    ExprSet exprSet(
        std::vector<core::TypedExprPtr>{
            std::make_shared<core::ConstantTypedExpr>(value)},
        execCtx);
    return std::dynamic_pointer_cast<ConstantExpr>(exprSet.expr(0))->value();
  };
  const auto maxBytes = queryCtx_->queryConfig().exprMaxPrivateConstantBytes();

  const auto emptyArray =
      BaseVector::wrapInConstant(1, 0, makeArrayVector<int64_t>({{}}));
  const auto array = BaseVector::wrapInConstant(
      1, 0, makeArrayVector<int64_t>({{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10}}));

  // Small complex constants are copied into each ExprSet.
  for (const auto& value : {emptyArray, array}) {
    SCOPED_TRACE(value->toString(0));
    ASSERT_LE(value->retainedSize(), maxBytes);

    auto first = compiledValue(value, execCtx_.get());
    auto second = compiledValue(value, execCtx_.get());
    ASSERT_NE(first->valueVector().get(), value->valueVector().get());
    ASSERT_NE(second->valueVector().get(), value->valueVector().get());
    ASSERT_NE(first->valueVector().get(), second->valueVector().get());
    velox::test::assertEqualVectors(value, first);
    velox::test::assertEqualVectors(value, second);
  }

  // 0 disables the copy.
  {
    auto queryCtx = core::QueryCtx::create(
        nullptr,
        core::QueryConfig{
            {{core::QueryConfig::kExprMaxPrivateConstantBytes, "0"}}});
    core::ExecCtx execCtx(pool_.get(), queryCtx.get());
    ASSERT_EQ(compiledValue(emptyArray, &execCtx).get(), emptyArray.get());
  }

  // The copy is flat, so small constants with other encodings stay shared to
  // keep their encoding.
  {
    const auto dictionaryArray = BaseVector::wrapInConstant(
        1,
        0,
        makeArrayVector(
            {0},
            wrapInDictionary(
                makeIndices({2, 0, 1}), makeFlatVector<int32_t>({1, 2, 3}))));
    const auto flatMap = BaseVector::wrapInConstant(
        1, 0, makeFlatMapVectorFromJson<int64_t, int64_t>({"{2:99, 7:70}"}));
    for (const auto& value : {dictionaryArray, flatMap}) {
      SCOPED_TRACE(value->toString(0));
      ASSERT_LE(value->retainedSize(), maxBytes);
      ASSERT_EQ(compiledValue(value, execCtx_.get()).get(), value.get());
    }
  }

  // Copying a non-inlined string into another pool allocates a new string
  // buffer larger than the default limit, so the constant stays shared even
  // when its own string buffer is small.
  {
    std::stringstream serialized;
    saveVector(
        *makeArrayVector<std::string>({{"a string longer than 12 bytes"}}),
        serialized);
    const auto planPool = rootPool_->addLeafChild("plan");
    const auto array = BaseVector::wrapInConstant(
        1, 0, restoreVector(serialized, planPool.get()));
    ASSERT_LE(array->retainedSize(), maxBytes);
    ASSERT_EQ(compiledValue(array, execCtx_.get()).get(), array.get());
  }

  // A map with non-inlined string keys holds a string buffer larger than the
  // default limit, so it stays shared.
  {
    std::vector<std::string> keys;
    keys.reserve(11);
    for (auto i = 0; i < 11; ++i) {
      keys.push_back(fmt::format("string_map_key_{:03}", i));
    }
    const auto map = BaseVector::wrapInConstant(
        1,
        0,
        makeMapVector(
            {0},
            makeFlatVector<std::string>(keys),
            makeFlatVector<int64_t>(11, [](auto row) { return row; })));
    ASSERT_GT(map->retainedSize(), maxBytes);
    ASSERT_EQ(compiledValue(map, execCtx_.get()).get(), map.get());
  }
}

TEST_F(ExprCompilerTest, customTypeConstant) {
  auto expression =
      std::make_shared<core::ConstantTypedExpr>(JSON(), "[1, 2, 3]");

  auto exprSet = compile(expression);
  ASSERT_EQ("[1, 2, 3]:JSON", compile(expression)->toString());
}

TEST_F(ExprCompilerTest, rewrites) {
  auto rowType = ROW({"c0", "c1"}, {ARRAY(VARCHAR()), BIGINT()});
  auto arraySortSql =
      "array_sort(c0, (x, y) -> if(length(x) < length(y), (-1)::integer, if(length(x) > length(y), 1::integer, 0::integer)))";

  ASSERT_NO_THROW(
      std::make_unique<ExprSet>(
          std::vector<core::TypedExprPtr>{
              makeTypedExpr(arraySortSql, rowType),
              makeTypedExpr("c1 + 5", rowType),
          },
          execCtx_.get()));

  auto exprSet = compile(makeTypedExpr(
      "reduce(c0, 1, (s, x) -> s + x * 2, s -> s)",
      ROW({"c0"}, {ARRAY(BIGINT())})));
  ASSERT_EQ(exprSet->size(), 1);
  ASSERT_EQ(
      exprSet->expr(0)->toString(),
      "plus(1:BIGINT, array_sum_propagate_element_null(transform(c0, (x) -> multiply(x, 2:BIGINT))))");

  exprSet = compile(makeTypedExpr(
      "reduce(c0, 1, (s, x) -> (s + 2) - x, s -> s)",
      ROW({"c0"}, {ARRAY(BIGINT())})));
  ASSERT_EQ(exprSet->size(), 1);
  ASSERT_EQ(
      exprSet->expr(0)->toString(),
      "plus(1:BIGINT, array_sum_propagate_element_null(transform(c0, (x) -> minus(2:BIGINT, x))))");

  exprSet = compile(makeTypedExpr(
      "reduce(c0, 1, (s, x) -> if(x % 2 = 0, s + 3, s), s -> s)",
      ROW({"c0"}, {ARRAY(BIGINT())})));
  ASSERT_EQ(exprSet->size(), 1);
  ASSERT_EQ(
      exprSet->expr(0)->toString(),
      "plus(1:BIGINT, array_sum_propagate_element_null(transform(c0, (x) -> switch(eq(mod(x, 2:BIGINT), 0:BIGINT), 3:BIGINT, 0:BIGINT))))");
}

TEST_F(ExprCompilerTest, eliminateUnnecessaryCast) {
  auto exprSet =
      compile(makeTypedExpr("cast(c0 as BIGINT)", ROW({{"c0", BIGINT()}})));
  ASSERT_EQ(exprSet->size(), 1);
  ASSERT_TRUE(dynamic_cast<const FieldReference*>(exprSet->expr(0).get()));
}

TEST_F(ExprCompilerTest, lambdaExpr) {
  // Ensure that metadata computation correctly pulls in distinct fields from
  // captured columns.

  // Case 1: Standalone Expression
  auto exprSet = compile(makeTypedExpr(
      "find_first_index(c0, (x) -> (x = c1))",
      ROW({"c0", "c1"}, {ARRAY(VARCHAR()), VARCHAR()})));
  ASSERT_EQ(exprSet->size(), 1);
  auto distinctFields = exprSet->expr(0)->distinctFields();
  ASSERT_EQ(distinctFields.size(), 2);

  // Case 2: Shared expression where the metadata is recomputed.
  exprSet = compile(makeTypedExpr(
      "if (find_first_index(c0, (x) -> (x = c1)) - 1 = 0, null::bigint, "
      "find_first_index(c0, (x) -> (x = c1)) - 1)",
      ROW({"c0", "c1"}, {ARRAY(VARCHAR()), VARCHAR()})));
  ASSERT_EQ(exprSet->size(), 1);
  distinctFields = exprSet->expr(0)->distinctFields();
  ASSERT_EQ(distinctFields.size(), 2);
}

TEST_F(ExprCompilerTest, exprDeduplication) {
  auto testExprDedup = [&](const core::TypedExprPtr& expression,
                           bool shouldDedup,
                           bool expectDedup,
                           const std::string& description) {
    std::unordered_map<std::string, std::string> configData(
        {{core::QueryConfig::kExprDedupNonDeterministic,
          shouldDedup ? "true" : "false"}});
    auto queryCtx = velox::core::QueryCtx::create(
        nullptr, core::QueryConfig(std::move(configData)));
    auto execCtx = std::make_unique<core::ExecCtx>(pool_.get(), queryCtx.get());

    auto exprSet = std::make_unique<ExprSet>(
        std::vector<core::TypedExprPtr>{expression}, execCtx.get());

    ASSERT_EQ(exprSet->size(), 1);
    auto& expr = exprSet->expr(0);
    auto& leftInput = expr->inputs()[0];
    auto& rightInput = expr->inputs()[1];

    if (expectDedup) {
      EXPECT_EQ(leftInput.get(), rightInput.get()) << description;
    } else {
      EXPECT_NE(leftInput.get(), rightInput.get()) << description;
    }
  };

  // Test deterministic expressions - should always be deduplicated regardless
  // of config
  auto rowType = ROW({"c0"}, {BIGINT()});
  auto deterministicExpr = call(
      "plus",
      {call("plus", {makeField(rowType)("c0"), bigint(1)}),
       call("plus", {makeField(rowType)("c0"), bigint(1)})});

  testExprDedup(
      deterministicExpr,
      true,
      true,
      "Deterministic expressions should be deduplicated when config is true");
  testExprDedup(
      deterministicExpr,
      false,
      true,
      "Deterministic expressions should always be deduplicated regardless of config");

  // Test non-deterministic expressions - behavior depends on config
  auto nonDeterministicExpr =
      call("plus", {call("rand", {}), call("rand", {})});

  testExprDedup(
      nonDeterministicExpr,
      true,
      true,
      "Non-deterministic expressions should be deduplicated when config is true");
  testExprDedup(
      nonDeterministicExpr,
      false,
      false,
      "Non-deterministic expressions should NOT be deduplicated when config is false");
}

// An expression that shares subexpressions compiles each of them once, and the
// compiled expression shares them too.
TEST_F(ExprCompilerTest, sharedSubexpressions) {
  // Each level refers to the level below three times: 30 levels make about 60
  // nodes, but 3^30 paths from the top.
  core::TypedExprPtr expr = makeField(ROW("c0", BIGINT()))("c0");
  for (auto i = 0; i < 30; ++i) {
    expr = call("plus", {call("plus", {expr, expr}), expr});
  }

  const auto exprSet = compile(expr);
  ASSERT_EQ(exprSet->size(), 1);
  const auto& compiled = exprSet->expr(0);
  EXPECT_EQ(
      compiled->inputs()[0]->inputs()[1].get(), compiled->inputs()[1].get());
}

TEST_F(ExprCompilerTest, simpleFunctionMemoryPool) {
  // Test that MemoryPool is correctly passed through ExprCompiler to
  // SimpleFunctions that have initialize() with memoryPool parameter.
  // empty_approx_set() creates an HLL sketch.
  auto expression = call("empty_approx_set", {});
  auto exprSet = compile(expression);
  ASSERT_EQ(exprSet->size(), 1);

  auto input = makeRowVector(ROW({}, {}), 1);
  SelectivityVector rows(1);
  EvalCtx evalCtx(execCtx_.get(), exprSet.get(), input.get());
  std::vector<VectorPtr> results(1);
  exprSet->eval(rows, evalCtx, results);

  // Verify result - eval should create the vector
  ASSERT_TRUE(results[0] != nullptr) << "Result vector was not created";
  ASSERT_EQ(results[0]->size(), 1) << "Result vector has wrong size";
  ASSERT_FALSE(results[0]->isNullAt(0));

  // empty_approx_set() returns a constant.
  DecodedVector decoded(*results[0], rows);
  ASSERT_FALSE(decoded.isNullAt(0)) << "Decoded result is null";

  auto stringView = decoded.valueAt<StringView>(0);
  ASSERT_GT(stringView.size(), 0) << "HLL sketch is empty";
}

class TrackingListenerFactory : public VectorFunctionListenerFactory {
 public:
  std::optional<VectorFunctionListeners> create(
      std::string_view name,
      const VectorFunctionMetadata& /*metadata*/,
      const core::QueryConfig& /*queryConfig*/) override {
    trackedNames.emplace_back(name);
    return std::nullopt;
  }

  std::vector<std::string> trackedNames;
};

class CountingListenerFactory : public VectorFunctionListenerFactory {
 public:
  CountingListenerFactory()
      : preCount(std::make_shared<std::atomic<int>>(0)),
        postCount(std::make_shared<std::atomic<int>>(0)) {}

  std::optional<VectorFunctionListeners> create(
      std::string_view /*functionName*/,
      const VectorFunctionMetadata& /*metadata*/,
      const core::QueryConfig& /*queryConfig*/) override {
    return VectorFunctionListeners{
        std::make_shared<PreApplyListener>(
            [counter = preCount](
                std::string_view /*functionName*/,
                const SelectivityVector& /*rows*/,
                const std::vector<VectorPtr>& /*args*/,
                const TypePtr& /*outputType*/,
                const EvalCtx& /*context*/) { ++(*counter); }),
        std::make_shared<PostApplyListener>(
            [counter = postCount](
                std::string_view /*functionName*/,
                const SelectivityVector& /*rows*/,
                const std::vector<VectorPtr>& /*args*/,
                const TypePtr& /*outputType*/,
                const EvalCtx& /*context*/,
                const VectorPtr& /*result*/,
                std::exception_ptr /*error*/) { ++(*counter); }),
    };
  }

  std::shared_ptr<std::atomic<int>> preCount;
  std::shared_ptr<std::atomic<int>> postCount;
};

class SelectiveListenerFactory : public VectorFunctionListenerFactory {
 public:
  explicit SelectiveListenerFactory(
      std::string targetName,
      std::shared_ptr<std::atomic<int>> counter)
      : targetName_(std::move(targetName)), counter_(std::move(counter)) {}

  std::optional<VectorFunctionListeners> create(
      std::string_view name,
      const VectorFunctionMetadata& /*metadata*/,
      const core::QueryConfig& /*queryConfig*/) override {
    if (name != targetName_) {
      return std::nullopt;
    }
    return VectorFunctionListeners{
        std::make_shared<PreApplyListener>(
            [counter = counter_](
                std::string_view /*functionName*/,
                const SelectivityVector& /*rows*/,
                const std::vector<VectorPtr>& /*args*/,
                const TypePtr& /*outputType*/,
                const EvalCtx& /*context*/) { ++(*counter); }),
        nullptr,
    };
  }

 private:
  std::string targetName_;
  std::shared_ptr<std::atomic<int>> counter_;
};

TEST_F(ExprCompilerTest, listenerFactory) {
  auto factory = std::make_shared<TrackingListenerFactory>();
  registerVectorFunctionListenerFactory(factory);

  auto rowType = ROW({"a"}, {BIGINT()});
  auto field = makeField(rowType);
  auto expression = call("plus", {field("a"), bigint(1)});
  auto exprSet = compile(expression);
  ASSERT_EQ(factory->trackedNames.size(), 1);
  EXPECT_EQ(factory->trackedNames[0], "plus");

  auto input = makeNamedRowVector("a", makeFlatVector<int64_t>({1, 2, 3}));
  SelectivityVector rows(3);
  EvalCtx evalCtx(execCtx_.get(), exprSet.get(), input.get());
  std::vector<VectorPtr> results(1);
  exprSet->eval(rows, evalCtx, results);

  auto expected = makeFlatVector<int64_t>({2, 3, 4});
  velox::test::assertEqualVectors(expected, results[0]);
  unregisterVectorFunctionListenerFactory(factory);
}

TEST_F(ExprCompilerTest, listenerNotCalledForSpecialForms) {
  auto factory = std::make_shared<TrackingListenerFactory>();
  registerVectorFunctionListenerFactory(factory);

  auto rowType = ROW({"a", "b"}, {BOOLEAN(), BOOLEAN()});
  auto field = makeField(rowType);
  auto expression = andCall(field("a"), field("b"));
  compile(expression);

  EXPECT_TRUE(factory->trackedNames.empty());
  unregisterVectorFunctionListenerFactory(factory);
}

TEST_F(ExprCompilerTest, listenerPrePostCallbacks) {
  auto factory = std::make_shared<CountingListenerFactory>();
  registerVectorFunctionListenerFactory(factory);

  auto rowType = ROW({"a"}, {BIGINT()});
  auto field = makeField(rowType);
  auto expression = call("plus", {field("a"), bigint(1)});
  auto exprSet = compile(expression);

  auto input = makeNamedRowVector("a", makeFlatVector<int64_t>({1, 2, 3}));
  SelectivityVector rows(3);
  EvalCtx evalCtx(execCtx_.get(), exprSet.get(), input.get());
  std::vector<VectorPtr> results(1);
  exprSet->eval(rows, evalCtx, results);

  EXPECT_EQ(factory->preCount->load(), 1);
  EXPECT_EQ(factory->postCount->load(), 1);
  auto expected = makeFlatVector<int64_t>({2, 3, 4});
  velox::test::assertEqualVectors(expected, results[0]);
  unregisterVectorFunctionListenerFactory(factory);
}

TEST_F(ExprCompilerTest, listenerSelectiveHooking) {
  auto hookCount = std::make_shared<std::atomic<int>>(0);
  auto factory = std::make_shared<SelectiveListenerFactory>("plus", hookCount);
  registerVectorFunctionListenerFactory(factory);

  auto rowType = ROW({"a"}, {BIGINT()});
  auto field = makeField(rowType);
  auto expression =
      call("plus", {call("multiply", {field("a"), bigint(2)}), bigint(1)});
  auto exprSet = compile(expression);

  auto input = makeNamedRowVector("a", makeFlatVector<int64_t>({1, 2, 3}));
  SelectivityVector rows(3);
  EvalCtx evalCtx(execCtx_.get(), exprSet.get(), input.get());
  std::vector<VectorPtr> results(1);
  exprSet->eval(rows, evalCtx, results);

  EXPECT_EQ(hookCount->load(), 1);
  auto expected = makeFlatVector<int64_t>({3, 5, 7});
  velox::test::assertEqualVectors(expected, results[0]);
  unregisterVectorFunctionListenerFactory(factory);
}

TEST_F(ExprCompilerTest, listenerPreThrows) {
  class ThrowingPreFactory : public VectorFunctionListenerFactory {
   public:
    std::optional<VectorFunctionListeners> create(
        std::string_view /*functionName*/,
        const VectorFunctionMetadata& /*metadata*/,
        const core::QueryConfig& /*queryConfig*/) override {
      return VectorFunctionListeners{
          std::make_shared<PreApplyListener>(
              [](std::string_view /*functionName*/,
                 const SelectivityVector& /*rows*/,
                 const std::vector<VectorPtr>& /*args*/,
                 const TypePtr& /*outputType*/,
                 const EvalCtx& /*context*/) {
                VELOX_USER_FAIL("pre-listener error");
              }),
          nullptr,
      };
    }
  };

  auto factory = std::make_shared<ThrowingPreFactory>();
  registerVectorFunctionListenerFactory(factory);

  auto rowType = ROW({"a"}, {BIGINT()});
  auto field = makeField(rowType);
  auto expression = call("plus", {field("a"), bigint(1)});
  auto exprSet = compile(expression);

  auto input = makeNamedRowVector("a", makeFlatVector<int64_t>({1, 2, 3}));
  SelectivityVector rows(3);
  EvalCtx evalCtx(execCtx_.get(), exprSet.get(), input.get());
  std::vector<VectorPtr> results(1);
  VELOX_ASSERT_THROW(
      exprSet->eval(rows, evalCtx, results), "pre-listener error");
  unregisterVectorFunctionListenerFactory(factory);
}

TEST_F(ExprCompilerTest, listenerPostThrowsIsSwallowed) {
  auto secondPostCalled = std::make_shared<bool>(false);

  class ThrowingPostFactory : public VectorFunctionListenerFactory {
   public:
    std::optional<VectorFunctionListeners> create(
        std::string_view /*functionName*/,
        const VectorFunctionMetadata& /*metadata*/,
        const core::QueryConfig& /*queryConfig*/) override {
      return VectorFunctionListeners{
          nullptr,
          std::make_shared<PostApplyListener>(
              [](std::string_view /*functionName*/,
                 const SelectivityVector& /*rows*/,
                 const std::vector<VectorPtr>& /*args*/,
                 const TypePtr& /*outputType*/,
                 const EvalCtx& /*context*/,
                 const VectorPtr& /*result*/,
                 std::exception_ptr /*error*/) {
                VELOX_USER_FAIL("post-listener error");
              }),
      };
    }
  };

  class CheckingPostFactory : public VectorFunctionListenerFactory {
   public:
    explicit CheckingPostFactory(std::shared_ptr<bool> called)
        : called_(std::move(called)) {}

    std::optional<VectorFunctionListeners> create(
        std::string_view /*functionName*/,
        const VectorFunctionMetadata& /*metadata*/,
        const core::QueryConfig& /*queryConfig*/) override {
      return VectorFunctionListeners{
          nullptr,
          std::make_shared<PostApplyListener>(
              [called = called_](
                  std::string_view /*functionName*/,
                  const SelectivityVector& /*rows*/,
                  const std::vector<VectorPtr>& /*args*/,
                  const TypePtr& /*outputType*/,
                  const EvalCtx& /*context*/,
                  const VectorPtr& /*result*/,
                  std::exception_ptr /*error*/) { *called = true; }),
      };
    }

   private:
    std::shared_ptr<bool> called_;
  };

  auto throwingFactory = std::make_shared<ThrowingPostFactory>();
  auto checkingFactory =
      std::make_shared<CheckingPostFactory>(secondPostCalled);
  registerVectorFunctionListenerFactory(throwingFactory);
  registerVectorFunctionListenerFactory(checkingFactory);

  auto rowType = ROW({"a"}, {BIGINT()});
  auto field = makeField(rowType);
  auto expression = call("plus", {field("a"), bigint(1)});
  auto exprSet = compile(expression);

  auto input = makeNamedRowVector("a", makeFlatVector<int64_t>({1, 2, 3}));
  SelectivityVector rows(3);
  EvalCtx evalCtx(execCtx_.get(), exprSet.get(), input.get());
  std::vector<VectorPtr> results(1);
  exprSet->eval(rows, evalCtx, results);

  auto expected = makeFlatVector<int64_t>({2, 3, 4});
  velox::test::assertEqualVectors(expected, results[0]);
  EXPECT_TRUE(*secondPostCalled);
  unregisterVectorFunctionListenerFactory(throwingFactory);
  unregisterVectorFunctionListenerFactory(checkingFactory);
}

TEST_F(ExprCompilerTest, listenerPostReceivesApplyError) {
  auto postCalled = std::make_shared<std::atomic<bool>>(false);
  auto receivedError = std::make_shared<std::atomic<bool>>(false);

  class ErrorCapturingFactory : public VectorFunctionListenerFactory {
   public:
    ErrorCapturingFactory(
        std::shared_ptr<std::atomic<bool>> postCalled,
        std::shared_ptr<std::atomic<bool>> receivedError)
        : postCalled_(std::move(postCalled)),
          receivedError_(std::move(receivedError)) {}

    std::optional<VectorFunctionListeners> create(
        std::string_view /*functionName*/,
        const VectorFunctionMetadata& /*metadata*/,
        const core::QueryConfig& /*queryConfig*/) override {
      return VectorFunctionListeners{
          nullptr,
          std::make_shared<PostApplyListener>(
              [postCalled = postCalled_, receivedError = receivedError_](
                  std::string_view /*functionName*/,
                  const SelectivityVector& /*rows*/,
                  const std::vector<VectorPtr>& /*args*/,
                  const TypePtr& /*outputType*/,
                  const EvalCtx& /*context*/,
                  const VectorPtr& /*result*/,
                  std::exception_ptr error) {
                postCalled->store(true);
                receivedError->store(error != nullptr);
              }),
      };
    }

   private:
    std::shared_ptr<std::atomic<bool>> postCalled_;
    std::shared_ptr<std::atomic<bool>> receivedError_;
  };

  auto factory =
      std::make_shared<ErrorCapturingFactory>(postCalled, receivedError);
  registerVectorFunctionListenerFactory(factory);

  auto rowType = ROW({"a"}, {BIGINT()});
  auto field = makeField(rowType);
  auto expression = call("divide", {field("a"), bigint(0)});
  auto exprSet = compile(expression);

  auto input = makeNamedRowVector("a", makeFlatVector<int64_t>({1, 2, 3}));
  SelectivityVector rows(3);
  EvalCtx evalCtx(execCtx_.get(), exprSet.get(), input.get());
  std::vector<VectorPtr> results(1);
  EXPECT_THROW(exprSet->eval(rows, evalCtx, results), VeloxException);

  EXPECT_TRUE(postCalled->load());
  EXPECT_TRUE(receivedError->load());
  unregisterVectorFunctionListenerFactory(factory);
}

TEST_F(ExprCompilerTest, multipleListenerFactories) {
  auto factoryA = std::make_shared<CountingListenerFactory>();
  auto factoryB = std::make_shared<CountingListenerFactory>();
  registerVectorFunctionListenerFactory(factoryA);
  registerVectorFunctionListenerFactory(factoryB);

  auto rowType = ROW({"a"}, {BIGINT()});
  auto field = makeField(rowType);
  auto expression = call("plus", {field("a"), bigint(1)});
  auto exprSet = compile(expression);

  auto input = makeNamedRowVector("a", makeFlatVector<int64_t>({1, 2, 3}));
  SelectivityVector rows(3);
  EvalCtx evalCtx(execCtx_.get(), exprSet.get(), input.get());
  std::vector<VectorPtr> results(1);
  exprSet->eval(rows, evalCtx, results);

  EXPECT_EQ(factoryA->preCount->load(), 1);
  EXPECT_EQ(factoryA->postCount->load(), 1);
  EXPECT_EQ(factoryB->preCount->load(), 1);
  EXPECT_EQ(factoryB->postCount->load(), 1);

  auto expected = makeFlatVector<int64_t>({2, 3, 4});
  velox::test::assertEqualVectors(expected, results[0]);
  unregisterVectorFunctionListenerFactory(factoryA);
  unregisterVectorFunctionListenerFactory(factoryB);
}

} // namespace facebook::velox::exec::test
