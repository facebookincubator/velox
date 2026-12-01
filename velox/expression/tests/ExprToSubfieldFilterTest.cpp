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

#include "velox/expression/ExprToSubfieldFilter.h"
#include <gtest/gtest.h>
#include "velox/expression/Expr.h"
#include "velox/expression/ExprConstants.h"
#include "velox/functions/prestosql/SubfieldFilterParser.h"
#include "velox/functions/prestosql/registration/RegistrationFunctions.h"
#include "velox/parse/ExpressionsParser.h"
#include "velox/parse/TypeResolver.h"

using facebook::velox::common::Subfield;

#define VELOX_ASSERT_FILTER(expected, actual)   \
  ASSERT_TRUE(expected->testingEquals(*actual)) \
      << expected->toString() << " vs " << actual->toString();

namespace facebook::velox::exec {
namespace {

void validateSubfield(
    const Subfield& subfield,
    const std::vector<std::string>& expectedPath) {
  ASSERT_EQ(subfield.path().size(), expectedPath.size());
  for (int i = 0; i < expectedPath.size(); ++i) {
    ASSERT_TRUE(subfield.path()[i]);
    ASSERT_EQ(*subfield.path()[i], Subfield::NestedField(expectedPath[i]));
  }
}

class ExprToSubfieldFilterTest : public testing::Test {
 public:
  static void SetUpTestSuite() {
    functions::prestosql::registerAllScalarFunctions();
    parse::registerTypeResolver();
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
  }

  core::TypedExprPtr parseExpr(
      const std::string& expr,
      const RowTypePtr& type,
      bool parseInListAsArray = true) {
    parse::ParseOptions options;
    options.parseInListAsArray = parseInListAsArray;
    return core::Expressions::inferTypes(
        parse::DuckSqlExpressionsParser(options).parseExpr(expr),
        type,
        pool_.get());
  }

  core::CallTypedExprPtr parseCallExpr(
      const std::string& expr,
      const RowTypePtr& type,
      bool parseInListAsArray = true) {
    auto call = std::dynamic_pointer_cast<const core::CallTypedExpr>(
        parseExpr(expr, type, parseInListAsArray));
    VELOX_CHECK_NOT_NULL(call);
    return call;
  }

  core::ExpressionEvaluator* evaluator() {
    return &evaluator_;
  }

  memory::MemoryPool* pool() {
    return pool_.get();
  }

  core::TypedExprPtr extractFilters(
      const core::TypedExprPtr& expr,
      common::SubfieldFilters& filters,
      double& sampleRate) {
    return ExprToSubfieldFilterParser::extractFilters(
        expr, evaluator(), filters, sampleRate);
  }

  std::pair<common::Subfield, std::unique_ptr<common::Filter>> toSubfieldFilter(
      const core::TypedExprPtr& expr,
      bool negated) {
    return toSubfieldFilter(
        *ExprToSubfieldFilterParser::getInstance(), expr, negated);
  }

  std::pair<common::Subfield, std::unique_ptr<common::Filter>> toSubfieldFilter(
      const ExprToSubfieldFilterParser& parser,
      const core::TypedExprPtr& expr,
      bool negated) {
    if (auto result = parser.toSubfieldFilter(*expr, evaluator(), negated)) {
      return std::move(result.value());
    }

    return std::make_pair(common::Subfield(), nullptr);
  }

 private:
  std::shared_ptr<memory::MemoryPool> pool_ =
      memory::memoryManager()->addLeafPool();
  std::shared_ptr<core::QueryCtx> queryCtx_{core::QueryCtx::create()};
  SimpleExpressionEvaluator evaluator_{queryCtx_.get(), pool_.get()};
};

TEST_F(ExprToSubfieldFilterTest, eq) {
  auto call = parseCallExpr("a = 42", ROW("a", BIGINT()));
  auto [subfield, filter] = toSubfieldFilter(call, /*negated=*/false);

  ASSERT_TRUE(filter);
  validateSubfield(subfield, {"a"});

  VELOX_ASSERT_FILTER(common::Filter::equal(42), filter);
}

TEST_F(ExprToSubfieldFilterTest, eqExpr) {
  auto call = parseCallExpr("a = 21 * 2", ROW("a", BIGINT()));
  auto [subfield, filter] = toSubfieldFilter(call, /*negated=*/false);

  ASSERT_TRUE(filter);
  validateSubfield(subfield, {"a"});

  VELOX_ASSERT_FILTER(common::Filter::equal(42), filter);
}

TEST_F(ExprToSubfieldFilterTest, wideningCast) {
  auto verify = [&](const std::string& expression,
                    const RowTypePtr& type,
                    std::unique_ptr<common::Filter> expected,
                    bool negated = false) {
    SCOPED_TRACE(expression);
    auto call = parseCallExpr(expression, type);
    auto [subfield, filter] = toSubfieldFilter(call, negated);
    ASSERT_TRUE(filter) << call->toString();
    validateSubfield(subfield, {"a"});
    VELOX_ASSERT_FILTER(expected, filter);
  };

  verify(
      "cast(a as bigint) = cast('1695324055' as bigint)",
      ROW("a", INTEGER()),
      common::Filter::equal(1'695'324'055));
  verify(
      "cast(a as smallint) <> 42",
      ROW("a", TINYINT()),
      common::Filter::bigintOr(
          common::Filter::lessThan(42), common::Filter::greaterThan(42)));
  verify(
      "cast(a as integer) < 42",
      ROW("a", SMALLINT()),
      common::Filter::lessThan(42));
  verify(
      "cast(a as bigint) <= 42",
      ROW("a", INTEGER()),
      common::Filter::lessThanOrEqual(42));
  verify(
      "cast(a as bigint) > 42",
      ROW("a", INTEGER()),
      common::Filter::greaterThan(42));
  verify(
      "cast(a as bigint) >= 42",
      ROW("a", INTEGER()),
      common::Filter::greaterThanOrEqual(42));
  verify(
      "42 < cast(a as bigint)",
      ROW("a", INTEGER()),
      common::Filter::greaterThan(42));
  verify(
      "cast(a as bigint) = 42",
      ROW("a", INTEGER()),
      common::Filter::bigintOr(
          common::Filter::lessThan(42), common::Filter::greaterThan(42)),
      /*negated=*/true);
}

TEST_F(ExprToSubfieldFilterTest, wideningCastOutOfRange) {
  auto verify = [&](const std::string& expression,
                    std::unique_ptr<common::Filter> expected) {
    SCOPED_TRACE(expression);
    auto [subfield, filter] = toSubfieldFilter(
        parseCallExpr(expression, ROW("a", INTEGER())), /*negated=*/false);
    ASSERT_TRUE(filter);
    validateSubfield(subfield, {"a"});
    VELOX_ASSERT_FILTER(expected, filter);
  };

  verify(
      "cast(a as bigint) = 2147483648",
      std::make_unique<common::AlwaysFalse>());
  verify("cast(a as bigint) <> 2147483648", common::Filter::isNotNull());
  verify("cast(a as bigint) < 2147483648", common::Filter::isNotNull());
  verify(
      "cast(a as bigint) > 2147483648",
      std::make_unique<common::AlwaysFalse>());
  verify(
      "cast(a as bigint) < -2147483649",
      std::make_unique<common::AlwaysFalse>());
  verify("cast(a as bigint) > -2147483649", common::Filter::isNotNull());
}

TEST_F(ExprToSubfieldFilterTest, unsupportedCast) {
  for (const auto& [expression, type] :
       std::vector<std::pair<std::string, RowTypePtr>>{
           {"cast(a as integer) = 42", ROW("a", BIGINT())},
           {"cast(a as double) = 42.0", ROW("a", INTEGER())},
           {"cast(a as decimal(10, 2)) = cast(1 as decimal(10, 2))",
            ROW("a", INTEGER())},
           {"cast(a as bigint) = 42", ROW("a", DATE())},
           {"try_cast(a as bigint) = 42", ROW("a", INTEGER())},
       }) {
    SCOPED_TRACE(expression);
    auto [subfield, filter] =
        toSubfieldFilter(parseCallExpr(expression, type), /*negated=*/false);
    EXPECT_FALSE(filter);
  }
}

TEST_F(ExprToSubfieldFilterTest, eqSubfield) {
  auto call = parseCallExpr("a.b = 42", ROW("a", ROW("b", BIGINT())));
  auto [subfield, filter] = toSubfieldFilter(call, /*negated=*/false);

  ASSERT_TRUE(filter);
  validateSubfield(subfield, {"a", "b"});

  VELOX_ASSERT_FILTER(common::Filter::equal(42), filter);
}

TEST_F(ExprToSubfieldFilterTest, neq) {
  auto call = parseCallExpr("a <> 42", ROW("a", BIGINT()));
  auto [subfield, filter] = toSubfieldFilter(call, /*negated=*/false);

  ASSERT_TRUE(filter);
  validateSubfield(subfield, {"a"});

  VELOX_ASSERT_FILTER(common::Filter::notEqual(42), filter);
}

TEST_F(ExprToSubfieldFilterTest, neqBoundary) {
  {
    auto call = parseCallExpr("a <> 9223372036854775807", ROW("a", BIGINT()));
    auto [subfield, filter] = toSubfieldFilter(call, /*negated=*/false);

    ASSERT_TRUE(filter);
    validateSubfield(subfield, {"a"});

    VELOX_ASSERT_FILTER(
        common::Filter::lessThan(std::numeric_limits<int64_t>::max()), filter);
  }

  {
    auto call =
        parseCallExpr("a <> -9223372036854775807 - 1", ROW("a", BIGINT()));
    auto [subfield, filter] = toSubfieldFilter(call, /*negated=*/false);

    ASSERT_TRUE(filter);
    validateSubfield(subfield, {"a"});

    VELOX_ASSERT_FILTER(
        common::Filter::greaterThan(std::numeric_limits<int64_t>::min()),
        filter);
  }
}

TEST_F(ExprToSubfieldFilterTest, lte) {
  auto call = parseCallExpr("a <= 42", ROW("a", BIGINT()));
  auto [subfield, filter] = toSubfieldFilter(call, /*negated=*/false);

  ASSERT_TRUE(filter);
  validateSubfield(subfield, {"a"});

  VELOX_ASSERT_FILTER(common::Filter::lessThanOrEqual(42), filter);
}

TEST_F(ExprToSubfieldFilterTest, lt) {
  auto call = parseCallExpr("a < 42", ROW("a", BIGINT()));
  auto [subfield, filter] = toSubfieldFilter(call, /*negated=*/false);

  ASSERT_TRUE(filter);
  validateSubfield(subfield, {"a"});

  VELOX_ASSERT_FILTER(common::Filter::lessThan(42), filter);
}

TEST_F(ExprToSubfieldFilterTest, gte) {
  auto call = parseCallExpr("a >= 42", ROW("a", BIGINT()));
  auto [subfield, filter] = toSubfieldFilter(call, /*negated=*/false);

  ASSERT_TRUE(filter);
  validateSubfield(subfield, {"a"});

  VELOX_ASSERT_FILTER(common::Filter::greaterThanOrEqual(42), filter);
}

TEST_F(ExprToSubfieldFilterTest, gt) {
  auto call = parseCallExpr("a > 42", ROW("a", BIGINT()));
  auto [subfield, filter] = toSubfieldFilter(call, /*negated=*/false);

  ASSERT_TRUE(filter);
  validateSubfield(subfield, {"a"});

  VELOX_ASSERT_FILTER(common::Filter::greaterThan(42), filter);
}

TEST_F(ExprToSubfieldFilterTest, prefixedFunctionNames) {
  const auto rowType = ROW({{"a", BIGINT()}, {"b", BOOLEAN()}});

  functions::prestosql::SubfieldFilterParser parser("presto.default.");
  auto convertWithPrefix = [&](auto& call) {
    return toSubfieldFilter(parser, call, /*negated=*/false);
  };

  {
    auto call = std::make_shared<core::CallTypedExpr>(
        BOOLEAN(),
        "presto.default.eq",
        std::make_shared<core::FieldAccessTypedExpr>(BIGINT(), "a"),
        std::make_shared<core::ConstantTypedExpr>(
            BIGINT(), Variant(int64_t{42})));
    auto [subfield, filter] = convertWithPrefix(call);

    ASSERT_TRUE(filter);
    validateSubfield(subfield, {"a"});

    VELOX_ASSERT_FILTER(common::Filter::equal(42), filter);
  }

  {
    auto call = std::make_shared<core::CallTypedExpr>(
        BOOLEAN(),
        "presto.default.not",
        std::make_shared<core::FieldAccessTypedExpr>(BOOLEAN(), "b"));
    ASSERT_TRUE(parser.isNegation(*call));
  }

  {
    auto call = std::make_shared<core::CallTypedExpr>(
        BOOLEAN(),
        "presto.default.lt",
        std::make_shared<core::CallTypedExpr>(DOUBLE(), "presto.default.rand"),
        std::make_shared<core::ConstantTypedExpr>(DOUBLE(), Variant(0.1)));
    ASSERT_EQ(parser.sampleRate(*call), 0.1);
  }

  // Names without the prefix, which the registered parser recognizes, are not
  // recognized, except 'in' and 'is_null', which Presto registers without the
  // prefix.
  {
    auto call = parseCallExpr("a = 42", rowType);
    ASSERT_TRUE(toSubfieldFilter(call, /*negated=*/false).second);
    ASSERT_FALSE(convertWithPrefix(call).second);
  }

  const auto& registered = *ExprToSubfieldFilterParser::getInstance();
  {
    auto call = parseCallExpr("not b", rowType);
    ASSERT_TRUE(registered.isNegation(*call));
    ASSERT_FALSE(parser.isNegation(*call));
  }

  {
    auto call = parseCallExpr("rand() < 0.1", rowType);
    ASSERT_EQ(registered.sampleRate(*call), 0.1);
    ASSERT_EQ(parser.sampleRate(*call), std::nullopt);
  }

  {
    auto call = parseCallExpr("a is null", rowType);
    auto [subfield, filter] = convertWithPrefix(call);

    ASSERT_TRUE(filter);
    validateSubfield(subfield, {"a"});

    VELOX_ASSERT_FILTER(common::Filter::isNull(), filter);
  }

  {
    auto call = parseCallExpr("a in (1, 2)", rowType);
    auto [subfield, filter] = convertWithPrefix(call);

    ASSERT_TRUE(filter);
    validateSubfield(subfield, {"a"});

    VELOX_ASSERT_FILTER(common::Filter::in({1, 2}), filter);
  }
}

TEST_F(ExprToSubfieldFilterTest, between) {
  auto call = parseCallExpr("a between 40 and 42", ROW("a", BIGINT()));
  auto [subfield, filter] = toSubfieldFilter(call, /*negated=*/false);

  ASSERT_TRUE(filter);
  validateSubfield(subfield, {"a"});

  VELOX_ASSERT_FILTER(common::Filter::between(40, 42), filter);
}

// IN pushes as a subfield filter in both list encodings: the folded
// `in(col, ARRAY[...])` form (parseInListAsArray = true) and the varargs
// `in(col, a, b, ...)` form (false). The expectations are identical.
TEST_F(ExprToSubfieldFilterTest, in) {
  for (bool inListAsArray : {true, false}) {
    SCOPED_TRACE(inListAsArray ? "array" : "varargs");
    auto sqlToSubfieldFilter = [&](const auto& sql, const auto& type) {
      return toSubfieldFilter(
          parseCallExpr(sql, ROW("a", type), inListAsArray),
          /*negated=*/false);
    };

    {
      auto [subfield, filter] = sqlToSubfieldFilter("a in (40, 42)", BIGINT());
      ASSERT_TRUE(filter);
      validateSubfield(subfield, {"a"});
      VELOX_ASSERT_FILTER(common::Filter::in({40, 42}), filter);
    }

    {
      auto [subfield, filter] =
          sqlToSubfieldFilter("a in ('x', 'y')", VARCHAR());
      ASSERT_TRUE(filter);
      validateSubfield(subfield, {"a"});
      VELOX_ASSERT_FILTER(common::Filter::in({"x", "y"}), filter);
    }

    // A NULL element is dropped from the IN list.
    {
      auto [subfield, filter] =
          sqlToSubfieldFilter("a in (40, 42, null::bigint)", BIGINT());
      ASSERT_TRUE(filter);
      validateSubfield(subfield, {"a"});
      VELOX_ASSERT_FILTER(common::Filter::in({40, 42}), filter);
    }
  }
}

TEST_F(ExprToSubfieldFilterTest, notIn) {
  for (bool inListAsArray : {true, false}) {
    SCOPED_TRACE(inListAsArray ? "array" : "varargs");
    auto sqlToSubfieldFilter = [&](const auto& sql, const auto& type) {
      return toSubfieldFilter(
          parseCallExpr(sql, ROW("a", type), inListAsArray), /*negated=*/true);
    };

    {
      auto [subfield, filter] = sqlToSubfieldFilter("a in (40, 42)", BIGINT());
      ASSERT_TRUE(filter);
      validateSubfield(subfield, {"a"});
      VELOX_ASSERT_FILTER(common::Filter::notIn({40, 42}), filter);
    }

    {
      auto [subfield, filter] =
          sqlToSubfieldFilter("a in ('x', 'y')", VARCHAR());
      ASSERT_TRUE(filter);
      validateSubfield(subfield, {"a"});
      VELOX_ASSERT_FILTER(common::Filter::notIn({"x", "y"}), filter);
    }

    // A NULL in the list makes NOT IN never pass.
    {
      auto [subfield, filter] =
          sqlToSubfieldFilter("a in (40, 42, null::bigint)", BIGINT());
      ASSERT_TRUE(filter);
      validateSubfield(subfield, {"a"});
      VELOX_ASSERT_FILTER(std::make_unique<common::AlwaysFalse>(), filter);
    }
  }
}

// An all-NULL list never passes IN or NOT IN, in both encodings: the array form
// is an `array(unknown)` constant; the varargs form collects no values, so
// finishInFilter returns AlwaysFalse.
TEST_F(ExprToSubfieldFilterTest, inAllNull) {
  for (bool inListAsArray : {true, false}) {
    SCOPED_TRACE(inListAsArray ? "array" : "varargs");

    for (bool negated : {false, true}) {
      auto sqlToSubfieldFilter = [&](const auto& sql, const auto& type) {
        return toSubfieldFilter(
            parseCallExpr(sql, ROW("a", type), inListAsArray), negated);
      };

      {
        auto [subfield, filter] =
            sqlToSubfieldFilter("a in (null::bigint, null::bigint)", BIGINT());
        ASSERT_TRUE(filter);
        validateSubfield(subfield, {"a"});
        VELOX_ASSERT_FILTER(std::make_unique<common::AlwaysFalse>(), filter);
      }
      {
        auto [subfield, filter] = sqlToSubfieldFilter(
            "a in (null::varchar, null::varchar)", VARCHAR());
        ASSERT_TRUE(filter);
        validateSubfield(subfield, {"a"});
        VELOX_ASSERT_FILTER(std::make_unique<common::AlwaysFalse>(), filter);
      }
    }
  }
}

TEST_F(ExprToSubfieldFilterTest, isNull) {
  auto call = parseCallExpr("a is null", ROW("a", BIGINT()));
  auto [subfield, filter] = toSubfieldFilter(call, /*negated=*/false);

  ASSERT_TRUE(filter);
  validateSubfield(subfield, {"a"});

  VELOX_ASSERT_FILTER(common::Filter::isNull(), filter);
}

TEST_F(ExprToSubfieldFilterTest, like) {
  auto call = parseCallExpr("a like 'foo%'", ROW("a", VARCHAR()));
  auto [subfield, filter] = toSubfieldFilter(call, /*negated=*/false);

  ASSERT_FALSE(filter);
}

TEST_F(ExprToSubfieldFilterTest, nonConstant) {
  auto call = parseCallExpr("a = b + 1", ROW({"a", "b"}, BIGINT()));
  auto [subfield, filter] = toSubfieldFilter(call, /*negated=*/false);

  ASSERT_FALSE(filter);
}

TEST_F(ExprToSubfieldFilterTest, userError) {
  auto call = parseCallExpr("a = 1 / 0", ROW("a", BIGINT()));
  auto [subfield, filter] = toSubfieldFilter(call, /*negated=*/false);

  ASSERT_FALSE(filter);
}

TEST_F(ExprToSubfieldFilterTest, dereferenceWithEmptyField) {
  auto call = std::make_shared<core::CallTypedExpr>(
      BOOLEAN(),
      "is_null",
      std::make_shared<core::DereferenceTypedExpr>(
          REAL(),
          std::make_shared<core::FieldAccessTypedExpr>(
              ROW({DOUBLE(), REAL(), BIGINT()}),
              std::make_shared<core::InputTypedExpr>(
                  ROW("c0", ROW({DOUBLE(), REAL(), BIGINT()}))),
              "c0"),
          1));
  auto [subfield, filter] = toSubfieldFilter(call, /*negated=*/false);

  ASSERT_FALSE(filter);
}

TEST_F(ExprToSubfieldFilterTest, eqNull) {
  auto call = parseCallExpr("a = cast(null as bigint)", ROW("a", BIGINT()));
  auto [subfield, filter] = toSubfieldFilter(call, /*negated=*/false);

  ASSERT_TRUE(filter);
  validateSubfield(subfield, {"a"});

  auto expected = std::make_unique<common::AlwaysFalse>();
  VELOX_ASSERT_FILTER(expected, filter);
}

TEST_F(ExprToSubfieldFilterTest, eqNullVarchar) {
  auto call = parseCallExpr("a = cast(null as varchar)", ROW("a", VARCHAR()));
  auto [subfield, filter] = toSubfieldFilter(call, /*negated=*/false);

  ASSERT_TRUE(filter);
  validateSubfield(subfield, {"a"});

  auto expected = std::make_unique<common::AlwaysFalse>();
  VELOX_ASSERT_FILTER(expected, filter);
}

TEST_F(ExprToSubfieldFilterTest, eqNullTimestamp) {
  auto call =
      parseCallExpr("a = cast(null as timestamp)", ROW("a", TIMESTAMP()));
  auto [subfield, filter] = toSubfieldFilter(call, /*negated=*/false);

  ASSERT_TRUE(filter);
  validateSubfield(subfield, {"a"});

  auto expected = std::make_unique<common::AlwaysFalse>();
  VELOX_ASSERT_FILTER(expected, filter);
}

TEST_F(ExprToSubfieldFilterTest, neqNull) {
  auto call = parseCallExpr("a <> cast(null as bigint)", ROW("a", BIGINT()));
  auto [subfield, filter] = toSubfieldFilter(call, /*negated=*/false);

  ASSERT_TRUE(filter);
  validateSubfield(subfield, {"a"});

  auto expected = std::make_unique<common::AlwaysFalse>();
  VELOX_ASSERT_FILTER(expected, filter);
}

TEST_F(ExprToSubfieldFilterTest, ltNull) {
  auto call = parseCallExpr("a < cast(null as bigint)", ROW("a", BIGINT()));
  auto [subfield, filter] = toSubfieldFilter(call, /*negated=*/false);

  ASSERT_TRUE(filter);
  validateSubfield(subfield, {"a"});

  auto expected = std::make_unique<common::AlwaysFalse>();
  VELOX_ASSERT_FILTER(expected, filter);
}

TEST_F(ExprToSubfieldFilterTest, ltNullDouble) {
  auto call = parseCallExpr("a < cast(null as double)", ROW("a", DOUBLE()));
  auto [subfield, filter] = toSubfieldFilter(call, /*negated=*/false);

  ASSERT_TRUE(filter);
  validateSubfield(subfield, {"a"});

  auto expected = std::make_unique<common::AlwaysFalse>();
  VELOX_ASSERT_FILTER(expected, filter);
}

TEST_F(ExprToSubfieldFilterTest, ltNullVarchar) {
  auto call = parseCallExpr("a < cast(null as varchar)", ROW("a", VARCHAR()));
  auto [subfield, filter] = toSubfieldFilter(call, /*negated=*/false);

  ASSERT_TRUE(filter);
  validateSubfield(subfield, {"a"});

  auto expected = std::make_unique<common::AlwaysFalse>();
  VELOX_ASSERT_FILTER(expected, filter);
}

TEST_F(ExprToSubfieldFilterTest, lteNull) {
  auto call = parseCallExpr("a <= cast(null as bigint)", ROW("a", BIGINT()));
  auto [subfield, filter] = toSubfieldFilter(call, /*negated=*/false);

  ASSERT_TRUE(filter);
  validateSubfield(subfield, {"a"});

  auto expected = std::make_unique<common::AlwaysFalse>();
  VELOX_ASSERT_FILTER(expected, filter);
}

TEST_F(ExprToSubfieldFilterTest, lteNullReal) {
  auto call = parseCallExpr("a <= cast(null as real)", ROW("a", REAL()));
  auto [subfield, filter] = toSubfieldFilter(call, /*negated=*/false);

  ASSERT_TRUE(filter);
  validateSubfield(subfield, {"a"});

  auto expected = std::make_unique<common::AlwaysFalse>();
  VELOX_ASSERT_FILTER(expected, filter);
}

TEST_F(ExprToSubfieldFilterTest, gtNull) {
  auto call = parseCallExpr("a > cast(null as bigint)", ROW("a", BIGINT()));
  auto [subfield, filter] = toSubfieldFilter(call, /*negated=*/false);

  ASSERT_TRUE(filter);
  validateSubfield(subfield, {"a"});

  auto expected = std::make_unique<common::AlwaysFalse>();
  VELOX_ASSERT_FILTER(expected, filter);
}

TEST_F(ExprToSubfieldFilterTest, gtNullInteger) {
  auto call = parseCallExpr("a > cast(null as integer)", ROW("a", INTEGER()));
  auto [subfield, filter] = toSubfieldFilter(call, /*negated=*/false);

  ASSERT_TRUE(filter);
  validateSubfield(subfield, {"a"});

  auto expected = std::make_unique<common::AlwaysFalse>();
  VELOX_ASSERT_FILTER(expected, filter);
}

TEST_F(ExprToSubfieldFilterTest, gteNull) {
  auto call = parseCallExpr("a >= cast(null as bigint)", ROW("a", BIGINT()));
  auto [subfield, filter] = toSubfieldFilter(call, /*negated=*/false);

  ASSERT_TRUE(filter);
  validateSubfield(subfield, {"a"});

  auto expected = std::make_unique<common::AlwaysFalse>();
  VELOX_ASSERT_FILTER(expected, filter);
}

TEST_F(ExprToSubfieldFilterTest, gteNullSmallint) {
  auto call =
      parseCallExpr("a >= cast(null as smallint)", ROW("a", SMALLINT()));
  auto [subfield, filter] = toSubfieldFilter(call, /*negated=*/false);

  ASSERT_TRUE(filter);
  validateSubfield(subfield, {"a"});

  auto expected = std::make_unique<common::AlwaysFalse>();
  VELOX_ASSERT_FILTER(expected, filter);
}

TEST_F(ExprToSubfieldFilterTest, gteNullTinyint) {
  auto call = parseCallExpr("a >= cast(null as tinyint)", ROW("a", TINYINT()));
  auto [subfield, filter] = toSubfieldFilter(call, /*negated=*/false);

  ASSERT_TRUE(filter);
  validateSubfield(subfield, {"a"});

  auto expected = std::make_unique<common::AlwaysFalse>();
  VELOX_ASSERT_FILTER(expected, filter);
}

TEST_F(ExprToSubfieldFilterTest, extractFilters) {
  auto rowType = ROW(
      {{"c0", BIGINT()},
       {"c1", BIGINT()},
       {"c2", DECIMAL(20, 0)},
       {"c3", BOOLEAN()}});

  auto expr = parseExpr("not (c0 > 0 or c1 > 0)", rowType);
  common::SubfieldFilters filters;
  double sampleRate = 1;
  auto remaining = extractFilters(expr, filters, sampleRate);
  ASSERT_FALSE(remaining);
  ASSERT_EQ(sampleRate, 1);
  ASSERT_EQ(filters.size(), 2);
  ASSERT_GT(filters.count(Subfield("c0")), 0);
  ASSERT_GT(filters.count(Subfield("c1")), 0);

  expr = parseExpr("not (c0 > 0 or c1 > c0)", rowType);
  filters.clear();
  remaining = extractFilters(expr, filters, sampleRate);
  ASSERT_EQ(sampleRate, 1);
  ASSERT_EQ(filters.size(), 1);
  ASSERT_GT(filters.count(Subfield("c0")), 0);
  ASSERT_TRUE(remaining);
  ASSERT_EQ(remaining->toString(), "not(gt(ROW[\"c1\"],ROW[\"c0\"]))");

  expr = parseExpr(
      "not (c2 > 1::decimal(20, 0) or c2 < 0::decimal(20, 0))", rowType);
  filters.clear();
  remaining = extractFilters(expr, filters, sampleRate);
  ASSERT_EQ(sampleRate, 1);
  ASSERT_GT(filters.count(Subfield("c2")), 0);
  auto expectedFilter = common::Filter::betweenHugeint(0, 1);
  ASSERT_TRUE(expectedFilter->testingEquals(*filters.at(Subfield("c2"))));
  ASSERT_FALSE(remaining);

  expr = parseExpr("c3", rowType);
  filters.clear();
  remaining = extractFilters(expr, filters, sampleRate);
  ASSERT_FALSE(remaining);
  ASSERT_EQ(filters.size(), 1);
  VELOX_ASSERT_FILTER(
      common::Filter::boolEqual(true), filters.at(Subfield("c3")));

  expr = parseExpr("not c3", rowType);
  filters.clear();
  remaining = extractFilters(expr, filters, sampleRate);
  ASSERT_FALSE(remaining);
  ASSERT_EQ(filters.size(), 1);
  VELOX_ASSERT_FILTER(
      common::Filter::boolEqual(false), filters.at(Subfield("c3")));

  // parseExpr gives AND/OR with 2 arguments.  We need to construct the node
  // manually to have more than 2.
  expr = std::make_shared<core::CallTypedExpr>(
      BOOLEAN(),
      expression::kAnd,
      parseExpr("c0 > 0", rowType),
      parseExpr("c1 > 0", rowType),
      parseExpr("c2 > 0::decimal(20, 0)", rowType));
  filters.clear();
  remaining = extractFilters(expr, filters, sampleRate);
  ASSERT_EQ(sampleRate, 1);
  ASSERT_EQ(filters.size(), 3);
  ASSERT_TRUE(filters.contains(Subfield("c0")));
  ASSERT_TRUE(filters.contains(Subfield("c1")));
  ASSERT_TRUE(filters.contains(Subfield("c2")));
  ASSERT_FALSE(remaining);

  expr = std::make_shared<core::CallTypedExpr>(
      BOOLEAN(),
      expression::kAnd,
      parseExpr("c0 % 2 = 0", rowType),
      parseExpr("c1 % 3 = 0", rowType),
      parseExpr("c2 > 0::decimal(20, 0)", rowType));
  filters.clear();
  remaining = extractFilters(expr, filters, sampleRate);
  ASSERT_EQ(sampleRate, 1);
  ASSERT_EQ(filters.size(), 1);
  ASSERT_TRUE(filters.contains(Subfield("c2")));
  ASSERT_TRUE(remaining);
  ASSERT_EQ(
      remaining->toString(),
      "and(eq(mod(ROW[\"c0\"],2),0),eq(mod(ROW[\"c1\"],3),0))");

  // Test VARCHAR OR filter pushdown:
  // n_name = 'FRANCE' OR n_name = 'GERMANY' should push down as
  // common::BytesValues('FRANCE', 'GERMANY').
  {
    expr = parseExpr(
        "n_name = 'FRANCE' or n_name = 'GERMANY'", ROW("n_name", VARCHAR()));
    filters.clear();
    remaining = extractFilters(expr, filters, sampleRate);
    ASSERT_FALSE(remaining);
    ASSERT_EQ(sampleRate, 1);
    ASSERT_EQ(filters.size(), 1);
    ASSERT_TRUE(filters.contains(Subfield("n_name")));
    auto* filter = filters.at(Subfield("n_name")).get();
    ASSERT_TRUE(filter->is(common::FilterKind::kBytesValues));
    auto* bytesValues = filter->as<common::BytesValues>();
    ASSERT_EQ(bytesValues->values().size(), 2);
    ASSERT_TRUE(bytesValues->values().count("FRANCE"));
    ASSERT_TRUE(bytesValues->values().count("GERMANY"));
  }
}

TEST_F(ExprToSubfieldFilterTest, extractFiltersSampleRate) {
  auto rowType = ROW({"c0"}, {BIGINT()});

  auto expr = parseExpr("rand() < 0.5", rowType);
  common::SubfieldFilters filters;
  double sampleRate = 1;
  auto remaining = extractFilters(expr, filters, sampleRate);
  ASSERT_FALSE(remaining);
  ASSERT_EQ(sampleRate, 0.5);
  ASSERT_TRUE(filters.empty());

  expr = parseExpr("c0 > 0 and rand() < 0.5", rowType);
  filters.clear();
  sampleRate = 1;
  remaining = extractFilters(expr, filters, sampleRate);
  ASSERT_FALSE(remaining);
  ASSERT_EQ(sampleRate, 0.5);
  ASSERT_EQ(filters.size(), 1);
  ASSERT_GT(filters.count(Subfield("c0")), 0);

  expr = parseExpr("rand() < 0.5 and rand() < 0.5", rowType);
  filters.clear();
  sampleRate = 1;
  remaining = extractFilters(expr, filters, sampleRate);
  ASSERT_FALSE(remaining);
  ASSERT_EQ(sampleRate, 0.25);
  ASSERT_TRUE(filters.empty());

  expr = parseExpr("c0 > 0 or rand() < 0.5", rowType);
  filters.clear();
  sampleRate = 1;
  remaining = extractFilters(expr, filters, sampleRate);
  ASSERT_TRUE(remaining);
  ASSERT_EQ(*remaining, *expr);
  ASSERT_EQ(sampleRate, 1);
  ASSERT_TRUE(filters.empty());

  // NaN is greater than any other value, so rand() < NaN keeps all rows.
  expr = std::make_shared<core::CallTypedExpr>(
      BOOLEAN(),
      "lt",
      std::make_shared<core::CallTypedExpr>(DOUBLE(), "rand"),
      std::make_shared<core::ConstantTypedExpr>(
          DOUBLE(), Variant(std::numeric_limits<double>::quiet_NaN())));
  filters.clear();
  sampleRate = 1;
  remaining = extractFilters(expr, filters, sampleRate);
  ASSERT_FALSE(remaining);
  ASSERT_EQ(sampleRate, 1);
  ASSERT_TRUE(filters.empty());

  // rand() < NULL keeps no rows.
  expr = parseExpr("rand() < cast(null as double)", rowType);
  filters.clear();
  sampleRate = 1;
  remaining = extractFilters(expr, filters, sampleRate);
  ASSERT_FALSE(remaining);
  ASSERT_EQ(sampleRate, 0);
  ASSERT_TRUE(filters.empty());

  // A rate held as a vector, as constant folding produces.
  expr = std::make_shared<core::CallTypedExpr>(
      BOOLEAN(),
      "lt",
      std::make_shared<core::CallTypedExpr>(DOUBLE(), "rand"),
      std::make_shared<core::ConstantTypedExpr>(
          BaseVector::createConstant(DOUBLE(), Variant(0.5), 1, pool())));
  filters.clear();
  sampleRate = 1;
  remaining = extractFilters(expr, filters, sampleRate);
  ASSERT_FALSE(remaining);
  ASSERT_EQ(sampleRate, 0.5);
  ASSERT_TRUE(filters.empty());
}

TEST_F(ExprToSubfieldFilterTest, extractFiltersDisjuncts) {
  auto rowType = ROW({"c0", "c1", "c2"}, {BIGINT(), BIGINT(), DECIMAL(20, 0)});

  {
    auto expr =
        parseExpr("(c0 > 0 and c0 < 10) or (c0 > 5 and c0 < 15)", rowType);

    common::SubfieldFilters filters;
    double sampleRate = 1;
    auto remaining = extractFilters(expr, filters, sampleRate);
    ASSERT_TRUE(remaining == nullptr);
    ASSERT_EQ(sampleRate, 1);
    ASSERT_EQ(filters.size(), 1);
    VELOX_ASSERT_FILTER(
        common::Filter::between(1, 14), filters.begin()->second);
  }

  {
    auto expr = parseExpr("(c0 between -10 and 12)", rowType);

    common::SubfieldFilters filters;
    double sampleRate = 1;
    auto remaining = extractFilters(expr, filters, sampleRate);
    ASSERT_TRUE(remaining == nullptr);
    ASSERT_EQ(sampleRate, 1);
    ASSERT_EQ(filters.size(), 1);
    ASSERT_EQ(filters.begin()->first, Subfield("c0"));
    VELOX_ASSERT_FILTER(
        common::Filter::between(-10, 12), filters.begin()->second);

    expr = parseExpr("(c0 > 0 and c0 < 10) or (c0 > 5 and c0 < 15)", rowType);
    remaining = extractFilters(expr, filters, sampleRate);
    ASSERT_TRUE(remaining == nullptr);
    ASSERT_EQ(sampleRate, 1);
    ASSERT_EQ(filters.size(), 1);
    ASSERT_EQ(filters.begin()->first, Subfield("c0"));
    VELOX_ASSERT_FILTER(
        common::Filter::between(1, 12), filters.begin()->second);
  }

  {
    auto expr = parseExpr("c0 not in (1, 3) or c0 in (1, 2)", rowType);
    common::SubfieldFilters filters;
    double sampleRate = 1;
    auto remaining = extractFilters(expr, filters, sampleRate);
    ASSERT_EQ(remaining, expr);
    ASSERT_EQ(sampleRate, 1);
    ASSERT_TRUE(filters.empty());
  }
}

} // namespace
} // namespace facebook::velox::exec

#undef VELOX_ASSERT_FILTER
