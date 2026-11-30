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
#include "velox/functions/sparksql/SubfieldFilterParser.h"
#include "velox/expression/Expr.h"
#include "velox/functions/sparksql/tests/SparkFunctionBaseTest.h"

#define VELOX_ASSERT_FILTER(expected, actual)   \
  ASSERT_TRUE(expected->testingEquals(*actual)) \
      << expected->toString() << " vs " << actual->toString();

namespace facebook::velox::functions::sparksql::test {
namespace {

class SubfieldFilterParserTest : public SparkFunctionBaseTest {
 protected:
  core::TypedExprPtr parse(const std::string& sql) {
    return makeTypedExpr(sql, ROW({"a", "b", "c"}, BIGINT()));
  }

  // Converts 'sql', a predicate on column 'a', into a filter.
  std::unique_ptr<common::Filter> toFilter(const std::string& sql) {
    auto result =
        parser_.toSubfieldFilter(*parse(sql), &evaluator_, /*negated=*/false);
    VELOX_CHECK(result.has_value(), "Not converted: {}", sql);
    EXPECT_EQ(result->first.toString(), "a");
    return std::move(result->second);
  }

  SubfieldFilterParser parser_{""};
  exec::SimpleExpressionEvaluator evaluator_{queryCtx_.get(), pool()};
};

TEST_F(SubfieldFilterParserTest, comparisons) {
  VELOX_ASSERT_FILTER(common::Filter::equal(42), toFilter("equalto(a, 42)"));
  VELOX_ASSERT_FILTER(
      common::Filter::lessThan(42), toFilter("lessthan(a, 42)"));
  VELOX_ASSERT_FILTER(
      common::Filter::lessThanOrEqual(42), toFilter("lessthanorequal(a, 42)"));
  VELOX_ASSERT_FILTER(
      common::Filter::greaterThan(42), toFilter("greaterthan(a, 42)"));
  VELOX_ASSERT_FILTER(
      common::Filter::greaterThanOrEqual(42),
      toFilter("greaterthanorequal(a, 42)"));
}

TEST_F(SubfieldFilterParserTest, between) {
  VELOX_ASSERT_FILTER(
      common::Filter::between(1, 10), toFilter("a between 1 and 10"));
}

TEST_F(SubfieldFilterParserTest, in) {
  VELOX_ASSERT_FILTER(
      common::Filter::in({1, 2, 3}), toFilter("a in (1, 2, 3)"));
}

TEST_F(SubfieldFilterParserTest, nullChecks) {
  VELOX_ASSERT_FILTER(common::Filter::isNull(), toFilter("isnull(a)"));
  VELOX_ASSERT_FILTER(common::Filter::isNotNull(), toFilter("isnotnull(a)"));
}

TEST_F(SubfieldFilterParserTest, negation) {
  auto isNegation = [&](const std::string& sql) {
    return parser_.isNegation(*parse(sql)->asUnchecked<core::CallTypedExpr>());
  };
  EXPECT_TRUE(isNegation("not(isnull(a))"));
  EXPECT_FALSE(isNegation("isnull(a)"));
}

TEST_F(SubfieldFilterParserTest, sampleRate) {
  auto expr = parse("lessthan(rand(), 0.1)");
  EXPECT_EQ(parser_.sampleRate(*expr->asUnchecked<core::CallTypedExpr>()), 0.1);
}

// Registering Spark functions registers this parser.
TEST_F(SubfieldFilterParserTest, extractFilters) {
  common::SubfieldFilters filters;
  double sampleRate = 1;
  auto remaining = exec::ExprToSubfieldFilterParser::extractFilters(
      parse(
          "not(lessthan(a, 1) or isnull(b)) and equalto(c, 5) and "
          "lessthan(rand(), 0.5) and greaterthan(a, b)"),
      &evaluator_,
      filters,
      sampleRate);

  ASSERT_TRUE(remaining);
  EXPECT_EQ(*remaining, *parse("greaterthan(a, b)"));

  EXPECT_EQ(sampleRate, 0.5);

  ASSERT_EQ(filters.size(), 3);
  VELOX_ASSERT_FILTER(
      common::Filter::greaterThanOrEqual(1), filters.at(common::Subfield("a")));
  VELOX_ASSERT_FILTER(
      common::Filter::isNotNull(), filters.at(common::Subfield("b")));
  VELOX_ASSERT_FILTER(
      common::Filter::equal(5), filters.at(common::Subfield("c")));
}

} // namespace
} // namespace facebook::velox::functions::sparksql::test

#undef VELOX_ASSERT_FILTER
