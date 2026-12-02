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
#include "velox/functions/sparksql/coercion/SparkCoercions.h"

#include <gtest/gtest.h>

#include "velox/common/base/tests/GTestUtils.h"

namespace facebook::velox::functions::sparksql {
namespace {

// Asserts that 'a' and 'b' unify to 'expected' in either order.
void assertCommonType(
    const TypeCoercer& coercer,
    const TypePtr& a,
    const TypePtr& b,
    const TypePtr& expected) {
  SCOPED_TRACE(fmt::format("{} and {}", a->toString(), b->toString()));
  const auto ab = coercer.leastCommonSuperType(a, b);
  const auto ba = coercer.leastCommonSuperType(b, a);
  if (expected == nullptr) {
    ASSERT_EQ(ab, nullptr);
    ASSERT_EQ(ba, nullptr);
    return;
  }
  VELOX_ASSERT_EQ_TYPES(ab, expected);
  VELOX_ASSERT_EQ_TYPES(ba, expected);
}

TEST(SparkCoercionsTest, castsToKnownType) {
  for (const bool ansi : {false, true}) {
    SCOPED_TRACE(ansi ? "ANSI" : "legacy");
    const auto& coercer = typeCoercer(ansi);
    for (const auto& [from, to] : std::vector<std::pair<TypePtr, TypePtr>>{
             {VARCHAR(), VARBINARY()},
             {REAL(), VARCHAR()},
             {BOOLEAN(), VARCHAR()},
             {DOUBLE(), INTEGER()},
             {BIGINT(), TINYINT()},
             {VARCHAR(), INTEGER()},
             {VARCHAR(), DATE()},
             {TIMESTAMP(), DATE()},
             {ARRAY(REAL()), ARRAY(VARCHAR())},
         }) {
      ASSERT_TRUE(coercer.coerce(from, to).has_value())
          << from->toString() << " to " << to->toString();
    }
  }

  // Spark casts a string to DOUBLE for a function that takes any number.
  const auto& legacy = typeCoercer(/*ansiEnabled=*/false);
  ASSERT_LT(
      legacy.coerce(VARCHAR(), DOUBLE())->cost,
      legacy.coerce(VARCHAR(), BIGINT())->cost);
}

// A widening rule costs less than any non-widening rule, so a comparison of a
// DOUBLE with an INTEGER binds to (double, double), not (integer, integer).
TEST(SparkCoercionsTest, wideningPreferred) {
  for (const bool ansi : {false, true}) {
    SCOPED_TRACE(ansi ? "ANSI" : "legacy");
    const auto& coercer = typeCoercer(ansi);
    ASSERT_LT(
        coercer.coerce(INTEGER(), DOUBLE())->cost,
        coercer.coerce(DOUBLE(), INTEGER())->cost);
    ASSERT_LT(
        coercer.coerce(TINYINT(), DOUBLE())->cost +
            coercer.coerce(SMALLINT(), DOUBLE())->cost,
        coercer.coerce(DOUBLE(), BIGINT())->cost);
  }
}

TEST(SparkCoercionsTest, legacyCommonType) {
  const auto& coercer = typeCoercer(/*ansiEnabled=*/false);
  assertCommonType(coercer, INTEGER(), DOUBLE(), DOUBLE());
  assertCommonType(coercer, BIGINT(), REAL(), REAL());
  assertCommonType(coercer, TINYINT(), SMALLINT(), SMALLINT());
  assertCommonType(coercer, DATE(), TIMESTAMP(), TIMESTAMP());
  assertCommonType(coercer, INTEGER(), VARCHAR(), VARCHAR());
  assertCommonType(coercer, DATE(), VARCHAR(), VARCHAR());
  assertCommonType(coercer, BOOLEAN(), VARCHAR(), nullptr);
  assertCommonType(coercer, VARBINARY(), VARCHAR(), nullptr);
}

TEST(SparkCoercionsTest, ansiCommonType) {
  const auto& coercer = typeCoercer(/*ansiEnabled=*/true);
  assertCommonType(coercer, INTEGER(), DOUBLE(), DOUBLE());
  assertCommonType(coercer, BIGINT(), REAL(), REAL());
  assertCommonType(coercer, DATE(), TIMESTAMP(), TIMESTAMP());
  assertCommonType(coercer, TINYINT(), VARCHAR(), BIGINT());
  assertCommonType(coercer, INTEGER(), VARCHAR(), BIGINT());
  assertCommonType(coercer, BIGINT(), VARCHAR(), BIGINT());
  assertCommonType(coercer, REAL(), VARCHAR(), DOUBLE());
  assertCommonType(coercer, DATE(), VARCHAR(), DATE());
  assertCommonType(coercer, BOOLEAN(), VARCHAR(), BOOLEAN());
  assertCommonType(coercer, VARBINARY(), VARCHAR(), VARBINARY());
}

} // namespace
} // namespace facebook::velox::functions::sparksql
