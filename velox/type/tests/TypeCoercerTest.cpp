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

#include "velox/type/TypeCoercer.h"
#include <gtest/gtest.h>
#include "velox/common/base/tests/GTestUtils.h"
#include "velox/type/CastRegistry.h"

namespace facebook::velox {
namespace {

void testCoercion(const TypePtr& fromType, const TypePtr& toType) {
  auto coercion = TypeCoercer::defaults().coerce(fromType, toType);
  ASSERT_TRUE(coercion.has_value());
  VELOX_EXPECT_EQ_TYPES(coercion->type, toType);
}

void testBaseCoercion(const TypePtr& fromType) {
  auto coercion = TypeCoercer::defaults().coerce(fromType, fromType);
  ASSERT_TRUE(coercion.has_value());
  VELOX_EXPECT_EQ_TYPES(coercion->type, fromType);
}

void testNoCoercion(const TypePtr& fromType, const TypePtr& toType) {
  auto coercion = TypeCoercer::defaults().coerce(fromType, toType);
  ASSERT_FALSE(coercion.has_value());
}

// A ROW-backed custom type registered under a custom name that exposes no type
// parameters.
class RowBackedCustomType final : public RowType {
  RowBackedCustomType() : RowType({"a", "b"}, {BIGINT(), TINYINT()}) {}

 public:
  static std::shared_ptr<const RowBackedCustomType> get() {
    static const RowBackedCustomType kInstance;
    return {std::shared_ptr<const RowBackedCustomType>{}, &kInstance};
  }

  bool equivalent(const Type& other) const override {
    // Pointer comparison works since this type is a singleton.
    return this == &other;
  }

  const char* name() const override {
    return "ROW_BACKED_CUSTOM";
  }

  std::string toString() const override {
    return name();
  }

  std::span<const TypeParameter> parameters() const override {
    return {};
  }

  folly::dynamic serialize() const override {
    folly::dynamic obj = folly::dynamic::object;
    obj["name"] = "Type";
    obj["type"] = name();
    return obj;
  }
};

class RowBackedCustomTypeFactory : public CustomTypeFactory {
 public:
  TypePtr getType(const std::vector<TypeParameter>& parameters) const override {
    VELOX_CHECK(parameters.empty());
    return RowBackedCustomType::get();
  }

  exec::CastOperatorPtr getCastOperator() const override {
    return nullptr;
  }

  AbstractInputGeneratorPtr getInputGenerator(
      const InputGeneratorConfig& /*config*/) const override {
    return nullptr;
  }
};

TEST(TypeCoercerTest, basic) {
  testCoercion(TINYINT(), TINYINT());
  testCoercion(TINYINT(), BIGINT());
  testCoercion(TINYINT(), REAL());

  testNoCoercion(TINYINT(), VARCHAR());
  testNoCoercion(TINYINT(), DATE());

  testBaseCoercion(ARRAY(TINYINT()));
  testNoCoercion(ARRAY(TINYINT()), MAP(INTEGER(), REAL()));
}

TEST(TypeCoercerTest, decimal) {
  testCoercion(DECIMAL(10, 2), REAL());
  testCoercion(DECIMAL(10, 2), DOUBLE());
  testCoercion(DECIMAL(38, 6), REAL());
  testCoercion(DECIMAL(38, 6), DOUBLE());

  testNoCoercion(DECIMAL(10, 2), VARCHAR());
  testNoCoercion(DECIMAL(10, 2), BIGINT());

  ASSERT_TRUE(TypeCoercer::defaults().coerce(DECIMAL(10, 2), DOUBLE()));
  ASSERT_TRUE(TypeCoercer::defaults().coerce(DECIMAL(10, 2), REAL()));
  ASSERT_FALSE(TypeCoercer::defaults().coerce(DOUBLE(), DECIMAL(10, 2)));
}

TEST(TypeCoercerTest, integerToDecimal) {
  testCoercion(TINYINT(), DECIMAL(3, 0));
  testCoercion(SMALLINT(), DECIMAL(5, 0));
  testCoercion(INTEGER(), DECIMAL(10, 0));
  testCoercion(BIGINT(), DECIMAL(19, 0));

  ASSERT_TRUE(TypeCoercer::defaults().coerce(TINYINT(), DECIMAL(10, 2)));
  ASSERT_TRUE(TypeCoercer::defaults().coerce(SMALLINT(), DECIMAL(10, 2)));
  ASSERT_TRUE(TypeCoercer::defaults().coerce(INTEGER(), DECIMAL(38, 4)));
  ASSERT_TRUE(TypeCoercer::defaults().coerce(BIGINT(), DECIMAL(38, 4)));

  ASSERT_TRUE(TypeCoercer::defaults().coerce(TINYINT(), DECIMAL(3, 0)));
  ASSERT_TRUE(TypeCoercer::defaults().coerce(SMALLINT(), DECIMAL(5, 0)));
  ASSERT_TRUE(TypeCoercer::defaults().coerce(INTEGER(), DECIMAL(10, 0)));
  ASSERT_TRUE(TypeCoercer::defaults().coerce(BIGINT(), DECIMAL(19, 0)));

  ASSERT_FALSE(TypeCoercer::defaults().coerce(TINYINT(), DECIMAL(2, 0)));
  ASSERT_FALSE(TypeCoercer::defaults().coerce(SMALLINT(), DECIMAL(4, 0)));
  ASSERT_FALSE(TypeCoercer::defaults().coerce(INTEGER(), DECIMAL(9, 0)));
  ASSERT_FALSE(TypeCoercer::defaults().coerce(BIGINT(), DECIMAL(18, 0)));
  ASSERT_FALSE(TypeCoercer::defaults().coerce(INTEGER(), DECIMAL(4, 2)));
  ASSERT_FALSE(TypeCoercer::defaults().coerce(BIGINT(), DECIMAL(10, 2)));

  ASSERT_FALSE(TypeCoercer::defaults().coerce(DECIMAL(10, 2), INTEGER()));
  ASSERT_FALSE(TypeCoercer::defaults().coerce(DECIMAL(10, 2), BIGINT()));
}

TEST(TypeCoercerTest, namedTarget) {
  auto coercion = TypeCoercer::defaults().coerce(INTEGER(), "DECIMAL");
  ASSERT_TRUE(coercion.has_value());
  VELOX_EXPECT_EQ_TYPES(coercion->type, DECIMAL(10, 0));
  EXPECT_EQ(coercion->cost, 2);

  EXPECT_FALSE(TypeCoercer::defaults().coerce(INTEGER(), "VARCHAR"));
}

TEST(TypeCoercerTest, integerToDecimalLeastCommonSuperType) {
  VELOX_ASSERT_EQ_TYPES(
      TypeCoercer::defaults().leastCommonSuperType(INTEGER(), DECIMAL(38, 4)),
      DECIMAL(38, 4));
  VELOX_ASSERT_EQ_TYPES(
      TypeCoercer::defaults().leastCommonSuperType(DECIMAL(38, 4), INTEGER()),
      DECIMAL(38, 4));
  VELOX_ASSERT_EQ_TYPES(
      TypeCoercer::defaults().leastCommonSuperType(BIGINT(), DECIMAL(10, 2)),
      DECIMAL(21, 2));
  VELOX_ASSERT_EQ_TYPES(
      TypeCoercer::defaults().leastCommonSuperType(DECIMAL(10, 2), BIGINT()),
      DECIMAL(21, 2));
  VELOX_ASSERT_EQ_TYPES(
      TypeCoercer::defaults().leastCommonSuperType(INTEGER(), DECIMAL(4, 2)),
      DECIMAL(12, 2));
  VELOX_ASSERT_EQ_TYPES(
      TypeCoercer::defaults().leastCommonSuperType(SMALLINT(), DECIMAL(4, 2)),
      DECIMAL(7, 2));
  VELOX_ASSERT_EQ_TYPES(
      TypeCoercer::defaults().leastCommonSuperType(TINYINT(), DECIMAL(10, 4)),
      DECIMAL(10, 4));
  VELOX_ASSERT_EQ_TYPES(
      TypeCoercer::defaults().leastCommonSuperType(BIGINT(), DECIMAL(19, 0)),
      DECIMAL(19, 0));

  ASSERT_EQ(
      TypeCoercer::defaults().leastCommonSuperType(BIGINT(), DECIMAL(38, 20)),
      nullptr);
}

TEST(TypeCoercerTest, decimalDecimalLeastCommonSuperType) {
  VELOX_ASSERT_EQ_TYPES(
      TypeCoercer::defaults().leastCommonSuperType(
          DECIMAL(10, 2), DECIMAL(20, 4)),
      DECIMAL(20, 4));
  VELOX_ASSERT_EQ_TYPES(
      TypeCoercer::defaults().leastCommonSuperType(
          DECIMAL(20, 2), DECIMAL(10, 4)),
      DECIMAL(22, 4));
  VELOX_ASSERT_EQ_TYPES(
      TypeCoercer::defaults().leastCommonSuperType(
          DECIMAL(38, 4), DECIMAL(38, 4)),
      DECIMAL(38, 4));
  VELOX_ASSERT_EQ_TYPES(
      TypeCoercer::defaults().leastCommonSuperType(
          DECIMAL(10, 2), DECIMAL(10, 2)),
      DECIMAL(10, 2));
}

TEST(TypeCoercerTest, decimalLeastCommonSuperType) {
  VELOX_ASSERT_EQ_TYPES(
      TypeCoercer::defaults().leastCommonSuperType(DECIMAL(10, 2), DOUBLE()),
      DOUBLE());
  VELOX_ASSERT_EQ_TYPES(
      TypeCoercer::defaults().leastCommonSuperType(DOUBLE(), DECIMAL(10, 2)),
      DOUBLE());
  VELOX_ASSERT_EQ_TYPES(
      TypeCoercer::defaults().leastCommonSuperType(DECIMAL(10, 2), REAL()),
      REAL());
  VELOX_ASSERT_EQ_TYPES(
      TypeCoercer::defaults().leastCommonSuperType(REAL(), DECIMAL(10, 2)),
      REAL());
}

TEST(TypeCoercerTest, date) {
  testCoercion(DATE(), DATE());
  testCoercion(DATE(), TIMESTAMP());

  testNoCoercion(DATE(), BIGINT());
}

TEST(TypeCoercerTest, unknown) {
  ASSERT_TRUE(TypeCoercer::defaults().coerce(UNKNOWN(), BOOLEAN()));
  ASSERT_TRUE(TypeCoercer::defaults().coerce(UNKNOWN(), BIGINT()));
  ASSERT_TRUE(TypeCoercer::defaults().coerce(UNKNOWN(), VARCHAR()));
  ASSERT_TRUE(TypeCoercer::defaults().coerce(UNKNOWN(), ARRAY(INTEGER())));
}

TEST(TypeCoercerTest, coerceUnknownToScalar) {
  // Test coercion from UNKNOWN to various types.
  testCoercion(UNKNOWN(), TINYINT());
  testCoercion(UNKNOWN(), BOOLEAN());
  testCoercion(UNKNOWN(), SMALLINT());
  testCoercion(UNKNOWN(), INTEGER());
  testCoercion(UNKNOWN(), BIGINT());
  testCoercion(UNKNOWN(), REAL());
  testCoercion(UNKNOWN(), DOUBLE());
  testCoercion(UNKNOWN(), VARCHAR());
  testCoercion(UNKNOWN(), VARBINARY());
}

TEST(TypeCoercerTest, coerceUnknownToParameterizedScalar) {
  auto coercion = TypeCoercer::defaults().coerce(UNKNOWN(), DECIMAL(10, 2));
  ASSERT_TRUE(coercion.has_value());
  VELOX_EXPECT_EQ_TYPES(coercion->type, DECIMAL(10, 2));
}

TEST(TypeCoercerTest, coerceContainerResolvesToTargetType) {
  const auto& coercer = TypeCoercer::defaults();

  auto coercion = coercer.coerce(ARRAY(UNKNOWN()), ARRAY(INTEGER()));
  ASSERT_TRUE(coercion.has_value());
  VELOX_EXPECT_EQ_TYPES(coercion->type, ARRAY(INTEGER()));

  coercion =
      coercer.coerce(MAP(UNKNOWN(), UNKNOWN()), MAP(INTEGER(), DOUBLE()));
  ASSERT_TRUE(coercion.has_value());
  VELOX_EXPECT_EQ_TYPES(coercion->type, MAP(INTEGER(), DOUBLE()));

  coercion = coercer.coerce(ARRAY(ARRAY(UNKNOWN())), ARRAY(ARRAY(INTEGER())));
  ASSERT_TRUE(coercion.has_value());
  VELOX_EXPECT_EQ_TYPES(coercion->type, ARRAY(ARRAY(INTEGER())));

  ASSERT_FALSE(coercer.coerce(ARRAY(BIGINT()), ARRAY(REAL())).has_value());

  // Mismatched container name or arity is not coercible.
  ASSERT_FALSE(
      coercer.coerce(ARRAY(INTEGER()), MAP(INTEGER(), INTEGER())).has_value());
  ASSERT_FALSE(
      coercer.coerce(ROW({INTEGER(), BIGINT()}), ROW({INTEGER()})).has_value());
}

TEST(TypeCoercerTest, unknownToContainerRanksAboveScalar) {
  const auto& coercer = TypeCoercer::defaults();

  // A bare UNKNOWN coerces to a container at a higher cost than to any scalar.
  EXPECT_GT(
      coercer.coerce(UNKNOWN(), ARRAY(INTEGER()))->cost,
      coercer.coerce(UNKNOWN(), VARBINARY())->cost);
}

TEST(TypeCoercerTest, noCost) {
  auto assertNoCost = [](const TypePtr& type) {
    SCOPED_TRACE(type->toString());
    auto coercion = TypeCoercer::defaults().coerce(type, type);
    ASSERT_TRUE(coercion.has_value());
    EXPECT_EQ(coercion->cost, 0);
  };

  assertNoCost(UNKNOWN());
  assertNoCost(BOOLEAN());
  assertNoCost(TINYINT());
  assertNoCost(SMALLINT());
  assertNoCost(INTEGER());
  assertNoCost(BIGINT());
  assertNoCost(REAL());
  assertNoCost(DOUBLE());
  assertNoCost(VARCHAR());
  assertNoCost(VARBINARY());
  assertNoCost(TIMESTAMP());
  assertNoCost(DATE());

  assertNoCost(ARRAY(INTEGER()));
  assertNoCost(ARRAY(UNKNOWN()));
  assertNoCost(MAP(INTEGER(), REAL()));
  assertNoCost(MAP(UNKNOWN(), UNKNOWN()));
  assertNoCost(ROW({INTEGER(), REAL()}));
  assertNoCost(ROW({UNKNOWN(), UNKNOWN()}));
}

TEST(TypeCoercerTest, array) {
  ASSERT_TRUE(
      TypeCoercer::defaults().coerce(ARRAY(UNKNOWN()), ARRAY(INTEGER())));
  ASSERT_TRUE(
      TypeCoercer::defaults().coerce(
          ARRAY(UNKNOWN()), ARRAY(ARRAY(VARCHAR()))));

  ASSERT_FALSE(TypeCoercer::defaults().coerce(ARRAY(BIGINT()), ARRAY(REAL())));
  ASSERT_FALSE(
      TypeCoercer::defaults().coerce(ARRAY(UNKNOWN()), MAP(INTEGER(), REAL())));
  ASSERT_FALSE(
      TypeCoercer::defaults().coerce(ARRAY(UNKNOWN()), ROW({UNKNOWN()})));
  ASSERT_FALSE(TypeCoercer::defaults().coerce(ARRAY(VARCHAR()), VARCHAR()));
}

TEST(TypeCoercerTest, map) {
  ASSERT_TRUE(
      TypeCoercer::defaults().coerce(
          MAP(UNKNOWN(), UNKNOWN()), MAP(INTEGER(), REAL())));
  ASSERT_TRUE(
      TypeCoercer::defaults().coerce(
          MAP(VARCHAR(), REAL()), MAP(VARCHAR(), DOUBLE())));
  ASSERT_TRUE(
      TypeCoercer::defaults().coerce(
          MAP(INTEGER(), REAL()), MAP(BIGINT(), DOUBLE())));

  ASSERT_FALSE(
      TypeCoercer::defaults().coerce(
          MAP(INTEGER(), REAL()), MAP(BIGINT(), INTEGER())));
  ASSERT_FALSE(
      TypeCoercer::defaults().coerce(
          MAP(UNKNOWN(), UNKNOWN()), ARRAY(BIGINT())));
  ASSERT_FALSE(
      TypeCoercer::defaults().coerce(
          MAP(UNKNOWN(), UNKNOWN()), ROW({INTEGER(), BIGINT()})));
}

TEST(TypeCoercerTest, row) {
  ASSERT_TRUE(
      TypeCoercer::defaults().coerce(
          ROW({UNKNOWN(), INTEGER(), REAL()}),
          ROW({SMALLINT(), BIGINT(), DOUBLE()})));

  ASSERT_FALSE(
      TypeCoercer::defaults().coerce(
          ROW({UNKNOWN(), INTEGER(), REAL()}),
          ROW({SMALLINT(), VARCHAR(), DOUBLE()})));

  ASSERT_FALSE(
      TypeCoercer::defaults().coerce(
          ROW({UNKNOWN(), INTEGER(), REAL()}), ARRAY(INTEGER())));
  ASSERT_FALSE(
      TypeCoercer::defaults().coerce(
          ROW({UNKNOWN(), INTEGER(), REAL()}), MAP(INTEGER(), REAL())));
  ASSERT_FALSE(
      TypeCoercer::defaults().coerce(
          ROW({UNKNOWN(), INTEGER(), REAL()}), ROW({UNKNOWN(), INTEGER()})));
  ASSERT_FALSE(
      TypeCoercer::defaults().coerce(
          ROW({UNKNOWN(), INTEGER(), REAL()}), BIGINT()));
}

TEST(TypeCoercerTest, leastCommonSuperType) {
  VELOX_ASSERT_EQ_TYPES(
      TypeCoercer::defaults().leastCommonSuperType(INTEGER(), BIGINT()),
      BIGINT());

  VELOX_ASSERT_EQ_TYPES(
      TypeCoercer::defaults().leastCommonSuperType(
          ARRAY(INTEGER()), ARRAY(TINYINT())),
      ARRAY(INTEGER()));

  VELOX_ASSERT_EQ_TYPES(
      TypeCoercer::defaults().leastCommonSuperType(
          MAP(TINYINT(), DOUBLE()), MAP(INTEGER(), REAL())),
      MAP(INTEGER(), DOUBLE()));

  VELOX_ASSERT_EQ_TYPES(
      TypeCoercer::defaults().leastCommonSuperType(
          ROW({TINYINT(), DOUBLE()}), ROW({INTEGER(), REAL()})),
      ROW({INTEGER(), DOUBLE()}));

  VELOX_ASSERT_EQ_TYPES(
      TypeCoercer::defaults().leastCommonSuperType(
          ROW({"", "", ""}, INTEGER()), ROW({"", "", ""}, SMALLINT())),
      ROW({"", "", ""}, INTEGER()));

  VELOX_ASSERT_EQ_TYPES(
      TypeCoercer::defaults().leastCommonSuperType(
          ROW({"a", "b", "c"}, INTEGER()), ROW({"a", "b", "c"}, SMALLINT())),
      ROW({"a", "b", "c"}, INTEGER()));

  VELOX_ASSERT_EQ_TYPES(
      TypeCoercer::defaults().leastCommonSuperType(
          ROW({"", "", ""}, INTEGER()), ROW({"a", "b", "c"}, SMALLINT())),
      ROW({"", "", ""}, INTEGER()));

  VELOX_ASSERT_EQ_TYPES(
      TypeCoercer::defaults().leastCommonSuperType(
          ROW({"a", "bb", ""}, INTEGER()), ROW({"a", "b", "c"}, SMALLINT())),
      ROW({"a", "", ""}, INTEGER()));

  // Neither widens to the other; both widen to DOUBLE.
  VELOX_ASSERT_EQ_TYPES(
      TypeCoercer::defaults().leastCommonSuperType(BIGINT(), REAL()), DOUBLE());
  VELOX_ASSERT_EQ_TYPES(
      TypeCoercer::defaults().leastCommonSuperType(REAL(), BIGINT()), DOUBLE());

  ASSERT_TRUE(
      TypeCoercer::defaults().leastCommonSuperType(VARCHAR(), TINYINT()) ==
      nullptr);

  ASSERT_TRUE(
      TypeCoercer::defaults().leastCommonSuperType(
          ARRAY(TINYINT()), TINYINT()) == nullptr);

  ASSERT_TRUE(
      TypeCoercer::defaults().leastCommonSuperType(
          ARRAY(TINYINT()), ARRAY(VARCHAR())) == nullptr);

  ASSERT_TRUE(
      TypeCoercer::defaults().leastCommonSuperType(
          ROW({""}, TINYINT()), ROW({"", ""}, TINYINT())) == nullptr);

  ASSERT_TRUE(
      TypeCoercer::defaults().leastCommonSuperType(
          MAP(INTEGER(), REAL()), ROW({INTEGER(), REAL()})) == nullptr);
}

TEST(TypeCoercerTest, nonWidening) {
  const TypeCoercer coercer({
      {INTEGER(), BIGINT(), 1},
      {INTEGER(), DOUBLE(), 2},
      {INTEGER(), VARCHAR(), 3, /*widening=*/false},
      {BIGINT(), DOUBLE(), 1},
      {BIGINT(), INTEGER(), 2, /*widening=*/false},
      {VARCHAR(), BIGINT(), 1},
      {VARCHAR(), DOUBLE(), 2},
  });

  // A non-widening rule casts to a known type.
  ASSERT_EQ(coercer.coerce(INTEGER(), VARCHAR())->cost, 3);
  ASSERT_EQ(coercer.coerce(BIGINT(), INTEGER())->cost, 2);

  // Unifying ignores it, in either order.
  VELOX_ASSERT_EQ_TYPES(
      coercer.leastCommonSuperType(INTEGER(), BIGINT()), BIGINT());
  VELOX_ASSERT_EQ_TYPES(
      coercer.leastCommonSuperType(BIGINT(), INTEGER()), BIGINT());

  // Neither widens to the other, so they unify to the cheapest type both
  // widen to.
  VELOX_ASSERT_EQ_TYPES(
      coercer.leastCommonSuperType(INTEGER(), VARCHAR()), BIGINT());
  VELOX_ASSERT_EQ_TYPES(
      coercer.leastCommonSuperType(VARCHAR(), INTEGER()), BIGINT());
}

TEST(TypeCoercerTest, leastCommonSuperTypeTie) {
  const TypeCoercer coercer({
      {BOOLEAN(), BIGINT(), 1},
      {BOOLEAN(), DOUBLE(), 2},
      {VARCHAR(), DOUBLE(), 1},
      {VARCHAR(), BIGINT(), 2},
  });
  ASSERT_EQ(coercer.leastCommonSuperType(BOOLEAN(), VARCHAR()), nullptr);
}

TEST(TypeCoercerTest, customType) {
  registerCustomType(
      "ROW_BACKED_CUSTOM",
      std::make_unique<const RowBackedCustomTypeFactory>());

  const auto customType = RowBackedCustomType::get();

  // A custom type is opaque to structural coercion: its common super type with
  // itself is itself.
  VELOX_ASSERT_EQ_TYPES(
      TypeCoercer::defaults().leastCommonSuperType(customType, customType),
      customType);

  // No common super type between a custom type and an unrelated type.
  ASSERT_TRUE(
      TypeCoercer::defaults().leastCommonSuperType(customType, BIGINT()) ==
      nullptr);
  ASSERT_TRUE(
      TypeCoercer::defaults().leastCommonSuperType(
          customType, ROW({"a", "b"}, {BIGINT(), TINYINT()})) == nullptr);
}

TEST(TypeCoercerTest, ctorRejectsDuplicateCostForSameSource) {
  VELOX_ASSERT_THROW(
      TypeCoercer({{INTEGER(), BIGINT(), 1}, {INTEGER(), DOUBLE(), 1}}),
      "Duplicate cost 1 for source type INTEGER");
}

TEST(TypeCoercerTest, ctorRejectsNullEntries) {
  VELOX_ASSERT_THROW(
      TypeCoercer({{nullptr, BIGINT(), 1}}),
      "CoercionEntry.from must not be null");
  VELOX_ASSERT_THROW(
      TypeCoercer({{INTEGER(), nullptr, 1}}),
      "CoercionEntry.to must not be null");
}

TEST(TypeCoercerTest, ctorRejectsDecimalToDecimal) {
  // DECIMAL -> DECIMAL is hardcoded in the type system; rule entries
  // wouldn't be honored, so reject them at construction.
  VELOX_ASSERT_THROW(
      TypeCoercer({{DECIMAL(1, 0), DECIMAL(20, 4), 1}}),
      "DECIMAL -> DECIMAL coercion is not customizable");
}

TEST(TypeCoercerTest, ctorRejectsNonCanonicalSourceDecimal) {
  // Source DECIMAL must be the canonical placeholder DECIMAL(1, 0).
  VELOX_ASSERT_THROW(
      TypeCoercer({{DECIMAL(10, 2), DOUBLE(), 1}}),
      "Source DECIMAL in CoercionEntry must be DECIMAL(1, 0)");

  // The canonical placeholder is accepted.
  EXPECT_NO_THROW(TypeCoercer({{DECIMAL(1, 0), DOUBLE(), 1}}));
}

TEST(TypeCoercerTest, ctorRejectsDuplicateRule) {
  // Plain duplicate (same source -> same target name).
  VELOX_ASSERT_THROW(
      TypeCoercer({{INTEGER(), BIGINT(), 1}, {INTEGER(), BIGINT(), 2}}),
      "Duplicate coercion rule INTEGER -> BIGINT");

  // DECIMAL footgun: both rules collide on map key (TINYINT, DECIMAL).
  VELOX_ASSERT_THROW(
      TypeCoercer(
          {{TINYINT(), DECIMAL(3, 0), 1}, {TINYINT(), DECIMAL(10, 2), 2}}),
      "Duplicate coercion rule TINYINT -> DECIMAL");
}

} // namespace
} // namespace facebook::velox
