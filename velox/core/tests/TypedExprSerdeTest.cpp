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
#include "velox/core/Expressions.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

#include <gtest/gtest.h>

namespace facebook::velox::core::test {
namespace {

// Returns a constant of type 'type' with value 'value'.
ConstantTypedExprPtr makeConstantExpr(TypePtr type, Variant value) {
  return std::make_shared<ConstantTypedExpr>(std::move(type), std::move(value));
}

// Returns a constant with the value at index zero of 'vector'.
ConstantTypedExprPtr makeConstantExpr(const VectorPtr& vector) {
  return std::make_shared<ConstantTypedExpr>(vector);
}

// Returns a reference to the input column 'name'.
FieldAccessTypedExprPtr makeFieldExpr(TypePtr type, std::string name) {
  return std::make_shared<FieldAccessTypedExpr>(
      std::move(type), std::move(name));
}

// Returns plus(x, x) of plus(x, x) ... of c0, 'depth' levels deep: an
// expression of 'depth' + 1 nodes with 2^depth paths to c0.
TypedExprPtr makeDeepDag(int depth) {
  TypedExprPtr sum = makeFieldExpr(BIGINT(), "c0");
  for (auto i = 0; i < depth; ++i) {
    sum = std::make_shared<CallTypedExpr>(BIGINT(), "plus", sum, sum);
  }
  return sum;
}

} // namespace

class TypedExprSerDeTest : public testing::Test,
                           public velox::test::VectorTestBase {
 protected:
  static void SetUpTestCase() {
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
  }

  TypedExprSerDeTest() {
    Type::registerSerDe();

    ITypedExpr::registerSerDe();
  }

  // Returns a copy of 'expression' made by serializing and deserializing it.
  template <typename T>
  std::shared_ptr<const T> roundTrip(const T& expression) {
    return velox::ISerializable::deserialize<T>(expression.serialize(), pool());
  }

  void testSerde(const TypedExprPtr& expression) {
    auto copy = roundTrip(*expression);

    ASSERT_EQ(expression->toString(), copy->toString());
    ASSERT_EQ(*expression->type(), *copy->type());
    ASSERT_EQ(*expression, *copy);
  }

  std::vector<RowVectorPtr> data_;
};

TEST_F(TypedExprSerDeTest, input) {
  auto expression = std::make_shared<InputTypedExpr>(
      ROW({"a", "b", "c"}, {BIGINT(), BOOLEAN(), VARCHAR()}));

  testSerde(expression);
}

TEST_F(TypedExprSerDeTest, fieldAccess) {
  TypedExprPtr expression = makeFieldExpr(BIGINT(), "a");
  testSerde(expression);
  ASSERT_EQ(expression->toString(), "\"a\"");

  expression = std::make_shared<DereferenceTypedExpr>(
      VARCHAR(),
      makeFieldExpr(ROW({"a", "b"}, {VARCHAR(), BOOLEAN()}), "ab"),
      0);
  testSerde(expression);
  ASSERT_EQ(expression->toString(), "\"ab\"[a]");

  expression = std::make_shared<DereferenceTypedExpr>(
      INTEGER(), makeFieldExpr(ROW({INTEGER(), VARCHAR()}), "x"), 0);
  ASSERT_EQ(expression->toString(), "\"x\"[0]");

  expression = std::make_shared<DereferenceTypedExpr>(
      VARCHAR(), makeFieldExpr(ROW({INTEGER(), VARCHAR()}), "x"), 1);
  ASSERT_EQ(expression->toString(), "\"x\"[1]");
}

TEST_F(TypedExprSerDeTest, constant) {
  auto expression = makeConstantExpr(BIGINT(), 127LL);
  testSerde(expression);

  expression = makeConstantExpr(makeFlatVector<int32_t>({123, 234}));
  testSerde(expression);

  expression = makeConstantExpr(
      makeArrayVector<int64_t>({
          {1, 2, 3, 4, 5},
      }));
  testSerde(expression);
}

TEST_F(TypedExprSerDeTest, call) {
  // a + b
  auto expression = std::make_shared<CallTypedExpr>(
      BIGINT(),
      "plus",
      makeFieldExpr(BIGINT(), "a"),
      makeFieldExpr(BIGINT(), "b"));

  testSerde(expression);

  // f(g(h(a, b), c))
  expression = std::make_shared<CallTypedExpr>(
      VARCHAR(),
      "f",
      std::make_shared<CallTypedExpr>(
          DOUBLE(),
          "g",
          std::make_shared<CallTypedExpr>(
              BIGINT(),
              "h",
              makeFieldExpr(BIGINT(), "a"),
              makeFieldExpr(BIGINT(), "b")),
          makeFieldExpr(BIGINT(), "c")));
  testSerde(expression);
}

TEST_F(TypedExprSerDeTest, cast) {
  auto expression = std::make_shared<CastTypedExpr>(
      BIGINT(), makeFieldExpr(VARCHAR(), "a"), false);
  testSerde(expression);

  expression = std::make_shared<CastTypedExpr>(
      VARCHAR(), makeFieldExpr(BIGINT(), "a"), true);
  testSerde(expression);
}

TEST_F(TypedExprSerDeTest, concat) {
  auto expression = std::make_shared<ConcatTypedExpr>(
      std::vector<std::string>{"x", "y", "z"},
      std::vector<TypedExprPtr>{
          makeFieldExpr(BIGINT(), "a"),
          makeFieldExpr(DOUBLE(), "b"),
          makeFieldExpr(VARBINARY(), "c"),
      });
  testSerde(expression);
}

TEST_F(TypedExprSerDeTest, lambda) {
  // x -> (x in (1, ..., 5))
  auto expression = std::make_shared<LambdaTypedExpr>(
      ROW({"x"}, {BIGINT()}),
      std::make_shared<CallTypedExpr>(
          BOOLEAN(),
          "in",
          makeFieldExpr(BIGINT(), "x"),
          makeConstantExpr(
              makeArrayVector<int64_t>({
                  {1, 2, 3, 4, 5},
              }))));
  testSerde(expression);
}

TEST_F(TypedExprSerDeTest, sharedSubexpressions) {
  auto expression = makeDeepDag(30);
  testSerde(expression);

  const auto copy = roundTrip(*expression);
  ASSERT_EQ(copy->inputs()[0], copy->inputs()[1]);
}

TEST_F(TypedExprSerDeTest, sharedLeaf) {
  // A leaf is cheap to write again, so a shared one is written in full each
  // time, without an id.
  TypedExprPtr a = makeFieldExpr(BIGINT(), "a");
  auto expression = std::make_shared<CallTypedExpr>(BIGINT(), "plus", a, a);
  testSerde(expression);

  const auto serialized = expression->serialize();
  ASSERT_EQ(serialized["inputs"][0], a->serialize());
  ASSERT_EQ(serialized["inputs"][1], a->serialize());
}

TEST_F(TypedExprSerDeTest, sharedSubexpressionsInLambda) {
  // x -> negate(x) + negate(x), with one negate(x) node.
  TypedExprPtr negate = std::make_shared<CallTypedExpr>(
      BIGINT(), "negate", makeFieldExpr(BIGINT(), "x"));
  auto expression = std::make_shared<LambdaTypedExpr>(
      ROW("x", BIGINT()),
      std::make_shared<CallTypedExpr>(BIGINT(), "plus", negate, negate));
  testSerde(expression);

  const auto copy = roundTrip(*expression);
  ASSERT_EQ(copy->body()->inputs()[0], copy->body()->inputs()[1]);
}

TEST_F(TypedExprSerDeTest, nullIf) {
  for (const auto& type : std::vector<TypePtr>{
           INTERVAL_DAY_TIME(), DATE(), TIME(), TIME_MICRO_UTC()}) {
    SCOPED_TRACE(type->toString());
    testSerde(
        std::make_shared<NullIfTypedExpr>(
            makeFieldExpr(type, "a"), makeFieldExpr(type, "b"), type));
  }
}

} // namespace facebook::velox::core::test
