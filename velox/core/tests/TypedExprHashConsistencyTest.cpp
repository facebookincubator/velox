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

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <atomic>
#include <thread>

#include "velox/common/memory/Memory.h"
#include "velox/core/Expressions.h"
#include "velox/type/Variant.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

namespace facebook::velox::core::test {
namespace {

// Returns a reference to the input column 'name'.
FieldAccessTypedExprPtr makeFieldExpr(TypePtr type, std::string name) {
  return std::make_shared<FieldAccessTypedExpr>(
      std::move(type), std::move(name));
}

// Returns cast('input' as 'type').
CastTypedExprPtr makeCastExpr(TypePtr type, TypedExprPtr input) {
  return std::make_shared<CastTypedExpr>(
      std::move(type), std::move(input), /*isTryCast=*/false);
}

// Returns try_cast('input' as 'type').
CastTypedExprPtr makeTryCastExpr(TypePtr type, TypedExprPtr input) {
  return std::make_shared<CastTypedExpr>(
      std::move(type), std::move(input), /*isTryCast=*/true);
}

} // namespace

/// Tests for expression hash consistency.
///
/// These tests verify that hash functions are deterministic and stable:
/// 1. Same expression hashed multiple times produces same result
/// 2. Semantically equivalent expressions have same hash
/// 3. Hash survives serialization roundtrip
/// 4. Different expressions produce different hashes
///
/// Note: We do NOT use hardcoded expected hash values as that makes tests
/// brittle. Instead we test hash properties.
class TypedExprHashConsistencyTest : public ::testing::Test,
                                     public velox::test::VectorTestBase {
 protected:
  static void SetUpTestCase() {
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
  }

  void SetUp() override {
    pool_ = memory::memoryManager()->addLeafPool();
    Type::registerSerDe();
    ITypedExpr::registerSerDe();
  }

  std::shared_ptr<ConstantTypedExpr> makeConstantExpr(
      const TypePtr& type,
      const Variant& value) {
    return std::make_shared<ConstantTypedExpr>(type, value);
  }

  std::shared_ptr<memory::MemoryPool> pool_;
};

// Test that hashing the same expression multiple times gives same result
TEST_F(TypedExprHashConsistencyTest, idempotency) {
  // InputTypedExpr
  auto inputExpr = std::make_shared<InputTypedExpr>(INTEGER());
  EXPECT_EQ(inputExpr->hash(), inputExpr->hash());

  // ConstantTypedExpr with various types
  auto boolExpr = makeConstantExpr(BOOLEAN(), variant(true));
  EXPECT_EQ(boolExpr->hash(), boolExpr->hash());

  auto intExpr = makeConstantExpr(INTEGER(), variant(int32_t(42)));
  EXPECT_EQ(intExpr->hash(), intExpr->hash());

  auto strExpr = makeConstantExpr(VARCHAR(), variant("hello"));
  EXPECT_EQ(strExpr->hash(), strExpr->hash());

  // CallTypedExpr
  auto callExpr = std::make_shared<CallTypedExpr>(
      BIGINT(), "plus", makeFieldExpr(BIGINT(), "a"));
  EXPECT_EQ(callExpr->hash(), callExpr->hash());

  // FieldAccessTypedExpr
  auto fieldExpr = makeFieldExpr(BIGINT(), "column");
  EXPECT_EQ(fieldExpr->hash(), fieldExpr->hash());

  // CastTypedExpr
  auto castExpr = makeCastExpr(VARCHAR(), makeFieldExpr(INTEGER(), "x"));
  EXPECT_EQ(castExpr->hash(), castExpr->hash());
}

// Test that equivalent expressions created separately have same hash
TEST_F(TypedExprHashConsistencyTest, equivalentExpressions) {
  // Create two equivalent InputTypedExpr
  auto input1 = std::make_shared<InputTypedExpr>(INTEGER());
  auto input2 = std::make_shared<InputTypedExpr>(INTEGER());
  EXPECT_EQ(input1->hash(), input2->hash());

  // Input rows of different types are equal, so they and the field accesses
  // that read them hash equally.
  {
    TypedExprPtr narrowInput =
        std::make_shared<InputTypedExpr>(ROW("x", VARCHAR()));
    TypedExprPtr wideInput =
        std::make_shared<InputTypedExpr>(ROW({"x", "y"}, VARCHAR()));
    ASSERT_TRUE(*narrowInput == *wideInput);
    EXPECT_EQ(narrowInput->hash(), wideInput->hash());

    TypedExprPtr narrowField =
        std::make_shared<FieldAccessTypedExpr>(VARCHAR(), narrowInput, "x");
    TypedExprPtr wideField =
        std::make_shared<FieldAccessTypedExpr>(VARCHAR(), wideInput, "x");
    ASSERT_TRUE(*narrowField == *wideField);
    EXPECT_EQ(narrowField->hash(), wideField->hash());
  }

  // Create two equivalent ConstantTypedExpr
  auto const1 = makeConstantExpr(INTEGER(), variant(int32_t(42)));
  auto const2 = makeConstantExpr(INTEGER(), variant(int32_t(42)));
  EXPECT_EQ(const1->hash(), const2->hash());

  // Create two equivalent CallTypedExpr
  auto call1 = std::make_shared<CallTypedExpr>(
      BIGINT(), "negate", makeFieldExpr(BIGINT(), "x"));
  auto call2 = std::make_shared<CallTypedExpr>(
      BIGINT(), "negate", makeFieldExpr(BIGINT(), "x"));
  EXPECT_EQ(call1->hash(), call2->hash());

  // Create two equivalent FieldAccessTypedExpr
  auto field1 = makeFieldExpr(VARCHAR(), "name");
  auto field2 = makeFieldExpr(VARCHAR(), "name");
  EXPECT_EQ(field1->hash(), field2->hash());

  // Create two equivalent CastTypedExpr (cast)
  auto cast1 = makeCastExpr(VARCHAR(), makeFieldExpr(INTEGER(), "y"));
  auto cast2 = makeCastExpr(VARCHAR(), makeFieldExpr(INTEGER(), "y"));
  EXPECT_EQ(cast1->hash(), cast2->hash());

  // Create two equivalent CastTypedExpr (try_cast)
  auto tryCast1 = makeTryCastExpr(VARCHAR(), makeFieldExpr(INTEGER(), "z"));
  auto tryCast2 = makeTryCastExpr(VARCHAR(), makeFieldExpr(INTEGER(), "z"));
  EXPECT_EQ(tryCast1->hash(), tryCast2->hash());
}

// Two expressions built from separate nodes have no node in common to stop
// at. Comparing them still compares each pair of nodes once, not once per
// path.
TEST_F(TypedExprHashConsistencyTest, equalDeepDags) {
  // Returns plus(x, x) of plus(x, x) ... of 'column', 30 levels deep: 31
  // nodes with 2^30 paths to 'column'.
  auto makeDeepDag = [](const std::string& column) {
    TypedExprPtr sum = makeFieldExpr(BIGINT(), column);
    for (auto i = 0; i < 30; ++i) {
      sum = std::make_shared<CallTypedExpr>(BIGINT(), "plus", sum, sum);
    }
    return sum;
  };

  EXPECT_TRUE(*makeDeepDag("c0") == *makeDeepDag("c0"));
  EXPECT_FALSE(*makeDeepDag("c0") == *makeDeepDag("c1"));
}

// Test that hash survives serialization roundtrip
TEST_F(TypedExprHashConsistencyTest, serializationRoundtrip) {
  auto testRoundtrip = [this](const TypedExprPtr& expr) {
    auto originalHash = expr->hash();

    // Serialize
    auto serialized = expr->serialize();

    // Deserialize
    auto deserialized =
        ISerializable::deserialize<ITypedExpr>(serialized, pool_.get());

    // Hash should be the same
    EXPECT_EQ(originalHash, deserialized->hash())
        << "Hash changed after serialization roundtrip for: "
        << expr->toString();
  };

  // Test various expression types
  testRoundtrip(std::make_shared<InputTypedExpr>(INTEGER()));
  testRoundtrip(makeConstantExpr(INTEGER(), variant(int32_t(42))));
  testRoundtrip(makeConstantExpr(VARCHAR(), variant("test")));
  testRoundtrip(makeFieldExpr(BIGINT(), "col"));
  testRoundtrip(
      std::make_shared<CallTypedExpr>(
          BIGINT(), "abs", makeFieldExpr(BIGINT(), "a")));
  testRoundtrip(makeCastExpr(VARCHAR(), makeFieldExpr(INTEGER(), "x")));
}

// Test that different expressions produce different hashes
TEST_F(TypedExprHashConsistencyTest, distinctness) {
  // Different constant values should have different hashes
  auto int1 = makeConstantExpr(INTEGER(), variant(int32_t(1)));
  auto int2 = makeConstantExpr(INTEGER(), variant(int32_t(2)));
  EXPECT_NE(int1->hash(), int2->hash());

  // Different types should have different hashes
  auto intExpr = makeConstantExpr(INTEGER(), variant(int32_t(42)));
  auto bigintExpr = makeConstantExpr(BIGINT(), variant(int64_t(42)));
  EXPECT_NE(intExpr->hash(), bigintExpr->hash());

  // Different field names should have different hashes
  auto field1 = makeFieldExpr(INTEGER(), "a");
  auto field2 = makeFieldExpr(INTEGER(), "b");
  EXPECT_NE(field1->hash(), field2->hash());

  // Different function names should have different hashes
  auto call1 = std::make_shared<CallTypedExpr>(
      BIGINT(), "abs", makeFieldExpr(BIGINT(), "x"));
  auto call2 = std::make_shared<CallTypedExpr>(
      BIGINT(), "negate", makeFieldExpr(BIGINT(), "x"));
  EXPECT_NE(call1->hash(), call2->hash());

  // cast vs try_cast should have different hashes
  auto cast = makeCastExpr(VARCHAR(), makeFieldExpr(INTEGER(), "x"));
  auto tryCast = makeTryCastExpr(VARCHAR(), makeFieldExpr(INTEGER(), "x"));
  EXPECT_NE(cast->hash(), tryCast->hash());
}

// Test complex nested expressions
TEST_F(TypedExprHashConsistencyTest, nestedExpressions) {
  // Create a complex nested expression: cast(plus(a, b) as varchar)
  auto fieldA = makeFieldExpr(BIGINT(), "a");
  auto fieldB = makeFieldExpr(BIGINT(), "b");
  auto plusExpr =
      std::make_shared<CallTypedExpr>(BIGINT(), "plus", fieldA, fieldB);
  auto castExpr = makeCastExpr(VARCHAR(), plusExpr);

  // Create an equivalent expression
  auto fieldA2 = makeFieldExpr(BIGINT(), "a");
  auto fieldB2 = makeFieldExpr(BIGINT(), "b");
  auto plusExpr2 =
      std::make_shared<CallTypedExpr>(BIGINT(), "plus", fieldA2, fieldB2);
  auto castExpr2 = makeCastExpr(VARCHAR(), plusExpr2);

  // Equivalent nested expressions should have same hash
  EXPECT_EQ(castExpr->hash(), castExpr2->hash());

  // Idempotency
  EXPECT_EQ(castExpr->hash(), castExpr->hash());
}

namespace {

// Returns a new left-deep chain plus(...plus(plus(c0, c1), c2)..., cN).
TypedExprPtr makePlusChain(int numInputs) {
  TypedExprPtr chain = makeFieldExpr(BIGINT(), "c0");
  for (int i = 1; i < numInputs; ++i) {
    chain = std::make_shared<CallTypedExpr>(
        BIGINT(),
        "plus",
        chain,
        makeFieldExpr(BIGINT(), fmt::format("c{}", i)));
  }
  return chain;
}

// Negates its input and counts the calls to localHash().
class CountingCallTypedExpr : public CallTypedExpr {
 public:
  CountingCallTypedExpr(TypedExprPtr input, int* numLocalHashes)
      : CallTypedExpr{BIGINT(), "negate", std::move(input)},
        numLocalHashes_{numLocalHashes} {}

  size_t localHash() const override {
    ++*numLocalHashes_;
    return CallTypedExpr::localHash();
  }

 private:
  int* numLocalHashes_;
};

} // namespace

// The hash a node stores matches the hash of an identical tree that was never
// hashed, however much of the tree was hashed before, and copies keep it.
TEST_F(TypedExprHashConsistencyTest, cachedHash) {
  const auto expected = makePlusChain(100)->hash();

  // Hash a subtree first, then the whole tree.
  {
    const auto chain = makePlusChain(100);
    chain->inputs()[0]->inputs()[0]->hash();
    EXPECT_EQ(chain->hash(), expected);
  }

  // Copy a node before and after hashing it.
  {
    const auto chain = makePlusChain(100);
    const auto& call = *std::dynamic_pointer_cast<const CallTypedExpr>(chain);
    const CallTypedExpr copyBeforeHash(call);
    EXPECT_EQ(chain->hash(), expected);
    const CallTypedExpr copyAfterHash(call);
    EXPECT_EQ(copyBeforeHash.hash(), expected);
    EXPECT_EQ(copyAfterHash.hash(), expected);
  }
}

// Hashing every node of a tree computes each node's local hash once, so the
// cost grows with the number of nodes, not with nodes times depth.
TEST_F(TypedExprHashConsistencyTest, hashEachNodeOnce) {
  constexpr int kDepth{1'000};
  int numLocalHashes{0};

  // Build a chain of kDepth counting nodes over a column, root first.
  std::vector<TypedExprPtr> nodes{makeFieldExpr(BIGINT(), "c0")};
  for (int i = 0; i < kDepth; ++i) {
    nodes.insert(
        nodes.begin(),
        std::make_shared<CountingCallTypedExpr>(
            nodes.front(), &numLocalHashes));
  }

  // Hash every node from the root down, as compiling the tree does.
  for (const auto& node : nodes) {
    node->hash();
  }

  EXPECT_EQ(numLocalHashes, kDepth);
}

// Threads hashing the same tree at once all get the same hash.
TEST_F(TypedExprHashConsistencyTest, concurrentHash) {
  constexpr int kNumThreads{8};
  const auto expected = makePlusChain(1'000)->hash();
  const auto chain = makePlusChain(1'000);

  std::atomic<bool> start{false};
  std::vector<size_t> hashes(kNumThreads);
  std::vector<std::thread> threads;
  threads.reserve(kNumThreads);
  for (int i = 0; i < kNumThreads; ++i) {
    threads.emplace_back([&, i] {
      while (!start.load()) {
      }
      hashes[i] = chain->hash();
    });
  }
  start = true;
  for (auto& thread : threads) {
    thread.join();
  }

  EXPECT_THAT(hashes, testing::Each(expected));
}

// Test lambda expressions
TEST_F(TypedExprHashConsistencyTest, lambdaExpressions) {
  auto signature = ROW({"x"}, {INTEGER()});
  auto body = makeFieldExpr(INTEGER(), "x");
  auto lambda1 = std::make_shared<LambdaTypedExpr>(signature, body);
  auto lambda2 = std::make_shared<LambdaTypedExpr>(signature, body);

  EXPECT_EQ(lambda1->hash(), lambda2->hash());
  EXPECT_EQ(lambda1->hash(), lambda1->hash());
}

// Test concat expressions
TEST_F(TypedExprHashConsistencyTest, concatExpressions) {
  auto expr1 = std::make_shared<ConcatTypedExpr>(
      std::vector<std::string>{"a", "b"},
      std::vector<TypedExprPtr>{
          makeFieldExpr(INTEGER(), "x"), makeFieldExpr(VARCHAR(), "y")});
  auto expr2 = std::make_shared<ConcatTypedExpr>(
      std::vector<std::string>{"a", "b"},
      std::vector<TypedExprPtr>{
          makeFieldExpr(INTEGER(), "x"), makeFieldExpr(VARCHAR(), "y")});

  EXPECT_EQ(expr1->hash(), expr2->hash());
  EXPECT_EQ(expr1->hash(), expr1->hash());
}

} // namespace facebook::velox::core::test
