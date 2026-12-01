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

#include <folly/io/IOBuf.h>
#include <gtest/gtest.h>
#include <string>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/common/memory/Memory.h"
#include "velox/vector/VectorStream.h"

namespace facebook::velox::test {

class MockVectorSerde : public VectorSerde {
 public:
  MockVectorSerde() : VectorSerde("Presto") {}

  void estimateSerializedSize(
      const BaseVector* /*vector*/,
      const folly::Range<const IndexRange*>& ranges,
      vector_size_t** sizes) override {}

  std::unique_ptr<IterativeVectorSerializer> createIterativeSerializer(
      RowTypePtr type,
      int32_t numRows,
      StreamArena* streamArena,
      const Options* options = nullptr) override {
    return nullptr;
  };

  void deserialize(
      ByteInputStream* source,
      velox::memory::MemoryPool* pool,
      RowTypePtr type,
      RowVectorPtr* result,
      const Options* options = nullptr) override {}
};

TEST(VectorStreamTest, serdeRegistration) {
  deregisterVectorSerde();

  // Nothing registered yet.
  EXPECT_FALSE(isRegisteredVectorSerde());
  EXPECT_THROW(getVectorSerde(), VeloxRuntimeError);

  // Register a mock serde.
  registerVectorSerde(std::make_unique<MockVectorSerde>());

  EXPECT_TRUE(isRegisteredVectorSerde());
  auto serde = getVectorSerde();
  EXPECT_NE(serde, nullptr);
  EXPECT_NE(dynamic_cast<MockVectorSerde*>(serde), nullptr);

  // Can't double register.
  EXPECT_THROW(
      registerVectorSerde(std::make_unique<MockVectorSerde>()),
      VeloxRuntimeError);

  deregisterVectorSerde();
  EXPECT_FALSE(isRegisteredVectorSerde());
}

TEST(VectorStreamTest, namedSerdeRegistration) {
  const std::string kind = "Presto";

  // Nothing registered yet.
  deregisterNamedVectorSerde(kind);
  EXPECT_FALSE(isRegisteredNamedVectorSerde(kind));
  VELOX_ASSERT_THROW(
      getNamedVectorSerde(kind),
      "Named vector serde 'Presto' is not registered.");

  // Register a mock serde.
  registerNamedVectorSerde(kind, std::make_unique<MockVectorSerde>());

  auto serde = getNamedVectorSerde(kind);
  EXPECT_NE(serde, nullptr);
  EXPECT_NE(dynamic_cast<MockVectorSerde*>(serde), nullptr);

  const std::string otherKind = "UnsafeRow";
  EXPECT_FALSE(isRegisteredNamedVectorSerde(otherKind));
  VELOX_ASSERT_THROW(
      getNamedVectorSerde(otherKind),
      "Named vector serde 'UnsafeRow' is not registered.");

  // Can't double register.
  VELOX_ASSERT_THROW(
      registerNamedVectorSerde(kind, std::make_unique<MockVectorSerde>()),
      "Vector serde 'Presto' is already registered.");

  // Register another one.
  EXPECT_FALSE(isRegisteredNamedVectorSerde(otherKind));
  EXPECT_THROW(getNamedVectorSerde(otherKind), VeloxRuntimeError);
  registerNamedVectorSerde(otherKind, std::make_unique<MockVectorSerde>());
  EXPECT_TRUE(isRegisteredNamedVectorSerde(otherKind));

  deregisterNamedVectorSerde(otherKind);
  EXPECT_FALSE(isRegisteredNamedVectorSerde(otherKind));
}

TEST(VectorStreamTest, serdeFactoryRegistration) {
  constexpr std::string_view kSerdeName{"CustomSerde"};
  deregisterVectorSerdeFactory(kSerdeName);

  EXPECT_FALSE(isRegisteredVectorSerdeFactory(kSerdeName));
  VELOX_ASSERT_THROW(
      createVectorSerde(kSerdeName),
      "Vector serde factory is not registered: CustomSerde");
  VELOX_ASSERT_THROW(
      registerVectorSerdeFactory(kSerdeName, nullptr),
      "Vector serde factory must not be null: CustomSerde");

  registerVectorSerdeFactory(
      kSerdeName, [] { return std::make_unique<MockVectorSerde>(); });
  EXPECT_TRUE(isRegisteredVectorSerdeFactory(kSerdeName));

  auto firstSerde = createVectorSerde(kSerdeName);
  auto secondSerde = createVectorSerde(kSerdeName);
  ASSERT_NE(firstSerde, nullptr);
  ASSERT_NE(secondSerde, nullptr);
  EXPECT_NE(firstSerde.get(), secondSerde.get());
  EXPECT_EQ(firstSerde->kind(), "Presto");

  VELOX_ASSERT_THROW(
      registerVectorSerdeFactory(
          kSerdeName, [] { return std::make_unique<MockVectorSerde>(); }),
      "Vector serde factory is already registered: CustomSerde");

  deregisterVectorSerdeFactory(kSerdeName);
  EXPECT_FALSE(isRegisteredVectorSerdeFactory(kSerdeName));
  VELOX_ASSERT_THROW(
      createVectorSerde(kSerdeName),
      "Vector serde factory is not registered: CustomSerde");
}

TEST(VectorStreamTest, ioBufDeserialize) {
  memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
  auto pool = memory::memoryManager()->addLeafPool();
  auto rowType = ROW("c0", BIGINT());

  auto ioBuf = folly::IOBuf::copyBuffer("hello ");
  ioBuf->prependChain(folly::IOBuf::copyBuffer("world"));

  // Default IOBuf overload adapts chained IOBufs into a ByteInputStream.
  {
    class StreamRecordingSerde : public MockVectorSerde {
     public:
      void deserialize(
          ByteInputStream* source,
          velox::memory::MemoryPool* outputPool,
          RowTypePtr type,
          RowVectorPtr* result,
          const Options* /*options*/) override {
        recordedBytes.resize(source->remainingSize());
        source->readBytes(
            reinterpret_cast<uint8_t*>(recordedBytes.data()),
            static_cast<int32_t>(recordedBytes.size()));
        *result = BaseVector::create<RowVector>(type, 0, outputPool);
      }

      std::string recordedBytes;
    };

    StreamRecordingSerde serde;
    auto output = IOBufToRowVector(*ioBuf, rowType, *pool, &serde);
    ASSERT_NE(output, nullptr);
    EXPECT_EQ(output->size(), 0);
    EXPECT_EQ(serde.recordedBytes, "hello world");
  }

  // Subclasses overriding deserialize(const folly::IOBuf&, ...) receive the
  // IOBuf directly without invoking the ByteInputStream overload.
  {
    class DirectIOBufSerde : public MockVectorSerde {
     public:
      void deserialize(
          ByteInputStream* /*source*/,
          velox::memory::MemoryPool* /*outputPool*/,
          RowTypePtr /*type*/,
          RowVectorPtr* /*result*/,
          const Options* /*options*/) override {
        VELOX_FAIL("ByteInputStream overload must not be called.");
      }

      void deserialize(
          const folly::IOBuf& source,
          velox::memory::MemoryPool* outputPool,
          RowTypePtr type,
          RowVectorPtr* result,
          const Options* /*options*/) override {
        sawChainedInput = source.isChained();
        totalBytes = source.computeChainDataLength();
        *result = BaseVector::create<RowVector>(type, 0, outputPool);
      }

      bool sawChainedInput{false};
      size_t totalBytes{0};
    };

    DirectIOBufSerde serde;
    auto output = IOBufToRowVector(*ioBuf, rowType, *pool, &serde);
    ASSERT_NE(output, nullptr);
    EXPECT_TRUE(serde.sawChainedInput);
    EXPECT_EQ(serde.totalBytes, 11);
  }
}
} // namespace facebook::velox::test
