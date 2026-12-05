/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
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

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <fmt/core.h>
#include "velox/common/Casts.h"
#include "velox/common/memory/Memory.h"
#include "velox/dwio/nimble/common/Buffer.h"
#include "velox/dwio/nimble/common/NimbleException.h"
#include "velox/dwio/nimble/common/Varint.h"
#include "velox/dwio/nimble/common/Vector.h"
#include "velox/dwio/nimble/common/tests/GTestUtils.h"
#include "velox/dwio/nimble/encodings/NullableEncoding.h"
#include "velox/dwio/nimble/encodings/SharedDictionaryEncoding.h"
#include "velox/dwio/nimble/encodings/TrivialEncoding.h"
#include "velox/dwio/nimble/encodings/common/EncodingFactory.h"
#include "velox/dwio/nimble/encodings/common/EncodingLayout.h"
#include "velox/dwio/nimble/encodings/common/EncodingPrefix.h"
#include "velox/dwio/nimble/encodings/common/EncodingPrimitives.h"
#include "velox/dwio/nimble/encodings/selection/EncodingSelectionPolicy.h"
#include "velox/dwio/nimble/encodings/selection/EncodingSizeEstimation.h"
#include "velox/dwio/nimble/encodings/tests/SharedDictionaryEncodingTestUtils.h"
#include "velox/dwio/nimble/encodings/views/EncodingViewFactory.h"
#include "velox/dwio/nimble/writer/SharedDictionaryWriter.h"

namespace facebook::nimble {
namespace {

class SharedDictionaryEncodingTest : public ::testing::Test {
 protected:
  static void SetUpTestCase() {
    velox::memory::MemoryManager::testingSetInstance({});
  }

  void SetUp() final {
    rootPool_ = velox::memory::memoryManager()->addRootPool(
        "SharedDictionaryEncodingTest");
    pool_ = rootPool_->addLeafChild("SharedDictionaryEncodingTestLeaf");
    buffer_ = std::make_unique<Buffer>(*pool_);
  }

  std::unique_ptr<Encoding> createEncoding(std::string_view encoded) {
    return createEncoding(encoded, Encoding::Options{});
  }

  std::unique_ptr<Encoding> createEncoding(
      std::string_view encoded,
      const Encoding::Options& options) {
    return EncodingFactory{options}.create(
        *pool_, encoded, stringBufferFactory());
  }

  std::function<void*(uint32_t)> stringBufferFactory() {
    return [&](uint32_t totalLength) {
      auto& buffer = stringBuffers_.emplace_back(
          velox::AlignedBuffer::allocate<char>(totalLength, pool_.get()));
      return buffer->asMutable<void>();
    };
  }

  std::vector<int32_t> materialize(std::string_view encoded) {
    return materialize(encoded, Encoding::Options{});
  }

  std::vector<int32_t> materialize(
      std::string_view encoded,
      const Encoding::Options& options) {
    auto encoding = createEncoding(encoded, options);
    Vector<int32_t> output{pool_.get(), encoding->rowCount()};
    encoding->materialize(encoding->rowCount(), output.data());
    return {output.begin(), output.end()};
  }

  std::string encodeShared(
      const std::vector<uint32_t>& indices,
      const Encoding::Options& options = {}) {
    // Every row is in the dictionary, so the encoding stores none of the
    // values.
    const std::vector<int32_t> values(indices.size());
    const auto encoded = SharedDictionaryEncoding<int32_t>::encode(
        createSharedDictionaryPolicy<int32_t>(),
        SharedDictionaryEncodingInput{.indices = indices},
        values,
        *buffer_,
        options);
    return std::string{encoded};
  }

  static std::vector<int32_t> sequentialAlphabet(uint32_t size) {
    std::vector<int32_t> values;
    values.reserve(size);
    for (uint32_t i{0}; i < size; ++i) {
      values.push_back(static_cast<int32_t>(i));
    }
    return values;
  }

  std::string_view dictionaryAlphabet(std::string_view encoded) const {
    const char* pos = encoded.data() +
        EncodingPrefix::prefixSize(encoded, /*useVarint=*/false);
    const uint32_t alphabetBytes = encoding::readUint32(pos);
    return {pos, alphabetBytes};
  }

  std::string_view dictionaryIndices(std::string_view encoded) const {
    const char* pos = encoded.data() +
        EncodingPrefix::prefixSize(encoded, /*useVarint=*/false);
    const uint32_t alphabetBytes = encoding::readUint32(pos);
    pos += alphabetBytes;
    return {pos, static_cast<size_t>(encoded.data() + encoded.size() - pos)};
  }

  std::string_view sharedDictionaryIndices(std::string_view encoded) const {
    auto body = encoded.substr(
        EncodingPrefix::prefixSize(encoded, /*useVarint=*/false));
    return encoding::readLengthPrefixedBytes(body);
  }

  static std::unique_ptr<EncodingSelectionPolicyBase> createNestedPolicy(
      DataType dataType) {
    const auto encodingType = dataType == DataType::Uint32
        ? EncodingType::FixedBitWidth
        : EncodingType::Trivial;
    ManualEncodingSelectionPolicyFactory factory{
        {{encodingType, 1.0}}, std::nullopt};
    return factory.createPolicy(dataType);
  }

  // The policy of a SharedDictionary value stream of T. Its children select
  // FixedBitWidth, or Trivial where FixedBitWidth does not apply.
  template <typename T>
  static std::unique_ptr<EncodingSelectionPolicy<T>>
  createSharedDictionaryPolicy() {
    ManualEncodingSelectionPolicyFactory factory{
        {{EncodingType::FixedBitWidth, 1.0}}, std::nullopt};
    return velox::checkedPointerCast<EncodingSelectionPolicy<T>>(
        factory.createPolicy(TypeTraits<T>::dataType));
  }

  std::shared_ptr<velox::memory::MemoryPool> rootPool_;
  std::shared_ptr<velox::memory::MemoryPool> pool_;
  std::unique_ptr<Buffer> buffer_;
  std::vector<velox::BufferPtr> stringBuffers_;
};

template <typename T>
EncodingType selectEncoding(
    EncodingSelectionPolicy<T>& policy,
    std::span<const T> values) {
  using PhysicalType = TypeTraits<T>::physicalType;
  static_assert(sizeof(T) == sizeof(PhysicalType));
  const auto physicalValues = std::span<const PhysicalType>{
      reinterpret_cast<const PhysicalType*>(values.data()), values.size()};
  return policy
      .select(
          physicalValues,
          Statistics<PhysicalType>::create(physicalValues),
          Encoding::Options{})
      .encodingType;
}

template <typename T>
std::unique_ptr<EncodingSelectionPolicy<T>> typedPolicy(
    std::unique_ptr<EncodingSelectionPolicyBase> policy) {
  return std::unique_ptr<EncodingSelectionPolicy<T>>(
      static_cast<EncodingSelectionPolicy<T>*>(policy.release()));
}

template <typename T>
std::span<const T> valueSpan(const std::vector<T>& values) {
  return {values.data(), values.size()};
}

using TestSharedDictionaryWriter = TypedSharedDictionaryWriter<int32_t>;
using EncodingReadFactors = std::vector<std::pair<EncodingType, float>>;

EncodingReadFactors dictionaryValueEncoding() {
  return {{EncodingType::Dictionary, 1.0}};
}

EncodingReadFactors trivialPreferredValueEncoding() {
  return {{EncodingType::Trivial, 0.01}, {EncodingType::Dictionary, 1000.0}};
}

EncodingSelectionPolicyCreator testEncodingSelectionPolicyCreator(
    EncodingReadFactors valueEncodingReadFactors = dictionaryValueEncoding()) {
  return
      [valueEncodingReadFactors = std::move(valueEncodingReadFactors)](
          DataType dataType) -> std::unique_ptr<EncodingSelectionPolicyBase> {
        EncodingReadFactors encodingReadFactors;
        switch (dataType) {
          case DataType::Int32:
            encodingReadFactors = valueEncodingReadFactors;
            break;
          case DataType::Uint32:
            encodingReadFactors = {{EncodingType::FixedBitWidth, 1.0}};
            break;
          case DataType::Undefined:
          case DataType::Int8:
          case DataType::Uint8:
          case DataType::Int16:
          case DataType::Uint16:
          case DataType::Int64:
          case DataType::Uint64:
          case DataType::Float:
          case DataType::Double:
          case DataType::Bool:
          case DataType::String:
            encodingReadFactors = {{EncodingType::Trivial, 1.0}};
            break;
        }
        ManualEncodingSelectionPolicyFactory factory{
            std::move(encodingReadFactors), std::nullopt};
        return factory.createPolicy(dataType);
      };
}

class TestDictionaryResolver final : public ExternalDictionaryResolver {
 public:
  TestDictionaryResolver(
      uint32_t dictionaryId,
      std::span<const int32_t> values,
      velox::memory::MemoryPool* pool)
      : dictionaryId_{dictionaryId},
        alphabet_{test::createSharedDictionaryAlphabet<int32_t>(
            values,
            std::span<const EncodingType>{},
            pool)} {}

  std::shared_ptr<const SharedDictionaryAlphabet> resolve(
      uint32_t dictionaryId,
      DataType dataType) const final {
    if (dictionaryId != dictionaryId_ || dataType != DataType::Int32) {
      return nullptr;
    }
    return alphabet_;
  }

  std::shared_ptr<const SharedDictionaryAlphabet> alphabet() const {
    return alphabet_;
  }

 private:
  const uint32_t dictionaryId_;
  const std::shared_ptr<const SharedDictionaryAlphabet> alphabet_;
};

struct GeneratedEncodingBatch {
  bool nullable{};
  std::vector<int32_t> values;
  std::unique_ptr<bool[]> notNulls;
  size_t rowCount{};
  std::vector<int32_t> expected;
  std::string encoded;

  std::span<const bool> notNullsSpan() const {
    return {notNulls.get(), rowCount};
  }
};

std::vector<int32_t> sharedDictionaryValueUniverse() {
  constexpr int32_t kValueCount{256};
  std::vector<int32_t> values;
  values.reserve(kValueCount);
  for (int32_t i{0}; i < kValueCount; ++i) {
    values.push_back(i * 13 - 57);
  }
  return values;
}

int32_t randomValue(std::mt19937& rng, std::span<const int32_t> valueUniverse) {
  std::uniform_int_distribution<size_t> valueIndex{0, valueUniverse.size() - 1};
  return valueUniverse[valueIndex(rng)];
}

GeneratedEncodingBatch generateBatch(
    std::mt19937& rng,
    std::span<const int32_t> valueUniverse,
    bool requireNonNullValue) {
  GeneratedEncodingBatch batch;
  std::uniform_int_distribution<size_t> rowCount{1, 64};
  batch.rowCount = rowCount(rng);
  batch.nullable = std::uniform_int_distribution<int>{0, 2}(rng) != 0;
  batch.expected.reserve(batch.rowCount);

  if (!batch.nullable) {
    batch.values.reserve(batch.rowCount);
    for (size_t i{0}; i < batch.rowCount; ++i) {
      const auto value = randomValue(rng, valueUniverse);
      batch.values.push_back(value);
      batch.expected.push_back(value);
    }
    return batch;
  }

  batch.notNulls = std::make_unique<bool[]>(batch.rowCount);
  const bool allNull = !requireNonNullValue &&
      std::uniform_int_distribution<int>{0, 5}(rng) == 0;
  for (size_t i{0}; i < batch.rowCount; ++i) {
    const bool forcedNonNull = requireNonNullValue && i == 0;
    const bool randomlyNonNull =
        std::uniform_int_distribution<int>{0, 3}(rng) != 0;
    const bool notNull = !allNull && (forcedNonNull || randomlyNonNull);
    batch.notNulls[i] = notNull;
    if (notNull) {
      const auto value = randomValue(rng, valueUniverse);
      batch.values.push_back(value);
      batch.expected.push_back(value);
      continue;
    }
    batch.expected.push_back(0);
  }
  return batch;
}

TestSharedDictionaryWriter::Options writerOptions(
    SharedDictionaryScope scope,
    uint32_t dictionaryId,
    std::shared_ptr<const ExternalDictionaryResolver> resolver = nullptr,
    EncodingReadFactors valueEncodingReadFactors = dictionaryValueEncoding()) {
  return TestSharedDictionaryWriter::Options{
      .scope = scope,
      .dictionaryId = dictionaryId,
      .useExternalAlphabet = false,
      .alphabetEncodings = {},
      .encodingSelectionPolicyCreator = testEncodingSelectionPolicyCreator(
          std::move(valueEncodingReadFactors)),
      .encodingOptions = Encoding::Options{},
      .resolver = std::move(resolver)};
}

class SharedDictionaryWriterPolicyEncodingTest
    : public SharedDictionaryEncodingTest,
      public ::testing::WithParamInterface<SharedDictionaryScope> {
 protected:
  static constexpr uint32_t kDictionaryId{7};

  TestSharedDictionaryWriter createWriter(
      std::span<const int32_t> externalAlphabetValues,
      EncodingReadFactors valueEncodingReadFactors =
          dictionaryValueEncoding()) {
    auto resolver = GetParam() == SharedDictionaryScope::External
        ? std::make_shared<TestDictionaryResolver>(
              kDictionaryId, externalAlphabetValues, pool_.get())
        : nullptr;
    externalResolver_ = resolver;
    return TestSharedDictionaryWriter{
        pool_.get(),
        writerOptions(
            GetParam(),
            kDictionaryId,
            std::move(resolver),
            std::move(valueEncodingReadFactors))};
  }

  void encodeBatch(
      TestSharedDictionaryWriter& writer,
      size_t stripeIndex,
      GeneratedEncodingBatch& batch) {
    if (batch.nullable) {
      batch.encoded = std::string{EncodingFactory::encodeNullable<int32_t>(
          writer.createEncodingPolicy(stripeIndex),
          batch.values,
          batch.notNullsSpan(),
          *buffer_,
          Encoding::Options{})};
      return;
    }
    batch.encoded = std::string{EncodingFactory::encode<int32_t>(
        writer.createEncodingPolicy(stripeIndex),
        batch.values,
        *buffer_,
        Encoding::Options{})};
  }

  void expectRoundTrip(
      const GeneratedEncodingBatch& batch,
      const Encoding::Options& options) {
    EXPECT_EQ(materialize(batch.encoded, options), batch.expected);
  }

  Encoding::Options decodingOptions(TestSharedDictionaryWriter& writer) {
    Encoding::Options options;
    if (GetParam() == SharedDictionaryScope::External) {
      NIMBLE_CHECK_NOT_NULL(externalResolver_);
      options.sharedDictionaryAlphabet = externalResolver_->alphabet();
      return options;
    }

    const auto alphabet = writer.encodeAlphabet(*buffer_);
    NIMBLE_CHECK(alphabet.has_value(), "Expected shared dictionary alphabet.");
    auto encodedAlphabetOwner =
        std::make_shared<const std::string>(alphabet->content.front());
    const std::string_view encodedAlphabet{*encodedAlphabetOwner};
    options.sharedDictionaryAlphabet = SharedDictionaryAlphabet::create(
        encodedAlphabet, std::move(encodedAlphabetOwner), pool_.get());
    return options;
  }

 private:
  std::shared_ptr<TestDictionaryResolver> externalResolver_;
};

TEST(SharedDictionaryScopeTest, scopeName) {
  struct Case {
    SharedDictionaryScope scope;
    uint8_t wireValue;
    std::string_view name;
  };

  const std::vector<Case> cases{
      {SharedDictionaryScope::Stripe, 0, "Stripe"},
      {SharedDictionaryScope::File, 2, "File"},
      {SharedDictionaryScope::External, 3, "External"},
  };

  for (const auto& testCase : cases) {
    SCOPED_TRACE(
        fmt::format(
            "scope={} value={}",
            static_cast<int>(testCase.scope),
            static_cast<int>(testCase.wireValue)));
    EXPECT_EQ(SharedDictionaryScopeName::toName(testCase.scope), testCase.name);
    EXPECT_EQ(
        SharedDictionaryScopeName::toSharedDictionaryScope(testCase.name),
        testCase.scope);
    EXPECT_EQ(fmt::format("{}", testCase.scope), testCase.name);
    EXPECT_EQ(toSharedDictionaryScope(testCase.wireValue), testCase.scope);
  }
}

TEST(SharedDictionaryScopeTest, scopeNameError) {
  EXPECT_FALSE(
      SharedDictionaryScopeName::tryToSharedDictionaryScope("Unknown"));

  for (const auto value : {uint8_t{1}, uint8_t{4}, uint8_t{255}}) {
    SCOPED_TRACE(fmt::format("value={}", static_cast<int>(value)));
    NIMBLE_ASSERT_THROW(
        toSharedDictionaryScope(value),
        fmt::format(
            "Unsupported shared dictionary scope {}.",
            static_cast<int>(value)));
  }
}

TEST_F(SharedDictionaryEncodingTest, alphabetBasic) {
  const std::vector<int32_t> values{10, 20, 30};
  const std::vector<EncodingType> candidateEncodings{
      EncodingType::FixedBitWidth};
  const auto encoded = SharedDictionaryAlphabet::encode<int32_t>(
      values, candidateEncodings, *buffer_);
  auto encodedAlphabetOwner = std::make_shared<const std::string>(encoded);
  const std::string_view encodedAlphabet{*encodedAlphabetOwner};
  const auto alphabet = SharedDictionaryAlphabet::create(
      encodedAlphabet, std::move(encodedAlphabetOwner), pool_.get());

  EXPECT_EQ(alphabet->dataType(), DataType::Int32);
  EXPECT_EQ(alphabet->entryCount(), values.size());
  EXPECT_EQ(alphabet->encodingType(), EncodingType::FixedBitWidth);
  EXPECT_EQ(alphabet->physicalValueAt<int32_t>(1), 20);

  const std::vector<uint32_t> indices{2, 0, 1};
  std::vector<TypeTraits<int32_t>::physicalType> materialized(indices.size());
  alphabet->materialize<int32_t>(indices, materialized.data());

  const std::vector<TypeTraits<int32_t>::physicalType> expected{30, 10, 20};
  EXPECT_EQ(materialized, expected);
}

TEST_F(
    SharedDictionaryEncodingTest,
    encodeRejectsSharedDictionarySelectionWithoutIndices) {
  const std::vector<int32_t> values{10, 20, 30};

  NIMBLE_ASSERT_THROW(
      EncodingFactory::encode<int32_t>(
          std::make_unique<detail::FixedEncodingSelectionPolicy<int32_t>>(
              EncodingType::SharedDictionary),
          values,
          *buffer_,
          Encoding::Options{}),
      "SharedDictionary encoding requires writer-provided dictionary indices.");
}

TEST_P(
    SharedDictionaryWriterPolicyEncodingTest,
    factoryEncodesSelectionWithWriterPolicy) {
  const std::vector<int32_t> values{30, 10, 20, 30};
  const std::vector<int32_t> alphabetValues{30, 10, 20};
  const std::vector<uint32_t> indices{0, 1, 2, 0};
  auto writer = createWriter(alphabetValues);

  const auto encoded = EncodingFactory::encode<int32_t>(
      writer.createEncodingPolicy(/*stripeIndex=*/0),
      values,
      *buffer_,
      Encoding::Options{});

  EXPECT_EQ(
      EncodingPrefix::encodingType(encoded), EncodingType::SharedDictionary);
  EXPECT_EQ(EncodingPrefix::dataType(encoded), DataType::Int32);
  EXPECT_EQ(
      EncodingPrefix::readRowCount(encoded, /*useVarint=*/false),
      values.size());

  const auto encodedIndices = sharedDictionaryIndices(encoded);
  auto indicesEncoding = createEncoding(encodedIndices);
  EXPECT_EQ(indicesEncoding->encodingType(), EncodingType::FixedBitWidth);
  EXPECT_EQ(indicesEncoding->dataType(), DataType::Uint32);

  Vector<uint32_t> materializedIndices{pool_.get(), indices.size()};
  indicesEncoding->materialize(
      static_cast<uint32_t>(indices.size()), materializedIndices.data());
  EXPECT_EQ(
      std::vector<uint32_t>(
          materializedIndices.begin(), materializedIndices.end()),
      indices);

  EXPECT_TRUE(writer.usesDictionary());
  EXPECT_TRUE(writer.hasUsedDictionary());
  EXPECT_EQ(materialize(encoded, decodingOptions(writer)), values);
}

TEST_P(
    SharedDictionaryWriterPolicyEncodingTest,
    factoryEncodesNullableSelectionWithWriterPolicy) {
  const std::vector<int32_t> values{30, 10, 20};
  const std::vector<int32_t> alphabetValues{30, 10, 20};
  const std::array<bool, 4> notNulls{true, false, true, true};
  auto writer = createWriter(alphabetValues);

  const auto encoded = EncodingFactory::encodeNullable<int32_t>(
      writer.createEncodingPolicy(/*stripeIndex=*/0),
      values,
      notNulls,
      *buffer_,
      Encoding::Options{});

  EXPECT_EQ(EncodingPrefix::encodingType(encoded), EncodingType::Nullable);
  EXPECT_EQ(EncodingPrefix::dataType(encoded), DataType::Int32);
  EXPECT_EQ(
      EncodingPrefix::readRowCount(encoded, /*useVarint=*/false),
      notNulls.size());

  auto options = decodingOptions(writer);
  auto encoding = createEncoding(encoded, options);
  const auto* nullableEncoding =
      dynamic_cast<const NullableEncoding<int32_t>*>(encoding.get());
  ASSERT_NE(nullableEncoding, nullptr);
  ASSERT_NE(nullableEncoding->nonNulls(), nullptr);
  EXPECT_EQ(
      nullableEncoding->nonNulls()->encodingType(),
      EncodingType::SharedDictionary);

  Vector<int32_t> output{pool_.get(), notNulls.size()};
  encoding->materialize(notNulls.size(), output.data());

  const std::vector<int32_t> expected{30, 0, 10, 20};
  EXPECT_EQ(std::vector<int32_t>(output.begin(), output.end()), expected);
}

TEST_P(
    SharedDictionaryWriterPolicyEncodingTest,
    factoryEncodesAllNullNullableWithWriterPolicy) {
  const std::array<int32_t, 1> alphabetValues{0};
  const std::array<int32_t, 0> values{};
  const std::array<bool, 3> notNulls{false, false, false};
  auto writer = createWriter(alphabetValues);

  const auto encoded = EncodingFactory::encodeNullable<int32_t>(
      writer.createEncodingPolicy(/*stripeIndex=*/0),
      values,
      notNulls,
      *buffer_,
      Encoding::Options{});

  EXPECT_EQ(EncodingPrefix::encodingType(encoded), EncodingType::Nullable);
  EXPECT_FALSE(writer.usesDictionary());
  EXPECT_FALSE(writer.hasUsedDictionary());
  if (GetParam() != SharedDictionaryScope::External) {
    EXPECT_FALSE(writer.encodeAlphabet(*buffer_).has_value());
  } else {
    NIMBLE_ASSERT_THROW(
        writer.encodeAlphabet(*buffer_),
        "External shared dictionary 7 cannot encode an alphabet; its resolver "
        "owns the alphabet.");
  }

  auto encoding = createEncoding(encoded);
  const auto* nullableEncoding =
      dynamic_cast<const NullableEncoding<int32_t>*>(encoding.get());
  ASSERT_NE(nullableEncoding, nullptr);
  ASSERT_NE(nullableEncoding->nonNulls(), nullptr);
  EXPECT_NE(
      nullableEncoding->nonNulls()->encodingType(),
      EncodingType::SharedDictionary);
  EXPECT_EQ(nullableEncoding->nonNulls()->rowCount(), 0);
}

TEST_P(
    SharedDictionaryWriterPolicyEncodingTest,
    generatedBatchesAcrossStripesRoundTrip) {
  constexpr uint32_t kSeed{0x9E3779B9};
  std::mt19937 rng{
      kSeed + static_cast<uint32_t>(static_cast<uint8_t>(GetParam()))};
  const auto valueUniverse = sharedDictionaryValueUniverse();
  auto writer = createWriter(valueUniverse);
  std::vector<GeneratedEncodingBatch> pendingBatches;

  SCOPED_TRACE(
      fmt::format(
          "scope={}, seed={}",
          SharedDictionaryScopeName::toName(GetParam()),
          kSeed));

  for (size_t stripeIndex{0}; stripeIndex < 12; ++stripeIndex) {
    SCOPED_TRACE(fmt::format("stripe={}", stripeIndex));
    std::uniform_int_distribution<size_t> batchCount{1, 3};
    const auto batchesInStripe = batchCount(rng);

    for (size_t batchIndex{0}; batchIndex < batchesInStripe; ++batchIndex) {
      SCOPED_TRACE(fmt::format("batch={}", batchIndex));
      auto batch = generateBatch(
          rng,
          valueUniverse,
          /*requireNonNullValue=*/batchIndex == 0);
      encodeBatch(writer, stripeIndex, batch);
      pendingBatches.push_back(std::move(batch));
    }

    if (GetParam() == SharedDictionaryScope::Stripe) {
      const auto options = decodingOptions(writer);
      for (const auto& batch : pendingBatches) {
        expectRoundTrip(batch, options);
      }
      pendingBatches.clear();
    }
  }

  if (GetParam() != SharedDictionaryScope::Stripe) {
    const auto options = decodingOptions(writer);
    for (const auto& batch : pendingBatches) {
      expectRoundTrip(batch, options);
    }
  }
}

TEST_F(
    SharedDictionaryEncodingTest,
    factoryEncodesRegularNullableWhenStripePolicyDoesNotSelectDictionary) {
  auto writer = TestSharedDictionaryWriter{
      pool_.get(),
      writerOptions(
          SharedDictionaryScope::Stripe,
          /*dictionaryId=*/7,
          nullptr,
          trivialPreferredValueEncoding())};
  const std::vector<int32_t> values{1, 2, 3, 4, 5};
  const std::array<bool, 6> notNulls{true, true, false, true, true, true};

  const auto encoded = EncodingFactory::encodeNullable<int32_t>(
      writer.createEncodingPolicy(/*stripeIndex=*/0),
      values,
      notNulls,
      *buffer_,
      Encoding::Options{});

  EXPECT_EQ(EncodingPrefix::encodingType(encoded), EncodingType::Nullable);
  EXPECT_FALSE(writer.usesDictionary());
  EXPECT_FALSE(writer.hasUsedDictionary());
  EXPECT_FALSE(writer.encodeAlphabet(*buffer_).has_value());

  auto encoding = createEncoding(encoded);
  const auto* nullableEncoding =
      dynamic_cast<const NullableEncoding<int32_t>*>(encoding.get());
  ASSERT_NE(nullableEncoding, nullptr);
  ASSERT_NE(nullableEncoding->nonNulls(), nullptr);
  EXPECT_NE(
      nullableEncoding->nonNulls()->encodingType(),
      EncodingType::SharedDictionary);

  Vector<int32_t> output{pool_.get(), notNulls.size()};
  encoding->materialize(notNulls.size(), output.data());
  const std::vector<int32_t> expected{1, 2, 0, 3, 4, 5};
  EXPECT_EQ(std::vector<int32_t>(output.begin(), output.end()), expected);
}

INSTANTIATE_TEST_SUITE_P(
    Scopes,
    SharedDictionaryWriterPolicyEncodingTest,
    ::testing::Values(
        SharedDictionaryScope::Stripe,
        SharedDictionaryScope::File,
        SharedDictionaryScope::External),
    [](const ::testing::TestParamInfo<SharedDictionaryScope>& testInfo) {
      return std::string{SharedDictionaryScopeName::toName(testInfo.param)};
    });

TEST_F(SharedDictionaryEncodingTest, alphabetOwnerKeepsViewBytesAlive) {
  std::shared_ptr<const SharedDictionaryAlphabet> alphabet;
  {
    Buffer buffer{*pool_};
    const std::vector<int32_t> values{10, 20, 30};
    const auto encoded = SharedDictionaryAlphabet::encode<int32_t>(
        values, std::array{EncodingType::FixedBitWidth}, buffer);
    auto encodedAlphabetOwner = std::make_shared<const std::string>(encoded);
    const std::string_view encodedAlphabet{*encodedAlphabetOwner};
    alphabet = SharedDictionaryAlphabet::create(
        encodedAlphabet, std::move(encodedAlphabetOwner), pool_.get());
  }

  ASSERT_NE(alphabet, nullptr);
  const auto poolBytesAfterCreate = pool_->usedBytes();
  EXPECT_EQ(alphabet->entryCount(), 3);
  EXPECT_EQ(alphabet->physicalValueAt<int32_t>(2), 30);
  EXPECT_EQ(pool_->usedBytes(), poolBytesAfterCreate);
}

TEST_F(SharedDictionaryEncodingTest, retainsEncodedAlphabetOwner) {
  const std::vector<int32_t> values{10, 20, 30};
  auto encodedAlphabetOwner = std::make_shared<const std::string>(
      SharedDictionaryAlphabet::encode<int32_t>(
          values, std::array{EncodingType::FixedBitWidth}, *buffer_));
  const auto expectedEncodedAlphabet = *encodedAlphabetOwner;
  std::weak_ptr<const std::string> weakOwner = encodedAlphabetOwner;

  auto alphabet = SharedDictionaryAlphabet::create(
      *encodedAlphabetOwner, encodedAlphabetOwner, pool_.get());
  encodedAlphabetOwner.reset();

  EXPECT_FALSE(weakOwner.expired());
  EXPECT_EQ(std::string{alphabet->encodedAlphabet()}, expectedEncodedAlphabet);
  EXPECT_EQ(alphabet->physicalValueAt<int32_t>(1), 20);
  alphabet.reset();
  EXPECT_TRUE(weakOwner.expired());
}

TEST_F(SharedDictionaryEncodingTest, alphabetSelectsEncodingFromCandidates) {
  const std::vector<int32_t> values{10, 20, 30};

  // An empty candidate list falls back to default encoding selection, which
  // still round-trips every entry.
  const auto defaultAlphabet = test::createSharedDictionaryAlphabet<int32_t>(
      values, /*candidateEncodings=*/{}, pool_.get());
  EXPECT_EQ(defaultAlphabet->entryCount(), values.size());
  EXPECT_EQ(defaultAlphabet->physicalValueAt<int32_t>(2), 30);

  // Several candidates are weighed against each other, so the winner has to be
  // one of them.
  const std::vector<EncodingType> candidateEncodings{
      EncodingType::Trivial, EncodingType::FixedBitWidth};
  const auto alphabet = test::createSharedDictionaryAlphabet<int32_t>(
      values, candidateEncodings, pool_.get());
  EXPECT_NE(
      std::find(
          candidateEncodings.begin(),
          candidateEncodings.end(),
          alphabet->encodingType()),
      candidateEncodings.end());
  EXPECT_EQ(alphabet->physicalValueAt<int32_t>(0), 10);
}

TEST_F(
    SharedDictionaryEncodingTest,
    preservedDictionaryEncodingSelectionPolicyPinsNestedEncodings) {
  detail::PreservedDictionaryEncodingSelectionPolicy<int32_t> policy{
      EncodingType::Varint, EncodingType::FixedBitWidth};

  const std::vector<int32_t> alphabetValues{10, 20, 30};
  EXPECT_EQ(
      selectEncoding(policy, valueSpan(alphabetValues)),
      EncodingType::Dictionary);

  auto alphabetPolicy = typedPolicy<int32_t>(policy.create<int32_t>(
      EncodingType::Dictionary, EncodingIdentifiers::Dictionary::Alphabet));
  EXPECT_EQ(
      selectEncoding(*alphabetPolicy, valueSpan(alphabetValues)),
      EncodingType::Varint);

  const std::vector<uint32_t> indices{0, 1, 0, 2};
  auto indicesPolicy = typedPolicy<uint32_t>(policy.create<uint32_t>(
      EncodingType::Dictionary, EncodingIdentifiers::Dictionary::Indices));
  EXPECT_EQ(
      selectEncoding(*indicesPolicy, valueSpan(indices)),
      EncodingType::FixedBitWidth);

  detail::PreservedDictionaryEncodingSelectionPolicy<int32_t> unpinnedPolicy;
  for (const auto nestedEncodingIdentifier :
       {EncodingIdentifiers::Dictionary::Alphabet,
        EncodingIdentifiers::Dictionary::Indices}) {
    SCOPED_TRACE(fmt::format("nested={}", nestedEncodingIdentifier));
    auto fallbackPolicy = unpinnedPolicy.create<uint32_t>(
        EncodingType::Dictionary, nestedEncodingIdentifier);
    const auto* manualPolicy =
        dynamic_cast<ManualEncodingSelectionPolicy<uint32_t>*>(
            fallbackPolicy.get());
    ASSERT_NE(manualPolicy, nullptr);

    const auto& readFactors = manualPolicy->candidateEncodingReadFactors();
    const auto hasEncoding = [&](EncodingType encodingType) {
      return std::find_if(
                 readFactors.begin(),
                 readFactors.end(),
                 [encodingType](const auto& entry) {
                   return entry.first == encodingType;
                 }) != readFactors.end();
    };
    EXPECT_FALSE(hasEncoding(EncodingType::Dictionary));
    EXPECT_TRUE(hasEncoding(EncodingType::Trivial));
  }
}

TEST_F(SharedDictionaryEncodingTest, alphabetEstimateUsesSelectionEstimate) {
  const std::vector<int32_t> values{10, 20, 30};
  using PhysicalType = TypeTraits<int32_t>::physicalType;
  const auto physicalValues = std::span<const PhysicalType>{
      reinterpret_cast<const PhysicalType*>(values.data()), values.size()};
  const auto statistics = Statistics<PhysicalType>::create(physicalValues);
  const Encoding::Options options;
  ManualEncodingSelectionPolicy<int32_t> policy{
      {{EncodingType::FixedBitWidth, 1.0f}}, std::nullopt, std::nullopt};

  const auto estimate = SharedDictionaryAlphabet::estimateSize<int32_t>(
      values, std::array{EncodingType::FixedBitWidth}, options);
  const auto expectedEstimate =
      detail::EncodingSizeEstimation<int32_t>::estimateSize(
          policy,
          EncodingType::FixedBitWidth,
          physicalValues,
          statistics,
          options);

  ASSERT_TRUE(expectedEstimate.has_value());
  EXPECT_EQ(estimate, expectedEstimate.value());
}

TEST_F(
    SharedDictionaryEncodingTest,
    alphabetEstimateUsesSizeModelWhenSelectionHasNoEstimate) {
  const std::vector<int32_t> values{10, 20, 30};
  using PhysicalType = TypeTraits<int32_t>::physicalType;
  const auto physicalValues = std::span<const PhysicalType>{
      reinterpret_cast<const PhysicalType*>(values.data()), values.size()};
  const auto statistics = Statistics<PhysicalType>::create(physicalValues);
  const Encoding::Options options;
  ManualEncodingSelectionPolicy<int32_t> policy{
      {{EncodingType::Trivial, 1.0f}}, std::nullopt, std::nullopt};

  const auto estimate = SharedDictionaryAlphabet::estimateSize<int32_t>(
      values, std::array{EncodingType::ALP}, options);
  const auto expectedEstimate =
      detail::EncodingSizeEstimation<int32_t>::estimateSize(
          policy, EncodingType::Trivial, physicalValues, statistics, options);

  ASSERT_TRUE(expectedEstimate.has_value());
  EXPECT_EQ(estimate, expectedEstimate.value());
}

TEST_F(
    SharedDictionaryEncodingTest,
    alphabetCandidatesDoNotRestrictNestedStreams) {
  // Forcing Trivial for a string alphabet restricts the alphabet itself. Its
  // lengths stream, nearly all 8, still picks a compact encoding instead of
  // being left with no candidates and falling back to Trivial.
  std::vector<std::string> strings;
  strings.reserve(1'000);
  for (int i = 0; i < 999; ++i) {
    strings.push_back(fmt::format("s{:07}", i));
  }
  strings.emplace_back("s12345678");
  const std::vector<std::string_view> values{strings.begin(), strings.end()};

  const auto encoded = SharedDictionaryAlphabet::encode<std::string_view>(
      values, std::array{EncodingType::Trivial}, *buffer_);

  const auto layout = EncodingLayoutCapture::capture(encoded, {});
  ASSERT_EQ(layout.encodingType(), EncodingType::Trivial);
  const auto& lengths = layout.child(EncodingIdentifiers::Trivial::Lengths);
  ASSERT_TRUE(lengths.has_value());
  EXPECT_NE(lengths->encodingType(), EncodingType::Trivial);
}

TEST_F(SharedDictionaryEncodingTest, alphabetDefaultSkipsRepetitionEncodings) {
  // Long runs would make RLE or MainlyConstant the smallest encoding if they
  // were candidates. A real alphabet holds no repeats; repeats here expose
  // which encodings the default alphabet policy considers.
  std::vector<int32_t> values(2'000, 7);
  std::fill(values.begin() + 1'000, values.end(), 8);

  const auto encoded = SharedDictionaryAlphabet::encode<int32_t>(
      values, std::span<const EncodingType>{}, *buffer_);

  EXPECT_THAT(
      EncodingLayoutCapture::capture(encoded, {}).encodingType(),
      ::testing::Not(
          ::testing::AnyOf(
              EncodingType::Dictionary,
              EncodingType::MainlyConstant,
              EncodingType::RLE)));
}

TEST_F(
    SharedDictionaryEncodingTest,
    alphabetDefaultKeepsRepetitionEncodingsForStringLengths) {
  // Distinct strings can still share a length, so the lengths stream nested
  // under a Trivial string alphabet keeps every default candidate.
  std::vector<std::string> strings;
  strings.reserve(1'000);
  for (int i = 0; i < 999; ++i) {
    strings.push_back(fmt::format("s{:07}", i));
  }
  strings.emplace_back("s12345678");
  const std::vector<std::string_view> values{strings.begin(), strings.end()};

  const auto encoded = SharedDictionaryAlphabet::encode<std::string_view>(
      values, std::span<const EncodingType>{}, *buffer_);

  const auto layout = EncodingLayoutCapture::capture(encoded, {});
  ASSERT_EQ(layout.encodingType(), EncodingType::Trivial);
  const auto& lengths = layout.child(EncodingIdentifiers::Trivial::Lengths);
  ASSERT_TRUE(lengths.has_value());
  EXPECT_THAT(
      lengths->encodingType(),
      ::testing::AnyOf(EncodingType::MainlyConstant, EncodingType::RLE));
}

TEST_F(SharedDictionaryEncodingTest, alphabetRoundTripsWithAndWithoutView) {
  struct TestCase {
    std::string testName;
    EncodingType encodingType;
  };

  const std::vector<TestCase> testCases{
      {"view", EncodingType::FixedBitWidth},
      {"decoded entries", EncodingType::Varint},
  };

  const std::vector<int32_t> values{10, 20, 30};
  const std::vector<uint32_t> indices{2, 0, 1};
  const std::vector<TypeTraits<int32_t>::physicalType> expected{30, 10, 20};

  for (const auto& testCase : testCases) {
    SCOPED_TRACE(testCase.testName);
    const auto alphabet = test::createSharedDictionaryAlphabet<int32_t>(
        values, std::array{testCase.encodingType}, pool_.get());
    EXPECT_EQ(alphabet->encodingType(), testCase.encodingType);
    EXPECT_EQ(alphabet->entryCount(), values.size());
    EXPECT_EQ(alphabet->physicalValueAt<int32_t>(1), 20);

    std::vector<TypeTraits<int32_t>::physicalType> materialized(indices.size());
    alphabet->materialize<int32_t>(indices, materialized.data());
    EXPECT_EQ(materialized, expected);

    Vector<int32_t> materializedAll{pool_.get()};
    alphabet->materializeAll<int32_t>(materializedAll);
    const std::vector<int32_t> expectedAll{10, 20, 30};
    EXPECT_EQ(
        std::vector<int32_t>(materializedAll.begin(), materializedAll.end()),
        expectedAll);
  }
}

DEBUG_ONLY_TEST_F(
    SharedDictionaryEncodingTest,
    alphabetRejectsOutOfRangeBatchIndicesWithAndWithoutView) {
  struct TestCase {
    std::string testName;
    EncodingType encodingType;
  };

  const std::vector<TestCase> testCases{
      {"view", EncodingType::FixedBitWidth},
      {"decoded entries", EncodingType::Varint},
  };
  const std::vector<int32_t> values{10, 20, 30};
  const std::vector<uint32_t> indices{0, static_cast<uint32_t>(values.size())};

  for (const auto& testCase : testCases) {
    SCOPED_TRACE(testCase.testName);
    const auto alphabet = test::createSharedDictionaryAlphabet<int32_t>(
        values, std::array{testCase.encodingType}, pool_.get());
    std::vector<TypeTraits<int32_t>::physicalType> output(indices.size());

    NIMBLE_ASSERT_THROW(
        alphabet->materialize<int32_t>(indices, output.data()),
        "Shared dictionary index exceeds alphabet size.");
  }
}

TEST_F(
    SharedDictionaryEncodingTest,
    alphabetMaterializesBlockBitPackingIndexedRuns) {
  const auto values = sequentialAlphabet(/*size=*/2'051);
  const auto alphabet = test::createSharedDictionaryAlphabet<int32_t>(
      values, std::array{EncodingType::BlockBitPacking}, pool_.get());
  EXPECT_EQ(alphabet->encodingType(), EncodingType::BlockBitPacking);

  const std::vector<uint32_t> indices{
      3, 3, 4, 5, 1'023, 1'024, 1'025, 2'050, 1};
  std::vector<TypeTraits<int32_t>::physicalType> materialized(indices.size());
  alphabet->materialize<int32_t>(indices, materialized.data());

  const std::vector<TypeTraits<int32_t>::physicalType> expected{
      3, 3, 4, 5, 1'023, 1'024, 1'025, 2'050, 1};
  EXPECT_EQ(materialized, expected);
}

TEST_F(SharedDictionaryEncodingTest, materializeAllIntegerTypes) {
  auto verify = [this]<typename T>() {
    SCOPED_TRACE(fmt::format("dataType={}", TypeTraits<T>::dataType));
    std::vector<T> values;
    if constexpr (std::is_signed_v<T>) {
      values = {
          std::numeric_limits<T>::lowest(),
          static_cast<T>(-1),
          std::numeric_limits<T>::max()};
    } else {
      values = {0, 1, std::numeric_limits<T>::max()};
    }
    const std::string encoded{SharedDictionaryAlphabet::encode<T>(
        values, std::array{EncodingType::Trivial}, *buffer_)};
    auto encodedAlphabetOwner = std::make_shared<const std::string>(encoded);
    const std::string_view encodedAlphabet{*encodedAlphabetOwner};
    const auto alphabet = SharedDictionaryAlphabet::create(
        encodedAlphabet, std::move(encodedAlphabetOwner), pool_.get());

    Vector<T> materialized{pool_.get()};
    alphabet->materializeAll<T>(materialized);
    EXPECT_EQ(std::vector<T>(materialized.begin(), materialized.end()), values);
  };

  verify.operator()<int8_t>();
  verify.operator()<uint8_t>();
  verify.operator()<int16_t>();
  verify.operator()<uint16_t>();
  verify.operator()<int32_t>();
  verify.operator()<uint32_t>();
  verify.operator()<int64_t>();
  verify.operator()<uint64_t>();
}

TEST_F(SharedDictionaryEncodingTest, publicApiMaterializesAndSkipsRows) {
  const std::vector<uint32_t> indices{2, 0, 3, 1, 2};
  const auto encoded = encodeShared(indices);

  const std::vector<int32_t> alphabetValues{10, 20, 30, 40};
  Encoding::Options options;
  options.sharedDictionaryAlphabet =
      test::createSharedDictionaryAlphabet<int32_t>(
          alphabetValues, std::span<const EncodingType>{}, pool_.get());

  auto encoding = createEncoding(encoded, options);
  const auto rowCount = static_cast<uint32_t>(indices.size());
  EXPECT_EQ(encoding->encodingType(), EncodingType::SharedDictionary);
  EXPECT_EQ(encoding->dataType(), DataType::Int32);
  EXPECT_EQ(encoding->rowCount(), rowCount);
  EXPECT_EQ(encoding->dictionarySize(), 4);

  Vector<int32_t> values{pool_.get(), rowCount};
  encoding->materialize(rowCount, values.data());
  const std::vector<int32_t> expected{30, 10, 40, 20, 30};
  EXPECT_EQ(std::vector<int32_t>(values.begin(), values.end()), expected);

  encoding->reset();
  encoding->skip(2);
  Vector<int32_t> suffix{pool_.get(), 2};
  encoding->materialize(2, suffix.data());
  const std::vector<int32_t> expectedSuffix{40, 20};
  EXPECT_EQ(std::vector<int32_t>(suffix.begin(), suffix.end()), expectedSuffix);
}

// The policy of a SharedDictionary value stream that records the children an
// encoding creates through createImpl(). The tests predetermine the encoding,
// so select() is never called.
class RecordingEncodingSelectionPolicy final
    : public EncodingSelectionPolicy<int32_t> {
 public:
  explicit RecordingEncodingSelectionPolicy(
      std::vector<std::pair<NestedEncodingIdentifier, DataType>>& children)
      : children_{children} {}

  EncodingSelectionResult select(
      std::span<const uint32_t> /*values*/,
      const Statistics<uint32_t>& /*statistics*/,
      const Encoding::Options& /*options*/) final {
    NIMBLE_UNREACHABLE("The test predetermines the encoding.");
  }

  EncodingSelectionResult selectNullable(
      std::span<const uint32_t> /*values*/,
      std::span<const bool> /*nulls*/,
      const Statistics<uint32_t>& /*statistics*/,
      const Encoding::Options& /*options*/) final {
    NIMBLE_UNREACHABLE("The test predetermines the encoding.");
  }

 protected:
  std::unique_ptr<EncodingSelectionPolicyBase> createImpl(
      EncodingType /*parentEncodingType*/,
      NestedEncodingIdentifier nestedEncodingIdentifier,
      DataType nestedDataType) final {
    children_.emplace_back(nestedEncodingIdentifier, nestedDataType);
    ManualEncodingSelectionPolicyFactory factory{
        {{EncodingType::Trivial, 1.0}}, std::nullopt};
    return factory.createPolicy(nestedDataType);
  }

 private:
  std::vector<std::pair<NestedEncodingIdentifier, DataType>>& children_;
};

TEST_F(SharedDictionaryEncodingTest, encodePassesChildIdentifiers) {
  std::vector<std::pair<NestedEncodingIdentifier, DataType>> children;

  {
    SCOPED_TRACE("no misses");
    const std::vector<int32_t> values{40, 7, 40};
    const std::vector<uint32_t> indices{1, 0, 1};
    SharedDictionaryEncoding<int32_t>::encode(
        std::make_unique<RecordingEncodingSelectionPolicy>(children),
        SharedDictionaryEncodingInput{.indices = indices},
        values,
        *buffer_);
    EXPECT_THAT(
        children,
        testing::ElementsAre(
            std::pair{
                EncodingIdentifiers::SharedDictionary::Indices,
                DataType::Uint32}));
  }

  {
    SCOPED_TRACE("with misses");
    children.clear();
    const std::vector<int32_t> values{40, 5, 7};
    const std::vector<uint32_t> indices{1, 0};
    const std::array<bool, 3> inDictionary{true, false, true};
    SharedDictionaryEncoding<int32_t>::encode(
        std::make_unique<RecordingEncodingSelectionPolicy>(children),
        SharedDictionaryEncodingInput{
            .indices = indices, .inDictionary = inDictionary},
        values,
        *buffer_);
    EXPECT_THAT(
        children,
        testing::ElementsAre(
            std::pair{
                EncodingIdentifiers::SharedDictionary::Indices,
                DataType::Uint32},
            std::pair{
                EncodingIdentifiers::SharedDictionary::InDictionary,
                DataType::Bool},
            std::pair{
                EncodingIdentifiers::SharedDictionary::Exceptions,
                DataType::Uint32}));
  }
}

TEST_F(SharedDictionaryEncodingTest, encodingRejectsInvalidAlphabet) {
  const auto encoded = encodeShared({0});

  {
    SCOPED_TRACE("missing alphabet");
    NIMBLE_ASSERT_THROW(
        createEncoding(encoded),
        "Shared dictionary encoding requires an alphabet.");
  }

  {
    SCOPED_TRACE("alphabet type mismatch");
    const std::vector<int64_t> alphabetValues{10, 20};
    Encoding::Options options;
    options.sharedDictionaryAlphabet =
        test::createSharedDictionaryAlphabet<int64_t>(
            alphabetValues, std::span<const EncodingType>{}, pool_.get());

    NIMBLE_ASSERT_THROW(
        createEncoding(encoded, options),
        "Shared dictionary alphabet has unexpected type.");
  }
}

TEST_F(SharedDictionaryEncodingTest, viewReadsRowsThroughAlphabet) {
  const std::vector<uint32_t> indices{2, 0, 3, 1, 2, 2, 0};
  const std::string encoded{encodeShared(indices)};
  const std::vector<int32_t> alphabetValues{10, 20, 30, 40};
  Encoding::Options options;
  options.sharedDictionaryAlphabet =
      test::createSharedDictionaryAlphabet<int32_t>(
          alphabetValues, std::span<const EncodingType>{}, pool_.get());

  for (const auto cacheEncodingView : {false, true}) {
    SCOPED_TRACE(fmt::format("cacheEncodingView={}", cacheEncodingView));
    options.cacheEncodingView = cacheEncodingView;
    const auto view =
        detail::createTypedEncodingView<int32_t>(encoded, pool_.get(), options);
    EXPECT_EQ(view->encodingType(), EncodingType::SharedDictionary);
    EXPECT_EQ(view->dataType(), DataType::Int32);
    ASSERT_EQ(view->rowCount(), indices.size());
    EXPECT_EQ(view->readAt(2), 40);

    std::vector<int32_t> rows(indices.size());
    view->read(
        /*offset=*/0, static_cast<uint32_t>(indices.size()), rows.data());
    EXPECT_THAT(rows, testing::ElementsAre(30, 10, 40, 20, 30, 30, 10));

    const std::vector<uint32_t> selectedRows{6, 1, 1, 3};
    std::vector<int32_t> selected(selectedRows.size());
    view->readAt(selectedRows, selected.data());
    EXPECT_THAT(selected, testing::ElementsAre(10, 10, 10, 20));

    const std::array<RowRange, 2> ranges{{{1, 3}, {5, 7}}};
    std::vector<int32_t> rangeRows(4);
    EXPECT_EQ(
        view->read(
            ranges,
            /*setNull=*/{},
            /*addStringBuffer=*/nullptr,
            rangeRows.data()),
        4);
    EXPECT_THAT(rangeRows, testing::ElementsAre(10, 40, 30, 10));
  }
}

TEST_F(SharedDictionaryEncodingTest, viewReadsStringRows) {
  const std::vector<uint32_t> indices{3, 1, 1, 0, 2};
  // Every row is in the dictionary, so the encoding stores none of the values.
  const std::vector<std::string_view> values(indices.size());
  const std::string encoded{SharedDictionaryEncoding<std::string_view>::encode(
      createSharedDictionaryPolicy<std::string_view>(),
      SharedDictionaryEncodingInput{.indices = indices},
      values,
      *buffer_)};
  const std::vector<std::string_view> alphabetValues{
      "apple", "banana", "", "cherry"};
  Encoding::Options options;
  options.sharedDictionaryAlphabet =
      test::createSharedDictionaryAlphabet<std::string_view>(
          alphabetValues, std::array{EncodingType::Trivial}, pool_.get());

  for (const auto cacheEncodingView : {false, true}) {
    SCOPED_TRACE(fmt::format("cacheEncodingView={}", cacheEncodingView));
    options.cacheEncodingView = cacheEncodingView;
    const auto view = detail::createTypedEncodingView<std::string_view>(
        encoded, pool_.get(), options);
    EXPECT_EQ(view->readAt(0), "cherry");

    std::vector<std::string_view> rows(indices.size());
    view->read(
        /*offset=*/0, static_cast<uint32_t>(indices.size()), rows.data());
    EXPECT_THAT(
        rows, testing::ElementsAre("cherry", "banana", "banana", "apple", ""));

    const std::vector<uint32_t> selectedRows{4, 0};
    std::vector<std::string_view> selected(selectedRows.size());
    view->readAt(selectedRows, selected.data());
    EXPECT_THAT(selected, testing::ElementsAre("", "cherry"));
  }
}

// Returns whether every non-empty string of 'values' lies in one of 'buffers'.
bool liesIn(
    std::span<const std::string_view> values,
    std::span<const velox::BufferPtr> buffers) {
  return std::all_of(values.begin(), values.end(), [&](std::string_view value) {
    return value.empty() ||
        std::any_of(
               buffers.begin(),
               buffers.end(),
               [&](const velox::BufferPtr& buffer) {
                 const auto* begin = buffer->as<char>();
                 return value.data() >= begin &&
                     value.data() + value.size() <= begin + buffer->size();
               });
  });
}

TEST_F(SharedDictionaryEncodingTest, viewPassesBuffersOfAlphabetStrings) {
  struct TestParam {
    std::string testName;
    EncodingType alphabetEncodingType;

    std::string debugString() const {
      return fmt::format("{}, {}", testName, alphabetEncodingType);
    }
  };
  const std::vector<TestParam> testSettings{
      {"view over the encoded alphabet", EncodingType::Trivial},
      {"view decoding the alphabet", EncodingType::Fsst},
      {"entries decoded up front", EncodingType::Prefix},
  };

  // Prefix encoding expects sorted entries.
  const std::vector<std::string_view> alphabetValues{
      "",
      "apple pie with cream",
      "apple sauce with cinnamon",
      "banana bread with walnuts",
  };
  const std::vector<uint32_t> indices{3, 1, 1, 0, 2};
  // Every row is in the dictionary, so the encoding stores none of the values.
  const std::vector<std::string_view> values(indices.size());
  const std::string encoded{SharedDictionaryEncoding<std::string_view>::encode(
      createSharedDictionaryPolicy<std::string_view>(),
      SharedDictionaryEncodingInput{.indices = indices},
      values,
      *buffer_)};
  const std::vector<std::string_view> expectedRows{
      "banana bread with walnuts",
      "apple pie with cream",
      "apple pie with cream",
      "",
      "apple sauce with cinnamon",
  };
  const std::vector<uint32_t> selectedRows{4, 0, 3};
  const std::vector<std::string_view> expectedSelected{
      "apple sauce with cinnamon", "banana bread with walnuts", ""};

  // Encodes the alphabet with 'encodingType'. The policy of
  // SharedDictionaryAlphabet::encode() does not select Prefix, so a Prefix
  // alphabet replays its layout instead.
  const auto encodeAlphabet = [&](EncodingType encodingType, Buffer& buffer) {
    if (encodingType == EncodingType::Prefix) {
      return EncodingFactory::encode<std::string_view>(
          std::make_unique<ReplayedEncodingSelectionPolicy<std::string_view>>(
              EncodingLayout{encodingType, {}, CompressionType::Uncompressed},
              CompressionOptions{},
              createNestedPolicy),
          alphabetValues,
          buffer);
    }

    // Keeps FSST, which does not shrink these few strings.
    return SharedDictionaryAlphabet::encode<std::string_view>(
        alphabetValues,
        std::array{encodingType},
        buffer,
        {.fsstCompressionTargetRatio = 10.0});
  };

  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    Buffer alphabetBuffer{*pool_};
    auto alphabetOwner = std::make_shared<const std::string>(
        encodeAlphabet(testData.alphabetEncodingType, alphabetBuffer));
    const std::string_view encodedAlphabet{*alphabetOwner};
    auto alphabet = SharedDictionaryAlphabet::create(
        encodedAlphabet, std::move(alphabetOwner), pool_.get());
    ASSERT_EQ(alphabet->encodingType(), testData.alphabetEncodingType);
    Encoding::Options options;
    options.sharedDictionaryAlphabet = alphabet;
    auto view = detail::createTypedEncodingView<std::string_view>(
        encoded, pool_.get(), options);

    const std::array<RowRange, 1> ranges{{{0, 5}}};
    std::vector<std::string_view> rows(expectedRows.size());
    std::vector<velox::BufferPtr> rangeBuffers;
    EXPECT_EQ(
        view->read(
            ranges,
            /*setNull=*/{},
            [&](velox::BufferPtr buffer) {
              rangeBuffers.push_back(std::move(buffer));
            },
            rows.data()),
        5);
    std::vector<std::string_view> selected(selectedRows.size());
    std::vector<velox::BufferPtr> indexBuffers;
    EXPECT_EQ(
        view->read(
            std::span<const uint32_t>{selectedRows},
            /*setNull=*/{},
            [&](velox::BufferPtr buffer) {
              indexBuffers.push_back(std::move(buffer));
            },
            selected.data()),
        3);
    EXPECT_THAT(rows, testing::ElementsAreArray(expectedRows));
    EXPECT_THAT(selected, testing::ElementsAreArray(expectedSelected));
    EXPECT_TRUE(liesIn(rows, rangeBuffers));
    EXPECT_TRUE(liesIn(selected, indexBuffers));

    // The reads pass buffers that the alphabet keeps, such as its decoded
    // chunk, so both pass the same buffers instead of a copy each.
    EXPECT_FALSE(rangeBuffers.empty());
    EXPECT_EQ(indexBuffers, rangeBuffers);
    if (testData.alphabetEncodingType == EncodingType::Trivial) {
      // The strings of a Trivial alphabet point into the encoded alphabet.
      ASSERT_EQ(rangeBuffers.size(), 1);
      EXPECT_EQ(rangeBuffers[0]->as<char>(), encodedAlphabet.data());
      EXPECT_EQ(rangeBuffers[0]->size(), encodedAlphabet.size());
    }

    // The passed buffers keep the strings alive without the view and the
    // alphabet.
    view.reset();
    options.sharedDictionaryAlphabet.reset();
    alphabet.reset();
    EXPECT_THAT(rows, testing::ElementsAreArray(expectedRows));
    EXPECT_THAT(selected, testing::ElementsAreArray(expectedSelected));
  }
}

TEST_F(SharedDictionaryEncodingTest, viewReadsNullableRows) {
  // Rows 1 and 3 are null, and the shared dictionary encodes the other rows.
  const std::string values{encodeShared({2, 0, 1})};
  const std::array<bool, 5> nonNulls{true, false, true, false, true};
  const ManualEncodingSelectionPolicyFactory nullsPolicyFactory{
      {{EncodingType::Trivial, 1.0}}, std::nullopt};
  const std::string nulls{EncodingFactory::encode<bool>(
      typedPolicy<bool>(nullsPolicyFactory.createPolicy(DataType::Bool)),
      nonNulls,
      *buffer_)};
  const std::string encoded{NullableEncoding<int32_t>::encodeNullable(
      static_cast<uint32_t>(nonNulls.size()), values, nulls, *buffer_)};
  const std::vector<int32_t> alphabetValues{10, 20, 30, 40};
  Encoding::Options options;
  options.sharedDictionaryAlphabet =
      test::createSharedDictionaryAlphabet<int32_t>(
          alphabetValues, std::span<const EncodingType>{}, pool_.get());

  const auto view = createEncodingView(encoded, pool_.get(), options);
  std::vector<int32_t> rows(nonNulls.size());
  std::vector<uint32_t> nullRows;
  const std::array<RowRange, 1> ranges{{{0, 5}}};
  EXPECT_EQ(
      view->read(
          ranges,
          [&](uint32_t row) { nullRows.push_back(row); },
          /*addStringBuffer=*/nullptr,
          rows.data()),
      3);
  EXPECT_THAT(nullRows, testing::ElementsAre(1, 3));
  // The values of null rows are undefined.
  EXPECT_THAT(rows, testing::ElementsAre(30, testing::_, 10, testing::_, 20));
}

TEST_F(SharedDictionaryEncodingTest, viewRejectsInvalidAlphabet) {
  const std::string encoded{encodeShared({0})};

  {
    SCOPED_TRACE("missing alphabet");
    NIMBLE_ASSERT_USER_THROW(
        createEncodingView(encoded, pool_.get(), Encoding::Options{}),
        "Shared dictionary encoding requires an alphabet.");
  }

  {
    SCOPED_TRACE("alphabet type mismatch");
    const std::vector<int64_t> alphabetValues{10, 20};
    Encoding::Options options;
    options.sharedDictionaryAlphabet =
        test::createSharedDictionaryAlphabet<int64_t>(
            alphabetValues, std::span<const EncodingType>{}, pool_.get());
    NIMBLE_ASSERT_USER_THROW(
        createEncodingView(encoded, pool_.get(), options),
        "Shared dictionary alphabet has unexpected type.");
  }
}

TEST_F(SharedDictionaryEncodingTest, viewRejectsFloatingPointData) {
  // Shared dictionaries hold integral and string values only, so no writer
  // produces a floating-point stream. Relabel an integer stream to get one.
  std::string encoded{encodeShared({0})};
  encoded[1] = static_cast<char>(DataType::Float);
  const std::vector<int32_t> alphabetValues{10};
  Encoding::Options options;
  options.sharedDictionaryAlphabet =
      test::createSharedDictionaryAlphabet<int32_t>(
          alphabetValues, std::span<const EncodingType>{}, pool_.get());

  NIMBLE_ASSERT_USER_THROW(
      createEncodingView(encoded, pool_.get(), options),
      "SharedDictionary encoding only supports integral and string data");
}

TEST_F(SharedDictionaryEncodingTest, sliceConvertsToLocalDictionary) {
  struct Scenario {
    std::string_view name;
    std::vector<uint32_t> sourceIndices;
    uint32_t offset;
    uint32_t length;
    std::vector<int32_t> alphabetValues;
    // Encodings the shared alphabet may use. The sliced local dictionary must
    // reuse the encoding selected for the source alphabet.
    std::vector<EncodingType> alphabetEncodingCandidates;
    // Shared alphabet entries the slice is expected to pull into its local
    // dictionary, in local index order.
    std::vector<uint32_t> expectedLocalAlphabetIndices;
    std::vector<int32_t> expected;
  };

  const std::vector<Scenario> scenarios{
      {
          "denseSharedIndexRange",
          {2, 1, 2, 3, 1, 4},
          /*offset=*/0,
          /*length=*/6,
          {100, 200, 300, 400, 500, 600},
          {EncodingType::Trivial},
          {1, 2, 3, 4},
          {300, 200, 300, 400, 200, 500},
      },
      {
          "fixedBitWidthAlphabet",
          {0, 1, 0, 2, 3, 1},
          /*offset=*/0,
          /*length=*/4,
          {100, 200, 300, 400, 500, 600},
          {EncodingType::FixedBitWidth},
          {0, 1, 2},
          {100, 200, 100, 300},
      },
      {
          "defaultSelectedAlphabetEncoding",
          {0, 1, 0, 2, 3, 1},
          /*offset=*/0,
          /*length=*/4,
          {100, 200, 300, 400, 500, 600},
          {},
          {0, 1, 2},
          {100, 200, 100, 300},
      },
      {
          "sparseSharedIndexRange",
          {1000, 1, 1000, 500},
          /*offset=*/0,
          /*length=*/4,
          sequentialAlphabet(/*size=*/1001),
          {EncodingType::Trivial},
          {1, 500, 1000},
          {1000, 1, 1000, 500},
      },
  };

  for (const auto& testCase : scenarios) {
    SCOPED_TRACE(testCase.name);
    const auto encoded = encodeShared(testCase.sourceIndices);

    Encoding::Options options;
    options.sharedDictionaryAlphabet =
        test::createSharedDictionaryAlphabet<int32_t>(
            testCase.alphabetValues,
            testCase.alphabetEncodingCandidates,
            pool_.get());

    const auto sliced = EncodingFactory::slice(
        encoded, testCase.offset, testCase.length, *buffer_, options);
    EXPECT_NE(sliced.data(), encoded.data());
    EXPECT_EQ(EncodingPrefix::encodingType(sliced), EncodingType::Dictionary);
    EXPECT_EQ(EncodingPrefix::dataType(sliced), DataType::Int32);
    EXPECT_EQ(
        EncodingPrefix::readRowCount(sliced, /*useVarint=*/false),
        testCase.length);
    EXPECT_EQ(materialize(sliced), testCase.expected);

    const auto alphabet = dictionaryAlphabet(sliced);
    const auto localIndices = dictionaryIndices(sliced);
    std::vector<int32_t> expectedLocalAlphabet;
    expectedLocalAlphabet.reserve(testCase.expectedLocalAlphabetIndices.size());
    for (const auto index : testCase.expectedLocalAlphabetIndices) {
      expectedLocalAlphabet.push_back(testCase.alphabetValues[index]);
    }
    EXPECT_EQ(materialize(alphabet), expectedLocalAlphabet);
    EXPECT_EQ(
        EncodingPrefix::readRowCount(alphabet, /*useVarint=*/false),
        static_cast<uint32_t>(expectedLocalAlphabet.size()));
    // The slice reuses whatever encoding the shared alphabet was stored with.
    EXPECT_EQ(
        EncodingPrefix::encodingType(alphabet),
        options.sharedDictionaryAlphabet->encodingType());
    EXPECT_EQ(
        EncodingPrefix::encodingType(localIndices),
        EncodingType::FixedBitWidth);
  }
}

TEST_F(SharedDictionaryEncodingTest, sliceConvertsToConstantEncoding) {
  const std::vector<uint32_t> indices{0, 0, 0, 1};
  const auto encoded = encodeShared(indices);

  const std::vector<int32_t> alphabetValues{100, 200, 300};
  Encoding::Options options;
  options.sharedDictionaryAlphabet =
      test::createSharedDictionaryAlphabet<int32_t>(
          alphabetValues, std::span<const EncodingType>{}, pool_.get());

  const auto sliced = EncodingFactory::slice(
      encoded, /*offset=*/0, /*length=*/3, *buffer_, options);
  EXPECT_EQ(EncodingPrefix::encodingType(sliced), EncodingType::Constant);
  EXPECT_EQ(EncodingPrefix::readRowCount(sliced, /*useVarint=*/false), 3);

  const std::vector<int32_t> expected{100, 100, 100};
  EXPECT_EQ(materialize(sliced), expected);
}

TEST_F(SharedDictionaryEncodingTest, capturesIndicesLayout) {
  const std::vector<uint32_t> indices{0, 1};
  const auto encoded = encodeShared(indices);

  const auto layout =
      EncodingLayoutCapture::capture(encoded, Encoding::Options{});

  EXPECT_EQ(layout.encodingType(), EncodingType::SharedDictionary);
  EXPECT_EQ(layout.childrenCount(), 1);
}

// Builds the alphabet over 'entries' and the options to decode against it.
template <typename T>
Encoding::Options exceptionsOptions(
    const std::vector<T>& entries,
    velox::memory::MemoryPool* pool) {
  return {
      .sharedDictionaryAlphabet = test::createSharedDictionaryAlphabet<T>(
          entries, /*candidateEncodings=*/{}, pool)};
}

// The children of a SharedDictionary encoding with a fixed-size prefix.
struct Children {
  std::string_view indices;
  std::string_view inDictionary;
  std::string_view exceptions;
};

Children splitChildren(std::string_view encoded) {
  auto body = encoded.substr(EncodingPrefix::kFixedPrefixSize);
  Children children;
  children.indices = encoding::readLengthPrefixedBytes(body);
  children.inDictionary = encoding::readLengthPrefixedBytes(body);
  children.exceptions = body;
  return children;
}

// Decodes every row of the numeric encoding 'encoded'.
template <typename T>
std::vector<T> decodeChild(
    std::string_view encoded,
    velox::memory::MemoryPool* pool) {
  auto encoding = EncodingFactory{}.create(
      *pool, encoded, [](uint32_t) -> void* { return nullptr; });
  Vector<T> output{pool, encoding->rowCount()};
  encoding->materialize(encoding->rowCount(), output.data());
  return {output.begin(), output.end()};
}

// Decodes every row of the Bool encoding 'encoded', as 0 and 1.
std::vector<int> decodeFlags(
    std::string_view encoded,
    velox::memory::MemoryPool* pool) {
  auto encoding = EncodingFactory{}.create(
      *pool, encoded, [](uint32_t) -> void* { return nullptr; });
  Vector<bool> flags{pool, encoding->rowCount()};
  encoding->materialize(encoding->rowCount(), flags.data());
  return {flags.begin(), flags.end()};
}

// Encodes 'values' with the Trivial encoding.
template <typename T>
std::string encodeTrivial(std::span<const T> values, Buffer& buffer) {
  ManualEncodingSelectionPolicyFactory factory{
      {{EncodingType::Trivial, 1.0}}, std::nullopt};
  return std::string{EncodingFactory::encode<T>(
      typedPolicy<T>(factory.createPolicy(TypeTraits<T>::dataType)),
      values,
      buffer,
      Encoding::Options{})};
}

// Assembles a SharedDictionary encoding of 'rowCount' Int32 rows from its
// encoded children, so tests can make the children disagree.
std::string assembleChildren(
    uint32_t rowCount,
    std::string_view indices,
    std::string_view inDictionary,
    std::string_view exceptions) {
  std::string encoded(
      EncodingPrefix::kFixedPrefixSize +
          varint::varintSize(static_cast<uint32_t>(indices.size())) +
          indices.size() +
          varint::varintSize(static_cast<uint32_t>(inDictionary.size())) +
          inDictionary.size() + exceptions.size(),
      '\0');
  char* pos = encoded.data();
  EncodingPrefix::serialize(
      EncodingType::SharedDictionary,
      DataType::Int32,
      rowCount,
      /*useVarint=*/false,
      pos);
  encoding::writeVarintString(indices, pos);
  encoding::writeVarintString(inDictionary, pos);
  encoding::writeBytes(exceptions, pos);
  return encoded;
}

// Encodes 'values' against 'entries' with exceptions and expects them to
// decode back.
template <typename T>
void expectExceptionsRoundTrip(
    const std::vector<T>& entries,
    const std::vector<T>& values,
    velox::memory::MemoryPool* pool) {
  Vector<uint32_t> indices{pool};
  Vector<bool> inDictionary{pool};
  for (const auto& value : values) {
    const auto it = std::find(entries.begin(), entries.end(), value);
    inDictionary.push_back(it != entries.end());
    if (it != entries.end()) {
      indices.push_back(static_cast<uint32_t>(it - entries.begin()));
    }
  }
  // Flags are passed only with misses.
  if (indices.size() == values.size()) {
    inDictionary.clear();
  }
  Buffer buffer{*pool};
  ManualEncodingSelectionPolicyFactory factory{
      {{EncodingType::FixedBitWidth, 1.0}}, std::nullopt};
  const auto encoded = SharedDictionaryEncoding<T>::encode(
      velox::checkedPointerCast<EncodingSelectionPolicy<T>>(
          factory.createPolicy(TypeTraits<T>::dataType)),
      SharedDictionaryEncodingInput{
          .indices = {indices.data(), indices.size()},
          .inDictionary = {inDictionary.data(), inDictionary.size()}},
      values,
      buffer);
  std::vector<velox::BufferPtr> stringBuffers;
  auto encoding = EncodingFactory{exceptionsOptions(entries, pool)}.create(
      *pool, encoded, [&](uint32_t size) {
        return stringBuffers
            .emplace_back(velox::AlignedBuffer::allocate<char>(size, pool))
            ->asMutable<void>();
      });
  Vector<T> output{pool, values.size()};
  encoding->materialize(static_cast<uint32_t>(values.size()), output.data());
  EXPECT_EQ(std::vector<T>(output.begin(), output.end()), values);
}

TEST_F(SharedDictionaryEncodingTest, noMissesStoreOnlyIndices) {
  const std::vector<int32_t> entries{7, 40};
  const std::vector<int32_t> values{40, 7, 40};
  const std::vector<uint32_t> indices{1, 0, 1};
  const auto encoded = SharedDictionaryEncoding<int32_t>::encode(
      createSharedDictionaryPolicy<int32_t>(),
      SharedDictionaryEncodingInput{.indices = indices},
      values,
      *buffer_);
  const auto children = splitChildren(encoded);
  EXPECT_THAT(
      decodeChild<uint32_t>(children.indices, pool_.get()),
      testing::ElementsAre(1, 0, 1));
  EXPECT_TRUE(children.inDictionary.empty());
  EXPECT_TRUE(children.exceptions.empty());
  EXPECT_EQ(
      materialize(encoded, exceptionsOptions(entries, pool_.get())), values);
}

TEST_F(SharedDictionaryEncodingTest, exceptionsRoundTrip) {
  // The worked example of SharedDictionaryEncoding.
  const std::vector<int32_t> entries{7, 40};
  const std::vector<int32_t> values{40, 5, 7, 40};
  const std::vector<uint32_t> indices{1, 0, 1};
  const std::array<bool, 4> inDictionary{true, false, true, true};
  const auto encoded = SharedDictionaryEncoding<int32_t>::encode(
      createSharedDictionaryPolicy<int32_t>(),
      SharedDictionaryEncodingInput{
          .indices = indices, .inDictionary = inDictionary},
      values,
      *buffer_);
  EXPECT_EQ(
      EncodingPrefix::encodingType(encoded), EncodingType::SharedDictionary);
  EXPECT_EQ(EncodingPrefix::readRowCount(encoded, /*useVarint=*/false), 4);
  const auto children = splitChildren(encoded);
  EXPECT_THAT(
      decodeChild<uint32_t>(children.indices, pool_.get()),
      testing::ElementsAre(1, 0, 1));
  EXPECT_THAT(
      decodeFlags(children.inDictionary, pool_.get()),
      testing::ElementsAre(1, 0, 1, 1));
  EXPECT_THAT(
      decodeChild<uint32_t>(children.exceptions, pool_.get()),
      testing::ElementsAre(5));

  auto encoding =
      createEncoding(encoded, exceptionsOptions(entries, pool_.get()));
  EXPECT_EQ(encoding->rowCount(), 4);
  EXPECT_EQ(encoding->dictionarySize(), 2);
  Vector<int32_t> output{pool_.get(), values.size()};
  encoding->materialize(static_cast<uint32_t>(values.size()), output.data());
  EXPECT_EQ(
      std::vector<int32_t>(output.begin(), output.end()),
      (std::vector<int32_t>{40, 5, 7, 40}));
}

TEST_F(SharedDictionaryEncodingTest, exceptionsOnlyRoundTrip) {
  // Every row is a miss, so the stream stores no indices.
  const std::vector<int32_t> entries{7, 40};
  const std::vector<int32_t> values{1, 2, 1};
  const std::vector<uint32_t> indices{};
  const std::array<bool, 3> inDictionary{false, false, false};
  const auto encoded = SharedDictionaryEncoding<int32_t>::encode(
      createSharedDictionaryPolicy<int32_t>(),
      SharedDictionaryEncodingInput{
          .indices = indices, .inDictionary = inDictionary},
      values,
      *buffer_);
  const auto children = splitChildren(encoded);
  EXPECT_TRUE(children.indices.empty());
  EXPECT_FALSE(children.inDictionary.empty());
  EXPECT_FALSE(children.exceptions.empty());

  expectExceptionsRoundTrip(entries, values, pool_.get());
}

TEST_F(SharedDictionaryEncodingTest, exceptionsRoundTripEachIntegerType) {
  auto verify = [this]<typename T>() {
    SCOPED_TRACE(fmt::format("dataType={}", TypeTraits<T>::dataType));
    const std::vector<T> entries{
        std::numeric_limits<T>::max(), static_cast<T>(1)};
    const std::vector<T> values{
        static_cast<T>(1),
        std::numeric_limits<T>::lowest(),
        std::numeric_limits<T>::max(),
        static_cast<T>(3),
        static_cast<T>(1)};
    expectExceptionsRoundTrip(entries, values, pool_.get());
  };

  verify.operator()<int8_t>();
  verify.operator()<uint8_t>();
  verify.operator()<int16_t>();
  verify.operator()<uint16_t>();
  verify.operator()<int32_t>();
  verify.operator()<uint32_t>();
  verify.operator()<int64_t>();
  verify.operator()<uint64_t>();
}

TEST_F(SharedDictionaryEncodingTest, exceptionsRoundTripStrings) {
  const std::vector<std::string_view> entries{"us", "ca"};
  const std::vector<std::string_view> values{"ca", "mx", "us", "", "ca"};
  expectExceptionsRoundTrip(entries, values, pool_.get());
}

TEST_F(SharedDictionaryEncodingTest, exceptionStringsOutliveEncoding) {
  // Dictionary strings live in the alphabet and exception strings in buffers
  // from the stringBufferFactory, so both stay readable once the encoding and
  // the stream bytes are gone.
  const std::vector<std::string_view> entries{"us", "ca"};
  const std::vector<std::string_view> values{"ca", "mexico", "us"};
  const std::vector<uint32_t> indices{1, 0};
  const std::array<bool, 3> inDictionary{true, false, true};
  auto encoded = std::make_unique<std::string>(
      SharedDictionaryEncoding<std::string_view>::encode(
          createSharedDictionaryPolicy<std::string_view>(),
          SharedDictionaryEncodingInput{
              .indices = indices, .inDictionary = inDictionary},
          values,
          *buffer_));
  const auto options = exceptionsOptions(entries, pool_.get());
  Vector<std::string_view> output{pool_.get(), values.size()};
  {
    auto encoding = createEncoding(*encoded, options);
    encoding->materialize(static_cast<uint32_t>(values.size()), output.data());
  }
  encoded.reset();
  buffer_ = std::make_unique<Buffer>(*pool_);
  EXPECT_EQ(
      std::vector<std::string_view>(output.begin(), output.end()),
      (std::vector<std::string_view>{"ca", "mexico", "us"}));
}

TEST_F(SharedDictionaryEncodingTest, exceptionsSkipAndMaterialize) {
  const std::vector<int32_t> entries{10, 20, 30};
  std::vector<int32_t> values;
  values.reserve(100);
  std::vector<uint32_t> indices;
  std::array<bool, 100> inDictionary{};
  for (int32_t i = 0; i < 100; ++i) {
    inDictionary[i] = i % 7 != 0;
    if (inDictionary[i]) {
      indices.push_back(i % 3);
    }
    values.push_back(inDictionary[i] ? entries[i % 3] : 1'000 + i);
  }
  const auto encoded = SharedDictionaryEncoding<int32_t>::encode(
      createSharedDictionaryPolicy<int32_t>(),
      SharedDictionaryEncodingInput{
          .indices = indices, .inDictionary = inDictionary},
      values,
      *buffer_);
  auto encoding =
      createEncoding(encoded, exceptionsOptions(entries, pool_.get()));

  for (int pass = 0; pass < 2; ++pass) {
    SCOPED_TRACE(fmt::format("pass={}", pass));
    uint32_t row{0};
    // Alternates skipping and reading runs of growing lengths.
    for (uint32_t length = 1; row < values.size(); ++length) {
      const auto numRows = std::min<uint32_t>(
          length, static_cast<uint32_t>(values.size()) - row);
      if (length % 2 == 1) {
        encoding->skip(numRows);
      } else {
        Vector<int32_t> output{pool_.get(), numRows};
        encoding->materialize(numRows, output.data());
        EXPECT_EQ(
            std::vector<int32_t>(output.begin(), output.end()),
            std::vector<int32_t>(
                values.begin() + row, values.begin() + row + numRows));
      }
      row += numRows;
    }
    encoding->reset();
  }
}

TEST_F(SharedDictionaryEncodingTest, exceptionsDebugString) {
  const std::vector<int32_t> entries{7, 40};
  const std::vector<int32_t> values{40, 5};
  const std::vector<uint32_t> indices{1};
  const std::array<bool, 2> inDictionary{true, false};
  const auto encoded = SharedDictionaryEncoding<int32_t>::encode(
      createSharedDictionaryPolicy<int32_t>(),
      SharedDictionaryEncodingInput{
          .indices = indices, .inDictionary = inDictionary},
      values,
      *buffer_);
  const auto debugString =
      createEncoding(encoded, exceptionsOptions(entries, pool_.get()))
          ->debugString(0);
  EXPECT_THAT(debugString, testing::HasSubstr("indices child:"));
  EXPECT_THAT(debugString, testing::HasSubstr("inDictionary child:"));
  EXPECT_THAT(debugString, testing::HasSubstr("exceptions child:"));
}

TEST_F(SharedDictionaryEncodingTest, exceptionsRejectCorruptChildren) {
  const auto options = exceptionsOptions<int32_t>({7, 40}, pool_.get());
  const std::array<uint32_t, 2> indices{0, 1};
  const auto twoIndices = encodeTrivial<uint32_t>(indices, *buffer_);
  const std::array<bool, 3> twoInDictionary{true, false, true};
  const auto flags = encodeTrivial<bool>(twoInDictionary, *buffer_);
  const std::array<uint32_t, 1> exception{5};
  const auto oneException = encodeTrivial<uint32_t>(exception, *buffer_);
  {
    SCOPED_TRACE("well formed");
    EXPECT_THAT(
        materialize(
            assembleChildren(3, twoIndices, flags, oneException), options),
        testing::ElementsAre(7, 5, 40));
  }
  {
    SCOPED_TRACE("flag rows differ from rows");
    NIMBLE_ASSERT_FILE_THROW(
        createEncoding(
            assembleChildren(4, twoIndices, flags, oneException), options),
        "Shared dictionary in-dictionary flag count differs from row count.");
  }
  {
    SCOPED_TRACE("index and exception rows differ from rows");
    const std::array<uint32_t, 2> twoExceptions{5, 6};
    NIMBLE_ASSERT_FILE_THROW(
        createEncoding(
            assembleChildren(
                3,
                twoIndices,
                flags,
                encodeTrivial<uint32_t>(twoExceptions, *buffer_)),
            options),
        "Shared dictionary index and exception counts differ from row count.");
  }
  {
    SCOPED_TRACE("more true flags than indices");
    const std::array<bool, 3> allInDictionary{true, true, true};
    const auto encoded = assembleChildren(
        3,
        twoIndices,
        encodeTrivial<bool>(allInDictionary, *buffer_),
        oneException);
    auto encoding = createEncoding(encoded, options);
    Vector<int32_t> output{pool_.get(), 3};
    NIMBLE_ASSERT_FILE_THROW(
        encoding->materialize(3, output.data()),
        "Shared dictionary in-dictionary flags exceed the index count.");
    encoding->reset();
    NIMBLE_ASSERT_FILE_THROW(
        encoding->skip(3),
        "Shared dictionary in-dictionary flags exceed the index count.");
  }
  {
    SCOPED_TRACE("more false flags than exceptions");
    const std::array<bool, 3> oneInDictionary{false, false, true};
    const auto encoded = assembleChildren(
        3,
        twoIndices,
        encodeTrivial<bool>(oneInDictionary, *buffer_),
        oneException);
    auto encoding = createEncoding(encoded, options);
    Vector<int32_t> output{pool_.get(), 3};
    NIMBLE_ASSERT_FILE_THROW(
        encoding->materialize(3, output.data()),
        "Shared dictionary in-dictionary flags exceed the exception count.");
  }
  {
    SCOPED_TRACE("flags of the wrong type");
    const std::array<int32_t, 3> intFlags{1, 0, 1};
    NIMBLE_ASSERT_FILE_THROW(
        createEncoding(
            assembleChildren(
                3,
                twoIndices,
                encodeTrivial<int32_t>(intFlags, *buffer_),
                oneException),
            options),
        "Shared dictionary in-dictionary flags have unexpected type.");
  }
  {
    SCOPED_TRACE("indices of the wrong type");
    const std::array<int32_t, 2> intIndices{0, 1};
    NIMBLE_ASSERT_FILE_THROW(
        createEncoding(
            assembleChildren(
                3,
                encodeTrivial<int32_t>(intIndices, *buffer_),
                flags,
                oneException),
            options),
        "Shared dictionary indices have unexpected type.");
  }
  {
    SCOPED_TRACE("exceptions of the wrong type");
    const std::array<int64_t, 1> wideException{5};
    NIMBLE_ASSERT_FILE_THROW(
        createEncoding(
            assembleChildren(
                3,
                twoIndices,
                flags,
                encodeTrivial<int64_t>(wideException, *buffer_)),
            options),
        "Shared dictionary exceptions have unexpected type.");
  }
  {
    SCOPED_TRACE("exceptions without flags");
    NIMBLE_ASSERT_FILE_THROW(
        createEncoding(
            assembleChildren(3, twoIndices, "", oneException), options),
        "Shared dictionary stores in-dictionary flags exactly when it stores "
        "exceptions.");
  }
  {
    SCOPED_TRACE("flags without exceptions");
    NIMBLE_ASSERT_FILE_THROW(
        createEncoding(assembleChildren(3, twoIndices, flags, ""), options),
        "Shared dictionary stores in-dictionary flags exactly when it stores "
        "exceptions.");
  }
  {
    SCOPED_TRACE("no children");
    NIMBLE_ASSERT_FILE_THROW(
        createEncoding(assembleChildren(3, "", "", ""), options),
        "Shared dictionary encoding is missing its indices.");
  }
  {
    SCOPED_TRACE("truncated");
    const auto encoded = assembleChildren(3, twoIndices, flags, oneException);
    const auto flagsSizeOffset =
        EncodingPrefix::kFixedPrefixSize + 1 + twoIndices.size();
    const std::vector<std::pair<size_t, std::string>> truncations{
        {EncodingPrefix::kFixedPrefixSize, "Truncated uint32 varint."},
        {EncodingPrefix::kFixedPrefixSize + 2,
         "Truncated length-prefixed payload."},
        {flagsSizeOffset, "Truncated uint32 varint."},
        {flagsSizeOffset + 2, "Truncated length-prefixed payload."},
    };
    for (const auto& [size, message] : truncations) {
      SCOPED_TRACE(fmt::format("size={}", size));
      NIMBLE_ASSERT_THROW(
          createEncoding(encoded.substr(0, size), options), message);
    }
  }
}

TEST_F(SharedDictionaryEncodingTest, indexOutsideAlphabetFails) {
  const auto options = exceptionsOptions<int32_t>({7, 40}, pool_.get());
  Vector<int32_t> output{pool_.get(), 3};
  {
    SCOPED_TRACE("without misses");
    const auto encoded = encodeShared({1, 2, 0});
    auto encoding = createEncoding(encoded, options);
    NIMBLE_ASSERT_FILE_THROW(
        encoding->materialize(3, output.data()),
        "Shared dictionary index exceeds alphabet size.");
  }
  {
    SCOPED_TRACE("with misses");
    const std::array<uint32_t, 2> indices{0, 2};
    const std::array<bool, 3> inDictionary{true, false, true};
    const std::array<uint32_t, 1> exception{5};
    const auto encoded = assembleChildren(
        3,
        encodeTrivial<uint32_t>(indices, *buffer_),
        encodeTrivial<bool>(inDictionary, *buffer_),
        encodeTrivial<uint32_t>(exception, *buffer_));
    auto encoding = createEncoding(encoded, options);
    NIMBLE_ASSERT_FILE_THROW(
        encoding->materialize(3, output.data()),
        "Shared dictionary index exceeds alphabet size.");
  }
}

// Encodes 'values' against 'entries', with a miss for each value 'entries'
// lacks. The children select 'childEncoding', or Trivial where it does not
// apply.
std::string encodeAgainstEntries(
    const std::vector<int32_t>& entries,
    const std::vector<int32_t>& values,
    EncodingType childEncoding,
    Buffer& buffer) {
  std::vector<uint32_t> indices;
  std::vector<char> inDictionary;
  for (const auto value : values) {
    const auto it = std::find(entries.begin(), entries.end(), value);
    inDictionary.push_back(it != entries.end());
    if (it != entries.end()) {
      indices.push_back(static_cast<uint32_t>(it - entries.begin()));
    }
  }
  // Flags are passed only with misses.
  if (indices.size() == values.size()) {
    inDictionary.clear();
  }
  ManualEncodingSelectionPolicyFactory factory{
      {{childEncoding, 1.0}}, std::nullopt};
  return std::string{SharedDictionaryEncoding<int32_t>::encode(
      typedPolicy<int32_t>(factory.createPolicy(DataType::Int32)),
      SharedDictionaryEncodingInput{
          .indices = indices,
          .inDictionary =
              std::span<const bool>{
                  reinterpret_cast<const bool*>(inDictionary.data()),
                  inDictionary.size()}},
      values,
      buffer)};
}

TEST_F(SharedDictionaryEncodingTest, rebindAcrossMissShapes) {
  // Streams without misses, with some, with only misses and without again,
  // each of another row count, so the in-dictionary flags and the exceptions
  // come and go between payloads.
  const std::vector<int32_t> entries{7, 40};
  std::vector<int32_t> many;
  many.reserve(1'000);
  for (int32_t i = 0; i < 1'000; ++i) {
    many.push_back(entries[i % 2]);
  }
  const std::vector<std::vector<int32_t>> payloads{
      {40, 7, 40},
      {40, 5, 7, 40, 6},
      {1, 2},
      many,
      {7},
  };
  std::vector<std::string> encoded;
  for (const auto& values : payloads) {
    encoded.push_back(encodeAgainstEntries(
        entries, values, EncodingType::FixedBitWidth, *buffer_));
  }
  EXPECT_TRUE(splitChildren(encoded[0]).exceptions.empty());
  EXPECT_FALSE(splitChildren(encoded[1]).exceptions.empty());
  EXPECT_TRUE(splitChildren(encoded[2]).indices.empty());

  auto encoding =
      createEncoding(encoded[0], exceptionsOptions(entries, pool_.get()));
  for (size_t i = 1; i < encoded.size() + 1; ++i) {
    // Ends by rebinding back to the first payload.
    const auto target = i % encoded.size();
    SCOPED_TRACE(fmt::format("payload {}", target));
    // A partial read, which the rebind rewinds.
    Vector<int32_t> first{pool_.get(), 1};
    encoding->materialize(1, first.data());

    ASSERT_TRUE(encoding->rebind(encoded[target], stringBufferFactory()));
    const auto& expected = payloads[target];
    EXPECT_EQ(encoding->rowCount(), expected.size());
    Vector<int32_t> output{pool_.get(), expected.size()};
    encoding->materialize(expected.size(), output.data());
    EXPECT_EQ(std::vector<int32_t>(output.begin(), output.end()), expected);

    encoding->reset();
    encoding->skip(expected.size() - 1);
    encoding->materialize(1, output.data());
    EXPECT_EQ(output[0], expected.back());
    encoding->reset();
  }
}

TEST_F(SharedDictionaryEncodingTest, rebindRebuildsChildOfOtherEncoding) {
  // The children of the second payload use another encoding than those of
  // the first, so each is rebuilt instead of rebound.
  const std::vector<int32_t> entries{7, 40};
  const std::vector<int32_t> values{40, 5, 7, 40, 6};
  const auto fixedBitWidth = encodeAgainstEntries(
      entries, values, EncodingType::FixedBitWidth, *buffer_);
  const auto trivial =
      encodeAgainstEntries(entries, values, EncodingType::Trivial, *buffer_);
  EXPECT_EQ(
      EncodingPrefix::encodingType(splitChildren(fixedBitWidth).indices),
      EncodingType::FixedBitWidth);
  EXPECT_EQ(
      EncodingPrefix::encodingType(splitChildren(trivial).indices),
      EncodingType::Trivial);
  EXPECT_EQ(
      EncodingPrefix::encodingType(splitChildren(fixedBitWidth).exceptions),
      EncodingType::FixedBitWidth);
  EXPECT_EQ(
      EncodingPrefix::encodingType(splitChildren(trivial).exceptions),
      EncodingType::Trivial);

  auto encoding =
      createEncoding(fixedBitWidth, exceptionsOptions(entries, pool_.get()));
  for (const auto& data : {trivial, fixedBitWidth}) {
    ASSERT_TRUE(encoding->rebind(data, stringBufferFactory()));
    Vector<int32_t> output{pool_.get(), values.size()};
    encoding->materialize(values.size(), output.data());
    EXPECT_EQ(std::vector<int32_t>(output.begin(), output.end()), values);
  }
}

TEST_F(SharedDictionaryEncodingTest, rebindRejectsCorruptPayload) {
  // A rebind checks the children of the next payload as construction does.
  const auto options = exceptionsOptions<int32_t>({7, 40}, pool_.get());
  const std::array<uint32_t, 2> indices{0, 1};
  const auto twoIndices = encodeTrivial<uint32_t>(indices, *buffer_);
  const std::array<bool, 3> twoInDictionary{true, false, true};
  const auto flags = encodeTrivial<bool>(twoInDictionary, *buffer_);
  const std::array<uint32_t, 1> exception{5};
  const auto oneException = encodeTrivial<uint32_t>(exception, *buffer_);
  const auto wellFormed = assembleChildren(3, twoIndices, flags, oneException);
  {
    SCOPED_TRACE("flag rows differ from rows");
    auto encoding = createEncoding(wellFormed, options);
    NIMBLE_ASSERT_FILE_THROW(
        encoding->rebind(
            assembleChildren(4, twoIndices, flags, oneException),
            stringBufferFactory()),
        "Shared dictionary in-dictionary flag count differs from row count.");
  }
  {
    SCOPED_TRACE("flags without exceptions");
    auto encoding = createEncoding(wellFormed, options);
    NIMBLE_ASSERT_FILE_THROW(
        encoding->rebind(
            assembleChildren(3, twoIndices, flags, ""), stringBufferFactory()),
        "Shared dictionary stores in-dictionary flags exactly when it stores "
        "exceptions.");
  }
  {
    SCOPED_TRACE("indices of the wrong type");
    // The Uint32 indices child does not rebind to Int32 indices, and the
    // rebuilt child fails the type check.
    const std::array<int32_t, 2> intIndices{0, 1};
    auto encoding = createEncoding(wellFormed, options);
    NIMBLE_ASSERT_FILE_THROW(
        encoding->rebind(
            assembleChildren(
                3,
                encodeTrivial<int32_t>(intIndices, *buffer_),
                flags,
                oneException),
            stringBufferFactory()),
        "Shared dictionary indices have unexpected type.");
  }
  {
    SCOPED_TRACE("index outside alphabet");
    const std::array<uint32_t, 2> outsideIndices{0, 2};
    const auto encoded = assembleChildren(
        3,
        encodeTrivial<uint32_t>(outsideIndices, *buffer_),
        flags,
        oneException);
    auto encoding = createEncoding(wellFormed, options);
    ASSERT_TRUE(encoding->rebind(encoded, stringBufferFactory()));
    Vector<int32_t> output{pool_.get(), 3};
    NIMBLE_ASSERT_FILE_THROW(
        encoding->materialize(3, output.data()),
        "Shared dictionary index exceeds alphabet size.");
  }
}

TEST_F(SharedDictionaryEncodingTest, exceptionsUnsupportedOperationsThrow) {
  const std::vector<int32_t> entries{7, 40};
  const std::vector<int32_t> values{40, 5, 7};
  const std::vector<uint32_t> dictionaryIndices{1, 0};
  const std::array<bool, 3> inDictionary{true, false, true};
  const std::string encoded{SharedDictionaryEncoding<int32_t>::encode(
      createSharedDictionaryPolicy<int32_t>(),
      SharedDictionaryEncodingInput{
          .indices = dictionaryIndices, .inDictionary = inDictionary},
      values,
      *buffer_)};
  const auto options = exceptionsOptions(entries, pool_.get());
  {
    SCOPED_TRACE("materializeIndices");
    auto encoding = createEncoding(encoded, options);
    Vector<uint32_t> indices{pool_.get(), values.size()};
    NIMBLE_ASSERT_THROW(
        encoding->materializeIndices(values.size(), indices.data()),
        "Materializing the indices of a shared dictionary encoding with "
        "exceptions is not supported");
  }
  {
    SCOPED_TRACE("slice");
    NIMBLE_ASSERT_THROW(
        SharedDictionaryEncoding<int32_t>::slice(
            encoded, /*offset=*/1, /*length=*/1, *buffer_, options),
        "Slicing a shared dictionary encoding with exceptions is not "
        "supported yet.");
  }
  {
    SCOPED_TRACE("view");
    NIMBLE_ASSERT_THROW(
        detail::createTypedEncodingView<int32_t>(encoded, pool_.get(), options),
        "Shared dictionary encoding views do not support exceptions yet.");
  }
}

TEST_F(SharedDictionaryEncodingTest, encodeRejectsMismatchedInputs) {
  const std::vector<uint32_t> indices{0, 1};
  // Encodes 'values' with 'input' and the helpers' child policies.
  const auto encode = [&](std::span<const int32_t> values,
                          const SharedDictionaryEncodingInput& input) {
    return SharedDictionaryEncoding<int32_t>::encode(
        createSharedDictionaryPolicy<int32_t>(), input, values, *buffer_);
  };
  {
    SCOPED_TRACE("flags without misses");
    const std::vector<int32_t> values{7, 40};
    const std::array<bool, 2> inDictionary{true, true};
    NIMBLE_ASSERT_THROW(
        encode(values, {.indices = indices, .inDictionary = inDictionary}),
        "Shared dictionary in-dictionary flags must flag a miss.");
  }
  {
    SCOPED_TRACE("flags not covering every row");
    const std::vector<int32_t> values{7, 5, 40};
    const std::array<bool, 2> inDictionary{true, false};
    NIMBLE_ASSERT_THROW(
        encode(
            values,
            {.indices = std::span<const uint32_t>{indices.data(), 1},
             .inDictionary = inDictionary}),
        "Shared dictionary in-dictionary flags must cover every row.");
  }
  {
    SCOPED_TRACE("true flags differing from indices");
    const std::vector<int32_t> values{7, 5, 40};
    const std::array<bool, 3> inDictionary{true, false, false};
    NIMBLE_ASSERT_THROW(
        encode(values, {.indices = indices, .inDictionary = inDictionary}),
        "Shared dictionary in-dictionary flags must match the index count.");
  }
  {
    SCOPED_TRACE("indices differing from values without flags");
    const std::vector<int32_t> values{7, 5, 40};
    NIMBLE_ASSERT_THROW(
        encode(values, {.indices = indices}),
        "SharedDictionary index count differs from value count.");
  }
}

TEST_F(SharedDictionaryEncodingTest, capturesExceptionsLayout) {
  // Children follow EncodingIdentifiers::SharedDictionary: indices,
  // inDictionary, exceptions. The dictionary is [7, 40].
  {
    SCOPED_TRACE("some rows in the dictionary");
    const std::vector<int32_t> values{40, 5};
    const std::vector<uint32_t> indices{1};
    const std::array<bool, 2> inDictionary{true, false};
    const auto layout = EncodingLayoutCapture::capture(
        SharedDictionaryEncoding<int32_t>::encode(
            createSharedDictionaryPolicy<int32_t>(),
            SharedDictionaryEncodingInput{
                .indices = indices, .inDictionary = inDictionary},
            values,
            *buffer_),
        Encoding::Options{});
    EXPECT_EQ(layout.encodingType(), EncodingType::SharedDictionary);
    ASSERT_EQ(layout.childrenCount(), 3);
    EXPECT_EQ(
        layout.child(EncodingIdentifiers::SharedDictionary::Indices)
            ->encodingType(),
        EncodingType::FixedBitWidth);
    EXPECT_EQ(
        layout.child(EncodingIdentifiers::SharedDictionary::InDictionary)
            ->encodingType(),
        EncodingType::Trivial);
    EXPECT_EQ(
        layout.child(EncodingIdentifiers::SharedDictionary::Exceptions)
            ->encodingType(),
        EncodingType::FixedBitWidth);
  }
  {
    SCOPED_TRACE("no row in the dictionary");
    const std::vector<int32_t> values{5};
    const std::array<bool, 1> inDictionary{false};
    const auto layout = EncodingLayoutCapture::capture(
        SharedDictionaryEncoding<int32_t>::encode(
            createSharedDictionaryPolicy<int32_t>(),
            SharedDictionaryEncodingInput{.inDictionary = inDictionary},
            values,
            *buffer_),
        Encoding::Options{});
    ASSERT_EQ(layout.childrenCount(), 3);
    EXPECT_FALSE(layout.child(EncodingIdentifiers::SharedDictionary::Indices)
                     .has_value());
  }
}

} // namespace
} // namespace facebook::nimble
