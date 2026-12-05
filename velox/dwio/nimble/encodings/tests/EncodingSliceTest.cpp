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

#include "velox/dwio/nimble/encodings/EncodingSliceFactory.h"

#include <algorithm>
#include <memory>
#include <numeric>
#include <random>
#include <span>
#include <string_view>
#include <type_traits>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "velox/common/base/BitUtil.h"
#include "velox/common/memory/Memory.h"
#include "velox/dwio/nimble/common/Buffer.h"
#include "velox/dwio/nimble/common/Varint.h"
#include "velox/dwio/nimble/common/Vector.h"
#include "velox/dwio/nimble/common/tests/GTestUtils.h"
#include "velox/dwio/nimble/encodings/ALPEncoding.h"
#include "velox/dwio/nimble/encodings/BlockBitPackingV2Encoding.h"
#include "velox/dwio/nimble/encodings/ConstantEncoding.h"
#include "velox/dwio/nimble/encodings/DeltaBlockEncoding.h"
#include "velox/dwio/nimble/encodings/DeltaEncoding.h"
#include "velox/dwio/nimble/encodings/DictionaryEncoding.h"
#include "velox/dwio/nimble/encodings/FixedBitWidthEncoding.h"
#include "velox/dwio/nimble/encodings/ForEncoding.h"
#include "velox/dwio/nimble/encodings/HuffmanEncoding.h"
#include "velox/dwio/nimble/encodings/MainlyConstantEncoding.h"
#include "velox/dwio/nimble/encodings/NullableEncoding.h"
#include "velox/dwio/nimble/encodings/PFOREncoding.h"
#include "velox/dwio/nimble/encodings/RLEEncoding.h"
#include "velox/dwio/nimble/encodings/SequenceEncoding.h"
#include "velox/dwio/nimble/encodings/SimdForBitpackEncoding.h"
#include "velox/dwio/nimble/encodings/SliceEncoding.h"
#include "velox/dwio/nimble/encodings/SparseBoolEncoding.h"
#include "velox/dwio/nimble/encodings/TrivialEncoding.h"
#include "velox/dwio/nimble/encodings/VarintEncoding.h"
#include "velox/dwio/nimble/encodings/common/EncodingFactory.h"
#include "velox/dwio/nimble/encodings/common/EncodingLayout.h"
#include "velox/dwio/nimble/encodings/common/EncodingPrefix.h"
#include "velox/dwio/nimble/encodings/deprecated/BlockBitPackingEncoding.h"
#include "velox/dwio/nimble/encodings/selection/EncodingSelectionPolicy.h"
#include "velox/dwio/nimble/encodings/tests/TestUtils.h"

using namespace facebook;

namespace {

// Both BlockBitPacking layouts slice the same way: a range whose boundary sits
// inside a block keeps the boundary blocks whole and comes back wrapped.
template <typename EncodingType, typename T>
constexpr bool kIsBlockBitPacking =
    std::is_same_v<
        EncodingType,
        nimble::deprecated::BlockBitPackingEncoding<T>> ||
    std::is_same_v<EncodingType, nimble::BlockBitPackingV2Encoding<T>>;

} // namespace

class EncodingSliceTest : public ::testing::Test {
 protected:
  static void SetUpTestCase() {
    velox::memory::MemoryManager::testingSetInstance({});
  }

  void SetUp() override {
    rootPool_ =
        velox::memory::memoryManager()->addRootPool("EncodingSliceTest");
    pool_ = rootPool_->addLeafChild("EncodingSliceTestLeaf");
    buffer_ = std::make_unique<nimble::Buffer>(*pool_);
  }

  template <typename T>
  nimble::Vector<T> makeVector(std::initializer_list<T> values) {
    nimble::Vector<T> result{pool_.get()};
    result.insert(result.end(), values.begin(), values.end());
    return result;
  }

  template <typename EncodingType>
  nimble::Vector<typename EncodingType::cppDataType> makeValuesForEncoding() {
    using DataType = typename EncodingType::cppDataType;
    if constexpr (std::is_same_v<
                      EncodingType,
                      nimble::ConstantEncoding<DataType>>) {
      return makeVector<DataType>(
          {static_cast<DataType>(7),
           static_cast<DataType>(7),
           static_cast<DataType>(7),
           static_cast<DataType>(7),
           static_cast<DataType>(7),
           static_cast<DataType>(7)});
    } else if constexpr (std::is_same_v<
                             EncodingType,
                             nimble::MainlyConstantEncoding<DataType>>) {
      return makeVector<DataType>(
          {static_cast<DataType>(10),
           static_cast<DataType>(10),
           static_cast<DataType>(12),
           static_cast<DataType>(10),
           static_cast<DataType>(14),
           static_cast<DataType>(10)});
    } else if constexpr (std::is_same_v<
                             EncodingType,
                             nimble::HuffmanEncoding<DataType>>) {
      return makeVector<DataType>(
          {static_cast<DataType>(10),
           static_cast<DataType>(11),
           static_cast<DataType>(10),
           static_cast<DataType>(12),
           static_cast<DataType>(10),
           static_cast<DataType>(13)});
    } else if constexpr (std::is_same_v<
                             EncodingType,
                             nimble::ALPEncoding<DataType>>) {
      return makeVector<DataType>(
          {static_cast<DataType>(1.25),
           static_cast<DataType>(2.5),
           static_cast<DataType>(3.75),
           static_cast<DataType>(4.0),
           static_cast<DataType>(5.125),
           static_cast<DataType>(6.25)});
    } else {
      return makeVector<DataType>(
          {static_cast<DataType>(10),
           static_cast<DataType>(11),
           static_cast<DataType>(12),
           static_cast<DataType>(13),
           static_cast<DataType>(14),
           static_cast<DataType>(15)});
    }
  }

  template <typename EncodingType>
  nimble::Vector<typename EncodingType::cppDataType>
  makeRandomValuesForEncoding(std::mt19937& rng, uint32_t rowCount) {
    using DataType = typename EncodingType::cppDataType;
    nimble::Vector<DataType> values{pool_.get()};
    values.reserve(rowCount);

    const auto nextIntegerValue = [&] {
      return static_cast<DataType>(
          std::uniform_int_distribution<uint32_t>{0, 1024}(rng));
    };

    if constexpr (std::is_same_v<
                      EncodingType,
                      nimble::ConstantEncoding<DataType>>) {
      const auto value = nextIntegerValue();
      for (uint32_t i = 0; i < rowCount; ++i) {
        values.push_back(value);
      }
    } else if constexpr (std::is_same_v<
                             EncodingType,
                             nimble::MainlyConstantEncoding<DataType>>) {
      const auto commonValue = nextIntegerValue();
      for (uint32_t i = 0; i < rowCount; ++i) {
        values.push_back(i % 5 == 2 ? nextIntegerValue() : commonValue);
      }
    } else if constexpr (std::is_same_v<
                             EncodingType,
                             nimble::HuffmanEncoding<DataType>>) {
      for (uint32_t i = 0; i < rowCount; ++i) {
        values.push_back(
            static_cast<DataType>(
                std::uniform_int_distribution<uint32_t>{0, 7}(rng)));
      }
    } else if constexpr (std::is_same_v<
                             EncodingType,
                             nimble::PFOREncoding<DataType>>) {
      for (uint32_t i = 0; i < rowCount; ++i) {
        values.push_back(
            static_cast<DataType>(
                std::uniform_int_distribution<uint32_t>{0, 15}(rng)));
      }
    } else if constexpr (std::is_same_v<
                             EncodingType,
                             nimble::ALPEncoding<DataType>>) {
      for (uint32_t i = 0; i < rowCount; ++i) {
        values.push_back(
            static_cast<DataType>(
                std::uniform_int_distribution<uint32_t>{0, 4096}(rng) / 4.0));
      }
    } else if constexpr (std::is_same_v<
                             EncodingType,
                             nimble::SequenceEncoding<DataType>>) {
      // A random start and step, wrapping like DataType.
      auto value = nextIntegerValue();
      const auto step =
          static_cast<DataType>(std::uniform_int_distribution<uint32_t>{}(rng));
      for (uint32_t i = 0; i < rowCount; ++i) {
        values.push_back(value);
        value = static_cast<DataType>(value + step);
      }
    } else if constexpr (std::is_same_v<
                             EncodingType,
                             nimble::RLEEncoding<DataType>>) {
      while (values.size() < rowCount) {
        const auto value = nextIntegerValue();
        const auto runLength =
            std::uniform_int_distribution<uint32_t>{1, 8}(rng);
        for (uint32_t i = 0; i < runLength && values.size() < rowCount; ++i) {
          values.push_back(value);
        }
      }
    } else {
      for (uint32_t i = 0; i < rowCount; ++i) {
        values.push_back(nextIntegerValue());
      }
    }

    return values;
  }

  std::unique_ptr<nimble::Encoding> createEncoding(std::string_view encoded) {
    return nimble::EncodingFactory{}.create(
        *pool_, encoded, [&](uint32_t totalLength) {
          auto& buffer = stringBuffers_.emplace_back(
              velox::AlignedBuffer::allocate<char>(totalLength, pool_.get()));
          return buffer->asMutable<void>();
        });
  }

  std::string_view
  slice(std::string_view encoded, uint32_t offset, uint32_t length) {
    return nimble::EncodingFactory::slice(
        encoded, offset, length, *buffer_, nimble::Encoding::Options{});
  }

  // Slices every range of a Varint stream of 'values' and checks that each
  // slice keeps the source baseline, copies the source varint bytes and reads
  // back the range.
  template <typename T>
  void expectVarintSlicesCopyBytes(
      const nimble::Vector<T>& values,
      bool useVarintRowCount) {
    nimble::Encoding::Options options;
    options.useVarintRowCount = useVarintRowCount;
    const auto encoded =
        nimble::test::Encoder<nimble::VarintEncoding<T>>::encode(
            *buffer_, values, nimble::CompressionType::Uncompressed, options);
    const auto baselineOffset = nimble::EncodingPrefix::serializedSize(
        static_cast<uint32_t>(values.size()), useVarintRowCount);
    const auto sourceBaseline = encoded.substr(baselineOffset, sizeof(T));
    const auto sourcePayload = encoded.substr(baselineOffset + sizeof(T));

    for (uint32_t offset = 0; offset < values.size(); ++offset) {
      for (uint32_t length = 1; offset + length <= values.size(); ++length) {
        SCOPED_TRACE(
            testing::Message() << "offset=" << offset << ", length=" << length);
        const auto sliced = nimble::EncodingFactory::slice(
            encoded, offset, length, *buffer_, options);

        const auto sliceBaselineOffset =
            nimble::EncodingPrefix::serializedSize(length, useVarintRowCount);
        EXPECT_EQ(
            sliced.substr(sliceBaselineOffset, sizeof(T)), sourceBaseline);
        EXPECT_NE(
            sourcePayload.find(sliced.substr(sliceBaselineOffset + sizeof(T))),
            std::string_view::npos);

        auto encoding = nimble::EncodingFactory{options}.create(
            *pool_, sliced, [](uint32_t /*totalLength*/) { return nullptr; });
        EXPECT_EQ(encoding->encodingType(), nimble::EncodingType::Varint);
        nimble::Vector<T> output{pool_.get(), length};
        encoding->materialize(length, output.data());
        EXPECT_THAT(
            std::vector<T>(output.begin(), output.end()),
            testing::ElementsAreArray(
                values.begin() + offset, values.begin() + offset + length));
      }
    }
  }

  template <typename T>
  std::vector<T>
  stdVector(const nimble::Vector<T>& values, uint32_t offset, uint32_t length) {
    return std::vector<T>(
        values.begin() + offset, values.begin() + offset + length);
  }

  template <typename EncodingType, typename T>
  void expectSliceMaterializes(
      std::string_view name,
      nimble::EncodingType expectedEncodingType,
      const nimble::Vector<T>& values,
      uint32_t offset,
      uint32_t length) {
    SCOPED_TRACE(name);
    const auto encoded =
        nimble::test::Encoder<EncodingType>::encode(*buffer_, values);

    const auto sliced = slice(encoded, offset, length);
    EXPECT_NE(sliced.data(), encoded.data());

    auto encoding = createEncoding(sliced);

    EXPECT_EQ(encoding->encodingType(), expectedEncodingType);
    EXPECT_EQ(encoding->dataType(), nimble::TypeTraits<T>::dataType);
    EXPECT_EQ(encoding->rowCount(), length);

    nimble::Vector<T> output{pool_.get(), length};
    encoding->materialize(length, output.data());

    EXPECT_EQ(
        std::vector<T>(output.begin(), output.end()),
        stdVector(values, offset, length));
  }

  template <typename EncodingType, typename T>
  void expectFactorySliceMaterializes(
      const nimble::Vector<T>& values,
      uint32_t offset,
      uint32_t length) {
    const auto encoded =
        nimble::test::Encoder<EncodingType>::encode(*buffer_, values);
    const auto sliced = slice(encoded, offset, length);
    auto encoding = createEncoding(sliced);

    auto expectedEncodingType =
        nimble::test::Encoder<EncodingType>::encodingType();
    if constexpr (std::is_same_v<
                      EncodingType,
                      nimble::MainlyConstantEncoding<T>>) {
      // An all-common range comes back as Constant either way: encode() emits
      // Constant when every source row is the common value, and slice()
      // downgrades an all-common sub-range the same way.
      bool onlyCommonRows{true};
      for (uint32_t row = offset; row < offset + length; ++row) {
        onlyCommonRows &= row % 5 != 2;
      }
      if (onlyCommonRows) {
        expectedEncodingType = nimble::EncodingType::Constant;
      }
    }
    if constexpr (std::is_same_v<EncodingType, nimble::HuffmanEncoding<T>>) {
      // A range whose rows hold one distinct value comes back as Constant:
      // Huffman has no code for a single symbol, so encode() emits Constant for
      // it.
      if (std::all_of(
              values.begin() + offset + 1,
              values.begin() + offset + length,
              [&](T value) { return value == values[offset]; })) {
        expectedEncodingType = nimble::EncodingType::Constant;
      }
    }
    if constexpr (std::is_same_v<EncodingType, nimble::RLEEncoding<T>>) {
      // A range that starts or ends inside a run keeps the boundary runs whole
      // and comes back wrapped.
      const auto end = offset + length;
      const bool startsMidRun =
          offset > 0 && values[offset] == values[offset - 1];
      const bool endsMidRun =
          end < values.size() && values[end] == values[end - 1];
      if (startsMidRun || endsMidRun) {
        expectedEncodingType = nimble::EncodingType::Slice;
      }
    }
    if constexpr (kIsBlockBitPacking<EncodingType, T>) {
      // A range whose boundary sits inside a block keeps the boundary blocks
      // whole and comes back wrapped. This test's sources fit in one block, so
      // any range that isn't the full source is mid-block.
      if (offset > 0 || offset + length < values.size()) {
        expectedEncodingType = nimble::EncodingType::Slice;
      }
    }

    EXPECT_EQ(encoding->encodingType(), expectedEncodingType);
    EXPECT_EQ(encoding->dataType(), nimble::TypeTraits<T>::dataType);
    EXPECT_EQ(encoding->rowCount(), length);

    nimble::Vector<T> output{pool_.get(), length};
    encoding->materialize(length, output.data());

    EXPECT_EQ(
        std::vector<T>(output.begin(), output.end()),
        stdVector(values, offset, length));
  }

  template <typename EncodingType>
  void expectBoolSliceMaterializes(
      std::string_view name,
      nimble::EncodingType expectedEncodingType,
      const nimble::Vector<bool>& values,
      uint32_t offset,
      uint32_t length) {
    SCOPED_TRACE(name);
    const auto encoded =
        nimble::test::Encoder<EncodingType>::encode(*buffer_, values);

    const auto sliced = slice(encoded, offset, length);
    EXPECT_NE(sliced.data(), encoded.data());

    auto encoding = createEncoding(sliced);

    EXPECT_EQ(encoding->encodingType(), expectedEncodingType);
    EXPECT_EQ(encoding->dataType(), nimble::DataType::Bool);
    EXPECT_EQ(encoding->rowCount(), length);

    nimble::Vector<bool> output{pool_.get(), length};
    encoding->materialize(length, output.data());

    EXPECT_EQ(
        std::vector<bool>(output.begin(), output.end()),
        stdVector(values, offset, length));
  }

  std::shared_ptr<velox::memory::MemoryPool> rootPool_;
  std::shared_ptr<velox::memory::MemoryPool> pool_;
  std::unique_ptr<nimble::Buffer> buffer_;
  std::vector<velox::BufferPtr> stringBuffers_;
};

template <typename Encoding>
struct EncodingSliceConfig {
  using EncodingType = Encoding;
};

using EncodingSliceTypes = ::testing::Types<
    EncodingSliceConfig<nimble::TrivialEncoding<uint32_t>>,
    EncodingSliceConfig<nimble::DictionaryEncoding<uint32_t>>,
    EncodingSliceConfig<nimble::FixedBitWidthEncoding<uint32_t>>,
    EncodingSliceConfig<nimble::VarintEncoding<uint32_t>>,
    EncodingSliceConfig<nimble::RLEEncoding<uint32_t>>,
    EncodingSliceConfig<nimble::ConstantEncoding<uint32_t>>,
    EncodingSliceConfig<nimble::MainlyConstantEncoding<uint32_t>>,
    EncodingSliceConfig<nimble::DeltaEncoding<uint32_t>>,
    EncodingSliceConfig<nimble::deprecated::BlockBitPackingEncoding<uint32_t>>,
    EncodingSliceConfig<nimble::BlockBitPackingV2Encoding<uint32_t>>,
    EncodingSliceConfig<nimble::PFOREncoding<uint32_t>>,
    EncodingSliceConfig<nimble::SimdForBitpackEncoding<uint32_t>>,
    EncodingSliceConfig<nimble::HuffmanEncoding<uint32_t>>,
    EncodingSliceConfig<nimble::ForEncoding<uint32_t>>,
    EncodingSliceConfig<nimble::SequenceEncoding<uint32_t>>,
    EncodingSliceConfig<nimble::ALPEncoding<double>>>;

template <typename Config>
class EncodingSliceTypedTest : public EncodingSliceTest {};

TYPED_TEST_CASE(EncodingSliceTypedTest, EncodingSliceTypes);

TYPED_TEST(EncodingSliceTypedTest, materializesRange) {
  using EncodingType = typename TypeParam::EncodingType;
  const auto values = this->template makeValuesForEncoding<EncodingType>();
  constexpr uint32_t offset{1};
  constexpr uint32_t length{3};

  // BlockBitPacking with default blockSize (1024) fits the 6-value source in
  // one block, so this mid-block range comes back wrapped in a SliceEncoding.
  auto expectedType = nimble::test::Encoder<EncodingType>::encodingType();
  if constexpr (kIsBlockBitPacking<EncodingType, uint32_t>) {
    expectedType = nimble::EncodingType::Slice;
  }
  this->template expectSliceMaterializes<EncodingType>(
      nimble::toString(nimble::test::Encoder<EncodingType>::encodingType()),
      expectedType,
      values,
      offset,
      length);
}

TYPED_TEST(EncodingSliceTypedTest, rejectsZeroLengthRange) {
  using EncodingType = typename TypeParam::EncodingType;
  const auto values = this->template makeValuesForEncoding<EncodingType>();
  const auto encoded =
      nimble::test::Encoder<EncodingType>::encode(*this->buffer_, values);

  NIMBLE_ASSERT_THROW(this->slice(encoded, /*offset=*/0, /*length=*/0), "");
}

TEST_F(EncodingSliceTest, dictionaryRejectsZeroLengthRange) {
  const auto values = makeVector<uint32_t>({10, 11, 10, 12});
  const auto encoded =
      nimble::test::Encoder<nimble::DictionaryEncoding<uint32_t>>::encode(
          *buffer_, values);

  NIMBLE_ASSERT_THROW(
      slice(encoded, /*offset=*/1, /*length=*/0), "Cannot slice zero rows.");
}

TYPED_TEST(EncodingSliceTypedTest, materializesRandomRanges) {
  using EncodingType = typename TypeParam::EncodingType;
  constexpr uint32_t kIterations{64};
  std::mt19937 rng{
      0x5eed0000u +
      static_cast<uint32_t>(
          nimble::test::Encoder<EncodingType>::encodingType())};

  for (uint32_t iteration = 0; iteration < kIterations; ++iteration) {
    SCOPED_TRACE(testing::Message() << "iteration=" << iteration);
    const auto rowCount = std::uniform_int_distribution<uint32_t>{1, 128}(rng);
    const auto values =
        this->template makeRandomValuesForEncoding<EncodingType>(rng, rowCount);
    const auto offset =
        std::uniform_int_distribution<uint32_t>{0, rowCount - 1}(rng);
    const auto length =
        std::uniform_int_distribution<uint32_t>{1, rowCount - offset}(rng);

    SCOPED_TRACE(
        testing::Message() << "rowCount=" << rowCount << ", offset=" << offset
                           << ", length=" << length);
    this->template expectFactorySliceMaterializes<EncodingType>(
        values, offset, length);
  }
}

TYPED_TEST(EncodingSliceTypedTest, slicesSliceOfRandomRanges) {
  using EncodingType = typename TypeParam::EncodingType;
  using T = typename EncodingType::cppDataType;
  constexpr uint32_t kIterations{64};
  std::mt19937 rng{
      0x51ce0000u +
      static_cast<uint32_t>(
          nimble::test::Encoder<EncodingType>::encodingType())};

  for (uint32_t iteration = 0; iteration < kIterations; ++iteration) {
    SCOPED_TRACE(testing::Message() << "iteration=" << iteration);
    const auto rowCount = std::uniform_int_distribution<uint32_t>{1, 128}(rng);
    const auto values =
        this->template makeRandomValuesForEncoding<EncodingType>(rng, rowCount);
    const auto offset =
        std::uniform_int_distribution<uint32_t>{0, rowCount - 1}(rng);
    const auto length =
        std::uniform_int_distribution<uint32_t>{1, rowCount - offset}(rng);
    const auto innerOffset =
        std::uniform_int_distribution<uint32_t>{0, length - 1}(rng);
    const auto innerLength =
        std::uniform_int_distribution<uint32_t>{1, length - innerOffset}(rng);
    SCOPED_TRACE(
        testing::Message() << "rowCount=" << rowCount << ", offset=" << offset
                           << ", length=" << length << ", innerOffset="
                           << innerOffset << ", innerLength=" << innerLength);
    const auto encoded =
        nimble::test::Encoder<EncodingType>::encode(*this->buffer_, values);

    // A slice that cuts a run or a block comes back as a SliceEncoding, which
    // the second slice reads.
    const auto sliced = this->slice(encoded, offset, length);
    const auto slicedTwice = this->slice(sliced, innerOffset, innerLength);

    nimble::Vector<T> output{this->pool_.get(), innerLength};
    this->createEncoding(slicedTwice)->materialize(innerLength, output.data());
    EXPECT_EQ(
        std::vector<T>(output.begin(), output.end()),
        this->stdVector(values, offset + innerOffset, innerLength));
  }
}

TEST_F(EncodingSliceTest, huffmanSingleSymbolRangeSlicesToConstant) {
  const auto values = makeVector<uint32_t>({10, 11, 10, 12, 12, 12, 10, 11});
  const auto encoded =
      nimble::test::Encoder<nimble::HuffmanEncoding<uint32_t>>::encode(
          *buffer_, values);

  auto encoding = createEncoding(slice(encoded, /*offset=*/3, /*length=*/3));
  EXPECT_EQ(encoding->encodingType(), nimble::EncodingType::Constant);
  ASSERT_EQ(encoding->rowCount(), 3);
  nimble::Vector<uint32_t> output{pool_.get(), 3};
  encoding->materialize(3, output.data());
  EXPECT_THAT(
      std::vector<uint32_t>(output.begin(), output.end()),
      testing::ElementsAre(12, 12, 12));
}

TEST_F(EncodingSliceTest, materializesNumericRange) {
  const auto values = makeVector<int32_t>({10, 11, 12, 13, 14, 15});
  const auto encoded =
      nimble::test::Encoder<nimble::TrivialEncoding<int32_t>>::encode(
          *buffer_, values);

  const auto sliced = slice(encoded, /*offset=*/2, /*length=*/3);
  EXPECT_NE(sliced.data(), encoded.data());
  auto encoding = createEncoding(sliced);

  EXPECT_EQ(encoding->encodingType(), nimble::EncodingType::Trivial);
  EXPECT_EQ(encoding->dataType(), nimble::DataType::Int32);
  EXPECT_EQ(encoding->rowCount(), 3);

  nimble::Vector<int32_t> output{pool_.get(), 3};
  encoding->materialize(3, output.data());

  const std::vector<int32_t> expected{12, 13, 14};
  EXPECT_EQ(std::vector<int32_t>(output.begin(), output.end()), expected);
}

TEST_F(EncodingSliceTest, fullRangeCopiesToOutputBuffer) {
  const auto values = makeVector<int32_t>({10, 11, 12, 13});
  const auto encoded =
      nimble::test::Encoder<nimble::TrivialEncoding<int32_t>>::encode(
          *buffer_, values);

  const auto sliced = slice(encoded, /*offset=*/0, /*length=*/4);

  EXPECT_NE(sliced.data(), encoded.data());
  EXPECT_EQ(sliced, encoded);
}

TEST_F(EncodingSliceTest, materializesAfterSkip) {
  const auto values = makeVector<int32_t>({10, 11, 12, 13, 14, 15});
  const auto encoded =
      nimble::test::Encoder<nimble::TrivialEncoding<int32_t>>::encode(
          *buffer_, values);

  const auto sliced = slice(encoded, /*offset=*/1, /*length=*/4);
  EXPECT_NE(sliced.data(), encoded.data());

  auto encoding = createEncoding(sliced);
  encoding->skip(2);

  nimble::Vector<int32_t> output{pool_.get(), 2};
  encoding->materialize(2, output.data());

  const std::vector<int32_t> expected{13, 14};
  EXPECT_EQ(std::vector<int32_t>(output.begin(), output.end()), expected);
}

TEST_F(EncodingSliceTest, materializesStringRange) {
  const auto values =
      makeVector<std::string_view>({"alpha", "beta", "gamma", "delta"});
  const auto encoded =
      nimble::test::Encoder<nimble::TrivialEncoding<std::string_view>>::encode(
          *buffer_, values);

  const auto sliced = slice(encoded, /*offset=*/1, /*length=*/2);
  EXPECT_NE(sliced.data(), encoded.data());

  EXPECT_NE(sliced.find("beta"), std::string_view::npos);
  EXPECT_NE(sliced.find("gamma"), std::string_view::npos);
  EXPECT_EQ(sliced.find("alpha"), std::string_view::npos);
  EXPECT_EQ(sliced.find("delta"), std::string_view::npos);

  auto encoding = createEncoding(sliced);

  EXPECT_EQ(encoding->encodingType(), nimble::EncodingType::Trivial);
  EXPECT_EQ(encoding->dataType(), nimble::DataType::String);
  EXPECT_EQ(encoding->rowCount(), 2);

  nimble::Vector<std::string_view> output{pool_.get(), 2};
  encoding->materialize(2, output.data());

  const std::vector<std::string_view> expected{"beta", "gamma"};
  EXPECT_EQ(
      std::vector<std::string_view>(output.begin(), output.end()), expected);
}

TEST_F(EncodingSliceTest, materializesBoolBits) {
  const auto values = makeVector<bool>({true, false, true, true, false});
  const auto encoded =
      nimble::test::Encoder<nimble::TrivialEncoding<bool>>::encode(
          *buffer_, values);

  const auto sliced = slice(encoded, /*offset=*/1, /*length=*/3);
  EXPECT_NE(sliced.data(), encoded.data());

  auto encoding = createEncoding(sliced);

  EXPECT_EQ(encoding->encodingType(), nimble::EncodingType::Trivial);
  EXPECT_EQ(encoding->dataType(), nimble::DataType::Bool);
  EXPECT_EQ(encoding->rowCount(), 3);

  uint64_t bits{0};
  encoding->materializeBoolsAsBits(/*rowCount=*/3, &bits, /*begin=*/0);

  EXPECT_FALSE(velox::bits::isBitSet(&bits, 0));
  EXPECT_TRUE(velox::bits::isBitSet(&bits, 1));
  EXPECT_TRUE(velox::bits::isBitSet(&bits, 2));
}

TEST_F(EncodingSliceTest, materializesConstantRangeWithoutWrapper) {
  const auto values = makeVector<int32_t>({7, 7, 7, 7, 7});
  const auto encoded =
      nimble::test::Encoder<nimble::ConstantEncoding<int32_t>>::encode(
          *buffer_, values);

  const auto sliced = slice(encoded, /*offset=*/2, /*length=*/2);
  EXPECT_NE(sliced.data(), encoded.data());

  auto encoding = createEncoding(sliced);

  EXPECT_EQ(encoding->encodingType(), nimble::EncodingType::Constant);
  EXPECT_EQ(encoding->dataType(), nimble::DataType::Int32);
  EXPECT_EQ(encoding->rowCount(), 2);

  nimble::Vector<int32_t> output{pool_.get(), 2};
  encoding->materialize(2, output.data());

  const std::vector<int32_t> expected{7, 7};
  EXPECT_EQ(std::vector<int32_t>(output.begin(), output.end()), expected);
}

TEST_F(EncodingSliceTest, materializesRleRangeWithoutWrapper) {
  // Runs are [0,2) [2,5) [5,7); rows [2,7) are run-aligned, so the run lengths
  // need no trimming and the slice stays a plain RLE. The mid-run case, which
  // does come back wrapped, is covered by the deferred RLE tests.
  const auto values = makeVector<int32_t>({10, 10, 11, 11, 11, 12, 12});
  const auto encoded =
      nimble::test::Encoder<nimble::RLEEncoding<int32_t>>::encode(
          *buffer_, values);

  const auto sliced = slice(encoded, /*offset=*/2, /*length=*/5);
  EXPECT_NE(sliced.data(), encoded.data());

  auto encoding = createEncoding(sliced);

  EXPECT_EQ(encoding->encodingType(), nimble::EncodingType::RLE);
  EXPECT_EQ(encoding->dataType(), nimble::DataType::Int32);
  EXPECT_EQ(encoding->rowCount(), 5);

  nimble::Vector<int32_t> output{pool_.get(), 5};
  encoding->materialize(5, output.data());

  const std::vector<int32_t> expected{11, 11, 11, 12, 12};
  EXPECT_EQ(std::vector<int32_t>(output.begin(), output.end()), expected);
}

TEST_F(EncodingSliceTest, materializesRleBoolRangeWithoutWrapper) {
  const auto values = makeVector<bool>({false, false, true, true, true, false});
  const auto encoded = nimble::test::Encoder<nimble::RLEEncoding<bool>>::encode(
      *buffer_, values);

  const auto sliced = slice(encoded, /*offset=*/2, /*length=*/3);
  EXPECT_NE(sliced.data(), encoded.data());

  auto encoding = createEncoding(sliced);

  EXPECT_EQ(encoding->encodingType(), nimble::EncodingType::RLE);
  EXPECT_EQ(encoding->dataType(), nimble::DataType::Bool);
  EXPECT_EQ(encoding->rowCount(), 3);

  uint64_t bits{0};
  encoding->materializeBoolsAsBits(/*rowCount=*/3, &bits, /*begin=*/0);

  EXPECT_TRUE(velox::bits::isBitSet(&bits, 0));
  EXPECT_TRUE(velox::bits::isBitSet(&bits, 1));
  EXPECT_TRUE(velox::bits::isBitSet(&bits, 2));
}

TEST_F(EncodingSliceTest, materializesFixedBitWidthRangeWithoutWrapper) {
  const auto values = makeVector<int32_t>({10, 11, 12, 13, 14});
  const auto encoded =
      nimble::test::Encoder<nimble::FixedBitWidthEncoding<int32_t>>::encode(
          *buffer_, values);

  const auto sliced = slice(encoded, /*offset=*/1, /*length=*/3);
  EXPECT_NE(sliced.data(), encoded.data());

  auto encoding = createEncoding(sliced);

  EXPECT_EQ(encoding->encodingType(), nimble::EncodingType::FixedBitWidth);
  EXPECT_EQ(encoding->dataType(), nimble::DataType::Int32);
  EXPECT_EQ(encoding->rowCount(), 3);

  nimble::Vector<int32_t> output{pool_.get(), 3};
  encoding->materialize(3, output.data());

  const std::vector<int32_t> expected{11, 12, 13};
  EXPECT_EQ(std::vector<int32_t>(output.begin(), output.end()), expected);
}

TEST_F(EncodingSliceTest, slicesVarintByCopyingBytes) {
  for (const bool useVarintRowCount : {false, true}) {
    SCOPED_TRACE(
        testing::Message() << "useVarintRowCount=" << useVarintRowCount);
    expectVarintSlicesCopyBytes(
        makeVector<uint64_t>(
            {1'000, 1, 300, 70'000, 5'000'000'000, 2, 300, 301}),
        useVarintRowCount);
    expectVarintSlicesCopyBytes(
        makeVector<int32_t>(
            {-1'000, 5, -2'000'000'000, 7, 2'000'000'000, 0, -1}),
        useVarintRowCount);
    expectVarintSlicesCopyBytes(
        makeVector<float>({1.5F, -2.0F, 1e10F, 0.0F, 3.25F, -1e-3F}),
        useVarintRowCount);
  }
}

TEST_F(EncodingSliceTest, slicesVarintAcrossRowCountPrefixBoundary) {
  constexpr uint32_t kRowCount{130};
  nimble::Vector<uint64_t> values{pool_.get(), kRowCount};
  std::iota(values.begin(), values.end(), uint64_t{0});

  for (const bool useVarintRowCount : {false, true}) {
    SCOPED_TRACE(useVarintRowCount);
    const nimble::Encoding::Options options{
        .useVarintRowCount = useVarintRowCount,
    };
    const auto encoded =
        nimble::test::Encoder<nimble::VarintEncoding<uint64_t>>::encode(
            *buffer_, values, nimble::CompressionType::Uncompressed, options);
    const std::vector<char> storage{encoded.begin(), encoded.end()};
    const std::string_view source{storage.data(), storage.size()};

    for (const uint32_t count : {127, 128}) {
      SCOPED_TRACE(count);
      const auto sliced = nimble::EncodingFactory::slice(
          source, /*offset=*/1, count, *buffer_, options);
      auto encoding = nimble::EncodingFactory{options}.create(
          *pool_, sliced, [](uint32_t /*totalLength*/) { return nullptr; });
      EXPECT_EQ(encoding->encodingType(), nimble::EncodingType::Varint);
      EXPECT_EQ(encoding->rowCount(), count);
      std::vector<uint64_t> output(count);
      encoding->materialize(count, output.data());
      EXPECT_THAT(
          output,
          testing::ElementsAreArray(
              values.begin() + 1, values.begin() + 1 + count));
    }
  }
}

TEST_F(EncodingSliceTest, rejectsVarintSliceOfTruncatedData) {
  const auto values =
      makeVector<uint64_t>({1'000, 1, 300, 70'000, 5'000'000'000, 2, 300, 301});
  const auto encoded =
      nimble::test::Encoder<nimble::VarintEncoding<uint64_t>>::encode(
          *buffer_, values);
  const auto headerSize = nimble::EncodingPrefix::serializedSize(
                              static_cast<uint32_t>(values.size()),
                              /*useVarint=*/false) +
      sizeof(uint64_t);
  {
    const auto truncated = encoded.substr(0, headerSize + 3);
    NIMBLE_ASSERT_FILE_THROW(
        slice(truncated, /*offset=*/5, /*length=*/3),
        "Varint slice range exceeds the encoded data.");
  }
  {
    const std::vector<char> truncated{
        encoded.begin(), encoded.begin() + headerSize + 1};
    const std::string_view truncatedView{truncated.data(), truncated.size()};
    NIMBLE_ASSERT_FILE_THROW(
        slice(truncatedView, /*offset=*/0, /*length=*/1),
        "Varint skip runs past the end of the encoding.");
  }
  {
    std::vector<char> truncated(headerSize + 8, static_cast<char>(0x80));
    std::copy_n(encoded.begin(), headerSize, truncated.begin());
    const std::string_view truncatedView{truncated.data(), truncated.size()};
    NIMBLE_ASSERT_FILE_THROW(
        nimble::VarintEncoding<uint64_t>::slice(
            truncatedView, /*offset=*/0, /*length=*/8, *buffer_, {}),
        "Varint skip runs past the end of the encoding.");
  }
}

TEST_F(EncodingSliceTest, slicesDeltaBlockByCopyingBlocks) {
  constexpr uint16_t kBlockSize{8};
  // 37 rows give four full blocks and a partial last block. The deltas grow so
  // the blocks have different bit widths, and the first block is constant.
  nimble::Vector<int64_t> values{pool_.get()};
  for (int64_t i = 0; i < 37; ++i) {
    values.push_back(i < kBlockSize ? -50 : -50 + i * i * 1'000);
  }
  const auto numRows = static_cast<uint32_t>(values.size());

  for (const bool useVarintRowCount : {false, true}) {
    SCOPED_TRACE(
        testing::Message() << "useVarintRowCount=" << useVarintRowCount);
    const nimble::Encoding::Options options{
        .useVarintRowCount = useVarintRowCount,
        .deltaBlockSize = kBlockSize,
    };
    const auto encoded =
        nimble::test::Encoder<nimble::DeltaBlockEncoding<int64_t>>::encode(
            *buffer_, values, nimble::CompressionType::Uncompressed, options);
    ASSERT_EQ(
        nimble::EncodingPrefix::encodingType(encoded),
        nimble::EncodingType::DeltaBlock);

    for (uint32_t offset = 0; offset < numRows; ++offset) {
      for (uint32_t length = 1; offset + length <= numRows; ++length) {
        SCOPED_TRACE(
            testing::Message() << "offset=" << offset << ", length=" << length);
        const auto sliced = nimble::EncodingFactory::slice(
            encoded, offset, length, *buffer_, options);

        // The slice holds the blocks that cover the range, the same bytes as
        // encoding their rows again, and is wrapped when the range starts or
        // ends inside a block.
        const uint32_t end = offset + length;
        const uint32_t startRow = offset / kBlockSize * kBlockSize;
        const uint32_t endRow = std::min(
            velox::bits::divRoundUp(end, kBlockSize) * kBlockSize, numRows);
        const auto encodedBlocks =
            nimble::test::Encoder<nimble::DeltaBlockEncoding<int64_t>>::encode(
                *buffer_,
                nimble::Vector<int64_t>{
                    pool_.get(),
                    values.begin() + startRow,
                    values.begin() + endRow},
                nimble::CompressionType::Uncompressed,
                options);
        const auto expected = startRow == offset && endRow == end
            ? encodedBlocks
            : nimble::SliceEncoding<int64_t>::wrap(
                  encodedBlocks,
                  offset - startRow,
                  length,
                  *buffer_,
                  /*valueDelta=*/0,
                  options);
        EXPECT_EQ(sliced, expected);

        auto encoding = nimble::EncodingFactory{options}.create(
            *pool_, sliced, /*stringBufferFactory=*/nullptr);
        ASSERT_EQ(encoding->rowCount(), length);
        nimble::Vector<int64_t> output{pool_.get(), length};
        encoding->materialize(length, output.data());
        EXPECT_EQ(
            std::vector<int64_t>(output.begin(), output.end()),
            stdVector(values, offset, length));
      }
    }
  }
}

TEST_F(EncodingSliceTest, rejectsDeltaBlockSliceOfCorruptData) {
  constexpr uint16_t kBlockSize{8};
  constexpr uint32_t kNumBlocks{4};
  const nimble::Encoding::Options options{.deltaBlockSize = kBlockSize};
  nimble::Vector<int64_t> values{pool_.get()};
  for (int64_t i = 0; i < kNumBlocks * kBlockSize; ++i) {
    values.push_back(i * i * 1'000);
  }
  const auto encoded =
      nimble::test::Encoder<nimble::DeltaBlockEncoding<int64_t>>::encode(
          *buffer_, values, nimble::CompressionType::Uncompressed, options);

  // Locates the fields after the prefix: the block size, the block count, a
  // varint base per block, a bit width byte per block, a varint offset per
  // block, and the packed deltas.
  const auto blockSizeIndex = nimble::EncodingPrefix::serializedSize(
      static_cast<uint32_t>(values.size()), /*useVarint=*/false);
  const auto numBlocksIndex = blockSizeIndex + 1;
  const auto blockBasesIndex = numBlocksIndex + 1;
  const auto bitWidthsIndex = static_cast<size_t>(
      nimble::varint::bulkVarintSkip(
          kNumBlocks, encoded.data() + blockBasesIndex) -
      encoded.data());
  const auto blockOffsetsIndex = bitWidthsIndex + kNumBlocks;
  const auto packedDataIndex = static_cast<size_t>(
      nimble::varint::bulkVarintSkip(
          kNumBlocks, encoded.data() + blockOffsetsIndex) -
      encoded.data());

  // Copies the encoding, so that a slice of a truncated copy cannot read past
  // its end into the rest of the encoding.
  const auto copy = [&](size_t size) {
    return std::vector<char>(encoded.begin(), encoded.begin() + size);
  };
  const auto slice =
      [&](const std::vector<char>& data, uint32_t offset, uint32_t length) {
        return nimble::DeltaBlockEncoding<int64_t>::slice(
            {data.data(), data.size()}, offset, length, *buffer_, options);
      };

  {
    NIMBLE_ASSERT_FILE_THROW(
        slice(copy(blockSizeIndex), /*offset=*/0, /*length=*/1),
        "Truncated uint32 varint.");
  }
  {
    auto corrupt = copy(encoded.size());
    corrupt[blockSizeIndex] = 0;
    NIMBLE_ASSERT_FILE_THROW(
        slice(corrupt, /*offset=*/0, /*length=*/1),
        "Invalid DeltaBlock block size.");
  }
  {
    auto corrupt = copy(encoded.size());
    corrupt[numBlocksIndex] = kNumBlocks + 1;
    NIMBLE_ASSERT_FILE_THROW(
        slice(corrupt, /*offset=*/0, /*length=*/1),
        "Invalid DeltaBlock block count.");
  }
  {
    NIMBLE_ASSERT_FILE_THROW(
        slice(copy(blockBasesIndex + 1), /*offset=*/0, /*length=*/1),
        "Varint skip runs past the end of the encoding.");
  }
  {
    NIMBLE_ASSERT_FILE_THROW(
        slice(copy(bitWidthsIndex), /*offset=*/0, /*length=*/1),
        "Truncated DeltaBlock bit widths.");
  }
  {
    NIMBLE_ASSERT_FILE_THROW(
        slice(copy(blockOffsetsIndex), /*offset=*/0, /*length=*/1),
        "Varint skip runs past the end of the encoding.");
  }
  {
    // Moves the deltas of block 1 past the deltas of block 2.
    auto corrupt = copy(encoded.size());
    corrupt[blockOffsetsIndex + 1] = 0x7F;
    NIMBLE_ASSERT_FILE_THROW(
        slice(corrupt, /*offset=*/kBlockSize, /*length=*/kBlockSize),
        "Invalid DeltaBlock block offsets.");
  }
  {
    // Moves the deltas of block 1 to those of block 3, within the packed
    // deltas but past the end of the deltas that a slice of blocks 0 and 1
    // copies.
    auto corrupt = copy(encoded.size());
    corrupt[blockOffsetsIndex + 1] = corrupt[blockOffsetsIndex + 3];
    NIMBLE_ASSERT_FILE_THROW(
        slice(corrupt, /*offset=*/0, /*length=*/2 * kBlockSize),
        "Invalid DeltaBlock block offsets.");
  }
  {
    NIMBLE_ASSERT_FILE_THROW(
        slice(
            copy(packedDataIndex),
            /*offset=*/kBlockSize,
            /*length=*/kBlockSize),
        "Truncated DeltaBlock packed data.");
  }
}

TEST_F(EncodingSliceTest, reselectsChildEncodingsOfRange) {
  // A slice that starts inside a Delta stream re-encodes the range. The child
  // streams of the range are computed from its values, so a child encoding
  // chosen for the source may reject them.
  const nimble::EncodingLayout trivial{
      nimble::EncodingType::Trivial, {}, nimble::CompressionType::Uncompressed};
  const auto dictionary = [](nimble::EncodingType alphabet,
                             nimble::EncodingType indices) {
    return nimble::EncodingLayout{
        nimble::EncodingType::Dictionary,
        {},
        nimble::CompressionType::Uncompressed,
        {
            nimble::EncodingLayout{
                alphabet, {}, nimble::CompressionType::Uncompressed},
            nimble::EncodingLayout{
                indices, {}, nimble::CompressionType::Uncompressed},
        }};
  };
  const auto delta = [&](nimble::EncodingLayout deltas,
                         nimble::EncodingLayout restatements) {
    return nimble::EncodingLayout{
        nimble::EncodingType::Delta,
        {},
        nimble::CompressionType::Uncompressed,
        {std::move(deltas), std::move(restatements), trivial}};
  };
  const auto testSlice = [&](const nimble::EncodingLayout& layout,
                             const nimble::Vector<int64_t>& values,
                             bool sortDictionaryAlphabet,
                             uint32_t offset,
                             uint32_t length) {
    nimble::Encoding::Options writeOptions;
    writeOptions.sortDictionaryAlphabet = sortDictionaryAlphabet;
    const auto encoded = nimble::EncodingFactory::encode<int64_t>(
        std::make_unique<nimble::ReplayedEncodingSelectionPolicy<int64_t>>(
            layout,
            nimble::CompressionOptions{},
            [](nimble::DataType dataType)
                -> std::unique_ptr<nimble::EncodingSelectionPolicyBase> {
              return nimble::ManualEncodingSelectionPolicyFactory{}
                  .createPolicy(dataType);
            }),
        {values.data(), values.size()},
        *buffer_,
        writeOptions);

    auto encoding = createEncoding(slice(encoded, offset, length));
    ASSERT_EQ(encoding->rowCount(), length);
    nimble::Vector<int64_t> output{pool_.get(), length};
    encoding->materialize(length, output.data());
    EXPECT_EQ(
        std::vector<int64_t>(output.begin(), output.end()),
        stdVector(values, offset, length));
  };

  // The writer sorted the alphabet of the deltas, {1, 3, 5}, and stored
  // it as DeltaBlock, which needs non-decreasing values. In first-occurrence
  // order, the alphabet of the deltas of rows [2, 11) is {3, 5, 1}.
  {
    SCOPED_TRACE("DeltaBlock alphabet");
    testSlice(
        delta(
            dictionary(
                nimble::EncodingType::DeltaBlock,
                nimble::EncodingType::Trivial),
            trivial),
        makeVector<int64_t>(
            {100, 105, 106, 109, 114, 115, 50, 55, 56, 59, 64, 65, 70}),
        /*sortDictionaryAlphabet=*/true,
        /*offset=*/2,
        /*length=*/9);
  }

  // The sorted alphabet of the deltas, {1, 2, 3, 4, 5}, is an arithmetic
  // progression, so the writer stored it as Sequence. The deltas of rows
  // [6, 12) hold only {1, 3, 4}, which is not a progression in any order.
  {
    SCOPED_TRACE("Sequence alphabet");
    testSlice(
        delta(
            dictionary(
                nimble::EncodingType::Sequence, nimble::EncodingType::Trivial),
            trivial),
        makeVector<int64_t>(
            {100, 101, 103, 106, 110, 115, 116, 119, 123, 127, 128, 131}),
        /*sortDictionaryAlphabet=*/true,
        /*offset=*/6,
        /*length=*/6);
  }

  // The writer did not sort alphabets. The alphabet of the deltas, {1, 2},
  // first occurs in increasing order, so DeltaBlock can store it. The
  // restatements [50, 50, 30, 30] have alphabet {50, 30} and indices
  // [0, 0, 1, 1], which DeltaBlock can store too. Rows [4, 12) have
  // restatements [51, 30, 30], whose indices decrease once their alphabet is
  // sorted.
  {
    SCOPED_TRACE("DeltaBlock indices of an unsorted alphabet");
    testSlice(
        delta(
            dictionary(
                nimble::EncodingType::DeltaBlock,
                nimble::EncodingType::Trivial),
            dictionary(
                nimble::EncodingType::Trivial,
                nimble::EncodingType::DeltaBlock)),
        makeVector<int64_t>({50, 51, 53, 50, 51, 53, 30, 31, 33, 30, 31, 33}),
        /*sortDictionaryAlphabet=*/false,
        /*offset=*/4,
        /*length=*/8);
  }

  // The restatements [10, 21] are non-decreasing, so DeltaBlock can store them.
  // The first row of a range is a restatement too, so rows [2, 5) have
  // restatements [25, 21].
  {
    SCOPED_TRACE("DeltaBlock restatements");
    testSlice(
        delta(
            trivial,
            nimble::EncodingLayout{
                nimble::EncodingType::DeltaBlock,
                {},
                nimble::CompressionType::Uncompressed}),
        makeVector<int64_t>({10, 20, 25, 21, 30}),
        /*sortDictionaryAlphabet=*/false,
        /*offset=*/2,
        /*length=*/3);
  }

  // The deltas [1, 1, 2, 2, 3, 3] have run lengths [2, 2, 2], which Constant
  // stores. The range cuts the first run, so the deltas of rows [3, 7) have run
  // lengths [1, 2].
  {
    SCOPED_TRACE("Constant run lengths");
    testSlice(
        delta(
            nimble::EncodingLayout{
                nimble::EncodingType::RLE,
                {},
                nimble::CompressionType::Uncompressed,
                {
                    nimble::EncodingLayout{
                        nimble::EncodingType::Constant,
                        {},
                        nimble::CompressionType::Uncompressed},
                    trivial,
                }},
            trivial),
        makeVector<int64_t>({100, 101, 102, 104, 106, 109, 112}),
        /*sortDictionaryAlphabet=*/false,
        /*offset=*/3,
        /*length=*/4);
  }

  // A range of one row has no deltas, and Dictionary rejects an empty stream.
  {
    SCOPED_TRACE("Empty deltas");
    testSlice(
        delta(
            dictionary(
                nimble::EncodingType::Trivial, nimble::EncodingType::Trivial),
            trivial),
        makeVector<int64_t>({100, 105, 106, 109}),
        /*sortDictionaryAlphabet=*/false,
        /*offset=*/2,
        /*length=*/1);
  }
}

TEST_F(EncodingSliceTest, materializesCompressedTrivialRangeWithoutWrapper) {
  nimble::Vector<uint32_t> values{pool_.get()};
  values.resize(1024);
  std::fill(values.begin(), values.end(), 42);
  const auto encoded =
      nimble::test::Encoder<nimble::TrivialEncoding<uint32_t>>::encode(
          *buffer_, values, nimble::CompressionType::Zstd);

  const auto sliced = slice(encoded, /*offset=*/128, /*length=*/3);
  EXPECT_NE(sliced.data(), encoded.data());

  auto encoding = createEncoding(sliced);

  EXPECT_EQ(encoding->encodingType(), nimble::EncodingType::Trivial);
  EXPECT_EQ(encoding->dataType(), nimble::DataType::Uint32);
  EXPECT_EQ(encoding->rowCount(), 3);

  nimble::Vector<uint32_t> output{pool_.get(), 3};
  encoding->materialize(3, output.data());

  const std::vector<uint32_t> expected{42, 42, 42};
  EXPECT_EQ(std::vector<uint32_t>(output.begin(), output.end()), expected);
}

TEST_F(EncodingSliceTest, materializesNativeSliceForBoolEncoding) {
  expectBoolSliceMaterializes<nimble::SparseBoolEncoding>(
      "SparseBool",
      nimble::EncodingType::SparseBool,
      makeVector<bool>({false, true, false, false, true, false}),
      /*offset=*/1,
      /*length=*/3);
}

TEST_F(EncodingSliceTest, materializesNativeSliceForNullableEncoding) {
  const auto values = makeVector<uint32_t>({10, 11, 12, 13, 14, 15});
  const auto nulls = makeVector<bool>({true, true, true, true, true, true});
  const auto encoded =
      nimble::test::Encoder<nimble::NullableEncoding<uint32_t>>::encodeNullable(
          *buffer_, values, nulls);

  const auto sliced = slice(encoded, /*offset=*/2, /*length=*/3);
  EXPECT_NE(sliced.data(), encoded.data());

  auto encoding = createEncoding(sliced);

  EXPECT_EQ(encoding->encodingType(), nimble::EncodingType::Nullable);
  EXPECT_EQ(encoding->dataType(), nimble::DataType::Uint32);
  EXPECT_EQ(encoding->rowCount(), 3);

  nimble::Vector<uint32_t> output{pool_.get(), 3};
  encoding->materialize(3, output.data());

  const std::vector<uint32_t> expected{12, 13, 14};
  EXPECT_EQ(std::vector<uint32_t>(output.begin(), output.end()), expected);
}

TEST_F(EncodingSliceTest, slicesWithValueDelta) {
  const auto sliceWithDelta =
      [&](std::string_view encoded, uint32_t offset, uint32_t length) {
        auto encoding = createEncoding(
            nimble::EncodingFactory::slice(
                encoded,
                offset,
                length,
                /*valueDelta=*/-10,
                *buffer_,
                nimble::Encoding::Options{}));
        std::vector<int32_t> output(length);
        encoding->materialize(length, output.data());
        return output;
      };

  // FixedBitWidth folds the delta into its baseline.
  {
    const auto values = makeVector<int32_t>({10, 11, 12, 13, 14, 15});
    const auto encoded =
        nimble::test::Encoder<nimble::FixedBitWidthEncoding<int32_t>>::encode(
            *buffer_, values);
    EXPECT_EQ(
        sliceWithDelta(encoded, /*offset=*/2, /*length=*/3),
        (std::vector<int32_t>{2, 3, 4}));
  }

  // Sequence folds the delta into its base. Rows 2 to 4 start at 16, so the
  // slice stores base 6 and keeps step 3.
  {
    const auto values = makeVector<int32_t>({10, 13, 16, 19, 22, 25});
    const auto encoded =
        nimble::test::Encoder<nimble::SequenceEncoding<int32_t>>::encode(
            *buffer_, values);
    EXPECT_EQ(
        sliceWithDelta(encoded, /*offset=*/2, /*length=*/3),
        (std::vector<int32_t>{6, 9, 12}));

    const nimble::SliceEncoding<int32_t> wrapper{
        *pool_,
        nimble::EncodingFactory::slice(
            encoded,
            /*offset=*/2,
            /*length=*/3,
            /*valueDelta=*/-10,
            *buffer_,
            nimble::Encoding::Options{})};
    EXPECT_EQ(wrapper.valueDelta(), 0);
    const auto inner = wrapper.innerEncoding();
    ASSERT_EQ(
        nimble::EncodingPrefix::encodingType(inner),
        nimble::EncodingType::Sequence);
    const auto dataOffset =
        nimble::EncodingPrefix::prefixSize(inner, /*useVarint=*/false);
    EXPECT_EQ(
        nimble::SequenceEncoding<int32_t>::readBase(inner, dataOffset),
        uint32_t{6});
    EXPECT_EQ(
        nimble::SequenceEncoding<int32_t>::readStep(inner, dataOffset),
        uint32_t{3});
  }

  // A zero delta returns the slice without a wrapper.
  {
    const auto values = makeVector<int32_t>({10, 11, 12, 13, 14, 15});
    const auto encoded =
        nimble::test::Encoder<nimble::TrivialEncoding<int32_t>>::encode(
            *buffer_, values);
    const auto sliced = nimble::EncodingFactory::slice(
        encoded,
        /*offset=*/2,
        /*length=*/3,
        /*valueDelta=*/0,
        *buffer_,
        nimble::Encoding::Options{});
    EXPECT_EQ(
        nimble::EncodingPrefix::encodingType(sliced),
        nimble::EncodingType::Trivial);
  }

  // RLE cannot absorb the delta, so the reader applies it.
  {
    const auto values = makeVector<int32_t>({10, 10, 11, 11, 12, 12});
    const auto encoded =
        nimble::test::Encoder<nimble::RLEEncoding<int32_t>>::encode(
            *buffer_, values);
    EXPECT_EQ(
        sliceWithDelta(encoded, /*offset=*/1, /*length=*/4),
        (std::vector<int32_t>{0, 1, 1, 2}));
  }

  {
    const auto values = makeVector<double>({1.5, 2.5, 3.5});
    const auto encoded =
        nimble::test::Encoder<nimble::TrivialEncoding<double>>::encode(
            *buffer_, values);
    NIMBLE_ASSERT_THROW(
        nimble::EncodingFactory::slice(
            encoded,
            /*offset=*/0,
            /*length=*/2,
            /*valueDelta=*/-1,
            *buffer_,
            nimble::Encoding::Options{}),
        "A value delta requires an integer stream");
  }
}

TEST_F(EncodingSliceTest, slicesSliceEncodingBySlicingInner) {
  for (const bool useVarintRowCount : {false, true}) {
    SCOPED_TRACE(
        testing::Message() << "useVarintRowCount=" << useVarintRowCount);
    nimble::Encoding::Options options;
    options.useVarintRowCount = useVarintRowCount;
    const auto read = [&](std::string_view encoded, uint32_t numRows) {
      auto encoding = nimble::EncodingFactory{options}.create(
          *pool_, encoded, /*stringBufferFactory=*/nullptr);
      std::vector<int32_t> output(numRows);
      encoding->materialize(numRows, output.data());
      return output;
    };

    // Without a value delta, the slice is the slice of the inner encoding, so
    // slicing again adds no wrapper.
    {
      const auto inner =
          nimble::test::Encoder<nimble::TrivialEncoding<int32_t>>::encode(
              *buffer_,
              makeVector<int32_t>({10, 11, 12, 13, 14, 15, 16, 17}),
              nimble::CompressionType::Uncompressed,
              options);
      const auto wrapped = nimble::SliceEncoding<int32_t>::wrap(
          inner,
          /*offset=*/1,
          /*length=*/6,
          *buffer_,
          /*valueDelta=*/0,
          options);

      const auto sliced = nimble::EncodingFactory::slice(
          wrapped, /*offset=*/2, /*length=*/3, *buffer_, options);

      EXPECT_EQ(
          nimble::EncodingPrefix::encodingType(sliced),
          nimble::EncodingType::Trivial);
      EXPECT_EQ(read(sliced, 3), (std::vector<int32_t>{13, 14, 15}));
    }

    // RLE cannot absorb a value delta, so the wrapper keeps it.
    {
      const auto inner =
          nimble::test::Encoder<nimble::RLEEncoding<int32_t>>::encode(
              *buffer_,
              makeVector<int32_t>({10, 10, 11, 11, 12, 12, 13, 13}),
              nimble::CompressionType::Uncompressed,
              options);
      const auto wrapped = nimble::SliceEncoding<int32_t>::wrap(
          inner,
          /*offset=*/1,
          /*length=*/6,
          *buffer_,
          /*valueDelta=*/-10,
          options);

      const auto sliced = nimble::EncodingFactory::slice(
          wrapped, /*offset=*/2, /*length=*/3, *buffer_, options);

      const nimble::SliceEncoding<int32_t> sliceEncoding{
          *pool_, sliced, /*stringBufferFactory=*/nullptr, options};
      EXPECT_EQ(sliceEncoding.valueDelta(), -10);
      EXPECT_EQ(read(sliced, 3), (std::vector<int32_t>{1, 2, 2}));
    }

    // A SliceEncoding that wraps another one keeps the value delta of each.
    {
      const auto inner =
          nimble::test::Encoder<nimble::RLEEncoding<int32_t>>::encode(
              *buffer_,
              makeVector<int32_t>({10, 10, 11, 11, 12, 12, 13, 13}),
              nimble::CompressionType::Uncompressed,
              options);
      // Rows 1 to 6 shifted by -10 are {0, 1, 1, 2, 2, 3}.
      const auto wrapped = nimble::SliceEncoding<int32_t>::wrap(
          inner,
          /*offset=*/1,
          /*length=*/6,
          *buffer_,
          /*valueDelta=*/-10,
          options);
      // Rows 1 to 4 of those shifted by 3 are {4, 4, 5, 5}.
      const auto wrappedTwice = nimble::SliceEncoding<int32_t>::wrap(
          wrapped,
          /*offset=*/1,
          /*length=*/4,
          *buffer_,
          /*valueDelta=*/3,
          options);

      const auto sliced = nimble::EncodingFactory::slice(
          wrappedTwice, /*offset=*/1, /*length=*/2, *buffer_, options);

      EXPECT_EQ(read(sliced, 2), (std::vector<int32_t>{4, 5}));
    }
  }
}

TEST_F(EncodingSliceTest, slicesSliceEncodingRowByRow) {
  // Runs of 4 rows: 7, 8, 9, ...
  nimble::Vector<int32_t> values{pool_.get()};
  for (int32_t i = 0; i < 32; ++i) {
    values.push_back(7 + i / 4);
  }
  const auto encoded =
      nimble::test::Encoder<nimble::RLEEncoding<int32_t>>::encode(
          *buffer_, values);
  // Rows [2, 26) cut the first and the last run, so the slice keeps both runs
  // whole and wraps them.
  constexpr uint32_t kOffset{2};
  constexpr uint32_t kLength{24};
  const auto sliced = slice(encoded, kOffset, kLength);
  ASSERT_EQ(
      nimble::EncodingPrefix::encodingType(sliced),
      nimble::EncodingType::Slice);

  for (uint32_t row = 0; row < kLength; ++row) {
    SCOPED_TRACE(fmt::format("row {}", row));

    const auto rowSlice = slice(sliced, row, /*length=*/1);

    // The slice of a row holds only the run of that row.
    EXPECT_LT(rowSlice.size(), sliced.size());
    int32_t value{0};
    createEncoding(rowSlice)->materialize(1, &value);
    EXPECT_EQ(value, values[kOffset + row]);
  }
}

TEST_F(EncodingSliceTest, slicesSliceEncodingOfStringsAndBools) {
  {
    const auto inner = nimble::test::
        Encoder<nimble::TrivialEncoding<std::string_view>>::encode(
            *buffer_,
            makeVector<std::string_view>(
                {"alpha", "beta", "gamma", "delta", "epsilon"}));
    const auto wrapped = nimble::SliceEncoding<std::string_view>::wrap(
        inner, /*offset=*/1, /*length=*/3, *buffer_);

    const auto sliced = slice(wrapped, /*offset=*/1, /*length=*/2);

    nimble::Vector<std::string_view> output{pool_.get(), 2};
    createEncoding(sliced)->materialize(2, output.data());
    EXPECT_EQ(
        std::vector<std::string_view>(output.begin(), output.end()),
        (std::vector<std::string_view>{"gamma", "delta"}));
  }

  {
    const auto inner =
        nimble::test::Encoder<nimble::TrivialEncoding<bool>>::encode(
            *buffer_, makeVector<bool>({true, false, false, true, true}));
    const auto wrapped = nimble::SliceEncoding<bool>::wrap(
        inner, /*offset=*/1, /*length=*/3, *buffer_);

    const auto sliced = slice(wrapped, /*offset=*/1, /*length=*/2);

    nimble::Vector<bool> output{pool_.get(), 2};
    createEncoding(sliced)->materialize(2, output.data());
    EXPECT_EQ(
        std::vector<bool>(output.begin(), output.end()),
        (std::vector<bool>{false, true}));
  }
}

TEST_F(EncodingSliceTest, rejectsSliceEncodingSliceOfCorruptData) {
  const auto values = makeVector<int32_t>({10, 11, 12, 13, 14, 15});
  const auto inner =
      nimble::test::Encoder<nimble::TrivialEncoding<int32_t>>::encode(
          *buffer_, values);
  const std::string wrapped{nimble::SliceEncoding<int32_t>::wrap(
      inner, /*offset=*/1, /*length=*/4, *buffer_)};
  constexpr uint32_t kRowOffsetIndex{nimble::EncodingPrefix::kFixedPrefixSize};
  constexpr uint32_t kValueDeltaIndex{kRowOffsetIndex + sizeof(uint32_t)};
  // The zero value delta takes one byte.
  constexpr uint32_t kInnerIndex{kValueDeltaIndex + 1};
  const auto sliceOf = [&](std::string_view encoded) {
    return nimble::EncodingFactory::slice(
        encoded,
        /*offset=*/1,
        /*length=*/2,
        *buffer_,
        nimble::Encoding::Options{});
  };

  // Cuts the prefix of the inner encoding.
  {
    const auto corrupt = wrapped.substr(0, kInnerIndex + 2);
    NIMBLE_ASSERT_FILE_THROW(sliceOf(corrupt), "Truncated encoding prefix.");
  }

  // Changes the data type of the inner encoding.
  {
    auto corrupt = wrapped;
    corrupt[kInnerIndex + nimble::EncodingPrefix::kDataTypeOffset] =
        static_cast<char>(nimble::DataType::Int64);
    NIMBLE_ASSERT_FILE_THROW(
        sliceOf(corrupt),
        "Slice and its inner encoding must have the same data type.");
  }

  // The 4 rows of the wrapper from inner row 3 run past the 6 inner rows.
  {
    auto corrupt = wrapped;
    corrupt[kRowOffsetIndex] = 3;
    NIMBLE_ASSERT_FILE_THROW(
        sliceOf(corrupt),
        "Slice ends past the last row of its inner encoding.");
  }
}

TEST_F(EncodingSliceTest, rejectsOutOfRangeSlice) {
  const auto values = makeVector<int32_t>({10, 11, 12});
  const auto encoded =
      nimble::test::Encoder<nimble::TrivialEncoding<int32_t>>::encode(
          *buffer_, values);

  NIMBLE_ASSERT_THROW(slice(encoded, /*offset=*/2, /*length=*/2), "");
}
