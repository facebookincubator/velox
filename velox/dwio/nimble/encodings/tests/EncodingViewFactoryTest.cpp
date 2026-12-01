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

#include "velox/dwio/nimble/encodings/tests/EncodingViewTestUtils.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <array>
#include <numeric>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

#include "fmt/core.h"
#include "velox/buffer/BufferPool.h"
#include "velox/dwio/nimble/common/tests/GTestUtils.h"
#include "velox/dwio/nimble/encodings/ConstantEncoding.h"
#include "velox/dwio/nimble/encodings/DeltaBlockEncoding.h"
#include "velox/dwio/nimble/encodings/DictionaryEncoding.h"
#include "velox/dwio/nimble/encodings/EliasFanoEncoding.h"
#include "velox/dwio/nimble/encodings/FixedBitWidthEncoding.h"
#include "velox/dwio/nimble/encodings/ForEncoding.h"
#include "velox/dwio/nimble/encodings/MainlyConstantEncoding.h"
#include "velox/dwio/nimble/encodings/NullableEncoding.h"
#include "velox/dwio/nimble/encodings/PartitionedEliasFanoEncoding.h"
#include "velox/dwio/nimble/encodings/RLEEncoding.h"
#include "velox/dwio/nimble/encodings/SparseBoolEncoding.h"
#include "velox/dwio/nimble/encodings/TrivialEncoding.h"
#include "velox/dwio/nimble/encodings/VarintEncoding.h"
#include "velox/dwio/nimble/encodings/common/EncodingFactory.h"
#include "velox/dwio/nimble/encodings/common/EncodingLayout.h"
#include "velox/dwio/nimble/encodings/common/EncodingPrimitives.h"
#include "velox/dwio/nimble/encodings/selection/EncodingSelectionPolicy.h"
#include "velox/dwio/nimble/encodings/subintsplit/SplitBoundaries.h"
#include "velox/dwio/nimble/encodings/tests/EncodingLayoutTestHelper.h"

using namespace facebook;

using EncodingViewFactoryTest = nimble::test::EncodingViewTest;

TEST_P(
    EncodingViewFactoryTest,
    supportsEncodingViewMatchesViewableEncodingSet) {
  const std::vector<nimble::EncodingType> supportedEncodings{
      nimble::EncodingType::Sentinel,
      nimble::EncodingType::Nullable,
      nimble::EncodingType::Constant,
      nimble::EncodingType::Trivial,
      nimble::EncodingType::MainlyConstant,
      nimble::EncodingType::ALP,
      nimble::EncodingType::ALPRD,
      nimble::EncodingType::FixedBitWidth,
      nimble::EncodingType::Dictionary,
      nimble::EncodingType::SharedDictionary,
      nimble::EncodingType::SparseBool,
      nimble::EncodingType::RLE,
      nimble::EncodingType::FOR,
      nimble::EncodingType::DeltaBlock,
      nimble::EncodingType::EliasFano,
      nimble::EncodingType::PartitionedEliasFano,
      nimble::EncodingType::Sequence,
      nimble::EncodingType::Reversed,
      nimble::EncodingType::Huffman,
      nimble::EncodingType::PFOR,
      nimble::EncodingType::SimdForBitpack,
      nimble::EncodingType::BlockBitPacking,
      nimble::EncodingType::BlockBitPackingV2,
      nimble::EncodingType::SubIntSplit,
      nimble::EncodingType::Varint,
      nimble::EncodingType::Fsst};
  for (const auto encodingType : supportedEncodings) {
    SCOPED_TRACE(fmt::format("encodingType={}", encodingType));
    EXPECT_TRUE(nimble::supportsEncodingView(encodingType));
  }

  const std::vector<nimble::EncodingType> unsupportedEncodings{
      nimble::EncodingType::Delta,
      nimble::EncodingType::Prefix,
      nimble::EncodingType::FrequencyPartition,
      nimble::kRemovedBitRangeSplitEncodingType};
  for (const auto encodingType : unsupportedEncodings) {
    SCOPED_TRACE(fmt::format("encodingType={}", encodingType));
    EXPECT_FALSE(nimble::supportsEncodingView(encodingType));
  }
}

TEST_P(EncodingViewFactoryTest, readsNullableEncoding) {
  const auto values = makeVector({10, 30, 50});
  const auto nonNulls = makeVector({true, false, true, false, true});
  const std::array<int32_t, 5> expectedValues{10, 0, 30, 0, 50};
  const std::array<bool, 5> expectedNulls{false, true, false, true, false};

  for (const auto useVarint : {false, true}) {
    SCOPED_TRACE(fmt::format("useVarint={}", useVarint));
    const nimble::Encoding::Options options{
        .useVarintRowCount = useVarint,
        .cacheEncodingView = cacheEncodingView(),
    };
    const auto verify = [&](std::string_view serialized) {
      auto view = nimble::createEncodingView(serialized, pool_.get(), options);
      ASSERT_EQ(view->rowCount(), static_cast<uint32_t>(expectedValues.size()));
      std::array<bool, 5> actualNulls{};
      std::array<int32_t, 5> actualValues{};
      const std::array<nimble::RowRange, 1> ranges{
          nimble::RowRange{0, static_cast<uint32_t>(expectedValues.size())}};
      const auto numNonNull = view->read(
          ranges,
          [&](uint32_t outputIndex) { actualNulls[outputIndex] = true; },
          /*addStringBuffer=*/nullptr,
          actualValues.data());
      EXPECT_EQ(numNonNull, 3);
      EXPECT_EQ(actualValues, expectedValues);
      EXPECT_EQ(actualNulls, expectedNulls);
    };

    verify(
        nimble::test::Encoder<nimble::NullableEncoding<int32_t>>::
            encodeNullable(
                *buffer_,
                values,
                nonNulls,
                nimble::CompressionType::Uncompressed,
                options));
  }
}

TEST_P(EncodingViewFactoryTest, readsCompressedTrivialEncoding) {
  const nimble::Encoding::Options options{
      .cacheEncodingView = cacheEncodingView()};
  nimble::Vector<int32_t> values{pool_.get()};
  for (auto i = 0; i < 4'096; ++i) {
    values.push_back(i % 17);
  }
  auto serialized =
      nimble::test::Encoder<nimble::TrivialEncoding<int32_t>>::encode(
          *buffer_, values, nimble::CompressionType::Zstd, options);

  auto view = nimble::createEncodingView(serialized, pool_.get(), options);
  ASSERT_EQ(view->rowCount(), values.size());
  for (uint32_t row{0}; row < values.size(); ++row) {
    SCOPED_TRACE(row);
    int32_t value{0};
    view->readAt(row, &value);
    EXPECT_EQ(value, row % 17);
  }
}

TEST_P(EncodingViewFactoryTest, boolViewsCountValuesBefore) {
  // Mostly-false and mostly-true streams make SparseBool store either value as
  // the sparse one.
  struct Pattern {
    const char* name;
    bool (*value)(uint32_t row);
  };
  const std::vector<Pattern> patterns = {
      {"mostlyFalse", [](uint32_t row) { return row % 37 == 5; }},
      {"mostlyTrue", [](uint32_t row) { return row % 37 != 5; }},
      {"alternating", [](uint32_t row) { return row % 2 == 0; }},
      {"runs", [](uint32_t row) { return (row / 50) % 2 == 0; }},
      {"allFalse", [](uint32_t) { return false; }},
  };

  const auto check = [&]<typename Encoding>(const char* encodingName) {
    for (const auto& pattern : patterns) {
      for (const uint32_t numRows : {1U, 64U, 200U, 9'000U}) {
        SCOPED_TRACE(
            fmt::format(
                "encoding={}, pattern={}, numRows={}",
                encodingName,
                pattern.name,
                numRows));
        nimble::Vector<bool> values{pool_.get()};
        for (uint32_t row = 0; row < numRows; ++row) {
          values.push_back(pattern.value(row));
        }
        const auto serialized =
            nimble::test::Encoder<Encoding>::encode(*buffer_, values);
        const auto view = nimble::detail::createTypedEncodingView<bool>(
            serialized,
            pool_.get(),
            nimble::Encoding::Options{
                .cacheEncodingView = cacheEncodingView()});
        ASSERT_EQ(view->rowCount(), numRows);

        // Checks a sample of the end rows when the stream spans several
        // blocks of the default count.
        const uint32_t stride = numRows > 1'000 ? 499 : 1;
        uint32_t numTrue{0};
        for (uint32_t end = 0; end <= numRows; ++end) {
          if (end % stride == 0 || end == numRows) {
            EXPECT_EQ(view->count(end, /*value=*/true), numTrue);
            EXPECT_EQ(view->count(end, /*value=*/false), end - numTrue);
          }
          if (end < numRows) {
            numTrue += values[end] ? 1 : 0;
          }
        }
        std::vector<char> range(numRows);
        view->read(0, numRows, reinterpret_cast<bool*>(range.data()));
        for (uint32_t row = 0; row < numRows; ++row) {
          EXPECT_EQ(static_cast<bool>(range[row]), values[row]);
          EXPECT_EQ(view->readAt(row), values[row]);
        }
      }
    }
  };
  check.operator()<nimble::SparseBoolEncoding>("SparseBool");
  check.operator()<nimble::TrivialEncoding<bool>>("Trivial");
  check.operator()<nimble::RLEEncoding<bool>>("RLE");
}

TEST_P(EncodingViewFactoryTest, countsIntegerValues) {
  constexpr uint32_t kNumRows{3'000};
  nimble::Vector<uint32_t> values{pool_.get()};
  for (uint32_t row = 0; row < kNumRows; ++row) {
    values.push_back(row % 7);
  }
  const auto serialized =
      nimble::test::Encoder<nimble::TrivialEncoding<uint32_t>>::encode(
          *buffer_, values);
  const auto view = nimble::detail::createTypedEncodingView<uint32_t>(
      serialized,
      pool_.get(),
      nimble::Encoding::Options{.cacheEncodingView = cacheEncodingView()});

  // The rows span several blocks of the default count, so the sampled ends fall
  // inside blocks and on their edges. The expected count grows by one for each
  // written row that equals the value.
  uint32_t numThrees{0};
  for (uint32_t end = 0; end <= kNumRows; ++end) {
    if (end % 499 == 0 || end == kNumRows) {
      SCOPED_TRACE(fmt::format("end={}", end));
      EXPECT_EQ(view->count(end, /*value=*/3), numThrees);
    }
    if (end < kNumRows) {
      numThrees += values[end] == 3 ? 1 : 0;
    }
  }

  // An end past the row count is rejected.
  NIMBLE_ASSERT_THROW(
      view->count(kNumRows + 1, /*value=*/3), "(3001 vs. 3000)");
}

TEST_P(EncodingViewFactoryTest, sumsIntegerValues) {
  constexpr uint32_t kNumRows{3'000};
  nimble::Vector<uint32_t> values{pool_.get()};
  std::vector<uint64_t> sumsBefore{0};
  for (uint32_t row = 0; row < kNumRows; ++row) {
    values.push_back(row % 13 + 1);
    sumsBefore.emplace_back(sumsBefore.back() + values[row]);
  }
  const auto serialized =
      nimble::test::Encoder<nimble::TrivialEncoding<uint32_t>>::encode(
          *buffer_, values);
  const auto view = nimble::detail::createTypedEncodingView<uint32_t>(
      serialized,
      pool_.get(),
      nimble::Encoding::Options{.cacheEncodingView = cacheEncodingView()});

  {
    // The ranges start and end on both sides of a block boundary, and some are
    // empty.
    const std::vector<std::pair<uint32_t, uint32_t>> ranges{
        {0, 0},
        {5, 5},
        {0, 1},
        {1'023, 1'025},
        {1'024, 2'048},
        {7, 2'999},
        {0, kNumRows},
        {kNumRows, kNumRows}};
    for (const auto& [begin, end] : ranges) {
      SCOPED_TRACE(fmt::format("begin={}, end={}", begin, end));
      // The sums before the two ends were built while writing the values, so
      // their difference is the sum of the range.
      EXPECT_EQ(view->sum(begin, end), sumsBefore[end] - sumsBefore[begin]);
    }
    // A range that ends before it begins, and one that ends past the row
    // count, are rejected.
    NIMBLE_ASSERT_THROW(view->sum(5, 4), "(5 vs. 4)");
    NIMBLE_ASSERT_THROW(view->sum(0, kNumRows + 1), "(3001 vs. 3000)");
  }

  {
    // The indices are unordered and repeated.
    const std::vector<uint32_t> indices{
        2'500, 0, 7, 2'500, 1'024, kNumRows, 1'023};
    std::vector<uint64_t> actual(indices.size());
    view->sum(indices, actual.data());
    // Each result is the sum before its index, in the order the indices were
    // given, although the view reads the rows once in ascending order.
    std::vector<uint64_t> expected;
    expected.reserve(indices.size());
    for (const auto index : indices) {
      expected.emplace_back(sumsBefore[index]);
    }
    EXPECT_EQ(actual, expected);

    // An index past the row count is rejected.
    const std::vector<uint32_t> pastRowCount{kNumRows + 1};
    NIMBLE_ASSERT_THROW(
        view->sum(pastRowCount, actual.data()), "(3001 vs. 3000)");
  }
}

TEST_P(EncodingViewFactoryTest, rejectsNonBoolStreamAsBoolView) {
  nimble::Vector<int32_t> values{pool_.get()};
  for (int32_t row = 0; row < 10; ++row) {
    values.push_back(row);
  }
  const auto serialized =
      nimble::test::Encoder<nimble::TrivialEncoding<int32_t>>::encode(
          *buffer_, values);
  NIMBLE_ASSERT_THROW(
      nimble::detail::createTypedEncodingView<bool>(
          serialized,
          pool_.get(),
          nimble::Encoding::Options{.cacheEncodingView = cacheEncodingView()}),
      "A bool encoding view requires a bool stream.");
}

TEST_P(EncodingViewFactoryTest, readsSubIntSplitEncoding) {
  const std::vector<uint64_t> values{
      0x299aff8ca62b0001,
      0x299be75117820001,
      0x0999c1e5b8460001,
      0x299f100bfa830002,
  };
  const std::vector<nimble::subintsplit::SectionPlan> segments{
      {.bitStart = 0, .bitEnd = 15},
      {.bitStart = 16, .bitEnd = 58},
      {.bitStart = 59, .bitEnd = 63},
  };
  std::vector<std::optional<const nimble::EncodingLayout>> children(
      segments.size());
  nimble::EncodingLayout layout{
      nimble::EncodingType::SubIntSplit,
      nimble::EncodingLayout::Config{
          nimble::subintsplit::makePreserveSplitConfig(segments)},
      nimble::CompressionType::Uncompressed,
      std::move(children)};
  const nimble::EncodingSelectionPolicyCreator leafPolicyCreator =
      [](nimble::DataType dataType)
      -> std::unique_ptr<nimble::EncodingSelectionPolicyBase> {
    auto readFactors = nimble::ManualEncodingSelectionPolicyFactory::
        defaultEncodingReadFactors();
    readFactors.erase(
        std::remove_if(
            readFactors.begin(),
            readFactors.end(),
            [](const auto& factor) {
              return factor.first == nimble::EncodingType::Varint;
            }),
        readFactors.end());
    return nimble::ManualEncodingSelectionPolicyFactory{
        std::move(readFactors), std::nullopt}
        .createPolicy(dataType);
  };
  const auto encoded = nimble::EncodingFactory::encode<uint64_t>(
      std::make_unique<nimble::ReplayedEncodingSelectionPolicy<uint64_t>>(
          std::move(layout), std::nullopt, leafPolicyCreator),
      values,
      *buffer_);

  const auto captured = nimble::EncodingLayoutCapture::capture(encoded, {});
  EXPECT_EQ(captured.encodingType(), nimble::EncodingType::SubIntSplit);
  EXPECT_EQ(captured.childrenCount(), segments.size());
  EXPECT_EQ(
      captured.config().get(
          std::string(nimble::subintsplit::kSplitBoundariesConfigKey)),
      "0-15;16-58;59-63");

  auto view = nimble::createEncodingView(
      encoded, pool_.get(), {.cacheEncodingView = cacheEncodingView()});
  EXPECT_EQ(view->rowCount(), values.size());
  for (uint32_t row{0}; row < values.size(); ++row) {
    uint64_t actual{0};
    view->readAt(row, &actual);
    EXPECT_EQ(actual, values[row]);
  }

  const std::vector<uint32_t> indices{3, 0, 2, 2};
  std::vector<uint64_t> actual(indices.size());
  view->readAt(indices, actual.data());
  EXPECT_EQ(
      actual,
      (std::vector<uint64_t>{values[3], values[0], values[2], values[2]}));
}

TEST_P(EncodingViewFactoryTest, rebindsConstantViews) {
  expectRebinds<nimble::ConstantEncoding<int32_t>>(
      {makeVector({7, 7, 7}),
       makeVector({9, 9}),
       makeVector({-1, -1, -1, -1})});
  expectRebinds<nimble::ConstantEncoding<std::string_view>>(
      {makeVector<std::string_view>({"alpha", "alpha"}),
       makeVector<std::string_view>({"beta", "beta", "beta"})});
}

TEST_P(EncodingViewFactoryTest, rebindsTrivialViews) {
  expectRebinds<nimble::TrivialEncoding<int64_t>>(
      {makeVector<int64_t>({1, 2, 3}),
       makeVector<int64_t>({4, 5}),
       makeVector<int64_t>({6, 7, 8, 9})});
  expectRebinds<nimble::TrivialEncoding<float>>(
      {makeVector({1.0f, 2.5f}), makeVector({3.5f, 4.0f, 5.5f})});
  expectRebinds<nimble::TrivialEncoding<bool>>(
      {makeVector({true, false, true}),
       makeVector({false, false}),
       makeVector({true})});
  expectRebinds<nimble::TrivialEncoding<std::string_view>>(
      {makeVector<std::string_view>({"a", "bb"}),
       makeVector<std::string_view>({"ccc", "dddd", "a"}),
       makeVector<std::string_view>({"bb"})});
}

TEST_P(EncodingViewFactoryTest, rebindsTrivialViewsAcrossCompression) {
  // Zstd compresses these values.
  nimble::Vector<int32_t> compressible{pool_.get()};
  for (auto i = 0; i < 4'096; ++i) {
    compressible.push_back(i % 17);
  }
  const auto small = makeVector({5, 6, 7});
  velox::BufferPool bufferPool{velox::BufferPool::kDefaultCapacity};
  const nimble::Encoding::Options options{
      .bufferPool = &bufferPool,
      .cacheEncodingView = cacheEncodingView(),
  };
  using Encoder = nimble::test::Encoder<nimble::TrivialEncoding<int32_t>>;
  const auto compressed = Encoder::encode(
      *buffer_, compressible, nimble::CompressionType::Zstd, options);
  const auto uncompressed = Encoder::encode(
      *buffer_, small, nimble::CompressionType::Uncompressed, options);
  {
    // A rebind returns the payload that the view decompressed for its previous
    // encoding to the buffer pool.
    auto view = nimble::createEncodingView(compressed, pool_.get(), options);
    ASSERT_EQ(bufferPool.size(), 0);
    ASSERT_TRUE(view->rebind(uncompressed, options));
    EXPECT_EQ(bufferPool.size(), 1);
  }
  expectEncodedRebinds<int32_t>(
      {compressed, uncompressed, compressed, compressed},
      {compressible, small, compressible, compressible},
      options);
}

TEST_P(EncodingViewFactoryTest, rebindsFixedBitWidthViews) {
  expectRebinds<nimble::FixedBitWidthEncoding<uint32_t>>(
      {makeVector<uint32_t>({1, 2, 3, 4}),
       makeVector<uint32_t>({100, 200}),
       makeVector<uint32_t>({70'000, 1, 2})});
}

TEST_P(EncodingViewFactoryTest, rebindsVarintViews) {
  expectRebinds<nimble::VarintEncoding<uint32_t>>(
      {makeVector<uint32_t>({1, 300, 70'000}),
       makeVector<uint32_t>({5, 6}),
       makeVector<uint32_t>({1u << 30, 0})});
}

TEST_P(EncodingViewFactoryTest, rebindsDictionaryViews) {
  expectRebinds<nimble::DictionaryEncoding<int64_t>>(
      {makeVector<int64_t>({10, 20, 10, 20, 10}),
       makeVector<int64_t>({30, 40, 30, 30}),
       makeVector<int64_t>({50, 50, 60})});
  expectRebinds<nimble::DictionaryEncoding<std::string_view>>(
      {makeVector<std::string_view>({"x", "yy", "x"}),
       makeVector<std::string_view>({"zzz", "zzz", "yy"})});
}

TEST_P(EncodingViewFactoryTest, rebindsMainlyConstantViews) {
  expectRebinds<nimble::MainlyConstantEncoding<int32_t>>(
      {makeVector({5, 5, 5, 5, 9, 5, 5, 5}),
       makeVector({1, 1, 1, 2, 1, 1, 1, 1, 1, 3}),
       makeVector({4, 4, 8, 4})});
}

TEST_P(EncodingViewFactoryTest, rebindsRleViews) {
  expectRebinds<nimble::RLEEncoding<int32_t>>(
      {randomRleInt32(/*seed=*/1),
       randomRleInt32(/*seed=*/2),
       makeVector({3, 3, 3, 7})});
  expectRebinds<nimble::RLEEncoding<bool>>(
      {randomRleBool(/*seed=*/1),
       randomRleBool(/*seed=*/2),
       makeVector({true, true, false})});
}

TEST_P(EncodingViewFactoryTest, rebindsSparseBoolViews) {
  expectRebinds<nimble::SparseBoolEncoding>(
      {makeVector({false, true, false, false, false, true}),
       makeVector({true, true, false, true}),
       makeVector({false, false, true})});
}

TEST_P(EncodingViewFactoryTest, rebindsDeltaBlockViews) {
  expectRebinds<nimble::DeltaBlockEncoding<int32_t>>(
      {makeVector<int32_t>({-10, -9, -9, -1, 0, 2}),
       makeVector<int32_t>({5, 7, 100}),
       makeVector<int32_t>({3, 3, 3, 3})});
}

TEST_P(EncodingViewFactoryTest, rebindsEliasFanoViews) {
  expectRebinds<nimble::EliasFanoEncoding<uint64_t>>(
      {makeVector<uint64_t>({1, 5, 9, 100}),
       makeVector<uint64_t>({0, 0, 7}),
       makeVector<uint64_t>({1'000, 2'000, 3'000, 4'000, 5'000})});
}

TEST_P(EncodingViewFactoryTest, rebindsPartitionedEliasFanoViews) {
  expectRebinds<nimble::PartitionedEliasFanoEncoding<uint32_t>>(
      {makeVector<uint32_t>({1, 2, 3, 0, 1, 2}),
       makeVector<uint32_t>({10, 20, 30}),
       makeVector<uint32_t>({5, 5, 6, 7})});
}

TEST_P(EncodingViewFactoryTest, rebindsNullableViews) {
  using Encoder = nimble::test::Encoder<nimble::NullableEncoding<int32_t>>;
  const nimble::Encoding::Options options{
      .cacheEncodingView = cacheEncodingView()};
  const nimble::Encoding::Options otherOptions{
      .cacheEncodingView = !cacheEncodingView()};
  const auto encode = [&](const nimble::Vector<int32_t>& values,
                          const nimble::Vector<bool>& nonNulls) {
    return Encoder::encodeNullable(
        *buffer_,
        values,
        nonNulls,
        nimble::CompressionType::Uncompressed,
        options);
  };
  // Reads every row of 'view' as a range and as selected rows, and returns
  // the rows of the range, std::nullopt for a null row.
  const auto readRows = [&](const nimble::EncodingView& view) {
    const auto numRows = view.rowCount();
    std::vector<int32_t> values(numRows);
    std::vector<uint8_t> nulls(numRows);
    const std::array<nimble::RowRange, 1> ranges{nimble::RowRange{0, numRows}};
    const auto numNonNulls = view.read(
        ranges,
        [&](uint32_t outputIndex) { nulls[outputIndex] = 1; },
        /*addStringBuffer=*/nullptr,
        values.data());
    std::vector<std::optional<int32_t>> rows;
    rows.reserve(numRows);
    for (uint32_t row{0}; row < numRows; ++row) {
      rows.push_back(
          nulls[row] != 0 ? std::nullopt : std::optional<int32_t>{values[row]});
    }

    std::vector<uint32_t> selected(numRows);
    std::iota(selected.begin(), selected.end(), 0);
    std::vector<int32_t> selectedValues(numRows);
    std::vector<uint8_t> selectedNulls(numRows);
    EXPECT_EQ(
        view.read(
            std::span<const uint32_t>{selected},
            [&](uint32_t outputIndex) { selectedNulls[outputIndex] = 1; },
            /*addStringBuffer=*/nullptr,
            selectedValues.data()),
        numNonNulls);
    EXPECT_EQ(selectedNulls, nulls);
    for (uint32_t row{0}; row < numRows; ++row) {
      if (nulls[row] == 0) {
        EXPECT_EQ(selectedValues[row], values[row]) << "row " << row;
      }
    }
    return rows;
  };

  const auto first =
      encode(makeVector({1, 2}), makeVector({true, false, true}));
  const auto second = encode(
      makeVector({7, 8, 9}), makeVector({false, true, true, false, true}));
  const auto third = encode(makeVector({4, 5}), makeVector({true, true}));
  auto view = nimble::createEncodingView(first, pool_.get(), options);
  EXPECT_THAT(readRows(*view), ::testing::ElementsAre(1, std::nullopt, 2));

  // A view rebinds with the other cache setting too.
  ASSERT_TRUE(view->rebind(second, otherOptions));
  EXPECT_THAT(
      readRows(*view),
      ::testing::ElementsAre(std::nullopt, 7, 8, std::nullopt, 9));

  ASSERT_TRUE(view->rebind(third, options));
  EXPECT_THAT(readRows(*view), ::testing::ElementsAre(4, 5));
}

TEST_P(EncodingViewFactoryTest, rebindsSubIntSplitViews) {
  const nimble::Encoding::Options options{
      .cacheEncodingView = cacheEncodingView()};
  // Encodes 'values' with a section for each of 'sections'.
  const auto encode =
      [&](const nimble::Vector<uint64_t>& values,
          const std::vector<nimble::subintsplit::SectionPlan>& sections) {
        std::vector<std::optional<const nimble::EncodingLayout>> children(
            sections.size());
        const auto encoded = nimble::encodeFromCustomLayout<uint64_t>(
            nimble::EncodingLayout{
                nimble::EncodingType::SubIntSplit,
                nimble::EncodingLayout::Config{
                    nimble::subintsplit::makePreserveSplitConfig(sections)},
                nimble::CompressionType::Uncompressed,
                std::move(children)},
            std::span<const uint64_t>{values.data(), values.size()},
            *buffer_,
            options);
        EXPECT_EQ(
            nimble::EncodingLayoutCapture::capture(encoded, {}).childrenCount(),
            sections.size());
        return encoded;
      };
  const auto threeSectionValues = makeVector<uint64_t>(
      {0x299aff8ca62b0001,
       0x299be75117820001,
       0x0999c1e5b8460001,
       0x299f100bfa830002});
  const std::vector<nimble::subintsplit::SectionPlan> threeSections{
      {.bitStart = 0, .bitEnd = 15},
      {.bitStart = 16, .bitEnd = 58},
      {.bitStart = 59, .bitEnd = 63},
  };
  const auto twoSectionValues = makeVector<uint64_t>(
      {0x0000000100000002, 0x0000000300000004, 0x0000000500000006});
  const std::vector<nimble::subintsplit::SectionPlan> twoSections{
      {.bitStart = 0, .bitEnd = 31},
      {.bitStart = 32, .bitEnd = 63},
  };
  expectEncodedRebinds<uint64_t>(
      {encode(threeSectionValues, threeSections),
       encode(twoSectionValues, twoSections),
       encode(threeSectionValues, threeSections)},
      {threeSectionValues, twoSectionValues, threeSectionValues},
      options);
}

TEST_P(EncodingViewFactoryTest, rebindsViewsWhoseNestedEncodingsChange) {
  const nimble::Encoding::Options options{
      .cacheEncodingView = cacheEncodingView()};
  const auto values = makeVector({10, 20, 10, 30, 20, 10, 10, 10});
  const auto otherValues = makeVector({5, 5, 6, 5, 7, 5});
  const auto encode = [&](const nimble::EncodingLayout& layout,
                          const nimble::Vector<int32_t>& data) {
    return nimble::encodeFromCustomLayout<int32_t>(
        layout,
        std::span<const int32_t>{data.data(), data.size()},
        *buffer_,
        options);
  };
  {
    // BlockBitPacking views do not rebind, so the indices get a new view.
    SCOPED_TRACE("Dictionary");
    expectEncodedRebinds<int32_t>(
        {encode(
             nimble::DictionaryEnc{.indices = nimble::FixedBitWidthEnc{}},
             values),
         encode(
             nimble::DictionaryEnc{
                 .alphabet = nimble::FixedBitWidthEnc{},
                 .indices = nimble::BlockBitPackingEnc{}},
             otherValues),
         encode(nimble::DictionaryEnc{}, values)},
        {values, otherValues, values},
        options);
  }
  {
    SCOPED_TRACE("MainlyConstant");
    expectEncodedRebinds<int32_t>(
        {encode(
             nimble::MainlyConstantEnc{
                 .otherValues = nimble::BlockBitPackingEnc{}},
             values),
         encode(
             nimble::MainlyConstantEnc{
                 .otherValues = nimble::FixedBitWidthEnc{}},
             otherValues),
         encode(nimble::MainlyConstantEnc{}, values)},
        {values, otherValues, values},
        options);
  }
  {
    SCOPED_TRACE("RLE");
    expectEncodedRebinds<int32_t>(
        {encode(nimble::RLEEnc{.runValues = nimble::DictionaryEnc{}}, values),
         encode(
             nimble::RLEEnc{.runLengths = nimble::FixedBitWidthEnc{}},
             otherValues),
         encode(nimble::RLEEnc{}, values)},
        {values, otherValues, values},
        options);
  }
}

TEST_P(EncodingViewFactoryTest, rebindsWithTheOtherCacheSetting) {
  const nimble::Encoding::Options options{
      .cacheEncodingView = cacheEncodingView()};
  const nimble::Encoding::Options otherOptions{
      .cacheEncodingView = !cacheEncodingView()};
  // Encodes 'firstValues' and 'secondValues' as Encoding, rebinds a view over
  // the first to the second with the other cache setting, then back to the
  // first, and checks every read after each rebind.
  const auto expectRebindsAcrossSettings =
      [&]<typename Encoding>(
          const nimble::Vector<typename Encoding::cppDataType>& firstValues,
          const nimble::Vector<typename Encoding::cppDataType>& secondValues) {
        using Encoder = nimble::test::Encoder<Encoding>;
        const auto first = Encoder::encode(
            *buffer_,
            firstValues,
            nimble::CompressionType::Uncompressed,
            options);
        const auto second = Encoder::encode(
            *buffer_,
            secondValues,
            nimble::CompressionType::Uncompressed,
            options);
        auto view = nimble::createEncodingView(first, pool_.get(), options);
        ASSERT_TRUE(view->rebind(second, otherOptions));
        std::vector<uint32_t> rows(secondValues.size());
        std::iota(rows.begin(), rows.end(), 0);
        expectViewReads(*view, secondValues, rows);

        ASSERT_TRUE(view->rebind(first, options));
        rows.resize(firstValues.size());
        std::iota(rows.begin(), rows.end(), 0);
        expectViewReads(*view, firstValues, rows);
      };
  {
    SCOPED_TRACE("Trivial strings");
    expectRebindsAcrossSettings
        .template operator()<nimble::TrivialEncoding<std::string_view>>(
            makeVector<std::string_view>({"a", "bb", "ccc"}),
            makeVector<std::string_view>({"dddd", "e"}));
  }
  {
    SCOPED_TRACE("Varint");
    expectRebindsAcrossSettings
        .template operator()<nimble::VarintEncoding<uint32_t>>(
            makeVector<uint32_t>({1, 300, 70'000}),
            makeVector<uint32_t>({1u << 30, 0}));
  }
  {
    SCOPED_TRACE("MainlyConstant");
    expectRebindsAcrossSettings
        .template operator()<nimble::MainlyConstantEncoding<int32_t>>(
            makeVector({5, 5, 5, 5, 9, 5, 5, 5}),
            makeVector({1, 1, 1, 2, 1, 1, 1, 1, 1, 3}));
  }
}

TEST_P(EncodingViewFactoryTest, rebindFailsForOtherEncodings) {
  const nimble::Encoding::Options options{
      .cacheEncodingView = cacheEncodingView()};
  const auto values = makeVector({1, 2, 3});
  const std::vector<uint32_t> rows{0, 1, 2};
  const auto trivial =
      nimble::test::Encoder<nimble::TrivialEncoding<int32_t>>::encode(
          *buffer_, values, nimble::CompressionType::Uncompressed, options);
  {
    // A view of another encoding type stays bound to its encoding, and
    // rebindEncodingView() creates a view of the other encoding instead.
    SCOPED_TRACE("other encoding type");
    const auto constantValues = makeVector({4, 4});
    const auto constant =
        nimble::test::Encoder<nimble::ConstantEncoding<int32_t>>::encode(
            *buffer_,
            constantValues,
            nimble::CompressionType::Uncompressed,
            options);
    auto view = nimble::createEncodingView(trivial, pool_.get(), options);
    EXPECT_FALSE(view->rebind(constant, options));
    expectViewReads(*view, values, rows);

    view = nimble::rebindEncodingView(
        std::move(view), constant, pool_.get(), options);
    EXPECT_EQ(view->encodingType(), nimble::EncodingType::Constant);
    expectViewReads(*view, constantValues, {0, 1});
  }
  {
    SCOPED_TRACE("other data type");
    const auto otherType =
        nimble::test::Encoder<nimble::TrivialEncoding<int64_t>>::encode(
            *buffer_,
            makeVector<int64_t>({1, 2}),
            nimble::CompressionType::Uncompressed,
            options);
    auto view = nimble::createEncodingView(trivial, pool_.get(), options);
    EXPECT_FALSE(view->rebind(otherType, options));
    expectViewReads(*view, values, rows);
  }
  {
    // A view that does not support rebinding stays bound to its encoding, and
    // rebindEncodingView() creates a view of the other encoding instead.
    SCOPED_TRACE("view without rebinding");
    using Encoder = nimble::test::Encoder<nimble::ForEncoding<uint32_t>>;
    const auto firstValues = makeVector<uint32_t>({100, 103, 101, 107});
    const auto secondValues = makeVector<uint32_t>({500, 502, 501});
    const auto first = Encoder::encode(
        *buffer_, firstValues, nimble::CompressionType::Uncompressed, options);
    const auto second = Encoder::encode(
        *buffer_, secondValues, nimble::CompressionType::Uncompressed, options);
    auto view = nimble::createEncodingView(first, pool_.get(), options);
    EXPECT_FALSE(view->rebind(second, options));
    expectViewReads(*view, firstValues, {0, 1, 2, 3});

    view = nimble::rebindEncodingView(
        std::move(view), second, pool_.get(), options);
    expectViewReads(*view, secondValues, {0, 1, 2});
  }
  {
    // A view whose encoding reads with the options it was created with stays
    // bound to its encoding when the options read the prefix otherwise, and
    // rebindEncodingView() creates a view with the other options instead.
    SCOPED_TRACE("wrapped encoding with other options");
    using Encoder = nimble::test::Encoder<nimble::EliasFanoEncoding<uint64_t>>;
    const nimble::Encoding::Options varintOptions{
        .useVarintRowCount = true, .cacheEncodingView = cacheEncodingView()};
    const auto firstValues = makeVector<uint64_t>({1, 5, 9});
    const auto secondValues = makeVector<uint64_t>({2, 4});
    const auto first = Encoder::encode(
        *buffer_, firstValues, nimble::CompressionType::Uncompressed, options);
    const auto second = Encoder::encode(
        *buffer_,
        secondValues,
        nimble::CompressionType::Uncompressed,
        varintOptions);
    auto view = nimble::createEncodingView(first, pool_.get(), options);
    EXPECT_FALSE(view->rebind(second, varintOptions));
    expectViewReads(*view, firstValues, {0, 1, 2});

    view = nimble::rebindEncodingView(
        std::move(view), second, pool_.get(), varintOptions);
    expectViewReads(*view, secondValues, {0, 1});
  }
#ifndef NDEBUG
  {
    // Only debug builds check the prefix in rebind().
    SCOPED_TRACE("truncated prefix");
    auto view = nimble::createEncodingView(trivial, pool_.get(), options);
    NIMBLE_ASSERT_FILE_THROW(
        view->rebind(trivial.substr(0, 3), options),
        "Truncated encoding prefix.");
  }
#endif
}

TEST_P(EncodingViewFactoryTest, rejectsVarintWithSmallDataType) {
  const nimble::Encoding::Options options{
      .cacheEncodingView = cacheEncodingView()};
  std::string serialized(nimble::EncodingPrefix::kFixedPrefixSize, 0);
  char* pos = serialized.data();
  nimble::encoding::writeChar(
      static_cast<char>(nimble::EncodingType::Varint), pos);
  nimble::encoding::writeChar(static_cast<char>(nimble::DataType::Int16), pos);
  nimble::encoding::writeUint32(/*value=*/1, pos);

  NIMBLE_ASSERT_THROW(
      nimble::createEncodingView(serialized, pool_.get(), options),
      "Varint encoding only supports 32- and 64-bit numeric data types");
}

TEST_P(EncodingViewFactoryTest, rejectsUnsupportedEncodingTypes) {
  const std::vector<std::pair<nimble::EncodingType, nimble::DataType>>
      unsupportedEncodings{
          {nimble::EncodingType::Delta, nimble::DataType::Int32},
          {nimble::EncodingType::Prefix, nimble::DataType::String},
          {nimble::EncodingType::FrequencyPartition, nimble::DataType::Uint32},
      };

  const nimble::Encoding::Options options{
      .cacheEncodingView = cacheEncodingView()};
  for (const auto& [encodingType, dataType] : unsupportedEncodings) {
    SCOPED_TRACE(fmt::format("encodingType={}", encodingType));
    std::string serialized(nimble::EncodingPrefix::kFixedPrefixSize, 0);
    char* pos = serialized.data();
    nimble::encoding::writeChar(static_cast<char>(encodingType), pos);
    nimble::encoding::writeChar(static_cast<char>(dataType), pos);
    nimble::encoding::writeUint32(/*value=*/1, pos);

    NIMBLE_ASSERT_THROW(
        nimble::createEncodingView(serialized, pool_.get(), options),
        "does not support EncodingView");
  }
}

TEST_P(EncodingViewFactoryTest, rejectsUnsupportedDataType) {
  const nimble::Encoding::Options options{
      .cacheEncodingView = cacheEncodingView()};
  std::string serialized(nimble::EncodingPrefix::kFixedPrefixSize, 0);
  serialized[nimble::EncodingPrefix::kEncodingTypeOffset] =
      static_cast<char>(nimble::EncodingType::Trivial);
  serialized[nimble::EncodingPrefix::kDataTypeOffset] =
      static_cast<char>(nimble::DataType::Undefined);

  NIMBLE_ASSERT_THROW(
      nimble::createEncodingView(serialized, pool_.get(), options),
      "does not support EncodingView");
}

TEST_P(EncodingViewFactoryTest, rejectsFixedBitWidthWithNonNumericDataType) {
  const nimble::Encoding::Options options{
      .cacheEncodingView = cacheEncodingView()};
  std::string serialized(nimble::EncodingPrefix::kFixedPrefixSize, 0);
  serialized[nimble::EncodingPrefix::kEncodingTypeOffset] =
      static_cast<char>(nimble::EncodingType::FixedBitWidth);
  serialized[nimble::EncodingPrefix::kDataTypeOffset] =
      static_cast<char>(nimble::DataType::String);

  NIMBLE_ASSERT_USER_THROW(
      nimble::createEncodingView(serialized, pool_.get(), options),
      "FixedBitWidth encoding should not be selected for non-numeric data types");
}

namespace {

// Returns a fixed-format prefix followed by 'payload'.
std::string withPrefix(
    nimble::EncodingType encodingType,
    nimble::DataType dataType,
    uint32_t rowCount,
    std::string_view payload) {
  std::string serialized(nimble::EncodingPrefix::kFixedPrefixSize, 0);
  char* pos = serialized.data();
  nimble::encoding::writeChar(static_cast<char>(encodingType), pos);
  nimble::encoding::writeChar(static_cast<char>(dataType), pos);
  nimble::encoding::writeUint32(rowCount, pos);
  serialized.append(payload);
  return serialized;
}

std::string uint32Bytes(uint32_t value) {
  std::string bytes(sizeof(uint32_t), 0);
  char* pos = bytes.data();
  nimble::encoding::writeUint32(value, pos);
  return bytes;
}

} // namespace

TEST_P(EncodingViewFactoryTest, rejectsTruncatedPrefix) {
  {
    SCOPED_TRACE("fixed row count");
    const nimble::Encoding::Options options{
        .cacheEncodingView = cacheEncodingView()};
    NIMBLE_ASSERT_FILE_THROW(
        nimble::createEncodingView(
            std::string_view{"\x01\x05", 2}, pool_.get(), options),
        "Truncated encoding prefix.");
  }
  {
    SCOPED_TRACE("unterminated varint row count");
    const nimble::Encoding::Options options{
        .useVarintRowCount = true, .cacheEncodingView = cacheEncodingView()};
    NIMBLE_ASSERT_FILE_THROW(
        nimble::createEncodingView(
            std::string_view{"\x01\x05\x80", 3}, pool_.get(), options),
        "Truncated uint32 varint.");
  }
}

TEST_P(EncodingViewFactoryTest, rejectsOverflowingVarintRowCount) {
  const nimble::Encoding::Options options{
      .useVarintRowCount = true, .cacheEncodingView = cacheEncodingView()};
  // The fifth byte of a uint32 varint may hold only four bits.
  NIMBLE_ASSERT_FILE_THROW(
      nimble::createEncodingView(
          std::string_view{"\x01\x05\xff\xff\xff\xff\x1f", 7},
          pool_.get(),
          options),
      "Invalid uint32 varint.");
}

TEST_P(EncodingViewFactoryTest, rejectsCorruptTrivialPayloads) {
  const nimble::Encoding::Options options{
      .cacheEncodingView = cacheEncodingView()};
  {
    SCOPED_TRACE("missing compression type");
    NIMBLE_ASSERT_FILE_THROW(
        nimble::createEncodingView(
            withPrefix(
                nimble::EncodingType::Trivial, nimble::DataType::Int32, 4, ""),
            pool_.get(),
            options),
        "Truncated Trivial encoding.");
  }
  {
    SCOPED_TRACE("short values");
    NIMBLE_ASSERT_FILE_THROW(
        nimble::createEncodingView(
            withPrefix(
                nimble::EncodingType::Trivial,
                nimble::DataType::Int32,
                4,
                std::string(9, '\0')),
            pool_.get(),
            options),
        "Unexpected Trivial view end.");
  }
  {
    SCOPED_TRACE("short bitmap");
    NIMBLE_ASSERT_FILE_THROW(
        nimble::createEncodingView(
            withPrefix(
                nimble::EncodingType::Trivial,
                nimble::DataType::Bool,
                20,
                std::string(2, '\0')),
            pool_.get(),
            options),
        "Unexpected Trivial bool view end.");
  }
  {
    SCOPED_TRACE("string lengths past the end");
    NIMBLE_ASSERT_FILE_THROW(
        nimble::createEncodingView(
            withPrefix(
                nimble::EncodingType::Trivial,
                nimble::DataType::String,
                1,
                std::string(1, '\0') + uint32Bytes(100) + "ab"),
            pool_.get(),
            options),
        "Truncated Trivial string lengths.");
  }
}

TEST_P(EncodingViewFactoryTest, rejectsCorruptFixedBitWidthPayloads) {
  const nimble::Encoding::Options options{
      .cacheEncodingView = cacheEncodingView()};
  const auto header = [](uint8_t bitWidth) {
    return std::string(1, '\0') + uint32Bytes(0) +
        std::string(1, static_cast<char>(bitWidth));
  };
  {
    SCOPED_TRACE("bit width wider than the type");
    NIMBLE_ASSERT_FILE_THROW(
        nimble::createEncodingView(
            withPrefix(
                nimble::EncodingType::FixedBitWidth,
                nimble::DataType::Int32,
                4,
                header(40) + std::string(32, '\0')),
            pool_.get(),
            options),
        "FixedBitWidth bit width exceeds its data type.");
  }
  {
    SCOPED_TRACE("short payload");
    NIMBLE_ASSERT_FILE_THROW(
        nimble::createEncodingView(
            withPrefix(
                nimble::EncodingType::FixedBitWidth,
                nimble::DataType::Int32,
                64,
                header(8) + std::string(1, '\0')),
            pool_.get(),
            options),
        "FixedBitWidth payload is shorter than its rows.");
  }
}

TEST_P(EncodingViewFactoryTest, rejectsMalformedSubIntSplitHeaders) {
  const nimble::Encoding::Options options{
      .cacheEncodingView = cacheEncodingView()};
  const auto expectMalformed = [&](std::string_view payload,
                                   std::string_view expectedMessage) {
    NIMBLE_ASSERT_FILE_THROW(
        nimble::createEncodingView(
            withPrefix(
                nimble::EncodingType::SubIntSplit,
                nimble::DataType::Int32,
                1,
                payload),
            pool_.get(),
            options),
        expectedMessage);
  };
  // The payload holds the section count, then the flags.
  expectMalformed(std::string{'\1'}, "SubIntSplit stream header is truncated.");
  // Each section holds at least one bit, so an Int32 encoding has at most 32.
  expectMalformed(
      std::string{static_cast<char>(40), '\0'},
      "SubIntSplit stream has too many sections.");
  expectMalformed(
      std::string{'\1', static_cast<char>(0x80)},
      "SubIntSplit stream has unsupported flags.");
  expectMalformed(
      std::string{'\1', '\0', '\0'},
      "SubIntSplit section headers are truncated.");
}

TEST_P(EncodingViewFactoryTest, rejectsNestedEncodingsPastTheEnd) {
  const nimble::Encoding::Options options{
      .cacheEncodingView = cacheEncodingView()};
  {
    SCOPED_TRACE("dictionary alphabet");
    NIMBLE_ASSERT_FILE_THROW(
        nimble::createEncodingView(
            withPrefix(
                nimble::EncodingType::Dictionary,
                nimble::DataType::Int32,
                1,
                uint32Bytes(1'000)),
            pool_.get(),
            options),
        "Truncated Dictionary alphabet.");
  }
  {
    SCOPED_TRACE("mainly constant common flags");
    NIMBLE_ASSERT_FILE_THROW(
        nimble::createEncodingView(
            withPrefix(
                nimble::EncodingType::MainlyConstant,
                nimble::DataType::Int32,
                1,
                uint32Bytes(1'000)),
            pool_.get(),
            options),
        "Truncated MainlyConstant common flags.");
  }
}

TEST_P(EncodingViewFactoryTest, rejectsMalformedVarints) {
  const nimble::Encoding::Options options{
      .cacheEncodingView = cacheEncodingView()};
  {
    SCOPED_TRACE("unterminated last varint");
    NIMBLE_ASSERT_FILE_THROW(
        nimble::createEncodingView(
            withPrefix(
                nimble::EncodingType::Varint,
                nimble::DataType::Uint32,
                1,
                uint32Bytes(0) + "\x80"),
            pool_.get(),
            options),
        "Varint payload is truncated");
  }
  {
    SCOPED_TRACE("varint longer than 64 bits");
    // An 8-byte baseline, one varint of 14 bytes and 15 one-byte varints.
    const auto payload = std::string(sizeof(uint64_t), '\0') +
        std::string(13, '\xff') + "\x01" + std::string(15, 1);
    // The view points into 'encoded', so it must outlive the view.
    const auto encoded = withPrefix(
        nimble::EncodingType::Varint, nimble::DataType::Uint64, 16, payload);
    // A cached view decodes every value when it is created, so the error can
    // come from creation or from the read.
    const auto createAndRead = [&] {
      auto view = nimble::createEncodingView(encoded, pool_.get(), options);
      std::array<uint64_t, 16> values{};
      view->read(0, values.size(), values.data());
    };
    NIMBLE_ASSERT_FILE_THROW(createAndRead(), "Varint is longer than");
  }
}

INSTANTIATE_ENCODING_VIEW_TEST_SUITE(EncodingViewFactoryTest);
