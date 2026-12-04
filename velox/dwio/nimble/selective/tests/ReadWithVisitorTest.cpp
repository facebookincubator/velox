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

// Tests that exercise readWithVisitor code paths by constructing real
// SelectiveColumnReader instances via buildColumnReader and calling read()
// directly.  This bypasses the RowReader::next() pipeline while still using
// the full encoding → ChunkedDecoder → readWithVisitor chain.
//
// Data patterns are chosen to exercise specific encoding types:
//   constant → ConstantEncoding
//   sequential/random → FixedBitWidthEncoding / TrivialEncoding
//   repeated runs → RLEEncoding
//   nullable wrappers → NullableEncoding

#include <cstddef>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <bit>

#include "folly/Random.h"
#include "velox/common/Casts.h"
#include "velox/common/io/IoStatistics.h"
#include "velox/dwio/common/ColumnVisitors.h"
#include "velox/dwio/common/SeekableInputStream.h"
#include "velox/dwio/common/SelectiveColumnReader.h"
#include "velox/dwio/common/SelectiveStructColumnReader.h"
#include "velox/dwio/nimble/common/Buffer.h"
#include "velox/dwio/nimble/common/ChunkHeader.h"
#include "velox/dwio/nimble/common/ChunkedStream.h"
#include "velox/dwio/nimble/common/tests/GTestUtils.h"
#include "velox/dwio/nimble/common/tests/NimbleFileWriter.h"
#include "velox/dwio/nimble/encodings/ALPEncoding.h"
#include "velox/dwio/nimble/encodings/ALPRDEncoding.h"
#include "velox/dwio/nimble/encodings/NullableEncoding.h"
#include "velox/dwio/nimble/encodings/SharedDictionaryEncoding.h"
#include "velox/dwio/nimble/encodings/SubIntSplitEncoding.h"
#include "velox/dwio/nimble/encodings/common/EncodingFactory.h"
#include "velox/dwio/nimble/encodings/common/EncodingPrefix.h"
#include "velox/dwio/nimble/encodings/common/EncodingUtils.h"
#include "velox/dwio/nimble/encodings/selection/EncodingSelectionPolicy.h"
#include "velox/dwio/nimble/encodings/subintsplit/SplitBoundaries.h"
#include "velox/dwio/nimble/encodings/tests/EncodingLayoutTestHelper.h"
#include "velox/dwio/nimble/encodings/tests/SharedDictionaryEncodingTestUtils.h"
#include "velox/dwio/nimble/selective/ByteColumnReader.h"
#include "velox/dwio/nimble/selective/ColumnReader.h"
#include "velox/dwio/nimble/selective/FloatingPointColumnReader.h"
#include "velox/dwio/nimble/selective/IntegerColumnReader.h"
#include "velox/dwio/nimble/selective/NimbleData.h"
#include "velox/dwio/nimble/selective/ReaderBase.h"
#include "velox/dwio/nimble/selective/RowSizeTracker.h"
#include "velox/dwio/nimble/selective/StringColumnReader.h"
#include "velox/vector/AggregationHook.h"
#include "velox/vector/fuzzer/VectorFuzzer.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

#include <functional>
#include <random>

namespace facebook::nimble {
namespace {

using namespace facebook::velox;

template <typename V>
ReadWithVisitorParams makeReadWithVisitorParams(
    V& visitor,
    const RowSet& rows,
    velox::memory::MemoryPool* memPool);

// ---------------------------------------------------------------------------
// Test-only accessor: exposes protected prepareRead and readOffset_ so that
// tests can call readWithVisitor explicitly with a hand-built ColumnVisitor.
// No new data members — static_cast from the real IntegerColumnReader* is
// layout-safe.
// ---------------------------------------------------------------------------
class IntegerColumnReaderTestAccessor : public IntegerColumnReader {
 public:
  using IntegerColumnReader::IntegerColumnReader;

  template <typename T>
  void
  doPrepareRead(int64_t offset, const RowSet& rows, const uint64_t* nulls) {
    this->template prepareRead<T>(offset, rows, nulls);
  }

  const int32_t* rawIndices() const {
    return reinterpret_cast<const int32_t*>(rawValues_);
  }

  void advanceReadOffset(const RowSet& rows) {
    readOffset_ += rows.back() + 1;
  }

  const BufferPtr& resultNullsForTest() const {
    return resultNulls();
  }
};

// Records integer hook callbacks and counts bulk calls. 'kOptInBulkFastPath'
// controls whether encodings route this hook through their bulk path without
// scanFastPath.
template <bool kOptInBulkFastPath>
class CapturingIntHook final : public ValueHook {
 public:
  static constexpr bool kSkipNulls = true;
  static constexpr bool kBulkFastPath = kOptInBulkFastPath;

  bool acceptsNulls() const final {
    return false;
  }

  void addValue(vector_size_t row, int64_t value) final {
    rows.push_back(row);
    values.push_back(value);
  }

  void addValues(
      const vector_size_t* inputRows,
      const int32_t* inputValues,
      vector_size_t size) final {
    addBulk(inputRows, inputValues, size);
  }

  void addValues(
      const vector_size_t* inputRows,
      const int64_t* inputValues,
      vector_size_t size) final {
    addBulk(inputRows, inputValues, size);
  }

  std::vector<vector_size_t> rows;
  std::vector<int64_t> values;
  uint32_t numBulkCalls{0};

 private:
  template <typename T>
  void addBulk(
      const vector_size_t* inputRows,
      const T* inputValues,
      vector_size_t size) {
    ++numBulkCalls;
    for (vector_size_t i = 0; i < size; ++i) {
      addValue(inputRows[i], inputValues[i]);
    }
  }
};

using BulkCapturingIntHook = CapturingIntHook</*kOptInBulkFastPath=*/true>;
using GenericCapturingIntHook = CapturingIntHook</*kOptInBulkFastPath=*/false>;

// ---------------------------------------------------------------------------
// Test-only accessor for FloatingPointColumnReader: exposes protected
// prepareRead so tests can call readWithVisitor explicitly with a hand-built
// ColumnVisitor.
// ---------------------------------------------------------------------------
template <typename T>
class FloatingPointColumnReaderTestAccessor
    : public FloatingPointColumnReader<T, T> {
 public:
  using FloatingPointColumnReader<T, T>::FloatingPointColumnReader;

  void
  doPrepareRead(int64_t offset, const RowSet& rows, const uint64_t* nulls) {
    this->template prepareRead<T>(offset, rows, nulls);
  }

  const BufferPtr& resultNullsForTest() const {
    return this->resultNulls();
  }

  void advanceReadOffset(const RowSet& rows) {
    this->readOffset_ += rows.back() + 1;
  }
};

// ---------------------------------------------------------------------------
// Test-only accessor for StringColumnReader: exposes prepareRead<int32_t>
// and rawValues_ so tests can call readIndicesWithVisitor and verify the
// indices stored in the reader's buffer.
// No new data members — static_cast from StringColumnReader* is layout-safe.
// ---------------------------------------------------------------------------
class StringColumnReaderTestAccessor : public StringColumnReader {
 public:
  using StringColumnReader::StringColumnReader;

  void doPrepareReadAsIndices(
      int64_t offset,
      const RowSet& rows,
      const uint64_t* nulls) {
    this->template prepareRead<int32_t>(offset, rows, nulls);
  }

  ChunkedDecoder& chunkedDecoder() {
    return decoder_;
  }

  const int32_t* rawIndices() const {
    return reinterpret_cast<const int32_t*>(rawValues_);
  }

  void advanceReadOffset(const RowSet& rows) {
    readOffset_ += rows.back() + 1;
  }
};

// ---------------------------------------------------------------------------
// SubIntSplit test support.
//
// SubIntSplit is not yet wired into the EncodingFactory dispatch, so we build
// the encoding directly: encode via the static encode() with a policy that
// never recurses back into SubIntSplit for the section sub-streams, then
// construct the typed encoding (its constructor decodes the sections via the
// regular factory) and call readWithVisitor on it directly.
// ---------------------------------------------------------------------------
template <typename T>
class NonRecursiveSubIntSplitPolicy final : public EncodingSelectionPolicy<T> {
  using physicalType = typename TypeTraits<T>::physicalType;

 public:
  EncodingSelectionResult select(
      std::span<const physicalType> /* values */,
      const Statistics<physicalType>& /* statistics */,
      const Encoding::Options& /* options */) override {
    return {.encodingType = EncodingType::SubIntSplit};
  }

  EncodingSelectionResult selectNullable(
      std::span<const physicalType> /* values */,
      std::span<const bool> /* nulls */,
      const Statistics<physicalType>& /* statistics */,
      const Encoding::Options& /* options */) override {
    return {.encodingType = EncodingType::Nullable};
  }

  std::unique_ptr<EncodingSelectionPolicyBase> createImpl(
      EncodingType /* encodingType */,
      NestedEncodingIdentifier /* identifier */,
      DataType type) override {
    auto readFactors =
        ManualEncodingSelectionPolicyFactory::defaultEncodingReadFactors();
    readFactors.erase(
        std::remove_if(
            readFactors.begin(),
            readFactors.end(),
            [](const auto& factor) {
              return factor.first == EncodingType::SubIntSplit;
            }),
        readFactors.end());
    ManualEncodingSelectionPolicyFactory factory{
        std::move(readFactors), std::nullopt};
    return factory.createPolicy(type);
  }
};

template <typename T>
std::unique_ptr<SubIntSplitEncoding<T>> makeSubIntSplitEncoding(
    const std::vector<T>& data,
    Buffer& buffer,
    velox::memory::MemoryPool& memPool,
    const Encoding::Options& options = {},
    const subintsplit::TuningConfig& tuning =
        subintsplit::kDefaultTuningConfig) {
  using PhysicalType = typename TypeTraits<T>::physicalType;
  auto span = std::span<const PhysicalType>(
      reinterpret_cast<const PhysicalType*>(data.data()), data.size());
  EncodingSelection<PhysicalType> selection{
      {.encodingType = EncodingType::SubIntSplit},
      Statistics<PhysicalType>::create(span),
      std::make_unique<NonRecursiveSubIntSplitPolicy<T>>()};
  auto encoded =
      SubIntSplitEncoding<T>::encode(selection, span, buffer, options, tuning);
  return std::make_unique<SubIntSplitEncoding<T>>(
      memPool, encoded, [](uint32_t) { return nullptr; }, options, tuning);
}

EncodingLayout makeAlpEncodingLayout(EncodingType encodedValuesEncodingType) {
  const auto encodedValuesLayout = [&] {
    switch (encodedValuesEncodingType) {
      case EncodingType::Trivial:
      case EncodingType::FixedBitWidth:
        return EncodingLayout{
            encodedValuesEncodingType, {}, CompressionType::Uncompressed};
      case EncodingType::Dictionary:
        return EncodingLayout{
            EncodingType::Dictionary,
            {},
            CompressionType::Uncompressed,
            {std::nullopt, std::nullopt}};
      default:
        NIMBLE_UNREACHABLE(
            "Unsupported ALP encoded values encoding type: {}",
            encodedValuesEncodingType);
    }
  }();

  return EncodingLayout{
      EncodingType::ALP,
      {},
      CompressionType::Uncompressed,
      {encodedValuesLayout, TrivialEnc{}, TrivialEnc{}}};
}

WriterOptions makeSingleColumnWriterOptions(
    const EncodingLayout& encodingLayout) {
  using StreamLayouts =
      std::unordered_map<EncodingLayoutTree::StreamIdentifier, EncodingLayout>;

  WriterOptions options;
  std::vector<EncodingLayoutTree> children;
  children.emplace_back(
      Kind::Scalar,
      StreamLayouts{
          {EncodingLayoutTree::StreamIdentifiers::Scalar::ScalarStream,
           encodingLayout}},
      "c0");
  options.encodingLayoutTree.emplace(
      Kind::Row, StreamLayouts{}, "", std::move(children));
  return options;
}

template <typename T>
std::vector<T> makeAlpFloatingPointValues(vector_size_t rowCount = 120) {
  std::vector<T> data(rowCount);
  for (vector_size_t row = 0; row < rowCount; ++row) {
    data[row] = static_cast<T>((row % 21) - 10) / static_cast<T>(4);
  }
  return data;
}

template <typename FloatType>
std::string_view encodeNullableAlp(
    std::span<const FloatType> data,
    std::span<const bool> notNulls,
    EncodingType encodedValuesEncodingType,
    Buffer& buffer) {
  std::vector<FloatType> nonNullValues;
  for (size_t row = 0; row < data.size(); ++row) {
    if (notNulls[row]) {
      nonNullValues.push_back(data[row]);
    }
  }
  auto policy = std::make_unique<ReplayedEncodingSelectionPolicy<FloatType>>(
      makeAlpEncodingLayout(encodedValuesEncodingType),
      CompressionOptions{},
      [](DataType type) -> std::unique_ptr<EncodingSelectionPolicyBase> {
        UNIQUE_PTR_FACTORY(type, TrivialNestedPolicy);
      });
  auto serializedValues = EncodingFactory::encode<FloatType>(
      std::move(policy),
      std::span<const FloatType>(nonNullValues.data(), nonNullValues.size()),
      buffer);
  auto serializedNulls = EncodingFactory::encode<bool>(
      std::make_unique<TrivialNestedPolicy<bool>>(), notNulls, buffer);
  return NullableEncoding<FloatType>::encodeNullable(
      data.size(), serializedValues, serializedNulls, buffer);
}

// ---------------------------------------------------------------------------
// ConstantEncoding test support.
// ---------------------------------------------------------------------------
constexpr int64_t kConstantValue{42};

// How a test filters a column whose chunks hold a single value: not at all,
// with a filter the value passes, or with a filter it fails.
enum class ConstantFilter { kNone, kPass, kFail };

struct ConstantReadCase {
  bool nullable;
  bool sparse;
  ConstantFilter filter;
  // Whether the filter accepts nulls. Only matters for nullable data.
  bool nullAllowed;
  bool filterOnly;
};

std::unique_ptr<common::BigintRange> makeConstantRange(
    ConstantFilter filter,
    bool nullAllowed) {
  if (filter == ConstantFilter::kPass) {
    return std::make_unique<common::BigintRange>(
        kConstantValue - 2, kConstantValue + 2, nullAllowed);
  }
  return std::make_unique<common::BigintRange>(
      kConstantValue + 1, kConstantValue + 10, nullAllowed);
}

template <typename T>
std::unique_ptr<common::Filter> makeConstantColumnFilter(
    const T& value,
    const T& otherValue,
    ConstantFilter filter) {
  NIMBLE_CHECK(
      filter != ConstantFilter::kNone, "An unfiltered column has none");
  const auto& target = filter == ConstantFilter::kPass ? value : otherValue;
  if constexpr (std::is_floating_point_v<T>) {
    return std::make_unique<common::FloatingPointRange<T>>(
        target, false, false, target, false, false, false);
  } else if constexpr (std::is_same_v<T, StringView>) {
    return std::make_unique<common::BytesValues>(
        std::vector<std::string>{target.str()}, false);
  } else if constexpr (std::is_same_v<T, bool>) {
    return std::make_unique<common::BoolValue>(target, false);
  } else {
    static_assert(std::is_integral_v<T>);
    return std::make_unique<common::BigintRange>(target, target, false);
  }
}

// ---------------------------------------------------------------------------
// Test fixture
// ---------------------------------------------------------------------------
class ReadWithVisitorTest : public ::testing::Test,
                            public velox::test::VectorTestBase {
 protected:
  static void SetUpTestCase() {
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
  }

  // Holds the infrastructure needed to build column readers for a single file.
  struct FileContext {
    std::string fileData;
    std::shared_ptr<ReaderBase> readerBase;
    std::unique_ptr<StripeStreams> streams;
    dwio::common::SplitStats stats{dwio::common::FileFormat::NIMBLE};
    std::unique_ptr<RowSizeTracker> rowSizeTracker;
    EncodingFactory encodingFactory;
  };

  // Write |input| to an in-memory nimble file and prepare the stripe for
  // reading.  Returns a heap-allocated context to avoid copy/move issues.
  std::unique_ptr<FileContext> makeFileContext(
      const RowVectorPtr& input,
      WriterOptions writerOptions = {}) {
    auto ctx = std::make_unique<FileContext>();
    ctx->fileData =
        test::createNimbleFile(*rootPool_, input, std::move(writerOptions));

    auto readFile = std::make_shared<InMemoryReadFile>(ctx->fileData);
    dwio::common::ReaderOptions readerOpts(pool(), nullptr);
    readerOpts.setDataIoStats(dataIoStats_);
    readerOpts.setMetadataIoStats(metadataIoStats_);
    ctx->readerBase = ReaderBase::create(
        std::make_unique<dwio::common::BufferedInput>(
            readFile, FileIoContext{.pool = pool()}),
        readerOpts);

    ctx->streams = std::make_unique<StripeStreams>(ctx->readerBase);
    ctx->streams->setStripe(0);

    ctx->rowSizeTracker =
        std::make_unique<RowSizeTracker>(ctx->readerBase->fileSchemaWithId());

    return ctx;
  }

  std::optional<EncodingLayout> captureFirstColumnEncoding(FileContext& ctx) {
    const auto& childNode =
        ctx.readerBase->nimbleSchema()->asRow().childAt(0)->asScalar();
    auto streams = ctx.readerBase->tablet().load(
        ctx.readerBase->tablet().stripeIdentifier(0),
        std::vector<uint32_t>{childNode.scalarDescriptor().offset()});

    InMemoryChunkedStream chunkedStream{*pool(), std::move(streams[0])};
    if (!chunkedStream.hasNext()) {
      return std::nullopt;
    }
    return EncodingLayoutCapture::capture(
        chunkedStream.nextChunk(), Encoding::Options{});
  }

  size_t countFirstColumnChunks(FileContext& ctx) {
    const auto& childNode =
        ctx.readerBase->nimbleSchema()->asRow().childAt(0)->asScalar();
    auto streams = ctx.readerBase->tablet().load(
        ctx.readerBase->tablet().stripeIdentifier(0),
        std::vector<uint32_t>{childNode.scalarDescriptor().offset()});

    InMemoryChunkedStream chunkedStream{*pool(), std::move(streams[0])};
    size_t numChunks{0};
    while (chunkedStream.hasNext()) {
      chunkedStream.nextChunk();
      ++numChunks;
    }
    return numChunks;
  }

  template <typename T>
  void testColumnReaderAlpFloatingPointRange(
      EncodingType encodedValuesEncodingType,
      vector_size_t rowCount = 120) {
    SCOPED_TRACE(fmt::format("dataType={}", toString(TypeTraits<T>::dataType)));
    constexpr T kLower = static_cast<T>(-1.25);
    constexpr T kUpper = static_cast<T>(1.25);

    auto data = makeAlpFloatingPointValues<T>(rowCount);
    data[17] = -T{0};
    data[31] = std::numeric_limits<T>::infinity();
    data[63] = std::numeric_limits<T>::quiet_NaN();
    auto input = makeRowVector(
        {makeFlatVector<T>(data.size(), [&](auto row) { return data[row]; })});
    auto rowType = asRowType(input->type());
    auto ctx = makeFileContext(
        input,
        makeSingleColumnWriterOptions(
            makeAlpEncodingLayout(encodedValuesEncodingType)));

    auto captured = captureFirstColumnEncoding(*ctx);
    ASSERT_TRUE(captured.has_value());
    ASSERT_EQ(captured->encodingType(), EncodingType::ALP);
    const auto& encodedValues =
        captured->child(EncodingIdentifiers::ALP::EncodedValues);
    ASSERT_TRUE(encodedValues.has_value());
    EXPECT_EQ(encodedValues->encodingType(), encodedValuesEncodingType);
    if (encodedValuesEncodingType == EncodingType::Dictionary) {
      const auto& alphabet =
          encodedValues->child(EncodingIdentifiers::Dictionary::Alphabet);
      const auto& indices =
          encodedValues->child(EncodingIdentifiers::Dictionary::Indices);
      EXPECT_TRUE(alphabet.has_value());
      EXPECT_TRUE(indices.has_value());
    }

    auto scanSpec = std::make_shared<common::ScanSpec>("root");
    scanSpec->addAllChildFields(*rowType);
    scanSpec->childByName("c0")->setFilter(
        std::make_unique<common::FloatingPointRange<T>>(
            kLower, false, false, kUpper, false, false, false));

    auto root = buildReader(*ctx, rowType, *scanSpec);
    auto* child = readColumn(root.get(), data.size());

    std::vector<vector_size_t> expectedRows;
    std::vector<T> expectedValues;
    for (int i = 0; i < static_cast<int>(data.size()); ++i) {
      if (data[i] >= kLower && data[i] <= kUpper) {
        expectedRows.push_back(i);
        expectedValues.push_back(data[i]);
      }
    }

    EXPECT_EQ(child->numValues(), expectedValues.size());

    const auto outputRows = child->outputRows();
    ASSERT_EQ(outputRows.size(), expectedRows.size());
    for (int i = 0; i < static_cast<int>(expectedRows.size()); ++i) {
      SCOPED_TRACE(fmt::format("rowIndex={}", i));
      EXPECT_EQ(outputRows[i], expectedRows[i]);
    }

    const auto actualValues = getValues<T>(child);
    ASSERT_EQ(actualValues.size(), expectedValues.size());
    for (int i = 0; i < static_cast<int>(expectedValues.size()); ++i) {
      SCOPED_TRACE(fmt::format("valueIndex={}", i));
      EXPECT_EQ(
          detail::alp::toPhysical<T>(actualValues[i]),
          detail::alp::toPhysical<T>(expectedValues[i]));
    }
  }

  template <typename FloatType>
  void testAlpBulkSimdGrid(bool useVarint) {
    using Alp = ALPEncoding<FloatType>;
    using PhysicalType = typename Alp::physicalType;
    constexpr vector_size_t kRows = 4103;
    const std::vector<int64_t> boundaries{
        std::numeric_limits<int64_t>::min(),
        std::numeric_limits<int64_t>::min() + 1,
        std::numeric_limits<int64_t>::max(),
        std::numeric_limits<int64_t>::max() - 1,
        -(int64_t{1} << 53) - 1,
        -(int64_t{1} << 53),
        -(int64_t{1} << 32) - 1,
        -1,
        0,
        1,
        (int64_t{1} << 32) - 1,
        (int64_t{1} << 53) - 1,
        (int64_t{1} << 53) + 1,
        (int64_t{1} << 53) + 3};
    std::vector<uint64_t> integers{0};
    for (const auto value : boundaries) {
      integers.push_back(velox::ZigZag::encode(value));
    }
    std::mt19937_64 random(0xDEC0DE);
    while (integers.size() < kRows) {
      integers.push_back(random());
    }
    const Encoding::Options options{.useVarintRowCount = useVarint};
    Buffer buffer(*pool());
    const auto encodedIntegers = EncodingFactory::encode<uint64_t>(
        std::make_unique<TrivialNestedPolicy<uint64_t>>(),
        std::span<const uint64_t>(integers),
        buffer,
        options);
    const auto prefixSize = EncodingPrefix::serializedSize(kRows, useVarint);
    std::string serialized(
        prefixSize + 3 + varint::varintSize(encodedIntegers.size()) +
            encodedIntegers.size(),
        '\0');
    auto* position = serialized.data();
    EncodingPrefix::serialize(
        EncodingType::ALP,
        TypeTraits<FloatType>::dataType,
        kRows,
        useVarint,
        position);
    position += 3;
    varint::writeVarint(encodedIntegers.size(), &position);
    encoding::writeBytes(encodedIntegers, position);
    auto input = makeRowVector(
        {makeFlatVector<FloatType>(kRows, [](auto) { return FloatType{0}; })});
    const auto rowType = asRowType(input->type());
    auto context = makeFileContext(input);
    auto scanSpec = std::make_shared<common::ScanSpec>("root");
    scanSpec->addAllChildFields(*rowType);
    const auto check = [&](uint8_t exponent,
                           uint8_t factor,
                           vector_size_t start,
                           vector_size_t count) {
      SCOPED_TRACE(
          fmt::format(
              "e={} f={} start={} count={} varint={}",
              exponent,
              factor,
              start,
              count,
              useVarint));
      auto* control = serialized.data() + prefixSize;
      detail::alp::writeHeader(
          {.exponent = exponent, .factor = factor, .hasExceptions = false},
          control);
      auto encoding =
          EncodingFactory().create(*pool(), serialized, nullptr, options);
      std::vector<PhysicalType> expected(kRows);
      encoding->materialize(kRows, expected.data());
      encoding->reset();
      encoding->skip(start);
      auto reader =
          buildFloatingPointReader<FloatType>(*context, rowType, *scanSpec);
      std::vector<vector_size_t> rowNumbers(count);
      std::iota(rowNumbers.begin(), rowNumbers.end(), 0);
      const RowSet rows(rowNumbers.data(), rowNumbers.size());
      reader->doPrepareRead(0, rows, nullptr);
      common::AlwaysTrue filter;
      dwio::common::ExtractToReader extract(reader.get());
      DecoderVisitor<
          FloatType,
          common::AlwaysTrue,
          dwio::common::ExtractToReader,
          true>
          visitor(filter, reader.get(), rows, extract);
      auto params = makeReadWithVisitorParams(visitor, rows, pool());
      dispatchCallReadWithVisitor(*encoding, visitor, params);
      ASSERT_EQ(reader->numValues(), count);
      const auto actual = getValues<FloatType>(reader.get());
      for (vector_size_t row = 0; row < count; ++row) {
        ASSERT_EQ(
            detail::alp::toPhysical<FloatType>(actual[row]),
            expected[start + row])
            << "row=" << row;
      }
      PhysicalType following;
      encoding->materialize(1, &following);
      EXPECT_EQ(following, expected[start + count]);
    };
    for (uint8_t exponent = 0; exponent < Alp::kPow10Double.size();
         ++exponent) {
      for (uint8_t factor = 0; factor < Alp::kPow10Double.size(); ++factor) {
        check(exponent, factor, 1, 4099);
      }
    }
    for (vector_size_t start = 0; start < 4; ++start) {
      for (vector_size_t count = 1; count <= 135; ++count) {
        check(4, 2, start, count);
      }
    }
  }

  template <typename T, bool dense>
  void testAlprdVisitor(
      bool nullable,
      bool filtered,
      bool filterOnly,
      bool useVarint,
      EncodingType childType,
      vector_size_t batchSize) {
    SCOPED_TRACE(
        fmt::format(
            "type={} nullable={} filtered={} filterOnly={} varint={} child={}",
            TypeTraits<T>::dataType,
            nullable,
            filtered,
            filterOnly,
            useVarint,
            childType));
    using Physical = typename TypeTraits<T>::physicalType;
    constexpr vector_size_t kNumValues = 4'096;
    constexpr auto kShift = sizeof(T) * 8 - 16;
    const Physical high = sizeof(T) == 8 ? 0x3ff1 : 0x3f81;
    std::mt19937_64 random(0xA1F0);
    std::vector<T> values(kNumValues);
    for (auto& value : values) {
      value = std::bit_cast<T>(static_cast<Physical>(
          (high << kShift) | (random() & ((Physical{1} << kShift) - 1))));
    }
    const std::vector<Physical> specialBits{
        std::bit_cast<Physical>(-T{0}),
        std::bit_cast<Physical>(std::numeric_limits<T>::infinity()),
        std::bit_cast<Physical>(std::numeric_limits<T>::quiet_NaN()) | 37,
        std::bit_cast<Physical>(std::numeric_limits<T>::signaling_NaN()) | 3,
        std::bit_cast<Physical>(std::numeric_limits<T>::denorm_min()),
        std::bit_cast<Physical>(std::numeric_limits<T>::max()),
        std::bit_cast<Physical>(-std::numeric_limits<T>::infinity()),
        std::bit_cast<Physical>(T{-3.25}),
        std::bit_cast<Physical>(T{0}),
    };
    const std::vector<vector_size_t> exceptionRows{
        1,
        3,
        127,
        255,
        257,
        1'023,
        1'025,
        2'047,
        4'095,
    };
    for (size_t i = 0; i < exceptionRows.size(); ++i) {
      // Training samples every fourth value. Each special value is outside
      // that sample, so it must be stored as an exception.
      values[exceptionRows[i]] = std::bit_cast<T>(specialBits[i]);
    }
    const Encoding::Options options{.useVarintRowCount = useVarint};
    const EncodingLayout leaf{childType, {}, CompressionType::Uncompressed};
    auto policy = std::make_unique<ReplayedEncodingSelectionPolicy<T>>(
        EncodingLayout{
            EncodingType::ALPRD,
            {},
            CompressionType::Uncompressed,
            {leaf, leaf, leaf, leaf}},
        std::nullopt,
        [](DataType type) -> std::unique_ptr<EncodingSelectionPolicyBase> {
          UNIQUE_PTR_FACTORY(type, TrivialNestedPolicy);
        });
    Buffer buffer(*pool());
    auto encoded =
        EncodingFactory::encode<T>(std::move(policy), values, buffer, options);
    const auto metadata = ALPRDEncodingBase::readMetadata(encoded, options);
    ASSERT_EQ(metadata.exceptionCount, exceptionRows.size());
    ASSERT_EQ(metadata.parameters.rightBitWidth, kShift);

    const auto nullPrefix = dense && nullable ? 256 : 0;
    const auto chunkRows =
        nullable ? kNumValues * 5 / 4 + nullPrefix : kNumValues;
    Vector<bool> notNulls(pool(), chunkRows, true);
    std::vector<T> data(chunkRows);
    std::vector<bool> exceptions(chunkRows, false);
    for (vector_size_t row = 0, valueIndex = 0; row < chunkRows; ++row) {
      notNulls[row] =
          !nullable || (row >= nullPrefix && (row - nullPrefix) % 5 != 0);
      if (notNulls[row]) {
        data[row] = values[valueIndex];
        exceptions[row] = std::binary_search(
            exceptionRows.begin(), exceptionRows.end(), valueIndex);
        ++valueIndex;
      }
    }
    if (nullable) {
      const auto encodedNulls = EncodingFactory::encode<bool>(
          std::make_unique<TrivialNestedPolicy<bool>>(),
          notNulls,
          buffer,
          options);
      encoded = NullableEncoding<T>::encodeNullable(
          chunkRows, encoded, encodedNulls, buffer, options);
    }
    std::string streamData;
    for (int chunk = 0; chunk < 2; ++chunk) {
      const auto offset = streamData.size();
      streamData.resize(offset + kChunkHeaderSize + encoded.size());
      auto* position = streamData.data() + offset;
      writeChunkHeader(encoded.size(), CompressionType::Uncompressed, position);
      encoding::writeBytes(encoded, position);
    }
    const auto numRows = 2 * chunkRows;
    auto input = makeRowVector({makeFlatVector<T>(
        numRows, [&](auto row) { return data[row % chunkRows]; })});
    const auto rowType = asRowType(input->type());
    auto context = makeFileContext(input);
    auto scanSpec = std::make_shared<common::ScanSpec>("root");
    scanSpec->addAllChildFields(*rowType);
    if (filtered) {
      scanSpec->childByName("c0")->setFilter(
          std::make_unique<common::FloatingPointRange<T>>(
              T{0}, false, false, T{2}, false, false, true));
    }
    if (filterOnly) {
      scanSpec->childByName("c0")->setProjectOut(false);
    }
    auto reader = buildFloatingPointReader<T>(*context, rowType, *scanSpec);
    auto factory = std::make_unique<EncodingFactory>(options);
    ChunkedDecoder decoder(
        std::make_unique<dwio::common::SeekableArrayInputStream>(
            streamData.data(), streamData.size()),
        nullptr,
        false,
        factory.get(),
        pool());
    uint32_t selectedExceptions = 0;
    uint32_t skippedExceptions = 0;
    for (vector_size_t offset = 0; offset < numRows;) {
      SCOPED_TRACE(fmt::format("offset={}", offset));
      const auto count = std::min(batchSize, numRows - offset);
      std::vector<vector_size_t> rowNumbers;
      for (vector_size_t row = 0; row < count; ++row) {
        const bool selected = dense || row % 3 == 1 || row == count - 1;
        if (selected) {
          rowNumbers.push_back(row);
        }
        if (exceptions[(offset + row) % chunkRows]) {
          selected ? ++selectedExceptions : ++skippedExceptions;
        }
      }
      const RowSet rows(rowNumbers.data(), rowNumbers.size());
      reader->doPrepareRead(offset, rows, nullptr);
      const auto read = [&](auto& filter, auto extract) {
        using Filter = std::remove_reference_t<decltype(filter)>;
        using Extract = decltype(extract);
        DecoderVisitor<T, Filter, Extract, dense> visitor(
            filter, reader.get(), rows, extract);
        decoder.readWithVisitor(visitor);
        EXPECT_EQ(visitor.rowIndex(), rows.size());
      };
      common::FloatingPointRange<T> range(
          T{0}, false, false, T{2}, false, false, true);
      if (filterOnly) {
        read(range, dwio::common::DropValues{});
      } else if (filtered) {
        read(range, dwio::common::ExtractToReader(reader.get()));
      } else {
        common::AlwaysTrue filter;
        read(filter, dwio::common::ExtractToReader(reader.get()));
      }
      reader->advanceReadOffset(rows);
      std::vector<vector_size_t> expectedRows;
      for (const auto row : rowNumbers) {
        const auto sourceRow = (offset + row) % chunkRows;
        if (!filtered || !notNulls[sourceRow] ||
            (data[sourceRow] >= T{0} && data[sourceRow] <= T{2})) {
          expectedRows.push_back(row);
        }
      }
      if (filtered) {
        ASSERT_EQ(reader->outputRows().size(), expectedRows.size());
        EXPECT_TRUE(
            std::equal(
                expectedRows.begin(),
                expectedRows.end(),
                reader->outputRows().begin()));
      }
      if (!filterOnly) {
        ASSERT_EQ(reader->numValues(), expectedRows.size());
        const auto* actual =
            reinterpret_cast<const Physical*>(reader->rawValues());
        const auto& nulls = reader->resultNullsForTest();
        for (size_t i = 0; i < expectedRows.size(); ++i) {
          const auto sourceRow = (offset + expectedRows[i]) % chunkRows;
          const bool isNull =
              nulls && bits::isBitNull(nulls->template as<uint64_t>(), i);
          ASSERT_EQ(isNull, !notNulls[sourceRow]);
          if (!isNull) {
            EXPECT_EQ(actual[i], std::bit_cast<Physical>(data[sourceRow]));
          }
        }
      }
      offset += count;
    }
    EXPECT_GT(selectedExceptions, 0);
    if constexpr (dense) {
      EXPECT_EQ(skippedExceptions, 0);
    } else {
      EXPECT_GT(skippedExceptions, 0);
    }
  }

  template <typename FloatType>
  void testEncodingLevelAlpNullableBatches(
      EncodingType encodedValuesEncodingType,
      vector_size_t batchSize,
      bool filtered,
      bool nullAllowed,
      vector_size_t nonNullsPerBatch = 0) {
    constexpr vector_size_t kRows = 1025;
    constexpr FloatType kLower = -1.25;
    constexpr FloatType kUpper = 1.25;
    auto data = makeAlpFloatingPointValues<FloatType>(kRows);
    data[253] = -FloatType{0};
    data[254] = std::numeric_limits<FloatType>::infinity();
    data[255] = std::numeric_limits<FloatType>::quiet_NaN();
    if (nonNullsPerBatch > 0) {
      data[0] = -FloatType{0};
      data[batchSize + 1] = std::numeric_limits<FloatType>::infinity();
      data[2 * batchSize + 2] = std::numeric_limits<FloatType>::quiet_NaN();
      data[3 * batchSize + 3] = -FloatType{0};
    }
    const auto isNull = [batchSize, nonNullsPerBatch](vector_size_t row) {
      if (nonNullsPerBatch > 0) {
        return row % batchSize >= nonNullsPerBatch;
      }
      return row < 129 || (row >= 513 && row < 641) || row % 7 == 0;
    };
    Vector<bool> notNulls(pool());
    notNulls.resize(kRows);
    for (vector_size_t row = 0; row < kRows; ++row) {
      notNulls[row] = !isNull(row);
    }
    Buffer buffer(*pool());
    auto serialized = encodeNullableAlp<FloatType>(
        data,
        std::span<const bool>(notNulls.data(), notNulls.size()),
        encodedValuesEncodingType,
        buffer);
    auto encoding = EncodingFactory().create(*pool(), serialized, nullptr);
    auto captured = EncodingLayoutCapture::capture(serialized, {});
    ASSERT_EQ(encoding->encodingType(), EncodingType::Nullable);
    ASSERT_EQ(captured.encodingType(), EncodingType::ALP);
    const auto& childLayout =
        captured.child(EncodingIdentifiers::ALP::EncodedValues);
    ASSERT_TRUE(childLayout.has_value());
    ASSERT_EQ(childLayout->encodingType(), encodedValuesEncodingType);
    auto input = makeRowVector({makeFlatVector<FloatType>(
        kRows, [&](auto row) { return data[row]; })});
    auto rowType = asRowType(input->type());
    auto ctx = makeFileContext(input);

    auto scanSpec = std::make_shared<common::ScanSpec>("root");
    scanSpec->addAllChildFields(*rowType);
    if (filtered) {
      scanSpec->childByName("c0")->setFilter(
          std::make_unique<common::FloatingPointRange<FloatType>>(
              kLower, false, false, kUpper, false, false, nullAllowed));
    }
    auto ownedReader =
        buildFloatingPointReader<FloatType>(*ctx, rowType, *scanSpec);
    auto* reader = ownedReader.get();
    for (vector_size_t offset = 0; offset < kRows; offset += batchSize) {
      SCOPED_TRACE(fmt::format("offset={}", offset));
      const auto count = std::min(batchSize, kRows - offset);
      std::vector<vector_size_t> rows(count);
      std::iota(rows.begin(), rows.end(), 0);
      const RowSet selectedRows(rows.data(), rows.size());
      reader->doPrepareRead(offset, selectedRows, nullptr);
      const auto read = [&](auto& filter) {
        using FilterType = std::remove_reference_t<decltype(filter)>;
        dwio::common::ExtractToReader extractValues(reader);
        DecoderVisitor<
            FloatType,
            FilterType,
            dwio::common::ExtractToReader,
            true>
            visitor(filter, reader, selectedRows, extractValues);
        auto params = makeReadWithVisitorParams(visitor, selectedRows, pool());
        dispatchCallReadWithVisitor(*encoding, visitor, params);
      };
      if (filtered) {
        common::FloatingPointRange<FloatType> filter(
            kLower, false, false, kUpper, false, false, nullAllowed);
        read(filter);
      } else {
        common::AlwaysTrue filter;
        read(filter);
      }
      reader->advanceReadOffset(selectedRows);
      std::vector<vector_size_t> expectedRows;
      for (vector_size_t row = 0; row < count; ++row) {
        const auto sourceRow = offset + row;
        const bool selected = !filtered ||
            (isNull(sourceRow)
                 ? nullAllowed
                 : data[sourceRow] >= kLower && data[sourceRow] <= kUpper);
        if (selected) {
          expectedRows.push_back(row);
        }
      }
      ASSERT_EQ(reader->numValues(), expectedRows.size());
      const auto actualValues = getValues<FloatType>(reader);
      const auto& resultNulls = reader->resultNullsForTest();
      for (size_t index = 0; index < expectedRows.size(); ++index) {
        const auto sourceRow = offset + expectedRows[index];
        SCOPED_TRACE(fmt::format("sourceRow={}", sourceRow));
        if (filtered) {
          ASSERT_EQ(reader->outputRows().size(), expectedRows.size());
          EXPECT_EQ(reader->outputRows()[index], expectedRows[index]);
        }
        const bool actualNull = resultNulls &&
            velox::bits::isBitNull(resultNulls->template as<uint64_t>(), index);
        EXPECT_EQ(actualNull, isNull(sourceRow));
        if (!isNull(sourceRow)) {
          EXPECT_EQ(
              detail::alp::toPhysical<FloatType>(actualValues[index]),
              detail::alp::toPhysical<FloatType>(data[sourceRow]));
        }
      }
    }
  }

  template <typename FloatType>
  void testEncodingLevelAlpNullableChunks(
      EncodingType encodedValuesEncodingType,
      vector_size_t firstChunkRows,
      bool filtered,
      bool useChunkedDecoder) {
    constexpr vector_size_t kSecondChunkRows = 257;
    constexpr FloatType kLower = -1.25;
    constexpr FloatType kUpper = 1.25;
    const auto rowCount = firstChunkRows + kSecondChunkRows;
    auto data = makeAlpFloatingPointValues<FloatType>(rowCount);
    Vector<bool> notNulls(pool());
    notNulls.resize(rowCount);
    for (vector_size_t row = 0; row < rowCount; ++row) {
      notNulls[row] = row % 7 != 0;
    }
    for (const auto row : {firstChunkRows - 1, firstChunkRows, rowCount - 1}) {
      data[row] = -FloatType{0};
      notNulls[row] = true;
    }
    data[firstChunkRows + 1] = std::numeric_limits<FloatType>::infinity();
    data[firstChunkRows + 2] = std::numeric_limits<FloatType>::quiet_NaN();
    notNulls[firstChunkRows + 1] = true;
    notNulls[firstChunkRows + 2] = true;

    Buffer buffer(*pool());
    std::vector<std::unique_ptr<Encoding>> chunks;
    std::string streamData;
    for (const auto offset : {vector_size_t{0}, firstChunkRows}) {
      const auto count = offset == 0 ? firstChunkRows : kSecondChunkRows;
      const auto serialized = encodeNullableAlp<FloatType>(
          std::span<const FloatType>(data.data() + offset, count),
          std::span<const bool>(notNulls.data() + offset, count),
          encodedValuesEncodingType,
          buffer);
      chunks.push_back(EncodingFactory().create(*pool(), serialized, nullptr));
      ASSERT_EQ(chunks.back()->encodingType(), EncodingType::Nullable);
      const auto captured = EncodingLayoutCapture::capture(serialized, {});
      ASSERT_EQ(captured.encodingType(), EncodingType::ALP);
      const auto chunkOffset = streamData.size();
      streamData.resize(chunkOffset + kChunkHeaderSize + serialized.size());
      auto* position = streamData.data() + chunkOffset;
      writeChunkHeader(
          serialized.size(), CompressionType::Uncompressed, position);
      encoding::writeBytes(serialized, position);
    }

    auto input = makeRowVector({makeFlatVector<FloatType>(
        rowCount, [&](auto row) { return data[row]; })});
    const auto rowType = asRowType(input->type());
    auto ctx = makeFileContext(input);
    auto scanSpec = std::make_shared<common::ScanSpec>("root");
    scanSpec->addAllChildFields(*rowType);
    if (filtered) {
      scanSpec->childByName("c0")->setFilter(
          std::make_unique<common::FloatingPointRange<FloatType>>(
              kLower, false, false, kUpper, false, false, false));
    }
    auto ownedReader =
        buildFloatingPointReader<FloatType>(*ctx, rowType, *scanSpec);
    auto* reader = ownedReader.get();
    std::vector<vector_size_t> rows(rowCount);
    std::iota(rows.begin(), rows.end(), 0);
    const RowSet selectedRows(rows.data(), rows.size());
    reader->doPrepareRead(0, selectedRows, nullptr);

    const auto read = [&](auto& filter) {
      using FilterType = std::remove_reference_t<decltype(filter)>;
      dwio::common::ExtractToReader extractValues(reader);
      DecoderVisitor<FloatType, FilterType, dwio::common::ExtractToReader, true>
          visitor(filter, reader, selectedRows, extractValues);
      if (useChunkedDecoder) {
        ChunkedDecoder decoder(
            std::make_unique<dwio::common::SeekableArrayInputStream>(
                streamData.data(), streamData.size()),
            nullptr,
            false,
            &ctx->encodingFactory,
            pool());
        decoder.readWithVisitor(visitor);
      } else {
        auto params = makeReadWithVisitorParams(visitor, selectedRows, pool());
        visitor.setRows(RowSet(rows.data(), firstChunkRows));
        dispatchCallReadWithVisitor(*chunks[0], visitor, params);
        ASSERT_EQ(visitor.rowIndex(), firstChunkRows);
        ASSERT_GT(reader->numValues(), 0);
        if (filtered) {
          ASSERT_LT(reader->numValues(), firstChunkRows);
        }

        params.numScanned = firstChunkRows;
        visitor.setRows(selectedRows);
        ASSERT_EQ(visitor.numRows() - visitor.rowIndex(), kSecondChunkRows);
        ASSERT_TRUE(dwio::common::useFastPath(visitor, true));
        dispatchCallReadWithVisitor(*chunks[1], visitor, params);
      }
      ASSERT_EQ(visitor.rowIndex(), rowCount);
    };
    if (filtered) {
      common::FloatingPointRange<FloatType> filter(
          kLower, false, false, kUpper, false, false, false);
      read(filter);
    } else {
      common::AlwaysTrue filter;
      read(filter);
    }

    std::vector<vector_size_t> expectedRows;
    for (vector_size_t row = 0; row < rowCount; ++row) {
      if (!filtered ||
          (notNulls[row] && data[row] >= kLower && data[row] <= kUpper)) {
        expectedRows.push_back(row);
      }
    }
    ASSERT_EQ(reader->numValues(), expectedRows.size());
    if (filtered) {
      ASSERT_EQ(reader->outputRows().size(), expectedRows.size());
    }
    const auto actualValues = getValues<FloatType>(reader);
    const auto& resultNulls = reader->resultNullsForTest();
    for (size_t index = 0; index < expectedRows.size(); ++index) {
      const auto sourceRow = expectedRows[index];
      SCOPED_TRACE(fmt::format("sourceRow={}", sourceRow));
      if (filtered) {
        EXPECT_EQ(reader->outputRows()[index], sourceRow);
      }
      const bool actualNull = resultNulls &&
          bits::isBitNull(resultNulls->template as<uint64_t>(), index);
      EXPECT_EQ(actualNull, !notNulls[sourceRow]);
      if (notNulls[sourceRow]) {
        EXPECT_EQ(
            detail::alp::toPhysical<FloatType>(actualValues[index]),
            detail::alp::toPhysical<FloatType>(data[sourceRow]));
      }
    }
  }

  template <typename T>
  void testEncodingLevelAlpRandomizedSparse(
      EncodingType encodedValuesEncodingType) {
    SCOPED_TRACE(
        fmt::format(
            "dataType={} encodedValuesEncodingType={}",
            toString(TypeTraits<T>::dataType),
            toString(encodedValuesEncodingType)));

    constexpr int kRows = 512;
    constexpr T kLower = static_cast<T>(-25);
    constexpr T kUpper = static_cast<T>(25);

    std::mt19937 rng(0xA117);
    std::uniform_int_distribution<int32_t> valueDistribution{-5'000, 5'000};
    std::uniform_int_distribution<int32_t> rowDistribution{0, 3};

    std::vector<T> data(kRows);
    for (int i = 0; i < kRows; ++i) {
      data[i] = static_cast<T>(valueDistribution(rng)) / static_cast<T>(100);
    }
    for (int row = 0; row < kRows; row += 7) {
      data[row] = -T{0};
    }
    data[31] = std::numeric_limits<T>::infinity();
    data[127] = std::numeric_limits<T>::quiet_NaN();

    std::vector<vector_size_t> rowVec;
    for (int i = 0; i < kRows; ++i) {
      if (rowDistribution(rng) == 0) {
        rowVec.push_back(i);
      }
    }
    ASSERT_FALSE(rowVec.empty());

    auto input = makeRowVector(
        {makeFlatVector<T>(kRows, [&](auto i) { return data[i]; })});
    auto rowType = asRowType(input->type());
    auto ctx = makeFileContext(input);
    auto scanSpec = std::make_shared<common::ScanSpec>("root");
    scanSpec->addAllChildFields(*rowType);
    scanSpec->childByName("c0")->setFilter(
        std::make_unique<common::FloatingPointRange<T>>(
            kLower, false, false, kUpper, false, false, false));
    auto ownedReader = buildFloatingPointReader<T>(*ctx, rowType, *scanSpec);
    auto* reader = ownedReader.get();

    RowSet rows(rowVec.data(), rowVec.size());
    reader->doPrepareRead(0, rows, nullptr);

    Buffer buffer(*pool());
    auto encoding = createFromCustomLayout<T>(
        makeAlpEncodingLayout(encodedValuesEncodingType),
        data,
        *pool(),
        buffer);
    ASSERT_EQ(encoding->encodingType(), EncodingType::ALP);

    common::FloatingPointRange<T> filter(
        kLower, false, false, kUpper, false, false, false);
    dwio::common::ExtractToReader extractValues(reader);
    constexpr bool kIsDense = false;
    DecoderVisitor<
        T,
        common::FloatingPointRange<T>,
        dwio::common::ExtractToReader,
        kIsDense>
        visitor(filter, reader, rows, extractValues);
    auto params = makeReadWithVisitorParams(visitor, rows, pool());

    dispatchCallReadWithVisitor(*encoding, visitor, params);

    std::vector<T> expectedValues;
    for (const auto row : rowVec) {
      if (data[row] >= kLower && data[row] <= kUpper) {
        expectedValues.push_back(data[row]);
      }
    }

    EXPECT_EQ(reader->numValues(), expectedValues.size());
    const auto actualValues = getValues<T>(reader);
    ASSERT_EQ(actualValues.size(), expectedValues.size());
    for (int i = 0; i < static_cast<int>(expectedValues.size()); ++i) {
      SCOPED_TRACE(fmt::format("valueIndex={}", i));
      EXPECT_EQ(actualValues[i], expectedValues[i]);
    }
  }

  template <typename T>
  void testDictionaryAwareFloatingPointReads(
      EncodingType indicesEncoding,
      bool upperUnbounded,
      bool nullable,
      bool nullAllowed) {
    using Bits = std::conditional_t<sizeof(T) == 4, uint32_t, uint64_t>;
    constexpr Bits kNaNBits = static_cast<Bits>(
        sizeof(T) == 4 ? 0x7fc00000ULL : 0x7ff8000000000000ULL);
    constexpr Bits kSignBit = Bits{1} << (sizeof(T) * 8 - 1);
    constexpr vector_size_t kRows{257};
    std::vector<T> data(kRows);
    for (vector_size_t row = 0; row < kRows; ++row) {
      switch (row % 19) {
        case 0:
          data[row] = std::numeric_limits<T>::quiet_NaN();
          break;
        case 1:
          data[row] = std::numeric_limits<T>::infinity();
          break;
        case 2:
          data[row] = -std::numeric_limits<T>::infinity();
          break;
        case 3:
          data[row] = -T{0};
          break;
        case 4:
          data[row] = std::bit_cast<T>(static_cast<Bits>(kNaNBits | 1));
          break;
        case 5:
          data[row] =
              std::bit_cast<T>(static_cast<Bits>(kNaNBits | kSignBit | 2));
          break;
        default:
          data[row] = static_cast<T>((row % 19) - 10) / 4;
      }
    }
    auto input = makeRowVector({makeFlatVector<T>(data)});
    auto rowType = asRowType(input->type());
    auto context = makeFileContext(input);
    auto scanSpec = std::make_shared<common::ScanSpec>("root");
    scanSpec->addAllChildFields(*rowType);
    scanSpec->childByName("c0")->setFilter(
        std::make_unique<common::FloatingPointRange<T>>(
            -1.5, false, false, 1.5, upperUnbounded, false, nullAllowed));
    auto ownedReader =
        buildFloatingPointReader<T>(*context, rowType, *scanSpec);
    auto* reader = ownedReader.get();

    std::vector<vector_size_t> rowNumbers;
    for (vector_size_t row = 0; row < kRows; row += 3) {
      rowNumbers.push_back(row);
    }
    RowSet rows(rowNumbers.data(), rowNumbers.size());
    auto nulls =
        nullable ? allocateNulls(kRows, pool(), bits::kNotNull) : nullptr;
    std::vector<T> nonNullValues;
    for (vector_size_t row = 0; row < kRows; ++row) {
      if (nullable && row % 2 == 0) {
        bits::setNull(nulls->asMutable<uint64_t>(), row);
      } else {
        nonNullValues.push_back(data[row]);
      }
    }
    reader->doPrepareRead(
        0, rows, nulls != nullptr ? nulls->as<uint64_t>() : nullptr);
    Buffer buffer(*pool());
    auto encoding = createFromCustomLayout<T>(
        DictionaryEnc{
            TrivialEnc{},
            EncodingLayout{indicesEncoding, {}, CompressionType::Uncompressed}},
        nonNullValues,
        *pool(),
        buffer);
    common::FloatingPointRange<T> filter(
        -1.5, false, false, 1.5, upperUnbounded, false, nullAllowed);
    dwio::common::ExtractToReader extractValues(reader);
    DecoderVisitor<
        T,
        common::FloatingPointRange<T>,
        dwio::common::ExtractToReader,
        /*isDense=*/false>
        visitor(filter, reader, rows, extractValues);
    auto params = makeReadWithVisitorParams(visitor, rows, pool());
    params.dictionaryAwareReads = true;
    dispatchCallReadWithVisitor(*encoding, visitor, params);

    const auto& cache = reader->scanState().filterCache;

    // A filter that keeps nulls on a read with nulls takes the regular read,
    // which never builds the verdict cache.
    if (nullable && nullAllowed) {
      EXPECT_TRUE(cache.empty());
    } else {
      ASSERT_EQ(cache.size(), encoding->dictionarySize());
      for (uint32_t index = 0; index < encoding->dictionarySize(); ++index) {
        const auto value =
            *static_cast<const T*>(encoding->dictionaryEntry(index));
        EXPECT_EQ(
            cache[index],
            common::applyFilter(filter, value)
                ? dwio::common::FilterResult::kSuccess
                : dwio::common::FilterResult::kFailure);
      }
    }
    // Values compare as bit patterns so NaN payloads and signed zeros match
    // exactly. Null rows compare as nullopt.
    const auto outputBits = [&] {
      const auto values = getValues<T>(reader);
      const auto& resultNulls = reader->resultNullsForTest();
      std::vector<std::optional<Bits>> result;
      for (size_t index = 0; index < values.size(); ++index) {
        const bool isNull = resultNulls != nullptr &&
            bits::isBitNull(resultNulls->template as<uint64_t>(), index);
        result.push_back(
            isNull ? std::nullopt
                   : std::optional<Bits>(std::bit_cast<Bits>(values[index])));
      }
      return result;
    };
    const auto expectedBits =
        [&](const std::vector<vector_size_t>& outputRows) {
          std::vector<std::optional<Bits>> result;
          for (const auto row : outputRows) {
            result.push_back(
                nullable && row % 2 == 0
                    ? std::nullopt
                    : std::optional<Bits>(std::bit_cast<Bits>(data[row])));
          }
          return result;
        };

    std::vector<vector_size_t> expectedRows;
    for (const auto row : rowNumbers) {
      if (nullable && row % 2 == 0 ? nullAllowed
                                   : common::applyFilter(filter, data[row])) {
        expectedRows.push_back(row);
      }
    }
    const std::vector<vector_size_t> actualRows(
        reader->outputRows().begin(), reader->outputRows().end());
    EXPECT_EQ(actualRows, expectedRows);
    EXPECT_EQ(outputBits(), expectedBits(expectedRows));

    encoding->reset();
    reader->doPrepareRead(
        0, rows, nulls != nullptr ? nulls->as<uint64_t>() : nullptr);
    common::AlwaysTrue noFilter;
    DecoderVisitor<
        T,
        common::AlwaysTrue,
        dwio::common::ExtractToReader,
        /*isDense=*/false>
        projectionVisitor(noFilter, reader, rows, extractValues);
    auto projectionParams =
        makeReadWithVisitorParams(projectionVisitor, rows, pool());
    projectionParams.dictionaryAwareReads = true;
    dispatchCallReadWithVisitor(*encoding, projectionVisitor, projectionParams);

    EXPECT_EQ(projectionVisitor.rowIndex(), rows.size());
    EXPECT_EQ(outputBits(), expectedBits(rowNumbers));
  }

  // Runs testDictionaryAwareFloatingPointReads() over every index encoding,
  // filter bound and null option.
  template <typename T>
  void testDictionaryAwareFloatingPointCases() {
    for (const auto indicesEncoding :
         {EncodingType::Trivial, EncodingType::FixedBitWidth}) {
      SCOPED_TRACE(toString(indicesEncoding));
      for (const bool upperUnbounded : {false, true}) {
        SCOPED_TRACE(fmt::format("upperUnbounded={}", upperUnbounded));
        for (const bool nullable : {false, true}) {
          SCOPED_TRACE(fmt::format("nullable={}", nullable));
          for (const bool nullAllowed : {false, true}) {
            SCOPED_TRACE(fmt::format("nullAllowed={}", nullAllowed));
            testDictionaryAwareFloatingPointReads<T>(
                indicesEncoding, upperUnbounded, nullable, nullAllowed);
          }
        }
      }
    }
  }

  // Reads a dictionary-encoded integer column with 'indicesLayout' as the index
  // encoding, and checks output rows, values and null bits. With
  // 'dictionaryAwareReads' the read takes the dictionary-aware path; without
  // it, the default path decodes the indices through DictionaryIndicesHook,
  // which takes the index encoding's bulk path only with 'scanFastPath'.
  // Covers a BigintRange filter that accepts or rejects nulls, with and
  // without values, then a projection without a filter. Reads every
  // 'rowStep'th row, which must be 1 when 'kIsDense' is true.
  template <typename T, bool kIsDense>
  void testDictionaryAwareIntegerReads(
      vector_size_t rowStep,
      const std::function<bool(vector_size_t)>& isNullAt,
      const EncodingLayout& indicesLayout,
      bool dictionaryAwareReads,
      bool scanFastPath) {
    constexpr vector_size_t kRows{257};
    constexpr int64_t kFilterMin{200};
    constexpr int64_t kFilterMax{800};
    const auto valueAt = [](vector_size_t row) {
      return static_cast<T>((row * 9'973) % 1'000);
    };
    auto input = makeRowVector({makeFlatVector<T>(kRows, valueAt)});
    auto rowType = asRowType(input->type());
    auto context = makeFileContext(input);

    std::vector<vector_size_t> rowNumbers;
    for (vector_size_t row = 0; row < kRows; row += rowStep) {
      rowNumbers.push_back(row);
    }
    const RowSet rows(rowNumbers.data(), rowNumbers.size());
    auto nulls = allocateNulls(kRows, pool(), bits::kNotNull);
    std::vector<T> nonNullValues;
    for (vector_size_t row = 0; row < kRows; ++row) {
      if (isNullAt(row)) {
        bits::setNull(nulls->asMutable<uint64_t>(), row);
      } else {
        nonNullValues.push_back(valueAt(row));
      }
    }
    const uint64_t* rawNulls =
        nonNullValues.size() < kRows ? nulls->as<uint64_t>() : nullptr;

    const auto integerReader = [](dwio::common::SelectiveColumnReader* root) {
      auto* structReader =
          dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(root);
      return static_cast<IntegerColumnReaderTestAccessor*>(
          dynamic_cast<IntegerColumnReader*>(structReader->children()[0]));
    };
    const auto expectValues =
        [&](IntegerColumnReaderTestAccessor* reader,
            const std::vector<vector_size_t>& outputRows) {
          const auto values = getValues<T>(reader);
          ASSERT_EQ(values.size(), outputRows.size());
          const auto& resultNulls = reader->resultNullsForTest();
          std::vector<std::optional<T>> expected;
          std::vector<std::optional<T>> actual;
          for (size_t index = 0; index < outputRows.size(); ++index) {
            expected.push_back(
                isNullAt(outputRows[index])
                    ? std::nullopt
                    : std::optional<T>(valueAt(outputRows[index])));
            const bool isNull = resultNulls != nullptr &&
                bits::isBitNull(resultNulls->as<uint64_t>(), index);
            actual.push_back(
                isNull ? std::nullopt : std::optional<T>(values[index]));
          }
          EXPECT_EQ(actual, expected);
        };

    for (const bool nullAllowed : {false, true}) {
      SCOPED_TRACE(fmt::format("nullAllowed={}", nullAllowed));
      std::vector<vector_size_t> expectedRows;
      for (const auto row : rowNumbers) {
        if (isNullAt(row)
                ? nullAllowed
                : (valueAt(row) >= kFilterMin && valueAt(row) <= kFilterMax)) {
          expectedRows.push_back(row);
        }
      }
      for (const bool filterOnly : {false, true}) {
        SCOPED_TRACE(fmt::format("filterOnly={}", filterOnly));
        auto scanSpec = std::make_shared<common::ScanSpec>("root");
        scanSpec->addAllChildFields(*rowType);
        auto* valueSpec = scanSpec->childByName("c0");
        valueSpec->setFilter(
            std::make_unique<common::BigintRange>(
                kFilterMin, kFilterMax, nullAllowed));
        valueSpec->setProjectOut(!filterOnly);
        auto root = buildReader(*context, rowType, *scanSpec);
        auto* reader = integerReader(root.get());
        ASSERT_NE(reader, nullptr);
        reader->template doPrepareRead<T>(0, rows, rawNulls);

        Buffer buffer(*pool());
        auto encoding = createFromCustomLayout<T>(
            DictionaryEnc{.indices = indicesLayout},
            nonNullValues,
            *pool(),
            buffer);
        common::BigintRange filter(kFilterMin, kFilterMax, nullAllowed);
        const auto read = [&](auto extractValues) {
          DecoderVisitor<
              T,
              common::BigintRange,
              decltype(extractValues),
              kIsDense>
              visitor(filter, reader, rows, extractValues);
          auto params = makeReadWithVisitorParams(visitor, rows, pool());
          params.dictionaryAwareReads = dictionaryAwareReads;
          params.scanFastPath = scanFastPath;
          dispatchCallReadWithVisitor(*encoding, visitor, params);
          EXPECT_EQ(visitor.rowIndex(), rows.size());
        };
        if (filterOnly) {
          read(dwio::common::DropValues{});
        } else {
          read(dwio::common::ExtractToReader(reader));
        }

        const std::vector<vector_size_t> actualRows(
            reader->outputRows().begin(), reader->outputRows().end());
        EXPECT_EQ(actualRows, expectedRows);

        // A filter-only read on the regular path leaves numValues to
        // ChunkedDecoder, which sets it to the output row count after each
        // chunk. Dictionary-aware reads take the regular path too when the
        // filter keeps nulls and the read has nulls.
        const bool fusedRead =
            dictionaryAwareReads && !(nullAllowed && rawNulls != nullptr);
        if (fusedRead || !filterOnly) {
          EXPECT_EQ(reader->numValues(), expectedRows.size());
        }
        if (!filterOnly) {
          expectValues(reader, expectedRows);
        }
      }
    }

    SCOPED_TRACE("projection");
    auto scanSpec = std::make_shared<common::ScanSpec>("root");
    scanSpec->addAllChildFields(*rowType);
    auto root = buildReader(*context, rowType, *scanSpec);
    auto* reader = integerReader(root.get());
    ASSERT_NE(reader, nullptr);
    reader->template doPrepareRead<T>(0, rows, rawNulls);
    Buffer buffer(*pool());
    auto encoding = createFromCustomLayout<T>(
        DictionaryEnc{.indices = indicesLayout},
        nonNullValues,
        *pool(),
        buffer);
    common::AlwaysTrue noFilter;
    dwio::common::ExtractToReader extractValues(reader);
    DecoderVisitor<
        T,
        common::AlwaysTrue,
        dwio::common::ExtractToReader,
        kIsDense>
        visitor(noFilter, reader, rows, extractValues);
    auto params = makeReadWithVisitorParams(visitor, rows, pool());
    params.dictionaryAwareReads = dictionaryAwareReads;
    params.scanFastPath = scanFastPath;
    dispatchCallReadWithVisitor(*encoding, visitor, params);

    EXPECT_EQ(visitor.rowIndex(), rows.size());
    expectValues(reader, rowNumbers);
  }

  // Reads every 'rowStep'th of 'numSelected * rowStep' BIGINT rows through a
  // dictionary with 'indicesLayout' indices on the dictionary-aware path, for
  // every null pattern and every pass/fail pattern of the selected rows, and
  // checks output rows, values and null bits against a row-by-row reference.
  // The BigintRange [200, 800] accepts nulls. useBulkPath() declines that
  // filter when the read has nulls, so DictionaryEncoding takes its regular
  // read then, and its fused read when the read has no nulls. A passing row
  // holds 300 plus its row number and a failing row holds its row number. With
  // 'singleValue', every non-null row holds 500 or 100 instead, so all indices
  // are 0, as ConstantEncoding needs.
  template <bool kIsDense>
  void testDictionaryAwareNullAcceptingFilter(
      const EncodingLayout& indicesLayout,
      bool singleValue,
      bool scanFastPath,
      vector_size_t numSelected,
      vector_size_t rowStep) {
    constexpr int64_t kFilterMin{200};
    constexpr int64_t kFilterMax{800};
    const vector_size_t numRows = numSelected * rowStep;
    auto input = makeRowVector(
        {makeFlatVector<int64_t>(numRows, [](auto row) { return row; })});
    auto rowType = asRowType(input->type());
    auto context = makeFileContext(input);

    // The bulk paths load a full SIMD batch of row numbers, so the row set
    // needs padding past its last row.
    std::vector<vector_size_t> rowNumbers(
        numSelected + xsimd::batch<int32_t>::size);
    for (vector_size_t index = 0; index < numSelected; ++index) {
      rowNumbers[index] = index * rowStep;
    }
    const RowSet rows(rowNumbers.data(), numSelected);
    common::BigintRange filter(kFilterMin, kFilterMax, /*nullAllowed=*/true);

    for (const bool filterOnly : {false, true}) {
      SCOPED_TRACE(fmt::format("filterOnly={}", filterOnly));
      auto scanSpec = std::make_shared<common::ScanSpec>("root");
      scanSpec->addAllChildFields(*rowType);
      auto* valueSpec = scanSpec->childByName("c0");
      valueSpec->setFilter(
          std::make_unique<common::BigintRange>(
              kFilterMin, kFilterMax, /*nullAllowed=*/true));
      valueSpec->setProjectOut(!filterOnly);
      auto root = buildReader(*context, rowType, *scanSpec);
      auto* structReader =
          dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(
              root.get());
      auto* reader = static_cast<IntegerColumnReaderTestAccessor*>(
          dynamic_cast<IntegerColumnReader*>(structReader->children()[0]));
      ASSERT_NE(reader, nullptr);

      for (uint32_t nullMask = 0; nullMask < (1U << numSelected); ++nullMask) {
        const auto numNonNulls = numSelected - __builtin_popcount(nullMask);
        const uint32_t numPassMasks = singleValue ? 2 : 1U << numNonNulls;
        for (uint32_t passMask = 0; passMask < numPassMasks; ++passMask) {
          SCOPED_TRACE(
              fmt::format("nullMask={:#x} passMask={:#x}", nullMask, passMask));
          auto nulls = allocateNulls(numRows, pool(), bits::kNotNull);
          std::vector<int64_t> nonNullValues;
          std::vector<vector_size_t> expectedRows;
          std::vector<std::optional<int64_t>> expectedValues;
          vector_size_t nonNullIndex{0};
          for (vector_size_t row = 0; row < numRows; ++row) {
            const bool selected = row % rowStep == 0;
            if (selected && ((nullMask >> (row / rowStep)) & 1)) {
              bits::setNull(nulls->asMutable<uint64_t>(), row);
              expectedRows.push_back(row);
              expectedValues.emplace_back(std::nullopt);
              continue;
            }
            const bool passes = singleValue
                ? passMask == 1
                : selected && ((passMask >> nonNullIndex++) & 1);
            const int64_t value =
                singleValue ? (passes ? 500 : 100) : (passes ? 300 + row : row);
            nonNullValues.push_back(value);
            if (selected && passes) {
              expectedRows.push_back(row);
              expectedValues.emplace_back(value);
            }
          }

          // All-null ranges never reach the encoding.
          if (nonNullValues.empty()) {
            continue;
          }

          const uint64_t* rawNulls =
              static_cast<vector_size_t>(nonNullValues.size()) < numRows
              ? nulls->as<uint64_t>()
              : nullptr;
          reader->template doPrepareRead<int64_t>(0, rows, rawNulls);
          Buffer buffer(*pool());
          auto encoding = createFromCustomLayout<int64_t>(
              DictionaryEnc{.indices = indicesLayout},
              nonNullValues,
              *pool(),
              buffer);
          const auto read = [&](auto extractValues) {
            DecoderVisitor<
                int64_t,
                common::BigintRange,
                decltype(extractValues),
                kIsDense>
                visitor(filter, reader, rows, extractValues);
            auto params = makeReadWithVisitorParams(visitor, rows, pool());
            params.dictionaryAwareReads = true;
            params.scanFastPath = scanFastPath;
            dispatchCallReadWithVisitor(*encoding, visitor, params);
            EXPECT_EQ(visitor.rowIndex(), rows.size());
          };
          if (filterOnly) {
            read(dwio::common::DropValues{});
          } else {
            read(dwio::common::ExtractToReader(reader));
          }

          const std::vector<vector_size_t> actualRows(
              reader->outputRows().begin(), reader->outputRows().end());
          ASSERT_EQ(actualRows, expectedRows);

          // A read with nulls takes the regular read. Filter-only, it leaves
          // numValues to ChunkedDecoder.
          if (!filterOnly || rawNulls == nullptr) {
            ASSERT_EQ(reader->numValues(), expectedRows.size());
          }
          if (!filterOnly) {
            const auto values = getValues<int64_t>(reader);
            const auto& resultNulls = reader->resultNullsForTest();
            std::vector<std::optional<int64_t>> actualValues;
            const auto numValues = static_cast<vector_size_t>(values.size());
            for (vector_size_t index = 0; index < numValues; ++index) {
              const bool isNull = resultNulls != nullptr &&
                  bits::isBitNull(resultNulls->as<uint64_t>(), index);
              actualValues.push_back(
                  isNull ? std::nullopt
                         : std::optional<int64_t>(values[index]));
            }
            ASSERT_EQ(actualValues, expectedValues);
          }
        }
      }
    }
  }

  template <typename FloatType>
  std::unique_ptr<FloatingPointColumnReaderTestAccessor<FloatType>>
  buildFloatingPointReader(
      FileContext& ctx,
      const RowTypePtr& rowType,
      common::ScanSpec& scanSpec) {
    NimbleParams params(
        *pool(),
        ctx.stats,
        ctx.readerBase->nimbleSchema()->asRow().childAt(0),
        *ctx.streams,
        ctx.rowSizeTracker.get(),
        ctx.encodingFactory);
    auto reader =
        std::make_unique<FloatingPointColumnReaderTestAccessor<FloatType>>(
            rowType->childAt(0),
            ctx.readerBase->fileSchemaWithId()->childAt(0),
            params,
            *scanSpec.childByName("c0"));
    ctx.streams->load();
    return reader;
  }

  std::unique_ptr<dwio::common::SelectiveColumnReader> buildReader(
      FileContext& ctx,
      const RowTypePtr& rowType,
      common::ScanSpec& scanSpec,
      bool scanFastPath = false) {
    NimbleParams params(
        *pool(),
        ctx.stats,
        ctx.readerBase->nimbleSchema(),
        *ctx.streams,
        ctx.rowSizeTracker.get(),
        ctx.encodingFactory,
        /*preserveFlatMapsInMemory=*/false,
        /*nimblePreserveDictionaryEncoding=*/false,
        /*lazyIoColumns=*/nullptr,
        /*lazyColumnIo=*/false,
        /*dictionaryAwareReads=*/false,
        scanFastPath);

    auto reader = buildColumnReader(
        rowType,
        ctx.readerBase->fileSchemaWithId(),
        params,
        scanSpec,
        /*isRoot=*/true);
    reader->setIsTopLevel();
    ctx.streams->load();
    return reader;
  }

  std::unique_ptr<Encoding> decodeEncoding(
      std::string_view encoded,
      velox::memory::MemoryPool& memPool) {
    return EncodingFactory().create(
        memPool, encoded, nullptr, Encoding::Options{});
  }

  template <typename V>
  void dispatchCallReadWithVisitor(
      Encoding& encoding,
      V& visitor,
      ReadWithVisitorParams& params) {
    nimble::callReadWithVisitor(encoding, visitor, params);
  }

  // Encode data with a custom layout, then decode with the appropriate factory.
  template <typename T>
  std::unique_ptr<Encoding> createFromCustomLayout(
      const EncodingLayout& layout,
      const std::vector<T>& data,
      velox::memory::MemoryPool& memPool,
      Buffer& buffer) {
    auto policy = std::make_unique<ReplayedEncodingSelectionPolicy<T>>(
        layout,
        CompressionOptions{},
        [](DataType type) -> std::unique_ptr<EncodingSelectionPolicyBase> {
          UNIQUE_PTR_FACTORY(type, TrivialNestedPolicy);
        });
    auto encoded = EncodingFactory::encode<T>(
        std::move(policy),
        std::span<const T>(data.data(), data.size()),
        buffer);
    return decodeEncoding(encoded, memPool);
  }

  /// Manually encode data as MainlyConstant wrapping Dictionary.
  /// Works for all types including string_view (unlike createFromCustomLayout
  /// which fails for string_view due to nested sub-encoding depth).
  template <typename T>
  std::unique_ptr<Encoding> encodeMainlyConstantDictionary(
      const std::vector<T>& values) {
    using PhysicalType = typename TypeTraits<T>::physicalType;
    NIMBLE_CHECK(!values.empty());
    const uint32_t rowCount = values.size();

    std::unordered_map<PhysicalType, uint32_t> counts;
    for (const auto& v : values) {
      ++counts[reinterpret_cast<const PhysicalType&>(v)];
    }
    PhysicalType commonValue{};
    uint32_t maxCount = 0;
    for (const auto& [val, cnt] : counts) {
      if (cnt > maxCount) {
        maxCount = cnt;
        commonValue = val;
      }
    }

    nimble::Vector<bool> isCommon{pool(), rowCount, false};
    nimble::Vector<T> otherVec{pool()};
    for (size_t i = 0; i < values.size(); ++i) {
      if (reinterpret_cast<const PhysicalType&>(values[i]) == commonValue) {
        isCommon[i] = true;
      } else {
        otherVec.push_back(values[i]);
      }
    }

    auto isCommonSpan = std::span<const bool>(isCommon.data(), isCommon.size());
    Buffer isCommonBuf{*pool()};
    EncodingSelection<bool> isCommonSel{
        {.encodingType = EncodingType::Trivial},
        Statistics<bool>::create(isCommonSpan),
        std::make_unique<TrivialNestedPolicy<bool>>()};
    auto serializedIsCommon =
        TrivialEncoding<bool>::encode(isCommonSel, isCommonSpan, isCommonBuf);

    auto otherSpan = std::span<const PhysicalType>(
        reinterpret_cast<const PhysicalType*>(otherVec.data()),
        otherVec.size());
    Buffer otherBuf{*pool()};
    EncodingSelection<PhysicalType> otherSel{
        {.encodingType = EncodingType::Dictionary},
        Statistics<PhysicalType>::create(otherSpan),
        std::make_unique<TrivialNestedPolicy<T>>()};
    auto serializedOther =
        DictionaryEncoding<T>::encode(otherSel, otherSpan, otherBuf);

    uint32_t encodingSize = Encoding::kPrefixSize + 8 +
        serializedIsCommon.size() + serializedOther.size();
    if constexpr (isNumericType<PhysicalType>()) {
      encodingSize += sizeof(PhysicalType);
    } else {
      encodingSize += 4 + commonValue.size();
    }
    auto& buf = mcDictBuffer_;
    buf = std::make_unique<Buffer>(*pool());
    char* reserved = buf->reserve(encodingSize);
    char* pos = reserved;
    encoding::writeChar(static_cast<char>(EncodingType::MainlyConstant), pos);
    encoding::writeChar(static_cast<char>(TypeTraits<T>::dataType), pos);
    encoding::writeUint32(rowCount, pos);
    encoding::writeString(serializedIsCommon, pos);
    encoding::writeString(serializedOther, pos);
    encoding::write<PhysicalType>(commonValue, pos);

    return EncodingFactory().create(
        *pool(),
        std::string_view(reserved, encodingSize),
        [this](uint32_t size) {
          mcDictStringBuffers_.push_back(
              velox::AlignedBuffer::allocate<char>(size, pool()));
          return mcDictStringBuffers_.back()->asMutable<void>();
        },
        Encoding::Options{});
  }

  // Encodes the non-null 'values' with 'layout'. When 'nullable', wraps them in
  // a Nullable encoding that marks the rows where 'notNulls' is false.
  std::string_view encodeConstantTestChunk(
      const EncodingLayout& layout,
      const std::vector<int64_t>& values,
      const Vector<bool>& notNulls,
      bool nullable,
      Buffer& buffer) {
    auto policy = std::make_unique<ReplayedEncodingSelectionPolicy<int64_t>>(
        layout,
        CompressionOptions{},
        [](DataType type) -> std::unique_ptr<EncodingSelectionPolicyBase> {
          UNIQUE_PTR_FACTORY(type, TrivialNestedPolicy);
        });
    const auto encoded = EncodingFactory::encode<int64_t>(
        std::move(policy),
        std::span<const int64_t>(values.data(), values.size()),
        buffer);
    if (!nullable) {
      return encoded;
    }
    const auto encodedNulls = EncodingFactory::encode<bool>(
        std::make_unique<TrivialNestedPolicy<bool>>(),
        std::span<const bool>(notNulls.data(), notNulls.size()),
        buffer);
    return NullableEncoding<int64_t>::encodeNullable(
        static_cast<uint32_t>(notNulls.size()), encoded, encodedNulls, buffer);
  }

  // Layout capture omits a Nullable wrapper, so this checks the encoding of the
  // non-null values.
  void expectConstantEncoding(FileContext& ctx) {
    const auto captured = captureFirstColumnEncoding(ctx);
    ASSERT_TRUE(captured.has_value());
    EXPECT_EQ(captured->encodingType(), EncodingType::Constant);
  }

  // Reads one Constant chunk through readWithVisitor and checks the output
  // against the input. The cases vary row density, nulls, and the filter.
  // 'scanFastPath' lets eligible reads take the bulk path.
  void testConstantEncodingRead(
      const ConstantReadCase& testCase,
      bool scanFastPath) {
    SCOPED_TRACE(
        fmt::format(
            "nullable={} sparse={} filter={} nullAllowed={} filterOnly={} "
            "scanFastPath={}",
            testCase.nullable,
            testCase.sparse,
            static_cast<int>(testCase.filter),
            testCase.nullAllowed,
            testCase.filterOnly,
            scanFastPath));
    constexpr vector_size_t kRows = 200;
    const bool filtered = testCase.filter != ConstantFilter::kNone;
    const auto isNull = [&](vector_size_t row) {
      return testCase.nullable && row % 7 == 0;
    };

    // The file only provides the reader that holds the visitor state.
    auto input = makeRowVector(
        {makeFlatVector<int64_t>(kRows, [](auto) { return kConstantValue; })});
    auto rowType = asRowType(input->type());
    auto ctx = makeFileContext(input);
    auto scanSpec = std::make_shared<common::ScanSpec>("root");
    scanSpec->addAllChildFields(*rowType);
    // As in a production scan, an unfiltered column has no filter in its spec.
    auto* childSpec = scanSpec->childByName("c0");
    if (filtered) {
      childSpec->setFilter(
          makeConstantRange(testCase.filter, testCase.nullAllowed));
    }
    if (testCase.filterOnly) {
      childSpec->setProjectOut(false);
    }
    auto root = buildReader(*ctx, rowType, *scanSpec);
    auto* structReader =
        dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(
            root.get());
    auto* reader = static_cast<IntegerColumnReaderTestAccessor*>(
        dynamic_cast<IntegerColumnReader*>(structReader->children()[0]));
    ASSERT_NE(reader, nullptr);

    std::vector<vector_size_t> rowVec;
    for (vector_size_t row = 0; row < kRows; ++row) {
      if (!testCase.sparse || row % 3 != 1) {
        rowVec.push_back(row);
      }
    }
    const RowSet rows(rowVec.data(), rowVec.size());
    reader->doPrepareRead<int64_t>(0, rows, nullptr);

    std::vector<int64_t> nonNullValues;
    Vector<bool> notNulls(pool(), kRows, true);
    for (vector_size_t row = 0; row < kRows; ++row) {
      notNulls[row] = !isNull(row);
      if (!isNull(row)) {
        nonNullValues.push_back(kConstantValue);
      }
    }
    Buffer buffer(*pool());
    const auto encoded = encodeConstantTestChunk(
        ConstantEnc{}, nonNullValues, notNulls, testCase.nullable, buffer);
    auto encoding = EncodingFactory().create(
        *pool(), encoded, nullptr, Encoding::Options{});

    // A filter that accepts nulls cannot use the bulk path on data with nulls.
    const bool expectFastPath = process::hasSimd() &&
        (!filtered || !testCase.nullable || !testCase.nullAllowed);
    const auto read = [&](auto isDense, auto& filter, auto extract) {
      using Filter = std::remove_reference_t<decltype(filter)>;
      using Extract = decltype(extract);
      DecoderVisitor<int64_t, Filter, Extract, decltype(isDense)::value>
          visitor(filter, reader, rows, extract);
      EXPECT_EQ(
          dwio::common::useFastPath(visitor, testCase.nullable),
          expectFastPath);
      auto params = makeReadWithVisitorParams(visitor, rows, pool());
      params.scanFastPath = scanFastPath;
      dispatchCallReadWithVisitor(*encoding, visitor, params);
      EXPECT_EQ(visitor.rowIndex(), rows.size());
    };
    const auto dispatch = [&](auto isDense) {
      if (!filtered) {
        common::AlwaysTrue filter;
        read(isDense, filter, dwio::common::ExtractToReader(reader));
        return;
      }
      auto filter = makeConstantRange(testCase.filter, testCase.nullAllowed);
      if (testCase.filterOnly) {
        read(isDense, *filter, dwio::common::DropValues{});
      } else {
        read(isDense, *filter, dwio::common::ExtractToReader(reader));
      }
    };
    if (testCase.sparse) {
      dispatch(std::false_type{});
    } else {
      dispatch(std::true_type{});
    }

    std::vector<vector_size_t> expectedRows;
    for (const auto row : rowVec) {
      if (!filtered ||
          (isNull(row) ? testCase.nullAllowed
                       : testCase.filter == ConstantFilter::kPass)) {
        expectedRows.push_back(row);
      }
    }
    if (filtered) {
      ASSERT_EQ(reader->outputRows().size(), expectedRows.size());
      EXPECT_TRUE(
          std::equal(
              expectedRows.begin(),
              expectedRows.end(),
              reader->outputRows().begin()));
    }
    if (testCase.filterOnly) {
      return;
    }
    ASSERT_EQ(reader->numValues(), expectedRows.size());
    const auto values = getValues<int64_t>(reader);
    const auto& nulls = reader->resultNullsForTest();
    for (vector_size_t i = 0; i < reader->numValues(); ++i) {
      SCOPED_TRACE(fmt::format("output={} row={}", i, expectedRows[i]));
      const bool expectNull = isNull(expectedRows[i]);
      const bool actualNull =
          nulls && bits::isBitNull(nulls->template as<uint64_t>(), i);
      ASSERT_EQ(actualNull, expectNull);
      if (!expectNull) {
        EXPECT_EQ(values[i], kConstantValue);
      }
    }
  }

  // Reads a stream that alternates Constant and other chunks in batches that
  // straddle the chunk boundaries. The bulk path starts and ends mid-chunk, so
  // the reader state it leaves must line up with the chunks around it.
  // 'scanFastPath' lets eligible reads take the bulk path.
  void testConstantChunks(
      bool nullable,
      bool sparse,
      bool filtered,
      bool filterOnly,
      bool scanFastPath) {
    SCOPED_TRACE(
        fmt::format(
            "nullable={} sparse={} filtered={} filterOnly={} scanFastPath={}",
            nullable,
            sparse,
            filtered,
            filterOnly,
            scanFastPath));
    struct Chunk {
      vector_size_t numRows;
      bool constant;
      int64_t value;
    };
    // A constant chunk holds its 'value'. The other chunk holds 100 + row.
    const std::vector<Chunk> chunks{
        {70, true, 7}, {60, false, 0}, {90, true, 9}, {80, true, 7}};
    vector_size_t totalRows{0};
    std::vector<int64_t> valueAt;
    for (const auto& chunk : chunks) {
      totalRows += chunk.numRows;
      for (vector_size_t i = 0; i < chunk.numRows; ++i) {
        valueAt.push_back(
            chunk.constant ? chunk.value
                           : 100 + static_cast<int64_t>(valueAt.size()));
      }
    }
    const auto isNull = [&](vector_size_t row) {
      return nullable && row % 5 == 0;
    };
    const auto passes = [&](vector_size_t row) {
      return !filtered || (!isNull(row) && valueAt[row] == 7);
    };

    Buffer buffer(*pool());
    const EncodingLayout constantLayout = ConstantEnc{};
    const EncodingLayout trivialLayout = TrivialEnc{};
    std::string streamData;
    vector_size_t chunkBegin{0};
    for (const auto& chunk : chunks) {
      std::vector<int64_t> nonNullValues;
      Vector<bool> notNulls(pool(), chunk.numRows, true);
      for (vector_size_t i = 0; i < chunk.numRows; ++i) {
        notNulls[i] = !isNull(chunkBegin + i);
        if (notNulls[i]) {
          nonNullValues.push_back(valueAt[chunkBegin + i]);
        }
      }
      const auto encoded = encodeConstantTestChunk(
          chunk.constant ? constantLayout : trivialLayout,
          nonNullValues,
          notNulls,
          nullable,
          buffer);
      const auto offset = streamData.size();
      streamData.resize(offset + kChunkHeaderSize + encoded.size());
      auto* position = streamData.data() + offset;
      writeChunkHeader(
          static_cast<uint32_t>(encoded.size()),
          CompressionType::Uncompressed,
          position);
      encoding::writeBytes(encoded, position);
      chunkBegin += chunk.numRows;
    }

    auto input = makeRowVector({makeFlatVector<int64_t>(
        totalRows, [&](auto row) { return valueAt[row]; })});
    auto rowType = asRowType(input->type());
    auto ctx = makeFileContext(input);
    auto scanSpec = std::make_shared<common::ScanSpec>("root");
    scanSpec->addAllChildFields(*rowType);
    auto* childSpec = scanSpec->childByName("c0");
    if (filtered) {
      childSpec->setFilter(std::make_unique<common::BigintRange>(7, 7, false));
    }
    if (filterOnly) {
      childSpec->setProjectOut(false);
    }
    auto root = buildReader(*ctx, rowType, *scanSpec);
    auto* structReader =
        dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(
            root.get());
    auto* reader = static_cast<IntegerColumnReaderTestAccessor*>(
        dynamic_cast<IntegerColumnReader*>(structReader->children()[0]));
    ASSERT_NE(reader, nullptr);

    ChunkedDecoder decoder(
        std::make_unique<dwio::common::SeekableArrayInputStream>(
            streamData.data(), streamData.size()),
        nullptr,
        false,
        &ctx->encodingFactory,
        pool(),
        /*decodingStats=*/nullptr,
        /*dictionaryAlphabetLoader=*/nullptr,
        /*dictionaryAwareReads=*/false,
        scanFastPath);
    constexpr vector_size_t kBatchSize{53};
    for (vector_size_t offset = 0; offset < totalRows; offset += kBatchSize) {
      SCOPED_TRACE(fmt::format("offset={}", offset));
      const auto count = std::min(kBatchSize, totalRows - offset);
      std::vector<vector_size_t> rowVec;
      for (vector_size_t row = 0; row < count; ++row) {
        // Sparse reads skip a third of the rows but keep the last one, so the
        // read offset advances by exactly 'count'.
        if (!sparse || row % 3 != 1 || row == count - 1) {
          rowVec.push_back(row);
        }
      }
      const RowSet rows(rowVec.data(), rowVec.size());
      reader->doPrepareRead<int64_t>(offset, rows, nullptr);

      const auto read = [&](auto isDense, auto& filter, auto extract) {
        using Filter = std::remove_reference_t<decltype(filter)>;
        using Extract = decltype(extract);
        DecoderVisitor<int64_t, Filter, Extract, decltype(isDense)::value>
            visitor(filter, reader, rows, extract);
        decoder.readWithVisitor(visitor);
        EXPECT_EQ(visitor.rowIndex(), rows.size());
      };
      const auto dispatch = [&](auto isDense) {
        if (!filtered) {
          common::AlwaysTrue filter;
          read(isDense, filter, dwio::common::ExtractToReader(reader));
          return;
        }
        common::BigintRange filter(7, 7, false);
        if (filterOnly) {
          read(isDense, filter, dwio::common::DropValues{});
        } else {
          read(isDense, filter, dwio::common::ExtractToReader(reader));
        }
      };
      if (sparse) {
        dispatch(std::false_type{});
      } else {
        dispatch(std::true_type{});
      }
      reader->advanceReadOffset(rows);

      std::vector<vector_size_t> expectedRows;
      for (const auto row : rowVec) {
        if (passes(offset + row)) {
          expectedRows.push_back(row);
        }
      }
      if (filtered) {
        ASSERT_EQ(reader->outputRows().size(), expectedRows.size());
        EXPECT_TRUE(
            std::equal(
                expectedRows.begin(),
                expectedRows.end(),
                reader->outputRows().begin()));
      }
      if (filterOnly) {
        continue;
      }
      ASSERT_EQ(reader->numValues(), expectedRows.size());
      const auto values = getValues<int64_t>(reader);
      const auto& nulls = reader->resultNullsForTest();
      for (vector_size_t i = 0; i < reader->numValues(); ++i) {
        const auto row = offset + expectedRows[i];
        SCOPED_TRACE(fmt::format("output={} row={}", i, row));
        const bool expectNull = isNull(row);
        const bool actualNull =
            nulls && bits::isBitNull(nulls->template as<uint64_t>(), i);
        ASSERT_EQ(actualNull, expectNull);
        if (!expectNull) {
          EXPECT_EQ(values[i], valueAt[row]);
        }
      }
    }
  }

  // Reads a column whose chunks hold a single value through the non-legacy
  // reader and checks the output against the input. 'scanFastPath' lets
  // eligible reads take the bulk path.
  template <typename T>
  void testConstantColumn(
      const T& value,
      const T& otherValue,
      bool nullable,
      ConstantFilter filter,
      bool scanFastPath) {
    SCOPED_TRACE(
        fmt::format(
            "type={} nullable={} filter={} scanFastPath={}",
            CppToType<T>::create()->toString(),
            nullable,
            static_cast<int>(filter),
            scanFastPath));
    constexpr vector_size_t kRows = 300;
    const auto isNull = [&](vector_size_t row) {
      return nullable && row % 7 == 0;
    };
    auto input = makeRowVector({makeFlatVector<T>(
        kRows,
        [&](auto) { return value; },
        nullable ? nullEvery(7) : std::function<bool(vector_size_t)>{})});
    auto rowType = asRowType(input->type());
    auto ctx =
        makeFileContext(input, makeSingleColumnWriterOptions(ConstantEnc{}));
    expectConstantEncoding(*ctx);

    // As in a production scan, an unfiltered column has no filter in its spec.
    auto scanSpec = std::make_shared<common::ScanSpec>("root");
    scanSpec->addAllChildFields(*rowType);
    if (filter != ConstantFilter::kNone) {
      scanSpec->childByName("c0")->setFilter(
          makeConstantColumnFilter(value, otherValue, filter));
    }
    auto root = buildReader(*ctx, rowType, *scanSpec, scanFastPath);
    // A row reader finalizes the projection before reading, and lazy loads
    // report their row sizes to the tracker.
    ctx->rowSizeTracker->finalizeProjection();

    std::vector<vector_size_t> rowVec(kRows);
    std::iota(rowVec.begin(), rowVec.end(), 0);
    root->read(0, RowSet(rowVec.data(), rowVec.size()), nullptr);

    std::vector<vector_size_t> expectedRows;
    for (vector_size_t row = 0; row < kRows; ++row) {
      if (filter == ConstantFilter::kNone ||
          (!isNull(row) && filter == ConstantFilter::kPass)) {
        expectedRows.push_back(row);
      }
    }
    ASSERT_EQ(root->outputRows().size(), expectedRows.size());
    EXPECT_TRUE(
        std::equal(
            expectedRows.begin(),
            expectedRows.end(),
            root->outputRows().begin()));
    if (expectedRows.empty()) {
      return;
    }
    // An unfiltered column is loaded lazily, as in a production scan.
    VectorPtr result = BaseVector::create(rowType, 0, pool());
    root->getValues(root->outputRows(), &result);
    const auto column =
        BaseVector::loadedVectorShared(result->as<RowVector>()->childAt(0));
    ASSERT_EQ(column->size(), expectedRows.size());
    auto* simple = column->template as<SimpleVector<T>>();
    for (vector_size_t i = 0; i < column->size(); ++i) {
      SCOPED_TRACE(fmt::format("output={} row={}", i, expectedRows[i]));
      const bool expectNull = isNull(expectedRows[i]);
      ASSERT_EQ(column->isNullAt(i), expectNull);
      if (!expectNull) {
        EXPECT_TRUE(simple->valueAt(i) == value);
      }
    }
  }

  // Build root reader, get its first child, call read(), return child.
  // Caller inspects outputRows / numValues / rawValues / hasNulls on it.
  dwio::common::SelectiveColumnReader* readColumn(
      dwio::common::SelectiveColumnReader* root,
      int numRows) {
    // RowSet: sequential [0 .. numRows-1]
    std::vector<vector_size_t> rowVec(numRows);
    std::iota(rowVec.begin(), rowVec.end(), 0);
    RowSet rows(rowVec.data(), rowVec.size());

    // Trigger read on the root struct reader which calls read() on children.
    root->read(0, rows, nullptr);

    auto* structReader =
        dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(root);
    EXPECT_NE(structReader, nullptr);
    EXPECT_FALSE(structReader->children().empty());
    return structReader->children()[0];
  }

  // Helper: get typed values from a column reader after read().
  template <typename T>
  std::vector<T> getValues(dwio::common::SelectiveColumnReader* reader) {
    auto* raw = reinterpret_cast<const T*>(reader->rawValues());
    return std::vector<T>(raw, raw + reader->numValues());
  }

  // Checks which hooks take the bulk path on a nullable INTEGER column from
  // 'makeEncoding'. A hook that opts in through kBulkFastPath always does. Any
  // other hook does only with scanFastPath.
  template <typename MakeEncoding>
  void verifyNullableIntHookUsesBulkPath(MakeEncoding&& makeEncoding) {
    if (!process::hasSimd()) {
      GTEST_SKIP() << "Bulk hook decoding requires SIMD support";
    }
    for (const bool scanFastPath : {false, true}) {
      SCOPED_TRACE(fmt::format("scanFastPath={}", scanFastPath));
      verifyNullableIntHook<BulkCapturingIntHook>(makeEncoding, scanFastPath);
      verifyNullableIntHook<GenericCapturingIntHook>(
          makeEncoding, scanFastPath);
    }
  }

  // Reads a nullable INTEGER column from 'makeEncoding' through 'Hook' and
  // checks the rows and values the hook receives. The read takes the bulk path
  // when 'Hook' opts in through kBulkFastPath or 'scanFastPath' is set.
  template <typename Hook, typename MakeEncoding>
  void verifyNullableIntHook(MakeEncoding&& makeEncoding, bool scanFastPath) {
    constexpr vector_size_t kNumRows{257};
    const auto isNullAt = nullEvery(17);
    auto input =
        makeRowVector({makeFlatVector<int32_t>(kNumRows, std::identity{})});
    auto rowType = asRowType(input->type());
    auto fileContext = makeFileContext(input);
    auto scanSpec = std::make_shared<common::ScanSpec>("root");
    scanSpec->addAllChildFields(*rowType);
    auto root = buildReader(*fileContext, rowType, *scanSpec);

    auto* structReader =
        dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(
            root.get());
    auto* reader = static_cast<IntegerColumnReaderTestAccessor*>(
        dynamic_cast<IntegerColumnReader*>(structReader->children()[0]));
    ASSERT_NE(reader, nullptr);

    std::vector<vector_size_t> rowNumbers(kNumRows);
    std::iota(rowNumbers.begin(), rowNumbers.end(), 0);
    RowSet rows(rowNumbers.data(), rowNumbers.size());
    auto nulls = allocateNulls(kNumRows, pool(), bits::kNotNull);
    for (vector_size_t row = 0; row < kNumRows; ++row) {
      if (isNullAt(row)) {
        bits::setNull(nulls->asMutable<uint64_t>(), row);
      }
    }
    reader->doPrepareRead<int32_t>(0, rows, nulls->as<uint64_t>());

    std::vector<int32_t> nonNullValues;
    std::vector<vector_size_t> expectedRows;
    std::vector<int64_t> expectedValues;
    for (vector_size_t row = 0; row < kNumRows; ++row) {
      if (!isNullAt(row)) {
        nonNullValues.push_back(row);
        expectedRows.push_back(row);
        expectedValues.push_back(row);
      }
    }
    Buffer buffer(*pool());
    auto encoding = makeEncoding(nonNullValues, buffer);

    common::AlwaysTrue filter;
    Hook hook;
    constexpr bool kIsDense = true;
    DecoderVisitor<
        int32_t,
        common::AlwaysTrue,
        dwio::common::ExtractToHook<Hook>,
        kIsDense>
        visitor(filter, reader, rows, dwio::common::ExtractToHook<Hook>(&hook));
    auto params = makeReadWithVisitorParams(visitor, rows, pool());
    params.scanFastPath = scanFastPath;

    dispatchCallReadWithVisitor(*encoding, visitor, params);

    const auto& captured = visitor.hook();
    if (Hook::kBulkFastPath || scanFastPath) {
      EXPECT_GT(captured.numBulkCalls, 0);
    } else {
      EXPECT_EQ(captured.numBulkCalls, 0);
    }
    EXPECT_EQ(captured.rows, expectedRows);
    EXPECT_EQ(captured.values, expectedValues);
  }

  // Reads a nullable column of type 'T' that spans several chunks, with dense
  // and with sparse rows, in each way that can take the bulk path:
  // - A generic hook checks the delivered rows. The hook reads force the read
  //   with an AlwaysTrue filter, which passes nulls, so the reader declines its
  //   bulk path and these reads take the per-row path.
  // - A SUM hook gives every row its own group, so a value delivered with a
  //   wrong row number lands in another row's group.
  // - A filter-only read checks the passing rows. A filter that rejects nulls
  //   keeps the read on the bulk path. A filter that accepts nulls sends chunks
  //   with nulls down the slow path.
  // BIGINT values use more than 32 bits, so narrowing one to 32 bits on the way
  // to the hook changes it.
  template <typename T>
  void verifyBulkPathAcrossChunks(const EncodingLayout& valuesLayout) {
    if (!process::hasSimd()) {
      GTEST_SKIP() << "The bulk path requires SIMD support";
    }
    constexpr vector_size_t kNumRows{4'096};
    constexpr uint8_t kNullMask{1};
    const auto isNullAt = nullEvery(17);
    const auto valueAt = [](vector_size_t row) -> T {
      if constexpr (std::is_same_v<T, int64_t>) {
        return (static_cast<T>(row) << 33) + row;
      } else {
        return row;
      }
    };
    auto input =
        makeRowVector({makeFlatVector<T>(kNumRows, valueAt, isNullAt)});
    SCOPED_TRACE(input->childAt(0)->type()->toString());
    auto rowType = asRowType(input->type());
    auto writerOptions = makeSingleColumnWriterOptions(valuesLayout);
    writerOptions.minStreamChunkRawSize = 1;
    writerOptions.maxStreamChunkRawSize = 1'024;

    // The capture drops the Nullable wrapper and returns the values layout.
    {
      auto fileContext = makeFileContext(input, writerOptions);
      ASSERT_GT(countFirstColumnChunks(*fileContext), 1);
      const auto captured = captureFirstColumnEncoding(*fileContext);
      ASSERT_TRUE(captured.has_value());
      ASSERT_EQ(captured->encodingType(), valuesLayout.encodingType());
    }

    // Each read builds its reader over a fresh copy of the file.
    const auto readWithHook =
        [&](ValueHook& hook, const std::vector<vector_size_t>& rowNumbers) {
          auto fileContext = makeFileContext(input, writerOptions);
          auto scanSpec = std::make_shared<common::ScanSpec>("root");
          scanSpec->addAllChildFields(*rowType);
          auto* childSpec = scanSpec->childByName("c0");
          childSpec->setFilter(std::make_unique<common::AlwaysTrue>());
          childSpec->setValueHook(&hook);
          auto root = buildReader(
              *fileContext,
              rowType,
              *scanSpec,
              /*scanFastPath=*/true);
          root->read(0, RowSet(rowNumbers.data(), rowNumbers.size()), nullptr);
        };

    // Rows 1'000 through 3'000 pass the filter-only reads.
    const auto lower = valueAt(1'000);
    const auto upper = valueAt(3'000);
    const auto readFilterOnly =
        [&](bool nullAllowed, const std::vector<vector_size_t>& rowNumbers) {
          auto fileContext = makeFileContext(input, writerOptions);
          auto scanSpec = std::make_shared<common::ScanSpec>("root");
          scanSpec->addAllChildFields(*rowType);
          auto* childSpec = scanSpec->childByName("c0");
          childSpec->setFilter(
              std::make_unique<common::BigintRange>(lower, upper, nullAllowed));
          childSpec->setProjectOut(false);
          auto root = buildReader(
              *fileContext,
              rowType,
              *scanSpec,
              /*scanFastPath=*/true);
          root->read(0, RowSet(rowNumbers.data(), rowNumbers.size()), nullptr);
          auto* structReader =
              dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(
                  root.get());
          EXPECT_NE(structReader, nullptr);
          const auto outputRows = structReader->children()[0]->outputRows();
          return std::vector<vector_size_t>(
              outputRows.begin(), outputRows.end());
        };

    for (const vector_size_t rowStep : {1, 3}) {
      SCOPED_TRACE(fmt::format("rowStep={}", rowStep));
      std::vector<vector_size_t> rowNumbers;
      for (vector_size_t row = 0; row < kNumRows; row += rowStep) {
        rowNumbers.push_back(row);
      }
      const auto numPositions = static_cast<vector_size_t>(rowNumbers.size());

      // Hooks identify a row by its position in 'rowNumbers'.
      std::vector<vector_size_t> expectedPositions;
      std::vector<int64_t> expectedValues;
      std::vector<int64_t> expectedSums;
      for (vector_size_t position = 0; position < numPositions; ++position) {
        const auto row = rowNumbers[position];
        expectedSums.push_back(isNullAt(row) ? 0 : valueAt(row));
        if (!isNullAt(row)) {
          expectedPositions.push_back(position);
          expectedValues.push_back(valueAt(row));
        }
      }

      {
        GenericCapturingIntHook hook;
        readWithHook(hook, rowNumbers);
        EXPECT_EQ(hook.numBulkCalls, 0);
        EXPECT_EQ(hook.rows, expectedPositions);
        EXPECT_EQ(hook.values, expectedValues);
      }

      {
        struct GroupState {
          int64_t sum{0};
          uint8_t nulls{kNullMask};
        };

        std::vector<GroupState> groupStates(numPositions);
        std::vector<char*> groups;
        groups.reserve(numPositions);
        for (auto& groupState : groupStates) {
          groups.push_back(reinterpret_cast<char*>(&groupState));
        }
        uint64_t numNullGroups = numPositions;
        aggregate::SumHook<int64_t, false> hook{
            offsetof(GroupState, sum),
            offsetof(GroupState, nulls),
            kNullMask,
            groups.data(),
            &numNullGroups};
        readWithHook(hook, rowNumbers);

        std::vector<int64_t> sums;
        std::vector<vector_size_t> nonNullPositions;
        for (vector_size_t position = 0; position < numPositions; ++position) {
          sums.push_back(groupStates[position].sum);
          if (groupStates[position].nulls == 0) {
            nonNullPositions.push_back(position);
          }
        }
        EXPECT_EQ(sums, expectedSums);
        EXPECT_EQ(nonNullPositions, expectedPositions);
        EXPECT_EQ(numNullGroups, numPositions - expectedPositions.size());
      }

      for (const bool nullAllowed : {false, true}) {
        SCOPED_TRACE(fmt::format("nullAllowed={}", nullAllowed));
        std::vector<vector_size_t> expectedRows;
        for (const auto row : rowNumbers) {
          if (isNullAt(row)
                  ? nullAllowed
                  : (valueAt(row) >= lower && valueAt(row) <= upper)) {
            expectedRows.push_back(row);
          }
        }
        EXPECT_EQ(readFilterOnly(nullAllowed, rowNumbers), expectedRows);
      }
    }
  }

  // Reads 'input', written with 'layout' in several chunks, as a column that is
  // only filtered, in two reads. 'filter' is AlwaysTrue or nullptr, so the
  // column has no row filter. 'scanFastPath' is passed to the reader. After
  // each chunk of a filter-only read, ChunkedDecoder sets numValues() to the
  // output rows the reader recorded. Without a row filter the reader records
  // none, so numValues() must be 0 after each read. A later chunk of the same
  // read asks for scratch values at numValues(). A larger numValues() fails the
  // capacity check in mutableValues() in dev builds. Every row of each read
  // must pass.
  void verifyFilterOnlyReadWithoutRowFilterAcrossChunks(
      const RowVectorPtr& input,
      const EncodingLayout& layout,
      std::unique_ptr<common::Filter> filter,
      bool scanFastPath) {
    if (!process::hasSimd()) {
      GTEST_SKIP() << "The bulk path requires SIMD support";
    }
    constexpr uint64_t kMaxChunkBytes{4'096};
    auto writerOptions = makeSingleColumnWriterOptions(layout);
    writerOptions.minStreamChunkRawSize = 1;
    writerOptions.maxStreamChunkRawSize = kMaxChunkBytes;
    auto fileContext = makeFileContext(input, writerOptions);

    // Each chunk holds 512 BIGINT or DOUBLE rows, or 1'024 INTEGER rows. Both
    // reads cross a chunk boundary for BIGINT and DOUBLE. For INTEGER only the
    // second read does: it starts at row 1'000, 24 rows before the chunk at row
    // 1'024, and reads that chunk whole.
    const auto valueBytes = input->childAt(0)->type()->cppSizeInBytes();
    ASSERT_EQ(
        countFirstColumnChunks(*fileContext),
        input->size() * valueBytes / kMaxChunkBytes);
    const auto captured = captureFirstColumnEncoding(*fileContext);
    ASSERT_TRUE(captured.has_value());
    ASSERT_EQ(captured->encodingType(), layout.encodingType());

    auto rowType = asRowType(input->type());
    auto scanSpec = std::make_shared<common::ScanSpec>("root");
    scanSpec->addAllChildFields(*rowType);
    auto* childSpec = scanSpec->childByName("c0");
    childSpec->setFilter(std::move(filter));
    childSpec->setProjectOut(false);
    auto root = buildReader(*fileContext, rowType, *scanSpec, scanFastPath);
    auto* structReader =
        dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(
            root.get());
    ASSERT_NE(structReader, nullptr);
    auto* child = structReader->children()[0];

    vector_size_t offset{0};
    for (const vector_size_t numRows : {1'000, 1'100}) {
      SCOPED_TRACE(fmt::format("offset={}", offset));
      std::vector<vector_size_t> rowNumbers(numRows);
      std::iota(rowNumbers.begin(), rowNumbers.end(), 0);
      root->read(offset, RowSet(rowNumbers.data(), rowNumbers.size()), nullptr);
      EXPECT_EQ(child->numValues(), 0);
      const auto outputRows = root->outputRows();
      EXPECT_EQ(
          std::vector<vector_size_t>(outputRows.begin(), outputRows.end()),
          rowNumbers);
      offset += numRows;
    }
  }

  const std::shared_ptr<io::IoStatistics> dataIoStats_{
      std::make_shared<io::IoStatistics>()};
  const std::shared_ptr<io::IoStatistics> metadataIoStats_{
      std::make_shared<io::IoStatistics>()};
  std::unique_ptr<Buffer> mcDictBuffer_;
  std::vector<velox::BufferPtr> mcDictStringBuffers_;
};

// ===========================================================================
// Test: Dense read, no filter, sequential int64 data (no nulls)
// Exercises TrivialEncoding / FixedBitWidthEncoding readWithVisitor with
// AlwaysTrue filter.
// ===========================================================================
TEST_F(ReadWithVisitorTest, denseNoFilterNoNulls) {
  constexpr int kRows = 200;
  auto input = makeRowVector(
      {makeFlatVector<int64_t>(kRows, [](auto i) { return i * 7; })});
  auto rowType = asRowType(input->type());

  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  // AlwaysTrue filter forces read() instead of lazy-loading the child.
  // This exercises the same readWithVisitor<AlwaysTrue> code path.
  scanSpec->childByName("c0")->setFilter(
      std::make_unique<common::AlwaysTrue>());

  auto root = buildReader(*ctx, rowType, *scanSpec);
  auto* child = readColumn(root.get(), kRows);

  EXPECT_EQ(child->numValues(), kRows);
  auto values = getValues<int64_t>(child);
  for (int i = 0; i < kRows; ++i) {
    EXPECT_EQ(values[i], i * 7) << "row " << i;
  }
}

// ===========================================================================
// Test: Dense read, no filter, nullable int64 (exercises NullableEncoding)
// ===========================================================================
TEST_F(ReadWithVisitorTest, denseNoFilterWithNulls) {
  constexpr int kRows = 200;
  auto input = makeRowVector(
      {makeFlatVector<int64_t>(kRows, std::identity{}, nullEvery(7))});
  auto rowType = asRowType(input->type());

  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(
      std::make_unique<common::AlwaysTrue>());

  auto root = buildReader(*ctx, rowType, *scanSpec);
  auto* child = readColumn(root.get(), kRows);

  // Every row is "output" since there is no filter.
  EXPECT_EQ(child->numValues(), kRows);
  EXPECT_TRUE(child->hasNulls());
}

// ===========================================================================
// Test: AlwaysTrue filter on nullable int64 keeps the nulls in the output.
// High-entropy values select Trivial and sequential values select
// FixedBitWidth; both encodings support a bulk path.
// ===========================================================================
TEST_F(ReadWithVisitorTest, alwaysTrueFilterKeepsNulls) {
  constexpr int kRows = 40;
  const auto isNullAt = nullEvery(7);
  std::mt19937 rng(12'345);
  std::vector<int64_t> randomValues(kRows);
  for (auto& value : randomValues) {
    value = static_cast<int64_t>(folly::Random::rand64(rng));
  }
  const std::vector<std::pair<std::string, std::function<int64_t(int)>>>
      generators = {
          {"random", [&](auto row) { return randomValues[row]; }},
          {"sequential", [](auto row) { return row; }},
      };

  for (const auto& [name, generator] : generators) {
    SCOPED_TRACE(name);
    auto input =
        makeRowVector({makeFlatVector<int64_t>(kRows, generator, isNullAt)});
    auto rowType = asRowType(input->type());

    auto ctx = makeFileContext(input);
    auto scanSpec = std::make_shared<common::ScanSpec>("root");
    scanSpec->addAllChildFields(*rowType);
    scanSpec->childByName("c0")->setFilter(
        std::make_unique<common::AlwaysTrue>());

    auto root = buildReader(*ctx, rowType, *scanSpec);
    auto* child = readColumn(root.get(), kRows);
    EXPECT_TRUE(child->hasNulls());

    VectorPtr result = BaseVector::create(rowType, 0, pool());
    root->getValues(root->outputRows(), &result);
    velox::test::assertEqualVectors(input, result);
  }
}

// ===========================================================================
// Test: an encoding takes its dense fast path only when the reader takes its
// bulk path. The scan spec's filter passes nulls, so the reader skips its bulk
// path and keeps the nulls it decoded to itself. The visitor's filter is
// AlwaysTrue, but useFastPath() follows the reader, so the encoding falls back
// to the per-row path, which writes the nulls the dense fast path would not.
// ===========================================================================
TEST_F(ReadWithVisitorTest, encodingFastPathFollowsReaderNulls) {
  if (!process::hasAvx2()) {
    GTEST_SKIP() << "The encoding fast path requires AVX2";
  }
  constexpr vector_size_t kRows = 200;
  const auto isNullAt = nullEvery(7);
  auto input = makeRowVector(
      {makeFlatVector<int64_t>(kRows, std::identity{}, isNullAt)});
  auto rowType = asRowType(input->type());
  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(
      std::make_unique<common::BigintRange>(
          0, std::numeric_limits<int64_t>::max(), /*nullAllowed=*/true));
  auto root = buildReader(*ctx, rowType, *scanSpec);
  auto* structReader =
      dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(root.get());
  ASSERT_NE(structReader, nullptr);
  auto* reader = static_cast<IntegerColumnReaderTestAccessor*>(
      dynamic_cast<IntegerColumnReader*>(structReader->children()[0]));
  ASSERT_NE(reader, nullptr);

  std::vector<vector_size_t> rowVec(kRows);
  std::iota(rowVec.begin(), rowVec.end(), 0);
  const RowSet rows(rowVec.data(), rowVec.size());
  reader->doPrepareRead<int64_t>(0, rows, nullptr);

  const auto valueAt = [](vector_size_t row) { return row * 1'000'003L; };
  std::vector<int64_t> nonNullValues;
  Vector<bool> notNulls(pool(), kRows, true);
  for (vector_size_t row = 0; row < kRows; ++row) {
    notNulls[row] = !isNullAt(row);
    if (!isNullAt(row)) {
      nonNullValues.push_back(valueAt(row));
    }
  }
  Buffer buffer(*pool());
  const auto encoded = encodeConstantTestChunk(
      EncodingLayout{EncodingType::Trivial, {}, CompressionType::Uncompressed},
      nonNullValues,
      notNulls,
      /*nullable=*/true,
      buffer);
  auto encoding =
      EncodingFactory().create(*pool(), encoded, nullptr, Encoding::Options{});

  common::AlwaysTrue filter;
  dwio::common::ExtractToReader extract(reader);
  DecoderVisitor<
      int64_t,
      common::AlwaysTrue,
      dwio::common::ExtractToReader,
      /*isDense=*/true>
      visitor(filter, reader, rows, extract);
  // The visitor's AlwaysTrue filter would allow the fast path; the reader's
  // bulk-path decision rules it out.
  ASSERT_FALSE(dwio::common::useFastPath(visitor, /*hasNulls=*/true));
  auto params = makeReadWithVisitorParams(visitor, rows, pool());
  dispatchCallReadWithVisitor(*encoding, visitor, params);

  ASSERT_EQ(reader->numValues(), kRows);
  ASSERT_FALSE(reader->returnReaderNulls());
  const auto& resultNulls = reader->resultNullsForTest();
  ASSERT_NE(resultNulls, nullptr);
  const auto* rawNulls = resultNulls->as<uint64_t>();
  const auto values = getValues<int64_t>(reader);
  for (vector_size_t row = 0; row < kRows; ++row) {
    SCOPED_TRACE(fmt::format("row={}", row));
    ASSERT_EQ(bits::isBitNull(rawNulls, row), isNullAt(row));
    if (!isNullAt(row)) {
      EXPECT_EQ(values[row], valueAt(row));
    }
  }
}

// ===========================================================================
// Test: a column that is only filtered, with an AlwaysTrue filter or no
// filter, is read across chunks. See
// verifyFilterOnlyReadWithoutRowFilterAcrossChunks.
// ===========================================================================
TEST_F(ReadWithVisitorTest, alwaysTrueFilterOnlyReadAcrossTrivialChunks) {
  // Trivial values take the bulk path even with scanFastPath off.
  verifyFilterOnlyReadWithoutRowFilterAcrossChunks(
      makeRowVector({makeFlatVector<int64_t>(4'096, std::identity{})}),
      TrivialEnc{},
      std::make_unique<common::AlwaysTrue>(),
      /*scanFastPath=*/false);
}

TEST_F(ReadWithVisitorTest, filterOnlyReadWithoutFilterAcrossTrivialChunks) {
  // A column with no filter that is not projected is still read, like an index
  // key column whose filter IndexFilter removed.
  verifyFilterOnlyReadWithoutRowFilterAcrossChunks(
      makeRowVector({makeFlatVector<int64_t>(4'096, std::identity{})}),
      TrivialEnc{},
      /*filter=*/nullptr,
      /*scanFastPath=*/false);
}

TEST_F(ReadWithVisitorTest, alwaysTrueFilterOnlyReadAcrossFixedBitWidthChunks) {
  // FixedBitWidth values take the bulk path for a filter-only read only with
  // scanFastPath.
  verifyFilterOnlyReadWithoutRowFilterAcrossChunks(
      makeRowVector({makeFlatVector<int64_t>(4'096, std::identity{})}),
      FixedBitWidthEnc{},
      std::make_unique<common::AlwaysTrue>(),
      /*scanFastPath=*/true);
}

TEST_F(ReadWithVisitorTest, alwaysTrueFilterOnlyReadAcrossDictionaryChunks) {
  // buildReader() turns dictionaryAwareReads off, so the indices decode
  // through DictionaryIndicesHook, which takes the FixedBitWidth bulk path
  // only with scanFastPath.
  verifyFilterOnlyReadWithoutRowFilterAcrossChunks(
      makeRowVector(
          {makeFlatVector<int32_t>(4'096, [](auto row) { return row % 10; })}),
      DictionaryEnc{.indices = FixedBitWidthEnc{}},
      std::make_unique<common::AlwaysTrue>(),
      /*scanFastPath=*/true);
}

TEST_F(ReadWithVisitorTest, alwaysTrueFilterOnlyReadAcrossDoubleChunks) {
  // Connectors produce an AlwaysTrue filter for some predicates on
  // floating-point columns, such as x <= nan().
  verifyFilterOnlyReadWithoutRowFilterAcrossChunks(
      makeRowVector(
          {makeFlatVector<double>(4'096, [](auto row) { return row * 0.5; })}),
      TrivialEnc{},
      std::make_unique<common::AlwaysTrue>(),
      /*scanFastPath=*/false);
}

// ===========================================================================
// Test: a dictionary-aware read of a column that is only filtered, with an
// AlwaysTrue filter, leaves numValues() at 0. The read runs without
// ChunkedDecoder, so FusedDictionaryIndicesHook makes the last sync.
// ===========================================================================
TEST_F(ReadWithVisitorTest, alwaysTrueFilterOnlyDictionaryAwareRead) {
  if (!process::hasSimd()) {
    GTEST_SKIP() << "The dictionary-aware read requires SIMD support";
  }
  constexpr vector_size_t kNumRows{1'000};
  const auto valueAt = [](vector_size_t row) { return row % 10; };
  auto input = makeRowVector({makeFlatVector<int32_t>(kNumRows, valueAt)});
  auto rowType = asRowType(input->type());
  auto fileContext = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  auto* childSpec = scanSpec->childByName("c0");
  childSpec->setFilter(std::make_unique<common::AlwaysTrue>());
  childSpec->setProjectOut(false);
  auto root = buildReader(*fileContext, rowType, *scanSpec);
  auto* structReader =
      dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(root.get());
  ASSERT_NE(structReader, nullptr);
  auto* reader = static_cast<IntegerColumnReaderTestAccessor*>(
      dynamic_cast<IntegerColumnReader*>(structReader->children()[0]));
  ASSERT_NE(reader, nullptr);

  std::vector<vector_size_t> rowNumbers(kNumRows);
  std::iota(rowNumbers.begin(), rowNumbers.end(), 0);
  const RowSet rows(rowNumbers.data(), rowNumbers.size());
  reader->doPrepareRead<int32_t>(0, rows, nullptr);
  std::vector<int32_t> values;
  values.reserve(rowNumbers.size());
  for (const auto row : rowNumbers) {
    values.push_back(valueAt(row));
  }
  Buffer buffer(*pool());
  auto encoding = createFromCustomLayout<int32_t>(
      DictionaryEnc{.indices = FixedBitWidthEnc{}}, values, *pool(), buffer);
  common::AlwaysTrue filter;
  DecoderVisitor<
      int32_t,
      common::AlwaysTrue,
      dwio::common::DropValues,
      /*isDense=*/true>
      visitor(filter, reader, rows, dwio::common::DropValues{});
  auto params = makeReadWithVisitorParams(visitor, rows, pool());
  params.dictionaryAwareReads = true;
  dispatchCallReadWithVisitor(*encoding, visitor, params);

  EXPECT_EQ(visitor.rowIndex(), kNumRows);
  EXPECT_EQ(reader->numValues(), 0);
}

// ===========================================================================
// Test: null-passing range filter — reader nulls stay off when rows are
// rejected, so the row-indexed read-range nulls are not returned directly
// ===========================================================================
TEST_F(ReadWithVisitorTest, nullPassingRangeFilterPreservesNulls) {
  constexpr int kRows = 200;
  const auto isNullAt = nullEvery(7);
  auto input = makeRowVector(
      {makeFlatVector<int64_t>(kRows, std::identity{}, isNullAt)});
  auto rowType = asRowType(input->type());

  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(
      std::make_unique<common::BigintRange>(0, 99, /*nullAllowed=*/true));

  auto root = buildReader(*ctx, rowType, *scanSpec);
  auto* child = readColumn(root.get(), kRows);

  int expected = 0;
  for (int row = 0; row < kRows; ++row) {
    if (isNullAt(row) || row <= 99) {
      ++expected;
    }
  }
  EXPECT_EQ(child->numValues(), expected);
  EXPECT_TRUE(child->hasNulls());
  EXPECT_FALSE(child->returnReaderNulls());
}

// ===========================================================================
// Test: BigintRange filter, sequential data — sparse visitor output
// ===========================================================================
TEST_F(ReadWithVisitorTest, sparseWithBigintRange) {
  constexpr int kRows = 500;
  auto input = makeRowVector({makeFlatIdentityVector<int64_t>(kRows)});
  auto rowType = asRowType(input->type());

  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(
      std::make_unique<common::BigintRange>(100, 200, false));

  auto root = buildReader(*ctx, rowType, *scanSpec);
  auto* child = readColumn(root.get(), kRows);

  // Exactly rows [100..200] pass the filter → 101 values.
  EXPECT_EQ(child->numValues(), 101);
  auto rows = child->outputRows();
  EXPECT_EQ(rows[0], 100);
  EXPECT_EQ(rows[rows.size() - 1], 200);
}

// ===========================================================================
// Test: BigintRange filter + nullable data — filter skips nulls
// ===========================================================================
TEST_F(ReadWithVisitorTest, rangeFilterWithNulls) {
  constexpr int kRows = 500;
  auto c0 = makeFlatVector<int64_t>(kRows, std::identity{}, nullEvery(7));
  auto input = makeRowVector({c0});
  auto rowType = asRowType(input->type());

  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(
      std::make_unique<common::BigintRange>(50, 300, false));

  auto root = buildReader(*ctx, rowType, *scanSpec);
  auto* child = readColumn(root.get(), kRows);

  // Count expected: value in [50,300] AND not null.
  int expected = 0;
  for (int i = 0; i < kRows; ++i) {
    if (!c0->isNullAt(i) && c0->valueAt(i) >= 50 && c0->valueAt(i) <= 300) {
      ++expected;
    }
  }
  EXPECT_EQ(child->numValues(), expected);
}

// ===========================================================================
// Test: IsNotNull filter on nullable data
// ===========================================================================
TEST_F(ReadWithVisitorTest, isNotNullFilter) {
  constexpr int kRows = 300;
  auto input = makeRowVector(
      {makeFlatVector<int64_t>(kRows, std::identity{}, nullEvery(5))});
  auto rowType = asRowType(input->type());

  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(std::make_unique<common::IsNotNull>());

  auto root = buildReader(*ctx, rowType, *scanSpec);
  auto* child = readColumn(root.get(), kRows);

  int expectedNonNull = 0;
  for (int i = 0; i < kRows; ++i) {
    expectedNonNull += (i % 5 != 0) ? 1 : 0;
  }
  EXPECT_EQ(child->numValues(), expectedNonNull);
  // All output values are non-null; hasNulls should be false (or true only
  // if the encoding delivers reader-nulls).
}

// ===========================================================================
// Test: Constant data → ConstantEncoding::readWithVisitor
// ===========================================================================
TEST_F(ReadWithVisitorTest, constantEncoding) {
  constexpr int kRows = 300;
  auto input =
      makeRowVector({makeFlatVector<int64_t>(kRows, [](auto) { return 42; })});
  auto rowType = asRowType(input->type());

  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(
      std::make_unique<common::AlwaysTrue>());

  auto root = buildReader(*ctx, rowType, *scanSpec);
  auto* child = readColumn(root.get(), kRows);

  EXPECT_EQ(child->numValues(), kRows);
  auto values = getValues<int64_t>(child);
  for (int i = 0; i < kRows; ++i) {
    EXPECT_EQ(values[i], 42);
  }
}

// ===========================================================================
// Test: Constant data + non-matching filter → zero output rows
// ===========================================================================
TEST_F(ReadWithVisitorTest, constantEncodingFilterMiss) {
  constexpr int kRows = 300;
  auto input =
      makeRowVector({makeFlatVector<int64_t>(kRows, [](auto) { return 42; })});
  auto rowType = asRowType(input->type());

  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(
      std::make_unique<common::BigintRange>(100, 200, false));

  auto root = buildReader(*ctx, rowType, *scanSpec);
  auto* child = readColumn(root.get(), kRows);

  EXPECT_EQ(child->numValues(), 0);
  EXPECT_TRUE(child->outputRows().empty());
}

// ===========================================================================
// Test: Constant chunks of each remaining type through the non-legacy reader.
// The two cases above go through the legacy decoders, so these force the
// non-legacy ConstantEncoding and check it with and without nulls and with a
// filter the value passes, fails, or no filter at all.
// ===========================================================================
TEST_F(ReadWithVisitorTest, constantEncodingColumnTypes) {
  for (const bool scanFastPath : {false, true}) {
    for (const bool nullable : {false, true}) {
      for (const auto filter :
           {ConstantFilter::kNone,
            ConstantFilter::kPass,
            ConstantFilter::kFail}) {
        testConstantColumn<int8_t>(7, 8, nullable, filter, scanFastPath);
        testConstantColumn<int16_t>(7, 8, nullable, filter, scanFastPath);
        testConstantColumn<int32_t>(7, 8, nullable, filter, scanFastPath);
        testConstantColumn<float>(2.5F, 7.5F, nullable, filter, scanFastPath);
        testConstantColumn<double>(2.5, 7.5, nullable, filter, scanFastPath);
        testConstantColumn<StringView>(
            StringView("constant-string-longer-than-inline"),
            StringView("another-string-longer-than-inline"),
            nullable,
            filter,
            scanFastPath);
        testConstantColumn<bool>(true, false, nullable, filter, scanFastPath);
      }
    }
  }
}

// ===========================================================================
// Test: Constant chunk read into a value hook, dense and sparse.
// ===========================================================================
TEST_F(ReadWithVisitorTest, constantEncodingHook) {
  class CapturingHook final : public ValueHook {
   public:
    void addValue(vector_size_t row, int64_t value) final {
      rows.push_back(row);
      values.push_back(value);
    }

    void addValues(
        const vector_size_t* inputRows,
        const int64_t* inputValues,
        vector_size_t size) final {
      ++numBulkCalls;
      for (vector_size_t i = 0; i < size; ++i) {
        addValue(inputRows[i], inputValues[i]);
      }
    }

    std::vector<vector_size_t> rows;
    std::vector<int64_t> values;
    uint32_t numBulkCalls{0};
  };

  constexpr vector_size_t kRows = 200;
  for (const bool scanFastPath : {false, true}) {
    for (const bool sparse : {false, true}) {
      SCOPED_TRACE(
          fmt::format("scanFastPath={} sparse={}", scanFastPath, sparse));
      auto input = makeRowVector({makeFlatVector<int64_t>(
          kRows, [](auto) { return kConstantValue; })});
      auto rowType = asRowType(input->type());
      auto ctx =
          makeFileContext(input, makeSingleColumnWriterOptions(ConstantEnc{}));
      expectConstantEncoding(*ctx);

      auto scanSpec = std::make_shared<common::ScanSpec>("root");
      scanSpec->addAllChildFields(*rowType);
      CapturingHook hook;
      auto* childSpec = scanSpec->childByName("c0");
      childSpec->setFilter(std::make_unique<common::AlwaysTrue>());
      childSpec->setValueHook(&hook);
      auto root = buildReader(*ctx, rowType, *scanSpec, scanFastPath);

      std::vector<vector_size_t> rowVec;
      for (vector_size_t row = 0; row < kRows; ++row) {
        if (!sparse || row % 3 != 1) {
          rowVec.push_back(row);
        }
      }
      root->read(0, RowSet(rowVec.data(), rowVec.size()), nullptr);

      // Hooks receive each row's position in the read set.
      std::vector<vector_size_t> expectedPositions(rowVec.size());
      std::iota(expectedPositions.begin(), expectedPositions.end(), 0);
      EXPECT_EQ(hook.rows, expectedPositions);
      EXPECT_EQ(
          hook.values, std::vector<int64_t>(rowVec.size(), kConstantValue));
      // Only the bulk path hands the hook a batch of values at once.
      EXPECT_EQ(hook.numBulkCalls > 0, scanFastPath && process::hasSimd());
    }
  }
}

// ===========================================================================
// Test: A visitor with both a hook and a filter that rejects the Constant
// chunk's value. The hook receives nothing.
// ===========================================================================
TEST_F(ReadWithVisitorTest, constantEncodingHookWithRejectingFilter) {
  if (!process::hasSimd()) {
    GTEST_SKIP() << "Bulk path requires SIMD support";
  }

  class CapturingHook final : public ValueHook {
   public:
    void addValue(vector_size_t row, int64_t value) final {
      rows.push_back(row);
      values.push_back(value);
    }

    std::vector<vector_size_t> rows;
    std::vector<int64_t> values;
  };

  constexpr vector_size_t kRows = 64;
  // The file only provides the reader that holds the visitor state.
  auto input = makeRowVector(
      {makeFlatVector<int64_t>(kRows, [](auto) { return kConstantValue; })});
  auto rowType = asRowType(input->type());
  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  auto root = buildReader(*ctx, rowType, *scanSpec);
  auto* structReader =
      dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(root.get());
  auto* reader = static_cast<IntegerColumnReaderTestAccessor*>(
      dynamic_cast<IntegerColumnReader*>(structReader->children()[0]));
  ASSERT_NE(reader, nullptr);

  std::vector<vector_size_t> rowVec(kRows);
  std::iota(rowVec.begin(), rowVec.end(), 0);
  const RowSet rows(rowVec.data(), rowVec.size());
  reader->doPrepareRead<int64_t>(0, rows, nullptr);

  const std::vector<int64_t> nonNullValues(kRows, kConstantValue);
  Vector<bool> notNulls(pool(), kRows, true);
  Buffer buffer(*pool());
  const auto encoded = encodeConstantTestChunk(
      ConstantEnc{}, nonNullValues, notNulls, /*nullable=*/false, buffer);
  auto encoding =
      EncodingFactory().create(*pool(), encoded, nullptr, Encoding::Options{});

  auto filter = makeConstantRange(ConstantFilter::kFail, /*nullAllowed=*/false);
  CapturingHook hook;
  DecoderVisitor<
      int64_t,
      common::BigintRange,
      dwio::common::ExtractToGenericHook,
      /*isDense=*/true>
      visitor(*filter, reader, rows, dwio::common::ExtractToGenericHook(&hook));
  ASSERT_TRUE(dwio::common::useFastPath(visitor, /*hasNulls=*/false));
  auto params = makeReadWithVisitorParams(visitor, rows, pool());
  params.scanFastPath = true;

  dispatchCallReadWithVisitor(*encoding, visitor, params);

  EXPECT_EQ(visitor.rowIndex(), rows.size());
  EXPECT_TRUE(hook.rows.empty());
}

// ===========================================================================
// Test: A value hook needs the values, so under scanFastPath a column with a
// hook and an IS NULL filter keeps decoding them instead of reading only its
// nulls.
// ===========================================================================
TEST_F(ReadWithVisitorTest, valueHookKeepsNullFilterOnValueRead) {
  class CapturingHook final : public ValueHook {
   public:
    void addValue(vector_size_t row, int64_t value) final {
      rows.push_back(row);
      values.push_back(value);
    }

    std::vector<vector_size_t> rows;
    std::vector<int64_t> values;
  };

  constexpr vector_size_t kRows = 100;
  auto input = makeRowVector({makeFlatVector<int64_t>(
      kRows, [](auto row) { return row; }, nullEvery(3))});
  auto rowType = asRowType(input->type());
  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  CapturingHook hook;
  auto* childSpec = scanSpec->childByName("c0");
  childSpec->setFilter(std::make_unique<common::IsNull>());
  childSpec->setValueHook(&hook);
  auto root = buildReader(
      *ctx,
      rowType,
      *scanSpec,
      /*scanFastPath=*/true);
  std::vector<vector_size_t> rowVec(kRows);
  std::iota(rowVec.begin(), rowVec.end(), 0);
  root->read(0, RowSet(rowVec.data(), rowVec.size()), nullptr);

  // The hook receives every non-null row. A nulls-only read would give it none.
  std::vector<vector_size_t> expectedRows;
  for (vector_size_t row = 0; row < kRows; ++row) {
    if (row % 3 != 0) {
      expectedRows.push_back(row);
    }
  }
  EXPECT_EQ(hook.rows, expectedRows);
  EXPECT_EQ(
      hook.values,
      std::vector<int64_t>(expectedRows.begin(), expectedRows.end()));
}

// ===========================================================================
// Test: Boolean data with BoolValue filter (SparseBoolEncoding)
// ===========================================================================
TEST_F(ReadWithVisitorTest, boolWithFilter) {
  constexpr int kRows = 300;
  auto c0 = makeFlatVector<bool>(kRows, [](auto i) { return i % 3 != 0; });
  auto input = makeRowVector({c0});
  auto rowType = asRowType(input->type());

  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(
      std::make_unique<common::BoolValue>(true, false));

  auto root = buildReader(*ctx, rowType, *scanSpec);
  auto* child = readColumn(root.get(), kRows);

  int expectedTrue = 0;
  for (int i = 0; i < kRows; ++i) {
    expectedTrue += (i % 3 != 0) ? 1 : 0;
  }
  EXPECT_EQ(child->numValues(), expectedTrue);
}

// ===========================================================================
// Test: Boolean data with nulls + filter
// ===========================================================================
TEST_F(ReadWithVisitorTest, boolWithNullsAndFilter) {
  constexpr int kRows = 300;
  auto c0 = makeFlatVector<bool>(
      kRows, [](auto i) { return i % 3 != 0; }, nullEvery(7));
  auto input = makeRowVector({c0});
  auto rowType = asRowType(input->type());

  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(
      std::make_unique<common::BoolValue>(true, false));

  auto root = buildReader(*ctx, rowType, *scanSpec);
  auto* child = readColumn(root.get(), kRows);

  int expected = 0;
  for (int i = 0; i < kRows; ++i) {
    if (!c0->isNullAt(i) && c0->valueAt(i)) {
      ++expected;
    }
  }
  EXPECT_EQ(child->numValues(), expected);
}

// ===========================================================================
// Test: String data, no filter (TrivialEncoding<string_view>)
// ===========================================================================
TEST_F(ReadWithVisitorTest, stringNoFilter) {
  constexpr int kRows = 200;
  auto input = makeRowVector({makeFlatVector<StringView>(kRows, [](auto i) {
    return StringView::makeInline(fmt::format("s{}", i));
  })});
  auto rowType = asRowType(input->type());

  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(
      std::make_unique<common::AlwaysTrue>());

  auto root = buildReader(*ctx, rowType, *scanSpec);
  auto* child = readColumn(root.get(), kRows);

  EXPECT_EQ(child->numValues(), kRows);
}

// ===========================================================================
// Test: String data with nulls + IsNotNull filter
// ===========================================================================
TEST_F(ReadWithVisitorTest, stringWithNullsIsNotNull) {
  constexpr int kRows = 200;
  auto c0 = makeFlatVector<StringView>(
      kRows,
      [](auto i) { return StringView::makeInline(fmt::format("s{}", i)); },
      nullEvery(5));
  auto input = makeRowVector({c0});
  auto rowType = asRowType(input->type());

  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(std::make_unique<common::IsNotNull>());

  auto root = buildReader(*ctx, rowType, *scanSpec);
  auto* child = readColumn(root.get(), kRows);

  int expectedNonNull = 0;
  for (int i = 0; i < kRows; ++i) {
    expectedNonNull += (i % 5 != 0) ? 1 : 0;
  }
  EXPECT_EQ(child->numValues(), expectedNonNull);
}

// ===========================================================================
// Test: All-null data → NullableEncoding with all-null inner
// ===========================================================================
TEST_F(ReadWithVisitorTest, allNullData) {
  constexpr int kRows = 100;
  auto input = makeRowVector(
      {makeFlatVector<int64_t>(kRows, [](auto) { return 0; }, nullEvery(1))});
  auto rowType = asRowType(input->type());

  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  // Use IsNotNull to verify null handling in readWithVisitor — all rows are
  // null so zero rows should pass.
  scanSpec->childByName("c0")->setFilter(std::make_unique<common::IsNotNull>());

  auto root = buildReader(*ctx, rowType, *scanSpec);
  auto* child = readColumn(root.get(), kRows);

  EXPECT_EQ(child->numValues(), 0);
  EXPECT_TRUE(child->outputRows().empty());
}

// ===========================================================================
// Test: All-null data + IsNotNull filter → zero output
// ===========================================================================
TEST_F(ReadWithVisitorTest, allNullWithIsNotNull) {
  constexpr int kRows = 100;
  auto input = makeRowVector(
      {makeFlatVector<int64_t>(kRows, [](auto) { return 0; }, nullEvery(1))});
  auto rowType = asRowType(input->type());

  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(std::make_unique<common::IsNotNull>());

  auto root = buildReader(*ctx, rowType, *scanSpec);
  auto* child = readColumn(root.get(), kRows);

  EXPECT_EQ(child->numValues(), 0);
}

// ===========================================================================
// Test: Large sequential data + range filter (multi-chunk / stripe)
// ===========================================================================
TEST_F(ReadWithVisitorTest, largeDataRangeFilter) {
  constexpr int kRows = 10000;
  auto c0 = makeFlatVector<int64_t>(kRows, std::identity{}, nullEvery(13));
  auto input = makeRowVector({c0});
  auto rowType = asRowType(input->type());

  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(
      std::make_unique<common::BigintRange>(1000, 5000, false));

  auto root = buildReader(*ctx, rowType, *scanSpec);
  auto* child = readColumn(root.get(), kRows);

  int expected = 0;
  for (int i = 0; i < kRows; ++i) {
    if (!c0->isNullAt(i) && c0->valueAt(i) >= 1000 && c0->valueAt(i) <= 5000) {
      ++expected;
    }
  }
  EXPECT_EQ(child->numValues(), expected);

  // Verify outputRows are sorted and in range.
  auto rows = child->outputRows();
  for (int i = 0; i < rows.size(); ++i) {
    EXPECT_GE(rows[i], 1000);
    EXPECT_LE(rows[i], 5000);
    if (i > 0) {
      EXPECT_GT(rows[i], rows[i - 1]);
    }
  }
}

// ===========================================================================
// Test: Multiple types (int32, double) — exercises different column readers
// ===========================================================================
TEST_F(ReadWithVisitorTest, multipleColumnTypesWithFilters) {
  constexpr int kRows = 300;
  auto c0 =
      makeFlatVector<int32_t>(kRows, [](auto i) { return i; }, nullEvery(11));
  auto c1 = makeFlatVector<double>(
      kRows, [](auto i) { return i * 0.5; }, nullEvery(7));
  auto input = makeRowVector({c0, c1});
  auto rowType = asRowType(input->type());

  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  // Filter on int column — exercises int readWithVisitor with sparse output.
  scanSpec->childByName("c0")->setFilter(
      std::make_unique<common::BigintRange>(50, 150, false));

  auto root = buildReader(*ctx, rowType, *scanSpec);
  auto* child = readColumn(root.get(), kRows);

  int expected = 0;
  for (int i = 0; i < kRows; ++i) {
    if (!c0->isNullAt(i) && c0->valueAt(i) >= 50 && c0->valueAt(i) <= 150) {
      ++expected;
    }
  }
  EXPECT_EQ(child->numValues(), expected);
  EXPECT_FALSE(child->outputRows().empty());
}

// ===========================================================================
// Test: Filter on one column of multi-column row — exercises sparse rows
// propagation to second column
// ===========================================================================
TEST_F(ReadWithVisitorTest, filterOnOneColumnInspectState) {
  constexpr int kRows = 300;
  auto c0 = makeFlatIdentityVector<int64_t>(kRows);
  auto input = makeRowVector({c0});
  auto rowType = asRowType(input->type());

  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(
      std::make_unique<common::BigintRange>(50, 100, false));

  auto root = buildReader(*ctx, rowType, *scanSpec);
  auto* child = readColumn(root.get(), kRows);

  // c0 filter passes rows [50..100] → 51 values.
  EXPECT_EQ(child->numValues(), 51);

  // Verify outputRows are exactly [50..100].
  auto rows = child->outputRows();
  EXPECT_EQ(rows.size(), 51);
  for (int i = 0; i < rows.size(); ++i) {
    EXPECT_EQ(rows[i], 50 + i);
  }

  // Verify values.
  auto values = getValues<int64_t>(child);
  for (int i = 0; i < values.size(); ++i) {
    EXPECT_EQ(values[i], 50 + i);
  }
}

// ===========================================================================
// EXPLICIT readWithVisitor TESTS
//
// These tests manually construct a ColumnVisitor with explicit template
// parameters and call readWithVisitor on the concrete column reader.
// This bypasses readCommon / processFilter entirely.
// ===========================================================================

// Explicit readWithVisitor: BigintRange filter, dense rows, ExtractToReader.
TEST_F(ReadWithVisitorTest, explicitReadWithVisitorBigintRangeDense) {
  constexpr int kRows = 500;
  auto input = makeRowVector({makeFlatIdentityVector<int64_t>(kRows)});
  auto rowType = asRowType(input->type());

  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(
      std::make_unique<common::BigintRange>(100, 200, false));

  auto root = buildReader(*ctx, rowType, *scanSpec);

  // Extract the child IntegerColumnReader.
  auto* structReader =
      dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(root.get());
  ASSERT_NE(structReader, nullptr);
  auto* child = structReader->children()[0];

  // Cast to our test accessor to call prepareRead.
  auto* reader = static_cast<IntegerColumnReaderTestAccessor*>(
      dynamic_cast<IntegerColumnReader*>(child));
  ASSERT_NE(reader, nullptr);

  // Build dense RowSet [0..kRows-1].
  std::vector<vector_size_t> rowVec(kRows);
  std::iota(rowVec.begin(), rowVec.end(), 0);
  RowSet rows(rowVec.data(), rowVec.size());

  // Step 1: prepareRead — sets up nulls, output buffers, values capacity.
  reader->doPrepareRead<int64_t>(0, rows, nullptr);

  // Step 2: Construct ColumnVisitor with explicit template parameters.
  common::BigintRange filter(100, 200, false);
  dwio::common::ExtractToReader extractValues(reader);
  constexpr bool kIsDense = true;
  DecoderVisitor<
      int64_t,
      common::BigintRange,
      dwio::common::ExtractToReader,
      kIsDense>
      visitor(filter, reader, rows, extractValues);

  // Step 3: Explicit readWithVisitor call.
  reader->readWithVisitor(rows, std::move(visitor));
  reader->advanceReadOffset(rows);

  // Step 4: Inspect reader state.
  EXPECT_EQ(reader->numValues(), 101);
  auto outRows = reader->outputRows();
  EXPECT_EQ(outRows.size(), 101);
  EXPECT_EQ(outRows[0], 100);
  EXPECT_EQ(outRows[100], 200);

  auto values = getValues<int64_t>(reader);
  for (int i = 0; i < 101; ++i) {
    EXPECT_EQ(values[i], 100 + i);
  }
}

// Explicit readWithVisitor: AlwaysTrue filter (no filtering), dense rows.
TEST_F(ReadWithVisitorTest, explicitReadWithVisitorAlwaysTrueDense) {
  constexpr int kRows = 200;
  auto input = makeRowVector(
      {makeFlatVector<int64_t>(kRows, [](auto i) { return i * 3; })});
  auto rowType = asRowType(input->type());

  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(
      std::make_unique<common::AlwaysTrue>());

  auto root = buildReader(*ctx, rowType, *scanSpec);
  auto* structReader =
      dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(root.get());
  auto* reader = static_cast<IntegerColumnReaderTestAccessor*>(
      dynamic_cast<IntegerColumnReader*>(structReader->children()[0]));
  ASSERT_NE(reader, nullptr);

  std::vector<vector_size_t> rowVec(kRows);
  std::iota(rowVec.begin(), rowVec.end(), 0);
  RowSet rows(rowVec.data(), rowVec.size());

  reader->doPrepareRead<int64_t>(0, rows, nullptr);

  common::AlwaysTrue filter;
  dwio::common::ExtractToReader extractValues(reader);
  constexpr bool kIsDense = true;
  DecoderVisitor<
      int64_t,
      common::AlwaysTrue,
      dwio::common::ExtractToReader,
      kIsDense>
      visitor(filter, reader, rows, extractValues);

  reader->readWithVisitor(rows, std::move(visitor));
  reader->advanceReadOffset(rows);

  EXPECT_EQ(reader->numValues(), kRows);
  auto values = getValues<int64_t>(reader);
  for (int i = 0; i < kRows; ++i) {
    EXPECT_EQ(values[i], i * 3);
  }
}

// Explicit readWithVisitor: BigintRange filter, sparse rows (non-dense).
TEST_F(ReadWithVisitorTest, explicitReadWithVisitorBigintRangeSparse) {
  constexpr int kRows = 500;
  auto input = makeRowVector({makeFlatIdentityVector<int64_t>(kRows)});
  auto rowType = asRowType(input->type());

  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(
      std::make_unique<common::BigintRange>(0, 499, false));

  auto root = buildReader(*ctx, rowType, *scanSpec);
  auto* structReader =
      dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(root.get());
  auto* reader = static_cast<IntegerColumnReaderTestAccessor*>(
      dynamic_cast<IntegerColumnReader*>(structReader->children()[0]));
  ASSERT_NE(reader, nullptr);

  // Sparse RowSet: every other row → non-dense (rows.back() != rows.size()-1).
  std::vector<vector_size_t> rowVec;
  for (int i = 0; i < kRows; i += 2) {
    rowVec.push_back(i);
  }
  RowSet rows(rowVec.data(), rowVec.size());

  reader->doPrepareRead<int64_t>(0, rows, nullptr);

  common::BigintRange filter(0, 499, false);
  dwio::common::ExtractToReader extractValues(reader);
  constexpr bool kIsDense = false;
  DecoderVisitor<
      int64_t,
      common::BigintRange,
      dwio::common::ExtractToReader,
      kIsDense>
      visitor(filter, reader, rows, extractValues);

  reader->readWithVisitor(rows, std::move(visitor));
  reader->advanceReadOffset(rows);

  // All even-indexed rows pass the filter.
  EXPECT_EQ(reader->numValues(), static_cast<int>(rowVec.size()));
  auto values = getValues<int64_t>(reader);
  for (int i = 0; i < values.size(); ++i) {
    EXPECT_EQ(values[i], i * 2);
  }
}

// Explicit readWithVisitor: IsNotNull filter on nullable data.
TEST_F(ReadWithVisitorTest, explicitReadWithVisitorIsNotNullNullable) {
  constexpr int kRows = 300;
  auto input = makeRowVector(
      {makeFlatVector<int64_t>(kRows, std::identity{}, nullEvery(5))});
  auto rowType = asRowType(input->type());

  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(std::make_unique<common::IsNotNull>());

  auto root = buildReader(*ctx, rowType, *scanSpec);
  auto* structReader =
      dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(root.get());
  auto* reader = static_cast<IntegerColumnReaderTestAccessor*>(
      dynamic_cast<IntegerColumnReader*>(structReader->children()[0]));
  ASSERT_NE(reader, nullptr);

  std::vector<vector_size_t> rowVec(kRows);
  std::iota(rowVec.begin(), rowVec.end(), 0);
  RowSet rows(rowVec.data(), rowVec.size());

  reader->doPrepareRead<int64_t>(0, rows, nullptr);

  common::IsNotNull filter;
  dwio::common::ExtractToReader extractValues(reader);
  constexpr bool kIsDense = true;
  DecoderVisitor<
      int64_t,
      common::IsNotNull,
      dwio::common::ExtractToReader,
      kIsDense>
      visitor(filter, reader, rows, extractValues);

  reader->readWithVisitor(rows, std::move(visitor));
  reader->advanceReadOffset(rows);

  int expectedNonNull = 0;
  for (int i = 0; i < kRows; ++i) {
    expectedNonNull += (i % 5 != 0) ? 1 : 0;
  }
  EXPECT_EQ(reader->numValues(), expectedNonNull);
}

TEST_F(ReadWithVisitorTest, columnReaderAlpFloatAndDouble) {
  for (const auto encodedValuesEncodingType :
       {EncodingType::Trivial, EncodingType::Dictionary}) {
    SCOPED_TRACE(
        fmt::format(
            "encodedValuesEncodingType={}",
            toString(encodedValuesEncodingType)));
    testColumnReaderAlpFloatingPointRange<float>(encodedValuesEncodingType);
    testColumnReaderAlpFloatingPointRange<double>(encodedValuesEncodingType);
  }
}

TEST_F(ReadWithVisitorTest, encodingLevelAlpDenseNullable) {
  testEncodingLevelAlpNullableBatches<float>(
      EncodingType::Trivial, 256, false, false);
  testEncodingLevelAlpNullableBatches<double>(
      EncodingType::Trivial, 256, false, false);
}

TEST_F(ReadWithVisitorTest, encodingLevelAlpBulkSimdGrid) {
  if (!process::hasSimd()) {
    GTEST_SKIP() << "ALP bulk decoding requires SIMD support";
  }
  for (const bool useVarint : {false, true}) {
    testAlpBulkSimdGrid<float>(useVarint);
    testAlpBulkSimdGrid<double>(useVarint);
  }
}

TEST_F(ReadWithVisitorTest, columnReaderAlpDenseBulkBoundaries) {
  for (const auto rowCount : {127, 128, 129, 257, 4097}) {
    SCOPED_TRACE(fmt::format("rowCount={}", rowCount));
    for (const auto nestedType :
         {EncodingType::Trivial, EncodingType::FixedBitWidth}) {
      testColumnReaderAlpFloatingPointRange<float>(nestedType, rowCount);
      testColumnReaderAlpFloatingPointRange<double>(nestedType, rowCount);
    }
  }
}

TEST_F(ReadWithVisitorTest, encodingLevelAlpBulkSimdNullableTails) {
  if (!process::hasSimd()) {
    GTEST_SKIP() << "ALP bulk decoding requires SIMD support";
  }
  for (vector_size_t nonNulls = 1; nonNulls <= 7; ++nonNulls) {
    SCOPED_TRACE(fmt::format("nonNulls={}", nonNulls));
    for (const auto nestedType :
         {EncodingType::Trivial, EncodingType::FixedBitWidth}) {
      for (const bool filtered : {false, true}) {
        testEncodingLevelAlpNullableBatches<float>(
            nestedType, 128, filtered, false, nonNulls);
        testEncodingLevelAlpNullableBatches<double>(
            nestedType, 128, filtered, false, nonNulls);
      }
    }
  }
}

TEST_F(ReadWithVisitorTest, encodingLevelAlpNullableBatchBoundaries) {
  for (const auto batchSize : {127, 128, 129, 257}) {
    SCOPED_TRACE(fmt::format("batchSize={}", batchSize));
    for (const auto nestedType :
         {EncodingType::Trivial, EncodingType::FixedBitWidth}) {
      SCOPED_TRACE(fmt::format("nestedType={}", toString(nestedType)));
      for (const bool filtered : {false, true}) {
        for (const bool nullAllowed : {false, true}) {
          SCOPED_TRACE(
              fmt::format("filtered={} nullAllowed={}", filtered, nullAllowed));
          testEncodingLevelAlpNullableBatches<float>(
              nestedType, batchSize, filtered, nullAllowed);
          testEncodingLevelAlpNullableBatches<double>(
              nestedType, batchSize, filtered, nullAllowed);
        }
      }
    }
  }
}

TEST_F(ReadWithVisitorTest, encodingLevelAlpNullableAcrossChunks) {
  if (!process::hasSimd()) {
    GTEST_SKIP() << "ALP bulk decoding requires SIMD support";
  }
  for (const auto firstChunkRows : {63, 129}) {
    SCOPED_TRACE(fmt::format("firstChunkRows={}", firstChunkRows));
    for (const auto nestedType :
         {EncodingType::Trivial, EncodingType::FixedBitWidth}) {
      SCOPED_TRACE(fmt::format("nestedType={}", toString(nestedType)));
      for (const bool filtered : {false, true}) {
        SCOPED_TRACE(fmt::format("filtered={}", filtered));
        for (const bool useChunkedDecoder : {false, true}) {
          SCOPED_TRACE(fmt::format("useChunkedDecoder={}", useChunkedDecoder));
          testEncodingLevelAlpNullableChunks<float>(
              nestedType, firstChunkRows, filtered, useChunkedDecoder);
          testEncodingLevelAlpNullableChunks<double>(
              nestedType, firstChunkRows, filtered, useChunkedDecoder);
        }
      }
    }
  }
}

TEST_F(ReadWithVisitorTest, alprdDenseExceptions) {
  for (const bool nullable : {false, true}) {
    for (const bool useVarint : {false, true}) {
      // Exercise both sides of the cutoff, all-null batches, and a single
      // visitor crossing a chunk boundary with an existing output prefix.
      for (const auto batchSize : {127, 128, 129, 1'031, 8'193}) {
        SCOPED_TRACE(batchSize);
        for (const auto child :
             {EncodingType::Trivial, EncodingType::FixedBitWidth}) {
          testAlprdVisitor<float, true>(
              nullable, false, false, useVarint, child, batchSize);
          testAlprdVisitor<double, true>(
              nullable, false, false, useVarint, child, batchSize);
        }
      }
    }
  }
}

TEST_F(ReadWithVisitorTest, alprdDenseFilter) {
  for (const bool nullable : {false, true}) {
    for (const bool filterOnly : {false, true}) {
      for (const auto batchSize : {127, 128, 1'031, 8'193}) {
        SCOPED_TRACE(batchSize);
        testAlprdVisitor<float, true>(
            nullable,
            true,
            filterOnly,
            false,
            EncodingType::FixedBitWidth,
            batchSize);
        testAlprdVisitor<double, true>(
            nullable,
            true,
            filterOnly,
            false,
            EncodingType::FixedBitWidth,
            batchSize);
      }
    }
  }
}

TEST_F(ReadWithVisitorTest, alprdSparseExceptions) {
  for (const bool useVarint : {false, true}) {
    for (const auto child :
         {EncodingType::Trivial, EncodingType::FixedBitWidth}) {
      testAlprdVisitor<float, false>(
          false, false, false, useVarint, child, 1'031);
      testAlprdVisitor<double, false>(
          false, false, false, useVarint, child, 1'031);
    }
  }
}

TEST_F(ReadWithVisitorTest, alprdNullableSparseExceptions) {
  for (const bool useVarint : {false, true}) {
    for (const auto child :
         {EncodingType::Trivial, EncodingType::FixedBitWidth}) {
      testAlprdVisitor<float, false>(
          true, false, false, useVarint, child, 1'031);
      testAlprdVisitor<double, false>(
          true, false, false, useVarint, child, 1'031);
    }
  }
}

TEST_F(ReadWithVisitorTest, alprdSparseFilter) {
  for (const bool nullable : {false, true}) {
    for (const bool useVarint : {false, true}) {
      testAlprdVisitor<float, false>(
          nullable, true, false, useVarint, EncodingType::FixedBitWidth, 1'031);
      testAlprdVisitor<double, false>(
          nullable, true, false, useVarint, EncodingType::FixedBitWidth, 1'031);
    }
  }
}

TEST_F(ReadWithVisitorTest, alprdSparseFilterOnly) {
  for (const bool nullable : {false, true}) {
    for (const bool useVarint : {false, true}) {
      testAlprdVisitor<float, false>(
          nullable, true, true, useVarint, EncodingType::FixedBitWidth, 1'031);
      testAlprdVisitor<double, false>(
          nullable, true, true, useVarint, EncodingType::FixedBitWidth, 1'031);
    }
  }
}

TEST_F(ReadWithVisitorTest, columnReaderAlpDenseHook) {
  class CapturingHook final : public ValueHook {
   public:
    void addValue(vector_size_t row, double value) final {
      rows.push_back(row);
      values.push_back(value);
    }

    std::vector<vector_size_t> rows;
    std::vector<double> values;
  };

  constexpr vector_size_t kRows = 256;
  std::vector<double> data(kRows);
  for (vector_size_t row = 0; row < kRows; ++row) {
    data[row] = static_cast<double>((row % 101) - 50) / 4;
  }
  data[17] = -0.0;
  data[129] = std::numeric_limits<double>::infinity();
  data[191] = detail::alp::toLogical<double>(0x7ff8000000000042ULL);

  auto input = makeRowVector(
      {makeFlatVector<double>(kRows, [&](auto row) { return data[row]; })});
  auto rowType = asRowType(input->type());
  auto ctx = makeFileContext(
      input,
      makeSingleColumnWriterOptions(
          makeAlpEncodingLayout(EncodingType::Trivial)));

  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  CapturingHook hook;
  auto* childSpec = scanSpec->childByName("c0");
  childSpec->setFilter(std::make_unique<common::AlwaysTrue>());
  childSpec->setValueHook(&hook);
  auto root = buildReader(*ctx, rowType, *scanSpec, true);
  readColumn(root.get(), kRows);

  ASSERT_EQ(hook.rows.size(), kRows);
  ASSERT_EQ(hook.values.size(), kRows);
  for (vector_size_t row = 0; row < kRows; ++row) {
    SCOPED_TRACE(fmt::format("row={}", row));
    EXPECT_EQ(hook.rows[row], row);
    EXPECT_EQ(
        detail::alp::toPhysical<double>(hook.values[row]),
        detail::alp::toPhysical<double>(data[row]));
  }
}

TEST_F(
    ReadWithVisitorTest,
    columnReaderFixedBitWidthGenericHookNeedsScanFastPath) {
  constexpr vector_size_t kNumRows{256};
  auto input =
      makeRowVector({makeFlatVector<int32_t>(kNumRows, std::identity{})});
  auto rowType = asRowType(input->type());
  std::vector<vector_size_t> expectedRows;
  std::vector<int64_t> expectedValues;
  expectedRows.reserve(kNumRows);
  expectedValues.reserve(kNumRows);
  for (vector_size_t row = 0; row < kNumRows; ++row) {
    expectedRows.push_back(row);
    expectedValues.push_back(row);
  }

  for (const bool scanFastPath : {false, true}) {
    SCOPED_TRACE(fmt::format("scanFastPath={}", scanFastPath));
    auto fileContext = makeFileContext(
        input,
        makeSingleColumnWriterOptions(
            EncodingLayout{
                EncodingType::FixedBitWidth,
                {},
                CompressionType::Uncompressed}));
    auto scanSpec = std::make_shared<common::ScanSpec>("root");
    scanSpec->addAllChildFields(*rowType);
    GenericCapturingIntHook hook;
    auto* childSpec = scanSpec->childByName("c0");
    childSpec->setFilter(std::make_unique<common::AlwaysTrue>());
    childSpec->setValueHook(&hook);
    auto root = buildReader(*fileContext, rowType, *scanSpec, scanFastPath);
    readColumn(root.get(), kNumRows);

    if (scanFastPath) {
      EXPECT_GT(hook.numBulkCalls, 0);
    } else {
      EXPECT_EQ(hook.numBulkCalls, 0);
    }
    EXPECT_EQ(hook.rows, expectedRows);
    EXPECT_EQ(hook.values, expectedValues);
  }
}

TEST_F(ReadWithVisitorTest, columnReaderFixedBitWidthBulkPathAcrossChunks) {
  verifyBulkPathAcrossChunks<int32_t>(FixedBitWidthEnc{});
  verifyBulkPathAcrossChunks<int64_t>(FixedBitWidthEnc{});
}

TEST_F(ReadWithVisitorTest, columnReaderBlockBitPackingBulkPathAcrossChunks) {
  verifyBulkPathAcrossChunks<int32_t>(BlockBitPackingEnc{});
  verifyBulkPathAcrossChunks<int64_t>(BlockBitPackingEnc{});
}

TEST_F(ReadWithVisitorTest, columnReaderSubIntSplitBulkPathAcrossChunks) {
  // SubIntSplit replays explicit sections, which must cover every bit of the
  // physical type.
  const auto makeLayout =
      [](const std::vector<subintsplit::SectionPlan>& sections) {
        return EncodingLayout{
            EncodingType::SubIntSplit,
            EncodingLayout::Config{
                subintsplit::makePreserveSplitConfig(sections)},
            CompressionType::Uncompressed,
            std::vector<std::optional<const EncodingLayout>>(sections.size())};
      };
  verifyBulkPathAcrossChunks<int32_t>(makeLayout({
      {.bitStart = 0, .bitEnd = 15},
      {.bitStart = 16, .bitEnd = 31},
  }));
  verifyBulkPathAcrossChunks<int64_t>(makeLayout({
      {.bitStart = 0, .bitEnd = 15},
      {.bitStart = 16, .bitEnd = 31},
      {.bitStart = 32, .bitEnd = 63},
  }));
}

// Reads a SEQUENCE column that spans several chunks, with and without nulls.
// The non-null values step by 3 across the nulls, so the values of every chunk
// still form one progression. Each read covers dense and sparse rows, with
// scanFastPath off and on:
// - Without a filter the column loads lazily and every row reads.
// - A range filter that rejects nulls keeps the read on the bulk path.
// - A range filter that accepts nulls sends chunks with nulls down the per-row
//   path.
// - A generic value hook takes the bulk path only with scanFastPath and no
//   nulls. The hook read forces the read with an AlwaysTrue filter, which
//   passes nulls, so with nulls the reader declines its bulk path.
TEST_F(ReadWithVisitorTest, columnReaderSequenceAcrossChunks) {
  enum class Filter { kNone, kRejectNulls, kAcceptNulls };
  constexpr vector_size_t kNumRows{4'096};
  // Rows whose values lie in [kLower, kUpper] pass the range filter.
  constexpr int64_t kLower{1'000};
  constexpr int64_t kUpper{5'000};
  for (const bool nullable : {false, true}) {
    SCOPED_TRACE(fmt::format("nullable={}", nullable));
    const auto isNullAt = nullEvery(17);
    std::vector<std::optional<int64_t>> data(kNumRows);
    int64_t nextValue{-1'000};
    for (vector_size_t row = 0; row < kNumRows; ++row) {
      if (!nullable || !isNullAt(row)) {
        data[row] = nextValue;
        nextValue += 3;
      }
    }
    auto input = makeRowVector({makeFlatVector<int64_t>(
        kNumRows,
        [&](vector_size_t row) { return data[row].value_or(0); },
        nullable ? isNullAt : std::function<bool(vector_size_t)>{})});
    auto rowType = asRowType(input->type());
    auto writerOptions = makeSingleColumnWriterOptions(
        EncodingLayout{
            EncodingType::Sequence, {}, CompressionType::Uncompressed});
    writerOptions.minStreamChunkRawSize = 1;
    writerOptions.maxStreamChunkRawSize = 1'024;
    {
      auto fileContext = makeFileContext(input, writerOptions);
      ASSERT_GT(countFirstColumnChunks(*fileContext), 1);
      // The capture drops the Nullable wrapper and returns the values layout.
      const auto captured = captureFirstColumnEncoding(*fileContext);
      ASSERT_TRUE(captured.has_value());
      ASSERT_EQ(captured->encodingType(), EncodingType::Sequence);
    }

    for (const bool scanFastPath : {false, true}) {
      for (const vector_size_t rowStep : {1, 3}) {
        std::vector<vector_size_t> rowNumbers;
        for (vector_size_t row = 0; row < kNumRows; row += rowStep) {
          rowNumbers.push_back(row);
        }

        for (const auto filter :
             {Filter::kNone, Filter::kRejectNulls, Filter::kAcceptNulls}) {
          SCOPED_TRACE(
              fmt::format(
                  "scanFastPath={} rowStep={} filter={}",
                  scanFastPath,
                  rowStep,
                  static_cast<int>(filter)));
          std::vector<vector_size_t> expectedRows;
          for (const auto row : rowNumbers) {
            const auto& value = data[row];
            const bool passes = filter == Filter::kNone ||
                (value.has_value() ? *value >= kLower && *value <= kUpper
                                   : filter == Filter::kAcceptNulls);
            if (passes) {
              expectedRows.push_back(row);
            }
          }

          auto fileContext = makeFileContext(input, writerOptions);
          auto scanSpec = std::make_shared<common::ScanSpec>("root");
          scanSpec->addAllChildFields(*rowType);
          if (filter != Filter::kNone) {
            scanSpec->childByName("c0")->setFilter(
                std::make_unique<common::BigintRange>(
                    kLower, kUpper, filter == Filter::kAcceptNulls));
          }
          auto root =
              buildReader(*fileContext, rowType, *scanSpec, scanFastPath);
          fileContext->rowSizeTracker->finalizeProjection();
          root->read(0, RowSet(rowNumbers.data(), rowNumbers.size()), nullptr);

          ASSERT_EQ(root->outputRows().size(), expectedRows.size());
          EXPECT_TRUE(
              std::equal(
                  expectedRows.begin(),
                  expectedRows.end(),
                  root->outputRows().begin()));
          VectorPtr result = BaseVector::create(rowType, 0, pool());
          root->getValues(root->outputRows(), &result);
          const auto column = BaseVector::loadedVectorShared(
              result->as<RowVector>()->childAt(0));
          ASSERT_EQ(column->size(), expectedRows.size());
          auto* values = column->as<SimpleVector<int64_t>>();
          for (vector_size_t i = 0; i < column->size(); ++i) {
            SCOPED_TRACE(fmt::format("output={} row={}", i, expectedRows[i]));
            const auto& expected = data[expectedRows[i]];
            ASSERT_EQ(column->isNullAt(i), !expected.has_value());
            if (expected.has_value()) {
              EXPECT_EQ(values->valueAt(i), *expected);
            }
          }
        }

        {
          SCOPED_TRACE(
              fmt::format(
                  "scanFastPath={} rowStep={} hook", scanFastPath, rowStep));
          // The hook identifies a row by its position in 'rowNumbers'.
          std::vector<vector_size_t> expectedPositions;
          std::vector<int64_t> expectedValues;
          const auto numPositions =
              static_cast<vector_size_t>(rowNumbers.size());
          for (vector_size_t position = 0; position < numPositions;
               ++position) {
            const auto& value = data[rowNumbers[position]];
            if (value.has_value()) {
              expectedPositions.push_back(position);
              expectedValues.push_back(*value);
            }
          }

          GenericCapturingIntHook hook;
          auto fileContext = makeFileContext(input, writerOptions);
          auto scanSpec = std::make_shared<common::ScanSpec>("root");
          scanSpec->addAllChildFields(*rowType);
          auto* childSpec = scanSpec->childByName("c0");
          childSpec->setFilter(std::make_unique<common::AlwaysTrue>());
          childSpec->setValueHook(&hook);
          auto root =
              buildReader(*fileContext, rowType, *scanSpec, scanFastPath);
          root->read(0, RowSet(rowNumbers.data(), rowNumbers.size()), nullptr);

          EXPECT_EQ(hook.rows, expectedPositions);
          EXPECT_EQ(hook.values, expectedValues);
          if (!scanFastPath || nullable) {
            EXPECT_EQ(hook.numBulkCalls, 0);
          } else if (process::hasSimd()) {
            EXPECT_GT(hook.numBulkCalls, 0);
          }
        }
      }
    }
  }
}

// A layout that names SEQUENCE for a stream that is not a progression falls
// back to encoding selection, and the column still reads back.
TEST_F(ReadWithVisitorTest, sequenceLayoutFallsBackForOtherStreams) {
  constexpr vector_size_t kNumRows{100};
  auto input = makeRowVector(
      {makeFlatVector<int64_t>(kNumRows, [](auto row) { return row * row; })});
  auto rowType = asRowType(input->type());
  auto fileContext = makeFileContext(
      input,
      makeSingleColumnWriterOptions(
          EncodingLayout{
              EncodingType::Sequence, {}, CompressionType::Uncompressed}));
  const auto captured = captureFirstColumnEncoding(*fileContext);
  ASSERT_TRUE(captured.has_value());
  EXPECT_NE(captured->encodingType(), EncodingType::Sequence);

  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(
      std::make_unique<common::AlwaysTrue>());
  auto root = buildReader(*fileContext, rowType, *scanSpec);
  readColumn(root.get(), kNumRows);
  VectorPtr result = BaseVector::create(rowType, 0, pool());
  root->getValues(root->outputRows(), &result);
  velox::test::assertEqualVectors(input, result);
}

TEST_F(
    ReadWithVisitorTest,
    encodingLevelFixedBitWidthNullableHookUsesBulkPath) {
  verifyNullableIntHookUsesBulkPath([&](const auto& values, auto& buffer) {
    return createFromCustomLayout<int32_t>(
        FixedBitWidthEnc{}, values, *pool(), buffer);
  });
}

TEST_F(
    ReadWithVisitorTest,
    encodingLevelBlockBitPackingNullableHookUsesBulkPath) {
  verifyNullableIntHookUsesBulkPath([&](const auto& values, auto& buffer) {
    return createFromCustomLayout<int32_t>(
        BlockBitPackingEnc{}, values, *pool(), buffer);
  });
}

TEST_F(ReadWithVisitorTest, encodingLevelSubIntSplitNullableHookUsesBulkPath) {
  verifyNullableIntHookUsesBulkPath([&](const auto& values, auto& buffer) {
    return makeSubIntSplitEncoding<int32_t>(values, buffer, *pool());
  });
}

TEST_F(ReadWithVisitorTest, encodingLevelAlpRandomizedSparse) {
  for (const auto encodedValuesEncodingType :
       {EncodingType::Trivial, EncodingType::Dictionary}) {
    SCOPED_TRACE(
        fmt::format(
            "encodedValuesEncodingType={}",
            toString(encodedValuesEncodingType)));
    testEncodingLevelAlpRandomizedSparse<float>(encodedValuesEncodingType);
    testEncodingLevelAlpRandomizedSparse<double>(encodedValuesEncodingType);
  }
}

// ===========================================================================
// ENCODING-LEVEL readWithVisitor TESTS
//
// These tests create Encoding* instances directly with forced encoding types
// and call callReadWithVisitor(*encoding, visitor, params) on them, fully
// isolating the encoding under test from file I/O.  The nimble file is only
// used to set up the SelectiveColumnReader infrastructure needed by the
// ColumnVisitor.
// ===========================================================================

// Construct ReadWithVisitorParams for the non-null path, modeled after
// ChunkedDecoder::readWithVisitor.
template <typename V>
ReadWithVisitorParams makeReadWithVisitorParams(
    V& visitor,
    const RowSet& rows,
    velox::memory::MemoryPool* memPool) {
  ReadWithVisitorParams params{};
  params.prepareResultNulls = [&visitor, &rows] {
    visitor.reader().prepareNulls(rows, true, 8);
  };
  params.setReturnNullsMode = [&visitor, &rows] {
    visitor.reader().setReturnNullsMode(rows);
  };
  const auto numRows = visitor.numRows();
  params.makeReaderNulls = [memPool, numRows, &visitor] {
    auto& nulls = visitor.reader().nullsInReadRange();
    if (!nulls) {
      nulls = velox::AlignedBuffer::allocate<bool>(
          visitor.rowAt(numRows - 1) + 1, memPool, velox::bits::kNotNull);
    }
    return nulls->template asMutable<uint64_t>();
  };
  params.numScanned = 0;
  return params;
}

// ---------------------------------------------------------------------------
// 1. TrivialEncoding<int64_t> + BigintRange + dense
// ---------------------------------------------------------------------------
TEST_F(ReadWithVisitorTest, encodingLevelTrivialBigintRangeDense) {
  constexpr int kRows = 500;

  // Sequential data [0..499].
  std::vector<int64_t> data(kRows);
  std::iota(data.begin(), data.end(), 0);

  // Write nimble file with the same data (for reader infrastructure).
  auto input = makeRowVector({makeFlatIdentityVector<int64_t>(kRows)});
  auto rowType = asRowType(input->type());
  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(
      std::make_unique<common::BigintRange>(100, 200, false));
  auto root = buildReader(*ctx, rowType, *scanSpec);

  auto* structReader =
      dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(root.get());
  auto* reader = static_cast<IntegerColumnReaderTestAccessor*>(
      dynamic_cast<IntegerColumnReader*>(structReader->children()[0]));
  ASSERT_NE(reader, nullptr);

  std::vector<vector_size_t> rowVec(kRows);
  std::iota(rowVec.begin(), rowVec.end(), 0);
  RowSet rows(rowVec.data(), rowVec.size());

  reader->doPrepareRead<int64_t>(0, rows, nullptr);

  // Create the encoding independently with forced TrivialEncoding.
  Buffer buffer(*pool());
  auto encoding =
      createFromCustomLayout<int64_t>(TrivialEnc{}, data, *pool(), buffer);

  // Construct visitor and params, then call callReadWithVisitor directly.
  common::BigintRange filter(100, 200, false);
  dwio::common::ExtractToReader extractValues(reader);
  constexpr bool kIsDense = true;
  DecoderVisitor<
      int64_t,
      common::BigintRange,
      dwio::common::ExtractToReader,
      kIsDense>
      visitor(filter, reader, rows, extractValues);
  auto params = makeReadWithVisitorParams(visitor, rows, pool());

  dispatchCallReadWithVisitor(*encoding, visitor, params);

  EXPECT_EQ(reader->numValues(), 101);
  auto outRows = reader->outputRows();
  EXPECT_EQ(outRows[0], 100);
  EXPECT_EQ(outRows[100], 200);
  auto values = getValues<int64_t>(reader);
  for (int i = 0; i < 101; ++i) {
    EXPECT_EQ(values[i], 100 + i);
  }
}

// ---------------------------------------------------------------------------
// 2. ConstantEncoding<int64_t> + AlwaysTrue + dense
// ---------------------------------------------------------------------------
TEST_F(ReadWithVisitorTest, encodingLevelConstantAlwaysTrueDense) {
  constexpr int kRows = 300;

  // All-same data.
  std::vector<int64_t> data(kRows, 42);

  auto input =
      makeRowVector({makeFlatVector<int64_t>(kRows, [](auto) { return 42; })});
  auto rowType = asRowType(input->type());
  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(
      std::make_unique<common::AlwaysTrue>());
  auto root = buildReader(*ctx, rowType, *scanSpec);

  auto* structReader =
      dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(root.get());
  auto* reader = static_cast<IntegerColumnReaderTestAccessor*>(
      dynamic_cast<IntegerColumnReader*>(structReader->children()[0]));
  ASSERT_NE(reader, nullptr);

  std::vector<vector_size_t> rowVec(kRows);
  std::iota(rowVec.begin(), rowVec.end(), 0);
  RowSet rows(rowVec.data(), rowVec.size());

  reader->doPrepareRead<int64_t>(0, rows, nullptr);

  Buffer buffer(*pool());
  auto encoding =
      createFromCustomLayout<int64_t>(ConstantEnc{}, data, *pool(), buffer);

  common::AlwaysTrue filter;
  dwio::common::ExtractToReader extractValues(reader);
  constexpr bool kIsDense = true;
  DecoderVisitor<
      int64_t,
      common::AlwaysTrue,
      dwio::common::ExtractToReader,
      kIsDense>
      visitor(filter, reader, rows, extractValues);
  auto params = makeReadWithVisitorParams(visitor, rows, pool());

  dispatchCallReadWithVisitor(*encoding, visitor, params);

  EXPECT_EQ(reader->numValues(), kRows);
  auto values = getValues<int64_t>(reader);
  for (int i = 0; i < kRows; ++i) {
    EXPECT_EQ(values[i], 42);
  }
}

// ---------------------------------------------------------------------------
// 2a. ConstantEncoding<int64_t> across row density, nulls, and filters
//     The filter is evaluated once for the chunk, so passing, failing and
//     filter-only reads each take a different branch of the bulk path.
// ---------------------------------------------------------------------------
TEST_F(ReadWithVisitorTest, encodingLevelConstantBulkScan) {
  if (!process::hasSimd()) {
    GTEST_SKIP() << "Constant bulk scan requires SIMD support";
  }
  // The per-row path must produce the same output as the bulk path.
  const auto testBothPaths = [&](const ConstantReadCase& testCase) {
    for (const bool scanFastPath : {false, true}) {
      testConstantEncodingRead(testCase, scanFastPath);
    }
  };
  for (const bool nullable : {false, true}) {
    for (const bool sparse : {false, true}) {
      testBothPaths({
          .nullable = nullable,
          .sparse = sparse,
          .filter = ConstantFilter::kNone,
          .nullAllowed = false,
          .filterOnly = false,
      });
      for (const auto filter : {ConstantFilter::kPass, ConstantFilter::kFail}) {
        for (const bool filterOnly : {false, true}) {
          for (const bool nullAllowed : {false, true}) {
            if (nullAllowed && !nullable) {
              continue;
            }
            testBothPaths({
                .nullable = nullable,
                .sparse = sparse,
                .filter = filter,
                .nullAllowed = nullAllowed,
                .filterOnly = filterOnly,
            });
          }
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 2b. ConstantEncoding<int64_t> chunks next to other encodings
// ---------------------------------------------------------------------------
TEST_F(ReadWithVisitorTest, encodingLevelConstantChunks) {
  if (!process::hasSimd()) {
    GTEST_SKIP() << "Constant bulk scan requires SIMD support";
  }
  for (const bool scanFastPath : {false, true}) {
    for (const bool nullable : {false, true}) {
      for (const bool sparse : {false, true}) {
        testConstantChunks(
            nullable,
            sparse,
            /*filtered=*/false,
            /*filterOnly=*/false,
            scanFastPath);
        testConstantChunks(
            nullable,
            sparse,
            /*filtered=*/true,
            /*filterOnly=*/false,
            scanFastPath);
        testConstantChunks(
            nullable,
            sparse,
            /*filtered=*/true,
            /*filterOnly=*/true,
            scanFastPath);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 3. FixedBitWidthEncoding<int64_t> + BigintRange + sparse
// ---------------------------------------------------------------------------
TEST_F(ReadWithVisitorTest, encodingLevelFixedBitWidthBigintRangeSparse) {
  constexpr int kRows = 500;

  // Small-range data [0..15] that fits in fixed-bit-width encoding.
  std::vector<int64_t> data(kRows);
  for (int i = 0; i < kRows; ++i) {
    data[i] = i % 16;
  }

  auto input = makeRowVector(
      {makeFlatVector<int64_t>(kRows, [](auto i) { return i % 16; })});
  auto rowType = asRowType(input->type());
  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(
      std::make_unique<common::BigintRange>(5, 10, false));
  auto root = buildReader(*ctx, rowType, *scanSpec);

  auto* structReader =
      dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(root.get());
  auto* reader = static_cast<IntegerColumnReaderTestAccessor*>(
      dynamic_cast<IntegerColumnReader*>(structReader->children()[0]));
  ASSERT_NE(reader, nullptr);

  // Sparse RowSet: every other row.
  std::vector<vector_size_t> rowVec;
  for (int i = 0; i < kRows; i += 2) {
    rowVec.push_back(i);
  }
  RowSet rows(rowVec.data(), rowVec.size());

  reader->doPrepareRead<int64_t>(0, rows, nullptr);

  Buffer buffer(*pool());
  auto encoding = createFromCustomLayout<int64_t>(
      FixedBitWidthEnc{}, data, *pool(), buffer);

  common::BigintRange filter(5, 10, false);
  dwio::common::ExtractToReader extractValues(reader);
  constexpr bool kIsDense = false;
  DecoderVisitor<
      int64_t,
      common::BigintRange,
      dwio::common::ExtractToReader,
      kIsDense>
      visitor(filter, reader, rows, extractValues);
  auto params = makeReadWithVisitorParams(visitor, rows, pool());

  dispatchCallReadWithVisitor(*encoding, visitor, params);

  // Count expected: even-indexed rows where data[i] in [5..10].
  int expected = 0;
  for (int i = 0; i < kRows; i += 2) {
    if (data[i] >= 5 && data[i] <= 10) {
      ++expected;
    }
  }
  EXPECT_EQ(reader->numValues(), expected);

  auto values = getValues<int64_t>(reader);
  for (int i = 0; i < reader->numValues(); ++i) {
    EXPECT_GE(values[i], 5);
    EXPECT_LE(values[i], 10);
  }
}

TEST_F(ReadWithVisitorTest, encodingLevelReversedBigintRangeSparse) {
  // Descends across zero over several of the batches Reversed decodes at once,
  // so the sparse rows skip within and across batches. With nulls, the visitor
  // also counts the non-null rows to skip in the nested Reversed stream.
  constexpr int kRows = 3'000;
  const auto value = [](auto row) { return int64_t{1'000} - row; };
  const EncodingLayout layout{
      EncodingType::Reversed,
      {},
      CompressionType::Uncompressed,
      {EncodingLayout{
          EncodingType::EliasFano, {}, CompressionType::Uncompressed}}};

  for (const bool nullable : {false, true}) {
    SCOPED_TRACE(fmt::format("nullable={}", nullable));
    const auto isNull = [&](auto row) { return nullable && row % 7 == 0; };

    auto input = makeRowVector({makeFlatVector<int64_t>(kRows, value)});
    auto rowType = asRowType(input->type());
    auto ctx = makeFileContext(input);
    auto scanSpec = std::make_shared<common::ScanSpec>("root");
    scanSpec->addAllChildFields(*rowType);
    scanSpec->childByName("c0")->setFilter(
        std::make_unique<common::BigintRange>(-1'500, 500, false));
    auto root = buildReader(*ctx, rowType, *scanSpec);

    auto* structReader =
        dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(
            root.get());
    auto* reader = static_cast<IntegerColumnReaderTestAccessor*>(
        dynamic_cast<IntegerColumnReader*>(structReader->children()[0]));
    ASSERT_NE(reader, nullptr);

    std::vector<vector_size_t> rowVec;
    for (int i = 0; i < kRows; i += 3) {
      rowVec.push_back(i);
    }
    RowSet rows(rowVec.data(), rowVec.size());

    reader->doPrepareRead<int64_t>(0, rows, nullptr);

    std::vector<int64_t> nonNullValues;
    Vector<bool> notNulls(pool(), kRows, true);
    for (int row = 0; row < kRows; ++row) {
      notNulls[row] = !isNull(row);
      if (!isNull(row)) {
        nonNullValues.push_back(value(row));
      }
    }
    Buffer buffer(*pool());
    const auto encoded = encodeConstantTestChunk(
        layout, nonNullValues, notNulls, nullable, buffer);
    auto encoding = EncodingFactory().create(
        *pool(), encoded, nullptr, Encoding::Options{});
    ASSERT_EQ(
        encoding->encodingType(),
        nullable ? EncodingType::Nullable : EncodingType::Reversed);

    common::BigintRange filter(-1'500, 500, false);
    dwio::common::ExtractToReader extractValues(reader);
    constexpr bool kIsDense = false;
    DecoderVisitor<
        int64_t,
        common::BigintRange,
        dwio::common::ExtractToReader,
        kIsDense>
        visitor(filter, reader, rows, extractValues);
    auto params = makeReadWithVisitorParams(visitor, rows, pool());

    dispatchCallReadWithVisitor(*encoding, visitor, params);

    std::vector<int64_t> expectedValues;
    for (const auto row : rowVec) {
      if (!isNull(row) && value(row) >= -1'500 && value(row) <= 500) {
        expectedValues.push_back(value(row));
      }
    }
    ASSERT_EQ(reader->numValues(), expectedValues.size());
    EXPECT_THAT(
        getValues<int64_t>(reader), testing::ElementsAreArray(expectedValues));
  }
}

TEST_F(
    ReadWithVisitorTest,
    encodingLevelReversedMixedReadOperationsPreservePosition) {
  constexpr uint32_t kRows = 3'000;
  const auto value = [](auto row) { return int64_t{1'000} - row; };
  std::vector<int64_t> data(kRows);
  for (uint32_t row = 0; row < kRows; ++row) {
    data[row] = value(row);
  }
  auto input = makeRowVector({makeFlatVector<int64_t>(kRows, value)});
  auto rowType = asRowType(input->type());
  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  auto root = buildReader(*ctx, rowType, *scanSpec);
  auto* structReader =
      dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(root.get());
  ASSERT_NE(structReader, nullptr);
  auto* reader = static_cast<IntegerColumnReaderTestAccessor*>(
      dynamic_cast<IntegerColumnReader*>(structReader->children()[0]));
  ASSERT_NE(reader, nullptr);

  const EncodingLayout layout{
      EncodingType::Reversed,
      {},
      CompressionType::Uncompressed,
      {EncodingLayout{
          EncodingType::EliasFano, {}, CompressionType::Uncompressed}}};
  Buffer buffer(*pool());
  auto encoding = createFromCustomLayout(layout, data, *pool(), buffer);
  ASSERT_EQ(encoding->encodingType(), EncodingType::Reversed);
  const std::vector<vector_size_t> rowNumbers{0, 1, 2};
  const RowSet rows(rowNumbers.data(), rowNumbers.size());
  const auto readFirstRows = [&]() {
    reader->doPrepareRead<int64_t>(0, rows, nullptr);
    common::AlwaysTrue filter;
    dwio::common::ExtractToReader extractValues(reader);
    DecoderVisitor<
        int64_t,
        common::AlwaysTrue,
        dwio::common::ExtractToReader,
        /*isDense=*/true>
        visitor(filter, reader, rows, extractValues);
    auto params = makeReadWithVisitorParams(visitor, rows, pool());
    dispatchCallReadWithVisitor(*encoding, visitor, params);
    ASSERT_EQ(visitor.rowIndex(), rows.size());
    ASSERT_EQ(reader->numValues(), rows.size());
    EXPECT_THAT(
        getValues<int64_t>(reader),
        testing::ElementsAreArray(data.begin(), data.begin() + rows.size()));
  };
  uint32_t position{0};
  const auto checkMaterialize = [&](uint32_t numRows) {
    SCOPED_TRACE(fmt::format("position={}, numRows={}", position, numRows));
    std::vector<int64_t> output(numRows);
    encoding->materialize(numRows, output.data());
    EXPECT_THAT(
        output,
        testing::ElementsAreArray(
            data.begin() + position, data.begin() + position + numRows));
    position += numRows;
  };

  // Leave unread rows in the visitor's first decoded batch.
  readFirstRows();
  position = static_cast<uint32_t>(rows.size());
  checkMaterialize(7);
  encoding->skip(1'010);
  position += 1'010;

  // Consume both the decoded batch's tail and rows from the nested stream.
  checkMaterialize(20);
  encoding->skip(1'100);
  position += 1'100;
  checkMaterialize(kRows - position);

  // Skip across the decoded batch's tail into the nested stream.
  encoding->reset();
  readFirstRows();
  position = static_cast<uint32_t>(rows.size());
  encoding->skip(1'050);
  position += 1'050;
  checkMaterialize(17);

  // Reset while the visitor still has unread rows in its decoded batch.
  encoding->reset();
  readFirstRows();
  encoding->reset();
  position = 0;
  checkMaterialize(kRows);
}

TEST_F(ReadWithVisitorTest, encodingLevelAlpFloatingPointRangeSparse) {
  constexpr int kRows = 120;
  constexpr double kLower = -1.25;
  constexpr double kUpper = 1.25;

  std::vector<double> data(kRows);
  for (int i = 0; i < kRows; ++i) {
    data[i] = static_cast<double>((i % 21) - 10) / 4;
  }

  auto input = makeRowVector(
      {makeFlatVector<double>(kRows, [&](auto i) { return data[i]; })});
  auto rowType = asRowType(input->type());
  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(
      std::make_unique<common::FloatingPointRange<double>>(
          kLower, false, false, kUpper, false, false, false));
  auto ownedReader = buildFloatingPointReader<double>(*ctx, rowType, *scanSpec);
  auto* reader = ownedReader.get();

  std::vector<vector_size_t> rowVec;
  for (int i = 0; i < kRows; i += 3) {
    rowVec.push_back(i);
  }
  RowSet rows(rowVec.data(), rowVec.size());

  reader->doPrepareRead(0, rows, nullptr);

  std::vector<std::optional<const EncodingLayout>> children;
  children.emplace_back(TrivialEnc{});
  const EncodingLayout alpLayout(
      EncodingType::ALP,
      {},
      CompressionType::Uncompressed,
      std::move(children));
  Buffer buffer(*pool());
  auto encoding =
      createFromCustomLayout<double>(alpLayout, data, *pool(), buffer);
  ASSERT_EQ(encoding->encodingType(), EncodingType::ALP);

  common::FloatingPointRange<double> filter(
      kLower, false, false, kUpper, false, false, false);
  dwio::common::ExtractToReader extractValues(reader);
  constexpr bool kIsDense = false;
  DecoderVisitor<
      double,
      common::FloatingPointRange<double>,
      dwio::common::ExtractToReader,
      kIsDense>
      visitor(filter, reader, rows, extractValues);
  auto params = makeReadWithVisitorParams(visitor, rows, pool());

  dispatchCallReadWithVisitor(*encoding, visitor, params);

  int expected = 0;
  for (const auto row : rowVec) {
    if (data[row] >= kLower && data[row] <= kUpper) {
      ++expected;
    }
  }
  EXPECT_EQ(reader->numValues(), expected);

  auto values = getValues<double>(reader);
  int outputIndex = 0;
  for (const auto row : rowVec) {
    if (data[row] >= kLower && data[row] <= kUpper) {
      EXPECT_DOUBLE_EQ(values[outputIndex], data[row]);
      ++outputIndex;
    }
  }
}

// ---------------------------------------------------------------------------
// 4. RLEEncoding<int64_t> + AlwaysTrue + dense
// ---------------------------------------------------------------------------
TEST_F(ReadWithVisitorTest, encodingLevelRleAlwaysTrueDense) {
  constexpr int kRows = 500;

  // Repeated-run data: 50 copies of each value [0..9].
  std::vector<int64_t> data(kRows);
  for (int i = 0; i < kRows; ++i) {
    data[i] = i / 50;
  }

  auto input = makeRowVector(
      {makeFlatVector<int64_t>(kRows, [](auto i) { return i / 50; })});
  auto rowType = asRowType(input->type());
  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(
      std::make_unique<common::AlwaysTrue>());
  auto root = buildReader(*ctx, rowType, *scanSpec);

  auto* structReader =
      dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(root.get());
  auto* reader = static_cast<IntegerColumnReaderTestAccessor*>(
      dynamic_cast<IntegerColumnReader*>(structReader->children()[0]));
  ASSERT_NE(reader, nullptr);

  std::vector<vector_size_t> rowVec(kRows);
  std::iota(rowVec.begin(), rowVec.end(), 0);
  RowSet rows(rowVec.data(), rowVec.size());

  reader->doPrepareRead<int64_t>(0, rows, nullptr);

  Buffer buffer(*pool());
  auto encoding =
      createFromCustomLayout<int64_t>(RLEEnc{}, data, *pool(), buffer);

  common::AlwaysTrue filter;
  dwio::common::ExtractToReader extractValues(reader);
  constexpr bool kIsDense = true;
  DecoderVisitor<
      int64_t,
      common::AlwaysTrue,
      dwio::common::ExtractToReader,
      kIsDense>
      visitor(filter, reader, rows, extractValues);
  auto params = makeReadWithVisitorParams(visitor, rows, pool());

  dispatchCallReadWithVisitor(*encoding, visitor, params);

  EXPECT_EQ(reader->numValues(), kRows);
  auto values = getValues<int64_t>(reader);
  for (int i = 0; i < kRows; ++i) {
    EXPECT_EQ(values[i], i / 50) << "row " << i;
  }
}

// ---------------------------------------------------------------------------
// 5. TrivialEncoding
// 5. TrivialEncoding<int64_t> + AlwaysTrue + dense + SLOW PATH
//    hasBulkPath=false forces readWithVisitorSlow regardless of CPU features.
// ---------------------------------------------------------------------------
TEST_F(ReadWithVisitorTest, encodingLevelTrivialAlwaysTrueDenseSlowPath) {
  constexpr int kRows = 500;

  std::vector<int64_t> data(kRows);
  std::iota(data.begin(), data.end(), 0);

  auto input = makeRowVector({makeFlatIdentityVector<int64_t>(kRows)});
  auto rowType = asRowType(input->type());
  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(
      std::make_unique<common::AlwaysTrue>());
  auto root = buildReader(*ctx, rowType, *scanSpec);

  auto* structReader =
      dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(root.get());
  auto* reader = static_cast<IntegerColumnReaderTestAccessor*>(
      dynamic_cast<IntegerColumnReader*>(structReader->children()[0]));
  ASSERT_NE(reader, nullptr);

  std::vector<vector_size_t> rowVec(kRows);
  std::iota(rowVec.begin(), rowVec.end(), 0);
  RowSet rows(rowVec.data(), rowVec.size());

  reader->doPrepareRead<int64_t>(0, rows, nullptr);

  Buffer buffer(*pool());
  auto encoding =
      createFromCustomLayout<int64_t>(TrivialEnc{}, data, *pool(), buffer);

  common::AlwaysTrue filter;
  dwio::common::ExtractToReader extractValues(reader);
  constexpr bool kIsDense = true;
  constexpr bool kHasBulkPath = false;
  velox::dwio::common::ColumnVisitor<
      int64_t,
      common::AlwaysTrue,
      dwio::common::ExtractToReader,
      kIsDense,
      kHasBulkPath>
      visitor(filter, reader, rows, extractValues);
  auto params = makeReadWithVisitorParams(visitor, rows, pool());

  dispatchCallReadWithVisitor(*encoding, visitor, params);

  EXPECT_EQ(reader->numValues(), kRows);
  auto values = getValues<int64_t>(reader);
  for (int i = 0; i < kRows; ++i) {
    EXPECT_EQ(values[i], i);
  }
}

// ---------------------------------------------------------------------------
// 6. RLEEncoding<int64_t> + AlwaysTrue + dense + SLOW PATH
// ---------------------------------------------------------------------------
TEST_F(ReadWithVisitorTest, encodingLevelRleAlwaysTrueDenseSlowPath) {
  constexpr int kRows = 500;

  std::vector<int64_t> data(kRows);
  for (int i = 0; i < kRows; ++i) {
    data[i] = i / 50;
  }

  auto input = makeRowVector(
      {makeFlatVector<int64_t>(kRows, [](auto i) { return i / 50; })});
  auto rowType = asRowType(input->type());
  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(
      std::make_unique<common::AlwaysTrue>());
  auto root = buildReader(*ctx, rowType, *scanSpec);

  auto* structReader =
      dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(root.get());
  auto* reader = static_cast<IntegerColumnReaderTestAccessor*>(
      dynamic_cast<IntegerColumnReader*>(structReader->children()[0]));
  ASSERT_NE(reader, nullptr);

  std::vector<vector_size_t> rowVec(kRows);
  std::iota(rowVec.begin(), rowVec.end(), 0);
  RowSet rows(rowVec.data(), rowVec.size());

  reader->doPrepareRead<int64_t>(0, rows, nullptr);

  Buffer buffer(*pool());
  auto encoding =
      createFromCustomLayout<int64_t>(RLEEnc{}, data, *pool(), buffer);

  common::AlwaysTrue filter;
  dwio::common::ExtractToReader extractValues(reader);
  constexpr bool kIsDense = true;
  constexpr bool kHasBulkPath = false;
  velox::dwio::common::ColumnVisitor<
      int64_t,
      common::AlwaysTrue,
      dwio::common::ExtractToReader,
      kIsDense,
      kHasBulkPath>
      visitor(filter, reader, rows, extractValues);
  auto params = makeReadWithVisitorParams(visitor, rows, pool());

  dispatchCallReadWithVisitor(*encoding, visitor, params);

  EXPECT_EQ(reader->numValues(), kRows);
  auto values = getValues<int64_t>(reader);
  for (int i = 0; i < kRows; ++i) {
    EXPECT_EQ(values[i], i / 50) << "row " << i;
  }
}

// ---------------------------------------------------------------------------
// 7. MainlyConstantEncoding<int64_t> + AlwaysTrue + dense (FAST path)
// ---------------------------------------------------------------------------
TEST_F(ReadWithVisitorTest, encodingLevelMainlyConstantAlwaysTrueDense) {
  constexpr int kRows = 500;

  std::vector<int64_t> data(kRows, 42);
  data[100] = 7;
  data[200] = 13;
  data[300] = 19;
  data[400] = 23;
  data[450] = 29;

  auto input = makeRowVector({makeFlatVector<int64_t>(data)});
  auto rowType = asRowType(input->type());
  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(
      std::make_unique<common::AlwaysTrue>());
  auto root = buildReader(*ctx, rowType, *scanSpec);

  auto* structReader =
      dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(root.get());
  auto* reader = static_cast<IntegerColumnReaderTestAccessor*>(
      dynamic_cast<IntegerColumnReader*>(structReader->children()[0]));
  ASSERT_NE(reader, nullptr);

  std::vector<vector_size_t> rowVec(kRows);
  std::iota(rowVec.begin(), rowVec.end(), 0);
  RowSet rows(rowVec.data(), rowVec.size());

  reader->doPrepareRead<int64_t>(0, rows, nullptr);

  Buffer buffer(*pool());
  auto encoding = createFromCustomLayout<int64_t>(
      MainlyConstantEnc{}, data, *pool(), buffer);

  common::AlwaysTrue filter;
  dwio::common::ExtractToReader extractValues(reader);
  constexpr bool kIsDense = true;
  DecoderVisitor<
      int64_t,
      common::AlwaysTrue,
      dwio::common::ExtractToReader,
      kIsDense>
      visitor(filter, reader, rows, extractValues);
  auto params = makeReadWithVisitorParams(visitor, rows, pool());

  dispatchCallReadWithVisitor(*encoding, visitor, params);

  EXPECT_EQ(reader->numValues(), kRows);
  auto values = getValues<int64_t>(reader);
  for (int i = 0; i < kRows; ++i) {
    EXPECT_EQ(values[i], data[i]) << "row " << i;
  }
}

// ---------------------------------------------------------------------------
// 8. MainlyConstantEncoding
// 8. MainlyConstantEncoding<int64_t> + AlwaysTrue + dense + SLOW PATH
// ---------------------------------------------------------------------------
TEST_F(
    ReadWithVisitorTest,
    encodingLevelMainlyConstantAlwaysTrueDenseSlowPath) {
  constexpr int kRows = 500;

  std::vector<int64_t> data(kRows, 42);
  data[100] = 7;
  data[200] = 13;
  data[300] = 19;
  data[400] = 23;
  data[450] = 29;

  auto input = makeRowVector({makeFlatVector<int64_t>(data)});
  auto rowType = asRowType(input->type());
  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(
      std::make_unique<common::AlwaysTrue>());
  auto root = buildReader(*ctx, rowType, *scanSpec);

  auto* structReader =
      dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(root.get());
  auto* reader = static_cast<IntegerColumnReaderTestAccessor*>(
      dynamic_cast<IntegerColumnReader*>(structReader->children()[0]));
  ASSERT_NE(reader, nullptr);

  std::vector<vector_size_t> rowVec(kRows);
  std::iota(rowVec.begin(), rowVec.end(), 0);
  RowSet rows(rowVec.data(), rowVec.size());

  reader->doPrepareRead<int64_t>(0, rows, nullptr);

  Buffer buffer(*pool());
  auto encoding = createFromCustomLayout<int64_t>(
      MainlyConstantEnc{}, data, *pool(), buffer);

  common::AlwaysTrue filter;
  dwio::common::ExtractToReader extractValues(reader);
  constexpr bool kIsDense = true;
  constexpr bool kHasBulkPath = false;
  velox::dwio::common::ColumnVisitor<
      int64_t,
      common::AlwaysTrue,
      dwio::common::ExtractToReader,
      kIsDense,
      kHasBulkPath>
      visitor(filter, reader, rows, extractValues);
  auto params = makeReadWithVisitorParams(visitor, rows, pool());

  dispatchCallReadWithVisitor(*encoding, visitor, params);

  EXPECT_EQ(reader->numValues(), kRows);
  auto values = getValues<int64_t>(reader);
  for (int i = 0; i < kRows; ++i) {
    EXPECT_EQ(values[i], data[i]) << "row " << i;
  }
}

// ---------------------------------------------------------------------------
// 9. DictionaryEncoding
// 9. DictionaryEncoding<int64_t> + AlwaysTrue + dense
//    Dictionary always uses slow path (no bulkScan).
// ---------------------------------------------------------------------------
TEST_F(ReadWithVisitorTest, encodingLevelDictionaryAlwaysTrueDense) {
  constexpr int kRows = 500;

  std::vector<int64_t> data(kRows);
  for (int i = 0; i < kRows; ++i) {
    data[i] = (i % 5) * 10;
  }

  auto input = makeRowVector(
      {makeFlatVector<int64_t>(kRows, [](auto i) { return (i % 5) * 10; })});
  auto rowType = asRowType(input->type());
  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(
      std::make_unique<common::AlwaysTrue>());
  auto root = buildReader(*ctx, rowType, *scanSpec);

  auto* structReader =
      dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(root.get());
  auto* reader = static_cast<IntegerColumnReaderTestAccessor*>(
      dynamic_cast<IntegerColumnReader*>(structReader->children()[0]));
  ASSERT_NE(reader, nullptr);

  std::vector<vector_size_t> rowVec(kRows);
  std::iota(rowVec.begin(), rowVec.end(), 0);
  RowSet rows(rowVec.data(), rowVec.size());

  reader->doPrepareRead<int64_t>(0, rows, nullptr);

  Buffer buffer(*pool());
  auto encoding =
      createFromCustomLayout<int64_t>(DictionaryEnc{}, data, *pool(), buffer);

  common::AlwaysTrue filter;
  dwio::common::ExtractToReader extractValues(reader);
  constexpr bool kIsDense = true;
  DecoderVisitor<
      int64_t,
      common::AlwaysTrue,
      dwio::common::ExtractToReader,
      kIsDense>
      visitor(filter, reader, rows, extractValues);
  auto params = makeReadWithVisitorParams(visitor, rows, pool());

  dispatchCallReadWithVisitor(*encoding, visitor, params);

  EXPECT_EQ(reader->numValues(), kRows);
  auto values = getValues<int64_t>(reader);
  for (int i = 0; i < kRows; ++i) {
    EXPECT_EQ(values[i], (i % 5) * 10) << "row " << i;
  }
}

TEST_F(ReadWithVisitorTest, encodingLevelDictionaryAwareDense) {
  testDictionaryAwareIntegerReads<int64_t, /*kIsDense=*/true>(
      /*rowStep=*/1,
      [](vector_size_t /*row*/) { return false; },
      TrivialEnc{},
      /*dictionaryAwareReads=*/true,
      /*scanFastPath=*/false);
}

TEST_F(ReadWithVisitorTest, encodingLevelSharedDictionaryAlwaysTrueDense) {
  const std::vector<int32_t> alphabet{10, 20, 30, 40};
  const std::vector<uint32_t> indices{2, 0, 3, 1, 2};
  const std::vector<int32_t> expected{30, 10, 40, 20, 30};
  const auto kRows = static_cast<int>(indices.size());

  auto input = makeRowVector({makeFlatVector<int32_t>(
      kRows, [&](auto row) { return expected[row]; })});
  auto rowType = asRowType(input->type());
  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(
      std::make_unique<common::AlwaysTrue>());
  auto root = buildReader(*ctx, rowType, *scanSpec);

  auto* structReader =
      dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(root.get());
  auto* reader = static_cast<IntegerColumnReaderTestAccessor*>(
      dynamic_cast<IntegerColumnReader*>(structReader->children()[0]));
  ASSERT_NE(reader, nullptr);

  std::vector<vector_size_t> rowVec(kRows);
  std::iota(rowVec.begin(), rowVec.end(), 0);
  RowSet rows(rowVec.data(), rowVec.size());

  reader->doPrepareRead<int32_t>(0, rows, nullptr);

  Buffer buffer(*pool());
  // Every row is in the dictionary, so the encoding stores none of the values.
  const std::vector<int32_t> values(indices.size());
  const ManualEncodingSelectionPolicyFactory factory{
      {{EncodingType::FixedBitWidth, 1.0}}, std::nullopt};
  const auto encoded = SharedDictionaryEncoding<int32_t>::encode(
      velox::checkedPointerCast<EncodingSelectionPolicy<int32_t>>(
          factory.createPolicy(DataType::Int32)),
      SharedDictionaryEncodingInput{.indices = indices},
      values,
      buffer);
  Encoding::Options options;
  options.sharedDictionaryAlphabet =
      test::createSharedDictionaryAlphabet<int32_t>(
          alphabet, /*candidateEncodings=*/{}, pool());
  SharedDictionaryEncoding<int32_t> encoding{
      *pool(), encoded, [](uint32_t) { return nullptr; }, options};

  common::AlwaysTrue filter;
  dwio::common::ExtractToReader extractValues(reader);
  constexpr bool kIsDense = true;
  DecoderVisitor<
      int32_t,
      common::AlwaysTrue,
      dwio::common::ExtractToReader,
      kIsDense>
      visitor(filter, reader, rows, extractValues);
  auto params = makeReadWithVisitorParams(visitor, rows, pool());

  callReadWithVisitor(encoding, visitor, params);

  EXPECT_EQ(reader->numValues(), kRows);
  EXPECT_EQ(getValues<int32_t>(reader), expected);
}

// Rows interleave dictionary values with exceptions, values the dictionary
// lacks, on the dense and the sparse filtered paths.
TEST_F(ReadWithVisitorTest, encodingLevelSharedDictionaryExceptions) {
  const std::vector<int32_t> alphabet{10, 20, 30, 40};
  std::vector<int32_t> data;
  data.reserve(50);
  std::vector<uint32_t> indices;
  std::array<bool, 50> inDictionary{};
  for (int32_t i = 0; i < 50; ++i) {
    inDictionary[i] = i % 4 != 1;
    if (inDictionary[i]) {
      indices.push_back(i % 4);
    }
    data.push_back(inDictionary[i] ? alphabet[i % 4] : 100 + i);
  }
  const auto kRows = static_cast<int>(data.size());

  for (const bool dense : {true, false}) {
    SCOPED_TRACE(fmt::format("dense={}", dense));
    auto input = makeRowVector({makeFlatVector<int32_t>(data)});
    auto rowType = asRowType(input->type());
    auto ctx = makeFileContext(input);
    auto scanSpec = std::make_shared<common::ScanSpec>("root");
    scanSpec->addAllChildFields(*rowType);
    scanSpec->childByName("c0")->setFilter(
        std::make_unique<common::AlwaysTrue>());
    auto root = buildReader(*ctx, rowType, *scanSpec);
    auto* structReader =
        dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(
            root.get());
    auto* reader = static_cast<IntegerColumnReaderTestAccessor*>(
        dynamic_cast<IntegerColumnReader*>(structReader->children()[0]));
    ASSERT_NE(reader, nullptr);

    std::vector<vector_size_t> rowVec;
    for (int row = 0; row < kRows; row += dense ? 1 : 3) {
      rowVec.push_back(row);
    }
    RowSet rows(rowVec.data(), rowVec.size());
    reader->doPrepareRead<int32_t>(0, rows, nullptr);

    Buffer buffer(*pool());
    const ManualEncodingSelectionPolicyFactory factory{
        {{EncodingType::FixedBitWidth, 1.0}}, std::nullopt};
    const auto encoded = SharedDictionaryEncoding<int32_t>::encode(
        velox::checkedPointerCast<EncodingSelectionPolicy<int32_t>>(
            factory.createPolicy(DataType::Int32)),
        SharedDictionaryEncodingInput{
            .indices = indices, .inDictionary = inDictionary},
        data,
        buffer);
    Encoding::Options options;
    options.sharedDictionaryAlphabet =
        test::createSharedDictionaryAlphabet<int32_t>(
            alphabet, /*candidateEncodings=*/{}, pool());
    SharedDictionaryEncoding<int32_t> encoding{
        *pool(), encoded, [](uint32_t) { return nullptr; }, options};

    dwio::common::ExtractToReader extractValues(reader);
    std::vector<int32_t> expected;
    if (dense) {
      common::AlwaysTrue filter;
      DecoderVisitor<
          int32_t,
          common::AlwaysTrue,
          dwio::common::ExtractToReader,
          /*kIsDense=*/true>
          visitor(filter, reader, rows, extractValues);
      auto params = makeReadWithVisitorParams(visitor, rows, pool());
      callReadWithVisitor(encoding, visitor, params);
      expected = data;
    } else {
      // Keeps the exceptions and drops the dictionary values.
      common::BigintRange filter(100, 200, false);
      DecoderVisitor<
          int32_t,
          common::BigintRange,
          dwio::common::ExtractToReader,
          /*kIsDense=*/false>
          visitor(filter, reader, rows, extractValues);
      auto params = makeReadWithVisitorParams(visitor, rows, pool());
      callReadWithVisitor(encoding, visitor, params);
      for (const auto row : rowVec) {
        if (data[row] >= 100) {
          expected.push_back(data[row]);
        }
      }
    }
    EXPECT_EQ(reader->numValues(), expected.size());
    EXPECT_EQ(getValues<int32_t>(reader), expected);
  }
}

// A corrupt index outside the alphabet fails instead of reading past it.
TEST_F(ReadWithVisitorTest, encodingLevelSharedDictionaryIndexOutsideAlphabet) {
  const std::vector<int32_t> alphabet{10, 20};
  const std::vector<int32_t> data{10, 20, 10};
  auto input = makeRowVector({makeFlatVector<int32_t>(data)});
  auto rowType = asRowType(input->type());
  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(
      std::make_unique<common::AlwaysTrue>());
  auto root = buildReader(*ctx, rowType, *scanSpec);
  auto* structReader =
      dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(root.get());
  auto* reader = static_cast<IntegerColumnReaderTestAccessor*>(
      dynamic_cast<IntegerColumnReader*>(structReader->children()[0]));
  ASSERT_NE(reader, nullptr);

  std::vector<vector_size_t> rowVec{0, 1, 2};
  RowSet rows(rowVec.data(), rowVec.size());
  reader->doPrepareRead<int32_t>(0, rows, nullptr);

  Buffer buffer(*pool());
  const std::vector<uint32_t> indices{0, 2, 1};
  // Every row is in the dictionary, so the encoding stores none of the values.
  const std::vector<int32_t> values(indices.size());
  const ManualEncodingSelectionPolicyFactory factory{
      {{EncodingType::FixedBitWidth, 1.0}}, std::nullopt};
  const auto encoded = SharedDictionaryEncoding<int32_t>::encode(
      velox::checkedPointerCast<EncodingSelectionPolicy<int32_t>>(
          factory.createPolicy(DataType::Int32)),
      SharedDictionaryEncodingInput{.indices = indices},
      values,
      buffer);
  Encoding::Options options;
  options.sharedDictionaryAlphabet =
      test::createSharedDictionaryAlphabet<int32_t>(
          alphabet, /*candidateEncodings=*/{}, pool());
  SharedDictionaryEncoding<int32_t> encoding{
      *pool(), encoded, [](uint32_t) { return nullptr; }, options};

  dwio::common::ExtractToReader extractValues(reader);
  common::AlwaysTrue filter;
  DecoderVisitor<
      int32_t,
      common::AlwaysTrue,
      dwio::common::ExtractToReader,
      /*kIsDense=*/true>
      visitor(filter, reader, rows, extractValues);
  auto params = makeReadWithVisitorParams(visitor, rows, pool());
  NIMBLE_ASSERT_FILE_THROW(
      callReadWithVisitor(encoding, visitor, params),
      "Shared dictionary index exceeds alphabet size.");
}

// ---------------------------------------------------------------------------
// 10. DictionaryEncoding<int64_t> + BigintRange + sparse
// ---------------------------------------------------------------------------
TEST_F(ReadWithVisitorTest, encodingLevelDictionaryBigintRangeSparse) {
  constexpr int kRows = 500;

  std::vector<int64_t> data(kRows);
  for (int i = 0; i < kRows; ++i) {
    data[i] = (i % 5) * 10;
  }

  auto input = makeRowVector(
      {makeFlatVector<int64_t>(kRows, [](auto i) { return (i % 5) * 10; })});
  auto rowType = asRowType(input->type());
  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(
      std::make_unique<common::BigintRange>(15, 35, false));
  auto root = buildReader(*ctx, rowType, *scanSpec);

  auto* structReader =
      dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(root.get());
  auto* reader = static_cast<IntegerColumnReaderTestAccessor*>(
      dynamic_cast<IntegerColumnReader*>(structReader->children()[0]));
  ASSERT_NE(reader, nullptr);

  std::vector<vector_size_t> rowVec;
  for (int i = 0; i < kRows; i += 2) {
    rowVec.push_back(i);
  }
  RowSet rows(rowVec.data(), rowVec.size());

  reader->doPrepareRead<int64_t>(0, rows, nullptr);

  Buffer buffer(*pool());
  auto encoding =
      createFromCustomLayout<int64_t>(DictionaryEnc{}, data, *pool(), buffer);

  common::BigintRange filter(15, 35, false);
  dwio::common::ExtractToReader extractValues(reader);
  constexpr bool kIsDense = false;
  DecoderVisitor<
      int64_t,
      common::BigintRange,
      dwio::common::ExtractToReader,
      kIsDense>
      visitor(filter, reader, rows, extractValues);
  auto params = makeReadWithVisitorParams(visitor, rows, pool());

  dispatchCallReadWithVisitor(*encoding, visitor, params);

  int expected = 0;
  for (int i = 0; i < kRows; i += 2) {
    if (data[i] >= 15 && data[i] <= 35) {
      ++expected;
    }
  }
  EXPECT_EQ(reader->numValues(), expected);

  auto values = getValues<int64_t>(reader);
  for (int i = 0; i < reader->numValues(); ++i) {
    EXPECT_GE(values[i], 15);
    EXPECT_LE(values[i], 35);
  }
}

TEST_F(ReadWithVisitorTest, dictionaryAwareReadsReal) {
  testDictionaryAwareFloatingPointCases<float>();
}

TEST_F(ReadWithVisitorTest, dictionaryAwareReadsDouble) {
  testDictionaryAwareFloatingPointCases<double>();
}

// A dictionary-aware SMALLINT read must reject an index past the dictionary
// when the index decoder hands over one index at a time. Varint indices reach
// FusedDictionaryIndicesHook::addValue(), and the visitor's process() takes a
// SMALLINT index as uint16_t, so index 65'537 would wrap to the in-range 1.
TEST_F(ReadWithVisitorTest, dictionaryAwareReadsSmallintIndexOutOfRangeThrows) {
  const std::vector<int16_t> alphabet{10, 20, 30};
  const std::vector<uint32_t> indices{0, 65'537, 2};
  const auto numRows = static_cast<vector_size_t>(indices.size());

  auto input = makeRowVector(
      {makeFlatVector<int16_t>(numRows, [](auto row) { return row; })});
  auto rowType = asRowType(input->type());
  auto context = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  auto root = buildReader(*context, rowType, *scanSpec);
  auto* structReader =
      dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(root.get());
  auto* reader = static_cast<IntegerColumnReaderTestAccessor*>(
      dynamic_cast<IntegerColumnReader*>(structReader->children()[0]));
  ASSERT_NE(reader, nullptr);

  // The bulk paths load a full SIMD batch of row numbers, so the row set
  // needs padding past its last row.
  std::vector<vector_size_t> rowNumbers(numRows + xsimd::batch<int32_t>::size);
  std::iota(rowNumbers.begin(), rowNumbers.end(), 0);
  const RowSet rows(rowNumbers.data(), numRows);
  reader->doPrepareRead<int16_t>(0, rows, nullptr);

  // DictionaryEncoding::encode() derives the indices from the values, so
  // assemble the chunk from its parts: the prefix, the alphabet size, the
  // alphabet and the indices.
  const auto nestedPolicy =
      [](DataType type) -> std::unique_ptr<EncodingSelectionPolicyBase> {
    UNIQUE_PTR_FACTORY(type, TrivialNestedPolicy);
  };
  Buffer alphabetBuffer{*pool()};
  const auto serializedAlphabet = EncodingFactory::encode<int16_t>(
      std::make_unique<ReplayedEncodingSelectionPolicy<int16_t>>(
          TrivialEnc{}, CompressionOptions{}, nestedPolicy),
      std::span<const int16_t>(alphabet),
      alphabetBuffer);
  Buffer indicesBuffer{*pool()};
  const auto serializedIndices = EncodingFactory::encode<uint32_t>(
      std::make_unique<ReplayedEncodingSelectionPolicy<uint32_t>>(
          VarintEnc{}, CompressionOptions{}, nestedPolicy),
      std::span<const uint32_t>(indices),
      indicesBuffer);
  const uint32_t encodingSize = Encoding::kPrefixSize + sizeof(uint32_t) +
      serializedAlphabet.size() + serializedIndices.size();
  Buffer buffer{*pool()};
  char* reserved = buffer.reserve(encodingSize);
  char* pos = reserved;
  encoding::writeChar(static_cast<char>(EncodingType::Dictionary), pos);
  encoding::writeChar(static_cast<char>(TypeTraits<int16_t>::dataType), pos);
  encoding::writeUint32(numRows, pos);
  encoding::writeUint32(serializedAlphabet.size(), pos);
  encoding::writeBytes(serializedAlphabet, pos);
  encoding::writeBytes(serializedIndices, pos);
  auto encoding = decodeEncoding({reserved, encodingSize}, *pool());

  common::AlwaysTrue filter;
  constexpr bool kIsDense = true;
  DecoderVisitor<
      int16_t,
      common::AlwaysTrue,
      dwio::common::ExtractToReader,
      kIsDense>
      visitor(filter, reader, rows, dwio::common::ExtractToReader(reader));
  auto params = makeReadWithVisitorParams(visitor, rows, pool());
  params.dictionaryAwareReads = true;
  NIMBLE_ASSERT_FILE_THROW(
      dispatchCallReadWithVisitor(*encoding, visitor, params),
      "Dictionary index must be less than the dictionary size");
}

TEST_F(ReadWithVisitorTest, encodingLevelDictionaryIntegerRangeSparseNullable) {
  for (const auto nullPeriod : {2, 17}) {
    SCOPED_TRACE(fmt::format("nullPeriod={}", nullPeriod));
    const auto isNullAt = nullEvery(nullPeriod);
    {
      SCOPED_TRACE("SMALLINT");
      testDictionaryAwareIntegerReads<int16_t, /*kIsDense=*/false>(
          /*rowStep=*/3,
          isNullAt,
          TrivialEnc{},
          /*dictionaryAwareReads=*/true,
          /*scanFastPath=*/false);
    }
    {
      SCOPED_TRACE("INTEGER");
      testDictionaryAwareIntegerReads<int32_t, /*kIsDense=*/false>(
          /*rowStep=*/3,
          isNullAt,
          TrivialEnc{},
          /*dictionaryAwareReads=*/true,
          /*scanFastPath=*/false);
    }
    {
      SCOPED_TRACE("BIGINT");
      testDictionaryAwareIntegerReads<int64_t, /*kIsDense=*/false>(
          /*rowStep=*/3,
          isNullAt,
          TrivialEnc{},
          /*dictionaryAwareReads=*/true,
          /*scanFastPath=*/false);
    }
  }
}

// A filter-only read without a filter produces neither rows nor values. The
// scan spec keeps a filter so the reader reports output rows, not input rows.
TEST_F(ReadWithVisitorTest, encodingLevelDictionaryAlwaysTrueDropValuesSparse) {
  constexpr vector_size_t kRows{257};
  const auto valueAt = [](vector_size_t row) {
    return static_cast<int64_t>((row % 20) * 10);
  };
  auto input = makeRowVector({makeFlatVector<int64_t>(kRows, valueAt)});
  auto rowType = asRowType(input->type());
  auto context = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  auto* valueSpec = scanSpec->childByName("c0");
  valueSpec->setFilter(
      std::make_unique<common::BigintRange>(50, 100, /*nullAllowed=*/false));
  valueSpec->setProjectOut(false);
  auto root = buildReader(*context, rowType, *scanSpec);
  auto* structReader =
      dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(root.get());
  auto* reader = static_cast<IntegerColumnReaderTestAccessor*>(
      dynamic_cast<IntegerColumnReader*>(structReader->children()[0]));
  ASSERT_NE(reader, nullptr);

  std::vector<vector_size_t> rowNumbers;
  for (vector_size_t row = 0; row < kRows; row += 3) {
    rowNumbers.push_back(row);
  }
  const RowSet rows(rowNumbers.data(), rowNumbers.size());
  for (const auto nullPeriod : {2, 17}) {
    SCOPED_TRACE(fmt::format("nullPeriod={}", nullPeriod));
    const auto isNullAt = nullEvery(nullPeriod);
    auto nulls = allocateNulls(kRows, pool(), bits::kNotNull);
    std::vector<int64_t> nonNullValues;
    for (vector_size_t row = 0; row < kRows; ++row) {
      if (isNullAt(row)) {
        bits::setNull(nulls->asMutable<uint64_t>(), row);
      } else {
        nonNullValues.push_back(valueAt(row));
      }
    }
    Buffer buffer(*pool());
    auto encoding = createFromCustomLayout<int64_t>(
        DictionaryEnc{}, nonNullValues, *pool(), buffer);
    for (const bool dictionaryAwareReads : {false, true}) {
      SCOPED_TRACE(
          fmt::format("dictionaryAwareReads={}", dictionaryAwareReads));
      encoding->reset();
      reader->doPrepareRead<int64_t>(0, rows, nulls->as<uint64_t>());
      common::AlwaysTrue noFilter;
      DecoderVisitor<
          int64_t,
          common::AlwaysTrue,
          dwio::common::DropValues,
          /*isDense=*/false>
          visitor(noFilter, reader, rows, dwio::common::DropValues{});
      auto params = makeReadWithVisitorParams(visitor, rows, pool());
      params.dictionaryAwareReads = dictionaryAwareReads;

      dispatchCallReadWithVisitor(*encoding, visitor, params);

      EXPECT_EQ(visitor.rowIndex(), rows.size());
      EXPECT_TRUE(reader->outputRows().empty());
      EXPECT_EQ(reader->numValues(), 0);
    }
  }
}

// IS NULL rejects every dictionary value, so only merged nulls reach output.
TEST_F(ReadWithVisitorTest, encodingLevelDictionaryIsNullSparse) {
  constexpr vector_size_t kRows{257};
  const auto valueAt = [](vector_size_t row) {
    return static_cast<int64_t>((row % 20) * 10);
  };
  auto input = makeRowVector({makeFlatVector<int64_t>(kRows, valueAt)});
  auto rowType = asRowType(input->type());
  auto context = makeFileContext(input);
  std::vector<vector_size_t> rowNumbers;
  for (vector_size_t row = 0; row < kRows; row += 3) {
    rowNumbers.push_back(row);
  }
  const RowSet rows(rowNumbers.data(), rowNumbers.size());

  for (const auto nullPeriod : {2, 17}) {
    SCOPED_TRACE(fmt::format("nullPeriod={}", nullPeriod));
    const auto isNullAt = nullEvery(nullPeriod);
    auto nulls = allocateNulls(kRows, pool(), bits::kNotNull);
    std::vector<int64_t> nonNullValues;
    for (vector_size_t row = 0; row < kRows; ++row) {
      if (isNullAt(row)) {
        bits::setNull(nulls->asMutable<uint64_t>(), row);
      } else {
        nonNullValues.push_back(valueAt(row));
      }
    }
    std::vector<vector_size_t> expectedRows;
    for (const auto row : rowNumbers) {
      if (isNullAt(row)) {
        expectedRows.push_back(row);
      }
    }

    for (const bool filterOnly : {false, true}) {
      SCOPED_TRACE(fmt::format("filterOnly={}", filterOnly));
      auto scanSpec = std::make_shared<common::ScanSpec>("root");
      scanSpec->addAllChildFields(*rowType);
      auto* valueSpec = scanSpec->childByName("c0");
      valueSpec->setFilter(std::make_unique<common::IsNull>());
      valueSpec->setProjectOut(!filterOnly);
      auto root = buildReader(*context, rowType, *scanSpec);

      auto* structReader =
          dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(
              root.get());
      auto* reader = static_cast<IntegerColumnReaderTestAccessor*>(
          dynamic_cast<IntegerColumnReader*>(structReader->children()[0]));
      ASSERT_NE(reader, nullptr);
      reader->doPrepareRead<int64_t>(0, rows, nulls->as<uint64_t>());

      Buffer buffer(*pool());
      auto encoding = createFromCustomLayout<int64_t>(
          DictionaryEnc{}, nonNullValues, *pool(), buffer);
      common::IsNull filter;
      const auto read = [&](auto extractValues) {
        DecoderVisitor<
            int64_t,
            common::IsNull,
            decltype(extractValues),
            /*isDense=*/false>
            visitor(filter, reader, rows, extractValues);
        auto params = makeReadWithVisitorParams(visitor, rows, pool());
        params.dictionaryAwareReads = true;
        dispatchCallReadWithVisitor(*encoding, visitor, params);
        EXPECT_EQ(visitor.rowIndex(), rows.size());
      };
      if (filterOnly) {
        read(dwio::common::DropValues{});
      } else {
        read(dwio::common::ExtractToReader(reader));
      }

      const std::vector<vector_size_t> actualRows(
          reader->outputRows().begin(), reader->outputRows().end());
      EXPECT_EQ(actualRows, expectedRows);

      // IsNull keeps nulls and the read has nulls, so it takes the regular
      // read. Filter-only, that leaves numValues to ChunkedDecoder.
      if (!filterOnly) {
        EXPECT_EQ(reader->numValues(), expectedRows.size());
        const auto& resultNulls = reader->resultNullsForTest();
        ASSERT_NE(resultNulls, nullptr);
        for (size_t index = 0; index < expectedRows.size(); ++index) {
          EXPECT_TRUE(bits::isBitNull(resultNulls->as<uint64_t>(), index));
        }
      }
    }
  }
}

TEST_F(ReadWithVisitorTest, encodingLevelDictionaryTrailingNullsAfterValues) {
  for (const bool alternating : {false, true}) {
    SCOPED_TRACE(fmt::format("alternating={}", alternating));
    constexpr vector_size_t kRows{257};
    constexpr vector_size_t kFirstNull{224};
    const auto valueAt = [](vector_size_t row) {
      return static_cast<int64_t>((row * 9'973) % 1'000);
    };
    auto input = makeRowVector({makeFlatVector<int64_t>(kRows, valueAt)});
    auto rowType = asRowType(input->type());
    auto context = makeFileContext(input);
    auto scanSpec = std::make_shared<common::ScanSpec>("root");
    scanSpec->addAllChildFields(*rowType);
    auto root = buildReader(*context, rowType, *scanSpec);

    auto* structReader =
        dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(
            root.get());
    auto* reader = static_cast<IntegerColumnReaderTestAccessor*>(
        dynamic_cast<IntegerColumnReader*>(structReader->children()[0]));
    ASSERT_NE(reader, nullptr);

    std::vector<vector_size_t> rowNumbers(kRows);
    std::iota(rowNumbers.begin(), rowNumbers.end(), 0);
    RowSet rows(rowNumbers.data(), rowNumbers.size());
    auto nulls = allocateNulls(kRows, pool(), bits::kNotNull);
    const auto isNullAt = [&](vector_size_t row) {
      return row >= kFirstNull || (alternating && row % 2 == 0);
    };
    for (vector_size_t row = 0; row < kRows; ++row) {
      if (isNullAt(row)) {
        bits::setNull(nulls->asMutable<uint64_t>(), row);
      }
    }
    reader->doPrepareRead<int64_t>(0, rows, nulls->as<uint64_t>());

    std::vector<int64_t> nonNullValues;
    nonNullValues.reserve(kFirstNull);
    for (vector_size_t row = 0; row < kFirstNull; ++row) {
      if (!isNullAt(row)) {
        nonNullValues.push_back(valueAt(row));
      }
    }
    Buffer buffer(*pool());
    auto encoding = createFromCustomLayout<int64_t>(
        DictionaryEnc{}, nonNullValues, *pool(), buffer);
    common::AlwaysTrue filter;
    dwio::common::ExtractToReader extractValues(reader);
    DecoderVisitor<
        int64_t,
        common::AlwaysTrue,
        dwio::common::ExtractToReader,
        /*isDense=*/true>
        visitor(filter, reader, rows, extractValues);
    auto params = makeReadWithVisitorParams(visitor, rows, pool());
    params.dictionaryAwareReads = true;

    dispatchCallReadWithVisitor(*encoding, visitor, params);

    EXPECT_EQ(visitor.rowIndex(), kRows);
    ASSERT_EQ(reader->numValues(), kRows);
    const auto values = getValues<int64_t>(reader);
    const auto& resultNulls = reader->resultNullsForTest();
    ASSERT_NE(resultNulls, nullptr);
    for (vector_size_t row = 0; row < kRows; ++row) {
      const bool isNull = bits::isBitNull(resultNulls->as<uint64_t>(), row);
      EXPECT_EQ(isNull, isNullAt(row));
      if (!isNull) {
        EXPECT_EQ(values[row], valueAt(row));
      }
    }
  }
}

TEST_F(
    ReadWithVisitorTest,
    encodingLevelDictionaryTrailingNullsAfterValuesFiltered) {
  for (const bool alternating : {false, true}) {
    SCOPED_TRACE(fmt::format("alternating={}", alternating));
    testDictionaryAwareIntegerReads<int64_t, /*kIsDense=*/true>(
        /*rowStep=*/1,
        [alternating](vector_size_t row) {
          return row >= 224 || (alternating && row % 2 == 0);
        },
        TrivialEnc{},
        /*dictionaryAwareReads=*/true,
        /*scanFastPath=*/false);
  }
}

// Varint indices always decode one value at a time, which is the path every
// index encoding takes on machines without SIMD. Reads run on the default path,
// which decodes the indices through DictionaryIndicesHook, and on the
// dictionary-aware path, each with scanFastPath off and on. A SMALLINT read
// sizes the values buffer for 2-byte values, so the default path must grow it
// before the bulk index decode stages 4-byte indices there.
// RLE and MainlyConstant indices pass each decoded batch to the hook from
// their own bulkScan instead of processFixedWidthRun.
TEST_F(ReadWithVisitorTest, encodingLevelDictionaryIndexEncodings) {
  // SubIntSplit needs explicit section boundaries, inclusive at both ends, to
  // replay a layout.
  const std::vector<subintsplit::SectionPlan> subIntSplitSections{
      {.bitStart = 0, .bitEnd = 15},
      {.bitStart = 16, .bitEnd = 31},
  };
  const std::vector<std::pair<std::string, EncodingLayout>> indicesLayouts{
      {"Varint", VarintEnc{}},
      {"FixedBitWidth", FixedBitWidthEnc{}},
      {"BlockBitPacking", BlockBitPackingEnc{}},
      {"SubIntSplit",
       EncodingLayout{
           EncodingType::SubIntSplit,
           EncodingLayout::Config{
               subintsplit::makePreserveSplitConfig(subIntSplitSections)},
           CompressionType::Uncompressed,
           std::vector<std::optional<const EncodingLayout>>(
               subIntSplitSections.size())}},
      {"BlockBitPackingV2",
       EncodingLayout{
           EncodingType::BlockBitPackingV2,
           {},
           CompressionType::Uncompressed,
           {std::nullopt, std::nullopt, std::nullopt}}},
      {"RLE", RLEEnc{}},
      {"MainlyConstant", MainlyConstantEnc{}},
  };
  for (const auto& [name, indicesLayout] : indicesLayouts) {
    for (const bool dictionaryAwareReads : {false, true}) {
      for (const bool scanFastPath : {false, true}) {
        SCOPED_TRACE(
            fmt::format(
                "{}, dictionaryAwareReads={}, scanFastPath={}",
                name,
                dictionaryAwareReads,
                scanFastPath));
        testDictionaryAwareIntegerReads<int16_t, /*kIsDense=*/false>(
            /*rowStep=*/3,
            nullEvery(17),
            indicesLayout,
            dictionaryAwareReads,
            scanFastPath);
        testDictionaryAwareIntegerReads<int64_t, /*kIsDense=*/false>(
            /*rowStep=*/3,
            nullEvery(17),
            indicesLayout,
            dictionaryAwareReads,
            scanFastPath);
        testDictionaryAwareIntegerReads<int64_t, /*kIsDense=*/true>(
            /*rowStep=*/1,
            nullEvery(17),
            indicesLayout,
            dictionaryAwareReads,
            scanFastPath);
      }
    }
  }
}

// Checks dictionary-aware reads with a filter that keeps nulls against a
// row-by-row reference for every null pattern and every pass/fail pattern of 8
// rows. Reads with nulls take the regular read and reads without take the fused
// read. The index encodings cover both ways indices reach the fused hook:
// Trivial through processFixedWidthRun, and RLE, MainlyConstant and Constant
// from their own bulkScan, Constant only with scanFastPath. The sparse reads
// select every other row.
TEST_F(
    ReadWithVisitorTest,
    encodingLevelDictionaryAwareNullAcceptingFilterExhaustive) {
  constexpr vector_size_t kSelectedRows{8};

  // An index encoding and the read options it needs.
  struct IndicesCase {
    std::string name;
    EncodingLayout layout;
    bool singleValue;
    bool scanFastPath;
  };
  const std::vector<IndicesCase> indicesCases{
      {"Trivial", TrivialEnc{}, false, false},
      {"RLE", RLEEnc{}, false, false},
      {"MainlyConstant", MainlyConstantEnc{}, false, false},
      {"Constant", ConstantEnc{}, true, true},
  };
  for (const auto& indicesCase : indicesCases) {
    SCOPED_TRACE(indicesCase.name);
    testDictionaryAwareNullAcceptingFilter</*kIsDense=*/true>(
        indicesCase.layout,
        indicesCase.singleValue,
        indicesCase.scanFastPath,
        kSelectedRows,
        /*rowStep=*/1);
    testDictionaryAwareNullAcceptingFilter</*kIsDense=*/false>(
        indicesCase.layout,
        indicesCase.singleValue,
        indicesCase.scanFastPath,
        kSelectedRows,
        /*rowStep=*/2);
  }
}

// ---------------------------------------------------------------------------
// 11. MainlyConstant<Dictionary> + AlwaysTrue + dense (FAST path, composite)
// ---------------------------------------------------------------------------
TEST_F(
    ReadWithVisitorTest,
    encodingLevelMainlyConstantDictionaryAlwaysTrueDense) {
  constexpr int kRows = 500;

  // Mostly 42; non-common values cycle through {100, 101, 102}.
  std::vector<int64_t> data(kRows, 42);
  for (int i = 0; i < kRows; i += 10) {
    data[i] = 100 + (i / 10) % 3;
  }

  auto input = makeRowVector({makeFlatVector<int64_t>(data)});
  auto rowType = asRowType(input->type());
  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(
      std::make_unique<common::AlwaysTrue>());
  auto root = buildReader(*ctx, rowType, *scanSpec);

  auto* structReader =
      dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(root.get());
  auto* reader = static_cast<IntegerColumnReaderTestAccessor*>(
      dynamic_cast<IntegerColumnReader*>(structReader->children()[0]));
  ASSERT_NE(reader, nullptr);

  std::vector<vector_size_t> rowVec(kRows);
  std::iota(rowVec.begin(), rowVec.end(), 0);
  RowSet rows(rowVec.data(), rowVec.size());

  reader->doPrepareRead<int64_t>(0, rows, nullptr);

  Buffer buffer(*pool());
  auto encoding = createFromCustomLayout<int64_t>(
      MainlyConstantEnc{.otherValues = DictionaryEnc{}}, data, *pool(), buffer);

  common::AlwaysTrue filter;
  dwio::common::ExtractToReader extractValues(reader);
  constexpr bool kIsDense = true;
  DecoderVisitor<
      int64_t,
      common::AlwaysTrue,
      dwio::common::ExtractToReader,
      kIsDense>
      visitor(filter, reader, rows, extractValues);
  auto params = makeReadWithVisitorParams(visitor, rows, pool());

  dispatchCallReadWithVisitor(*encoding, visitor, params);

  EXPECT_EQ(reader->numValues(), kRows);
  auto values = getValues<int64_t>(reader);
  for (int i = 0; i < kRows; ++i) {
    EXPECT_EQ(values[i], data[i]) << "row " << i;
  }
}

// ---------------------------------------------------------------------------
// 12. MainlyConstant<Dictionary> + AlwaysTrue + dense + SLOW PATH (composite)
// ---------------------------------------------------------------------------
TEST_F(
    ReadWithVisitorTest,
    encodingLevelMainlyConstantDictionaryAlwaysTrueDenseSlowPath) {
  constexpr int kRows = 500;

  std::vector<int64_t> data(kRows, 42);
  for (int i = 0; i < kRows; i += 10) {
    data[i] = 100 + (i / 10) % 3;
  }

  auto input = makeRowVector({makeFlatVector<int64_t>(data)});
  auto rowType = asRowType(input->type());
  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(
      std::make_unique<common::AlwaysTrue>());
  auto root = buildReader(*ctx, rowType, *scanSpec);

  auto* structReader =
      dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(root.get());
  auto* reader = static_cast<IntegerColumnReaderTestAccessor*>(
      dynamic_cast<IntegerColumnReader*>(structReader->children()[0]));
  ASSERT_NE(reader, nullptr);

  std::vector<vector_size_t> rowVec(kRows);
  std::iota(rowVec.begin(), rowVec.end(), 0);
  RowSet rows(rowVec.data(), rowVec.size());

  reader->doPrepareRead<int64_t>(0, rows, nullptr);

  Buffer buffer(*pool());
  auto encoding = createFromCustomLayout<int64_t>(
      MainlyConstantEnc{.otherValues = DictionaryEnc{}}, data, *pool(), buffer);

  common::AlwaysTrue filter;
  dwio::common::ExtractToReader extractValues(reader);
  constexpr bool kIsDense = true;
  constexpr bool kHasBulkPath = false;
  velox::dwio::common::ColumnVisitor<
      int64_t,
      common::AlwaysTrue,
      dwio::common::ExtractToReader,
      kIsDense,
      kHasBulkPath>
      visitor(filter, reader, rows, extractValues);
  auto params = makeReadWithVisitorParams(visitor, rows, pool());

  dispatchCallReadWithVisitor(*encoding, visitor, params);

  EXPECT_EQ(reader->numValues(), kRows);
  auto values = getValues<int64_t>(reader);
  for (int i = 0; i < kRows; ++i) {
    EXPECT_EQ(values[i], data[i]) << "row " << i;
  }
}

// ---------------------------------------------------------------------------
// 13. FixedBitWidthEncoding<int32_t> + AlwaysTrue + dense + FAST PATH
//     The FixedBitWidth fast path (bulkScan) requires:
//       - 4-byte or 8-byte integral physical type
//       - No filter (!kHasFilter → AlwaysTrue)
//       - No hook (!kHasHook → ExtractToReader)
//       - kExtractToReader && (kSameType || kIsWidening)
//     This test uses int32_t data to exercise the 4-byte path.
// ---------------------------------------------------------------------------
TEST_F(
    ReadWithVisitorTest,
    encodingLevelFixedBitWidthAlwaysTrueDenseInt32FastPath) {
  constexpr int kRows = 500;

  // Small-range int32 data that fits in fixed-bit-width encoding.
  std::vector<int32_t> data(kRows);
  for (int i = 0; i < kRows; ++i) {
    data[i] = i % 16;
  }

  // Write a nimble file with an int32 column (INTEGER type).
  auto input = makeRowVector({makeFlatVector<int32_t>(
      kRows, [](auto i) { return static_cast<int32_t>(i % 16); })});
  auto rowType = asRowType(input->type());
  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(
      std::make_unique<common::AlwaysTrue>());
  auto root = buildReader(*ctx, rowType, *scanSpec);

  auto* structReader =
      dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(root.get());
  auto* reader = static_cast<IntegerColumnReaderTestAccessor*>(
      dynamic_cast<IntegerColumnReader*>(structReader->children()[0]));
  ASSERT_NE(reader, nullptr);

  std::vector<vector_size_t> rowVec(kRows);
  std::iota(rowVec.begin(), rowVec.end(), 0);
  RowSet rows(rowVec.data(), rowVec.size());

  // prepareRead with int32_t — must match the column's physical type.
  reader->doPrepareRead<int32_t>(0, rows, nullptr);

  Buffer buffer(*pool());
  auto encoding = createFromCustomLayout<int32_t>(
      FixedBitWidthEnc{}, data, *pool(), buffer);

  // Visitor DataType = int32_t → dispatch matches
  // FixedBitWidthEncoding<int32_t>. AlwaysTrue + ExtractToReader +
  // hasBulkPath=true (default) → fast path.
  common::AlwaysTrue filter;
  dwio::common::ExtractToReader extractValues(reader);
  constexpr bool kIsDense = true;
  DecoderVisitor<
      int32_t,
      common::AlwaysTrue,
      dwio::common::ExtractToReader,
      kIsDense>
      visitor(filter, reader, rows, extractValues);
  auto params = makeReadWithVisitorParams(visitor, rows, pool());

  dispatchCallReadWithVisitor(*encoding, visitor, params);

  EXPECT_EQ(reader->numValues(), kRows);
  auto values = getValues<int32_t>(reader);
  for (int i = 0; i < kRows; ++i) {
    EXPECT_EQ(values[i], i % 16) << "row " << i;
  }
}

// ---------------------------------------------------------------------------
// 13a. FixedBitWidthEncoding<int64_t> + AlwaysTrue + dense + FAST PATH
//      Exercises the 8-byte bulkScan path, which decodes through
//      FixedBitArray::bulkGet64WithBaseline.
// ---------------------------------------------------------------------------
TEST_F(
    ReadWithVisitorTest,
    encodingLevelFixedBitWidthAlwaysTrueDenseInt64FastPath) {
  constexpr int kRows = 500;
  constexpr int64_t kBaseline = 1000;
  constexpr int64_t kLargeResidual = (int64_t{1} << 60) - 1;

  std::vector<int64_t> data(kRows);
  for (int i = 0; i < kRows; ++i) {
    int64_t residual = 0;
    switch (i % 4) {
      case 0:
        residual = 0;
        break;
      case 1:
        residual = 17;
        break;
      case 2:
        residual = int64_t{1} << 59;
        break;
      default:
        residual = kLargeResidual - (i % 17);
        break;
    }
    data[i] = kBaseline + residual;
  }

  auto input = makeRowVector(
      {makeFlatVector<int64_t>(kRows, [&data](auto i) { return data[i]; })});
  auto rowType = asRowType(input->type());
  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(
      std::make_unique<common::AlwaysTrue>());
  auto root = buildReader(*ctx, rowType, *scanSpec);

  auto* structReader =
      dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(root.get());
  auto* reader = static_cast<IntegerColumnReaderTestAccessor*>(
      dynamic_cast<IntegerColumnReader*>(structReader->children()[0]));
  ASSERT_NE(reader, nullptr);

  std::vector<vector_size_t> rowVec(kRows);
  std::iota(rowVec.begin(), rowVec.end(), 0);
  RowSet rows(rowVec.data(), rowVec.size());

  reader->doPrepareRead<int64_t>(0, rows, nullptr);

  Buffer buffer(*pool());
  auto encoding = createFromCustomLayout<int64_t>(
      FixedBitWidthEnc{}, data, *pool(), buffer);

  common::AlwaysTrue filter;
  dwio::common::ExtractToReader extractValues(reader);
  constexpr bool kIsDense = true;
  DecoderVisitor<
      int64_t,
      common::AlwaysTrue,
      dwio::common::ExtractToReader,
      kIsDense>
      visitor(filter, reader, rows, extractValues);
  auto params = makeReadWithVisitorParams(visitor, rows, pool());

  dispatchCallReadWithVisitor(*encoding, visitor, params);

  EXPECT_EQ(reader->numValues(), kRows);
  auto values = getValues<int64_t>(reader);
  for (int i = 0; i < kRows; ++i) {
    EXPECT_EQ(values[i], data[i]) << "row " << i;
  }
}

// ---------------------------------------------------------------------------
// 13b. FixedBitWidthEncoding<int32_t> + AlwaysTrue + dense + FAST PATH + NULLS
//      Tests the scatter path in bulkScan when encoding-level nulls are present
//      (as set by NullableEncoding). Non-null values must land at their correct
//      scattered positions in the output buffer.
// ---------------------------------------------------------------------------
TEST_F(
    ReadWithVisitorTest,
    encodingLevelFixedBitWidthAlwaysTrueDenseInt32FastPathWithNulls) {
  constexpr int kRows = 500;

  // Build null bitmap: every 5th row is null.
  auto nulls = velox::allocateNulls(kRows, pool(), velox::bits::kNotNull);
  auto* rawNulls = nulls->asMutable<uint64_t>();
  int expectedNonNull = 0;
  for (int i = 0; i < kRows; ++i) {
    if (i % 5 == 0) {
      velox::bits::setNull(rawNulls, i);
    } else {
      ++expectedNonNull;
    }
  }

  // Small-range int32 data for all rows (non-null values use i % 16).
  std::vector<int32_t> nonNullData(expectedNonNull);
  {
    int j = 0;
    for (int i = 0; i < kRows; ++i) {
      if (i % 5 != 0) {
        nonNullData[j++] = i % 16;
      }
    }
  }

  auto input = makeRowVector({makeFlatVector<int32_t>(
      kRows, [](auto i) { return static_cast<int32_t>(i % 16); })});
  auto rowType = asRowType(input->type());
  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(
      std::make_unique<common::AlwaysTrue>());
  auto root = buildReader(*ctx, rowType, *scanSpec);

  auto* structReader =
      dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(root.get());
  auto* reader = static_cast<IntegerColumnReaderTestAccessor*>(
      dynamic_cast<IntegerColumnReader*>(structReader->children()[0]));
  ASSERT_NE(reader, nullptr);

  std::vector<vector_size_t> rowVec(kRows);
  std::iota(rowVec.begin(), rowVec.end(), 0);
  RowSet rows(rowVec.data(), rowVec.size());

  reader->doPrepareRead<int32_t>(0, rows, nullptr);

  // Set encoding-level nulls (simulates NullableEncoding wrapping FBW).
  reader->nullsInReadRange() = nulls;

  // Create FBW encoding with only the non-null values.
  Buffer buffer(*pool());
  auto encoding = createFromCustomLayout<int32_t>(
      FixedBitWidthEnc{}, nonNullData, *pool(), buffer);

  common::AlwaysTrue filter;
  dwio::common::ExtractToReader extractValues(reader);
  constexpr bool kIsDense = true;
  DecoderVisitor<
      int32_t,
      common::AlwaysTrue,
      dwio::common::ExtractToReader,
      kIsDense>
      visitor(filter, reader, rows, extractValues);
  auto params = makeReadWithVisitorParams(visitor, rows, pool());

  dispatchCallReadWithVisitor(*encoding, visitor, params);

  // With nulls, numValues should be kRows (non-null values scattered to their
  // correct positions, null positions left untouched).
  EXPECT_EQ(reader->numValues(), kRows);
  auto values = getValues<int32_t>(reader);
  for (int i = 0; i < kRows; ++i) {
    if (i % 5 != 0) {
      EXPECT_EQ(values[i], i % 16) << "non-null row " << i;
    }
  }
}

// ---------------------------------------------------------------------------
// 13c. FixedBitWidthEncoding<int32_t> + AlwaysTrue + sparse + FAST PATH
//      Exercises the sparse branch of bulkScan (individual value reads at
//      specified positions) followed by processFixedWidthRun. A subset of rows
//      is selected to make the read non-dense.
// ---------------------------------------------------------------------------
TEST_F(
    ReadWithVisitorTest,
    encodingLevelFixedBitWidthAlwaysTrueSparseInt32FastPath) {
  constexpr int kTotalRows = 500;

  // Small-range int32 data.
  std::vector<int32_t> data(kTotalRows);
  for (int i = 0; i < kTotalRows; ++i) {
    data[i] = i % 16;
  }

  auto input = makeRowVector({makeFlatVector<int32_t>(
      kTotalRows, [](auto i) { return static_cast<int32_t>(i % 16); })});
  auto rowType = asRowType(input->type());
  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(
      std::make_unique<common::AlwaysTrue>());
  auto root = buildReader(*ctx, rowType, *scanSpec);

  auto* structReader =
      dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(root.get());
  auto* reader = static_cast<IntegerColumnReaderTestAccessor*>(
      dynamic_cast<IntegerColumnReader*>(structReader->children()[0]));
  ASSERT_NE(reader, nullptr);

  // Select every other row to make the read sparse.
  std::vector<vector_size_t> rowVec;
  for (int i = 0; i < kTotalRows; i += 2) {
    rowVec.push_back(i);
  }
  RowSet rows(rowVec.data(), rowVec.size());

  reader->doPrepareRead<int32_t>(0, rows, nullptr);

  Buffer buffer(*pool());
  auto encoding = createFromCustomLayout<int32_t>(
      FixedBitWidthEnc{}, data, *pool(), buffer);

  common::AlwaysTrue filter;
  dwio::common::ExtractToReader extractValues(reader);
  constexpr bool kIsDense = false;
  DecoderVisitor<
      int32_t,
      common::AlwaysTrue,
      dwio::common::ExtractToReader,
      kIsDense>
      visitor(filter, reader, rows, extractValues);
  auto params = makeReadWithVisitorParams(visitor, rows, pool());

  dispatchCallReadWithVisitor(*encoding, visitor, params);

  auto numSelected = static_cast<int>(rowVec.size());
  EXPECT_EQ(reader->numValues(), numSelected);
  auto values = getValues<int32_t>(reader);
  for (int i = 0; i < numSelected; ++i) {
    EXPECT_EQ(values[i], rowVec[i] % 16) << "selected row index " << i;
  }
}

// ---------------------------------------------------------------------------
// 13d. FixedBitWidthEncoding<int32_t> + BigintRange + dense + FAST PATH
//      Exercises the filter path in bulkScan: only values passing BigintRange
//      [4, 12] should appear in the output.
// ---------------------------------------------------------------------------
TEST_F(
    ReadWithVisitorTest,
    encodingLevelFixedBitWidthBigintRangeDenseInt32FastPath) {
  constexpr int kRows = 500;

  std::vector<int32_t> data(kRows);
  for (int i = 0; i < kRows; ++i) {
    data[i] = i % 16;
  }

  auto input = makeRowVector({makeFlatVector<int32_t>(
      kRows, [](auto i) { return static_cast<int32_t>(i % 16); })});
  auto rowType = asRowType(input->type());
  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(
      std::make_unique<common::BigintRange>(4, 12, false));
  auto root = buildReader(*ctx, rowType, *scanSpec);

  auto* structReader =
      dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(root.get());
  auto* reader = static_cast<IntegerColumnReaderTestAccessor*>(
      dynamic_cast<IntegerColumnReader*>(structReader->children()[0]));
  ASSERT_NE(reader, nullptr);

  std::vector<vector_size_t> rowVec(kRows);
  std::iota(rowVec.begin(), rowVec.end(), 0);
  RowSet rows(rowVec.data(), rowVec.size());

  reader->doPrepareRead<int32_t>(0, rows, nullptr);

  Buffer buffer(*pool());
  auto encoding = createFromCustomLayout<int32_t>(
      FixedBitWidthEnc{}, data, *pool(), buffer);

  common::BigintRange filter(4, 12, false);
  dwio::common::ExtractToReader extractValues(reader);
  constexpr bool kIsDense = true;
  DecoderVisitor<
      int32_t,
      common::BigintRange,
      dwio::common::ExtractToReader,
      kIsDense>
      visitor(filter, reader, rows, extractValues);
  auto params = makeReadWithVisitorParams(visitor, rows, pool());

  dispatchCallReadWithVisitor(*encoding, visitor, params);

  int expected = 0;
  for (int i = 0; i < kRows; ++i) {
    if (data[i] >= 4 && data[i] <= 12) {
      ++expected;
    }
  }
  EXPECT_EQ(reader->numValues(), expected);

  auto values = getValues<int32_t>(reader);
  for (int i = 0; i < reader->numValues(); ++i) {
    EXPECT_GE(values[i], 4);
    EXPECT_LE(values[i], 12);
  }
}

// ---------------------------------------------------------------------------
// 13e. FixedBitWidthEncoding<int32_t> + BigintRange + sparse + FAST PATH
//      Exercises the filter path in bulkScan with sparse (non-dense) row
//      selection: every other row is selected, then filtered by [4, 12].
// ---------------------------------------------------------------------------
TEST_F(
    ReadWithVisitorTest,
    encodingLevelFixedBitWidthBigintRangeSparseInt32FastPath) {
  constexpr int kTotalRows = 500;

  std::vector<int32_t> data(kTotalRows);
  for (int i = 0; i < kTotalRows; ++i) {
    data[i] = i % 16;
  }

  auto input = makeRowVector({makeFlatVector<int32_t>(
      kTotalRows, [](auto i) { return static_cast<int32_t>(i % 16); })});
  auto rowType = asRowType(input->type());
  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(
      std::make_unique<common::BigintRange>(4, 12, false));
  auto root = buildReader(*ctx, rowType, *scanSpec);

  auto* structReader =
      dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(root.get());
  auto* reader = static_cast<IntegerColumnReaderTestAccessor*>(
      dynamic_cast<IntegerColumnReader*>(structReader->children()[0]));
  ASSERT_NE(reader, nullptr);

  std::vector<vector_size_t> rowVec;
  for (int i = 0; i < kTotalRows; i += 2) {
    rowVec.push_back(i);
  }
  RowSet rows(rowVec.data(), rowVec.size());

  reader->doPrepareRead<int32_t>(0, rows, nullptr);

  Buffer buffer(*pool());
  auto encoding = createFromCustomLayout<int32_t>(
      FixedBitWidthEnc{}, data, *pool(), buffer);

  common::BigintRange filter(4, 12, false);
  dwio::common::ExtractToReader extractValues(reader);
  constexpr bool kIsDense = false;
  DecoderVisitor<
      int32_t,
      common::BigintRange,
      dwio::common::ExtractToReader,
      kIsDense>
      visitor(filter, reader, rows, extractValues);
  auto params = makeReadWithVisitorParams(visitor, rows, pool());

  dispatchCallReadWithVisitor(*encoding, visitor, params);

  int expected = 0;
  for (int i = 0; i < kTotalRows; i += 2) {
    if (data[i] >= 4 && data[i] <= 12) {
      ++expected;
    }
  }
  EXPECT_EQ(reader->numValues(), expected);

  auto values = getValues<int32_t>(reader);
  for (int i = 0; i < reader->numValues(); ++i) {
    EXPECT_GE(values[i], 4);
    EXPECT_LE(values[i], 12);
  }
}

// ---------------------------------------------------------------------------
// 13f. FixedBitWidthEncoding<int32_t> + BigintRange + dense + FAST PATH + NULLS
//      Exercises the filter + scatter combination in bulkScan: encoding-level
//      nulls trigger scatter (kScatter=true), and the BigintRange filter
//      selects only values in [4, 12]. Both processFixedWidthRun concerns
//      are exercised simultaneously.
// ---------------------------------------------------------------------------
TEST_F(
    ReadWithVisitorTest,
    encodingLevelFixedBitWidthBigintRangeDenseInt32FastPathWithNulls) {
  constexpr int kRows = 500;

  // Build null bitmap: every 5th row is null.
  auto nulls = velox::allocateNulls(kRows, pool(), velox::bits::kNotNull);
  auto* rawNulls = nulls->asMutable<uint64_t>();
  int expectedNonNull = 0;
  for (int i = 0; i < kRows; ++i) {
    if (i % 5 == 0) {
      velox::bits::setNull(rawNulls, i);
    } else {
      ++expectedNonNull;
    }
  }

  // Non-null values only (encoding stores only non-null values).
  std::vector<int32_t> nonNullData(expectedNonNull);
  {
    int j = 0;
    for (int i = 0; i < kRows; ++i) {
      if (i % 5 != 0) {
        nonNullData[j++] = i % 16;
      }
    }
  }

  auto input = makeRowVector({makeFlatVector<int32_t>(
      kRows, [](auto i) { return static_cast<int32_t>(i % 16); })});
  auto rowType = asRowType(input->type());
  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(
      std::make_unique<common::BigintRange>(4, 12, false));
  auto root = buildReader(*ctx, rowType, *scanSpec);

  auto* structReader =
      dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(root.get());
  auto* reader = static_cast<IntegerColumnReaderTestAccessor*>(
      dynamic_cast<IntegerColumnReader*>(structReader->children()[0]));
  ASSERT_NE(reader, nullptr);

  std::vector<vector_size_t> rowVec(kRows);
  std::iota(rowVec.begin(), rowVec.end(), 0);
  RowSet rows(rowVec.data(), rowVec.size());

  reader->doPrepareRead<int32_t>(0, rows, nullptr);

  // Set encoding-level nulls (simulates NullableEncoding wrapping FBW).
  reader->nullsInReadRange() = nulls;

  // Create FBW encoding with only the non-null values.
  Buffer buffer(*pool());
  auto encoding = createFromCustomLayout<int32_t>(
      FixedBitWidthEnc{}, nonNullData, *pool(), buffer);

  common::BigintRange filter(4, 12, false);
  dwio::common::ExtractToReader extractValues(reader);
  constexpr bool kIsDense = true;
  DecoderVisitor<
      int32_t,
      common::BigintRange,
      dwio::common::ExtractToReader,
      kIsDense>
      visitor(filter, reader, rows, extractValues);
  auto params = makeReadWithVisitorParams(visitor, rows, pool());

  dispatchCallReadWithVisitor(*encoding, visitor, params);

  // Count expected: non-null rows whose value is in [4, 12].
  int expected = 0;
  for (int i = 0; i < kRows; ++i) {
    if (i % 5 != 0 && (i % 16) >= 4 && (i % 16) <= 12) {
      ++expected;
    }
  }
  EXPECT_EQ(reader->numValues(), expected);

  auto values = getValues<int32_t>(reader);
  for (int i = 0; i < reader->numValues(); ++i) {
    EXPECT_GE(values[i], 4);
    EXPECT_LE(values[i], 12);
  }
}

// ---------------------------------------------------------------------------
// 14. DeltaEncoding<int64_t> + AlwaysTrue + dense
//     Delta always uses slow path (no bulkScan).
// ---------------------------------------------------------------------------
TEST_F(ReadWithVisitorTest, encodingLevelDeltaAlwaysTrueDense) {
  constexpr int kRows = 500;

  // Monotonically increasing data suitable for delta encoding.
  std::vector<int64_t> data(kRows);
  for (int i = 0; i < kRows; ++i) {
    data[i] = i * 3;
  }

  auto input = makeRowVector(
      {makeFlatVector<int64_t>(kRows, [](auto i) { return i * 3; })});
  auto rowType = asRowType(input->type());
  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(
      std::make_unique<common::AlwaysTrue>());
  auto root = buildReader(*ctx, rowType, *scanSpec);

  auto* structReader =
      dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(root.get());
  auto* reader = static_cast<IntegerColumnReaderTestAccessor*>(
      dynamic_cast<IntegerColumnReader*>(structReader->children()[0]));
  ASSERT_NE(reader, nullptr);

  std::vector<vector_size_t> rowVec(kRows);
  std::iota(rowVec.begin(), rowVec.end(), 0);
  RowSet rows(rowVec.data(), rowVec.size());

  reader->doPrepareRead<int64_t>(0, rows, nullptr);

  Buffer buffer(*pool());
  auto encoding =
      createFromCustomLayout<int64_t>(DeltaEnc{}, data, *pool(), buffer);

  common::AlwaysTrue filter;
  dwio::common::ExtractToReader extractValues(reader);
  constexpr bool kIsDense = true;
  DecoderVisitor<
      int64_t,
      common::AlwaysTrue,
      dwio::common::ExtractToReader,
      kIsDense>
      visitor(filter, reader, rows, extractValues);
  auto params = makeReadWithVisitorParams(visitor, rows, pool());

  dispatchCallReadWithVisitor(*encoding, visitor, params);

  EXPECT_EQ(reader->numValues(), kRows);
  auto values = getValues<int64_t>(reader);
  for (int i = 0; i < kRows; ++i) {
    EXPECT_EQ(values[i], i * 3) << "row " << i;
  }
}

// ---------------------------------------------------------------------------
// 15. DeltaEncoding<int64_t> + BigintRange + sparse
// ---------------------------------------------------------------------------
TEST_F(ReadWithVisitorTest, encodingLevelDeltaBigintRangeSparse) {
  constexpr int kRows = 500;

  // Monotonically increasing data with occasional restatements.
  std::vector<int64_t> data(kRows);
  for (int i = 0; i < kRows; ++i) {
    // Every 50 rows, reset to a lower value to trigger restatements.
    data[i] = (i % 50) * 2 + (i / 50) * 10;
  }

  auto input = makeRowVector({makeFlatVector<int64_t>(data)});
  auto rowType = asRowType(input->type());
  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(
      std::make_unique<common::BigintRange>(20, 60, false));
  auto root = buildReader(*ctx, rowType, *scanSpec);

  auto* structReader =
      dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(root.get());
  auto* reader = static_cast<IntegerColumnReaderTestAccessor*>(
      dynamic_cast<IntegerColumnReader*>(structReader->children()[0]));
  ASSERT_NE(reader, nullptr);

  // Sparse RowSet: every other row.
  std::vector<vector_size_t> rowVec;
  for (int i = 0; i < kRows; i += 2) {
    rowVec.push_back(i);
  }
  RowSet rows(rowVec.data(), rowVec.size());

  reader->doPrepareRead<int64_t>(0, rows, nullptr);

  Buffer buffer(*pool());
  auto encoding =
      createFromCustomLayout<int64_t>(DeltaEnc{}, data, *pool(), buffer);

  common::BigintRange filter(20, 60, false);
  dwio::common::ExtractToReader extractValues(reader);
  constexpr bool kIsDense = false;
  DecoderVisitor<
      int64_t,
      common::BigintRange,
      dwio::common::ExtractToReader,
      kIsDense>
      visitor(filter, reader, rows, extractValues);
  auto params = makeReadWithVisitorParams(visitor, rows, pool());

  dispatchCallReadWithVisitor(*encoding, visitor, params);

  int expected = 0;
  for (int i = 0; i < kRows; i += 2) {
    if (data[i] >= 20 && data[i] <= 60) {
      ++expected;
    }
  }
  EXPECT_EQ(reader->numValues(), expected);

  auto values = getValues<int64_t>(reader);
  for (int i = 0; i < reader->numValues(); ++i) {
    EXPECT_GE(values[i], 20);
    EXPECT_LE(values[i], 60);
  }
}

// ---------------------------------------------------------------------------
// 16. DeltaEncoding<int64_t> + AlwaysTrue + dense + SLOW PATH
// ---------------------------------------------------------------------------
TEST_F(ReadWithVisitorTest, encodingLevelDeltaAlwaysTrueDenseSlowPath) {
  constexpr int kRows = 500;

  std::vector<int64_t> data(kRows);
  for (int i = 0; i < kRows; ++i) {
    data[i] = i * 3;
  }

  auto input = makeRowVector(
      {makeFlatVector<int64_t>(kRows, [](auto i) { return i * 3; })});
  auto rowType = asRowType(input->type());
  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(
      std::make_unique<common::AlwaysTrue>());
  auto root = buildReader(*ctx, rowType, *scanSpec);

  auto* structReader =
      dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(root.get());
  auto* reader = static_cast<IntegerColumnReaderTestAccessor*>(
      dynamic_cast<IntegerColumnReader*>(structReader->children()[0]));
  ASSERT_NE(reader, nullptr);

  std::vector<vector_size_t> rowVec(kRows);
  std::iota(rowVec.begin(), rowVec.end(), 0);
  RowSet rows(rowVec.data(), rowVec.size());

  reader->doPrepareRead<int64_t>(0, rows, nullptr);

  Buffer buffer(*pool());
  auto encoding =
      createFromCustomLayout<int64_t>(DeltaEnc{}, data, *pool(), buffer);

  common::AlwaysTrue filter;
  dwio::common::ExtractToReader extractValues(reader);
  constexpr bool kIsDense = true;
  constexpr bool kHasBulkPath = false;
  velox::dwio::common::ColumnVisitor<
      int64_t,
      common::AlwaysTrue,
      dwio::common::ExtractToReader,
      kIsDense,
      kHasBulkPath>
      visitor(filter, reader, rows, extractValues);
  auto params = makeReadWithVisitorParams(visitor, rows, pool());

  dispatchCallReadWithVisitor(*encoding, visitor, params);

  EXPECT_EQ(reader->numValues(), kRows);
  auto values = getValues<int64_t>(reader);
  for (int i = 0; i < kRows; ++i) {
    EXPECT_EQ(values[i], i * 3) << "row " << i;
  }
}

// ===========================================================================
// Test: readIndicesWithVisitor at the encoding level.
TEST_F(ReadWithVisitorTest, readIndicesWithVisitorString) {
  constexpr int kRows = 50;
  constexpr std::string_view kAlphabet[] = {"alpha", "bravo", "charlie"};

  // Write the same data to get reader infrastructure.
  auto input = makeRowVector({makeFlatVector<StringView>(
      kRows, [&](auto i) { return StringView(kAlphabet[i % 3]); })});
  auto rowType = asRowType(input->type());
  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  auto root = buildReader(*ctx, rowType, *scanSpec);

  auto* structReader =
      dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(root.get());
  auto* reader =
      static_cast<StringColumnReaderTestAccessor*>(structReader->children()[0]);
  ASSERT_NE(reader, nullptr);

  std::vector<vector_size_t> rowVec(kRows);
  std::iota(rowVec.begin(), rowVec.end(), 0);
  RowSet rows(rowVec.data(), rowVec.size());
  reader->doPrepareReadAsIndices(0, rows, nullptr);

  // Encode the same data as DictionaryEncoding independently.
  nimble::Vector<std::string_view> vec{pool()};
  for (int i = 0; i < kRows; ++i) {
    vec.push_back(kAlphabet[i % 3]);
  }
  auto span = std::span<const std::string_view>(vec.data(), vec.size());
  nimble::EncodingSelection<std::string_view> selection{
      {.encodingType = nimble::EncodingType::Dictionary},
      nimble::Statistics<std::string_view>::create(span),
      std::make_unique<TrivialNestedPolicy<std::string_view>>()};
  Buffer encBuffer(*pool());
  auto encoded = nimble::DictionaryEncoding<std::string_view>::encode(
      selection, span, encBuffer);
  std::vector<velox::BufferPtr> stringBuffers;
  auto encoding =
      std::make_unique<nimble::DictionaryEncoding<std::string_view>>(
          *pool(), encoded, [&](uint32_t size) {
            stringBuffers.push_back(
                velox::AlignedBuffer::allocate<char>(size, pool()));
            return stringBuffers.back()->asMutable<void>();
          });

  ASSERT_TRUE(encoding->dictionaryEnabled());
  const auto alphabetSize = encoding->dictionarySize();
  const auto* alphabet =
      static_cast<const std::string_view*>(encoding->dictionaryEntries());

  // Build visitor that writes int32 indices to the reader's rawValues_.
  common::AlwaysTrue filter;
  dwio::common::ExtractToReader extractValues(reader);
  DecoderVisitor<
      int32_t,
      common::AlwaysTrue,
      dwio::common::ExtractToReader,
      /*isDense=*/true>
      visitor(filter, reader, rows, extractValues);
  auto params = makeReadWithVisitorParams(visitor, rows, pool());

  encoding->readIndicesWithVisitor(visitor, params);

  ASSERT_EQ(reader->numValues(), kRows);
  const auto* indices = reader->rawIndices();
  for (int i = 0; i < kRows; ++i) {
    ASSERT_GE(indices[i], 0) << "row " << i;
    ASSERT_LT(indices[i], static_cast<int32_t>(alphabetSize)) << "row " << i;
    EXPECT_EQ(alphabet[indices[i]], kAlphabet[i % 3]) << "row " << i;
  }
}

// Test: Fuzz readIndicesWithVisitor at the encoding level.
// Random string data, verifies indices map to correct alphabet entries.
TEST_F(ReadWithVisitorTest, fuzzReadIndicesWithVisitorString) {
  auto seed = folly::Random::rand32();
  LOG(INFO) << "seed: " << seed;
  std::mt19937 rng(seed);

  constexpr int kNumRuns = 10;

  for (int run = 0; run < kNumRuns; ++run) {
    const int numRows = 20 + rng() % 100;
    const int cardinality = 2 + rng() % 8;

    SCOPED_TRACE(fmt::format("run={} seed={} numRows={}", run, seed, numRows));

    // Generate random alphabet.
    std::vector<std::string> pool;
    for (int j = 0; j < cardinality; ++j) {
      int len = rng() % 20;
      std::string s = fmt::format("{}:", j);
      for (int k = 0; k < len; ++k) {
        s += static_cast<char>('a' + rng() % 26);
      }
      pool.push_back(std::move(s));
    }

    // Generate data sampling from the pool.
    std::vector<std::string_view> data;
    data.reserve(numRows);
    for (int i = 0; i < numRows; ++i) {
      data.push_back(pool[rng() % pool.size()]);
    }

    // Build reader infrastructure from the same data.
    auto input = makeRowVector({makeFlatVector<StringView>(
        numRows, [&](auto i) { return StringView(data[i]); })});
    auto rowType = asRowType(input->type());
    auto ctx = makeFileContext(input);
    auto scanSpec = std::make_shared<common::ScanSpec>("root");
    scanSpec->addAllChildFields(*rowType);
    auto root = buildReader(*ctx, rowType, *scanSpec);

    auto* structReader =
        dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(
            root.get());
    auto* reader = static_cast<StringColumnReaderTestAccessor*>(
        structReader->children()[0]);

    std::vector<vector_size_t> rowVec(numRows);
    std::iota(rowVec.begin(), rowVec.end(), 0);
    RowSet rows(rowVec.data(), rowVec.size());
    reader->doPrepareReadAsIndices(0, rows, nullptr);

    // Encode independently as DictionaryEncoding.
    nimble::Vector<std::string_view> vec{this->pool()};
    for (auto& d : data) {
      vec.push_back(d);
    }
    auto span = std::span<const std::string_view>(vec.data(), vec.size());
    nimble::EncodingSelection<std::string_view> selection{
        {.encodingType = nimble::EncodingType::Dictionary},
        nimble::Statistics<std::string_view>::create(span),
        std::make_unique<TrivialNestedPolicy<std::string_view>>()};
    Buffer encBuffer(*this->pool());
    auto encoded = nimble::DictionaryEncoding<std::string_view>::encode(
        selection, span, encBuffer);
    std::vector<velox::BufferPtr> stringBuffers;
    auto encoding =
        std::make_unique<nimble::DictionaryEncoding<std::string_view>>(
            *this->pool(), encoded, [&](uint32_t size) {
              stringBuffers.push_back(
                  velox::AlignedBuffer::allocate<char>(size, this->pool()));
              return stringBuffers.back()->asMutable<void>();
            });

    const auto alphabetSize = encoding->dictionarySize();
    const auto* alphabet =
        static_cast<const std::string_view*>(encoding->dictionaryEntries());

    common::AlwaysTrue filter;
    dwio::common::ExtractToReader extractValues(reader);
    DecoderVisitor<
        int32_t,
        common::AlwaysTrue,
        dwio::common::ExtractToReader,
        /*isDense=*/true>
        visitor(filter, reader, rows, extractValues);
    auto params = makeReadWithVisitorParams(visitor, rows, this->pool());

    encoding->readIndicesWithVisitor(visitor, params);

    ASSERT_EQ(reader->numValues(), numRows);
    const auto* indices = reader->rawIndices();
    for (int i = 0; i < numRows; ++i) {
      ASSERT_GE(indices[i], 0) << "row " << i;
      ASSERT_LT(indices[i], static_cast<int32_t>(alphabetSize)) << "row " << i;
      EXPECT_EQ(alphabet[indices[i]], data[i]) << "row " << i;
    }
  }
}

// ===========================================================================
// Test: readIndicesWithVisitor on integer DictionaryEncoding (multiple types).
// ===========================================================================
TEST_F(ReadWithVisitorTest, readIndicesWithVisitorInteger) {
  auto runForType = [&]<typename T>(T) {
    SCOPED_TRACE(fmt::format("type size = {}", sizeof(T)));
    constexpr int kRows = 50;
    const T kAlphabet[] = {T(10), T(20), T(30)};

    auto input = makeRowVector(
        {makeFlatVector<T>(kRows, [&](auto i) { return kAlphabet[i % 3]; })});
    auto rowType = asRowType(input->type());
    auto ctx = makeFileContext(input);
    auto scanSpec = std::make_shared<common::ScanSpec>("root");
    scanSpec->addAllChildFields(*rowType);
    auto root = buildReader(*ctx, rowType, *scanSpec);

    auto* structReader =
        dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(
            root.get());
    auto* reader = static_cast<IntegerColumnReaderTestAccessor*>(
        dynamic_cast<IntegerColumnReader*>(structReader->children()[0]));
    ASSERT_NE(reader, nullptr);

    std::vector<vector_size_t> rowVec(kRows);
    std::iota(rowVec.begin(), rowVec.end(), 0);
    RowSet rows(rowVec.data(), rowVec.size());
    reader->doPrepareRead<int32_t>(0, rows, nullptr);

    using PhysicalType = nimble::TypeTraits<T>::physicalType;
    nimble::Vector<T> vec{pool()};
    for (int i = 0; i < kRows; ++i) {
      vec.push_back(kAlphabet[i % 3]);
    }
    auto span = std::span<const PhysicalType>(
        reinterpret_cast<const PhysicalType*>(vec.data()), vec.size());
    nimble::EncodingSelection<PhysicalType> selection{
        {.encodingType = nimble::EncodingType::Dictionary},
        nimble::Statistics<PhysicalType>::create(span),
        std::make_unique<TrivialNestedPolicy<T>>()};
    Buffer encBuffer(*pool());
    auto encoded =
        nimble::DictionaryEncoding<T>::encode(selection, span, encBuffer);
    auto encoding = std::make_unique<nimble::DictionaryEncoding<T>>(
        *pool(), encoded, nullptr);

    ASSERT_TRUE(encoding->dictionaryEnabled());
    const auto alphabetSize = encoding->dictionarySize();
    const auto* alphabet = static_cast<const T*>(encoding->dictionaryEntries());

    common::AlwaysTrue filter;
    dwio::common::ExtractToReader extractValues(reader);
    DecoderVisitor<
        int32_t,
        common::AlwaysTrue,
        dwio::common::ExtractToReader,
        /*isDense=*/true>
        visitor(filter, reader, rows, extractValues);
    auto params = makeReadWithVisitorParams(visitor, rows, pool());

    callReadIndicesWithVisitor<T>(*encoding, visitor, params);

    ASSERT_EQ(reader->numValues(), kRows);
    const auto* indices = reader->rawIndices();
    for (int i = 0; i < kRows; ++i) {
      ASSERT_GE(indices[i], 0) << "row " << i;
      ASSERT_LT(indices[i], static_cast<int32_t>(alphabetSize)) << "row " << i;
      EXPECT_EQ(alphabet[indices[i]], kAlphabet[i % 3]) << "row " << i;
    }
  };

  runForType(int16_t{});
  runForType(int32_t{});
  runForType(int64_t{});
}

// ===========================================================================
// Test: Fuzz readIndicesWithVisitor on integer DictionaryEncoding.
// ===========================================================================
TEST_F(ReadWithVisitorTest, fuzzReadIndicesWithVisitorInteger) {
  auto seed = folly::Random::rand32();
  LOG(INFO) << "seed: " << seed;
  std::mt19937 rng(seed);

  constexpr int kNumRuns = 10;

  auto runForType = [&]<typename T>(T, int run) {
    const int numRows = 20 + rng() % 100;
    const int cardinality = 2 + rng() % 8;

    SCOPED_TRACE(
        fmt::format(
            "run={} seed={} numRows={} typeSize={}",
            run,
            seed,
            numRows,
            sizeof(T)));

    std::vector<T> alphabet;
    for (int j = 0; j < cardinality; ++j) {
      alphabet.push_back(static_cast<T>(j * 7 + 1));
    }

    std::vector<T> data;
    data.reserve(numRows);
    for (int i = 0; i < numRows; ++i) {
      data.push_back(alphabet[rng() % alphabet.size()]);
    }

    auto input = makeRowVector(
        {makeFlatVector<T>(numRows, [&](auto i) { return data[i]; })});
    auto rowType = asRowType(input->type());
    auto ctx = makeFileContext(input);
    auto scanSpec = std::make_shared<common::ScanSpec>("root");
    scanSpec->addAllChildFields(*rowType);
    auto root = buildReader(*ctx, rowType, *scanSpec);

    auto* structReader =
        dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(
            root.get());
    auto* reader = static_cast<IntegerColumnReaderTestAccessor*>(
        dynamic_cast<IntegerColumnReader*>(structReader->children()[0]));
    ASSERT_NE(reader, nullptr);

    std::vector<vector_size_t> rowVec(numRows);
    std::iota(rowVec.begin(), rowVec.end(), 0);
    RowSet rows(rowVec.data(), rowVec.size());
    reader->doPrepareRead<int32_t>(0, rows, nullptr);

    using PhysicalType = nimble::TypeTraits<T>::physicalType;
    nimble::Vector<T> vec{this->pool()};
    for (auto& d : data) {
      vec.push_back(d);
    }
    auto span = std::span<const PhysicalType>(
        reinterpret_cast<const PhysicalType*>(vec.data()), vec.size());
    nimble::EncodingSelection<PhysicalType> selection{
        {.encodingType = nimble::EncodingType::Dictionary},
        nimble::Statistics<PhysicalType>::create(span),
        std::make_unique<TrivialNestedPolicy<T>>()};
    Buffer encBuffer(*this->pool());
    auto encoded =
        nimble::DictionaryEncoding<T>::encode(selection, span, encBuffer);
    auto encoding = std::make_unique<nimble::DictionaryEncoding<T>>(
        *this->pool(), encoded, nullptr);

    ASSERT_TRUE(encoding->dictionaryEnabled());
    const auto alphabetSize = encoding->dictionarySize();
    const auto* entries = static_cast<const T*>(encoding->dictionaryEntries());

    common::AlwaysTrue filter;
    dwio::common::ExtractToReader extractValues(reader);
    DecoderVisitor<
        int32_t,
        common::AlwaysTrue,
        dwio::common::ExtractToReader,
        /*isDense=*/true>
        visitor(filter, reader, rows, extractValues);
    auto params = makeReadWithVisitorParams(visitor, rows, this->pool());

    callReadIndicesWithVisitor<T>(*encoding, visitor, params);

    ASSERT_EQ(reader->numValues(), numRows);
    const auto* indices = reader->rawIndices();
    for (int i = 0; i < numRows; ++i) {
      ASSERT_GE(indices[i], 0) << "row " << i;
      ASSERT_LT(indices[i], static_cast<int32_t>(alphabetSize)) << "row " << i;
      EXPECT_EQ(entries[indices[i]], data[i]) << "row " << i;
    }
  };

  for (int run = 0; run < kNumRuns; ++run) {
    switch (run % 3) {
      case 0:
        runForType(int16_t{}, run);
        break;
      case 1:
        runForType(int32_t{}, run);
        break;
      case 2:
        runForType(int64_t{}, run);
        break;
    }
  }
}

// ===========================================================================
// Test: readIndicesWithVisitor on NullableEncoding<DictionaryEncoding<string>>.
// ===========================================================================
TEST_F(ReadWithVisitorTest, readIndicesWithVisitorNullable) {
  constexpr int kRows = 50;
  constexpr std::string_view kAlphabet[] = {"alpha", "bravo", "charlie"};

  auto input = makeRowVector({makeFlatVector<StringView>(
      kRows,
      [&](auto i) { return StringView(kAlphabet[i % 3]); },
      nullEvery(5))});
  auto rowType = asRowType(input->type());
  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  auto root = buildReader(*ctx, rowType, *scanSpec);

  auto* structReader =
      dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(root.get());
  auto* reader =
      static_cast<StringColumnReaderTestAccessor*>(structReader->children()[0]);
  ASSERT_NE(reader, nullptr);

  std::vector<vector_size_t> rowVec(kRows);
  std::iota(rowVec.begin(), rowVec.end(), 0);
  RowSet rows(rowVec.data(), rowVec.size());
  reader->doPrepareReadAsIndices(0, rows, nullptr);

  nimble::Vector<std::string_view> nonNullVec{pool()};
  for (int i = 0; i < kRows; ++i) {
    if (i % 5 != 0) {
      nonNullVec.push_back(kAlphabet[i % 3]);
    }
  }
  auto nonNullSpan =
      std::span<const std::string_view>(nonNullVec.data(), nonNullVec.size());
  nimble::EncodingSelection<std::string_view> valSelection{
      {.encodingType = nimble::EncodingType::Dictionary},
      nimble::Statistics<std::string_view>::create(nonNullSpan),
      std::make_unique<TrivialNestedPolicy<std::string_view>>()};
  Buffer valBuffer(*pool());
  auto serializedValues = nimble::DictionaryEncoding<std::string_view>::encode(
      valSelection, nonNullSpan, valBuffer);

  nimble::Vector<bool> nullBits{pool()};
  for (int i = 0; i < kRows; ++i) {
    nullBits.push_back(i % 5 != 0);
  }
  auto nullSpan = std::span<const bool>(nullBits.data(), nullBits.size());
  nimble::EncodingSelection<bool> nullSelection{
      {.encodingType = nimble::EncodingType::Trivial},
      nimble::Statistics<bool>::create(nullSpan),
      std::make_unique<TrivialNestedPolicy<bool>>()};
  Buffer nullBuffer(*pool());
  auto serializedNulls = nimble::TrivialEncoding<bool>::encode(
      nullSelection, nullSpan, nullBuffer);

  const uint32_t encodingSize = nimble::EncodingPrefix::kFixedPrefixSize + 4 +
      serializedValues.size() + serializedNulls.size();
  Buffer assemblyBuffer(*pool());
  char* reserved = assemblyBuffer.reserve(encodingSize);
  char* pos = reserved;
  nimble::encoding::writeChar(
      static_cast<char>(nimble::EncodingType::Nullable), pos);
  nimble::encoding::writeChar(static_cast<char>(nimble::DataType::String), pos);
  nimble::encoding::writeUint32(kRows, pos);
  nimble::encoding::writeString(serializedValues, pos);
  nimble::encoding::writeBytes(serializedNulls, pos);

  std::vector<velox::BufferPtr> stringBuffers;
  auto encoding = nimble::EncodingFactory().create(
      *pool(),
      std::string_view(reserved, encodingSize),
      [&](uint32_t size) {
        stringBuffers.push_back(
            velox::AlignedBuffer::allocate<char>(size, pool()));
        return stringBuffers.back()->asMutable<void>();
      },
      nimble::Encoding::Options{});

  ASSERT_TRUE(encoding->isNullable());
  ASSERT_TRUE(encoding->dictionaryEnabled());
  const auto alphabetSize = encoding->dictionarySize();
  const auto* alphabet =
      static_cast<const std::string_view*>(encoding->dictionaryEntries());

  common::AlwaysTrue filter;
  dwio::common::ExtractToReader extractValues(reader);
  DecoderVisitor<
      int32_t,
      common::AlwaysTrue,
      dwio::common::ExtractToReader,
      /*isDense=*/true>
      visitor(filter, reader, rows, extractValues);
  auto params = makeReadWithVisitorParams(visitor, rows, pool());

  callReadIndicesWithVisitor<std::string_view>(*encoding, visitor, params);

  ASSERT_EQ(reader->numValues(), kRows);
  const auto* indices = reader->rawIndices();
  for (int i = 0; i < kRows; ++i) {
    if (i % 5 == 0) {
      continue;
    }
    ASSERT_GE(indices[i], 0) << "row " << i;
    ASSERT_LT(indices[i], static_cast<int32_t>(alphabetSize)) << "row " << i;
    EXPECT_EQ(alphabet[indices[i]], kAlphabet[i % 3]) << "row " << i;
  }
}

// ===========================================================================
// Test: readIndicesWithVisitor with a value exclusively in null-masked rows.
// Verifies that the dictionary excludes "delta" which only appears at null
// positions (rows 0, 4, 8, ...) and that indices correctly map to the
// 3-entry non-null alphabet.
// ===========================================================================
TEST_F(ReadWithVisitorTest, readIndicesWithVisitorNullableAlphabetValue) {
  constexpr int kRows = 20;
  // "delta" appears only at rows 0,4,8,12,16 which are all null.
  // Non-null rows see only "alpha", "bravo", "charlie".
  constexpr std::string_view kValues[] = {"delta", "alpha", "bravo", "charlie"};
  auto isNull = [](auto i) { return i % 4 == 0; };

  auto input = makeRowVector({makeFlatVector<StringView>(
      kRows, [&](auto i) { return StringView(kValues[i % 4]); }, isNull)});
  auto rowType = asRowType(input->type());
  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  auto root = buildReader(*ctx, rowType, *scanSpec);

  auto* structReader =
      dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(root.get());
  auto* reader =
      static_cast<StringColumnReaderTestAccessor*>(structReader->children()[0]);
  ASSERT_NE(reader, nullptr);

  std::vector<vector_size_t> rowVec(kRows);
  std::iota(rowVec.begin(), rowVec.end(), 0);
  RowSet rows(rowVec.data(), rowVec.size());
  reader->doPrepareReadAsIndices(0, rows, nullptr);

  // Build encoding manually with only non-null values.
  nimble::Vector<std::string_view> nonNullVec{pool()};
  for (int i = 0; i < kRows; ++i) {
    if (!isNull(i)) {
      nonNullVec.push_back(kValues[i % 4]);
    }
  }
  auto nonNullSpan =
      std::span<const std::string_view>(nonNullVec.data(), nonNullVec.size());
  nimble::EncodingSelection<std::string_view> valSelection{
      {.encodingType = nimble::EncodingType::Dictionary},
      nimble::Statistics<std::string_view>::create(nonNullSpan),
      std::make_unique<TrivialNestedPolicy<std::string_view>>()};
  Buffer valBuffer(*pool());
  auto serializedValues = nimble::DictionaryEncoding<std::string_view>::encode(
      valSelection, nonNullSpan, valBuffer);

  nimble::Vector<bool> nullBits{pool()};
  for (int i = 0; i < kRows; ++i) {
    nullBits.push_back(!isNull(i));
  }
  auto nullSpan = std::span<const bool>(nullBits.data(), nullBits.size());
  nimble::EncodingSelection<bool> nullSelection{
      {.encodingType = nimble::EncodingType::Trivial},
      nimble::Statistics<bool>::create(nullSpan),
      std::make_unique<TrivialNestedPolicy<bool>>()};
  Buffer nullBuffer(*pool());
  auto serializedNulls = nimble::TrivialEncoding<bool>::encode(
      nullSelection, nullSpan, nullBuffer);

  const uint32_t encodingSize = nimble::EncodingPrefix::kFixedPrefixSize + 4 +
      serializedValues.size() + serializedNulls.size();
  Buffer assemblyBuffer(*pool());
  char* reserved = assemblyBuffer.reserve(encodingSize);
  char* pos = reserved;
  nimble::encoding::writeChar(
      static_cast<char>(nimble::EncodingType::Nullable), pos);
  nimble::encoding::writeChar(static_cast<char>(nimble::DataType::String), pos);
  nimble::encoding::writeUint32(kRows, pos);
  nimble::encoding::writeString(serializedValues, pos);
  nimble::encoding::writeBytes(serializedNulls, pos);

  std::vector<velox::BufferPtr> stringBuffers;
  auto encoding = nimble::EncodingFactory().create(
      *pool(),
      std::string_view(reserved, encodingSize),
      [&](uint32_t size) {
        stringBuffers.push_back(
            velox::AlignedBuffer::allocate<char>(size, pool()));
        return stringBuffers.back()->asMutable<void>();
      },
      nimble::Encoding::Options{});

  ASSERT_TRUE(encoding->isNullable());
  ASSERT_TRUE(encoding->dictionaryEnabled());
  // Dictionary should have 3 entries (alpha, bravo, charlie), NOT 4.
  // "delta" only appeared in null rows and was excluded.
  EXPECT_EQ(encoding->dictionarySize(), 3);

  const auto* alphabet =
      static_cast<const std::string_view*>(encoding->dictionaryEntries());
  std::set<std::string_view> alphabetSet(
      alphabet, alphabet + encoding->dictionarySize());
  EXPECT_FALSE(alphabetSet.count("delta"))
      << "Dictionary should not contain null-masked-only value";
  EXPECT_TRUE(alphabetSet.count("alpha"));
  EXPECT_TRUE(alphabetSet.count("bravo"));
  EXPECT_TRUE(alphabetSet.count("charlie"));

  common::AlwaysTrue filter;
  dwio::common::ExtractToReader extractValues(reader);
  DecoderVisitor<
      int32_t,
      common::AlwaysTrue,
      dwio::common::ExtractToReader,
      /*isDense=*/true>
      visitor(filter, reader, rows, extractValues);
  auto params = makeReadWithVisitorParams(visitor, rows, pool());

  callReadIndicesWithVisitor<std::string_view>(*encoding, visitor, params);

  ASSERT_EQ(reader->numValues(), kRows);
  const auto* indices = reader->rawIndices();
  for (int i = 0; i < kRows; ++i) {
    if (isNull(i)) {
      continue;
    }
    ASSERT_GE(indices[i], 0) << "row " << i;
    ASSERT_LT(indices[i], 3) << "row " << i;
    EXPECT_EQ(alphabet[indices[i]], kValues[i % 4]) << "row " << i;
  }
}

// ===========================================================================
// Test: Fuzz readIndicesWithVisitor on NullableEncoding<DictionaryEncoding>.
// ===========================================================================
TEST_F(ReadWithVisitorTest, fuzzReadIndicesWithVisitorNullable) {
  auto seed = folly::Random::rand32();
  LOG(INFO) << "seed: " << seed;
  std::mt19937 rng(seed);

  constexpr int kNumRuns = 10;

  for (int run = 0; run < kNumRuns; ++run) {
    const int numRows = 20 + rng() % 100;
    const int cardinality = 2 + rng() % 8;

    SCOPED_TRACE(fmt::format("run={} seed={} numRows={}", run, seed, numRows));

    std::vector<std::string> stringPool;
    for (int j = 0; j < cardinality; ++j) {
      int len = rng() % 20;
      std::string s = fmt::format("{}:", j);
      for (int k = 0; k < len; ++k) {
        s += static_cast<char>('a' + rng() % 26);
      }
      stringPool.push_back(std::move(s));
    }

    std::vector<std::string_view> data;
    nimble::Vector<bool> nullBits{pool()};
    data.reserve(numRows);
    for (int i = 0; i < numRows; ++i) {
      bool isNull = (rng() % 5 == 0);
      nullBits.push_back(!isNull);
      data.push_back(stringPool[rng() % stringPool.size()]);
    }

    nimble::Vector<std::string_view> nonNullVec{pool()};
    for (int i = 0; i < numRows; ++i) {
      if (nullBits[i]) {
        nonNullVec.push_back(data[i]);
      }
    }

    if (nonNullVec.empty()) {
      continue;
    }

    auto input = makeRowVector({makeFlatVector<StringView>(
        numRows,
        [&](auto i) { return StringView(data[i]); },
        [&](auto i) { return !nullBits[i]; })});
    auto rowType = asRowType(input->type());
    auto ctx = makeFileContext(input);
    auto scanSpec = std::make_shared<common::ScanSpec>("root");
    scanSpec->addAllChildFields(*rowType);
    auto root = buildReader(*ctx, rowType, *scanSpec);

    auto* structReader =
        dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(
            root.get());
    auto* reader = static_cast<StringColumnReaderTestAccessor*>(
        structReader->children()[0]);

    std::vector<vector_size_t> rowVec(numRows);
    std::iota(rowVec.begin(), rowVec.end(), 0);
    RowSet rows(rowVec.data(), rowVec.size());
    reader->doPrepareReadAsIndices(0, rows, nullptr);

    auto nonNullSpan =
        std::span<const std::string_view>(nonNullVec.data(), nonNullVec.size());
    nimble::EncodingSelection<std::string_view> valSelection{
        {.encodingType = nimble::EncodingType::Dictionary},
        nimble::Statistics<std::string_view>::create(nonNullSpan),
        std::make_unique<TrivialNestedPolicy<std::string_view>>()};
    Buffer valBuffer(*this->pool());
    auto serializedValues =
        nimble::DictionaryEncoding<std::string_view>::encode(
            valSelection, nonNullSpan, valBuffer);

    auto nullSpan = std::span<const bool>(nullBits.data(), nullBits.size());
    nimble::EncodingSelection<bool> nullSelection{
        {.encodingType = nimble::EncodingType::Trivial},
        nimble::Statistics<bool>::create(nullSpan),
        std::make_unique<TrivialNestedPolicy<bool>>()};
    Buffer nullBuffer(*this->pool());
    auto serializedNulls = nimble::TrivialEncoding<bool>::encode(
        nullSelection, nullSpan, nullBuffer);

    const uint32_t encodingSize = nimble::EncodingPrefix::kFixedPrefixSize + 4 +
        serializedValues.size() + serializedNulls.size();
    Buffer assemblyBuffer(*this->pool());
    char* reserved = assemblyBuffer.reserve(encodingSize);
    char* pos = reserved;
    nimble::encoding::writeChar(
        static_cast<char>(nimble::EncodingType::Nullable), pos);
    nimble::encoding::writeChar(
        static_cast<char>(nimble::DataType::String), pos);
    nimble::encoding::writeUint32(numRows, pos);
    nimble::encoding::writeString(serializedValues, pos);
    nimble::encoding::writeBytes(serializedNulls, pos);

    std::vector<velox::BufferPtr> stringBuffers;
    auto encoding = nimble::EncodingFactory().create(
        *this->pool(),
        std::string_view(reserved, encodingSize),
        [&](uint32_t size) {
          stringBuffers.push_back(
              velox::AlignedBuffer::allocate<char>(size, this->pool()));
          return stringBuffers.back()->asMutable<void>();
        },
        nimble::Encoding::Options{});

    ASSERT_TRUE(encoding->isNullable());
    ASSERT_TRUE(encoding->dictionaryEnabled());
    const auto alphabetSize = encoding->dictionarySize();
    const auto* alphabet =
        static_cast<const std::string_view*>(encoding->dictionaryEntries());

    common::AlwaysTrue filter;
    dwio::common::ExtractToReader extractValues(reader);
    DecoderVisitor<
        int32_t,
        common::AlwaysTrue,
        dwio::common::ExtractToReader,
        /*isDense=*/true>
        visitor(filter, reader, rows, extractValues);
    auto params = makeReadWithVisitorParams(visitor, rows, this->pool());

    callReadIndicesWithVisitor<std::string_view>(*encoding, visitor, params);

    ASSERT_EQ(reader->numValues(), numRows);
    const auto* indices = reader->rawIndices();
    for (int i = 0; i < numRows; ++i) {
      if (!nullBits[i]) {
        continue;
      }
      ASSERT_GE(indices[i], 0) << "row " << i;
      ASSERT_LT(indices[i], static_cast<int32_t>(alphabetSize)) << "row " << i;
      EXPECT_EQ(alphabet[indices[i]], data[i]) << "row " << i;
    }
  }
}

// ===========================================================================
// Test: Dictionary-encoded string data read through the flat path.
// Verifies that DictionaryEncoding::readWithVisitor correctly decodes
// dictionary indices → alphabet lookup → StringView output.
// ===========================================================================
TEST_F(ReadWithVisitorTest, stringDictionaryEncoded) {
  constexpr int kRows = 100;
  constexpr std::string_view kExpected[] = {"alpha", "bravo", "charlie"};
  auto input = makeRowVector({makeFlatVector<StringView>(
      kRows, [&](auto i) { return StringView(kExpected[i % 3]); })});
  auto rowType = asRowType(input->type());

  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(
      std::make_unique<common::AlwaysTrue>());

  auto root = buildReader(*ctx, rowType, *scanSpec);
  auto* child = readColumn(root.get(), kRows);

  ASSERT_EQ(child->numValues(), kRows);
  auto values = getValues<StringView>(child);
  for (int i = 0; i < kRows; ++i) {
    EXPECT_EQ(
        std::string_view(values[i].data(), values[i].size()), kExpected[i % 3])
        << "row " << i;
  }
}

// ===========================================================================
// Test: Nullable dictionary-encoded string data.
// Verifies correct value output when NullableEncoding wraps DictionaryEncoding.
// ===========================================================================
TEST_F(ReadWithVisitorTest, stringDictionaryEncodedNullable) {
  constexpr int kRows = 100;
  constexpr std::string_view kExpected[] = {"x", "y", "z"};
  auto input = makeRowVector({makeFlatVector<StringView>(
      kRows,
      [&](auto i) { return StringView(kExpected[i % 3]); },
      nullEvery(7))});
  auto rowType = asRowType(input->type());

  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(
      std::make_unique<common::AlwaysTrue>());

  auto root = buildReader(*ctx, rowType, *scanSpec);
  auto* child = readColumn(root.get(), kRows);

  ASSERT_EQ(child->numValues(), kRows);
  auto values = getValues<StringView>(child);
  for (int i = 0; i < kRows; ++i) {
    if (i % 7 == 0) {
      continue;
    }
    EXPECT_EQ(
        std::string_view(values[i].data(), values[i].size()), kExpected[i % 3])
        << "row " << i;
  }
}

// ===========================================================================
// Test: Fuzz string data with VectorFuzzer — exercises DictionaryEncoding
// readWithVisitor with randomized alphabet content and null patterns.
// ===========================================================================
TEST_F(ReadWithVisitorTest, fuzzStringDictionaryEncoded) {
  auto seed = folly::Random::rand32();
  LOG(INFO) << "seed: " << seed;

  constexpr int kNumRuns = 10;

  for (int run = 0; run < kNumRuns; ++run) {
    auto runSeed = seed + run;
    velox::VectorFuzzer::Options opts;
    opts.vectorSize = 50 + runSeed % 200;
    opts.nullRatio = (runSeed % 3 == 0) ? 0.0 : 0.2;
    opts.stringLength = 1 + runSeed % 20;
    opts.stringVariableLength = true;
    velox::VectorFuzzer fuzzer(opts, pool(), runSeed);

    SCOPED_TRACE(
        fmt::format(
            "run={} seed={} vectorSize={} nullRatio={}",
            run,
            runSeed,
            opts.vectorSize,
            opts.nullRatio));

    auto c0 = fuzzer.fuzzFlat(velox::VARCHAR());
    auto input = makeRowVector({c0});
    auto rowType = asRowType(input->type());

    auto ctx = makeFileContext(input);
    auto scanSpec = std::make_shared<common::ScanSpec>("root");
    scanSpec->addAllChildFields(*rowType);
    scanSpec->childByName("c0")->setFilter(
        std::make_unique<common::AlwaysTrue>());

    auto root = buildReader(*ctx, rowType, *scanSpec);
    auto* child = readColumn(root.get(), opts.vectorSize);

    // Build expected values from the input vector (AlwaysTrue passes all rows).
    auto* flat = c0->asFlatVector<StringView>();
    int expectedCount = opts.vectorSize;
    ASSERT_EQ(child->numValues(), expectedCount);

    auto values = getValues<StringView>(child);
    for (int i = 0; i < expectedCount; ++i) {
      if (flat->isNullAt(i)) {
        continue;
      }
      auto expected = flat->valueAt(i);
      EXPECT_EQ(
          std::string_view(values[i].data(), values[i].size()),
          std::string_view(expected.data(), expected.size()))
          << "row " << i;
    }
  }
}

// ===========================================================================
// MainlyConstant dictionary API tests
// ===========================================================================

// Verifies dictionaryEnabled/dictionarySize/dictionaryEntry on
// MC<Dict<string>>. The combined alphabet is [innerAlphabet..., commonValue].
TEST_F(ReadWithVisitorTest, mainlyConstantDictionaryApiString) {
  constexpr int kRows = 100;
  const std::string_view commonValue = "common_value_long_string";
  const std::string_view otherValues[] = {"alpha", "bravo", "charlie"};

  std::vector<std::string_view> data(kRows, commonValue);
  for (int i = 0; i < kRows; i += 10) {
    data[i] = otherValues[(i / 10) % 3];
  }

  auto encoding = encodeMainlyConstantDictionary<std::string_view>(data);

  ASSERT_EQ(encoding->encodingType(), EncodingType::MainlyConstant);
  ASSERT_TRUE(encoding->dictionaryEnabled());

  const auto alphabetSize = encoding->dictionarySize();
  EXPECT_EQ(alphabetSize, 4);

  std::set<std::string> entries;
  for (uint32_t i = 0; i < alphabetSize; ++i) {
    const auto* entry =
        static_cast<const std::string_view*>(encoding->dictionaryEntry(i));
    entries.insert(std::string(*entry));
  }
  EXPECT_TRUE(entries.count("alpha"));
  EXPECT_TRUE(entries.count("bravo"));
  EXPECT_TRUE(entries.count("charlie"));
  EXPECT_TRUE(entries.count(std::string(commonValue)));
}

// Verifies dictionaryEnabled/dictionarySize/dictionaryEntry on MC<Dict<int64>>.
TEST_F(ReadWithVisitorTest, mainlyConstantDictionaryApiInteger) {
  constexpr int kRows = 100;
  constexpr int64_t commonValue = 42;

  std::vector<int64_t> data(kRows, commonValue);
  for (int i = 0; i < kRows; i += 10) {
    data[i] = 100 + (i / 10) % 3;
  }

  Buffer buffer(*pool());
  auto encoding = createFromCustomLayout<int64_t>(
      MainlyConstantEnc{.otherValues = DictionaryEnc{}}, data, *pool(), buffer);

  ASSERT_EQ(encoding->encodingType(), EncodingType::MainlyConstant);
  ASSERT_TRUE(encoding->dictionaryEnabled());

  const auto alphabetSize = encoding->dictionarySize();
  EXPECT_EQ(alphabetSize, 4);

  std::set<int64_t> entries;
  for (uint32_t i = 0; i < alphabetSize; ++i) {
    const auto* entry =
        static_cast<const int64_t*>(encoding->dictionaryEntry(i));
    entries.insert(*entry);
  }
  EXPECT_TRUE(entries.count(100));
  EXPECT_TRUE(entries.count(101));
  EXPECT_TRUE(entries.count(102));
  EXPECT_TRUE(entries.count(commonValue));
}

// Verifies that MC without Dict inner encoding returns dictionaryEnabled=false.
TEST_F(ReadWithVisitorTest, mainlyConstantNoDictionaryApi) {
  constexpr int kRows = 100;
  std::vector<int64_t> data(kRows, 42);
  for (int i = 0; i < kRows; i += 10) {
    data[i] = 100 + i;
  }

  Buffer buffer(*pool());
  auto encoding = createFromCustomLayout<int64_t>(
      MainlyConstantEnc{}, data, *pool(), buffer);

  ASSERT_EQ(encoding->encodingType(), EncodingType::MainlyConstant);
  EXPECT_FALSE(encoding->dictionaryEnabled());
}

// Fuzz readIndicesWithVisitor for MC→Dict string encoding.
TEST_F(ReadWithVisitorTest, fuzzReadIndicesWithVisitorMainlyConstantString) {
  auto seed = folly::Random::rand32();
  LOG(INFO) << "seed: " << seed;
  std::mt19937 rng(seed);

  constexpr int kNumRuns = 10;

  for (int run = 0; run < kNumRuns; ++run) {
    const int numRows = 20 + rng() % 200;
    const int cardinality = 2 + rng() % 6;
    const int commonPct = 70 + rng() % 25;

    SCOPED_TRACE(
        fmt::format(
            "run={} seed={} numRows={} cardinality={} commonPct={}",
            run,
            seed,
            numRows,
            cardinality,
            commonPct));

    std::vector<std::string> otherPool;
    for (int j = 0; j < cardinality; ++j) {
      int len = 1 + rng() % 20;
      std::string s;
      for (int k = 0; k < len; ++k) {
        s += static_cast<char>('a' + rng() % 26);
      }
      otherPool.push_back(std::move(s));
    }
    int commonLen = 10 + rng() % 40;
    std::string commonValue(commonLen, 'x' + rng() % 3);

    std::vector<std::string_view> data;
    std::vector<std::string> storage;
    storage.reserve(numRows);
    data.reserve(numRows);
    for (int i = 0; i < numRows; ++i) {
      if (static_cast<int>(rng() % 100) < commonPct) {
        storage.push_back(commonValue);
      } else {
        storage.push_back(otherPool[rng() % otherPool.size()]);
      }
      data.push_back(storage.back());
    }

    auto input = makeRowVector({makeFlatVector<StringView>(
        numRows, [&](auto i) { return StringView(data[i]); })});
    auto rowType = asRowType(input->type());
    auto ctx = makeFileContext(input);
    auto scanSpec = std::make_shared<common::ScanSpec>("root");
    scanSpec->addAllChildFields(*rowType);
    auto root = buildReader(*ctx, rowType, *scanSpec);

    auto* structReader =
        dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(
            root.get());
    auto* reader = static_cast<StringColumnReaderTestAccessor*>(
        structReader->children()[0]);

    std::vector<vector_size_t> rowVec(numRows);
    std::iota(rowVec.begin(), rowVec.end(), 0);
    RowSet rows(rowVec.data(), rowVec.size());
    reader->doPrepareReadAsIndices(0, rows, nullptr);

    auto encoding = encodeMainlyConstantDictionary<std::string_view>(
        std::vector<std::string_view>(data.begin(), data.end()));

    ASSERT_TRUE(encoding->dictionaryEnabled());
    auto alphabet =
        buildEncodingDictionaryAlphabet<std::string_view>(encoding.get());

    common::AlwaysTrue filter;
    dwio::common::ExtractToReader extractValues(reader);
    DecoderVisitor<
        int32_t,
        common::AlwaysTrue,
        dwio::common::ExtractToReader,
        /*isDense=*/true>
        visitor(filter, reader, rows, extractValues);
    auto params = makeReadWithVisitorParams(visitor, rows, pool());

    callReadIndicesWithVisitor<std::string_view>(*encoding, visitor, params);

    ASSERT_EQ(reader->numValues(), numRows);
    const auto* indices = reader->rawIndices();
    for (int i = 0; i < numRows; ++i) {
      ASSERT_GE(indices[i], 0) << "row " << i;
      ASSERT_LT(indices[i], static_cast<int32_t>(alphabet.size()))
          << "row " << i;
      EXPECT_EQ(alphabet[indices[i]], data[i]) << "row " << i;
    }
  }
}

// Verifies that numValues() after readIndicesWithVisitor on MC→Dict equals
// the total row count, not just the inner non-common count. The inner
// encoding's bulkScan calls addNumValues with the non-common count; MC must
// adjust to the full count.
TEST_F(ReadWithVisitorTest, numValuesAfterMainlyConstantReadIndices) {
  constexpr int kRows = 50;
  const std::string_view commonValue = "COMMON_VALUE_STRING";
  const std::string_view otherValues[] = {"alpha", "bravo", "charlie"};

  std::vector<std::string_view> data;
  data.reserve(kRows);
  int numCommon = 0;
  for (int i = 0; i < kRows; ++i) {
    if (i % 5 != 0) {
      data.push_back(commonValue);
      ++numCommon;
    } else {
      data.push_back(otherValues[i % 3]);
    }
  }
  const int numNonCommon = kRows - numCommon;
  ASSERT_GT(numCommon, 0);
  ASSERT_GT(numNonCommon, 0);

  auto input = makeRowVector({makeFlatVector<StringView>(
      kRows, [&](auto i) { return StringView(data[i]); })});
  auto rowType = asRowType(input->type());
  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  auto root = buildReader(*ctx, rowType, *scanSpec);

  auto* structReader =
      dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(root.get());
  auto* reader =
      static_cast<StringColumnReaderTestAccessor*>(structReader->children()[0]);

  std::vector<vector_size_t> rowVec(kRows);
  std::iota(rowVec.begin(), rowVec.end(), 0);
  RowSet rows(rowVec.data(), rowVec.size());
  reader->doPrepareReadAsIndices(0, rows, nullptr);

  auto encoding = encodeMainlyConstantDictionary<std::string_view>(
      std::vector<std::string_view>(data.begin(), data.end()));
  ASSERT_TRUE(encoding->dictionaryEnabled());

  common::AlwaysTrue filter;
  dwio::common::ExtractToReader extractValues(reader);
  DecoderVisitor<
      int32_t,
      common::AlwaysTrue,
      dwio::common::ExtractToReader,
      /*isDense=*/true>
      visitor(filter, reader, rows, extractValues);
  auto params = makeReadWithVisitorParams(visitor, rows, pool());

  ASSERT_EQ(reader->numValues(), 0);
  callReadIndicesWithVisitor<std::string_view>(*encoding, visitor, params);

  // numValues must equal kRows (all rows), not just numNonCommon
  // (what the inner Dict encoding's bulkScan wrote via addNumValues).
  EXPECT_EQ(reader->numValues(), kRows)
      << "numValues should be total rows (" << kRows
      << "), not just non-common rows (" << numNonCommon << ")";
}

// ===========================================================================
// Tests for detail::readDenseMaterializedIndices and
// detail::readSparseMaterializedIndices helper functions.
// ===========================================================================

// Verifies that readDenseMaterializedIndices writes correct dictionary indices
// to rawValues_ and updates visitor state (numValues, rowIndex).
TEST_F(ReadWithVisitorTest, readDenseMaterializedIndicesNoNulls) {
  constexpr int kRows = 100;
  constexpr int64_t kDistinct[] = {10, 20, 30};

  // Build data with 3 distinct values cycling.
  std::vector<int64_t> data(kRows);
  for (int i = 0; i < kRows; ++i) {
    data[i] = kDistinct[i % 3];
  }

  // Create reader infrastructure.
  auto input = makeRowVector(
      {makeFlatVector<int64_t>(kRows, [&](auto i) { return data[i]; })});
  auto rowType = asRowType(input->type());
  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(
      std::make_unique<common::AlwaysTrue>());
  auto root = buildReader(*ctx, rowType, *scanSpec);

  auto* structReader =
      dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(root.get());
  auto* reader = static_cast<IntegerColumnReaderTestAccessor*>(
      dynamic_cast<IntegerColumnReader*>(structReader->children()[0]));
  ASSERT_NE(reader, nullptr);

  std::vector<vector_size_t> rowVec(kRows);
  std::iota(rowVec.begin(), rowVec.end(), 0);
  RowSet rows(rowVec.data(), rowVec.size());
  reader->doPrepareRead<int32_t>(0, rows, nullptr);

  // Encode as DictionaryEncoding independently.
  Buffer buffer(*pool());
  auto encoding =
      createFromCustomLayout<int64_t>(DictionaryEnc{}, data, *pool(), buffer);
  ASSERT_TRUE(encoding->dictionaryEnabled());
  const auto* alphabet =
      static_cast<const int64_t*>(encoding->dictionaryEntries());
  const auto alphabetSize = encoding->dictionarySize();

  // Build visitor.
  common::AlwaysTrue filter;
  dwio::common::ExtractToReader extractValues(reader);
  constexpr bool kIsDense = true;
  DecoderVisitor<
      int32_t,
      common::AlwaysTrue,
      dwio::common::ExtractToReader,
      kIsDense>
      visitor(filter, reader, rows, extractValues);

  // Verify numValues is 0 before the call.
  ASSERT_EQ(reader->numValues(), 0);

  // Call the helper with no nulls.
  ReadWithVisitorParams params{};
  params.prepareResultNulls = [] {};
  detail::readDenseMaterializedIndices(
      *encoding,
      visitor,
      params,
      /*rawNulls=*/nullptr,
      /*numReadRows=*/kRows,
      /*numNonNulls=*/kRows);

  // Verify numValues was updated by the helper.
  EXPECT_EQ(reader->numValues(), kRows);

  // Verify indices in rawValues_.
  const auto* indices = reader->rawIndices();
  for (int i = 0; i < kRows; ++i) {
    SCOPED_TRACE(fmt::format("row {}", i));
    ASSERT_GE(indices[i], 0);
    ASSERT_LT(indices[i], static_cast<int32_t>(alphabetSize));
    EXPECT_EQ(alphabet[indices[i]], data[i]);
  }
}

// Verifies that readDenseMaterializedIndices correctly scatters indices when
// a null bitmap is present (every 5th row null). Non-null positions should
// have correct indices; null positions are gaps.
TEST_F(ReadWithVisitorTest, readDenseMaterializedIndicesWithNulls) {
  constexpr int kRows = 100;
  constexpr int64_t kDistinct[] = {10, 20, 30};

  // Build data with 3 distinct values cycling.
  std::vector<int64_t> data(kRows);
  for (int i = 0; i < kRows; ++i) {
    data[i] = kDistinct[i % 3];
  }

  // Build null bitmap: every 5th row is null.
  auto nulls = velox::allocateNulls(kRows, pool(), velox::bits::kNotNull);
  auto* rawNulls = nulls->asMutable<uint64_t>();
  int numNonNull = 0;
  for (int i = 0; i < kRows; ++i) {
    if (i % 5 == 0) {
      velox::bits::setNull(rawNulls, i);
    } else {
      ++numNonNull;
    }
  }

  // Build non-null-only data for encoding.
  std::vector<int64_t> nonNullData;
  nonNullData.reserve(numNonNull);
  for (int i = 0; i < kRows; ++i) {
    if (i % 5 != 0) {
      nonNullData.push_back(data[i]);
    }
  }

  // Create reader infrastructure.
  auto input = makeRowVector(
      {makeFlatVector<int64_t>(kRows, [&](auto i) { return data[i]; })});
  auto rowType = asRowType(input->type());
  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(
      std::make_unique<common::AlwaysTrue>());
  auto root = buildReader(*ctx, rowType, *scanSpec);

  auto* structReader =
      dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(root.get());
  auto* reader = static_cast<IntegerColumnReaderTestAccessor*>(
      dynamic_cast<IntegerColumnReader*>(structReader->children()[0]));
  ASSERT_NE(reader, nullptr);

  std::vector<vector_size_t> rowVec(kRows);
  std::iota(rowVec.begin(), rowVec.end(), 0);
  RowSet rows(rowVec.data(), rowVec.size());
  reader->doPrepareRead<int32_t>(0, rows, nullptr);

  // Encode only non-null values as DictionaryEncoding.
  Buffer buffer(*pool());
  auto encoding = createFromCustomLayout<int64_t>(
      DictionaryEnc{}, nonNullData, *pool(), buffer);
  ASSERT_TRUE(encoding->dictionaryEnabled());
  const auto* alphabet =
      static_cast<const int64_t*>(encoding->dictionaryEntries());
  const auto alphabetSize = encoding->dictionarySize();

  // Build visitor.
  common::AlwaysTrue filter;
  dwio::common::ExtractToReader extractValues(reader);
  constexpr bool kIsDense = true;
  DecoderVisitor<
      int32_t,
      common::AlwaysTrue,
      dwio::common::ExtractToReader,
      kIsDense>
      visitor(filter, reader, rows, extractValues);

  ASSERT_EQ(reader->numValues(), 0);

  // Call the helper with nulls. prepareResultNulls must mirror what
  // ChunkedDecoder wires up in production: the dense index path materializes
  // nulls into the read-range bitmap only, so it needs an allocated,
  // output-indexed result-nulls buffer to copy them into whenever
  // returnReaderNulls_ is false -- as it is here, the scan spec carries a
  // filter.
  ReadWithVisitorParams params{};
  params.prepareResultNulls = [&] {
    reader->prepareNulls(rows, /*hasNulls=*/true, /*extraRows=*/8);
  };
  detail::readDenseMaterializedIndices(
      *encoding,
      visitor,
      params,
      rawNulls,
      /*numReadRows=*/kRows,
      /*numNonNulls=*/numNonNull);

  // Verify numValues was updated by the helper.
  EXPECT_EQ(reader->numValues(), kRows);

  // Verify non-null positions have correct indices.
  const auto* indices = reader->rawIndices();
  for (int i = 0; i < kRows; ++i) {
    if (i % 5 == 0) {
      continue;
    }
    SCOPED_TRACE(fmt::format("row {}", i));
    ASSERT_GE(indices[i], 0);
    ASSERT_LT(indices[i], static_cast<int32_t>(alphabetSize));
    EXPECT_EQ(alphabet[indices[i]], data[i]);
  }
}

// Verifies that readSparseMaterializedIndices materializes and gathers the
// correct indices for a sparse (non-dense) row set, and updates visitor state.
TEST_F(ReadWithVisitorTest, readSparseMaterializedIndices) {
  constexpr int kTotalRows = 30;
  constexpr int64_t kDistinct[] = {10, 20, 30};

  // Build data with 3 distinct values cycling.
  std::vector<int64_t> data(kTotalRows);
  for (int i = 0; i < kTotalRows; ++i) {
    data[i] = kDistinct[i % 3];
  }

  // Create reader infrastructure.
  auto input = makeRowVector(
      {makeFlatVector<int64_t>(kTotalRows, [&](auto i) { return data[i]; })});
  auto rowType = asRowType(input->type());
  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(
      std::make_unique<common::AlwaysTrue>());
  auto root = buildReader(*ctx, rowType, *scanSpec);

  auto* structReader =
      dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(root.get());
  auto* reader = static_cast<IntegerColumnReaderTestAccessor*>(
      dynamic_cast<IntegerColumnReader*>(structReader->children()[0]));
  ASSERT_NE(reader, nullptr);

  // Sparse row set: rows [2, 5, 8].
  std::vector<vector_size_t> sparseRows = {2, 5, 8};
  RowSet rows(sparseRows.data(), sparseRows.size());
  reader->doPrepareRead<int32_t>(0, rows, nullptr);

  // Encode as DictionaryEncoding.
  Buffer buffer(*pool());
  auto encoding =
      createFromCustomLayout<int64_t>(DictionaryEnc{}, data, *pool(), buffer);
  ASSERT_TRUE(encoding->dictionaryEnabled());
  const auto* alphabet =
      static_cast<const int64_t*>(encoding->dictionaryEntries());
  const auto alphabetSize = encoding->dictionarySize();

  // Build visitor with sparse (non-dense) rows.
  common::AlwaysTrue filter;
  dwio::common::ExtractToReader extractValues(reader);
  constexpr bool kIsDense = false;
  DecoderVisitor<
      int32_t,
      common::AlwaysTrue,
      dwio::common::ExtractToReader,
      kIsDense>
      visitor(filter, reader, rows, extractValues);
  auto params = makeReadWithVisitorParams(visitor, rows, pool());

  ASSERT_EQ(reader->numValues(), 0);

  // Call the helper.
  std::vector<uint32_t> scratchBuffer(kTotalRows);
  detail::readSparseMaterializedIndices(
      *encoding,
      visitor,
      params.numScanned,
      params.prepareResultNulls,
      /*rawNulls=*/nullptr,
      /*numReadRows=*/kTotalRows,
      /*numNonNulls=*/kTotalRows,
      scratchBuffer.data());

  // Verify numValues was updated by the helper.
  EXPECT_EQ(reader->numValues(), static_cast<int32_t>(sparseRows.size()));

  // Verify gathered indices match the selected rows.
  const auto* indices = reader->rawIndices();
  for (int i = 0; i < static_cast<int>(sparseRows.size()); ++i) {
    SCOPED_TRACE(fmt::format("sparse index {} (row {})", i, sparseRows[i]));
    ASSERT_GE(indices[i], 0);
    ASSERT_LT(indices[i], static_cast<int32_t>(alphabetSize));
    EXPECT_EQ(alphabet[indices[i]], data[sparseRows[i]]);
  }
}

// Verifies that readSparseMaterializedIndices correctly skips null rows in a
// sparse row set. Null rows should not produce output values.
TEST_F(ReadWithVisitorTest, readSparseMaterializedIndicesWithNulls) {
  constexpr int kTotalRows = 30;
  constexpr int64_t kDistinct[] = {10, 20, 30};

  // Build data with 3 distinct values cycling.
  std::vector<int64_t> data(kTotalRows);
  for (int i = 0; i < kTotalRows; ++i) {
    data[i] = kDistinct[i % 3];
  }

  // Build null bitmap: rows 0, 5, 10, 15, 20, 25 are null.
  auto nulls = velox::allocateNulls(kTotalRows, pool(), velox::bits::kNotNull);
  auto* rawNulls = nulls->asMutable<uint64_t>();
  int numNonNull = 0;
  for (int i = 0; i < kTotalRows; ++i) {
    if (i % 5 == 0) {
      velox::bits::setNull(rawNulls, i);
    } else {
      ++numNonNull;
    }
  }

  // Build non-null-only data for encoding.
  std::vector<int64_t> nonNullData;
  nonNullData.reserve(numNonNull);
  for (int i = 0; i < kTotalRows; ++i) {
    if (i % 5 != 0) {
      nonNullData.push_back(data[i]);
    }
  }

  // Create reader infrastructure.
  auto input = makeRowVector(
      {makeFlatVector<int64_t>(kTotalRows, [&](auto i) { return data[i]; })});
  auto rowType = asRowType(input->type());
  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(
      std::make_unique<common::AlwaysTrue>());
  auto root = buildReader(*ctx, rowType, *scanSpec);

  auto* structReader =
      dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(root.get());
  auto* reader = static_cast<IntegerColumnReaderTestAccessor*>(
      dynamic_cast<IntegerColumnReader*>(structReader->children()[0]));
  ASSERT_NE(reader, nullptr);

  // Sparse row set: rows [2, 5, 8, 10, 13].
  // Row 5 and 10 are null; rows 2, 8, 13 are non-null.
  std::vector<vector_size_t> sparseRows = {2, 5, 8, 10, 13};
  RowSet rows(sparseRows.data(), sparseRows.size());
  reader->doPrepareRead<int32_t>(0, rows, nullptr);

  // Encode only non-null values as DictionaryEncoding.
  Buffer buffer(*pool());
  auto encoding = createFromCustomLayout<int64_t>(
      DictionaryEnc{}, nonNullData, *pool(), buffer);
  ASSERT_TRUE(encoding->dictionaryEnabled());
  const auto* alphabet =
      static_cast<const int64_t*>(encoding->dictionaryEntries());
  const auto alphabetSize = encoding->dictionarySize();

  // Build visitor with sparse (non-dense) rows.
  common::AlwaysTrue filter;
  dwio::common::ExtractToReader extractValues(reader);
  constexpr bool kIsDense = false;
  DecoderVisitor<
      int32_t,
      common::AlwaysTrue,
      dwio::common::ExtractToReader,
      kIsDense>
      visitor(filter, reader, rows, extractValues);
  auto params = makeReadWithVisitorParams(visitor, rows, pool());

  ASSERT_EQ(reader->numValues(), 0);

  // Call the helper.
  std::vector<uint32_t> scratchBuffer(numNonNull);
  detail::readSparseMaterializedIndices(
      *encoding,
      visitor,
      params.numScanned,
      params.prepareResultNulls,
      rawNulls,
      /*numReadRows=*/kTotalRows,
      /*numNonNulls=*/numNonNull,
      scratchBuffer.data());

  // Verify numValues was updated by the helper.
  EXPECT_EQ(reader->numValues(), static_cast<int32_t>(sparseRows.size()));

  // Verify gathered indices for non-null rows.
  const auto* indices = reader->rawIndices();
  for (int i = 0; i < static_cast<int>(sparseRows.size()); ++i) {
    const auto row = sparseRows[i];
    if (row % 5 == 0) {
      // Null row — skipped by readSparseMaterializedIndices.
      continue;
    }
    SCOPED_TRACE(fmt::format("sparse index {} (row {})", i, row));
    ASSERT_GE(indices[i], 0);
    ASSERT_LT(indices[i], static_cast<int32_t>(alphabetSize));
    EXPECT_EQ(alphabet[indices[i]], data[row]);
  }
}

// ===========================================================================
// SimdForBitpack column-reader coverage.
// ===========================================================================
TEST_F(ReadWithVisitorTest, encodingLevelSimdForBitpackBigintRangeSparse) {
  auto runForType = [&]<typename T>(T) {
    SCOPED_TRACE(fmt::format("type size = {}", sizeof(T)));
    constexpr int kRows = 500;
    constexpr int64_t kMinFilter = 20;
    constexpr int64_t kMaxFilter = 40;

    std::vector<T> data(kRows);
    for (int i = 0; i < kRows; ++i) {
      data[i] = static_cast<T>(10 + i % 64);
    }

    auto input = makeRowVector({makeFlatVector<T>(
        kRows, [](auto i) { return static_cast<T>(10 + i % 64); })});
    auto rowType = asRowType(input->type());
    auto ctx = makeFileContext(input);
    auto scanSpec = std::make_shared<common::ScanSpec>("root");
    scanSpec->addAllChildFields(*rowType);
    scanSpec->childByName("c0")->setFilter(
        std::make_unique<common::BigintRange>(kMinFilter, kMaxFilter, false));
    auto root = buildReader(*ctx, rowType, *scanSpec);

    auto* structReader =
        dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(
            root.get());
    auto* reader = static_cast<IntegerColumnReaderTestAccessor*>(
        dynamic_cast<IntegerColumnReader*>(structReader->children()[0]));
    ASSERT_NE(reader, nullptr);

    std::vector<vector_size_t> rowVec;
    for (int i = 0; i < kRows; i += 2) {
      rowVec.push_back(i);
    }
    RowSet rows(rowVec.data(), rowVec.size());

    reader->doPrepareRead<T>(0, rows, nullptr);

    Buffer buffer(*pool());
    const EncodingLayout layout{
        EncodingType::SimdForBitpack, {}, CompressionType::Uncompressed};
    auto encoding = createFromCustomLayout<T>(layout, data, *pool(), buffer);

    common::BigintRange filter(kMinFilter, kMaxFilter, false);
    dwio::common::ExtractToReader extractValues(reader);
    constexpr bool kIsDense = false;
    DecoderVisitor<
        T,
        common::BigintRange,
        dwio::common::ExtractToReader,
        kIsDense>
        visitor(filter, reader, rows, extractValues);
    auto params = makeReadWithVisitorParams(visitor, rows, pool());

    dispatchCallReadWithVisitor(*encoding, visitor, params);

    int expected = 0;
    for (int i = 0; i < kRows; i += 2) {
      if (data[i] >= kMinFilter && data[i] <= kMaxFilter) {
        ++expected;
      }
    }
    EXPECT_EQ(reader->numValues(), expected);

    auto values = getValues<T>(reader);
    for (int i = 0; i < reader->numValues(); ++i) {
      EXPECT_GE(values[i], static_cast<T>(kMinFilter));
      EXPECT_LE(values[i], static_cast<T>(kMaxFilter));
    }
  };

  runForType(int16_t{});
  runForType(int32_t{});
  runForType(int64_t{});
}

// ---------------------------------------------------------------------------
// BlockBitPackingEncoding<int32_t> + AlwaysTrue + dense + FAST PATH
// Exercises the dense bulkScan path that materializes directly into the
// output buffer (no temp buffer copy). Uses multi-chunk data (>1024 rows)
// with variable bit widths per chunk.
// ---------------------------------------------------------------------------
TEST_F(
    ReadWithVisitorTest,
    encodingLevelBlockBitPackingAlwaysTrueDenseInt32FastPath) {
  constexpr int kChunkSize = 1024;
  constexpr int kRows = kChunkSize * 3 + 500;

  std::vector<int32_t> data(kRows);
  // Chunk 0: narrow range [100, 103]
  for (int i = 0; i < kChunkSize; ++i) {
    data[i] = 100 + (i % 4);
  }
  // Chunk 1: wider range [0, 255]
  for (int i = kChunkSize; i < kChunkSize * 2; ++i) {
    data[i] = i % 256;
  }
  // Chunk 2: constant 42 (bitWidth=0)
  for (int i = kChunkSize * 2; i < kChunkSize * 3; ++i) {
    data[i] = 42;
  }
  // Chunk 3 (partial): range [0, 15]
  for (int i = kChunkSize * 3; i < kRows; ++i) {
    data[i] = i % 16;
  }

  auto input = makeRowVector(
      {makeFlatVector<int32_t>(kRows, [&](auto i) { return data[i]; })});
  auto rowType = asRowType(input->type());
  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(
      std::make_unique<common::AlwaysTrue>());
  auto root = buildReader(*ctx, rowType, *scanSpec);

  auto* structReader =
      dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(root.get());
  auto* reader = static_cast<IntegerColumnReaderTestAccessor*>(
      dynamic_cast<IntegerColumnReader*>(structReader->children()[0]));
  ASSERT_NE(reader, nullptr);

  std::vector<vector_size_t> rowVec(kRows);
  std::iota(rowVec.begin(), rowVec.end(), 0);
  RowSet rows(rowVec.data(), rowVec.size());

  reader->doPrepareRead<int32_t>(0, rows, nullptr);

  Buffer buffer(*pool());
  auto encoding = createFromCustomLayout<int32_t>(
      BlockBitPackingEnc{}, data, *pool(), buffer);

  common::AlwaysTrue filter;
  dwio::common::ExtractToReader extractValues(reader);
  constexpr bool kIsDense = true;
  DecoderVisitor<
      int32_t,
      common::AlwaysTrue,
      dwio::common::ExtractToReader,
      kIsDense>
      visitor(filter, reader, rows, extractValues);
  auto params = makeReadWithVisitorParams(visitor, rows, pool());

  dispatchCallReadWithVisitor(*encoding, visitor, params);

  EXPECT_EQ(reader->numValues(), kRows);
  auto values = getValues<int32_t>(reader);
  for (int i = 0; i < kRows; ++i) {
    EXPECT_EQ(values[i], data[i]) << "row " << i;
  }
}

// ---------------------------------------------------------------------------
// BlockBitPackingEncoding<int32_t> + AlwaysTrue + sparse + FAST PATH
// Exercises the sparse bulkScan path that batches selected rows by chunk,
// materializes each touched chunk range once, then scatters values.
// Selects every 3rd row across multiple chunks.
// ---------------------------------------------------------------------------
TEST_F(
    ReadWithVisitorTest,
    encodingLevelBlockBitPackingAlwaysTrueSparseInt32FastPath) {
  constexpr int kChunkSize = 1024;
  constexpr int kTotalRows = kChunkSize * 3;

  std::vector<int32_t> data(kTotalRows);
  // Chunk 0: narrow range
  for (int i = 0; i < kChunkSize; ++i) {
    data[i] = 1000 + (i % 8);
  }
  // Chunk 1: constant (bitWidth=0 path)
  for (int i = kChunkSize; i < kChunkSize * 2; ++i) {
    data[i] = 77;
  }
  // Chunk 2: wider range
  for (int i = kChunkSize * 2; i < kTotalRows; ++i) {
    data[i] = i % 512;
  }

  auto input = makeRowVector(
      {makeFlatVector<int32_t>(kTotalRows, [&](auto i) { return data[i]; })});
  auto rowType = asRowType(input->type());
  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(
      std::make_unique<common::AlwaysTrue>());
  auto root = buildReader(*ctx, rowType, *scanSpec);

  auto* structReader =
      dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(root.get());
  auto* reader = static_cast<IntegerColumnReaderTestAccessor*>(
      dynamic_cast<IntegerColumnReader*>(structReader->children()[0]));
  ASSERT_NE(reader, nullptr);

  // Every 3rd row — sparse and crosses chunk boundaries.
  std::vector<vector_size_t> rowVec;
  for (int i = 0; i < kTotalRows; i += 3) {
    rowVec.push_back(i);
  }
  RowSet rows(rowVec.data(), rowVec.size());

  reader->doPrepareRead<int32_t>(0, rows, nullptr);

  Buffer buffer(*pool());
  auto encoding = createFromCustomLayout<int32_t>(
      BlockBitPackingEnc{}, data, *pool(), buffer);

  common::AlwaysTrue filter;
  dwio::common::ExtractToReader extractValues(reader);
  constexpr bool kIsDense = false;
  DecoderVisitor<
      int32_t,
      common::AlwaysTrue,
      dwio::common::ExtractToReader,
      kIsDense>
      visitor(filter, reader, rows, extractValues);
  auto params = makeReadWithVisitorParams(visitor, rows, pool());

  dispatchCallReadWithVisitor(*encoding, visitor, params);

  auto numSelected = static_cast<int>(rowVec.size());
  EXPECT_EQ(reader->numValues(), numSelected);
  auto values = getValues<int32_t>(reader);
  for (int i = 0; i < numSelected; ++i) {
    EXPECT_EQ(values[i], data[rowVec[i]]) << "selected row index " << i;
  }
}

// ---------------------------------------------------------------------------
// BlockBitPackingEncoding<int32_t> + BigintRange + dense + FAST PATH
// Exercises the filter path in bulkScan: only values in [100, 103] pass.
// Data spans multiple chunks with different ranges.
// ---------------------------------------------------------------------------
TEST_F(
    ReadWithVisitorTest,
    encodingLevelBlockBitPackingBigintRangeDenseInt32FastPath) {
  constexpr int kChunkSize = 1024;
  constexpr int kRows = kChunkSize * 2;

  std::vector<int32_t> data(kRows);
  // Chunk 0: values [100, 103] — all pass filter
  for (int i = 0; i < kChunkSize; ++i) {
    data[i] = 100 + (i % 4);
  }
  // Chunk 1: values [200, 207] — none pass filter
  for (int i = kChunkSize; i < kRows; ++i) {
    data[i] = 200 + (i % 8);
  }

  auto input = makeRowVector(
      {makeFlatVector<int32_t>(kRows, [&](auto i) { return data[i]; })});
  auto rowType = asRowType(input->type());
  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(
      std::make_unique<common::BigintRange>(100, 103, false));
  auto root = buildReader(*ctx, rowType, *scanSpec);

  auto* structReader =
      dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(root.get());
  auto* reader = static_cast<IntegerColumnReaderTestAccessor*>(
      dynamic_cast<IntegerColumnReader*>(structReader->children()[0]));
  ASSERT_NE(reader, nullptr);

  std::vector<vector_size_t> rowVec(kRows);
  std::iota(rowVec.begin(), rowVec.end(), 0);
  RowSet rows(rowVec.data(), rowVec.size());

  reader->doPrepareRead<int32_t>(0, rows, nullptr);

  Buffer buffer(*pool());
  auto encoding = createFromCustomLayout<int32_t>(
      BlockBitPackingEnc{}, data, *pool(), buffer);

  common::BigintRange filter(100, 103, false);
  dwio::common::ExtractToReader extractValues(reader);
  constexpr bool kIsDense = true;
  DecoderVisitor<
      int32_t,
      common::BigintRange,
      dwio::common::ExtractToReader,
      kIsDense>
      visitor(filter, reader, rows, extractValues);
  auto params = makeReadWithVisitorParams(visitor, rows, pool());

  dispatchCallReadWithVisitor(*encoding, visitor, params);

  // Only chunk 0 values pass the filter [100, 103].
  EXPECT_EQ(reader->numValues(), kChunkSize);
  auto values = getValues<int32_t>(reader);
  for (int i = 0; i < kChunkSize; ++i) {
    EXPECT_GE(values[i], 100);
    EXPECT_LE(values[i], 103);
    EXPECT_EQ(values[i], data[i]) << "row " << i;
  }
}

// ---------------------------------------------------------------------------
// BlockBitPackingEncoding<int32_t> + AlwaysTrue + sparse + FAST PATH
// Very sparse selection: only a few rows per chunk, some chunks skipped
// entirely. Exercises the chunk-batching optimization in the sparse path.
// ---------------------------------------------------------------------------
TEST_F(
    ReadWithVisitorTest,
    encodingLevelBlockBitPackingAlwaysTrueVerySparseInt32FastPath) {
  constexpr int kChunkSize = 1024;
  constexpr int kTotalRows = kChunkSize * 4;

  std::vector<int32_t> data(kTotalRows);
  for (int i = 0; i < kTotalRows; ++i) {
    data[i] = i;
  }

  auto input = makeRowVector(
      {makeFlatVector<int32_t>(kTotalRows, [&](auto i) { return data[i]; })});
  auto rowType = asRowType(input->type());
  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(
      std::make_unique<common::AlwaysTrue>());
  auto root = buildReader(*ctx, rowType, *scanSpec);

  auto* structReader =
      dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(root.get());
  auto* reader = static_cast<IntegerColumnReaderTestAccessor*>(
      dynamic_cast<IntegerColumnReader*>(structReader->children()[0]));
  ASSERT_NE(reader, nullptr);

  // Pick specific rows: first, last, chunk boundaries, and mid-chunk.
  std::vector<vector_size_t> rowVec = {
      0, // chunk 0 first
      512, // chunk 0 mid
      kChunkSize - 1, // chunk 0 last
      kChunkSize, // chunk 1 first
      kChunkSize * 2 + 100, // chunk 2 mid (skip chunk 1 end)
      kChunkSize * 3 - 1, // chunk 2 last
      kChunkSize * 4 - 1, // chunk 3 last (overall last)
  };
  RowSet rows(rowVec.data(), rowVec.size());

  reader->doPrepareRead<int32_t>(0, rows, nullptr);

  Buffer buffer(*pool());
  auto encoding = createFromCustomLayout<int32_t>(
      BlockBitPackingEnc{}, data, *pool(), buffer);

  common::AlwaysTrue filter;
  dwio::common::ExtractToReader extractValues(reader);
  constexpr bool kIsDense = false;
  DecoderVisitor<
      int32_t,
      common::AlwaysTrue,
      dwio::common::ExtractToReader,
      kIsDense>
      visitor(filter, reader, rows, extractValues);
  auto params = makeReadWithVisitorParams(visitor, rows, pool());

  dispatchCallReadWithVisitor(*encoding, visitor, params);

  auto numSelected = static_cast<int>(rowVec.size());
  EXPECT_EQ(reader->numValues(), numSelected);
  auto values = getValues<int32_t>(reader);
  for (int i = 0; i < numSelected; ++i) {
    EXPECT_EQ(values[i], data[rowVec[i]])
        << "selected row " << rowVec[i] << " at index " << i;
  }
}

// ---------------------------------------------------------------------------
// BlockBitPackingV2Encoding<int32_t> + AlwaysTrue + FAST PATH
// Reads every row, every 3rd row, and a few rows at block boundaries, so the
// dense and sparse bulkScan paths see each block mode and the short last
// block.
// ---------------------------------------------------------------------------
TEST_F(
    ReadWithVisitorTest,
    encodingLevelBlockBitPackingV2AlwaysTrueInt32FastPath) {
  // blockSize 1024: a packed, a constant and a raw block, then a short packed
  // block of 428 rows.
  constexpr int kBlockSize = 1024;
  constexpr int kRows = kBlockSize * 3 + 428;
  std::vector<int32_t> data(kRows);
  for (int i = 0; i < kRows; ++i) {
    if (i < kBlockSize) {
      data[i] = 100 + (i % 4);
    } else if (i < kBlockSize * 2) {
      data[i] = 42;
    } else if (i < kBlockSize * 3) {
      // Small positive and negative values span the full uint32 physical
      // range.
      data[i] = i % 2 == 0 ? i : -i;
    } else {
      data[i] = i % 16;
    }
  }
  const EncodingLayout layout{
      EncodingType::BlockBitPackingV2,
      {},
      CompressionType::Uncompressed,
      {std::nullopt, std::nullopt, std::nullopt}};

  auto input = makeRowVector(
      {makeFlatVector<int32_t>(kRows, [&](auto i) { return data[i]; })});
  auto rowType = asRowType(input->type());
  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(
      std::make_unique<common::AlwaysTrue>());

  const auto expectReads = [&](auto isDense,
                               std::vector<vector_size_t> rowVec) {
    constexpr bool kIsDense = decltype(isDense)::value;
    auto root = buildReader(*ctx, rowType, *scanSpec);
    auto* structReader =
        dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(
            root.get());
    auto* reader = static_cast<IntegerColumnReaderTestAccessor*>(
        dynamic_cast<IntegerColumnReader*>(structReader->children()[0]));
    ASSERT_NE(reader, nullptr);

    RowSet rows(rowVec.data(), rowVec.size());
    reader->doPrepareRead<int32_t>(0, rows, nullptr);

    Buffer buffer(*pool());
    auto encoding =
        createFromCustomLayout<int32_t>(layout, data, *pool(), buffer);
    ASSERT_EQ(encoding->encodingType(), EncodingType::BlockBitPackingV2);

    common::AlwaysTrue filter;
    dwio::common::ExtractToReader extractValues(reader);
    DecoderVisitor<
        int32_t,
        common::AlwaysTrue,
        dwio::common::ExtractToReader,
        kIsDense>
        visitor(filter, reader, rows, extractValues);
    auto params = makeReadWithVisitorParams(visitor, rows, pool());
    dispatchCallReadWithVisitor(*encoding, visitor, params);

    ASSERT_EQ(reader->numValues(), static_cast<vector_size_t>(rowVec.size()));
    auto values = getValues<int32_t>(reader);
    for (size_t i = 0; i < rowVec.size(); ++i) {
      EXPECT_EQ(values[i], data[rowVec[i]]) << "row " << rowVec[i];
    }
  };

  {
    SCOPED_TRACE("all rows");
    std::vector<vector_size_t> rowVec(kRows);
    std::iota(rowVec.begin(), rowVec.end(), 0);
    expectReads(std::true_type{}, std::move(rowVec));
  }
  {
    SCOPED_TRACE("every 3rd row");
    std::vector<vector_size_t> rowVec;
    for (int i = 0; i < kRows; i += 3) {
      rowVec.push_back(i);
    }
    expectReads(std::false_type{}, std::move(rowVec));
  }
  {
    SCOPED_TRACE("block boundaries");
    expectReads(
        std::false_type{},
        {0,
         kBlockSize - 1,
         kBlockSize,
         kBlockSize * 2 + 5,
         kBlockSize * 3,
         kRows - 1});
  }
}

// ---------------------------------------------------------------------------
// SubIntSplitEncoding<int64_t> + AlwaysTrue + dense
// Exercises the no-filter dense fast path for the 8-byte physical type.
// ---------------------------------------------------------------------------
TEST_F(ReadWithVisitorTest, encodingLevelSubIntSplitAlwaysTrueDense) {
  constexpr int kRows = 500;

  // Values share a high prefix so the splitter produces multiple sections.
  std::vector<int64_t> data(kRows);
  for (int i = 0; i < kRows; ++i) {
    data[i] = static_cast<int64_t>(0x1234560000000000LL + i);
  }

  auto input = makeRowVector({makeFlatVector<int64_t>(
      kRows, [](auto i) { return 0x1234560000000000LL + i; })});
  auto rowType = asRowType(input->type());
  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(
      std::make_unique<common::AlwaysTrue>());
  auto root = buildReader(*ctx, rowType, *scanSpec);

  auto* structReader =
      dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(root.get());
  auto* reader = static_cast<IntegerColumnReaderTestAccessor*>(
      dynamic_cast<IntegerColumnReader*>(structReader->children()[0]));
  ASSERT_NE(reader, nullptr);

  std::vector<vector_size_t> rowVec(kRows);
  std::iota(rowVec.begin(), rowVec.end(), 0);
  RowSet rows(rowVec.data(), rowVec.size());

  reader->doPrepareRead<int64_t>(0, rows, nullptr);

  Buffer buffer(*pool());
  auto encoding = makeSubIntSplitEncoding<int64_t>(data, buffer, *pool());

  common::AlwaysTrue filter;
  dwio::common::ExtractToReader extractValues(reader);
  constexpr bool kIsDense = true;
  DecoderVisitor<
      int64_t,
      common::AlwaysTrue,
      dwio::common::ExtractToReader,
      kIsDense>
      visitor(filter, reader, rows, extractValues);
  auto params = makeReadWithVisitorParams(visitor, rows, pool());

  ASSERT_TRUE(dwio::common::useFastPath(visitor, false));
  encoding->readWithVisitor(visitor, params);

  EXPECT_EQ(reader->numValues(), kRows);
  auto values = getValues<int64_t>(reader);
  for (int i = 0; i < kRows; ++i) {
    EXPECT_EQ(values[i], data[i]) << "row " << i;
  }
}

// ---------------------------------------------------------------------------
// SubIntSplitEncoding<int64_t> + BigintRange + sparse
// Exercises the sparse gather + filter fast path.
// ---------------------------------------------------------------------------
TEST_F(ReadWithVisitorTest, encodingLevelSubIntSplitBigintRangeSparse) {
  constexpr int kRows = 500;

  // Small-range data so a BigintRange filter selects a meaningful subset.
  std::vector<int64_t> data(kRows);
  for (int i = 0; i < kRows; ++i) {
    data[i] = i % 16;
  }

  auto input = makeRowVector(
      {makeFlatVector<int64_t>(kRows, [](auto i) { return i % 16; })});
  auto rowType = asRowType(input->type());
  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(
      std::make_unique<common::BigintRange>(5, 10, false));
  auto root = buildReader(*ctx, rowType, *scanSpec);

  auto* structReader =
      dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(root.get());
  auto* reader = static_cast<IntegerColumnReaderTestAccessor*>(
      dynamic_cast<IntegerColumnReader*>(structReader->children()[0]));
  ASSERT_NE(reader, nullptr);

  // Sparse RowSet: every other row.
  std::vector<vector_size_t> rowVec;
  for (int i = 0; i < kRows; i += 2) {
    rowVec.push_back(i);
  }
  RowSet rows(rowVec.data(), rowVec.size());

  reader->doPrepareRead<int64_t>(0, rows, nullptr);

  Buffer buffer(*pool());
  auto encoding = makeSubIntSplitEncoding<int64_t>(data, buffer, *pool());

  common::BigintRange filter(5, 10, false);
  dwio::common::ExtractToReader extractValues(reader);
  constexpr bool kIsDense = false;
  DecoderVisitor<
      int64_t,
      common::BigintRange,
      dwio::common::ExtractToReader,
      kIsDense>
      visitor(filter, reader, rows, extractValues);
  auto params = makeReadWithVisitorParams(visitor, rows, pool());

  ASSERT_TRUE(dwio::common::useFastPath(visitor, false));
  encoding->readWithVisitor(visitor, params);

  int expected = 0;
  for (int i = 0; i < kRows; i += 2) {
    if (data[i] >= 5 && data[i] <= 10) {
      ++expected;
    }
  }
  EXPECT_EQ(reader->numValues(), expected);
  auto values = getValues<int64_t>(reader);
  for (int i = 0; i < reader->numValues(); ++i) {
    EXPECT_GE(values[i], 5);
    EXPECT_LE(values[i], 10);
  }
}

// ---------------------------------------------------------------------------
// SubIntSplitEncoding<int32_t> + AlwaysTrue + dense
// Exercises the dense fast path for the 4-byte physical type.
// ---------------------------------------------------------------------------
TEST_F(ReadWithVisitorTest, encodingLevelSubIntSplitInt32AlwaysTrueDense) {
  constexpr int kRows = 500;

  std::vector<int32_t> data(kRows);
  for (int i = 0; i < kRows; ++i) {
    data[i] = static_cast<int32_t>(0x12340000 + i);
  }

  auto input = makeRowVector(
      {makeFlatVector<int32_t>(kRows, [](auto i) { return 0x12340000 + i; })});
  auto rowType = asRowType(input->type());
  auto ctx = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  scanSpec->childByName("c0")->setFilter(
      std::make_unique<common::AlwaysTrue>());
  auto root = buildReader(*ctx, rowType, *scanSpec);

  auto* structReader =
      dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(root.get());
  auto* reader = static_cast<IntegerColumnReaderTestAccessor*>(
      dynamic_cast<IntegerColumnReader*>(structReader->children()[0]));
  ASSERT_NE(reader, nullptr);

  std::vector<vector_size_t> rowVec(kRows);
  std::iota(rowVec.begin(), rowVec.end(), 0);
  RowSet rows(rowVec.data(), rowVec.size());

  reader->doPrepareRead<int32_t>(0, rows, nullptr);

  Buffer buffer(*pool());
  auto encoding = makeSubIntSplitEncoding<int32_t>(data, buffer, *pool());

  common::AlwaysTrue filter;
  dwio::common::ExtractToReader extractValues(reader);
  constexpr bool kIsDense = true;
  DecoderVisitor<
      int32_t,
      common::AlwaysTrue,
      dwio::common::ExtractToReader,
      kIsDense>
      visitor(filter, reader, rows, extractValues);
  auto params = makeReadWithVisitorParams(visitor, rows, pool());

  ASSERT_TRUE(dwio::common::useFastPath(visitor, false));
  encoding->readWithVisitor(visitor, params);

  EXPECT_EQ(reader->numValues(), kRows);
  auto values = getValues<int32_t>(reader);
  for (int i = 0; i < kRows; ++i) {
    EXPECT_EQ(values[i], data[i]) << "row " << i;
  }
}

// Floating-point physical values cannot use SubIntSplit's integral bulk path.
// Reading 257 values forces a second 256-value slow-path refill, then the
// direct operations verify that prefetched values keep the shared cursor exact.
TEST_F(ReadWithVisitorTest, encodingLevelSubIntSplitDoubleSlowPath) {
  constexpr vector_size_t kRows = 600;
  constexpr vector_size_t kVisitorRows = 257;
  std::vector<double> data(kRows);
  for (vector_size_t row = 0; row < kRows; ++row) {
    data[row] = static_cast<double>((row % 97) - 48) / 8.0;
  }

  auto input = makeRowVector(
      {makeFlatVector<double>(kRows, [&](auto row) { return data[row]; })});
  const auto rowType = asRowType(input->type());
  auto context = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  auto reader = buildFloatingPointReader<double>(*context, rowType, *scanSpec);

  std::vector<vector_size_t> rowNumbers(kVisitorRows);
  std::iota(rowNumbers.begin(), rowNumbers.end(), 0);
  const RowSet rows(rowNumbers.data(), rowNumbers.size());
  reader->doPrepareRead(0, rows, nullptr);

  Buffer buffer(*pool());
  auto tuning = subintsplit::kDefaultTuningConfig;
  tuning.decodeChunkSize = 1;
  auto encoding = makeSubIntSplitEncoding<double>(
      data, buffer, *pool(), Encoding::Options{}, tuning);
  common::AlwaysTrue filter;
  dwio::common::ExtractToReader extractValues(reader.get());
  DecoderVisitor<
      double,
      common::AlwaysTrue,
      dwio::common::ExtractToReader,
      true>
      visitor(filter, reader.get(), rows, extractValues);
  auto params = makeReadWithVisitorParams(visitor, rows, pool());

  encoding->readWithVisitor(visitor, params);

  EXPECT_EQ(reader->numValues(), kVisitorRows);
  const auto actual = getValues<double>(reader.get());
  for (vector_size_t row = 0; row < kVisitorRows; ++row) {
    EXPECT_EQ(actual[row], data[row]) << "row " << row;
  }

  double next;
  encoding->materialize(1, &next);
  EXPECT_EQ(next, data[kVisitorRows]);
  encoding->skip(17);
  encoding->materialize(1, &next);
  EXPECT_EQ(next, data[kVisitorRows + 18]);

  encoding->reset();
  std::vector<double> resetValues(kRows);
  encoding->materialize(kRows, resetValues.data());
  EXPECT_EQ(resetValues, data);
}

TEST_F(ReadWithVisitorTest, encodingLevelSubIntSplitDeltaVisitor) {
  constexpr vector_size_t kRows = 512;
  std::vector<int64_t> data(kRows);
  std::iota(data.begin(), data.end(), int64_t{1'700'000'000'000});

  auto input = makeRowVector(
      {makeFlatVector<int64_t>(kRows, [&](auto row) { return data[row]; })});
  const auto rowType = asRowType(input->type());
  auto context = makeFileContext(input);
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  auto root = buildReader(*context, rowType, *scanSpec);
  auto* structReader =
      dynamic_cast<dwio::common::SelectiveStructColumnReaderBase*>(root.get());
  auto* reader = static_cast<IntegerColumnReaderTestAccessor*>(
      dynamic_cast<IntegerColumnReader*>(structReader->children()[0]));
  ASSERT_NE(reader, nullptr);

  std::vector<vector_size_t> rowNumbers{3, 4, 100, 255, 511};
  const RowSet rows(rowNumbers.data(), rowNumbers.size());
  reader->doPrepareRead<int64_t>(0, rows, nullptr);

  Encoding::Options options;
  options.subIntSplitDeltaPreTransform = true;
  Buffer buffer(*pool());
  auto encoding =
      makeSubIntSplitEncoding<int64_t>(data, buffer, *pool(), options);
  common::AlwaysTrue filter;
  dwio::common::ExtractToReader extractValues(reader);
  DecoderVisitor<
      int64_t,
      common::AlwaysTrue,
      dwio::common::ExtractToReader,
      false>
      visitor(filter, reader, rows, extractValues);
  auto params = makeReadWithVisitorParams(visitor, rows, pool());

  ASSERT_TRUE(dwio::common::useFastPath(visitor, false));
  encoding->readWithVisitor(visitor, params);

  EXPECT_EQ(reader->numValues(), rowNumbers.size());
  const auto actual = getValues<int64_t>(reader);
  for (size_t index = 0; index < rowNumbers.size(); ++index) {
    EXPECT_EQ(actual[index], data[rowNumbers[index]]);
  }
}

} // namespace
} // namespace facebook::nimble
