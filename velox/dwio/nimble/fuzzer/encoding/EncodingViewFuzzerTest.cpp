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

#include <gflags/gflags.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <functional>
#include <random>
#include <type_traits>

#include "folly/Random.h"
#include "velox/dwio/nimble/encodings/ALPEncoding.h"
#include "velox/dwio/nimble/encodings/ALPRDEncoding.h"
#include "velox/dwio/nimble/encodings/BlockBitPackingV2Encoding.h"
#include "velox/dwio/nimble/encodings/ConstantEncoding.h"
#include "velox/dwio/nimble/encodings/DeltaBlockEncoding.h"
#include "velox/dwio/nimble/encodings/DictionaryEncoding.h"
#include "velox/dwio/nimble/encodings/FixedBitWidthEncoding.h"
#include "velox/dwio/nimble/encodings/FsstEncoding.h"
#include "velox/dwio/nimble/encodings/HuffmanEncoding.h"
#include "velox/dwio/nimble/encodings/PFOREncoding.h"
#include "velox/dwio/nimble/encodings/RLEEncoding.h"
#include "velox/dwio/nimble/encodings/ReversedEncoding.h"
#include "velox/dwio/nimble/encodings/SimdForBitpackEncoding.h"
#include "velox/dwio/nimble/encodings/SubIntSplitEncoding.h"
#include "velox/dwio/nimble/encodings/TrivialEncoding.h"
#include "velox/dwio/nimble/encodings/common/EncodingFactory.h"
#include "velox/dwio/nimble/encodings/deprecated/BlockBitPackingEncoding.h"
#include "velox/dwio/nimble/encodings/subintsplit/Format.h"
#include "velox/dwio/nimble/encodings/views/DecodedStringBuffers.h"
#include "velox/dwio/nimble/encodings/views/EncodingViewFactory.h"
#include "velox/dwio/nimble/fuzzer/encoding/EncodingFuzzer.h"
#include "velox/dwio/nimble/fuzzer/encoding/FsstDecodedLengthsFuzzer.h"

DEFINE_uint32(
    view_fuzzer_iterations,
    50,
    "Number of EncodingView fuzzer iterations per test");
DEFINE_uint32(
    view_fuzzer_max_rows,
    5000,
    "Maximum rows per EncodingView fuzzer iteration");
DEFINE_uint32(view_fuzzer_seed, 42, "EncodingView fuzzer seed (0 = random)");

using namespace facebook;
using namespace facebook::nimble;
using namespace facebook::nimble::test;

namespace {

template <typename T>
void expectEqual(const T& expected, const T& actual, uint32_t row) {
  if constexpr (isFloatingPointType<T>()) {
    using physicalType = typename TypeTraits<T>::physicalType;
    EXPECT_EQ(
        std::bit_cast<physicalType>(actual),
        std::bit_cast<physicalType>(expected))
        << "Mismatch at row " << row;
  } else {
    EXPECT_EQ(actual, expected) << "Mismatch at row " << row;
  }
}

template <typename T>
std::vector<Vector<T>> makeViewDatasets(
    velox::memory::MemoryPool& pool,
    std::mt19937& rng,
    uint32_t rowCount,
    Buffer* buffer) {
  std::vector<Vector<T>> datasets;

  Vector<T> random(&pool);
  random.reserve(rowCount);
  nimble::testing::addRandomData<T>(rng, rowCount, &random, buffer);
  datasets.push_back(std::move(random));

  datasets.push_back(makeSingleValueData<T>(pool, rng, rowCount, buffer));
  datasets.push_back(makeMainlyConstantData<T>(pool, rng, rowCount, buffer));

  if constexpr (std::is_arithmetic_v<T> && !std::is_same_v<T, bool>) {
    datasets.push_back(makeBoundaryMixedData<T>(pool, rng, rowCount, buffer));
    datasets.push_back(makeMonotonicData<T>(pool, rng, rowCount, buffer));
    datasets.push_back(makeBitStructuredData<T>(pool, rng, rowCount, buffer));
  }

  if constexpr (std::is_floating_point_v<T>) {
    datasets.push_back(
        makeFloatingPointDecimalData<T>(pool, rng, rowCount, buffer));
    datasets.push_back(
        makeFloatingPointSpecialData<T>(pool, rng, rowCount, buffer));
    datasets.push_back(
        makeFloatingPointMixedExceptionData<T>(pool, rng, rowCount, buffer));
  }

  for (uint32_t size : {1u, 2u, 3u}) {
    Vector<T> small(&pool);
    small.reserve(size);
    nimble::testing::addRandomData<T>(rng, size, &small, buffer);
    datasets.push_back(std::move(small));
  }

  return datasets;
}

template <typename T>
std::vector<Vector<T>> makeConstantViewDatasets(
    velox::memory::MemoryPool& pool,
    std::mt19937& rng,
    uint32_t rowCount,
    Buffer* buffer) {
  std::vector<Vector<T>> datasets;
  datasets.push_back(makeSingleValueData<T>(pool, rng, rowCount, buffer));

  for (uint32_t size : {1u, 2u, 3u}) {
    datasets.push_back(makeSingleValueData<T>(pool, rng, size, buffer));
  }
  return datasets;
}

template <typename EncodingClass>
std::vector<Vector<typename EncodingClass::cppDataType>> makeDatasets(
    velox::memory::MemoryPool& pool,
    std::mt19937& rng,
    uint32_t rowCount,
    Buffer* buffer) {
  using T = typename EncodingClass::cppDataType;
  if constexpr (Encoder<EncodingClass>::encodingType() == EncodingType::Fsst) {
    std::vector<Vector<T>> datasets;
    datasets.push_back(makeFsstData(pool, rng, rowCount, buffer, true));
    datasets.push_back(makeFsstData(pool, rng, rowCount, buffer, false));
    return datasets;
  } else if constexpr (
      Encoder<EncodingClass>::encodingType() == EncodingType::Constant) {
    return makeConstantViewDatasets<T>(pool, rng, rowCount, buffer);
  } else if constexpr (
      Encoder<EncodingClass>::encodingType() == EncodingType::DeltaBlock) {
    std::vector<Vector<T>> datasets;
    datasets.push_back(
        makeDeltaBlockSortedData<T>(pool, rng, rowCount, buffer));
    datasets.push_back(makeSingleValueData<T>(pool, rng, rowCount, buffer));
    for (uint32_t size : {1u, 2u, 3u}) {
      datasets.push_back(makeDeltaBlockSortedData<T>(pool, rng, size, buffer));
    }
    return datasets;
  } else {
    auto datasets = makeViewDatasets<T>(pool, rng, rowCount, buffer);
    if constexpr (
        Encoder<EncodingClass>::encodingType() == EncodingType::SubIntSplit) {
      datasets.push_back(
          makeAdversarialBitPatternData<T>(pool, rng, rowCount, buffer));
    }
    return datasets;
  }
}

std::vector<uint32_t> makeProbeRows(std::mt19937& rng, uint32_t rowCount) {
  const auto probeCount = std::min<uint32_t>(rowCount, 256);
  std::vector<uint32_t> rows;
  rows.reserve(probeCount + 32);
  for (uint32_t i = 0; i < probeCount; ++i) {
    rows.push_back(folly::Random::rand32(rng) % rowCount);
  }
  for (const uint32_t row :
       {0u, 1u, 2u, 7u, 8u, 15u, 16u, 255u, 256u, 257u, 4095u, 4096u}) {
    if (row < rowCount) {
      rows.push_back(row);
    }
  }
  if (rowCount > 0) {
    rows.push_back(rowCount - 1);
  }
  return rows;
}

// Draws an iteration's options and compressor from the fuzzer's generator, so
// the draws repeat with the seed.
using IterationSettings = std::function<
    void(std::mt19937& rng, Encoding::Options&, CompressionType&)>;

template <typename EncodingClass>
void runEncodingViewFuzzer(
    uint32_t iterations,
    uint32_t maxRows,
    uint32_t seed,
    Encoding::Options options,
    CompressionType compressionType,
    const IterationSettings& iterationSettings = nullptr,
    bool realNestedSelection = false) {
  using T = typename EncodingClass::cppDataType;
  auto pool = velox::memory::deprecatedAddDefaultLeafMemoryPool();
  auto dataBuffer = std::make_unique<Buffer>(*pool);

  if (seed == 0) {
    seed = folly::Random::rand32();
  }
  LOG(INFO) << "EncodingView fuzzer seed: " << seed
            << " encoding: " << toString(Encoder<EncodingClass>::encodingType())
            << " dtype: " << toString(TypeTraits<T>::dataType)
            << " iterations: " << iterations << " maxRows: " << maxRows;
  std::mt19937 rng(seed);

  uint32_t numDeltaStreams{0};
  for (uint32_t iter = 0; iter < iterations; ++iter) {
    dataBuffer->reset();
    if (iterationSettings) {
      iterationSettings(rng, options, compressionType);
    }
    const auto rowCount = 1 + folly::Random::rand32(rng) % maxRows;
    auto datasets =
        makeDatasets<EncodingClass>(*pool, rng, rowCount, dataBuffer.get());

    for (const auto& data : datasets) {
      if (data.empty()) {
        continue;
      }

      for (const auto useVarint : {false, true}) {
        SCOPED_TRACE(
            ::testing::Message()
            << "iter=" << iter << " useVarint=" << useVarint << " rowCount="
            << data.size() << " compression=" << toString(compressionType)
            << " typedLanes=" << options.fixedBitWidthTypedLanes
            << " typedLanesMinValues="
            << options.fixedBitWidthTypedLanesMinValues);
        options.useVarintRowCount = useVarint;
        Buffer encodeBuffer(*pool);
        std::string_view serialized;
        try {
          serialized = Encoder<EncodingClass>::encode(
              encodeBuffer,
              data,
              compressionType,
              options,
              realNestedSelection);
        } catch (const NimbleUserError& e) {
          if (e.errorCode() == error_code::IncompatibleEncoding) {
            continue;
          }
          throw;
        }
        if (options.subIntSplitDeltaPreTransform &&
            subintsplit::isDeltaStream(serialized.substr(
                EncodingPrefix::prefixSize(serialized, useVarint)))) {
          ++numDeltaStreams;
        }

        auto view = createEncodingView(serialized, pool.get(), options);
        ASSERT_NE(view, nullptr);

        std::vector<velox::BufferPtr> stringBuffers;
        auto stringBufferFactory = [&](uint32_t bytes) -> void* {
          auto& stringBuffer = stringBuffers.emplace_back(
              velox::AlignedBuffer::allocate<char>(bytes, pool.get()));
          return stringBuffer->asMutable<void>();
        };
        auto encoding = EncodingFactory().create(
            *pool, serialized, stringBufferFactory, options);
        ASSERT_NE(encoding, nullptr);

        const auto probeRows = makeProbeRows(rng, encoding->rowCount());
        T expected;
        T actual;
        for (const auto row : probeRows) {
          SCOPED_TRACE(::testing::Message() << "row=" << row);
          encoding->reset();
          encoding->skip(row);
          encoding->materialize(1, &expected);
          view->readAt(row, &actual);
          expectEqual(expected, actual, row);
        }

        Vector<T> gathered(pool.get(), probeRows.size());
        view->readAt(probeRows, gathered.data());
        for (size_t i = 0; i < probeRows.size(); ++i) {
          expectEqual(data[probeRows[i]], gathered[i], probeRows[i]);
        }

        const uint32_t rangeOffset = folly::Random::rand32(rng) % data.size();
        const uint32_t rangeLength = std::min<uint32_t>(
            513, static_cast<uint32_t>(data.size()) - rangeOffset);
        Vector<T> contiguous(pool.get(), rangeLength);
        view->read(rangeOffset, rangeLength, contiguous.data());
        for (uint32_t i = 0; i < rangeLength; ++i) {
          expectEqual(data[rangeOffset + i], contiguous[i], rangeOffset + i);
        }
      }
    }
  }
  if (options.subIntSplitDeltaPreTransform) {
    EXPECT_GT(numDeltaStreams, 0);
  }
}

} // namespace

TEST(FsstViewFuzzerTest, correctness) {
  for (const auto cacheEnabled : {false, true}) {
    for (const auto compression :
         {CompressionType::Uncompressed, CompressionType::Zstd}) {
      SCOPED_TRACE(
          ::testing::Message() << "cache=" << cacheEnabled << " compression="
                               << static_cast<int>(compression));
      Encoding::Options options{};
      options.fsstCompressionTargetRatio = std::numeric_limits<double>::max();
      options.enableFsstDecodeCache = cacheEnabled;
      options.cacheEncodingView = cacheEnabled;
      runEncodingViewFuzzer<FsstEncoding>(
          FLAGS_view_fuzzer_iterations,
          FLAGS_view_fuzzer_max_rows,
          FLAGS_view_fuzzer_seed,
          options,
          compression);
    }
  }
}

namespace {

// Fills 'value' with 'size' bytes: pseudo-random letters, which FSST barely
// compresses, or a short pattern repeated, which it compresses by up to eight.
void fillFsstValue(std::mt19937& rng, size_t size, std::string& value) {
  value.resize(size);
  if (rng() % 2 == 0) {
    for (auto& byte : value) {
      byte = static_cast<char>('a' + rng() % 26);
    }
    return;
  }
  std::string pattern(1 + rng() % 8, ' ');
  for (auto& byte : pattern) {
    byte = static_cast<char>('a' + rng() % 26);
  }
  for (size_t i = 0; i < size; ++i) {
    value[i] = pattern[i % pattern.size()];
  }
}

// Draws the sizes of the strings of an iteration. Most iterations hold short
// strings. The others hold some of about 64 KB, where a decode of many strings
// is cut, and now and then one over the largest of the shared buffers.
std::vector<size_t> drawFsstStringSizes(std::mt19937& rng, uint32_t maxRows) {
  std::vector<size_t> sizes;
  const auto profile = rng() % 8;
  if (profile < 4) {
    sizes.resize(1 + rng() % std::min<uint32_t>(maxRows, 3'000));
    for (auto& size : sizes) {
      size = rng() % 200;
    }
    return sizes;
  }
  if (profile < 6) {
    sizes.resize(1 + rng() % std::min<uint32_t>(maxRows, 1'500));
    for (auto& size : sizes) {
      size = rng() % 3'000;
    }
    return sizes;
  }
  sizes.resize(1 + rng() % std::min<uint32_t>(maxRows, 200));
  constexpr std::array<size_t, 5> kNearTheCut{
      65'535, 65'536, 65'537, 32'768, 32'769};
  for (auto& size : sizes) {
    const auto kind = rng() % 10;
    if (kind == 0) {
      size = kNearTheCut[rng() % kNearTheCut.size()];
    } else if (kind < 3) {
      size = 20'000 + rng() % 50'000;
    } else {
      size = rng() % 200;
    }
  }
  if (profile == 7 && rng() % 8 == 0) {
    sizes[rng() % sizes.size()] =
        DecodedStringBuffers::kMaxBufferBytes + rng() % 5'000;
  }
  return sizes;
}

// Returns whether every non-empty string of 'values' lies in one of 'buffers'.
bool liesInOneOf(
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

} // namespace

// Reads random ranges of FSST views into the buffers that the views of a stream
// share, as a stream reader does, and checks every string of every read, and
// again after all the reads of the view.
TEST(FsstViewFuzzerTest, rangeReadsIntoSharedBuffers) {
  auto pool = velox::memory::deprecatedAddDefaultLeafMemoryPool();
  auto seed = FLAGS_view_fuzzer_seed;
  if (seed == 0) {
    seed = folly::Random::rand32();
  }

  // Each iteration reads more bytes than one of the other tests does.
  const auto iterations =
      std::max<uint32_t>(1, FLAGS_view_fuzzer_iterations / 4);
  LOG(INFO) << "FSST range read fuzzer seed: " << seed
            << " iterations: " << iterations
            << " maxRows: " << FLAGS_view_fuzzer_max_rows;
  std::mt19937 rng(seed);
  Encoding::Options encodeOptions{};
  encodeOptions.fsstCompressionTargetRatio = std::numeric_limits<double>::max();

  struct RangeRead {
    std::vector<RowRange> ranges;
    std::vector<std::string_view> output;
    size_t firstBuffer{0};
    size_t endBuffer{0};
    bool passesBuffers{false};
  };

  for (uint32_t iteration = 0; iteration < iterations; ++iteration) {
    const auto sizes = drawFsstStringSizes(rng, FLAGS_view_fuzzer_max_rows);
    if (std::all_of(sizes.begin(), sizes.end(), [](size_t size) {
          return size == 0;
        })) {
      // The encoder stores strings that hold no bytes as Trivial.
      continue;
    }
    std::vector<std::string> storage(sizes.size());
    Vector<std::string_view> data{pool.get()};
    data.reserve(sizes.size());
    for (size_t row = 0; row < sizes.size(); ++row) {
      fillFsstValue(rng, sizes[row], storage[row]);
      data.push_back(storage[row]);
    }
    Buffer encodeBuffer{*pool};
    std::string_view encoded;
    try {
      encoded = Encoder<FsstEncoding>::encode(
          encodeBuffer, data, CompressionType::Uncompressed, encodeOptions);
    } catch (const NimbleUserError& e) {
      if (e.errorCode() == error_code::IncompatibleEncoding) {
        continue;
      }
      throw;
    }

    SCOPED_TRACE(
        ::testing::Message() << "seed=" << seed << " iteration=" << iteration
                             << " rows=" << sizes.size());
    DecodedStringBuffers sharedBuffers{pool.get()};
    Encoding::Options viewOptions{.cacheEncodingView = rng() % 2 == 0};
    if (rng() % 4 != 0) {
      viewOptions.decodedStringBuffers = &sharedBuffers;
    }
    const auto view = createEncodingView(encoded, pool.get(), viewOptions);
    ASSERT_NE(view, nullptr);

    std::vector<velox::BufferPtr> buffers;
    std::vector<RangeRead> reads;
    const uint32_t numRows = view->rowCount();
    const auto numReads = 1 + rng() % 6;
    for (uint32_t i = 0; i < numReads; ++i) {
      // Ordered, disjoint ranges: every other pair of the sorted cuts.
      std::vector<uint32_t> cuts(2 * (1 + rng() % 4));
      for (auto& cut : cuts) {
        cut = rng() % (numRows + 1);
      }
      std::sort(cuts.begin(), cuts.end());
      RangeRead read;
      uint32_t numReadRows{0};
      for (size_t cut = 0; cut < cuts.size(); cut += 2) {
        if (cuts[cut] < cuts[cut + 1]) {
          read.ranges.emplace_back(cuts[cut], cuts[cut + 1]);
          numReadRows += cuts[cut + 1] - cuts[cut];
        }
      }
      if (read.ranges.empty()) {
        continue;
      }
      read.output.resize(numReadRows);
      read.passesBuffers = rng() % 4 != 0;
      std::function<void(velox::BufferPtr)> addStringBuffer;
      if (read.passesBuffers) {
        addStringBuffer = [&buffers](velox::BufferPtr buffer) {
          buffers.push_back(std::move(buffer));
        };
      }
      read.firstBuffer = buffers.size();
      EXPECT_EQ(
          view->read(
              read.ranges,
              [](uint32_t) {},
              addStringBuffer,
              read.output.data()),
          numReadRows);
      read.endBuffer = buffers.size();
      reads.push_back(std::move(read));
    }

    const auto expectRead = [&](const RangeRead& read, std::string_view when) {
      uint32_t position{0};
      for (const auto& range : read.ranges) {
        for (auto row = range.startRow; row < range.endRow; ++row, ++position) {
          if (read.output[position] != data[row]) {
            ADD_FAILURE() << when << ": row " << row << " reads "
                          << read.output[position].size() << " bytes, expected "
                          << data[row].size();
            return;
          }
        }
      }
      if (read.passesBuffers) {
        EXPECT_TRUE(liesInOneOf(
            read.output,
            std::span<const velox::BufferPtr>{buffers}.subspan(
                read.firstBuffer, read.endBuffer - read.firstBuffer)))
            << when << ": the strings do not lie in the passed buffers";
      }
    };
    for (const auto& read : reads) {
      expectRead(read, "after all the reads");
    }
    if (::testing::Test::HasFailure()) {
      break;
    }
  }
}

namespace {

// Reads every row of a cached view twice, since a read that fails must fail
// again. Returns nullopt when the view rejects the encoding.
std::optional<std::vector<std::string>> readViewTwice(
    velox::memory::MemoryPool& pool,
    std::string_view encoded,
    uint32_t numRows,
    const Encoding::Options& options) {
  std::unique_ptr<EncodingView> view;
  try {
    view = createEncodingView(encoded, &pool, options);
  } catch (const NimbleException&) {
    return std::nullopt;
  }
  std::optional<std::vector<std::string>> results[2];
  for (auto& result : results) {
    std::vector<std::string_view> output(numRows);
    try {
      view->read(0, view->rowCount(), output.data());
    } catch (const NimbleException&) {
      continue;
    }
    result.emplace(output.begin(), output.end());
  }
  EXPECT_EQ(results[0], results[1]);
  return results[0];
}

} // namespace

// Only a view that caches decoded chunks reads the decoded lengths.
TEST(FsstViewFuzzerTest, corruptedDecodedLengths) {
  auto pool = velox::memory::deprecatedAddDefaultLeafMemoryPool();
  Encoding::Options options{};
  options.fsstCompressionTargetRatio = std::numeric_limits<double>::max();
  options.cacheEncodingView = true;
  fuzzFsstDecodedLengths(
      *pool,
      FLAGS_view_fuzzer_seed,
      FLAGS_view_fuzzer_iterations,
      FLAGS_view_fuzzer_max_rows,
      options,
      [&](std::string_view encoded, uint32_t numRows) {
        return readViewTwice(*pool, encoded, numRows, options);
      });
}

TEST(FsstViewFuzzerTest, corruptedCompressedLengths) {
  auto pool = velox::memory::deprecatedAddDefaultLeafMemoryPool();
  Encoding::Options options{};
  options.fsstCompressionTargetRatio = std::numeric_limits<double>::max();
  options.cacheEncodingView = true;
  fuzzFsstCompressedLengths(
      *pool,
      FLAGS_view_fuzzer_seed,
      FLAGS_view_fuzzer_iterations,
      FLAGS_view_fuzzer_max_rows,
      options,
      [&](std::string_view encoded, uint32_t numRows) {
        return readViewTwice(*pool, encoded, numRows, options);
      });
}

using TrivialViewTypes = ::testing::Types<
    TrivialEncoding<bool>,
    TrivialEncoding<int8_t>,
    TrivialEncoding<uint8_t>,
    TrivialEncoding<int16_t>,
    TrivialEncoding<uint16_t>,
    TrivialEncoding<int32_t>,
    TrivialEncoding<uint32_t>,
    TrivialEncoding<int64_t>,
    TrivialEncoding<uint64_t>,
    TrivialEncoding<float>,
    TrivialEncoding<double>,
    TrivialEncoding<std::string_view>>;

template <typename E>
class TrivialEncodingViewFuzzerTest : public ::testing::Test {};
TYPED_TEST_SUITE(TrivialEncodingViewFuzzerTest, TrivialViewTypes);

TYPED_TEST(TrivialEncodingViewFuzzerTest, readAtMatchesMaterialize) {
  runEncodingViewFuzzer<TypeParam>(
      FLAGS_view_fuzzer_iterations,
      FLAGS_view_fuzzer_max_rows,
      FLAGS_view_fuzzer_seed,
      Encoding::Options{},
      CompressionType::Uncompressed);
}

using ConstantViewTypes = ::testing::Types<
    ConstantEncoding<bool>,
    ConstantEncoding<int8_t>,
    ConstantEncoding<uint8_t>,
    ConstantEncoding<int16_t>,
    ConstantEncoding<uint16_t>,
    ConstantEncoding<int32_t>,
    ConstantEncoding<uint32_t>,
    ConstantEncoding<int64_t>,
    ConstantEncoding<uint64_t>,
    ConstantEncoding<float>,
    ConstantEncoding<double>,
    ConstantEncoding<std::string_view>>;

template <typename E>
class ConstantEncodingViewFuzzerTest : public ::testing::Test {};
TYPED_TEST_SUITE(ConstantEncodingViewFuzzerTest, ConstantViewTypes);

TYPED_TEST(ConstantEncodingViewFuzzerTest, readAtMatchesMaterialize) {
  runEncodingViewFuzzer<TypeParam>(
      FLAGS_view_fuzzer_iterations,
      FLAGS_view_fuzzer_max_rows,
      FLAGS_view_fuzzer_seed,
      Encoding::Options{},
      CompressionType::Uncompressed);
}

using RleViewTypes = ::testing::Types<
    RLEEncoding<bool>,
    RLEEncoding<int8_t>,
    RLEEncoding<uint8_t>,
    RLEEncoding<int16_t>,
    RLEEncoding<uint16_t>,
    RLEEncoding<int32_t>,
    RLEEncoding<uint32_t>,
    RLEEncoding<int64_t>,
    RLEEncoding<uint64_t>,
    RLEEncoding<float>,
    RLEEncoding<double>,
    RLEEncoding<std::string_view>>;

template <typename E>
class RleEncodingViewFuzzerTest : public ::testing::Test {};
TYPED_TEST_SUITE(RleEncodingViewFuzzerTest, RleViewTypes);

TYPED_TEST(RleEncodingViewFuzzerTest, readAtMatchesMaterialize) {
  runEncodingViewFuzzer<TypeParam>(
      FLAGS_view_fuzzer_iterations,
      FLAGS_view_fuzzer_max_rows,
      FLAGS_view_fuzzer_seed,
      Encoding::Options{},
      CompressionType::Uncompressed);
}

using DictionaryViewTypes = ::testing::Types<
    DictionaryEncoding<int8_t>,
    DictionaryEncoding<uint8_t>,
    DictionaryEncoding<int16_t>,
    DictionaryEncoding<uint16_t>,
    DictionaryEncoding<int32_t>,
    DictionaryEncoding<uint32_t>,
    DictionaryEncoding<int64_t>,
    DictionaryEncoding<uint64_t>,
    DictionaryEncoding<float>,
    DictionaryEncoding<double>,
    DictionaryEncoding<std::string_view>>;

template <typename E>
class DictionaryEncodingViewFuzzerTest : public ::testing::Test {};
TYPED_TEST_SUITE(DictionaryEncodingViewFuzzerTest, DictionaryViewTypes);

TYPED_TEST(DictionaryEncodingViewFuzzerTest, readAtMatchesMaterialize) {
  runEncodingViewFuzzer<TypeParam>(
      FLAGS_view_fuzzer_iterations,
      FLAGS_view_fuzzer_max_rows,
      FLAGS_view_fuzzer_seed,
      Encoding::Options{},
      CompressionType::Uncompressed);
}

using FixedBitWidthViewTypes = ::testing::Types<
    FixedBitWidthEncoding<int8_t>,
    FixedBitWidthEncoding<uint8_t>,
    FixedBitWidthEncoding<int16_t>,
    FixedBitWidthEncoding<uint16_t>,
    FixedBitWidthEncoding<int32_t>,
    FixedBitWidthEncoding<uint32_t>,
    FixedBitWidthEncoding<int64_t>,
    FixedBitWidthEncoding<uint64_t>,
    FixedBitWidthEncoding<float>,
    FixedBitWidthEncoding<double>>;

template <typename E>
class FixedBitWidthEncodingViewFuzzerTest : public ::testing::Test {};
TYPED_TEST_SUITE(FixedBitWidthEncodingViewFuzzerTest, FixedBitWidthViewTypes);

// Each iteration draws the compressor (none, Zstd or OpenZL) and typed lanes
// with a floor of 0 to 512 values. OpenZL reads the payload's data type, so
// with lanes on, integer chunks of 16 or more bits are read as typed lanes.
TYPED_TEST(FixedBitWidthEncodingViewFuzzerTest, readAtMatchesMaterialize) {
  runEncodingViewFuzzer<TypeParam>(
      FLAGS_view_fuzzer_iterations,
      FLAGS_view_fuzzer_max_rows,
      FLAGS_view_fuzzer_seed,
      Encoding::Options{},
      CompressionType::Uncompressed,
      [](std::mt19937& rng,
         Encoding::Options& options,
         CompressionType& compressionType) {
        constexpr std::array kCompressionTypes{
            CompressionType::Uncompressed,
            CompressionType::Zstd,
            CompressionType::OpenZL};
        compressionType = kCompressionTypes
            [folly::Random::rand32(rng) % kCompressionTypes.size()];
        options.fixedBitWidthTypedLanes = folly::Random::oneIn(2, rng);
        options.fixedBitWidthTypedLanesMinValues =
            folly::Random::rand32(513, rng);
      });
}

using PforViewTypes = ::testing::Types<
    PFOREncoding<int8_t>,
    PFOREncoding<uint8_t>,
    PFOREncoding<int16_t>,
    PFOREncoding<uint16_t>,
    PFOREncoding<int32_t>,
    PFOREncoding<uint32_t>,
    PFOREncoding<int64_t>,
    PFOREncoding<uint64_t>>;

template <typename E>
class PforEncodingViewFuzzerTest : public ::testing::Test {};
TYPED_TEST_SUITE(PforEncodingViewFuzzerTest, PforViewTypes);

TYPED_TEST(PforEncodingViewFuzzerTest, readAtMatchesMaterialize) {
  runEncodingViewFuzzer<TypeParam>(
      FLAGS_view_fuzzer_iterations,
      FLAGS_view_fuzzer_max_rows,
      FLAGS_view_fuzzer_seed,
      Encoding::Options{},
      CompressionType::Uncompressed);
}

using DeltaBlockViewTypes = ::testing::Types<
    DeltaBlockEncoding<int8_t>,
    DeltaBlockEncoding<uint8_t>,
    DeltaBlockEncoding<int16_t>,
    DeltaBlockEncoding<uint16_t>,
    DeltaBlockEncoding<int32_t>,
    DeltaBlockEncoding<uint32_t>,
    DeltaBlockEncoding<int64_t>,
    DeltaBlockEncoding<uint64_t>>;

template <typename E>
class DeltaBlockEncodingViewFuzzerTest : public ::testing::Test {};
TYPED_TEST_SUITE(DeltaBlockEncodingViewFuzzerTest, DeltaBlockViewTypes);

TYPED_TEST(DeltaBlockEncodingViewFuzzerTest, readAtMatchesMaterialize) {
  runEncodingViewFuzzer<TypeParam>(
      FLAGS_view_fuzzer_iterations,
      FLAGS_view_fuzzer_max_rows,
      FLAGS_view_fuzzer_seed,
      Encoding::Options{},
      CompressionType::Uncompressed);
}

using ReversedViewTypes = ::testing::Types<
    ReversedEncoding<int8_t>,
    ReversedEncoding<uint8_t>,
    ReversedEncoding<int16_t>,
    ReversedEncoding<uint16_t>,
    ReversedEncoding<int32_t>,
    ReversedEncoding<uint32_t>,
    ReversedEncoding<int64_t>,
    ReversedEncoding<uint64_t>>;

template <typename E>
class ReversedEncodingViewFuzzerTest : public ::testing::Test {};
TYPED_TEST_SUITE(ReversedEncodingViewFuzzerTest, ReversedViewTypes);

TYPED_TEST(ReversedEncodingViewFuzzerTest, readAtMatchesMaterialize) {
  // The view passes cacheEncodingView to the view of its nested stream.
  for (const auto cacheEnabled : {false, true}) {
    SCOPED_TRACE(::testing::Message() << "cache=" << cacheEnabled);
    runEncodingViewFuzzer<TypeParam>(
        FLAGS_view_fuzzer_iterations,
        FLAGS_view_fuzzer_max_rows,
        FLAGS_view_fuzzer_seed,
        Encoding::Options{.cacheEncodingView = cacheEnabled},
        CompressionType::Uncompressed);
  }
}

using SubIntSplitViewTypes = ::testing::Types<
    SubIntSplitEncoding<int32_t>,
    SubIntSplitEncoding<uint32_t>,
    SubIntSplitEncoding<int64_t>,
    SubIntSplitEncoding<uint64_t>,
    SubIntSplitEncoding<float>,
    SubIntSplitEncoding<double>>;

template <typename E>
class SubIntSplitEncodingViewFuzzerTest : public ::testing::Test {};
TYPED_TEST_SUITE(SubIntSplitEncodingViewFuzzerTest, SubIntSplitViewTypes);

TYPED_TEST(SubIntSplitEncodingViewFuzzerTest, readAtMatchesMaterialize) {
  for (const auto delta : {false, true}) {
    SCOPED_TRACE(::testing::Message() << "delta=" << delta);
    Encoding::Options options{};
    options.subIntSplitDeltaPreTransform = delta;
    runEncodingViewFuzzer<TypeParam>(
        FLAGS_view_fuzzer_iterations,
        FLAGS_view_fuzzer_max_rows,
        FLAGS_view_fuzzer_seed,
        options,
        CompressionType::Uncompressed,
        /*iterationSettings=*/nullptr,
        /*realNestedSelection=*/true);
  }
}

using HuffmanViewTypes = ::testing::Types<
    HuffmanEncoding<int8_t>,
    HuffmanEncoding<uint8_t>,
    HuffmanEncoding<int16_t>,
    HuffmanEncoding<uint16_t>,
    HuffmanEncoding<int32_t>,
    HuffmanEncoding<uint32_t>,
    HuffmanEncoding<int64_t>,
    HuffmanEncoding<uint64_t>>;

template <typename E>
class HuffmanEncodingViewFuzzerTest : public ::testing::Test {};
TYPED_TEST_SUITE(HuffmanEncodingViewFuzzerTest, HuffmanViewTypes);

TYPED_TEST(HuffmanEncodingViewFuzzerTest, readAtMatchesMaterialize) {
  runEncodingViewFuzzer<TypeParam>(
      FLAGS_view_fuzzer_iterations,
      FLAGS_view_fuzzer_max_rows,
      FLAGS_view_fuzzer_seed,
      Encoding::Options{},
      CompressionType::Uncompressed);
}

using SimdForBitpackViewTypes = ::testing::Types<
    SimdForBitpackEncoding<uint8_t>,
    SimdForBitpackEncoding<uint16_t>,
    SimdForBitpackEncoding<uint32_t>,
    SimdForBitpackEncoding<uint64_t>>;

template <typename E>
class SimdForBitpackEncodingViewFuzzerTest : public ::testing::Test {};
TYPED_TEST_SUITE(SimdForBitpackEncodingViewFuzzerTest, SimdForBitpackViewTypes);

TYPED_TEST(SimdForBitpackEncodingViewFuzzerTest, readAtMatchesMaterialize) {
  runEncodingViewFuzzer<TypeParam>(
      FLAGS_view_fuzzer_iterations,
      FLAGS_view_fuzzer_max_rows,
      FLAGS_view_fuzzer_seed,
      Encoding::Options{},
      CompressionType::Uncompressed);
}

using BlockBitPackingViewTypes = ::testing::Types<
    deprecated::BlockBitPackingEncoding<int8_t>,
    deprecated::BlockBitPackingEncoding<uint8_t>,
    deprecated::BlockBitPackingEncoding<int16_t>,
    deprecated::BlockBitPackingEncoding<uint16_t>,
    deprecated::BlockBitPackingEncoding<int32_t>,
    deprecated::BlockBitPackingEncoding<uint32_t>,
    deprecated::BlockBitPackingEncoding<int64_t>,
    deprecated::BlockBitPackingEncoding<uint64_t>,
    deprecated::BlockBitPackingEncoding<float>,
    deprecated::BlockBitPackingEncoding<double>>;

template <typename E>
class BlockBitPackingEncodingViewFuzzerTest : public ::testing::Test {};
TYPED_TEST_SUITE(
    BlockBitPackingEncodingViewFuzzerTest,
    BlockBitPackingViewTypes);

TYPED_TEST(BlockBitPackingEncodingViewFuzzerTest, readAtMatchesMaterialize) {
  runEncodingViewFuzzer<TypeParam>(
      FLAGS_view_fuzzer_iterations,
      FLAGS_view_fuzzer_max_rows,
      FLAGS_view_fuzzer_seed,
      Encoding::Options{},
      CompressionType::Uncompressed);
}

using BlockBitPackingV2ViewTypes = ::testing::Types<
    BlockBitPackingV2Encoding<int8_t>,
    BlockBitPackingV2Encoding<uint8_t>,
    BlockBitPackingV2Encoding<int16_t>,
    BlockBitPackingV2Encoding<uint16_t>,
    BlockBitPackingV2Encoding<int32_t>,
    BlockBitPackingV2Encoding<uint32_t>,
    BlockBitPackingV2Encoding<int64_t>,
    BlockBitPackingV2Encoding<uint64_t>,
    BlockBitPackingV2Encoding<float>,
    BlockBitPackingV2Encoding<double>>;

template <typename E>
class BlockBitPackingV2EncodingViewFuzzerTest : public ::testing::Test {};
TYPED_TEST_SUITE(
    BlockBitPackingV2EncodingViewFuzzerTest,
    BlockBitPackingV2ViewTypes);

TYPED_TEST(BlockBitPackingV2EncodingViewFuzzerTest, readAtMatchesMaterialize) {
  runEncodingViewFuzzer<TypeParam>(
      FLAGS_view_fuzzer_iterations,
      FLAGS_view_fuzzer_max_rows,
      FLAGS_view_fuzzer_seed,
      Encoding::Options{},
      CompressionType::Uncompressed);
}

using AlpViewTypes = ::testing::Types<ALPEncoding<float>, ALPEncoding<double>>;

template <typename E>
class AlpEncodingViewFuzzerTest : public ::testing::Test {};
TYPED_TEST_SUITE(AlpEncodingViewFuzzerTest, AlpViewTypes);

TYPED_TEST(AlpEncodingViewFuzzerTest, readAtMatchesMaterialize) {
  runEncodingViewFuzzer<TypeParam>(
      FLAGS_view_fuzzer_iterations,
      FLAGS_view_fuzzer_max_rows,
      FLAGS_view_fuzzer_seed,
      Encoding::Options{},
      CompressionType::Uncompressed);
}

using AlprdViewTypes =
    ::testing::Types<ALPRDEncoding<float>, ALPRDEncoding<double>>;

template <typename E>
class AlprdEncodingViewFuzzerTest : public ::testing::Test {};
TYPED_TEST_SUITE(AlprdEncodingViewFuzzerTest, AlprdViewTypes);

TYPED_TEST(AlprdEncodingViewFuzzerTest, readAtMatchesMaterialize) {
  runEncodingViewFuzzer<TypeParam>(
      FLAGS_view_fuzzer_iterations,
      FLAGS_view_fuzzer_max_rows,
      FLAGS_view_fuzzer_seed,
      Encoding::Options{},
      CompressionType::Uncompressed);
}
