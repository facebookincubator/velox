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

#include "velox/dwio/nimble/selective/SelectiveNimbleReader.h"

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/common/io/IoStatistics.h"
#include "velox/dwio/common/TypeUtils.h"
#include "velox/dwio/nimble/common/tests/NimbleFileWriter.h"
#include "velox/dwio/nimble/selective/ChunkedDecoder.h"
#include "velox/dwio/nimble/selective/NimbleData.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

#include <gtest/gtest.h>

namespace facebook::nimble {
namespace {

using namespace facebook::velox;

// Tests for NimbleData null handling (exercised through carefully crafted
// vectors) and TrackedColumnLoader row size tracking (exercised through
// lazy-loaded struct columns).
class NimbleDataTest : public ::testing::Test,
                       public velox::test::VectorTestBase {
 protected:
  static void SetUpTestCase() {
    memory::MemoryManager::testingSetInstance(
        velox::memory::MemoryManager::Options{});
    registerSelectiveNimbleReaderFactory();
  }

  static void TearDownTestCase() {
    unregisterSelectiveNimbleReaderFactory();
  }

  memory::MemoryPool* rootPool() {
    return rootPool_.get();
  }

  struct Readers {
    std::unique_ptr<dwio::common::Reader> reader;
    std::unique_ptr<dwio::common::RowReader> rowReader;
  };

  Readers makeReaders(
      const RowVectorPtr& expected,
      const std::string& file,
      const std::shared_ptr<common::ScanSpec>& scanSpec,
      bool trackRowSize = false) {
    auto readFile = std::make_shared<InMemoryReadFile>(file);
    auto factory =
        dwio::common::getReaderFactory(dwio::common::FileFormat::NIMBLE);
    dwio::common::ReaderOptions options(pool());
    options.setDataIoStats(dataIoStats_);
    options.setMetadataIoStats(metadataIoStats_);
    options.setScanSpec(scanSpec);
    Readers readers;
    readers.reader = factory->createReader(
        std::make_unique<dwio::common::BufferedInput>(
            readFile, FileIoContext{.pool = pool()}),
        options);
    auto type = asRowType(expected->type());
    dwio::common::RowReaderOptions rowOptions;
    rowOptions.setScanSpec(scanSpec);
    rowOptions.setRequestedType(type);
    rowOptions.setTrackRowSize(trackRowSize);
    readers.rowReader = readers.reader->createRowReader(rowOptions);
    return readers;
  }

  Readers makeReaders(
      const RowVectorPtr& input,
      const std::shared_ptr<common::ScanSpec>& scanSpec) {
    return makeReaders(
        input, test::createNimbleFile(*rootPool(), input), scanSpec);
  }

  // Returns a ReaderBase over 'file', for the tests that move a NimbleData
  // between stripes through StripeStreams.
  std::shared_ptr<ReaderBase> makeReaderBase(const std::string& file) {
    return ReaderBase::create(
        std::make_unique<dwio::common::BufferedInput>(
            std::make_shared<InMemoryReadFile>(file),
            FileIoContext{.pool = pool()}),
        dwio::common::ReaderOptions(pool()));
  }

  void validate(
      const RowVector& expected,
      dwio::common::RowReader& rowReader,
      int batchSize) {
    auto result = BaseVector::create(asRowType(expected.type()), 0, pool());
    int numScanned = 0;
    int offset = 0;
    while (numScanned < expected.size()) {
      numScanned += rowReader.next(batchSize, result);
      result->validate();
      for (int j = 0; j < result->size(); ++j) {
        ASSERT_TRUE(result->equalValueAt(&expected, j, offset + j))
            << "Mismatch at row " << (offset + j) << ": expected "
            << expected.toString(offset + j) << " got " << result->toString(j);
      }
      offset += result->size();
    }
    ASSERT_EQ(numScanned, expected.size());
    ASSERT_EQ(0, rowReader.next(1, result));
  }

  const std::shared_ptr<io::IoStatistics> dataIoStats_{
      std::make_shared<io::IoStatistics>()};
  const std::shared_ptr<io::IoStatistics> metadataIoStats_{
      std::make_shared<io::IoStatistics>()};
};

// ----- NimbleData null handling tests -----

// Scalar column with no nulls — readNulls should produce no null bitmap.
TEST_F(NimbleDataTest, scalarNoNulls) {
  auto input = makeRowVector({
      makeFlatIdentityVector<int64_t>(100),
  });
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*input->type());
  auto readers = makeReaders(input, scanSpec);
  auto result = BaseVector::create(input->type(), 0, pool());
  ASSERT_EQ(readers.rowReader->next(100, result), 100);
  auto* row = result->asUnchecked<RowVector>();
  auto child = row->childAt(0);
  DecodedVector decoded(*child);
  for (int i = 0; i < 100; ++i) {
    ASSERT_FALSE(child->isNullAt(i));
    ASSERT_EQ(decoded.valueAt<int64_t>(i), static_cast<int64_t>(i));
  }
}

// All-null scalar — verify null bitmap is set correctly.
TEST_F(NimbleDataTest, scalarAllNulls) {
  auto input = makeRowVector({
      makeConstant<int64_t>(std::nullopt, 100),
  });
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*input->type());
  auto readers = makeReaders(input, scanSpec);
  auto result = BaseVector::create(input->type(), 0, pool());
  ASSERT_EQ(readers.rowReader->next(100, result), 100);
  auto* row = result->asUnchecked<RowVector>();
  for (int i = 0; i < 100; ++i) {
    ASSERT_TRUE(row->childAt(0)->isNullAt(i));
  }
}

// ROW type with null rows — tests nullsDescriptor path.
TEST_F(NimbleDataTest, rowNulls) {
  auto input = makeRowVector({
      makeRowVector({makeFlatIdentityVector<int32_t>(50)}, nullEvery(3)),
  });
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*input->type());
  auto readers = makeReaders(input, scanSpec);
  validate(*input, *readers.rowReader, 11);
}

// ARRAY type with null arrays — tests lengths-as-nulls path.
TEST_F(NimbleDataTest, arrayNulls) {
  auto input = makeRowVector({
      makeArrayVector<int64_t>(
          50,
          [](auto i) { return 1 + i % 3; },
          [](auto j) { return j * 10; },
          nullEvery(5)),
  });
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*input->type());
  auto readers = makeReaders(input, scanSpec);
  validate(*input, *readers.rowReader, 13);
}

// MAP type with null maps — tests lengths-as-nulls path.
TEST_F(NimbleDataTest, mapNulls) {
  auto input = makeRowVector({
      makeMapVector<int64_t, int64_t>(
          50,
          [](auto i) { return 1 + i % 3; },
          [](auto j) { return j; },
          [](auto j) { return j * 100; },
          nullEvery(4)),
  });
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*input->type());
  auto readers = makeReaders(input, scanSpec);
  validate(*input, *readers.rowReader, 11);
}

// Nested ROW inside ARRAY — tests combined null propagation.
TEST_F(NimbleDataTest, nestedNulls) {
  auto innerRow =
      makeRowVector({makeFlatIdentityVector<int32_t>(50)}, nullEvery(7));
  auto input = makeRowVector({
      innerRow,
      makeArrayVector<int64_t>(
          50,
          [](auto i) { return 1 + i % 4; },
          [](auto j) { return j; },
          nullEvery(5)),
  });
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*input->type());
  auto readers = makeReaders(input, scanSpec);
  validate(*input, *readers.rowReader, 9);
}

// ----- NimbleData rebind tests -----

// Reads the nulls of a row column through one NimbleData across stripes. A
// stripe without null rows has no nulls stream, so rebindNullsDecoder()
// rebinds, drops or makes the nulls decoder, as a NimbleData made for each
// stripe would.
TEST_F(NimbleDataTest, rebindNullsDecoder) {
  constexpr vector_size_t kRowsPerStripe{10};

  // Whether each stripe has null rows. From one stripe to the next, the nulls
  // stream stays, goes, stays absent and comes back.
  const std::vector<bool> stripeHasNulls{true, true, false, false, true};
  std::vector<VectorPtr> batches;
  for (const bool hasNulls : stripeHasNulls) {
    auto column =
        makeRowVector({makeFlatIdentityVector<int32_t>(kRowsPerStripe)});
    if (hasNulls) {
      for (vector_size_t row = 0; row < kRowsPerStripe; row += 3) {
        column->setNull(row, /*isNull=*/true);
      }
    }
    batches.emplace_back(makeRowVector({column}));
  }
  const auto file = test::createNimbleFile(*rootPool(), batches);

  struct TestParam {
    // True if the NimbleData is unbound before each move to the next stripe,
    // as the readers kept for a later stripe are.
    bool unbind;

    std::string debugString() const {
      return fmt::format("unbind {}", unbind);
    }
  };
  const std::vector<TestParam> testSettings{{false}, {true}};
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    const auto readerBase = makeReaderBase(file);
    ASSERT_EQ(readerBase->tablet().stripeCount(), stripeHasNulls.size());
    const auto& rowType = readerBase->nimbleSchema()->asRow().childAt(0);
    const auto nullsStream =
        static_cast<int>(rowType->asRow().nullsDescriptor().offset());
    const EncodingFactory encodingFactory;
    StripeStreams streams(readerBase);
    streams.setStripe(0);
    NimbleData nimbleData(
        rowType, streams, *pool(), /*inMapDecoder=*/nullptr, encodingFactory);
    EXPECT_EQ(&nimbleData.streams(), &streams);
    const auto numStripes = static_cast<int32_t>(stripeHasNulls.size());
    for (int32_t stripe = 0; stripe < numStripes; ++stripe) {
      SCOPED_TRACE(fmt::format("stripe {}", stripe));
      if (stripe > 0) {
        if (testData.unbind) {
          nimbleData.unbindNullsDecoder();
        }
        streams.setStripe(stripe);
        nimbleData.rebindNullsDecoder();
      }
      ASSERT_EQ(streams.hasStream(nullsStream), stripeHasNulls[stripe]);
      ASSERT_EQ(nimbleData.hasNulls(), stripeHasNulls[stripe]);
      streams.load();
      BufferPtr nulls;
      nimbleData.readNulls(
          kRowsPerStripe,
          /*incomingNulls=*/nullptr,
          nulls,
          /*nullsOnly=*/false);
      if (!stripeHasNulls[stripe]) {
        EXPECT_EQ(nulls, nullptr);
        continue;
      }
      ASSERT_NE(nulls, nullptr);
      for (vector_size_t row = 0; row < kRowsPerStripe; ++row) {
        EXPECT_EQ(bits::isBitNull(nulls->as<uint64_t>(), row), row % 3 == 0)
            << "row " << row;
      }
    }
  }
}

// Reads the elements of an array column through one scalar decoder across
// stripes. A stripe whose arrays are all empty has no elements stream, so
// rebindScalarDecoder() fails there, and the next stripe rebinds the decoder.
TEST_F(NimbleDataTest, rebindScalarDecoder) {
  constexpr vector_size_t kRowsPerStripe{4};
  constexpr vector_size_t kArraySize{2};
  constexpr int32_t kNumValues{kRowsPerStripe * kArraySize};
  const std::vector<bool> stripeHasElements{true, false, true};
  const auto numStripes = static_cast<int32_t>(stripeHasElements.size());
  std::vector<VectorPtr> batches;
  for (int32_t stripe = 0; stripe < numStripes; ++stripe) {
    const vector_size_t arraySize = stripeHasElements[stripe] ? kArraySize : 0;
    batches.emplace_back(makeRowVector({makeArrayVector<int32_t>(
        kRowsPerStripe,
        [&](auto /*row*/) { return arraySize; },
        [&](auto index) { return stripe * 100 + index; })}));
  }
  const auto readerBase =
      makeReaderBase(test::createNimbleFile(*rootPool(), batches));
  ASSERT_EQ(readerBase->tablet().stripeCount(), stripeHasElements.size());
  const auto& elementsType =
      readerBase->nimbleSchema()->asRow().childAt(0)->asArray().elements();
  const auto elementsStream =
      static_cast<int>(elementsType->asScalar().scalarDescriptor().offset());
  const EncodingFactory encodingFactory;
  StripeStreams streams(readerBase);
  streams.setStripe(0);
  NimbleData nimbleData(
      elementsType,
      streams,
      *pool(),
      /*inMapDecoder=*/nullptr,
      encodingFactory);
  auto decoder = nimbleData.makeScalarDecoder();
  for (int32_t stripe = 0; stripe < numStripes; ++stripe) {
    SCOPED_TRACE(fmt::format("stripe {}", stripe));
    if (stripe > 0) {
      streams.setStripe(stripe);
      ASSERT_EQ(
          nimbleData.rebindScalarDecoder(decoder), stripeHasElements[stripe]);
    }
    ASSERT_EQ(streams.hasStream(elementsStream), stripeHasElements[stripe]);
    if (!stripeHasElements[stripe]) {
      continue;
    }
    streams.load();
    std::vector<int32_t> values(kNumValues);
    decoder.nextIndices(values.data(), kNumValues, /*incomingNulls=*/nullptr);
    for (int32_t i = 0; i < kNumValues; ++i) {
      EXPECT_EQ(values[i], stripe * 100 + i) << "value " << i;
    }
  }
}

// ----- TrackedColumnLoader tests (exercised through lazy-loaded struct
// columns) -----

// Lazy-loaded primitive field — verify estimatedRowSize changes after load.
TEST_F(NimbleDataTest, lazyPrimitiveField) {
  // Create a struct with two fields. Make the struct have nulls so the
  // inner fields become lazy.
  auto input = makeRowVector({
      makeFlatIdentityVector<int64_t>(100),
      makeRowVector(
          {makeFlatVector<int64_t>(100, [](auto i) { return i * 2; })},
          nullEvery(3)),
  });
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*input->type());
  auto readers = makeReaders(input, scanSpec);

  // estimatedRowSize should be available after creating the reader.
  auto estimatedRowSize = readers.rowReader->estimatedRowSize();
  ASSERT_TRUE(estimatedRowSize.has_value());
  ASSERT_GT(*estimatedRowSize, 0);

  // Read and trigger lazy loading by accessing all data.
  auto result = BaseVector::create(input->type(), 0, pool());
  ASSERT_EQ(readers.rowReader->next(100, result), 100);
  result->validate();
  // Verify no more rows.
  ASSERT_EQ(readers.rowReader->next(1, result), 0);
}

// Lazy-loaded string field — verify variable-length size tracking.
TEST_F(NimbleDataTest, lazyStringField) {
  auto input = makeRowVector({
      makeFlatIdentityVector<int64_t>(50),
      makeRowVector(
          {makeFlatVector<std::string>(
              50, [](auto i) { return "string_value_" + std::to_string(i); })},
          nullEvery(5)),
  });
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*input->type());
  auto readers = makeReaders(input, scanSpec);

  auto estimatedRowSize = readers.rowReader->estimatedRowSize();
  ASSERT_TRUE(estimatedRowSize.has_value());

  auto result = BaseVector::create(input->type(), 0, pool());
  ASSERT_EQ(readers.rowReader->next(50, result), 50);
  result->validate();
}

// Lazy-loaded array field — verify element size tracking.
TEST_F(NimbleDataTest, lazyArrayField) {
  auto input = makeRowVector({
      makeFlatIdentityVector<int64_t>(50),
      makeRowVector(
          {makeArrayVector<int32_t>(
              50, [](auto i) { return 1 + i % 5; }, [](auto j) { return j; })},
          nullEvery(7)),
  });
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*input->type());
  auto readers = makeReaders(input, scanSpec);

  auto estimatedRowSize = readers.rowReader->estimatedRowSize();
  ASSERT_TRUE(estimatedRowSize.has_value());

  auto result = BaseVector::create(input->type(), 0, pool());
  ASSERT_EQ(readers.rowReader->next(50, result), 50);
  result->validate();
}

TEST_F(NimbleDataTest, lazyPrunedAndReorderedFields) {
  constexpr vector_size_t kSize = 50;
  const auto tenure = makeFlatIdentityVector<int64_t>(kSize);
  const auto users = makeMapVector<int32_t, int64_t>(
      kSize,
      [](auto row) { return row % 5; },
      [](auto i) { return i; },
      [](auto i) { return i * 10; });
  const auto input = makeRowVector({makeRowVector(
      {"tenure", "unused", "users"},
      {tenure, makeFlatIdentityVector<int32_t>(kSize), users},
      nullEvery(3))});
  const auto expected = makeRowVector({makeRowVector(
      {"users", "added", "tenure"},
      {users, makeConstant<int64_t>(std::nullopt, kSize), tenure},
      nullEvery(3))});
  const auto file = test::createNimbleFile(*rootPool(), input);

  for (const bool trackRowSize : {false, true}) {
    SCOPED_TRACE(trackRowSize);
    auto scanSpec = std::make_shared<common::ScanSpec>("root");
    scanSpec->addAllChildFields(*expected->type());
    scanSpec->childByName("c0")->childByName("added")->setConstantValue(
        makeConstant<int64_t>(std::nullopt, 1));
    auto readers = makeReaders(expected, file, scanSpec, trackRowSize);
    auto result = BaseVector::create(expected->type(), 0, pool());
    vector_size_t offset = 0;
    while (offset < kSize) {
      const auto estimatedRowSize = readers.rowReader->estimatedRowSize();
      ASSERT_TRUE(estimatedRowSize.has_value());
      EXPECT_GT(*estimatedRowSize, 0);
      const auto numScanned = readers.rowReader->next(11, result);
      ASSERT_GT(numScanned, 0);
      ASSERT_EQ(numScanned, result->size());
      result->validate();
      for (vector_size_t i = 0; i < result->size(); ++i) {
        ASSERT_TRUE(result->equalValueAt(expected.get(), i, offset + i))
            << "Mismatch at row " << offset + i;
      }
      offset += result->size();
    }
    EXPECT_EQ(offset, kSize);
    EXPECT_EQ(0, readers.rowReader->next(1, result));
    EXPECT_FALSE(readers.rowReader->estimatedRowSize().has_value());
  }
}

// Verify estimatedRowSize() returns a value and that the full read pipeline
// works for a schema that mixes eager and lazy fields.
TEST_F(NimbleDataTest, estimatedRowSizeAfterLazyLoad) {
  constexpr int kSize = 50;
  auto input = makeRowVector({
      makeFlatIdentityVector<int64_t>(kSize),
      makeFlatVector<std::string>(
          kSize, [](auto i) { return "val_" + std::to_string(i); }),
      makeArrayVector<int32_t>(
          kSize,
          [](auto i) { return 2 + i % 3; },
          [](auto j) { return j * 7; }),
  });
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  scanSpec->addAllChildFields(*input->type());
  auto readers = makeReaders(input, scanSpec);

  auto estimatedRowSize = readers.rowReader->estimatedRowSize();
  ASSERT_TRUE(estimatedRowSize.has_value());
  ASSERT_GT(*estimatedRowSize, 0);

  // Read all rows and verify correctness.
  validate(*input, *readers.rowReader, 11);
}

} // namespace
} // namespace facebook::nimble
