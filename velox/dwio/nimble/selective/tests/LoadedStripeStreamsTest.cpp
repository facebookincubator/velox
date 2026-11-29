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

#include "velox/dwio/nimble/selective/LoadedStripeStreams.h"

#include <gtest/gtest.h>

#include <functional>
#include <numeric>

#include "velox/common/file/File.h"
#include "velox/common/io/IoStatistics.h"
#include "velox/dwio/common/BufferedInput.h"
#include "velox/dwio/common/ScanSpec.h"
#include "velox/dwio/nimble/common/tests/GTestUtils.h"
#include "velox/dwio/nimble/common/tests/NimbleFileWriter.h"
#include "velox/dwio/nimble/encodings/common/EncodingFactory.h"
#include "velox/dwio/nimble/selective/ColumnReader.h"
#include "velox/dwio/nimble/selective/NimbleData.h"
#include "velox/dwio/nimble/selective/ReaderBase.h"
#include "velox/vector/fuzzer/VectorFuzzer.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

namespace facebook::nimble {
namespace {

using namespace facebook::velox;

constexpr vector_size_t kRowsPerBatch{200};
constexpr uint32_t kBatchesPerStripe{4};
constexpr vector_size_t kRowsPerStripe{kRowsPerBatch * kBatchesPerStripe};
constexpr uint32_t kNumStripes{3};

// Checks that column readers read the same rows from stripe streams already in
// memory as from the reader's BufferedInput.
class LoadedStripeStreamsTest : public ::testing::Test,
                                public velox::test::VectorTestBase {
 protected:
  // Creates the scan spec of one read. Each reader gets its own spec because
  // readers record per-read state in it.
  using ScanSpecFactory = std::function<std::shared_ptr<common::ScanSpec>()>;

  // Holds a written file and what reading it needs.
  struct TestFile {
    std::string data;
    std::shared_ptr<ReaderBase> readerBase;
    std::unique_ptr<EncodingFactory> encodingFactory;
  };

  // Holds the bytes of every stream of one stripe at its stream id.
  struct LoadedStripe {
    // Keeps the stream bytes alive.
    std::vector<std::unique_ptr<StreamLoader>> loaders;
    std::vector<std::string_view> streams;
    std::vector<uint32_t> fileStreamIds;
    std::shared_ptr<const index::ChunkStatsGroup> chunkStats;
  };

  static void SetUpTestCase() {
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
  }

  // Generates 'kNumStripes' stripes of rows of 'rowType' with nulls.
  RowVectorPtr makeInput(const RowTypePtr& rowType) {
    VectorFuzzer::Options options;
    options.vectorSize = kRowsPerStripe * kNumStripes;
    options.nullRatio = 0.1;
    options.stringLength = 16;
    options.stringVariableLength = true;
    options.containerLength = 4;
    options.timestampPrecision =
        VectorFuzzer::Options::TimestampPrecision::kMicroSeconds;
    VectorFuzzer fuzzer(options, pool(), /*seed=*/42);
    return fuzzer.fuzzInputFlatRow(rowType);
  }

  // Writes 'input' in batches of kRowsPerBatch rows. Flushes a stripe every
  // kBatchesPerStripe batches and a chunk after every batch, so each stream of
  // a stripe spans several chunks. Writes chunk statistics for every stream.
  std::unique_ptr<TestFile> writeFile(
      const RowVectorPtr& input,
      folly::F14FastMap<std::string, std::set<std::string>> flatMapColumns) {
    std::vector<VectorPtr> batches;
    for (vector_size_t offset = 0; offset < input->size();
         offset += kRowsPerBatch) {
      batches.push_back(input->slice(offset, kRowsPerBatch));
    }
    WriterOptions options;
    options.flatMapColumns = std::move(flatMapColumns);
    options.enableChunking = true;
    options.minStreamChunkRawSize = 0;
    options.enableChunkStats = true;
    options.chunkStatsMinAvgChunks = 0;
    auto numBatches = std::make_shared<uint32_t>(0);
    options.flushPolicyFactory = [numBatches]() {
      return std::make_unique<LambdaFlushPolicy>(
          [numBatches](const StripeProgress&) {
            return ++*numBatches % kBatchesPerStripe == 0;
          },
          [](const StripeProgress&) { return true; });
    };

    auto file = std::make_unique<TestFile>();
    file->data = test::createNimbleFile(
        *rootPool_, batches, std::move(options), /*flushAfterWrite=*/false);
    dwio::common::ReaderOptions readerOptions(pool());
    readerOptions.setDataIoStats(dataIoStats_);
    readerOptions.setMetadataIoStats(metadataIoStats_);
    file->readerBase = ReaderBase::create(
        std::make_unique<dwio::common::BufferedInput>(
            std::make_shared<InMemoryReadFile>(std::string_view{file->data}),
            FileIoContext{.pool = pool()}),
        readerOptions);
    Encoding::Options encodingOptions;
    encodingOptions.useVarintRowCount =
        file->readerBase->tablet().properties().compactRowCountEncoding();
    file->encodingFactory = std::make_unique<EncodingFactory>(encodingOptions);
    return file;
  }

  // Loads every stream of 'stripe' into memory.
  static LoadedStripe loadStripe(
      const ReaderBase& readerBase,
      uint32_t stripe) {
    const auto& tablet = readerBase.tablet();
    const auto stripeIdentifier = tablet.stripeIdentifier(stripe);
    LoadedStripe loaded;
    loaded.fileStreamIds.resize(tablet.streamCount(stripeIdentifier));
    std::iota(loaded.fileStreamIds.begin(), loaded.fileStreamIds.end(), 0);
    loaded.loaders = tablet.load(stripeIdentifier, loaded.fileStreamIds);
    loaded.streams.resize(loaded.loaders.size());
    for (size_t i = 0; i < loaded.loaders.size(); ++i) {
      if (loaded.loaders[i] != nullptr) {
        loaded.streams[i] = loaded.loaders[i]->getStream();
      }
    }
    loaded.chunkStats = stripeIdentifier.chunkStats();
    return loaded;
  }

  // Builds a root column reader that reads 'file' through 'streams'.
  std::unique_ptr<dwio::common::SelectiveColumnReader> buildReader(
      const TestFile& file,
      StripeStreamSource& streams,
      common::ScanSpec& scanSpec) {
    NimbleParams params(
        *pool(),
        splitStats_,
        file.readerBase->nimbleSchema(),
        streams,
        /*rowSizeTracker=*/nullptr,
        *file.encodingFactory);
    auto reader = buildColumnReader(
        file.readerBase->fileSchema(),
        file.readerBase->fileSchemaWithId(),
        params,
        scanSpec,
        /*isRoot=*/true);
    reader->setIsTopLevel();
    return reader;
  }

  // Reads the first 'numRows' rows through 'reader' and returns the rows that
  // pass its filters.
  RowVectorPtr readRows(
      dwio::common::SelectiveColumnReader& reader,
      const RowTypePtr& rowType,
      vector_size_t numRows) {
    VectorPtr result = BaseVector::create(rowType, 0, pool());
    reader.next(numRows, result, /*mutation=*/nullptr);
    result->loadedVector();
    return std::static_pointer_cast<RowVector>(result);
  }

  // Reads 'rows' of a stripe through 'reader' in one sparse read.
  RowVectorPtr readSparseRows(
      dwio::common::SelectiveColumnReader& reader,
      const RowTypePtr& rowType,
      const std::vector<vector_size_t>& rows) {
    reader.read(
        /*offset=*/0,
        RowSet(rows.data(), rows.size()),
        /*incomingNulls=*/nullptr);
    VectorPtr result = BaseVector::create(rowType, 0, pool());
    reader.getValues(reader.outputRows(), &result);
    result->loadedVector();
    return std::static_pointer_cast<RowVector>(result);
  }

  // Reads every row of 'stripe' that passes the scan spec from the reader's
  // BufferedInput, then from the stripe's streams loaded into memory, with and
  // without chunk indexes. Checks that the loaded reads match the
  // BufferedInput read, and that the BufferedInput read matches 'expected'
  // when it is not null. Every reader stays alive until its rows are compared,
  // because decoded strings can point into the stream bytes. Returns the number
  // of rows read.
  vector_size_t verifyStripe(
      TestFile& file,
      uint32_t stripe,
      const ScanSpecFactory& makeScanSpec,
      const RowVectorPtr& expected) {
    SCOPED_TRACE(fmt::format("stripe {}", stripe));
    const auto& rowType = file.readerBase->fileSchema();
    const auto numRows = static_cast<vector_size_t>(
        file.readerBase->tablet().stripeRowCount(stripe));

    auto bufferedScanSpec = makeScanSpec();
    StripeStreams bufferedStreams(file.readerBase);
    bufferedStreams.setStripe(static_cast<int>(stripe));
    auto bufferedReader = buildReader(file, bufferedStreams, *bufferedScanSpec);
    bufferedStreams.load();
    const auto buffered = readRows(*bufferedReader, rowType, numRows);
    if (expected != nullptr) {
      velox::test::assertEqualVectors(expected, buffered);
    }

    const auto loaded = loadStripe(*file.readerBase, stripe);
    for (const bool withChunkIndex : {true, false}) {
      SCOPED_TRACE(fmt::format("withChunkIndex {}", withChunkIndex));
      LoadedStripeStreams streams(
          loaded.streams,
          stripe,
          withChunkIndex ? loaded.chunkStats : nullptr,
          withChunkIndex ? std::span<const uint32_t>{loaded.fileStreamIds}
                         : std::span<const uint32_t>{});
      for (uint32_t streamId = 0; streamId < loaded.streams.size();
           ++streamId) {
        EXPECT_EQ(
            streams.hasStream(static_cast<int>(streamId)),
            bufferedStreams.hasStream(static_cast<int>(streamId)))
            << "stream " << streamId;
      }
      auto scanSpec = makeScanSpec();
      auto reader = buildReader(file, streams, *scanSpec);
      velox::test::assertEqualVectors(
          buffered, readRows(*reader, rowType, numRows));
    }
    return buffered->size();
  }

  // Returns the input rows of 'stripe'.
  static RowVectorPtr stripeRows(const RowVectorPtr& input, uint32_t stripe) {
    return std::static_pointer_cast<RowVector>(input->slice(
        static_cast<vector_size_t>(stripe) * kRowsPerStripe, kRowsPerStripe));
  }

  // Returns a scan spec factory that reads every column of 'rowType'.
  static ScanSpecFactory readAll(const RowTypePtr& rowType) {
    return [rowType]() {
      auto scanSpec = std::make_shared<common::ScanSpec>("root");
      scanSpec->addAllChildFields(*rowType);
      return scanSpec;
    };
  }

  const std::shared_ptr<io::IoStatistics> dataIoStats_{
      std::make_shared<io::IoStatistics>()};
  const std::shared_ptr<io::IoStatistics> metadataIoStats_{
      std::make_shared<io::IoStatistics>()};
  dwio::common::SplitStats splitStats_{dwio::common::FileFormat::NIMBLE};
};

TEST_F(LoadedStripeStreamsTest, readsMatchBufferedInput) {
  const auto rowType = ROW({
      {"c0", BIGINT()},
      {"c1", INTEGER()},
      {"c2", SMALLINT()},
      {"c3", TINYINT()},
      {"c4", BOOLEAN()},
      {"c5", DOUBLE()},
      {"c6", REAL()},
      {"c7", VARCHAR()},
      {"c8", TIMESTAMP()},
      {"c9", ARRAY(BIGINT())},
      {"c10", MAP(BIGINT(), VARCHAR())},
      {"c11", ROW({{"a", BIGINT()}, {"b", VARCHAR()}})},
  });
  const auto input = makeInput(rowType);
  auto file = writeFile(input, /*flatMapColumns=*/{});
  ASSERT_EQ(file->readerBase->tablet().stripeCount(), kNumStripes);
  for (uint32_t stripe = 0; stripe < kNumStripes; ++stripe) {
    verifyStripe(*file, stripe, readAll(rowType), stripeRows(input, stripe));
  }
}

TEST_F(LoadedStripeStreamsTest, flatMapsMatchBufferedInput) {
  // Draws keys from a small domain so the flat map has a few key streams. Keys
  // of one map are consecutive elements, so 'index % 7' keeps them distinct.
  constexpr vector_size_t kNumRows{kRowsPerStripe * kNumStripes};
  const auto input = makeRowVector(
      {"c0", "c1"},
      {
          makeFlatVector<int64_t>(kNumRows, [](auto row) { return row; }),
          makeMapVector<int32_t, int64_t>(
              kNumRows,
              /*sizeAt=*/[](auto row) { return row % 4; },
              /*keyAt=*/[](auto index) { return index % 7; },
              /*valueAt=*/[](auto index) { return index; },
              /*isNullAt=*/[](auto row) { return row % 11 == 0; },
              /*valueIsNullAt=*/[](auto index) { return index % 13 == 0; }),
      });
  const auto rowType = asRowType(input->type());
  auto file = writeFile(input, /*flatMapColumns=*/{{"c1", {}}});
  ASSERT_TRUE(
      file->readerBase->nimbleSchema()->asRow().childAt(1)->isFlatMap());
  for (uint32_t stripe = 0; stripe < kNumStripes; ++stripe) {
    verifyStripe(*file, stripe, readAll(rowType), stripeRows(input, stripe));
  }
}

TEST_F(LoadedStripeStreamsTest, filtersMatchBufferedInput) {
  const auto rowType = ROW({
      {"c0", BIGINT()},
      {"c1", VARCHAR()},
      {"c2", ARRAY(BIGINT())},
      {"c3", ROW({{"a", BIGINT()}, {"b", VARCHAR()}})},
  });
  const auto input = makeInput(rowType);
  auto file = writeFile(input, /*flatMapColumns=*/{});
  // The fuzzer draws BIGINT values uniformly from [0, max], so a bound at half
  // of max keeps about half of the rows.
  constexpr int64_t kMiddle{std::numeric_limits<int64_t>::max() / 2};
  const auto makeScanSpec = [&]() {
    auto scanSpec = std::make_shared<common::ScanSpec>("root");
    scanSpec->addAllChildFields(*rowType);
    scanSpec->childByName("c0")->setFilter(
        std::make_unique<common::BigintRange>(
            /*lower=*/0, kMiddle, /*nullAllowed=*/false));
    scanSpec->childByName("c1")->setFilter(
        std::make_unique<common::IsNotNull>());
    scanSpec->childByName("c2")->setFilter(
        std::make_unique<common::IsNotNull>());
    scanSpec->childByName("c3")->childByName("a")->setFilter(
        std::make_unique<common::BigintRange>(
            kMiddle,
            std::numeric_limits<int64_t>::max(),
            /*nullAllowed=*/true));
    return scanSpec;
  };
  for (uint32_t stripe = 0; stripe < kNumStripes; ++stripe) {
    const auto numRows =
        verifyStripe(*file, stripe, makeScanSpec, /*expected=*/nullptr);
    EXPECT_GT(numRows, 0);
    EXPECT_LT(numRows, kRowsPerStripe);
  }
}

TEST_F(LoadedStripeStreamsTest, allNullColumnsMatchBufferedInput) {
  const auto input = makeRowVector({
      makeFlatVector<int64_t>(
          kRowsPerStripe * kNumStripes, [](auto row) { return row; }),
      makeAllNullFlatVector<int64_t>(kRowsPerStripe * kNumStripes),
      makeAllNullFlatVector<StringView>(kRowsPerStripe * kNumStripes),
  });
  auto file = writeFile(input, /*flatMapColumns=*/{});
  for (uint32_t stripe = 0; stripe < kNumStripes; ++stripe) {
    verifyStripe(
        *file,
        stripe,
        readAll(asRowType(input->type())),
        stripeRows(input, stripe));
  }
}

TEST_F(LoadedStripeStreamsTest, sparseReadsUseChunkIndexes) {
  const auto rowType = ROW({
      {"c0", BIGINT()},
      {"c1", VARCHAR()},
      {"c2", ARRAY(BIGINT())},
  });
  const auto input = makeInput(rowType);
  auto file = writeFile(input, /*flatMapColumns=*/{});
  const auto c0StreamId = file->readerBase->nimbleSchema()
                              ->asRow()
                              .childAt(0)
                              ->asScalar()
                              .scalarDescriptor()
                              .offset();
  std::vector<vector_size_t> rows;
  for (vector_size_t row = 3; row < kRowsPerStripe; row += 97) {
    rows.push_back(row);
  }

  for (uint32_t stripe = 0; stripe < kNumStripes; ++stripe) {
    SCOPED_TRACE(fmt::format("stripe {}", stripe));
    const auto loaded = loadStripe(*file->readerBase, stripe);
    for (const bool withChunkIndex : {true, false}) {
      SCOPED_TRACE(fmt::format("withChunkIndex {}", withChunkIndex));
      LoadedStripeStreams streams(
          loaded.streams,
          stripe,
          withChunkIndex ? loaded.chunkStats : nullptr,
          withChunkIndex ? std::span<const uint32_t>{loaded.fileStreamIds}
                         : std::span<const uint32_t>{});
      const auto streamIndex =
          streams.streamIndex(static_cast<int>(c0StreamId));
      if (withChunkIndex) {
        ASSERT_NE(streamIndex, nullptr);
        ASSERT_EQ(
            streamIndex->rowCount(), static_cast<uint32_t>(kRowsPerStripe));
        const auto [startChunk, endChunk] = streamIndex->chunkRange();
        ASSERT_GT(endChunk - startChunk, 1u);
      } else {
        ASSERT_EQ(streamIndex, nullptr);
      }

      auto scanSpec = readAll(rowType)();
      auto reader = buildReader(*file, streams, *scanSpec);
      const auto expected = BaseVector::wrapInDictionary(
          /*nulls=*/nullptr,
          makeIndices(
              static_cast<vector_size_t>(rows.size()),
              [&](auto index) { return rows[index]; }),
          static_cast<vector_size_t>(rows.size()),
          stripeRows(input, stripe));
      velox::test::assertEqualVectors(
          expected, readSparseRows(*reader, rowType, rows));
    }
  }
}

TEST_F(LoadedStripeStreamsTest, chunkIndexesNeedFileStreamIds) {
  const auto input = makeRowVector({makeFlatVector<int64_t>(
      kRowsPerStripe * kNumStripes, [](auto row) { return row; })});
  auto file = writeFile(input, /*flatMapColumns=*/{});
  const auto loaded = loadStripe(*file->readerBase, /*stripe=*/0);
  ASSERT_NE(loaded.chunkStats, nullptr);
  NIMBLE_ASSERT_USER_THROW(
      LoadedStripeStreams(
          loaded.streams,
          /*stripe=*/0,
          loaded.chunkStats,
          /*fileStreamIds=*/{}),
      "Chunk indexes need a file stream id for every stream");
}

TEST_F(LoadedStripeStreamsTest, absentStreams) {
  const std::vector<std::string_view> streamBytes{"abc", ""};
  LoadedStripeStreams streams(
      streamBytes, /*stripe=*/0, /*chunkStats=*/nullptr, /*fileStreamIds=*/{});
  EXPECT_TRUE(streams.hasStream(0));
  EXPECT_FALSE(streams.hasStream(1));
  EXPECT_FALSE(streams.hasStream(2));
  EXPECT_EQ(streams.enqueue(1, /*lazyColumnIo=*/false), nullptr);
  EXPECT_EQ(streams.enqueue(2, /*lazyColumnIo=*/false), nullptr);
  EXPECT_EQ(streams.streamIndex(0), nullptr);
  EXPECT_TRUE(streams.dictionaryAlphabetLoader(0) == nullptr);

  auto input = streams.enqueue(0, /*lazyColumnIo=*/false);
  ASSERT_NE(input, nullptr);
  const void* data{nullptr};
  int32_t size{0};
  ASSERT_TRUE(input->Next(&data, &size));
  EXPECT_EQ(data, streamBytes[0].data());
  EXPECT_EQ(static_cast<size_t>(size), streamBytes[0].size());
  EXPECT_FALSE(input->Next(&data, &size));
}

TEST_F(LoadedStripeStreamsTest, rejectsLazyInput) {
  const std::vector<std::string_view> streamBytes{"abc"};
  LoadedStripeStreams streams(
      streamBytes, /*stripe=*/0, /*chunkStats=*/nullptr, /*fileStreamIds=*/{});
  NIMBLE_ASSERT_USER_THROW(
      streams.createLazyInput(), "LoadedStripeStreams has no lazy input");
  NIMBLE_ASSERT_USER_THROW(
      streams.enqueue(0, /*lazyColumnIo=*/true),
      "LoadedStripeStreams has no lazy input");
}

} // namespace
} // namespace facebook::nimble
