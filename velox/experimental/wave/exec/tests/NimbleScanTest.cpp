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

#include <cuda_runtime.h> // @manual
#include <fmt/ranges.h>
#include <unistd.h>
#include <atomic>
#include <fstream>
#include <set>
#include <thread>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/common/file/File.h"
#include "velox/common/testutil/TempFilePath.h"
#include "velox/connectors/hive/HiveConnectorSplit.h"
#include "velox/dwio/common/BufferedInput.h"
#include "velox/dwio/nimble/writer/FlushPolicy.h"
#include "velox/dwio/nimble/writer/Writer.h"
#include "velox/exec/tests/utils/AssertQueryBuilder.h"
#include "velox/exec/tests/utils/HiveConnectorTestBase.h"
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/experimental/wave/dwio/nimble/NimbleSplitReader.h"
#include "velox/experimental/wave/dwio/nimble/NimbleStream.h"
#include "velox/experimental/wave/exec/ToWave.h"
#include "velox/experimental/wave/exec/WaveHiveDataSource.h"
#include "velox/experimental/wave/exec/tests/utils/FileFormat.h"

DECLARE_int32(wave_max_reader_batch_rows);
DECLARE_int32(wave_reader_rows_per_tb);

DEFINE_int64(
    nimble_scan_test_max_rss_mb,
    8192,
    "The test aborts if its resident memory exceeds this many MB");

using namespace facebook::velox;
using namespace facebook::velox::exec::test;
namespace nimble = facebook::nimble;
using facebook::nimble::CompressionType;
using facebook::nimble::EncodingLayout;
using facebook::nimble::EncodingLayoutTree;
using facebook::nimble::EncodingType;
using facebook::nimble::Kind;

namespace {

// Aborts the process when its resident memory exceeds
// --nimble_scan_test_max_rss_mb. The tests need little memory. A runaway
// allocation, e.g. from a corrupt size read from device, fails the test
// instead of exhausting the host.
class RssWatchdog {
 public:
  static void start() {
    static RssWatchdog watchdog;
  }

 private:
  RssWatchdog() : thread_([this]() { run(); }) {}

  ~RssWatchdog() {
    stop_ = true;
    thread_.join();
  }

  void run() {
    const int64_t pageSize = sysconf(_SC_PAGESIZE);
    const int64_t limit = FLAGS_nimble_scan_test_max_rss_mb << 20;
    while (!stop_) {
      std::ifstream statm("/proc/self/statm");
      int64_t size = 0;
      int64_t resident = 0;
      statm >> size >> resident;
      if (resident * pageSize > limit) {
        fprintf(
            stderr,
            "RssWatchdog: resident memory %ld MB exceeds %ld MB, aborting\n",
            (resident * pageSize) >> 20,
            limit >> 20);
        std::abort();
      }
      // NOLINTNEXTLINE(facebook-hte-BadCall-sleep_for)
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
  }

  std::atomic<bool> stop_{false};
  std::thread thread_;
};

EncodingLayout leaf(EncodingType type) {
  return EncodingLayout{type, {}, CompressionType::Uncompressed};
}

// Dictionary with a Trivial alphabet and FixedBitWidth indices.
EncodingLayout dictionary() {
  return EncodingLayout{
      EncodingType::Dictionary,
      {},
      CompressionType::Uncompressed,
      {leaf(EncodingType::Trivial), leaf(EncodingType::FixedBitWidth)}};
}

EncodingLayout mainlyConstant() {
  return EncodingLayout{
      EncodingType::MainlyConstant,
      {},
      CompressionType::Uncompressed,
      {std::nullopt, leaf(EncodingType::FixedBitWidth)}};
}

EncodingLayout rle() {
  return EncodingLayout{
      EncodingType::RLE,
      {},
      CompressionType::Uncompressed,
      {leaf(EncodingType::FixedBitWidth), leaf(EncodingType::Trivial)}};
}

// RLE with FixedBitWidth run lengths and run values of 'values'.
EncodingLayout rleOf(EncodingLayout values) {
  return EncodingLayout{
      EncodingType::RLE,
      {},
      CompressionType::Uncompressed,
      {leaf(EncodingType::FixedBitWidth), std::move(values)}};
}

// Delta with FixedBitWidth deltas and Trivial restatements. The writer
// chooses the encoding of the is-restatement flags.
EncodingLayout delta() {
  return EncodingLayout{
      EncodingType::Delta,
      {},
      CompressionType::Uncompressed,
      {leaf(EncodingType::FixedBitWidth),
       leaf(EncodingType::Trivial),
       std::nullopt}};
}

// BlockBitPacking of 'type', the first layout or V2, with Trivial baselines
// and bit widths and FixedBitWidth payload offsets.
EncodingLayout blockBitPacking(EncodingType type) {
  return EncodingLayout{
      type,
      {},
      CompressionType::Uncompressed,
      {leaf(EncodingType::Trivial),
       leaf(EncodingType::Trivial),
       leaf(EncodingType::FixedBitWidth)}};
}

// Chooses the encodings of streams and children that the layout tree leaves
// open among the encodings of the GPU reader, without compression.
// 'extraEncodings' are added to the defaults, e.g. DeltaBlock, which the
// defaults leave out.
nimble::ManualEncodingSelectionPolicyFactory gpuEncodingsPolicyFactory(
    std::optional<nimble::CompressionOptions> compression,
    const std::vector<EncodingType>& extraEncodings) {
  const std::set<EncodingType> supported = {
      EncodingType::Constant,
      EncodingType::Trivial,
      EncodingType::FixedBitWidth,
      EncodingType::MainlyConstant,
      EncodingType::SparseBool,
      EncodingType::Dictionary,
      EncodingType::RLE,
  };
  std::vector<std::pair<EncodingType, float>> readFactors;
  for (const auto& [encoding, factor] : nimble::
           ManualEncodingSelectionPolicyFactory::defaultEncodingReadFactors()) {
    if (supported.contains(encoding)) {
      readFactors.emplace_back(encoding, factor);
    }
  }
  for (const auto encoding : extraEncodings) {
    readFactors.emplace_back(encoding, 1.0);
  }
  return nimble::ManualEncodingSelectionPolicyFactory(
      readFactors, std::move(compression));
}

// Returns 'layout' with 'compression' for all its leaves.
EncodingLayout withCompression(
    const EncodingLayout& layout,
    CompressionType compression) {
  std::vector<std::optional<const EncodingLayout>> children;
  for (uint8_t i = 0; i < layout.childrenCount(); ++i) {
    const auto& child = layout.child(i);
    if (child.has_value()) {
      children.emplace_back(withCompression(*child, compression));
    } else {
      children.emplace_back(std::nullopt);
    }
  }
  return EncodingLayout{
      layout.encodingType(), layout.config(), compression, std::move(children)};
}

// Options that compress every leaf with 'compression', or no compression for
// Uncompressed.
std::optional<nimble::CompressionOptions> compressionOptions(
    CompressionType compression) {
  if (compression == CompressionType::Uncompressed) {
    return std::nullopt;
  }
  nimble::CompressionOptions options;
  options.compressionAcceptRatio = 100;
  options.compressionType = compression;
  options.zstdMinCompressionSize = 0;
  options.internalMinCompressionSize = 0;
  options.openzlMinCompressionSize = 0;
  return options;
}

// Returns a layout tree for 'type' that leaves all encodings to the
// encoding selection policy.
EncodingLayoutTree openLayout(const TypePtr& type) {
  std::vector<EncodingLayoutTree> children;
  children.reserve(type->size());
  for (auto i = 0; i < type->size(); ++i) {
    children.push_back(openLayout(type->childAt(i)));
  }
  switch (type->kind()) { // NOLINT(clang-diagnostic-switch-enum)
    case TypeKind::ROW:
      return EncodingLayoutTree{Kind::Row, {}, "", std::move(children)};
    case TypeKind::ARRAY:
      return EncodingLayoutTree{Kind::Array, {}, "", std::move(children)};
    case TypeKind::MAP:
      return EncodingLayoutTree{Kind::Map, {}, "", std::move(children)};
    default:
      return EncodingLayoutTree{Kind::Scalar, {}, ""};
  }
}

EncodingLayoutTree scalarLayout(const EncodingLayout& layout) {
  return EncodingLayoutTree{
      Kind::Scalar,
      {{EncodingLayoutTree::StreamIdentifiers::Scalar::ScalarStream, layout}},
      ""};
}

class NimbleScanTest : public HiveConnectorTestBase {
 protected:
  void SetUp() override {
    RssWatchdog::start();
    HiveConnectorTestBase::SetUp();
    if (int device; cudaGetDevice(&device) != cudaSuccess) {
      GTEST_SKIP() << "No CUDA detected, skipping all tests";
    }
    wave::registerWave();
    wave::WaveHiveDataSource::registerConnector();
    wave::NimbleSplitReader::registerFactory();
    FLAGS_wave_max_reader_batch_rows = 5'000;
    FLAGS_wave_reader_rows_per_tb = 1024;
  }

  void TearDown() override {
    vectors_.clear();
    HiveConnectorTestBase::TearDown();
  }

  // Writes 'vectors' to a Nimble file with 'compression_'. Each vector is a
  // chunk of every
  // stream. A stripe has 'vectorsPerStripe' vectors. 'layouts' gives the
  // encoding of each column. The encoding of a column without a layout is
  // chosen by gpuEncodingsPolicyFactory() for each chunk.
  std::shared_ptr<connector::ConnectorSplit> writeFile(
      const std::vector<RowVectorPtr>& vectors,
      const std::vector<std::optional<EncodingLayout>>& layouts,
      int32_t vectorsPerStripe) {
    std::vector<EncodingLayoutTree> columns;
    columns.reserve(layouts.size());
    for (const auto& layout : layouts) {
      columns.push_back(
          layout.has_value()
              ? scalarLayout(withCompression(*layout, compression_))
              : EncodingLayoutTree{Kind::Scalar, {}, ""});
    }
    return writeFile(vectors, std::move(columns), vectorsPerStripe);
  }

  // Writes 'vectors' with the layout tree of each top level column in
  // 'columns'. The columns in 'flatMapColumns' are written as flat maps. The
  // arrays in the columns in 'dictionaryArrayColumns' are written as arrays
  // with offsets.
  std::shared_ptr<connector::ConnectorSplit> writeFile(
      const std::vector<RowVectorPtr>& vectors,
      std::vector<EncodingLayoutTree> columns,
      int32_t vectorsPerStripe,
      const std::vector<std::string>& flatMapColumns = {},
      const std::vector<std::string>& dictionaryArrayColumns = {}) {
    auto compression = compressionOptions(compression_);
    nimble::WriterOptions options{
        .encodingLayoutTree =
            EncodingLayoutTree{Kind::Row, {}, "", std::move(columns)},
        .compressionOptions = compression.value_or(
            nimble::CompressionOptions{
                .compressionAcceptRatio = 0,
                .compressionType = CompressionType::Uncompressed}),
        .minStreamChunkRawSize = 0,
        .encodingSelectionPolicyCreator =
            [factory = gpuEncodingsPolicyFactory(compression, extraEncodings_)](
                nimble::DataType type) { return factory.createPolicy(type); },
        .flushPolicyFactory =
            []() {
              return std::make_unique<nimble::LambdaFlushPolicy>(
                  [](const auto&) { return false; },
                  [](const auto&) { return true; });
            },
    };
    for (const auto& name : flatMapColumns) {
      options.flatMapColumns[name] = {};
    }
    options.dictionaryArrayColumns.insert(
        dictionaryArrayColumns.begin(), dictionaryArrayColumns.end());
    auto file = common::testutil::TempFilePath::create();
    nimble::Writer writer(
        vectors[0]->type(),
        std::make_unique<LocalWriteFile>(file->getPath(), false, false),
        *rootPool_,
        std::move(options));
    for (auto i = 0; i < vectors.size(); ++i) {
      writer.write(vectors[i]);
      if ((i + 1) % vectorsPerStripe == 0) {
        writer.flush();
      }
    }
    writer.close();
    files_.push_back(file);
    return connector::hive::HiveConnectorSplitBuilder(file->getPath())
        .connectorId(kHiveConnectorId)
        .fileFormat(dwio::common::FileFormat::NIMBLE)
        .build();
  }

  // Makes 'numVectors' vectors of 'vectorSize' rows with one column per
  // encoding in 'scalarEncodings()'.
  std::vector<RowVectorPtr> makeVectors(
      int32_t numVectors,
      int32_t vectorSize) {
    std::vector<RowVectorPtr> vectors;
    int64_t row = 0;
    for (auto i = 0; i < numVectors; ++i) {
      const int64_t first = row;
      vectors.push_back(makeRowVector(
          {"trivial64",
           "fbw64",
           "trivial32",
           "fbw32",
           "dbl",
           "flt",
           "dict",
           "constant",
           "rn"},
          {
              makeFlatVector<int64_t>(
                  vectorSize,
                  [&](auto j) { return (first + j) * 7'919 - 50'000'000; }),
              makeFlatVector<int64_t>(
                  vectorSize,
                  [&](auto j) { return 1'000 * i + (first + j) % (100 << i); }),
              makeFlatVector<int32_t>(
                  vectorSize,
                  [&](auto j) { return (first + j) * 31 - 1'000'000; }),
              makeFlatVector<int32_t>(
                  vectorSize, [&](auto j) { return (first + j) % 1'000; }),
              makeFlatVector<double>(
                  vectorSize, [&](auto j) { return (first + j) * 1.5; }),
              makeFlatVector<float>(
                  vectorSize, [&](auto j) { return (first + j) * 0.25f; }),
              makeFlatVector<int64_t>(
                  vectorSize,
                  [&](auto j) {
                    return ((first + j) % 13) * 1'000'000'007LL + i;
                  }),
              makeFlatVector<int64_t>(
                  vectorSize, [&](auto /*j*/) { return 77 + i; }),
              makeFlatVector<int64_t>(
                  vectorSize, [&](auto j) { return first + j; }),
          }));
      row += vectorSize;
    }
    return vectors;
  }

  static std::vector<std::optional<EncodingLayout>> scalarEncodings() {
    return {
        leaf(EncodingType::Trivial),
        leaf(EncodingType::FixedBitWidth),
        leaf(EncodingType::Trivial),
        leaf(EncodingType::FixedBitWidth),
        leaf(EncodingType::Trivial),
        leaf(EncodingType::Trivial),
        dictionary(),
        leaf(EncodingType::Constant),
        leaf(EncodingType::Trivial),
    };
  }

  std::shared_ptr<connector::ConnectorSplit> makeScalarFile() {
    vectors_ = makeVectors(8, 2'500);
    createDuckDbTable(vectors_);
    return writeFile(vectors_, scalarEncodings(), 3);
  }

  // Makes vectors with nulls at different densities and runs, a mainly
  // constant column and a column of runs. The writer wraps the encoding of a
  // column with nulls in a Nullable encoding and chooses the encoding of the
  // nulls.
  std::shared_ptr<connector::ConnectorSplit> makeNullsAndRunsFile() {
    constexpr int32_t kVectorSize = 2'500;
    int64_t row = 0;
    for (auto i = 0; i < 8; ++i) {
      const int64_t first = row;
      vectors_.push_back(makeRowVector(
          {"nulls7", "nulls300", "null_runs", "mostly5", "runs", "rn"},
          {
              makeFlatVector<int64_t>(
                  kVectorSize,
                  [&](auto j) { return (first + j) * 3; },
                  [&](auto j) { return (first + j) % 7 == 0; }),
              makeFlatVector<int32_t>(
                  kVectorSize,
                  [&](auto j) { return (first + j) % 1'000; },
                  [&](auto j) { return (first + j) % 300 == 0; }),
              makeFlatVector<int64_t>(
                  kVectorSize,
                  [&](auto j) { return ((first + j) % 9) * 1'000'000'007LL; },
                  [&](auto j) { return ((first + j) / 100) % 3 == 0; }),
              makeFlatVector<int64_t>(
                  kVectorSize,
                  [&](auto j) {
                    return (first + j) % 11 == 0 ? first + j : 5;
                  }),
              makeFlatVector<int64_t>(
                  kVectorSize, [&](auto j) { return ((first + j) / 37) * 3; }),
              makeFlatVector<int64_t>(
                  kVectorSize, [&](auto j) { return first + j; }),
          }));
      row += kVectorSize;
    }
    createDuckDbTable(vectors_);
    return writeFile(
        vectors_,
        {leaf(EncodingType::Trivial),
         leaf(EncodingType::FixedBitWidth),
         dictionary(),
         mainlyConstant(),
         rle(),
         leaf(EncodingType::Trivial)},
        3);
  }

  // Makes a column whose chunks have different encodings: constant, few
  // distinct values, runs, mostly one value and a wide range.
  std::shared_ptr<connector::ConnectorSplit> makeMixedFile() {
    constexpr int32_t kVectorSize = 2'500;
    int64_t row = 0;
    for (auto i = 0; i < 10; ++i) {
      const int64_t first = row;
      vectors_.push_back(makeRowVector(
          {"mixed", "rn"},
          {
              makeFlatVector<int64_t>(
                  kVectorSize,
                  [&](auto j) -> int64_t {
                    const int64_t n = first + j;
                    switch (i % 5) {
                      case 0:
                        return 1'000 + i;
                      case 1:
                        return (n * 7'919 % 5) * 1'000'000'007LL;
                      case 2:
                        return n / 300;
                      case 3:
                        return n % 97 == 0 ? n : 42;
                      default:
                        return n * 1'000'003;
                    }
                  }),
              makeFlatVector<int64_t>(
                  kVectorSize, [&](auto j) { return first + j; }),
          }));
      row += kVectorSize;
    }
    createDuckDbTable(vectors_);
    return writeFile(vectors_, {std::nullopt, leaf(EncodingType::Trivial)}, 5);
  }

  // Makes columns with the encodings of Sequence Storage values: Varint,
  // SimdForBitpack and BlockBitPacking, alone and as children of Nullable,
  // Dictionary, RLE and MainlyConstant. 'sel' is 0-6 for selecting every 7th
  // row. Each chunk of 2,500 rows has BlockBitPacking blocks of 1,024, 1,024
  // and 452 rows. The first block has narrow values, the second is constant
  // and the third needs all bits, so it is stored raw.
  std::shared_ptr<connector::ConnectorSplit> makeBitPackedFile() {
    constexpr int32_t kVectorSize = 2'500;
    // Returns a value of block 'j / 1024' of a chunk as above. The physical
    // values of the third block go from near 0 to near the unsigned maximum.
    auto blockValue = [](int64_t row, int32_t j) -> int64_t {
      if (j < 1'024) {
        return 1'000 + row * 3;
      }
      if (j < 2'048) {
        return 777;
      }
      return j % 2 == 0 ? row : -1 - row;
    };
    int64_t row = 0;
    for (auto i = 0; i < 8; ++i) {
      const int64_t first = row;
      vectors_.push_back(makeRowVector(
          {"bbp64",
           "bbp32",
           "sfb64",
           "sfb32",
           "varint64",
           "varint32",
           "dict",
           "runs",
           "mostly_runs",
           "sel",
           "rn"},
          {
              makeFlatVector<int64_t>(
                  kVectorSize,
                  [&](auto j) { return blockValue(first + j, j); }),
              makeFlatVector<int32_t>(
                  kVectorSize,
                  [&](auto j) {
                    return static_cast<int32_t>(blockValue(first + j, j));
                  }),
              makeFlatVector<int64_t>(
                  kVectorSize,
                  [&](auto j) { return (first + j) * 1'000'003 - 7'000'000; }),
              makeFlatVector<int32_t>(
                  kVectorSize,
                  [&](auto j) {
                    return static_cast<int32_t>((first + j) % 5'000) - 100;
                  }),
              makeFlatVector<int64_t>(
                  kVectorSize,
                  [&](auto j) {
                    // 1 to 9 byte varints.
                    return ((first + j) * 2'654'435'761LL) >>
                        ((first + j) % 60);
                  }),
              makeFlatVector<int32_t>(
                  kVectorSize,
                  [&](auto j) {
                    return static_cast<int32_t>(
                        ((first + j) * 40'503) % (1 << ((first + j) % 31)));
                  },
                  [&](auto j) { return (first + j) % 7 == 1; }),
              makeFlatVector<int64_t>(
                  kVectorSize,
                  [&](auto j) {
                    return ((first + j) % 13) * 1'000'000'007LL + i;
                  }),
              makeFlatVector<int64_t>(
                  kVectorSize,
                  [&](auto j) { return ((first + j) / 37) * 1'001; }),
              makeFlatVector<int64_t>(
                  kVectorSize,
                  [&](auto j) {
                    const int64_t n = first + j;
                    // Runs of 10 rows, except some of 300.
                    return n % 3'000 < 300 ? n / 300 : n / 10 * 3;
                  }),
              makeFlatVector<int32_t>(
                  kVectorSize,
                  [&](auto j) {
                    return static_cast<int32_t>((first + j) % 7);
                  }),
              makeFlatVector<int64_t>(
                  kVectorSize, [&](auto j) { return first + j; }),
          }));
      row += kVectorSize;
    }
    createDuckDbTable(vectors_);
    return writeFile(
        vectors_,
        {blockBitPacking(EncodingType::BlockBitPacking),
         blockBitPacking(EncodingType::BlockBitPackingV2),
         leaf(EncodingType::SimdForBitpack),
         leaf(EncodingType::SimdForBitpack),
         leaf(EncodingType::Varint),
         leaf(EncodingType::Varint),
         EncodingLayout{
             EncodingType::Dictionary,
             {},
             CompressionType::Uncompressed,
             {blockBitPacking(EncodingType::BlockBitPacking),
              leaf(EncodingType::SimdForBitpack)}},
         EncodingLayout{
             EncodingType::RLE,
             {},
             CompressionType::Uncompressed,
             {leaf(EncodingType::Varint), leaf(EncodingType::SimdForBitpack)}},
         EncodingLayout{
             EncodingType::RLE,
             {},
             CompressionType::Uncompressed,
             {EncodingLayout{
                  EncodingType::MainlyConstant,
                  {},
                  CompressionType::Uncompressed,
                  {std::nullopt, leaf(EncodingType::SimdForBitpack)}},
              blockBitPacking(EncodingType::BlockBitPacking)}},
         leaf(EncodingType::Trivial),
         leaf(EncodingType::Trivial)},
        3);
  }

  // Makes INTEGER columns with negative values in encodings that Nimble writes
  // with the unsigned type nested in a signed one, e.g. the data of a
  // Nullable<Int32> is Uint32. The reader must sign extend these values by the
  // column type.
  std::shared_ptr<connector::ConnectorSplit> makeNegativeIntegersFile() {
    constexpr int32_t kVectorSize = 2'500;
    int64_t row = 0;
    for (auto i = 0; i < 8; ++i) {
      const int64_t first = row;
      vectors_.push_back(makeRowVector(
          {"nullable_mostly", "dict", "mostly", "runs", "rn"},
          {
              makeFlatVector<int32_t>(
                  kVectorSize,
                  [&](auto j) {
                    const int64_t n = first + j;
                    return n % 13 == 0 ? static_cast<int32_t>(-1 - n * 1'001)
                                       : -90;
                  },
                  [&](auto j) { return (first + j) % 7 == 0; }),
              makeFlatVector<int32_t>(
                  kVectorSize,
                  [&](auto j) {
                    return static_cast<int32_t>((first + j) % 11) * 100 - 700;
                  }),
              makeFlatVector<int32_t>(
                  kVectorSize,
                  [&](auto j) {
                    const int64_t n = first + j;
                    return n % 17 == 0 ? static_cast<int32_t>(-n) : -7;
                  }),
              makeFlatVector<int32_t>(
                  kVectorSize,
                  [&](auto j) {
                    return static_cast<int32_t>((first + j) / 37) - 300;
                  }),
              makeFlatVector<int64_t>(
                  kVectorSize, [&](auto j) { return first + j; }),
          }));
      row += kVectorSize;
    }
    createDuckDbTable(vectors_);
    return writeFile(
        vectors_,
        {mainlyConstant(),
         EncodingLayout{
             EncodingType::Dictionary,
             {},
             CompressionType::Uncompressed,
             {leaf(EncodingType::FixedBitWidth),
              leaf(EncodingType::FixedBitWidth)}},
         mainlyConstant(),
         EncodingLayout{
             EncodingType::RLE,
             {},
             CompressionType::Uncompressed,
             {leaf(EncodingType::FixedBitWidth),
              leaf(EncodingType::FixedBitWidth)}},
         leaf(EncodingType::Trivial)},
        3);
  }

  // Makes columns of every numeric type with nulls, negative values and NaN in
  // Trivial, FixedBitWidth, Dictionary, Constant and MainlyConstant encodings.
  // Nimble writes the values of floats below a Nullable with an unsigned
  // integer type, e.g. Nullable<Float>[Data: Constant<Uint32>].
  std::shared_ptr<connector::ConnectorSplit> makeNumericFile() {
    constexpr int32_t kVectorSize = 2'500;
    const auto nan = std::numeric_limits<double>::quiet_NaN();
    int64_t row = 0;
    for (auto i = 0; i < 8; ++i) {
      const int64_t first = row;
      vectors_.push_back(makeRowVector(
          {"tiny",
           "small",
           "tiny_dict",
           "small_mostly",
           "int_dict",
           "big",
           "real",
           "dbl",
           "dbl_dict",
           "real_mostly",
           "real_const",
           "dbl_mostly",
           "rn"},
          {
              makeFlatVector<int8_t>(
                  kVectorSize,
                  [&](auto j) {
                    return static_cast<int8_t>((first + j) * 37 % 256 - 128);
                  },
                  [&](auto j) { return (first + j) % 9 == 0; }),
              makeFlatVector<int16_t>(
                  kVectorSize,
                  [&](auto j) {
                    return static_cast<int16_t>(
                        (first + j) * 7'919 % 65'536 - 32'768);
                  }),
              makeFlatVector<int8_t>(
                  kVectorSize,
                  [&](auto j) {
                    return static_cast<int8_t>((first + j) % 7 * 20 - 70);
                  }),
              makeFlatVector<int16_t>(
                  kVectorSize,
                  [&](auto j) {
                    const int64_t n = first + j;
                    return static_cast<int16_t>(n % 13 == 0 ? -n % 30'000 : -5);
                  }),
              makeFlatVector<int32_t>(
                  kVectorSize,
                  [&](auto j) {
                    return static_cast<int32_t>((first + j) % 11) * 1'000 -
                        5'000;
                  }),
              makeFlatVector<int64_t>(
                  kVectorSize,
                  [&](auto j) { return (first + j) % 1'000 - 500; },
                  [&](auto j) { return (first + j) % 11 == 0; }),
              makeFlatVector<float>(
                  kVectorSize,
                  [&](auto j) {
                    const int64_t n = first + j;
                    return n % 101 == 0
                        ? static_cast<float>(nan)
                        : static_cast<float>(n % 1'000) * 0.25f - 100;
                  },
                  [&](auto j) { return (first + j) % 7 == 0; }),
              makeFlatVector<double>(
                  kVectorSize,
                  [&](auto j) {
                    const int64_t n = first + j;
                    return n % 97 == 0 ? nan : n * 1.5 - 30'000;
                  },
                  [&](auto j) { return (first + j) % 5 == 0; }),
              makeFlatVector<double>(
                  kVectorSize,
                  [&](auto j) { return ((first + j) % 7) * -2.5; }),
              makeFlatVector<float>(
                  kVectorSize,
                  [&](auto j) {
                    const int64_t n = first + j;
                    return n % 13 == 0 ? static_cast<float>(n) * -0.5f : 3.25f;
                  }),
              makeFlatVector<float>(
                  kVectorSize,
                  [&](auto /*j*/) { return -2.5f; },
                  [&](auto j) { return (first + j) % 3 == 0; }),
              makeFlatVector<double>(
                  kVectorSize,
                  [&](auto j) {
                    const int64_t n = first + j;
                    return n % 17 == 0 ? n * 0.5 : -1.5;
                  },
                  [&](auto j) { return (first + j) % 4 == 0; }),
              makeFlatVector<int64_t>(
                  kVectorSize, [&](auto j) { return first + j; }),
          }));
      row += kVectorSize;
    }
    createDuckDbTable(vectors_);
    auto dictionaryOf = [](EncodingType alphabet) {
      return EncodingLayout{
          EncodingType::Dictionary,
          {},
          CompressionType::Uncompressed,
          {leaf(alphabet), leaf(EncodingType::FixedBitWidth)}};
    };
    return writeFile(
        vectors_,
        {leaf(EncodingType::Trivial),
         leaf(EncodingType::FixedBitWidth),
         dictionaryOf(EncodingType::FixedBitWidth),
         mainlyConstant(),
         dictionaryOf(EncodingType::Trivial),
         leaf(EncodingType::FixedBitWidth),
         leaf(EncodingType::Trivial),
         leaf(EncodingType::Trivial),
         dictionaryOf(EncodingType::Trivial),
         EncodingLayout{
             EncodingType::MainlyConstant,
             {},
             CompressionType::Uncompressed,
             {std::nullopt, leaf(EncodingType::Trivial)}},
         leaf(EncodingType::Constant),
         EncodingLayout{
             EncodingType::MainlyConstant,
             {},
             CompressionType::Uncompressed,
             {std::nullopt, leaf(EncodingType::Trivial)}},
         leaf(EncodingType::Trivial)},
        3);
  }

  // Makes a nullable struct with a nullable nested struct:
  // s ROW(a BIGINT, b INTEGER, t ROW(c BIGINT)).
  std::shared_ptr<connector::ConnectorSplit> makeStructFile() {
    constexpr int32_t kVectorSize = 2'500;
    int64_t row = 0;
    for (auto i = 0; i < 8; ++i) {
      const int64_t first = row;
      auto c = makeFlatVector<int64_t>(
          kVectorSize,
          [&](auto j) { return (first + j) * 11; },
          [&](auto j) { return (first + j) % 13 == 0; });
      auto t = makeRowVector(
          {"c"}, {c}, [&](auto j) { return (first + j) % 3 == 0; });
      auto s = makeRowVector(
          {"a", "b", "t"},
          {makeFlatVector<int64_t>(
               kVectorSize, [&](auto j) { return (first + j) * 7; }),
           makeFlatVector<int32_t>(
               kVectorSize,
               [&](auto j) { return (first + j) % 1'000; },
               [&](auto j) { return (first + j) % 17 == 0; }),
           t},
          [&](auto j) { return (first + j) % 5 == 0; });
      vectors_.push_back(makeRowVector(
          {"s", "rn"}, {s, makeFlatVector<int64_t>(kVectorSize, [&](auto j) {
                          return first + j;
                        })}));
      row += kVectorSize;
    }
    createDuckDbTable(vectors_);
    auto scalar = []() { return EncodingLayoutTree{Kind::Scalar, {}, ""}; };
    std::vector<EncodingLayoutTree> columns;
    columns.push_back(
        EncodingLayoutTree{
            Kind::Row,
            {},
            "",
            {scalar(),
             scalar(),
             EncodingLayoutTree{Kind::Row, {}, "", {scalar()}}}});
    columns.push_back(scalar());
    return writeFile(vectors_, std::move(columns), 3);
  }

  // Makes m MAP(INTEGER, BIGINT), written as a flat map, with nulls. Key k
  // in 1..5 is in a row if the row number is not divisible by k + 1.
  std::shared_ptr<connector::ConnectorSplit> makeFlatMapFile() {
    constexpr int32_t kVectorSize = 2'500;
    constexpr int32_t kNumKeys = 5;
    int64_t row = 0;
    for (auto i = 0; i < 6; ++i) {
      const int64_t first = row;
      std::vector<vector_size_t> offsets;
      std::vector<int32_t> keys;
      std::vector<int64_t> values;
      for (auto j = 0; j < kVectorSize; ++j) {
        offsets.push_back(static_cast<int32_t>(keys.size()));
        for (int32_t key = 1; key <= kNumKeys; ++key) {
          if ((first + j) % (key + 1) != 0) {
            keys.push_back(key);
            values.push_back((first + j) * 10 + key);
          }
        }
      }
      auto map = makeMapVector(
          offsets,
          makeFlatVector<int32_t>(keys),
          makeFlatVector<int64_t>(values),
          {});
      for (auto j = 0; j < kVectorSize; ++j) {
        if ((first + j) % 7 == 3) {
          map->setNull(j, true);
        }
      }
      vectors_.push_back(makeRowVector(
          {"m", "rn"}, {map, makeFlatVector<int64_t>(kVectorSize, [&](auto j) {
                          return first + j;
                        })}));
      row += kVectorSize;
    }
    std::vector<EncodingLayoutTree> columns;
    columns.push_back(EncodingLayoutTree{Kind::FlatMap, {}, ""});
    columns.push_back(EncodingLayoutTree{Kind::Scalar, {}, ""});
    return writeFile(vectors_, std::move(columns), 3, {"m"});
  }

  // Returns element_at(m, key) for each row of 'vectors_' from the definition
  // of the data in makeFlatMapFile().
  VectorPtr expectedElements(int32_t key) {
    std::vector<std::optional<int64_t>> result;
    int64_t row = 0;
    for (const auto& vector : vectors_) {
      for (auto j = 0; j < vector->size(); ++j, ++row) {
        if (row % 7 == 3 || row % (key + 1) == 0) {
          result.emplace_back(std::nullopt);
        } else {
          result.emplace_back(row * 10 + key);
        }
      }
    }
    return makeNullableFlatVector<int64_t>(result);
  }

  // Scans all columns of 'split' with 'filter' on 'column' and compares with
  // DuckDB for the condition 'sql'.
  void assertFilter(
      const std::shared_ptr<connector::ConnectorSplit>& split,
      const std::string& column,
      common::FilterPtr filter,
      const std::string& sql) {
    SCOPED_TRACE(sql);
    PushdownConfig pushdown;
    pushdown.subfieldFiltersMap[common::Subfield(column)] = std::move(filter);
    auto plan =
        PlanBuilder(pool_.get())
            .tableScanWithPushDown(asRowType(vectors_[0]->type()), pushdown)
            .planNode();
    assertQuery(plan, split, fmt::format("SELECT * FROM tmp WHERE {}", sql));
  }

  void assertQuery(
      const core::PlanNodePtr& plan,
      const std::shared_ptr<connector::ConnectorSplit>& split,
      const std::string& sql) {
    AssertQueryBuilder(plan, duckDbQueryRunner_)
        .split(wave::test::copySplit(split))
        .assertResults(sql);
  }

  // Opens the last written file.
  std::shared_ptr<nimble::ReaderBase> openReader() {
    return nimble::ReaderBase::create(
        std::make_unique<dwio::common::BufferedInput>(
            std::make_shared<LocalReadFile>(files_.back()->getPath()),
            FileIoContext{.pool = pool_.get()}),
        dwio::common::ReaderOptions(pool_.get()));
  }

  // Returns true if stripe 'stripe' of the last written file has stream
  // 'streamId'.
  bool hasStream(uint32_t stripe, uint32_t streamId) {
    auto readerBase = openReader();
    const auto& tablet = readerBase->tablet();
    return tablet.streamLocation(tablet.stripeIdentifier(stripe), streamId)
               .size > 0;
  }

  // Returns the parsed data streams of the top level scalar columns of each
  // stripe of the last written file.
  std::vector<std::vector<wave::NimbleStream>> parseStripes() {
    auto file = std::make_shared<LocalReadFile>(files_.back()->getPath());
    auto readerBase = openReader();
    const auto& tablet = readerBase->tablet();
    const auto& row = readerBase->nimbleSchema()->asRow();
    std::vector<std::vector<wave::NimbleStream>> stripes;
    for (uint32_t stripe = 0; stripe < tablet.stripeCount(); ++stripe) {
      auto& columns = stripes.emplace_back();
      for (const auto& child : row.children()) {
        if (child->kind() != nimble::Kind::Scalar) {
          continue;
        }
        auto location = tablet.streamLocation(
            tablet.stripeIdentifier(stripe),
            child->asScalar().scalarDescriptor().offset());
        std::string bytes(location.size, 0);
        file->pread(
            tablet.stripeOffset(stripe) + location.offset,
            location.size,
            bytes.data());
        columns.push_back(wave::NimbleStream::parse(bytes, pool_.get()));
      }
    }
    return stripes;
  }

  // Returns a string of 'row'. Strings are up to 4 bytes, 7 to 12 bytes
  // (inline in a StringView), longer, and for a few rows over 64KB.
  static std::string stringValue(int64_t row) {
    if (row % 997 == 5) {
      return std::string(70'000 + row % 13, static_cast<char>('a' + row % 26));
    }
    if (row % 4 == 0) {
      return fmt::format("s{}", row % 1'000);
    }
    if (row % 4 == 1) {
      return fmt::format("inl{:09}", row % 1'000'000'000)
          .substr(0, 7 + row % 6);
    }
    return fmt::format("string {} with some padding {}", row, row % 7);
  }

  // Makes a vector of 'size' strings from 'valueAt' with nulls at 'isNullAt'.
  VectorPtr makeStrings(
      vector_size_t size,
      const std::function<std::string(vector_size_t)>& valueAt,
      const std::function<bool(vector_size_t)>& isNullAt = nullptr) {
    std::vector<std::string> values;
    values.reserve(size);
    for (auto i = 0; i < size; ++i) {
      values.push_back(valueAt(i));
    }
    return makeFlatVector<StringView>(
        size,
        [&](auto i) { return StringView(values[i]); },
        isNullAt ? std::function<bool(vector_size_t)>(isNullAt) : nullptr);
  }

  // Makes 'numRows' arrays. Row i is null if 'isNullAt(i)' and has
  // 'sizeAt(i)' elements otherwise. 'makeElements(n)' makes the n elements of
  // all rows.
  VectorPtr makeArrays(
      vector_size_t numRows,
      const std::function<vector_size_t(vector_size_t)>& sizeAt,
      const std::function<bool(vector_size_t)>& isNullAt,
      const std::function<VectorPtr(vector_size_t)>& makeElements) {
    std::vector<vector_size_t> offsets;
    std::vector<vector_size_t> nulls;
    vector_size_t numElements = 0;
    for (auto i = 0; i < numRows; ++i) {
      offsets.push_back(numElements);
      if (isNullAt(i)) {
        nulls.push_back(i);
      } else {
        numElements += sizeAt(i);
      }
    }
    return makeArrayVector(offsets, makeElements(numElements), nulls);
  }

  // Like makeArrays() for maps. Keys are distinct in each map.
  VectorPtr makeMaps(
      vector_size_t numRows,
      const std::function<vector_size_t(vector_size_t)>& sizeAt,
      const std::function<bool(vector_size_t)>& isNullAt,
      const std::function<VectorPtr(vector_size_t)>& makeKeys,
      const std::function<VectorPtr(vector_size_t)>& makeValues) {
    std::vector<vector_size_t> offsets;
    std::vector<vector_size_t> nulls;
    vector_size_t numElements = 0;
    for (auto i = 0; i < numRows; ++i) {
      offsets.push_back(numElements);
      if (isNullAt(i)) {
        nulls.push_back(i);
      } else {
        numElements += sizeAt(i);
      }
    }
    return makeMapVector(
        offsets, makeKeys(numElements), makeValues(numElements), nulls);
  }

  // Makes strings with Dictionary, Trivial, Constant and RLE encodings, with
  // and without nulls.
  std::shared_ptr<connector::ConnectorSplit> makeStringFile() {
    constexpr int32_t kVectorSize = 2'500;
    int64_t row = 0;
    for (auto i = 0; i < 8; ++i) {
      const int64_t first = row;
      vectors_.push_back(makeRowVector(
          {"dict", "uniq", "nulls", "constant", "runs", "rn"},
          {
              makeStrings(
                  kVectorSize,
                  [&](auto j) {
                    const auto k = (first + j) % 23;
                    return fmt::format("value {}", k * k * k);
                  }),
              makeStrings(
                  kVectorSize, [&](auto j) { return stringValue(first + j); }),
              makeStrings(
                  kVectorSize,
                  [&](auto j) { return stringValue((first + j) * 3); },
                  [&](auto j) { return (first + j) % 5 == 0; }),
              makeStrings(
                  kVectorSize,
                  [&](auto /*j*/) {
                    return fmt::format("constant string of vector {}", i);
                  }),
              makeStrings(
                  kVectorSize,
                  [&](auto j) {
                    return fmt::format("run {}", (first + j) / 50);
                  }),
              makeFlatVector<int64_t>(
                  kVectorSize, [&](auto j) { return first + j; }),
          }));
      row += kVectorSize;
    }
    createDuckDbTable(vectors_);
    return writeFile(
        vectors_, std::vector<std::optional<EncodingLayout>>(6), 3);
  }

  // Makes arrays, arrays of arrays, arrays of structs and maps with nulls at
  // all levels and empty arrays.
  std::shared_ptr<connector::ConnectorSplit> makeArrayFile() {
    constexpr int32_t kVectorSize = 2'500;
    int64_t row = 0;
    for (auto i = 0; i < 8; ++i) {
      const int64_t first = row;
      auto bigints = [&](int64_t scale, int32_t nullEvery) {
        return [this, scale, nullEvery, first](vector_size_t n) {
          return makeFlatVector<int64_t>(
              n,
              [&](auto k) { return (first + k) * scale; },
              [&](auto k) { return (first + k) % nullEvery == 0; });
        };
      };
      // array(array(integer)): null outer rows, null and empty inner arrays
      // and null elements.
      auto arrayOfArrays = makeArrays(
          kVectorSize,
          [&](auto j) { return (first + j) % 4; },
          [&](auto j) { return (first + j) % 9 == 0; },
          [&](vector_size_t n) {
            return makeArrays(
                n,
                [&](auto k) { return k % 3; },
                [&](auto k) { return k % 5 == 0; },
                [&](vector_size_t m) {
                  return makeFlatVector<int32_t>(
                      m,
                      [&](auto e) { return e * 7 + i; },
                      [&](auto e) { return e % 13 == 0; });
                });
          });
      // array(array(array(bigint))) with nulls at each level.
      auto threeLevels = makeArrays(
          kVectorSize,
          [&](auto j) { return (first + j) % 3; },
          [&](auto j) { return (first + j) % 10 == 0; },
          [&](vector_size_t n) {
            return makeArrays(
                n,
                [&](auto k) { return (k + 1) % 3; },
                [&](auto k) { return k % 7 == 3; },
                [&](vector_size_t m) {
                  return makeArrays(
                      m,
                      [&](auto e) { return e % 4; },
                      [&](auto e) { return e % 6 == 5; },
                      bigints(11, 17));
                });
          });
      // array(row(x bigint, y array(varchar), z varchar)) with null structs.
      auto arrayOfStructs = makeArrays(
          kVectorSize,
          [&](auto j) { return (first + j) % 5; },
          [&](auto j) { return (first + j) % 8 == 0; },
          [&](vector_size_t n) {
            return makeRowVector(
                {"x", "y", "z"},
                {bigints(3, 7)(n),
                 makeArrays(
                     n,
                     [&](auto k) { return k % 3; },
                     [&](auto k) { return k % 4 == 1; },
                     [&](vector_size_t m) {
                       return makeStrings(
                           m,
                           [&](auto e) { return stringValue(e + first); },
                           [&](auto e) { return e % 9 == 0; });
                     }),
                 makeStrings(
                     n,
                     [&](auto k) { return stringValue(k * 5); },
                     [&](auto k) { return k % 11 == 0; })},
                [&](auto k) { return k % 6 == 2; });
          });
      vectors_.push_back(makeRowVector(
          {"a", "aa", "a3", "as", "m", "ms", "rn"},
          {
              makeArrays(
                  kVectorSize,
                  [&](auto j) { return (first + j) % 5; },
                  [&](auto j) { return (first + j) % 7 == 0; },
                  bigints(5, 11)),
              arrayOfArrays,
              threeLevels,
              arrayOfStructs,
              makeMaps(
                  kVectorSize,
                  [&](auto j) { return (first + j) % 4; },
                  [&](auto j) { return (first + j) % 6 == 0; },
                  [&](vector_size_t n) {
                    return makeFlatVector<int32_t>(
                        n, [&](auto k) { return k; });
                  },
                  bigints(13, 9)),
              makeMaps(
                  kVectorSize,
                  [&](auto j) { return (first + j) % 3; },
                  [&](auto j) { return (first + j) % 10 == 3; },
                  [&](vector_size_t n) {
                    return makeStrings(
                        n, [&](auto k) { return fmt::format("key {}", k); });
                  },
                  [&](vector_size_t n) {
                    return makeArrays(
                        n,
                        [&](auto k) { return k % 4; },
                        [&](auto k) { return k % 5 == 4; },
                        bigints(17, 23));
                  }),
              makeFlatVector<int64_t>(
                  kVectorSize, [&](auto j) { return first + j; }),
          }));
      row += kVectorSize;
    }
    std::vector<EncodingLayoutTree> columns;
    for (const auto& child : vectors_[0]->type()->asRow().children()) {
      columns.push_back(openLayout(child));
    }
    return writeFile(vectors_, std::move(columns), 3);
  }

  // Returns the rows of 'vectors_' in one vector.
  // Rows of stripe 0 in makeMissingFile(). The file has 2 stripes.
  static constexpr int32_t kStripe0Rows = 7'500;

  // Makes columns that have no stream in one of the 2 stripes, i.e. no
  // non-null value: sparse BIGINT (null in stripe 0), sstr VARCHAR (null in
  // stripe 1), arr ARRAY(BIGINT) (only null elements in stripe 0, null in
  // stripe 1), st ROW(x BIGINT, y VARCHAR) (null in stripe 0, y null in
  // stripe 1), and m MAP(INTEGER, BIGINT) written as a flat map, with key 1 in
  // both stripes, key 3 in stripe 0 and key 2 in stripe 1.
  std::shared_ptr<connector::ConnectorSplit> makeMissingFile() {
    constexpr int32_t kVectorSize = 2'500;
    int64_t row = 0;
    for (auto i = 0; i < 6; ++i) {
      const int64_t first = row;
      const bool isStripe0 = first < kStripe0Rows;
      auto x = makeFlatVector<int64_t>(
          kVectorSize, [&](auto j) { return first + j; });
      auto y = makeStrings(
          kVectorSize,
          [&](auto j) { return stringValue(first + j); },
          [&](auto /*j*/) { return true; });
      auto st = makeRowVector(
          {"x", "y"}, {x, y}, [&](auto /*j*/) { return isStripe0; });
      std::vector<vector_size_t> offsets;
      std::vector<int32_t> keys;
      std::vector<int64_t> values;
      for (auto j = 0; j < kVectorSize; ++j) {
        offsets.push_back(static_cast<int32_t>(keys.size()));
        for (int32_t key = 1; key <= 3; ++key) {
          if (flatMapValue(first + j, key).has_value()) {
            keys.push_back(key);
            values.push_back(*flatMapValue(first + j, key));
          }
        }
      }
      auto map = makeMapVector(
          offsets,
          makeFlatVector<int32_t>(keys),
          makeFlatVector<int64_t>(values),
          {});
      for (auto j = 0; j < kVectorSize; ++j) {
        if ((first + j) % 7 == 3) {
          map->setNull(j, true);
        }
      }
      vectors_.push_back(makeRowVector(
          {"sparse", "sstr", "arr", "st", "m", "rn"},
          {makeFlatVector<int64_t>(
               kVectorSize,
               [&](auto j) { return (first + j) * 3; },
               [&](auto /*j*/) { return isStripe0; }),
           makeStrings(
               kVectorSize,
               [&](auto j) { return stringValue(first + j); },
               [&](auto /*j*/) { return !isStripe0; }),
           makeArrays(
               kVectorSize,
               [&](auto j) { return (first + j) % 3; },
               [&](auto /*j*/) { return !isStripe0; },
               [&](auto n) {
                 return makeFlatVector<int64_t>(
                     n,
                     [](auto k) { return k; },
                     [](auto /*k*/) { return true; });
               }),
           st,
           map,
           makeFlatVector<int64_t>(
               kVectorSize, [&](auto j) { return first + j; })}));
      row += kVectorSize;
    }
    std::vector<EncodingLayoutTree> columns;
    for (const auto& child : vectors_[0]->type()->asRow().children()) {
      columns.push_back(
          child->isMap() ? EncodingLayoutTree{Kind::FlatMap, {}, ""}
                         : openLayout(child));
    }
    return writeFile(vectors_, std::move(columns), 3, {"m"});
  }

  // Value of key 'key' of the map of 'row' in makeMissingFile(), nullopt if
  // the map has no 'key'.
  static std::optional<int64_t> flatMapValue(int64_t row, int32_t key) {
    if (row % 7 == 3 || key > 3) {
      return std::nullopt;
    }
    const bool isStripe0 = row < kStripe0Rows;
    if ((key == 2 && isStripe0) || (key == 3 && (!isStripe0 || row % 2))) {
      return std::nullopt;
    }
    return row * 10 + key;
  }

  // Returns the m."key" of all rows of makeMissingFile().
  VectorPtr flatMapField(int32_t key) {
    std::vector<std::optional<int64_t>> result;
    result.reserve(2 * kStripe0Rows);
    for (int64_t row = 0; row < 2 * kStripe0Rows; ++row) {
      result.push_back(flatMapValue(row, key));
    }
    return makeNullableFlatVector<int64_t>(result);
  }

  RowVectorPtr allRows() {
    vector_size_t numRows = 0;
    for (const auto& vector : vectors_) {
      numRows += vector->size();
    }
    auto result = std::static_pointer_cast<RowVector>(
        BaseVector::create(vectors_[0]->type(), numRows, pool_.get()));
    vector_size_t offset = 0;
    for (const auto& vector : vectors_) {
      result->copy(vector.get(), offset, 0, vector->size());
      offset += vector->size();
    }
    return result;
  }

  // Compression of the leaves of the written files.
  CompressionType compression_{CompressionType::Uncompressed};
  // Encodings that the writer may choose in addition to the defaults.
  std::vector<EncodingType> extraEncodings_;
  std::vector<RowVectorPtr> vectors_;
  std::vector<std::shared_ptr<common::testutil::TempFilePath>> files_;
};

TEST_F(NimbleScanTest, streamLayout) {
  makeScalarFile();
  const std::vector<std::string> expected = {
      "NFbw<uint64_t>",
      "NFbw<uint64_t>",
      "NFbw<uint32_t>",
      "NFbw<uint32_t>",
      "NFbw<uint64_t>",
      "NFbw<uint32_t>",
      "NDict<NFbw<uint32_t>, NFbw<uint64_t>>",
      "NConstant",
      "NFbw<uint64_t>",
  };
  auto stripes = parseStripes();
  EXPECT_GT(stripes.size(), 1);
  int32_t numRows = 0;
  for (const auto& columns : stripes) {
    std::vector<std::string> accessors;
    for (const auto& column : columns) {
      EXPECT_GT(column.chunks.size(), 1);
      EXPECT_EQ(column.numRows, columns[0].numRows);
      accessors.push_back(column.accessorList());
    }
    EXPECT_EQ(accessors, expected);
    numRows += columns[0].numRows;
  }
  EXPECT_EQ(numRows, 8 * 2'500);
}

TEST_F(NimbleScanTest, scalarEncodings) {
  auto split = makeScalarFile();
  auto type = asRowType(vectors_[0]->type());
  auto plan = PlanBuilder(pool_.get()).tableScan(type).planNode();
  assertQuery(plan, split, "SELECT * FROM tmp");
}

TEST_F(NimbleScanTest, filters) {
  auto split = makeScalarFile();
  auto type = asRowType(vectors_[0]->type());
  auto plan = PlanBuilder(pool_.get())
                  .tableScan(type, {"fbw64 < 3500", "dict > 3000000000"})
                  .planNode();
  assertQuery(
      plan,
      split,
      "SELECT * FROM tmp WHERE fbw64 < 3500 AND dict > 3000000000");
}

TEST_F(NimbleScanTest, filterOnlyColumn) {
  auto split = makeScalarFile();
  auto type = asRowType(vectors_[0]->type());
  auto plan = PlanBuilder(pool_.get())
                  .tableScan(
                      ROW(
                          {{"trivial32", INTEGER()},
                           {"dbl", DOUBLE()},
                           {"rn", BIGINT()}}),
                      {"constant >= 80", "fbw32 < 500"},
                      "",
                      type)
                  .planNode();
  assertQuery(
      plan,
      split,
      "SELECT trivial32, dbl, rn FROM tmp WHERE constant >= 80 AND fbw32 < 500");
}

TEST_F(NimbleScanTest, nullsAndRunsLayout) {
  makeNullsAndRunsFile();
  const std::vector<std::string> expected = {
      "NNullable<NFbw<uint64_t>>",
      "NNullable<NFbw<uint32_t>>",
      "NNullable<NDict<NFbw<uint32_t>, NFbw<uint64_t>>>",
      "NMainlyConstant<NFbw<uint64_t>>",
      "NRle<NFbw<uint64_t>>",
      "NFbw<uint64_t>",
  };
  std::set<int32_t> nullsEncodings;
  for (const auto& columns : parseStripes()) {
    std::vector<std::string> accessors;
    for (const auto& column : columns) {
      accessors.push_back(column.accessorList());
      for (const auto& node : column.nodes) {
        if (node.dataType == static_cast<uint8_t>(nimble::DataType::Bool)) {
          nullsEncodings.insert(node.encoding);
        }
      }
    }
    EXPECT_EQ(accessors, expected);
  }
  // Trivial, SparseBool and RLE.
  EXPECT_EQ(nullsEncodings, std::set<int32_t>({0, 1, 6}));
}

TEST_F(NimbleScanTest, nullsAndRuns) {
  auto split = makeNullsAndRunsFile();
  auto type = asRowType(vectors_[0]->type());
  auto plan = PlanBuilder(pool_.get()).tableScan(type).planNode();
  assertQuery(plan, split, "SELECT * FROM tmp");
}

TEST_F(NimbleScanTest, nullsAndRunsFilters) {
  auto split = makeNullsAndRunsFile();
  auto type = asRowType(vectors_[0]->type());
  {
    auto plan = PlanBuilder(pool_.get())
                    .tableScan(type, {"nulls7 > 20000", "runs < 1000"})
                    .planNode();
    assertQuery(
        plan, split, "SELECT * FROM tmp WHERE nulls7 > 20000 AND runs < 1000");
  }
  {
    auto plan =
        PlanBuilder(pool_.get())
            .tableScan(
                type,
                {"mostly5 = 5", "null_runs between 2000000000 and 6000000000"})
            .planNode();
    assertQuery(
        plan,
        split,
        "SELECT * FROM tmp WHERE mostly5 = 5 AND null_runs BETWEEN 2000000000 AND 6000000000");
  }
  {
    auto plan = PlanBuilder(pool_.get())
                    .tableScan(type, {"mostly5 > 5", "nulls300 < 500"})
                    .planNode();
    assertQuery(
        plan, split, "SELECT * FROM tmp WHERE mostly5 > 5 AND nulls300 < 500");
  }
}

// Filters on RLE columns test the value of each run once in the prepare op
// of the RLE. Numbers and strings, with and without nulls.
TEST_F(NimbleScanTest, runFilters) {
  constexpr int32_t kVectorSize = 2'500;
  for (auto i = 0; i < 8; ++i) {
    const int64_t first = i * kVectorSize;
    vectors_.push_back(makeRowVector(
        {"big_runs", "dbl_runs", "str_runs", "rn"},
        {
            makeFlatVector<int64_t>(
                kVectorSize,
                [&](auto j) { return ((first + j) / 37) * 3; },
                [&](auto j) { return (first + j) % 13 == 0; }),
            makeFlatVector<double>(
                kVectorSize,
                [&](auto j) { return ((first + j) / 50 % 17) * 1.5; }),
            makeStrings(
                kVectorSize,
                [&](auto j) {
                  return fmt::format("value {}", (first + j) / 23 % 31);
                },
                [&](auto j) { return (first + j) % 17 == 0; }),
            makeFlatVector<int64_t>(
                kVectorSize, [&](auto j) { return first + j; }),
        }));
  }
  createDuckDbTable(vectors_);
  auto split = writeFile(
      vectors_,
      {rle(),
       rleOf(leaf(EncodingType::Trivial)),
       rleOf(leaf(EncodingType::Trivial)),
       leaf(EncodingType::Trivial)},
      3);
  auto type = asRowType(vectors_[0]->type());
  for (const auto& filter : std::vector<std::string>{
           "big_runs between 300 and 9000",
           "big_runs in (0, 3, 6, 9, 30)",
           "big_runs in (3, 300, 3000, 30000, 300000)",
           "big_runs not in (0, 3, 6, 600, 6000)",
           "dbl_runs < 10.5",
           "str_runs between 'value 10' and 'value 20'",
           "str_runs in ('value 3', 'value 7', 'value 30')",
           "str_runs not in ('value 3', 'value 7', 'value 30')",
       }) {
    SCOPED_TRACE(filter);
    assertQuery(
        PlanBuilder(pool_.get()).tableScan(type, {filter}).planNode(),
        split,
        fmt::format("SELECT * FROM tmp WHERE {}", filter));
  }
}

TEST_F(NimbleScanTest, mixedEncodings) {
  auto split = makeMixedFile();
  for (const auto& columns : parseStripes()) {
    EXPECT_GE(columns[0].accessors.size(), 3) << columns[0].accessorList();
  }
  auto type = asRowType(vectors_[0]->type());
  assertQuery(
      PlanBuilder(pool_.get()).tableScan(type).planNode(),
      split,
      "SELECT * FROM tmp");
  assertQuery(
      PlanBuilder(pool_.get())
          .tableScan(type, {"mixed between 40 and 2000000000"})
          .planNode(),
      split,
      "SELECT * FROM tmp WHERE mixed BETWEEN 40 AND 2000000000");
}

TEST_F(NimbleScanTest, bitPackedLayout) {
  makeBitPackedFile();
  const std::vector<std::string> expected = {
      "NBlockBits<uint64_t>",
      "NBlockBits<uint32_t>",
      "NSimdFor<uint64_t>",
      "NSimdFor<uint32_t>",
      "NVarint<uint64_t>",
      "NNullable<NVarint<uint32_t>>",
      "NDict<NSimdFor<uint32_t>, NBlockBits<uint64_t>>",
      "NRle<NSimdFor<uint64_t>>",
      "NRle<NBlockBits<uint64_t>>",
      "NFbw<uint32_t>",
      "NFbw<uint64_t>",
  };
  const std::vector<EncodingType> blockBitPackingTypes = {
      EncodingType::BlockBitPacking, EncodingType::BlockBitPackingV2};
  for (const auto& columns : parseStripes()) {
    std::vector<std::string> accessors;
    accessors.reserve(columns.size());
    for (const auto& column : columns) {
      accessors.push_back(column.accessorList());
    }
    EXPECT_EQ(accessors, expected);
    for (auto i = 0; i < blockBitPackingTypes.size(); ++i) {
      EXPECT_EQ(
          columns[i].nodes[columns[i].chunks[0].root].encoding,
          static_cast<uint8_t>(blockBitPackingTypes[i]));
    }
  }
}

TEST_F(NimbleScanTest, bitPacked) {
  auto split = makeBitPackedFile();
  auto type = asRowType(vectors_[0]->type());
  assertQuery(
      PlanBuilder(pool_.get()).tableScan(type).planNode(),
      split,
      "SELECT * FROM tmp");
}

// Reads every 7th row of the bit packed columns after a filter on another
// column.
TEST_F(NimbleScanTest, bitPackedSparse) {
  auto split = makeBitPackedFile();
  auto type = asRowType(vectors_[0]->type());
  assertQuery(
      PlanBuilder(pool_.get()).tableScan(type, {"sel = 3"}).planNode(),
      split,
      "SELECT * FROM tmp WHERE sel = 3");
}

TEST_F(NimbleScanTest, bitPackedFilters) {
  auto split = makeBitPackedFile();
  auto type = asRowType(vectors_[0]->type());
  {
    auto plan =
        PlanBuilder(pool_.get())
            .tableScan(type, {"bbp64 between 0 and 10000", "sfb32 < 2000"})
            .planNode();
    assertQuery(
        plan,
        split,
        "SELECT * FROM tmp WHERE bbp64 BETWEEN 0 AND 10000 AND sfb32 < 2000");
  }
  {
    auto plan =
        PlanBuilder(pool_.get())
            .tableScan(
                type,
                {"bbp32 > 2000", "varint32 < 100000", "sfb64 > 1000000000"})
            .planNode();
    assertQuery(
        plan,
        split,
        "SELECT * FROM tmp WHERE bbp32 > 2000 AND varint32 < 100000 AND sfb64 > 1000000000");
  }
  {
    auto plan = PlanBuilder(pool_.get())
                    .tableScan(
                        type,
                        {"dict > 3000000000",
                         "runs between 100000 and 400000",
                         "varint64 < 1000000"})
                    .planNode();
    assertQuery(
        plan,
        split,
        "SELECT * FROM tmp WHERE dict > 3000000000 AND runs BETWEEN 100000 AND 400000 AND varint64 < 1000000");
  }
  {
    auto plan = PlanBuilder(pool_.get())
                    .tableScan(type, {"mostly_runs < 3000", "sel >= 4"})
                    .planNode();
    assertQuery(
        plan, split, "SELECT * FROM tmp WHERE mostly_runs < 3000 AND sel >= 4");
  }
}

// Reads and filters Delta and DeltaBlock columns of all integer widths. The
// Delta columns decrease at places, which makes restatements. The DeltaBlock
// columns are ascending, cross zero, and repeat values.
TEST_F(NimbleScanTest, deltaEncodings) {
  constexpr int32_t kVectorSize = 2'500;
  for (auto i = 0; i < 8; ++i) {
    const int64_t first = i * kVectorSize;
    vectors_.push_back(makeRowVector(
        {"d8", "d16", "d32", "d64", "b16", "b32", "b64", "rn"},
        {
            makeFlatVector<int8_t>(
                kVectorSize,
                [&](auto j) {
                  return static_cast<int8_t>((first + j) % 50 - 25);
                },
                [&](auto j) { return (first + j) % 11 == 0; }),
            makeFlatVector<int16_t>(
                kVectorSize,
                [&](auto j) {
                  return static_cast<int16_t>((first + j) * 7 % 3'000 - 1'500);
                }),
            makeFlatVector<int32_t>(
                kVectorSize,
                [&](auto j) {
                  return static_cast<int32_t>((first + j) * 13 % 100'000);
                }),
            makeFlatVector<int64_t>(
                kVectorSize,
                [&](auto j) {
                  return ((first + j) % 1'000) * 1'000'000'007LL -
                      (first + j) / 1'000 * 5'000'000'000'000LL;
                }),
            makeFlatVector<int16_t>(
                kVectorSize,
                [&](auto j) {
                  return static_cast<int16_t>((first + j) / 5 - 3'000);
                }),
            makeFlatVector<int32_t>(
                kVectorSize,
                [&](auto j) {
                  return static_cast<int32_t>((first + j) * 3 - 20'000);
                }),
            makeFlatVector<int64_t>(
                kVectorSize,
                [&](auto j) { return (first + j) / 7 * 10'000'000'000LL; },
                [&](auto j) { return (first + j) % 9 == 0; }),
            makeFlatVector<int64_t>(
                kVectorSize, [&](auto j) { return first + j; }),
        }));
  }
  createDuckDbTable(vectors_);
  const auto deltaBlock = leaf(EncodingType::DeltaBlock);
  auto split = writeFile(
      vectors_,
      {delta(),
       delta(),
       delta(),
       delta(),
       deltaBlock,
       deltaBlock,
       deltaBlock,
       leaf(EncodingType::Trivial)},
      3);
  auto type = asRowType(vectors_[0]->type());
  assertQuery(
      PlanBuilder(pool_.get()).tableScan(type).planNode(),
      split,
      "SELECT * FROM tmp");
  assertFilter(
      split,
      "d8",
      std::make_shared<common::BigintRange>(3, 3, false),
      "d8 = 3");
  assertFilter(
      split,
      "d8",
      std::make_shared<common::BigintRange>(-5, 5, true),
      "d8 BETWEEN -5 AND 5 OR d8 IS NULL");
  assertFilter(
      split,
      "d16",
      std::make_shared<common::BigintRange>(-100, 700, false),
      "d16 BETWEEN -100 AND 700");
  assertFilter(
      split,
      "d32",
      common::createBigintValues({13, 26, 99'987, 1'300, 65'000}, false),
      "d32 IN (13, 26, 99987, 1300, 65000)");
  assertFilter(
      split,
      "d64",
      std::make_shared<common::BigintRange>(1, INT64_MAX, false),
      "d64 > 0");
  assertFilter(
      split,
      "b16",
      std::make_shared<common::BigintRange>(-10, 10, false),
      "b16 BETWEEN -10 AND 10");
  assertFilter(
      split,
      "b32",
      std::make_shared<common::BigintRange>(1'000, INT64_MAX, false),
      "b32 >= 1000");
  assertFilter(
      split,
      "b64",
      std::make_shared<common::BigintRange>(INT64_MIN, 99'999'999'999, false),
      "b64 < 100000000000");
}

// The positions of the few nulls of a SparseBool are ascending, so the writer
// chooses Delta or DeltaBlock for them when it may. These are read through
// the values their prepare op makes, before the prepare op of the nulls.
TEST_F(NimbleScanTest, deltaNullPositions) {
  extraEncodings_ = {EncodingType::Delta, EncodingType::DeltaBlock};
  constexpr int32_t kVectorSize = 10'000;
  for (auto i = 0; i < 4; ++i) {
    const int64_t first = i * kVectorSize;
    auto field = makeFlatVector<int64_t>(
        kVectorSize, [&](auto j) { return (first + j) % 1'000; });
    vectors_.push_back(makeRowVector(
        {"few_nulls", "s", "rn"},
        {
            makeFlatVector<int64_t>(
                kVectorSize,
                [&](auto j) { return (first + j) * 7 % 10'000; },
                [&](auto j) { return (first + j) % 97 == 0; }),
            makeRowVector(
                {"a"}, {field}, [&](auto j) { return (first + j) % 89 == 0; }),
            makeFlatVector<int64_t>(
                kVectorSize, [&](auto j) { return first + j; }),
        }));
  }
  createDuckDbTable(vectors_);
  auto type = asRowType(vectors_[0]->type());
  std::vector<EncodingLayoutTree> columns;
  for (const auto& child : type->children()) {
    columns.push_back(openLayout(child));
  }
  auto split = writeFile(vectors_, std::move(columns), 2);

  std::set<int32_t> positionEncodings;
  for (const auto& stripe : parseStripes()) {
    for (const auto& node : stripe[0].nodes) {
      if (node.encoding == static_cast<uint8_t>(EncodingType::SparseBool)) {
        positionEncodings.insert(stripe[0].nodes[node.children[0]].encoding);
      }
    }
  }
  EXPECT_TRUE(
      positionEncodings.contains(static_cast<int32_t>(EncodingType::Delta)) ||
      positionEncodings.contains(
          static_cast<int32_t>(EncodingType::DeltaBlock)));

  auto test = [&](const std::string& column,
                  common::FilterPtr filter,
                  const std::string& where) {
    SCOPED_TRACE(where);
    PushdownConfig pushdown;
    if (filter != nullptr) {
      pushdown.subfieldFiltersMap[common::Subfield(column)] = std::move(filter);
    }
    assertQuery(
        PlanBuilder(pool_.get())
            .tableScanWithPushDown(type, pushdown)
            .project({"few_nulls", "s.a", "rn"})
            .planNode(),
        split,
        fmt::format("SELECT few_nulls, s.a, rn FROM tmp WHERE {}", where));
  };
  test("", nullptr, "true");
  test("few_nulls", std::make_shared<common::IsNull>(), "few_nulls IS NULL");
  test(
      "few_nulls",
      std::make_shared<common::BigintRange>(5'001, INT64_MAX, false),
      "few_nulls > 5000");
  test("s", std::make_shared<common::IsNull>(), "s IS NULL");
  test("s", std::make_shared<common::IsNotNull>(), "s IS NOT NULL");
  test(
      "s.a",
      std::make_shared<common::BigintRange>(INT64_MIN, 99, false),
      "s.a < 100");
}

TEST_F(NimbleScanTest, negativeIntegerFilters) {
  auto split = makeNegativeIntegersFile();
  auto type = asRowType(vectors_[0]->type());
  {
    auto plan = PlanBuilder(pool_.get())
                    .tableScan(type, {"nullable_mostly = -90"})
                    .planNode();
    assertQuery(plan, split, "SELECT * FROM tmp WHERE nullable_mostly = -90");
  }
  {
    auto plan = PlanBuilder(pool_.get())
                    .tableScan(type, {"nullable_mostly < -1000"})
                    .planNode();
    assertQuery(plan, split, "SELECT * FROM tmp WHERE nullable_mostly < -1000");
  }
  {
    auto plan =
        PlanBuilder(pool_.get()).tableScan(type, {"dict < -150"}).planNode();
    assertQuery(plan, split, "SELECT * FROM tmp WHERE dict < -150");
  }
  {
    auto plan = PlanBuilder(pool_.get())
                    .tableScan(type, {"mostly > -1000", "runs < -50"})
                    .planNode();
    assertQuery(
        plan, split, "SELECT * FROM tmp WHERE mostly > -1000 AND runs < -50");
  }
}

TEST_F(NimbleScanTest, numericLayout) {
  makeNumericFile();
  // 8 and 16 bit values are read as uint32_t. The values of floats are their
  // bits.
  const std::vector<std::string> expected = {
      "NNullable<NFbw<uint32_t>>",
      "NFbw<uint32_t>",
      "NDict<NFbw<uint32_t>, NFbw<uint32_t>>",
      "NMainlyConstant<NFbw<uint32_t>>",
      "NDict<NFbw<uint32_t>, NFbw<uint32_t>>",
      "NNullable<NFbw<uint64_t>>",
      "NNullable<NFbw<uint32_t>>",
      "NNullable<NFbw<uint64_t>>",
      "NDict<NFbw<uint32_t>, NFbw<uint64_t>>",
      "NMainlyConstant<NFbw<uint32_t>>",
      "NNullable<NConstant>",
      "NNullable<NMainlyConstant<NFbw<uint64_t>>>",
      "NFbw<uint64_t>",
  };
  for (const auto& columns : parseStripes()) {
    std::vector<std::string> accessors;
    accessors.reserve(columns.size());
    for (const auto& column : columns) {
      accessors.push_back(column.accessorList());
    }
    EXPECT_EQ(accessors, expected);
  }
}

TEST_F(NimbleScanTest, numericTypes) {
  auto split = makeNumericFile();
  auto type = asRowType(vectors_[0]->type());
  assertQuery(
      PlanBuilder(pool_.get()).tableScan(type).planNode(),
      split,
      "SELECT * FROM tmp");
}

// Tests a range filter on each numeric type, with and without nulls passing.
// NaN is greater than all other values.
TEST_F(NimbleScanTest, numericRangeFilters) {
  auto split = makeNumericFile();
  const auto lessThan = [](double upper, bool nullAllowed) {
    return std::make_shared<common::DoubleRange>(
        0, true, false, upper, false, true, nullAllowed);
  };
  const auto greaterThan = [](double lower, bool nullAllowed) {
    return std::make_shared<common::DoubleRange>(
        lower, false, true, 0, true, false, nullAllowed);
  };
  const auto realRange = [](float lower, float upper) {
    return std::make_shared<common::FloatRange>(
        lower, false, false, upper, false, false, false);
  };
  assertFilter(
      split,
      "tiny",
      std::make_shared<common::BigintRange>(INT64_MIN, 9, false),
      "tiny < 10");
  assertFilter(
      split,
      "tiny",
      std::make_shared<common::BigintRange>(50, 120, true),
      "tiny BETWEEN 50 AND 120 OR tiny IS NULL");
  assertFilter(
      split,
      "small",
      std::make_shared<common::BigintRange>(1'000, INT64_MAX, false),
      "small >= 1000");
  assertFilter(
      split,
      "tiny_dict",
      std::make_shared<common::BigintRange>(INT64_MIN, -1, false),
      "tiny_dict < 0");
  assertFilter(
      split,
      "small_mostly",
      std::make_shared<common::BigintRange>(-5, -5, false),
      "small_mostly = -5");
  assertFilter(
      split,
      "small_mostly",
      std::make_shared<common::BigintRange>(INT64_MIN, -101, false),
      "small_mostly < -100");
  assertFilter(
      split,
      "int_dict",
      std::make_shared<common::BigintRange>(0, 3'000, false),
      "int_dict BETWEEN 0 AND 3000");
  assertFilter(
      split,
      "big",
      std::make_shared<common::BigintRange>(401, INT64_MAX, false),
      "big > 400");
  assertFilter(
      split,
      "real",
      std::make_shared<common::FloatRange>(
          50.5, false, true, 0, true, false, false),
      "real > 50.5");
  assertFilter(
      split,
      "real",
      std::make_shared<common::FloatRange>(
          0, true, false, 0.25, false, true, true),
      "real < 0.25 OR real IS NULL");
  assertFilter(
      split, "real", realRange(-20, 20), "real BETWEEN -20.0 AND 20.0");
  assertFilter(
      split,
      "dbl",
      std::make_shared<common::DoubleRange>(
          1'000, false, false, 5'000, false, false, false),
      "dbl BETWEEN 1000.0 AND 5000.0");
  assertFilter(split, "dbl", greaterThan(0, false), "dbl > 0.0");
  assertFilter(
      split, "dbl", lessThan(-10'000, true), "dbl < -10000.0 OR dbl IS NULL");
  assertFilter(split, "dbl_dict", greaterThan(-5.5, false), "dbl_dict > -5.5");
  assertFilter(split, "dbl_dict", lessThan(-5, false), "dbl_dict < -5.0");
  assertFilter(
      split,
      "real_mostly",
      std::make_shared<common::FloatRange>(
          3, false, true, 0, true, false, false),
      "real_mostly > 3.0");
  assertFilter(
      split,
      "real_mostly",
      std::make_shared<common::FloatRange>(
          0, true, false, 0, false, true, false),
      "real_mostly < 0.0");
  assertFilter(
      split,
      "real_const",
      std::make_shared<common::FloatRange>(
          -2.5, false, false, -2.5, false, false, false),
      "real_const = -2.5");
  assertFilter(
      split,
      "real_const",
      std::make_shared<common::FloatRange>(
          0, false, true, 0, true, false, true),
      "real_const > 0.0 OR real_const IS NULL");
  assertFilter(
      split,
      "dbl_mostly",
      std::make_shared<common::DoubleRange>(
          -1.5, false, false, -1.5, false, false, false),
      "dbl_mostly = -1.5");
  assertFilter(
      split, "dbl_mostly", greaterThan(100, false), "dbl_mostly > 100.0");
}

TEST_F(NimbleScanTest, numericFiltersOnSeveralColumns) {
  auto split = makeNumericFile();
  auto type = asRowType(vectors_[0]->type());
  PushdownConfig pushdown;
  pushdown.subfieldFiltersMap[common::Subfield("real")] =
      std::make_shared<common::FloatRange>(
          0, true, false, 100, false, true, false);
  pushdown.subfieldFiltersMap[common::Subfield("tiny")] =
      std::make_shared<common::BigintRange>(1, INT64_MAX, false);
  pushdown.subfieldFiltersMap[common::Subfield("dbl")] =
      std::make_shared<common::DoubleRange>(
          0, true, false, 0, false, true, true);
  auto plan =
      PlanBuilder(pool_.get()).tableScanWithPushDown(type, pushdown).planNode();
  assertQuery(
      plan,
      split,
      "SELECT * FROM tmp WHERE real < 100.0 AND tiny > 0 AND (dbl < 0.0 OR dbl IS NULL)");
}

// Tests IN lists on each integer type. Velox makes a bitmask filter for a
// small range of values and a hash table filter otherwise.
TEST_F(NimbleScanTest, numericInFilters) {
  auto split = makeNumericFile();
  // Velox makes a bitmask for a small range, which is a bitmap on the device,
  // and a hash table otherwise.
  EXPECT_EQ(
      common::createBigintValues({-128, -17, 3, 99}, false)->kind(),
      common::FilterKind::kBigintValuesUsingBitmask);
  EXPECT_EQ(
      common::createBigintValues({1, 1'000'000'000'000}, false)->kind(),
      common::FilterKind::kBigintValuesUsingHashTable);
  assertFilter(
      split,
      "tiny",
      common::createBigintValues({-128, -17, 3, 99}, false),
      "tiny IN (-128, -17, 3, 99)");
  assertFilter(
      split,
      "small",
      common::createBigintValues({-32'768, 2, 15'149}, true),
      "small IN (-32768, 2, 15149) OR small IS NULL");
  assertFilter(
      split,
      "tiny_dict",
      common::createBigintValues({-70, 10, 50}, false),
      "tiny_dict IN (-70, 10, 50)");
  assertFilter(
      split,
      "int_dict",
      common::createBigintValues({-5'000, 0, 2'000, 5'000}, false),
      "int_dict IN (-5000, 0, 2000, 5000)");
  assertFilter(
      split,
      "big",
      common::createBigintValues({-500, -3, 0, 7, 499}, true),
      "big IN (-500, -3, 0, 7, 499) OR big IS NULL");
  assertFilter(
      split,
      "big",
      common::createBigintValues({1, 1'000'000'000'000}, false),
      "big IN (1, 1000000000000)");
}

TEST_F(NimbleScanTest, numericNotInFilters) {
  auto split = makeNumericFile();
  EXPECT_EQ(
      common::createNegatedBigintValues({-128, -17, 3, 99}, false)->kind(),
      common::FilterKind::kNegatedBigintValuesUsingBitmask);
  EXPECT_EQ(
      common::createNegatedBigintValues({1, 1'000'000'000'000}, false)->kind(),
      common::FilterKind::kNegatedBigintValuesUsingHashTable);
  assertFilter(
      split,
      "tiny",
      common::createNegatedBigintValues({-128, -17, 3, 99}, false),
      "tiny NOT IN (-128, -17, 3, 99)");
  assertFilter(
      split,
      "small",
      common::createNegatedBigintValues({-32'768, 2, 15'149}, true),
      "small NOT IN (-32768, 2, 15149) OR small IS NULL");
  assertFilter(
      split,
      "tiny_dict",
      common::createNegatedBigintValues({-70, 10, 50}, false),
      "tiny_dict NOT IN (-70, 10, 50)");
  assertFilter(
      split,
      "int_dict",
      common::createNegatedBigintValues({-5'000, 0, 2'000, 5'000}, true),
      "int_dict NOT IN (-5000, 0, 2000, 5000) OR int_dict IS NULL");
  assertFilter(
      split,
      "big",
      common::createNegatedBigintValues({-500, -3, 0, 7, 499}, false),
      "big NOT IN (-500, -3, 0, 7, 499)");
  assertFilter(
      split,
      "big",
      common::createNegatedBigintValues({1, 1'000'000'000'000}, true),
      "big NOT IN (1, 1000000000000) OR big IS NULL");
  assertFilter(
      split,
      "small_mostly",
      std::make_unique<common::NegatedBigintRange>(-10, 10, false),
      "small_mostly NOT BETWEEN -10 AND 10");
  assertFilter(
      split,
      "big",
      std::make_unique<common::NegatedBigintRange>(5, 5, true),
      "big <> 5 OR big IS NULL");
}

TEST_F(NimbleScanTest, numericNullFilters) {
  auto split = makeNumericFile();
  auto type = asRowType(vectors_[0]->type());
  const std::vector<std::string> filters = {
      "tiny is null",
      "tiny is not null",
      "real is null",
      "dbl is not null",
      "big is null",
      "small is not null",
  };
  for (const auto& filter : filters) {
    SCOPED_TRACE(filter);
    auto plan = PlanBuilder(pool_.get()).tableScan(type, {filter}).planNode();
    assertQuery(plan, split, fmt::format("SELECT * FROM tmp WHERE {}", filter));
  }
}

TEST_F(NimbleScanTest, unsupportedFilters) {
  auto split = makeNumericFile();
  auto type = asRowType(vectors_[0]->type());
  std::vector<std::unique_ptr<common::BigintRange>> ranges;
  ranges.push_back(std::make_unique<common::BigintRange>(1, 3, false));
  ranges.push_back(std::make_unique<common::BigintRange>(10, 20, false));
  PushdownConfig pushdown;
  pushdown.subfieldFiltersMap[common::Subfield("big")] =
      std::make_unique<common::BigintMultiRange>(std::move(ranges), false);
  auto plan =
      PlanBuilder(pool_.get()).tableScanWithPushDown(type, pushdown).planNode();
  VELOX_ASSERT_THROW(
      AssertQueryBuilder(plan)
          .split(wave::test::copySplit(split))
          .copyResults(pool_.get()),
      "Unsupported filter kind");
}

// Scans files whose leaves are compressed. The payloads are decompressed on
// the host.
TEST_F(NimbleScanTest, compressed) {
  for (auto compression :
       {CompressionType::Zstd,
        CompressionType::MetaInternal,
        CompressionType::OpenZL}) {
    SCOPED_TRACE(nimble::toString(compression));
    vectors_.clear();
    compression_ = compression;
    auto split = makeNullsAndRunsFile();
    int64_t decompressedBytes = 0;
    for (const auto& columns : parseStripes()) {
      for (const auto& column : columns) {
        decompressedBytes += static_cast<int64_t>(column.decompressed.size());
      }
    }
    EXPECT_GT(decompressedBytes, 0);
    auto type = asRowType(vectors_[0]->type());
    assertQuery(
        PlanBuilder(pool_.get()).tableScan(type).planNode(),
        split,
        "SELECT * FROM tmp");
    assertQuery(
        PlanBuilder(pool_.get())
            .tableScan(type, {"nulls7 > 20000", "mostly5 = 5"})
            .planNode(),
        split,
        "SELECT * FROM tmp WHERE nulls7 > 20000 AND mostly5 = 5");
  }
}

TEST_F(NimbleScanTest, nestedStructs) {
  auto split = makeStructFile();
  auto type = asRowType(vectors_[0]->type());
  assertQuery(
      PlanBuilder(pool_.get())
          .tableScan(type)
          .project({"s.a", "s.b", "(s.t).c", "rn"})
          .planNode(),
      split,
      "SELECT s.a, s.b, s.t.c, rn FROM tmp");
  assertQuery(
      PlanBuilder(pool_.get())
          .tableScan(type, {"s.a > 50000", "(s.t).c < 150000"})
          .project({"s.a", "s.b", "(s.t).c", "rn"})
          .planNode(),
      split,
      "SELECT s.a, s.b, s.t.c, rn FROM tmp WHERE s.a > 50000 AND s.t.c < 150000");
}

// IS NULL and IS NOT NULL of a struct and of a struct in a struct, alone and
// with a filter on a field.
TEST_F(NimbleScanTest, structNullFilters) {
  auto split = makeStructFile();
  auto type = asRowType(vectors_[0]->type());
  auto test =
      [&](const std::vector<std::pair<std::string, common::FilterPtr>>& filters,
          const std::string& where) {
        SCOPED_TRACE(where);
        PushdownConfig pushdown;
        for (const auto& [name, filter] : filters) {
          pushdown.subfieldFiltersMap[common::Subfield(name)] = filter;
        }
        assertQuery(
            PlanBuilder(pool_.get())
                .tableScanWithPushDown(type, pushdown)
                .project({"s.a", "s.b", "(s.t).c", "rn"})
                .planNode(),
            split,
            fmt::format("SELECT s.a, s.b, s.t.c, rn FROM tmp WHERE {}", where));
      };
  auto isNull = std::make_shared<common::IsNull>();
  auto isNotNull = std::make_shared<common::IsNotNull>();
  test({{"s", isNull}}, "s is null");
  test({{"s", isNotNull}}, "s is not null");
  // s.t is null where s is null.
  test({{"s.t", isNull}}, "s.t is null");
  test({{"s.t", isNotNull}}, "s.t is not null");
  test({{"s", isNotNull}, {"s.t", isNull}}, "s is not null AND s.t is null");
  test(
      {{"s.a", std::make_shared<common::BigintRange>(50'000, INT64_MAX, false)},
       {"s.t", isNotNull}},
      "s.a >= 50000 AND s.t is not null");
}

// Filters a struct with array and map fields that is not projected. The
// fields that are not filtered on are null constants in the ScanSpec and are
// not read.
TEST_F(NimbleScanTest, filterOnlyStructWithArrays) {
  constexpr int32_t kVectorSize = 2'500;
  for (auto i = 0; i < 4; ++i) {
    const int64_t first = i * kVectorSize;
    auto s = makeRowVector(
        {"a", "arr", "m"},
        {makeFlatVector<int64_t>(
             kVectorSize, [&](auto j) { return (first + j) * 3; }),
         makeArrays(
             kVectorSize,
             [&](auto j) { return (first + j) % 4; },
             [&](auto j) { return (first + j) % 7 == 0; },
             [&](vector_size_t n) {
               return makeFlatVector<int64_t>(n, [](auto k) { return k; });
             }),
         makeMaps(
             kVectorSize,
             [&](auto j) { return (first + j) % 3; },
             [&](auto j) { return (first + j) % 5 == 0; },
             [&](vector_size_t n) {
               return makeFlatVector<int32_t>(n, [](auto k) { return k; });
             },
             [&](vector_size_t n) {
               return makeFlatVector<int64_t>(n, [](auto k) { return k * 2; });
             })},
        [&](auto j) { return (first + j) % 6 == 0; });
    vectors_.push_back(makeRowVector(
        {"s", "rn"}, {s, makeFlatVector<int64_t>(kVectorSize, [&](auto j) {
                        return first + j;
                      })}));
  }
  createDuckDbTable(vectors_);
  std::vector<EncodingLayoutTree> columns;
  for (const auto& child : vectors_[0]->type()->asRow().children()) {
    columns.push_back(openLayout(child));
  }
  auto split = writeFile(vectors_, std::move(columns), 2);
  auto outputType = ROW("rn", BIGINT());
  auto dataType = asRowType(vectors_[0]->type());
  auto test = [&](const std::string& name,
                  common::FilterPtr filter,
                  const std::string& where) {
    SCOPED_TRACE(where);
    PushdownConfig pushdown;
    pushdown.subfieldFiltersMap[common::Subfield(name)] = std::move(filter);
    assertQuery(
        PlanBuilder(pool_.get())
            .tableScanWithPushDown(outputType, pushdown, dataType)
            .planNode(),
        split,
        fmt::format("SELECT rn FROM tmp WHERE {}", where));
  };
  test(
      "s.a",
      std::make_shared<common::BigintRange>(10'000, INT64_MAX, false),
      "s.a >= 10000");
  test("s", std::make_shared<common::IsNotNull>(), "s is not null");
}

TEST_F(NimbleScanTest, flatMapKeys) {
  auto split = makeFlatMapFile();
  auto type = asRowType(vectors_[0]->type());
  std::vector<VectorPtr> rn;
  rn.reserve(vectors_.size());
  for (const auto& vector : vectors_) {
    rn.push_back(vector->childAt(1));
  }
  auto expected = makeRowVector(
      {expectedElements(1),
       expectedElements(3),
       expectedElements(5),
       makeFlatVector<int64_t>(
           static_cast<vector_size_t>(vectors_.size() * vectors_[0]->size()),
           [](auto row) { return row; })});
  auto plan = PlanBuilder(pool_.get())
                  .tableScan(type)
                  .project(
                      {"element_at(m, 1::INTEGER)",
                       "element_at(m, 3::INTEGER)",
                       "element_at(m, 5::INTEGER)",
                       "rn"})
                  .planNode();
  AssertQueryBuilder(plan)
      .split(wave::test::copySplit(split))
      .assertResults(expected);
}

TEST_F(NimbleScanTest, strings) {
  auto split = makeStringFile();
  std::string accessors;
  for (const auto& columns : parseStripes()) {
    for (const auto& column : columns) {
      accessors += column.accessorList() + ";";
    }
  }
  EXPECT_NE(accessors.find("NString"), std::string::npos) << accessors;
  EXPECT_NE(accessors.find("NDict<"), std::string::npos) << accessors;
  auto type = asRowType(vectors_[0]->type());
  assertQuery(
      PlanBuilder(pool_.get()).tableScan(type).planNode(),
      split,
      "SELECT * FROM tmp");
  assertQuery(
      PlanBuilder(pool_.get())
          .tableScan(type, {"rn between 1000 and 9000"})
          .planNode(),
      split,
      "SELECT * FROM tmp WHERE rn BETWEEN 1000 AND 9000");
}

// Filters strings on nulls. A filter on a later column compacts the string
// values of the earlier filter.
TEST_F(NimbleScanTest, stringNullFilters) {
  auto split = makeStringFile();
  auto type = asRowType(vectors_[0]->type());
  assertQuery(
      PlanBuilder(pool_.get()).tableScan(type, {"nulls is null"}).planNode(),
      split,
      "SELECT * FROM tmp WHERE nulls IS NULL");
  assertQuery(
      PlanBuilder(pool_.get())
          .tableScan(type, {"nulls is not null", "rn between 1000 and 9000"})
          .planNode(),
      split,
      "SELECT * FROM tmp WHERE nulls IS NOT NULL AND rn BETWEEN 1000 AND 9000");
}

TEST_F(NimbleScanTest, stringFilters) {
  auto split = makeStringFile();
  // Inline and non-inline strings, and the empty string.
  const std::vector<std::string> values = {
      stringValue(1),
      stringValue(2),
      stringValue(3),
      stringValue(4),
      stringValue(6),
      "",
  };
  const auto inList = fmt::format("'{}'", fmt::join(values, "', '"));
  assertFilter(
      split,
      "dict",
      std::make_unique<common::BytesRange>(
          "value 1000", false, false, "value 8000", false, true, false),
      "dict >= 'value 1000' AND dict < 'value 8000'");
  assertFilter(
      split,
      "uniq",
      std::make_unique<common::BytesRange>(
          "", true, false, "s5", false, false, false),
      "uniq <= 's5'");
  assertFilter(
      split,
      "uniq",
      std::make_unique<common::BytesValues>(values, false),
      fmt::format("uniq IN ({})", inList));
  assertFilter(
      split,
      "nulls",
      std::make_unique<common::BytesValues>(values, true),
      fmt::format("nulls IN ({}) OR nulls IS NULL", inList));
  assertFilter(
      split,
      "nulls",
      std::make_unique<common::NegatedBytesValues>(values, true),
      fmt::format("nulls NOT IN ({}) OR nulls IS NULL", inList));
  assertFilter(
      split,
      "constant",
      std::make_unique<common::BytesRange>(
          "constant string of vector 3",
          false,
          false,
          "constant string of vector 3",
          false,
          false,
          false),
      "constant = 'constant string of vector 3'");
  assertFilter(
      split,
      "runs",
      std::make_unique<common::NegatedBytesRange>(
          "run 10", false, false, "run 20", false, true, false),
      "NOT (runs >= 'run 10' AND runs < 'run 20')");
}

TEST_F(NimbleScanTest, arraysAndMaps) {
  auto split = makeArrayFile();
  auto type = asRowType(vectors_[0]->type());
  auto expected = allRows();
  AssertQueryBuilder(PlanBuilder(pool_.get()).tableScan(type).planNode())
      .split(wave::test::copySplit(split))
      .assertResults(expected);
  // A filter on a top level column selects the arrays of the passing rows.
  AssertQueryBuilder(PlanBuilder(pool_.get())
                         .tableScan(type, {"rn between 3001 and 12000"})
                         .planNode())
      .split(wave::test::copySplit(split))
      .assertResults(
          std::static_pointer_cast<RowVector>(expected->slice(3001, 9000)));
}

// Expressions read the elements of scanned arrays. The scan makes the element
// vectors after it filled the operands of the expressions' kernel.
TEST_F(NimbleScanTest, arrayElementsInExpressions) {
  constexpr int32_t kVectorSize = 2'500;
  for (auto i = 0; i < 4; ++i) {
    const int64_t first = i * kVectorSize;
    vectors_.push_back(makeRowVector(
        {"a", "rn"},
        {makeArrayVector<int64_t>(
             kVectorSize,
             [&](auto row) { return (first + row) % 5; },
             [&](auto row, auto index) { return (first + row) * 10 + index; }),
         makeFlatVector<int64_t>(
             kVectorSize, [&](auto row) { return first + row; })}));
  }
  auto split = writeFile(
      vectors_, {openLayout(ARRAY(BIGINT())), openLayout(BIGINT())}, 2);
  std::vector<std::optional<int64_t>> firsts;
  std::vector<std::vector<int64_t>> doubled;
  for (int64_t row = 0; row < 4 * kVectorSize; ++row) {
    const auto size = row % 5;
    firsts.push_back(
        size > 0 ? std::optional<int64_t>(row * 10) : std::nullopt);
    auto& values = doubled.emplace_back();
    for (auto index = 0; index < size; ++index) {
      values.push_back((row * 10 + index) * 2);
    }
  }
  auto plan =
      PlanBuilder(pool_.get())
          .tableScan(asRowType(vectors_[0]->type()))
          .project({"element_at(a, 1)", "transform(a, x -> x * 2)", "rn"})
          .planNode();
  AssertQueryBuilder(plan)
      .split(wave::test::copySplit(split))
      .assertResults(makeRowVector(
          {makeNullableFlatVector<int64_t>(firsts),
           makeArrayVector<int64_t>(doubled),
           makeFlatVector<int64_t>(
               4 * kVectorSize, [](auto row) { return row; })}));
}

// Reads arrays with offsets (Nimble ArrayWithOffsets), which store a run of
// equal arrays once: at the top level, in a nullable struct, as the values of
// a map, and as the values of a flat map read as a struct.
TEST_F(NimbleScanTest, arraysWithOffsets) {
  constexpr int32_t kVectorSize = 2'500;
  // Runs of 3 rows have equal arrays. Every 5th run is empty.
  auto runLength = [](int64_t row) { return (row / 3) % 5; };
  auto runValue = [](int64_t row, int64_t scale, int32_t k) {
    return (row / 3) * scale + k;
  };
  std::vector<RowVectorPtr> fileVectors;
  for (auto i = 0; i < 4; ++i) {
    const int64_t first = i * kVectorSize;
    // Every 7th row is null. So are the rows where 'isNull' is true.
    auto runArrays = [&](int64_t scale, std::function<bool(int64_t)> isNull) {
      return makeArrayVector<int64_t>(
          kVectorSize,
          [&](auto j) { return runLength(first + j); },
          [&](auto j, auto k) { return runValue(first + j, scale, k); },
          [&](auto j) { return (first + j) % 7 == 0 || isNull(first + j); });
    };
    auto never = [](int64_t /*row*/) { return false; };
    auto isStructNull = [](int64_t row) { return row % 13 == 0; };
    auto isMapNull = [](int64_t row) { return row % 11 == 0; };
    auto st = makeRowVector({"a"}, {runArrays(10, never)}, [&](auto j) {
      return isStructNull(first + j);
    });
    // map(integer, array(bigint)) with 0, 1 or 2 entries per row. Runs of 3
    // entries have equal arrays.
    std::vector<vector_size_t> offsets;
    vector_size_t numEntries = 0;
    for (auto j = 0; j < kVectorSize; ++j) {
      offsets.push_back(numEntries);
      numEntries += static_cast<vector_size_t>((first + j) % 3);
    }
    auto nested = makeMapVector(
        offsets,
        makeFlatVector<int32_t>(numEntries, [](auto index) { return index; }),
        makeArrayVector<int64_t>(
            numEntries,
            [&](auto index) { return runLength(first + index); },
            [&](auto index, auto k) { return runValue(first + index, 7, k); },
            [&](auto index) { return (first + index) % 17 == 0; }));
    // The flat map has keys 1 and 2 in each row. It is read as a struct.
    std::vector<vector_size_t> mapOffsets;
    mapOffsets.reserve(kVectorSize);
    for (auto j = 0; j < kVectorSize; ++j) {
      mapOffsets.push_back(j * 2);
    }
    auto map = makeMapVector(
        mapOffsets,
        makeFlatVector<int32_t>(
            2 * kVectorSize, [](auto index) { return index % 2 + 1; }),
        makeArrayVector<int64_t>(
            2 * kVectorSize,
            [&](auto index) { return runLength(first + index / 2); },
            [&](auto index, auto k) {
              return runValue(first + index / 2, index % 2 ? 1'000 : 100, k);
            },
            [&](auto index) { return (first + index / 2) % 7 == 0; }));
    for (auto j = 0; j < kVectorSize; ++j) {
      if (isMapNull(first + j)) {
        map->setNull(j, true);
      }
    }
    auto ids = runArrays(1, never);
    auto rn =
        makeFlatVector<int64_t>(kVectorSize, [&](auto j) { return first + j; });
    fileVectors.push_back(makeRowVector(
        {"ids", "st", "nested", "fm", "rn"}, {ids, st, nested, map, rn}));
    vectors_.push_back(makeRowVector(
        {"ids", "a", "nested", "fm1", "fm2", "rn"},
        {ids,
         runArrays(10, isStructNull),
         nested,
         runArrays(100, isMapNull),
         runArrays(1'000, isMapNull),
         rn}));
  }
  std::vector<EncodingLayoutTree> columns = {
      EncodingLayoutTree{Kind::ArrayWithOffsets, {}, ""},
      EncodingLayoutTree{
          Kind::Row,
          {},
          "",
          {EncodingLayoutTree{Kind::ArrayWithOffsets, {}, ""}}},
      EncodingLayoutTree{
          Kind::Map,
          {},
          "",
          {EncodingLayoutTree{Kind::Scalar, {}, ""},
           EncodingLayoutTree{Kind::ArrayWithOffsets, {}, ""}}},
      EncodingLayoutTree{Kind::FlatMap, {}, ""},
      EncodingLayoutTree{Kind::Scalar, {}, ""},
  };
  auto split = writeFile(
      fileVectors,
      std::move(columns),
      2,
      {"fm"},
      {"ids", "st", "nested", "fm"});
  auto readerBase = openReader();
  const auto& schema = readerBase->nimbleSchema()->asRow();
  ASSERT_TRUE(schema.childAt(0)->isArrayWithOffsets());
  ASSERT_TRUE(schema.childAt(1)->asRow().childAt(0)->isArrayWithOffsets());
  ASSERT_TRUE(schema.childAt(2)->asMap().values()->isArrayWithOffsets());
  ASSERT_TRUE(schema.childAt(3)->asFlatMap().childAt(0)->isArrayWithOffsets());

  auto fileType = asRowType(fileVectors[0]->type());
  auto type = ROW({
      {"ids", fileType->childAt(0)},
      {"st", fileType->childAt(1)},
      {"nested", fileType->childAt(2)},
      {"fm", ROW({"1", "2"}, ARRAY(BIGINT()))},
      {"rn", BIGINT()},
  });
  const std::vector<std::string> projections = {
      "ids", "st.a", "nested", "fm.\"1\"", "fm.\"2\"", "rn"};
  AssertQueryBuilder(PlanBuilder(pool_.get())
                         .tableScan(type, {}, "", fileType)
                         .project(projections)
                         .planNode())
      .split(wave::test::copySplit(split))
      .assertResults(allRows());
  // A filter on a top level column selects the arrays of the passing rows.
  AssertQueryBuilder(
      PlanBuilder(pool_.get())
          .tableScan(type, {"rn between 3001 and 7000"}, "", fileType)
          .project(projections)
          .planNode())
      .split(wave::test::copySplit(split))
      .assertResults(
          std::static_pointer_cast<RowVector>(allRows()->slice(3001, 4000)));
}

// Reads columns that are not in the file and columns without a stream in a
// stripe. These are null.
TEST_F(NimbleScanTest, missingColumns) {
  auto split = makeMissingFile();
  auto fileType = asRowType(vectors_[0]->type());
  {
    // The streams without a non-null value are not in the file.
    auto readerBase = openReader();
    const auto& row = readerBase->nimbleSchema()->asRow();
    auto scalarId = [](const nimble::Type& type) {
      return type.asScalar().scalarDescriptor().offset();
    };
    const auto& arr = row.childAt(2)->asArray();
    const auto& st = row.childAt(3)->asRow();
    const auto& m = row.childAt(4)->asFlatMap();
    auto key = m.findChild("2");
    ASSERT_TRUE(key.has_value());
    EXPECT_FALSE(hasStream(0, scalarId(*row.childAt(0))));
    EXPECT_TRUE(hasStream(1, scalarId(*row.childAt(0))));
    EXPECT_FALSE(hasStream(1, scalarId(*row.childAt(1))));
    EXPECT_FALSE(hasStream(0, scalarId(*arr.elements())));
    EXPECT_FALSE(hasStream(1, arr.lengthsDescriptor().offset()));
    EXPECT_FALSE(hasStream(0, scalarId(*st.childAt(0))));
    EXPECT_FALSE(hasStream(1, st.nullsDescriptor().offset()));
    EXPECT_FALSE(hasStream(0, scalarId(*m.childAt(key.value()))));
    EXPECT_FALSE(hasStream(0, m.inMapDescriptorAt(key.value()).offset()));
  }
  std::vector<std::string> names = fileType->names();
  std::vector<TypePtr> types = fileType->children();
  const std::vector<std::string> missingNames = {
      "extra", "extras", "ms", "ma", "mm"};
  const std::vector<TypePtr> missingTypes = {
      BIGINT(),
      VARCHAR(),
      ROW({{"a", BIGINT()}, {"b", VARCHAR()}}),
      ARRAY(BIGINT()),
      MAP(INTEGER(), BIGINT())};
  names.insert(names.end(), missingNames.begin(), missingNames.end());
  types.insert(types.end(), missingTypes.begin(), missingTypes.end());
  auto type = ROW(std::move(names), std::move(types));

  const vector_size_t numRows = 2 * kStripe0Rows;
  auto all = allRows();
  auto nulls = [&](const TypePtr& type) {
    return BaseVector::createNullConstant(type, numRows, pool_.get());
  };
  auto st = all->childAt(3)->as<RowVector>();
  auto stField = [&](int32_t idx) {
    // The fields of the null structs are null.
    auto field = BaseVector::copy(*st->childAt(idx));
    for (auto row = 0; row < numRows; ++row) {
      if (st->isNullAt(row)) {
        field->setNull(row, true);
      }
    }
    return field;
  };
  const std::vector<std::string> projections = {
      "rn",
      "sparse",
      "sstr",
      "arr",
      "st.x",
      "st.y",
      "extra",
      "extras",
      "ms.a",
      "ms.b",
      "ma",
      "mm"};
  auto expected = makeRowVector(
      {all->childAt(5),
       all->childAt(0),
       all->childAt(1),
       all->childAt(2),
       stField(0),
       stField(1),
       nulls(BIGINT()),
       nulls(VARCHAR()),
       nulls(BIGINT()),
       nulls(VARCHAR()),
       nulls(ARRAY(BIGINT())),
       nulls(MAP(INTEGER(), BIGINT()))});
  auto scan = [&](const std::vector<std::string>& filters) {
    return PlanBuilder(pool_.get())
        .tableScan(type, filters, "", type)
        .project(projections)
        .planNode();
  };
  AssertQueryBuilder(scan({}))
      .split(wave::test::copySplit(split))
      .assertResults(expected);
  // Filters on columns that are null in a stripe or not in the file.
  AssertQueryBuilder(scan({"sparse > 30000"}))
      .split(wave::test::copySplit(split))
      .assertResults(
          std::static_pointer_cast<RowVector>(
              expected->slice(10'001, numRows - 10'001)));
  AssertQueryBuilder(scan({"rn < 5000", "st.x > 10"}))
      .split(wave::test::copySplit(split))
      .assertEmptyResults();
  AssertQueryBuilder(scan({"extra > 5"}))
      .split(wave::test::copySplit(split))
      .assertEmptyResults();
}

// Reads a flat map as a struct of some of its keys. Key 9 is not in the file
// and keys 2 and 3 have no streams in one of the stripes.
TEST_F(NimbleScanTest, flatMapAsStruct) {
  auto split = makeMissingFile();
  auto fileType = asRowType(vectors_[0]->type());
  auto structType = ROW({"1", "2", "3", "9"}, BIGINT());
  auto outputType = ROW({{"m", structType}, {"rn", BIGINT()}});
  auto all = allRows();
  auto plan = PlanBuilder(pool_.get())
                  .tableScan(outputType, {}, "", fileType)
                  .project({"m.\"3\"", "m.\"1\"", "m.\"9\"", "m.\"2\"", "rn"})
                  .planNode();
  AssertQueryBuilder(plan)
      .split(wave::test::copySplit(split))
      .assertResults(makeRowVector(
          {flatMapField(3),
           flatMapField(1),
           flatMapField(9),
           flatMapField(2),
           all->childAt(5)}));

  // Only the streams of the keys that are fields of the struct are read.
  auto readerBase = openReader();
  const auto& m = *readerBase->nimbleSchema()->asRow().childAt(4);
  common::ScanSpec spec("m");
  spec.setFlatMapAsStruct(true);
  spec.addField("1", 0);
  spec.addField("3", 1);
  std::vector<uint32_t> streamIds;
  wave::NimbleFormatReader::addStreamIds(m, &spec, streamIds);
  const auto& flatMap = m.asFlatMap();
  std::vector<uint32_t> expectedIds = {flatMap.nullsDescriptor().offset()};
  for (auto i = 0; i < flatMap.childrenCount(); ++i) {
    if (flatMap.nameAt(i) == "1" || flatMap.nameAt(i) == "3") {
      expectedIds.push_back(flatMap.inMapDescriptorAt(i).offset());
      expectedIds.push_back(
          flatMap.childAt(i)->asScalar().scalarDescriptor().offset());
    }
  }
  EXPECT_EQ(streamIds, expectedIds);
}

} // namespace
