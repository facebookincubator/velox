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

// Writes Nimble files with random data, encodings, chunks and stripes, scans
// them on the GPU with random projections and filters and compares the
// results with DuckDB. Each iteration prints its seed. Rerun one iteration
// with --nimble_fuzzer_seed=<seed> --nimble_fuzzer_iterations=1.

#include <cuda_runtime.h> // @manual
#include <fmt/format.h>
#include <fmt/ranges.h>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <set>

#include "velox/common/file/File.h"
#include "velox/common/testutil/TempFilePath.h"
#include "velox/connectors/hive/HiveConnectorSplit.h"
#include "velox/dwio/nimble/writer/FlushPolicy.h"
#include "velox/dwio/nimble/writer/Writer.h"
#include "velox/exec/tests/utils/AssertQueryBuilder.h"
#include "velox/exec/tests/utils/HiveConnectorTestBase.h"
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/exec/tests/utils/QueryAssertions.h"
#include "velox/experimental/wave/dwio/nimble/NimbleSplitReader.h"
#include "velox/experimental/wave/exec/ToWave.h"
#include "velox/experimental/wave/exec/WaveHiveDataSource.h"

DECLARE_int32(wave_max_reader_batch_rows);
DECLARE_int32(wave_reader_rows_per_tb);

DEFINE_int64(
    nimble_fuzzer_seed,
    1,
    "Seed of the first iteration. Iteration i uses seed + i. 0 picks a "
    "random seed.");

DEFINE_int32(nimble_fuzzer_iterations, 30, "Number of files to write and scan");

DEFINE_bool(
    nimble_fuzzer_strings,
    true,
    "Generate VARCHAR columns besides numeric ones");

DEFINE_bool(
    nimble_fuzzer_nested,
    true,
    "Generate struct, array, map and flat map columns besides scalar ones");

DEFINE_bool(
    nimble_fuzzer_varint_lengths,
    false,
    "Use Varint for RLE run lengths and Dictionary indices, and let the "
    "writer choose Varint, e.g. for nulls. The GPU reader does not support "
    "Varint in these places yet");

DEFINE_string(
    nimble_fuzzer_keep_dir,
    "",
    "If set, copies the file of each failing iteration to "
    "<dir>/nimble_fuzzer_<seed>.nimble");

DEFINE_bool(
    nimble_fuzzer_verbose,
    false,
    "Print the description of every iteration, not only of failures");

using namespace facebook::velox;
using namespace facebook::velox::exec::test;
namespace nimble = facebook::nimble;
using nimble::CompressionType;
using nimble::EncodingLayout;
using nimble::EncodingLayoutTree;
using nimble::EncodingType;
using nimble::Kind;

namespace {

// Shape of the values of a column. Each favors a different encoding.
enum class Distribution {
  kRandom,
  kNarrow,
  kFewDistinct,
  kRuns,
  kMainlyConstant,
  kConstant,
  kAscending,
};

std::string_view distributionName(Distribution distribution) {
  switch (distribution) {
    case Distribution::kRandom:
      return "random";
    case Distribution::kNarrow:
      return "narrow";
    case Distribution::kFewDistinct:
      return "fewDistinct";
    case Distribution::kRuns:
      return "runs";
    case Distribution::kMainlyConstant:
      return "mainlyConstant";
    case Distribution::kConstant:
      return "constant";
    case Distribution::kAscending:
      return "ascending";
  }
  VELOX_UNREACHABLE();
}

EncodingLayout leaf(EncodingType type) {
  return EncodingLayout{type, {}, CompressionType::Uncompressed};
}

std::string layoutName(const std::optional<EncodingLayout>& layout) {
  if (!layout.has_value()) {
    return "auto";
  }
  std::string name{nimble::toString(layout->encodingType())};
  if (layout->childrenCount() == 0) {
    return name;
  }
  std::vector<std::string> children;
  children.reserve(layout->childrenCount());
  for (uint8_t i = 0; i < layout->childrenCount(); ++i) {
    children.push_back(layoutName(layout->child(i)));
  }
  return fmt::format("{}({})", name, fmt::join(children, ", "));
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

// Chooses the encodings the layouts leave open among those of the GPU
// reader.
nimble::ManualEncodingSelectionPolicyFactory gpuEncodingsPolicyFactory(
    std::optional<nimble::CompressionOptions> compression) {
  std::set<EncodingType> supported = {
      EncodingType::Constant,
      EncodingType::Trivial,
      EncodingType::FixedBitWidth,
      EncodingType::MainlyConstant,
      EncodingType::SparseBool,
      EncodingType::Dictionary,
      EncodingType::RLE,
      EncodingType::SimdForBitpack,
      EncodingType::Delta,
      EncodingType::DeltaBlock,
  };
  if (FLAGS_nimble_fuzzer_varint_lengths) {
    supported.insert(EncodingType::Varint);
  }
  std::vector<std::pair<EncodingType, float>> readFactors;
  for (const auto& [encoding, factor] : nimble::
           ManualEncodingSelectionPolicyFactory::defaultEncodingReadFactors()) {
    if (supported.contains(encoding)) {
      readFactors.emplace_back(encoding, factor);
    }
  }
  // The default factors leave out Delta and DeltaBlock.
  readFactors.emplace_back(EncodingType::Delta, 1.0);
  readFactors.emplace_back(EncodingType::DeltaBlock, 1.0);
  return nimble::ManualEncodingSelectionPolicyFactory(
      readFactors, std::move(compression));
}

// One generated column or nested field: its values for all its rows and the
// layout a scalar is written with. A scalar has values, a struct has a field
// per child, an array has its elements and a map its keys and values as
// children. The rows of the children of an array or map are its elements.
struct ColumnSpec {
  // Top level column name, or the path of a field of a struct, e.g. "c1.f0",
  // which is the same in SQL and in a Subfield.
  std::string name;
  TypePtr type;
  Distribution distribution{Distribution::kRandom};
  double nullRatio{0};
  std::optional<EncodingLayout> layout;
  std::vector<bool> nulls;
  std::vector<int64_t> integers;
  std::vector<double> doubles;
  std::vector<std::string> strings;
  std::vector<ColumnSpec> children;
  // Index of the first element of each row of an array or map and the end of
  // the last row. A null row has no elements.
  std::vector<int32_t> offsets;
  // True for a MAP of INTEGER keys written as a flat map. It is read as a
  // struct of 'selectedKeys'. DuckDB gets a struct of 'keyPool'.
  bool isFlatMap{false};
  // The distinct keys of an INTEGER keyed map.
  std::vector<int32_t> keyPool;
  // The keys of a flat map that the scan reads, in the order of the struct.
  // A key may be absent from the file.
  std::vector<int32_t> selectedKeys;
};

// How one iteration writes and reads its file.
struct FileSpec {
  std::vector<ColumnSpec> columns;
  std::vector<int32_t> chunkSizes;
  int32_t chunksPerStripe{1};
  CompressionType compression{CompressionType::Uncompressed};
  int32_t batchRows{5'000};
  int32_t rowsPerTb{1'024};
  std::vector<std::string> projection;
  // SQL text of the filters, for DuckDB and the description.
  std::vector<std::string> filters;
  // The same filters with the name of their column, for the scan.
  std::vector<std::pair<std::string, common::FilterPtr>> scanFilters;
  // Number of IS NULL and IS NOT NULL filters on structs.
  int32_t numStructNullFilters{0};
  // Number of filters on columns with an RLE layout, which test each run once.
  int32_t numRunFilters{0};
  // Number of filters on columns with a Delta or DeltaBlock layout.
  int32_t numDeltaFilters{0};
};

class NimbleFuzzerTest : public HiveConnectorTestBase {
 protected:
  void SetUp() override {
    HiveConnectorTestBase::SetUp();
    if (int device; cudaGetDevice(&device) != cudaSuccess) {
      GTEST_SKIP() << "No CUDA detected, skipping all tests";
    }
    wave::registerWave();
    wave::WaveHiveDataSource::registerConnector();
    wave::NimbleSplitReader::registerFactory();
  }

  int64_t randomInt(int64_t min, int64_t max) {
    return std::uniform_int_distribution<int64_t>(min, max)(rng_);
  }

  bool coin(double probability) {
    return std::uniform_real_distribution<double>(0, 1)(rng_) < probability;
  }

  template <typename T>
  const T& pick(const std::vector<T>& values) {
    return values[randomInt(0, values.size() - 1)];
  }

  static bool isInteger(const TypePtr& type) {
    return type->isTinyint() || type->isSmallint() || type->isInteger() ||
        type->isBigint();
  }

  static std::pair<int64_t, int64_t> integerRange(const TypePtr& type) {
    switch (type->kind()) { // NOLINT(clang-diagnostic-switch-enum)
      case TypeKind::TINYINT:
        return {INT8_MIN, INT8_MAX};
      case TypeKind::SMALLINT:
        return {INT16_MIN, INT16_MAX};
      case TypeKind::INTEGER:
        return {INT32_MIN, INT32_MAX};
      default:
        return {INT64_MIN, INT64_MAX};
    }
  }

  // Returns a leaf encoding for a stream of 'type'. An integer stream also
  // stands for the lengths and indices streams of RLE and Dictionary.
  EncodingLayout randomLeaf(const TypePtr& type, bool isLengths) {
    if (!isInteger(type)) {
      return leaf(coin(0.9) ? EncodingType::Trivial : EncodingType::Constant);
    }
    std::vector<EncodingType> leaves = {
        EncodingType::Trivial,
        EncodingType::FixedBitWidth,
        EncodingType::SimdForBitpack,
        EncodingType::BlockBitPacking,
        EncodingType::BlockBitPackingV2,
    };
    if (!isLengths || FLAGS_nimble_fuzzer_varint_lengths) {
      leaves.push_back(EncodingType::Varint);
    }
    auto encoding = pick(leaves);
    if (encoding == EncodingType::BlockBitPacking ||
        encoding == EncodingType::BlockBitPackingV2) {
      static const std::vector<EncodingType> kMetadata = {
          EncodingType::Trivial,
          EncodingType::FixedBitWidth,
          EncodingType::SimdForBitpack,
      };
      return EncodingLayout{
          encoding,
          {},
          CompressionType::Uncompressed,
          {leaf(pick(kMetadata)),
           leaf(pick(kMetadata)),
           leaf(pick(kMetadata))}};
    }
    return leaf(encoding);
  }

  // Returns a Delta layout over leaves for 'type'. The writer chooses the
  // encoding of the is-restatement flags or uses Trivial.
  EncodingLayout deltaLayout(const TypePtr& type) {
    std::optional<EncodingLayout> flags;
    if (coin(0.5)) {
      flags = leaf(EncodingType::Trivial);
    }
    return EncodingLayout{
        EncodingType::Delta,
        {},
        CompressionType::Uncompressed,
        {randomLeaf(type, /*isLengths=*/false),
         randomLeaf(type, /*isLengths=*/false),
         std::move(flags)}};
  }

  // Returns a layout for a column of 'type' with values of 'distribution':
  // none, so that the writer chooses, a leaf, or a Dictionary, RLE or
  // MainlyConstant over leaves. An integer column may also get Delta, and
  // DeltaBlock if its values do not decrease.
  std::optional<EncodingLayout> randomLayout(
      const TypePtr& type,
      Distribution distribution) {
    // Ascending columns are the main use of DeltaBlock and are rare.
    if (isInteger(type) && distribution == Distribution::kAscending &&
        coin(0.4)) {
      return leaf(EncodingType::DeltaBlock);
    }
    const auto choice = randomInt(0, isInteger(type) ? 11 : 9);
    if (choice >= 10) {
      if (choice == 11 &&
          (distribution == Distribution::kAscending ||
           distribution == Distribution::kConstant)) {
        return leaf(EncodingType::DeltaBlock);
      }
      return deltaLayout(type);
    }
    if (choice < 2) {
      return std::nullopt;
    }
    if (choice < 5) {
      return randomLeaf(type, /*isLengths=*/false);
    }
    if (choice < 7) {
      return EncodingLayout{
          EncodingType::Dictionary,
          {},
          CompressionType::Uncompressed,
          {randomLeaf(type, /*isLengths=*/false),
           randomLeaf(INTEGER(), /*isLengths=*/true)}};
    }
    if (choice < 9) {
      return EncodingLayout{
          EncodingType::RLE,
          {},
          CompressionType::Uncompressed,
          {randomLeaf(INTEGER(), /*isLengths=*/true),
           randomLeaf(type, /*isLengths=*/false)}};
    }
    return EncodingLayout{
        EncodingType::MainlyConstant,
        {},
        CompressionType::Uncompressed,
        {std::nullopt, randomLeaf(type, /*isLengths=*/false)}};
  }

  // Returns a value of 'column' for a row, as an int64_t to be cast to the
  // column type. 'state' carries the current value of runs.
  int64_t randomInteger(const ColumnSpec& column, int64_t row, int64_t& state) {
    auto [min, max] = integerRange(column.type);
    switch (column.distribution) {
      case Distribution::kRandom:
        return coin(0.02) ? (coin(0.5) ? min : max) : randomInt(min, max);
      case Distribution::kNarrow: {
        const int64_t typeBits = isInteger(column.type)
            ? static_cast<int64_t>(column.type->cppSizeInBytes() * 8)
            : 64;
        const auto width = std::min<int64_t>(state & 63, typeBits - 2);
        return (state >> 6) + randomInt(0, (1LL << width) - 1);
      }
      case Distribution::kFewDistinct:
      case Distribution::kRuns:
      case Distribution::kMainlyConstant:
      case Distribution::kConstant:
        return 0;
      case Distribution::kAscending:
        return min / 2 + row * 3;
    }
    VELOX_UNREACHABLE();
  }

  // Fills the values and nulls of 'column' for 'numRows' rows.
  void makeValues(ColumnSpec& column, int32_t numRows) {
    column.nulls.resize(numRows);
    for (auto row = 0; row < numRows; ++row) {
      column.nulls[row] = coin(column.nullRatio);
    }
    // A pool of values for the distributions that repeat values.
    std::vector<int64_t> pool;
    auto [min, max] = integerRange(column.type);
    const auto poolSize = column.distribution == Distribution::kFewDistinct
        ? randomInt(1, 50)
        : 1'000;
    pool.reserve(poolSize);
    for (auto i = 0; i < poolSize; ++i) {
      pool.push_back(coin(0.5) ? randomInt(min, max) : randomInt(-100, 100));
    }
    int64_t narrowState = randomInt(0, 40) | (randomInt(-1'000, 1'000) << 6);
    if (column.type->isTinyint() || column.type->isSmallint()) {
      narrowState = randomInt(0, 6);
    }
    const int64_t constant = pool[0];
    int64_t runValue = pick(pool);
    int64_t runLeft = 0;
    std::vector<int64_t> integers(numRows);
    for (auto row = 0; row < numRows; ++row) {
      switch (column.distribution) {
        case Distribution::kFewDistinct:
          integers[row] = pick(pool);
          break;
        case Distribution::kRuns:
          if (runLeft-- <= 0) {
            runValue = pick(pool);
            runLeft = randomInt(1, 300);
          }
          integers[row] = runValue;
          break;
        case Distribution::kMainlyConstant:
          integers[row] = coin(0.95) ? constant : pick(pool);
          break;
        case Distribution::kConstant:
          integers[row] = constant;
          break;
        case Distribution::kRandom:
        case Distribution::kNarrow:
        case Distribution::kAscending:
          integers[row] = randomInteger(column, row, narrowState);
      }
      integers[row] = std::clamp(integers[row], min, max);
    }
    if (isInteger(column.type)) {
      column.integers = std::move(integers);
    } else if (column.type->isVarchar()) {
      // Gives each distinct integer one string, so that the strings repeat
      // like the integers.
      std::map<int64_t, std::string> strings;
      for (auto value : integers) {
        auto it = strings.find(value);
        if (it == strings.end()) {
          std::string string = fmt::format("s{}", value);
          const auto length = randomInt(0, 30);
          for (auto i = 0; i < length; ++i) {
            string.push_back(static_cast<char>('a' + randomInt(0, 25)));
          }
          // Some values are the empty string.
          if (randomInt(0, 19) == 0) {
            string.clear();
          }
          it = strings.emplace(value, std::move(string)).first;
        }
        column.strings.push_back(it->second);
      }
    } else {
      for (auto value : integers) {
        column.doubles.push_back(
            column.distribution == Distribution::kRandom
                ? static_cast<double>(value) / 1e9
                : static_cast<double>(value) / 4);
      }
      if (column.type->isReal()) {
        for (auto& value : column.doubles) {
          value = static_cast<float>(value);
        }
      }
      // NaN is greater than all other values in filters.
      if (coin(0.2)) {
        for (auto& value : column.doubles) {
          if (coin(0.05)) {
            value = std::numeric_limits<double>::quiet_NaN();
          }
        }
      }
    }
  }

  std::vector<TypePtr> scalarTypes() const {
    std::vector<TypePtr> types = {
        TINYINT(), SMALLINT(), INTEGER(), BIGINT(), REAL(), DOUBLE()};
    if (FLAGS_nimble_fuzzer_strings) {
      types.push_back(VARCHAR());
    }
    return types;
  }

  // Returns the type of a field of a struct or the elements of an array at
  // nesting 'depth'. Below depth 2 all are scalars. There are no maps below
  // an array, which the DuckDB test runner does not support.
  TypePtr randomNestedType(int32_t depth, bool allowMap) {
    const auto choice = randomInt(0, 9);
    if (depth >= 2 || choice < 6 || (choice == 9 && !allowMap)) {
      return pick(scalarTypes());
    }
    if (choice < 8) {
      return randomRowType(depth + 1, allowMap);
    }
    if (choice < 9) {
      return ARRAY(randomNestedType(depth + 1, /*allowMap=*/false));
    }
    return MAP(INTEGER(), pick(scalarTypes()));
  }

  TypePtr randomRowType(int32_t depth, bool allowMap) {
    std::vector<std::string> names;
    std::vector<TypePtr> types;
    const auto numFields = randomInt(1, 4);
    for (auto i = 0; i < numFields; ++i) {
      names.push_back(fmt::format("f{}", i));
      types.push_back(randomNestedType(depth, allowMap));
    }
    return ROW(std::move(names), std::move(types));
  }

  // Returns the type of a top level column and sets 'isFlatMap' if it is a
  // map to write as a flat map.
  TypePtr randomColumnType(bool& isFlatMap) {
    isFlatMap = false;
    if (!FLAGS_nimble_fuzzer_nested || coin(0.7)) {
      return pick(scalarTypes());
    }
    switch (randomInt(0, 3)) {
      case 0:
        return randomRowType(1, /*allowMap=*/true);
      case 1:
        return ARRAY(randomNestedType(1, /*allowMap=*/false));
      case 2:
        // The DuckDB test runner supports only maps of scalars.
        return MAP(
            coin(0.5) ? TypePtr(INTEGER()) : TypePtr(VARCHAR()),
            pick(scalarTypes()));
      default:
        isFlatMap = true;
        return MAP(INTEGER(), pick(scalarTypes()));
    }
  }

  // Fills 'column' with 'numRows' rows of its type: values and a layout for a
  // scalar and children for a struct, array or map.
  void makeColumn(ColumnSpec& column, int32_t numRows) {
    column.nullRatio =
        coin(0.5) ? 0 : pick(std::vector<double>{0.01, 0.1, 0.5, 0.99, 1});
    if (column.type->isPrimitiveType()) {
      column.distribution = pick(kDistributions);
      column.layout = randomLayout(column.type, column.distribution);
      makeValues(column, numRows);
      return;
    }
    column.nulls.resize(numRows);
    for (auto row = 0; row < numRows; ++row) {
      column.nulls[row] = coin(column.nullRatio);
    }
    if (column.type->isRow()) {
      const auto& row = column.type->asRow();
      for (auto i = 0; i < row.size(); ++i) {
        auto& child = column.children.emplace_back();
        child.name = fmt::format("{}.{}", column.name, row.nameOf(i));
        child.type = row.childAt(i);
        makeColumn(child, numRows);
      }
      return;
    }
    const auto maxSize = randomInt(0, column.type->isArray() ? 5 : 8);
    if (column.type->isMap()) {
      // Keys of a map are distinct in a row.
      std::set<int32_t> keys;
      const auto numKeys = randomInt(1, 8);
      while (keys.size() < numKeys) {
        keys.insert(static_cast<int32_t>(randomInt(0, 100)));
      }
      column.keyPool.assign(keys.begin(), keys.end());
    }
    column.offsets.push_back(0);
    for (auto row = 0; row < numRows; ++row) {
      auto size =
          static_cast<int32_t>(column.nulls[row] ? 0 : randomInt(0, maxSize));
      if (column.type->isMap()) {
        size = std::min(size, static_cast<int32_t>(column.keyPool.size()));
      }
      column.offsets.push_back(column.offsets.back() + size);
    }
    const int32_t numElements = column.offsets.back();
    if (column.type->isArray()) {
      auto& elements = column.children.emplace_back();
      elements.name = column.name + "[]";
      elements.type = column.type->childAt(0);
      makeColumn(elements, numElements);
      return;
    }
    auto& keys = column.children.emplace_back();
    keys.name = column.name + "[key]";
    keys.type = column.type->childAt(0);
    keys.distribution = Distribution::kRandom;
    keys.layout = randomLayout(keys.type, keys.distribution);
    keys.nulls.resize(numElements, false);
    std::vector<int32_t> shuffled = column.keyPool;
    for (auto row = 0; row < numRows; ++row) {
      std::shuffle(shuffled.begin(), shuffled.end(), rng_);
      for (auto i = column.offsets[row]; i < column.offsets[row + 1]; ++i) {
        const auto key = shuffled[i - column.offsets[row]];
        if (keys.type->isVarchar()) {
          keys.strings.push_back(fmt::format("k{}", key));
        } else {
          keys.integers.push_back(key);
        }
      }
    }
    auto& values = column.children.emplace_back();
    values.name = column.name + "[value]";
    values.type = column.type->childAt(1);
    makeColumn(values, numElements);
  }

  // Adds the scalars and structs of 'column' that may have a filter: those
  // that are not inside an array or map.
  static void addFilterTargets(
      const ColumnSpec& column,
      std::vector<const ColumnSpec*>& targets) {
    if (column.type->isPrimitiveType()) {
      targets.push_back(&column);
    } else if (column.type->isRow()) {
      targets.push_back(&column);
      for (const auto& child : column.children) {
        addFilterTargets(child, targets);
      }
    }
  }

  FileSpec randomFile() {
    FileSpec file;
    const auto numChunks = randomInt(1, 8);
    for (auto i = 0; i < numChunks; ++i) {
      file.chunkSizes.push_back(
          static_cast<int32_t>(
              coin(0.2) ? randomInt(1, 50) : randomInt(100, 6'000)));
    }
    const int32_t numRows =
        std::accumulate(file.chunkSizes.begin(), file.chunkSizes.end(), 0);
    file.chunksPerStripe = static_cast<int32_t>(randomInt(1, 4));
    file.compression =
        coin(0.2) ? CompressionType::Zstd : CompressionType::Uncompressed;
    file.rowsPerTb = 1'024 * (1 << randomInt(0, 2));
    file.batchRows = file.rowsPerTb * static_cast<int32_t>(randomInt(1, 10));

    const auto numColumns = randomInt(1, 8);
    for (auto i = 0; i < numColumns; ++i) {
      auto& column = file.columns.emplace_back();
      column.name = fmt::format("c{}", i);
      column.type = randomColumnType(column.isFlatMap);
      makeColumn(column, numRows);
      if (column.isFlatMap) {
        // Reads some keys of the map, sometimes one that is not in the file.
        for (auto key : column.keyPool) {
          if (coin(0.6)) {
            column.selectedKeys.push_back(key);
          }
        }
        if (column.selectedKeys.empty() || coin(0.1)) {
          column.selectedKeys.push_back(1'000);
        }
        std::shuffle(
            column.selectedKeys.begin(), column.selectedKeys.end(), rng_);
      }
    }

    for (const auto& column : file.columns) {
      if (file.projection.empty() || coin(0.7)) {
        file.projection.push_back(column.name);
      }
    }
    std::vector<const ColumnSpec*> targets;
    for (const auto& column : file.columns) {
      addFilterTargets(column, targets);
    }
    std::vector<const ColumnSpec*> structs;
    std::copy_if(
        targets.begin(),
        targets.end(),
        std::back_inserter(structs),
        [](const auto* target) { return target->type->isRow(); });
    const auto numFilters = targets.empty() ? 0 : randomInt(0, 3);
    for (auto i = 0; i < numFilters; ++i) {
      // Structs are a small part of the targets. They get a third of the
      // filters when there are any.
      const auto& column =
          !structs.empty() && coin(0.33) ? *pick(structs) : *pick(targets);
      if (std::any_of(
              file.scanFilters.begin(),
              file.scanFilters.end(),
              [&](const auto& filter) {
                return filter.first == column.name;
              })) {
        continue;
      }
      if (column.type->isRow()) {
        const bool isNull = coin(0.5);
        file.scanFilters.emplace_back(
            column.name,
            isNull ? common::FilterPtr(std::make_shared<common::IsNull>())
                   : common::FilterPtr(std::make_shared<common::IsNotNull>()));
        file.filters.push_back(
            fmt::format("{} is {}null", column.name, isNull ? "" : "not "));
        ++file.numStructNullFilters;
        continue;
      }
      auto [filter, sql] = randomFilter(column);
      if (filter == nullptr) {
        continue;
      }
      if (column.layout.has_value()) {
        const auto encoding = column.layout->encodingType();
        file.numRunFilters += encoding == EncodingType::RLE;
        file.numDeltaFilters += encoding == EncodingType::Delta ||
            encoding == EncodingType::DeltaBlock;
      }
      file.scanFilters.emplace_back(column.name, std::move(filter));
      file.filters.push_back(std::move(sql));
    }
    return file;
  }

  // Returns the SQL text of a value of row 'row' of 'column'.
  static std::string literal(const ColumnSpec& column, int32_t row) {
    if (isInteger(column.type)) {
      return fmt::format("{}", column.integers[row]);
    }
    if (column.type->isVarchar()) {
      return fmt::format("'{}'", column.strings[row]);
    }
    if (column.type->isReal()) {
      return fmt::format("CAST({} AS REAL)", column.doubles[row]);
    }
    return fmt::format("{}", column.doubles[row]);
  }

  // Returns a range filter on 'column' with the bounds at rows 'lower' and
  // 'upper'. A row of -1 leaves that side unbounded.
  static common::FilterPtr makeRange(
      const ColumnSpec& column,
      int32_t lower,
      bool lowerExclusive,
      int32_t upper,
      bool upperExclusive,
      bool nullAllowed) {
    if (isInteger(column.type)) {
      int64_t low = lower < 0 ? INT64_MIN : column.integers[lower];
      int64_t high = upper < 0 ? INT64_MAX : column.integers[upper];
      if (lowerExclusive) {
        ++low;
      }
      if (upperExclusive) {
        --high;
      }
      return std::make_shared<common::BigintRange>(low, high, nullAllowed);
    }
    if (column.type->isVarchar()) {
      return std::make_shared<common::BytesRange>(
          lower < 0 ? std::string() : std::string(column.strings[lower]),
          lower < 0,
          lowerExclusive,
          upper < 0 ? std::string() : std::string(column.strings[upper]),
          upper < 0,
          upperExclusive,
          nullAllowed);
    }
    const double low = lower < 0 ? 0 : column.doubles[lower];
    const double high = upper < 0 ? 0 : column.doubles[upper];
    if (column.type->isReal()) {
      return std::make_shared<common::FloatRange>(
          static_cast<float>(low),
          lower < 0,
          lowerExclusive,
          static_cast<float>(high),
          upper < 0,
          upperExclusive,
          nullAllowed);
    }
    return std::make_shared<common::DoubleRange>(
        low,
        lower < 0,
        lowerExclusive,
        high,
        upper < 0,
        upperExclusive,
        nullAllowed);
  }

  // Returns true if the value at row 'left' of 'column' is less than or equal
  // to the value at row 'right'.
  static bool
  lessOrEqual(const ColumnSpec& column, int32_t left, int32_t right) {
    if (isInteger(column.type)) {
      return column.integers[left] <= column.integers[right];
    }
    if (column.type->isVarchar()) {
      return column.strings[left] <= column.strings[right];
    }
    return column.doubles[left] <= column.doubles[right];
  }

  // Returns an IN filter on an integer or VARCHAR 'column' with the values at
  // 'rows', or a NOT IN filter if 'negated' is true.
  static common::FilterPtr makeIn(
      const ColumnSpec& column,
      const std::vector<int32_t>& rows,
      bool negated,
      bool nullAllowed) {
    if (column.type->isVarchar()) {
      std::vector<std::string> strings;
      strings.reserve(rows.size());
      for (auto row : rows) {
        strings.push_back(column.strings[row]);
      }
      if (negated) {
        return std::make_shared<common::NegatedBytesValues>(
            strings, nullAllowed);
      }
      return std::make_shared<common::BytesValues>(strings, nullAllowed);
    }
    std::vector<int64_t> integers;
    integers.reserve(rows.size());
    for (auto row : rows) {
      integers.push_back(column.integers[row]);
    }
    std::sort(integers.begin(), integers.end());
    integers.erase(
        std::unique(integers.begin(), integers.end()), integers.end());
    // Makes a bitmask for a small range and a hash table otherwise. One value
    // or a run of consecutive values is a range.
    return negated ? common::createNegatedBigintValues(integers, nullAllowed)
                   : common::createBigintValues(integers, nullAllowed);
  }

  // Returns true if row 'row' of a REAL or DOUBLE 'column' is NaN.
  static bool isNan(const ColumnSpec& column, int32_t row) {
    return !column.doubles.empty() && std::isnan(column.doubles[row]);
  }

  // Returns a filter on 'column' with constants taken from its values and the
  // same filter in SQL.
  std::pair<common::FilterPtr, std::string> randomFilter(
      const ColumnSpec& column) {
    const auto numRows = static_cast<int32_t>(column.nulls.size());
    const auto& name = column.name;
    const auto choice = randomInt(0, 9);
    if (choice == 0) {
      return {
          std::make_shared<common::IsNull>(), fmt::format("{} is null", name)};
    }
    if (choice == 1) {
      return {
          std::make_shared<common::IsNotNull>(),
          fmt::format("{} is not null", name)};
    }
    const bool nullAllowed = coin(0.2);
    auto withNulls = [&](std::string sql) {
      return nullAllowed ? fmt::format("({} OR {} is null)", sql, name) : sql;
    };
    const auto row = static_cast<int32_t>(randomInt(0, numRows - 1));
    const auto value = literal(column, row);
    // A bound of a filter is not NaN. The filter is skipped. Rows for other
    // bounds below are checked the same way.
    if (isNan(column, row)) {
      return {nullptr, ""};
    }
    switch (choice) {
      case 2:
        return {
            makeRange(column, -1, false, row, true, nullAllowed),
            withNulls(fmt::format("{} < {}", name, value))};
      case 3:
        return {
            makeRange(column, row, false, -1, false, nullAllowed),
            withNulls(fmt::format("{} >= {}", name, value))};
      case 4:
        return {
            makeRange(column, row, false, row, false, nullAllowed),
            withNulls(fmt::format("{} = {}", name, value))};
      case 5:
      case 6: {
        if (!isInteger(column.type) && !column.type->isVarchar()) {
          return {
              makeRange(column, row, true, -1, false, nullAllowed),
              withNulls(fmt::format("{} > {}", name, value))};
        }
        const bool negated = choice == 6;
        // Lists of different sizes from values of different spread get a
        // bitmap or a hash table.
        std::vector<int32_t> rows = {row};
        const auto numValues = randomInt(1, 20);
        for (auto i = 0; i < numValues; ++i) {
          rows.push_back(static_cast<int32_t>(randomInt(0, numRows - 1)));
        }
        std::vector<std::string> literals;
        literals.reserve(rows.size());
        for (auto valueRow : rows) {
          literals.push_back(literal(column, valueRow));
        }
        return {
            makeIn(column, rows, negated, nullAllowed),
            withNulls(
                fmt::format(
                    "{} {} ({})",
                    name,
                    negated ? "not in" : "in",
                    fmt::join(literals, ", ")))};
      }
      case 7: {
        if (column.type->isVarchar()) {
          int32_t low = row;
          auto high = static_cast<int32_t>(randomInt(0, numRows - 1));
          if (!lessOrEqual(column, low, high)) {
            std::swap(low, high);
          }
          return {
              std::make_shared<common::NegatedBytesRange>(
                  column.strings[low],
                  false,
                  false,
                  column.strings[high],
                  false,
                  false,
                  nullAllowed),
              withNulls(
                  fmt::format(
                      "not ({} between {} and {})",
                      name,
                      literal(column, low),
                      literal(column, high)))};
        }
        if (!isInteger(column.type)) {
          return {
              makeRange(column, row, false, row, false, nullAllowed),
              withNulls(fmt::format("{} = {}", name, value))};
        }
        int64_t low = column.integers[row];
        int64_t high = column.integers[randomInt(0, numRows - 1)];
        if (low > high) {
          std::swap(low, high);
        }
        return {
            std::make_shared<common::NegatedBigintRange>(
                low, high, nullAllowed),
            withNulls(
                fmt::format("not ({} between {} and {})", name, low, high))};
      }
      default: {
        int32_t low = row;
        auto high = static_cast<int32_t>(randomInt(0, numRows - 1));
        if (isNan(column, high)) {
          return {nullptr, ""};
        }
        if (!lessOrEqual(column, low, high)) {
          std::swap(low, high);
        }
        return {
            makeRange(column, low, false, high, false, nullAllowed),
            withNulls(
                fmt::format(
                    "{} between {} and {}",
                    name,
                    literal(column, low),
                    literal(column, high)))};
      }
    }
  }

  template <typename T>
  VectorPtr
  makeChunkColumn(const ColumnSpec& column, int32_t first, int32_t size) {
    return makeFlatVector<T>(
        size,
        [&](auto row) {
          if constexpr (std::is_same_v<T, StringView>) {
            return StringView(column.strings[first + row]);
          } else if constexpr (std::is_floating_point_v<T>) {
            return static_cast<T>(column.doubles[first + row]);
          } else {
            return static_cast<T>(column.integers[first + row]);
          }
        },
        [&](auto row) { return column.nulls[first + row]; });
  }

  // Returns rows [first, first + size) of a scalar 'column'.
  VectorPtr
  makeScalarVector(const ColumnSpec& column, int32_t first, int32_t size) {
    switch (column.type->kind()) { // NOLINT(clang-diagnostic-switch-enum)
      case TypeKind::TINYINT:
        return makeChunkColumn<int8_t>(column, first, size);
      case TypeKind::SMALLINT:
        return makeChunkColumn<int16_t>(column, first, size);
      case TypeKind::INTEGER:
        return makeChunkColumn<int32_t>(column, first, size);
      case TypeKind::BIGINT:
        return makeChunkColumn<int64_t>(column, first, size);
      case TypeKind::REAL:
        return makeChunkColumn<float>(column, first, size);
      case TypeKind::DOUBLE:
        return makeChunkColumn<double>(column, first, size);
      case TypeKind::VARCHAR:
        return makeChunkColumn<StringView>(column, first, size);
      default:
        VELOX_UNREACHABLE();
    }
  }

  // Returns rows [first, first + size) of 'column'. If 'forDuckDb', a flat
  // map is a struct with a field k<key> per key of its 'keyPool', which is
  // null in the rows without the key.
  VectorPtr makeVector(
      const ColumnSpec& column,
      int32_t first,
      int32_t size,
      bool forDuckDb) {
    if (column.type->isPrimitiveType()) {
      return makeScalarVector(column, first, size);
    }
    auto isNullAt = [&](vector_size_t row) {
      return column.nulls[first + row];
    };
    if (column.type->isRow()) {
      std::vector<VectorPtr> fields;
      fields.reserve(column.children.size());
      for (const auto& child : column.children) {
        fields.push_back(makeVector(child, first, size, forDuckDb));
      }
      return makeRowVector(column.type->asRow().names(), fields, isNullAt);
    }
    if (size == 0) {
      // VectorMaker cannot make an empty array or map.
      return BaseVector::create(column.type, 0, pool_.get());
    }
    const int32_t firstElement = column.offsets[first];
    const int32_t numElements = column.offsets[first + size] - firstElement;
    std::vector<vector_size_t> offsets;
    std::vector<vector_size_t> nulls;
    for (auto row = 0; row < size; ++row) {
      offsets.push_back(column.offsets[first + row] - firstElement);
      if (column.nulls[first + row]) {
        nulls.push_back(row);
      }
    }
    if (column.type->isArray()) {
      return makeArrayVector(
          offsets,
          makeVector(column.children[0], firstElement, numElements, forDuckDb),
          nulls);
    }
    auto values =
        makeVector(column.children[1], firstElement, numElements, forDuckDb);
    if (!forDuckDb || !column.isFlatMap) {
      return makeMapVector(
          offsets,
          makeVector(column.children[0], firstElement, numElements, forDuckDb),
          values,
          nulls);
    }
    const auto& keys = column.children[0].integers;
    std::vector<std::string> names;
    std::vector<VectorPtr> fields;
    for (auto key : column.keyPool) {
      // DuckDB does not quote the field names of its table.
      names.push_back(fmt::format("k{}", key));
      auto field = BaseVector::create(values->type(), size, pool_.get());
      for (auto row = 0; row < size; ++row) {
        field->setNull(row, true);
        for (auto i = column.offsets[first + row];
             i < column.offsets[first + row + 1];
             ++i) {
          if (keys[i] == key) {
            field->copy(values.get(), row, i - firstElement, 1);
          }
        }
      }
      fields.push_back(std::move(field));
    }
    return makeRowVector(names, fields, isNullAt);
  }

  // Returns the chunks of 'file'. If 'forDuckDb', flat maps are structs. See
  // makeVector().
  std::vector<RowVectorPtr> makeChunks(const FileSpec& file, bool forDuckDb) {
    std::vector<std::string> names;
    names.reserve(file.columns.size());
    for (const auto& column : file.columns) {
      names.push_back(column.name);
    }
    std::vector<RowVectorPtr> chunks;
    int32_t first = 0;
    for (auto size : file.chunkSizes) {
      std::vector<VectorPtr> children;
      children.reserve(file.columns.size());
      for (const auto& column : file.columns) {
        children.push_back(makeVector(column, first, size, forDuckDb));
      }
      chunks.push_back(makeRowVector(names, children));
      first += size;
    }
    return chunks;
  }

  // Returns the layout tree of 'column'. Scalars have their layout and the
  // writer chooses the encodings of lengths and nulls.
  static EncodingLayoutTree layoutTree(
      const ColumnSpec& column,
      CompressionType compression) {
    if (column.type->isPrimitiveType()) {
      if (!column.layout.has_value()) {
        return EncodingLayoutTree{Kind::Scalar, {}, ""};
      }
      return EncodingLayoutTree{
          Kind::Scalar,
          {{EncodingLayoutTree::StreamIdentifiers::Scalar::ScalarStream,
            withCompression(*column.layout, compression)}},
          ""};
    }
    if (column.isFlatMap) {
      return EncodingLayoutTree{Kind::FlatMap, {}, ""};
    }
    std::vector<EncodingLayoutTree> children;
    children.reserve(column.children.size());
    for (const auto& child : column.children) {
      children.push_back(layoutTree(child, compression));
    }
    const auto kind = column.type->isRow() ? Kind::Row
        : column.type->isArray()           ? Kind::Array
                                           : Kind::Map;
    return EncodingLayoutTree{kind, {}, "", std::move(children)};
  }

  // Writes 'chunks' as one chunk each, 'file.chunksPerStripe' chunks per
  // stripe.
  std::shared_ptr<connector::ConnectorSplit> writeFile(
      const FileSpec& file,
      const std::vector<RowVectorPtr>& chunks) {
    std::optional<nimble::CompressionOptions> compression;
    if (file.compression != CompressionType::Uncompressed) {
      compression = nimble::CompressionOptions{
          .compressionAcceptRatio = 100,
          .compressionType = file.compression,
          .zstdMinCompressionSize = 0,
          .internalMinCompressionSize = 0,
          .openzlMinCompressionSize = 0};
    }
    std::vector<EncodingLayoutTree> columns;
    columns.reserve(file.columns.size());
    for (const auto& column : file.columns) {
      columns.push_back(layoutTree(column, file.compression));
    }
    nimble::WriterOptions options{
        .encodingLayoutTree =
            EncodingLayoutTree{Kind::Row, {}, "", std::move(columns)},
        .compressionOptions = compression.value_or(
            nimble::CompressionOptions{
                .compressionAcceptRatio = 0,
                .compressionType = CompressionType::Uncompressed}),
        .minStreamChunkRawSize = 0,
        .encodingSelectionPolicyCreator =
            [factory = gpuEncodingsPolicyFactory(compression)](
                nimble::DataType type) { return factory.createPolicy(type); },
        .flushPolicyFactory =
            []() {
              return std::make_unique<nimble::LambdaFlushPolicy>(
                  [](const auto&) { return false; },
                  [](const auto&) { return true; });
            },
    };
    for (const auto& column : file.columns) {
      if (column.isFlatMap) {
        options.flatMapColumns[column.name] = {};
      }
    }
    auto path = common::testutil::TempFilePath::create();
    nimble::Writer writer(
        chunks[0]->type(),
        std::make_unique<LocalWriteFile>(path->getPath(), false, false),
        *rootPool_,
        std::move(options));
    for (auto i = 0; i < chunks.size(); ++i) {
      writer.write(chunks[i]);
      if ((i + 1) % file.chunksPerStripe == 0) {
        writer.flush();
      }
    }
    writer.close();
    files_.push_back(path);
    return connector::hive::HiveConnectorSplitBuilder(path->getPath())
        .connectorId(kHiveConnectorId)
        .fileFormat(dwio::common::FileFormat::NIMBLE)
        .build();
  }

  // Returns the type the scan reads 'column' as. A flat map is a struct of
  // its selected keys.
  static TypePtr scanType(const ColumnSpec& column) {
    if (!column.isFlatMap) {
      return column.type;
    }
    std::vector<std::string> names;
    names.reserve(column.selectedKeys.size());
    for (auto key : column.selectedKeys) {
      names.push_back(std::to_string(key));
    }
    return ROW(std::move(names), column.type->childAt(1));
  }

  // An output column of the plan: its expression over the scan, the same in
  // DuckDB SQL, and its type.
  struct Projection {
    std::string expr;
    std::string sql;
    TypePtr type;
  };

  // Adds the output columns of 'column', whose expression is 'expr' and SQL
  // 'sql'. The scan does not return whole structs, so a struct is its fields
  // and a flat map the fields of its selected keys. DuckDB has a flat map as a
  // struct of all its keys. See makeVector().
  static void addProjections(
      const ColumnSpec& column,
      const std::string& expr,
      const std::string& sql,
      std::vector<Projection>& projections) {
    const std::string parent = expr.find('.') == std::string::npos
        ? std::string(expr)
        : fmt::format("({})", expr);
    if (column.isFlatMap) {
      const auto& valueType = column.type->childAt(1);
      for (auto key : column.selectedKeys) {
        const bool inFile =
            std::find(column.keyPool.begin(), column.keyPool.end(), key) !=
            column.keyPool.end();
        projections.push_back(
            {fmt::format("{}.\"{}\"", parent, key),
             inFile ? fmt::format("{}.k{}", sql, key)
                    : fmt::format("CAST(NULL AS {})", valueType->toString()),
             valueType});
      }
    } else if (column.type->isRow()) {
      const auto& row = column.type->asRow();
      for (auto i = 0; i < row.size(); ++i) {
        addProjections(
            column.children[i],
            fmt::format("{}.{}", parent, row.nameOf(i)),
            fmt::format("{}.{}", sql, row.nameOf(i)),
            projections);
      }
    } else {
      projections.push_back({expr, sql, column.type});
    }
  }

  static void
  describeColumn(const ColumnSpec& column, int32_t indent, std::string& out) {
    if (column.type->isPrimitiveType()) {
      out += fmt::format(
          "{:{}}{} {} {} nulls {} layout {}\n",
          "",
          indent,
          column.name,
          column.type->toString(),
          distributionName(column.distribution),
          column.nullRatio,
          layoutName(column.layout));
      return;
    }
    out += fmt::format(
        "{:{}}{} {} nulls {}{}\n",
        "",
        indent,
        column.name,
        column.type->toString(),
        column.nullRatio,
        column.isFlatMap ? fmt::format(
                               " flat map, keys {}, reads keys {}",
                               fmt::join(column.keyPool, " "),
                               fmt::join(column.selectedKeys, " "))
                         : "");
    for (const auto& child : column.children) {
      describeColumn(child, indent + 2, out);
    }
  }

  static std::string describe(const FileSpec& file) {
    std::string out = fmt::format(
        "  chunks {} ({} per stripe), compression {}, batch rows {}, rows per TB {}\n",
        fmt::join(file.chunkSizes, " "),
        file.chunksPerStripe,
        nimble::toString(file.compression),
        file.batchRows,
        file.rowsPerTb);
    for (const auto& column : file.columns) {
      describeColumn(column, 2, out);
    }
    out += fmt::format(
        "  SELECT {} FROM tmp{}{}\n",
        fmt::join(file.projection, ", "),
        file.filters.empty() ? "" : " WHERE ",
        fmt::join(file.filters, " AND "));
    return out;
  }

  // Describes the rows that only DuckDB returns and the rows that only the
  // scan returns, at most 5 of each.
  static std::string differences(
      const MaterializedRowMultiset& expected,
      const RowVectorPtr& actual,
      const RowTypePtr& type) {
    MaterializedRowMultiset actualRows;
    for (auto row = 0; row < actual->size(); ++row) {
      MaterializedRow values;
      for (auto column = 0; column < actual->childrenSize(); ++column) {
        values.push_back(actual->childAt(column)->variantAt(row));
      }
      actualRows.insert(std::move(values));
    }
    std::vector<MaterializedRow> missing;
    std::set_difference(
        expected.begin(),
        expected.end(),
        actualRows.begin(),
        actualRows.end(),
        std::back_inserter(missing));
    std::vector<MaterializedRow> extra;
    std::set_difference(
        actualRows.begin(),
        actualRows.end(),
        expected.begin(),
        expected.end(),
        std::back_inserter(extra));
    auto print = [&](const MaterializedRow& row) {
      std::vector<std::string> values;
      values.reserve(row.size());
      for (auto i = 0; i < row.size(); ++i) {
        values.push_back(row[i].toJson(type->childAt(i)));
      }
      return fmt::format("({})", fmt::join(values, ", "));
    };
    std::string out = fmt::format(
        "  expected {} rows, got {}: {} missing, {} extra\n",
        expected.size(),
        actual->size(),
        missing.size(),
        extra.size());
    for (auto i = 0; i < std::min<size_t>(5, missing.size()); ++i) {
      out += "    missing " + print(missing[i]) + "\n";
    }
    for (auto i = 0; i < std::min<size_t>(5, extra.size()); ++i) {
      out += "    extra " + print(extra[i]) + "\n";
    }
    return out;
  }

  // Counts the failure of 'kind' by its message and returns its report.
  std::string failure(
      int64_t seed,
      std::string_view kind,
      const std::exception& error,
      const std::string& description) {
    const auto* veloxError = dynamic_cast<const VeloxException*>(&error);
    const std::string message = veloxError != nullptr
        ? std::string(veloxError->message())
        : std::string(error.what());
    ++failures_[fmt::format("{}: {}", kind, message.substr(0, 160))];
    return fmt::format(
        "Seed {}: {}: {}\n{}", seed, kind, error.what(), description);
  }

  // Counts the encoding of the layout of 'column' and its descendants. A
  // missing layout counts as "writer".
  void countLayouts(const ColumnSpec& column) {
    if (column.type->isPrimitiveType()) {
      ++layoutCounts_
          [column.layout.has_value()
               ? std::string(nimble::toString(column.layout->encodingType()))
               : "writer"];
    }
    for (const auto& child : column.children) {
      countLayouts(child);
    }
  }

  // Runs one iteration. Returns an empty string on success, else the failure
  // with the description of the file.
  std::string runIteration(int64_t seed) {
    rng_.seed(seed);
    auto file = randomFile();
    numStructNullFilters_ += file.numStructNullFilters;
    numRunFilters_ += file.numRunFilters;
    numDeltaFilters_ += file.numDeltaFilters;
    for (const auto& column : file.columns) {
      countLayouts(column);
    }
    const auto description = describe(file);
    if (FLAGS_nimble_fuzzer_verbose) {
      std::cout << "Seed " << seed << ":\n" << description << std::flush;
    }
    auto chunks = makeChunks(file, /*forDuckDb=*/false);
    std::shared_ptr<connector::ConnectorSplit> split;
    try {
      split = writeFile(file, chunks);
    } catch (const std::exception& e) {
      // The writer rejects some layouts for the data, e.g. Constant for
      // varying values. These are not reader failures.
      ++numWriterRejects_;
      ++writerRejects_[std::string(e.what()).substr(0, 200)];
      return "";
    }
    try {
      createDuckDbTable(makeChunks(file, /*forDuckDb=*/true));
    } catch (const std::exception& e) {
      ++numDuckDbErrors_;
      return failure(seed, "DuckDB error", e, description);
    }
    FLAGS_wave_max_reader_batch_rows = file.batchRows;
    FLAGS_wave_reader_rows_per_tb = file.rowsPerTb;

    std::vector<TypePtr> scanTypes;
    std::vector<Projection> projections;
    for (const auto& name : file.projection) {
      for (const auto& column : file.columns) {
        if (column.name == name) {
          scanTypes.push_back(scanType(column));
          addProjections(column, column.name, column.name, projections);
        }
      }
    }
    auto dataType = asRowType(chunks[0]->type());
    auto scanOutputType =
        ROW(std::vector<std::string>(file.projection), std::move(scanTypes));
    std::vector<std::string> exprs;
    std::vector<std::string> names;
    std::vector<std::string> selects;
    std::vector<TypePtr> types;
    for (auto i = 0; i < projections.size(); ++i) {
      names.push_back(fmt::format("p{}", i));
      exprs.push_back(fmt::format("{} AS {}", projections[i].expr, names[i]));
      selects.push_back(projections[i].sql);
      types.push_back(projections[i].type);
    }
    auto outputType = ROW(std::move(names), std::move(types));
    PushdownConfig pushdown;
    for (const auto& [name, filter] : file.scanFilters) {
      pushdown.subfieldFiltersMap[common::Subfield(name)] = filter;
    }
    core::PlanNodePtr plan;
    try {
      plan = PlanBuilder(pool_.get())
                 .tableScanWithPushDown(scanOutputType, pushdown, dataType)
                 .project(exprs)
                 .planNode();
    } catch (const std::exception& e) {
      ++numPlanErrors_;
      return failure(seed, "plan error", e, description);
    }
    const auto sql = fmt::format(
        "SELECT {} FROM tmp{}{}",
        fmt::join(selects, ", "),
        file.filters.empty() ? "" : " WHERE ",
        fmt::join(file.filters, " AND "));
    RowVectorPtr actual;
    try {
      actual = AssertQueryBuilder(plan).split(split).copyResults(pool_.get());
    } catch (const std::exception& e) {
      ++numReadErrors_;
      return failure(seed, "read error", e, description);
    }
    MaterializedRowMultiset expected;
    try {
      expected = duckDbQueryRunner_.execute(sql, outputType);
    } catch (const std::exception& e) {
      ++numDuckDbErrors_;
      return failure(seed, "DuckDB error", e, description);
    }
    if (!assertEqualResults(expected, outputType, {actual})) {
      ++numMismatches_;
      ++failures_["wrong result"];
      return fmt::format(
          "Seed {}: wrong result\n{}{}",
          seed,
          description,
          differences(expected, actual, outputType));
    }
    return "";
  }

  static inline const std::vector<Distribution> kDistributions = {
      Distribution::kRandom,
      Distribution::kNarrow,
      Distribution::kFewDistinct,
      Distribution::kRuns,
      Distribution::kMainlyConstant,
      Distribution::kConstant,
      Distribution::kAscending,
  };

  std::mt19937_64 rng_;
  std::vector<std::shared_ptr<common::testutil::TempFilePath>> files_;
  int32_t numWriterRejects_{0};
  // Number of writer rejects by error message.
  std::map<std::string, int32_t> writerRejects_;
  // Number of failures by kind and error message.
  std::map<std::string, int32_t> failures_;
  int32_t numPlanErrors_{0};
  int32_t numReadErrors_{0};
  int32_t numMismatches_{0};
  // Failures of DuckDB to load the data or run the query, which are test
  // harness limitations, not reader failures.
  int32_t numDuckDbErrors_{0};
  int32_t numStructNullFilters_{0};
  int32_t numRunFilters_{0};
  int32_t numDeltaFilters_{0};
  // Number of scalar columns and fields by the encoding of their layout.
  std::map<std::string, int32_t> layoutCounts_;
};

TEST_F(NimbleFuzzerTest, fuzz) {
  const int64_t firstSeed = FLAGS_nimble_fuzzer_seed != 0
      ? FLAGS_nimble_fuzzer_seed
      : std::random_device()();
  for (auto i = 0; i < FLAGS_nimble_fuzzer_iterations; ++i) {
    const auto seed = firstSeed + i;
    auto failure = runIteration(seed);
    if (!failure.empty()) {
      ADD_FAILURE() << failure;
      if (!FLAGS_nimble_fuzzer_keep_dir.empty()) {
        std::filesystem::copy_file(
            files_.back()->getPath(),
            fmt::format(
                "{}/nimble_fuzzer_{}.nimble",
                FLAGS_nimble_fuzzer_keep_dir,
                seed),
            std::filesystem::copy_options::overwrite_existing);
      }
    }
  }
  std::cout << fmt::format(
                   "Nimble fuzzer: {} iterations from seed {}, {} writer "
                   "rejects, {} plan errors, {} read errors, {} wrong results, "
                   "{} DuckDB errors, {} struct null filters, {} run "
                   "filters, {} delta filters",
                   FLAGS_nimble_fuzzer_iterations,
                   firstSeed,
                   numWriterRejects_,
                   numPlanErrors_,
                   numReadErrors_,
                   numMismatches_,
                   numDuckDbErrors_,
                   numStructNullFilters_,
                   numRunFilters_,
                   numDeltaFilters_)
            << std::endl;
  for (const auto& [encoding, count] : layoutCounts_) {
    std::cout << "  layout " << encoding << " x" << count << std::endl;
  }
  for (const auto& [message, count] : failures_) {
    std::cout << "  failure x" << count << ": " << message << std::endl;
  }
  for (const auto& [message, count] : writerRejects_) {
    std::cout << "  writer reject x" << count << ": " << message << std::endl;
  }
}

} // namespace
