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

#include "velox/experimental/wave/exec/tests/TrainingDataGenerator.h"

#include <fmt/format.h>
#include <folly/FileUtil.h>
#include <folly/json.h>
#include <atomic>
#include <cmath>
#include <filesystem>
#include <functional>
#include <random>
#include <set>
#include <thread>

#include "velox/common/file/File.h"
#include "velox/dwio/nimble/encodings/selection/EncodingSelectionPolicy.h"
#include "velox/dwio/nimble/writer/FlushPolicy.h"
#include "velox/dwio/nimble/writer/Writer.h"
#include "velox/vector/ComplexVector.h"
#include "velox/vector/FlatVector.h"

namespace facebook::velox::wave::test {
namespace {

using facebook::nimble::CompressionType;
using facebook::nimble::EncodingType;

// Mixes 'x' into a well distributed 64-bit value.
uint64_t mix64(uint64_t x) {
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdULL;
  x ^= x >> 33;
  x *= 0xc4ceb9fe1a85ec53ULL;
  x ^= x >> 33;
  return x;
}

double logUniform(std::mt19937_64& rng, LogRange range) {
  if (range.min >= range.max) {
    return range.min;
  }
  const double u = std::uniform_real_distribution<double>(0, 1)(rng);
  return std::exp(
      std::log(range.min) + u * (std::log(range.max) - std::log(range.min)));
}

// Returns a rank in [0, size) with a skew like Zipf with exponent 1: rank r is
// about 1 / (r + 1) as likely as rank 0.
int64_t skewedRank(std::mt19937_64& rng, int64_t size) {
  const double u = std::uniform_real_distribution<double>(0, 1)(rng);
  const auto rank = static_cast<int64_t>(std::exp(
                        u * std::log(static_cast<double>(size) + 1.0))) -
      1;
  return std::min<int64_t>(rank, size - 1);
}

bool isList(ColumnKind kind) {
  return kind == ColumnKind::kIdList || kind == ColumnKind::kIdScoreList ||
      kind == ColumnKind::kFloatList;
}

// Per-column parameters, drawn once per data set.
struct ColumnParams {
  double coverage;
  int64_t cardinality;
  double meanLength;
  int64_t vocabulary;
  uint64_t salt;
};

// Draws the parameters of the columns of 'group'. Draws as many random
// numbers in the same order for each kind as the generator did before groups,
// so that the default config writes the same data.
std::vector<ColumnParams> groupParams(
    const ColumnGroup& group,
    std::mt19937_64& rng) {
  std::vector<ColumnParams> params(group.count);
  for (auto& param : params) {
    param.coverage = std::min(1.0, logUniform(rng, group.coverage));
    if (isList(group.kind)) {
      param.meanLength = logUniform(rng, group.meanLength);
      param.vocabulary =
          std::max<int64_t>(1, std::llround(logUniform(rng, group.vocabulary)));
    }
    param.cardinality =
        std::max<int64_t>(1, std::llround(logUniform(rng, group.cardinality)));
    param.salt = rng();
  }
  return params;
}

// Parameters of the columns of each group. Same for every file.
std::vector<std::vector<ColumnParams>> makeParams(
    const TrainingDataConfig& config) {
  std::mt19937_64 rng(config.seed);
  std::vector<std::vector<ColumnParams>> params;
  params.reserve(config.groups.size());
  for (const auto& group : config.groups) {
    params.push_back(groupParams(group, rng));
  }
  return params;
}

// Returns the 'rank'th value of a dense float column: values of a few
// magnitudes, the same for every row with the same rank.
float denseValue(const ColumnParams& param, int64_t rank) {
  const uint64_t bits = mix64(param.salt + rank);
  return static_cast<float>(static_cast<double>(bits % 100'000) / 1'000.0);
}

int64_t integerValue(const ColumnParams& param, int64_t rank) {
  return static_cast<int64_t>(mix64(param.salt ^ rank) >> 1);
}

uint64_t lowBits(uint64_t value, int32_t numBits) {
  return numBits >= 64 ? value : value & ((uint64_t{1} << numBits) - 1);
}

// Returns the id of 'rank'. Clustered ids: the ranks of a cluster are
// consecutive, so that the skew of the ranks also makes some clusters
// popular. The start and width of a cluster come from a hash of the cluster.
int64_t idValue(const ColumnParams& param, const IdValues& ids, int64_t rank) {
  switch (ids.kind) {
    case IdKind::kHash:
      return static_cast<int64_t>(mix64(param.salt + rank));
    case IdKind::kClustered: {
      const int64_t cluster = rank / std::max(1, ids.idsPerCluster);
      const uint64_t clusterHash = mix64(
          param.salt ^
          (static_cast<uint64_t>(cluster) * 0x9e3779b97f4a7c15ULL));
      const auto minBits = static_cast<int32_t>(ids.clusterBits.min);
      const auto maxBits = static_cast<int32_t>(ids.clusterBits.max);
      const auto widthBits = minBits +
          static_cast<int32_t>((clusterHash >> 40) % (maxBits - minBits + 1));
      return static_cast<int64_t>(
          (uint64_t{1} << 61) + lowBits(clusterHash, ids.bandBits) +
          lowBits(mix64(param.salt + rank), widthBits));
    }
    case IdKind::kSmall: {
      const auto range = std::max<int64_t>(
          1,
          std::llround(
              ids.smallSpread * static_cast<double>(param.vocabulary)));
      return 1 + static_cast<int64_t>(mix64(param.salt + rank) % range);
    }
  }
  VELOX_UNREACHABLE();
}

float scoreValue(const ColumnParams& param, int64_t rank) {
  return static_cast<float>(
      static_cast<double>(mix64(param.salt * 31 + rank) % 1'000'000) /
      1'000'000.0);
}

int32_t listLength(
    std::mt19937_64& rng,
    const ColumnGroup& group,
    const ColumnParams& param) {
  // Lognormal around the mean, at least 1.
  const double sigma = group.lengthSigma;
  std::lognormal_distribution<double> distribution(
      std::log(param.meanLength) - sigma * sigma / 2, sigma);
  return std::clamp<int32_t>(
      static_cast<int32_t>(std::llround(distribution(rng))),
      1,
      group.maxLength);
}

BufferPtr allocateNulls(int32_t numRows, memory::MemoryPool* pool) {
  return AlignedBuffer::allocate<bool>(numRows, pool, bits::kNotNull);
}

// Rows that start a viewer run, or empty if every row is independent.
using RunStarts = std::vector<bool>;

RunStarts makeRunStarts(
    const TrainingDataConfig& config,
    int32_t numRows,
    uint64_t seed) {
  if (config.meanRunRows <= 1) {
    return {};
  }
  std::mt19937_64 rng(mix64(seed ^ 0x52554e53ULL));
  std::bernoulli_distribution newRun(1 / config.meanRunRows);
  RunStarts starts(numRows);
  for (auto row = 0; row < numRows; ++row) {
    starts[row] = row == 0 || newRun(rng);
  }
  return starts;
}

// True if 'row' continues the viewer run of the previous row.
bool continuesRun(const RunStarts& starts, int32_t row) {
  return !starts.empty() && !starts[row];
}

VectorPtr makeScalarColumn(
    const ColumnGroup& group,
    const ColumnParams& param,
    const RunStarts& runStarts,
    int32_t numRows,
    std::mt19937_64& rng,
    memory::MemoryPool* pool) {
  const TypePtr type =
      group.kind == ColumnKind::kDense ? TypePtr(REAL()) : BIGINT();
  auto vector = BaseVector::create(type, numRows, pool);
  std::bernoulli_distribution present(param.coverage);
  std::bernoulli_distribution zero(group.zeroShare);
  std::bernoulli_distribution runRepeat(group.runRepeatShare);
  for (auto row = 0; row < numRows; ++row) {
    if (group.runRepeatShare > 0 && continuesRun(runStarts, row) &&
        runRepeat(rng)) {
      vector->copy(vector.get(), row, row - 1, 1);
      continue;
    }
    if (!present(rng)) {
      vector->setNull(row, true);
      continue;
    }
    const int64_t rank = zero(rng) ? -1 : skewedRank(rng, param.cardinality);
    if (type->isReal()) {
      vector->asFlatVector<float>()->set(
          row, rank < 0 ? 0 : denseValue(param, rank));
    } else {
      vector->asFlatVector<int64_t>()->set(
          row, rank < 0 ? 0 : integerValue(param, rank));
    }
  }
  return vector;
}

// What a row of a set of parallel list columns does.
struct ListRowPlan {
  enum class Action { kAbsent, kRepeat, kShift, kNew };
  Action action{Action::kAbsent};
  // kNew: the length of the list. kShift: the number of new ids.
  int32_t count{0};
};

// The lists of one column of a set of parallel list columns, as they are
// made.
struct ListColumnState {
  ListColumnState(int32_t numRows, memory::MemoryPool* pool)
      : nulls(allocateNulls(numRows, pool)),
        offsets(allocateOffsets(numRows, pool)),
        sizes(allocateSizes(numRows, pool)) {}

  BufferPtr nulls;
  BufferPtr offsets;
  BufferPtr sizes;
  std::vector<int64_t> ids;
  std::vector<float> values;
  // Offset and size of the list of the last present row, -1 if none.
  int32_t previousOffset{-1};
  int32_t previousSize{0};
};

// Draws the plan of 'row' of a set of parallel list columns with the random
// numbers of the first column. 'previousPresent' is true if the previous
// row has lists.
ListRowPlan planListRow(
    const ColumnGroup& group,
    const ColumnParams& param,
    const RunStarts& runStarts,
    int32_t row,
    bool previousPresent,
    bool hasPrevious,
    std::mt19937_64& rng) {
  using Action = ListRowPlan::Action;
  if (continuesRun(runStarts, row) &&
      (group.runRepeatShare > 0 || group.shiftNewIds > 0)) {
    if (group.runRepeatShare > 0 &&
        std::bernoulli_distribution(group.runRepeatShare)(rng)) {
      return {previousPresent ? Action::kRepeat : Action::kAbsent, 0};
    }
    if (group.shiftNewIds > 0 && previousPresent) {
      std::geometric_distribution<int32_t> newIds(1 / (1 + group.shiftNewIds));
      return {Action::kShift, newIds(rng)};
    }
  }
  if (!std::bernoulli_distribution(param.coverage)(rng)) {
    return {Action::kAbsent, 0};
  }
  if (hasPrevious && std::bernoulli_distribution(group.repeatShare)(rng)) {
    return {Action::kRepeat, 0};
  }
  return {Action::kNew, listLength(rng, group, param)};
}

// Appends a new list of 'length' values to 'state'. The keys of an id score
// list are distinct.
void appendNewList(
    const ColumnGroup& group,
    const ColumnParams& param,
    int64_t length,
    std::mt19937_64& rng,
    std::set<int64_t>& rowRanks,
    ListColumnState& state) {
  length = std::min<int64_t>(length, param.vocabulary);
  switch (group.kind) {
    case ColumnKind::kIdList: {
      std::bernoulli_distribution zero(group.zeroShare);
      std::bernoulli_distribution uniform(group.uniformRankShare);
      std::uniform_int_distribution<int64_t> uniformRank(
          0, param.vocabulary - 1);
      for (auto i = 0; i < length; ++i) {
        if (group.zeroShare > 0 && zero(rng)) {
          state.ids.push_back(0);
          continue;
        }
        const auto rank = group.uniformRankShare > 0 && uniform(rng)
            ? uniformRank(rng)
            : skewedRank(rng, param.vocabulary);
        state.ids.push_back(idValue(param, group.ids, rank));
      }
      break;
    }
    case ColumnKind::kFloatList:
      for (auto i = 0; i < length; ++i) {
        state.values.push_back(
            denseValue(param, skewedRank(rng, param.cardinality)));
      }
      break;
    case ColumnKind::kIdScoreList:
      // A uniform rank after a repeat keeps the loop short for skewed
      // vocabularies.
      rowRanks.clear();
      while (rowRanks.size() < length) {
        if (!rowRanks.insert(skewedRank(rng, param.vocabulary)).second) {
          rowRanks.insert(
              std::uniform_int_distribution<int64_t>(
                  0, param.vocabulary - 1)(rng));
        }
      }
      for (const auto rank : rowRanks) {
        state.ids.push_back(idValue(param, group.ids, rank));
        state.values.push_back(
            scoreValue(param, skewedRank(rng, param.cardinality)));
      }
      break;
    case ColumnKind::kDense:
    case ColumnKind::kInteger:
      VELOX_UNREACHABLE();
  }
}

// Appends a copy of the first 'count' elements of the previous list.
void appendPrevious(
    const ColumnGroup& group,
    int32_t count,
    ListColumnState& state) {
  for (auto i = 0; i < count; ++i) {
    if (group.kind != ColumnKind::kFloatList) {
      state.ids.push_back(state.ids[state.previousOffset + i]);
    }
    if (group.kind != ColumnKind::kIdList) {
      state.values.push_back(state.values[state.previousOffset + i]);
    }
  }
}

void appendListRow(
    const ColumnGroup& group,
    const ColumnParams& param,
    const ListRowPlan& plan,
    int32_t row,
    std::mt19937_64& rng,
    std::set<int64_t>& rowRanks,
    ListColumnState& state) {
  using Action = ListRowPlan::Action;
  auto* rawOffsets = state.offsets->asMutable<vector_size_t>();
  auto* rawSizes = state.sizes->asMutable<vector_size_t>();
  const auto size = [&]() {
    return static_cast<vector_size_t>(
        group.kind == ColumnKind::kFloatList ? state.values.size()
                                             : state.ids.size());
  };
  rawOffsets[row] = size();
  switch (plan.action) {
    case Action::kAbsent:
      bits::setNull(state.nulls->asMutable<uint64_t>(), row);
      rawSizes[row] = 0;
      return;
    case Action::kRepeat:
      appendPrevious(group, state.previousSize, state);
      break;
    case Action::kShift:
      if (group.kind == ColumnKind::kIdScoreList) {
        // The keys of a map must stay distinct.
        appendNewList(group, param, state.previousSize, rng, rowRanks, state);
      } else {
        const auto numNew = std::min(plan.count, state.previousSize);
        appendNewList(group, param, numNew, rng, rowRanks, state);
        appendPrevious(group, state.previousSize - numNew, state);
      }
      break;
    case Action::kNew:
      appendNewList(group, param, plan.count, rng, rowRanks, state);
      break;
  }
  rawSizes[row] = size() - rawOffsets[row];
  state.previousOffset = rawOffsets[row];
  state.previousSize = rawSizes[row];
}

VectorPtr makeListVector(
    ColumnKind kind,
    int32_t numRows,
    ListColumnState& state,
    memory::MemoryPool* pool) {
  auto makeIds = [&]() {
    auto ids = BaseVector::create<FlatVector<int64_t>>(
        BIGINT(), static_cast<vector_size_t>(state.ids.size()), pool);
    std::copy(state.ids.begin(), state.ids.end(), ids->mutableRawValues());
    return ids;
  };
  auto makeValues = [&]() {
    auto values = BaseVector::create<FlatVector<float>>(
        REAL(), static_cast<vector_size_t>(state.values.size()), pool);
    std::copy(
        state.values.begin(), state.values.end(), values->mutableRawValues());
    return values;
  };
  switch (kind) {
    case ColumnKind::kIdList:
      return std::make_shared<ArrayVector>(
          pool,
          ARRAY(BIGINT()),
          std::move(state.nulls),
          numRows,
          std::move(state.offsets),
          std::move(state.sizes),
          makeIds());
    case ColumnKind::kFloatList:
      return std::make_shared<ArrayVector>(
          pool,
          ARRAY(REAL()),
          std::move(state.nulls),
          numRows,
          std::move(state.offsets),
          std::move(state.sizes),
          makeValues());
    case ColumnKind::kIdScoreList:
      return std::make_shared<MapVector>(
          pool,
          MAP(BIGINT(), REAL()),
          std::move(state.nulls),
          numRows,
          std::move(state.offsets),
          std::move(state.sizes),
          makeIds(),
          makeValues());
    case ColumnKind::kDense:
    case ColumnKind::kInteger:
      VELOX_UNREACHABLE();
  }
  VELOX_UNREACHABLE();
}

// Makes a set of parallel list columns: the columns have the same presence
// and lengths, planned with the random numbers of the first column. Each
// column draws its values with its own random numbers. With one column, the
// random numbers are drawn in the order of the generator before parallel
// columns.
std::vector<VectorPtr> makeParallelListColumns(
    const ColumnGroup& group,
    const std::vector<const ColumnParams*>& params,
    const RunStarts& runStarts,
    int32_t numRows,
    std::vector<std::mt19937_64>& rngs,
    memory::MemoryPool* pool) {
  std::vector<ListColumnState> states;
  states.reserve(params.size());
  for (auto i = 0; i < params.size(); ++i) {
    states.emplace_back(numRows, pool);
  }
  std::set<int64_t> rowRanks;
  bool previousPresent = false;
  for (auto row = 0; row < numRows; ++row) {
    const auto plan = planListRow(
        group,
        *params[0],
        runStarts,
        row,
        previousPresent,
        states[0].previousOffset >= 0,
        rngs[0]);
    for (auto i = 0; i < params.size(); ++i) {
      appendListRow(group, *params[i], plan, row, rngs[i], rowRanks, states[i]);
    }
    previousPresent = plan.action != ListRowPlan::Action::kAbsent;
  }
  std::vector<VectorPtr> columns;
  columns.reserve(states.size());
  for (auto& state : states) {
    columns.push_back(makeListVector(group.kind, numRows, state, pool));
  }
  return columns;
}

// Makes the columns of 'group'. 'nextRng' returns the random number
// generator of the next column.
std::vector<VectorPtr> makeGroupColumns(
    const ColumnGroup& group,
    const std::vector<ColumnParams>& params,
    const RunStarts& runStarts,
    int32_t numRows,
    const std::function<std::mt19937_64()>& nextRng,
    memory::MemoryPool* pool) {
  std::vector<VectorPtr> columns;
  columns.reserve(params.size());
  if (!isList(group.kind)) {
    for (const auto& param : params) {
      auto rng = nextRng();
      columns.push_back(
          makeScalarColumn(group, param, runStarts, numRows, rng, pool));
    }
    return columns;
  }
  const auto step = std::max(1, group.parallelColumns);
  for (auto first = 0; first < params.size(); first += step) {
    const auto end =
        std::min(first + step, static_cast<int32_t>(params.size()));
    std::vector<const ColumnParams*> parallelParams;
    std::vector<std::mt19937_64> rngs;
    for (auto i = first; i < end; ++i) {
      parallelParams.push_back(&params[i]);
      rngs.push_back(nextRng());
    }
    auto parallel = makeParallelListColumns(
        group, parallelParams, runStarts, numRows, rngs, pool);
    columns.insert(columns.end(), parallel.begin(), parallel.end());
  }
  return columns;
}

TypePtr valueType(ColumnKind kind) {
  switch (kind) {
    case ColumnKind::kDense:
      return REAL();
    case ColumnKind::kInteger:
      return BIGINT();
    case ColumnKind::kIdList:
      return ARRAY(BIGINT());
    case ColumnKind::kIdScoreList:
      return MAP(BIGINT(), REAL());
    case ColumnKind::kFloatList:
      return ARRAY(REAL());
  }
  VELOX_UNREACHABLE();
}

// Makes a MAP<INTEGER, ...> with key k + 1 for 'keys[k]' in the rows where
// 'keys[k]' is not null.
VectorPtr makeFlatMap(
    const std::vector<VectorPtr>& keys,
    const TypePtr& type,
    int32_t numRows,
    memory::MemoryPool* pool) {
  auto offsets = allocateOffsets(numRows, pool);
  auto sizes = allocateSizes(numRows, pool);
  auto* rawOffsets = offsets->asMutable<vector_size_t>();
  auto* rawSizes = sizes->asMutable<vector_size_t>();
  std::vector<int32_t> mapKeys;
  std::vector<std::vector<BaseVector::CopyRange>> ranges(keys.size());
  for (auto row = 0; row < numRows; ++row) {
    rawOffsets[row] = static_cast<vector_size_t>(mapKeys.size());
    for (auto key = 0; key < keys.size(); ++key) {
      if (!keys[key]->isNullAt(row)) {
        ranges[key].push_back(
            {row, static_cast<vector_size_t>(mapKeys.size()), 1});
        mapKeys.push_back(key + 1);
      }
    }
    rawSizes[row] =
        static_cast<vector_size_t>(mapKeys.size()) - rawOffsets[row];
  }
  const auto numEntries = static_cast<vector_size_t>(mapKeys.size());
  auto keyVector =
      BaseVector::create<FlatVector<int32_t>>(INTEGER(), numEntries, pool);
  std::copy(mapKeys.begin(), mapKeys.end(), keyVector->mutableRawValues());
  auto values = BaseVector::create(type->childAt(1), numEntries, pool);
  for (auto key = 0; key < keys.size(); ++key) {
    values->copyRanges(keys[key].get(), ranges[key]);
  }
  return std::make_shared<MapVector>(
      pool,
      type,
      nullptr,
      numRows,
      std::move(offsets),
      std::move(sizes),
      std::move(keyVector),
      std::move(values));
}

// Returns true if 'index' is the first group of its flat map.
bool startsFlatMap(const TrainingDataConfig& config, int32_t index) {
  const auto& group = config.groups[index];
  if (!group.flatMap) {
    return false;
  }
  for (auto i = 0; i < index; ++i) {
    if (config.groups[i].flatMap && config.groups[i].name == group.name) {
      return false;
    }
  }
  return true;
}

RowVectorPtr makeChunk(
    const TrainingDataConfig& config,
    const std::vector<std::vector<ColumnParams>>& params,
    const RowTypePtr& type,
    int32_t numRows,
    uint64_t seed,
    memory::MemoryPool* pool) {
  const auto runStarts = makeRunStarts(config, numRows, seed);
  std::vector<VectorPtr> children;
  int32_t column = 0;
  auto columnRng = [&]() { return std::mt19937_64(mix64(seed + column++)); };
  for (auto i = 0; i < config.groups.size(); ++i) {
    const auto& group = config.groups[i];
    if (!group.flatMap) {
      auto columns = makeGroupColumns(
          group, params[i], runStarts, numRows, columnRng, pool);
      children.insert(children.end(), columns.begin(), columns.end());
      continue;
    }
    if (!startsFlatMap(config, i)) {
      continue;
    }
    // The keys of a map draw from generators seeded from the map's.
    const uint64_t mapSeed = columnRng()();
    int32_t key = 0;
    auto keyRng = [&]() { return std::mt19937_64(mix64(mapSeed + key++)); };
    std::vector<VectorPtr> keys;
    for (auto j = i; j < config.groups.size(); ++j) {
      if (config.groups[j].flatMap && config.groups[j].name == group.name) {
        auto columns = makeGroupColumns(
            config.groups[j], params[j], runStarts, numRows, keyRng, pool);
        keys.insert(keys.end(), columns.begin(), columns.end());
      }
    }
    children.push_back(
        makeFlatMap(keys, type->findChild(group.name), numRows, pool));
  }
  return std::make_shared<RowVector>(
      pool, type, nullptr, numRows, std::move(children));
}

// Returns the names of the columns of the group at 'index', which is not a
// flat map. The columns of groups with the same name are numbered in order.
std::vector<std::string> columnNames(
    const TrainingDataConfig& config,
    int32_t index) {
  int32_t first = 0;
  for (auto i = 0; i < index; ++i) {
    if (!config.groups[i].flatMap &&
        config.groups[i].name == config.groups[index].name) {
      first += config.groups[i].count;
    }
  }
  std::vector<std::string> names;
  names.reserve(config.groups[index].count);
  for (auto i = 0; i < config.groups[index].count; ++i) {
    names.push_back(fmt::format("{}{}", config.groups[index].name, first + i));
  }
  return names;
}

// Chooses among the encodings the GPU reader supports, or only Trivial.
facebook::nimble::ManualEncodingSelectionPolicyFactory encodingPolicyFactory(
    LeafEncoding encoding,
    std::optional<facebook::nimble::CompressionOptions> compression) {
  const std::set<EncodingType> supported = encoding == LeafEncoding::kTrivial
      ? std::set<EncodingType>{EncodingType::Trivial}
      : std::set<EncodingType>{
            EncodingType::Constant,
            EncodingType::Trivial,
            EncodingType::FixedBitWidth,
            EncodingType::MainlyConstant,
            EncodingType::SparseBool,
            EncodingType::Dictionary,
            EncodingType::RLE,
        };
  std::vector<std::pair<EncodingType, float>> readFactors;
  for (const auto& [type, factor] : facebook::nimble::
           ManualEncodingSelectionPolicyFactory::defaultEncodingReadFactors()) {
    if (supported.contains(type)) {
      readFactors.emplace_back(type, factor);
    }
  }
  return facebook::nimble::ManualEncodingSelectionPolicyFactory(
      readFactors, std::move(compression));
}

int64_t writeFile(
    const TrainingDataConfig& config,
    const std::vector<std::vector<ColumnParams>>& params,
    const RowTypePtr& type,
    int32_t fileIndex,
    const std::string& path,
    memory::MemoryPool& rootPool) {
  std::optional<facebook::nimble::CompressionOptions> compression;
  if (config.compression != CompressionType::Uncompressed) {
    compression = facebook::nimble::CompressionOptions{
        .compressionType = config.compression};
  }
  facebook::nimble::WriterOptions options{
      .compressionOptions = compression.value_or(
          facebook::nimble::CompressionOptions{
              .compressionAcceptRatio = 0,
              .compressionType = CompressionType::Uncompressed}),
      .encodingSelectionPolicyCreator =
          [factory = encodingPolicyFactory(config.encoding, compression)](
              facebook::nimble::DataType dataType) {
            return factory.createPolicy(dataType);
          },
      .flushPolicyFactory =
          []() {
            // Stripes are flushed explicitly. Each write is a chunk.
            return std::make_unique<facebook::nimble::LambdaFlushPolicy>(
                [](const auto&) { return false; },
                [](const auto&) { return true; });
          },
  };
  for (auto i = 0; i < config.groups.size(); ++i) {
    const auto& group = config.groups[i];
    if (group.flatMap) {
      options.flatMapColumns[group.name] = {};
    }
    if (!group.dictionaryArrays) {
      continue;
    }
    if (group.flatMap) {
      options.dictionaryArrayColumns.insert(group.name);
      continue;
    }
    for (const auto& name : columnNames(config, i)) {
      options.dictionaryArrayColumns.insert(name);
    }
  }
  auto pool = rootPool.addLeafChild(fmt::format("file{}", fileIndex));
  facebook::nimble::Writer writer(
      type,
      std::make_unique<LocalWriteFile>(path, false, false),
      rootPool,
      std::move(options));
  for (auto stripe = 0; stripe < config.stripesPerFile; ++stripe) {
    for (auto row = 0; row < config.rowsPerStripe; row += config.rowsPerChunk) {
      const auto numRows =
          std::min(config.rowsPerChunk, config.rowsPerStripe - row);
      const uint64_t seed = mix64(
          config.seed ^
          (static_cast<uint64_t>(fileIndex) << 40 | uint64_t(stripe) << 24 |
           row));
      writer.write(makeChunk(config, params, type, numRows, seed, pool.get()));
    }
    writer.flush();
  }
  writer.close();
  return static_cast<int64_t>(std::filesystem::file_size(path));
}

} // namespace

RowTypePtr trainingDataType(const TrainingDataConfig& config) {
  std::vector<std::string> names;
  std::vector<TypePtr> types;
  for (auto i = 0; i < config.groups.size(); ++i) {
    const auto& group = config.groups[i];
    if (group.flatMap) {
      if (startsFlatMap(config, i)) {
        names.push_back(group.name);
        types.push_back(MAP(INTEGER(), valueType(group.kind)));
      }
      continue;
    }
    for (auto& name : columnNames(config, i)) {
      names.push_back(std::move(name));
      types.push_back(valueType(group.kind));
    }
  }
  return ROW(std::move(names), std::move(types));
}

int64_t writeTrainingData(
    const TrainingDataConfig& config,
    const std::string& directory,
    int32_t numThreads,
    memory::MemoryPool& rootPool) {
  std::filesystem::create_directories(directory);
  const auto params = makeParams(config);
  const auto type = trainingDataType(config);
  std::atomic<int32_t> nextFile{0};
  std::atomic<int64_t> totalBytes{0};
  std::vector<std::thread> threads;
  const auto numWorkers = std::max(1, std::min(numThreads, config.numFiles));
  std::vector<std::exception_ptr> errors(numWorkers);
  threads.reserve(numWorkers);
  for (auto worker = 0; worker < numWorkers; ++worker) {
    threads.emplace_back([&, worker]() {
      try {
        for (auto file = nextFile++; file < config.numFiles;
             file = nextFile++) {
          totalBytes += writeFile(
              config,
              params,
              type,
              file,
              fmt::format("{}/part-{:05d}.nimble", directory, file),
              rootPool);
        }
      } catch (...) {
        errors[worker] = std::current_exception();
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  for (const auto& error : errors) {
    if (error) {
      std::rethrow_exception(error);
    }
  }
  return totalBytes;
}

namespace {

ColumnKind columnKind(std::string_view name) {
  if (name == "dense") {
    return ColumnKind::kDense;
  }
  if (name == "integer") {
    return ColumnKind::kInteger;
  }
  if (name == "idList") {
    return ColumnKind::kIdList;
  }
  if (name == "idScoreList") {
    return ColumnKind::kIdScoreList;
  }
  if (name == "floatList") {
    return ColumnKind::kFloatList;
  }
  VELOX_USER_FAIL("Unknown column kind: {}", name);
}

IdKind idKind(std::string_view name) {
  if (name == "hash") {
    return IdKind::kHash;
  }
  if (name == "clustered") {
    return IdKind::kClustered;
  }
  if (name == "small") {
    return IdKind::kSmall;
  }
  VELOX_USER_FAIL("Unknown id kind: {}", name);
}

// Reads the members of a JSON object into structs. A member that is not in
// the object keeps its value. checkAllRead() makes a member that is not read
// an error, so that a misspelled name does not go unnoticed.
class JsonReader {
 public:
  // A member "comment" is allowed anywhere and ignored.
  explicit JsonReader(const folly::dynamic& object) : object_(object) {
    VELOX_USER_CHECK(
        object.isObject(),
        "Config must be an object: {}",
        folly::toJson(object));
    read_.insert("comment");
  }

  // Throws if the object has a member that was not read.
  void checkAllRead() const {
    for (const auto& [name, value] : object_.items()) {
      VELOX_USER_CHECK(
          read_.contains(name.asString()),
          "Unknown member in config: {}",
          name.asString());
    }
  }

  const folly::dynamic* get(const std::string& name) {
    read_.insert(name);
    return object_.get_ptr(name);
  }

  template <typename T>
  void read(const std::string& name, T& value) {
    if (const auto* member = get(name)) {
      if constexpr (std::is_same_v<T, bool>) {
        value = member->asBool();
      } else if constexpr (std::is_integral_v<T>) {
        value = static_cast<T>(member->asInt());
      } else if constexpr (std::is_floating_point_v<T>) {
        value = member->asDouble();
      } else {
        value = member->asString();
      }
    }
  }

  void read(const std::string& name, LogRange& range) {
    if (const auto* member = get(name)) {
      VELOX_USER_CHECK(
          member->isArray() && member->size() == 2,
          "Range must be [min, max]: {}",
          name);
      range = {(*member)[0].asDouble(), (*member)[1].asDouble()};
    }
  }

 private:
  const folly::dynamic& object_;
  std::set<std::string> read_;
};

IdValues parseIdValues(const folly::dynamic& object) {
  IdValues ids;
  JsonReader reader(object);
  std::string kind = "hash";
  reader.read("kind", kind);
  ids.kind = idKind(kind);
  reader.read("bandBits", ids.bandBits);
  reader.read("clusterBits", ids.clusterBits);
  reader.read("idsPerCluster", ids.idsPerCluster);
  reader.read("smallSpread", ids.smallSpread);
  reader.checkAllRead();
  VELOX_USER_CHECK_LE(ids.bandBits, 60);
  VELOX_USER_CHECK_LE(ids.clusterBits.min, ids.clusterBits.max);
  return ids;
}

ColumnGroup parseGroup(const folly::dynamic& object) {
  ColumnGroup group;
  JsonReader reader(object);
  reader.read("name", group.name);
  std::string kind;
  reader.read("kind", kind);
  group.kind = columnKind(kind);
  reader.read("count", group.count);
  reader.read("flatMap", group.flatMap);
  reader.read("dictionaryArrays", group.dictionaryArrays);
  reader.read("coverage", group.coverage);
  reader.read("cardinality", group.cardinality);
  reader.read("zeroShare", group.zeroShare);
  reader.read("meanLength", group.meanLength);
  reader.read("lengthSigma", group.lengthSigma);
  reader.read("maxLength", group.maxLength);
  reader.read("vocabulary", group.vocabulary);
  reader.read("uniformRankShare", group.uniformRankShare);
  if (const auto* ids = reader.get("ids")) {
    group.ids = parseIdValues(*ids);
  }
  reader.read("repeatShare", group.repeatShare);
  reader.read("parallelColumns", group.parallelColumns);
  reader.read("runRepeatShare", group.runRepeatShare);
  reader.read("shiftNewIds", group.shiftNewIds);
  reader.checkAllRead();
  VELOX_USER_CHECK(!group.name.empty(), "A column group must have a name");
  VELOX_USER_CHECK_GT(group.count, 0, "Column group: {}", group.name);
  return group;
}

} // namespace

TrainingDataConfig defaultTrainingDataConfig(bool denseAsFlatMap) {
  TrainingDataConfig config;
  config.groups.push_back(
      {.name = denseAsFlatMap ? "dense" : "d",
       .kind = ColumnKind::kDense,
       .count = 1'600,
       .flatMap = denseAsFlatMap,
       .coverage = {0.05, 1},
       .cardinality = {16, 65'536},
       .zeroShare = 0.3});
  config.groups.push_back(
      {.name = "i",
       .kind = ColumnKind::kInteger,
       .count = 200,
       .coverage = {0.05, 1},
       .cardinality = {2, 1 << 20},
       .zeroShare = 0.1});
  config.groups.push_back(
      {.name = "l",
       .kind = ColumnKind::kIdList,
       .count = 300,
       .coverage = {0.05, 1},
       .meanLength = {1, 20},
       .maxLength = 1'000,
       .vocabulary = {1'000, 4 << 20},
       .repeatShare = 0.3});
  config.groups.push_back(
      {.name = "s",
       .kind = ColumnKind::kIdScoreList,
       .count = 100,
       .coverage = {0.05, 1},
       .cardinality = {16, 4'096},
       .meanLength = {1, 20},
       .maxLength = 1'000,
       .vocabulary = {1'000, 4 << 20},
       .repeatShare = 0.3});
  return config;
}

TrainingDataConfig parseTrainingDataConfig(std::string_view json) {
  const auto object = folly::parseJson(json);
  TrainingDataConfig config;
  JsonReader reader(object);
  reader.read("numFiles", config.numFiles);
  reader.read("stripesPerFile", config.stripesPerFile);
  reader.read("rowsPerStripe", config.rowsPerStripe);
  reader.read("rowsPerChunk", config.rowsPerChunk);
  reader.read("meanRunRows", config.meanRunRows);
  reader.read("seed", config.seed);
  reader.read("flatMapsAsColumns", config.flatMapsAsColumns);
  if (const auto* groups = reader.get("groups")) {
    VELOX_USER_CHECK(groups->isArray(), "'groups' must be an array");
    for (const auto& group : *groups) {
      config.groups.push_back(parseGroup(group));
    }
  }
  reader.checkAllRead();
  VELOX_USER_CHECK(!config.groups.empty(), "Config has no column groups");
  if (config.flatMapsAsColumns) {
    for (auto& group : config.groups) {
      group.flatMap = false;
    }
  }
  return config;
}

TrainingDataConfig readTrainingDataConfig(const std::string& path) {
  std::string json;
  VELOX_USER_CHECK(
      folly::readFile(path.c_str(), json), "Cannot read config: {}", path);
  return parseTrainingDataConfig(json);
}

} // namespace facebook::velox::wave::test
