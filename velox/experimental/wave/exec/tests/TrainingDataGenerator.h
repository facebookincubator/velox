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

#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "velox/common/memory/Memory.h"
#include "velox/dwio/nimble/common/Types.h"
#include "velox/type/Type.h"

namespace facebook::velox::wave::test {

/// A range of a per-column parameter. Each column draws its value
/// log-uniformly from [min, max], so that a few columns are large and most are
/// small.
struct LogRange {
  double min;
  double max;
};

/// The type of the columns of a ColumnGroup.
enum class ColumnKind {
  // REAL feature values.
  kDense,
  // BIGINT feature values.
  kInteger,
  // ARRAY<BIGINT> id lists.
  kIdList,
  // MAP<BIGINT, REAL> id score lists.
  kIdScoreList,
  // ARRAY<REAL> lists, e.g. one value per candidate of a request.
  kFloatList,
};

/// How the ids of a list column are made from the ranks drawn over its
/// vocabulary.
enum class IdKind {
  // 64-bit hashes of the rank, like hashed ids: no locality at all.
  kHash,
  // Ids like Facebook ids: positive 62-bit values in a band above 2^61. The
  // ids fall in clusters. Ids of one cluster are close together and clusters
  // are far apart, as ids made close in time are.
  kClustered,
  // Small non-negative integers, e.g. categories, counts or offsets.
  kSmall,
};

/// Parameters of the ids of a list column.
struct IdValues {
  IdKind kind{IdKind::kHash};
  // kClustered: the clusters are spread over 2^bandBits above 2^61.
  int32_t bandBits{57};
  // kClustered: each cluster is 2^b wide, b uniform in [min, max].
  LogRange clusterBits{42, 45};
  // kClustered: consecutive ranks of this many share a cluster.
  int32_t idsPerCluster{8};
  // kSmall: the ids are in [1, smallSpread * vocabulary].
  double smallSpread{4};
};

/// A group of columns of one kind with the same distributions of parameters.
/// Each column draws its parameters from the ranges of the group. A present
/// row has a value with probability 'coverage' and is null otherwise.
struct ColumnGroup {
  // Prefix of the column names <name><n>, or the name of the flat map
  // column if 'flatMap'.
  std::string name;
  ColumnKind kind{ColumnKind::kDense};
  int32_t count{0};
  // The columns are the keys of one MAP<INTEGER, ...> column 'name', written
  // as a flat map. Groups with the same 'name' and kind are keys of the same
  // map, numbered in group order.
  bool flatMap{false};
  // Writes the arrays of the columns as dictionary arrays, which store an
  // array that repeats the previous one only once (ArrayWithOffsets).
  bool dictionaryArrays{false};
  LogRange coverage{1, 1};

  // kDense and kInteger: number of distinct non-zero values of a column.
  // kFloatList and kIdScoreList: number of distinct values or scores.
  LogRange cardinality{1, 1};
  // kDense, kInteger: share of the present values that are 0. Lists: share of
  // the ids that are 0.
  double zeroShare{0};

  // Lists: a present row has a list of lognormal length around the column's
  // mean length, at least 1 and at most 'maxLength'.
  LogRange meanLength{1, 1};
  double lengthSigma{1};
  int32_t maxLength{1'000};
  // Lists: ids are made from ranks drawn with a Zipf-like skew over the
  // column's vocabulary.
  LogRange vocabulary{1, 1};
  // Lists: share of the ranks drawn uniformly over the vocabulary instead of
  // skewed, for ids that repeat less.
  double uniformRankShare{0};
  IdValues ids;
  // Lists: probability that a present row repeats the list of the previous
  // present row.
  double repeatShare{0};
  // Lists: groups of this many consecutive columns of the group have the same
  // presence and list lengths in every row, like the traits of one sequence of
  // events or the features of the candidates of a request.
  int32_t parallelColumns{1};

  // Viewer runs (TrainingDataConfig::meanRunRows): probability that a row
  // after the first of its run repeats the value of the previous row, like
  // the features of a user in consecutive examples of the user.
  double runRepeatShare{0};
  // Lists in a viewer run: a list that does not repeat the previous one
  // shifts it, if this is non-zero: it starts with a mean of 'shiftNewIds' new
  // ids, followed by the previous list without as many of its last ids, like
  // a window of a user's latest events.
  double shiftNewIds{0};
};

/// How the leaves of the written files are encoded.
enum class LeafEncoding {
  // Trivial encoding everywhere, so that all the work is in the compression.
  kTrivial,
  // The writer's choice among the encodings the GPU reader supports.
  kBest,
};

/// Parameters of a synthetic data set shaped like recommendation training
/// data. defaultTrainingDataConfig() approximates the shape of a sample of an
/// Instagram ranking training table with columns of generic features.
/// readTrainingDataConfig() reads a config from a JSON file, e.g. the files in
/// exec/tests/data/training/.
struct TrainingDataConfig {
  int32_t numFiles{64};
  int32_t stripesPerFile{2};
  int32_t rowsPerStripe{4'000};
  // Rows per call to the writer. Each call makes a chunk of each stream.
  int32_t rowsPerChunk{4'000};

  // Mean number of consecutive rows of the same viewer. Viewer runs have
  // geometric lengths. Columns with a runRepeatShare repeat their values
  // within a run. 1 for independent rows.
  double meanRunRows{1};

  // Writes the keys of flat maps as columns <name><n> instead, with the same
  // streams. The GPU reader does not read a whole flat map yet.
  bool flatMapsAsColumns{false};

  // The columns in order.
  std::vector<ColumnGroup> groups;

  LeafEncoding encoding{LeafEncoding::kBest};
  facebook::nimble::CompressionType compression{
      facebook::nimble::CompressionType::Uncompressed};

  uint64_t seed{1};
};

/// Returns the config of the original synthetic data set: 1,600 dense float
/// columns d<n>, 200 integer columns i<n>, 300 id list columns l<n> and 100
/// id score list columns s<n>, with independent rows and hashed ids. The
/// column counts, coverages, cardinalities and lengths are rounded, made-up
/// values that give a mix of bytes and streams like an Instagram ranking
/// training table (Nov 2026). The decoded size is about 15 KB per row, of which
/// id lists are about half, id score lists a quarter, and dense floats a
/// quarter. If 'denseAsFlatMap', the dense features are one flat map column
/// 'dense' instead.
TrainingDataConfig defaultTrainingDataConfig(bool denseAsFlatMap);

/// Parses a config from JSON. The members have the names of the members of
/// TrainingDataConfig and ColumnGroup. Ranges are [min, max] arrays, kinds are
/// strings: "dense", "integer", "idList", "idScoreList", "floatList";
/// "hash", "clustered", "small". Members that are not given keep the default
/// of the struct. Unknown members are an error, except "comment".
TrainingDataConfig parseTrainingDataConfig(std::string_view json);

/// Reads a config from the JSON file at 'path'.
TrainingDataConfig readTrainingDataConfig(const std::string& path);

/// Returns the row type of the files of 'config': a column <name><n> per
/// column of a group, or one MAP<INTEGER, ...> column per flat map.
RowTypePtr trainingDataType(const TrainingDataConfig& config);

/// Writes the files of 'config' to 'directory' as Nimble files named
/// part-<n>.nimble, using up to 'numThreads' threads. Returns the total
/// number of bytes written.
int64_t writeTrainingData(
    const TrainingDataConfig& config,
    const std::string& directory,
    int32_t numThreads,
    memory::MemoryPool& rootPool);

/// Registers the CPU readers of the formats the decode benchmark reads.
/// Defined in a separate file because the Nimble reader headers of Velox and
/// Wave use the namespace 'nimble' differently.
void registerCpuReaders();

} // namespace facebook::velox::wave::test
