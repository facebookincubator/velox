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

#include "velox/exec/tests/TableEvolutionFuzzer.h"
#include "velox/common/config/Config.h"
#include "velox/common/file/FileSystems.h"
#include "velox/common/testutil/TempDirectoryPath.h"
#include "velox/connectors/common/PartitionValue.h"
#include "velox/connectors/hive/HiveConnectorSplit.h"
#include "velox/connectors/hive/HivePartitionFunction.h"
#include "velox/connectors/hive/TableHandle.h"
#include "velox/core/Expressions.h"
#include "velox/core/QueryCtx.h"
#include "velox/dwio/common/BufferedInput.h"
#include "velox/dwio/common/ReaderFactory.h"
#include "velox/dwio/common/Statistics.h"
#include "velox/dwio/common/tests/utils/FilterGenerator.h"
#include "velox/dwio/dwrf/common/Config.h"
#include "velox/exec/Cursor.h"
#include "velox/exec/fuzzer/ScopedOOMInjector.h"
#include "velox/exec/tests/utils/FilterToExpression.h"
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/exec/tests/utils/QueryAssertions.h"
#include "velox/expression/fuzzer/ExpressionFuzzer.h"
#include "velox/expression/fuzzer/FuzzerToolkit.h"
#include "velox/functions/FunctionRegistry.h"
#include "velox/vector/fuzzer/VectorFuzzer.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <limits>
#include <optional>
#include <set>

#include <re2/re2.h>

DEFINE_bool(
    enable_oom_injection_write_path,
    false,
    "When enabled OOMs will randomly be triggered while executing the write path "
    "The goal of this mode is to ensure unexpected exceptions "
    "aren't thrown and the process isn't killed in the process of cleaning "
    "up after failures. Therefore, results are not compared when this is "
    "enabled. Note that this option only works in debug builds.");

DEFINE_bool(
    enable_oom_injection_read_path,
    false,
    "When enabled OOMs will randomly be triggered while executing scan "
    "plans. The goal of this mode is to ensure unexpected exceptions "
    "aren't thrown and the process isn't killed in the process of cleaning "
    "up after failures. Therefore, results are not compared when this is "
    "enabled. Note that this option only works in debug builds.");

DEFINE_int64(
    input_file_max_bytes,
    0,
    "When reading an existing file, cap every scan to this many bytes from the "
    "start of it. Zero reads the whole file. Both plans and the sample read get "
    "the same range, so the comparison is unaffected.\n"
    "This bounds work only as far as split granularity allows: a format that "
    "takes a whole stripe whenever its start falls inside the range still reads "
    "that entire stripe, so on a file with few large stripes it may reduce "
    "nothing. Measured on one 588MB production Nimble file it did not.");

DEFINE_int32(
    input_file_query_shapes,
    4,
    "Maximum number of query shapes run per call when reading an existing "
    "file. Kept well below the count used for generated files: there is no "
    "expensive write to amortize here. A call stops early, after at least one "
    "shape, once the caller's deadline passes. Each shape scans the whole file "
    "twice, which on a production file is not cheap.");

DEFINE_int32(
    input_file_sample_rows,
    100'000,
    "When running query shapes against an existing file, the number of rows "
    "read from it to generate subfield filters from. Only the values matter -- "
    "the reference row set the generator narrows is discarded -- so a bounded "
    "prefix keeps a large production file from being read whole.");

DEFINE_int32(
    aggregation_pushdown_frequency,
    5,
    "Controls the frequency of aggregation pushdown. The aggregation pushdown "
    "is enabled with probability 1/N where N is this value. For example, "
    "N=5 means 20% chance, N=2 means 50% chance.");

DEFINE_int32(
    table_evolution_coverage_interval_sec,
    3600,
    "Minimum interval between cumulative coverage snapshots emitted while an "
    "iteration is running. Zero disables periodic snapshots.");

DEFINE_int32(
    batches_per_file,
    8,
    "Number of independently-fuzzed batches written per file (one writer "
    "write() call each). A fixed count is sufficient: chunk and stripe flush "
    "randomness already varies the physical layout across files.");

DEFINE_bool(
    adaptive_batch_sizing,
    true,
    "When true, each written batch is sized adaptively to about "
    "--batch_target_bytes raw bytes (the per-batch row count is derived from "
    "the schema's per-row cost, clamped to [--min_adaptive_vector_size, "
    "--max_adaptive_vector_size]). When false, batches use a fixed row count.");

DEFINE_int64(
    batch_target_bytes,
    facebook::velox::exec::test::TableEvolutionFuzzer::kTargetBatchBytes,
    "Target raw size in bytes for each written batch. The per-batch row count "
    "is derived from this target so batch bytes stay schema-independent across "
    "narrow and wide/nested schemas. Only used when --adaptive_batch_sizing.");

DEFINE_int32(
    min_adaptive_vector_size,
    facebook::velox::exec::test::TableEvolutionFuzzer::kMinAdaptiveVectorSize,
    "Lower bound on the adaptive per-batch row count "
    "(used when --adaptive_batch_sizing).");

DEFINE_int32(
    max_adaptive_vector_size,
    facebook::velox::exec::test::TableEvolutionFuzzer::kMaxAdaptiveVectorSize,
    "Upper bound on the adaptive per-batch row count "
    "(used when --adaptive_batch_sizing).");

namespace facebook::velox::exec::test {
using namespace facebook::velox::common::testutil;

std::ostream& operator<<(
    std::ostream& out,
    const TableEvolutionFuzzer::Setup& setup) {
  out << "schema=" << setup.schema->toString()
      << " log2BucketCount=" << setup.log2BucketCount
      << " fileFormat=" << setup.fileFormat;
  return out;
}

namespace {

int64_t runtimeStatSum(const OperatorStats& op, std::string_view key) {
  auto it = op.runtimeStats.find(std::string(key));
  return it != op.runtimeStats.end() ? it->second.sum : 0;
}

int64_t runtimeStatCount(const OperatorStats& op, std::string_view key) {
  auto it = op.runtimeStats.find(std::string(key));
  return it != op.runtimeStats.end() ? it->second.count : 0;
}

TableEvolutionFuzzer::ScanPlanCoverage extractScanStats(
    const std::shared_ptr<exec::Task>& task,
    const std::vector<std::string_view>& customRuntimeStatKeys) {
  TableEvolutionFuzzer::ScanPlanCoverage result;
  result.numQueries = 1;
  bool remainingFilterEvaluated{false};
  auto taskStats = task->taskStats();
  for (const auto& pipeline : taskStats.pipelineStats) {
    for (const auto& op : pipeline.operatorStats) {
      if (op.operatorType == "TableScan") {
        result.numSplits += op.numSplits;
        result.rawInputPositions += op.rawInputPositions;
        result.rawInputBytes += op.rawInputBytes;
        result.outputPositions += op.outputPositions;
        result.outputBytes += op.outputBytes;

        result.skippedSplits += runtimeStatSum(op, "skippedSplits");
        result.skippedSplitBytes += runtimeStatSum(op, "skippedSplitBytes");
        result.skippedStrides += runtimeStatSum(op, "skippedStrides");
        result.processedStrides += runtimeStatSum(op, "processedStrides");
        result.chunkSkippedRows +=
            runtimeStatSum(op, dwio::common::kChunkSkippedRows);
        result.processedRows +=
            runtimeStatSum(op, dwio::common::kProcessedRows);

        result.numStripeLoads += runtimeStatSum(op, "numStripeLoads");
        result.numIndexFilterConversions +=
            runtimeStatSum(op, "numIndexFilterConversions");
        result.totalRemainingFilterCpuNanos +=
            runtimeStatSum(op, "totalRemainingFilterCpuNanos");
        result.totalRemainingFilterWallNanos +=
            runtimeStatSum(op, "totalRemainingFilterWallNanos");
        remainingFilterEvaluated = remainingFilterEvaluated ||
            runtimeStatCount(op, "totalRemainingFilterCpuNanos") > 0 ||
            runtimeStatCount(op, "totalRemainingFilterWallNanos") > 0;

        result.storageReadBytes += runtimeStatSum(op, "storageReadBytes");
        result.ramReadBytes += runtimeStatSum(op, "ramReadBytes");
        result.metadataStorageReadBytes +=
            runtimeStatSum(op, "metadata.storageReadBytes");
        result.prefetchBytes += runtimeStatSum(op, "prefetchBytes");
        result.overreadBytes += runtimeStatSum(op, "overreadBytes");
      }

      // These stats belong to the operator active when the reader or LazyVector
      // records them, which can be a scan, aggregation, or intervening project.
      result.numValuesLoadedToValueHook +=
          runtimeStatSum(op, "loadedToValueHook");
      result.dataSourceLazyInputBytes +=
          runtimeStatSum(op, "dataSourceLazyInputBytes");
      result.dataSourceLazyCpuNanos +=
          runtimeStatSum(op, "dataSourceLazyCpuNanos");
      result.dataSourceLazyWallNanos +=
          runtimeStatSum(op, "dataSourceLazyWallNanos");
      for (const auto& key : customRuntimeStatKeys) {
        result.customRuntimeStats[std::string(key)] += runtimeStatSum(op, key);
      }
    }
  }
  result.numQueriesWithValueHook = result.numValuesLoadedToValueHook > 0;
  result.numQueriesWithRemainingFilterEvaluation = remainingFilterEvaluated;
  result.numQueriesWithLazyIo = result.dataSourceLazyInputBytes > 0 ||
      result.dataSourceLazyCpuNanos > 0 || result.dataSourceLazyWallNanos > 0;
  result.numQueriesWithChunkSkipping = result.chunkSkippedRows > 0;
  if (result.numQueriesWithChunkSkipping > 0) {
    result.processedRowsWithChunkSkipping = result.processedRows;
  }
  return result;
}

void addScanStats(
    const TableEvolutionFuzzer::ScanPlanCoverage& stats,
    TableEvolutionFuzzer::ScanPlanCoverage& coverage) {
  coverage.numQueries += stats.numQueries;
  coverage.numSplits += stats.numSplits;
  coverage.rawInputPositions += stats.rawInputPositions;
  coverage.rawInputBytes += stats.rawInputBytes;
  coverage.outputPositions += stats.outputPositions;
  coverage.outputBytes += stats.outputBytes;

  coverage.skippedSplits += stats.skippedSplits;
  coverage.skippedSplitBytes += stats.skippedSplitBytes;
  coverage.skippedStrides += stats.skippedStrides;
  coverage.processedStrides += stats.processedStrides;
  coverage.chunkSkippedRows += stats.chunkSkippedRows;
  coverage.processedRows += stats.processedRows;
  coverage.numQueriesWithChunkSkipping += stats.numQueriesWithChunkSkipping;
  coverage.processedRowsWithChunkSkipping +=
      stats.processedRowsWithChunkSkipping;

  coverage.numStripeLoads += stats.numStripeLoads;
  coverage.numIndexFilterConversions += stats.numIndexFilterConversions;
  for (const auto& [key, value] : stats.customRuntimeStats) {
    coverage.customRuntimeStats[key] += value;
  }
  coverage.numQueriesWithValueHook += stats.numQueriesWithValueHook;
  coverage.numValuesLoadedToValueHook += stats.numValuesLoadedToValueHook;
  coverage.numQueriesWithRemainingFilterEvaluation +=
      stats.numQueriesWithRemainingFilterEvaluation;
  coverage.totalRemainingFilterCpuNanos += stats.totalRemainingFilterCpuNanos;
  coverage.totalRemainingFilterWallNanos += stats.totalRemainingFilterWallNanos;
  coverage.numQueriesWithLazyIo += stats.numQueriesWithLazyIo;
  coverage.dataSourceLazyInputBytes += stats.dataSourceLazyInputBytes;
  coverage.dataSourceLazyCpuNanos += stats.dataSourceLazyCpuNanos;
  coverage.dataSourceLazyWallNanos += stats.dataSourceLazyWallNanos;

  coverage.storageReadBytes += stats.storageReadBytes;
  coverage.ramReadBytes += stats.ramReadBytes;
  coverage.metadataStorageReadBytes += stats.metadataStorageReadBytes;
  coverage.prefetchBytes += stats.prefetchBytes;
  coverage.overreadBytes += stats.overreadBytes;
}

void logScanStats(
    std::string_view label,
    const TableEvolutionFuzzer::ScanPlanCoverage& stats) {
  VLOG(1) << "ScanCoverage[" << label
          << "] volume: numSplits=" << stats.numSplits
          << " rawInputPos=" << stats.rawInputPositions
          << " rawInputBytes=" << stats.rawInputBytes
          << " outputPos=" << stats.outputPositions
          << " outputBytes=" << stats.outputBytes;
  VLOG(1) << "ScanCoverage[" << label
          << "] pruning: skippedSplits=" << stats.skippedSplits
          << " skippedSplitBytes=" << stats.skippedSplitBytes
          << " skippedStrides=" << stats.skippedStrides
          << " processedStrides=" << stats.processedStrides
          << " chunkSkippedRows=" << stats.chunkSkippedRows
          << " processedRows=" << stats.processedRows;
  if (VLOG_IS_ON(1)) {
    std::string customStats;
    for (const auto& [key, value] : stats.customRuntimeStats) {
      customStats += fmt::format(" {}={}", key, value);
    }
    VLOG(1) << "ScanCoverage[" << label
            << "] format: stripeLoads=" << stats.numStripeLoads
            << " indexFilterConv=" << stats.numIndexFilterConversions
            << customStats;
  }
  VLOG(1) << "ScanCoverage[" << label
          << "] execution: valueHookQueries=" << stats.numQueriesWithValueHook
          << " valueHookValues=" << stats.numValuesLoadedToValueHook
          << " remainingFilterQueries="
          << stats.numQueriesWithRemainingFilterEvaluation
          << " remainingFilterCpuNs=" << stats.totalRemainingFilterCpuNanos
          << " remainingFilterWallNs=" << stats.totalRemainingFilterWallNanos;
  VLOG(1) << "ScanCoverage[" << label << "] operatorScopedLazyIO: inputBytes="
          << stats.dataSourceLazyInputBytes
          << " cpuNs=" << stats.dataSourceLazyCpuNanos
          << " wallNs=" << stats.dataSourceLazyWallNanos;
  VLOG(1) << "ScanCoverage[" << label
          << "] ioSource: storageBytes=" << stats.storageReadBytes
          << " ramBytes=" << stats.ramReadBytes
          << " metadataStorageBytes=" << stats.metadataStorageReadBytes
          << " prefetchBytes=" << stats.prefetchBytes
          << " overreadBytes=" << stats.overreadBytes;
}

std::vector<TableEvolutionFuzzer::InputFile> extractInputFiles(
    const std::vector<Split>& splits) {
  std::vector<TableEvolutionFuzzer::InputFile> files;
  files.reserve(splits.size());
  for (const auto& split : splits) {
    auto fileSplit = std::dynamic_pointer_cast<connector::FileConnectorSplit>(
        split.connectorSplit);
    VELOX_CHECK_NOT_NULL(fileSplit);
    files.push_back({fileSplit->filePath, fileSplit->fileFormat});
  }
  return files;
}

// Default vector size for the fuzzer; the actual per-batch row count is chosen
// adaptively per setup to hit a byte target (see computeAdaptiveVectorSize).
constexpr int kDefaultVectorSize = 101;

// Number of rows in the probe batch used to estimate per-row raw size. The
// per-batch byte target and clamp bounds live on TableEvolutionFuzzer
// (kTargetBatchBytes / kMinAdaptiveVectorSize / kMaxAdaptiveVectorSize) so the
// adaptive sizing can be unit tested.
constexpr int kProbeRows = 64;

// Number of distinct query shapes run against each written set of files. The
// (now expensive) write happens once per run(); this many shapes amortize it.
constexpr int kQueryShapesPerFile = 20;

using DataBatchMutator =
    std::function<void(const RowVectorPtr&, uint64_t, int, uint64_t)>;

void prepareDataBatch(
    const RowVectorPtr& data,
    const DataBatchMutator& dataBatchMutator,
    uint64_t seed,
    int evolutionStep,
    uint64_t rowOffset) {
  for (auto& child : data->children()) {
    BaseVector::flattenVector(child);
  }
  if (dataBatchMutator) {
    dataBatchMutator(data, seed, evolutionStep, rowOffset);
  }
}

VectorFuzzer::Options makeVectorFuzzerOptions(
    double nullRatio,
    const fuzzer::DataSpec& dataSpec) {
  VectorFuzzer::Options options;
  options.vectorSize = kDefaultVectorSize;
  options.allowSlice = false;
  options.nullRatio = nullRatio;
  options.containerHasNulls = nullRatio > 0;
  options.dataSpec = dataSpec;
  // Table scans expose timestamps at millisecond precision by default. Keep
  // generated source rows at that precision so the Values oracle represents
  // the logical values that all configured file formats can round-trip.
  options.timestampPrecision = fuzzer::FuzzerTimestampPrecision::kMilliSeconds;
  return options;
}

// Estimates the per-row raw byte cost of 'schema' by fuzzing a small probe
// batch, then returns the adaptive per-batch row count for that cost (see
// TableEvolutionFuzzer::adaptiveVectorSizeForBytesPerRow).
int computeAdaptiveVectorSize(
    VectorFuzzer& vectorFuzzer,
    const RowTypePtr& schema,
    const DataBatchMutator& dataBatchMutator,
    uint64_t seed,
    int evolutionStep) {
  auto probe = vectorFuzzer.fuzzRow(schema, kProbeRows, false);
  // Measure the same representation that is written. Format-specific
  // mutations can substantially change value sizes (e.g. short VARCHARs to
  // capping JSON), so measuring the unmodified probe would overshoot the byte
  // target for every generated batch.
  prepareDataBatch(
      probe, dataBatchMutator, seed, evolutionStep, /*rowOffset=*/0);
  const uint64_t probeRawSize = probe->estimateFlatSize();
  return TableEvolutionFuzzer::adaptiveVectorSizeForBytesPerRow(
      static_cast<double>(probeRawSize) / kProbeRows, FLAGS_batch_target_bytes);
}

template <typename T>
void removeFromVector(std::vector<T>& vec, const T& value) {
  auto it = std::find(vec.begin(), vec.end(), value);
  if (it != vec.end()) {
    vec.erase(it);
  }
}

bool hasUnsupportedMapKey(const TypePtr& type) {
  switch (type->kind()) {
    case TypeKind::MAP: {
      auto mapType = type->asMap();
      // FlatMapColumnWriter only supports TINYINT, SMALLINT, INTEGER, BIGINT,
      // VARCHAR, VARBINARY as KeyType
      auto keyKind = mapType.keyType()->kind();
      if (keyKind != TypeKind::TINYINT && keyKind != TypeKind::SMALLINT &&
          keyKind != TypeKind::INTEGER && keyKind != TypeKind::BIGINT &&
          keyKind != TypeKind::VARCHAR && keyKind != TypeKind::VARBINARY) {
        return true;
      }
      return hasUnsupportedMapKey(mapType.valueType());
    }
    case TypeKind::ARRAY:
      return hasUnsupportedMapKey(type->asArray().elementType());
    case TypeKind::ROW: {
      auto& rowType = type->asRow();
      for (int i = 0; i < rowType.size(); ++i) {
        if (hasUnsupportedMapKey(rowType.childAt(i))) {
          return true;
        }
      }
      return false;
    }
    default:
      return false;
  }
}

bool hasMapColumns(const RowTypePtr& schema) {
  VLOG(1) << "Checking if schema has map columns";
  for (int i = 0; i < schema->size(); ++i) {
    if (schema->childAt(i)->isMap()) {
      return true;
    }
  }
  return false;
}

bool hasEmptyElement(const RowVectorPtr& data, int columnIndex) {
  auto mapVector = data->childAt(columnIndex)->as<MapVector>();
  if (!mapVector) {
    return true;
  }

  // Check if any map entry is empty (null or size = 0)
  auto sizes = mapVector->sizes();
  for (int j = 0; j < mapVector->size(); ++j) {
    if (mapVector->isNullAt(j) || sizes->as<vector_size_t>()[j] == 0) {
      return true; // Found an empty map
    }
  }
  return false; // No empty maps found
}

} // namespace

void TableEvolutionFuzzer::CoverageAccumulator::add(
    const QueryCoverage& query) {
  ++numQueriesAttempted;
  if (query.countConfigCoverage) {
    configs.numFlatmapEligible += query.flatmapEligible;
    configs.numFlatmapEligibleColumns += query.numFlatmapEligibleColumns;
    for (const auto& type : query.flatmapEligibleKeyTypes) {
      ++configs.flatmapEligibleByKeyType[type];
    }
    for (const auto& type : query.flatmapEligibleValueTypes) {
      ++configs.flatmapEligibleByValueType[type];
    }
    configs.numBucketed += query.bucketed;
    configs.numBucketSelected += query.bucketSelected;
    for (const auto& type : query.bucketColumnTypes) {
      ++configs.bucketColumnsByType[type];
    }
    if (query.bucketed) {
      ++configs.bucketedByColumnCount[query.numBucketColumns];
      auto bucketColumnTypes = query.bucketColumnTypes;
      std::sort(bucketColumnTypes.begin(), bucketColumnTypes.end());
      ++configs.bucketColumnTypeSignaturesByCount[query.numBucketColumns]
                                                 [folly::join(
                                                     "+", bucketColumnTypes)];
    }
    if (query.bucketSelected) {
      ++configs.bucketSelectedByBucketCount[query.bucketCount];
    }
  }

  const auto addRequested = [](const std::vector<std::string>& dimensions,
                               auto& coverageByDimension) {
    for (const auto& dimension : dimensions) {
      ++coverageByDimension[dimension].numRequested;
    }
  };
  const auto addExecuted = [](const std::vector<std::string>& dimensions,
                              auto& coverageByDimension) {
    for (const auto& dimension : dimensions) {
      ++coverageByDimension[dimension].numExecuted;
    }
  };
  const auto addVerified = [](const std::vector<std::string>& dimensions,
                              auto& coverageByDimension) {
    for (const auto& dimension : dimensions) {
      ++coverageByDimension[dimension].numVerified;
    }
  };

  auto& filterCoverage = queryShapes.filters;
  const bool filterRequested =
      query.hasSubfieldFilters || query.hasRemainingFilter;
  if (filterRequested) {
    ++filterCoverage.numRequested;
    filterCoverage.numSubfieldRequested += query.hasSubfieldFilters;
    filterCoverage.numRemainingRequested += query.hasRemainingFilter;
    filterCoverage.numSubfieldAndRemainingRequested +=
        query.hasSubfieldFilters && query.hasRemainingFilter;
    filterCoverage.numSubfieldFilters += query.numSubfieldFilters;
    filterCoverage.numNullAcceptingSubfieldOnNullableInput +=
        !query.nullAcceptingSubfieldFilterTypes.empty();
    addRequested(query.filterTypes, filterCoverage.byType);
    addRequested(query.subfieldFilterTypes, filterCoverage.subfieldByType);
    addRequested(query.remainingFilterTypes, filterCoverage.remainingByType);
    addRequested(query.filterKinds, filterCoverage.byKind);
  }
  if (query.hasFilterOnlyColumns) {
    ++filterCoverage.numFilterOnly;
    filterCoverage.numFilterOnlyColumns += query.numFilterOnlyColumns;
  }

  auto& aggregationCoverage = queryShapes.aggregations;
  if (query.aggregationRequested) {
    ++aggregationCoverage.numRequested;
    addRequested(query.groupingKeyTypes, aggregationCoverage.groupingKeyTypes);
    addRequested(query.aggregateTypes, aggregationCoverage.aggregateTypes);
    addRequested(query.aggregationFunctions, aggregationCoverage.functions);
  }

  auto& flatmapCoverage = queryShapes.flatmapAsStruct;
  if (!query.flatmapAsStructKeyTypes.empty()) {
    ++flatmapCoverage.numSelected;
    flatmapCoverage.numColumns +=
        static_cast<int64_t>(query.flatmapAsStructKeyTypes.size());
    for (const auto& type : query.flatmapAsStructKeyTypes) {
      ++flatmapCoverage.columnsByKeyType[type];
    }
    for (const auto& type : query.flatmapAsStructValueTypes) {
      ++flatmapCoverage.columnsByValueType[type];
    }
  }

  for (const auto& type : query.projectedTypes) {
    ++queryShapes.projectedByType[type];
  }

  if (!query.executionSucceeded) {
    ++numExecutionFailures;
    if (query.failurePhase.empty()) {
      ++failuresByPhase["execution"];
    } else {
      ++failuresByPhase[query.failurePhase];
    }
    return;
  }

  ++numQueriesCompleted;
  numOriginalVerificationsPassed += query.originalVerificationPassed;
  if (query.verificationPassed) {
    ++numVerificationsPassed;
  } else {
    ++numVerificationsFailed;
    if (query.failurePhase.empty()) {
      ++failuresByPhase["verification"];
    } else {
      ++failuresByPhase[query.failurePhase];
    }
  }

  if (filterRequested) {
    ++filterCoverage.numExecuted;
    addExecuted(query.filterTypes, filterCoverage.byType);
    addExecuted(query.subfieldFilterTypes, filterCoverage.subfieldByType);
    addExecuted(query.remainingFilterTypes, filterCoverage.remainingByType);
    addExecuted(query.filterKinds, filterCoverage.byKind);
    if (query.verificationPassed) {
      ++filterCoverage.numVerified;
      addVerified(query.filterTypes, filterCoverage.byType);
      addVerified(query.subfieldFilterTypes, filterCoverage.subfieldByType);
      addVerified(query.remainingFilterTypes, filterCoverage.remainingByType);
      addVerified(query.filterKinds, filterCoverage.byKind);
    }
    const bool remainingFilterEvaluated = query.hasRemainingFilter &&
        query.pushdown.numQueriesWithRemainingFilterEvaluation > 0;
    const bool activated = query.hasSubfieldFilters || remainingFilterEvaluated;
    const bool splitPruned = query.pushdown.skippedSplits > 0;
    const bool stridePruned = query.pushdown.skippedStrides > 0;
    const bool rowsReduced =
        !query.aggregationRequested && query.rowsReducedByPushdown > 0;
    filterCoverage.numRemainingFilterEvaluated += remainingFilterEvaluated;
    filterCoverage.numActivated += activated;
    filterCoverage.numEffective +=
        activated && (splitPruned || stridePruned || rowsReduced);
    filterCoverage.numQueriesWithSplitPruning += splitPruned;
    filterCoverage.numQueriesWithStridePruning += stridePruned;
    filterCoverage.numQueriesWithRowReduction += rowsReduced;
    filterCoverage.numRowsReduced +=
        rowsReduced ? query.rowsReducedByPushdown : 0;

    if (query.subfieldFilterShapes.size() == 1 && !query.hasRemainingFilter) {
      const bool chunksSkipped = query.pushdown.chunkSkippedRows > 0;
      const auto addStatsPruning = [&](StatsPruningCoverage& coverage) {
        ++coverage.numQueries;
        coverage.numWithSkippedFiles += splitPruned;
        coverage.numWithSkippedStrides += stridePruned;
        coverage.numWithSkippedChunks += chunksSkipped;
      };
      const auto& shape = query.subfieldFilterShapes.front();
      addStatsPruning(
          filterCoverage.statsPruningByTypeAndKind[shape.type][shape.kind]);
      if (shape.passesNaN) {
        addStatsPruning(
            filterCoverage.statsPruningOfNaNPassingFilters[shape.kind]);
      }
    }
  }

  if (query.aggregationRequested) {
    ++aggregationCoverage.numExecuted;
    addExecuted(query.groupingKeyTypes, aggregationCoverage.groupingKeyTypes);
    addExecuted(query.aggregateTypes, aggregationCoverage.aggregateTypes);
    addExecuted(query.aggregationFunctions, aggregationCoverage.functions);
    const auto pushdownValues = query.pushdown.numValuesLoadedToValueHook;
    const auto referenceValues = query.reference.numValuesLoadedToValueHook;
    const bool pushdownActivated = pushdownValues > 0;
    const bool referenceActivated = referenceValues > 0;
    aggregationCoverage.numPushdownPlanActivated += pushdownActivated;
    aggregationCoverage.numReferencePlanActivated += referenceActivated;
    aggregationCoverage.numDifferentiallyVerified +=
        pushdownActivated && !referenceActivated && query.verificationPassed;
    aggregationCoverage.numPushdownValuesLoaded += pushdownValues;
    aggregationCoverage.numReferenceValuesLoaded += referenceValues;
  }

  if (!query.flatmapAsStructKeyTypes.empty()) {
    ++flatmapCoverage.numExecuted;
    flatmapCoverage.numVerified += query.verificationPassed;
  }

  addScanStats(query.pushdown, pushdown);
  addScanStats(query.reference, reference);
}

int TableEvolutionFuzzer::adaptiveVectorSizeForBytesPerRow(
    double bytesPerRow,
    int64_t targetBatchBytes) {
  const double safeBytesPerRow = std::max(1.0, bytesPerRow);
  // Clamp as double before narrowing: a large --batch_target_bytes over a tiny
  // per-row cost can exceed INT_MAX, and casting that to int before clamping
  // would be undefined behavior. The clamp bounds are well within int range.
  const double rows = static_cast<double>(targetBatchBytes) / safeBytesPerRow;
  return static_cast<int>(std::clamp<double>(
      rows,
      static_cast<double>(FLAGS_min_adaptive_vector_size),
      static_cast<double>(FLAGS_max_adaptive_vector_size)));
}

TableEvolutionFuzzer::TableEvolutionFuzzer(const Config& config)
    : config_(config),
      vectorFuzzer_(
          makeVectorFuzzerOptions(config.nullRatio, config.dataSpec),
          config.pool) {
  VELOX_CHECK_GT(config_.columnCount, 0);
  VELOX_CHECK_GT(config_.evolutionCount, 0);
  VELOX_CHECK_GT(FLAGS_batches_per_file, 0);
  VELOX_CHECK_GT(FLAGS_batch_target_bytes, 0);
  VELOX_CHECK_GT(FLAGS_min_adaptive_vector_size, 0);
  VELOX_CHECK_GE(
      FLAGS_max_adaptive_vector_size, FLAGS_min_adaptive_vector_size);
}

const std::string& TableEvolutionFuzzer::connectorId() {
  static const std::string connectorId(PlanBuilder::kHiveDefaultConnectorId);
  return connectorId;
}

unsigned TableEvolutionFuzzer::seed() const {
  return currentSeed_;
}

void TableEvolutionFuzzer::setSeed(unsigned seed) {
  runSeed_ = seed;
  applySeed(seed);
}

void TableEvolutionFuzzer::reSeed() {
  applySeed(rng_());
}

void TableEvolutionFuzzer::applySeed(unsigned seed) {
  currentSeed_ = seed;
  rng_.seed(seed);
  vectorFuzzer_.reSeed(rng_());
}

const std::vector<dwio::common::FileFormat>
TableEvolutionFuzzer::parseFileFormats(std::string input) {
  std::vector<std::string> formatsAsStrings;
  folly::split(",", input, formatsAsStrings);
  VELOX_CHECK(!formatsAsStrings.empty(), "No file formats specified");
  std::vector<dwio::common::FileFormat> formats;
  for (const auto& formatAsString : formatsAsStrings) {
    auto format = dwio::common::toFileFormat(formatAsString);
    VELOX_CHECK_NE(
        format,
        dwio::common::FileFormat::UNKNOWN,
        "Config contains UNKNOWN file format");
    formats.push_back(format);
  }
  return formats;
}

namespace {

// Helper function to randomly select aggregates from available columns
// without replacement. Returns a list of aggregate expressions.
void generateAggregatesForColumns(
    const std::vector<int>& availableColumns,
    const std::vector<std::string>& supportedAggFuncs,
    const RowTypePtr& schema,
    FuzzerGenerator& rng,
    std::vector<std::string>& aggregates) {
  if (availableColumns.empty()) {
    return;
  }

  const int numAggregates = std::min(
      static_cast<int>(availableColumns.size()),
      std::min(
          static_cast<int>(5),
          static_cast<int>(
              folly::Random::rand32(1, availableColumns.size() + 1, rng))));

  // Partial Fisher-Yates over a copy: draws numAggregates distinct columns in
  // one pass. The previous rejection loop could spin for a while on the last
  // pick, when only one of the available columns was still unselected.
  std::vector<int> shuffled = availableColumns;
  for (int i = 0; i < numAggregates; ++i) {
    const int pick = i +
        static_cast<int>(folly::Random::rand32(
            static_cast<uint32_t>(shuffled.size() - i), rng));
    std::swap(shuffled[i], shuffled[pick]);
    const auto& aggFunc = supportedAggFuncs[folly::Random::rand32(
        static_cast<uint32_t>(supportedAggFuncs.size()), rng)];
    aggregates.push_back(
        fmt::format(
            "{}({})",
            aggFunc,
            TableEvolutionFuzzer::quoteIdentifier(
                schema->nameOf(shuffled[i]))));
  }
}

// `tableBucketCount' is the bucket count of current table setup when reading.
// `partitionBucketCount' is the bucket count when the partition was written.
// `tableBucketCount' must be a multiple of `partitionBucketCount'.
void buildScanSplitFromTableWriteResult(
    const RowTypePtr& tableSchema,
    const std::vector<column_index_t>& bucketColumnIndices,
    std::optional<int32_t> tableBucket,
    int tableBucketCount,
    int partitionBucketCount,
    dwio::common::FileFormat fileFormat,
    const std::vector<RowVectorPtr>& writeResult,
    std::vector<Split>& splits) {
  if (FLAGS_enable_oom_injection_write_path) {
    return;
  }
  VELOX_CHECK_EQ(writeResult.size(), 1);
  auto* fragments =
      writeResult[0]->childAt(1)->asChecked<SimpleVector<StringView>>();
  for (int i = 1; i < writeResult[0]->size(); ++i) {
    auto fragment = folly::parseJson(std::string_view(fragments->valueAt(i)));
    auto fileName = fragment["fileWriteInfos"][0]["writeFileName"].asString();
    auto hiveSplit = std::make_shared<connector::hive::HiveConnectorSplit>(
        TableEvolutionFuzzer::connectorId(),
        fmt::format("{}/{}", fragment["writePath"].asString(), fileName),
        fileFormat);
    if (!tableBucket.has_value()) {
      splits.emplace_back(std::move(hiveSplit));
      continue;
    }

    auto fileBucketEnd = fileName.find('_');
    VELOX_CHECK_NE(fileBucketEnd, fileName.npos);
    auto fileBucket = folly::to<int32_t>(fileName.substr(0, fileBucketEnd));
    if (*tableBucket % partitionBucketCount != fileBucket) {
      continue;
    }
    hiveSplit->tableBucketNumber = tableBucket;
    if (partitionBucketCount != tableBucketCount) {
      auto& bucketConversion = hiveSplit->bucketConversion.emplace();
      bucketConversion.tableBucketCount = tableBucketCount;
      bucketConversion.partitionBucketCount = partitionBucketCount;
      for (auto bucketColumnIndex : bucketColumnIndices) {
        auto handle = std::make_unique<connector::hive::HiveColumnHandle>(
            tableSchema->nameOf(bucketColumnIndex),
            connector::FileColumnHandle::ColumnType::kRegular,
            tableSchema->childAt(bucketColumnIndex),
            tableSchema->childAt(bucketColumnIndex));
        bucketConversion.bucketColumnHandles.push_back(std::move(handle));
      }
    }
    splits.emplace_back(std::move(hiveSplit));
  }
}

void checkResultsEqual(
    const std::vector<RowVectorPtr>& actual,
    const std::vector<RowVectorPtr>& expected) {
  int actualVectorIndex = 0;
  int expectedVectorIndex = 0;
  int actualRowIndex = 0, expectedRowIndex = 0;
  while (actualVectorIndex < actual.size() &&
         expectedVectorIndex < expected.size()) {
    if (actualRowIndex == actual[actualVectorIndex]->size()) {
      ++actualVectorIndex;
      actualRowIndex = 0;
      continue;
    }
    if (expectedRowIndex == expected[expectedVectorIndex]->size()) {
      ++expectedVectorIndex;
      expectedRowIndex = 0;
      continue;
    }
    VELOX_CHECK(
        actual[actualVectorIndex]->equalValueAt(
            expected[expectedVectorIndex].get(),
            actualRowIndex,
            expectedRowIndex),
        "actualVectorIndex={} actualRowIndex={} expectedVectorIndex={} expectedRowIndex={}\nactual={}\nexpected={}",
        actualVectorIndex,
        actualRowIndex,
        expectedVectorIndex,
        expectedRowIndex,
        actual[actualVectorIndex]->toString(actualRowIndex),
        expected[expectedVectorIndex]->toString(expectedRowIndex));
    ++actualRowIndex;
    ++expectedRowIndex;
  }
  if (actualVectorIndex < actual.size() &&
      actualRowIndex == actual[actualVectorIndex]->size()) {
    ++actualVectorIndex;
    actualRowIndex = 0;
  }
  if (expectedVectorIndex < expected.size() &&
      expectedRowIndex == expected[expectedVectorIndex]->size()) {
    ++expectedVectorIndex;
    expectedRowIndex = 0;
  }
  VELOX_CHECK_EQ(actualVectorIndex, actual.size());
  VELOX_CHECK_EQ(expectedVectorIndex, expected.size());
}

// Draws the filters from 'seed', so that each query shape gets its own
// filters and a run stays reproducible from the fuzzer seed.
common::SubfieldFilters generateSubfieldFilters(
    RowTypePtr& rowType,
    const RowVectorPtr& finalExpectedData,
    uint32_t seed) {
  dwio::common::MutationSpec mutations;
  std::vector<uint64_t> hitRows;

  std::unique_ptr<velox::dwio::common::FilterGenerator> filterGenerator =
      std::make_unique<velox::dwio::common::FilterGenerator>(rowType, seed);

  auto subfieldsVector = filterGenerator->makeFilterables(rowType->size(), 100);

  const auto& filterSpecs =
      filterGenerator->makeRandomSpecs(subfieldsVector, 100);

  return filterGenerator->makeSubfieldFilters(
      filterSpecs, {finalExpectedData}, &mutations, hitRows);
}

// Returns 'range' with each bounded end exclusive half of the time, so that
// 'x > c' and 'x < c' are drawn as well as 'x >= c' and 'x <= c'. Returns null
// for a range whose ends are equal, which stays inclusive so that it is not
// empty by construction.
template <typename T>
std::unique_ptr<common::Filter> withRandomExclusiveBounds(
    const common::FloatingPointRange<T>& range,
    FuzzerGenerator& rng) {
  if (!range.lowerUnbounded() && !range.upperUnbounded() &&
      range.lower() == range.upper()) {
    return nullptr;
  }
  return std::make_unique<common::FloatingPointRange<T>>(
      static_cast<T>(range.lower()),
      range.lowerUnbounded(),
      /*lowerExclusive=*/!range.lowerUnbounded() &&
          folly::Random::oneIn(2, rng),
      static_cast<T>(range.upper()),
      range.upperUnbounded(),
      /*upperExclusive=*/!range.upperUnbounded() &&
          folly::Random::oneIn(2, rng),
      range.testNull());
}

// Gives the REAL and DOUBLE range filters in 'filters' random exclusive bounds.
// See withRandomExclusiveBounds().
void randomizeFloatingPointExclusiveBounds(
    common::SubfieldFilters& filters,
    FuzzerGenerator& rng) {
  for (auto& [subfield, filter] : filters) {
    std::unique_ptr<common::Filter> replacement;
    if (const auto* doubleRange =
            dynamic_cast<const common::FloatingPointRange<double>*>(
                filter.get());
        doubleRange != nullptr) {
      replacement = withRandomExclusiveBounds(*doubleRange, rng);
    } else if (const auto* floatRange =
                   dynamic_cast<const common::FloatingPointRange<float>*>(
                       filter.get());
               floatRange != nullptr) {
      replacement = withRandomExclusiveBounds(*floatRange, rng);
    }
    if (replacement != nullptr) {
      filter = std::move(replacement);
    }
  }
}

// Returns the largest value of top-level column 'column' in 'batches' that is
// neither null nor NaN, or nothing when there is none.
template <typename T>
std::optional<T> maxNumber(
    const std::vector<RowVectorPtr>& batches,
    column_index_t column) {
  std::optional<T> max;
  for (const auto& batch : batches) {
    const auto* values = batch->childAt(column)->as<SimpleVector<T>>();
    VELOX_CHECK_NOT_NULL(values);
    for (vector_size_t row = 0; row < values->size(); ++row) {
      if (values->isNullAt(row)) {
        continue;
      }
      const T value = values->valueAt(row);
      if (!std::isnan(value) && (!max.has_value() || value > *max)) {
        max = value;
      }
    }
  }
  return max;
}

// Returns a filter that accepts only values above 'max', the largest number in
// the column, so only NaN rows pass: Velox orders NaN above every other value.
// The bound is the next larger value, inclusive, because
// FloatingPointRange::testDoubleRange ignores whether a bound is exclusive:
// statistics with maximum 'max' would never rule out 'x > max'. Above +inf the
// bound stays exclusive.
template <typename T>
std::unique_ptr<common::Filter> makeAboveMaxFilter(T max) {
  const T lower = std::nextafter(max, std::numeric_limits<T>::infinity());
  return std::make_unique<common::FloatingPointRange<T>>(
      lower,
      /*lowerUnbounded=*/false,
      /*lowerExclusive=*/lower == max,
      lower,
      /*upperUnbounded=*/true,
      /*upperExclusive=*/false,
      /*nullAllowed=*/false);
}

// A quarter of the time, sets the filter of a random top-level REAL or DOUBLE
// column to accept only values above the column's largest number in
// 'batches', so only NaN rows pass. Statistics may then rule out a file or a
// chunk only when it holds no NaN, and bounds that leave a NaN out lose its
// row. Leaves 'filters' unchanged when no such column holds a number.
void maybeAddAboveMaxFilter(
    const RowTypePtr& rowType,
    const std::vector<RowVectorPtr>& batches,
    common::SubfieldFilters& filters,
    FuzzerGenerator& rng) {
  if (batches.empty() || !folly::Random::oneIn(4, rng)) {
    return;
  }
  std::vector<column_index_t> columns;
  for (column_index_t column = 0; column < rowType->size(); ++column) {
    const auto kind = rowType->childAt(column)->kind();
    if (kind == TypeKind::REAL || kind == TypeKind::DOUBLE) {
      columns.push_back(column);
    }
  }
  if (columns.empty()) {
    return;
  }
  const auto column = columns[folly::Random::rand32(
      static_cast<uint32_t>(columns.size()), rng)];
  std::unique_ptr<common::Filter> filter;
  if (rowType->childAt(column)->kind() == TypeKind::REAL) {
    if (const auto max = maxNumber<float>(batches, column)) {
      filter = makeAboveMaxFilter(*max);
    }
  } else if (const auto max = maxNumber<double>(batches, column)) {
    filter = makeAboveMaxFilter(*max);
  }
  if (filter != nullptr) {
    filters.insert_or_assign(
        common::Subfield(rowType->nameOf(column)), std::move(filter));
  }
}

fuzzer::ExpressionFuzzer::FuzzedExpressionData generateRemainingFilters(
    const TableEvolutionFuzzer::Config& config,
    unsigned currentSeed) {
  // Use ExpressionFuzzer to generate complex expressions, but use the actual
  // data types from finalExpectedData
  // Configure ExpressionFuzzer to generate simpler expressions suitable for
  // filters
  fuzzer::ExpressionFuzzer::Options options;
  options.enableComplexTypes = false; // Disable complex types to avoid issues
  options.enableDecimalType = false; // Disable decimal types
  options.maxLevelOfNesting = 3; // Reduce nesting to avoid complexity
  options.nullRatio = 0.0; // No null values to avoid type resolution issues
  // Only use simple comparison and logical functions suitable for filters
  options.useOnlyFunctions = "eq,neq,lt,lte,gt,gte,and,or,not";
  options.specialForms = "and,or"; // Only simple special forms

  // Skip complex functions that generate unparseable expressions
  options.skipFunctions = {
      "regexp_like",
      "regexp_extract",
      "replace",
      "replace_first",
      "json_format",
      "json_extract",
      "json_parse",
      "from_utf8",
      "to_utf8",
      "reverse",
      "upper",
      "lower",
      "st_coorddim",
      "is_null",
      "is_not_null"};

  auto signatureMap = getVectorFunctionSignatures();

  // Configure VectorFuzzer to avoid null values and use the actual data types
  VectorFuzzer::Options vectorFuzzerOptions;
  vectorFuzzerOptions.nullRatio = 0.0; // No nulls
  vectorFuzzerOptions.vectorSize = 100;
  auto vectorFuzzer =
      std::make_shared<VectorFuzzer>(vectorFuzzerOptions, config.pool);

  fuzzer::ExpressionFuzzer expressionFuzzer(
      signatureMap, currentSeed, vectorFuzzer, options);

  return expressionFuzzer.fuzzExpressions(1);
}

// Generate random aggregation configuration for pushdown testing.
} // namespace

std::vector<std::vector<RowVectorPtr>> TableEvolutionFuzzer::runTaskCursors(
    const std::vector<std::shared_ptr<TaskCursor>>& cursors,
    folly::Executor& executor) {
  std::vector<folly::SemiFuture<std::vector<RowVectorPtr>>> futures;
  for (int i = 0; i < cursors.size(); ++i) {
    auto [taskPromise, future] =
        folly::makePromiseContract<std::vector<RowVectorPtr>>();
    futures.push_back(std::move(future));
    auto cursorPtr = cursors[i];
    auto task = cursorPtr->task();
    executor.add([cursorPtr, task, promise = std::move(taskPromise)]() mutable {
      std::vector<RowVectorPtr> results;
      folly::exception_wrapper error;
      try {
        while (cursorPtr->moveNext()) {
          auto& result = cursorPtr->current();
          result->loadedVector();
          results.push_back(std::move(result));
        }
      } catch (VeloxRuntimeError& e) {
        if (FLAGS_enable_oom_injection_write_path &&
            e.errorCode() == facebook::velox::error_code::kMemCapExceeded &&
            e.message() == ScopedOOMInjector::kErrorMessage) {
          // If we enabled OOM injection we expect the exception thrown by the
          // ScopedOOMInjector.
          LOG(INFO) << "OOM injection triggered in write path: " << e.what();
        } else if (
            FLAGS_enable_oom_injection_read_path &&
            e.errorCode() == facebook::velox::error_code::kMemCapExceeded &&
            e.message() == ScopedOOMInjector::kErrorMessage) {
          // If we enabled OOM injection we expect the exception thrown by the
          // ScopedOOMInjector.
          LOG(INFO) << "OOM injection triggered in read path: " << e.what();
        } else {
          LOG(ERROR) << e.what();
          error = folly::exception_wrapper{std::current_exception()};
        }
      } catch (const std::exception& e) {
        LOG(ERROR) << e.what();
        error = folly::exception_wrapper{std::current_exception()};
      }
      // The caller wakes up when the promise is fulfilled and may then free
      // the pools this task's plan references, so the task must not be
      // destroyed here.
      cursorPtr.reset();
      task.reset();
      if (error) {
        promise.setException(std::move(error));
      } else {
        promise.setValue(std::move(results));
      }
    });
  }
  auto outcomes = folly::collectAll(std::move(futures)).get();
  std::vector<std::vector<RowVectorPtr>> results;
  results.reserve(outcomes.size());
  for (auto& outcome : outcomes) {
    results.push_back(std::move(outcome).value());
  }
  return results;
}

std::string TableEvolutionFuzzer::quoteIdentifier(std::string_view name) {
  std::string quoted;
  quoted.reserve(name.size() + 2);
  quoted.push_back('"');
  for (const char character : name) {
    if (character == '"') {
      quoted.push_back('"');
    }
    quoted.push_back(character);
  }
  quoted.push_back('"');
  return quoted;
}

std::vector<std::string> TableEvolutionFuzzer::quoteIdentifiers(
    const std::vector<std::string>& names) {
  std::vector<std::string> quoted;
  quoted.reserve(names.size());
  for (const auto& name : names) {
    quoted.push_back(quoteIdentifier(name));
  }
  return quoted;
}

// Only generates aggregations that are eligible for pushdown:
// - Supported aggregate functions: min, max, bool_and, bool_or
// - Each column can only be used by at most one aggregate
// - Grouping keys are optional (can be empty for global aggregation)
// - Columns with filters (subfield or remaining) are excluded to enable
// pushdown
std::optional<AggregationConfig>
TableEvolutionFuzzer::generateAggregationConfig(
    const RowTypePtr& schema,
    FuzzerGenerator& rng,
    const std::unordered_set<std::string>& filteredColumns) {
  // List of aggregate functions that support pushdown
  // Note: Excluding 'sum' to avoid integer overflow in fuzzer with random data
  static const std::vector<std::string> supportedNumericAggs = {"min", "max"};
  static const std::vector<std::string> supportedBooleanAggs = {
      "bool_and", "bool_or"};
  static const std::vector<std::string> supportedIntegerAggs = {
      "bitwise_and_agg", "bitwise_or_agg", "bitwise_xor_agg"};

  // Randomly decide number of grouping keys (0 to 2)
  int numGroupingKeys = folly::Random::rand32(3, rng);
  std::vector<std::string> groupingKeys;
  std::unordered_set<int> usedColumnIndices;

  // Select random columns for grouping keys
  for (int i = 0; i < numGroupingKeys && i < schema->size(); ++i) {
    int colIdx = folly::Random::rand32(schema->size(), rng);
    if (usedColumnIndices.count(colIdx) == 0) {
      // Raw, not quoted: PlanBuilder::aggregation resolves grouping keys with a
      // direct field lookup rather than by parsing them as expressions.
      groupingKeys.push_back(schema->nameOf(colIdx));
      usedColumnIndices.insert(colIdx);
    }
  }

  // Generate aggregates on remaining columns
  // For aggregation pushdown to work, each column should only be used once
  // and columns with filters should be excluded
  std::vector<std::string> aggregates;
  std::vector<int> availableNumericColumns;
  std::vector<int> availableIntegerColumns;
  std::vector<int> availableBooleanColumns;
  for (int i = 0; i < schema->size(); ++i) {
    if (usedColumnIndices.count(i) == 0) {
      auto columnName = schema->nameOf(i);
      // Skip columns that have filters (subfield or remaining)
      if (filteredColumns.count(columnName) > 0) {
        continue;
      }

      auto type = schema->childAt(i);
      // Integer types: randomly choose between min/max or bitwise aggregations,
      // which take BIGINT only.
      // Note: Exclude DATE/Interval type as it doesn't support bitwise
      // aggregations
      if ((type->isInteger() || type->isBigint() || type->isSmallint() ||
           type->isTinyint()) &&
          !type->isDate() && !type->isIntervalDayTime() &&
          !type->isIntervalYearMonth()) {
        if (folly::Random::oneIn(2, rng) && type->isBigint()) {
          availableIntegerColumns.push_back(i);
        } else {
          availableNumericColumns.push_back(i);
        }
      }
      // Float types support min/max only
      else if ((type->isReal() || type->isDouble()) && !type->isDecimal()) {
        availableNumericColumns.push_back(i);
      }
      // Boolean types support bool_and/bool_or
      else if (type->isBoolean()) {
        availableBooleanColumns.push_back(i);
      }
    }
  }

  // Need at least one column to aggregate
  if (availableNumericColumns.empty() && availableBooleanColumns.empty() &&
      availableIntegerColumns.empty()) {
    return std::nullopt;
  }

  // Randomly pick columns for aggregates without replacement
  generateAggregatesForColumns(
      availableNumericColumns, supportedNumericAggs, schema, rng, aggregates);
  generateAggregatesForColumns(
      availableBooleanColumns, supportedBooleanAggs, schema, rng, aggregates);
  generateAggregatesForColumns(
      availableIntegerColumns, supportedIntegerAggs, schema, rng, aggregates);

  if (aggregates.empty()) {
    return std::nullopt;
  }

  return AggregationConfig{
      .groupingKeys = std::move(groupingKeys),
      .aggregates = std::move(aggregates)};
}

VectorPtr TableEvolutionFuzzer::liftToType(
    const VectorPtr& input,
    const TypePtr& type) {
  switch (input->typeKind()) {
    case TypeKind::TINYINT: {
      auto* typed = input->asChecked<FlatVector<int8_t>>();
      switch (type->kind()) {
        case TypeKind::TINYINT:
          return input;
        case TypeKind::SMALLINT:
          return liftToPrimitiveType<int16_t>(*typed, type);
        case TypeKind::INTEGER:
          return liftToPrimitiveType<int32_t>(*typed, type);
        case TypeKind::BIGINT:
          return liftToPrimitiveType<int64_t>(*typed, type);
        default:
          VELOX_UNREACHABLE();
      }
    }
    case TypeKind::SMALLINT: {
      auto* typed = input->asChecked<FlatVector<int16_t>>();
      switch (type->kind()) {
        case TypeKind::SMALLINT:
          return input;
        case TypeKind::INTEGER:
          return liftToPrimitiveType<int32_t>(*typed, type);
        case TypeKind::BIGINT:
          return liftToPrimitiveType<int64_t>(*typed, type);
        default:
          VELOX_UNREACHABLE();
      }
    }
    case TypeKind::INTEGER: {
      auto* typed = input->asChecked<FlatVector<int32_t>>();
      switch (type->kind()) {
        case TypeKind::INTEGER:
          return input;
        case TypeKind::BIGINT:
          return liftToPrimitiveType<int64_t>(*typed, type);
        default:
          VELOX_UNREACHABLE();
      }
    }
    case TypeKind::REAL: {
      auto* typed = input->asChecked<FlatVector<float>>();
      switch (type->kind()) {
        case TypeKind::REAL:
          return input;
        case TypeKind::DOUBLE:
          return liftToPrimitiveType<double>(*typed, type);
        default:
          VELOX_UNREACHABLE();
      }
    }
    case TypeKind::ARRAY: {
      VELOX_CHECK_EQ(type->kind(), TypeKind::ARRAY);
      auto* array = input->asChecked<ArrayVector>();
      return std::make_shared<ArrayVector>(
          config_.pool,
          type,
          array->nulls(),
          array->size(),
          array->offsets(),
          array->sizes(),
          liftToType(array->elements(), type->asArray().elementType()));
    }
    case TypeKind::MAP: {
      VELOX_CHECK_EQ(type->kind(), TypeKind::MAP);
      auto& mapType = type->asMap();
      auto* map = input->asChecked<MapVector>();
      return std::make_shared<MapVector>(
          config_.pool,
          type,
          map->nulls(),
          map->size(),
          map->offsets(),
          map->sizes(),
          liftToType(map->mapKeys(), mapType.keyType()),
          liftToType(map->mapValues(), mapType.valueType()));
    }
    case TypeKind::ROW: {
      VELOX_CHECK_EQ(type->kind(), TypeKind::ROW);
      auto& rowType = type->asRow();
      auto* row = input->asChecked<RowVector>();
      auto children = row->children();
      for (int i = 0; i < rowType.size(); ++i) {
        auto& childType = rowType.childAt(i);
        if (i < children.size()) {
          children[i] = liftToType(children[i], childType);
        } else {
          children.push_back(
              BaseVector::createNullConstant(
                  childType, row->size(), config_.pool));
        }
      }
      return std::make_shared<RowVector>(
          config_.pool, type, row->nulls(), row->size(), std::move(children));
    }
    default:
      return input;
  }
}

namespace {
// Returns true when 'name' occurs in 'expr' as a complete identifier token
// rather than as a substring of a longer identifier. Aggregate expressions look
// like "func(name)" and column names are plain identifiers, so this avoids
// false positives such as column "name_4" matching aggregate "min(name_42)".
// Mirrors the word-boundary check in applyRemainingFilters.
bool containsIdentifier(const std::string& expr, const std::string& name) {
  const auto isIdentChar = [](char c) {
    return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_';
  };
  size_t pos = 0;
  while ((pos = expr.find(name, pos)) != std::string::npos) {
    const bool boundedLeft = pos == 0 || !isIdentChar(expr[pos - 1]);
    const size_t end = pos + name.size();
    const bool boundedRight = end >= expr.size() || !isIdentChar(expr[end]);
    if (boundedLeft && boundedRight) {
      return true;
    }
    pos += name.size();
  }
  return false;
}

std::vector<std::string> typeKindsForColumns(
    const RowTypePtr& schema,
    const std::unordered_set<std::string>& columnNames) {
  std::set<std::string> typeKinds;
  for (int i = 0; i < schema->size(); ++i) {
    if (columnNames.count(schema->nameOf(i)) > 0) {
      typeKinds.emplace(schema->childAt(i)->kindName());
    }
  }
  return {typeKinds.begin(), typeKinds.end()};
}

void collectScalarTypeKinds(
    const TypePtr& type,
    std::set<std::string>& typeKinds) {
  if (type->isArray()) {
    collectScalarTypeKinds(type->asArray().elementType(), typeKinds);
    return;
  }
  if (type->isMap()) {
    collectScalarTypeKinds(type->asMap().keyType(), typeKinds);
    collectScalarTypeKinds(type->asMap().valueType(), typeKinds);
    return;
  }
  if (type->isRow()) {
    for (const auto& child : type->asRow().children()) {
      collectScalarTypeKinds(child, typeKinds);
    }
    return;
  }
  typeKinds.emplace(type->kindName());
}

std::vector<std::string> scalarTypeKindsForColumns(
    const RowTypePtr& schema,
    const std::vector<std::string>& columnNames) {
  const std::unordered_set<std::string> selectedColumns(
      columnNames.begin(), columnNames.end());
  const bool readAllColumns = columnNames.empty();
  std::set<std::string> typeKinds;
  for (int i = 0; i < schema->size(); ++i) {
    if (readAllColumns || selectedColumns.count(schema->nameOf(i)) > 0) {
      collectScalarTypeKinds(schema->childAt(i), typeKinds);
    }
  }
  return {typeKinds.begin(), typeKinds.end()};
}

std::vector<std::string> filterKindNames(
    const common::SubfieldFilters& filters,
    bool hasRemainingFilter) {
  std::set<std::string> filterKinds;
  for (const auto& entry : filters) {
    filterKinds.emplace(entry.second->kindName());
  }
  if (hasRemainingFilter) {
    filterKinds.emplace("RemainingExpression");
  }
  return {filterKinds.begin(), filterKinds.end()};
}

bool containsNull(const VectorPtr& vector) {
  if (!vector->mayHaveNulls()) {
    return false;
  }
  for (vector_size_t row = 0; row < vector->size(); ++row) {
    if (vector->isNullAt(row)) {
      return true;
    }
  }
  return false;
}

std::vector<std::string> nullAcceptingSubfieldFilterTypeKinds(
    const RowTypePtr& schema,
    const RowVectorPtr& data,
    const common::SubfieldFilters& filters) {
  std::set<std::string> typeKinds;
  for (const auto& [subfield, filter] : filters) {
    if (!filter->testNull()) {
      continue;
    }
    const auto values =
        dwio::common::getChildBySubfield(data.get(), subfield, schema);
    if (containsNull(values)) {
      typeKinds.emplace(values->type()->kindName());
    }
  }
  return {typeKinds.begin(), typeKinds.end()};
}

// Describes each filter in 'filters' by the type of the top-level column it
// filters, its kind, and whether NaN passes it.
std::vector<TableEvolutionFuzzer::SubfieldFilterShape> subfieldFilterShapes(
    const RowTypePtr& schema,
    const common::SubfieldFilters& filters) {
  std::vector<TableEvolutionFuzzer::SubfieldFilterShape> shapes;
  shapes.reserve(filters.size());
  for (const auto& [subfield, filter] : filters) {
    const auto* field = dynamic_cast<const common::Subfield::NestedField*>(
        subfield.path().at(0).get());
    VELOX_CHECK_NOT_NULL(field, "Unexpected subfield: {}", subfield.toString());
    const auto& type = schema->findChild(field->name());
    bool passesNaN{false};
    if (type->kind() == TypeKind::REAL) {
      passesNaN = filter->testFloat(std::numeric_limits<float>::quiet_NaN());
    } else if (type->kind() == TypeKind::DOUBLE) {
      passesNaN = filter->testDouble(std::numeric_limits<double>::quiet_NaN());
    }
    shapes.push_back(
        {.type = type->kindName(),
         .kind = std::string(filter->kindName()),
         .passesNaN = passesNaN});
  }
  return shapes;
}

std::vector<std::string> aggregateFunctionNames(
    const AggregationConfig& aggregationConfig) {
  std::set<std::string> functions;
  for (const auto& aggregate : aggregationConfig.aggregates) {
    const auto openParenthesis = aggregate.find('(');
    VELOX_CHECK_NE(
        openParenthesis,
        std::string::npos,
        "Aggregate expression has no function call: {}",
        aggregate);
    functions.emplace(aggregate.substr(0, openParenthesis));
  }
  return {functions.begin(), functions.end()};
}

std::vector<std::string> aggregateInputTypeKinds(
    const RowTypePtr& schema,
    const AggregationConfig& aggregationConfig) {
  std::set<std::string> typeKinds;
  for (int i = 0; i < schema->size(); ++i) {
    const auto& columnName = schema->nameOf(i);
    if (std::any_of(
            aggregationConfig.aggregates.begin(),
            aggregationConfig.aggregates.end(),
            [&](const auto& aggregate) {
              return containsIdentifier(aggregate, columnName);
            })) {
      typeKinds.emplace(schema->childAt(i)->kindName());
    }
  }
  return {typeKinds.begin(), typeKinds.end()};
}

std::vector<std::string> groupingKeyTypeKinds(
    const RowTypePtr& schema,
    const AggregationConfig& aggregationConfig) {
  const std::unordered_set<std::string> groupingKeys(
      aggregationConfig.groupingKeys.begin(),
      aggregationConfig.groupingKeys.end());
  return typeKindsForColumns(schema, groupingKeys);
}

void addTypeEvolution(
    const TypePtr& previous,
    const TypePtr& current,
    std::string_view position,
    TableEvolutionFuzzer::ConfigCoverage& coverage) {
  if (previous->kind() != current->kind()) {
    ++coverage.numTypeTransitions;
    ++coverage.schemaEvolutionByType[fmt::format(
        "{}->{}", previous->kindName(), current->kindName())];
    ++coverage.schemaEvolutionByPosition[std::string(position)];
    return;
  }

  if (previous->isArray()) {
    addTypeEvolution(
        previous->asArray().elementType(),
        current->asArray().elementType(),
        "arrayElement",
        coverage);
    return;
  }
  if (previous->isMap()) {
    addTypeEvolution(
        previous->asMap().keyType(),
        current->asMap().keyType(),
        "mapKey",
        coverage);
    addTypeEvolution(
        previous->asMap().valueType(),
        current->asMap().valueType(),
        "mapValue",
        coverage);
    return;
  }
  if (previous->isRow()) {
    const auto& previousRow = previous->asRow();
    const auto& currentRow = current->asRow();
    const auto commonSize = std::min(previousRow.size(), currentRow.size());
    for (uint32_t i = 0; i < commonSize; ++i) {
      addTypeEvolution(
          previousRow.childAt(i), currentRow.childAt(i), "rowField", coverage);
    }
    for (uint32_t i = commonSize; i < currentRow.size(); ++i) {
      ++coverage.numAddedFields;
      ++coverage.schemaEvolutionByType[fmt::format(
          "ADDED->{}", currentRow.childAt(i)->kindName())];
      ++coverage.schemaEvolutionByPosition["rowField"];
    }
  }
}

} // namespace

std::vector<std::string>
TableEvolutionFuzzer::aggregationBlockingProjectExpressions(
    const RowTypePtr& schema,
    const AggregationConfig& aggregationConfig) {
  std::vector<std::string> expressions;
  expressions.reserve(schema->size());
  for (int i = 0; i < schema->size(); ++i) {
    const auto& name = schema->nameOf(i);
    const bool isAggregateInput = std::any_of(
        aggregationConfig.aggregates.begin(),
        aggregationConfig.aggregates.end(),
        [&](const auto& aggregate) {
          return containsIdentifier(aggregate, name);
        });
    const auto quotedName = quoteIdentifier(name);
    if (isAggregateInput) {
      expressions.push_back(
          fmt::format(
              "if({0} is null, cast(null as {1}), {0}) as {0}",
              quotedName,
              schema->childAt(i)->toString()));
    } else {
      expressions.push_back(quotedName);
    }
  }
  return expressions;
}

void TableEvolutionFuzzer::CoverageAccumulator::addSchemaEvolution(
    const RowTypePtr& previous,
    const RowTypePtr& current) {
  addTypeEvolution(previous, current, "topLevel", configs);
}

bool TableEvolutionFuzzer::isColumnUsedByAggregation(
    const std::string& columnName,
    const AggregationConfig& aggregationConfig) {
  for (const auto& groupingKey : aggregationConfig.groupingKeys) {
    if (groupingKey == columnName) {
      return true;
    }
  }
  for (const auto& aggregate : aggregationConfig.aggregates) {
    if (containsIdentifier(aggregate, columnName)) {
      return true;
    }
  }
  return false;
}

folly::F14FastSet<std::string> TableEvolutionFuzzer::selectFilterOnlyColumns(
    const RowTypePtr& schema,
    const std::unordered_set<std::string>& filteredColumns,
    const std::vector<column_index_t>& bucketColumnIndices,
    const std::vector<RowTypePtr>& perEvolutionSchemas,
    const std::optional<AggregationConfig>& aggregationConfig,
    FuzzerGenerator& rng) {
  folly::F14FastSet<std::string> bucketColumnNames;
  for (const auto bucketColumnIndex : bucketColumnIndices) {
    bucketColumnNames.insert(schema->nameOf(bucketColumnIndex));
  }
  folly::F14FastSet<std::string> droppedColumns;
  for (int i = 0; i < schema->size(); ++i) {
    const auto& name = schema->nameOf(i);
    if (filteredColumns.count(name) == 0) {
      continue;
    }
    // Skip map columns: a filtered map column is read in flatmap-as-struct mode
    // (buildFlatmapAsStructSchema swaps its type to a struct in the output
    // schema) and its filter is a map key/value subfield filter. Dropping it
    // filter-only makes the two oracle plans read it through divergent paths --
    // the pushdown plan pushes the subfield filter onto the struct-read column,
    // while the FilterNode plan realizes the filter as a node and then projects
    // the column away -- so their results can disagree.
    if (schema->childAt(i)->isMap()) {
      continue;
    }
    if (bucketColumnNames.count(name) > 0) {
      continue;
    }
    // Columns evolve positionally; index 'i' in the final schema corresponds to
    // index 'i' in every earlier setup that has that position. Skip columns
    // whose type differs across setups: the selective reader applies coercion
    // for evolved columns differently when a column is filter-only versus also
    // projected, which would make the pushdown-vs-FilterNode oracle diverge.
    bool typeStableAcrossSetups = true;
    for (const auto& evolutionSchema : perEvolutionSchemas) {
      if (i >= evolutionSchema->size() ||
          !evolutionSchema->childAt(i)->equivalent(*schema->childAt(i))) {
        typeStableAcrossSetups = false;
        break;
      }
    }
    if (!typeStableAcrossSetups) {
      continue;
    }
    if (aggregationConfig.has_value() &&
        isColumnUsedByAggregation(name, *aggregationConfig)) {
      continue;
    }
    if (folly::Random::oneIn(2, rng)) {
      droppedColumns.insert(name);
    }
  }
  return droppedColumns;
}

std::vector<std::string> TableEvolutionFuzzer::projectedColumnNames(
    const RowTypePtr& schema,
    const folly::F14FastSet<std::string>& droppedColumns) {
  std::vector<std::string> outputColumnNames;
  for (int i = 0; i < schema->size(); ++i) {
    const auto& name = schema->nameOf(i);
    if (droppedColumns.count(name) == 0) {
      outputColumnNames.push_back(name);
    }
  }
  return outputColumnNames;
}

void TableEvolutionFuzzer::run() {
  ++numIterations_;
  ScopedOOMInjector oomInjectorWritePath(
      [this]() -> bool { return folly::Random::oneIn(10, rng_); },
      10); // Check the condition every 10 ms.
  if (FLAGS_enable_oom_injection_write_path) {
    oomInjectorWritePath.enable();
  }

  // Step 1: Randomly decide whether to generate remaining filters (50% chance)
  bool shouldGenerateRemainingFilters = folly::Random::oneIn(2, rng_);

  fuzzer::ExpressionFuzzer::FuzzedExpressionData generatedRemainingFilters;
  std::vector<std::string> additionalColumnNames;
  std::vector<TypePtr> additionalColumnTypes;
  additionalColumnNames.reserve(config_.additionalColumns.size());
  additionalColumnTypes.reserve(config_.additionalColumns.size());
  for (const auto& [name, type] : config_.additionalColumns) {
    additionalColumnNames.push_back(name);
    additionalColumnTypes.push_back(type);
  }

  if (shouldGenerateRemainingFilters) {
    // Generate remaining filters and extract new columns
    generatedRemainingFilters = generateRemainingFilters(config_, currentSeed_);

    VLOG(1) << "Generated remaining filters from expression fuzzer: "
            << generatedRemainingFilters.expressions[0]->toString();

    // Extract all columns from generatedRemainingFilters.inputType
    if (generatedRemainingFilters.inputType) {
      for (int i = 0; i < generatedRemainingFilters.inputType->size(); ++i) {
        const auto& columnName = generatedRemainingFilters.inputType->nameOf(i);
        additionalColumnNames.push_back(columnName);
        additionalColumnTypes.push_back(
            generatedRemainingFilters.inputType->childAt(i));
      }
    }

    if (!additionalColumnNames.empty()) {
      VLOG(1)
          << "Found " << additionalColumnNames.size()
          << " columns from generateRemainingFilters, will add to schema evolution";
    }
  } else {
    VLOG(1) << "Skipping remaining filter generation (50% randomization)";
  }

  // Step 2: Test setup and bucketColumnIndices generation with additional
  // columns
  auto bucketColumnIndices = generateBucketColumnIndices();

  // Track column name mappings during evolution
  std::unordered_map<std::string, std::string> columnNameMapping;
  for (const auto& columnName : additionalColumnNames) {
    columnNameMapping[columnName] = columnName; // Initially map to itself
  }

  auto testSetups = makeSetups(
      bucketColumnIndices,
      additionalColumnNames,
      additionalColumnTypes,
      &columnNameMapping);

  // Step 3: Create and execute write tasks
  auto tableOutputRootDir = TempDirectoryPath::create();
  std::vector<std::shared_ptr<TaskCursor>> writeTasks(
      2 * config_.evolutionCount - 1);
  std::vector<RowVectorPtr> finalExpectedBatches;
  std::vector<RowVectorPtr> originalBatches;

  folly::F14FastMap<int, folly::F14FastSet<std::string>> globalMapColumnKeys;
  std::vector<int> globallyConsistentColumnIndexVector;

  createWriteTasks(
      testSetups,
      bucketColumnIndices,
      tableOutputRootDir->getPath(),
      writeTasks,
      finalExpectedBatches,
      originalBatches,
      globalMapColumnKeys,
      globallyConsistentColumnIndexVector);

  auto executor = folly::getGlobalCPUExecutor();
  auto writeResults = runTaskCursors(writeTasks, *executor);
  ++coverageStats_.numTablesWritten;

  if (config_.generatedFilesValidator) {
    auto [actualSplits, expectedSplits] = createScanSplitsFromWriteResults(
        writeResults,
        testSetups,
        bucketColumnIndices,
        /*selectedBucket=*/std::nullopt);
    auto generatedFiles = extractInputFiles(actualSplits);
    auto expectedFiles = extractInputFiles(expectedSplits);
    generatedFiles.insert(
        generatedFiles.end(), expectedFiles.begin(), expectedFiles.end());
    std::sort(
        generatedFiles.begin(),
        generatedFiles.end(),
        [](const auto& lhs, const auto& rhs) {
          if (lhs.path != rhs.path) {
            return lhs.path < rhs.path;
          }
          return lhs.format < rhs.format;
        });
    generatedFiles.erase(
        std::unique(
            generatedFiles.begin(),
            generatedFiles.end(),
            [](const auto& lhs, const auto& rhs) {
              return lhs.path == rhs.path && lhs.format == rhs.format;
            }),
        generatedFiles.end());
    config_.generatedFilesValidator(generatedFiles);
  }

  // Merge the final setup's batches into one vector, once, just before the
  // query-shape loop that uses it to generate subfield filters over every row.
  const RowVectorPtr finalExpectedData =
      fuzzer::mergeRowVectors(finalExpectedBatches, config_.pool);

  // Step 4: Amortize the expensive write by running many query shapes over the
  // same files. Each shape independently draws a fresh query (subfield filters,
  // remaining-filter application, dropped filter-only columns, aggregation
  // config, flatmap-as-struct read schema) and rebuilds the scan splits from
  // the existing write results (no rewrite), then compares the pushdown plan
  // against the FilterNode reference plan over the SAME files.
  for (int shape = 0; shape < kQueryShapesPerFile; ++shape) {
    VLOG(1) << "Running query shape " << shape;
    runQueryShape(
        writeResults,
        testSetups,
        bucketColumnIndices,
        finalExpectedData,
        originalBatches,
        globalMapColumnKeys,
        globallyConsistentColumnIndexVector,
        /*countConfigCoverage=*/shape == 0,
        shouldGenerateRemainingFilters,
        generatedRemainingFilters,
        columnNameMapping,
        *executor);
  }
}

RowTypePtr TableEvolutionFuzzer::readInputFileSchema(
    const InputFile& inputFile) const {
  dwio::common::ReaderOptions readerOptions(config_.pool);
  readerOptions.setFileFormat(inputFile.format);
  auto uniqueReadFile = filesystems::getFileSystem(inputFile.path, nullptr)
                            ->openFileForRead(inputFile.path);
  std::shared_ptr<ReadFile> readFile{std::move(uniqueReadFile)};
  auto input = std::make_unique<dwio::common::BufferedInput>(
      readFile, FileIoContext{.pool = &readerOptions.memoryPool()});
  auto readerFactory = dwio::common::getReaderFactory(inputFile.format);
  VELOX_CHECK_NOT_NULL(
      readerFactory,
      "No reader factory registered for the format of {}",
      inputFile.path);
  auto reader = readerFactory->createReader(std::move(input), readerOptions);
  VELOX_CHECK_NOT_NULL(reader, "Could not open {}", inputFile.path);
  return reader->rowType();
}

std::pair<std::vector<Split>, std::vector<Split>>
TableEvolutionFuzzer::makeInputFileSplits(const InputFile& inputFile) const {
  auto makeSplit = [&] { return Split(makeInputFileSplit(inputFile)); };
  std::vector<Split> actualSplits;
  std::vector<Split> expectedSplits;
  actualSplits.push_back(makeSplit());
  expectedSplits.push_back(makeSplit());
  return {std::move(actualSplits), std::move(expectedSplits)};
}

std::shared_ptr<connector::hive::HiveConnectorSplit>
TableEvolutionFuzzer::makeInputFileSplit(const InputFile& inputFile) const {
  const uint64_t length = FLAGS_input_file_max_bytes > 0
      ? static_cast<uint64_t>(FLAGS_input_file_max_bytes)
      : std::numeric_limits<uint64_t>::max();
  return std::make_shared<connector::hive::HiveConnectorSplit>(
      connectorId(), inputFile.path, inputFile.format, /*start=*/0, length);
}

RowVectorPtr TableEvolutionFuzzer::readInputFileSample(
    const InputFile& inputFile,
    const RowTypePtr& schema,
    int32_t maxRows) const {
  CursorParameters params;
  params.serialExecution = true;
  params.planNode = PlanBuilder().tableScan(schema).planNode();

  auto cursor = TaskCursor::create(params);
  // Same range the plan scans use, so the values the filters are built from
  // come from the rows those scans will actually see.
  cursor->task()->addSplit("0", Split(makeInputFileSplit(inputFile)));
  cursor->task()->noMoreSplits("0");

  std::vector<RowVectorPtr> batches;
  int32_t rows = 0;
  while (rows < maxRows && cursor->moveNext()) {
    auto batch = cursor->current();
    rows += batch->size();
    // Copy: the cursor reuses its output vector across calls.
    batches.push_back(
        std::static_pointer_cast<RowVector>(
            BaseVector::copy(*batch, config_.pool)));
  }
  // Unconditional: stopping at maxRows leaves the task running, and cancelling
  // one that already reached the end of its splits is a no-op.
  cursor->task()->requestCancel().wait();

  if (batches.empty()) {
    return nullptr;
  }
  return fuzzer::mergeRowVectors(batches, config_.pool);
}

bool TableEvolutionFuzzer::runOnInputFile(
    const InputFile& inputFile,
    std::chrono::steady_clock::time_point deadline) {
  ++numIterations_;
  inputFile_ = &inputFile;
  SCOPE_EXIT {
    inputFile_ = nullptr;
  };

  const auto schema = readInputFileSchema(inputFile);
  // A sampled warehouse file can hold no columns, or no rows, and neither is a
  // fuzzer finding: there is no query shape to build and nothing for the two
  // plans to disagree about. Report it as skipped so the caller stops rather
  // than failing the sample or re-reading the same empty file until its
  // deadline.
  if (schema->size() == 0) {
    LOG(WARNING) << "Skipping input file with no columns: " << inputFile.path;
    return false;
  }
  LOG(INFO) << "Input file " << inputFile.path << " schema "
            << schema->toString();

  const RowVectorPtr finalExpectedData =
      readInputFileSample(inputFile, schema, FLAGS_input_file_sample_rows);
  if (finalExpectedData == nullptr) {
    LOG(WARNING) << "Skipping input file with no rows: " << inputFile.path;
    return false;
  }

  // One setup, matching the file: no evolution, no bucketing. Both plans then
  // read the same splits and the comparison isolates the plan difference.
  std::vector<Setup> testSetups{
      Setup{schema, /*log2BucketCount=*/0, inputFile.format}};
  const std::vector<column_index_t> bucketColumnIndices;

  // Flatmap-as-struct reading needs the key sets the writer observed, which
  // are only collected while writing. Left empty, so map columns are read as
  // maps.
  const folly::F14FastMap<int, folly::F14FastSet<std::string>>
      globalMapColumnKeys;
  const std::vector<int> globallyConsistentColumnIndexVector;

  const fuzzer::ExpressionFuzzer::FuzzedExpressionData noRemainingFilters;
  const std::unordered_map<std::string, std::string> noColumnNameMapping;
  const std::vector<std::vector<RowVectorPtr>> noWriteResults;

  auto executor = folly::getGlobalCPUExecutor();
  for (int shape = 0; shape < FLAGS_input_file_query_shapes; ++shape) {
    if (shape > 0 && std::chrono::steady_clock::now() >= deadline) {
      LOG(INFO) << "Deadline reached after " << shape << " query shapes";
      break;
    }
    VLOG(1) << "Running query shape " << shape;
    runQueryShape(
        noWriteResults,
        testSetups,
        bucketColumnIndices,
        finalExpectedData,
        /*originalBatches=*/{},
        globalMapColumnKeys,
        globallyConsistentColumnIndexVector,
        /*countConfigCoverage=*/shape == 0,
        /*shouldGenerateRemainingFilters=*/false,
        noRemainingFilters,
        noColumnNameMapping,
        *executor);
  }
  return true;
}

void TableEvolutionFuzzer::runQueryShape(
    const std::vector<std::vector<RowVectorPtr>>& writeResults,
    const std::vector<Setup>& testSetups,
    const std::vector<column_index_t>& bucketColumnIndices,
    const RowVectorPtr& finalExpectedData,
    const std::vector<RowVectorPtr>& originalBatches,
    const folly::F14FastMap<int, folly::F14FastSet<std::string>>&
        globalMapColumnKeys,
    const std::vector<int>& globallyConsistentColumnIndexVector,
    bool countConfigCoverage,
    bool shouldGenerateRemainingFilters,
    const fuzzer::ExpressionFuzzer::FuzzedExpressionData&
        generatedRemainingFilters,
    const std::unordered_map<std::string, std::string>& columnNameMapping,
    folly::Executor& executor) {
  readSessionProperties_ = config_.extraReadSessionProperties
      ? config_.extraReadSessionProperties(rng_)
      : std::pair<
            std::unordered_map<std::string, std::string>,
            std::unordered_map<std::string, std::string>>{};

  // Rebuild the scan splits per shape: makeScanTask moves them, and a fresh
  // bucket selection lets shapes exercise different buckets. This only
  // reconstructs Split objects from the existing write results; it does not
  // rewrite any files.
  std::optional<int32_t> selectedBucket;
  if (!bucketColumnIndices.empty()) {
    selectedBucket =
        folly::Random::rand32(testSetups.back().bucketCount(), rng_);
    VLOG(1) << "selectedBucket=" << *selectedBucket;
  }

  // There are no write results to rebuild from when running against a file
  // that was not written here; both plans read that one file.
  auto [actualSplits, expectedSplits] = inputFile_ != nullptr
      ? makeInputFileSplits(*inputFile_)
      : createScanSplitsFromWriteResults(
            writeResults, testSetups, bucketColumnIndices, selectedBucket);
  const auto pushdownFiles = extractInputFiles(actualSplits);
  const auto referenceFiles = extractInputFiles(expectedSplits);

  // Step 5: Setup scan tasks with filters and optional aggregation pushdown
  auto rowType = testSetups.back().schema;
  PushdownConfig pushdownConfig;

  // Generate subfield filters first
  pushdownConfig.subfieldFiltersMap =
      generateSubfieldFilters(rowType, finalExpectedData, rng_());

  // Draws the shapes FilterGenerator does not make from a generator of their
  // own, so that they leave its draws unchanged.
  FuzzerGenerator filterShapeRng(rng_());
  randomizeFloatingPointExclusiveBounds(
      pushdownConfig.subfieldFiltersMap, filterShapeRng);
  if (config_.dataSpec.includeNaN) {
    const std::vector<RowVectorPtr> finalBatches{finalExpectedData};
    maybeAddAboveMaxFilter(
        rowType,
        originalBatches.empty() ? finalBatches : originalBatches,
        pushdownConfig.subfieldFiltersMap,
        filterShapeRng);
  }

  // Extract field names used by subfield filters to avoid conflicts
  std::unordered_set<std::string> subfieldFilteredFields;
  for (const auto& [subfield, filter] : pushdownConfig.subfieldFiltersMap) {
    auto fieldName = subfield.toString();
    VLOG(1) << "Raw subfield: " << fieldName << ' ' << filter->toString();
    // Extract the root field name (before any nested access)
    const size_t dotPos = fieldName.find('.');
    if (dotPos != std::string::npos) {
      fieldName = fieldName.substr(0, dotPos);
      VLOG(1) << "Subfield filter targets field: " << fieldName;
    }
    subfieldFilteredFields.insert(fieldName);
  }

  // Apply generated remaining filters with updated column names, avoiding
  // conflicts
  if (shouldGenerateRemainingFilters) {
    // Apply generated remaining filters
    applyRemainingFilters(
        generatedRemainingFilters,
        columnNameMapping,
        pushdownConfig,
        subfieldFilteredFields);
  }

  // Collect all filtered columns (both subfield and remaining filters)
  std::unordered_set<std::string> allFilteredColumns = subfieldFilteredFields;
  std::unordered_set<std::string> remainingFilteredFields;

  // Extract columns from remaining filter if present
  if (!pushdownConfig.remainingFilter.empty()) {
    for (const auto& name : rowType->names()) {
      // Check if the column name appears in the remaining filter
      if (containsIdentifier(pushdownConfig.remainingFilter, name)) {
        allFilteredColumns.insert(name);
        remainingFilteredFields.insert(name);
      }
    }
  }

  // Enable aggregation testing
  std::optional<AggregationConfig> aggConfig;
  bool shouldTestAggregation =
      folly::Random::oneIn(FLAGS_aggregation_pushdown_frequency, rng_);
  if (shouldTestAggregation) {
    aggConfig = generateAggregationConfig(rowType, rng_, allFilteredColumns);
    if (aggConfig.has_value()) {
      VLOG(1) << "Testing aggregation pushdown with grouping keys: ["
              << folly::join(", ", aggConfig->groupingKeys)
              << "] and aggregates: ["
              << folly::join(", ", aggConfig->aggregates) << "]";
    } else {
      VLOG(1) << "Could not generate valid aggregation configuration";
      aggConfig = std::nullopt;
    }
  }

  // Read a random subset of the filtered columns filter-only (drop them from
  // the scan output while still filtering on them) to exercise the selective
  // reader's filter-only column path.
  std::vector<RowTypePtr> perEvolutionSchemas;
  perEvolutionSchemas.reserve(testSetups.size());
  for (const auto& setup : testSetups) {
    perEvolutionSchemas.emplace_back(setup.schema);
  }
  const folly::F14FastSet<std::string> droppedColumns = selectFilterOnlyColumns(
      rowType,
      allFilteredColumns,
      bucketColumnIndices,
      perEvolutionSchemas,
      aggConfig,
      rng_);
  if (!droppedColumns.empty()) {
    VLOG(1) << "Dropping filter-only columns from scan output: ["
            << folly::join(", ", droppedColumns) << "]";
  }
  const std::vector<std::string> outputColumnNames =
      projectedColumnNames(rowType, droppedColumns);

  // Decide the flatmap-as-struct read schema once and share it across both
  // plans. buildFlatmapAsStructSchema draws an rng coin per compatible map
  // column; computing it separately per plan could make the pushdown and
  // FilterNode plans disagree on a column's read mode (MAP vs struct).
  const bool flatmapEligible = std::any_of(
      globallyConsistentColumnIndexVector.begin(),
      globallyConsistentColumnIndexVector.end(),
      [&](int columnIndex) {
        const auto keys = globalMapColumnKeys.find(columnIndex);
        return keys != globalMapColumnKeys.end() && !keys->second.empty();
      });
  auto flatMapSelection = buildFlatmapAsStructSchema(
      rowType, globalMapColumnKeys, globallyConsistentColumnIndexVector);
  const auto& fullOutSchema = flatMapSelection.outputSchema;

  std::vector<std::shared_ptr<TaskCursor>> scanTasks(2);
  // actual: TableScan -> Aggregation (allows pushdown)
  pushdownConfig.aggregationConfig = aggConfig;
  scanTasks[0] = makeScanTask(
      rowType,
      std::move(actualSplits),
      pushdownConfig,
      false,
      false, // insertProjectToBlockPushdown
      fullOutSchema,
      outputColumnNames,
      readSessionProperties_.first);

  // expected: TableScan -> Project -> Aggregation (blocks pushdown)
  // Insert a Project node to prevent aggregation pushdown
  pushdownConfig.aggregationConfig = aggConfig;
  scanTasks[1] = makeScanTask(
      rowType,
      std::move(expectedSplits),
      pushdownConfig,
      true,
      true, // insertProjectToBlockPushdown
      fullOutSchema,
      outputColumnNames,
      readSessionProperties_.second);

  const bool originalOracleAvailable = inputFile_ == nullptr &&
      !FLAGS_enable_oom_injection_write_path &&
      !FLAGS_enable_oom_injection_read_path;
  if (originalOracleAvailable) {
    scanTasks.emplace_back(makeValuesTask(
        selectRowsForBucket(
            originalBatches,
            bucketColumnIndices,
            selectedBucket,
            testSetups.back().bucketCount()),
        rowType,
        pushdownConfig,
        flatMapSelection,
        outputColumnNames));
  }

  ScopedOOMInjector oomInjectorReadPath(
      [this]() -> bool { return folly::Random::oneIn(10, rng_); },
      10); // Check the condition every 10 ms.
  if (FLAGS_enable_oom_injection_read_path) {
    oomInjectorReadPath.enable();
  }

  std::vector<std::string> flatmapEligibleKeyTypes;
  std::vector<std::string> flatmapEligibleValueTypes;
  std::vector<std::string> flatmapAsStructKeyTypes;
  std::vector<std::string> flatmapAsStructValueTypes;
  for (uint32_t i = 0; i < rowType->size(); ++i) {
    if (!rowType->childAt(i)->isMap()) {
      continue;
    }
    const auto& mapType = rowType->childAt(i)->asMap();
    const auto columnIndex = static_cast<int>(i);
    const auto keys = globalMapColumnKeys.find(columnIndex);
    const bool columnEligible =
        std::find(
            globallyConsistentColumnIndexVector.begin(),
            globallyConsistentColumnIndexVector.end(),
            columnIndex) != globallyConsistentColumnIndexVector.end() &&
        keys != globalMapColumnKeys.end() && !keys->second.empty();
    if (columnEligible) {
      flatmapEligibleKeyTypes.emplace_back(mapType.keyType()->kindName());
      flatmapEligibleValueTypes.emplace_back(mapType.valueType()->kindName());
    }
    if (fullOutSchema->childAt(i)->isRow()) {
      flatmapAsStructKeyTypes.emplace_back(mapType.keyType()->kindName());
      flatmapAsStructValueTypes.emplace_back(mapType.valueType()->kindName());
    }
  }

  std::vector<std::string> bucketColumnTypes;
  bucketColumnTypes.reserve(bucketColumnIndices.size());
  for (const auto columnIndex : bucketColumnIndices) {
    bucketColumnTypes.emplace_back(rowType->childAt(columnIndex)->kindName());
  }

  VLOG(1) << "ScanCoverage[context]:"
          << " subfieldFilters=" << pushdownConfig.subfieldFiltersMap.size()
          << " remainingFilter=" << !pushdownConfig.remainingFilter.empty()
          << " aggFunctions="
          << (aggConfig ? folly::join(",", aggConfig->aggregates) : "none")
          << " groupKeys="
          << (aggConfig ? folly::join(",", aggConfig->groupingKeys) : "none")
          << " filterOnlyCols=" << droppedColumns.size() << " bucket="
          << (selectedBucket ? std::to_string(*selectedBucket) : "none");

  // Step 6: Execute scan tasks and verify results
  const bool collectCoverage = !FLAGS_enable_oom_injection_write_path &&
      !FLAGS_enable_oom_injection_read_path;
  auto filterTypes = typeKindsForColumns(rowType, allFilteredColumns);
  auto subfieldFilterTypes =
      typeKindsForColumns(rowType, subfieldFilteredFields);
  auto remainingFilterTypes =
      typeKindsForColumns(rowType, remainingFilteredFields);
  auto filterKinds = filterKindNames(
      pushdownConfig.subfieldFiltersMap,
      !pushdownConfig.remainingFilter.empty());
  auto nullAcceptingSubfieldFilterTypes = nullAcceptingSubfieldFilterTypeKinds(
      rowType, finalExpectedData, pushdownConfig.subfieldFiltersMap);
  auto groupingKeyTypes = aggConfig.has_value()
      ? groupingKeyTypeKinds(rowType, *aggConfig)
      : std::vector<std::string>{};
  auto aggregateTypes = aggConfig.has_value()
      ? aggregateInputTypeKinds(rowType, *aggConfig)
      : std::vector<std::string>{};
  auto aggregationFunctions = aggConfig.has_value()
      ? aggregateFunctionNames(*aggConfig)
      : std::vector<std::string>{};
  auto projectedTypes = scalarTypeKindsForColumns(rowType, outputColumnNames);
  const auto numFlatmapEligibleColumns =
      static_cast<int64_t>(flatmapEligibleKeyTypes.size());
  QueryCoverage queryCoverage{
      .pushdownFiles = pushdownFiles,
      .referenceFiles = referenceFiles,
      .pushdown = {},
      .reference = {},
      .hasSubfieldFilters = !pushdownConfig.subfieldFiltersMap.empty(),
      .hasRemainingFilter = !pushdownConfig.remainingFilter.empty(),
      .hasFilterOnlyColumns = !droppedColumns.empty(),
      .aggregationRequested = aggConfig.has_value(),
      .filterTypes = std::move(filterTypes),
      .subfieldFilterTypes = std::move(subfieldFilterTypes),
      .remainingFilterTypes = std::move(remainingFilterTypes),
      .filterKinds = std::move(filterKinds),
      .subfieldFilterShapes =
          subfieldFilterShapes(rowType, pushdownConfig.subfieldFiltersMap),
      .nullAcceptingSubfieldFilterTypes =
          std::move(nullAcceptingSubfieldFilterTypes),
      .groupingKeyTypes = std::move(groupingKeyTypes),
      .aggregateTypes = std::move(aggregateTypes),
      .aggregationFunctions = std::move(aggregationFunctions),
      .projectedTypes = std::move(projectedTypes),
      .flatmapAsStructKeyTypes = std::move(flatmapAsStructKeyTypes),
      .flatmapAsStructValueTypes = std::move(flatmapAsStructValueTypes),
      .flatmapEligibleKeyTypes = std::move(flatmapEligibleKeyTypes),
      .flatmapEligibleValueTypes = std::move(flatmapEligibleValueTypes),
      .bucketColumnTypes = std::move(bucketColumnTypes),
      .flatmapEligible = flatmapEligible,
      .countConfigCoverage = countConfigCoverage,
      .bucketed = !bucketColumnIndices.empty(),
      .bucketSelected = selectedBucket.has_value(),
      .numFlatmapEligibleColumns = numFlatmapEligibleColumns,
      .numBucketColumns = static_cast<int64_t>(bucketColumnIndices.size()),
      .bucketCount = testSetups.back().bucketCount(),
      .numSubfieldFilters =
          static_cast<int64_t>(pushdownConfig.subfieldFiltersMap.size()),
      .numFilterOnlyColumns = static_cast<int64_t>(droppedColumns.size()),
      .rowsReducedByPushdown = 0,
      .originalVerificationPassed = false,
      .failurePhase = {},
      .executionSucceeded = false,
      .verificationPassed = false,
  };

  auto notifyCoverageObserver = [&] {
    if (config_.queryCoverageObserver) {
      try {
        config_.queryCoverageObserver(queryCoverage);
      } catch (const std::exception& observerError) {
        LOG(ERROR) << "Query coverage observer failed: "
                   << observerError.what();
      } catch (...) {
        LOG(ERROR) << "Query coverage observer failed with an unknown error";
      }
    }
  };

  auto recordCoverage = [&] {
    coverageStats_.add(queryCoverage);
    notifyCoverageObserver();
    maybeLogCoverageSummary();
  };

  auto recordCoverageAndRethrow = [&](std::exception_ptr error) -> void {
    coverageStats_.add(queryCoverage);
    notifyCoverageObserver();
    maybeLogCoverageSummary();
    std::rethrow_exception(error);
  };

  std::vector<std::vector<RowVectorPtr>> scanResults;
  try {
    scanResults = runTaskCursors(scanTasks, executor);
  } catch (...) {
    if (collectCoverage) {
      queryCoverage.failurePhase = "scanExecution";
      recordCoverageAndRethrow(std::current_exception());
    }
    throw;
  }

  if (!collectCoverage) {
    return;
  }

  auto pushdownStats =
      extractScanStats(scanTasks[0]->task(), config_.customRuntimeStatKeys);
  auto referenceStats =
      extractScanStats(scanTasks[1]->task(), config_.customRuntimeStatKeys);
  queryCoverage.pushdown = pushdownStats;
  queryCoverage.reference = referenceStats;
  queryCoverage.executionSucceeded = true;
  logScanStats("pushdown", pushdownStats);
  logScanStats("reference", referenceStats);

  const double pushdownVsReferenceOutputRatio =
      referenceStats.outputPositions > 0
      ? static_cast<double>(pushdownStats.outputPositions) /
          static_cast<double>(referenceStats.outputPositions)
      : 1.0;
  const uint64_t rowsReducedByPushdown =
      referenceStats.outputPositions > pushdownStats.outputPositions
      ? referenceStats.outputPositions - pushdownStats.outputPositions
      : 0;
  VLOG(1) << "ScanCoverage[derived]:"
          << " pushdownVsReferenceOutputRatio="
          << pushdownVsReferenceOutputRatio
          << " rowsReducedByPushdown=" << rowsReducedByPushdown;
  queryCoverage.rowsReducedByPushdown = rowsReducedByPushdown;
  try {
    checkResultsEqual(scanResults[0], scanResults[1]);
  } catch (...) {
    for (const auto& [key, value] : readSessionProperties_.first) {
      LOG(ERROR) << "Pushdown scan property: " << key << "=" << value;
    }
    for (const auto& [key, value] : readSessionProperties_.second) {
      LOG(ERROR) << "Reference scan property: " << key << "=" << value;
    }
    queryCoverage.failurePhase = "pushdownVsReferenceVerification";
    recordCoverageAndRethrow(std::current_exception());
  }

  if (originalOracleAvailable) {
    try {
      checkResultsEqual(scanResults[2], scanResults[0]);
      queryCoverage.originalVerificationPassed = true;
    } catch (...) {
      queryCoverage.failurePhase = "originalVerification";
      recordCoverageAndRethrow(std::current_exception());
    }
  }
  queryCoverage.verificationPassed = true;
  recordCoverage();
}

int TableEvolutionFuzzer::Setup::bucketCount() const {
  return 1 << log2BucketCount;
}

std::string TableEvolutionFuzzer::makeNewName() {
  return fmt::format("name_{}", ++sequenceNumber_);
}

TypePtr TableEvolutionFuzzer::makeNewType(int maxDepth, bool allowTimestamp) {
  // All types that can be written to file directly. TIMESTAMP has no widening
  // target, so evolveType() and liftToType() leave it alone through their
  // default arms; it is excluded from map keys by hasUnsupportedMapKey().
  static const std::vector<TypePtr> scalarTypes = {
      BOOLEAN(),
      TINYINT(),
      SMALLINT(),
      INTEGER(),
      BIGINT(),
      REAL(),
      DOUBLE(),
      VARCHAR(),
      VARBINARY(),
      TIMESTAMP(),
  };
  // Same set without TIMESTAMP, for bucket columns. Bucketing a timestamp
  // breaks the bucket-conversion invariant asserted in
  // HiveSplitReader::bucketConversionRows(): a row read from the file for
  // bucket B must hash to a partition congruent to B modulo the original
  // bucket count. Whatever the writer hashed a timestamp to does not agree
  // with what HivePartitionFunction computes at read time, so those rows land
  // in the wrong bucket. Excluded at every nesting depth, not just the top
  // level, because a bucket column may be a row/array/map.
  static const std::vector<TypePtr> nonTimestampScalarTypes = {
      BOOLEAN(),
      TINYINT(),
      SMALLINT(),
      INTEGER(),
      BIGINT(),
      REAL(),
      DOUBLE(),
      VARCHAR(),
      VARBINARY(),
  };
  return vectorFuzzer_.randType(
      allowTimestamp ? scalarTypes : nonTimestampScalarTypes, maxDepth);
}

RowTypePtr TableEvolutionFuzzer::makeInitialSchema(
    const std::vector<column_index_t>& bucketColumnIndices,
    const std::vector<std::string>& additionalColumnNames,
    const std::vector<TypePtr>& additionalColumnTypes) {
  const folly::F14FastSet<column_index_t> bucketColumns(
      bucketColumnIndices.begin(), bucketColumnIndices.end());
  std::vector<std::string> names(config_.columnCount);
  std::vector<TypePtr> types(config_.columnCount);
  for (int i = 0; i < config_.columnCount; ++i) {
    names[i] = makeNewName();
    // Bucket columns are never evolved (evolveRowType skips them), so keeping
    // TIMESTAMP out here is enough to keep it out of bucketing entirely.
    types[i] = makeNewType(3, /*allowTimestamp=*/bucketColumns.count(i) == 0);
  }

  // Add additional columns from generateRemainingFilters
  for (int i = 0; i < additionalColumnNames.size(); ++i) {
    names.push_back(additionalColumnNames[i]);
    types.push_back(additionalColumnTypes[i]);
    VLOG(1) << "Adding additional column to initial schema: "
            << additionalColumnNames[i] << " of type "
            << additionalColumnTypes[i]->toString();
  }

  return ROW(std::move(names), std::move(types));
}

TypePtr TableEvolutionFuzzer::evolveType(const TypePtr& old) {
  switch (old->kind()) {
    case TypeKind::ARRAY:
      return ARRAY(evolveType(old->asArray().elementType()));
    case TypeKind::MAP: {
      auto& mapType = old->asMap();
      return MAP(
          evolveType(mapType.keyType()), evolveType(mapType.valueType()));
    }
    case TypeKind::ROW:
      return evolveRowType(old->asRow(), {});
    default:
      if (!folly::Random::oneIn(4, rng_)) {
        return old;
      }
  }

  switch (old->kind()) {
    case TypeKind::TINYINT:
      return SMALLINT();
    case TypeKind::SMALLINT:
      return INTEGER();
    case TypeKind::INTEGER:
      // Don't evolve DATE type to BIGINT
      if (old->isDate()) {
        return old;
      }
      return BIGINT();
    case TypeKind::REAL:
      return DOUBLE();
    default:
      return old;
  }
}

RowTypePtr TableEvolutionFuzzer::evolveRowType(
    const RowType& old,
    const std::vector<column_index_t>& bucketColumnIndices,
    std::unordered_map<std::string, std::string>* columnNameMapping) {
  auto names = old.names();
  auto types = old.children();
  for (int i = 0, j = 0; i < old.size(); ++i) {
    // Skip evolving bucket column.
    while (j < bucketColumnIndices.size() && bucketColumnIndices[j] < i) {
      ++j;
    }
    if (j < bucketColumnIndices.size() && bucketColumnIndices[j] == i) {
      continue;
    }
    if (folly::Random::oneIn(4, rng_)) {
      auto oldName = names[i];
      auto newName = makeNewName();
      names[i] = newName;

      // Update column name mapping if provided
      if (columnNameMapping) {
        // Find if this column was originally from generateRemainingFilters
        for (auto& [originalName, currentName] : *columnNameMapping) {
          if (currentName == oldName) {
            currentName = newName;
            VLOG(1) << "Updated column name mapping: " << originalName << " -> "
                    << newName;
            break;
          }
        }
      }
    }
    types[i] = evolveType(types[i]);
  }
  if (folly::Random::oneIn(4, rng_)) {
    names.push_back(makeNewName());
    types.push_back(makeNewType(2));
  }
  return ROW(std::move(names), std::move(types));
}

std::vector<TableEvolutionFuzzer::Setup> TableEvolutionFuzzer::makeSetups(
    const std::vector<column_index_t>& bucketColumnIndices,
    const std::vector<std::string>& additionalColumnNames,
    const std::vector<TypePtr>& additionalColumnTypes,
    std::unordered_map<std::string, std::string>* columnNameMapping) {
  std::vector<Setup> setups(config_.evolutionCount);
  for (int i = 0; i < config_.evolutionCount; ++i) {
    if (i == 0) {
      setups[i].schema = makeInitialSchema(
          bucketColumnIndices, additionalColumnNames, additionalColumnTypes);
    } else {
      setups[i].schema = evolveRowType(
          *setups[i - 1].schema, bucketColumnIndices, columnNameMapping);
      coverageStats_.addSchemaEvolution(setups[i - 1].schema, setups[i].schema);
    }
    if (!bucketColumnIndices.empty()) {
      if (i == 0) {
        setups[i].log2BucketCount = folly::Random::rand32(1, 4, rng_);
      } else {
        setups[i].log2BucketCount = std::min<int>(
            8, setups[i - 1].log2BucketCount + folly::Random::rand32(3, rng_));
      }
    } else {
      setups[i].log2BucketCount = 0;
    }
    setups[i].fileFormat =
        config_.formats[folly::Random::rand32(config_.formats.size(), rng_)];
    VLOG(1) << "Setup " << i << ": " << setups[i];
  }
  return setups;
}

std::unique_ptr<TaskCursor> TableEvolutionFuzzer::makeWriteTask(
    const Setup& setup,
    const std::vector<RowVectorPtr>& dataBatches,
    const std::string& outputDir,
    const std::vector<column_index_t>& bucketColumnIndices,
    FuzzerGenerator& rng,
    bool enableFlatMap,
    folly::F14FastMap<int, folly::F14FastSet<std::string>>& globalMapColumnKeys,
    std::vector<int>& globallyCompatibleFlatmapColumns,
    const std::unordered_map<std::string, std::string>& extraSerdeParams) {
  // Emit each batch as its own Values output, so the writer sees multiple
  // write() calls per file. This drives multiple stripes per file and multiple
  // chunks per stripe when chunking is enabled.
  auto builder = PlanBuilder().values(dataBatches);

  // Create serdeParameters using proper dwrf::Config for flatmap configuration
  std::unordered_map<std::string, std::string> serdeParameters;

  if (hasMapColumns(setup.schema)) {
    // Find all top-level map column indices that support flatmap
    std::vector<uint32_t> supportedMapColumnIndices;

    for (int i = 0; i < setup.schema->size(); ++i) {
      if (setup.schema->childAt(i)->isMap()) {
        // Check if this specific map column has any empty elements in any
        // batch. A column is flatmap-compatible only if every batch is free of
        // empty maps.
        // TODO: Coverage gap, not a correctness bug. A present-key/null-value
        // entry (e.g. {k: null}) is NOT excluded here -- it still contributes
        // key k -- yet under flatmap-as-struct read it collapses to the same
        // null child as an absent key. That collapse is symmetric across both
        // compared plans (both read flatmap-as-struct), so it does not diverge
        // the oracle; it only leaves the present-null-vs-absent case
        // unexercised. Empty/null maps are excluded for a different, real
        // reason: an all-empty/all-null column collects zero keys, and
        // buildFlatmapAsStructSchema would then build a zero-field struct that
        // the flatmap-as-struct reader rejects.
        bool anyEmptyElement = false;
        for (const auto& batch : dataBatches) {
          if (hasEmptyElement(batch, i)) {
            anyEmptyElement = true;
            break;
          }
        }
        if (anyEmptyElement) {
          removeFromVector(globallyCompatibleFlatmapColumns, i);
          continue;
        }

        if (!hasUnsupportedMapKey(setup.schema->childAt(i))) {
          // %50 chance to enable flatmap for this map column.
          if (enableFlatMap && folly::Random::oneIn(2, rng)) {
            supportedMapColumnIndices.push_back(static_cast<uint32_t>(i));
            VLOG(1) << "Write column " << setup.schema->nameOf(i)
                    << " as flatmap";

            // Collect keys directly into the global set
            auto& uniqueKeys = globalMapColumnKeys[static_cast<int>(i)];

            // Extract actual keys from every batch's map data and collect
            // directly into the global set.
            for (const auto& batch : dataBatches) {
              SelectivityVector allRows(batch->childAt(i)->size());
              DecodedVector decodedMap(*batch->childAt(i), allRows);
              auto* mapVector = decodedMap.base()->asChecked<MapVector>();
              if (mapVector->size() == 0) {
                continue;
              }
              auto keys = mapVector->mapKeys();
              if (!keys) {
                continue;
              }

              // Iterate through the decoded rows, not the raw mapVector
              // indices
              for (vector_size_t row = 0; row < batch->childAt(i)->size();
                   ++row) {
                auto decodedIndex = decodedMap.index(row);
                if (!decodedMap.isNullAt(row) &&
                    !mapVector->isNullAt(decodedIndex)) {
                  // Get the map entry for this decoded row
                  auto mapOffset = mapVector->offsetAt(decodedIndex);
                  auto mapSize = mapVector->sizeAt(decodedIndex);

                  // Process all keys in this map entry
                  for (vector_size_t keyIdx = 0; keyIdx < mapSize; ++keyIdx) {
                    auto keyPosition = mapOffset + keyIdx;
                    if (!keys->isNullAt(keyPosition)) {
                      std::string keyStr;
                      if (keys->type()->isVarchar() ||
                          keys->type()->isVarbinary()) {
                        auto* keyVector = keys->asFlatVector<StringView>();
                        auto keyView = keyVector->valueAt(keyPosition);
                        keyStr = std::string(keyView);
                      } else if (keys->type()->isInteger()) {
                        auto* keyVector = keys->asFlatVector<int32_t>();
                        auto keyVal = keyVector->valueAt(keyPosition);
                        keyStr = std::to_string(keyVal);
                      } else if (keys->type()->isBigint()) {
                        auto* keyVector = keys->asFlatVector<int64_t>();
                        auto keyVal = keyVector->valueAt(keyPosition);
                        keyStr = std::to_string(keyVal);
                      } else if (keys->type()->isSmallint()) {
                        auto* keyVector = keys->asFlatVector<int16_t>();
                        auto keyVal = keyVector->valueAt(keyPosition);
                        keyStr = std::to_string(keyVal);
                      } else if (keys->type()->isTinyint()) {
                        auto* keyVector = keys->asFlatVector<int8_t>();
                        auto keyVal = keyVector->valueAt(keyPosition);
                        keyStr = std::to_string(keyVal);
                      } else {
                        // This should not be reached since
                        // hasUnsupportedMapKey filters out unsupported types
                        VELOX_UNREACHABLE(
                            "Unsupported map key type: {}",
                            keys->type()->toString());
                      }
                      uniqueKeys.insert(keyStr);
                    }
                  }
                }
              }
            }
          } else {
            // Remove this column from globallyCompatibleFlatmapColumns
            removeFromVector(globallyCompatibleFlatmapColumns, i);
          }
        } else {
          removeFromVector(globallyCompatibleFlatmapColumns, i);
        }
      }
    }

    if (!supportedMapColumnIndices.empty()) {
      auto config = std::make_shared<dwrf::Config>();
      config->set(dwrf::Config::FLATTEN_MAP, true);
      config->set<const std::vector<uint32_t>>(
          dwrf::Config::MAP_FLAT_COLS, supportedMapColumnIndices);

      // Convert to serdeParameters
      auto configParams = config->toSerdeParams();
      serdeParameters.insert(configParams.begin(), configParams.end());
    }
  }

  // Driver-injected, format-specific overrides win over the defaults above.
  for (const auto& [key, value] : extraSerdeParams) {
    serdeParameters.insert_or_assign(key, value);
  }

  if (bucketColumnIndices.empty()) {
    if (!serdeParameters.empty()) {
      builder.tableWrite(
          outputDir,
          /*partitionBy=*/{},
          /*bucketCount=*/0,
          /*bucketedBy=*/{},
          /*sortBy=*/{},
          setup.fileFormat,
          /*aggregates=*/{},
          /*connectorId=*/PlanBuilder::kHiveDefaultConnectorId,
          serdeParameters);
    } else {
      builder.tableWrite(outputDir, setup.fileFormat);
    }
  } else {
    std::vector<std::string> bucketColumnNames;
    bucketColumnNames.reserve(bucketColumnIndices.size());
    for (auto i : bucketColumnIndices) {
      bucketColumnNames.push_back(setup.schema->nameOf(i));
    }
    if (!serdeParameters.empty()) {
      builder.tableWrite(
          outputDir,
          /*partitionBy=*/{},
          setup.bucketCount(),
          bucketColumnNames,
          /*sortBy=*/{},
          setup.fileFormat,
          /*aggregates=*/{},
          /*connectorId=*/PlanBuilder::kHiveDefaultConnectorId,
          serdeParameters);
    } else {
      builder.tableWrite(
          outputDir,
          /*partitionBy=*/{},
          setup.bucketCount(),
          bucketColumnNames,
          /*sortBy=*/{},
          setup.fileFormat);
    }
  }
  CursorParameters params;
  params.serialExecution = true;
  params.planNode = builder.planNode();
  // A bucketed write opens one writer per bucket, and generated setups can
  // reach 2^8 buckets -- past the Hive connector's default 128 open-writer cap.
  // Raise the cap so high-bucket-count setups exercise bucket conversion
  // instead of failing with "Exceeded open writer limit".
  params.queryCtx = core::QueryCtx::create(
      /*executor=*/nullptr,
      core::QueryConfig{{}},
      {{std::string(PlanBuilder::kHiveDefaultConnectorId),
        std::make_shared<config::ConfigBase>(
            std::unordered_map<std::string, std::string>{
                {"max_partitions_per_writers", "1024"}})}});
  return TaskCursor::create(params);
}

template <typename To, typename From>
VectorPtr TableEvolutionFuzzer::liftToPrimitiveType(
    const FlatVector<From>& input,
    const TypePtr& type) {
  auto targetBuffer = AlignedBuffer::allocate<To>(input.size(), config_.pool);
  auto* rawTargetValues = targetBuffer->template asMutable<To>();
  auto* rawSourceValues = input.rawValues();
  for (vector_size_t i = 0; i < input.size(); ++i) {
    rawTargetValues[i] = rawSourceValues[i];
  }
  return std::make_shared<FlatVector<To>>(
      config_.pool,
      type,
      input.nulls(),
      input.size(),
      std::move(targetBuffer),
      std::vector<BufferPtr>({}));
}

TableEvolutionFuzzer::FlatMapAsStructSelection
TableEvolutionFuzzer::buildFlatmapAsStructSchema(
    const RowTypePtr& tableSchema,
    const folly::F14FastMap<int, folly::F14FastSet<std::string>>&
        globalMapColumnKeys,
    const std::vector<int>& globallyCompatibleFlatmapColumns) {
  if (globallyCompatibleFlatmapColumns.empty()) {
    return {.outputSchema = tableSchema, .keysByColumn = {}};
  }

  VLOG(1) << "Setting up struct reading for "
          << globallyCompatibleFlatmapColumns.size()
          << " flatmap columns with real keys";

  auto names = tableSchema->names();
  auto types = tableSchema->children();
  std::map<int, std::vector<std::string>> keysByColumn;

  // Filter globalMapColumnKeys to only include globally compatible columns
  std::unordered_map<int, folly::F14FastSet<std::string>> filteredMapColumnKeys;
  for (int mapColumnIndex : globallyCompatibleFlatmapColumns) {
    if (globalMapColumnKeys.find(mapColumnIndex) != globalMapColumnKeys.end()) {
      // Add 50% probability to include this column in filteredMapColumnKeys
      if (folly::Random::oneIn(2, rng_)) {
        filteredMapColumnKeys[mapColumnIndex] =
            globalMapColumnKeys.at(mapColumnIndex);
      }
    }
  }

  // Use the filteredMapColumnKeys for struct reading
  for (const auto& [mapColumnIndex, keysSet] : filteredMapColumnKeys) {
    // Convert map type to struct type for struct reading
    auto finalMapType = types[mapColumnIndex]->asMap();
    auto finalValueType = finalMapType.valueType();
    // Convert F14FastSet to vector for ROW constructor
    std::vector<std::string> keys(keysSet.begin(), keysSet.end());
    // Construct struct schema with real keys from write time + final value
    // type
    std::vector<TypePtr> finalStructFieldTypes(keys.size(), finalValueType);
    auto finalStructSchema = ROW(keys, finalStructFieldTypes);

    // Replace the map type with struct type in the schema
    types[mapColumnIndex] = finalStructSchema;
    keysByColumn.emplace(mapColumnIndex, std::move(keys));
  }

  // Build new schema using struct reading for flatmap columns
  return {
      .outputSchema = ROW(std::move(names), std::move(types)),
      .keysByColumn = std::move(keysByColumn),
  };
}

std::vector<RowVectorPtr> TableEvolutionFuzzer::selectRowsForBucket(
    const std::vector<RowVectorPtr>& input,
    const std::vector<column_index_t>& bucketColumnIndices,
    std::optional<int32_t> selectedBucket,
    int32_t bucketCount) const {
  if (!selectedBucket.has_value()) {
    return input;
  }

  connector::hive::HivePartitionFunction partitionFunction(
      bucketCount, bucketColumnIndices);
  std::vector<RowVectorPtr> selectedBatches;
  selectedBatches.reserve(input.size());
  for (const auto& batch : input) {
    std::vector<uint32_t> partitions;
    partitionFunction.partition(*batch, partitions);

    std::vector<vector_size_t> selectedRows;
    selectedRows.reserve(batch->size());
    for (vector_size_t row = 0; row < batch->size(); ++row) {
      if (partitions[row] == *selectedBucket) {
        selectedRows.push_back(row);
      }
    }
    if (selectedRows.empty()) {
      continue;
    }

    auto indices = AlignedBuffer::allocate<vector_size_t>(
        selectedRows.size(), config_.pool);
    std::copy(
        selectedRows.begin(),
        selectedRows.end(),
        indices->asMutable<vector_size_t>());
    std::vector<VectorPtr> children;
    children.reserve(batch->childrenSize());
    for (const auto& child : batch->children()) {
      children.push_back(
          BaseVector::wrapInDictionary(
              nullptr, indices, selectedRows.size(), child));
    }
    selectedBatches.push_back(
        std::make_shared<RowVector>(
            config_.pool,
            batch->type(),
            nullptr,
            selectedRows.size(),
            std::move(children)));
  }
  if (selectedBatches.empty() && !input.empty()) {
    selectedBatches.push_back(
        RowVector::createEmpty(input.front()->type(), config_.pool));
  }
  return selectedBatches;
}

std::unique_ptr<TaskCursor> TableEvolutionFuzzer::makeValuesTask(
    const std::vector<RowVectorPtr>& input,
    const RowTypePtr& tableSchema,
    const PushdownConfig& pushdownConfig,
    const FlatMapAsStructSelection& flatMapSelection,
    const std::vector<std::string>& outputColumnNames) {
  PlanBuilder builder(config_.pool);
  if (input.empty()) {
    builder.values(RowVector::createEmpty(tableSchema, config_.pool));
  } else {
    builder.values(input);
  }
  for (const auto& [subfield, filter] : pushdownConfig.subfieldFiltersMap) {
    auto filterExpression = core::test::filterToExpr(
        subfield, filter.get(), tableSchema, config_.pool);
    builder.addNode([filterExpression](
                        const core::PlanNodeId& id, core::PlanNodePtr source) {
      return std::make_shared<core::FilterNode>(
          id, filterExpression, std::move(source));
    });
  }
  builder.optionalFilter(pushdownConfig.remainingFilter);

  if (!flatMapSelection.keysByColumn.empty()) {
    std::vector<core::ExprPtr> projections;
    projections.reserve(tableSchema->size());
    for (int i = 0; i < tableSchema->size(); ++i) {
      const auto& name = tableSchema->nameOf(i);
      const auto keys = flatMapSelection.keysByColumn.find(i);
      if (keys == flatMapSelection.keysByColumn.end()) {
        projections.push_back(
            std::make_shared<core::FieldAccessExpr>(name, name));
        continue;
      }

      const auto& mapType = tableSchema->childAt(i)->asMap();
      std::vector<core::ExprPtr> fields;
      fields.reserve(keys->second.size());
      for (const auto& key : keys->second) {
        fields.push_back(
            std::make_shared<core::CallExpr>(
                "element_at",
                std::vector<core::ExprPtr>{
                    std::make_shared<core::FieldAccessExpr>(name, std::nullopt),
                    std::make_shared<core::ConstantExpr>(
                        mapType.keyType(),
                        connector::PartitionValue::fromString(
                            key,
                            *mapType.keyType(),
                            connector::PartitionValue::TimestampMode::kUtc,
                            connector::PartitionValue::DateMode::kIsoString),
                        std::nullopt)},
                std::nullopt));
      }
      projections.push_back(
          std::make_shared<core::CastExpr>(
              flatMapSelection.outputSchema->childAt(i),
              std::make_shared<core::CallExpr>(
                  "row_constructor", std::move(fields), std::nullopt),
              false,
              name));
    }
    builder.projectExpressions(projections);
  }

  std::unordered_set<std::string> outputColumnNameSet(
      outputColumnNames.begin(), outputColumnNames.end());
  std::vector<std::string> projectedNames;
  std::vector<TypePtr> projectedTypes;
  for (int i = 0; i < flatMapSelection.outputSchema->size(); ++i) {
    const auto& name = flatMapSelection.outputSchema->nameOf(i);
    if (outputColumnNames.empty() || outputColumnNameSet.count(name) > 0) {
      projectedNames.push_back(name);
      projectedTypes.push_back(flatMapSelection.outputSchema->childAt(i));
    }
  }
  const auto projectedSchema =
      ROW(std::move(projectedNames), std::move(projectedTypes));
  const bool isPruned =
      projectedSchema->size() < flatMapSelection.outputSchema->size();
  if (isPruned || pushdownConfig.aggregationConfig.has_value()) {
    if (pushdownConfig.aggregationConfig.has_value()) {
      builder.project(aggregationBlockingProjectExpressions(
          projectedSchema, *pushdownConfig.aggregationConfig));
    } else {
      builder.project(quoteIdentifiers(projectedSchema->names()));
    }
  }
  if (pushdownConfig.aggregationConfig.has_value()) {
    builder.singleAggregation(
        pushdownConfig.aggregationConfig->groupingKeys,
        pushdownConfig.aggregationConfig->aggregates);
  }

  CursorParameters params;
  params.serialExecution = true;
  params.planNode = builder.planNode();
  return TaskCursor::create(params);
}

std::unique_ptr<TaskCursor> TableEvolutionFuzzer::makeScanTask(
    const RowTypePtr& tableSchema,
    std::vector<Split> splits,
    const PushdownConfig& pushdownConfig,
    bool useFiltersAsNode,
    bool insertProjectToBlockPushdown,
    const RowTypePtr& fullOutSchema,
    const std::vector<std::string>& outputColumnNames,
    const std::unordered_map<std::string, std::string>& readSessionProperties) {
  // 'insertProjectToBlockPushdown' only takes effect on the reference plan,
  // where the Project below is what blocks aggregation pushdown; it is
  // meaningless (and never applied) on the pushdown plan. Enforce the pairing
  // so a caller that sets it without 'useFiltersAsNode' fails loudly instead of
  // silently skipping the intended Project.
  VELOX_CHECK(
      !insertProjectToBlockPushdown || useFiltersAsNode,
      "insertProjectToBlockPushdown requires useFiltersAsNode");
  // Build the projected output schema by keeping only the columns named in
  // 'outputColumnNames', preserving the order of 'fullOutSchema'. An empty
  // 'outputColumnNames' means no pruning, i.e. project the full schema.
  std::unordered_set<std::string> outputColumnNameSet(
      outputColumnNames.begin(), outputColumnNames.end());
  std::vector<std::string> projectedNames;
  std::vector<TypePtr> projectedTypes;
  for (uint32_t i = 0; i < fullOutSchema->size(); ++i) {
    const auto& name = fullOutSchema->nameOf(i);
    if (outputColumnNames.empty() || outputColumnNameSet.count(name) > 0) {
      projectedNames.push_back(name);
      projectedTypes.push_back(fullOutSchema->childAt(i));
    }
  }
  RowTypePtr projectedSchema =
      ROW(std::move(projectedNames), std::move(projectedTypes));
  const bool isPruned = projectedSchema->size() < fullOutSchema->size();

  CursorParameters params;
  params.serialExecution = true;

  PlanBuilder builder;
  builder.filtersAsNode(useFiltersAsNode);
  if (!useFiltersAsNode && isPruned) {
    // Pushdown path with pruning: output only the projected columns while
    // still reading every column so the dropped columns can be used for
    // pushed-down filters. The assignments map covers all columns of the full
    // output schema; the extra columns (not in 'projectedSchema') are read
    // for filters but not output, exercising the filter-only-column path.
    connector::ColumnHandleMap assignments;
    for (uint32_t i = 0; i < fullOutSchema->size(); ++i) {
      const auto& name = fullOutSchema->nameOf(i);
      const auto& type = fullOutSchema->childAt(i);
      assignments.emplace(
          name,
          std::make_shared<connector::hive::HiveColumnHandle>(
              name,
              connector::FileColumnHandle::ColumnType::kRegular,
              type,
              type));
    }
    builder.tableScanWithPushDown(
        projectedSchema,
        /*pushdownConfig=*/pushdownConfig,
        tableSchema, // Original schema as dataColumns
        assignments);
  } else {
    builder.tableScanWithPushDown(
        fullOutSchema, // Use struct schema for flatmap reading
        /*pushdownConfig=*/pushdownConfig,
        tableSchema, // Original schema as dataColumns
        {});
  }

  // Reference path: when filters are realized as a FilterNode, the filtered
  // columns must be output by the scan so the FilterNode can reference them.
  // Add a Project to drop filter-only columns. Materialize aggregate inputs in
  // the reference plan so ValueHook activation remains specific to pushdown.
  if (useFiltersAsNode &&
      (isPruned ||
       (insertProjectToBlockPushdown &&
        pushdownConfig.aggregationConfig.has_value()))) {
    if (insertProjectToBlockPushdown &&
        pushdownConfig.aggregationConfig.has_value()) {
      builder.project(aggregationBlockingProjectExpressions(
          projectedSchema, *pushdownConfig.aggregationConfig));
    } else {
      // Reachable only when pruned, since the branch above takes every
      // aggregation case, so the pruned schema is the one to project.
      builder.project(quoteIdentifiers(projectedSchema->names()));
    }
  }

  // Add aggregation if enabled in pushdown config
  if (pushdownConfig.aggregationConfig.has_value()) {
    builder.singleAggregation(
        pushdownConfig.aggregationConfig->groupingKeys,
        pushdownConfig.aggregationConfig->aggregates);
  }

  params.planNode = builder.planNode();

  if (!readSessionProperties.empty()) {
    params.queryCtx = core::QueryCtx::create();
    params.queryCtx->setConnectorSessionOverridesUnsafe(
        connectorId(),
        std::unordered_map<std::string, std::string>(readSessionProperties));
  }

  auto cursor = TaskCursor::create(params);
  for (auto& split : splits) {
    cursor->task()->addSplit("0", std::move(split));
  }
  cursor->task()->noMoreSplits("0");
  return cursor;
}

std::vector<column_index_t>
TableEvolutionFuzzer::generateBucketColumnIndices() {
  std::vector<column_index_t> bucketColumnIndices;
  for (int i = 0; i < config_.columnCount; ++i) {
    if (folly::Random::oneIn(2 * config_.columnCount, rng_)) {
      bucketColumnIndices.push_back(i);
    }
  }
  VLOG(1) << "bucketColumnIndices: [" << folly::join(", ", bucketColumnIndices)
          << "]";
  return bucketColumnIndices;
}

std::pair<std::vector<Split>, std::vector<Split>>
TableEvolutionFuzzer::createScanSplitsFromWriteResults(
    const std::vector<std::vector<RowVectorPtr>>& writeResults,
    const std::vector<Setup>& testSetups,
    const std::vector<column_index_t>& bucketColumnIndices,
    std::optional<int32_t> selectedBucket) {
  std::vector<Split> actualSplits, expectedSplits;

  for (int i = 0; i < config_.evolutionCount; ++i) {
    auto* result = &writeResults[2 * i];
    buildScanSplitFromTableWriteResult(
        testSetups.back().schema,
        bucketColumnIndices,
        selectedBucket,
        testSetups.back().bucketCount(),
        testSetups[i].bucketCount(),
        testSetups[i].fileFormat,
        *result,
        actualSplits);

    if (i < config_.evolutionCount - 1) {
      result = &writeResults[2 * i + 1];
    }
    buildScanSplitFromTableWriteResult(
        testSetups.back().schema,
        bucketColumnIndices,
        selectedBucket,
        testSetups.back().bucketCount(),
        testSetups.back().bucketCount(),
        testSetups.back().fileFormat,
        *result,
        expectedSplits);
  }

  return {std::move(actualSplits), std::move(expectedSplits)};
}

void TableEvolutionFuzzer::createWriteTasks(
    const std::vector<Setup>& testSetups,
    const std::vector<column_index_t>& bucketColumnIndices,
    const std::string& tableOutputRootDirPath,
    std::vector<std::shared_ptr<TaskCursor>>& writeTasks,
    std::vector<RowVectorPtr>& finalExpectedBatches,
    std::vector<RowVectorPtr>& originalBatches,
    folly::F14FastMap<int, folly::F14FastSet<std::string>>& globalMapColumnKeys,
    std::vector<int>& globallyConsistentColumnIndexVector) {
  // Initialize globallyConsistentColumnIndexVector with all map column indices
  // from the first schema, then filter out incompatible ones during processing
  if (hasMapColumns(testSetups[0].schema)) {
    for (int j = 0; j < testSetups[0].schema->size(); ++j) {
      if (testSetups[0].schema->childAt(j)->isMap() &&
          !hasUnsupportedMapKey(testSetups[0].schema->childAt(j))) {
        globallyConsistentColumnIndexVector.push_back(j);
      }
    }
  }

  // Generate data and create write tasks in a single loop
  for (int i = 0; i < config_.evolutionCount; ++i) {
    // Write several independently fuzzed batches per file (one writer write()
    // call each) to drive multiple stripes per file and multiple chunks per
    // stripe. A fixed count suffices: chunk and stripe flush randomness already
    // varies the physical layout across files.
    const int numBatches = FLAGS_batches_per_file;
    // Size each batch to a byte target so file/stripe sizes are stable across
    // wildly different schema widths, unless adaptive sizing is disabled via
    // --adaptive_batch_sizing, in which case use a fixed per-batch row count.
    const int vectorSize = FLAGS_adaptive_batch_sizing
        ? computeAdaptiveVectorSize(
              vectorFuzzer_,
              testSetups[i].schema,
              config_.dataBatchMutator,
              currentSeed_,
              i)
        : kDefaultVectorSize;
    std::vector<RowVectorPtr> dataBatches;
    dataBatches.reserve(numBatches);
    uint64_t rowOffset = 0;
    for (int batch = 0; batch < numBatches; ++batch) {
      auto data =
          vectorFuzzer_.fuzzRow(testSetups[i].schema, vectorSize, false);
      prepareDataBatch(
          data, config_.dataBatchMutator, currentSeed_, i, rowOffset);
      rowOffset += data->size();
      dataBatches.push_back(std::move(data));
    }

    auto actualDir = fmt::format("{}/actual_{}", tableOutputRootDirPath, i);
    VELOX_CHECK(std::filesystem::create_directory(actualDir));

    // Pass globally consistent columns to restrict flatmap usage
    writeTasks[2 * i] = makeWriteTask(
        testSetups[i],
        dataBatches,
        actualDir,
        bucketColumnIndices,
        rng_,
        true,
        globalMapColumnKeys,
        globallyConsistentColumnIndexVector,
        config_.extraWriteSerdeParams
            ? config_.extraWriteSerdeParams(testSetups[i].fileFormat, rng_)
            : std::unordered_map<std::string, std::string>{});

    if (i == config_.evolutionCount - 1) {
      // The final setup has no separate expected file; its actual file is the
      // oracle. Keep its batches for subfield-filter generation; the caller
      // merges them into one vector just before use.
      originalBatches.insert(
          originalBatches.end(), dataBatches.begin(), dataBatches.end());
      finalExpectedBatches = std::move(dataBatches);
      continue;
    }
    auto expectedDir = fmt::format("{}/expected_{}", tableOutputRootDirPath, i);
    VELOX_CHECK(std::filesystem::create_directory(expectedDir));

    // Write the same batches lifted to the final schema, so the expected file
    // holds the identical logical rows as the actual file and the oracle holds.
    std::vector<RowVectorPtr> expectedBatches;
    expectedBatches.reserve(dataBatches.size());
    for (const auto& data : dataBatches) {
      expectedBatches.push_back(
          std::static_pointer_cast<RowVector>(
              liftToType(data, testSetups.back().schema)));
    }
    originalBatches.insert(
        originalBatches.end(), expectedBatches.begin(), expectedBatches.end());

    writeTasks[2 * i + 1] = makeWriteTask(
        testSetups.back(),
        expectedBatches,
        expectedDir,
        bucketColumnIndices,
        rng_,
        true,
        globalMapColumnKeys,
        globallyConsistentColumnIndexVector,
        config_.extraWriteSerdeParams
            ? config_.extraWriteSerdeParams(testSetups.back().fileFormat, rng_)
            : std::unordered_map<std::string, std::string>{});
  }
}

void TableEvolutionFuzzer::applyRemainingFilters(
    const fuzzer::ExpressionFuzzer::FuzzedExpressionData&
        generatedRemainingFilters,
    const std::unordered_map<std::string, std::string>& columnNameMapping,
    PushdownConfig& pushownConfig,
    const std::unordered_set<std::string>& subfieldFilteredFields) {
  if (generatedRemainingFilters.expressions.empty() ||
      columnNameMapping.empty()) {
    return;
  }

  std::vector<std::string> filterStrings;
  for (const auto& expr : generatedRemainingFilters.expressions) {
    auto filterString = expr->toString();
    VLOG(1) << "Processing remaining filter expression: " << filterString;

    // First, update column names in the filter string using columnNameMapping
    for (const auto& [originalName, currentName] : columnNameMapping) {
      // Simple string replacement - this is a basic approach
      // In a more robust implementation, we would parse the expression tree
      size_t pos = 0;
      while ((pos = filterString.find(originalName, pos)) !=
             std::string::npos) {
        // Check if this is a complete word (not part of another identifier)
        bool isCompleteWord = true;
        if (pos > 0 &&
            (std::isalnum(filterString[pos - 1]) ||
             filterString[pos - 1] == '_')) {
          isCompleteWord = false;
        }
        if (pos + originalName.length() < filterString.length() &&
            (std::isalnum(filterString[pos + originalName.length()]) ||
             filterString[pos + originalName.length()] == '_')) {
          isCompleteWord = false;
        }

        if (isCompleteWord) {
          filterString.replace(pos, originalName.length(), currentName);
          pos += currentName.length();
        } else {
          pos += originalName.length();
        }
      }
    }

    VLOG(1) << "After column name mapping: " << filterString;

    // Now check if this filter expression conflicts with subfield filters
    bool hasConflict = false;
    for (const auto& subfieldField : subfieldFilteredFields) {
      // Check if the filter string contains references to fields that are
      // already filtered by subfield filters
      size_t pos = 0;
      while ((pos = filterString.find(subfieldField, pos)) !=
             std::string::npos) {
        // Check if this is a complete word (not part of another identifier)
        bool isCompleteWord = true;
        if (pos > 0 &&
            (std::isalnum(filterString[pos - 1]) ||
             filterString[pos - 1] == '_')) {
          isCompleteWord = false;
        }
        if (pos + subfieldField.length() < filterString.length() &&
            (std::isalnum(filterString[pos + subfieldField.length()]) ||
             filterString[pos + subfieldField.length()] == '_')) {
          isCompleteWord = false;
        }

        if (isCompleteWord) {
          hasConflict = true;
          VLOG(1)
              << "CONFLICT DETECTED! Skipping remaining filter due to conflict with subfield filter on field: "
              << subfieldField << ", filter: " << filterString;
          break;
        }
        pos += subfieldField.length();
      }
      if (hasConflict) {
        break;
      }
    }

    // Skip this filter if it conflicts with subfield filters
    if (hasConflict) {
      VLOG(1) << "Skipping filter due to conflict: " << filterString;
      continue;
    }

    VLOG(1) << "No conflict detected, proceeding with filter: " << filterString;

    // Fix DATE literal format: convert bare date to DATE literal format
    // to prevent DuckDB parser from interpreting it as arithmetic expression
    RE2 datePattern(R"(\b(\d{4}-\d{2}-\d{2})\b)");
    RE2::GlobalReplace(&filterString, datePattern, "DATE '\\1'");

    filterStrings.push_back(filterString);
    VLOG(1) << "Updated filter expression: " << filterString;
  }

  if (filterStrings.size() == 1) {
    pushownConfig.remainingFilter = filterStrings[0];
  } else if (filterStrings.size() > 1) {
    pushownConfig.remainingFilter =
        "(" + folly::join(") AND (", filterStrings) + ")";
  }
}

std::string formatCoverageTable(
    const std::vector<std::string>& header,
    const std::vector<std::vector<std::string>>& rows,
    size_t numLabelColumns,
    std::string_view indentation) {
  std::vector<size_t> widths;
  widths.reserve(header.size());
  for (const auto& name : header) {
    widths.push_back(name.size());
  }
  for (const auto& row : rows) {
    VELOX_CHECK_EQ(
        row.size(),
        header.size(),
        "Coverage table row must have one cell per column");
    for (size_t column = 0; column < row.size(); ++column) {
      widths[column] = std::max(widths[column], row[column].size());
    }
  }
  const auto formatLine = [&](const std::vector<std::string>& cells) {
    std::string line{indentation};
    for (size_t column = 0; column < cells.size(); ++column) {
      if (column > 0) {
        line += "  ";
      }
      line += column < numLabelColumns
          ? fmt::format("{:<{}}", cells[column], widths[column])
          : fmt::format("{:>{}}", cells[column], widths[column]);
    }

    // Padding a left-aligned last column leaves trailing spaces.
    line.erase(line.find_last_not_of(' ') + 1);
    return line;
  };
  std::vector<std::string> lines;
  lines.reserve(rows.size() + 1);
  lines.push_back(formatLine(header));
  for (const auto& row : rows) {
    lines.push_back(formatLine(row));
  }
  return folly::join("\n", lines);
}

std::string formatCoveragePercent(int64_t part, int64_t whole) {
  if (whole == 0) {
    return "-";
  }
  const double percent =
      100.0 * static_cast<double>(part) / static_cast<double>(whole);
  if (part != 0 && percent < 0.5) {
    return "<1%";
  }
  if (part != whole && percent >= 99.5) {
    return ">99%";
  }
  return fmt::format("{:.0f}%", percent);
}

namespace {

// Longest line the coverage report wraps text to.
constexpr size_t kCoverageLineWidth = 100;

// Wraps 'text' into lines of at most kCoverageLineWidth characters, breaking
// only after ", " and ": " so that list entries stay whole. The first line
// starts with 'firstIndentation' and the others with 'indentation'. A segment
// longer than a line stays whole.
std::string wrapCoverageText(
    std::string_view text,
    std::string_view firstIndentation,
    std::string_view indentation) {
  std::vector<std::string_view> segments;
  size_t segmentBegin{0};
  for (size_t i = 0; i + 1 < text.size(); ++i) {
    if ((text[i] == ',' || text[i] == ':') && text[i + 1] == ' ') {
      segments.push_back(text.substr(segmentBegin, i + 1 - segmentBegin));
      segmentBegin = i + 2;
    }
  }
  segments.push_back(text.substr(segmentBegin));

  std::string wrapped{firstIndentation};
  size_t lineStart{0};
  bool lineHasSegment{false};
  for (const auto segment : segments) {
    if (lineHasSegment &&
        wrapped.size() - lineStart + 1 + segment.size() > kCoverageLineWidth) {
      wrapped += '\n';
      lineStart = wrapped.size();
      wrapped += indentation;
      lineHasSegment = false;
    }
    if (lineHasSegment) {
      wrapped += ' ';
    }
    wrapped += segment;
    lineHasSegment = true;
  }
  return wrapped;
}

// Returns true when statistics let at least one of the queries in 'coverage'
// skip data.
bool skippedData(const TableEvolutionFuzzer::StatsPruningCoverage& coverage) {
  return coverage.numWithSkippedFiles + coverage.numWithSkippedStrides +
      coverage.numWithSkippedChunks >
      0;
}

// Lists the types of projected columns that no executed query filtered.
std::vector<std::string> unfilteredTypes(
    const TableEvolutionFuzzer::QueryShapeCoverage& queryShapes) {
  std::vector<std::string> types;
  for (const auto& [type, numQueries] : queryShapes.projectedByType) {
    const auto it = queryShapes.filters.byType.find(type);
    if (it == queryShapes.filters.byType.end() || it->second.numExecuted == 0) {
      types.push_back(type);
    }
  }
  return types;
}

// Fewest queries of a filter that the coverage gaps report as never skipping
// data. Fewer queries without a skip can be chance.
constexpr int64_t kMinQueriesForSkipGap = 10;

// Lists the filters with at least kMinQueriesForSkipGap queries whose
// statistics never skipped data, as "TYPE Kind (N queries)", among the queries
// whose one filter is a subfield filter.
std::vector<std::string> filtersThatNeverSkipped(
    const TableEvolutionFuzzer::FilterCoverage& filters) {
  std::vector<std::string> entries;
  for (const auto& [type, byKind] : filters.statsPruningByTypeAndKind) {
    for (const auto& [kind, coverage] : byKind) {
      if (coverage.numQueries >= kMinQueriesForSkipGap &&
          !skippedData(coverage)) {
        entries.push_back(
            fmt::format("{} {} ({} queries)", type, kind, coverage.numQueries));
      }
    }
  }
  return entries;
}

} // namespace

std::vector<std::string> TableEvolutionFuzzer::coverageGaps(
    const CoverageAccumulator& coverage,
    const Config& config) {
  std::vector<std::string> gaps;
  const auto& configs = coverage.configs;
  const auto& queryShapes = coverage.queryShapes;
  const auto& filters = queryShapes.filters;
  if (coverage.numTablesWritten > 0) {
    if (configs.numFlatmapEligible == 0) {
      gaps.emplace_back(
          "flat maps: no table had a map column written as a flat map in every file");
    } else if (queryShapes.flatmapAsStruct.numExecuted == 0) {
      gaps.emplace_back("flat maps: no query read a flat map as a struct");
    }
    if (configs.numBucketed == 0) {
      gaps.emplace_back("bucketing: no table was bucketed");
    }
    if (config.evolutionCount > 1 && configs.numTypeTransitions == 0) {
      gaps.emplace_back(
          "schema evolution: no column changed type and no field was added");
    }
  }
  if (coverage.numQueriesCompleted > 0 && filters.numExecuted == 0) {
    gaps.emplace_back("filters: no query had a filter");
  }
  if (filters.numExecuted > 0) {
    const auto types = unfilteredTypes(queryShapes);
    if (!types.empty()) {
      gaps.push_back(
          fmt::format(
              "filters: no query filtered a column of type {}",
              folly::join(", ", types)));
    }
    if (filters.numRemainingRequested > 0 &&
        filters.numRemainingFilterEvaluated == 0) {
      gaps.emplace_back("remaining filters: the scan never evaluated one");
    }
    if (filters.numFilterOnly == 0) {
      gaps.emplace_back(
          "filter-only columns: no query filtered a column without projecting it");
    }
    if (filters.numQueriesWithSplitPruning == 0) {
      gaps.emplace_back("file statistics: no query skipped a file");
    }
    if (coverage.pushdown.processedRows > 0 &&
        coverage.pushdown.numQueriesWithChunkSkipping == 0) {
      gaps.emplace_back("chunk statistics: no query skipped a row");
    }
    const auto neverSkipped = filtersThatNeverSkipped(filters);
    if (!neverSkipped.empty()) {
      gaps.push_back(
          fmt::format(
              "statistics never skipped data for: {}",
              folly::join(", ", neverSkipped)));
    }
    const auto& nanPassing = filters.statsPruningOfNaNPassingFilters;
    if (config.dataSpec.includeNaN) {
      if (nanPassing.empty()) {
        gaps.emplace_back(
            "NaN: no query had one subfield filter that NaN passes");
      } else if (std::none_of(
                     nanPassing.begin(),
                     nanPassing.end(),
                     [](const auto& entry) {
                       return skippedData(entry.second);
                     })) {
        gaps.emplace_back(
            "NaN: statistics never skipped data for a filter that NaN passes");
      }
    }
  }
  const auto& aggregations = queryShapes.aggregations;
  if (aggregations.numExecuted > 0 &&
      aggregations.numPushdownPlanActivated == 0) {
    gaps.emplace_back(
        "aggregation pushdown: no query loaded values into the scan's ValueHook");
  }
  if (config.fileFormatCoverageGaps) {
    for (auto& gap : config.fileFormatCoverageGaps()) {
      gaps.push_back(std::move(gap));
    }
  }
  return gaps;
}

void TableEvolutionFuzzer::logCoverageProgress() const {
  const auto& stats = coverageStats_;
  LOG(WARNING) << fmt::format(
      "queries: attempted={} completed={} failed={}\n"
      "verification: passed={} failed={} originalPassed={}",
      stats.numQueriesAttempted,
      stats.numQueriesCompleted,
      stats.numExecutionFailures,
      stats.numVerificationsPassed,
      stats.numVerificationsFailed,
      stats.numOriginalVerificationsPassed);
}

namespace {

// Formats 'gaps' as the summary's list of what the run has not exercised.
std::string formatCoverageGaps(const std::vector<std::string>& gaps) {
  if (gaps.empty()) {
    return "\nNot exercised: none";
  }
  std::vector<std::string> lines;
  lines.reserve(gaps.size());
  for (const auto& gap : gaps) {
    lines.push_back(wrapCoverageText(gap, "  - ", "    "));
  }
  return fmt::format("\nNot exercised:\n{}", folly::join("\n", lines));
}

// Formats one row of a stats pruning table: 'labels', the number of queries,
// and how many of them skipped a file, a stride, and rows by chunk statistics,
// each with its share of the queries.
std::vector<std::string> statsPruningRow(
    std::vector<std::string> labels,
    const TableEvolutionFuzzer::StatsPruningCoverage& coverage) {
  auto row = std::move(labels);
  row.push_back(folly::to<std::string>(coverage.numQueries));
  for (const auto numSkipped :
       {coverage.numWithSkippedFiles,
        coverage.numWithSkippedStrides,
        coverage.numWithSkippedChunks}) {
    row.push_back(folly::to<std::string>(numSkipped));
    row.push_back(formatCoveragePercent(numSkipped, coverage.numQueries));
  }
  return row;
}

// Formats how often the pushdown scan of a query with a filter skipped data,
// then the skips of the queries whose one filter is a subfield filter, by the
// filter's column type and kind, and for the filters that NaN passes.
std::string formatStatsPruningCoverage(
    const TableEvolutionFuzzer::CoverageAccumulator& stats) {
  const auto& filters = stats.queryShapes.filters;
  const auto& pushdown = stats.pushdown;
  const auto countRow = [&](std::string label, int64_t numQueries) {
    return std::vector<std::string>{
        std::move(label),
        folly::to<std::string>(numQueries),
        formatCoveragePercent(numQueries, filters.numExecuted)};
  };
  const auto summary = formatCoverageTable(
      {"executed queries with a filter", "queries", "%"},
      {
          countRow("all", filters.numExecuted),
          countRow("applied a filter in the scan", filters.numActivated),
          countRow("skipped data or returned fewer rows", filters.numEffective),
          countRow("skipped a file", filters.numQueriesWithSplitPruning),
          countRow("skipped a stride", filters.numQueriesWithStridePruning),
          countRow(
              "skipped rows by chunk statistics",
              pushdown.numQueriesWithChunkSkipping),
          countRow(
              "returned fewer rows than the reference scan",
              filters.numQueriesWithRowReduction),
      },
      /*numLabelColumns=*/1,
      "  ");
  const auto numChunkSkippingQueries = pushdown.numQueriesWithChunkSkipping;
  const auto chunkSkipping = numChunkSkippingQueries == 0
      ? std::string{}
      : fmt::format(
            "\n  a query that skipped rows by chunk statistics skipped {} rows "
            "and processed {} on average",
            pushdown.chunkSkippedRows / numChunkSkippingQueries,
            pushdown.processedRowsWithChunkSkipping / numChunkSkippingQueries);

  std::vector<std::vector<std::string>> byTypeAndKind;
  for (const auto& [type, byKind] : filters.statsPruningByTypeAndKind) {
    for (const auto& [kind, coverage] : byKind) {
      byTypeAndKind.push_back(statsPruningRow({type, kind}, coverage));
    }
  }
  std::vector<std::vector<std::string>> nanPassing;
  nanPassing.reserve(filters.statsPruningOfNaNPassingFilters.size());
  for (const auto& [kind, coverage] : filters.statsPruningOfNaNPassingFilters) {
    nanPassing.push_back(statsPruningRow({kind}, coverage));
  }
  const auto formatTable =
      [](std::vector<std::string> labels,
         const std::vector<std::vector<std::string>>& rows) {
        if (rows.empty()) {
          return std::string{"    none"};
        }
        const auto numLabelColumns = labels.size();
        auto header = std::move(labels);
        header.insert(
            header.end(),
            {"queries", "files", "%", "strides", "%", "chunks", "%"});
        return formatCoverageTable(header, rows, numLabelColumns, "    ");
      };
  return fmt::format(
      "\nStatsPruningCoverage (pushdown scans):\n"
      "{}{}\n"
      "  queries whose one filter is a subfield filter, by its column type and "
      "kind:\n"
      "{}\n"
      "  the same queries, for the filters that NaN passes:\n"
      "{}",
      summary,
      chunkSkipping,
      formatTable({"type", "filter kind"}, byTypeAndKind),
      formatTable({"filter kind"}, nanPassing));
}

// Returns the executed queries of 'name' in 'dimensions', or 0 when absent.
int64_t numExecutedQueries(
    const std::map<std::string, TableEvolutionFuzzer::QueryDimensionCoverage>&
        dimensions,
    const std::string& name) {
  const auto it = dimensions.find(name);
  return it != dimensions.end() ? it->second.numExecuted : 0;
}

// Formats each entry of 'dimensions' as "name=executed queries".
std::string formatExecutedDimensions(
    const std::map<std::string, TableEvolutionFuzzer::QueryDimensionCoverage>&
        dimensions) {
  std::vector<std::string> entries;
  entries.reserve(dimensions.size());
  for (const auto& [name, coverage] : dimensions) {
    entries.push_back(fmt::format("{}={}", name, coverage.numExecuted));
  }
  return entries.empty() ? std::string{"none"} : folly::join(", ", entries);
}

// Formats the generated query shapes: the share of the attempted queries with
// each filter and aggregation feature, the queries by the types of the columns
// they use, and the filter kinds and aggregation functions they ran.
std::string formatQueryShapeCoverage(
    const TableEvolutionFuzzer::CoverageAccumulator& stats) {
  const auto& queryShapes = stats.queryShapes;
  const auto& filters = queryShapes.filters;
  const auto& aggregations = queryShapes.aggregations;
  const auto countRow = [&](std::string label, int64_t numQueries) {
    return std::vector<std::string>{
        std::move(label),
        folly::to<std::string>(numQueries),
        formatCoveragePercent(numQueries, stats.numQueriesAttempted)};
  };
  const auto features = formatCoverageTable(
      {"attempted queries", "queries", "%"},
      {
          countRow("all", stats.numQueriesAttempted),
          countRow("with a filter", filters.numRequested),
          countRow("with a subfield filter", filters.numSubfieldRequested),
          countRow("with a remaining filter", filters.numRemainingRequested),
          countRow(
              "with both kinds of filter",
              filters.numSubfieldAndRemainingRequested),
          countRow("with a filter-only column", filters.numFilterOnly),
          countRow(
              "with a null-accepting filter on a column with nulls",
              filters.numNullAcceptingSubfieldOnNullableInput),
          countRow("with an aggregation", aggregations.numRequested),
      },
      /*numLabelColumns=*/1,
      "  ");

  std::set<std::string> types;
  for (const auto* dimensions :
       {&filters.byType,
        &filters.subfieldByType,
        &filters.remainingByType,
        &aggregations.groupingKeyTypes,
        &aggregations.aggregateTypes}) {
    for (const auto& [type, coverage] : *dimensions) {
      types.insert(type);
    }
  }
  for (const auto& [type, numQueries] : queryShapes.projectedByType) {
    types.insert(type);
  }
  std::vector<std::vector<std::string>> typeRows;
  typeRows.reserve(types.size());
  for (const auto& type : types) {
    // Projections count the scalar types of the projected columns, nested ones
    // included, so a complex type has no projection count.
    const bool isComplexType =
        type == "ARRAY" || type == "MAP" || type == "ROW";
    const auto projected = queryShapes.projectedByType.find(type);
    typeRows.push_back({
        type,
        folly::to<std::string>(numExecutedQueries(filters.byType, type)),
        folly::to<std::string>(
            numExecutedQueries(filters.subfieldByType, type)),
        folly::to<std::string>(
            numExecutedQueries(filters.remainingByType, type)),
        isComplexType ? std::string{"-"}
                      : folly::to<std::string>(
                            projected != queryShapes.projectedByType.end()
                                ? projected->second
                                : 0),
        folly::to<std::string>(
            numExecutedQueries(aggregations.groupingKeyTypes, type)),
        folly::to<std::string>(
            numExecutedQueries(aggregations.aggregateTypes, type)),
    });
  }
  return fmt::format(
      "\nQueryShapeCoverage:\n"
      "{}\n"
      "  subfield filters: {}; filter-only columns: {}\n"
      "  queries by the type of a column they filter, project, group by or "
      "aggregate:\n"
      "{}\n"
      "{}\n"
      "{}\n"
      "{}",
      features,
      filters.numSubfieldFilters,
      filters.numFilterOnlyColumns,
      typeRows.empty() ? std::string{"    none"}
                       : formatCoverageTable(
                             {"type",
                              "filtered",
                              "subfield",
                              "remaining",
                              "projected",
                              "groupingKey",
                              "aggregated"},
                             typeRows,
                             /*numLabelColumns=*/1,
                             "    "),
      wrapCoverageText(
          fmt::format(
              "filter kinds of executed queries: {}",
              formatExecutedDimensions(filters.byKind)),
          "  ",
          "    "),
      wrapCoverageText(
          fmt::format(
              "aggregations: executed={}, pushdownActivated={} ({}), "
              "differentiallyVerified={}, pushdownValues={}",
              aggregations.numExecuted,
              aggregations.numPushdownPlanActivated,
              formatCoveragePercent(
                  aggregations.numPushdownPlanActivated,
                  aggregations.numExecuted),
              aggregations.numDifferentiallyVerified,
              aggregations.numPushdownValuesLoaded),
          "  ",
          "    "),
      wrapCoverageText(
          fmt::format(
              "aggregation functions of executed queries: {}",
              formatExecutedDimensions(aggregations.functions)),
          "  ",
          "    "));
}

} // namespace

void TableEvolutionFuzzer::logCoverageSummary() const {
  const auto& stats = coverageStats_;
  const auto formatCounts = [](const auto& counts) {
    std::vector<std::string> entries;
    entries.reserve(counts.size());
    for (const auto& [name, count] : counts) {
      entries.push_back(fmt::format("{}={}", name, count));
    }
    return entries.empty() ? std::string{"none"} : folly::join(", ", entries);
  };
  const auto formatCountsByLine = [](const auto& counts,
                                     const std::string_view indentation) {
    std::vector<std::string> entries;
    entries.reserve(counts.size());
    for (const auto& [name, count] : counts) {
      entries.push_back(fmt::format("{}{}={}", indentation, name, count));
    }
    return entries.empty() ? fmt::format("{}none", indentation)
                           : folly::join("\n", entries);
  };
  const auto formatTypeSignatures = [](const auto& counts) {
    std::vector<std::string> entries;
    entries.reserve(counts.size());
    for (const auto& [signature, count] : counts) {
      entries.push_back(fmt::format("({})x{}", signature, count));
    }
    return entries.empty() ? std::string{"none"} : folly::join(", ", entries);
  };
  const auto formatBucketCounts = [](const auto& counts) {
    std::vector<std::string> entries;
    entries.reserve(counts.size());
    for (const auto& [numBuckets, numSetups] : counts) {
      entries.push_back(fmt::format("{} buckets x {}", numBuckets, numSetups));
    }
    return entries.empty() ? std::string{"none"} : folly::join(", ", entries);
  };
  const auto formatBucketColumnsByCount = [&] {
    std::vector<std::string> entries;
    entries.reserve(stats.configs.bucketedByColumnCount.size());
    for (const auto& [numColumns, numQueries] :
         stats.configs.bucketedByColumnCount) {
      entries.push_back(wrapCoverageText(
          fmt::format(
              "{}: total={} typeSignatures: {}",
              numColumns,
              numQueries,
              formatTypeSignatures(
                  stats.configs.bucketColumnTypeSignaturesByCount.at(
                      numColumns))),
          "      ",
          "        "));
    }
    return entries.empty() ? std::string{"      none"}
                           : folly::join("\n", entries);
  };
  std::vector<std::string> formatNames;
  formatNames.reserve(config_.formats.size());
  for (const auto format : config_.formats) {
    formatNames.push_back(fmt::format("{}", format));
  }
  LOG(WARNING) << fmt::format(
      "\nTableEvolutionFuzzer coverage: seed={} iterations={} elapsed={}s "
      "formats={}",
      runSeed_,
      numIterations_,
      std::chrono::duration_cast<std::chrono::seconds>(
          std::chrono::steady_clock::now() - startTime_)
          .count(),
      folly::join(",", formatNames));
  logCoverageProgress();
  LOG(WARNING) << formatCoverageGaps(coverageGaps(stats, config_));
  if (config_.fileFormatCoverageLogger) {
    config_.fileFormatCoverageLogger();
  }
  LOG(WARNING) << formatStatsPruningCoverage(stats);
  LOG(WARNING) << formatQueryShapeCoverage(stats);
  const auto& flatmapAsStruct = stats.queryShapes.flatmapAsStruct;
  LOG(WARNING) << fmt::format(
      "\nTableEvolutionCoverage:\n"
      "  tablesWritten: {}\n"
      "  flatMaps:\n"
      "    eligibleSetups: {}\n"
      "    eligibleColumns: {}\n"
      "{}\n"
      "{}\n"
      "    asStructReads: selected={} executed={} verified={} columns={}\n"
      "  bucket:\n"
      "    bucketedSetups: {}\n"
      "    selectedSetups: {}\n"
      "{}\n"
      "    bucketedByColumnCount:\n{}\n"
      "{}\n"
      "  schemaEvolution:\n"
      "    transitions: {}\n"
      "    addedFields: {}\n"
      "    byType:\n{}\n"
      "    byPosition: {}",
      stats.numTablesWritten,
      stats.configs.numFlatmapEligible,
      stats.configs.numFlatmapEligibleColumns,
      wrapCoverageText(
          "eligibleKeyTypes: " +
              formatCounts(stats.configs.flatmapEligibleByKeyType),
          "    ",
          "      "),
      wrapCoverageText(
          "eligibleValueTypes: " +
              formatCounts(stats.configs.flatmapEligibleByValueType),
          "    ",
          "      "),
      flatmapAsStruct.numSelected,
      flatmapAsStruct.numExecuted,
      flatmapAsStruct.numVerified,
      flatmapAsStruct.numColumns,
      stats.configs.numBucketed,
      stats.configs.numBucketSelected,
      wrapCoverageText(
          "columnsByType: " + formatCounts(stats.configs.bucketColumnsByType),
          "    ",
          "      "),
      formatBucketColumnsByCount(),
      wrapCoverageText(
          "setupsByBucketCount: " +
              formatBucketCounts(stats.configs.bucketSelectedByBucketCount),
          "    ",
          "      "),
      stats.configs.numTypeTransitions,
      stats.configs.numAddedFields,
      formatCountsByLine(stats.configs.schemaEvolutionByType, "      "),
      formatCounts(stats.configs.schemaEvolutionByPosition));
}

void TableEvolutionFuzzer::maybeLogCoverageSummary() {
  if (FLAGS_table_evolution_coverage_interval_sec <= 0) {
    return;
  }

  const auto now = std::chrono::steady_clock::now();
  if (now - lastCoverageLogTime_ >=
      std::chrono::seconds(FLAGS_table_evolution_coverage_interval_sec)) {
    logCoverageSummary();
    lastCoverageLogTime_ = now;
  }
}

} // namespace facebook::velox::exec::test
