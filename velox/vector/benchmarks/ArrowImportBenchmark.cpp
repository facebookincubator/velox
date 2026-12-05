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

#include <folly/Benchmark.h>
#include <folly/init/Init.h>

#include "velox/vector/arrow/Abi.h"
#include "velox/vector/arrow/Bridge.h"
#include "velox/vector/tests/utils/VectorMaker.h"

// Compares two ways to get the rows a filter selects from an Arrow array. Each
// benchmark is named type/selection/pipeline:
//   all       Imports all rows, then filters.
//   selected  Imports only the selected rows, then filters.
// Both filter by wrapping the selected rows in a dictionary, so they produce
// the same vector. "selected" is reported relative to "all" with the same
// selection: above 100% means importing only the selected rows is faster.

namespace facebook::velox {
namespace {

constexpr vector_size_t kNumRows{10'000};

// An Arrow array exported from a Velox vector, released on destruction.
struct ExportedArray {
  ExportedArray(
      const VectorPtr& vector,
      const ArrowOptions& options,
      memory::MemoryPool* pool) {
    exportToArrow(vector, schema, options);
    exportToArrow(vector, array, pool, options);
  }

  ~ExportedArray() {
    schema.release(&schema);
    array.release(&array);
  }

  ArrowSchema schema;
  ArrowArray array;
};

// Rows a filter selects, as a SelectivityVector for the selected import and as
// indices for the filter.
struct FilterRows {
  // Selects 'percent' percent of the rows, which must divide 100: the first
  // rows when 'contiguous', otherwise rows spread evenly.
  FilterRows(int32_t percent, bool contiguous, memory::MemoryPool* pool)
      : rows(kNumRows, false) {
    if (contiguous) {
      rows.setValidRange(0, kNumRows * percent / 100, true);
    } else {
      for (vector_size_t row = 0; row < kNumRows; row += 100 / percent) {
        rows.setValid(row, true);
      }
    }
    rows.updateBounds();
    numSelected = rows.countSelected();
    indices = allocateIndices(numSelected, pool);
    auto* rawIndices = indices->asMutable<vector_size_t>();
    vector_size_t i{0};
    rows.applyToSelected([&](vector_size_t row) { rawIndices[i++] = row; });
  }

  // Returns the selected rows of 'vector'.
  VectorPtr filter(VectorPtr vector) const {
    return BaseVector::wrapInDictionary(
        nullptr, indices, numSelected, std::move(vector));
  }

  SelectivityVector rows;
  BufferPtr indices;
  vector_size_t numSelected;
};

// Registers the benchmarks and owns the Arrow arrays and selections they use,
// which must be released before the memory pool.
class ImportBenchmarks {
 public:
  explicit ImportBenchmarks(memory::MemoryPool* pool) : pool_(pool) {
    test::VectorMaker vectorMaker{pool};

    // Imported without a copy, so selecting rows saves nothing.
    add("bigint",
        vectorMaker.flatVector<int64_t>(kNumRows, [](auto row) { return row; }),
        ArrowOptions{});

    std::vector<std::string> shortStrings;
    std::vector<std::string> longStrings;
    for (vector_size_t row = 0; row < kNumRows; ++row) {
      shortStrings.push_back(fmt::format("s{}", row));
      longStrings.push_back(fmt::format("a string longer than inline {}", row));
    }
    add("shortUtf8", vectorMaker.flatVector(shortStrings), ArrowOptions{});
    add("longUtf8", vectorMaker.flatVector(longStrings), ArrowOptions{});
    ArrowOptions stringViewOptions;
    stringViewOptions.varTypeLayout = ArrowOptions::VarTypeLayout::kStringView;
    add("longUtf8View", vectorMaker.flatVector(longStrings), stringViewOptions);

    add("timestamp",
        vectorMaker.flatVector<Timestamp>(
            kNumRows, [](auto row) { return Timestamp(row, row); }),
        ArrowOptions{});

    // Imported as without a selection: sizes are computed for every row, and
    // elements are imported whole.
    add("arrayOfBigint",
        vectorMaker.arrayVector<int64_t>(
            kNumRows,
            [](auto /*row*/) { return 3; },
            [](auto index) { return index; }),
        ArrowOptions{});
  }

 private:
  // Adds benchmarks getting selections of decreasing size, contiguous and
  // spread, from 'vector' exported with 'options'.
  void add(
      const std::string& name,
      const VectorPtr& vector,
      const ArrowOptions& options) {
    const auto* exported =
        arrays_
            .emplace_back(
                std::make_unique<ExportedArray>(vector, options, pool_))
            .get();
    for (const bool contiguous : {true, false}) {
      for (const int32_t percent : {100, 50, 10, 1}) {
        if (percent == 100 && !contiguous) {
          // Selects the same rows as the contiguous selection.
          continue;
        }
        const auto* filterRows =
            filterRows_
                .emplace_back(
                    std::make_unique<FilterRows>(percent, contiguous, pool_))
                .get();
        const auto caseName = fmt::format(
            "{}/{}{}", name, contiguous ? "contiguous" : "spread", percent);
        folly::addBenchmark(
            __FILE__,
            caseName + "/all",
            [exported, filterRows, pool = pool_](unsigned iterations) {
              for (unsigned i = 0; i < iterations; ++i) {
                folly::doNotOptimizeAway(
                    filterRows->filter(importFromArrowAsViewer(
                        exported->schema, exported->array, pool)));
              }
              return iterations;
            });
        folly::addBenchmark(
            __FILE__,
            "%" + caseName + "/selected",
            [exported, filterRows, pool = pool_](unsigned iterations) {
              for (unsigned i = 0; i < iterations; ++i) {
                folly::doNotOptimizeAway(
                    filterRows->filter(importFromArrowAsViewer(
                        exported->schema,
                        exported->array,
                        filterRows->rows,
                        pool)));
              }
              return iterations;
            });
      }
    }
    folly::addBenchmark(__FILE__, "-", []() -> unsigned { return 0; });
  }

  memory::MemoryPool* const pool_;
  std::vector<std::unique_ptr<ExportedArray>> arrays_;
  std::vector<std::unique_ptr<FilterRows>> filterRows_;
};

} // namespace
} // namespace facebook::velox

int main(int argc, char** argv) {
  folly::Init init{&argc, &argv};
  facebook::velox::memory::MemoryManager::initialize(
      facebook::velox::memory::MemoryManager::Options{});
  auto pool = facebook::velox::memory::memoryManager()->addLeafPool();
  {
    facebook::velox::ImportBenchmarks benchmarks(pool.get());
    folly::runBenchmarks();
  }
  return 0;
}
