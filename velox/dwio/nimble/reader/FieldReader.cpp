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
#include "velox/dwio/nimble/reader/FieldReader.h"

#include <velox/type/StringView.h>
#include <algorithm>
#include <cstddef>
#include <iterator>
#include <numeric>
#include <optional>

#include "velox/dwio/nimble/common/Exceptions.h"
#include "velox/dwio/nimble/common/HybridFlatMap.h"
#include "velox/dwio/nimble/common/SchemaReader.h"
#include "velox/dwio/nimble/common/SchemaUtils.h"
#include "velox/dwio/nimble/common/Types.h"
#include "velox/dwio/nimble/common/Vector.h"
#include "velox/dwio/nimble/encodings/NullableEncoding.h"
#include "velox/dwio/nimble/encodings/TrivialEncoding.h"
#include "velox/dwio/nimble/serializer/Options.h"

#include <folly/Conv.h>
#include <folly/coro/Collect.h>
#include "velox/common/testutil/TestValue.h"
#include "velox/dwio/common/FlatMapHelper.h"
#include "velox/vector/ComplexVector.h"
#include "velox/vector/DictionaryVector.h"
#include "velox/vector/FlatVector.h"

namespace facebook::nimble {

namespace {

// Holds the task allocation for one field reader.
struct DecodeTaskPlan {
  // Number of sibling decode tasks assigned to the reader.
  uint32_t numTasks{1};
};

uint32_t numDecodeTasks(const DecodeTaskPlan* plan) {
  return plan == nullptr ? 1 : plan->numTasks;
}

// Builds a fixed task budget across a field reader tree in breadth-first
// order. A reader with N tasks adds N - 1 to the tree's maximum parallelism.
class DecodePlanBuilder {
 public:
  // Creates a builder with a tree-wide parallelism cap and a target minimum
  // scalar-stream count per task.
  DecodePlanBuilder(
      uint32_t maxDecodeParallelism,
      uint32_t minStreamsPerDecodeTask)
      : maxDecodeParallelism_{maxDecodeParallelism},
        minStreamsPerDecodeTask_{std::max(1u, minStreamsPerDecodeTask)} {
    NIMBLE_CHECK_GT(maxDecodeParallelism, 1);
  }

  // Registers a reader candidate using its directly partitionable children
  // and their recursively counted scalar streams. Returns the task allocation
  // finalized by build().
  std::shared_ptr<const DecodeTaskPlan>
  add(size_t level, uint32_t numChildReaders, uint32_t numScalarStreams) {
    auto plan = std::make_shared<DecodeTaskPlan>();
    if (numChildReaders <= 1) {
      return plan;
    }

    const uint32_t maxTasksByStreams =
        numScalarStreams / minStreamsPerDecodeTask_;
    const uint32_t targetNumTasks = std::clamp(
        std::min(maxDecodeParallelism_, maxTasksByStreams),
        1u,
        numChildReaders);
    if (targetNumTasks > 1) {
      candidates_.push_back({level, targetNumTasks, plan});
    }
    return plan;
  }

  // Allocates the shared task budget breadth-first and publishes each
  // candidate's final task count.
  void build() {
    std::stable_sort(
        candidates_.begin(),
        candidates_.end(),
        [](const Candidate& lhs, const Candidate& rhs) {
          return lhs.level < rhs.level;
        });

    uint32_t remainingParallelism = maxDecodeParallelism_ - 1;
    size_t levelBeginIndex{0};
    while (levelBeginIndex < candidates_.size() && remainingParallelism > 0) {
      size_t levelEndIndex{levelBeginIndex + 1};
      while (levelEndIndex < candidates_.size() &&
             candidates_[levelEndIndex].level ==
                 candidates_[levelBeginIndex].level) {
        ++levelEndIndex;
      }

      // Add one task to each eligible candidate per pass so readers at the
      // same depth grow evenly. Stop when the budget is exhausted or every
      // candidate at this level reaches its cap.
      bool assignedTask = true;
      while (assignedTask && remainingParallelism > 0) {
        assignedTask = false;
        for (size_t i = levelBeginIndex;
             i < levelEndIndex && remainingParallelism > 0;
             ++i) {
          auto& candidate = candidates_[i];
          if (candidate.plan->numTasks < candidate.targetNumTasks) {
            ++candidate.plan->numTasks;
            --remainingParallelism;
            assignedTask = true;
          }
        }
      }
      levelBeginIndex = levelEndIndex;
    }

    for (const auto& candidate : candidates_) {
      if (candidate.plan->numTasks > 1) {
        velox::common::testutil::TestValue::adjust(
            "facebook::nimble::DecodePlanBuilder::build",
            &candidate.plan->numTasks);
      }
    }
  }

 private:
  // Tracks a reader eligible for tasks from the shared parallelism budget.
  struct Candidate {
    // Prioritizes shallower readers during breadth-first allocation.
    size_t level;
    // Caps the useful task count before applying the shared budget.
    uint32_t targetNumTasks;
    // Publishes the assigned count to the corresponding reader factory.
    std::shared_ptr<DecodeTaskPlan> plan;
  };

  const uint32_t maxDecodeParallelism_;
  const uint32_t minStreamsPerDecodeTask_;
  std::vector<Candidate> candidates_;
};

constexpr uint32_t kSkipBatchSize = 1024;

struct DecodeTaskRange {
  size_t begin;
  size_t end;
};

// Counts scalar streams represented by a type. A timestamp contributes its
// separate microsecond and nanosecond streams; every other scalar leaf
// contributes one.
uint32_t countScalarStreams(const velox::TypePtr& type) {
  if (type->kind() == velox::TypeKind::TIMESTAMP) {
    return 2;
  }
  if (type->size() == 0) {
    return 1;
  }

  uint32_t numStreams{0};
  for (uint32_t i = 0; i < type->size(); ++i) {
    numStreams += countScalarStreams(type->childAt(i));
  }
  return numStreams;
}

std::shared_ptr<const DecodeTaskPlan> addDecodePlan(
    DecodePlanBuilder* decodePlanBuilder,
    size_t level,
    const std::vector<std::unique_ptr<FieldReaderFactory>>& children) {
  if (decodePlanBuilder == nullptr) {
    return nullptr;
  }

  uint32_t numChildReaders{0};
  uint32_t numScalarStreams{0};
  for (const auto& child : children) {
    if (child != nullptr) {
      ++numChildReaders;
      numScalarStreams += countScalarStreams(child->veloxType());
    }
  }
  return decodePlanBuilder->add(level, numChildReaders, numScalarStreams);
}

// Creates a builder when the task budget enables parallel decode.
std::unique_ptr<DecodePlanBuilder> createDecodePlanBuilder(
    const FieldReaderParams& parameters) {
  if (parameters.decodeExecutor == nullptr ||
      parameters.maxDecodeParallelism <= 1) {
    return nullptr;
  }
  return std::make_unique<DecodePlanBuilder>(
      parameters.maxDecodeParallelism, parameters.minStreamsPerDecodeTask);
}

std::vector<DecodeTaskRange> partitionDecodeTasks(
    size_t numChildren,
    uint32_t numTasks) {
  NIMBLE_CHECK_GT(numTasks, 0);
  NIMBLE_CHECK_LE(numTasks, numChildren);

  std::vector<DecodeTaskRange> ranges;
  ranges.reserve(numTasks);

  const size_t numChildrenPerTask = numChildren / numTasks;
  const size_t numRemainingChildren = numChildren % numTasks;
  size_t nextChild{0};
  for (uint32_t taskIndex = 0; taskIndex < numTasks; ++taskIndex) {
    const size_t childBegin = nextChild;
    nextChild +=
        numChildrenPerTask + (taskIndex < numRemainingChildren ? 1 : 0);
    ranges.push_back({childBegin, nextChild});
  }
  return ranges;
}

using DecodeRangeFunction =
    std::function<folly::coro::Task<void>(DecodeTaskRange)>;

folly::coro::Task<void> decodeChildRanges(
    folly::Executor* executor,
    size_t numChildren,
    uint32_t plannedNumTasks,
    DecodeRangeFunction decodeRange) {
  if (numChildren == 0) {
    co_return;
  }
  uint32_t numTasks{
      static_cast<uint32_t>(std::min<size_t>(numChildren, plannedNumTasks))};
  if (numTasks <= 1) {
    co_await decodeRange({0, numChildren});
    co_return;
  }

  velox::common::testutil::TestValue::adjust(
      "facebook::nimble::decodeChildRanges", &numTasks);

  const auto ranges = partitionDecodeTasks(numChildren, numTasks);
  auto decodeOnExecutor =
      [executor,
       &decodeRange](DecodeTaskRange range) -> folly::coro::Task<void> {
    co_await folly::coro::co_withExecutor(executor, decodeRange(range));
  };

  std::vector<folly::coro::Task<void>> tasks;
  tasks.reserve(numTasks);
  for (uint32_t taskIndex = 0; taskIndex < numTasks; ++taskIndex) {
    tasks.emplace_back(decodeOnExecutor(ranges[taskIndex]));
  }

  co_await folly::coro::collectAllRange(std::move(tasks));
}

uint32_t scatterCount(
    uint32_t count,
    const velox::bits::Bitmap* scatterBitmap) {
  return scatterBitmap ? scatterBitmap->size() : count;
}

uint32_t countRows(std::span<const RowRange> ranges) {
  uint32_t numRows{0};
  for (const auto& range : ranges) {
    numRows += range.numRows();
  }
  return numRows;
}

// Invokes 'callback(runBegin, runEnd)' once per maximal run of set bits in
// ['begin', 'end'), alternating a scan for the run start with a scan for its
// end. Both scans skip whole words, so a run costs a pair of word scans rather
// than a step per row it covers.
template <typename Callback>
void forEachSetBitRun(
    const uint64_t* bits,
    uint32_t begin,
    uint32_t end,
    const Callback& callback) {
  const auto lastRow = static_cast<int32_t>(end);
  auto row = static_cast<int32_t>(begin);
  while (row < lastRow) {
    const auto runBegin = velox::bits::findFirstBit(bits, row, lastRow);
    if (runBegin < 0) {
      return;
    }
    auto runEnd = lastRow;
    velox::bits::testUnsetBits(bits, runBegin, lastRow, [&](int32_t bit) {
      runEnd = bit;
      return false;
    });
    callback(static_cast<uint32_t>(runBegin), static_cast<uint32_t>(runEnd));
    row = runEnd;
  }
}

// Maps the rows selected by 'sourceRanges' onto the dense child rows marked
// present in 'presence', which holds one byte per source row. Appends the
// child source ranges and their placement in the output, marks the mapped
// output positions non-null and every other selected position null. A null
// 'rawOutputNulls' leaves the output nulls alone.
void mapPresentRows(
    std::span<const RowRange> sourceRanges,
    std::span<const velox::BaseVector::CopyRange> outputRanges,
    const bool* presence,
    uint64_t* rawOutputNulls,
    std::vector<RowRange>& childSourceRanges,
    std::vector<velox::BaseVector::CopyRange>& childOutputRanges) {
  NIMBLE_CHECK_EQ(sourceRanges.size(), outputRanges.size());
  childSourceRanges.clear();
  childOutputRanges.clear();
  if (rawOutputNulls != nullptr) {
    for (const auto& outputRange : outputRanges) {
      velox::bits::fillBits(
          rawOutputNulls,
          outputRange.targetIndex,
          outputRange.targetIndex + outputRange.count,
          velox::bits::kNull);
    }
  }

  uint32_t sourceRow{0};
  uint32_t childRow{0};
  velox::vector_size_t childOutputOffset{0};
  for (size_t rangeIndex{0}; rangeIndex < sourceRanges.size(); ++rangeIndex) {
    const auto& sourceRange = sourceRanges[rangeIndex];
    const auto& outputRange = outputRanges[rangeIndex];
    NIMBLE_CHECK_EQ(sourceRange.numRows(), outputRange.count);
    childRow += static_cast<uint32_t>(std::count(
        presence + sourceRow,
        presence + sourceRange.startRow,
        velox::bits::kNotNull));
    const auto* rangeBegin = presence + sourceRange.startRow;
    const auto* rangeEnd = presence + sourceRange.endRow;
    const auto* runBegin =
        std::find(rangeBegin, rangeEnd, velox::bits::kNotNull);
    while (runBegin != rangeEnd) {
      const auto* runEnd = std::find(runBegin, rangeEnd, velox::bits::kNull);
      const auto runSize = static_cast<velox::vector_size_t>(runEnd - runBegin);
      const auto outputStart = outputRange.targetIndex +
          static_cast<velox::vector_size_t>(runBegin - rangeBegin);
      childSourceRanges.emplace_back(
          childRow, childRow + static_cast<uint32_t>(runSize));
      childOutputRanges.push_back({
          .sourceIndex = childOutputOffset,
          .targetIndex = outputStart,
          .count = runSize,
      });
      if (rawOutputNulls != nullptr) {
        velox::bits::fillBits(
            rawOutputNulls,
            outputStart,
            outputStart + runSize,
            velox::bits::kNotNull);
      }
      childRow += static_cast<uint32_t>(runSize);
      childOutputOffset += runSize;
      runBegin = std::find(runEnd, rangeEnd, velox::bits::kNotNull);
    }
    sourceRow = sourceRange.endRow;
  }
}

#ifndef NDEBUG
void validateCopyRanges(
    size_t numRows,
    std::span<const velox::BaseVector::CopyRange> ranges,
    velox::vector_size_t outputSize) {
  for (const auto& range : ranges) {
    NIMBLE_DCHECK_GE(range.sourceIndex, 0);
    NIMBLE_DCHECK_GE(range.targetIndex, 0);
    NIMBLE_DCHECK_GE(range.count, 0);
    NIMBLE_DCHECK_LE(
        static_cast<uint64_t>(range.sourceIndex) + range.count, numRows);
    NIMBLE_DCHECK_LE(
        static_cast<uint64_t>(range.targetIndex) + range.count,
        static_cast<uint64_t>(outputSize));
  }
}
#else
void validateCopyRanges(
    size_t /*numRows*/,
    std::span<const velox::BaseVector::CopyRange> /*ranges*/,
    velox::vector_size_t /*outputSize*/) {}
#endif

// Returns the nulls of 'output' for a read to write, or null when the read has
// no null rows and 'output' has no nulls. An output without nulls has no null
// rows, so such a read leaves it without them instead of allocating them only
// to mark its rows not null.
uint64_t* maybeMutableRawNulls(velox::BaseVector& output, bool hasNulls) {
  if (!hasNulls && output.rawNulls() == nullptr) {
    return nullptr;
  }
  return output.mutableRawNulls();
}

// Returns the output row where 'outputRanges' start when they write dense
// output rows, one range right after another, so that a read can decode them
// in place. Returns std::nullopt otherwise. The source rows of the ranges are
// always dense: they index the decoded rows of the read in order.
std::optional<velox::vector_size_t> denseStartRow(
    std::span<const velox::BaseVector::CopyRange> outputRanges) {
  if (outputRanges.empty()) {
    return std::nullopt;
  }
  for (size_t i{1}; i < outputRanges.size(); ++i) {
    const auto& prevRange = outputRanges[i - 1];
    if (outputRanges[i].targetIndex !=
        prevRange.targetIndex + prevRange.count) {
      return std::nullopt;
    }
  }
  return outputRanges.front().targetIndex;
}

// Marks the rows of 'outputRanges' not null in 'rawNulls', unless it is null.
void setNotNull(
    uint64_t* rawNulls,
    std::span<const velox::BaseVector::CopyRange> outputRanges) {
  if (rawNulls == nullptr) {
    return;
  }
  for (const auto& range : outputRanges) {
    velox::bits::fillBits(
        rawNulls,
        range.targetIndex,
        range.targetIndex + range.count,
        velox::bits::kNotNull);
  }
}

// Validates the selected ranges against 'output' and returns it as 'T', ready
// for a scattered write. The caller owns 'output' and picks where each range
// lands, so the vector is never re-initialized here; resizing to the row count
// it already has is what grows the type-specific buffers and shorter children.
template <typename T>
T* prepareSelectedOutput(
    std::span<const RowRange> sourceRanges,
    std::span<const velox::BaseVector::CopyRange> outputRanges,
    velox::VectorPtr& output) {
  NIMBLE_CHECK_NOT_NULL(output);
  validateCopyRanges(countRows(sourceRanges), outputRanges, output->size());
  NIMBLE_CHECK(!sourceRanges.empty(), "Source ranges must not be empty");
  NIMBLE_CHECK_EQ(sourceRanges.size(), outputRanges.size());
  output->resetDataDependentFlags(nullptr);
  auto* vector = output->asChecked<T>();
  vector->resize(output->size());
  return vector;
}

// Bytes needed for a packed null bitvector in velox.
constexpr uint64_t nullBytes(uint32_t rowCount) {
  return velox::bits::nbytes(rowCount);
}

// Ensures nulls can hold |rowCount| values.
char* ensureNulls(velox::BaseVector* vector, uint32_t rowCount) {
  return vector->mutableNulls(rowCount)->template asMutable<char>();
}

// Zeroes vector's null vector (aka make it 'all null').
void zeroNulls(velox::BaseVector* vector, uint32_t rowCount) {
  memset(ensureNulls(vector, rowCount), 0, nullBytes(rowCount));
}

// TODO: consider to use prepareForReuse in velox.
template <typename T>
T* verifyVectorState(velox::VectorPtr& vector) {
  // we want vector AND all its nested children to not be referenced by anyone
  // else (e.g. ref count of 1 recursively). Use BaseVector::reusable
  // from Velox to check this.
  if (vector != nullptr) {
    auto* casted = vector->as<T>();
    if ((casted != nullptr) && velox::BaseVector::recursivelyReusable(vector)) {
      return casted;
    }
    vector.reset();
  }
  return nullptr;
}

// Ensure the internal buffer to vector are refCounted to one
template <typename... T>
inline void resetIfNotWritable(velox::VectorPtr& vector, T&... buffer) {
  // The result vector and the buffer both hold reference, so refCount is at
  // least 2
  auto resetIfShared = [](auto& buffer) {
    if (!buffer) {
      return false;
    }
    const bool reset = buffer->refCount() > 2;
    if (reset) {
      buffer.reset();
    }
    return reset;
  };

  // Reset every shared buffer, not just the first one found. The next read
  // decodes into each kept buffer in place.
  bool anyShared{false};
  ((anyShared |= resetIfShared(buffer)), ...);
  if (anyShared) {
    vector.reset();
  }
}

// Resets 'vector' if it has no rows to keep, so the caller allocates its
// offsets and sizes. Growing an empty vector would copy and zero-fill offsets
// and sizes that the decoder overwrites.
inline void resetIfEmpty(velox::VectorPtr& vector) {
  if (vector != nullptr && vector->size() == 0) {
    vector.reset();
  }
}

template <typename T, bool ShouldAllocate = true>
void ensureBuffer(
    velox::BufferPtr* buffer,
    size_t elementCount,
    velox::memory::MemoryPool* pool) {
  if constexpr (std::is_same_v<T, bool>) {
    const auto newSize = velox::bits::nbytes(elementCount);
    if (*buffer) {
      if (newSize <= (*buffer)->capacity()) {
        (*buffer)->setSize(newSize);
        return;
      }
    }

    if constexpr (ShouldAllocate) {
      *buffer = velox::AlignedBuffer::allocate<char>(newSize, pool);
    } else {
      *buffer = nullptr;
    }
  } else {
    if (*buffer) {
      const auto newSize = velox::checkedMultiply(elementCount, sizeof(T));
      if (newSize <= (*buffer)->capacity()) {
        (*buffer)->setSize(newSize);
        return;
      }
    }

    if constexpr (ShouldAllocate) {
      *buffer = velox::AlignedBuffer::allocate<T>(elementCount, pool);
    } else {
      *buffer = nullptr;
    }
  }
}

template <typename T>
struct VectorInitializer {};

template <typename T>
struct VectorInitializer<velox::FlatVector<T>> {
  static velox::FlatVector<T>* initialize(
      const velox::TypePtr& veloxType,
      uint64_t rowCount,
      velox::memory::MemoryPool* pool,
      velox::VectorPtr& output,
      velox::BufferPtr values = nullptr) {
    auto vector = verifyVectorState<velox::FlatVector<T>>(output);
    velox::BufferPtr nulls;

    if (vector) {
      nulls = vector->nulls();
      values = vector->values();
      resetIfNotWritable(output, nulls, values);
    }

    ensureBuffer<bool, /*ShouldAllocate=*/false>(&nulls, rowCount, pool);

    if (output != nullptr) {
      // The caller resizes the reused vector's owned storage before writing.
      ensureBuffer<T, /*ShouldAllocate=*/false>(&values, rowCount, pool);
      return static_cast<velox::FlatVector<T>*>(output.get());
    }

    ensureBuffer<T>(&values, rowCount, pool);
    output = std::make_shared<velox::FlatVector<T>>(
        pool,
        veloxType,
        nulls,
        rowCount,
        values,
        std::vector<velox::BufferPtr>());

    return static_cast<velox::FlatVector<T>*>(output.get());
  }
};

template <>
struct VectorInitializer<velox::ArrayVector> {
  static velox::ArrayVector* initialize(
      const velox::TypePtr& veloxType,
      uint64_t rowCount,
      velox::memory::MemoryPool* pool,
      velox::VectorPtr& output) {
    auto vector = verifyVectorState<velox::ArrayVector>(output);
    velox::BufferPtr nulls, sizes, offsets;
    velox::VectorPtr elements;

    if (vector) {
      nulls = vector->nulls();
      sizes = vector->sizes();
      offsets = vector->offsets();
      elements = vector->elements();
      resetIfNotWritable(output, nulls, sizes, offsets);
    }
    resetIfEmpty(output);

    ensureBuffer<bool, /*ShouldAllocate=*/false>(&nulls, rowCount, pool);

    if (output != nullptr) {
      // The caller resizes the reused vector's owned storage before writing.
      ensureBuffer<velox::vector_size_t, /*ShouldAllocate=*/false>(
          &offsets, rowCount, pool);
      ensureBuffer<velox::vector_size_t, /*ShouldAllocate=*/false>(
          &sizes, rowCount, pool);
      return static_cast<velox::ArrayVector*>(output.get());
    }

    ensureBuffer<velox::vector_size_t>(&offsets, rowCount, pool);
    ensureBuffer<velox::vector_size_t>(&sizes, rowCount, pool);
    output = std::make_shared<velox::ArrayVector>(
        pool,
        veloxType,
        nulls,
        rowCount,
        std::move(offsets),
        std::move(sizes),
        /* elements */ elements,
        0 /*nullCount*/);

    return static_cast<velox::ArrayVector*>(output.get());
  }
};

template <>
struct VectorInitializer<velox::MapVector> {
  static velox::MapVector* initialize(
      const velox::TypePtr& veloxType,
      uint64_t rowCount,
      velox::memory::MemoryPool* pool,
      velox::VectorPtr& output) {
    auto vector = verifyVectorState<velox::MapVector>(output);
    velox::BufferPtr nulls, sizes, offsets;
    velox::VectorPtr mapKeys, mapValues;

    if (vector) {
      nulls = vector->nulls();
      sizes = vector->sizes();
      offsets = vector->offsets();
      mapKeys = vector->mapKeys();
      mapValues = vector->mapValues();
      resetIfNotWritable(output, nulls, sizes, offsets);
    }
    resetIfEmpty(output);

    ensureBuffer<bool, /*ShouldAllocate=*/false>(&nulls, rowCount, pool);

    if (output != nullptr) {
      // The caller resizes the reused vector's owned storage before writing.
      ensureBuffer<velox::vector_size_t, /*ShouldAllocate=*/false>(
          &offsets, rowCount, pool);
      ensureBuffer<velox::vector_size_t, /*ShouldAllocate=*/false>(
          &sizes, rowCount, pool);
      return static_cast<velox::MapVector*>(output.get());
    }

    ensureBuffer<velox::vector_size_t>(&offsets, rowCount, pool);
    ensureBuffer<velox::vector_size_t>(&sizes, rowCount, pool);
    output = std::make_shared<velox::MapVector>(
        pool,
        veloxType,
        nulls,
        rowCount,
        std::move(offsets),
        std::move(sizes),
        /* keys*/ mapKeys,
        /*values*/ mapValues,
        0 /*nullCount*/);

    return static_cast<velox::MapVector*>(output.get());
  }
};

template <>
struct VectorInitializer<velox::RowVector> {
  static velox::RowVector* initialize(
      const velox::TypePtr& veloxType,
      uint64_t rowCount,
      velox::memory::MemoryPool* pool,
      velox::VectorPtr& output) {
    auto* vector = verifyVectorState<velox::RowVector>(output);
    velox::BufferPtr nulls;
    std::vector<velox::VectorPtr> childrenVectors;
    if (vector != nullptr) {
      nulls = vector->nulls();
      childrenVectors = vector->children();
      resetIfNotWritable(output, nulls);
    } else {
      childrenVectors.resize(veloxType->size());
    }

    ensureBuffer<bool, /*ShouldAllocate=*/false>(&nulls, rowCount, pool);

    if (output == nullptr) {
      output = std::make_shared<velox::RowVector>(
          pool,
          veloxType,
          nulls,
          rowCount,
          std::move(childrenVectors),
          /*nullCount=*/0);
    }
    return static_cast<velox::RowVector*>(output.get());
  }
};

class NullColumnReader final : public FieldReader {
 public:
  NullColumnReader(velox::memory::MemoryPool& pool, velox::TypePtr type)
      : FieldReader{pool, std::move(type), nullptr} {}

  std::optional<std::pair<uint32_t, uint64_t>> estimatedRowSize() const final {
    return std::optional<std::pair<uint32_t, uint64_t>>({0, 0});
  }

  folly::coro::Task<void> co_next(
      uint32_t count,
      velox::VectorPtr& output,
      const velox::bits::Bitmap* scatterBitmap) final {
    ensureNullConstant(type_, scatterCount(count, scatterBitmap), output);
    co_return;
  }

  folly::coro::Task<void> co_read(
      std::span<const RowRange> sourceRanges,
      std::span<const velox::BaseVector::CopyRange> outputRanges,
      velox::VectorPtr& output) final {
    NIMBLE_CHECK_NOT_NULL(output);
    validateCopyRanges(countRows(sourceRanges), outputRanges, output->size());
    output->resetDataDependentFlags(nullptr);
    auto* rawOutputNulls = output->mutableRawNulls();
    for (const auto& range : outputRanges) {
      velox::bits::fillBits(
          rawOutputNulls,
          range.targetIndex,
          range.targetIndex + range.count,
          velox::bits::kNull);
    }
    co_return;
  }

  folly::coro::Task<void> co_skip(uint32_t /*count*/) final {
    co_return;
  }
};

class NullFieldReaderFactory final : public FieldReaderFactory {
 public:
  NullFieldReaderFactory(
      velox::TypePtr veloxType,
      velox::memory::MemoryPool* pool)
      : FieldReaderFactory{std::move(veloxType), /*nimbleType=*/nullptr, pool} {
  }

  std::unique_ptr<FieldReader> createReader(
      const folly::F14FastMap<
          offset_size,
          std::unique_ptr<Decoder>>& /* decoders */) final {
    return createNullColumnReader();
  }
};

template <typename T>
static auto wrap(T& t) {
  return [&]() -> T& { return t; };
}

template <typename TRequested, typename TData>
struct IsBool : std::false_type {};

template <>
struct IsBool<bool, bool> : std::true_type {};

template <typename TRequested, typename TData, typename = void>
struct ScalarFieldReaderBase;

template <typename TRequested, typename TData>
struct ScalarFieldReaderBase<
    TRequested,
    TData,
    std::enable_if_t<IsBool<TRequested, TData>::value>> {
  explicit ScalarFieldReaderBase(velox::memory::MemoryPool& pool)
      : buf_{&pool} {}

  bool* ensureBuffer(uint32_t rowCount) {
    buf_.reserve(rowCount);
    auto* data = buf_.data();
    std::fill(data, data + rowCount, false);
    return data;
  }

  // Reuses pool-backed scratch storage across selected reads.
  Vector<bool> buf_;
};

template <typename TRequested, typename TData>
struct ScalarFieldReaderBase<
    TRequested,
    TData,
    std::enable_if_t<!IsBool<TRequested, TData>::value>> {
  explicit ScalarFieldReaderBase(velox::memory::MemoryPool& pool)
      : buffer_{&pool} {}

  TData* ensureBuffer(uint32_t rowCount) {
    buffer_.resize(rowCount);
    return buffer_.data();
  }

  // Avoids allocating dense decode storage before every scatter or upcast.
  Vector<TData> buffer_;
};

// TRequested is the requested data type from the reader, TData is the
// data type as stored in the file's schema
template <typename TRequested, typename TData>
class ScalarFieldReader final
    : public FieldReader,
      private ScalarFieldReaderBase<TRequested, TData> {
 public:
  ScalarFieldReader(
      velox::memory::MemoryPool& pool,
      velox::TypePtr type,
      Decoder* decoder)
      : FieldReader(pool, std::move(type), decoder),
        ScalarFieldReaderBase<TRequested, TData>{pool} {
    if constexpr (
        (isSignedIntegralType<TRequested>() && !isSignedIntegralType<TData>() &&
         !isBoolType<TData>()) ||
        (isUnsignedIntegralType<TRequested>() &&
         !isUnsignedIntegralType<TData>()) ||
        (isFloatingPointType<TRequested>() && !isFloatingPointType<TData>()) ||
        sizeof(TRequested) < sizeof(TData)) {
      NIMBLE_FAIL("Incompatabile data type and requested type");
    }
  }

  using FieldReader::FieldReader;

  std::optional<std::pair<uint32_t, uint64_t>> estimatedRowSize() const final {
    uint64_t totalBytes{0};
    const auto* encoding = decoder_->encoding();
    NIMBLE_CHECK_NOT_NULL(
        encoding, "Decoder must be loaded for output size estimation.");
    const auto rowCount = encoding->rowCount();

    if (encoding->isNullable()) {
      // Adding memory for velox::BaseVector::nulls_
      totalBytes += rowCount / 8;
    }

    NIMBLE_CHECK(
        type_->isPrimitiveType(),
        "Velox type must be primitive in ScalarFieldReader");
    NIMBLE_CHECK(
        type_->isFixedWidth(),
        "Velox type must be fixed width in ScalarFieldReader");
    const auto veloxType = type_->kind();

    switch (veloxType) {
      case velox::TypeKind::BOOLEAN:
        // Bit packed representation for bool type
        totalBytes += rowCount / 8;
        break;
      case velox::TypeKind::TINYINT:
        totalBytes += rowCount *
            sizeof(velox::TypeTraits<velox::TypeKind::TINYINT>::NativeType);
        break;
      case velox::TypeKind::SMALLINT:
        totalBytes += rowCount *
            sizeof(velox::TypeTraits<velox::TypeKind::SMALLINT>::NativeType);
        break;
      case velox::TypeKind::INTEGER:
        totalBytes += rowCount *
            sizeof(velox::TypeTraits<velox::TypeKind::INTEGER>::NativeType);
        break;
      case velox::TypeKind::BIGINT:
        totalBytes += rowCount *
            sizeof(velox::TypeTraits<velox::TypeKind::BIGINT>::NativeType);
        break;
      case velox::TypeKind::REAL:
        totalBytes += rowCount *
            sizeof(velox::TypeTraits<velox::TypeKind::REAL>::NativeType);
        break;
      case velox::TypeKind::DOUBLE:
        totalBytes += rowCount *
            sizeof(velox::TypeTraits<velox::TypeKind::DOUBLE>::NativeType);
        break;
      case velox::TypeKind::TIMESTAMP:
        totalBytes += rowCount *
            sizeof(velox::TypeTraits<velox::TypeKind::TIMESTAMP>::NativeType);
        break;
      case velox::TypeKind::HUGEINT:
        totalBytes += rowCount *
            sizeof(velox::TypeTraits<velox::TypeKind::HUGEINT>::NativeType);
        break;
      default:
        return std::nullopt;
    }
    return std::optional<std::pair<uint32_t, uint64_t>>(
        {rowCount, totalBytes / rowCount});
  }

  folly::coro::Task<void> co_next(
      uint32_t count,
      velox::VectorPtr& output,
      const velox::bits::Bitmap* scatterBitmap) final {
    const auto rowCount = scatterCount(count, scatterBitmap);
    read(
        rowCount,
        output,
        [&](void* values,
            std::vector<velox::BufferPtr>& stringBuffers,
            std::function<void*()> getOutputNulls) {
          return decoder_->next(
              count,
              values,
              std::move(getOutputNulls),
              stringBuffers,
              scatterBitmap);
        });
    co_return;
  }

  folly::coro::Task<void> co_read(
      std::span<const RowRange> sourceRanges,
      std::span<const velox::BaseVector::CopyRange> outputRanges,
      velox::VectorPtr& output) final {
    NIMBLE_CHECK_NOT_NULL(output);
    validateCopyRanges(countRows(sourceRanges), outputRanges, output->size());
    output->resetDataDependentFlags(nullptr);
    auto* vector = output->asFlatVector<TRequested>();
    NIMBLE_CHECK_NOT_NULL(vector, "Scattered read requires flat output");

    const auto rowCount = countRows(sourceRanges);
    if constexpr (
        std::is_same_v<TRequested, TData> && !std::is_same_v<TData, bool>) {
      if (const auto startRow = denseStartRow(outputRanges)) {
        denseRead(sourceRanges, outputRanges, *startRow, rowCount, *output);
        co_return;
      }
    }

    auto* values = this->ensureBuffer(rowCount);
    velox::BufferPtr nulls;
    std::vector<velox::BufferPtr> stringBuffers;
    const auto nonNullCount = decoder_->read(
        sourceRanges,
        TypeTraits<TData>::dataType,
        values,
        [&]() {
          ensureBuffer<bool>(&nulls, rowCount, pool_);
          return nulls->asMutable<void>();
        },
        stringBuffers);
    const uint64_t* nullBits{nullptr};
    if (nonNullCount != rowCount) {
      NIMBLE_CHECK_NOT_NULL(nulls);
      nullBits = nulls->as<uint64_t>();
    }
    auto* rawOutputNulls = maybeMutableRawNulls(*output, nullBits != nullptr);

    if constexpr (std::is_same_v<TRequested, bool>) {
      auto* outputValues = vector->template mutableRawValues<uint64_t>();
      if (nullBits == nullptr) {
        setNotNull(rawOutputNulls, outputRanges);
        for (const auto& range : outputRanges) {
          for (velox::vector_size_t i{0}; i < range.count; ++i) {
            velox::bits::setBit(
                outputValues,
                range.targetIndex + i,
                values[range.sourceIndex + i]);
          }
        }
      } else {
        for (const auto& range : outputRanges) {
          velox::bits::copyBits(
              nullBits,
              range.sourceIndex,
              rawOutputNulls,
              range.targetIndex,
              range.count);
          for (velox::vector_size_t i{0}; i < range.count; ++i) {
            const auto sourceIndex = range.sourceIndex + i;
            const auto targetIndex = range.targetIndex + i;
            const bool isNull = !velox::bits::isBitSet(nullBits, sourceIndex);
            velox::bits::setBit(
                outputValues, targetIndex, !isNull && values[sourceIndex]);
          }
        }
      }
    } else {
      auto* outputValues = vector->mutableRawValues();
      if (nullBits == nullptr) {
        setNotNull(rawOutputNulls, outputRanges);
        for (const auto& range : outputRanges) {
          if constexpr (std::is_same_v<TRequested, TData>) {
            std::copy_n(
                values + range.sourceIndex,
                range.count,
                outputValues + range.targetIndex);
          } else {
            for (velox::vector_size_t i{0}; i < range.count; ++i) {
              outputValues[range.targetIndex + i] =
                  static_cast<TRequested>(values[range.sourceIndex + i]);
            }
          }
        }
      } else {
        for (const auto& range : outputRanges) {
          velox::bits::copyBits(
              nullBits,
              range.sourceIndex,
              rawOutputNulls,
              range.targetIndex,
              range.count);
          for (velox::vector_size_t i{0}; i < range.count; ++i) {
            const auto sourceIndex = range.sourceIndex + i;
            const auto targetIndex = range.targetIndex + i;
            const bool isNull = !velox::bits::isBitSet(nullBits, sourceIndex);
            outputValues[targetIndex] = isNull
                ? TRequested{}
                : static_cast<TRequested>(values[sourceIndex]);
          }
        }
      }
    }
    co_return;
  }

  folly::coro::Task<void> co_skip(uint32_t count) final {
    decoder_->skip(count);
    co_return;
  }

 private:
  // Decodes 'sourceRanges' straight into the values of 'output' from row
  // 'startRow', which the output ranges fill densely, instead of decoding into
  // the scratch buffer and copying each range. The decoder writes nulls from
  // bit 0, so they still go through a buffer of their own.
  void denseRead(
      std::span<const RowRange> sourceRanges,
      std::span<const velox::BaseVector::CopyRange> outputRanges,
      velox::vector_size_t startRow,
      uint32_t rowCount,
      velox::BaseVector& output) {
    auto* outputValues =
        output.asFlatVector<TRequested>()->mutableRawValues() + startRow;
    const auto nonNullCount = decoder_->read(
        sourceRanges,
        TypeTraits<TData>::dataType,
        outputValues,
        [&]() {
          ensureBuffer<bool>(&denseReadNulls_, rowCount, pool_);
          return denseReadNulls_->asMutable<void>();
        },
        stringBuffers_);
    if (nonNullCount == rowCount) {
      setNotNull(
          maybeMutableRawNulls(output, /*hasNulls=*/false), outputRanges);
      return;
    }
    NIMBLE_CHECK_NOT_NULL(denseReadNulls_);
    velox::bits::copyBits(
        denseReadNulls_->as<uint64_t>(),
        0,
        maybeMutableRawNulls(output, /*hasNulls=*/true),
        startRow,
        rowCount);
  }

  template <typename ReadFunction>
  void
  read(uint32_t rowCount, velox::VectorPtr& output, ReadFunction readFunction) {
    auto vector = VectorInitializer<velox::FlatVector<TRequested>>::initialize(
        type_, rowCount, pool_, output);
    vector->resize(rowCount);

    const auto upcastNoNulls = [&vector]() {
      const auto vecRowCount = vector->size();
      if (vecRowCount == 0) {
        return;
      }
      auto* to = vector->mutableRawValues();
      const auto* from = vector->template rawValues<TData>();
      // we can't use for (uint32_t i = vecRowCount - 1; i >= 0; --i)
      // for the loop control, because for unsigned int, i >= 0 is always true,
      // it becomes an infinite loop
      for (uint32_t i = 0; i < vecRowCount; ++i) {
        to[vecRowCount - i - 1] =
            static_cast<TRequested>(from[vecRowCount - i - 1]);
      }
    };

    const auto upcastWithNulls = [&vector]() {
      const auto vecRowCount = vector->size();
      if (vecRowCount == 0) {
        return;
      }
      auto* to = vector->mutableRawValues();
      const auto* from = vector->template rawValues<TData>();
      for (uint32_t i = 0; i < vecRowCount; ++i) {
        if (vector->isNullAt(vecRowCount - i - 1)) {
          to[vecRowCount - i - 1] = TRequested();
        } else {
          to[vecRowCount - i - 1] =
              static_cast<TRequested>(from[vecRowCount - i - 1]);
        }
      }
    };

    uint32_t nonNullCount{0};
    // Unused string buffer container for api
    std::vector<velox::BufferPtr> stringBuffers;
    if constexpr (IsBool<TRequested, TData>::value) {
      // TODO: implement method for bitpacked bool
      auto* buf = this->ensureBuffer(rowCount);
      nonNullCount = readFunction(
          buf, stringBuffers, [&]() { return ensureNulls(vector, rowCount); });

      NIMBLE_DCHECK_EQ(
          vector->values()->size(),
          velox::bits::nbytes(rowCount),
          "Unexpected values buffer size.");
      auto* target = vector->values()->template asMutable<char>();
      std::fill(target, target + velox::bits::nbytes(rowCount), 0);
      if (nonNullCount == rowCount) {
        velox::bits::packBitmap(std::span<const bool>{buf, rowCount}, target);
      } else {
        for (uint32_t i = 0; i < rowCount; ++i) {
          if (!vector->isNullAt(i)) {
            velox::bits::maybeSetBit(target, i, buf[i]);
          }
        }
      }
    } else {
      NIMBLE_DCHECK_EQ(
          vector->values()->size(),
          (rowCount * sizeof(TRequested)),
          "Unexpected values buffer size.");
      nonNullCount = readFunction(
          vector->values()->template asMutable<TRequested>(),
          stringBuffers,
          [&]() { return ensureNulls(vector, rowCount); });
    }

    if (nonNullCount == rowCount) {
      vector->resetNulls();
      if constexpr (sizeof(TRequested) > sizeof(TData)) {
        upcastNoNulls();
      }
    } else {
      vector->setNullCount(rowCount - nonNullCount);
      if constexpr (sizeof(TRequested) > sizeof(TData)) {
        upcastWithNulls();
      }
    }
  }

  // Holds the nulls that denseRead() decodes, reused across reads.
  velox::BufferPtr denseReadNulls_;
};

template <typename T>
class ScalarFieldReaderFactory final : public FieldReaderFactory {
 public:
  ScalarFieldReaderFactory(
      velox::TypePtr veloxType,
      const Type* type,
      velox::memory::MemoryPool* pool)
      : FieldReaderFactory{std::move(veloxType), type, pool} {}

  std::unique_ptr<FieldReader> createReader(
      const folly::F14FastMap<offset_size, std::unique_ptr<Decoder>>& decoders)
      final {
    const auto& descriptor = nimbleType_->asScalar().scalarDescriptor();
    switch (descriptor.scalarKind()) {
      case ScalarKind::Bool: {
        return createReaderImpl<ScalarFieldReader<T, bool>>(
            decoders, descriptor);
      }
      case ScalarKind::Int8: {
        return createReaderImpl<ScalarFieldReader<T, int8_t>>(
            decoders, descriptor);
      }
      case ScalarKind::Int16: {
        return createReaderImpl<ScalarFieldReader<T, int16_t>>(
            decoders, descriptor);
      }
      case ScalarKind::Int32: {
        return createReaderImpl<ScalarFieldReader<T, int32_t>>(
            decoders, descriptor);
      }
      case ScalarKind::Int64: {
        return createReaderImpl<ScalarFieldReader<T, int64_t>>(
            decoders, descriptor);
      }
      case ScalarKind::Float: {
        return createReaderImpl<ScalarFieldReader<T, float>>(
            decoders, descriptor);
      }
      case ScalarKind::Double: {
        return createReaderImpl<ScalarFieldReader<T, double>>(
            decoders, descriptor);
      }
      case ScalarKind::UInt8:
      case ScalarKind::UInt16:
      case ScalarKind::UInt32: {
        return createReaderImpl<ScalarFieldReader<T, uint32_t>>(
            decoders, descriptor);
      }
      case ScalarKind::UInt64:
      case ScalarKind::String:
      case ScalarKind::Binary:
      case ScalarKind::Undefined: {
        NIMBLE_UNSUPPORTED(
            "Unsupported nimble scalar type: {}.",
            toString(descriptor.scalarKind()));
      }
    }
    NIMBLE_UNREACHABLE(
        "Should not have nimble scalar type: {}.",
        toString(descriptor.scalarKind()))
  }
};

class StringFieldReader final : public FieldReader {
 public:
  StringFieldReader(
      velox::memory::MemoryPool& pool,
      velox::TypePtr type,
      Decoder* decoder,
      std::vector<std::string_view>& buffer)
      : FieldReader{pool, std::move(type), decoder}, buffer_{buffer} {}

  std::optional<std::pair<uint32_t, uint64_t>> estimatedRowSize() const final {
    uint64_t totalBytes{0};
    const auto* encoding = decoder_->encoding();
    NIMBLE_CHECK_NOT_NULL(
        encoding, "Decoder must be loaded for output size estimation.");
    const auto* innerEncoding = encoding;
    const auto rowCount = encoding->rowCount();

    if (encoding->isNullable()) {
      // Adding memory for velox::BaseVector::nulls_
      totalBytes += rowCount / 8;
      const auto* nullableEncoding =
          dynamic_cast<const NullableEncoding<std::string_view>*>(encoding);
      NIMBLE_CHECK_NOT_NULL(
          nullableEncoding,
          "NullableEncoding is not used for nullable string field.");
      innerEncoding = nullableEncoding->nonNulls();
    }

    // TODO: support more encodings (or do encoding traversal), DICT, RLE, etc.
    // We currently only estimate trivial encoded string field.
    if (const auto* trivialEncoding =
            dynamic_cast<const TrivialEncoding<std::string_view>*>(
                innerEncoding)) {
      // Adding overhead for velox::StringView. 4 bytes for inline, 16 bytes for
      // non-inline
      const auto nonNullCount = trivialEncoding->rowCount();
      const auto payloadBytes = trivialEncoding->uncompressedDataBytes();
      // Non-null entries overhead
      totalBytes +=
          ((payloadBytes / nonNullCount) > velox::StringView::kInlineSize ? 16
                                                                          : 4) *
          nonNullCount;
      // Null entries overhead
      totalBytes += (rowCount - nonNullCount) * 16;

      // Adding actual string content payload size
      totalBytes += payloadBytes;
    } else {
      return std::nullopt;
    }

    return rowCount == 0 ? std::optional<std::pair<uint32_t, uint64_t>>({0, 0})
                         : std::optional<std::pair<uint32_t, uint64_t>>(
                               {rowCount, totalBytes / rowCount});
  }

  folly::coro::Task<void> co_next(
      uint32_t count,
      velox::VectorPtr& output,
      const velox::bits::Bitmap* scatterBitmap) final {
    const auto rowCount = scatterCount(count, scatterBitmap);
    read(
        rowCount,
        output,
        [&](void* values,
            std::vector<velox::BufferPtr>& stringBuffers,
            std::function<void*()> getOutputNulls) {
          return decoder_->next(
              count,
              values,
              std::move(getOutputNulls),
              stringBuffers,
              scatterBitmap);
        });
    co_return;
  }

  folly::coro::Task<void> co_read(
      std::span<const RowRange> sourceRanges,
      std::span<const velox::BaseVector::CopyRange> outputRanges,
      velox::VectorPtr& output) final {
    NIMBLE_CHECK_NOT_NULL(output);
    validateCopyRanges(countRows(sourceRanges), outputRanges, output->size());
    output->resetDataDependentFlags(nullptr);
    auto* vector = output->asFlatVector<velox::StringView>();
    NIMBLE_CHECK_NOT_NULL(vector, "Scattered read requires flat string output");

    const auto rowCount = countRows(sourceRanges);
    auto* values = ensureBuffer(rowCount);
    velox::BufferPtr nulls;
    std::vector<velox::BufferPtr> stringBuffers;
    const auto nonNullCount = decoder_->read(
        sourceRanges,
        DataType::String,
        values,
        [&]() {
          facebook::nimble::ensureBuffer<bool>(&nulls, rowCount, pool_);
          return nulls->asMutable<void>();
        },
        stringBuffers);
    const uint64_t* nullBits{nullptr};
    if (nonNullCount != rowCount) {
      NIMBLE_CHECK_NOT_NULL(nulls);
      nullBits = nulls->as<uint64_t>();
    }
    for (const auto& stringBuffer : stringBuffers) {
      vector->addStringBuffer(stringBuffer);
    }
    auto* rawOutputNulls = maybeMutableRawNulls(*output, nullBits != nullptr);
    auto* outputValues = vector->mutableRawValues();

    if (nullBits == nullptr) {
      setNotNull(rawOutputNulls, outputRanges);
      for (const auto& range : outputRanges) {
        for (velox::vector_size_t i{0}; i < range.count; ++i) {
          const auto& value = values[range.sourceIndex + i];
          outputValues[range.targetIndex + i] = velox::StringView{
              value.data(), static_cast<int32_t>(value.size())};
        }
      }
    } else {
      for (const auto& range : outputRanges) {
        velox::bits::copyBits(
            nullBits,
            range.sourceIndex,
            rawOutputNulls,
            range.targetIndex,
            range.count);
        for (velox::vector_size_t i{0}; i < range.count; ++i) {
          const auto sourceIndex = range.sourceIndex + i;
          const auto targetIndex = range.targetIndex + i;
          if (velox::bits::isBitSet(nullBits, sourceIndex)) {
            const auto& value = values[sourceIndex];
            outputValues[targetIndex] = velox::StringView{
                value.data(), static_cast<int32_t>(value.size())};
          } else {
            outputValues[targetIndex] = velox::StringView{};
          }
        }
      }
    }
    co_return;
  }

  folly::coro::Task<void> co_skip(uint32_t count) final {
    decoder_->skip(count);
    co_return;
  }

 private:
  // Ensures reusable scratch storage can hold one dense selected-row batch.
  std::string_view* ensureBuffer(uint32_t rowCount) {
    buffer_.resize(rowCount);
    return buffer_.data();
  }

  template <typename ReadFunction>
  void
  read(uint32_t rowCount, velox::VectorPtr& output, ReadFunction readFunction) {
    auto vector =
        VectorInitializer<velox::FlatVector<velox::StringView>>::initialize(
            type_, rowCount, pool_, output);
    vector->resize(rowCount);
    auto* values = ensureBuffer(rowCount);

    std::vector<velox::BufferPtr> stringBuffers;
    // NOTE: the next diff will branch and use an earlier version
    // of copying string values or simple setter in flat vector.
    const auto nonNullCount = readFunction(
        values, stringBuffers, [&]() { return ensureNulls(vector, rowCount); });
    auto* valuesPtr = vector->mutableValues()->asMutable<velox::StringView>();
    if (nonNullCount == rowCount) {
      vector->resetNulls();
      for (uint32_t i = 0; i < rowCount; ++i) {
        valuesPtr[i] = velox::StringView(values[i].data(), values[i].length());
      }
    } else {
      vector->setNullCount(rowCount - nonNullCount);
      for (uint32_t i = 0; i < rowCount; ++i) {
        if (!vector->isNullAt(i)) {
          valuesPtr[i] =
              velox::StringView(values[i].data(), values[i].length());
        }
      }
    }
    // Use shared ownership of the buffers
    vector->setStringBuffers(std::move(stringBuffers));
  }

  // Reuses decoded string-view storage across reads to avoid per-call
  // allocation.
  std::vector<std::string_view>& buffer_;
};

class StringFieldReaderFactory final : public FieldReaderFactory {
 public:
  StringFieldReaderFactory(
      velox::TypePtr veloxType,
      const Type* type,
      velox::memory::MemoryPool* pool)
      : FieldReaderFactory{std::move(veloxType), type, pool} {}

  std::unique_ptr<FieldReader> createReader(
      const folly::F14FastMap<offset_size, std::unique_ptr<Decoder>>& decoders)
      final {
    return createReaderImpl<StringFieldReader>(
        decoders, nimbleType_->asScalar().scalarDescriptor(), wrap(buffer_));
  }

 private:
  std::vector<std::string_view> buffer_;
};

class TimestampMicroNanoFieldReader final : public FieldReader {
 public:
  TimestampMicroNanoFieldReader(
      velox::memory::MemoryPool& pool,
      velox::TypePtr type,
      Decoder* microsDecoder,
      Decoder* nanosDecoder)
      : FieldReader{pool, std::move(type), microsDecoder},
        nanosDecoder_{nanosDecoder},
        microsBuffer_{&pool},
        nanosBuffer_{&pool} {
    NIMBLE_DCHECK_NOT_NULL(
        nanosDecoder,
        "Nanoseconds decoder must exist when microseconds decoder exists");
  }

  std::optional<std::pair<uint32_t, uint64_t>> estimatedRowSize() const final {
    const auto* encoding = decoder_->encoding();
    NIMBLE_CHECK_NOT_NULL(
        encoding, "Decoder must be loaded for output size estimation.");

    const auto rowCount = encoding->rowCount();

    if (rowCount == 0) {
      return std::optional<std::pair<uint32_t, uint64_t>>({0, 0});
    }

    uint64_t totalBytes = rowCount *
        sizeof(velox::TypeTraits<velox::TypeKind::TIMESTAMP>::NativeType);

    if (encoding->isNullable()) {
      totalBytes += rowCount / 8;
    }

    return std::optional<std::pair<uint32_t, uint64_t>>(
        {rowCount, totalBytes / rowCount});
  }

  folly::coro::Task<void> co_next(
      uint32_t count,
      velox::VectorPtr& output,
      const velox::bits::Bitmap* scatterBitmap) final {
    const auto rowCount = scatterCount(count, scatterBitmap);
    auto vector =
        VectorInitializer<velox::FlatVector<velox::Timestamp>>::initialize(
            type_, rowCount, pool_, output);
    vector->resize(rowCount);
    microsBuffer_.resize(rowCount);

    std::vector<velox::BufferPtr> stringBuffers;
    auto nonNullCount = decoder_->next(
        count,
        microsBuffer_.data(),
        [&]() { return ensureNulls(vector, rowCount); },
        stringBuffers,
        scatterBitmap);

    stringBuffers.clear();
    nanosBuffer_.resize(nonNullCount);
    nanosDecoder_->next(
        nonNullCount,
        nanosBuffer_.data(),
        []() { return nullptr; },
        stringBuffers,
        nullptr);

    auto* rawValues = vector->mutableRawValues();

    if (nonNullCount == rowCount) {
      vector->resetNulls();
      for (velox::vector_size_t i = 0; i < rowCount; ++i) {
        rawValues[i] =
            convertToVeloxTimestamp(microsBuffer_[i], nanosBuffer_[i]);
      }
    } else {
      vector->setNullCount(rowCount - nonNullCount);
      velox::vector_size_t nanosIndex = 0;
      for (velox::vector_size_t i = 0; i < rowCount; ++i) {
        if (!vector->isNullAt(i)) {
          rawValues[i] = convertToVeloxTimestamp(
              microsBuffer_[i], nanosBuffer_[nanosIndex++]);
        }
      }
    }
    co_return;
  }

  folly::coro::Task<void> co_read(
      std::span<const RowRange> sourceRanges,
      std::span<const velox::BaseVector::CopyRange> outputRanges,
      velox::VectorPtr& output) final {
    NIMBLE_CHECK_NOT_NULL(output);
    const auto numRows = countRows(sourceRanges);
    validateCopyRanges(numRows, outputRanges, output->size());
    NIMBLE_CHECK(!sourceRanges.empty(), "Source ranges must not be empty");
    NIMBLE_CHECK_EQ(sourceRanges.size(), outputRanges.size());
    output->resetDataDependentFlags(nullptr);
    auto* vector = output->asFlatVector<velox::Timestamp>();
    NIMBLE_CHECK_NOT_NULL(vector, "Scattered read requires timestamp output");

    const auto endRow = sourceRanges.back().endRow;
    microsBuffer_.resize(endRow);
    const std::array<RowRange, 1> microsRange{{{0, endRow}}};
    const auto numNonNullRows = decoder_->read(
        microsRange,
        DataType::Int64,
        microsBuffer_.data(),
        [&]() {
          ensureBuffer<bool>(&microsNulls_, endRow, pool_);
          return microsNulls_->asMutable<void>();
        },
        stringBuffers_);
    // The nulls buffer outlives the call, so the decoded non-null count
    // rather than its presence tells whether this read wrote any nulls.
    const auto* rawMicrosNulls =
        numNonNullRows == endRow ? nullptr : microsNulls_->as<uint64_t>();

    const auto selectedNonNullRows =
        collectNanosRanges(sourceRanges, rawMicrosNulls);
    nanosBuffer_.resize(selectedNonNullRows);
    if (selectedNonNullRows > 0) {
      const auto numNanos = nanosDecoder_->read(
          nanosRanges_,
          DataType::Uint16,
          nanosBuffer_.data(),
          /*getOutputNulls=*/nullptr,
          stringBuffers_);
      NIMBLE_CHECK_EQ(
          numNanos,
          selectedNonNullRows,
          "Timestamp nanosecond streams must not contain nulls");
    }

    auto* rawOutputNulls =
        maybeMutableRawNulls(*output, rawMicrosNulls != nullptr);
    auto* rawValues = vector->mutableRawValues();
    uint32_t selectedNanosRow{0};
    for (size_t rangeIndex{0}; rangeIndex < sourceRanges.size(); ++rangeIndex) {
      const auto& sourceRange = sourceRanges[rangeIndex];
      const auto& outputRange = outputRanges[rangeIndex];
      NIMBLE_CHECK_EQ(sourceRange.numRows(), outputRange.count);
      // Output row holding source row 'row' of this range.
      const auto outputRowAt = [&](uint32_t row) {
        return outputRange.targetIndex +
            static_cast<velox::vector_size_t>(row - sourceRange.startRow);
      };
      const auto convertRows = [&](uint32_t startRow, uint32_t endRow) {
        for (uint32_t row{startRow}; row < endRow; ++row) {
          rawValues[outputRowAt(row)] = convertToVeloxTimestamp(
              microsBuffer_[row], nanosBuffer_[selectedNanosRow++]);
        }
      };
      if (rawMicrosNulls == nullptr) {
        setNotNull(rawOutputNulls, std::span{&outputRange, 1});
        convertRows(sourceRange.startRow, sourceRange.endRow);
        continue;
      }

      velox::bits::fillBits(
          rawOutputNulls,
          outputRange.targetIndex,
          outputRange.targetIndex + outputRange.count,
          velox::bits::kNull);
      // Null rows consume no nanosecond value, so their output slots are
      // filled with a default timestamp rather than left uninitialized.
      uint32_t nullRunBegin{sourceRange.startRow};
      const auto fillNullRows = [&](uint32_t endRow) {
        std::fill(
            rawValues + outputRowAt(nullRunBegin),
            rawValues + outputRowAt(endRow),
            velox::Timestamp{});
      };
      forEachSetBitRun(
          rawMicrosNulls,
          sourceRange.startRow,
          sourceRange.endRow,
          [&](uint32_t runBegin, uint32_t runEnd) {
            fillNullRows(runBegin);
            velox::bits::fillBits(
                rawOutputNulls,
                outputRowAt(runBegin),
                outputRowAt(runEnd),
                velox::bits::kNotNull);
            convertRows(runBegin, runEnd);
            nullRunBegin = runEnd;
          });
      fillNullRows(sourceRange.endRow);
    }
    NIMBLE_CHECK_EQ(selectedNanosRow, selectedNonNullRows);
    co_return;
  }

  folly::coro::Task<void> co_skip(uint32_t count) final {
    std::array<int64_t, kSkipBatchSize> microsBuffer{};
    std::array<char, nullBytes(kSkipBatchSize)> nulls{};
    uint32_t nonNullCount = 0;

    std::vector<velox::BufferPtr> stringBuffers;
    while (count > 0) {
      auto readSize = std::min(count, kSkipBatchSize);
      nonNullCount += decoder_->next(
          readSize,
          microsBuffer.data(),
          [&]() { return nulls.data(); },
          stringBuffers,
          /* scatterBitmap */ nullptr);
      count -= readSize;
    }

    if (nonNullCount > 0) {
      nanosDecoder_->skip(nonNullCount);
    }
    co_return;
  }

  void reset() final {
    FieldReader::reset();
    nanosDecoder_->reset();
  }

 private:
  // - Nimble stores time as:
  //     micros         -> whole microseconds since epoch
  //     subMicrosNanos -> extra nanoseconds inside the microsecond [0, 999]
  // - Velox stores time as:
  //     seconds + nanos (0 <= nanos < 1_000_000_000)
  //
  // The math below splits 'micros' into whole seconds and the remainder, then
  // converts the remainder to nanoseconds and adds the sub-microsecond nanos.
  // For negative remainders, we use a branchless correction to ensure nanos
  // is always positive.
  static velox::Timestamp convertToVeloxTimestamp(
      int64_t micros,
      uint16_t subMicrosNanos) {
    int64_t seconds = micros / 1000000;
    int64_t remainder = micros % 1000000;
    // Branchless Sign Correction
    // If micros was negative (e.g., -100us), remainder will be -100.
    // We need to borrow 1 second to make the remainder positive.
    // mask will be -1 (0xFF...FF) if remainder < 0, else 0.
    int64_t mask = remainder >> 63;
    // If negative: seconds -= 1; remainder += 1000000;
    seconds += mask;
    remainder += (1000000 & mask);
    // remainder is now guaranteed [0, 999999].
    // Convert remainder micros to nanos (* 1000) and add the fractional nanos.
    uint64_t nanos = static_cast<uint64_t>(remainder) * 1000 + subMicrosNanos;
    return velox::Timestamp(seconds, nanos);
  }

  // Fills 'nanosRanges_' with the nanosecond-stream ranges backing the non-null
  // rows of 'sourceRanges' and returns how many rows they cover. The nanosecond
  // stream carries one value per non-null microsecond row, so a null-free
  // microsecond stream ('rawMicrosNulls' is null) maps range for range.
  uint32_t collectNanosRanges(
      std::span<const RowRange> sourceRanges,
      const uint64_t* rawMicrosNulls) {
    if (rawMicrosNulls == nullptr) {
      nanosRanges_.assign(sourceRanges.begin(), sourceRanges.end());
      return countRows(sourceRanges);
    }

    nanosRanges_.clear();
    uint32_t sourceRow{0};
    uint32_t nanosRow{0};
    uint32_t selectedNonNullRows{0};
    for (const auto& sourceRange : sourceRanges) {
      nanosRow += velox::bits::countBits(
          rawMicrosNulls,
          static_cast<int32_t>(sourceRow),
          static_cast<int32_t>(sourceRange.startRow));
      forEachSetBitRun(
          rawMicrosNulls,
          sourceRange.startRow,
          sourceRange.endRow,
          [&](uint32_t runBegin, uint32_t runEnd) {
            const auto runSize = runEnd - runBegin;
            nanosRanges_.emplace_back(nanosRow, nanosRow + runSize);
            nanosRow += runSize;
            selectedNonNullRows += runSize;
          });
      sourceRow = sourceRange.endRow;
    }
    return selectedNonNullRows;
  }

  Decoder* const nanosDecoder_;
  // Microseconds of the current read, one entry per row up to the last
  // selected one.
  Vector<int64_t> microsBuffer_;
  // Sub-microsecond nanoseconds, one entry per selected non-null row.
  Vector<uint16_t> nanosBuffer_;
  // Ranges of the nanosecond stream backing the selected non-null rows.
  std::vector<RowRange> nanosRanges_;
  // Microsecond nulls of the current read, retained across calls to reuse the
  // allocation.
  velox::BufferPtr microsNulls_;
};

class TimestampMicroNanoFieldReaderFactory final : public FieldReaderFactory {
 public:
  TimestampMicroNanoFieldReaderFactory(
      velox::TypePtr veloxType,
      const Type* type,
      velox::memory::MemoryPool* pool)
      : FieldReaderFactory{std::move(veloxType), type, pool} {}

  std::unique_ptr<FieldReader> createReader(
      const folly::F14FastMap<offset_size, std::unique_ptr<Decoder>>& decoders)
      final {
    return createReaderImpl<TimestampMicroNanoFieldReader>(
        decoders,
        nimbleType_->asTimestampMicroNano().microsDescriptor(),
        [&]() {
          return getDecoder(
              decoders, nimbleType_->asTimestampMicroNano().nanosDescriptor());
        });
  }
};

// Shares length-stream handling for variable-length collection readers.
//
// Decodes parent nulls and lengths, populates Velox offsets and sizes, and maps
// selected parent ranges to flattened child ranges. It also computes the child
// row counts needed by sequential reads and skips. Derived readers decode the
// actual array elements or map keys and values.
class VariableLengthFieldReaderBase : public FieldReader {
 public:
  VariableLengthFieldReaderBase(
      velox::memory::MemoryPool& pool,
      velox::TypePtr type,
      Decoder* decoder)
      : FieldReader{pool, std::move(type), decoder}, lengthsBuffer_{&pool} {}

 protected:
  // Decodes the parent lengths of the selected rows, writes the Velox offsets
  // and sizes they imply, and leaves the ranges the child reader should read in
  // 'childSourceRanges_' and 'childOutputRanges_'. 'childOutputOffset' is where
  // the first selected child lands in the child vector.
  template <typename T>
  T* prepareRead(
      std::span<const RowRange> sourceRanges,
      std::span<const velox::BaseVector::CopyRange> outputRanges,
      velox::vector_size_t childOutputOffset,
      velox::VectorPtr& output) {
    auto* vector = prepareSelectedOutput<T>(sourceRanges, outputRanges, output);

    // Locating a parent row's children needs the lengths of every row before
    // it, so the decode starts at row zero however late the selection does.
    const auto endRow = sourceRanges.back().endRow;
    lengthsBuffer_.resize(endRow);
    const std::array<RowRange, 1> lengthRange{{{0, endRow}}};
    const auto numNonNullRows = decoder_->read(
        lengthRange,
        DataType::Uint32,
        lengthsBuffer_.data(),
        [&]() {
          ensureBuffer<bool>(&lengthNulls_, endRow, pool_);
          return lengthNulls_->asMutable<void>();
        },
        stringBuffers_);
    // The nulls buffer outlives the call, so the decoded non-null count
    // rather than its presence tells whether this read wrote any nulls.
    const auto* rawLengthNulls =
        numNonNullRows == endRow ? nullptr : lengthNulls_->as<uint64_t>();

    childSourceRanges_.clear();
    childOutputRanges_.clear();
    // Both cursors advance together, so the position in the dense sequence the
    // child reader produces is the distance travelled from here.
    const auto firstChildOutputRow = childOutputOffset;
    // Stages child rows for the child reader, extending the last staged range
    // when this one continues it.
    const auto addChildRowRange = [&](uint32_t childSourceOffset,
                                      uint32_t numChildRows) {
      // A parent row holding an empty collection has length zero and
      // contributes no child row.
      if (numChildRows == 0) {
        return;
      }
      if (!childSourceRanges_.empty() &&
          childSourceRanges_.back().endRow == childSourceOffset &&
          childOutputRanges_.back().targetIndex +
                  childOutputRanges_.back().count ==
              childOutputOffset) {
        childSourceRanges_.back().endRow += numChildRows;
        childOutputRanges_.back().count +=
            static_cast<velox::vector_size_t>(numChildRows);
      } else {
        childSourceRanges_.emplace_back(
            childSourceOffset, childSourceOffset + numChildRows);
        childOutputRanges_.push_back({
            .sourceIndex = childOutputOffset - firstChildOutputRow,
            .targetIndex = childOutputOffset,
            .count = static_cast<velox::vector_size_t>(numChildRows),
        });
      }
      childOutputOffset += static_cast<velox::vector_size_t>(numChildRows);
    };

    // Advances to 'endRow', accumulating the child rows the unselected parent
    // rows cover. Null parents hold none, so only runs of non-null rows are
    // summed.
    const auto* rawLengths = lengthsBuffer_.data();
    uint32_t sourceRow{0};
    uint32_t childSourceRow{0};
    const auto skipToSourceRow = [&](uint32_t endRow) {
      if (sourceRow >= endRow) {
        return;
      }
      if (rawLengthNulls == nullptr) {
        childSourceRow = std::accumulate(
            rawLengths + sourceRow, rawLengths + endRow, childSourceRow);
        sourceRow = endRow;
        return;
      }
      forEachSetBitRun(
          rawLengthNulls,
          sourceRow,
          endRow,
          [&](uint32_t runBegin, uint32_t runEnd) {
            childSourceRow = std::accumulate(
                rawLengths + runBegin, rawLengths + runEnd, childSourceRow);
          });
      sourceRow = endRow;
    };

    auto* rawSizes = vector->mutableSizes(output->size())
                         ->template asMutable<velox::vector_size_t>();
    auto* rawOffsets = vector->mutableOffsets(output->size())
                           ->template asMutable<velox::vector_size_t>();
    auto* rawOutputNulls = output->mutableRawNulls();
    for (size_t rangeIndex{0}; rangeIndex < sourceRanges.size(); ++rangeIndex) {
      const auto& sourceRange = sourceRanges[rangeIndex];
      const auto& outputRange = outputRanges[rangeIndex];
      NIMBLE_CHECK_EQ(sourceRange.numRows(), outputRange.count);
      skipToSourceRow(sourceRange.startRow);

      const auto outputRowAt = [&](uint32_t row) {
        return outputRange.targetIndex +
            static_cast<velox::vector_size_t>(row - sourceRange.startRow);
      };
      const auto addSelectedRows = [&](uint32_t startRow, uint32_t endRow) {
        for (uint32_t row{startRow}; row < endRow; ++row) {
          const auto numChildRows = rawLengths[row];
          NIMBLE_CHECK_LE(
              numChildRows,
              std::numeric_limits<velox::vector_size_t>::max() -
                  childOutputOffset,
              "Selected child values exceed the Velox vector row limit");
          const auto outputRow = outputRowAt(row);
          rawOffsets[outputRow] = childOutputOffset;
          rawSizes[outputRow] = static_cast<velox::vector_size_t>(numChildRows);
          addChildRowRange(childSourceRow, numChildRows);
          childSourceRow += numChildRows;
        }
      };

      if (rawLengthNulls == nullptr) {
        velox::bits::fillBits(
            rawOutputNulls,
            outputRange.targetIndex,
            outputRange.targetIndex + outputRange.count,
            velox::bits::kNotNull);
        addSelectedRows(sourceRange.startRow, sourceRange.endRow);
        sourceRow = sourceRange.endRow;
        continue;
      }

      velox::bits::fillBits(
          rawOutputNulls,
          outputRange.targetIndex,
          outputRange.targetIndex + outputRange.count,
          velox::bits::kNull);
      // A null parent holds no children, so it takes the child offset reached
      // so far and an empty size.
      uint32_t nullRunBegin{sourceRange.startRow};
      const auto addNullRows = [&](uint32_t endRow) {
        for (uint32_t row{nullRunBegin}; row < endRow; ++row) {
          const auto outputRow = outputRowAt(row);
          rawOffsets[outputRow] = childOutputOffset;
          rawSizes[outputRow] = 0;
        }
      };
      forEachSetBitRun(
          rawLengthNulls,
          sourceRange.startRow,
          sourceRange.endRow,
          [&](uint32_t runBegin, uint32_t runEnd) {
            addNullRows(runBegin);
            velox::bits::fillBits(
                rawOutputNulls,
                outputRowAt(runBegin),
                outputRowAt(runEnd),
                velox::bits::kNotNull);
            addSelectedRows(runBegin, runEnd);
            nullRunBegin = runEnd;
          });
      addNullRows(sourceRange.endRow);
      sourceRow = sourceRange.endRow;
    }
    return vector;
  }

  template <typename T, typename... Args>
  velox::vector_size_t loadOffsets(
      uint32_t count,
      velox::VectorPtr& output,
      const velox::bits::Bitmap* scatterBitmap,
      velox::vector_size_t allocationSize = 0,
      Args&&... args) {
    auto rowCount = scatterCount(count, scatterBitmap);
    if (allocationSize == 0) {
      allocationSize = rowCount;
    }
    NIMBLE_CHECK_GE(
        allocationSize,
        rowCount,
        "readCount should be less than allocationSize");

    auto vector = VectorInitializer<T>::initialize(
        type_, allocationSize, pool_, output, std::forward<Args>(args)...);
    vector->resize(allocationSize);

    NIMBLE_DCHECK_EQ(
        vector->sizes()->size(),
        (allocationSize * sizeof(velox::vector_size_t)),
        "Unexpected 'sizes' buffer size.");
    NIMBLE_DCHECK_EQ(
        vector->offsets()->size(),
        (allocationSize * sizeof(velox::vector_size_t)),
        "Unexpected 'offsets' buffer size.");
    auto* sizes = vector->sizes()->template asMutable<velox::vector_size_t>();
    auto* offsets =
        vector->offsets()->template asMutable<velox::vector_size_t>();

    auto nonNullCount = decoder_->next(
        count,
        sizes,
        [&]() { return ensureNulls(vector, allocationSize); },
        stringBuffers_,
        scatterBitmap);

    size_t childrenRows = 0;
    if (nonNullCount == rowCount) {
      vector->resetNulls();
    } else {
      vector->setNullCount(rowCount - nonNullCount);

      // Zero out sizes for null rows so the offset loop below is branchless.
      const auto* rawNulls = vector->rawNulls();
      NIMBLE_CHECK_NOT_NULL(
          rawNulls,
          "rawNulls must be initialized when nonNullCount < rowCount");
      velox::bits::forEachUnsetBit(
          reinterpret_cast<const uint64_t*>(rawNulls),
          0,
          rowCount,
          [sizes](int32_t i) { sizes[i] = 0; });
    }
    for (uint32_t i = 0; i < rowCount; ++i) {
      offsets[i] = static_cast<velox::vector_size_t>(childrenRows);
      childrenRows += sizes[i];
    }

    NIMBLE_CHECK_LE(
        childrenRows,
        std::numeric_limits<velox::vector_size_t>::max(),
        "Unsupported children count");
    return static_cast<velox::vector_size_t>(childrenRows);
  }

  uint32_t skipLengths(uint32_t count) {
    size_t childrenCount = 0;
    std::array<int32_t, kSkipBatchSize> sizes;

    constexpr auto byteSize = nullBytes(kSkipBatchSize);
    std::array<char, byteSize> nulls;

    // Unused place holder for api.
    std::vector<velox::BufferPtr> stringBuffers;
    while (count > 0) {
      auto readSize = std::min(count, kSkipBatchSize);
      auto nonNullCount = decoder_->next(
          readSize,
          sizes.data(),
          [&]() { return nulls.data(); },
          stringBuffers,
          /* scatterBitmap */ nullptr);

      if (nonNullCount == readSize) {
        for (uint32_t i = 0; i < readSize; ++i) {
          childrenCount += sizes[i];
        }
      } else {
        for (uint32_t i = 0; i < readSize; ++i) {
          if (velox::bits::isBitSet(
                  reinterpret_cast<const uint8_t*>(nulls.data()), i)) {
            childrenCount += sizes[i];
          }
        }
      }
      count -= readSize;
    }

    NIMBLE_CHECK_LE(
        childrenCount,
        std::numeric_limits<uint32_t>::max(),
        "Unsupported children count");
    return static_cast<uint32_t>(childrenCount);
  }

  // Total child rows the staged ranges place in the child vector. Only valid
  // when 'childOutputRanges_' is non-empty, which prepareRead leaves it when
  // any selected row holds a child.
  velox::vector_size_t childOutputSize() const {
    return childOutputRanges_.back().targetIndex +
        childOutputRanges_.back().count;
  }

  // Collection length of each parent row, one entry per row up to the last
  // selected one.
  Vector<uint32_t> lengthsBuffer_;
  // Parent nulls of the current read, retained across calls to reuse the
  // allocation.
  velox::BufferPtr lengthNulls_;
  // Ranges of the child stream the child reader should read, left here by
  // prepareRead for the derived reader to pass down.
  std::vector<RowRange> childSourceRanges_;
  // Where each of those ranges lands in the child output vector.
  std::vector<velox::BaseVector::CopyRange> childOutputRanges_;
};

class ArrayFieldReader final : public VariableLengthFieldReaderBase {
 public:
  ArrayFieldReader(
      velox::memory::MemoryPool& pool,
      velox::TypePtr type,
      Decoder* decoder,
      std::unique_ptr<FieldReader> elementsReader)
      : VariableLengthFieldReaderBase{pool, std::move(type), decoder},
        elementsReader_{std::move(elementsReader)} {}

  std::optional<std::pair<uint32_t, uint64_t>> estimatedRowSize() const final {
    uint64_t totalBytes{0};
    const auto* encoding = decoder_->encoding();
    NIMBLE_CHECK_NOT_NULL(
        encoding, "Decoder must be loaded for output size estimation.");
    const auto rowCount = encoding->rowCount();

    // Adding memory for velox::BaseVector::nulls_.
    // NOTE: We are not traversing encoding to get the number of nulls as it is
    // expensive for an estimation. We try to be conservative and assume it is
    // nullable.
    totalBytes += rowCount / 8;

    // Adding memory for velox::ArrayVectorBase::sizes_ and
    // velox::ArrayVectorBase::offsets_
    totalBytes += rowCount * sizeof(int32_t) * 2;

    auto rowSize = elementsReader_->estimatedRowSize();
    if (!rowSize.has_value()) {
      return std::nullopt;
    } else {
      const auto elementCount = rowSize.value().first;
      const auto elementAvgSize = rowSize.value().second;
      totalBytes += elementCount * elementAvgSize;
      return rowCount == 0
          ? std::optional<std::pair<uint32_t, uint64_t>>({0, 0})
          : std::optional<std::pair<uint32_t, uint64_t>>(
                {rowCount, totalBytes / rowCount});
    }
  }

  folly::coro::Task<void> co_next(
      uint32_t count,
      velox::VectorPtr& output,
      const velox::bits::Bitmap* scatterBitmap) final {
    const auto childrenRows = this->template loadOffsets<velox::ArrayVector>(
        count, output, scatterBitmap);

    co_await elementsReader_->co_next(
        childrenRows,
        static_cast<velox::ArrayVector&>(*output).elements(),
        /*scatterBitmap=*/nullptr);
  }

  folly::coro::Task<void> co_read(
      std::span<const RowRange> sourceRanges,
      std::span<const velox::BaseVector::CopyRange> outputRanges,
      velox::VectorPtr& output) final {
    auto* vector = this->template prepareRead<velox::ArrayVector>(
        sourceRanges,
        outputRanges,
        output->as<velox::ArrayVector>()->elements()->size(),
        output);
    auto& elements = vector->elements();
    // No child range means every selected row is null or an empty array, so
    // the elements reader has nothing to read.
    if (this->childSourceRanges_.empty()) {
      co_return;
    }
    elements->resize(this->childOutputSize());
    co_await elementsReader_->co_read(
        this->childSourceRanges_, this->childOutputRanges_, elements);
  }

  folly::coro::Task<void> co_skip(uint32_t count) final {
    auto childrenCount = this->skipLengths(count);
    if (childrenCount > 0) {
      co_await elementsReader_->co_skip(childrenCount);
    }
    co_return;
  }

  void reset() final {
    FieldReader::reset();
    elementsReader_->reset();
  }

 private:
  std::unique_ptr<FieldReader> elementsReader_;
};

class ArrayFieldReaderFactory final : public FieldReaderFactory {
 public:
  // Here the index is the index of the array lengths.
  ArrayFieldReaderFactory(
      velox::TypePtr veloxType,
      const Type* type,
      std::unique_ptr<FieldReaderFactory> elements,
      velox::memory::MemoryPool* pool)
      : FieldReaderFactory{std::move(veloxType), type, pool},
        elements_{std::move(elements)} {}

  std::unique_ptr<FieldReader> createReader(
      const folly::F14FastMap<offset_size, std::unique_ptr<Decoder>>& decoders)
      final {
    return createReaderImpl<ArrayFieldReader>(
        decoders, nimbleType_->asArray().lengthsDescriptor(), [&]() {
          return elements_->createReader(decoders);
        });
  }

 private:
  std::unique_ptr<FieldReaderFactory> elements_;
};

class ArrayWithOffsetsFieldReader final : public VariableLengthFieldReaderBase {
 public:
  using OffsetType = uint32_t;

  ArrayWithOffsetsFieldReader(
      velox::memory::MemoryPool& pool,
      velox::TypePtr type,
      Decoder* decoder,
      Decoder* offsetDecoder,
      std::unique_ptr<FieldReader> elementsReader)
      : VariableLengthFieldReaderBase{pool, std::move(type), decoder},
        offsetDecoder_{offsetDecoder},
        elementsReader_{std::move(elementsReader)},
        offsetsBuffer_{&pool},
        elementRunIndices_{&pool},
        elementRunOffsets_{&pool},
        cached_{false},
        cachedValue_{nullptr},
        cachedIndex_{0},
        cachedSize_{0},
        cachedLazyLoad_{false},
        cachedLazyChildrenRows_{0} {
    VectorInitializer<velox::ArrayVector>::initialize(
        type_, 1, pool_, cachedValue_);
  }

  std::optional<std::pair<uint32_t, uint64_t>> estimatedRowSize() const final {
    // TODO: Implement estimatedTotalOutputSize for ArrayWithOffsetsFieldReader.
    return std::nullopt;
  }

  folly::coro::Task<void> co_next(
      uint32_t count,
      velox::VectorPtr& output,
      const velox::bits::Bitmap* scatterBitmap) final {
    auto rowCount = scatterCount(count, scatterBitmap);
    // read the offsets/indices which is one value per rowCount
    // and filter out deduped arrays to be read
    uint32_t nonNullCount;

    auto dictionaryVector =
        verifyVectorState<velox::DictionaryVector<velox::ComplexType>>(output);

    if (dictionaryVector) {
      dictionaryVector->resize(rowCount);
      resetIfNotWritable(output, dictionaryVector->indices());
    } else {
      velox::VectorPtr child;
      VectorInitializer<velox::ArrayVector>::initialize(
          type_, rowCount, pool_, child);
      auto indices =
          velox::AlignedBuffer::allocate<OffsetType>(rowCount, pool_);

      // Note: when creating a dictionary vector, it validates the vector (in
      // debug builds) for correctness. Therefore, we allocate all the buffers
      // above with the right size, but we "resize" them to zero, before
      // creating the dictionary vector, to avoid failing this validation.
      // We will later resize the vector to the correct size.
      // These resize operations are "no cost" operations, as shrinking a
      // vector/buffer doesn't free its memory, and resizing to the original
      // size doesn't allocate, as capacity is guaranteed to be enough.
      child->resize(0);
      indices->setSize(0);

      output = velox::BaseVector::wrapInDictionary(
          /* nulls */ nullptr,
          /* indices */ std::move(indices),
          /* size */ 0,
          /* values */ std::move(child));
      dictionaryVector =
          output->as<velox::DictionaryVector<velox::ComplexType>>();
      dictionaryVector->resize(rowCount);
    }

    void* nullsPtr = nullptr;
    uint32_t dedupCount = getIndicesDeduplicated(
        dictionaryVector->indices()->asMutable<OffsetType>(),
        [&]() {
          // The pointer will be initialized ONLY if the data is nullable.
          // Otherwise, it will remain nullptr, and this is handled below.
          nullsPtr = ensureNulls(dictionaryVector, rowCount);
          return nullsPtr;
        },
        nonNullCount,
        count,
        scatterBitmap);

    bool hasNulls = nonNullCount != rowCount;
    auto indices = dictionaryVector->indices()->asMutable<OffsetType>();
    NIMBLE_DCHECK_NOT_NULL(indices, "Indices missing.");

    // Returns the first non-null index or -1 (if all are null).
    auto baseIndex = findFirstBit(rowCount, hasNulls, nullsPtr, indices);

    bool cachedLocally = rowCount > 0 && cached_ && (baseIndex == cachedIndex_);

    // Initializes sizes and offsets in the vector.
    auto& dictionaryValues =
        const_cast<velox::VectorPtr&>(dictionaryVector->valueVector());
    auto childrenRows = loadOffsets<velox::ArrayVector>(
        dedupCount - cachedLocally,
        dictionaryValues,
        /* scatterBitmap */ nullptr,
        dedupCount);

    if (cached_ && cachedLazyLoad_) {
      if (cachedLocally) {
        co_await elementsReader_->co_next(
            cachedLazyChildrenRows_,
            static_cast<velox::ArrayVector&>(*cachedValue_).elements(),
            /*scatterBitmap=*/nullptr);
      } else {
        co_await elementsReader_->co_skip(cachedLazyChildrenRows_);
      }
      cachedLazyLoad_ = false;
    }

    co_await elementsReader_->co_next(
        childrenRows,
        static_cast<velox::ArrayVector&>(*dictionaryValues).elements(),
        /*scatterBitmap=*/nullptr);

    if (cachedLocally) {
      auto vector = static_cast<velox::ArrayVector*>(dictionaryValues.get());

      // Copy elements from cache
      const auto cacheIdx = static_cast<int64_t>(dedupCount) - 1;
      velox::BaseVector::CopyRange cacheRange{
          0, static_cast<velox::vector_size_t>(cacheIdx), 1};
      vector->copyRanges(cachedValue_.get(), folly::Range(&cacheRange, 1));

      // copyRanges overwrites offsets from the source array and must be reset
      NIMBLE_DCHECK_EQ(
          vector->sizes()->size(),
          (dedupCount * sizeof(OffsetType)),
          "Unexpected 'sizes' buffer size.");
      NIMBLE_DCHECK_EQ(
          vector->offsets()->size(),
          (dedupCount * sizeof(OffsetType)),
          "Unexpected 'offsets' buffer size.");
      OffsetType* sizes = vector->sizes()->template asMutable<OffsetType>();
      OffsetType* offsets = vector->offsets()->template asMutable<OffsetType>();

      size_t rows = 0;
      if (cacheIdx > 0) {
        rows = offsets[cacheIdx - 1] + sizes[cacheIdx - 1];
      }

      sizes[cacheIdx] = cachedSize_;
      offsets[cacheIdx] = static_cast<OffsetType>(rows);

      if (hasNulls) {
        vector->setNull(cacheIdx, false);
      }
    }

    // Cache last item
    if (dedupCount > 0) {
      const auto& values = dictionaryVector->valueVector();
      auto idxToCache = std::max(
          0, static_cast<velox::vector_size_t>(dedupCount - 1 - cachedLocally));
      velox::BaseVector::CopyRange cacheRange{
          static_cast<velox::vector_size_t>(idxToCache), 0, 1};

      cachedValue_->prepareForReuse();
      cachedValue_->copyRanges(values.get(), folly::Range(&cacheRange, 1));

      // Get the index for this last element which must be non-null
      cachedIndex_ = indices[findLastBit(rowCount, hasNulls, nullsPtr)];

      cachedSize_ =
          static_cast<velox::ArrayVector&>(*values).sizeAt(idxToCache);
      cached_ = true;
      cachedLazyLoad_ = false;
    }

    // normalize the indices if not all null
    if (nonNullCount > 0) {
      if (hasNulls) {
        NIMBLE_DCHECK_NOT_NULL(nullsPtr, "Nulls buffer missing.");
        for (OffsetType idx = 0; idx < rowCount; idx++) {
          if (velox::bits::isBitNull(
                  static_cast<const uint64_t*>(nullsPtr), idx)) {
            continue;
          }

          indices[idx] = indices[idx] - baseIndex;
        }
      } else {
        for (OffsetType idx = 0; idx < rowCount; idx++) {
          indices[idx] = indices[idx] - baseIndex;
        }
      }
    }

    // update the indices as per cached and null locations
    if (hasNulls) {
      dictionaryVector->setNullCount(nonNullCount != rowCount);
      NIMBLE_DCHECK_NOT_NULL(nullsPtr, "Nulls buffer missing.");
      for (OffsetType idx = 0; idx < rowCount; idx++) {
        if (velox::bits::isBitNull(
                static_cast<const uint64_t*>(nullsPtr), idx)) {
          indices[idx] = dedupCount - 1;
        } else {
          if (indices[idx] == 0 && cachedLocally) { // cached index
            indices[idx] = dedupCount - 1;
          } else {
            indices[idx] -= cachedLocally;
          }
        }
      }
    } else {
      dictionaryVector->resetNulls();
      for (OffsetType idx = 0; idx < rowCount; idx++) {
        if (indices[idx] == 0 && cachedLocally) { // cached index
          indices[idx] = dedupCount - 1;
        } else {
          indices[idx] -= cachedLocally;
        }
      }
    }
    co_return;
  }

  folly::coro::Task<void> co_read(
      std::span<const RowRange> sourceRanges,
      std::span<const velox::BaseVector::CopyRange> outputRanges,
      velox::VectorPtr& output) final {
    auto* vector = prepareSelectedOutput<velox::ArrayVector>(
        sourceRanges, outputRanges, output);

    const auto endRow = sourceRanges.back().endRow;
    offsetsBuffer_.resize(endRow);
    const std::array<RowRange, 1> offsetRange{{{0, endRow}}};
    const auto numNonNullRows = offsetDecoder_->read(
        offsetRange,
        DataType::Uint32,
        offsetsBuffer_.data(),
        [&]() {
          offsetNulls_.resize(velox::bits::nwords(endRow));
          return offsetNulls_.data();
        },
        stringBuffers_);
    const auto* rawOffsetNulls =
        numNonNullRows == endRow ? nullptr : offsetNulls_.data();

    // Rows sharing an offset share one deduplicated array, so they map to the
    // same run of the lengths and elements streams. Null rows carry no offset
    // and belong to no run.
    elementRunIndices_.resize(endRow);
    uint32_t numRuns{0};
    std::optional<uint32_t> prevOffset;
    const auto collectElementRuns = [&](uint32_t startRow, uint32_t endRow) {
      for (uint32_t row{startRow}; row < endRow; ++row) {
        if (prevOffset != offsetsBuffer_[row]) {
          prevOffset = offsetsBuffer_[row];
          ++numRuns;
        }
        elementRunIndices_[row] = numRuns - 1;
      }
    };
    // A run can begin before the first selected row, and run numbering indexes
    // the lengths stream, so both walks start at row zero rather than at the
    // selection.
    if (rawOffsetNulls == nullptr) {
      collectElementRuns(0, endRow);
    } else {
      forEachSetBitRun(rawOffsetNulls, 0, endRow, collectElementRuns);
    }

    // Every row being null leaves no run, and the lengths stream has nothing to
    // contribute. The selected rows still need their null output written below.
    lengthsBuffer_.resize(numRuns);
    if (numRuns > 0) {
      const std::array<RowRange, 1> lengthRange{{{0, numRuns}}};
      const auto numLengths = decoder_->read(
          lengthRange,
          DataType::Uint32,
          lengthsBuffer_.data(),
          /*getOutputNulls=*/nullptr,
          stringBuffers_);
      NIMBLE_CHECK_EQ(
          numLengths,
          numRuns,
          "Deduplicated array lengths must not contain nulls");
    }

    elementRunOffsets_.resize(static_cast<uint64_t>(numRuns) + 1);
    elementRunOffsets_[0] = 0;
    for (uint32_t run{0}; run < numRuns; ++run) {
      const auto nextOffset =
          static_cast<uint64_t>(elementRunOffsets_[run]) + lengthsBuffer_[run];
      NIMBLE_CHECK_LE(
          nextOffset,
          std::numeric_limits<uint32_t>::max(),
          "Deduplicated array elements exceed supported size");
      elementRunOffsets_[run + 1] = static_cast<uint32_t>(nextOffset);
    }

    // Marks a run whose elements have not been placed in the output yet.
    constexpr velox::vector_size_t kUninitOutputOffset{
        std::numeric_limits<velox::vector_size_t>::max()};
    elementOutputRunOffsets_.resize(numRuns);
    elementOutputRunOffsets_.fill(kUninitOutputOffset);
    childSourceRanges_.clear();
    childOutputRanges_.clear();
    auto& elements = vector->elements();
    auto* rawOffsets = vector->mutableOffsets(output->size())
                           ->asMutable<velox::vector_size_t>();
    auto* rawSizes =
        vector->mutableSizes(output->size())->asMutable<velox::vector_size_t>();
    auto* rawOutputNulls = output->mutableRawNulls();
    auto outputElementOffset = elements->size();
    velox::vector_size_t sourceElementOffset{0};
    for (size_t rangeIndex{0}; rangeIndex < sourceRanges.size(); ++rangeIndex) {
      const auto& sourceRange = sourceRanges[rangeIndex];
      const auto& outputRange = outputRanges[rangeIndex];
      NIMBLE_CHECK_EQ(sourceRange.numRows(), outputRange.count);
      const auto outputRowAt = [&](uint32_t row) {
        return outputRange.targetIndex +
            static_cast<velox::vector_size_t>(row - sourceRange.startRow);
      };
      // The first selected row of a run places its elements in the output;
      // later rows sharing that run point at the same elements.
      const auto addSelectedRows = [&](uint32_t startRow, uint32_t endRow) {
        for (uint32_t row{startRow}; row < endRow; ++row) {
          const auto run = elementRunIndices_[row];
          NIMBLE_CHECK_LT(run, elementOutputRunOffsets_.size());
          const auto numElements = lengthsBuffer_[run];
          auto& elementOutputRunOffset = elementOutputRunOffsets_[run];
          if (elementOutputRunOffset == kUninitOutputOffset) {
            NIMBLE_CHECK_LE(
                numElements,
                std::numeric_limits<velox::vector_size_t>::max() -
                    outputElementOffset,
                "Selected array elements exceed the Velox vector row limit");
            elementOutputRunOffset = outputElementOffset;
            if (numElements > 0) {
              childSourceRanges_.emplace_back(
                  elementRunOffsets_[run], elementRunOffsets_[run + 1]);
              childOutputRanges_.push_back({
                  .sourceIndex = sourceElementOffset,
                  .targetIndex = outputElementOffset,
                  .count = static_cast<velox::vector_size_t>(numElements),
              });
              sourceElementOffset +=
                  static_cast<velox::vector_size_t>(numElements);
              outputElementOffset +=
                  static_cast<velox::vector_size_t>(numElements);
            }
          }
          const auto outputRow = outputRowAt(row);
          rawOffsets[outputRow] = elementOutputRunOffset;
          rawSizes[outputRow] = static_cast<velox::vector_size_t>(numElements);
        }
      };

      if (rawOffsetNulls == nullptr) {
        velox::bits::fillBits(
            rawOutputNulls,
            outputRange.targetIndex,
            outputRange.targetIndex + outputRange.count,
            velox::bits::kNotNull);
        addSelectedRows(sourceRange.startRow, sourceRange.endRow);
        continue;
      }

      velox::bits::fillBits(
          rawOutputNulls,
          outputRange.targetIndex,
          outputRange.targetIndex + outputRange.count,
          velox::bits::kNull);
      // A null row holds no array, so it takes the element offset reached so
      // far and a zero size.
      uint32_t nullRunBegin{sourceRange.startRow};
      const auto addNullRows = [&](uint32_t endRow) {
        for (uint32_t row{nullRunBegin}; row < endRow; ++row) {
          const auto outputRow = outputRowAt(row);
          rawOffsets[outputRow] = outputElementOffset;
          rawSizes[outputRow] = 0;
        }
      };
      forEachSetBitRun(
          rawOffsetNulls,
          sourceRange.startRow,
          sourceRange.endRow,
          [&](uint32_t runBegin, uint32_t runEnd) {
            addNullRows(runBegin);
            velox::bits::fillBits(
                rawOutputNulls,
                outputRowAt(runBegin),
                outputRowAt(runEnd),
                velox::bits::kNotNull);
            addSelectedRows(runBegin, runEnd);
            nullRunBegin = runEnd;
          });
      addNullRows(sourceRange.endRow);
    }

    elements->resize(outputElementOffset);
    // No child range means every selected row is null or an empty array, so
    // the elements reader has nothing to read.
    if (!childSourceRanges_.empty()) {
      co_await elementsReader_->co_read(
          childSourceRanges_, childOutputRanges_, elements);
    }
    co_return;
  }

  folly::coro::Task<void> co_skip(uint32_t count) final {
    // read the offsets/indices which is one value per rowCount
    // and filter out deduped arrays to be read
    std::array<OffsetType, kSkipBatchSize> indices;
    std::array<char, nullBytes(kSkipBatchSize)> nulls;
    void* nullsPtr = nulls.data();
    uint32_t nonNullCount;

    while (count > 0) {
      auto batchedRowCount = std::min(count, kSkipBatchSize);
      uint32_t dedupCount = getIndicesDeduplicated(
          indices.data(),
          [&]() { return nullsPtr; },
          nonNullCount,
          batchedRowCount);

      bool hasNulls = nonNullCount != batchedRowCount;

      // baseIndex is the first non-null index
      auto baseIndex =
          findFirstBit(batchedRowCount, hasNulls, nullsPtr, indices.data());

      bool cachedLocally = cached_ && (baseIndex == cachedIndex_);
      if (cachedLocally) {
        dedupCount--;
      }

      // skip all the children except the last one
      if (dedupCount > 0) {
        auto childrenRows =
            cached_ && cachedLazyLoad_ ? cachedLazyChildrenRows_ : 0;
        childrenRows += this->skipLengths(dedupCount - 1);
        if (childrenRows > 0) {
          co_await elementsReader_->co_skip(childrenRows);
        }

        // Get the index for the last child, which must be non-null.
        cachedIndex_ =
            indices[findLastBit(batchedRowCount, hasNulls, nullsPtr)];
        cached_ = true;
        cachedLazyLoad_ = true;
        cachedLazyChildrenRows_ =
            loadOffsets<velox::ArrayVector>(1, cachedValue_, nullptr);

        cachedSize_ = static_cast<velox::ArrayVector&>(*cachedValue_).sizeAt(0);
      }

      count -= batchedRowCount;
    }
    co_return;
  }

  void reset() final {
    FieldReader::reset();
    offsetDecoder_->reset();
    cached_ = false;
    elementsReader_->reset();
  }

 private:
  Decoder* offsetDecoder_;
  std::unique_ptr<FieldReader> elementsReader_;
  // Per-row offset into the elements stream. Rows repeating an offset share a
  // deduplicated array.
  Vector<uint32_t> offsetsBuffer_;
  // Run each row belongs to, indexed by row.
  Vector<uint32_t> elementRunIndices_;
  // Start of each run in the elements stream, with a trailing end sentinel, so
  // run 'i' covers ['elementRunOffsets_[i]', 'elementRunOffsets_[i + 1]').
  Vector<uint32_t> elementRunOffsets_;
  // Parent nulls of the current read, retained across calls to reuse the
  // allocation.
  Vector<uint64_t> offsetNulls_{pool_};
  // Where each run was placed in the output elements, left uninitialized until
  // the first selected row of that run places it.
  Vector<velox::vector_size_t> elementOutputRunOffsets_{pool_};
  bool cached_;
  velox::VectorPtr cachedValue_;
  OffsetType cachedIndex_;
  uint32_t cachedSize_;
  bool cachedLazyLoad_;
  uint32_t cachedLazyChildrenRows_;

  static inline OffsetType
  findLastBit(uint32_t rowCount, bool hasNulls, const void* nulls) {
    if (!hasNulls) {
      return rowCount - 1;
    }

    NIMBLE_DCHECK_NOT_NULL(nulls, "Nulls buffer missing.");
    auto index = velox::bits::findLastBit(
        static_cast<const uint64_t*>(nulls), 0, rowCount);
    if (index == -1) {
      return rowCount - 1;
    }

    return index;
  }

  static inline int32_t findFirstBit(
      uint32_t rowCount,
      bool hasNulls,
      const void* nulls,
      const OffsetType* indices) {
    if (!hasNulls) {
      return indices[0];
    }

    NIMBLE_DCHECK_NOT_NULL(nulls, "Nulls buffer missing.");
    auto index = velox::bits::findFirstBit(
        static_cast<const uint64_t*>(nulls), 0, rowCount);

    if (index == -1) {
      return -1;
    }

    return indices[index];
  }

  uint32_t getIndicesDeduplicated(
      OffsetType* indices,
      std::function<void*()> nulls,
      uint32_t& nonNullCount,
      uint32_t count,
      const velox::bits::Bitmap* scatterBitmap = nullptr) {
    auto rowCount = scatterCount(count, scatterBitmap);
    // OffsetType* indices = dictIndices->asMutable<OffsetType>();
    void* nullsPtr;

    std::vector<velox::BufferPtr> stringBuffers;
    nonNullCount = offsetDecoder_->next(
        count,
        indices,
        [&]() {
          nullsPtr = nulls();
          return nullsPtr;
        },
        stringBuffers,
        scatterBitmap);

    // remove duplicated indices and calculate unique count
    uint32_t uniqueCount = 0;
    uint32_t prevIdx = 0;
    bool hasNulls = nonNullCount != rowCount;

    if (hasNulls) {
      NIMBLE_DCHECK_NOT_NULL(
          nullsPtr, "Data contain nulls but nulls buffer is not initialized.");

      for (uint32_t idx = 0; idx < rowCount; idx++) {
        if (velox::bits::isBitNull(
                static_cast<const uint64_t*>(nullsPtr), idx)) {
          indices[idx] = 0;
          continue;
        }

        if (uniqueCount == 0 || indices[idx] != indices[prevIdx]) {
          uniqueCount++;
        }
        prevIdx = idx;
      }
    } else {
      for (uint32_t idx = 0; idx < rowCount; idx++) {
        if (uniqueCount == 0 || indices[idx] != indices[prevIdx]) {
          uniqueCount++;
        }
        prevIdx = idx;
      }
    }

    return uniqueCount;
  }
};

class ArrayWithOffsetsFieldReaderFactory final : public FieldReaderFactory {
 public:
  // Here the index is the index of the array lengths.
  ArrayWithOffsetsFieldReaderFactory(
      velox::TypePtr veloxType,
      const Type* type,
      std::unique_ptr<FieldReaderFactory> elements,
      velox::memory::MemoryPool* pool)
      : FieldReaderFactory{std::move(veloxType), type, pool},
        elements_{std::move(elements)} {}

  std::unique_ptr<FieldReader> createReader(
      const folly::F14FastMap<offset_size, std::unique_ptr<Decoder>>& decoders)
      final {
    return createReaderImpl<ArrayWithOffsetsFieldReader>(
        decoders,
        nimbleType_->asArrayWithOffsets().lengthsDescriptor(),
        [&]() {
          return getDecoder(
              decoders, nimbleType_->asArrayWithOffsets().offsetsDescriptor());
        },
        [&]() { return elements_->createReader(decoders); });
  }

 private:
  std::unique_ptr<FieldReaderFactory> elements_;
};

// Reads a SlidingWindowArray (see SlidingWindowArrayType). Row windows may
// overlap, so the output ArrayVector lets overlapping rows point at the same
// elements instead of copying them.
//
// The sequential path keeps the position reached in the elements stream and
// the tail: the elements from the start of the last non-empty row read to
// that position. Window starts never decrease within a stripe, so the next
// row starts in the tail or after it, and the elements stream is read
// forward only.
class SlidingWindowArrayFieldReader final
    : public VariableLengthFieldReaderBase {
 public:
  SlidingWindowArrayFieldReader(
      velox::memory::MemoryPool& pool,
      velox::TypePtr type,
      Decoder* decoder,
      Decoder* offsetDecoder,
      std::unique_ptr<FieldReader> elementsReader)
      : VariableLengthFieldReaderBase{pool, std::move(type), decoder},
        offsetDecoder_{offsetDecoder},
        elementsReader_{std::move(elementsReader)},
        offsetsBuffer_{&pool},
        offsetNulls_{&pool} {}

  std::optional<std::pair<uint32_t, uint64_t>> estimatedRowSize() const final {
    // TODO: Implement estimatedRowSize for SlidingWindowArrayFieldReader. Rows
    // share elements, so the size of an array row must count each stored
    // element once, not once per row that holds it.
    return std::nullopt;
  }

  folly::coro::Task<void> co_next(
      uint32_t count,
      velox::VectorPtr& output,
      const velox::bits::Bitmap* scatterBitmap) final {
    const auto rowCount = scatterCount(count, scatterBitmap);
    auto* vector = VectorInitializer<velox::ArrayVector>::initialize(
        type_, rowCount, pool_, output);
    vector->resize(static_cast<velox::vector_size_t>(rowCount));
    auto* rawOffsets = vector->offsets()->asMutable<velox::vector_size_t>();
    auto* rawSizes = vector->sizes()->asMutable<velox::vector_size_t>();

    const auto numNonNulls = offsetDecoder_->next(
        count,
        rawOffsets,
        [&]() { return ensureNulls(vector, rowCount); },
        stringBuffers_,
        scatterBitmap);
    const uint64_t* rawNulls{nullptr};
    if (numNonNulls == rowCount) {
      vector->resetNulls();
    } else {
      vector->setNullCount(
          static_cast<velox::vector_size_t>(rowCount - numNonNulls));
      rawNulls = vector->rawNulls();
    }
    readLengths(numNonNulls);

    // Turns the stripe offsets into offsets in the output elements, which hold
    // the stripe elements ['firstRowStart', 'maxRowEnd').
    std::optional<uint32_t> firstRowStart;
    uint32_t lastRowStart{0};
    uint64_t maxRowEnd{0};
    uint32_t lengthIndex{0};
    for (uint32_t row = 0; row < rowCount; ++row) {
      if (rawNulls != nullptr && velox::bits::isBitNull(rawNulls, row)) {
        rawOffsets[row] = 0;
        rawSizes[row] = 0;
        continue;
      }
      const auto length = lengthsBuffer_[lengthIndex++];
      rawSizes[row] = static_cast<velox::vector_size_t>(length);
      if (length == 0) {
        rawOffsets[row] = 0;
        continue;
      }
      const auto rowStart = static_cast<uint32_t>(rawOffsets[row]);
      if (!firstRowStart.has_value()) {
        firstRowStart = rowStart;
      }
      NIMBLE_CHECK_FILE_GE(
          rowStart,
          lastRowStart,
          "Sliding window array offsets must not decrease");
      lastRowStart = rowStart;
      maxRowEnd = std::max<uint64_t>(
          maxRowEnd, static_cast<uint64_t>(rowStart) + length);
      rawOffsets[row] =
          static_cast<velox::vector_size_t>(rowStart - *firstRowStart);
    }

    if (!firstRowStart.has_value()) {
      if (vector->elements() != nullptr) {
        vector->elements()->resize(0);
      }
      co_return;
    }
    co_await loadElements(
        *firstRowStart, lastRowStart, maxRowEnd, vector->elements());
  }

  folly::coro::Task<void> co_read(
      std::span<const RowRange> sourceRanges,
      std::span<const velox::BaseVector::CopyRange> outputRanges,
      velox::VectorPtr& output) final {
    auto* vector = prepareSelectedOutput<velox::ArrayVector>(
        sourceRanges, outputRanges, output);

    // The lengths stream holds one entry per non-null row, so finding the
    // length of a row needs the nulls of every row before it.
    const auto endRow = sourceRanges.back().endRow;
    offsetsBuffer_.resize(endRow);
    const std::array<RowRange, 1> offsetRange{{{0, endRow}}};
    const auto numNonNullRows = offsetDecoder_->read(
        offsetRange,
        DataType::Uint32,
        offsetsBuffer_.data(),
        [&]() {
          offsetNulls_.resize(velox::bits::nwords(endRow));
          return offsetNulls_.data();
        },
        stringBuffers_);
    const auto* rawOffsetNulls =
        numNonNullRows == endRow ? nullptr : offsetNulls_.data();
    lengthsBuffer_.resize(numNonNullRows);
    if (numNonNullRows > 0) {
      const std::array<RowRange, 1> lengthRange{{{0, numNonNullRows}}};
      const auto numLengths = decoder_->read(
          lengthRange,
          DataType::Uint32,
          lengthsBuffer_.data(),
          /*getOutputNulls=*/nullptr,
          stringBuffers_);
      NIMBLE_CHECK_FILE_EQ(
          numLengths,
          numNonNullRows,
          "Sliding window array lengths must not contain nulls");
    }

    childSourceRanges_.clear();
    childOutputRanges_.clear();
    auto& elements = vector->elements();
    auto* rawOffsets = vector->mutableOffsets(output->size())
                           ->asMutable<velox::vector_size_t>();
    auto* rawSizes =
        vector->mutableSizes(output->size())->asMutable<velox::vector_size_t>();
    auto* rawOutputNulls = output->mutableRawNulls();
    // The output may already hold rows from earlier calls, as when the index
    // projector fills one output stripe by stripe. Their elements stay in
    // place, so the elements of the rows read here go after them.
    auto outputElementOffset = elements->size();
    velox::vector_size_t sourceElementOffset{0};
    // The segment is the last stripe element range staged for the child
    // reader. A row starting inside it extends it rather than staging its
    // elements again.
    std::optional<uint64_t> segmentSourceStart;
    uint64_t segmentSourceEnd{0};
    velox::vector_size_t segmentOutputStart{0};
    uint32_t lengthIndex{0};
    uint32_t row{0};
    for (size_t rangeIndex{0}; rangeIndex < sourceRanges.size(); ++rangeIndex) {
      const auto& sourceRange = sourceRanges[rangeIndex];
      const auto& outputRange = outputRanges[rangeIndex];
      NIMBLE_CHECK_EQ(sourceRange.numRows(), outputRange.count);
      lengthIndex += rawOffsetNulls == nullptr
          ? sourceRange.startRow - row
          : static_cast<uint32_t>(velox::bits::countBits(
                rawOffsetNulls,
                static_cast<int32_t>(row),
                static_cast<int32_t>(sourceRange.startRow)));
      for (row = sourceRange.startRow; row < sourceRange.endRow; ++row) {
        const auto outputRow = outputRange.targetIndex +
            static_cast<velox::vector_size_t>(row - sourceRange.startRow);
        if (rawOffsetNulls != nullptr &&
            velox::bits::isBitNull(rawOffsetNulls, row)) {
          velox::bits::setNull(rawOutputNulls, outputRow, true);
          rawOffsets[outputRow] = outputElementOffset;
          rawSizes[outputRow] = 0;
          continue;
        }
        velox::bits::setNull(rawOutputNulls, outputRow, false);
        const auto length = lengthsBuffer_[lengthIndex++];
        rawSizes[outputRow] = static_cast<velox::vector_size_t>(length);
        if (length == 0) {
          rawOffsets[outputRow] = outputElementOffset;
          continue;
        }
        const uint64_t start = offsetsBuffer_[row];
        const uint64_t end = start + length;
        NIMBLE_CHECK_LE(
            length,
            std::numeric_limits<velox::vector_size_t>::max() -
                outputElementOffset,
            "Selected array elements exceed the Velox vector row limit");
        if (!segmentSourceStart.has_value() || start >= segmentSourceEnd) {
          segmentSourceStart = start;
          segmentSourceEnd = end;
          segmentOutputStart = outputElementOffset;
          childSourceRanges_.emplace_back(
              static_cast<uint32_t>(start), static_cast<uint32_t>(end));
          childOutputRanges_.push_back({
              .sourceIndex = sourceElementOffset,
              .targetIndex = outputElementOffset,
              .count = static_cast<velox::vector_size_t>(length),
          });
          sourceElementOffset += static_cast<velox::vector_size_t>(length);
          outputElementOffset += static_cast<velox::vector_size_t>(length);
        } else {
          NIMBLE_CHECK_FILE_GE(
              start,
              *segmentSourceStart,
              "Sliding window array offsets must not decrease");
          if (end > segmentSourceEnd) {
            const auto numExtra =
                static_cast<velox::vector_size_t>(end - segmentSourceEnd);
            childSourceRanges_.back().endRow += numExtra;
            childOutputRanges_.back().count += numExtra;
            sourceElementOffset += numExtra;
            outputElementOffset += numExtra;
            segmentSourceEnd = end;
          }
        }
        rawOffsets[outputRow] = segmentOutputStart +
            static_cast<velox::vector_size_t>(start - *segmentSourceStart);
      }
    }

    elements->resize(outputElementOffset);
    // No child range means every selected row is null or an empty array, so
    // the elements reader has nothing to read.
    if (!childSourceRanges_.empty()) {
      co_await elementsReader_->co_read(
          childSourceRanges_, childOutputRanges_, elements);
    }
  }

  folly::coro::Task<void> co_skip(uint32_t count) final {
    // Skips only the offsets and lengths. The elements stream stays where it
    // is: a later row can start inside the windows of the skipped rows, and its
    // start is known only once it is read. loadElements() then skips the
    // elements before it.
    //
    // Decodes the skipped rows in batches of 'kSkipBatchSize' on the stack, so
    // a long skip allocates nothing. The nulls give the number of lengths to
    // skip, and the offsets give the start of the last skipped window.
    // @lint-ignore CLANGTIDY cppcoreguidelines-pro-type-member-init
    std::array<uint32_t, kSkipBatchSize> offsets;
    // @lint-ignore CLANGTIDY cppcoreguidelines-pro-type-member-init
    std::array<char, nullBytes(kSkipBatchSize)> nulls;
    std::optional<uint32_t> lastRowStart;
    while (count > 0) {
      const auto batchSize = std::min(count, kSkipBatchSize);
      const auto numNonNulls = offsetDecoder_->next(
          batchSize,
          offsets.data(),
          [&]() { return nulls.data(); },
          stringBuffers_,
          /*scatterOutputBitmap=*/nullptr);
      readLengths(numNonNulls);
      uint32_t lengthIndex{0};
      for (uint32_t row = 0; row < batchSize; ++row) {
        if (numNonNulls != batchSize &&
            !velox::bits::isBitSet(
                reinterpret_cast<const uint8_t*>(nulls.data()), row)) {
          continue;
        }
        if (lengthsBuffer_[lengthIndex++] > 0) {
          lastRowStart = offsets[row];
        }
      }
      count -= batchSize;
    }

    // Later rows start at or after the last skipped window, so the tail is
    // needed only if that window starts before the elements read so far.
    if (lastRowStart.has_value() && *lastRowStart >= elementsPosition_) {
      tail_.reset();
      tailStart_ = elementsPosition_;
    }
    co_return;
  }

  void reset() final {
    FieldReader::reset();
    offsetDecoder_->reset();
    elementsReader_->reset();
    tail_.reset();
    tailStart_ = 0;
    elementsPosition_ = 0;
  }

 private:
  // Reads 'count' window lengths into 'lengthsBuffer_'.
  void readLengths(uint32_t count) {
    lengthsBuffer_.resize(count);
    if (count == 0) {
      return;
    }
    const auto numLengths = decoder_->next(
        count,
        lengthsBuffer_.data(),
        [&]() {
          ensureBuffer<bool>(&lengthNulls_, count, pool_);
          return lengthNulls_->asMutable<void>();
        },
        stringBuffers_,
        /*scatterOutputBitmap=*/nullptr);
    NIMBLE_CHECK_FILE_EQ(
        numLengths,
        count,
        "Sliding window array lengths must not contain nulls");
  }

  // Sets 'elements' to the stripe elements ['firstRowStart', 'maxRowEnd'),
  // which the windows of the batch's rows cover. Takes the part before
  // 'elementsPosition_' from the tail and reads the rest. The new tail begins
  // at 'lastRowStart', the window start of the last non-empty row, since no
  // later row starts before it.
  folly::coro::Task<void> loadElements(
      uint64_t firstRowStart,
      uint64_t lastRowStart,
      uint64_t maxRowEnd,
      velox::VectorPtr& elements) {
    NIMBLE_CHECK_LE(
        firstRowStart,
        lastRowStart,
        "The first row window must not start after the last one");
    NIMBLE_CHECK_LT(
        lastRowStart,
        maxRowEnd,
        "The last non-empty row window must end after its start");
    NIMBLE_CHECK_LE(
        maxRowEnd - firstRowStart,
        static_cast<uint64_t>(std::numeric_limits<velox::vector_size_t>::max()),
        "Array elements exceed the Velox vector row limit");
    const auto numFromTail = static_cast<velox::vector_size_t>(
        firstRowStart < elementsPosition_
            ? std::min(maxRowEnd, elementsPosition_) - firstRowStart
            : 0);
    if (numFromTail > 0) {
      NIMBLE_CHECK_FILE_GE(
          firstRowStart,
          tailStart_,
          "Sliding window array offsets must not decrease");
    }
    const auto readStart = std::max(firstRowStart, elementsPosition_);
    const auto numToRead = static_cast<velox::vector_size_t>(
        maxRowEnd > readStart ? maxRowEnd - readStart : 0);
    if (readStart > elementsPosition_) {
      // Skips the elements before this batch that no row reads, including
      // those of rows co_skip() passed over.
      co_await elementsReader_->co_skip(
          static_cast<uint32_t>(readStart - elementsPosition_));
      elementsPosition_ = readStart;
    }

    if (numFromTail == 0) {
      co_await elementsReader_->co_next(
          numToRead, elements, /*scatterBitmap=*/nullptr);
    } else {
      if (numToRead > 0) {
        co_await elementsReader_->co_next(
            numToRead, readBuffer_, /*scatterBitmap=*/nullptr);
      }
      auto combined = velox::BaseVector::create(
          type_->childAt(0), numFromTail + numToRead, pool_);
      combined->copy(
          tail_.get(),
          /*targetIndex=*/0,
          static_cast<velox::vector_size_t>(firstRowStart - tailStart_),
          numFromTail);
      if (numToRead > 0) {
        combined->copy(
            readBuffer_.get(), numFromTail, /*sourceIndex=*/0, numToRead);
      }
      elements = std::move(combined);
    }

    if (numToRead == 0) {
      co_return;
    }
    elementsPosition_ = maxRowEnd;
    const auto numTail =
        static_cast<velox::vector_size_t>(maxRowEnd - lastRowStart);
    tail_ = velox::BaseVector::create(type_->childAt(0), numTail, pool_);
    tail_->copy(
        elements.get(),
        /*targetIndex=*/0,
        static_cast<velox::vector_size_t>(lastRowStart - firstRowStart),
        numTail);
    tailStart_ = lastRowStart;
  }

  // Reads the window start of each row.
  Decoder* const offsetDecoder_;
  // Reads the elements stream that the windows of all rows share.
  const std::unique_ptr<FieldReader> elementsReader_;

  // --- State of co_read() ---
  // Window start of each row in [0, end of the ranges) of the current
  // co_read(). Kept across calls to reuse the allocation.
  Vector<uint32_t> offsetsBuffer_;
  // Nulls of the rows in 'offsetsBuffer_'. Kept across calls to reuse the
  // allocation.
  Vector<uint64_t> offsetNulls_;

  // --- State of co_next() and co_skip() ---
  // Stripe elements ['tailStart_', 'elementsPosition_') that a later row can
  // still use. Rows never start before the last non-empty row, so the tail
  // begins at that row's window start.
  velox::VectorPtr tail_;
  // Elements that co_next() reads past the tail, before it joins them with the
  // elements it takes from the tail.
  velox::VectorPtr readBuffer_;
  // Stripe position of the first element of 'tail_'. tailStart_ <=
  // elementsPosition_, so the tail holds 'elementsPosition_ - tailStart_'
  // elements, none when the two are equal. No later row starts before it.
  uint64_t tailStart_{0};
  // Number of stripe elements 'elementsReader_' has read or skipped, which is
  // the stripe position of the next element it returns. The tail ends here.
  uint64_t elementsPosition_{0};
};

class SlidingWindowArrayFieldReaderFactory final : public FieldReaderFactory {
 public:
  SlidingWindowArrayFieldReaderFactory(
      velox::TypePtr veloxType,
      const Type* type,
      std::unique_ptr<FieldReaderFactory> elements,
      velox::memory::MemoryPool* pool)
      : FieldReaderFactory{std::move(veloxType), type, pool},
        elements_{std::move(elements)} {}

  std::unique_ptr<FieldReader> createReader(
      const folly::F14FastMap<offset_size, std::unique_ptr<Decoder>>& decoders)
      final {
    return createReaderImpl<SlidingWindowArrayFieldReader>(
        decoders,
        nimbleType_->asSlidingWindowArray().lengthsDescriptor(),
        [&]() {
          return getDecoder(
              decoders,
              nimbleType_->asSlidingWindowArray().offsetsDescriptor());
        },
        [&]() { return elements_->createReader(decoders); });
  }

 private:
  const std::unique_ptr<FieldReaderFactory> elements_;
};

class SlidingWindowMapFieldReader final : public FieldReader {
 public:
  SlidingWindowMapFieldReader(
      velox::memory::MemoryPool& pool,
      velox::TypePtr type,
      Decoder* offsetDecoder,
      Decoder* lengthsDecoder,
      std::unique_ptr<FieldReader> keysReader,
      std::unique_ptr<FieldReader> valuesReader)
      : FieldReader(pool, std::move(type), nullptr),
        offsetDecoder_{offsetDecoder},
        lengthsDecoder_{lengthsDecoder},
        keysReader_{std::move(keysReader)},
        valuesReader_{std::move(valuesReader)},
        currentOffset_{0},
        cacheOffset_{0} {
    VectorInitializer<velox::MapVector>::initialize(
        type_, 0, pool_, cachedMap_);
  }

  std::optional<std::pair<uint32_t, uint64_t>> estimatedRowSize() const final {
    // TODO: Implement estimatedTotalOutputSize for SlidingWindowMapFieldReader.
    return std::nullopt;
  }

  folly::coro::Task<void> co_next(
      uint32_t count,
      velox::VectorPtr& output,
      const velox::bits::Bitmap* scatterBitmap) override {
    auto rowCount = scatterCount(count, scatterBitmap);

    auto dictionaryVector =
        verifyVectorState<velox::DictionaryVector<velox::ComplexType>>(output);

    // Initialize the output vector
    if (dictionaryVector) {
      dictionaryVector->resize(rowCount);
      dictionaryVector->resetNulls();
      resetIfNotWritable(output, dictionaryVector->indices());
      auto& dictionaryValues =
          const_cast<velox::VectorPtr&>(dictionaryVector->valueVector());
      auto child = verifyVectorState<velox::MapVector>(dictionaryValues);
      if (child) {
        child->resize(rowCount);
      } else {
        VectorInitializer<velox::MapVector>::initialize(
            type_, rowCount, pool_, dictionaryValues);
      }
    } else {
      velox::VectorPtr child;
      VectorInitializer<velox::MapVector>::initialize(
          type_, rowCount, pool_, child);
      auto indices = velox::AlignedBuffer::allocate<uint32_t>(rowCount, pool_);

      // Note: when creating a dictionary vector, it validates the vector (in
      // debug builds) for correctness. Therefore, we allocate all the buffers
      // above with the right size, but we "resize" them to zero, before
      // creating the dictionary vector, to avoid failing this validation.
      // We will later resize the vector to the correct size.
      // These resize operations are "no cost" operations, as shrinking a
      // vector/buffer doesn't free its memory, and resizing to the original
      // size doesn't allocate, as capacity is guaranteed to be enough.
      child->resize(0);
      indices->setSize(0);

      output = velox::BaseVector::wrapInDictionary(
          /* nulls */ nullptr,
          /* indices */ std::move(indices),
          /* size */ 0,
          /* values */ std::move(child));
      dictionaryVector =
          output->as<velox::DictionaryVector<velox::ComplexType>>();
      dictionaryVector->resize(rowCount);
    }

    // Read the offsets which can be nullable
    auto indices = dictionaryVector->indices()->asMutable<uint32_t>();
    void* nullsPtr = nullptr;
    std::vector<velox::BufferPtr> stringBuffers;
    const uint32_t nonNullCount = offsetDecoder_->next(
        count,
        indices,
        [&]() {
          nullsPtr = ensureNulls(dictionaryVector, rowCount);
          return nullsPtr;
        },
        stringBuffers,
        scatterBitmap);

    // Return early if everything is null
    if (nonNullCount == 0) {
      co_return;
    }

    bool hasNulls = nonNullCount != rowCount;
    // Read the lengths
    Vector<uint32_t> lengthBuffer{pool_};
    lengthBuffer.resize(nonNullCount);
    std::vector<velox::BufferPtr> lengthStringBuffers;
    lengthsDecoder_->next(
        nonNullCount,
        lengthBuffer.data(),
        /*getOutputNulls=*/nullptr,
        lengthStringBuffers);

    // Convert the offsets and lengths to a list of unique offsets and lengths
    // and update the indices to be 0-based indices
    std::vector<uint32_t> deduplicatedOffsets, deduplicatedLengths;
    deduplicatedOffsets.reserve(nonNullCount);
    deduplicatedLengths.reserve(nonNullCount);
    uint32_t uniqueCount = 0, startOffset = 0, endOffset = 0;
    if (hasNulls) {
      NIMBLE_DCHECK_NOT_NULL(
          nullsPtr, "Data contain nulls but nulls buffer is not initialized.");
      uint32_t nullCount = 0;
      for (uint32_t idx = 0; idx < rowCount; ++idx) {
        if (velox::bits::isBitNull(
                static_cast<const uint64_t*>(nullsPtr), idx)) {
          indices[idx] = 0;
          ++nullCount;
          continue;
        }
        // First non-null item
        if (deduplicatedOffsets.empty()) {
          deduplicatedOffsets.emplace_back(indices[idx]);
          deduplicatedLengths.emplace_back(lengthBuffer[idx - nullCount]);
          startOffset = deduplicatedOffsets.back();
          endOffset = deduplicatedOffsets.back() + deduplicatedLengths.back();
          uniqueCount = 1;
        } else if (
            // Check if the current item is the same as the last one
            // If not, update deduplicatedOffsets and deduplicatedLengths
            deduplicatedOffsets.back() != indices[idx] ||
            deduplicatedLengths.back() != lengthBuffer[idx - nullCount]) {
          deduplicatedOffsets.emplace_back(indices[idx]);
          deduplicatedLengths.emplace_back(lengthBuffer[idx - nullCount]);
          endOffset = std::max(
              deduplicatedOffsets.back() + deduplicatedLengths.back(),
              endOffset);
          ++uniqueCount;
        }
        indices[idx] = uniqueCount - 1;
      }
      NIMBLE_CHECK_EQ(
          nonNullCount + nullCount, rowCount, "Null Count is not matching");
    } else {
      deduplicatedOffsets.emplace_back(indices[0]);
      deduplicatedLengths.emplace_back(lengthBuffer[0]);
      startOffset = deduplicatedOffsets.back();
      endOffset = deduplicatedOffsets.back() + deduplicatedLengths.back();
      indices[0] = 0;
      ++uniqueCount;
      // Start from the second item, check if the current item is the same as
      // the last one If not, update deduplicatedOffsets and deduplicatedLengths
      for (uint32_t idx = 1; idx < rowCount; ++idx) {
        if (deduplicatedOffsets.back() != indices[idx] ||
            deduplicatedLengths.back() != lengthBuffer[idx]) {
          deduplicatedOffsets.emplace_back(indices[idx]);
          deduplicatedLengths.emplace_back(lengthBuffer[idx]);
          endOffset = std::max(
              deduplicatedOffsets.back() + deduplicatedLengths.back(),
              endOffset);
          ++uniqueCount;
        }
        indices[idx] = uniqueCount - 1;
      }
    }

    NIMBLE_DCHECK_GT(
        deduplicatedLengths.size(), 0, "Invalid deduplicatedLengths size.");
    NIMBLE_DCHECK_EQ(
        deduplicatedLengths.size(),
        uniqueCount,
        "deduplicatedLengths size mismatch.");

    // Fill the map vector
    auto map =
        static_cast<velox::MapVector*>(dictionaryVector->valueVector().get());
    map->resize(uniqueCount);
    map->mapKeys()->resize(0);
    map->mapValues()->resize(0);

    bool useCache = false;
    uint32_t childrenRows = endOffset - startOffset;
    if (childrenRows > 0) {
      if (isCached()) {
        // NOTE: We assume that the cache will either fully match the current
        // offset, or will fully not match it. There is another "possible" state
        // (in the future, but not now). When sliding window is actually
        // supported, it is possible that the cache will cover "part" of the
        // required map keys and values (but will not be an exact match). When
        // we add supprot for sliding windows, we need to add correct handling
        // for the cache, to handle hese partial mismatches.
        const uint32_t size = cacheSize();
        if (startOffset == cacheOffset_ && size == deduplicatedLengths[0]) {
          useCache = true;
          childrenRows -= size;
        } else {
          resetCache();
        }
      }
    }

    if (childrenRows > 0) {
      co_await keysReader_->co_next(
          childrenRows,
          map->mapKeys(),
          /*scatterBitmap=*/nullptr);
      co_await valuesReader_->co_next(
          childrenRows,
          map->mapValues(),
          /*scatterBitmap=*/nullptr);
    }

    currentOffset_ = endOffset;
    const uint32_t lastElement =
        static_cast<uint32_t>(deduplicatedOffsets.size()) - 1;

    map->sizes()->setSize(uniqueCount * sizeof(uint32_t));
    map->offsets()->setSize(uniqueCount * sizeof(uint32_t));
    auto sizes = map->sizes()->template asMutable<uint32_t>();
    auto offsets = map->offsets()->template asMutable<uint32_t>();

    if (useCache) {
      if (!map->mapKeys()->isWritable()) {
        velox::BaseVector::ensureWritable(
            velox::SelectivityVector::empty(),
            map->mapKeys()->type(),
            pool_,
            map->mapKeys());
      }
      if (!map->mapValues()->isWritable()) {
        velox::BaseVector::ensureWritable(
            velox::SelectivityVector::empty(),
            map->mapValues()->type(),
            pool_,
            map->mapValues());
      }
      velox::BaseVector::CopyRange cacheRange{/* sourceIndex */ 0,
                                              /* targetIndex */ 0,
                                              /* count */ 1};
      map->copyRanges(cachedMap_.get(), folly::Range(&cacheRange, 1));

      const uint32_t size = cacheSize();
      offsets[0] = childrenRows;
      sizes[0] = deduplicatedLengths[0];

      uint32_t mapOffset = deduplicatedLengths[0];
      for (uint32_t i = 1; i < uniqueCount; ++i) {
        sizes[i] = deduplicatedLengths[i];
        offsets[i] = mapOffset - size;

        mapOffset += deduplicatedLengths[i];
      }
    } else {
      uint32_t mapOffset = 0;
      for (uint32_t i = 0; i < uniqueCount; ++i) {
        sizes[i] = deduplicatedLengths[i];
        offsets[i] = mapOffset;
        mapOffset += sizes[i];
      }
    }

    // Populate cache
    if (deduplicatedLengths.back() == 0) {
      resetCache();
    } else if (
        !isCached() ||
        // @lint-ignore CLANGTIDY facebook-hte-LocalUncheckedArrayBounds
        deduplicatedOffsets.back() != cacheOffset_) {
      if (!cachedMap_->isWritable()) {
        velox::BaseVector::ensureWritable(
            velox::SelectivityVector::empty(),
            cachedMap_->type(),
            pool_,
            cachedMap_);
      }
      velox::BaseVector::CopyRange cacheRange{
          static_cast<velox::vector_size_t>(lastElement), 0, 1};
      cachedMap_->resize(1);
      cachedMap_->copyRanges(map, folly::Range(&cacheRange, 1));
      // @lint-ignore CLANGTIDY facebook-hte-LocalUncheckedArrayBounds
      cacheOffset_ = deduplicatedOffsets.back();
    }
    co_return;
  }

  folly::coro::Task<void> co_read(
      std::span<const RowRange> sourceRanges,
      std::span<const velox::BaseVector::CopyRange> outputRanges,
      velox::VectorPtr& output) final {
    auto* map = prepareSelectedOutput<velox::MapVector>(
        sourceRanges, outputRanges, output);
    const auto numSelectedRows =
        static_cast<velox::vector_size_t>(countRows(sourceRanges));

    const auto endRow = sourceRanges.back().endRow;
    offsetsBuffer_.resize(endRow);
    const std::array<RowRange, 1> mapRange{{{0, endRow}}};
    const auto numNonNullRows = offsetDecoder_->read(
        mapRange,
        DataType::Uint32,
        offsetsBuffer_.data(),
        [&]() {
          ensureBuffer<bool>(&offsetNulls_, endRow, pool_);
          return offsetNulls_->asMutable<void>();
        },
        stringBuffers_);

    lengthsBuffer_.resize(numNonNullRows);
    if (numNonNullRows > 0) {
      const std::array<RowRange, 1> lengthRange{{{0, numNonNullRows}}};
      const auto numLengths = lengthsDecoder_->read(
          lengthRange,
          DataType::Uint32,
          lengthsBuffer_.data(),
          /*getOutputNulls=*/nullptr,
          stringBuffers_);
      NIMBLE_CHECK_EQ(
          numLengths,
          numNonNullRows,
          "Sliding-window map lengths must not contain nulls");
    }

    auto& keysVector = map->mapKeys();
    auto& valuesVector = map->mapValues();
    const auto firstOutputElement = keysVector->size();
    NIMBLE_CHECK_EQ(firstOutputElement, valuesVector->size());
    auto* rawSelectedOffsets =
        map->mutableOffsets(output->size())->asMutable<velox::vector_size_t>();
    auto* rawSelectedSizes =
        map->mutableSizes(output->size())->asMutable<velox::vector_size_t>();
    auto* rawSelectedNulls = output->mutableRawNulls();

    // Windows repeat in contiguous runs and distinct ones tile the stream in
    // order, so each distinct window is read once straight into the output and
    // the rows sharing it point at the same elements.
    std::vector<RowRange> elementSourceRanges;
    std::vector<velox::BaseVector::CopyRange> elementOutputRanges;
    elementSourceRanges.reserve(numSelectedRows);
    elementOutputRanges.reserve(numSelectedRows);
    // The nulls buffer outlives the call, so the decoded non-null count
    // rather than its presence tells whether this read wrote any nulls.
    const auto* rawOffsetNulls =
        numNonNullRows == endRow ? nullptr : offsetNulls_->as<uint64_t>();
    uint32_t sourceRow{0};
    uint32_t elementLengthIndex{0};
    std::optional<uint32_t> prevElementOffset;
    uint32_t prevEndElementOffset{0};
    velox::vector_size_t prevOutputElementOffset{0};
    velox::vector_size_t numReadElements{0};
    velox::vector_size_t selectedRow{0};
    auto selectedElementOffset = firstOutputElement;
    // The lengths stream carries one value per non-null parent row, so passing
    // over unselected rows has to advance past the lengths they consumed.
    const auto skipMapRows = [&](uint32_t endRow) {
      if (sourceRow >= endRow) {
        return;
      }
      elementLengthIndex += rawOffsetNulls == nullptr
          ? endRow - sourceRow
          : static_cast<uint32_t>(velox::bits::countBits(
                rawOffsetNulls,
                static_cast<int32_t>(sourceRow),
                static_cast<int32_t>(endRow)));
      sourceRow = endRow;
    };
    const auto addSelectedMapRows = [&](uint32_t startRow, uint32_t endRow) {
      for (uint32_t row{startRow}; row < endRow; ++row) {
        const auto elementOffset = offsetsBuffer_[row];
        const auto numElements = lengthsBuffer_[elementLengthIndex++];
        const auto endElementOffset =
            static_cast<uint64_t>(elementOffset) + numElements;
        NIMBLE_CHECK_LE(
            endElementOffset,
            std::numeric_limits<uint32_t>::max(),
            "Sliding-window map entry range exceeds supported size");
        rawSelectedSizes[selectedRow] =
            static_cast<velox::vector_size_t>(numElements);
        if (numElements == 0) {
          rawSelectedOffsets[selectedRow] = selectedElementOffset;
          ++selectedRow;
          continue;
        }
        if (prevElementOffset == elementOffset) {
          // A repeat of the window the previous row used, so it reuses the
          // elements already placed rather than reading them again.
          rawSelectedOffsets[selectedRow] = prevOutputElementOffset;
          ++selectedRow;
          continue;
        }

        NIMBLE_CHECK_GE(
            elementOffset,
            prevEndElementOffset,
            "Sliding-window map windows must repeat or advance; partially "
            "overlapping windows are not supported");
        NIMBLE_CHECK_LE(
            numElements,
            std::numeric_limits<velox::vector_size_t>::max() -
                selectedElementOffset,
            "Selected map entries exceed the Velox vector row limit");
        elementSourceRanges.emplace_back(
            elementOffset, static_cast<uint32_t>(endElementOffset));
        elementOutputRanges.push_back({
            .sourceIndex = numReadElements,
            .targetIndex = selectedElementOffset,
            .count = static_cast<velox::vector_size_t>(numElements),
        });
        numReadElements += static_cast<velox::vector_size_t>(numElements);
        rawSelectedOffsets[selectedRow] = selectedElementOffset;
        prevElementOffset = elementOffset;
        prevEndElementOffset = static_cast<uint32_t>(endElementOffset);
        prevOutputElementOffset = selectedElementOffset;
        selectedElementOffset += static_cast<velox::vector_size_t>(numElements);
        ++selectedRow;
      }
    };
    // A null row holds no map, so a run of them shares one offset and size and
    // can be written in bulk rather than a row at a time.
    const auto addNullMapRows = [&](uint32_t startRow, uint32_t endRow) {
      // A run of present rows can start at the range start or end at its end,
      // leaving no null rows on that side.
      if (startRow >= endRow) {
        return;
      }
      const auto numNullRows =
          static_cast<velox::vector_size_t>(endRow - startRow);
      std::fill(
          rawSelectedOffsets + selectedRow,
          rawSelectedOffsets + selectedRow + numNullRows,
          selectedElementOffset);
      std::fill(
          rawSelectedSizes + selectedRow,
          rawSelectedSizes + selectedRow + numNullRows,
          0);
      velox::bits::fillBits(
          rawSelectedNulls,
          selectedRow,
          selectedRow + numNullRows,
          velox::bits::kNull);
      selectedRow += numNullRows;
    };
    for (size_t rangeIndex{0}; rangeIndex < sourceRanges.size(); ++rangeIndex) {
      const auto& sourceRange = sourceRanges[rangeIndex];
      const auto& outputRange = outputRanges[rangeIndex];
      NIMBLE_CHECK_EQ(sourceRange.numRows(), outputRange.count);
      NIMBLE_CHECK_LE(
          sourceRow,
          sourceRange.startRow,
          "Source ranges must be ordered and disjoint");
      skipMapRows(sourceRange.startRow);
      selectedRow = outputRange.targetIndex;
      velox::bits::fillBits(
          rawSelectedNulls,
          outputRange.targetIndex,
          outputRange.targetIndex + outputRange.count,
          velox::bits::kNotNull);
      if (rawOffsetNulls == nullptr) {
        addSelectedMapRows(sourceRange.startRow, sourceRange.endRow);
        sourceRow = sourceRange.endRow;
        continue;
      }

      uint32_t nullRunBegin{sourceRange.startRow};
      forEachSetBitRun(
          rawOffsetNulls,
          sourceRange.startRow,
          sourceRange.endRow,
          [&](uint32_t runBegin, uint32_t runEnd) {
            addNullMapRows(nullRunBegin, runBegin);
            addSelectedMapRows(runBegin, runEnd);
            nullRunBegin = runEnd;
          });
      addNullMapRows(nullRunBegin, sourceRange.endRow);
      sourceRow = sourceRange.endRow;
    }
    keysVector->resize(selectedElementOffset);
    valuesVector->resize(selectedElementOffset);
    // No element range means every selected row is null or an empty map, so
    // the key and value readers have nothing to read.
    if (!elementSourceRanges.empty()) {
      co_await keysReader_->co_read(
          elementSourceRanges, elementOutputRanges, keysVector);
      co_await valuesReader_->co_read(
          elementSourceRanges, elementOutputRanges, valuesVector);
    }
    co_return;
  }

  folly::coro::Task<void> co_skip(uint32_t count) final {
    if (count == 0) {
      co_return;
    }

    // @lint-ignore CLANGTIDY cppcoreguidelines-pro-type-member-init
    std::array<uint32_t, kSkipBatchSize> offsets;
    // @lint-ignore CLANGTIDY cppcoreguidelines-pro-type-member-init
    std::array<uint32_t, kSkipBatchSize> lengths;
    std::array<char, nullBytes(kSkipBatchSize)> nulls;
    void* nullsPtr = nulls.data();

    uint32_t childrenSkip = 0;
    uint32_t lastOffset = 0;
    uint32_t lastLength = 0;

    // Unused string buffer container for api
    std::vector<velox::BufferPtr> stringBuffers;
    while (count > 0) {
      auto skipSize = std::min(count, kSkipBatchSize);
      auto nonNullCount = offsetDecoder_->next(
          skipSize,
          offsets.data(),
          [&]() { return nullsPtr; },
          stringBuffers,
          /* scatterBitmap */ nullptr);
      std::vector<velox::BufferPtr> lengthStringBuffers;
      lengthsDecoder_->next(
          nonNullCount,
          lengths.data(),
          /*getOutputNulls=*/nullptr,
          lengthStringBuffers);

      const bool hasNulls = nonNullCount != skipSize;

      uint32_t offsetIndex = 0;
      uint32_t elementLengthIndex = 0;

      if (isCached()) {
        const uint32_t size = cacheSize();
        if (hasNulls) {
          for (; offsetIndex < skipSize; ++offsetIndex) {
            if (!velox::bits::isBitNull(
                    static_cast<const uint64_t*>(nullsPtr), offsetIndex)) {
              const uint32_t length = lengths[elementLengthIndex++];
              if (offsets[offsetIndex] == cacheOffset_ && length == size) {
                continue;
              } else {
                resetCache();
                currentOffset_ = offsets[offsetIndex];
                lastOffset = currentOffset_;
                lastLength = length;
                childrenSkip += length;
                break;
              }
            }
          }
        } else {
          for (; offsetIndex < skipSize; ++offsetIndex) {
            const uint32_t length = lengths[elementLengthIndex++];
            if (offsets[offsetIndex] == cacheOffset_ && length == size) {
              continue;
            } else {
              resetCache();
              currentOffset_ = offsets[offsetIndex];
              lastOffset = currentOffset_;
              lastLength = length;
              childrenSkip += length;
              break;
            }
          }
        }
      }

      count -= skipSize;

      if (isCached()) {
        // The entire skip was within the same cached "run"
        continue;
      }

      // Find how much to skip the children readers. This should not include the
      // last (non-null) item, as we are going to cache this item.
      if (hasNulls) {
        for (; offsetIndex < skipSize; ++offsetIndex) {
          if (velox::bits::isBitNull(
                  static_cast<const uint64_t*>(nullsPtr), offsetIndex)) {
            continue;
          }

          const uint32_t offset = offsets[offsetIndex];
          const uint32_t length = lengths[elementLengthIndex];
          if (lastOffset != offset || lastLength != length) {
            childrenSkip += length;
            currentOffset_ = offset;
          }
          lastOffset = offset;
          lastLength = length;
          ++elementLengthIndex;
        }
      } else {
        for (; offsetIndex < skipSize; ++offsetIndex) {
          const uint32_t offset = offsets[offsetIndex];
          const uint32_t length = lengths[elementLengthIndex];
          if (lastOffset != offset || lastLength != length) {
            childrenSkip += length;
            currentOffset_ = offset;
          }
          lastOffset = offset;
          lastLength = length;
          ++elementLengthIndex;
        }
      }
    }

    if (childrenSkip == 0) {
      co_return;
    }

    childrenSkip -= lastLength;

    if (childrenSkip > 0) {
      co_await keysReader_->co_skip(childrenSkip);
      co_await valuesReader_->co_skip(childrenSkip);
    }

    if (lastLength == 0) {
      co_return;
    }

    auto& cachedMap = static_cast<velox::MapVector&>(*cachedMap_);
    cachedMap_->resize(1);
    cacheOffset_ = lastOffset;
    currentOffset_ += lastLength;
    co_await keysReader_->co_next(
        lastLength, cachedMap.mapKeys(), /*scatterBitmap=*/nullptr);
    co_await valuesReader_->co_next(
        lastLength, cachedMap.mapValues(), /*scatterBitmap=*/nullptr);

    cachedMap.mutableOffsets(1)->template asMutable<uint32_t>()[0] = 0;
    cachedMap.mutableSizes(1)->template asMutable<uint32_t>()[0] = lastLength;
    co_return;
  }

  // Move the cursor of key and value readers to the given offset
  folly::coro::Task<void> co_seek(uint32_t offset) {
    if (offset == currentOffset_) {
      co_return;
    } else if (offset < currentOffset_) {
      keysReader_->reset();
      valuesReader_->reset();
      co_await keysReader_->co_skip(offset);
      co_await valuesReader_->co_skip(offset);
    } else {
      co_await keysReader_->co_skip(offset - currentOffset_);
      co_await valuesReader_->co_skip(offset - currentOffset_);
    }
    currentOffset_ = offset;
    co_return;
  }

  void reset() final {
    FieldReader::reset();
    offsetDecoder_->reset();
    lengthsDecoder_->reset();
    keysReader_->reset();
    valuesReader_->reset();
    resetCache();
  }

 private:
  inline bool isCached() const {
    return cachedMap_->size() > 0;
  }

  inline uint32_t cacheSize() {
    auto& cachedMap = static_cast<velox::MapVector&>(*cachedMap_);
    NIMBLE_DCHECK_GT(
        isCached() && cachedMap.sizes()->size(), 0, "Unexpected cache state.");
    return cachedMap.sizes()->as<int32_t>()[0];
  }

  inline void resetCache() {
    cachedMap_->resize(0);
  }

  Decoder* offsetDecoder_;
  Decoder* lengthsDecoder_;
  std::unique_ptr<FieldReader> keysReader_;
  std::unique_ptr<FieldReader> valuesReader_;
  // Start of each row's window in the entries stream, one entry per row up to
  // the last selected one. Windows of neighbouring rows may overlap.
  Vector<uint32_t> offsetsBuffer_{pool_};
  // Window length of each non-null row, one entry per non-null row.
  Vector<uint32_t> lengthsBuffer_{pool_};
  // Parent nulls of the current read, retained across calls to reuse the
  // allocation.
  velox::BufferPtr offsetNulls_;
  uint32_t currentOffset_;

  // cache
  velox::VectorPtr cachedMap_;
  uint32_t cacheOffset_;
};

class SlidingWindowMapFieldReaderFactory final : public FieldReaderFactory {
 public:
  // Here the index is the index of the array lengths.
  SlidingWindowMapFieldReaderFactory(
      velox::TypePtr veloxType,
      const Type* type,
      std::unique_ptr<FieldReaderFactory> keys,
      std::unique_ptr<FieldReaderFactory> values,
      velox::memory::MemoryPool* pool)
      : FieldReaderFactory{std::move(veloxType), type, pool},
        keys_{std::move(keys)},
        values_{std::move(values)} {}

  std::unique_ptr<FieldReader> createReader(
      const folly::F14FastMap<offset_size, std::unique_ptr<Decoder>>& decoders)
      final {
    return createReaderImpl<SlidingWindowMapFieldReader>(
        decoders,
        nimbleType_->asSlidingWindowMap().offsetsDescriptor(),
        [&]() {
          return getDecoder(
              decoders, nimbleType_->asSlidingWindowMap().lengthsDescriptor());
        },
        [&]() { return keys_->createReader(decoders); },
        [&]() { return values_->createReader(decoders); });
  }

 private:
  std::unique_ptr<FieldReaderFactory> keys_;
  std::unique_ptr<FieldReaderFactory> values_;
};

class MapFieldReader final : public VariableLengthFieldReaderBase {
 public:
  MapFieldReader(
      velox::memory::MemoryPool& pool,
      velox::TypePtr type,
      Decoder* decoder,
      std::unique_ptr<FieldReader> keysReader,
      std::unique_ptr<FieldReader> valuesReader)
      : VariableLengthFieldReaderBase{pool, std::move(type), decoder},
        keysReader_{std::move(keysReader)},
        valuesReader_{std::move(valuesReader)} {}

  std::optional<std::pair<uint32_t, uint64_t>> estimatedRowSize() const final {
    uint64_t totalBytes{0};
    const auto* encoding = decoder_->encoding();
    NIMBLE_CHECK_NOT_NULL(
        encoding, "Decoder must be loaded for output size estimation.");
    const auto rowCount = encoding->rowCount();

    // Adding memory for velox::BaseVector::nulls_.
    // NOTE: We are not traversing encoding to get the number of nulls as it
    // is expensive for an estimation. We try to be conservative and assume it
    // is nullable.
    totalBytes += rowCount / 8;

    // Adding memory for velox::MapVector::sizes_ and
    // velox::MapVector::offsets_
    totalBytes += rowCount * sizeof(int32_t) * 2;

    auto keySize = keysReader_->estimatedRowSize();
    if (!keySize.has_value()) {
      return std::nullopt;
    }
    auto valueSize = valuesReader_->estimatedRowSize();
    if (!valueSize.has_value()) {
      return std::nullopt;
    }
    totalBytes += keySize.value().first * keySize.value().second +
        valueSize.value().first * valueSize.value().second;
    return rowCount == 0 ? std::optional<std::pair<uint32_t, uint64_t>>({0, 0})
                         : std::optional<std::pair<uint32_t, uint64_t>>(
                               {rowCount, totalBytes / rowCount});
  }

  folly::coro::Task<void> co_next(
      uint32_t count,
      velox::VectorPtr& output,
      const velox::bits::Bitmap* scatterBitmap) final {
    const auto childrenRows = this->template loadOffsets<velox::MapVector>(
        count, output, scatterBitmap);

    auto& mapVector = static_cast<velox::MapVector&>(*output);
    co_await keysReader_->co_next(
        childrenRows, mapVector.mapKeys(), /*scatterBitmap=*/nullptr);
    co_await valuesReader_->co_next(
        childrenRows, mapVector.mapValues(), /*scatterBitmap=*/nullptr);
  }

  folly::coro::Task<void> co_read(
      std::span<const RowRange> sourceRanges,
      std::span<const velox::BaseVector::CopyRange> outputRanges,
      velox::VectorPtr& output) final {
    auto* map = prepareSelectedOutput<velox::MapVector>(
        sourceRanges, outputRanges, output);
    const auto childOutputOffset = map->mapKeys()->size();
    NIMBLE_CHECK_EQ(childOutputOffset, map->mapValues()->size());
    map = this->template prepareRead<velox::MapVector>(
        sourceRanges, outputRanges, childOutputOffset, output);
    // No child range means every selected row is null or an empty map, so the
    // key and value readers have nothing to read.
    if (this->childSourceRanges_.empty()) {
      co_return;
    }
    const auto childOutputSize = this->childOutputSize();
    map->mapKeys()->resize(childOutputSize);
    map->mapValues()->resize(childOutputSize);
    co_await keysReader_->co_read(
        this->childSourceRanges_, this->childOutputRanges_, map->mapKeys());
    co_await valuesReader_->co_read(
        this->childSourceRanges_, this->childOutputRanges_, map->mapValues());
  }

  folly::coro::Task<void> co_skip(uint32_t count) final {
    auto childrenCount = this->skipLengths(count);
    if (childrenCount > 0) {
      co_await keysReader_->co_skip(childrenCount);
      co_await valuesReader_->co_skip(childrenCount);
    }
    co_return;
  }

  void reset() final {
    FieldReader::reset();
    keysReader_->reset();
    valuesReader_->reset();
  }

 private:
  std::unique_ptr<FieldReader> keysReader_;
  std::unique_ptr<FieldReader> valuesReader_;
};

class MapFieldReaderFactory final : public FieldReaderFactory {
 public:
  // Here the index is the index of the array lengths.
  MapFieldReaderFactory(
      velox::TypePtr veloxType,
      const Type* type,
      std::unique_ptr<FieldReaderFactory> keys,
      std::unique_ptr<FieldReaderFactory> values,
      velox::memory::MemoryPool* pool)
      : FieldReaderFactory{std::move(veloxType), type, pool},
        keys_{std::move(keys)},
        values_{std::move(values)} {}

  std::unique_ptr<FieldReader> createReader(
      const folly::F14FastMap<offset_size, std::unique_ptr<Decoder>>& decoders)
      final {
    return createReaderImpl<MapFieldReader>(
        decoders,
        nimbleType_->asMap().lengthsDescriptor(),
        [&]() { return keys_->createReader(decoders); },
        [&]() { return values_->createReader(decoders); });
  }

 private:
  std::unique_ptr<FieldReaderFactory> keys_;
  std::unique_ptr<FieldReaderFactory> values_;
};

// Read values from boolean decoder and return number of true values.
template <typename TrueHandler>
uint32_t readBooleanValues(
    Decoder* decoder,
    bool* buffer,
    uint32_t count,
    TrueHandler handler) {
  std::vector<velox::BufferPtr> stringBuffers;
  decoder->next(count, buffer, /*getOutputNulls=*/nullptr, stringBuffers);

  uint32_t trueCount = 0;
  for (uint32_t i = 0; i < count; ++i) {
    if (buffer[i]) {
      handler(i);
      ++trueCount;
    }
  }
  return trueCount;
}

uint32_t readBooleanValues(Decoder* decoder, bool* buffer, uint32_t count) {
  return readBooleanValues(decoder, buffer, count, [](auto /* ignored */) {});
}

namespace {
// Per row overhead on velox vector for null value. Returns overhead in bits.
uint64_t nullOverheadBits(const velox::TypePtr& type) {
  switch (type->kind()) {
    case velox::TypeKind::BOOLEAN:
      return 1;
    case velox::TypeKind::TINYINT:
      return 8 *
          sizeof(velox::TypeTraits<velox::TypeKind::TINYINT>::NativeType);
    case velox::TypeKind::SMALLINT:
      return 8 *
          sizeof(velox::TypeTraits<velox::TypeKind::SMALLINT>::NativeType);
    case velox::TypeKind::INTEGER:
      return 8 *
          sizeof(velox::TypeTraits<velox::TypeKind::INTEGER>::NativeType);
    case velox::TypeKind::BIGINT:
      return 8 * sizeof(velox::TypeTraits<velox::TypeKind::BIGINT>::NativeType);
    case velox::TypeKind::REAL:
      return 8 * sizeof(velox::TypeTraits<velox::TypeKind::REAL>::NativeType);
    case velox::TypeKind::DOUBLE:
      return 8 * sizeof(velox::TypeTraits<velox::TypeKind::DOUBLE>::NativeType);
    case velox::TypeKind::HUGEINT:
      return 8 *
          sizeof(velox::TypeTraits<velox::TypeKind::HUGEINT>::NativeType);
    case velox::TypeKind::TIMESTAMP:
      return 8 *
          sizeof(velox::TypeTraits<velox::TypeKind::TIMESTAMP>::NativeType);
    case velox::TypeKind::UNKNOWN:
      return 8 *
          sizeof(velox::TypeTraits<velox::TypeKind::UNKNOWN>::NativeType);
    case velox::TypeKind::VARCHAR:
      [[fallthrough]];
    case velox::TypeKind::VARBINARY:
      return 8 * sizeof(velox::StringView);
    case velox::TypeKind::ARRAY:
      [[fallthrough]];
    case velox::TypeKind::MAP:
      // 4 bytes per row on sizes_ and 4 bytes per row on offsets_
      return 8 * 8;
    case velox::TypeKind::ROW:
      [[fallthrough]];
    default:
      // Not adding nulls overhead (reduced accuracy) for unknown types.
      return 0;
  }
}
} // namespace

template <bool hasNull>
class RowFieldReader final : public FieldReader {
 public:
  RowFieldReader(
      velox::TypePtr type,
      Decoder* decoder,
      std::vector<std::unique_ptr<FieldReader>> childrenReaders,
      Vector<bool>& presenceBuffer,
      velox::memory::MemoryPool* pool,
      const FieldReader::Options& options)
      : FieldReader{*pool, std::move(type), decoder, options},
        childrenReaders_{std::move(childrenReaders)},
        presenceBuffer_{presenceBuffer} {}

  std::optional<std::pair<uint32_t, uint64_t>> estimatedRowSize() const final {
    uint64_t totalBytes{0};
    uint64_t rowCount{0};
    if constexpr (hasNull) {
      const auto* encoding = decoder_->encoding();
      NIMBLE_CHECK_NOT_NULL(
          encoding, "Decoder must be loaded for output size estimation.");
      rowCount = encoding->rowCount();
      // Adding memory for velox::BaseVector::nulls_
      totalBytes += rowCount / 8;
    }

    for (auto& reader : childrenReaders_) {
      if (reader == nullptr) {
        continue;
      }
      auto childSize = reader->estimatedRowSize();
      if (!childSize.has_value()) {
        return std::nullopt;
      }

      // Add non-null size
      const auto childRowCount = childSize.value().first;
      totalBytes += childRowCount * childSize.value().second;

      // Add null size
      if constexpr (hasNull) {
        const auto nullCount = rowCount - childSize.value().first;
        totalBytes += nullCount * nullOverheadBits(reader->type()) / 8;
      } else if (rowCount == 0) {
        rowCount = childRowCount;
      } else if (childRowCount != 0) {
        NIMBLE_CHECK_EQ(
            rowCount,
            childRowCount,
            "rowCount should be equal to childRowCount under no null condition.");
      }
    }

    return rowCount == 0 ? std::optional<std::pair<uint32_t, uint64_t>>({0, 0})
                         : std::optional<std::pair<uint32_t, uint64_t>>(
                               {rowCount, totalBytes / rowCount});
  }

  folly::coro::Task<void> co_next(
      uint32_t count,
      velox::VectorPtr& output,
      const velox::bits::Bitmap* scatterBitmap) final {
    const auto outputContext = prepareOutput(count, output, scatterBitmap);

    // Collect indices of non-null child readers.
    std::vector<uint32_t> nonNullChildren;
    nonNullChildren.reserve(childrenReaders_.size());
    for (uint32_t i = 0; i < childrenReaders_.size(); ++i) {
      if (childrenReaders_[i] != nullptr) {
        nonNullChildren.emplace_back(i);
      }
    }

    if (nonNullChildren.empty()) {
      co_return;
    }

    // Decodes the assigned child range.
    auto decodeRange = [this, &outputContext, &nonNullChildren](
                           DecodeTaskRange range) -> folly::coro::Task<void> {
      velox::bits::Bitmap bitmap{
          outputContext.scatterNullBits, outputContext.rowCount};
      auto* bitmapPtr =
          outputContext.scatterNullBits != nullptr ? &bitmap : nullptr;
      for (size_t childOffset = range.begin; childOffset < range.end;
           ++childOffset) {
        const auto i = nonNullChildren[childOffset];
        co_await childrenReaders_[i]->co_next(
            outputContext.selectedNonNullCount,
            outputContext.vector->childAt(i),
            bitmapPtr);
      }
      co_return;
    };

    co_await decodeChildRanges(
        decodeExecutor_,
        nonNullChildren.size(),
        numDecodeTasks_,
        std::move(decodeRange));
  }

  folly::coro::Task<void> co_read(
      std::span<const RowRange> sourceRanges,
      std::span<const velox::BaseVector::CopyRange> outputRanges,
      velox::VectorPtr& output) final {
    auto* vector = prepareRead(sourceRanges, outputRanges, output);
    if (sourceRanges.empty()) {
      // All selected parent rows are null, so there are no child values.
      co_return;
    }

    for (uint32_t i{0}; i < childrenReaders_.size(); ++i) {
      if (childrenReaders_[i] != nullptr) {
        co_await childrenReaders_[i]->co_read(
            sourceRanges, outputRanges, vector->childAt(i));
      }
    }
    co_return;
  }

  folly::coro::Task<void> co_skip(uint32_t count) final {
    uint32_t childRowCount = count;
    if constexpr (hasNull) {
      std::array<bool, kSkipBatchSize> buffer{};
      childRowCount = 0;
      while (count > 0) {
        auto readSize = std::min(count, kSkipBatchSize);
        childRowCount += readBooleanValues(decoder_, buffer.data(), readSize);
        count -= readSize;
      }
    }

    if (childRowCount > 0) {
      for (auto& reader : childrenReaders_) {
        if (reader) {
          co_await reader->co_skip(childRowCount);
        }
      }
    }
    co_return;
  }

  void reset() final {
    FieldReader::reset();
    for (auto& reader : childrenReaders_) {
      if (reader) {
        reader->reset();
      }
    }
  }

 private:
  // Initializes the row output. For nullable rows, replaces the input spans
  // with compact child ranges and their corresponding output positions.
  velox::RowVector* prepareRead(
      std::span<const RowRange>& sourceRanges,
      std::span<const velox::BaseVector::CopyRange>& outputRanges,
      velox::VectorPtr& output) {
    NIMBLE_CHECK_NOT_NULL(output);
    validateCopyRanges(countRows(sourceRanges), outputRanges, output->size());
    output->resetDataDependentFlags(nullptr);
    auto* vector = output->as<velox::RowVector>();
    NIMBLE_CHECK_NOT_NULL(vector, "Scattered read requires row output");
    // Calling resize with the current row count also grows shorter children.
    vector->resize(vector->size());
    if constexpr (hasNull) {
      prepareNullableRead(
          sourceRanges, outputRanges, vector->mutableRawNulls());
    } else {
      setNotNull(
          maybeMutableRawNulls(*output, /*hasNulls=*/false), outputRanges);
    }
    return vector;
  }

  // Reads the parent presence stream, maps logical rows to compact child
  // ranges, and updates the parent output nulls.
  void prepareNullableRead(
      std::span<const RowRange>& sourceRanges,
      std::span<const velox::BaseVector::CopyRange>& outputRanges,
      uint64_t* rawOutputNulls) {
    NIMBLE_CHECK_EQ(sourceRanges.size(), outputRanges.size());
    NIMBLE_CHECK(!sourceRanges.empty(), "Source ranges must not be empty");
    for (size_t i{0}; i < sourceRanges.size(); ++i) {
      NIMBLE_CHECK(!sourceRanges[i].empty(), "Source range must not be empty");
      if (i > 0) {
        NIMBLE_CHECK_LE(
            sourceRanges[i - 1].endRow,
            sourceRanges[i].startRow,
            "Source ranges must be ordered and disjoint");
      }
    }

    childSourceRanges_.clear();
    childOutputRanges_.clear();
    const auto endRow = sourceRanges.back().endRow;
    // Compact child offsets require the count of present parent rows before
    // each selection. Until EncodingView exposes a rank API, decode the parent
    // presence prefix once and derive every child range from it.
    presenceBuffer_.resize(endRow);
    const std::array<RowRange, 1> presenceRange{{{0, endRow}}};
    std::vector<velox::BufferPtr> unusedStringBuffers;
    const auto numPresenceRows = decoder_->read(
        presenceRange,
        DataType::Bool,
        presenceBuffer_.data(),
        /*getOutputNulls=*/nullptr,
        unusedStringBuffers);
    NIMBLE_CHECK_EQ(
        numPresenceRows, endRow, "ROW presence streams must not contain nulls");

    // Start with all requested parent positions null. Non-null runs below
    // overwrite their corresponding bits.
    for (const auto& range : outputRanges) {
      velox::bits::fillBits(
          rawOutputNulls,
          range.targetIndex,
          range.targetIndex + range.count,
          velox::bits::kNull);
    }

    uint32_t sourceRow{0};
    uint32_t childRow{0};
    velox::vector_size_t childOutputOffset{0};
    for (size_t rangeIndex{0}; rangeIndex < sourceRanges.size(); ++rangeIndex) {
      const auto& sourceRange = sourceRanges[rangeIndex];
      const auto& outputRange = outputRanges[rangeIndex];
      NIMBLE_CHECK_EQ(sourceRange.numRows(), outputRange.count);
      // Unselected non-null parents still consume positions in compact child
      // streams.
      childRow += static_cast<uint32_t>(std::count(
          presenceBuffer_.begin() + sourceRow,
          presenceBuffer_.begin() + sourceRange.startRow,
          velox::bits::kNotNull));
      const auto* rangeBegin = presenceBuffer_.data() + sourceRange.startRow;
      const auto* rangeEnd = presenceBuffer_.data() + sourceRange.endRow;
      auto* runBegin = std::find(rangeBegin, rangeEnd, velox::bits::kNotNull);
      // Emit one compact child range for each contiguous run of non-null rows.
      // Reaching rangeEnd means no child rows remain in this source range.
      while (runBegin != rangeEnd) {
        const auto* runEnd = std::find(runBegin, rangeEnd, velox::bits::kNull);
        const auto childStartRow = childRow;
        const auto outputStartRow = outputRange.targetIndex +
            static_cast<velox::vector_size_t>(runBegin - rangeBegin);
        const auto numRunRows = static_cast<uint32_t>(runEnd - runBegin);
        childRow += numRunRows;
        const auto outputRunCount =
            static_cast<velox::vector_size_t>(numRunRows);
        childSourceRanges_.emplace_back(childStartRow, childRow);
        childOutputRanges_.push_back({
            .sourceIndex = childOutputOffset,
            .targetIndex = outputStartRow,
            .count = outputRunCount,
        });
        childOutputOffset += outputRunCount;
        velox::bits::fillBits(
            rawOutputNulls,
            outputStartRow,
            outputStartRow + outputRunCount,
            velox::bits::kNotNull);
        runBegin = std::find(runEnd, rangeEnd, velox::bits::kNotNull);
      }
      sourceRow = sourceRange.endRow;
    }
    sourceRanges = std::span<const RowRange>{childSourceRanges_};
    outputRanges =
        std::span<const velox::BaseVector::CopyRange>{childOutputRanges_};
  }

  struct OutputContext {
    // Initialized output row vector.
    velox::RowVector* vector;
    // Number of non-null rows after scatter filtering.
    uint32_t selectedNonNullCount;
    // Scatter bitmap bits for child null propagation, or nullptr if all
    // non-null.
    const void* scatterNullBits;
    // Total number of rows including nulls and scattered positions.
    uint32_t rowCount;
  };

  OutputContext prepareOutput(
      uint32_t count,
      velox::VectorPtr& output,
      const velox::bits::Bitmap* scatterBitmap) {
    const auto rowCount = scatterCount(count, scatterBitmap);
    auto* vector = VectorInitializer<velox::RowVector>::initialize(
        type_, rowCount, pool_, output);
    vector->children().resize(childrenReaders_.size());
    vector->unsafeResize(rowCount);
    const void* scatterNullBits = nullptr;
    uint32_t selectedNonNullCount = 0;

    if constexpr (hasNull) {
      zeroNulls(vector, rowCount);
      // if it is a scattered read case then we can't read the rowCount
      // values from the nulls, we count the set value in scatterBitmap and
      // read only those values, if there is no scatter then we can read
      // rowCount values in its original place without removal
      presenceBuffer_.resize(count);
      std::vector<velox::BufferPtr> stringBuffers;
      decoder_->next(
          count,
          presenceBuffer_.data(),
          /*getOutputNulls=*/nullptr,
          stringBuffers);

      auto* nullBuffer = ensureNulls(vector, rowCount);
      velox::bits::BitmapBuilder nullBits{nullBuffer, rowCount};
      if (scatterBitmap != nullptr) {
        uint32_t presenceBufferOffset = 0;
        for (uint32_t i = 0; i < rowCount; ++i) {
          if (scatterBitmap->test(i) &&
              presenceBuffer_[presenceBufferOffset++]) {
            nullBits.set(i);
            ++selectedNonNullCount;
          }
        }
      } else {
        for (uint32_t i = 0; i < rowCount; ++i) {
          if (presenceBuffer_[i]) {
            nullBits.set(i);
            ++selectedNonNullCount;
          }
        }
      }
      if (UNLIKELY(selectedNonNullCount == rowCount)) {
        vector->resetNulls();
      } else {
        vector->setNullCount(rowCount - selectedNonNullCount);
        scatterNullBits = nullBuffer;
      }
    } else {
      selectedNonNullCount = count;
      if (scatterBitmap != nullptr) {
        const auto requiredBytes = velox::bits::nbytes(rowCount);
        auto* nullBuffer = ensureNulls(vector, rowCount);
        // @lint-ignore CLANGSECURITY facebook-security-vulnerable-memcpy
        std::memcpy(
            nullBuffer,
            static_cast<const char*>(scatterBitmap->bits()),
            requiredBytes);
        vector->setNullCount(rowCount - count);
        scatterNullBits = scatterBitmap->bits();
      } else {
        vector->resetNulls();
      }
    }
    return {vector, selectedNonNullCount, scatterNullBits, rowCount};
  }

  std::vector<std::unique_ptr<FieldReader>> childrenReaders_;
  Vector<bool>& presenceBuffer_;

  // Reused compact child ranges for nullable selected reads.
  std::vector<RowRange> childSourceRanges_;

  // Reused mappings from compact child rows to parent output positions.
  std::vector<velox::BaseVector::CopyRange> childOutputRanges_;
};

class RowFieldReaderFactory final : public FieldReaderFactory {
 public:
  // Here the index is the index of the null decoder.
  RowFieldReaderFactory(
      velox::TypePtr veloxType,
      const Type* type,
      std::vector<std::unique_ptr<FieldReaderFactory>> children,
      velox::memory::MemoryPool* pool,
      const FieldReaderParams& params,
      std::shared_ptr<const DecodeTaskPlan> decodeTaskPlan)
      : FieldReaderFactory{std::move(veloxType), type, pool},
        decodeExecutor_{params.decodeExecutor},
        decodeTaskPlan_{std::move(decodeTaskPlan)},
        children_{std::move(children)},
        presenceBuffer_{pool_} {}

  std::unique_ptr<FieldReader> createReader(
      const folly::F14FastMap<offset_size, std::unique_ptr<Decoder>>& decoders)
      final {
    auto nulls = getDecoder(decoders, nimbleType_->asRow().nullsDescriptor());

    std::vector<std::unique_ptr<FieldReader>> childrenReaders(children_.size());
    for (uint32_t i = 0; i < children_.size(); ++i) {
      auto& child = children_[i];
      if (child) {
        // @lint-ignore CLANGTIDY facebook-hte-LocalUncheckedArrayBounds
        childrenReaders[i] = child->createReader(decoders);
      }
    }

    const FieldReader::Options options{
        .decodeExecutor = decodeExecutor_,
        .numDecodeTasks = numDecodeTasks(decodeTaskPlan_.get()),
    };
    if (!nulls) {
      return std::make_unique<RowFieldReader<false>>(
          veloxType_,
          nulls,
          std::move(childrenReaders),
          presenceBuffer_,
          pool_,
          options);
    }

    return std::make_unique<RowFieldReader<true>>(
        veloxType_,
        nulls,
        std::move(childrenReaders),
        presenceBuffer_,
        pool_,
        options);
  }

 private:
  folly::Executor* const decodeExecutor_;
  const std::shared_ptr<const DecodeTaskPlan> decodeTaskPlan_;
  std::vector<std::unique_ptr<FieldReaderFactory>> children_;
  Vector<bool> presenceBuffer_;
};

// Represent a keyed value node for flat map
// Before reading the value, InMap vectors we need to call load()
template <typename T>
class FlatMapKeyNode {
 public:
  // 'keyIndex' is the index of the key among the keys of the factory, and
  // 'streamDecoders' the decoders of the key's streams, as the factory lists
  // them when it reuses key nodes, or empty otherwise.
  FlatMapKeyNode(
      velox::memory::MemoryPool& memoryPool,
      std::unique_ptr<FieldReader> valueReader,
      Decoder* inMapDecoder,
      const velox::dwio::common::flatmap::KeyValue<T>& key,
      uint32_t keyIndex,
      std::vector<const Decoder*> streamDecoders)
      : key_{key},
        valueReader_{std::move(valueReader)},
        inMapDecoder_{inMapDecoder},
        keyIndex_{keyIndex},
        streamDecoders_{std::move(streamDecoders)},
        inMapData_{&memoryPool},
        mergedNulls_{&memoryPool} {}

  ~FlatMapKeyNode() = default;

  folly::coro::Task<void> co_readAsChild(
      velox::VectorPtr& vector,
      uint32_t numValues,
      uint32_t nonNullValues,
      const Vector<bool>& mapNulls,
      Vector<char>* mergedNulls = nullptr) {
    if (mergedNulls == nullptr) {
      mergedNulls = &mergedNulls_;
    }
    const auto nonNullCount =
        mergeNulls(numValues, nonNullValues, mapNulls, *mergedNulls);
    velox::bits::Bitmap bitmap{mergedNulls->data(), numValues};
    co_await valueReader_->co_next(nonNullCount, vector, &bitmap);
    NIMBLE_DCHECK_EQ(numValues, vector->size(), "Items not loaded");
    co_return;
  }

  folly::coro::Task<void> co_readAsChild(
      std::span<const RowRange> sourceRanges,
      std::span<const velox::BaseVector::CopyRange> outputRanges,
      velox::VectorPtr& output) {
    // A missing in-map stream means this key is present in every row, so the
    // value reader sees the selection unchanged.
    if (inMapDecoder_ == nullptr) {
      childOutputRanges_.assign(outputRanges.begin(), outputRanges.end());
      co_await valueReader_->co_read(sourceRanges, outputRanges, output);
      co_return;
    }

    NIMBLE_CHECK_NOT_NULL(output);
    NIMBLE_CHECK(!sourceRanges.empty(), "Source ranges must not be empty");
    NIMBLE_CHECK_EQ(sourceRanges.size(), outputRanges.size());
    output->resetDataDependentFlags(nullptr);

    const auto endRow = sourceRanges.back().endRow;
    inMapData_.resize(endRow);
    const std::array<RowRange, 1> inMapRange{{{0, endRow}}};
    const auto numInMapRows = inMapDecoder_->read(
        inMapRange,
        DataType::Bool,
        inMapData_.data(),
        /*getOutputNulls=*/nullptr,
        stringBuffers_);
    NIMBLE_CHECK_EQ(
        numInMapRows, endRow, "FlatMap in-map streams must not contain nulls");

    mapPresentRows(
        sourceRanges,
        outputRanges,
        inMapData_.data(),
        output->mutableRawNulls(),
        childSourceRanges_,
        childOutputRanges_);

    // No child range means this key is absent from every selected row, so the
    // value reader has nothing to read.
    if (!childSourceRanges_.empty()) {
      co_await valueReader_->co_read(
          childSourceRanges_, childOutputRanges_, output);
    }
    co_return;
  }

  // Output rows the last co_readAsChild found this key present in. Rows
  // outside these ranges hold no entry for the key.
  const std::vector<velox::BaseVector::CopyRange>& presentOutputRanges() const {
    return childOutputRanges_;
  }

  uint32_t readInMapData(uint32_t numValues) {
    inMapData_.resize(numValues);
    if (inMapDecoder_ == nullptr) {
      // Missing in-map stream means all rows are in-map.
      std::fill(inMapData_.data(), inMapData_.data() + numValues, true);
      numValues_ = numValues;
    } else {
      numValues_ =
          readBooleanValues(inMapDecoder_, inMapData_.data(), numValues);
    }
    return numValues_;
  }

  folly::coro::Task<void> co_loadValues(velox::VectorPtr& values) {
    co_await valueReader_->co_next(
        numValues_, values, /*scatterBitmap=*/nullptr);
    NIMBLE_DCHECK_EQ(numValues_, values->size(), "Items not loaded");
    co_return;
  }

  folly::coro::Task<void> co_skip(uint32_t numValues) {
    auto numItems = readInMapData(numValues);
    if (numItems > 0) {
      co_await valueReader_->co_skip(numItems);
    }
    co_return;
  }

  const velox::dwio::common::flatmap::KeyValue<T>& key() const {
    return key_;
  }

  const FieldReader* valueReader() const {
    return valueReader_.get();
  }

  const Decoder* inMapDecoder() const {
    return inMapDecoder_;
  }

  bool inMap(uint32_t index) const {
    return inMapData_[index];
  }

  void reset() {
    if (inMapDecoder_ != nullptr) {
      inMapDecoder_->reset();
    }
    valueReader_->reset();
  }

  uint32_t keyIndex() const {
    return keyIndex_;
  }

  const std::vector<const Decoder*>& streamDecoders() const {
    return streamDecoders_;
  }

  // Finds the rows of 'sourceRanges', placed at 'outputRanges', that hold
  // this key, for a read that decodes the values of the key straight into
  // the map values: leaves their value rows in presentSourceRanges() and their
  // output rows in presentOutputRanges().
  void findPresentRows(
      std::span<const RowRange> sourceRanges,
      std::span<const velox::BaseVector::CopyRange> outputRanges) {
    NIMBLE_CHECK(!sourceRanges.empty(), "Source ranges must not be empty");
    NIMBLE_CHECK_EQ(sourceRanges.size(), outputRanges.size());
    if (inMapDecoder_ == nullptr) {
      childSourceRanges_.assign(sourceRanges.begin(), sourceRanges.end());
      childOutputRanges_.assign(outputRanges.begin(), outputRanges.end());
      return;
    }
    const auto endRow = sourceRanges.back().endRow;
    inMapData_.resize(endRow);
    const std::array<RowRange, 1> inMapRange{{{0, endRow}}};
    const auto numInMapRows = inMapDecoder_->read(
        inMapRange,
        DataType::Bool,
        inMapData_.data(),
        /*getOutputNulls=*/nullptr,
        stringBuffers_);
    NIMBLE_CHECK_EQ(
        numInMapRows, endRow, "FlatMap in-map streams must not contain nulls");
    mapPresentRows(
        sourceRanges,
        outputRanges,
        inMapData_.data(),
        /*rawOutputNulls=*/nullptr,
        childSourceRanges_,
        childOutputRanges_);
  }

  // Value rows that the last findPresentRows() found this key present in.
  const std::vector<RowRange>& presentSourceRanges() const {
    return childSourceRanges_;
  }

  // Decodes the values of this key at the value rows 'sourceRanges' into the
  // rows 'outputRanges' of 'values'.
  folly::coro::Task<void> co_readValues(
      std::span<const RowRange> sourceRanges,
      std::span<const velox::BaseVector::CopyRange> outputRanges,
      velox::VectorPtr& values) {
    co_await valueReader_->co_read(sourceRanges, outputRanges, values);
  }

 private:
  // Merge the mapNulls and inMapData into mergedNulls
  uint32_t mergeNulls(
      uint32_t numValues,
      uint32_t nonNullMaps,
      const Vector<bool>& mapNulls,
      Vector<char>& mergedNulls) {
    const auto numItems = readInMapData(nonNullMaps);
    const auto requiredBytes = velox::bits::nbytes(numValues);
    mergedNulls.resize(requiredBytes);
    ::memset(mergedNulls.data(), 0, requiredBytes);
    if (numItems == 0) {
      return 0;
    }
    if (nonNullMaps == numValues) {
      // All values are nonNull
      velox::bits::packBitmap(inMapData_, mergedNulls.data());
      return numItems;
    }
    uint32_t inMapOffset{0};
    for (uint32_t i = 0; i < numValues; ++i) {
      if (mapNulls[i] && inMapData_[inMapOffset++]) {
        velox::bits::setBit(reinterpret_cast<uint8_t*>(mergedNulls.data()), i);
      }
    }
    return numItems;
  }

  const velox::dwio::common::flatmap::KeyValue<T>& key_;
  const std::unique_ptr<FieldReader> valueReader_;
  Decoder* const inMapDecoder_;

  // Index of the key among the keys of the factory, under which the factory
  // keeps the node for reuse.
  const uint32_t keyIndex_;

  // Decoders of the streams of the key, which the readers of the node keep
  // pointers to. The factory reuses the node only over the same decoders.
  const std::vector<const Decoder*> streamDecoders_;

  Vector<bool> inMapData_;
  uint32_t numValues_;
  // nulls buffer used in parallel read cases.
  Vector<char> mergedNulls_;
  std::vector<RowRange> childSourceRanges_;
  std::vector<velox::BaseVector::CopyRange> childOutputRanges_;
  // Reusable empty container satisfying the decoder API for the in-map
  // stream, which never retains a buffer.
  std::vector<velox::BufferPtr> stringBuffers_;
};

// Key nodes of destroyed FlatMap readers, by key index, which their factory
// reuses in the next reader it creates. The factory owns them, and its readers
// return their key nodes here when they are destroyed, so every reader must be
// destroyed before its factory.
template <typename T>
struct FlatMapKeyNodePool {
  std::vector<std::unique_ptr<FlatMapKeyNode<T>>> nodes;
};

template <typename T, bool hasNull>
class FlatMapFieldReaderBase : public FieldReader {
 public:
  // 'keyNodePool' takes the key nodes when the reader is destroyed, for
  // the next reader of the factory that owns it. Null destroys them.
  FlatMapFieldReaderBase(
      velox::memory::MemoryPool& pool,
      velox::TypePtr type,
      Decoder* decoder,
      std::vector<std::unique_ptr<FlatMapKeyNode<T>>> keyNodes,
      Vector<bool>& boolBuffer,
      FlatMapKeyNodePool<T>* keyNodePool,
      const FieldReader::Options& options = {})
      : FieldReader{pool, std::move(type), decoder, options},
        keyNodePool_{keyNodePool},
        keyNodes_{std::move(keyNodes)},
        boolBuffer_{boolBuffer} {}

  FlatMapFieldReaderBase(const FlatMapFieldReaderBase&) = delete;
  FlatMapFieldReaderBase& operator=(const FlatMapFieldReaderBase&) = delete;
  FlatMapFieldReaderBase(FlatMapFieldReaderBase&&) = delete;
  FlatMapFieldReaderBase& operator=(FlatMapFieldReaderBase&&) = delete;

  // Returns the key nodes to keyNodePool_, if set.
  ~FlatMapFieldReaderBase() override {
    if (keyNodePool_ == nullptr) {
      return;
    }
    for (auto& node : keyNodes_) {
      if (node != nullptr) {
        // The destructor must not throw, and the factory built the node for
        // one of the keys that its pool has a slot for.
        const auto keyIndex = node->keyIndex();
        NIMBLE_DCHECK_LT(keyIndex, keyNodePool_->nodes.size());
        keyNodePool_->nodes[keyIndex] = std::move(node);
      }
    }
  }

  uint32_t loadNulls(uint32_t rowCount, velox::BaseVector* vector) {
    if constexpr (hasNull) {
      zeroNulls(vector, rowCount);
      auto* nullBuffer = ensureNulls(vector, rowCount);
      velox::bits::BitmapBuilder bitmap{nullBuffer, rowCount};

      boolBuffer_.resize(rowCount);
      auto nonNullCount = readBooleanValues(
          decoder_, boolBuffer_.data(), rowCount, [&](auto i) {
            bitmap.set(i);
          });

      if (UNLIKELY(nonNullCount == rowCount)) {
        vector->resetNulls();
      } else {
        vector->setNullCount(rowCount - nonNullCount);
      }
      return nonNullCount;
    } else {
      vector->resetNulls();
      return rowCount;
    }
  }

  // Marks the output nulls of the selected rows and leaves the ranges the key
  // nodes should read in 'parentSourceRanges_' and 'parentOutputRanges_'. A
  // nullable FlatMap narrows them to the rows its presence stream marks
  // present; otherwise the key nodes read the selection as given.
  void prepareRead(
      std::span<const RowRange> sourceRanges,
      std::span<const velox::BaseVector::CopyRange> outputRanges,
      velox::BaseVector* output) {
    NIMBLE_CHECK_NOT_NULL(output);
    validateCopyRanges(countRows(sourceRanges), outputRanges, output->size());
    NIMBLE_CHECK(!sourceRanges.empty(), "Source ranges must not be empty");
    NIMBLE_CHECK_EQ(sourceRanges.size(), outputRanges.size());
    output->resetDataDependentFlags(nullptr);

    if constexpr (!hasNull) {
      setNotNull(
          maybeMutableRawNulls(*output, /*hasNulls=*/false), outputRanges);
      parentSourceRanges_.assign(sourceRanges.begin(), sourceRanges.end());
      parentOutputRanges_.assign(outputRanges.begin(), outputRanges.end());
      return;
    }

    const auto endRow = sourceRanges.back().endRow;
    this->boolBuffer_.resize(endRow);
    const std::array<RowRange, 1> presenceRange{{{0, endRow}}};
    const auto numPresentRows = this->decoder_->read(
        presenceRange,
        DataType::Bool,
        this->boolBuffer_.data(),
        /*getOutputNulls=*/nullptr,
        this->stringBuffers_);
    NIMBLE_CHECK_EQ(
        numPresentRows,
        endRow,
        "FlatMap presence streams must not contain nulls");

    mapPresentRows(
        sourceRanges,
        outputRanges,
        this->boolBuffer_.data(),
        output->mutableRawNulls(),
        parentSourceRanges_,
        parentOutputRanges_);
  }

  folly::coro::Task<void> co_skip(uint32_t count) final {
    uint32_t nonNullCount = count;

    if constexpr (hasNull) {
      std::array<bool, kSkipBatchSize> buffer{};
      nonNullCount = 0;
      while (count > 0) {
        auto readSize = std::min(count, kSkipBatchSize);
        nonNullCount += readBooleanValues(decoder_, buffer.data(), readSize);
        count -= readSize;
      }
    }

    if (nonNullCount > 0) {
      for (auto& node : keyNodes_) {
        if (node) {
          co_await node->co_skip(nonNullCount);
        }
      }
    }
    co_return;
  }

  void reset() final {
    FieldReader::reset();
    for (auto& node : keyNodes_) {
      if (node) {
        node->reset();
      }
    }
  }

 protected:
  // Takes the key nodes when the reader is destroyed, or null.
  FlatMapKeyNodePool<T>* const keyNodePool_;

  std::vector<std::unique_ptr<FlatMapKeyNode<T>>> keyNodes_;
  // Scratch presence flags, one byte per row, shared with the owning reader.
  Vector<bool>& boolBuffer_;
  // Ranges the key nodes should read, narrowed by prepareRead to the rows the
  // presence stream marks present.
  std::vector<RowRange> parentSourceRanges_;
  // Where each of those ranges lands in the output.
  std::vector<velox::BaseVector::CopyRange> parentOutputRanges_;
};

// The decoders map may contain entries with null unique_ptr for streams that
// don't have data in the current stripe, so we check the pointer itself.
inline bool hasDecoderStream(
    offset_size offset,
    const folly::F14FastMap<offset_size, std::unique_ptr<Decoder>>& decoders) {
  auto it = decoders.find(offset);
  return it != decoders.end() && it->second != nullptr;
}

template <typename T>
class FlatMapFieldReaderFactoryBase : public FieldReaderFactory {
 public:
  // Reuses the key nodes of destroyed readers when
  // params.reuseFlatMapKeyNodes is set.
  FlatMapFieldReaderFactoryBase(
      velox::TypePtr veloxType,
      const Type* type,
      std::vector<const StreamDescriptor*> inMapDescriptors,
      std::vector<std::unique_ptr<FieldReaderFactory>> valueReaders,
      const std::vector<size_t>& selectedChildren,
      const FieldReaderParams& params,
      velox::memory::MemoryPool* pool)
      : FieldReaderFactory{std::move(veloxType), type, pool},
        stats_{params.stats},
        inMapDescriptors_{std::move(inMapDescriptors)},
        valueReaders_{std::move(valueReaders)},
        boolBuffer_{pool_} {
    // inMapTypes contains all projected children, including those that don't
    // exist in the schema. selectedChildren and valuesReaders only contain
    // those that also exist in the schema.
    NIMBLE_CHECK_GE(
        inMapDescriptors_.size(),
        valueReaders_.size(),
        "Value and inMaps size mismatch!");
    NIMBLE_CHECK_EQ(
        selectedChildren.size(),
        valueReaders_.size(),
        "Selected children and value readers size mismatch!");

    const auto& flatMap = type->asFlatMap();
    keyValues_.reserve(selectedChildren.size());
    valueTypes_.reserve(selectedChildren.size());
    for (auto childIdx : selectedChildren) {
      keyValues_.emplace_back(
          velox::dwio::common::flatmap::parseKeyValue<T>(
              flatMap.nameAt(childIdx)));
      valueTypes_.emplace_back(flatMap.childAt(childIdx).get());
    }
    if (!params.reuseFlatMapKeyNodes) {
      return;
    }

    keyNodePool_ = std::make_unique<FlatMapKeyNodePool<T>>();
    keyNodePool_->nodes.resize(valueTypes_.size());
    valueStreamOffsets_.reserve(valueTypes_.size());
    for (const auto* valueType : valueTypes_) {
      // The value type is a subtree of the schema of the factory, so its
      // descriptors carry the offsets under which the decoders map of
      // createReader() holds the decoders of their streams.
      valueStreamOffsets_.push_back(
          projectionStreamOffsets(*valueType, /*stringStreams=*/nullptr));
    }
  }

  template <
      template <bool> typename ReaderT,
      bool includeMissing,
      typename... Args>
  std::unique_ptr<FieldReader> createFlatMapReader(
      const folly::F14FastMap<offset_size, std::unique_ptr<Decoder>>& decoders,
      Args&&... args) {
    auto nulls =
        getDecoder(decoders, nimbleType_->asFlatMap().nullsDescriptor());

    std::vector<std::unique_ptr<FlatMapKeyNode<T>>> keyNodes;
    keyNodes.reserve(valueReaders_.size());
    uint32_t childIdx{0};
    for (auto inMapDescriptor : inMapDescriptors_) {
      if (inMapDescriptor != nullptr) {
        const auto currentIdx = childIdx++;
        auto* decoder = getDecoder(decoders, *inMapDescriptor);
        NIMBLE_CHECK_LT(
            currentIdx,
            valueTypes_.size(),
            "currentIdx out of range for valueTypes_");
        if (decoder != nullptr ||
            visitValueStreamLeaves(
                *valueTypes_[currentIdx], [&decoders](offset_size offset) {
                  return hasDecoderStream(offset, decoders);
                })) {
          keyNodes.emplace_back(makeKeyNode(currentIdx, decoder, decoders));
          continue;
        }
      }

      if constexpr (includeMissing) {
        keyNodes.emplace_back(nullptr);
      }
    }

    if (nulls == nullptr) {
      return std::make_unique<ReaderT<false>>(
          this->veloxType_,
          nulls,
          std::move(keyNodes),
          boolBuffer_,
          keyNodePool_.get(),
          pool_,
          std::forward<Args>(args)...);
    }

    return std::make_unique<ReaderT<true>>(
        this->veloxType_,
        nulls,
        std::move(keyNodes),
        boolBuffer_,
        keyNodePool_.get(),
        pool_,
        std::forward<Args>(args)...);
  }

 protected:
  // Returns the key node of the key at 'keyIndex' over 'decoders': the node of
  // an earlier reader when the factory kept one over the same decoders,
  // otherwise a new node.
  std::unique_ptr<FlatMapKeyNode<T>> makeKeyNode(
      uint32_t keyIndex,
      Decoder* inMapDecoder,
      const folly::F14FastMap<offset_size, std::unique_ptr<Decoder>>&
          decoders) {
    if (keyNodePool_ == nullptr) {
      return std::make_unique<FlatMapKeyNode<T>>(
          *pool_,
          valueReaders_.at(keyIndex)->createReader(decoders),
          inMapDecoder,
          keyValues_.at(keyIndex),
          keyIndex,
          /*streamDecoders=*/std::vector<const Decoder*>{});
    }

    // Lists the decoders of the key's streams: its in-map stream, then each
    // stream of its values, null for a stream that 'decoders' lacks.
    const auto& offsets = valueStreamOffsets_.at(keyIndex);
    std::vector<const Decoder*> streamDecoders;
    streamDecoders.reserve(offsets.size() + 1);
    streamDecoders.push_back(inMapDecoder);
    for (const auto offset : offsets) {
      const auto it = decoders.find(offset);
      streamDecoders.push_back(
          it == decoders.end() ? nullptr : it->second.get());
    }

    // The readers of a node keep pointers to the decoders of the key's streams
    // and read whatever stripe those decoders are bound to. A caller that
    // reuses key nodes keeps one decoder per stream across readers and rebinds
    // it to each stripe, as StreamReader does, so a node built for an earlier
    // stripe reads a later one through the same pointers. The decoders differ
    // when a stream of the key is present in only one of the two stripes, such
    // as the nulls stream of its values: the node built without the stream
    // has no reader for it, or a reader of a decoder that the stripe lacks, so
    // the key gets a new node.
    auto& reusable = keyNodePool_->nodes.at(keyIndex);
    if (reusable != nullptr && reusable->streamDecoders() == streamDecoders) {
      if (stats_ != nullptr) {
        stats_->incNumReusedFlatMapKeyNodes();
      }
      auto node = std::move(reusable);
      node->reset();
      return node;
    }
    return std::make_unique<FlatMapKeyNode<T>>(
        *pool_,
        valueReaders_.at(keyIndex)->createReader(decoders),
        inMapDecoder,
        keyValues_.at(keyIndex),
        keyIndex,
        std::move(streamDecoders));
  }

  // Counters to update, or null.
  FieldReader::Stats* const stats_;

  std::vector<const StreamDescriptor*> inMapDescriptors_;
  std::vector<std::unique_ptr<FieldReaderFactory>> valueReaders_;
  std::vector<velox::dwio::common::flatmap::KeyValue<T>> keyValues_;
  // Value types for each selected child, used to check if value streams
  // exist when the in-map decoder is missing.
  std::vector<const Type*> valueTypes_;
  Vector<bool> boolBuffer_;

  // Key nodes of destroyed readers, for reuse. Null when the factory does not
  // reuse key nodes.
  std::unique_ptr<FlatMapKeyNodePool<T>> keyNodePool_;

  // Stream offsets of the values of each key, set when keyNodePool_ is.
  std::vector<std::vector<uint32_t>> valueStreamOffsets_;
};

template <typename T, bool hasNull>
class StructFlatMapFieldReader : public FlatMapFieldReaderBase<T, hasNull> {
 public:
  StructFlatMapFieldReader(
      velox::TypePtr type,
      Decoder* decoder,
      std::vector<std::unique_ptr<FlatMapKeyNode<T>>> keyNodes,
      Vector<bool>& boolBuffer,
      FlatMapKeyNodePool<T>* keyNodePool,
      velox::memory::MemoryPool* pool,
      Vector<char>& mergedNulls,
      const FieldReader::Options& options)
      : FlatMapFieldReaderBase<T, hasNull>(
            *pool,
            std::move(type),
            decoder,
            std::move(keyNodes),
            boolBuffer,
            keyNodePool,
            options),
        mergedNulls_{mergedNulls} {}

  std::optional<std::pair<uint32_t, uint64_t>> estimatedRowSize() const final {
    uint64_t totalBytes{0};
    uint64_t rowCount{0};
    if constexpr (hasNull) {
      NIMBLE_CHECK_NOT_NULL(
          FieldReader::decoder_, "decoder_ should be set when hasNull is true");
      const auto* encoding = FieldReader::decoder_->encoding();
      NIMBLE_CHECK_NOT_NULL(
          encoding, "Decoder must be loaded for output size estimation.");
      rowCount = encoding->rowCount();
      // Adding memory for velox::BaseVector::nulls_
      totalBytes += rowCount / 8;
    }

    for (const auto& node : this->keyNodes_) {
      if (node == nullptr) {
        // This could happen when selected feature does not exist.
        continue;
      }
      const auto keyNodeSizeOpt = node->valueReader()->estimatedRowSize();
      if (!keyNodeSizeOpt.has_value()) {
        return std::nullopt;
      }
      const auto nonNullCount = keyNodeSizeOpt.value().first;
      const auto keyNodeBytesPerRow = keyNodeSizeOpt.value().second;
      totalBytes += keyNodeBytesPerRow * nonNullCount;
      // Adding memory for additional null overhead in outer layer
      if constexpr (hasNull) {
        NIMBLE_CHECK_GE(
            rowCount, nonNullCount, "rowCount should be >= nonNullCount");
        totalBytes += (rowCount - nonNullCount) *
            nullOverheadBits(node->valueReader()->type()) / 8;
      } else if (rowCount == 0) {
        rowCount = nonNullCount;
      } else if (nonNullCount != 0) {
        NIMBLE_CHECK_EQ(
            rowCount,
            nonNullCount,
            "rowCount should be equal to nonNullCount under no null condition");
      }
    }
    return rowCount == 0 ? std::optional<std::pair<uint32_t, uint64_t>>({0, 0})
                         : std::optional<std::pair<uint32_t, uint64_t>>(
                               {rowCount, totalBytes / rowCount});
  }

  folly::coro::Task<void> co_next(
      uint32_t rowCount,
      velox::VectorPtr& output,
      const velox::bits::Bitmap* scatterBitmap) final {
    NIMBLE_CHECK_NULL(scatterBitmap, "unexpected scatterBitmap");
    const auto outputContext = prepareOutput(rowCount, output);

    // Handle null constants inline (cheap) before dispatching parallel tasks.
    // Collect indices of non-null key nodes.
    std::vector<uint32_t> nonNullChildren;
    nonNullChildren.reserve(this->keyNodes_.size());
    for (uint32_t i = 0; i < this->keyNodes_.size(); ++i) {
      if (this->keyNodes_[i] == nullptr) {
        this->ensureNullConstant(
            this->type_->childAt(i),
            rowCount,
            outputContext.vector->childAt(i));
      } else {
        nonNullChildren.emplace_back(i);
      }
    }

    if (nonNullChildren.empty()) {
      co_return;
    }

    // Decodes the assigned child range.
    auto decodeRange = [this, rowCount, &outputContext, &nonNullChildren](
                           DecodeTaskRange range) -> folly::coro::Task<void> {
      for (size_t childOffset = range.begin; childOffset < range.end;
           ++childOffset) {
        const auto i = nonNullChildren[childOffset];
        co_await this->keyNodes_[i]->co_readAsChild(
            outputContext.vector->childAt(i),
            rowCount,
            outputContext.nonNullCount,
            this->boolBuffer_);
      }
      co_return;
    };

    co_await decodeChildRanges(
        this->decodeExecutor_,
        nonNullChildren.size(),
        this->numDecodeTasks_,
        std::move(decodeRange));
  }

  folly::coro::Task<void> co_read(
      std::span<const RowRange> sourceRanges,
      std::span<const velox::BaseVector::CopyRange> outputRanges,
      velox::VectorPtr& output) final {
    auto* vector = prepareSelectedOutput<velox::RowVector>(
        sourceRanges, outputRanges, output);
    this->prepareRead(sourceRanges, outputRanges, vector);
    // Every selected row being a null map leaves the key nodes nothing to
    // read; the rows are already marked null and empty.
    if (this->parentSourceRanges_.empty()) {
      co_return;
    }

    for (uint32_t i{0}; i < this->keyNodes_.size(); ++i) {
      auto& child = vector->childAt(i);
      if (this->keyNodes_[i] == nullptr) {
        child->resetDataDependentFlags(nullptr);
        auto* rawChildNulls = child->mutableRawNulls();
        // A missing key node is absent from every selected row, including the
        // ones prepareRead dropped as null parents.
        for (const auto& range : outputRanges) {
          velox::bits::fillBits(
              rawChildNulls,
              range.targetIndex,
              range.targetIndex + range.count,
              velox::bits::kNull);
        }
      } else {
        co_await this->keyNodes_[i]->co_readAsChild(
            this->parentSourceRanges_, this->parentOutputRanges_, child);
      }
    }
    co_return;
  }

 private:
  struct OutputContext {
    // Initialized output row vector.
    velox::RowVector* vector;
    // Number of non-null rows.
    uint32_t nonNullCount;
  };

  OutputContext prepareOutput(uint32_t rowCount, velox::VectorPtr& output) {
    auto* vector = VectorInitializer<velox::RowVector>::initialize(
        this->type_, rowCount, this->pool_, output);
    vector->unsafeResize(rowCount);
    const uint32_t nonNullCount = this->loadNulls(rowCount, vector);
    return {vector, nonNullCount};
  }

  Vector<char>& mergedNulls_;
};

template <typename T>
class StructFlatMapFieldReaderFactory final
    : public FlatMapFieldReaderFactoryBase<T> {
  template <bool hasNull>
  using ReaderType = StructFlatMapFieldReader<T, hasNull>;

 public:
  StructFlatMapFieldReaderFactory(
      velox::TypePtr veloxType,
      const Type* type,
      std::vector<const StreamDescriptor*> inMapDescriptors,
      std::vector<std::unique_ptr<FieldReaderFactory>> valueReaders,
      const std::vector<size_t>& selectedChildren,
      velox::memory::MemoryPool* pool,
      const FieldReaderParams& params,
      std::shared_ptr<const DecodeTaskPlan> decodeTaskPlan)
      : FlatMapFieldReaderFactoryBase<T>(
            std::move(veloxType),
            type,
            std::move(inMapDescriptors),
            std::move(valueReaders),
            selectedChildren,
            params,
            pool),
        decodeExecutor_{params.decodeExecutor},
        decodeTaskPlan_{std::move(decodeTaskPlan)},
        mergedNulls_{this->pool_} {
    NIMBLE_CHECK(this->nimbleType_->isFlatMap(), "Type should be a flat map.");
  }

  std::unique_ptr<FieldReader> createReader(
      const folly::F14FastMap<offset_size, std::unique_ptr<Decoder>>& decoders)
      final {
    const FieldReader::Options options{
        .decodeExecutor = decodeExecutor_,
        .numDecodeTasks = numDecodeTasks(decodeTaskPlan_.get()),
    };
    return this->template createFlatMapReader<ReaderType, true>(
        decoders, mergedNulls_, options);
  }

 private:
  folly::Executor* const decodeExecutor_;
  const std::shared_ptr<const DecodeTaskPlan> decodeTaskPlan_;
  Vector<char> mergedNulls_;
};

// Reads a flat map and produces a Velox MapVector. Each flat map key becomes a
// FlatMapKeyNode with its own in-map boolean stream and value stream. The
// reader transposes from column-wise (per-key) layout to row-wise map entries:
//   1. Reads in-map bitmaps for all keys and builds a row-wise in-map mask.
//   2. Computes per-row offsets and lengths from the mask.
//   3. Iterates key-by-key, copying value data into the merged MapVector.
//
// Contrast with StructFlatMapFieldReader, which reads a flat map as a Velox
// RowVector (one child per key) without transposing to map layout.
template <typename T, bool hasNull>
class MergedFlatMapFieldReader final
    : public FlatMapFieldReaderBase<T, hasNull> {
 public:
  MergedFlatMapFieldReader(
      velox::TypePtr type,
      Decoder* decoder,
      std::vector<std::unique_ptr<FlatMapKeyNode<T>>> keyNodes,
      Vector<bool>& boolBuffer,
      FlatMapKeyNodePool<T>* keyNodePool,
      velox::memory::MemoryPool* pool)
      : FlatMapFieldReaderBase<T, hasNull>(
            *pool,
            std::move(type),
            decoder,
            std::move(keyNodes),
            boolBuffer,
            keyNodePool),
        nextElementOffsets_{pool} {}

  std::optional<std::pair<uint32_t, uint64_t>> estimatedRowSize() const final {
    uint64_t totalBytes{0};
    uint32_t rowCount{0};
    if constexpr (hasNull) {
      NIMBLE_CHECK_NOT_NULL(
          FieldReader::decoder_, "decoder_ should be set when hasNull is true");
      const auto* encoding = FieldReader::decoder_->encoding();
      NIMBLE_CHECK_NOT_NULL(
          encoding, "Decoder must be loaded for output size estimation.");
      rowCount = encoding->rowCount();
      // Adding memory for velox::BaseVector::nulls_
      totalBytes += rowCount / 8;
    } else {
      if (this->keyNodes_.empty()) {
        // This happens when selected feature does not exist in the flatmap.
        // As we cannot acquire row count in this case, nullopt will be
        // returned to indicate unsupported.
        return std::nullopt;
      }
      // Find the row count from an in-map decoder, or fall back to a value
      // reader's estimate. The in-map decoder may be null when the writer
      // omitted the all-true in-map stream.
      bool found = false;
      for (const auto& keyNode : this->keyNodes_) {
        NIMBLE_CHECK_NOT_NULL(
            keyNode,
            "MergedFlatMapFieldReader is created with includeMissing=false");
        if (keyNode->inMapDecoder() != nullptr) {
          rowCount = keyNode->inMapDecoder()->encoding()->rowCount();
          found = true;
          break;
        }
        if (const auto estimatedSize =
                keyNode->valueReader()->estimatedRowSize()) {
          rowCount = estimatedSize->first;
          found = true;
          break;
        }
      }
      if (!found) {
        return std::nullopt;
      }
    }

    // Adding memory for velox::ArrayVectorBase::offsets_ and
    // velox::ArrayVectorBase::sizes_
    totalBytes += rowCount * sizeof(int32_t) * 2;

    // Estimation of map key vector size in velox::MapVector.
    // Adding memory for key vector's BaseVector::nulls_
    totalBytes += rowCount * this->keyNodes_.size() / 8;
    // MergedFlatMap key field is either velox::StringView or primitive type
    uint64_t totalKeyBytesPerRow{0};
    if constexpr (std::is_same<T, velox::StringView>::value) {
      for (const auto& node : this->keyNodes_) {
        const auto keyBytes = node->key().get().size();
        // Adding memory for key vector's velox::FlatVector::stringBuffers_
        totalKeyBytesPerRow += keyBytes;
        // Adding overheads for StringView in velox::FlatVector::values_
        totalKeyBytesPerRow +=
            keyBytes > velox::StringView::kInlineSize ? 16 : 4;
      }
    } else {
      // Adding memory for key vector's velox::FlatVector::values_
      totalKeyBytesPerRow += this->keyNodes_.size() * sizeof(T);
    }
    // Null row count in this map cannot be easily obtained, we over-estimate
    // by multiplying total row count.
    totalBytes += rowCount * totalKeyBytesPerRow;

    // Estimation of map value vector size in velox::MapVector. As
    // MergedFlatMapReader transforms the dimension of the keys and values
    // from a flat map representation to velox map representation, there is no
    // easy way of doing a direct estimation of velox values column. So we
    // adopt the ways from StructFlatMapReader for estimating values size.
    for (const auto& node : this->keyNodes_) {
      auto valueSize = node->valueReader()->estimatedRowSize();
      if (!valueSize.has_value()) {
        return std::nullopt;
      }
      const auto nonNullCount = valueSize.value().first;
      const auto valueBytesPerRow = valueSize.value().second;
      totalBytes += nonNullCount * valueBytesPerRow;
      if constexpr (hasNull) {
        NIMBLE_CHECK_GE(
            rowCount, nonNullCount, "rowCount should be >= than nonNullCount");
        // Adding null overhead on outer layer
        totalBytes += (rowCount - nonNullCount) *
            nullOverheadBits(node->valueReader()->type()) / 8;
      }
    }
    return rowCount == 0 ? std::optional<std::pair<uint32_t, uint64_t>>({0, 0})
                         : std::optional<std::pair<uint32_t, uint64_t>>(
                               {rowCount, totalBytes / rowCount});
  }

  folly::coro::Task<void> co_next(
      uint32_t rowCount,
      velox::VectorPtr& output,
      const velox::bits::Bitmap* scatterBitmap) final {
    NIMBLE_CHECK_NULL(scatterBitmap, "unexpected scatterBitmap");
    auto* vector = VectorInitializer<velox::MapVector>::initialize(
        this->type_, rowCount, this->pool_, output);
    vector->resize(rowCount);
    velox::VectorPtr& keysVector = vector->mapKeys();
    // Check the refCount for key vector
    auto flatKeysVector = VectorInitializer<velox::FlatVector<T>>::initialize(
        std::static_pointer_cast<const velox::MapType>(this->type_)->keyType(),
        rowCount,
        this->pool_,
        keysVector);

    NIMBLE_DCHECK_EQ(
        vector->sizes()->size(),
        (rowCount * sizeof(velox::vector_size_t)),
        "Unexpected 'sizes' buffer size.");
    NIMBLE_DCHECK_EQ(
        vector->offsets()->size(),
        (rowCount * sizeof(velox::vector_size_t)),
        "Unexpected 'offsets' buffer size.");

    const velox::BufferPtr& lengths = vector->sizes();
    const velox::BufferPtr& offsets = vector->offsets();
    const uint32_t nonNullCount = this->loadNulls(rowCount, vector);
    nodes_.clear();
    size_t totalMapEntries{0};
    for (auto& node : this->keyNodes_) {
      const auto numValues = node->readInMapData(nonNullCount);
      if (numValues > 0) {
        nodes_.emplace_back(node.get());
        totalMapEntries += numValues;
      }
    }

    velox::VectorPtr& valuesVector = vector->mapValues();
    // The key vector holds one entry per map entry, but VectorInitializer above
    // sized it from rowCount, which shrinks its values buffer to
    // rowCount * sizeof(T). The resize below is what puts that back -- except
    // FlatVector::resize returns early when handed the size the vector already
    // has, which happens whenever two consecutive batches carry the same entry
    // count. The vector is then left claiming totalMapEntries entries over a
    // rowCount-sized buffer. Nothing notices on a plain read, because only
    // wrapping the vector in a dictionary -- what a filtered read does when it
    // drops rows -- ever validates it, and only in a debug build.
    //
    // Dropping to zero first makes the growth path always run. Capacity
    // survives the shrink, so this costs no allocation.
    //
    // The zero-entry case is deliberately left alone: a batch with no entries
    // keeps the previous batch's key length, which is the same inconsistency in
    // miniature. Clearing it here regresses flat map feature projection
    // (koski's NimbleTableTest.FeatureProjection*), so it needs its own
    // investigation rather than a drive-by fix.
    if (totalMapEntries > 0) {
      keysVector->resize(0, false);
      keysVector->resize(totalMapEntries, false);
      velox::BaseVector::prepareForReuse(valuesVector, totalMapEntries);
    }

    // Pre-load node values to enable direct element copy for ArrayVector
    // values, bypassing copyRangesImpl's incremental resize.
    nodeValues_.resize(nodes_.size());
    for (size_t j = 0; j < nodes_.size(); ++j) {
      co_await nodes_[j]->co_loadValues(nodeValues_[j]);
    }

    auto* offsetsPtr = offsets->asMutable<velox::vector_size_t>();
    auto* lengthsPtr = lengths->asMutable<velox::vector_size_t>();
    initRowWiseInMap(rowCount);
    initOffsets(rowCount, offsetsPtr, lengthsPtr);

    // Always access inMap and value streams node-wise to avoid large striding
    // through the memory and destroying CPU cache performance.
    //
    // Index symbology:
    // i : Node index
    // j : Row index
    // For ArrayVector values (e.g., Map<K, Array<V>>), bypass copyRangesImpl
    // and directly copy inner elements into a pre-sized buffer to avoid
    // incremental realloc+memcpy. For other value types (FlatVector, etc.),
    // fall through to the copyRanges path which has no resize overhead.
    auto* arrayValues =
        totalMapEntries > 0 ? valuesVector->as<velox::ArrayVector>() : nullptr;

    if (arrayValues != nullptr) {
      copyArrayValues(
          arrayValues, flatKeysVector, rowCount, totalMapEntries, offsetsPtr);
    } else {
      // Non-array values (FlatVector, etc): use copyRanges.
      for (size_t i = 0; i < nodes_.size(); ++i) {
        copyRanges_.clear();
        for (velox::vector_size_t j = 0; j < rowCount; ++j) {
          if (!velox::bits::isBitSet(
                  rowWiseInMap_.data(), i + j * nodes_.size())) {
            continue;
          }
          const velox::vector_size_t sourceIndex = copyRanges_.size();
          copyRanges_.push_back({sourceIndex, offsetsPtr[j], 1});
          flatKeysVector->set(offsetsPtr[j], nodes_[i]->key().get());
          ++offsetsPtr[j];
        }
        valuesVector->copyRanges(nodeValues_[i].get(), copyRanges_);
      }
    }
    if (rowCount > 0) {
      NIMBLE_CHECK_EQ(
          offsetsPtr[rowCount - 1],
          totalMapEntries,
          "Total map entry size mismatch");
      // We updated `offsetsPtr' during the copy process, so that now it was
      // shifted to the left by 1 element (i.e. offsetsPtr[i] is really
      // offsetsPtr[i+1]).  Need to restore the values back to their correct
      // positions.
      std::copy_backward(
          offsetsPtr, offsetsPtr + rowCount - 1, offsetsPtr + rowCount);
      offsetsPtr[0] = 0;
    }

    // Reset the updated value vector to result
    vector->setKeysAndValues(std::move(keysVector), std::move(valuesVector));
    co_return;
  }

  // Sizes the key and value vectors to hold 'numElements' entries. The keys
  // are always a flat scalar vector, which this reader writes through with
  // set(), so they go through VectorInitializer to come back typed. The values
  // can be any type and are only ever copied into, so the generic path does.
  velox::FlatVector<T>* prepareElementVectors(
      velox::vector_size_t numElements,
      velox::VectorPtr& keysVector,
      velox::VectorPtr& valuesVector) {
    auto* flatKeysVector = VectorInitializer<velox::FlatVector<T>>::initialize(
        std::static_pointer_cast<const velox::MapType>(this->type_)->keyType(),
        numElements,
        this->pool_,
        keysVector);
    flatKeysVector->resize(numElements);
    if (valuesVector == nullptr) {
      valuesVector = velox::BaseVector::create(
          this->type_->childAt(1), numElements, this->pool_);
    } else {
      valuesVector->resize(numElements);
    }
    return flatKeysVector;
  }

  folly::coro::Task<void> co_read(
      std::span<const RowRange> sourceRanges,
      std::span<const velox::BaseVector::CopyRange> outputRanges,
      velox::VectorPtr& output) final {
    auto* vector = prepareSelectedOutput<velox::MapVector>(
        sourceRanges, outputRanges, output);

    auto& keysVector = vector->mapKeys();
    auto& valuesVector = vector->mapValues();
    const auto firstOutputElement = keysVector->size();
    NIMBLE_CHECK_EQ(firstOutputElement, valuesVector->size());
    auto* rawOffsets = vector->mutableOffsets(output->size())
                           ->asMutable<velox::vector_size_t>();
    auto* rawSizes =
        vector->mutableSizes(output->size())->asMutable<velox::vector_size_t>();
    // A null parent map holds no entries. Seeding every selected row empty
    // leaves the rows prepareRead drops below in their final state.
    for (const auto& range : outputRanges) {
      for (velox::vector_size_t row{0}; row < range.count; ++row) {
        rawOffsets[range.targetIndex + row] = firstOutputElement;
        rawSizes[range.targetIndex + row] = 0;
      }
    }

    this->prepareRead(sourceRanges, outputRanges, vector);
    // Every selected row being a null map leaves the key nodes nothing to
    // read; the rows are already marked null and empty.
    if (this->parentSourceRanges_.empty()) {
      co_return;
    }

    // Finds the rows of each key before decoding any value, so that the values
    // of each key decode straight into their map entries.
    for (size_t i{0}; i < this->keyNodes_.size(); ++i) {
      NIMBLE_CHECK_NOT_NULL(
          this->keyNodes_[i],
          "Merged FlatMap readers require existing key nodes");
      this->keyNodes_[i]->findPresentRows(
          this->parentSourceRanges_, this->parentOutputRanges_);
    }

    // Count each row's entries by walking the rows each key was found present
    // in, rather than asking every key about every row. A present key holds an
    // entry even when its value is null, as in a contiguous read. The sizes of
    // every selected row are already seeded to zero above, and the parent
    // ranges only ever narrow that selection, so the counts accumulate onto
    // zeros.
    for (size_t i{0}; i < this->keyNodes_.size(); ++i) {
      for (const auto& range : this->keyNodes_[i]->presentOutputRanges()) {
        for (velox::vector_size_t row{0}; row < range.count; ++row) {
          ++rawSizes[range.targetIndex + row];
        }
      }
    }

    nextElementOffsets_.resize(output->size());
    auto nextOutputElement = firstOutputElement;
    for (const auto& range : this->parentOutputRanges_) {
      for (velox::vector_size_t row{0}; row < range.count; ++row) {
        const auto outputRow = range.targetIndex + row;
        NIMBLE_CHECK_LE(
            rawSizes[outputRow],
            std::numeric_limits<velox::vector_size_t>::max() -
                nextOutputElement,
            "Selected FlatMap entries exceed the Velox vector row limit");
        rawOffsets[outputRow] = nextOutputElement;
        nextElementOffsets_[outputRow] = nextOutputElement;
        nextOutputElement += rawSizes[outputRow];
      }
    }

    auto* flatKeysVector =
        prepareElementVectors(nextOutputElement, keysVector, valuesVector);

    // The entries of a row are not next to each other in the values, so each
    // value row of a key is its own range.
    for (size_t i{0}; i < this->keyNodes_.size(); ++i) {
      auto& node = *this->keyNodes_[i];
      const auto& keySourceRanges = node.presentSourceRanges();
      const auto& keyOutputRanges = node.presentOutputRanges();
      NIMBLE_CHECK_EQ(keySourceRanges.size(), keyOutputRanges.size());
      valueSourceRanges_.clear();
      valueOutputRanges_.clear();
      for (size_t range{0}; range < keySourceRanges.size(); ++range) {
        for (velox::vector_size_t row{0}; row < keyOutputRanges[range].count;
             ++row) {
          const auto outputRow = keyOutputRanges[range].targetIndex + row;
          const auto outputElementOffset = nextElementOffsets_[outputRow]++;
          flatKeysVector->set(outputElementOffset, node.key().get());
          const auto valueRow =
              keySourceRanges[range].startRow + static_cast<uint32_t>(row);
          valueSourceRanges_.emplace_back(valueRow, valueRow + 1);
          valueOutputRanges_.push_back({
              .sourceIndex =
                  static_cast<velox::vector_size_t>(valueOutputRanges_.size()),
              .targetIndex = outputElementOffset,
              .count = 1,
          });
        }
      }
      if (!valueSourceRanges_.empty()) {
        co_await node.co_readValues(
            valueSourceRanges_, valueOutputRanges_, valuesVector);
      }
    }
    vector->setKeysAndValues(std::move(keysVector), std::move(valuesVector));
    co_return;
  }

 private:
  // Pre-allocates inner elements to the exact final size and directly copies,
  // bypassing copyRangesImpl's incremental resize which causes O(N) reallocs.
  void copyArrayValues(
      velox::ArrayVector* arrayValues,
      velox::FlatVector<T>* flatKeysVector,
      velox::vector_size_t rowCount,
      size_t totalMapEntries,
      velox::vector_size_t* offsetsPtr) {
    velox::vector_size_t totalElements = 0;
    for (auto& nodeValue : nodeValues_) {
      auto* sourceArray =
          nodeValue->wrappedVector()->asUnchecked<velox::ArrayVector>();
      for (velox::vector_size_t i = 0; i < nodeValue->size(); ++i) {
        if (!nodeValue->isNullAt(i)) {
          totalElements += sourceArray->sizeAt(nodeValue->wrappedIndex(i));
        }
      }
    }

    auto& elements = arrayValues->elements();
    elements->resize(totalElements);
    // For arrays-of-arrays values, the per-node copyRanges() below grows the
    // innermost element buffer incrementally, causing quadratic
    // reallocate+memcpy. Pre-size it to an upper bound then shrink to 0, which
    // retains the capacity so each copy stays within it.
    if (auto* nestedArray = elements->as<velox::ArrayVector>()) {
      velox::vector_size_t nestedTotal = 0;
      for (auto& nodeValue : nodeValues_) {
        auto* sourceArray =
            nodeValue->wrappedVector()->asUnchecked<velox::ArrayVector>();
        // This is only an upper-bound estimate for the common unencoded case;
        // encoded inner elements are skipped and simply fall back to the
        // incremental growth path.
        if (auto* sourceNested =
                sourceArray->elements()->as<velox::ArrayVector>()) {
          nestedTotal += sourceNested->elements()->size();
        }
      }
      if (nestedTotal > 0) {
        auto& nestedElements = nestedArray->elements();
        nestedElements->resize(nestedTotal);
        nestedElements->resize(0);
      }
    }
    auto* valuesOffsets = arrayValues->mutableOffsets(totalMapEntries)
                              ->asMutable<velox::vector_size_t>();
    auto* valuesSizes = arrayValues->mutableSizes(totalMapEntries)
                            ->asMutable<velox::vector_size_t>();

    velox::vector_size_t elementOffset = 0;
    for (size_t i = 0; i < nodes_.size(); ++i) {
      auto* sourceArray =
          nodeValues_[i]->wrappedVector()->asUnchecked<velox::ArrayVector>();
      velox::vector_size_t sourceIndex = 0;
      copyRanges_.clear();

      auto copyValue = [&](velox::vector_size_t j) {
        const auto targetIndex = offsetsPtr[j];
        flatKeysVector->set(targetIndex, nodes_[i]->key().get());
        arrayValues->setNull(targetIndex, false);
        const auto wrappedIndex = nodeValues_[i]->wrappedIndex(sourceIndex);
        const auto copySize = sourceArray->sizeAt(wrappedIndex);
        valuesOffsets[targetIndex] = elementOffset;
        valuesSizes[targetIndex] = copySize;
        if (copySize > 0) {
          copyRanges_.push_back(
              {sourceArray->offsetAt(wrappedIndex), elementOffset, copySize});
          elementOffset += copySize;
        }
        ++sourceIndex;
        ++offsetsPtr[j];
      };

      auto copyNull = [&](velox::vector_size_t j) {
        const auto targetIndex = offsetsPtr[j];
        flatKeysVector->set(targetIndex, nodes_[i]->key().get());
        arrayValues->setNull(targetIndex, true);
        valuesOffsets[targetIndex] = elementOffset;
        valuesSizes[targetIndex] = 0;
        ++sourceIndex;
        ++offsetsPtr[j];
      };

      if (nodeValues_[i]->mayHaveNulls()) {
        for (velox::vector_size_t j = 0; j < rowCount; ++j) {
          if (!velox::bits::isBitSet(
                  rowWiseInMap_.data(), i + j * nodes_.size())) {
            continue;
          }
          if (nodeValues_[i]->isNullAt(sourceIndex)) {
            copyNull(j);
          } else {
            copyValue(j);
          }
        }
      } else {
        for (velox::vector_size_t j = 0; j < rowCount; ++j) {
          if (!velox::bits::isBitSet(
                  rowWiseInMap_.data(), i + j * nodes_.size())) {
            continue;
          }
          copyValue(j);
        }
      }
      elements->copyRanges(sourceArray->elements().get(), copyRanges_);
    }
    NIMBLE_CHECK_EQ(elementOffset, totalElements, "Element count mismatch");
  }

  void initRowWiseInMap(velox::vector_size_t rowCount) {
    rowWiseInMap_.resize(velox::bits::nwords(nodes_.size() * rowCount));
    std::fill(rowWiseInMap_.begin(), rowWiseInMap_.end(), 0);
    for (size_t j = 0; j < nodes_.size(); ++j) {
      uint32_t inMapIndex = 0;
      for (velox::vector_size_t i = 0; i < rowCount; ++i) {
        const bool isNull = hasNull && !this->boolBuffer_[i];
        if (!isNull && nodes_[j]->inMap(inMapIndex)) {
          velox::bits::setBit(rowWiseInMap_.data(), j + i * nodes_.size());
        }
        inMapIndex += !isNull;
      }
    }
  }

  void initOffsets(
      velox::vector_size_t rowCount,
      velox::vector_size_t* offsets,
      velox::vector_size_t* lengths) {
    velox::vector_size_t offset = 0;
    for (velox::vector_size_t i = 0; i < rowCount; ++i) {
      offsets[i] = offset;
      lengths[i] = velox::bits::countBits(
          rowWiseInMap_.data(), i * nodes_.size(), (i + 1) * nodes_.size());
      offset += lengths[i];
    }
  }

  // All the nodes that is selected to be read.
  std::vector<FlatMapKeyNode<T>*> nodes_;

  // Pre-loaded node values, used to compute total inner elements for
  // capacity pre-allocation before copying.
  std::vector<velox::VectorPtr> nodeValues_;

  // In-map mask (1 bit per value), organized in row first layout.
  std::vector<uint64_t> rowWiseInMap_;

  // Copy ranges from one node values into the merged values. Memory buffer
  // purpose only, no values stored between calls.
  std::vector<velox::BaseVector::CopyRange> copyRanges_;

  // Next output entry for each selected map row during key-wise transposition.
  Vector<velox::vector_size_t> nextElementOffsets_;

  // Value rows of one key that a selected read decodes, one range per row,
  // and the map entries they land in. Reused across keys and calls.
  std::vector<RowRange> valueSourceRanges_;
  std::vector<velox::BaseVector::CopyRange> valueOutputRanges_;
};

template <typename T>
class MergedFlatMapFieldReaderFactory final
    : public FlatMapFieldReaderFactoryBase<T> {
  template <bool hasNull>
  using ReaderType = MergedFlatMapFieldReader<T, hasNull>;

 public:
  using FlatMapFieldReaderFactoryBase<T>::FlatMapFieldReaderFactoryBase;

  std::unique_ptr<FieldReader> createReader(
      const folly::F14FastMap<offset_size, std::unique_ptr<Decoder>>& decoders)
      final {
    return this->template createFlatMapReader<ReaderType, false>(decoders);
  }
};

// Parameters for constructing one physical Hybrid FlatMap group reader.
struct HybridFlatMapGroupReaderParams {
  // Non-owning view into the Hybrid FlatMap schema owned by the factory.
  std::reference_wrapper<const HybridFlatMapType::Group> group;

  // Creates the reader for the group's shared value stream.
  std::unique_ptr<FieldReaderFactory> valueReader;

  // Reports value-stream presence for readers that reuse decoders across
  // batches. It may be empty until createReader() infers it from the fixed
  // decoder map for standalone readers.
  std::function<bool()> hasValueStreams;

  // Contains keys named by the feature selector.
  folly::F14FastSet<std::string> selectedKeys;

  // Interprets selectedKeys as an inclusion or exclusion set.
  SelectionMode selectionMode{SelectionMode::Exclude};

  // Whether the key-presence stream is a bitmap over schema keys or the
  // batch's key list. kKeyList only for Default with
  // HybridFlatMap::KeyPresenceMode::kKeyList.
  HybridFlatMap::KeyPresenceMode keyPresenceMode{
      HybridFlatMap::KeyPresenceMode::kBitmap};
};

template <typename T>
using HybridFlatMapKey = std::
    conditional_t<std::is_same_v<T, velox::StringView>, std::string_view, T>;

// Marks a selected key that is absent from a particular non-null map row.
constexpr velox::vector_size_t kAbsentHybridFlatMapValueIndex =
    std::numeric_limits<velox::vector_size_t>::max();

// Returns what readers produce for a value subtree without streams. A ROW
// writes its nulls stream only when it holds a null, so its values are not
// null, and its fields are built the same way. Every other subtree without
// streams holds only nulls. For example, ROW(a BIGINT) gives non-null rows
// whose `a` is null.
//
// The writer drops every stream that has nothing to store, so a missing stream
// means something different in each branch:
// - ROW: its nulls stream marks the null rows. Without it, no row is null, so
//   this returns non-null rows and builds each field the same way.
// - Scalar, ARRAY or MAP: its streams hold the non-null values. Without them,
//   every value is null, so this returns a null constant.
//
// Example with values of type ROW(a BIGINT):
// - With streams: {a: 5} and null write a ROW nulls stream [not null, null]
//   and an `a` data stream [5], which the value reader decodes.
// - Without streams: {a: null} and {a: null} write no stream. This returns two
//   non-null rows (ROW branch) whose `a` is a null constant (other branch).
velox::VectorPtr createValuesWithoutStreams(
    const velox::TypePtr& type,
    velox::vector_size_t size,
    velox::memory::MemoryPool* pool) {
  if (type->kind() != velox::TypeKind::ROW) {
    return velox::BaseVector::createNullConstant(type, size, pool);
  }
  std::vector<velox::VectorPtr> fields;
  fields.reserve(type->size());
  for (const auto& fieldType : type->asRow().children()) {
    fields.push_back(createValuesWithoutStreams(fieldType, size, pool));
  }
  return std::make_shared<velox::RowVector>(
      pool, type, /*nulls=*/nullptr, size, std::move(fields));
}

template <typename T>
class HybridFlatMapGroupReader {
  using DecodedKey = HybridFlatMapKey<T>;

 public:
  HybridFlatMapGroupReader(
      const HybridFlatMapGroupReaderParams& parameters,
      const HybridFlatMapType::Group& group,
      Decoder* keyPresenceDecoder,
      Decoder* inMapDecoder,
      std::function<bool()> hasValueStreams,
      std::unique_ptr<FieldReader> valueReader,
      velox::memory::MemoryPool* pool)
      : pool_{velox::checkedNotNull(pool)},
        keyPresenceDecoder_{keyPresenceDecoder},
        inMapDecoder_{inMapDecoder},
        hasValueStreams_{std::move(hasValueStreams)},
        selectedKeys_{parameters.selectedKeys},
        selectionMode_{parameters.selectionMode},
        keyPresenceMode_{parameters.keyPresenceMode},
        keys_{schemaKeys(group, pool)},
        valueReader_{std::move(valueReader)},
        keyPresenceBits_{pool},
        keyPresenceList_{pool},
        inMap_{pool} {}

  // Serializer Hybrid FlatMap batches are decode barriers, so each metadata
  // decoder contains one encoded chunk in this decode run.
  folly::coro::Task<void> co_load() {
    if (loaded_) {
      co_return;
    }
    loaded_ = true;

    const auto readMetadataChunk =
        [&]<typename Values>(
            Decoder* decoder, Values& values, std::string_view streamName) {
          const auto rowCount = decoder->remainingRows();
          values.resize(rowCount);
          if (rowCount > 0) {
            // Decoders take an empty vector and add the buffers that back the
            // decoded strings.
            std::vector<velox::BufferPtr> stringBuffers;
            decoder->next(
                rowCount,
                values.data(),
                [streamName]() -> void* {
                  NIMBLE_FILE_FAIL(
                      "Hybrid FlatMap {} stream must not contain nulls.",
                      streamName);
                },
                stringBuffers,
                /*scatterOutputBitmap=*/nullptr);
            scratchBuffers_.insert(
                scratchBuffers_.end(),
                std::make_move_iterator(stringBuffers.begin()),
                std::make_move_iterator(stringBuffers.end()));
          }
          NIMBLE_CHECK_FILE_EQ(
              decoder->remainingRows(),
              0,
              "Hybrid FlatMap {} stream must have one encoded chunk per decode "
              "run.",
              streamName);
        };

    keyPresenceBits_.clear();
    keyPresenceList_.clear();
    if (keyPresenceDecoder_ != nullptr) {
      if (hasKeyPresenceList()) {
        readMetadataChunk(
            keyPresenceDecoder_, keyPresenceList_, "key-presence-list");
      } else {
        readMetadataChunk(
            keyPresenceDecoder_, keyPresenceBits_, "key-presence-bits");
      }
    }

    inMap_.clear();
    if (inMapDecoder_ != nullptr) {
      readMetadataChunk(inMapDecoder_, inMap_, "in-map");
    }

    const bool hasValueStreams = hasValueStreams_();

    // Lays out the group in one pass over its present keys. Each selected key
    // also maps its in-map cells to positions in the group's decoded values.
    // Cells where the key is absent keep kAbsentHybridFlatMapValueIndex.
    // Unselected keys are only counted, because their values still take
    // positions in the value stream.
    valueIndices_.assign(inMap_.size(), kAbsentHybridFlatMapValueIndex);
    decodeHybridFlatMapGroupLayout(
        HybridFlatMapGroupMetadata{
            .numKeys = static_cast<uint32_t>(keys().size()),
            .numAllKeyPresenceBits =
                static_cast<uint32_t>(keyPresenceBits_.size()),
            .numSetKeyPresenceBits = static_cast<uint32_t>(std::count(
                keyPresenceBits_.begin(), keyPresenceBits_.end(), true)),
            .numInMap = static_cast<uint32_t>(inMap_.size()),
            .listsKeys = hasKeyPresenceList(),
            .hasValueStreams = hasValueStreams,
        },
        [&](uint32_t key) { return keyPresenceBits_[key]; },
        [&](uint32_t key, uint32_t presentKey, uint32_t firstValue) {
          // Reserves room for the selected keys at the first present key.
          // Include selects at most the listed keys. Exclude may select every
          // present key, and inMap_.size() / numNonNullRows counts them,
          // because the helper sets layout_.numNonNullRows before the first
          // call.
          if (presentKey == 0) {
            selectedKeyIndices_.reserve(
                selectionMode_ == SelectionMode::Include
                    ? selectedKeys_.size()
                    : inMap_.size() / layout_.numNonNullRows);
          }

          // Present key p owns the in-map cells [p * N, (p + 1) * N), where N
          // is layout_.numNonNullRows.
          const auto* begin =
              inMap_.data() + presentKey * layout_.numNonNullRows;
          const auto* end = begin + layout_.numNonNullRows;

          // A key the selection drops is decoded but never emitted. It still
          // returns its value count, because the next key's values start
          // after its values in the shared value stream.
          if (!isSelected(key)) {
            return static_cast<uint32_t>(std::count(begin, end, true));
          }

          // A selected key is emitted, and each of its present rows gets the
          // next value position, starting at firstValue.
          selectedKeyIndices_.push_back(SelectedKeyIndex{key, presentKey});
          auto value = static_cast<velox::vector_size_t>(firstValue);
          for (const auto* cell = begin; cell < end; ++cell) {
            if (*cell) {
              valueIndices_[cell - inMap_.data()] = value++;
            }
          }

          // The positions handed out are the key's value count.
          return static_cast<uint32_t>(value) - firstValue;
        },
        [&](uint32_t key) { return keyNameAt(key); },
        layout_);

    // A group without present keys or in-map rows has no entries in this
    // batch.
    if (layout_.empty()) {
      co_return;
    }
    nonNullRowCount_ = layout_.numNonNullRows;
    const auto numValues =
        static_cast<velox::vector_size_t>(layout_.numValues());

    NIMBLE_CHECK_NOT_NULL(valueReader_, "Missing hybrid FlatMap value reader.");
    if (!hasValueStreams) {
      values_ =
          createValuesWithoutStreams(valueReader_->type(), numValues, pool_);
    } else {
      co_await valueReader_->co_next(
          numValues, values_, /*scatterBitmap=*/nullptr);
    }
    NIMBLE_CHECK_EQ(
        values_->size(), numValues, "Hybrid FlatMap value count mismatch.");
    co_return;
  }

  // Emits every selected key for the next `count` non-null parent rows. Each
  // callback receives the key, the group's shared decoded value vector, and a
  // row-local lookup that returns the decoded value index or the max sentinel
  // when the key is absent. Advances the group cursor by `count`.
  template <typename Consumer>
  void appendSources(uint32_t count, const Consumer& consumer) {
    if (count == 0) {
      return;
    }
    // Missing key-presence and in-map streams represent an empty group.
    if (layout_.empty()) {
      nextNonNullRow_ += count;
      return;
    }
    NIMBLE_CHECK_LE(
        nextNonNullRow_ + count,
        nonNullRowCount_,
        "Hybrid FlatMap read exceeds group row count.");
    for (const auto& keyIndex : selectedKeyIndices_) {
      consumer(keyAt(keyIndex.schemaKeyIndex), values_, [&](uint32_t row) {
        return valueIndices_
            [keyIndex.presentKeyIndex * nonNullRowCount_ + nextNonNullRow_ +
             row];
      });
    }
    nextNonNullRow_ += count;
  }

  void skip(uint32_t count) {
    if (count == 0) {
      return;
    }
    if (!layout_.empty()) {
      NIMBLE_CHECK_LE(
          nextNonNullRow_ + count,
          nonNullRowCount_,
          "Hybrid FlatMap skip exceeds group row count.");
    }
    nextNonNullRow_ += count;
  }

  void reset() {
    // co_load() drains the complete physical group. nextNonNullRow_ only tracks
    // the selected parent-row window and may stop before nonNullRowCount_.
    if (keyPresenceDecoder_ != nullptr) {
      keyPresenceDecoder_->reset();
    }
    if (inMapDecoder_ != nullptr) {
      inMapDecoder_->reset();
    }
    if (valueReader_ != nullptr) {
      valueReader_->reset();
    }
    loaded_ = false;
    nextNonNullRow_ = 0;
    nonNullRowCount_ = 0;
    selectedKeyIndices_.clear();
    valueIndices_.clear();
    values_.reset();
    keyPresenceList_.clear();
    scratchBuffers_.clear();
    keyPresenceBits_.clear();
    inMap_.clear();
    layout_.clear();
  }

 private:
  // Identifies a selected key in both the schema catalog and the compact set
  // of keys present in the current batch.
  struct SelectedKeyIndex {
    // Locates the key in keys().
    uint32_t schemaKeyIndex;
    // Locates the key's row-presence bits in inMap_.
    uint32_t presentKeyIndex;
  };

  // Converts serialized key names to their typed reader representation.
  static Vector<DecodedKey> schemaKeys(
      const HybridFlatMapType::Group& group,
      velox::memory::MemoryPool* pool) {
    Vector<DecodedKey> keys{pool};
    keys.reserve(group.groupKeys.size());
    for (const auto& key : group.groupKeys) {
      if constexpr (std::is_same_v<T, velox::StringView>) {
        keys.emplace_back(key);
      } else {
        // Callers that build a reader for every serialized value parse these
        // keys for every batch, so canonical keys take the allocation-free
        // path. Any other key throws an error that names its problem.
        keys.push_back(HybridFlatMap::parseCanonicalIntegerKey<T>(key));
      }
    }
    return keys;
  }

  // Returns whether this group's key-presence stream is a key list rather
  // than a bitmap. Fixed by the schema when the reader is built, so it never
  // depends on batch data and never throws.
  bool hasKeyPresenceList() const {
    return keyPresenceMode_ == HybridFlatMap::KeyPresenceMode::kKeyList;
  }

  // Returns the keys that key-presence bits index: the batch's listed keys,
  // or the schema keys.
  const Vector<DecodedKey>& keys() const {
    return hasKeyPresenceList() ? keyPresenceList_ : keys_;
  }

  std::string keyNameAt(size_t index) const {
    if constexpr (std::is_same_v<T, velox::StringView>) {
      return std::string(keys()[index]);
    } else {
      return folly::to<std::string>(keys()[index]);
    }
  }

  DecodedKey keyAt(size_t index) const {
    return keys()[index];
  }

  // Returns whether the feature selection keeps the key at `index`. An empty
  // selection decides without the key, so this skips building its name for
  // every present key of every batch.
  bool isSelected(size_t index) const {
    if (selectedKeys_.empty()) {
      return selectionMode_ == SelectionMode::Exclude;
    }
    const bool listed = selectedKeys_.contains(keyNameAt(index));
    return selectionMode_ == SelectionMode::Include ? listed : !listed;
  }

  // Allocates implicit null values for metadata-only groups.
  velox::memory::MemoryPool* const pool_;
  // Non-owning decoder for the schema-ordered key-presence bitmap, or for the
  // batch's listed keys.
  Decoder* const keyPresenceDecoder_;
  // Non-owning decoder for key-major row-presence bits.
  Decoder* const inMapDecoder_;
  // Reads this group's batch-local value-stream presence.
  const std::function<bool()> hasValueStreams_;
  // Requested feature names interpreted according to selectionMode_.
  const folly::F14FastSet<std::string> selectedKeys_;
  // Controls whether selectedKeys_ is an inclusion or exclusion set. An empty
  // exclusion set selects every key.
  const SelectionMode selectionMode_;
  // Whether the key-presence stream is a bitmap over schema keys or the
  // batch's key list.
  const HybridFlatMap::KeyPresenceMode keyPresenceMode_;
  // Keeps the typed schema-key catalog in tracked memory and bitmap order.
  // Empty for a KeyList Default, whose keys are listed per batch in
  // keyPresenceList_.
  const Vector<DecodedKey> keys_;
  // Owns the reader for values shared by every key in this group.
  std::unique_ptr<FieldReader> valueReader_;
  // The decoded key-presence bitmap, one bit per key in keys(). A shorter
  // bitmap omits trailing keys that were added to the accumulated schema by
  // later batches. Empty when the bitmap is omitted or the group lists its
  // keys, in which case every key is present.
  Vector<bool> keyPresenceBits_;
  // The batch's present keys, listed only by a Default group with
  // HybridFlatMap::KeyPresenceMode::kKeyList; empty for bitmap groups. The
  // list is the sole record of the group's keys: keys_ and keyPresenceBits_
  // are empty. String keys view scratchBuffers_.
  Vector<DecodedKey> keyPresenceList_;
  // Decoded key-major row-presence bits. Cell (present key, row) is at
  // key * nonNullRowCount_ + row.
  Vector<bool> inMap_;
  // True after the current batch's key, presence, and value streams have been
  // decoded.
  bool loaded_{false};
  // Next row to emit in compact non-null parent-row space.
  uint32_t nextNonNullRow_{0};
  // Number of compact non-null parent rows represented by inMap_.
  uint32_t nonNullRowCount_{0};
  // Present keys and their value ranges in the current batch. Empty when the
  // group has no keys in this batch.
  HybridFlatMapGroupLayout layout_;
  // Selected schema-key and compact present-key ordinals.
  std::vector<SelectedKeyIndex> selectedKeyIndices_;
  // Maps each key-major presence cell to values_, or the absent sentinel.
  std::vector<velox::vector_size_t> valueIndices_;
  // Decoded present values in key-major stream order.
  velox::VectorPtr values_;
  // Retains backing storage for decoded string keys until reset().
  std::vector<velox::BufferPtr> scratchBuffers_;
};

// Adds a one-entry copy from `sourceIndex` to `targetIndex` to `ranges`,
// extending the last range when the entry continues it in both vectors. A
// CopyRange copies `count` consecutive source values to `count` consecutive
// target positions. For example, the last range {.sourceIndex = 2,
// .targetIndex = 1, .count = 1} grows to count 2 for sourceIndex 3 and
// targetIndex 2. From the same range, sourceIndex 4 with targetIndex 2 starts
// a new range instead, because extending it would copy source value 3 to
// target 2.
void appendCopyRange(
    std::vector<velox::BaseVector::CopyRange>& ranges,
    velox::vector_size_t sourceIndex,
    velox::vector_size_t targetIndex) {
  const velox::BaseVector::CopyRange range{sourceIndex, targetIndex, 1};
  if (!ranges.empty() && ranges.back().mergeable(range)) {
    ++ranges.back().count;
    return;
  }
  ranges.push_back(range);
}

// Reads a Hybrid FlatMap column into a MapVector. Each group reader decodes
// its group's values into one vector, key by key: the first present key's
// values for the rows that have it, then the next key's. The MapVector's keys
// and values children list entries row by row. co_next() transposes the
// selected entries from each group's key-major order into row-major order.
template <typename T, bool hasNull>
class HybridFlatMapFieldReader final : public FieldReader {
  using SourceKey = HybridFlatMapKey<T>;

 public:
  HybridFlatMapFieldReader(
      velox::TypePtr type,
      Decoder* decoder,
      std::vector<std::unique_ptr<HybridFlatMapGroupReader<T>>>
          hybridGroupReaders,
      Vector<bool>& boolBuffer,
      velox::memory::MemoryPool* pool)
      : FieldReader{*pool, std::move(type), decoder},
        hybridGroupReaders_{std::move(hybridGroupReaders)},
        boolBuffer_{boolBuffer} {}

  std::optional<std::pair<uint32_t, uint64_t>> estimatedRowSize() const final {
    // TODO: Estimate row size from the selected Hybrid FlatMap groups.
    // Returning nullopt forces BatchReader to use its conservative estimate,
    // which can reduce data warehouse scan throughput.
    return std::nullopt;
  }

  folly::coro::Task<void> co_next(
      uint32_t rowCount,
      velox::VectorPtr& output,
      const velox::bits::Bitmap* scatterBitmap) final {
    // Group cursors advance over one contiguous row window, so this reader
    // cannot honor scattered output positions.
    NIMBLE_CHECK_NULL(scatterBitmap, "unexpected scatterBitmap");

    // Output rows include null maps, while group inMap bitmaps contain entries
    // only for non-null maps. Keep both counts for the two coordinate spaces.
    auto* vector = VectorInitializer<velox::MapVector>::initialize(
        type_, rowCount, pool_, output);
    vector->resize(rowCount);
    const auto nonNullCount = loadNulls(rowCount, vector);

    // Normalize selected keys from every group into key-major sources. A
    // source is one selected key that is present in its group's payload.
    // Sources are numbered across groups in group order. sourceKeys_[s] is the
    // key of source s. For compact non-null row r,
    // sourceValueIndices_[s * nonNullCount + r] is the position of source
    // s's value in its group's values vector, or kAbsentHybridFlatMapValueIndex
    // when row r lacks the key. Null rows have no compact row. The buffers are
    // members so that their capacity is reused across co_next() calls.
    //
    // For example, take groups {1, 2, 3} and {5}, with every key selected, and
    // a payload of three rows that one co_next() reads in full:
    //   row 0: {1: a0, 2: b0, 3: c0, 5: e0}
    //   row 1: null
    //   row 2: {1: a2, 3: c2, 5: e2}
    // nonNullCount is 2, and row 2 is compact row 1. The groups decode these
    // values:
    //   group 0 values: [a0, a2, b0, c0, c2]
    //   group 1 values: [e0, e2]
    // The sources are:
    //   source  key  group  r = 0  r = 1
    //   0       1    0      0      1
    //   1       2    0      2      absent
    //   2       3    0      3      4
    //   3       5    1      0      1
    // So sourceKeys_ is [1, 2, 3, 5], and sourceValueIndices_ is
    // [0, 1, 2, absent, 3, 4, 0, 1]. groupSources_ holds {.endKeyOffset = 3}
    // with group 0's values and {.endKeyOffset = 4} with group 1's. Source 3's
    // value index 0 refers to e0 in group 1's values, not to a0 in group 0's.
    sourceKeys_.clear();
    sourceValueIndices_.clear();
    groupSources_.clear();

    // co_load() decodes a group's complete payload once. The append call then
    // advances only the window of non-null rows requested by this co_next().
    for (auto& group : hybridGroupReaders_) {
      co_await group->co_load();
      const auto groupKeyOffset = sourceKeys_.size();
      const velox::BaseVector* groupValues{nullptr};
      group->appendSources(
          nonNullCount,
          [&](SourceKey key,
              const velox::VectorPtr& values,
              const auto& valueAt) {
            sourceKeys_.push_back(key);

            // appendSources() passes the same values vector with every key of
            // the group.
            if (groupValues != nullptr) {
              // fmt formats only void pointers.
              NIMBLE_CHECK_EQ(
                  static_cast<const void*>(groupValues),
                  static_cast<const void*>(values.get()),
                  "Keys of one group must share a values vector");
            }
            groupValues = values.get();
            const auto groupValueIndex = sourceValueIndices_.size();
            sourceValueIndices_.resize(groupValueIndex + nonNullCount);
            for (uint32_t row = 0; row < nonNullCount; ++row) {
              sourceValueIndices_[groupValueIndex + row] = valueAt(row);
            }
          });

      // A group adds no sources when none of the keys present in its payload
      // is selected, or when this window has no non-null rows. It then has
      // nothing to copy.
      if (sourceKeys_.size() > groupKeyOffset) {
        groupSources_.push_back(
            GroupSource{
                .endKeyOffset = sourceKeys_.size(),
                .groupValues = groupValues,
            });
      }
    }

    // First transpose pass: count present key sources per output row to derive
    // row-major offsets and the total flattened child cardinality. In the
    // example, the sizes are [4, 0, 3], the offsets are [0, 4, 4], and
    // totalEntries is 7.
    auto* rawSizes =
        vector->sizes()->template asMutable<velox::vector_size_t>();
    auto* rawOffsets =
        vector->offsets()->template asMutable<velox::vector_size_t>();
    const auto numKeys = sourceKeys_.size();
    velox::vector_size_t totalEntries{0};
    uint32_t nonNullRow{0};
    for (uint32_t row = 0; row < rowCount; ++row) {
      rawOffsets[row] = totalEntries;
      if (isNullRow(row)) {
        rawSizes[row] = 0;
        continue;
      }
      velox::vector_size_t numValues{0};
      for (size_t keyOffset = 0; keyOffset < numKeys; ++keyOffset) {
        numValues +=
            sourceValueIndices_[keyOffset * nonNullCount + nonNullRow] !=
            kAbsentHybridFlatMapValueIndex;
      }
      rawSizes[row] = numValues;
      totalEntries += numValues;
      ++nonNullRow;
    }
    NIMBLE_CHECK_EQ(nonNullRow, nonNullCount);

    // Allocate flattened key and value children after their exact size is
    // known, then initialize one row-local write cursor from each map offset.
    auto& keysVector = vector->mapKeys();
    auto* flatKeys = VectorInitializer<velox::FlatVector<T>>::initialize(
        std::static_pointer_cast<const velox::MapType>(type_)->keyType(),
        totalEntries,
        pool_,
        keysVector);
    flatKeys->prepareForReuse();
    flatKeys->resize(totalEntries, false);
    flatKeys->resetNulls();

    auto& valuesVector = vector->mapValues();
    velox::BaseVector::prepareForReuse(valuesVector, totalEntries);
    mapWritePositions_.assign(rawOffsets, rawOffsets + rowCount);

    // Second transpose pass: place each group's sources into row-major map
    // slots, then copy the group's selected values with one copyRanges call.
    // Each entry copies from groupValueIndex, its position in the group's
    // values vector, to target, its position in the keys and values children.
    // A groupValueIndex is only meaningful within its group's values vector,
    // so ranges are built and copied per group. mapWritePositions_ carries over
    // from one group to the next. Each row therefore lists its keys group by
    // group, and within a group in the order appendSources() emits them.
    // Walking a group's sources row by row appends each row's entries in
    // target order, so appendCopyRange() merges entries that are also adjacent
    // in the source. When the group's payload has one non-null row and every
    // present key is selected, all of the group's entries form one range.
    //
    // In the example, the ranges as {sourceIndex, targetIndex, count} are:
    //   group 0: {0, 0, 1}, {2, 1, 2}, {1, 4, 1}, {4, 5, 1}
    //   group 1: {0, 3, 1}, {1, 6, 1}
    // b0 and c0 share a range because they are adjacent in group 0's values
    // and fill targets 1 and 2. The keys child becomes [1, 2, 3, 5, 1, 3, 5].
    // The values child becomes [a0, b0, c0, e0, a2, c2, e2].
    size_t keyOffset{0};
    for (const auto& group : groupSources_) {
      copyRanges_.clear();
      nonNullRow = 0;
      for (uint32_t row = 0; row < rowCount; ++row) {
        if (isNullRow(row)) {
          continue;
        }
        for (auto groupKeyOffset = keyOffset;
             groupKeyOffset < group.endKeyOffset;
             ++groupKeyOffset) {
          const auto groupValueIndex =
              sourceValueIndices_[groupKeyOffset * nonNullCount + nonNullRow];
          if (groupValueIndex == kAbsentHybridFlatMapValueIndex) {
            continue;
          }
          const auto target = mapWritePositions_[row]++;
          if constexpr (std::is_same_v<T, velox::StringView>) {
            flatKeys->set(
                target, velox::StringView{sourceKeys_[groupKeyOffset]});
          } else {
            flatKeys->set(target, sourceKeys_[groupKeyOffset]);
          }
          appendCopyRange(copyRanges_, groupValueIndex, target);
        }
        ++nonNullRow;
      }
      NIMBLE_DCHECK_EQ(nonNullRow, nonNullCount);
      keyOffset = group.endKeyOffset;

      // Keys present in the group payload can be absent from every row in the
      // current window, leaving the group with no ranges to copy.
      if (copyRanges_.empty()) {
        continue;
      }
      NIMBLE_CHECK_NOT_NULL(group.groupValues);
      valuesVector->copyRanges(group.groupValues, copyRanges_);
    }

    // Publish the populated children only after all source ranges are copied.
    vector->setKeysAndValues(std::move(keysVector), std::move(valuesVector));
    co_return;
  }

  folly::coro::Task<void> co_skip(uint32_t count) final {
    uint32_t nonNullCount = count;
    if constexpr (hasNull) {
      std::array<bool, kSkipBatchSize> buffer{};
      nonNullCount = 0;
      while (count > 0) {
        const auto readSize = std::min(count, kSkipBatchSize);
        nonNullCount += readBooleanValues(decoder_, buffer.data(), readSize);
        count -= readSize;
      }
    }
    for (auto& group : hybridGroupReaders_) {
      co_await group->co_load();
      group->skip(nonNullCount);
    }
    co_return;
  }

  void reset() final {
    FieldReader::reset();
    for (auto& group : hybridGroupReaders_) {
      group->reset();
    }
  }

 private:
  // Locates one group's sources in sourceKeys_ and the values they index.
  struct GroupSource {
    // One past the group's last source in sourceKeys_. The group's first
    // source is the previous group's endKeyOffset, or 0.
    size_t endKeyOffset;
    // The group's decoded values, shared by all of its sources. The group
    // reader owns them until reset(). Each group reader decodes into its own
    // vector, so loading a later group leaves them intact for the rest of
    // co_next().
    const velox::BaseVector* groupValues;
  };

  // boolBuffer_ is populated only for nullable readers. This compile-time
  // branch prevents non-nullable readers from accessing it and adds no
  // runtime branch to either specialization.
  bool isNullRow(uint32_t row) const {
    if constexpr (hasNull) {
      return !boolBuffer_[row];
    }
    return false;
  }

  uint32_t loadNulls(uint32_t rowCount, velox::BaseVector* vector) {
    if constexpr (hasNull) {
      zeroNulls(vector, rowCount);
      auto* nullBuffer = ensureNulls(vector, rowCount);
      velox::bits::BitmapBuilder bitmap{nullBuffer, rowCount};
      boolBuffer_.resize(rowCount);
      const auto nonNullCount = readBooleanValues(
          decoder_, boolBuffer_.data(), rowCount, [&](auto i) {
            bitmap.set(i);
          });
      if (nonNullCount == rowCount) {
        vector->resetNulls();
      } else {
        vector->setNullCount(rowCount - nonNullCount);
      }
      return nonNullCount;
    }
    vector->resetNulls();
    return rowCount;
  }

  std::vector<std::unique_ptr<HybridFlatMapGroupReader<T>>> hybridGroupReaders_;
  Vector<bool>& boolBuffer_;
  // Next free position of each output row in the map's keys and values
  // children.
  std::vector<velox::vector_size_t> mapWritePositions_;
  // Ranges that appendCopyRange() builds for the current group in the second
  // transpose pass, from the group's values vector into the values child.
  // Cleared for each group.
  std::vector<velox::BaseVector::CopyRange> copyRanges_;
  // Selected keys of the current co_next(), one per source, in group order.
  std::vector<SourceKey> sourceKeys_;
  // Decoded value index of each source for each compact non-null row, or
  // kAbsentHybridFlatMapValueIndex, source-major.
  std::vector<velox::vector_size_t> sourceValueIndices_;
  // Groups with at least one source in the current co_next(), in group order.
  std::vector<GroupSource> groupSources_;
};

template <typename T>
class HybridFlatMapFieldReaderFactory final : public FieldReaderFactory {
 public:
  HybridFlatMapFieldReaderFactory(
      velox::TypePtr veloxType,
      const Type* type,
      std::vector<HybridFlatMapGroupReaderParams> hybridGroupParams,
      velox::memory::MemoryPool* pool)
      : FieldReaderFactory(std::move(veloxType), type, pool),
        hybridGroupParams_{std::move(hybridGroupParams)},
        boolBuffer_{pool_} {}

  std::unique_ptr<FieldReader> createReader(
      const folly::F14FastMap<offset_size, std::unique_ptr<Decoder>>& decoders)
      final {
    const auto& hybridMap = nimbleType_->asHybridFlatMap();
    auto nulls = getDecoder(decoders, hybridMap.nullsDescriptor());
    std::vector<std::unique_ptr<HybridFlatMapGroupReader<T>>>
        hybridGroupReaders;
    hybridGroupReaders.reserve(hybridGroupParams_.size());
    for (auto& parameters : hybridGroupParams_) {
      const auto& group = parameters.group.get();
      auto hasValueStreams = std::move(parameters.hasValueStreams);
      if (!hasValueStreams) {
        // Standalone readers have a fixed decoder map, so infer stream
        // presence from its non-null decoders. Deserializer supplies the
        // batch-aware callback because it reuses decoders across batches.
        const bool valueStreamsPresent = visitPresenceStreamOffsets(
            *group.valueType, [&](offset_size offset) {
              return hasDecoderStream(offset, decoders);
            });
        hasValueStreams = [valueStreamsPresent]() {
          return valueStreamsPresent;
        };
      }
      NIMBLE_CHECK_NOT_NULL(
          hasValueStreams,
          "Missing Hybrid FlatMap value-stream presence callback.");
      hybridGroupReaders.push_back(
          std::make_unique<HybridFlatMapGroupReader<T>>(
              parameters,
              group,
              getDecoder(decoders, group.keyPresenceDescriptor),
              getDecoder(decoders, group.inMapDescriptor),
              std::move(hasValueStreams),
              parameters.valueReader->createReader(decoders),
              pool_));
    }
    if (nulls == nullptr) {
      return std::make_unique<HybridFlatMapFieldReader<T, false>>(
          veloxType_, nulls, std::move(hybridGroupReaders), boolBuffer_, pool_);
    }
    return std::make_unique<HybridFlatMapFieldReader<T, true>>(
        veloxType_, nulls, std::move(hybridGroupReaders), boolBuffer_, pool_);
  }

 private:
  std::vector<HybridFlatMapGroupReaderParams> hybridGroupParams_;
  Vector<bool> boolBuffer_;
};

std::unique_ptr<FieldReaderFactory> createHybridFlatMapReaderFactory(
    velox::memory::MemoryPool* pool,
    velox::TypeKind keyKind,
    velox::TypePtr veloxType,
    const Type* type,
    std::vector<HybridFlatMapGroupReaderParams> hybridGroupParams) {
  switch (keyKind) {
#define SCALAR_CASE(veloxKind, fieldType)                                \
  case velox::TypeKind::veloxKind:                                       \
    return std::make_unique<HybridFlatMapFieldReaderFactory<fieldType>>( \
        std::move(veloxType), type, std::move(hybridGroupParams), pool)

    SCALAR_CASE(TINYINT, int8_t);
    SCALAR_CASE(SMALLINT, int16_t);
    SCALAR_CASE(INTEGER, int32_t);
    SCALAR_CASE(BIGINT, int64_t);
    SCALAR_CASE(VARCHAR, velox::StringView);
#undef SCALAR_CASE
    case velox::TypeKind::BOOLEAN:
    case velox::TypeKind::VARBINARY:
    case velox::TypeKind::REAL:
    case velox::TypeKind::DOUBLE:
    case velox::TypeKind::TIMESTAMP:
    case velox::TypeKind::HUGEINT:
    case velox::TypeKind::ARRAY:
    case velox::TypeKind::MAP:
    case velox::TypeKind::ROW:
    case velox::TypeKind::UNKNOWN:
    case velox::TypeKind::FUNCTION:
    case velox::TypeKind::OPAQUE:
    case velox::TypeKind::INVALID:
      NIMBLE_UNSUPPORTED("Unsupported hybrid FlatMap key type: {}.", keyKind);
  }
  NIMBLE_UNREACHABLE("Unknown hybrid FlatMap key type: {}.", keyKind);
}

std::unique_ptr<FieldReaderFactory> createFlatMapReaderFactory(
    velox::memory::MemoryPool* pool,
    velox::TypeKind keyKind,
    velox::TypePtr veloxType,
    const Type* type,
    std::vector<const StreamDescriptor*> inMapDescriptors,
    std::vector<std::unique_ptr<FieldReaderFactory>> valueReaders,
    const std::vector<size_t>& selectedChildren,
    bool flatMapAsStruct,
    const FieldReaderParams& params,
    std::shared_ptr<const DecodeTaskPlan> decodeTaskPlan) {
  switch (keyKind) {
#define SCALAR_CASE(veloxKind, fieldType)                                  \
  case velox::TypeKind::veloxKind: {                                       \
    if (flatMapAsStruct) {                                                 \
      return std::make_unique<StructFlatMapFieldReaderFactory<fieldType>>( \
          std::move(veloxType),                                            \
          type,                                                            \
          std::move(inMapDescriptors),                                     \
          std::move(valueReaders),                                         \
          selectedChildren,                                                \
          pool,                                                            \
          params,                                                          \
          std::move(decodeTaskPlan));                                      \
    } else {                                                               \
      return std::make_unique<MergedFlatMapFieldReaderFactory<fieldType>>( \
          std::move(veloxType),                                            \
          type,                                                            \
          std::move(inMapDescriptors),                                     \
          std::move(valueReaders),                                         \
          selectedChildren,                                                \
          params,                                                          \
          pool);                                                           \
    }                                                                      \
  }

    SCALAR_CASE(TINYINT, int8_t);
    SCALAR_CASE(SMALLINT, int16_t);
    SCALAR_CASE(INTEGER, int32_t);
    SCALAR_CASE(BIGINT, int64_t);
    SCALAR_CASE(VARCHAR, velox::StringView);
    SCALAR_CASE(VARBINARY, velox::StringView);
#undef SCALAR_CASE

    default:
      NIMBLE_UNSUPPORTED("Not supported flatmap key type: {} ", keyKind);
  }
}

std::shared_ptr<const velox::Type> createFlatType(
    const std::vector<std::string>& selectedFeatures,
    const velox::TypePtr& veloxType) {
  NIMBLE_CHECK(
      !selectedFeatures.empty(),
      "Empty feature selection not allowed for struct encoding.");

  auto& valueType = veloxType->asMap().valueType();
  return velox::ROW(
      std::vector<std::string>(selectedFeatures),
      std::vector<std::shared_ptr<const velox::Type>>(
          selectedFeatures.size(), valueType));
}

velox::TypePtr inferType(
    const FieldReaderParams& params,
    const std::string& name,
    const velox::TypePtr& type,
    size_t level) {
  // Special case for flatmaps. If the flatmap field is missing, still need to
  // honor the "as struct" intent by returning row instead of map.
  if (level == 1 && params.readFlatMapFieldAsStruct.contains(name)) {
    NIMBLE_CHECK(
        type->kind() == velox::TypeKind::MAP,
        "Unexpected type kind of flat maps.");
    auto it = params.flatMapFeatureSelector.find(name);
    NIMBLE_CHECK(
        it != params.flatMapFeatureSelector.end() &&
            !it->second.features.empty(),
        "Flat map feature selection for map '{}' has empty feature set.",
        name);
    NIMBLE_CHECK(
        it->second.mode == SelectionMode::Include,
        "Flat map exclusion list is not supported when flat map field is missing.");

    return createFlatType(it->second.features, type);
  }
  return type;
}

// TODO: use field reader params or another flag to control creating legacy
// string field reader.
using GetDecodePool = std::function<velox::memory::MemoryPool*()>;

std::unique_ptr<FieldReaderFactory> createHybridFlatMapFieldReaderFactory(
    const FieldReaderParams& parameters,
    DecodePlanBuilder* decodePlanBuilder,
    const GetDecodePool& getDecodePool,
    const std::shared_ptr<const Type>& nimbleType,
    const std::shared_ptr<const velox::dwio::common::TypeWithId>& veloxType,
    std::vector<uint32_t>& offsets,
    const std::function<bool(uint32_t)>& isSelected,
    size_t level,
    const std::string* name,
    velox::memory::MemoryPool* pool);

std::unique_ptr<FieldReaderFactory> createFieldReaderFactory(
    const FieldReaderParams& parameters,
    DecodePlanBuilder* decodePlanBuilder,
    const GetDecodePool& getDecodePool,
    const std::shared_ptr<const Type>& nimbleType,
    const std::shared_ptr<const velox::dwio::common::TypeWithId>& veloxType,
    std::vector<uint32_t>& offsets,
    const std::function<bool(uint32_t)>& isSelected,
    size_t level,
    const std::string* name,
    velox::memory::MemoryPool* pool) {
  const auto veloxKind = veloxType->type()->kind();
  // compatibleKinds are the types that can be upcasted to nimbleType
  auto checkType = [&nimbleType](
                       const std::vector<ScalarKind>& compatibleKinds) {
    return std::any_of(
        compatibleKinds.begin(),
        compatibleKinds.end(),
        [&nimbleType](ScalarKind kind) {
          return nimbleType->asScalar().scalarDescriptor().scalarKind() == kind;
        });
  };

// Assuming no-upcasting is the most common case, putting the largest type size
// at the beginning so the compatibility check can finish quicker.
#define BOOLEAN_COMPATIBLE {ScalarKind::Bool}
#define TINYINT_COMPATIBLE {ScalarKind::Int8, ScalarKind::Bool}
#define SMALLINT_COMPATIBLE \
  {ScalarKind::Int16, ScalarKind::Int8, ScalarKind::Bool}
#define INTEGER_COMPATIBLE \
  {ScalarKind::Int32, ScalarKind::Int16, ScalarKind::Int8, ScalarKind::Bool}
#define BIGINT_COMPATIBLE \
  {ScalarKind::Int64,     \
   ScalarKind::Int32,     \
   ScalarKind::Int16,     \
   ScalarKind::Int8,      \
   ScalarKind::Bool}
#define FLOAT_COMPATIBLE {ScalarKind::Float}
#define DOUBLE_COMPATIBLE                 \
  {                                       \
    ScalarKind::Double, ScalarKind::Float \
  }

  switch (veloxKind) {
#define SCALAR_CASE(veloxKind, cppType, compatibleKinds)                      \
  case velox::TypeKind::veloxKind: {                                          \
    NIMBLE_CHECK(                                                             \
        nimbleType->isScalar() && checkType(compatibleKinds),                 \
        "Provided schema doesn't match file schema.");                        \
    offsets.emplace_back(nimbleType->asScalar().scalarDescriptor().offset()); \
    return std::make_unique<ScalarFieldReaderFactory<cppType>>(               \
        veloxType->type(), nimbleType.get(), pool);                           \
  }

    SCALAR_CASE(BOOLEAN, bool, BOOLEAN_COMPATIBLE);
    SCALAR_CASE(TINYINT, int8_t, TINYINT_COMPATIBLE);
    SCALAR_CASE(SMALLINT, int16_t, SMALLINT_COMPATIBLE);
    SCALAR_CASE(INTEGER, int32_t, INTEGER_COMPATIBLE);
    SCALAR_CASE(BIGINT, int64_t, BIGINT_COMPATIBLE);
    SCALAR_CASE(REAL, float, FLOAT_COMPATIBLE);
    SCALAR_CASE(DOUBLE, double, DOUBLE_COMPATIBLE);
#undef SCALAR_CASE

    case velox::TypeKind::VARCHAR:
    case velox::TypeKind::VARBINARY: {
      NIMBLE_CHECK(
          nimbleType->isScalar() &&
              ((veloxKind == velox::TypeKind::VARCHAR &&
                nimbleType->asScalar().scalarDescriptor().scalarKind() ==
                    ScalarKind::String) ||
               (veloxKind == velox::TypeKind::VARBINARY &&
                nimbleType->asScalar().scalarDescriptor().scalarKind() ==
                    ScalarKind::Binary)),
          "Provided schema doesn't match file schema.");
      offsets.emplace_back(nimbleType->asScalar().scalarDescriptor().offset());
      return std::make_unique<StringFieldReaderFactory>(
          veloxType->type(), nimbleType.get(), pool);
    }
    case velox::TypeKind::TIMESTAMP: {
      NIMBLE_CHECK(
          nimbleType->isTimestampMicroNano(),
          "Provided schema doesn't match file schema.");
      offsets.emplace_back(
          nimbleType->asTimestampMicroNano().microsDescriptor().offset());
      offsets.emplace_back(
          nimbleType->asTimestampMicroNano().nanosDescriptor().offset());
      return std::make_unique<TimestampMicroNanoFieldReaderFactory>(
          veloxType->type(), nimbleType.get(), pool);
    }
    case velox::TypeKind::ARRAY: {
      NIMBLE_CHECK(
          nimbleType->isArray() || nimbleType->isArrayWithOffsets() ||
              nimbleType->isSlidingWindowArray(),
          "Provided schema doesn't match file schema.");
      NIMBLE_CHECK_EQ(
          veloxType->size(),
          1,
          "Velox array type should have exactly one child.");
      if (nimbleType->isArray()) {
        auto& nimbleArray = nimbleType->asArray();
        auto& elementType = veloxType->childAt(0);
        offsets.emplace_back(nimbleArray.lengthsDescriptor().offset());
        auto elements = isSelected(elementType->id())
            ? createFieldReaderFactory(
                  parameters,
                  decodePlanBuilder,
                  getDecodePool,
                  nimbleArray.elements(),
                  elementType,
                  offsets,
                  isSelected,
                  level + 1,
                  /*name=*/nullptr,
                  pool)
            : std::make_unique<NullFieldReaderFactory>(
                  elementType->type(), pool);
        return std::make_unique<ArrayFieldReaderFactory>(
            veloxType->type(), nimbleType.get(), std::move(elements), pool);
      } else if (nimbleType->isSlidingWindowArray()) {
        const auto& nimbleArray = nimbleType->asSlidingWindowArray();
        offsets.emplace_back(nimbleArray.lengthsDescriptor().offset());
        offsets.emplace_back(nimbleArray.offsetsDescriptor().offset());
        auto& elementType = veloxType->childAt(0);
        auto elements = isSelected(elementType->id())
            ? createFieldReaderFactory(
                  parameters,
                  decodePlanBuilder,
                  getDecodePool,
                  nimbleArray.elements(),
                  elementType,
                  offsets,
                  isSelected,
                  level + 1,
                  /*name=*/nullptr,
                  pool)
            : std::make_unique<NullFieldReaderFactory>(
                  elementType->type(), pool);
        return std::make_unique<SlidingWindowArrayFieldReaderFactory>(
            veloxType->type(), nimbleType.get(), std::move(elements), pool);
      } else {
        auto& nimbleArrayWithOffsets = nimbleType->asArrayWithOffsets();
        offsets.emplace_back(
            nimbleArrayWithOffsets.lengthsDescriptor().offset());
        offsets.emplace_back(
            nimbleArrayWithOffsets.offsetsDescriptor().offset());

        auto& elementType = veloxType->childAt(0);
        auto elements = isSelected(elementType->id())
            ? createFieldReaderFactory(
                  parameters,
                  decodePlanBuilder,
                  getDecodePool,
                  nimbleArrayWithOffsets.elements(),
                  elementType,
                  offsets,
                  isSelected,
                  level + 1,
                  /*name=*/nullptr,
                  pool)
            : std::make_unique<NullFieldReaderFactory>(
                  elementType->type(), pool);
        return std::make_unique<ArrayWithOffsetsFieldReaderFactory>(
            veloxType->type(), nimbleType.get(), std::move(elements), pool);
      }
    }
    case velox::TypeKind::ROW: {
      NIMBLE_CHECK(
          nimbleType->isRow(), "Provided schema doesn't match file schema.");

      auto& nimbleRow = nimbleType->asRow();
      auto& veloxRow = veloxType->type()->as<velox::TypeKind::ROW>();
      std::vector<std::unique_ptr<FieldReaderFactory>> children;
      std::vector<velox::TypePtr> childTypes;
      children.reserve(veloxType->size());
      childTypes.reserve(veloxType->size());
      offsets.emplace_back(nimbleRow.nullsDescriptor().offset());

      for (auto i = 0; i < veloxType->size(); ++i) {
        auto& child = veloxType->childAt(i);
        const bool selected = isSelected(child->id());
        auto* childPool = selected ? getDecodePool() : pool;
        std::unique_ptr<FieldReaderFactory> factory;
        if (selected) {
          if (i < nimbleRow.childrenCount()) {
            factory = createFieldReaderFactory(
                parameters,
                decodePlanBuilder,
                getDecodePool,
                nimbleRow.childAt(i),
                child,
                offsets,
                isSelected,
                level + 1,
                &veloxRow.nameOf(i),
                childPool);
          } else {
            factory = std::make_unique<NullFieldReaderFactory>(
                inferType(
                    parameters,
                    veloxRow.nameOf(i),
                    veloxRow.childAt(i),
                    level + 1),
                childPool);
          }
        }
        childTypes.emplace_back(factory ? factory->veloxType() : child->type());
        children.emplace_back(std::move(factory));
      }

      // Underlying reader may return a different vector type than what's
      // specified (eg. flat map read as struct). So create new ROW type based
      // on child types. Note this special logic is only for Row type based
      // on the constraint that flatmap can only be top level fields.
      auto decodeTaskPlan = addDecodePlan(decodePlanBuilder, level, children);
      return std::make_unique<RowFieldReaderFactory>(
          velox::ROW(
              std::vector<std::string>(veloxRow.names()),
              std::move(childTypes)),
          nimbleType.get(),
          std::move(children),
          pool,
          parameters,
          std::move(decodeTaskPlan));
    }
    case velox::TypeKind::MAP: {
      NIMBLE_CHECK(
          nimbleType->isMap() || nimbleType->isFlatMap() ||
              nimbleType->isHybridFlatMap() || nimbleType->isSlidingWindowMap(),
          "Provided schema doesn't match file schema.");
      NIMBLE_CHECK_EQ(
          veloxType->size(),
          2,
          "Velox map type should have exactly two children.");

      if (nimbleType->isHybridFlatMap()) {
        return createHybridFlatMapFieldReaderFactory(
            parameters,
            decodePlanBuilder,
            getDecodePool,
            nimbleType,
            veloxType,
            offsets,
            isSelected,
            level,
            name,
            pool);
      }

      if (nimbleType->isMap()) {
        const auto& nimbleMap = nimbleType->asMap();
        auto& keyType = veloxType->childAt(0);
        offsets.emplace_back(nimbleMap.lengthsDescriptor().offset());
        auto keys = isSelected(keyType->id())
            ? createFieldReaderFactory(
                  parameters,
                  decodePlanBuilder,
                  getDecodePool,
                  nimbleMap.keys(),
                  keyType,
                  offsets,
                  isSelected,
                  level + 1,
                  /*name=*/nullptr,
                  pool)
            : std::make_unique<NullFieldReaderFactory>(keyType->type(), pool);
        auto& valueType = veloxType->childAt(1);
        auto values = isSelected(valueType->id())
            ? createFieldReaderFactory(
                  parameters,
                  decodePlanBuilder,
                  getDecodePool,
                  nimbleMap.values(),
                  valueType,
                  offsets,
                  isSelected,
                  level + 1,
                  /*name=*/nullptr,
                  pool)
            : std::make_unique<NullFieldReaderFactory>(valueType->type(), pool);
        return std::make_unique<MapFieldReaderFactory>(
            veloxType->type(),
            nimbleType.get(),
            std::move(keys),
            std::move(values),
            pool);
      } else if (nimbleType->isSlidingWindowMap()) {
        const auto& nimbleMap = nimbleType->asSlidingWindowMap();
        offsets.emplace_back(nimbleMap.offsetsDescriptor().offset());
        offsets.emplace_back(nimbleMap.lengthsDescriptor().offset());
        auto& keyType = veloxType->childAt(0);
        auto keys = isSelected(keyType->id())
            ? createFieldReaderFactory(
                  parameters,
                  decodePlanBuilder,
                  getDecodePool,
                  nimbleMap.keys(),
                  keyType,
                  offsets,
                  isSelected,
                  level + 1,
                  /*name=*/nullptr,
                  pool)
            : std::make_unique<NullFieldReaderFactory>(keyType->type(), pool);
        auto& valueType = veloxType->childAt(1);
        auto values = isSelected(valueType->id())
            ? createFieldReaderFactory(
                  parameters,
                  decodePlanBuilder,
                  getDecodePool,
                  nimbleMap.values(),
                  valueType,
                  offsets,
                  isSelected,
                  level + 1,
                  /*name=*/nullptr,
                  pool)
            : std::make_unique<NullFieldReaderFactory>(valueType->type(), pool);
        return std::make_unique<SlidingWindowMapFieldReaderFactory>(
            veloxType->type(),
            nimbleType.get(),
            std::move(keys),
            std::move(values),
            pool);
      } else {
        auto& nimbleFlatMap = nimbleType->asFlatMap();
        offsets.emplace_back(nimbleFlatMap.nullsDescriptor().offset());
        NIMBLE_CHECK(
            level == 1 && name != nullptr,
            "Flat map is only supported as top level fields");
        auto flatMapAsStruct =
            parameters.readFlatMapFieldAsStruct.contains(*name);

        // Extract features only when flat map is not empty. When flatmap is
        // empty, writer creates dummy child with empty name to carry schema
        // information. We need to capture actual children count here.
        auto childrenCount = nimbleFlatMap.childrenCount();
        if (childrenCount == 1 && nimbleFlatMap.nameAt(0).empty()) {
          childrenCount = 0;
        }

        folly::F14FastMap<std::string_view, size_t> namesToIndices;

        auto featuresIt = parameters.flatMapFeatureSelector.find(*name);
        auto hasFeatureSelection =
            featuresIt != parameters.flatMapFeatureSelector.end();
        if (hasFeatureSelection) {
          NIMBLE_CHECK(
              !featuresIt->second.features.empty(),
              "Flat map feature selection for map '{}' has empty feature set.",
              *name);

          if (featuresIt->second.mode == SelectionMode::Include) {
            // We have valid feature projection. Build name -> index lookup
            // table.
            namesToIndices.reserve(childrenCount);
            for (auto i = 0; i < childrenCount; ++i) {
              namesToIndices.emplace(nimbleFlatMap.nameAt(i), i);
            }
          } else {
            NIMBLE_CHECK(
                !flatMapAsStruct,
                "Exclusion can only be applied when flat map is returned as a regular map.");
          }
        } else {
          // Not specifying features for a flat map is only allowed when
          // reconstructing a map column. For struct encoding, we require the
          // caller to provide feature selection, as it dictates the order of
          // the returned features.
          NIMBLE_CHECK(
              !flatMapAsStruct,
              "Flat map '{}' is configured to be returned as a struct, but feature selection is missing. "
              "Feature selection is used to define the order of the features in the returned struct.",
              *name);
        }

        auto actualType = veloxType->type();
        const auto& valueType = veloxType->childAt(1);
        std::vector<size_t> selectedChildren;
        std::vector<const StreamDescriptor*> inMapDescriptors;

        if (flatMapAsStruct) {
          // When reading as struct, all children appear in the feature
          // selection will need to be in the result even if they don't exist
          // in the schema.
          auto& features = featuresIt->second.features;
          selectedChildren.reserve(features.size());
          inMapDescriptors.reserve(features.size());
          actualType = createFlatType(features, veloxType->type());

          for (const auto& feature : features) {
            auto it = namesToIndices.find(feature);
            if (it != namesToIndices.end()) {
              const auto childIdx = it->second;
              selectedChildren.emplace_back(childIdx);
              auto* inMapDescriptor =
                  &nimbleFlatMap.inMapDescriptorAt(childIdx);
              inMapDescriptors.emplace_back(inMapDescriptor);
              offsets.emplace_back(inMapDescriptor->offset());
            } else {
              inMapDescriptors.emplace_back(nullptr);
            }
          }
        } else if (childrenCount > 0) {
          // When reading as regular map, projection only matters if the map
          // is not empty.
          if (!hasFeatureSelection) {
            selectedChildren.reserve(childrenCount);
            for (auto i = 0; i < childrenCount; ++i) {
              selectedChildren.emplace_back(i);
            }
          } else {
            auto& features = featuresIt->second.features;
            if (featuresIt->second.mode == SelectionMode::Include) {
              // Note this path is slightly different from "as struct" path as
              // it doesn't need to add the missing children to the selection.
              selectedChildren.reserve(features.size());
              for (auto& feature : features) {
                auto it = namesToIndices.find(feature);
                if (it != namesToIndices.end()) {
                  selectedChildren.emplace_back(it->second);
                }
              }
            } else {
              folly::F14FastSet<std::string_view> exclusions(
                  features.begin(), features.end());
              selectedChildren.reserve(childrenCount);
              for (auto i = 0; i < childrenCount; ++i) {
                if (!exclusions.contains(nimbleFlatMap.nameAt(i))) {
                  selectedChildren.emplace_back(i);
                }
              }
            }
          }

          inMapDescriptors.reserve(selectedChildren.size());
          for (auto childIdx : selectedChildren) {
            auto* inMapDescriptor = &nimbleFlatMap.inMapDescriptorAt(childIdx);
            inMapDescriptors.emplace_back(inMapDescriptor);
            offsets.emplace_back(inMapDescriptor->offset());
          }
        }

        std::vector<std::unique_ptr<FieldReaderFactory>> valueReaders;
        valueReaders.reserve(selectedChildren.size());
        for (auto childIdx : selectedChildren) {
          auto* valuePool = flatMapAsStruct ? getDecodePool() : pool;
          valueReaders.emplace_back(createFieldReaderFactory(
              parameters,
              decodePlanBuilder,
              getDecodePool,
              nimbleFlatMap.childAt(childIdx),
              valueType,
              offsets,
              isSelected,
              level + 1,
              nullptr,
              valuePool));
        }

        const auto& keySelectionCallback = parameters.keySelectionCallback;
        if (keySelectionCallback != nullptr) {
          keySelectionCallback(
              {.totalKeys = childrenCount,
               .selectedKeys = selectedChildren.size()});
        }

        auto decodeTaskPlan = flatMapAsStruct
            ? addDecodePlan(decodePlanBuilder, level, valueReaders)
            : nullptr;
        return createFlatMapReaderFactory(
            pool,
            veloxType->childAt(0)->type()->kind(),
            std::move(actualType),
            nimbleType.get(),
            std::move(inMapDescriptors),
            std::move(valueReaders),
            selectedChildren,
            flatMapAsStruct,
            parameters,
            std::move(decodeTaskPlan));
      }
    }
    default:
      NIMBLE_UNSUPPORTED("Unsupported type: {}", veloxType->type()->kindName());
  }
}

std::unique_ptr<FieldReaderFactory> createHybridFlatMapFieldReaderFactory(
    const FieldReaderParams& parameters,
    DecodePlanBuilder* decodePlanBuilder,
    const GetDecodePool& getDecodePool,
    const std::shared_ptr<const Type>& nimbleType,
    const std::shared_ptr<const velox::dwio::common::TypeWithId>& veloxType,
    std::vector<uint32_t>& offsets,
    const std::function<bool(uint32_t)>& isSelected,
    size_t level,
    const std::string* name,
    velox::memory::MemoryPool* pool) {
  NIMBLE_CHECK(
      level == 1 && name != nullptr,
      "Hybrid FlatMap is only supported as a top-level field.");
  NIMBLE_CHECK_EQ(
      veloxType->type()->kind(),
      velox::TypeKind::MAP,
      "Hybrid FlatMap requires a Velox MAP type.");
  // TODO: Support reading Hybrid FlatMap as struct output.
  NIMBLE_CHECK(
      !parameters.readFlatMapFieldAsStruct.contains(*name),
      "Hybrid FlatMap does not support struct output.");

  const auto& hybridMap = nimbleType->asHybridFlatMap();
  offsets.emplace_back(hybridMap.nullsDescriptor().offset());
  const auto features = parameters.flatMapFeatureSelector.find(*name);
  const bool hasFeatureSelection =
      features != parameters.flatMapFeatureSelector.end();
  folly::F14FastSet<std::string> selectedKeys;
  SelectionMode selectionMode{SelectionMode::Exclude};
  if (hasFeatureSelection) {
    selectedKeys.insert(
        features->second.features.begin(), features->second.features.end());
    selectionMode = features->second.mode;
  }

  const auto& valueType = veloxType->childAt(1);
  std::vector<HybridFlatMapGroupReaderParams> hybridGroupParams;
  hybridGroupParams.reserve(hybridMap.groupCount());
  const auto shouldReadGroup = [&](const auto& group) {
    if (selectionMode == SelectionMode::Exclude) {
      if (HybridFlatMap::isDefaultGroup(group.groupId)) {
        return true;
      }
      return std::any_of(
          group.groupKeys.begin(), group.groupKeys.end(), [&](const auto& key) {
            return !selectedKeys.contains(key);
          });
    }
    // A Default group that lists its keys may hold any key in no configured
    // group.
    if (hybridMap.useKeyPresentList(group.groupId)) {
      return std::any_of(
          selectedKeys.begin(), selectedKeys.end(), [&](const auto& key) {
            return !hybridMap.findGroup(key).has_value();
          });
    }
    return std::any_of(
        group.groupKeys.begin(), group.groupKeys.end(), [&](const auto& key) {
          return selectedKeys.contains(key);
        });
  };
  for (size_t i = 0; i < hybridMap.groupCount(); ++i) {
    const auto& group = hybridMap.groupAt(i);
    if (!shouldReadGroup(group)) {
      continue;
    }
    offsets.push_back(group.keyPresenceDescriptor.offset());
    offsets.push_back(group.inMapDescriptor.offset());
    auto valueReader = createFieldReaderFactory(
        parameters,
        decodePlanBuilder,
        getDecodePool,
        group.valueType,
        valueType,
        offsets,
        isSelected,
        level + 1,
        nullptr,
        pool);
    std::function<bool()> hasValueStreams;
    if (parameters.hybridFlatMapValueStreamsPresent) {
      const auto inMapOffset = group.inMapDescriptor.offset();
      hasValueStreams = [callback = parameters.hybridFlatMapValueStreamsPresent,
                         inMapOffset]() { return callback(inMapOffset); };
    }
    hybridGroupParams.push_back(
        HybridFlatMapGroupReaderParams{
            .group = group,
            .valueReader = std::move(valueReader),
            .hasValueStreams = std::move(hasValueStreams),
            .selectedKeys = selectedKeys,
            .selectionMode = selectionMode,
            .keyPresenceMode = hybridMap.useKeyPresentList(group.groupId)
                ? HybridFlatMap::KeyPresenceMode::kKeyList
                : HybridFlatMap::KeyPresenceMode::kBitmap,
        });
  }
  return createHybridFlatMapReaderFactory(
      pool,
      veloxType->childAt(0)->type()->kind(),
      veloxType->type(),
      nimbleType.get(),
      std::move(hybridGroupParams));
}

} // namespace

FieldReader::FieldReader(
    velox::memory::MemoryPool& pool,
    velox::TypePtr type,
    Decoder* decoder)
    : FieldReader(pool, std::move(type), decoder, Options{}) {}

FieldReader::FieldReader(
    velox::memory::MemoryPool& pool,
    velox::TypePtr type,
    Decoder* decoder,
    const Options& options)
    : pool_{&pool},
      type_{std::move(type)},
      decoder_{decoder},
      decodeExecutor_{options.decodeExecutor},
      numDecodeTasks_{options.numDecodeTasks} {}

void FieldReader::ensureNullConstant(
    const std::shared_ptr<const velox::Type>& type,
    uint32_t rowCount,
    velox::VectorPtr& output) const {
  // If output is already single referenced null constant, resize. Otherwise,
  // allocate new one.
  if (output && output.use_count() == 1 &&
      output->encoding() == velox::VectorEncoding::Simple::CONSTANT &&
      output->isNullAt(0)) {
    output->resize(rowCount);
  } else {
    output = velox::BaseVector::createNullConstant(type, rowCount, pool_);
  }
}

folly::coro::Task<void> FieldReader::co_read(
    std::span<const RowRange> /*sourceRanges*/,
    std::span<const velox::BaseVector::CopyRange> /*outputRanges*/,
    velox::VectorPtr& /*output*/) {
  NIMBLE_UNSUPPORTED(
      "Scattered row decoding is not supported for type: {}",
      type_->toString());
  co_return;
}

void FieldReader::reset() {
  if (decoder_ != nullptr) {
    decoder_->reset();
  }
}

std::unique_ptr<FieldReader> FieldReaderFactory::createNullColumnReader()
    const {
  return std::make_unique<NullColumnReader>(*pool_, veloxType_);
}

Decoder* FieldReaderFactory::getDecoder(
    const folly::F14FastMap<offset_size, std::unique_ptr<Decoder>>& decoders,
    const StreamDescriptor& streamDescriptor) const {
  auto it = decoders.find(streamDescriptor.offset());
  if (it == decoders.end()) {
    // It is possible that for a given offset, we don't have a matching
    // decoder. Each stripe might see different number of streams, so for all
    // unknown streams, there won't be a matching decoder.
    return nullptr;
  }
  return it->second.get();
}

template <typename T, typename... Args>
std::unique_ptr<FieldReader> FieldReaderFactory::createReaderImpl(
    const folly::F14FastMap<offset_size, std::unique_ptr<Decoder>>& decoders,
    const StreamDescriptor& nullsDescriptor,
    Args&&... args) const {
  auto decoder = getDecoder(decoders, nullsDescriptor);
  if (!decoder) {
    return createNullColumnReader();
  }

  return std::make_unique<T>(*pool_, veloxType_, decoder, args()...);
}

std::unique_ptr<FieldReaderFactory> FieldReaderFactory::create(
    const FieldReaderParams& parameters,
    const std::shared_ptr<const Type>& nimbleType,
    const std::shared_ptr<const velox::dwio::common::TypeWithId>& veloxType,
    std::vector<uint32_t>& offsets,
    const std::function<bool(uint32_t)>& isSelected,
    velox::memory::MemoryPool* pool) {
  NIMBLE_CHECK(
      parameters.decodePools.empty() ||
          parameters.decodePools.size() == parameters.maxDecodeParallelism,
      "Decode pool count must match maxDecodeParallelism when configured.");
  auto decodePlanBuilder = createDecodePlanBuilder(parameters);
  size_t decodePoolIndex{0};
  const GetDecodePool getDecodePool = [&] {
    if (parameters.decodePools.empty()) {
      return pool;
    }
    return parameters
        .decodePools[decodePoolIndex++ % parameters.decodePools.size()];
  };
  auto factory = createFieldReaderFactory(
      parameters,
      decodePlanBuilder.get(),
      getDecodePool,
      nimbleType,
      veloxType,
      offsets,
      isSelected,
      /*level=*/0,
      /*name=*/nullptr,
      pool);
  if (decodePlanBuilder != nullptr) {
    decodePlanBuilder->build();
  }
  return factory;
}

} // namespace facebook::nimble
