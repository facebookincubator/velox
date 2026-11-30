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

#include "velox/dwio/common/SelectiveRepeatedColumnReader.h"
#include "velox/dwio/nimble/selective/ChunkedDecoder.h"
#include "velox/dwio/nimble/selective/NimbleData.h"

namespace facebook::nimble {

class ListColumnReader : public velox::dwio::common::SelectiveListColumnReader {
 public:
  ListColumnReader(
      const velox::TypePtr& requestedType,
      const std::shared_ptr<const velox::dwio::common::TypeWithId>& fileType,
      NimbleParams& params,
      velox::common::ScanSpec& scanSpec);

  void readLengths(int32_t* lengths, int32_t numLengths, const uint64_t* nulls)
      override;

  uint64_t skip(uint64_t numValues) override;

  void resetFilterCaches() override {
    if (child_) {
      child_->resetFilterCaches();
    }
  }

  void seekToRowGroup(int64_t /*index*/) override {
    VELOX_UNREACHABLE();
  }

  bool estimateMaterializedSize(size_t& byteSize, size_t& rowCount)
      const override;

  bool rebind(velox::dwio::common::FormatParams& params) override;

  bool rebindable() const override {
    return child_ == nullptr || child_->rebindable();
  }

  void unbind() override;
};

class MapColumnReader : public velox::dwio::common::SelectiveMapColumnReader {
 public:
  MapColumnReader(
      const velox::TypePtr& requestedType,
      const std::shared_ptr<const velox::dwio::common::TypeWithId>& fileType,
      NimbleParams& params,
      velox::common::ScanSpec& scanSpec);

  void readLengths(int32_t* lengths, int32_t numLengths, const uint64_t* nulls)
      override;

  uint64_t skip(uint64_t numValues) override;

  void seekToRowGroup(int64_t /*index*/) override {
    VELOX_UNREACHABLE();
  }

  bool estimateMaterializedSize(size_t& byteSize, size_t& rowCount)
      const override;
};

class MapAsStructColumnReader
    : public velox::dwio::common::SelectiveMapAsStructColumnReader {
 public:
  MapAsStructColumnReader(
      const velox::TypePtr& requestedType,
      const std::shared_ptr<const velox::dwio::common::TypeWithId>& fileType,
      NimbleParams& params,
      velox::common::ScanSpec& scanSpec);

  void readLengths(int32_t* lengths, int32_t numLengths, const uint64_t* nulls)
      override;

  uint64_t skip(uint64_t numValues) override;

  void seekToRowGroup(int64_t /*index*/) override {
    NIMBLE_UNREACHABLE();
  }
};

class DeduplicatedArrayColumnReader;
class DeduplicatedMapColumnReader;

class DeduplicatedReadHelper {
 public:
  DeduplicatedReadHelper(
      velox::dwio::common::SelectiveRepeatedColumnReader* columnReader,
      bool deduplicatedLength);

  size_t prepareDeduplicatedStates(int32_t numLengths, const uint64_t* nulls);

  vector_size_t getSelectedAlphabetLength(
      velox::RowSet rows,
      size_t alphabetSize);

  void skip(uint64_t numValues, size_t alphabetSize);

  void makeNestedRowSet(
      const velox::RowSet& rows,
      const uint64_t* nulls,
      int32_t maxRow);

  void makeAlphabetOffsetsAndSizes(
      velox::ArrayVectorBase& alphabet,
      vector_size_t lastRunLength);

  void populateSelectedIndices(
      const uint64_t* nulls,
      velox::RowSet rows,
      velox::vector_size_t* indices);

 private:
  velox::vector_size_t& lengthAt(velox::vector_size_t i) {
    return columnReader_->allLengths_[i];
  }

  velox::dwio::common::SelectiveRepeatedColumnReader* const columnReader_;
  const bool deduplicatedLength_;

  // Decoder of the deduplicated lengths.
  std::unique_ptr<ChunkedDecoder> const lengthsDecoder_;

  velox::BufferPtr runStartRowsHolder_;
  int32_t* runStartRows_;
  std::vector<vector_size_t> selectedIndices_;

  velox::vector_size_t latestOffset_ = -1;
  velox::vector_size_t latestLength_ = -1;
  velox::vector_size_t lastRunLength_ = 0;
  velox::vector_size_t skippedLastRunlength_;
  bool copyLastRun_ = false;
  bool loadLastRun_ = true;
  // TODO: is there a way to get rid of this? Maybe we can similate this by
  // augmenting the 0th of runStartRows and allLengths somehow, and just don't
  // add 0 to selectedIndices_.
  bool startFromLastRun_ = false;
  bool lastRunLoaded_ = false;

  friend class DeduplicatedArrayColumnReader;
  friend class DeduplicatedMapColumnReader;
};

class DeduplicatedArrayColumnReader
    : public velox::dwio::common::SelectiveListColumnReader {
 public:
  DeduplicatedArrayColumnReader(
      const velox::TypePtr& requestedType,
      const std::shared_ptr<const velox::dwio::common::TypeWithId>& fileType,
      NimbleParams& params,
      velox::common::ScanSpec& scanSpec);

  void readLengths(int32_t* lengths, int32_t numLengths, const uint64_t* nulls)
      override;

  uint64_t skip(uint64_t numValues) override;

  void makeNestedRowSet(const velox::RowSet& rows, int32_t maxRow) override;

  void resetFilterCaches() override {
    if (child_) {
      child_->resetFilterCaches();
    }
  }

  void seekToRowGroup(int64_t /*index*/) override {
    VELOX_UNREACHABLE();
  }

  void read(
      int64_t offset,
      const velox::RowSet& rows,
      const uint64_t* incomingNulls) override;

  void getValues(const velox::RowSet& rows, velox::VectorPtr* result) override;

 private:
  bool copyLastRun() const {
    return deduplicatedReadHelper_.copyLastRun_ && lastRunValue_;
  }

  // Because we don't know if we ended the last batch in the middle of a run,
  // unless it's at the chunk boundaries. However, if we load all runs up to the
  // latest chunk we risk having a much higher memory footprint than necessary.
  // The current approach is to cache the last run value in case the run
  // continues at the start of the next batch. (And even when at chunk
  // boundaries, we can get some small memory saving for output vector if we
  // reuse the last run.)
  velox::VectorPtr lastRunValue_;

  DeduplicatedReadHelper deduplicatedReadHelper_;
  friend class DeduplicatedReadHelper;
};

/// Reads a SlidingWindowArray column. Row i holds the elements
/// [offset(i), offset(i) + length(i)) of one elements stream that the rows of
/// a stripe share, so the windows of nearby rows overlap. For example, rows
/// [1, 2, 3], [2, 3, 4] and [3] store elements [1, 2, 3, 4], offsets
/// [0, 1, 2] and lengths [3, 3, 1].
///
/// Window starts never decrease within a stripe, so the elements stream is
/// read forward only. The reader keeps a copy of the tail: the elements from
/// the start of the last selected window to the position the elements reader
/// reached. A later row can start inside them.
class SlidingWindowArrayColumnReader
    : public velox::dwio::common::SelectiveListColumnReader {
 public:
  SlidingWindowArrayColumnReader(
      const velox::TypePtr& requestedType,
      const std::shared_ptr<const velox::dwio::common::TypeWithId>& fileType,
      NimbleParams& params,
      velox::common::ScanSpec& scanSpec);

  void readLengths(int32_t* lengths, int32_t numLengths, const uint64_t* nulls)
      override;

  /// Skips the window starts and lengths only. The elements and the tail stay,
  /// since a later row starts in the tail or after it. The next read seeks the
  /// elements reader past the elements that no row reads.
  uint64_t skip(uint64_t numValues) override;

  /// Chooses the elements that the elements reader reads for the selected
  /// 'rows'. read() calls it after reading the nulls and applying the filter.
  /// 'maxRow' is the last row of the read range, which can be after the last
  /// selected row. Reads the window lengths of all rows up to 'maxRow', so that
  /// the lengths stay in step with the offsets. Merges the windows of the
  /// selected rows into segments and sets where the next tail starts and ends.
  /// The current tail holds the elements before its end, so 'nestedRows_'
  /// lists only the elements after it, and the elements reader skips ahead to
  /// the first of them.
  void makeNestedRowSet(const velox::RowSet& rows, int32_t maxRow) override;

  void read(
      int64_t offset,
      const velox::RowSet& rows,
      const uint64_t* incomingNulls) override;

  void getValues(const velox::RowSet& rows, velox::VectorPtr* result) override;

  void seekToRowGroup(int64_t /*index*/) override {
    NIMBLE_UNREACHABLE();
  }

  bool estimateMaterializedSize(size_t& byteSize, size_t& rowCount)
      const override;

 private:
  // A run of stripe elements that the windows of the rows selected by the last
  // read cover with no gap.
  struct Segment {
    // Stripe position of the first element.
    uint64_t start;
    // Stripe position after the last element.
    uint64_t end;
    // Index in 'childValues', the values that the elements reader returns for
    // the read, of the first element it read for this segment: the one at
    // stripe position max('start', 'currentTailEnd_'). For example, with
    // segments [1, 3) and [5, 7) and an empty current tail, the reader reads
    // positions 1, 2, 5 and 6, so the second segment's index is 2. Unused when
    // the current tail holds the whole segment.
    velox::vector_size_t childValuesIndex;
  };

  // Builds 'nextTailElements_' from 'currentTailElements_' and 'childValues',
  // the values the elements reader read in the last read.
  void loadNextTail(const velox::VectorPtr& childValues);

  // Makes 'nextTailElements_' a vector of 'numTailElements' elements, and
  // reuses its buffers when nothing else holds them.
  void ensureNextTailElements(velox::vector_size_t numTailElements);

  // Makes the next tail, which the last read built, the current tail. read()
  // and skip() call it before they advance the readers. getValues() normally
  // builds the next tail. When getValues() did not run for the last read, for
  // example because a filter on a later column dropped all of its rows, builds
  // it here from the values that the elements reader still holds.
  void commitTail();

  // Reads the window length of each non-null row.
  const std::unique_ptr<ChunkedDecoder> lengthsDecoder_;

  // --- Current tail ---
  // Copy of the stripe elements ['currentTailStart_', 'currentTailEnd_'),
  // which the elements reader read before. Every later non-empty row starts at
  // or after 'currentTailStart_'. Once the tail is committed,
  // 'currentTailEnd_' is the stripe position of the elements reader,
  // 'childTargetReadOffset_'.
  velox::VectorPtr currentTailElements_;
  uint64_t currentTailStart_{0};
  uint64_t currentTailEnd_{0};

  // --- State of the last read ---
  // Runs of elements stream positions that the windows of the selected rows
  // cover, in stripe order. The current tail can hold the first elements of a
  // run, or all of them, and the elements reader reads the rest.
  std::vector<Segment> elementSegments_;
  // Start of the window of the last selected non-empty row, where the next
  // tail begins. Unset when the last read selected no such row, which keeps
  // the tail.
  std::optional<uint64_t> nextTailStart_;
  // Stripe position of the elements reader after the last read, where the
  // next tail ends.
  uint64_t nextTailEnd_{0};
  // Copy of the stripe elements ['nextTailStart_', 'nextTailEnd_'). Holds the
  // tail before the last one when 'nextTailLoaded_' is false, for reuse.
  velox::VectorPtr nextTailElements_;
  bool nextTailLoaded_{false};
};

class DeduplicatedMapColumnReader
    : public velox::dwio::common::SelectiveMapColumnReader {
 public:
  DeduplicatedMapColumnReader(
      const velox::TypePtr& requestedType,
      const std::shared_ptr<const velox::dwio::common::TypeWithId>& fileType,
      NimbleParams& params,
      velox::common::ScanSpec& scanSpec);

  void readLengths(int32_t* lengths, int32_t numLengths, const uint64_t* nulls)
      override;

  uint64_t skip(uint64_t numValues) override;

  void makeNestedRowSet(const velox::RowSet& rows, int32_t maxRow) override;

  void seekToRowGroup(int64_t /*index*/) override {
    VELOX_UNREACHABLE();
  }

  void read(
      int64_t offset,
      const velox::RowSet& rows,
      const uint64_t* incomingNulls) override;

  void getValues(const velox::RowSet& rows, velox::VectorPtr* result) override;

 private:
  bool copyLastRun() const {
    return deduplicatedReadHelper_.copyLastRun_ && lastRunKeys_;
  }

  // Because we don't know if we ended the last batch in the middle of a run,
  // unless it's at the chunk boundaries. However, if we load all runs up to the
  // latest chunk we risk having a much higher memory footprint than necessary.
  // The current approach is to cache the last run value in case the run
  // continues at the start of the next batch. (And even when at chunk
  // boundaries, we can get some small memory saving for output vector if we
  // reuse the last run.)
  velox::VectorPtr lastRunKeys_;
  velox::VectorPtr lastRunValues_;

  DeduplicatedReadHelper deduplicatedReadHelper_;
  friend class DeduplicatedReadHelper;
};

} // namespace facebook::nimble
