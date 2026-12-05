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
#pragma once
#include <cstdint>
#include <string_view>

#include <folly/container/F14Map.h>
#include <folly/container/F14Set.h>

#include "velox/exec/MergeSource.h"
#include "velox/exec/Operator.h"

namespace facebook::velox::exec {

/// Rows of flat map input columns waiting to be copied into a flat map output
/// column, grouped by the flat map they come from. Consecutive rows share a
/// range.
using FlatMapRowCopies =
    std::vector<std::pair<VectorPtr, std::vector<BaseVector::CopyRange>>>;

/// The merge join operator assumes both streams, left (from addInput()) and
/// right (from rightSource), are sorted in ascending order on the join key.
///
/// It works by identifying and maintaining a window of rows with key matches
/// (leftMatch_ and rightMatch_), and outputting a cartesian product of each key
/// match. Since keys can span multiple vectors, multiple batches from either
/// side may need to be materialized and kept in memory. Therefore, the memory
/// requirement is proportional to the size of the longest key match. Once all
/// output for a particular key match is produced, the respective batches are
/// discarded.
///
/// Output is produced outputBatchSize_ rows at a time.
///
/// The merge join operator generally returns dictionaries which are wrapped
/// around input vectors. The output is aligned to left vectors, and since
/// dictionaries cannot wrap around more than one vector, at times merge join
/// may return fewer than outputBatchSize_ rows.
///
/// Dictionaries for right projections are optimistically created; we start by
/// wrapping the current right vector, but if the output happens to span more
/// than one right vector, it gets copied and flattened.
class MergeJoin : public Operator {
 public:
  MergeJoin(
      int32_t operatorId,
      DriverCtx* driverCtx,
      const std::shared_ptr<const core::MergeJoinNode>& joinNode);

  void initialize() override;

  BlockingReason isBlocked(ContinueFuture* future) override;

  bool needsInput() const override;

  void addInput(RowVectorPtr input) override;

  RowVectorPtr getOutput() override;

  bool isFinished() override;

  bool startDrain() override;

  void finishDrain() override;

  void close() override;

 private:
  // Sets up 'filter_' and related member variables.
  void initializeFilter(
      const core::TypedExprPtr& filter,
      const RowTypePtr& leftType,
      const RowTypePtr& rightType);

  // The handling of null rows on the right side for right and full type of
  // joins.
  RowVectorPtr handleRightSideNullRows();

  RowVectorPtr doGetOutput();

  static int32_t compare(
      const std::vector<column_index_t>& keys,
      const RowVectorPtr& batch,
      vector_size_t index,
      const std::vector<column_index_t>& otherKeys,
      const RowVectorPtr& otherBatch,
      vector_size_t otherIndex);

  // Compare rows on the left and right at index_ and rightIndex_ respectively.
  int32_t compare() const {
    return compare(
        leftKeyChannels_,
        input_,
        leftRowIndex_,
        rightKeyChannels_,
        rightInput_,
        rightRowIndex_);
  }

  // Compare two rows on the left: index_ and index.
  int32_t compareLeft(vector_size_t index) const {
    return compare(
        leftKeyChannels_,
        input_,
        leftRowIndex_,
        leftKeyChannels_,
        input_,
        index);
  }

  // Compare two rows on the right: rightIndex_ and index.
  int32_t compareRight(vector_size_t index) const {
    return compare(
        rightKeyChannels_,
        rightInput_,
        rightRowIndex_,
        rightKeyChannels_,
        rightInput_,
        index);
  }

  // Compare two rows from the left side.
  int32_t compareLeft(
      const RowVectorPtr& batch,
      vector_size_t index,
      const RowVectorPtr& otherBatch,
      vector_size_t otherIndex) const {
    return compare(
        leftKeyChannels_,
        batch,
        index,
        leftKeyChannels_,
        otherBatch,
        otherIndex);
  }

  // Compare two rows from the right side.
  int32_t compareRight(
      const RowVectorPtr& batch,
      vector_size_t index,
      const RowVectorPtr& otherBatch,
      vector_size_t otherIndex) const {
    return compare(
        rightKeyChannels_,
        batch,
        index,
        rightKeyChannels_,
        otherBatch,
        otherIndex);
  }

  bool rightHasNoInput() const {
    return noMoreRightInput_ || rightHasDrained_;
  }

  bool leftHasNoInput() const {
    return noMoreInput_ || leftHasDrained_;
  }

  // Describes a contiguous set of rows on the left or right side of the join
  // with all join keys being the same. The set of rows may span multiple
  // batches of input.
  struct Match {
    // One or more batches of inputs that contain rows with matching keys.
    std::vector<RowVectorPtr> inputs;

    // Stable ids of the corresponding input batches. For right-side matches,
    // these ids are used to construct globally unique right row ids across
    // different key matches.
    std::vector<uint64_t> inputBatchIds;

    // Row number in the first batch pointing to the first row with matching
    // keys. When the left side is streamed this can also be one past the last
    // row of that batch, meaning every row of it has been emitted and the
    // group continues in batches not read yet.
    vector_size_t startRowIndex{0};

    // Row number in the last batch pointing to the row just past the row with
    // matching keys.
    vector_size_t endRowIndex{0};

    // True if all matching rows have been collected. False, if more batches
    // need to be processed to identify all matching rows.
    bool complete{false};

    // Identifies a particular row in a set rows with matching keys (Match).
    // Used to store a restart position for when output vector filled up before
    // the full set of matching rows was added. The next call to getOutput will
    // continue filling up next output batch from that place.
    struct Cursor {
      // Index of the batch.
      size_t batchIndex{0};

      // Row number in the batch specified by batchIndex.
      vector_size_t rowIndex{0};
    };

    // A position to continue producing output from. Set if complete set of
    // rows with matching keys didn't fit into output batch.
    std::optional<Cursor> cursor;

    // A convenience method to set or update 'cursor'.
    void setCursor(size_t batchIndex, vector_size_t rowIndex) {
      cursor = Cursor{batchIndex, rowIndex};
    }
  };

  // Given a partial set of rows with matching keys (match) finds all rows from
  // the start of the 'input' batch that also have matching keys. Updates
  // 'match' to include the newly identified rows. Returns true if found the
  // last matching row and set match.complete to true. If all rows in 'input'
  // have matching keys, adds 'input' to 'match' and returns false to ensure
  // that next batch of input is checked for more matching rows.
  bool findEndOfMatch(
      const RowVectorPtr& input,
      const std::vector<column_index_t>& keys,
      uint64_t inputBatchId,
      Match& match);

  // Ensures `output_` is ready to receive records via `addOutput()` or
  // `addOutputRowForLeftJoin()`. Initialize vectors using `outputBatchSize_`.
  // Returns true is the output_ needs to be returned/produced first, and false
  // in case it is ready to take records.
  bool prepareOutput(const RowVectorPtr& left, const RowVectorPtr& right);

  // Appends a cartesian product of the current set of matching rows, leftMatch_
  // x rightMatch_ for left join and rightMatch_ x leftMatch_ for right join, to
  // output_. Returns true if output_ is full. Sets leftMatchCursor_ and
  // rightMatchCursor_ if output_ filled up before all the rows were added.
  // Fills up output starting from leftMatchCursor_ and rightMatchCursor_
  // positions if these are set. Clears leftMatch_ and rightMatch_ if all rows
  // were added. Updates leftMatchCursor_ and rightMatchCursor_ if output_
  // filled up before all rows were added.
  bool addToOutput();

  // Appends the current set of matching rows, leftMatch_ x rightMatch_ for
  // left.
  bool addToOutputForLeftJoin();

  // Appends the current set of matching rows, rightMatch_ x leftMatch_ for
  // right.
  bool addToOutputForRightJoin();

 private:
  // Template function to consolidate addToOutputForLeftJoin and
  // addToOutputForRightJoin
  template <bool IsLeftJoin>
  bool addToOutputImpl();

  // Tries to add one row of output by writing to the indices of the output
  // dictionaries. By default, this operator returns dictionaries wrapped around
  // the input columns from the left and right. If `isRightFlattened_`, the
  // right side projections are copied to the output.
  //
  // If there is space in the output, advances outputSize_ and returns true.
  // Otherwise returns false and outputSize_ is unchanged.
  bool tryAddOutputRow(
      const RowVectorPtr& leftBatch,
      vector_size_t leftRow,
      const RowVectorPtr& rightBatch,
      vector_size_t rightRow,
      uint64_t rightBatchId);

  // Encodes a stable identity for a physical right-side row using the
  // right-side batch id and the row index within that batch. This id is used
  // to recognize when a provisional right-only row corresponds to a right row
  // that already has a passing match.
  uint64_t rightRowId(uint64_t rightBatchId, vector_size_t rightRowIndex) const;

  struct ProvisionalRightOutputCursor {
    // Position to resume appending provisional right-only rows from when the
    // previous output batch filled up before all right rows for the current
    // match were processed.
    size_t rightBatchIndex{0};
    vector_size_t rightRowIndex{0};
  };

  // Appends one provisional right-only row for full join + filter: copies the
  // right-side values, fills the left-side projections with nulls, records the
  // row as a miss in JoinTracker, and stores the encoded rightRowId so that
  // applyFilter() can later decide whether to keep or drop this row.
  void appendProvisionalRightRow(
      const RowVectorPtr& rightBatch,
      vector_size_t rightRowIndex,
      uint64_t rightRowId);

  // Full join + filter needs to produce unmatched rows from both sides. For
  // the right side, a row is "unmatched" only if none of its left-side matches
  // passed the filter.
  //
  // This method appends such right-side rows as provisional output rows: it
  // writes the right projections, sets left projections to null, and marks the
  // row via rawIsProvisionalRightRow_. Rows whose ids are present in
  // matchedRightRowIds_ are skipped.
  //
  // Returns true if the current output vector needs to be returned first
  // (e.g. output buffer switch or output batch full). In that case it records
  // a restart position in provisionalRightOutputCursor_ and can be resumed on
  // the next getOutput() call.
  bool appendProvisionalRightRows();

  // If the right side projected columns in the current output vector happen to
  // span more than one vector from the right side, they cannot be simply
  // wrapped in a dictionary and must be flattened.
  //
  // TODO: in theory they can be copied and turned into a dictionary, but this
  // logic is more involved.
  void flattenRightProjections();

  // Tries to add one row of output for a left-side row with no right-side
  // match. Copies values from the 'leftIndex' row of 'left' and fills in nulls
  // for columns that correspond to the right side.
  //
  // If there is space in the output, advances outputSize_ and leftRowIndex_,
  // and returns true. Otherwise returns false and outputSize_ and leftRowIndex_
  // are unchanged.
  bool tryAddOutputRowForLeftJoin();

  // Tries to add one row of output for a right-side row with no left-side
  // match. Copies values from the 'rightIndex' row of 'right' and fills in
  // nulls for columns that correspond to the right side.
  //
  // If there is space in the output, advances outputSize_ and rightRowIndex_,
  // and returns true. Otherwise returns false and outputSize_ and
  // rightRowIndex_ are unchanged.
  bool tryAddOutputRowForRightJoin();

  // Checks if we need to fetch more input from the right side of the join.
  // Returns true if the right side has not been exhausted and we don't have
  // a pending future for right side input and there's no current right input
  // batch available for processing.
  bool needsInputFromRightSide() const;

  // Attempts to get the next batch of input from the right side. This method
  // will keep trying to get input until either:
  // 1. A right input batch is received
  // 2. The right side is exhausted
  // 3. A blocking operation is encountered
  // Returns true if successful (got input or exhausted), false if blocked.
  bool getNextFromRightSide();

  // Processes the draining state when one or both sides of the join have been
  // exhausted. Handles cleanup operations like dropping input sources for
  // different join types (inner, left, right, anti) when appropriate.
  // Returns true if draining is complete and the operator should return
  // nullptr, false if draining is still in progress or there is no draining.
  bool processDrain();

  // If all rows from the current left batch have been processed.
  bool leftBatchFinished() const {
    return leftRowIndex_ == input_->size();
  }

  // If all rows from the current right batch have been processed.
  bool rightBatchFinished() const {
    return rightRowIndex_ == rightInput_->size();
  }

  // Tries to complete incomplete matches on both left and right sides.
  // Returns true if both matches are complete, false if more input is needed.
  bool advanceMatch();

  // Tries to complete an incomplete match on the left side by finding the end
  // of matching key sequence. Returns true if complete, false if more input
  // needed.
  bool advanceLeftMatch();

  // Tries to complete an incomplete match on the right side by finding the end
  // of matching key sequence. Returns true if complete, false if more input
  // needed.
  bool advanceRightMatch();

  // Template function to consolidate advanceLeftMatch and advanceRightMatch
  // logic. Uses compile-time template parameter to handle left vs right
  // differences.
  template <bool IsLeft>
  bool advanceMatchImpl();

  // True if the left equal-key group can be consumed incrementally rather than
  // buffered whole. Requires the right group to be complete first, since every
  // left row is joined against all of it.
  //
  // Inner and left joins consume the left group row by row against the whole
  // right group, so a left row is dead once emitted. Every other supported
  // type revisits the left group: right and full joins drive from the right,
  // and the semi/anti variants decide a left row from the whole group. The
  // filtered left join path is excluded because joinTracker_ resolves a left
  // row's no-match output only after the group has been walked.
  bool canStreamLeftSide() const;

  // Drops the left batch whose rows have all been emitted, keeping the last one
  // because findEndOfMatch() compares against inputs.back() to extend the
  // group. The retained batch has no rows outstanding either -- it is a key
  // anchor, not buffered output. A streamed group therefore holds two batches
  // at most: that anchor and the one appended since. The caller retires the
  // cursors first, so no batch index is in flight.
  void releaseConsumedLeftMatchInputs();

  // Handles output generation when only one side of the join has data
  // available. Processes unmatched rows for outer joins when the other side is
  // exhausted.
  RowVectorPtr handleSingleSideOutput();

  // Properly resizes and produces the current output vector if one is
  // available.
  RowVectorPtr produceOutput() {
    if (output_ == nullptr) {
      return nullptr;
    }
    output_->resize(outputSize_);
    return std::move(output_);
  }

  // Updates outputBatchSize_ dynamically based on the average row size of the
  // current output batch. The new batch size is computed as:
  // 1. preferredOutputBatchBytes / avgRowSize
  // 2. min(result from step 1, preferredOutputBatchRows)
  void updateOutputBatchSize(const RowVectorPtr& output);

  // Evaluates join filter on 'filterInput_' and returns 'output' that contains
  // a subset of rows on which the filter passed. Returns nullptr if no rows
  // passed the filter.
  RowVectorPtr applyFilter(const RowVectorPtr& output);

  // Evaluates 'filter_' on the specified rows of 'filterInput_' and decodes
  // the result using 'decodedFilterResult_'.
  void evaluateFilter(const SelectivityVector& rows);

  // An anti join is equivalent to a left join that retains only the rows from
  // the left side which do not have a corresponding match on the right side.
  // When an anti join includes a filter, it is processed using the applyFilter
  // method. For an anti join without a filter, we must specifically exclude
  // rows from the left side that have a match on the right.
  RowVectorPtr filterOutputForAntiJoin(const RowVectorPtr& output);

  // Clears the current left input batch (input_) by setting it to nullptr.
  // Called when the left batch has been fully processed or when resetting
  // state during match processing.
  void clearLeftInput();

  // Clears the current right input batch (rightInput_) by setting it to
  // nullptr. Called when the right batch has been fully processed or when
  // resetting state during match processing.
  void clearRightInput();

  // Resets rightMatch_, first copying the delayed flat map rows when it holds
  // a right batch other than rightInput_.
  void resetRightMatch();

  // Copies the delayed flat map rows into the first 'numRows' rows of 'output'
  // and the filter input.
  void flushDelayedFlatMapCopies(
      const RowVectorPtr& output,
      vector_size_t numRows);

  // As we populate the results of the join, we track whether a given
  // output row is a result of a match between left and right sides or a miss.
  // We use JoinTracker::addMatch and addMiss methods for that.
  //
  // The semantic of the filter is to include at least one left side row in the
  // output after filters are applied. Therefore:
  //
  // 1. if left was a miss on the right side: just leave the current row as-is
  // without even evaluating the filter (it would have to be added even if
  // filters failed).
  //
  // 2. if left was a hit on the side: if at least one row from the key match
  // passes the filter, leave them as-is. If none passed, add a new row with
  // the right projections null (see `noMoreFilterResults()`).
  //
  // Specifically, once we have a batch of output, we evaluate the filter on a
  // subset of rows which correspond to matches between left and right sides.
  // There is no point evaluating filters on misses as these need to be
  // included in the output regardless of whether filter passes or fails.
  //
  // We also track blocks of consecutive output rows that correspond to the
  // same left-side row. If the filter passes on at least one row in such a
  // block, we keep the subset of passing rows. However, if the filter failed
  // on all rows in such a block, we add one of these rows back and update
  // build-side columns to null.
  struct JoinTracker {
    JoinTracker(vector_size_t numRows, memory::MemoryPool* pool)
        : matchingRows_{numRows, false} {
      leftRowNumbers_ = AlignedBuffer::allocate<vector_size_t>(numRows, pool);
      rawLeftRowNumbers_ = leftRowNumbers_->asMutable<vector_size_t>();
    }

    // Records a row of output that corresponds to a match between a left-side
    // row and a right-side row. Assigns synthetic number to uniquely identify
    // the corresponding left-side row. The caller must call addMatch or
    // addMiss method for each row of output in order, starting with the first
    // row.
    void addMatch(
        const VectorPtr& vector,
        vector_size_t row,
        vector_size_t outputIndex) {
      matchingRows_.setValid(outputIndex, true);

      if (lastVector_ != vector || lastIndex_ != row) {
        // New left-side row.
        ++lastLeftRowNumber_;
        lastVector_ = vector;
        lastIndex_ = row;
      }

      rawLeftRowNumbers_[outputIndex] = lastLeftRowNumber_;
    }

    // Returns a subset of "match" rows in [0, numRows) range that were
    // recorded by addMatch.
    const SelectivityVector& matchingRows(vector_size_t numRows) {
      matchingRows_.setValidRange(numRows, matchingRows_.size(), false);
      matchingRows_.updateBounds();
      return matchingRows_;
    }

    // Records a row of output that corresponds to a left-side
    // row that has no match on the right-side. The caller must call addMatch
    // or addMiss method for each row of output in order, starting with the
    // first row.
    void addMiss(vector_size_t outputIndex) {
      matchingRows_.setValid(outputIndex, false);
      resetLastVector();
    }

    // Clear the left-side vector and index of the last added output row. The
    // left-side vector has been fully processed and is now available for
    // re-use, hence, need to make sure that new rows won't be confused with
    // the old ones.
    void resetLastVector() {
      lastVector_.reset();
      lastIndex_ = -1;
    }

    // Called for each row that the filter was evaluated on, in order, starting
    // with the first row. Calls 'onMiss' if the filter failed on all output
    // rows that correspond to a single left-side row. Use
    // 'noMoreFilterResults' to make sure 'onMiss' is called for the last
    // left-side row.
    template <typename TOnMiss, typename TOnMatch>
    void processFilterResult(
        vector_size_t outputIndex,
        bool passed,
        const TOnMiss& onMiss,
        const TOnMatch& onMatch) {
      const auto rowNumber = rawLeftRowNumbers_[outputIndex];
      if (currentLeftRowNumber_ != rowNumber) {
        if (currentRow_ != -1 && !currentRowPassed_) {
          onMiss(currentRow_);
        }
        currentRow_ = outputIndex;
        currentLeftRowNumber_ = rowNumber;
        currentRowPassed_ = false;
      } else {
        currentRow_ = outputIndex;
      }

      if (passed) {
        onMatch(outputIndex, /*firstMatch=*/!currentRowPassed_);
        currentRowPassed_ = true;
      }
    }

    // Tests whether the resume cursor continues the last tracked outer row.
    bool isLastMatch(const RowVectorPtr& batch, vector_size_t row) const {
      return lastVector_ == batch && lastIndex_ == row;
    }

    // Called when all rows from the current output batch are processed and the
    // next batch of output will start with a new left-side row or there will
    // be no more batches. Calls 'onMiss' for the last left-side row if the
    // filter failed for all matches of that row.
    template <typename TOnMiss>
    void noMoreFilterResults(TOnMiss onMiss) {
      if (!currentRowPassed_) {
        onMiss(currentRow_);
      }

      currentRow_ = -1;
      currentRowPassed_ = false;
    }

    void reset();

   private:
    // A subset of output rows where left side matched right side on the join
    // keys. Used in filter evaluation.
    SelectivityVector matchingRows_;

    // The left-side vector and index of the last added row. Used to identify
    // the end of a block of output rows that correspond to the same left-side
    // row.
    VectorPtr lastVector_{nullptr};
    vector_size_t lastIndex_{-1};

    // Synthetic numbers used to uniquely identify a left-side row. We cannot
    // use row number from the left-side vector because a given batch of output
    // may contains rows from multiple left-side batches. Only "match" rows
    // added via addMatch are being tracked. The values for "miss" rows are
    // not defined.
    BufferPtr leftRowNumbers_;
    vector_size_t* rawLeftRowNumbers_;

    // Synthetic number assigned to the last added "match" row or zero if no row
    // has been added yet.
    vector_size_t lastLeftRowNumber_{0};

    // Output index of the last output row for which filter result was recorded.
    vector_size_t currentRow_{-1};

    // Synthetic number for the 'currentRow'.
    vector_size_t currentLeftRowNumber_{-1};

    // True if at least one row in a block of output rows corresponding a single
    // left-side row identified by 'currentRowNumber' passed the filter.
    bool currentRowPassed_{false};
  };

  /// Used to record both left and right join.
  std::optional<JoinTracker> joinTracker_{std::nullopt};

  // Indices buffer used by the output dictionaries. All projection from the
  // left share `leftIndices_`, and projections in the right share
  // `rightIndices_`.
  BufferPtr leftOutputIndices_;
  BufferPtr rightOutputIndices_;

  vector_size_t* rawLeftOutputIndices_;
  vector_size_t* rawRightOutputIndices_;

  // Per-output-row metadata used by full join + filter to decide whether a
  // provisional right-only row should be kept or dropped after filter
  // evaluation.
  BufferPtr rightRowIds_;
  // Encoded stable identity of the corresponding right-side row.
  uint64_t* rawRightRowIds_{nullptr};
  BufferPtr isProvisionalRightRow_;
  // 1 if the output row is a provisional right-only row, 0 otherwise.
  uint8_t* rawIsProvisionalRightRow_{nullptr};

  // Stores the current left and right vectors being used by the output
  // dictionaries.
  RowVectorPtr currentLeft_;
  RowVectorPtr currentRight_;

  // If the right side projections have been flattened or they are still
  // dictionaries wrapped around the right side input.
  bool isRightFlattened_{false};

  // Whether each output column ever came from a flat map input. Columns
  // created without an input batch are then flat maps too.
  std::vector<bool> flatMapOutputs_;

  // Flat map rows copied into 'output_' and 'filterInput_', indexed by their
  // column, whose entries are copied when the output batch is returned or
  // when the join releases a right batch.
  std::vector<FlatMapRowCopies> outputFlatMapCopies_;
  std::vector<FlatMapRowCopies> filterFlatMapCopies_;

  // Preferred output batch size in bytes from QueryConfig.
  const uint64_t preferredOutputBatchBytes_;

  // Preferred output batch size in rows from QueryConfig.
  const vector_size_t preferredOutputBatchRows_;

  // Whether dynamic output batch sizing is enabled. When disabled (default),
  // outputBatchSize_ is fixed at preferredOutputBatchRows_.
  const bool dynamicOutputBatchSizeEnabled_;

  // core::QueryConfig::mergeJoinStreamLeftSide(). Whether streaming actually
  // applies also depends on the join type and filter; see canStreamLeftSide().
  const bool streamLeftSideEnabled_;

  // Type of join.
  const core::JoinType joinType_;

  // Number of join keys.
  const size_t numKeys_;

  const core::PlanNodeId rightNodeId_;

  // Maximum number of rows in the output batch. This is dynamically adjusted
  // based on the average row size of previous output batches when dynamic
  // batching is enabled.
  vector_size_t outputBatchSize_;

  // Largest value 'outputBatchSize_' can take: the larger of the starting batch
  // size and 'preferredOutputBatchRows_'. Sizes per-output-row state that is
  // allocated once and reused across output batches.
  const vector_size_t maxOutputBatchSize_;

  // The cached merge join plan node used to initialize this operator after the
  // driver has started execution. It is reset after the initialization.
  std::shared_ptr<const core::MergeJoinNode> joinNode_;

  std::vector<column_index_t> leftKeyChannels_;
  std::vector<column_index_t> rightKeyChannels_;
  std::vector<IdentityProjection> leftProjections_;
  std::vector<IdentityProjection> rightProjections_;

  // Join filter.
  std::unique_ptr<ExprSet> filter_;

  // Join filter input type.
  RowTypePtr filterInputType_;

  // Maps 'filterInputType_' channels to the corresponding channels in output_,
  // if any.
  folly::F14FastMap<column_index_t, column_index_t> filterInputToOutputChannel_;

  // Maps left-side input channels to channels in 'filterInputType_', excluding
  // those in 'filterInputToOutputChannel_'.
  std::vector<IdentityProjection> filterLeftInputProjections_;

  // Maps right-side input channels to channels in 'filterInputType_', excluding
  // those in 'filterInputToOutputChannel_'.
  std::vector<IdentityProjection> filterRightInputProjections_;

  // Reusable memory for filter evaluation.
  RowVectorPtr filterInput_;
  SelectivityVector filterRows_;
  std::vector<VectorPtr> filterResult_;
  DecodedVector decodedFilterResult_;

  // An instance of MergeJoinSource to pull batches of right side input from.
  std::shared_ptr<MergeJoinSource> rightSource_;

  // Latest batch of input from the right side.
  RowVectorPtr rightInput_;

  // Stable id of the current physical right input batch. Incremented whenever
  // a new right batch is pulled from the source.
  uint64_t currentRightInputBatchId_{0};
  uint64_t nextRightInputBatchId_{1};

  // Row number on the left side (input_) to process next.
  vector_size_t leftRowIndex_{0};

  // Row number on the right side (rightInput_) to process next.
  vector_size_t rightRowIndex_{0};

  // A set of rows with matching keys on the left side.
  std::optional<Match> leftMatch_;

  // A set of rows with matching keys on the right side.
  std::optional<Match> rightMatch_;

  // Resume position for emitting provisional right-only rows for the current
  // rightMatch_ when the output batch fills up mid-way.
  std::optional<ProvisionalRightOutputCursor> provisionalRightOutputCursor_;
  // Set of encoded rightRowId values that have at least one passing match in
  // the current equal-key window. Used to drop provisional right-only rows for
  // right-side rows that are already matched after filter evaluation.
  folly::F14FastSet<uint64_t> matchedRightRowIds_;

  RowVectorPtr output_;

  // Number of rows accumulated in the output_.
  vector_size_t outputSize_;

  // A future that will be completed when right side input becomes available.
  ContinueFuture rightSideInputFuture_{ContinueFuture::makeEmpty()};

  // True if all the right side data has been received.
  bool noMoreRightInput_{false};

  bool leftHasDrained_{false};
  bool rightHasDrained_{false};

  // Stats for tracking matched rows from the left side
  uint64_t matchedLeftRows_{0};

  // Stats for tracking matched rows from the right side
  uint64_t matchedRightRows_{0};

  // Counts left input batches dropped by releaseConsumedLeftMatchInputs(),
  // reported as MergeJoinStatNames::kStreamedLeftBatches so a caller can tell
  // whether streaming actually engaged. Output is identical either way, so this
  // is the only externally visible sign of it.
  int64_t streamedLeftBatches_{0};
};
} // namespace facebook::velox::exec
