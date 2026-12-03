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
#include "velox/exec/MergeJoin.h"

#include <folly/container/F14Set.h>
#include <algorithm>

#include "velox/exec/MergeJoinStatNames.h"
#include "velox/exec/OperatorType.h"
#include "velox/exec/OperatorUtils.h"
#include "velox/exec/Task.h"
#include "velox/expression/FieldReference.h"
#include "velox/vector/FlatMapVector.h"

namespace facebook::velox::exec {

namespace {
// Copies the rows that delayFlatMapCopy() recorded into the columns of
// 'target', first making a column that is not a flat map yet into one that
// keeps its first 'numRows' rows. 'flatMapCopies' is indexed by target column.
void copyDelayedFlatMap(
    const RowVectorPtr& target,
    vector_size_t numRows,
    std::vector<FlatMapRowCopies>& flatMapCopies) {
  for (column_index_t channel = 0; channel < flatMapCopies.size(); ++channel) {
    if (flatMapCopies[channel].empty()) {
      continue;
    }
    auto& targetChild = target->childAt(channel);
    if (targetChild->encoding() != VectorEncoding::Simple::FLAT_MAP) {
      auto flatMap = std::make_shared<FlatMapVector>(
          targetChild->pool(),
          targetChild->type(),
          nullptr,
          targetChild->size(),
          BaseVector::create(
              targetChild->type()->asMap().keyType(), 0, targetChild->pool()),
          std::vector<VectorPtr>{},
          std::vector<BufferPtr>{});
      flatMap->copy(targetChild.get(), 0, 0, numRows);
      targetChild = std::move(flatMap);
    }
    for (const auto& [source, ranges] : flatMapCopies[channel]) {
      targetChild->copyRanges(source.get(), ranges);
    }
    flatMapCopies[channel].clear();
  }
}

// Records row 'sourceIndex' of the flat map 'source' in 'copies' for
// copyDelayedFlatMap() to copy into row 'targetIndex' of 'target'. Until then
// the row is null, or an empty map if 'target' is not a flat map yet.
void delayFlatMapCopy(
    const VectorPtr& source,
    vector_size_t sourceIndex,
    const VectorPtr& target,
    vector_size_t targetIndex,
    FlatMapRowCopies& copies) {
  if (source->isNullAt(sourceIndex)) {
    target->setNull(targetIndex, true);
    return;
  }
  target->setNull(targetIndex, false);
  if (target->encoding() == VectorEncoding::Simple::MAP) {
    target->asUnchecked<MapVector>()->setOffsetAndSize(targetIndex, 0, 0);
  }
  const auto& sourceMap = BaseVector::wrappedVectorShared(source);
  auto copy = copies.rbegin();
  while (copy != copies.rend() && copy->first != sourceMap) {
    ++copy;
  }
  auto& ranges = copy == copies.rend()
      ? copies.emplace_back(sourceMap, std::vector<BaseVector::CopyRange>{})
            .second
      : copy->second;
  const auto row = source->wrappedIndex(sourceIndex);
  if (!ranges.empty() &&
      ranges.back().sourceIndex + ranges.back().count == row &&
      ranges.back().targetIndex + ranges.back().count == targetIndex) {
    ++ranges.back().count;
  } else {
    ranges.push_back({row, targetIndex, 1});
  }
}

void copyRow(
    const RowVectorPtr& source,
    vector_size_t sourceIndex,
    const RowVectorPtr& target,
    vector_size_t targetIndex,
    const std::vector<IdentityProjection>& projections,
    std::vector<FlatMapRowCopies>& flatMapCopies) {
  for (const auto& projection : projections) {
    const auto& sourceChild = source->childAt(projection.inputChannel);
    const auto& targetChild = target->childAt(projection.outputChannel);
    if (sourceChild->wrappedVector()->encoding() ==
        VectorEncoding::Simple::FLAT_MAP) {
      delayFlatMapCopy(
          sourceChild,
          sourceIndex,
          targetChild,
          targetIndex,
          flatMapCopies[projection.outputChannel]);
      continue;
    }
    targetChild->copy(sourceChild.get(), targetIndex, sourceIndex, 1);
  }
}

bool isSemiFilterJoin(core::JoinType joinType) {
  return isLeftSemiFilterJoin(joinType) || isRightSemiFilterJoin(joinType);
}
} // namespace

MergeJoin::MergeJoin(
    int32_t operatorId,
    DriverCtx* driverCtx,
    const std::shared_ptr<const core::MergeJoinNode>& joinNode)
    : Operator(
          driverCtx,
          joinNode->outputType(),
          operatorId,
          joinNode->id(),
          OperatorType::kMergeJoin),
      preferredOutputBatchBytes_{
          driverCtx->queryConfig().preferredOutputBatchBytes()},
      preferredOutputBatchRows_{
          driverCtx->queryConfig().preferredOutputBatchRows()},
      dynamicOutputBatchSizeEnabled_{
          driverCtx->queryConfig().mergeJoinOutputBatchStartSize() != 0},
      streamLeftSideEnabled_{
          driverCtx->queryConfig().mergeJoinStreamLeftSide()},
      joinType_{joinNode->joinType()},
      numKeys_{joinNode->leftKeys().size()},
      rightNodeId_{joinNode->sources()[1]->id()},
      outputBatchSize_{
          dynamicOutputBatchSizeEnabled_
              ? driverCtx->queryConfig().mergeJoinOutputBatchStartSize()
              : preferredOutputBatchRows_},
      joinNode_(joinNode) {
  VELOX_USER_CHECK(
      core::MergeJoinNode::isSupported(joinType_),
      "The join type is not supported by merge join: {}",
      core::JoinTypeName::toName(joinType_));
}

void MergeJoin::initialize() {
  Operator::initialize();
  VELOX_CHECK_NOT_NULL(joinNode_);

  leftKeyChannels_.reserve(numKeys_);
  rightKeyChannels_.reserve(numKeys_);

  const auto& leftType = joinNode_->sources()[0]->outputType();
  for (const auto& key : joinNode_->leftKeys()) {
    leftKeyChannels_.push_back(leftType->getChildIdx(key->name()));
  }

  const auto& rightType = joinNode_->sources()[1]->outputType();
  for (const auto& key : joinNode_->rightKeys()) {
    rightKeyChannels_.push_back(rightType->getChildIdx(key->name()));
  }

  for (auto i = 0; i < leftType->size(); ++i) {
    const auto name = leftType->nameOf(i);
    const auto outIndex = outputType_->getChildIdxIfExists(name);
    if (outIndex.has_value()) {
      leftProjections_.emplace_back(i, outIndex.value());
    }
  }

  if (joinNode_->isRightSemiFilterJoin()) {
    VELOX_USER_CHECK(
        leftProjections_.empty(),
        "The left side projections should be empty for right semi join");
  }

  for (auto i = 0; i < rightType->size(); ++i) {
    const auto name = rightType->nameOf(i);
    const auto outIndex = outputType_->getChildIdxIfExists(name);
    if (outIndex.has_value()) {
      rightProjections_.emplace_back(i, outIndex.value());
    }
  }

  if (joinNode_->isLeftSemiFilterJoin()) {
    VELOX_USER_CHECK(
        rightProjections_.empty(),
        "The right side projections should be empty for left semi join");
  }

  if (joinNode_->filter()) {
    initializeFilter(joinNode_->filter(), leftType, rightType);

    if (joinNode_->isLeftJoin() || joinNode_->isAntiJoin() ||
        joinNode_->isRightJoin() || joinNode_->isFullJoin() ||
        isSemiFilterJoin(joinType_)) {
      joinTracker_ = JoinTracker(preferredOutputBatchRows_, pool());
    }
  } else if (joinNode_->isAntiJoin()) {
    // Anti join needs to track the left side rows that have no match on the
    // right.
    joinTracker_ = JoinTracker(preferredOutputBatchRows_, pool());
  }

  joinNode_.reset();
}

void MergeJoin::initializeFilter(
    const core::TypedExprPtr& filter,
    const RowTypePtr& leftType,
    const RowTypePtr& rightType) {
  std::vector<core::TypedExprPtr> filters = {filter};
  filter_ =
      std::make_unique<ExprSet>(std::move(filters), operatorCtx_->execCtx());

  column_index_t filterChannel = 0;
  std::vector<std::string> names;
  std::vector<TypePtr> types;
  const auto numFields = filter_->expr(0)->distinctFields().size();
  names.reserve(numFields);
  types.reserve(numFields);

  // This function is called in a loop for all columns used in a filter
  // expression. For each column, 'channel' specifies column index in the left
  // or right side of the join input, 'outputs' specifies the mapping from input
  // columns of that side of the join to the output of the join; 'filters'
  // specifies the mapping from input columns to the 'filterInput_' for columns
  // that are not projected to the output.
  //
  // This function checks whether the column is projected to the output and if
  // so adds an entry to 'filterInputToOutputChannel_'. Otherwise, adds an entry
  // to 'filters'.
  //
  // At the end of the loop, each column used in a filter appears either in:
  //
  //  - filterInputToOutputChannel_: in case the column is projected to the join
  //  output;
  //  - filterLeftInputs_: in case the column is not projected to the join
  //  output and it comes from the left side of the join;
  //  - filterRightInputs_: in case the column is not projected to the join
  //  output and it comes from the right side of the join.
  const auto addChannel = [&](column_index_t channel,
                              const std::vector<IdentityProjection>& outputs,
                              const RowTypePtr& inputType,
                              std::vector<IdentityProjection>& filters) {
    names.emplace_back(inputType->nameOf(channel));
    types.emplace_back(inputType->childAt(channel));

    for (const auto [inputChannel, outputChannel] : outputs) {
      if (inputChannel == channel) {
        filterInputToOutputChannel_.emplace(filterChannel++, outputChannel);
        return;
      }
    }
    filters.emplace_back(channel, filterChannel++);
  };

  for (const auto& field : filter_->expr(0)->distinctFields()) {
    const auto& name = field->field();
    auto channel = leftType->getChildIdxIfExists(name);
    if (channel.has_value()) {
      addChannel(
          channel.value(),
          leftProjections_,
          leftType,
          filterLeftInputProjections_);
      continue;
    }
    channel = rightType->getChildIdxIfExists(name);
    if (channel.has_value()) {
      addChannel(
          channel.value(),
          rightProjections_,
          rightType,
          filterRightInputProjections_);
      continue;
    }
    VELOX_FAIL(
        "Merge join filter field not found in either left or right input: {}",
        field->toString());
  }

  filterInputType_ = ROW(std::move(names), std::move(types));
}

BlockingReason MergeJoin::isBlocked(ContinueFuture* future) {
  if (rightSideInputFuture_.valid()) {
    *future = std::move(rightSideInputFuture_);
    return BlockingReason::kWaitForMergeJoinRightSide;
  }

  return BlockingReason::kNotBlocked;
}

bool MergeJoin::needsInput() const {
  return input_ == nullptr;
}

void MergeJoin::addInput(RowVectorPtr input) {
  VELOX_CHECK_NULL(input_);
  input_ = std::move(input);
  // TODO: support selective lazy loading both sides.
  loadColumns(input_, *operatorCtx_->execCtx());
  leftRowIndex_ = 0;
  if (joinTracker_) {
    joinTracker_->resetLastVector();
  }
}

// static
int32_t MergeJoin::compare(
    const std::vector<column_index_t>& leftKeys,
    const RowVectorPtr& leftBatch,
    vector_size_t leftIndex,
    const std::vector<column_index_t>& rightKeys,
    const RowVectorPtr& rightBatch,
    vector_size_t rightIndex) {
  for (auto i = 0; i < leftKeys.size(); ++i) {
    static const CompareFlags kCompareFlags = {
        .equalsOnly = true,
        .nullHandlingMode =
            CompareFlags::NullHandlingMode::kNullAsIndeterminate};
    const auto compare = leftBatch->childAt(leftKeys[i])
                             ->compare(
                                 rightBatch->childAt(rightKeys[i]).get(),
                                 leftIndex,
                                 rightIndex,
                                 kCompareFlags);

    if (!compare.has_value()) {
      // Under CompareFlags::NullHandlingMode::kNullAsIndeterminate,
      // std::nullopt is returned in three cases:
      //   1) Both the left key and the right key are null.
      //   2) The left key is null, and the right key is not null.
      //   3) The left key is not null, and the right key is null.
      //
      // However, the comparison result semantics differ:
      // - Cases (1) and (2): return -1, meaning input_ should catch up with
      // rightInput_.
      // - Case (3): return 1, indicating the left key is considered greater,
      //   so rightInput_ should catch up with input_ in the subsequent steps.
      return leftBatch->childAt(leftKeys[i])->isNullAt(leftIndex) ? -1 : 1;
    } else if (compare.value() != 0) {
      return compare.value();
    }
  }

  return 0;
}

bool MergeJoin::findEndOfMatch(
    const RowVectorPtr& input,
    const std::vector<column_index_t>& keys,
    uint64_t inputBatchId,
    Match& match) {
  if (match.complete) {
    return true;
  }

  const auto prevInput = match.inputs.back();
  const auto prevIndex = prevInput->size() - 1;
  const auto numInputRows = input->size();

  vector_size_t endRow = 0;
  while (endRow < numInputRows &&
         compare(keys, input, endRow, keys, prevInput, prevIndex) == 0) {
    ++endRow;
  }

  if (endRow == numInputRows) {
    match.inputs.push_back(input);
    match.inputBatchIds.push_back(inputBatchId);
    match.endRowIndex = endRow;
    return false;
  }

  if (endRow > 0) {
    // Match ends here, no need to pre-load lazies.
    match.inputs.push_back(input);
    match.inputBatchIds.push_back(inputBatchId);
    match.endRowIndex = endRow;
  }
  match.complete = true;
  return true;
}

inline void addNull(
    VectorPtr& target,
    vector_size_t index,
    const BufferPtr& indices,
    vector_size_t outputBatchSize,
    const VectorPtr& currentInput) {
  // When we call wrapInDictionary on the input projections, if they are
  // Constants, we will get back a resized ConstantVector rather than a
  // DictionaryVector.  This works great unless we want to add nulls due to join
  // misses. This branch handles converting the ConstantVector to a
  // DictionaryVector in this case. The assumption here is this check is cheap
  // and misses are rare so the cost of this check is outweighed by the benefits
  // of propagating ConstantVectors.
  if (target->isConstantEncoding()) {
    target = BaseVector::wrapInDictionary(
        allocateNulls(outputBatchSize, target->pool()),
        indices,
        outputBatchSize,
        BaseVector::wrapInConstant(currentInput->size(), 0, target));
  }

  target->setNull(index, true);
}

bool MergeJoin::tryAddOutputRowForLeftJoin() {
  VELOX_USER_CHECK(
      isLeftJoin(joinType_) || isAntiJoin(joinType_) || isFullJoin(joinType_));
  if (outputSize_ == outputBatchSize_) {
    return false;
  }

  rawLeftOutputIndices_[outputSize_] = leftRowIndex_++;
  if (rawRightRowIds_ != nullptr) {
    rawRightRowIds_[outputSize_] = 0;
    rawIsProvisionalRightRow_[outputSize_] = 0;
  }

  for (const auto& projection : rightProjections_) {
    auto& target = output_->childAt(projection.outputChannel);
    addNull(
        target,
        outputSize_,
        rightOutputIndices_,
        outputBatchSize_,
        currentRight_);
  }

  if (joinTracker_) {
    // Record left-side row with no match on the right side.
    joinTracker_->addMiss(outputSize_);
  }

  ++outputSize_;
  return true;
}

bool MergeJoin::tryAddOutputRowForRightJoin() {
  VELOX_CHECK(isRightJoin(joinType_) || isFullJoin(joinType_));
  if (outputSize_ == outputBatchSize_) {
    return false;
  }

  if (rawRightRowIds_ != nullptr) {
    rawRightRowIds_[outputSize_] = 0;
    rawIsProvisionalRightRow_[outputSize_] = 0;
  }

  if (!isRightFlattened_) {
    // All right side projections share the same dictionary indices
    // (rightIndices_).
    rawRightOutputIndices_[outputSize_] = rightRowIndex_++;
  } else {
    copyRow(
        rightInput_,
        rightRowIndex_++,
        output_,
        outputSize_,
        rightProjections_,
        outputFlatMapCopies_);
  }

  for (const auto& projection : leftProjections_) {
    auto& target = output_->childAt(projection.outputChannel);
    addNull(
        target,
        outputSize_,
        leftOutputIndices_,
        outputBatchSize_,
        currentLeft_);
  }

  if (joinTracker_) {
    // Record right-side row with no match on the left side.
    joinTracker_->addMiss(outputSize_);
  }

  ++outputSize_;
  return true;
}

void MergeJoin::flattenRightProjections() {
  auto& children = output_->children();

  for (const auto& projection : rightProjections_) {
    auto& currentVector = children[projection.outputChannel];
    auto newFlat = currentVector->wrappedVector()->encoding() ==
            VectorEncoding::Simple::FLAT_MAP
        ? std::make_shared<FlatMapVector>(
              operatorCtx_->pool(),
              currentVector->type(),
              nullptr,
              outputBatchSize_,
              BaseVector::create(
                  currentVector->type()->asMap().keyType(),
                  0,
                  operatorCtx_->pool()),
              std::vector<VectorPtr>{},
              std::vector<BufferPtr>{})
        : BaseVector::create(
              currentVector->type(), outputBatchSize_, operatorCtx_->pool());
    newFlat->copy(currentVector.get(), 0, 0, outputSize_);
    children[projection.outputChannel] = std::move(newFlat);
  }

  if (filterInput_ != nullptr) {
    for (const auto& [filterChannel, outputChannel] :
         filterInputToOutputChannel_) {
      filterInput_->childAt(filterChannel) = children[outputChannel];
    }
  }
  isRightFlattened_ = true;
}

uint64_t MergeJoin::rightRowId(
    uint64_t rightBatchId,
    vector_size_t rightRowIndex) const {
  return (rightBatchId << 32) | static_cast<uint32_t>(rightRowIndex);
}

bool MergeJoin::tryAddOutputRow(
    const RowVectorPtr& leftBatch,
    vector_size_t leftRow,
    const RowVectorPtr& rightBatch,
    vector_size_t rightRow,
    uint64_t rightBatchId) {
  if (outputSize_ == outputBatchSize_) {
    return false;
  }

  if (rawRightRowIds_ != nullptr) {
    rawRightRowIds_[outputSize_] = rightRowId(rightBatchId, rightRow);
    rawIsProvisionalRightRow_[outputSize_] = 0;
  }

  // All left side projections share the same dictionary indices (leftIndices_).
  rawLeftOutputIndices_[outputSize_] = leftRow;

  // The right side projections can be a dictionary, of flat in case they
  // crossed a buffer boundary. In the latter case, row values need to be
  // copied.
  if (!isRightFlattened_) {
    // All right side projections share the same dictionary indices
    // (rightIndices_).
    rawRightOutputIndices_[outputSize_] = rightRow;
  } else {
    copyRow(
        rightBatch,
        rightRow,
        output_,
        outputSize_,
        rightProjections_,
        outputFlatMapCopies_);
  }

  if (filter_) {
    copyRow(
        leftBatch,
        leftRow,
        filterInput_,
        outputSize_,
        filterLeftInputProjections_,
        filterFlatMapCopies_);
    copyRow(
        rightBatch,
        rightRow,
        filterInput_,
        outputSize_,
        filterRightInputProjections_,
        filterFlatMapCopies_);

    if (joinTracker_) {
      if (isRightJoin(joinType_) || isRightSemiFilterJoin(joinType_)) {
        // Record right-side row with a match on the left-side.
        joinTracker_->addMatch(rightBatch, rightRow, outputSize_);
      } else {
        // Record left-side row with a match on the right-side.
        joinTracker_->addMatch(leftBatch, leftRow, outputSize_);
      }
    }
  }

  // Anti join needs to track the left side rows that have no match on the
  // right.
  if (isAntiJoin(joinType_)) {
    VELOX_CHECK(joinTracker_.has_value());
    // Record left-side row with a match on the right-side.
    joinTracker_->addMatch(leftBatch, leftRow, outputSize_);
  }

  ++outputSize_;
  return true;
}

bool MergeJoin::prepareOutput(
    const RowVectorPtr& left,
    const RowVectorPtr& right) {
  // If there is already an allocated output_, check if we can use it.
  if (output_ != nullptr) {
    // If there is a new left, we can't continue using it as the old one is the
    // base for the current left dictionary.
    if (left != currentLeft_) {
      return true;
    }

    if (isRightJoin(joinType_) && right != currentRight_) {
      return true;
    }

    // If there is a new right, we need to flatten the dictionary.
    if (!isRightFlattened_ && right && currentRight_ != right) {
      flattenRightProjections();
    }
    return false;
  }

  // If output is nullptr, first allocate dictionary indices for the left and
  // right side projections.
  leftOutputIndices_ = allocateIndices(outputBatchSize_, pool());
  rawLeftOutputIndices_ = leftOutputIndices_->asMutable<vector_size_t>();

  rightOutputIndices_ = allocateIndices(outputBatchSize_, pool());
  rawRightOutputIndices_ = rightOutputIndices_->asMutable<vector_size_t>();

  // Output columns without an input batch are flat maps if their input ever
  // was one.
  flatMapOutputs_.resize(outputType_->size());
  auto createColumn = [&](column_index_t channel) {
    const auto& type = outputType_->childAt(channel);
    return flatMapOutputs_[channel]
        ? std::make_shared<FlatMapVector>(
              operatorCtx_->pool(),
              type,
              nullptr,
              outputBatchSize_,
              BaseVector::create(
                  type->asMap().keyType(), 0, operatorCtx_->pool()),
              std::vector<VectorPtr>{},
              std::vector<BufferPtr>{})
        : BaseVector::create(type, outputBatchSize_, operatorCtx_->pool());
  };

  // Create left side projection outputs.
  std::vector<VectorPtr> localColumns(outputType_->size());
  if (left == nullptr) {
    for (const auto& projection : leftProjections_) {
      localColumns[projection.outputChannel] =
          createColumn(projection.outputChannel);
    }
  } else {
    for (const auto& projection : leftProjections_) {
      const auto& child = left->childAt(projection.inputChannel);
      if (child->wrappedVector()->encoding() ==
          VectorEncoding::Simple::FLAT_MAP) {
        flatMapOutputs_[projection.outputChannel] = true;
      }
      localColumns[projection.outputChannel] = BaseVector::wrapInDictionary(
          {}, leftOutputIndices_, outputBatchSize_, child);
    }
  }
  currentLeft_ = left;

  // Create right side projection outputs.
  if (right == nullptr) {
    for (const auto& projection : rightProjections_) {
      localColumns[projection.outputChannel] =
          createColumn(projection.outputChannel);
    }
    isRightFlattened_ = true;
  } else {
    for (const auto& projection : rightProjections_) {
      const auto& child = right->childAt(projection.inputChannel);
      if (child->wrappedVector()->encoding() ==
          VectorEncoding::Simple::FLAT_MAP) {
        flatMapOutputs_[projection.outputChannel] = true;
      }
      localColumns[projection.outputChannel] = BaseVector::wrapInDictionary(
          {}, rightOutputIndices_, outputBatchSize_, child);
    }
    isRightFlattened_ = false;
  }
  currentRight_ = right;

  output_ = std::make_shared<RowVector>(
      operatorCtx_->pool(),
      outputType_,
      nullptr,
      outputBatchSize_,
      std::move(localColumns));
  outputSize_ = 0;
  outputFlatMapCopies_.assign(outputType_->size(), {});
  filterFlatMapCopies_.assign(
      filter_ != nullptr ? filterInputType_->size() : 0, {});

  if (isFullJoin(joinType_) && filter_) {
    rightRowIds_ = AlignedBuffer::allocate<uint64_t>(outputBatchSize_, pool());
    rawRightRowIds_ = rightRowIds_->asMutable<uint64_t>();
    isProvisionalRightRow_ =
        AlignedBuffer::allocate<uint8_t>(outputBatchSize_, pool());
    rawIsProvisionalRightRow_ = isProvisionalRightRow_->asMutable<uint8_t>();
  } else {
    rightRowIds_.reset();
    rawRightRowIds_ = nullptr;
    isProvisionalRightRow_.reset();
    rawIsProvisionalRightRow_ = nullptr;
  }

  if (filterInput_ != nullptr) {
    for (auto i = 0; i < filterInputType_->size(); ++i) {
      auto& child = filterInput_->childAt(i);
      // If 'child' is also projected to output, make 'child' to use the same
      // shared pointer to the output column.
      if (filterInputToOutputChannel_.find(i) !=
          filterInputToOutputChannel_.end()) {
        child = output_->childAt(filterInputToOutputChannel_[i]);
        continue;
      }

      // When filterInput_ contains array or map columns that are not
      // projected to output, their child vectors(elements, keys and values)
      // keep growing after each call to 'copyRow'. Call prepareForReuse() to
      // reset non-reusable buffers and updates child vectors for reusing.
      if (child->typeKind() == TypeKind::ARRAY) {
        child->as<ArrayVector>()->prepareForReuse();
      } else if (child->encoding() == VectorEncoding::Simple::FLAT_MAP) {
        child->as<FlatMapVector>()->prepareForReuse();
      } else if (child->typeKind() == TypeKind::MAP) {
        child->as<MapVector>()->prepareForReuse();
      }
    }
  }

  if (filter_ != nullptr && filterInput_ == nullptr) {
    std::vector<VectorPtr> inputs(filterInputType_->size());
    for (auto i = 0; i < filterInputType_->size(); ++i) {
      if (filterInputToOutputChannel_.find(i) !=
          filterInputToOutputChannel_.end()) {
        inputs[i] = output_->childAt(filterInputToOutputChannel_[i]);
      } else {
        inputs[i] = BaseVector::create(
            filterInputType_->childAt(i),
            preferredOutputBatchRows_,
            operatorCtx_->pool());
      }
    }

    filterInput_ = std::make_shared<RowVector>(
        operatorCtx_->pool(),
        filterInputType_,
        nullptr,
        preferredOutputBatchRows_,
        std::move(inputs));
  }
  return false;
}

bool MergeJoin::addToOutput() {
  if (isRightJoin(joinType_) || isRightSemiFilterJoin(joinType_)) {
    return addToOutputForRightJoin();
  } else {
    return addToOutputForLeftJoin();
  }
}

template <bool IsLeftJoin>
bool MergeJoin::addToOutputImpl() {
  if constexpr (IsLeftJoin) {
    if (isFullJoin(joinType_) && filter_ &&
        provisionalRightOutputCursor_.has_value()) {
      if (appendProvisionalRightRows()) {
        return true;
      }
      matchedRightRowIds_.clear();
      leftMatch_.reset();
      resetRightMatch();
      return outputSize_ == outputBatchSize_;
    }
  }

  // For left join: outerMatch=left, innerMatch=right
  // For right join: outerMatch=right, innerMatch=left
  auto& outerMatch = IsLeftJoin ? leftMatch_ : rightMatch_;
  auto& innerMatch = IsLeftJoin ? rightMatch_ : leftMatch_;

  size_t outerFirstBatch;
  vector_size_t outerStartRowIndex;
  if (outerMatch->cursor) {
    outerFirstBatch = outerMatch->cursor->batchIndex;
    outerStartRowIndex = outerMatch->cursor->rowIndex;
  } else {
    outerFirstBatch = 0;
    outerStartRowIndex = outerMatch->startRowIndex;
  }

  const size_t numOuterBatches = outerMatch->inputs.size();
  for (size_t outerBatchIndex = outerFirstBatch;
       outerBatchIndex < numOuterBatches;
       ++outerBatchIndex) {
    const auto& outerBatch = outerMatch->inputs[outerBatchIndex];
    const auto outerStartRow =
        outerBatchIndex == outerFirstBatch ? outerStartRowIndex : 0;
    const auto outerEndRow = outerBatchIndex == numOuterBatches - 1
        ? outerMatch->endRowIndex
        : outerBatch->size();

    for (auto outerRow = outerStartRow; outerRow < outerEndRow; ++outerRow) {
      const bool outerFirstRow =
          outerBatchIndex == outerFirstBatch && outerRow == outerStartRow;
      const auto innerFirstBatch = (outerFirstRow && innerMatch->cursor)
          ? innerMatch->cursor->batchIndex
          : 0;

      const auto innerStartRowIndex = (outerFirstRow && innerMatch->cursor)
          ? innerMatch->cursor->rowIndex
          : innerMatch->startRowIndex;

      const auto numInnerBatches = innerMatch->inputs.size();
      // TODO: Since semi joins only require determining if there is at least
      // one match on the other side, we could explore specialized algorithms
      // or data structures that short-circuit the join process once a match
      // is found.
      // Handle semi-filter join optimization
      const bool isSemiFilter = IsLeftJoin
          ? (isLeftSemiFilterJoin(joinType_) && !filter_)
          : (isRightSemiFilterJoin(joinType_) && !filter_);

      for (size_t innerBatchIndex = isSemiFilter ? numInnerBatches - 1
                                                 : innerFirstBatch;
           innerBatchIndex < numInnerBatches;
           ++innerBatchIndex) {
        const auto& innerBatch = innerMatch->inputs[innerBatchIndex];
        auto innerStartRow =
            innerBatchIndex == innerFirstBatch ? innerStartRowIndex : 0;
        const auto innerEndRow = innerBatchIndex == numInnerBatches - 1
            ? innerMatch->endRowIndex
            : innerBatch->size();

        if (isSemiFilter) {
          innerStartRow = innerEndRow - 1;
        }

        // Determine the correct order for prepareOutput and tryAddOutputRow
        const auto& leftBatch = IsLeftJoin ? outerBatch : innerBatch;
        const auto& rightBatch = IsLeftJoin ? innerBatch : outerBatch;

        if (prepareOutput(leftBatch, rightBatch)) {
          output_->resize(outputSize_);
          outerMatch->setCursor(outerBatchIndex, outerRow);
          innerMatch->setCursor(innerBatchIndex, innerStartRow);
          return true;
        }

        if (IsLeftJoin) {
          VELOX_CHECK_LT(innerBatchIndex, innerMatch->inputBatchIds.size());
          for (auto innerRow = innerStartRow; innerRow < innerEndRow;
               ++innerRow) {
            if (!tryAddOutputRow(
                    leftBatch,
                    outerRow,
                    rightBatch,
                    innerRow,
                    innerMatch->inputBatchIds[innerBatchIndex])) {
              outerMatch->setCursor(outerBatchIndex, outerRow);
              innerMatch->setCursor(innerBatchIndex, innerRow);
              return true;
            }
          }
        } else {
          for (auto innerRow = innerStartRow; innerRow < innerEndRow;
               ++innerRow) {
            if (!tryAddOutputRow(
                    leftBatch,
                    innerRow,
                    rightBatch,
                    outerRow,
                    0 /* rightBatchId */)) {
              outerMatch->setCursor(outerBatchIndex, outerRow);
              innerMatch->setCursor(innerBatchIndex, innerRow);
              return true;
            }
          }
        }
      }
    }
  }

  if constexpr (IsLeftJoin) {
    if (isFullJoin(joinType_) && filter_) {
      if (appendProvisionalRightRows()) {
        return true;
      }
      matchedRightRowIds_.clear();
    }

    if (!leftMatch_->complete && canStreamLeftSide()) {
      // Every left row buffered so far has been emitted, but the group runs on
      // into batches not read yet. Drop what was consumed and keep the right
      // group, which the rest of the left rows still join against. The cursors
      // are normally discarded along with the matches by the reset below; here
      // the matches survive, so retire them by hand.
      leftMatch_->cursor.reset();
      rightMatch_->cursor.reset();
      releaseConsumedLeftMatchInputs();
      // outputSize_ is only reset when a new output_ is allocated, so it still
      // holds the count of a batch already handed off. Without output_ there is
      // nothing to report as full. doGetOutput() stops on the open group rather
      // than continuing into the single-side paths.
      return output_ != nullptr && outputSize_ == outputBatchSize_;
    }
  }

  leftMatch_.reset();
  resetRightMatch();
  return outputSize_ == outputBatchSize_;
}

void MergeJoin::appendProvisionalRightRow(
    const RowVectorPtr& rightBatch,
    vector_size_t rightRowIndex,
    uint64_t rightRowId) {
  if (!isRightFlattened_) {
    rawRightOutputIndices_[outputSize_] = rightRowIndex;
  } else {
    copyRow(
        rightBatch,
        rightRowIndex,
        output_,
        outputSize_,
        rightProjections_,
        outputFlatMapCopies_);
  }

  rawLeftOutputIndices_[outputSize_] = 0;
  for (const auto& projection : leftProjections_) {
    auto& target = output_->childAt(projection.outputChannel);
    addNull(
        target,
        outputSize_,
        leftOutputIndices_,
        outputBatchSize_,
        currentLeft_);
  }

  if (joinTracker_) {
    joinTracker_->addMiss(outputSize_);
  }

  VELOX_CHECK_NOT_NULL(rawRightRowIds_);
  rawRightRowIds_[outputSize_] = rightRowId;
  rawIsProvisionalRightRow_[outputSize_] = 1;

  ++outputSize_;
}

bool MergeJoin::appendProvisionalRightRows() {
  VELOX_CHECK(isFullJoin(joinType_));
  VELOX_CHECK_NOT_NULL(filter_);
  VELOX_CHECK(rightMatch_);
  VELOX_CHECK_NOT_NULL(currentLeft_);

  const size_t numRightBatches = rightMatch_->inputs.size();
  VELOX_CHECK_GT(numRightBatches, 0);
  VELOX_CHECK_EQ(numRightBatches, rightMatch_->inputBatchIds.size());

  size_t rightBatchIndex = provisionalRightOutputCursor_.has_value()
      ? provisionalRightOutputCursor_->rightBatchIndex
      : 0;
  vector_size_t rightRowIndex = provisionalRightOutputCursor_.has_value()
      ? provisionalRightOutputCursor_->rightRowIndex
      : rightMatch_->startRowIndex;

  for (; rightBatchIndex < numRightBatches; ++rightBatchIndex) {
    const auto& rightBatch = rightMatch_->inputs[rightBatchIndex];
    const auto batchStartRow =
        (rightBatchIndex == 0) ? rightMatch_->startRowIndex : 0;
    const auto batchEndRow = (rightBatchIndex == numRightBatches - 1)
        ? rightMatch_->endRowIndex
        : rightBatch->size();

    for (auto row = std::max(batchStartRow, rightRowIndex); row < batchEndRow;
         ++row) {
      const uint64_t rightRowIdValue =
          rightRowId(rightMatch_->inputBatchIds[rightBatchIndex], row);
      if (!matchedRightRowIds_.empty() &&
          matchedRightRowIds_.contains(rightRowIdValue)) {
        continue;
      }

      if (prepareOutput(currentLeft_, rightBatch)) {
        output_->resize(outputSize_);
        provisionalRightOutputCursor_ =
            ProvisionalRightOutputCursor{rightBatchIndex, row};
        return true;
      }

      if (outputSize_ == outputBatchSize_) {
        provisionalRightOutputCursor_ =
            ProvisionalRightOutputCursor{rightBatchIndex, row};
        return true;
      }
      appendProvisionalRightRow(rightBatch, row, rightRowIdValue);
    }

    rightRowIndex = 0;
  }

  provisionalRightOutputCursor_.reset();
  return false;
}

bool MergeJoin::addToOutputForLeftJoin() {
  return addToOutputImpl<true>();
}

bool MergeJoin::addToOutputForRightJoin() {
  return addToOutputImpl<false>();
}

namespace {
vector_size_t firstNonNull(
    const RowVectorPtr& rowVector,
    const std::vector<column_index_t>& keys,
    vector_size_t start = 0) {
  for (auto row = start; row < rowVector->size(); ++row) {
    bool hasNull = false;
    for (auto key : keys) {
      if (rowVector->childAt(key)->isNullAt(row)) {
        hasNull = true;
        break;
      }
    }
    if (!hasNull) {
      return row;
    }
  }
  return rowVector->size();
}
} // namespace

RowVectorPtr MergeJoin::filterOutputForAntiJoin(const RowVectorPtr& output) {
  const auto numRows = output->size();
  const auto& filterRows = joinTracker_->matchingRows(numRows);
  const auto numPassed = numRows - filterRows.countSelected();
  if (numPassed == 0) {
    return nullptr;
  }
  if (numPassed == numRows) {
    // All rows passed.
    return output;
  }

  BufferPtr indices = allocateIndices(numPassed, pool());
  auto* rawIndices = indices->asMutable<vector_size_t>();
  size_t index{0};
  for (auto i = 0; i < numRows; ++i) {
    if (!filterRows.isValid(i)) {
      rawIndices[index++] = i;
    }
  }
  VELOX_CHECK_EQ(index, numPassed);

  // Some, but not all rows passed.
  return wrap(numPassed, indices, output);
}

RowVectorPtr MergeJoin::getOutput() {
  // Make sure to have is-blocked or needs-input as true if returning null
  // output. Otherwise, Driver assumes the operator is finished.

  // Use Operator::noMoreInput() as a no-more-input-on-the-left indicator and
  // a noMoreRightInput_ flag as no-more-input-on-the-right indicator.

  // TODO Finish early if ran out of data on either side of the join.
  for (;;) {
    auto output = doGetOutput();
    if (output != nullptr && output->size() > 0) {
      flushDelayedFlatMapCopies(output, output->size());

      // Update the batch size based on the output before filtering.
      updateOutputBatchSize(output);

      if (filter_) {
        output = applyFilter(output);
        if (output != nullptr) {
          for (const auto [channel, _] : filterInputToOutputChannel_) {
            filterInput_->childAt(channel).reset();
          }
          return output;
        }
        // No rows survived the filter. Get more rows.
        continue;
      }

      if (!isAntiJoin(joinType_)) {
        return output;
      }

      output = filterOutputForAntiJoin(output);
      if (output != nullptr && output->size() > 0) {
        return output;
      }
      // No rows survived the filter for anti join. Get more rows.
      continue;
    }

    if (processDrain()) {
      return nullptr;
    }

    // Check if we need to get more data from the right side.
    if (needsInputFromRightSide()) {
      if (!getNextFromRightSide()) {
        return nullptr;
      }
      continue;
    }

    return nullptr;
  }
  VELOX_UNREACHABLE();
}

bool MergeJoin::processDrain() {
  if (rightHasDrained_ && leftHasDrained_) {
    finishDrain();
    return true;
  }

  if (leftHasDrained_ && !input_) {
    if (isInnerJoin(joinType_) && (!rightMatch_ || rightMatch_->complete)) {
      operatorCtx_->task()->dropInput(rightNodeId_);
    }
    if (isLeftJoin(joinType_) || isAntiJoin(joinType_)) {
      operatorCtx_->task()->dropInput(rightNodeId_);
    }
  }

  if (rightHasDrained_ && !rightInput_) {
    if (isInnerJoin(joinType_) && (!leftMatch_ || leftMatch_->complete)) {
      operatorCtx_->task()->dropInput(this);
    }
    if (isRightJoin(joinType_)) {
      operatorCtx_->task()->dropInput(this);
    }
  }
  return false;
}

bool MergeJoin::needsInputFromRightSide() const {
  return !rightHasNoInput() && !rightSideInputFuture_.valid() && !rightInput_;
}

bool MergeJoin::getNextFromRightSide() {
  VELOX_CHECK(needsInputFromRightSide());
  if (rightSource_ == nullptr) {
    rightSource_ = operatorCtx_->task()->getMergeJoinSource(
        operatorCtx_->driverCtx()->splitGroupId, planNodeId());
  }

  while (!rightHasNoInput() && !rightInput_) {
    const auto blockingReason = rightSource_->next(
        &rightSideInputFuture_, &rightInput_, rightHasDrained_);
    if (blockingReason != BlockingReason::kNotBlocked) {
      VELOX_CHECK(!rightHasDrained_);
      return false;
    }

    if (rightInput_) {
      currentRightInputBatchId_ = nextRightInputBatchId_++;
      if (isFullJoin(joinType_) || isRightJoin(joinType_)) {
        rightRowIndex_ = 0;
      } else {
        rightRowIndex_ = firstNonNull(rightInput_, rightKeyChannels_);
        if (rightBatchFinished()) {
          // Ran out of rows on the right side.
          clearRightInput();
        }
      }
    } else if (!rightHasDrained_) {
      noMoreRightInput_ = true;
    }
  }
  return true;
}

RowVectorPtr MergeJoin::handleRightSideNullRows() {
  if (!isRightJoin(joinType_) && !isFullJoin(joinType_)) {
    return nullptr;
  }
  const auto rightFirstNonNullIndex =
      firstNonNull(rightInput_, rightKeyChannels_, rightRowIndex_);
  if (rightFirstNonNullIndex <= rightRowIndex_) {
    return nullptr;
  }
  if (prepareOutput(nullptr, rightInput_)) {
    output_->resize(outputSize_);
    return std::move(output_);
  }
  for (int row = rightRowIndex_; row < rightFirstNonNullIndex; ++row) {
    if (!tryAddOutputRowForRightJoin()) {
      output_->resize(outputSize_);
      return std::move(output_);
    }
  }
  VELOX_CHECK_EQ(rightRowIndex_, rightFirstNonNullIndex);
  if (rightBatchFinished()) {
    // Ran out of rows on the right side.
    clearRightInput();
  }
  return nullptr;
}

RowVectorPtr MergeJoin::doGetOutput() {
  // Check if we ran out of space in the output vector in the middle of the
  // match.
  if (leftMatch_ && leftMatch_->cursor) {
    VELOX_CHECK(rightMatch_ && rightMatch_->cursor);
    // When streaming the left side the output batch can fill part-way through
    // a group whose remaining left rows have not been read yet.
    VELOX_CHECK(leftMatch_->complete || canStreamLeftSide());
    VELOX_CHECK(rightMatch_->complete);

    // Not all rows from the last match fit in the output. Continue producing
    // results from the current match.
    if (addToOutput()) {
      return std::move(output_);
    }
  }

  // There is no output-in-progress match, but there could be incomplete
  // match.
  if (leftMatch_) {
    VELOX_CHECK(rightMatch_);
    if (!advanceMatch()) {
      // When streaming the left side the group is emitted in installments, so
      // an incomplete left match with a complete right one still has output to
      // produce. Anything else needs more input first.
      if (!canStreamLeftSide() || !rightMatch_->complete ||
          leftMatch_->complete) {
        return nullptr;
      }
    } else {
      VELOX_CHECK(leftMatch_->complete);
      VELOX_CHECK(rightMatch_->complete);
    }
  }

  // There is no output-in-progress match, but there can be a complete match
  // ready for output.
  if (leftMatch_) {
    VELOX_CHECK(leftMatch_->complete || canStreamLeftSide());
    VELOX_CHECK(rightMatch_ && rightMatch_->complete);

    if (addToOutput()) {
      return std::move(output_);
    }

    // Only a streamed group survives addToOutput(); the buffered path resets
    // both matches. It still has left rows that have not been read, so the
    // single-side paths below must not run: leftHasNoInput() is noMoreInput_
    // rather than an empty input_, so the inner join branch would reach
    // clearLeftInput() and drop a batch this group still needs.
    if (leftMatch_) {
      return nullptr;
    }
  }

  if (!input_ || !rightInput_) {
    return handleSingleSideOutput();
  }

  auto output = handleRightSideNullRows();
  if (output != nullptr || rightInput_ == nullptr) {
    return output;
  }
  VELOX_CHECK_NOT_NULL(rightInput_);

  // Look for a new match starting with index_ row on the left and rightIndex_
  // row on the right.
  auto compareResult = compare();
  for (;;) {
    // Catch up input_ with rightInput_.
    while (compareResult < 0) {
      if (isLeftJoin(joinType_) || isAntiJoin(joinType_) ||
          isFullJoin(joinType_)) {
        // If output_ is currently wrapping a different buffer, return it
        // first.
        if (prepareOutput(input_, nullptr)) {
          output_->resize(outputSize_);
          return std::move(output_);
        }

        if (!tryAddOutputRowForLeftJoin()) {
          return std::move(output_);
        }
      } else {
        leftRowIndex_ =
            firstNonNull(input_, leftKeyChannels_, leftRowIndex_ + 1);
      }

      if (leftBatchFinished()) {
        clearLeftInput();
        return produceOutput();
      }
      compareResult = compare();
    }

    // Catch up rightInput_ with input_.
    while (compareResult > 0) {
      if (isRightJoin(joinType_) || isFullJoin(joinType_)) {
        // If output_ is currently wrapping a different buffer, return it
        // first.
        if (prepareOutput(nullptr, rightInput_)) {
          output_->resize(outputSize_);
          return std::move(output_);
        }
        if (!tryAddOutputRowForRightJoin()) {
          return std::move(output_);
        }
      } else {
        rightRowIndex_ =
            firstNonNull(rightInput_, rightKeyChannels_, rightRowIndex_ + 1);
      }

      if (rightBatchFinished()) {
        clearRightInput();
        return nullptr;
      }
      compareResult = compare();
    }

    if (compareResult == 0) {
      // Found a match. Identify all rows on the left and right that have the
      // matching keys.
      vector_size_t leftEndRow = leftRowIndex_ + 1;
      while (leftEndRow < input_->size() && compareLeft(leftEndRow) == 0) {
        ++leftEndRow;
      }
      leftMatch_ = Match{
          {input_},
          {0},
          leftRowIndex_,
          leftEndRow,
          leftEndRow < input_->size(),
          std::nullopt};

      vector_size_t rightEndRow = rightRowIndex_ + 1;
      while (rightEndRow < rightInput_->size() &&
             compareRight(rightEndRow) == 0) {
        ++rightEndRow;
      }

      rightMatch_ = Match{
          {rightInput_},
          {currentRightInputBatchId_},
          rightRowIndex_,
          rightEndRow,
          rightEndRow < rightInput_->size(),
          std::nullopt};

      if (isFullJoin(joinType_) && filter_) {
        matchedRightRowIds_.clear();
        provisionalRightOutputCursor_.reset();
      }

      // Track matched rows for this key match.
      matchedLeftRows_ += leftEndRow - leftMatch_->startRowIndex;
      matchedRightRows_ += rightEndRow - rightMatch_->startRowIndex;

      if (!leftMatch_->complete || !rightMatch_->complete) {
        if (!leftMatch_->complete) {
          // Need to continue looking for the end of match.
          clearLeftInput();
        }

        if (!rightMatch_->complete) {
          // Need to continue looking for the end of match.
          clearRightInput();
        }
        return nullptr;
      }

      leftRowIndex_ = leftEndRow;
      if (isFullJoin(joinType_) || isRightJoin(joinType_)) {
        rightRowIndex_ = rightEndRow;
      } else {
        rightRowIndex_ =
            firstNonNull(rightInput_, rightKeyChannels_, rightEndRow);
      }

      if (rightBatchFinished()) {
        // Ran out of rows on the right side.
        clearRightInput();
      }

      if (addToOutput()) {
        return std::move(output_);
      }

      if (!rightInput_) {
        return nullptr;
      }

      compareResult = compare();
    }
  }

  VELOX_UNREACHABLE();
}

RowVectorPtr MergeJoin::handleSingleSideOutput() {
  VELOX_CHECK(!input_ || !rightInput_);

  if (isLeftJoin(joinType_) || isAntiJoin(joinType_)) {
    if (input_ && rightHasNoInput()) {
      // If output_ is currently wrapping a different buffer, return it
      // first.
      if (prepareOutput(input_, nullptr)) {
        output_->resize(outputSize_);
        return std::move(output_);
      }
      while (true) {
        if (!tryAddOutputRowForLeftJoin()) {
          return std::move(output_);
        }

        if (leftBatchFinished()) {
          clearLeftInput();
          return produceOutput();
        }
      }
      VELOX_UNREACHABLE();
    }

    if (leftHasNoInput()) {
      if (output_ != nullptr) {
        output_->resize(outputSize_);
        return std::move(output_);
      }
      if (input_ == nullptr) {
        clearRightInput();
      }
    }
  } else if (isRightJoin(joinType_)) {
    if (rightInput_ && leftHasNoInput()) {
      // If output_ is currently wrapping a different buffer, return it
      // first.
      if (prepareOutput(nullptr, rightInput_)) {
        output_->resize(outputSize_);
        return std::move(output_);
      }

      while (true) {
        if (!tryAddOutputRowForRightJoin()) {
          return std::move(output_);
        }

        if (rightBatchFinished()) {
          // Ran out of rows on the right side.
          clearRightInput();
          return nullptr;
        }
      }
      VELOX_UNREACHABLE();
    }

    if (rightHasNoInput()) {
      if (output_ != nullptr) {
        output_->resize(outputSize_);
        return std::move(output_);
      }
      if (rightInput_ == nullptr) {
        clearLeftInput();
      }
    }
  } else if (isFullJoin(joinType_)) {
    if (input_ && rightHasNoInput()) {
      // If output_ is currently wrapping a different buffer, return it
      // first.
      if (prepareOutput(input_, nullptr)) {
        output_->resize(outputSize_);
        return std::move(output_);
      }

      while (true) {
        if (!tryAddOutputRowForLeftJoin()) {
          return std::move(output_);
        }

        if (leftBatchFinished()) {
          clearLeftInput();
          return produceOutput();
        }
      }
      VELOX_UNREACHABLE();
    }

    if (leftHasNoInput() && output_) {
      output_->resize(outputSize_);
      return std::move(output_);
    }

    if (rightInput_ && leftHasNoInput()) {
      // If output_ is currently wrapping a different buffer, return it
      // first.
      if (prepareOutput(nullptr, rightInput_)) {
        output_->resize(outputSize_);
        return std::move(output_);
      }

      while (true) {
        if (!tryAddOutputRowForRightJoin()) {
          return std::move(output_);
        }

        if (rightBatchFinished()) {
          // Ran out of rows on the right side.
          clearRightInput();
          return nullptr;
        }
      }
      VELOX_UNREACHABLE();
    }

    if (rightHasNoInput() && output_) {
      output_->resize(outputSize_);
      return std::move(output_);
    }
  } else {
    if (leftHasNoInput() || rightHasNoInput()) {
      if (output_) {
        output_->resize(outputSize_);
        return std::move(output_);
      }
      clearLeftInput();
      clearRightInput();
    }
  }
  return nullptr;
}

bool MergeJoin::canStreamLeftSide() const {
  return streamLeftSideEnabled_ &&
      (isInnerJoin(joinType_) || (filter_ == nullptr && isLeftJoin(joinType_)));
}

void MergeJoin::releaseConsumedLeftMatchInputs() {
  auto& inputs = leftMatch_->inputs;
  // The anchor plus the one batch appended since. This bound is what streaming
  // buys; nothing else here would notice if it were lost.
  VELOX_CHECK_LE(inputs.size(), 2);
  // An open group ran to the end of its last batch: both findEndOfMatch() and
  // the Match constructor leave endRowIndex at the batch size when they report
  // incomplete, which is what makes the assignment below land past the retained
  // batch rather than inside it.
  VELOX_CHECK_EQ(leftMatch_->endRowIndex, inputs.back()->size());
  if (inputs.size() > 1) {
    inputs.erase(inputs.begin(), inputs.end() - 1);
    auto& batchIds = leftMatch_->inputBatchIds;
    batchIds.erase(batchIds.begin(), batchIds.end() - 1);
    ++streamedLeftBatches_;
  }
  // The retained batch is consumed whether or not earlier ones were dropped.
  leftMatch_->startRowIndex = leftMatch_->endRowIndex;
}

bool MergeJoin::advanceMatch() {
  VELOX_CHECK(leftMatch_);
  VELOX_CHECK(rightMatch_);

  if (canStreamLeftSide()) {
    // Right first: streaming the left replays the right group for every left
    // row, so it has to be whole before any output is produced. The buffered
    // order below advances the right only once the left is complete.
    return advanceRightMatch() && advanceLeftMatch();
  }
  return advanceLeftMatch() && advanceRightMatch();
}

// Template implementation for advancing left or right match completion.
// Consolidates logic for finding the end of incomplete matches.
template <bool IsLeft>
bool MergeJoin::advanceMatchImpl() {
  auto& match = IsLeft ? leftMatch_ : rightMatch_;
  auto& input = IsLeft ? input_ : rightInput_;
  auto& keyChannels = IsLeft ? leftKeyChannels_ : rightKeyChannels_;
  auto& rowIndex = IsLeft ? leftRowIndex_ : rightRowIndex_;

  VELOX_CHECK(match);

  if (input) {
    // Look for continuation of a match.
    if (!findEndOfMatch(
            input,
            keyChannels,
            IsLeft ? 0 : currentRightInputBatchId_,
            match.value())) {
      VELOX_CHECK(!match->complete);
      // Continue looking for the end of the match.
      if constexpr (IsLeft) {
        clearLeftInput();
      } else {
        clearRightInput();
      }
      return false;
    }
    VELOX_CHECK(match->complete);

    if (match->inputs.back() == input) {
      if (IsLeft || isFullJoin(joinType_) || isRightJoin(joinType_)) {
        rowIndex = match->endRowIndex;
      } else {
        rowIndex = firstNonNull(input, keyChannels, match->endRowIndex);
        if (rowIndex == input->size()) {
          if constexpr (IsLeft) {
            clearLeftInput();
          } else {
            clearRightInput();
          }
        }
      }
    }
    return true;
  }

  if constexpr (IsLeft) {
    if (leftHasNoInput()) {
      match->complete = true;
      return true;
    }
  } else {
    if (rightHasNoInput()) {
      match->complete = true;
      return true;
    }
  }

  // Need more input.
  return false;
}

// Delegates to the template implementation for left match advancement.
bool MergeJoin::advanceLeftMatch() {
  return advanceMatchImpl<true>();
}

// Delegates to the template implementation for right match advancement.
bool MergeJoin::advanceRightMatch() {
  return advanceMatchImpl<false>();
}

void MergeJoin::clearLeftInput() {
  input_ = nullptr;
}

void MergeJoin::clearRightInput() {
  if (rightInput_ != nullptr &&
      (!rightMatch_ ||
       std::find(
           rightMatch_->inputs.begin(),
           rightMatch_->inputs.end(),
           rightInput_) == rightMatch_->inputs.end())) {
    flushDelayedFlatMapCopies(output_, outputSize_);
  }
  rightInput_ = nullptr;
  currentRightInputBatchId_ = 0;
}

void MergeJoin::resetRightMatch() {
  if (rightMatch_ &&
      std::any_of(
          rightMatch_->inputs.begin(),
          rightMatch_->inputs.end(),
          [&](const auto& input) { return input != rightInput_; })) {
    flushDelayedFlatMapCopies(output_, outputSize_);
  }
  rightMatch_.reset();
}

void MergeJoin::flushDelayedFlatMapCopies(
    const RowVectorPtr& output,
    vector_size_t numRows) {
  if (output == nullptr) {
    return;
  }
  copyDelayedFlatMap(output, numRows, outputFlatMapCopies_);
  if (filterInput_ != nullptr) {
    for (const auto& [filterChannel, outputChannel] :
         filterInputToOutputChannel_) {
      filterInput_->childAt(filterChannel) = output->childAt(outputChannel);
    }
    copyDelayedFlatMap(filterInput_, numRows, filterFlatMapCopies_);
  }
}

void MergeJoin::updateOutputBatchSize(const RowVectorPtr& output) {
  if (!dynamicOutputBatchSizeEnabled_) {
    return;
  }

  VELOX_CHECK_NOT_NULL(output);

  const auto outputSize = output->size();
  VELOX_CHECK_GT(outputSize, 0);

  // Calculate average row size from the current output batch.
  const auto avgRowSize = output->estimateFlatSize() / outputSize;

  if (avgRowSize == 0) {
    // Avoid division by zero; keep current batch size.
    return;
  }

  outputBatchSize_ = std::min(
      static_cast<uint64_t>(preferredOutputBatchBytes_ / avgRowSize),
      static_cast<uint64_t>(preferredOutputBatchRows_));

  // Ensure we have at least 1 row.
  if (outputBatchSize_ == 0) {
    outputBatchSize_ = 1;
  }
}

RowVectorPtr MergeJoin::applyFilter(const RowVectorPtr& output) {
  const auto numRows = output->size();

  BufferPtr indices = allocateIndices(numRows, pool());
  auto* rawIndices = indices->asMutable<vector_size_t>();
  vector_size_t numPassed = 0;

  if (joinTracker_) {
    const auto& filterRows = joinTracker_->matchingRows(numRows);

    if (!filterRows.hasSelections()) {
      if (isFullJoin(joinType_) && filter_ &&
          rawIsProvisionalRightRow_ != nullptr &&
          !matchedRightRowIds_.empty()) {
        for (auto i = 0; i < numRows; ++i) {
          if (rawIsProvisionalRightRow_[i] == 1 &&
              matchedRightRowIds_.contains(rawRightRowIds_[i])) {
            continue;
          }
          rawIndices[numPassed++] = i;
        }

        if (numPassed == 0) {
          return nullptr;
        }
        if (numPassed == numRows) {
          return output;
        }
        return wrap(numPassed, indices, output);
      }

      return output;
    }

    if (isFullJoin(joinType_) && filter_) {
      VELOX_CHECK_NOT_NULL(rawRightRowIds_);
      VELOX_CHECK_NOT_NULL(rawIsProvisionalRightRow_);
    }

    evaluateFilter(filterRows);

    // If all matches for a given left-side row fail the filter, add a row to
    // the output with nulls for the right-side columns.
    const auto onMiss = [&](auto row) {
      if (isSemiFilterJoin(joinType_)) {
        return;
      }
      rawIndices[numPassed++] = row;

      if (!isRightJoin(joinType_)) {
        for (auto& projection : rightProjections_) {
          auto& target = output->childAt(projection.outputChannel);
          if (target->isConstantEncoding()) {
            target = BaseVector::wrapInDictionary(
                allocateNulls(numRows, pool()),
                allocateIndices(numRows, pool()),
                numRows,
                target);
          }
          target->setNull(row, true);
        }
      } else {
        for (auto& projection : leftProjections_) {
          auto& target = output->childAt(projection.outputChannel);
          if (target->isConstantEncoding()) {
            target = BaseVector::wrapInDictionary(
                allocateNulls(numRows, pool()),
                allocateIndices(numRows, pool()),
                numRows,
                target);
          }
          target->setNull(row, true);
        }
      }
    };

    auto onMatch = [&](auto row, bool firstMatch) {
      const bool isNonSemiAntiJoin =
          !isSemiFilterJoin(joinType_) && !isAntiJoin(joinType_);

      if ((isSemiFilterJoin(joinType_) && firstMatch) || isNonSemiAntiJoin) {
        rawIndices[numPassed++] = row;
      }
    };

    for (auto i = 0; i < numRows; ++i) {
      if (filterRows.isValid(i)) {
        const bool passed = !decodedFilterResult_.isNullAt(i) &&
            decodedFilterResult_.valueAt<bool>(i);

        if (passed && isFullJoin(joinType_) && filter_) {
          matchedRightRowIds_.insert(rawRightRowIds_[i]);
        }

        joinTracker_->processFilterResult(i, passed, onMiss, onMatch);
      } else {
        if (isFullJoin(joinType_) && filter_ &&
            rawIsProvisionalRightRow_ != nullptr &&
            rawIsProvisionalRightRow_[i] == 1) {
          if (matchedRightRowIds_.contains(rawRightRowIds_[i])) {
            continue;
          }
        }

        rawIndices[numPassed++] = i;
      }
    }

    // Filter state can span output batches only while the same outer row
    // continues.
    const auto& match =
        isRightJoin(joinType_) || isRightSemiFilterJoin(joinType_) ? rightMatch_
                                                                   : leftMatch_;
    const bool continues = !provisionalRightOutputCursor_.has_value() &&
        match && match->cursor &&
        joinTracker_->isLastMatch(
            match->inputs[match->cursor->batchIndex], match->cursor->rowIndex);
    if (!continues) {
      joinTracker_->noMoreFilterResults(onMiss);
    }
  } else {
    filterRows_.resize(numRows);
    filterRows_.setAll();

    evaluateFilter(filterRows_);

    for (auto i = 0; i < numRows; ++i) {
      if (!decodedFilterResult_.isNullAt(i) &&
          decodedFilterResult_.valueAt<bool>(i)) {
        rawIndices[numPassed++] = i;
      }
    }
  }

  if (numPassed == 0) {
    // No rows passed.
    return nullptr;
  }

  if (numPassed == numRows) {
    // All rows passed.
    return output;
  }

  // Some, but not all rows passed.
  return wrap(numPassed, indices, output);
}

void MergeJoin::evaluateFilter(const SelectivityVector& rows) {
  EvalCtx evalCtx(operatorCtx_->execCtx(), filter_.get(), filterInput_.get());
  filter_->eval(0, 1, true, rows, evalCtx, filterResult_);

  decodedFilterResult_.decode(*filterResult_[0], rows);
}

bool MergeJoin::isFinished() {
  if (isRightJoin(joinType_)) {
    // If all rows on both the left and right sides match, we must also verify
    // the 'noMoreInput_' on the left side to ensure that all results are
    // complete.
    return noMoreInput_ && noMoreRightInput_ && rightInput_ == nullptr;
  }

  if (isFullJoin(joinType_)) {
    return noMoreInput_ && input_ == nullptr && noMoreRightInput_ &&
        rightInput_ == nullptr;
  }

  return noMoreInput_ && input_ == nullptr;
}

void MergeJoin::close() {
  // Report match ratio statistics.
  {
    auto lockedStats = stats_.wlock();
    lockedStats->addRuntimeStat(
        std::string(MergeJoinStatNames::kMatchedLeftRows),
        RuntimeCounter(matchedLeftRows_));
    lockedStats->addRuntimeStat(
        std::string(MergeJoinStatNames::kMatchedRightRows),
        RuntimeCounter(matchedRightRows_));
    lockedStats->addRuntimeStat(
        std::string(MergeJoinStatNames::kStreamedLeftBatches),
        RuntimeCounter(streamedLeftBatches_));
  }
  if (rightSource_) {
    rightSource_->close();
  }
  Operator::close();
}

bool MergeJoin::startDrain() {
  VELOX_CHECK(!leftHasDrained_);
  leftHasDrained_ = true;
  return true;
}

void MergeJoin::finishDrain() {
  VELOX_CHECK(leftHasDrained_);
  VELOX_CHECK(rightHasDrained_);

  leftHasDrained_ = false;
  rightHasDrained_ = false;
  clearLeftInput();
  clearRightInput();
  nextRightInputBatchId_ = 1;
  leftMatch_.reset();
  resetRightMatch();
  provisionalRightOutputCursor_.reset();
  matchedRightRowIds_.clear();
  if (joinTracker_.has_value()) {
    joinTracker_->reset();
  }
  Operator::finishDrain();
}

void MergeJoin::JoinTracker::reset() {
  resetLastVector();
  lastLeftRowNumber_ = 0;
  currentRow_ = -1;
  currentLeftRowNumber_ = -1;
  currentRowPassed_ = false;
}

} // namespace facebook::velox::exec
