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

#include "velox/experimental/wave/dwio/ColumnReader.h"
#include "velox/experimental/wave/dwio/StructColumnReader.h"

namespace facebook::velox::wave {

void ColumnReader::makeOp(
    ReadStream* readStream,
    ColumnAction action,
    ColumnOp& op) {
  VELOX_CHECK(
      action == ColumnAction::kValues || action == ColumnAction::kFilter,
      "Only values and filters are supported");
  op.action = action;
  op.reader = this;
  // A column that is only filtered on has no operand and produces no values.
  if (hasOperand()) {
    op.waveVector = readStream->operandVector(operandId_, requestedType_);
  }
};

bool ColumnReader::hasNonNullFilter() const {
  return scanSpec_->filter() && !scanSpec_->filter()->testNull();
}

namespace {
void addReaders(ColumnReader* reader, std::vector<ColumnReader*>& readers) {
  VELOX_CHECK_EQ(reader->formatIndex(), readers.size());
  readers.push_back(reader);
  for (auto* child : reader->children()) {
    addReaders(child, readers);
  }
}

// True if the nulls of the struct with 'structNulls' apply to the columns
// below it in the stripe of 'structNulls'.
bool isLevel(const FormatData& structNulls, LevelRule rule) {
  switch (rule) {
    case LevelRule::kIfNulls:
      return structNulls.hasNulls() && structNulls.numEncodedRows() > 0;
    case LevelRule::kIfRows:
      return structNulls.numEncodedRows() > 0;
  }
  VELOX_UNREACHABLE();
}
} // namespace

ReaderTree::ReaderTree(
    std::unique_ptr<StructColumnReader> root,
    std::vector<std::unique_ptr<FormatSlot>> slots,
    std::shared_ptr<const common::ScanSpec> scanSpec)
    : root(std::move(root)),
      scanSpec(std::move(scanSpec)),
      slots(std::move(slots)) {
  addReaders(this->root.get(), readers);
  VELOX_CHECK_EQ(readers.size(), this->slots.size());
  for (auto* reader : readers) {
    if (reader->hasOperand()) {
      operandIds.add(reader->operandId());
    }
  }
}

ReaderTree::~ReaderTree() = default;

StripeBinding::StripeBinding(std::shared_ptr<const ReaderTree> tree)
    : tree_(std::move(tree)), formatData_(tree_->slots.size()) {}

void StripeBinding::bind(
    FormatParams& params,
    std::shared_ptr<void> stripeData) {
  stripeData_ = std::move(stripeData);
  for (const auto& slot : tree_->slots) {
    std::vector<const FormatData*> levels;
    for (const auto& level : slot->levels) {
      const auto* structNulls = formatData_[level.index].get();
      if (isLevel(*structNulls, level.rule)) {
        levels.push_back(structNulls);
      }
    }
    const auto* nestedLengths = slot->nestedLengths == FormatSlot::kNotNested
        ? nullptr
        : formatData_[slot->nestedLengths].get();
    params.bindSlot(
        *slot, std::move(levels), nestedLengths, formatData_[slot->index]);
  }
}

void StripeBinding::clear() {
  for (auto& data : formatData_) {
    if (data) {
      data->clear();
    }
  }
  staging_.clear();
  griddizeEvent_ = nullptr;
  griddizeBuffers_.clear();
  stripeData_ = nullptr;
}

void StripeBinding::recordGriddize(Stream& stream) {
  VELOX_CHECK_NULL(griddizeEvent_);
  griddizeEvent_ = std::make_unique<Event>();
  griddizeEvent_->record(stream);
}

void StripeBinding::keepGriddizeBuffers(std::vector<WaveBufferPtr> buffers) {
  griddizeBuffers_.insert(
      griddizeBuffers_.end(),
      std::make_move_iterator(buffers.begin()),
      std::make_move_iterator(buffers.end()));
}

} // namespace facebook::velox::wave
