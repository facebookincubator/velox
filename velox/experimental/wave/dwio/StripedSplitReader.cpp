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

#include "velox/experimental/wave/dwio/StripedSplitReader.h"

// NOLINTNEXTLINE(facebook-hte-PreventUseOfDeclareGflag)
DECLARE_int32(wave_max_reader_batch_rows);

namespace facebook::velox::wave {

void StripedSplitReader::setDriver(
    const DefinesMap* defines,
    const SubfieldMap* subfields,
    std::shared_ptr<SharedScanState> sharedState) {
  VELOX_CHECK_EQ(stripeIdx_, -1, "The driver of a split is set before reading");
  defines_ = defines;
  subfields_ = subfields;
  sharedState_ = std::move(sharedState);
  if (hasDriver()) {
    driverSet();
  }
}

void StripedSplitReader::ensureTree() {
  if (tree_) {
    return;
  }
  VELOX_CHECK(hasDriver());
  WithSubfieldMap subfields(subfields_);
  treeCache_ = sharedState_ ? sharedState_->getOrMake<ReaderTreeCache>([] {
    return std::make_shared<ReaderTreeCache>();
  })
                            : std::make_shared<ReaderTreeCache>();
  VELOX_CHECK_NOT_NULL(treeCache_);
  bool made = false;
  tree_ = treeCache_->tree(treeKey(), [&]() { return makeTree(); }, made);
  numTreesMade_ += made;
  checkOperands();
}

std::shared_ptr<StripeBinding> StripedSplitReader::newBinding() {
  VELOX_CHECK_NOT_NULL(tree_);
  bool reused = false;
  auto binding = treeCache_->takeBinding(tree_, reused);
  ++(reused ? numBindingsReused_ : numBindingsMade_);
  return binding;
}

bool StripedSplitReader::nextStripe() {
  VELOX_CHECK_NOT_NULL(defines_);
  if (stripeIdx_ + 1 >= numStripes()) {
    return false;
  }
  if (binding_) {
    completedRows_ += stripeRows_;
    binding_ = nullptr;
  }
  ++stripeIdx_;
  nextRow_ = 0;
  ensureTree();
  binding_ = bindStripe(stripeIdx_, stripeRows_);
  if (stripeIdx_ + 1 < numStripes()) {
    prefetchStripe(stripeIdx_ + 1);
  }
  return true;
}

void StripedSplitReader::checkOperands() const {
  // The tree may be made by another driver. The drivers of a scan compile the
  // same plan and give the same operands the same ids.
  OperandSet driverOperands;
  for (const auto& [value, operand] : *defines_) {
    driverOperands.add(operand->id);
  }
  tree_->operandIds.forEach([&](int32_t id) {
    VELOX_CHECK(
        driverOperands.contains(id),
        "The operand of a shared reader tree is not an operand of the driver: {}",
        id);
  });
}

int32_t StripedSplitReader::canAdvance(WaveStream& /*stream*/) {
  while (!binding_ || nextRow_ >= stripeRows_) {
    if (!nextStripe()) {
      return 0;
    }
  }
  return std::min<int32_t>(
      FLAGS_wave_max_reader_batch_rows, stripeRows_ - nextRow_);
}

void StripedSplitReader::schedule(WaveStream& waveStream, int32_t maxRows) {
  const auto numRows = std::min<int32_t>(maxRows, stripeRows_ - nextRow_);
  auto rowSet = folly::Range<const int32_t*>(iota(numRows, rows_), numRows);
  std::unique_ptr<ReadStream> exe(
      reinterpret_cast<ReadStream*>(
          waveStream.recycleExecutable(nullptr, 0).release()));
  if (exe && exe->reader() != binding_->root()) {
    // The previous read on the WaveStream is for another tree.
    exe.reset();
  }
  if (!exe) {
    exe = makeReadStream(binding_, waveStream);
  } else if (exe->binding() != binding_.get()) {
    exe->attachBinding(binding_, params_.ioStatistics.get(), fileInfo_);
  }
  ReadStream::launch(std::move(exe), nextRow_, rowSet);
  nextRow_ += numRows;
}

std::unique_ptr<ReadStream> StripedSplitReader::makeReadStream(
    std::shared_ptr<StripeBinding> binding,
    WaveStream& waveStream) {
  return std::make_unique<ReadStream>(
      std::move(binding), waveStream, params_.ioStatistics.get(), fileInfo_);
}

std::unordered_map<std::string, RuntimeCounter>
StripedSplitReader::runtimeStats() {
  return {
      {"wave.readerTreesMade", RuntimeCounter(numTreesMade_)},
      {"wave.stripeBindingsMade", RuntimeCounter(numBindingsMade_.load())},
      {"wave.stripeBindingsReused", RuntimeCounter(numBindingsReused_.load())},
  };
}

bool StripedSplitReader::isFinished() const {
  return stripeIdx_ + 1 >= numStripes() &&
      (!binding_ || nextRow_ >= stripeRows_);
}

} // namespace facebook::velox::wave
