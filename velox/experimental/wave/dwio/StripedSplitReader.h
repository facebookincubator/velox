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

#include "velox/experimental/wave/dwio/ColumnReader.h"
#include "velox/experimental/wave/dwio/ReaderTreeCache.h"
#include "velox/experimental/wave/exec/WaveSplitReader.h"

namespace facebook::velox::wave {

/// A WaveSplitReader that reads the stripes (row groups) of a split one at a
/// time. A file format provides the stripes and makes the reader tree for a
/// file. The split readers of all drivers of a scan share the trees through a
/// ReaderTreeCache, so splits of files with the same key share a tree. Each
/// stripe gets a StripeBinding of the tree. The binding of a stripe stays alive
/// while its batches may still be decoding and is then reused for later
/// stripes of any split and driver. The next stripe is read in the background
/// while the current one is scanned. Later stripes are bound on other threads
/// than the one that adds the split, with the subfield map of the thread that
/// adds the split.
class StripedSplitReader : public WaveSplitReader {
 public:
  /// 'defines' and the subfield map of the calling thread are those of the
  /// driver that reads the split, or nullptr for a preloaded split.
  StripedSplitReader(const SplitReaderParams& params, const DefinesMap* defines)
      : params_(params), defines_(defines), subfields_(threadSubfieldMap()) {}

  void setDriver(
      const DefinesMap* defines,
      const SubfieldMap* subfields,
      std::shared_ptr<SharedScanState> sharedState) override;

  int32_t canAdvance(WaveStream& stream) override;

  void schedule(WaveStream& stream, int32_t maxRows) override;

  bool isFinished() const override;

  uint64_t getCompletedBytes() override {
    return params_.ioStatistics->rawBytesRead();
  }

  uint64_t getCompletedRows() override {
    return completedRows_ + nextRow_;
  }

  std::unordered_map<std::string, RuntimeCounter> runtimeStats() override;

 protected:
  /// Number of stripes of the split.
  virtual int32_t numStripes() const = 0;

  /// Returns the key of the reader tree of the split. Files with the same key
  /// have the same tree for the scan. Called before the first stripe.
  virtual std::string treeKey() = 0;

  /// Makes the reader tree of the split. Called before the first stripe if
  /// the cache has no tree for treeKey().
  virtual std::shared_ptr<const ReaderTree> makeTree() = 0;

  /// Returns a binding of stripe 'index' of the split from newBinding().
  /// Sets 'numRows' to the number of rows of the stripe. The binding keeps the
  /// data of the stripe until it is cleared. The tree is made before the call.
  virtual std::shared_ptr<StripeBinding> bindStripe(
      int32_t index,
      int32_t& numRows) = 0;

  /// Starts reading stripe 'index' in the background. Called with the next
  /// stripe when a stripe starts. bindStripe() of 'index' then waits for
  /// the read. A format may also bind the stripe in the background if the
  /// driver is set, see hasDriver().
  virtual void prefetchStripe(int32_t /*index*/) {}

  /// Called after the driver is set.
  virtual void driverSet() {}

  /// True if the driver that reads the split is set.
  bool hasDriver() const {
    return defines_ != nullptr;
  }

  /// Gets the tree of the split from the cache or makes it. Call on the thread
  /// of the driver, after the driver is set.
  void ensureTree();

  /// Returns a binding of the tree of the split. Call after ensureTree(), on
  /// any thread.
  std::shared_ptr<StripeBinding> newBinding();

  /// Makes the ReadStream of a batch of the stripe of 'binding'.
  virtual std::unique_ptr<ReadStream> makeReadStream(
      std::shared_ptr<StripeBinding> binding,
      WaveStream& waveStream);

  SplitReaderParams params_;
  FileInfo fileInfo_;
  // The operands of the driver that reads the split.
  const DefinesMap* defines_;

 private:
  const SubfieldMap* subfields_;

  // Binds the next stripe. Returns false if there are no more stripes.
  bool nextStripe();

  // Checks that the operands of 'tree_' are operands of the driver of 'this'.
  void checkOperands() const;

  std::shared_ptr<SharedScanState> sharedState_;
  std::shared_ptr<ReaderTreeCache> treeCache_;
  std::shared_ptr<const ReaderTree> tree_;
  // Binding of the current stripe. The ReadStreams of the stripe keep copies.
  // The binding goes back to 'treeCache_' when the last copy is dropped.
  std::shared_ptr<StripeBinding> binding_;
  // Position of the current stripe, -1 before the first.
  int32_t stripeIdx_{-1};
  int32_t stripeRows_{0};
  // First unscheduled row of the current stripe.
  int32_t nextRow_{0};
  // Rows of the stripes before the current one.
  uint64_t completedRows_{0};
  // 1 if 'tree_' is made for 'this', 0 if another split made it.
  int64_t numTreesMade_{0};
  // newBinding() may run on another thread than the driver's.
  std::atomic<int64_t> numBindingsMade_{0};
  std::atomic<int64_t> numBindingsReused_{0};
  raw_vector<int32_t> rows_;
};

} // namespace facebook::velox::wave
