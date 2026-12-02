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

#include "velox/common/io/IoStatistics.h"
#include "velox/dwio/common/TypeWithId.h"
#include "velox/experimental/wave/dwio/FormatData.h"
#include "velox/experimental/wave/exec/Wave.h"

namespace facebook::velox::wave {

class ReadStream;
class StructColumnReader;

/// dwio::SelectiveColumnReader for Wave. The readers of a tree depend on the
/// file schema and the ScanSpec, not on the stripe. The data of a stripe is
/// in a StripeBinding, which has the FormatData of each reader at the
/// reader's formatIndex().
class ColumnReader {
 public:
  ColumnReader(
      const TypePtr& requestedType,
      std::shared_ptr<const dwio::common::TypeWithId> fileType,
      AbstractOperand* operand,
      FormatParams& params,
      velox::common::ScanSpec& scanSpec)
      : requestedType_(requestedType),
        fileType_(fileType),
        operandId_(operand ? operand->id : kNoOperand),
        formatIndex_(params.addSlot(fileType_, scanSpec, operandId_)),
        scanSpec_(&scanSpec) {}

  virtual ~ColumnReader() = default;

  /// Returns the operand of a column that is not a struct: none below an
  /// array or map, otherwise the operand that 'defines' has for 'path'.
  static AbstractOperand* scalarOperand(
      const DefinesMap& defines,
      std::vector<std::unique_ptr<common::Subfield::PathElement>>& path,
      const FormatParams& params) {
    return params.isNested() ? nullptr : pathToOperand(defines, path);
  }

  const common::ScanSpec& scanSpec() const {
    return *scanSpec_;
  }

  const std::vector<ColumnReader*>& children() const {
    return children_;
  }

  /// True for an array or map. Its children are read for the elements of
  /// the selected rows after the sizes of the rows are known.
  virtual bool isRepeated() const {
    return false;
  }

  bool hasNonNullFilter() const;

  /// Id of the operand that 'this' produces, kNoOperand if none. The drivers
  /// of a scan give the operands of a column the same id, so that the drivers
  /// can share a tree.
  OperandId operandId() const {
    return operandId_;
  }

  bool hasOperand() const {
    return operandId_ != kNoOperand;
  }

  const TypePtr& requestedType() const {
    return requestedType_;
  }

  /// Index of the FormatData of 'this' in a StripeBinding.
  int32_t formatIndex() const {
    return formatIndex_;
  }

  /// Initializes 'op' for the column of 'this'. The op is made once and used
  /// for possibly multiple row ranges later.
  virtual void
  makeOp(ReadStream* readStream, ColumnAction action, ColumnOp& op);

 protected:
  TypePtr requestedType_;
  std::shared_ptr<const dwio::common::TypeWithId> fileType_;
  const OperandId operandId_;
  const int32_t formatIndex_;
  // Specification of filters, value extraction, pruning etc. The
  // spec is assigned at construction and the contents may change at
  // run time based on adaptation. Owned by caller.
  velox::common::ScanSpec* scanSpec_;

  std::vector<ColumnReader*> children_;
};

/// A reader tree and the FormatSlots of its readers. Not changed after it is
/// made. The StripeBindings of the tree bind it to stripes.
struct ReaderTree {
  ReaderTree(
      std::unique_ptr<StructColumnReader> root,
      std::vector<std::unique_ptr<FormatSlot>> slots,
      std::shared_ptr<const common::ScanSpec> scanSpec);

  ~ReaderTree();

  std::unique_ptr<StructColumnReader> root;
  /// The ScanSpec the readers refer to. The tree may outlive the split and
  /// the driver it is made for.
  std::shared_ptr<const common::ScanSpec> scanSpec;
  std::vector<std::unique_ptr<FormatSlot>> slots;
  /// The readers by formatIndex(). The root is first.
  std::vector<ColumnReader*> readers;
  /// The operands the readers produce.
  OperandSet operandIds;
};

/// The data of a stripe for the readers of a ReaderTree: the FormatData of
/// each reader and the staging of the encoded data to the device. The
/// ReadStreams of the batches of the stripe share it. A split reader binds a
/// StripeBinding to the next stripe after clear(), which keeps the
/// FormatDatas for the next bind.
class StripeBinding {
 public:
  explicit StripeBinding(std::shared_ptr<const ReaderTree> tree);

  const ReaderTree& tree() const {
    return *tree_;
  }

  StructColumnReader* root() const {
    return tree_->root.get();
  }

  FormatData* formatData(const ColumnReader& reader) const {
    return formatData_[reader.formatIndex()].get();
  }

  /// Binds the FormatData of each slot of the tree to the stripe of 'params'
  /// in slot order. Keeps 'stripeData' until clear().
  void bind(FormatParams& params, std::shared_ptr<void> stripeData);

  /// Drops the stripe and the device memory made for it. The FormatDatas stay
  /// for the next bind().
  void clear();

  /// Staging of encoded data on device. The id of a SplitStaging is its
  /// index.
  std::vector<std::unique_ptr<SplitStaging>>& splitStaging() {
    return staging_;
  }

  /// Records an event after the first griddize. many decodes may proceed for
  /// different rows on different streams after the griddize.
  void recordGriddize(Stream& stream);

  Event* griddizeEvent() const {
    return griddizeEvent_.get();
  }

  /// Keeps device buffers written by the griddize for the life of the stripe.
  /// Later ReadStreams of the stripe, possibly on other WaveStreams, read them
  /// after the ReadStream that made them is gone.
  void keepGriddizeBuffers(std::vector<WaveBufferPtr> buffers);

 private:
  const std::shared_ptr<const ReaderTree> tree_;
  std::vector<std::unique_ptr<FormatData>> formatData_;
  std::shared_ptr<void> stripeData_;
  std::vector<std::unique_ptr<SplitStaging>> staging_;
  // Event realized after griddize completes. Non-first ReadStream launches must
  // wait for this.
  std::unique_ptr<Event> griddizeEvent_;
  // Device buffers made by the griddize. See keepGriddizeBuffers().
  std::vector<WaveBufferPtr> griddizeBuffers_;
};

class ReadStream : public Executable {
 public:
  /// Reads batches of the stripe of 'binding'. A split reader reuses the
  /// binding for another stripe when no ReadStream keeps it. A WaveStream
  /// keeps its ReadStream between batches, and the ReadStream reads later
  /// stripes of the same tree after attachBinding().
  ReadStream(
      std::shared_ptr<StripeBinding> binding,
      WaveStream& waveStream,
      velox::io::IoStatistics* ioStatistics,
      FileInfo& fileInfo,
      const OperandSet* firstColumns = nullptr);

  void setNullable(const AbstractOperand& op, bool nullable) {
    waveStream->setNullable(op, nullable);
  }

  /// Returns true if the bytes copied to the device are added to the bytes
  /// read of the IoStatistics. False if the reads of the file are counted
  /// where they happen, e.g. by a BufferedInput.
  virtual bool countBytesToDevice() const {
    return true;
  }

  /// Runs a sequence of kernel invocations until all eagerly produced
  /// columns have their last kernel in flight.  Transfers ownership
  /// of 'readStream' to its WaveStream. 'row' is the start relative
  /// to split start. 'rows' are offsets relative to 'row'.
  static void
  launch(std::unique_ptr<ReadStream> readStream, int32_t row, RowSet rows);

  DecodePrograms& programs() {
    return programs_;
  }

  // Prepares the next kernel launch in 'programs_'. Returns true if
  // all non-lazy activity will be complete after the program kernel
  // completes. Sets needSync if the next step(s) depend on the stream
  // being synced first, i.e. a device to host transfer must have
  // completed so that the next step can decide based on data received
  // from device.
  bool makePrograms(bool& needSync);

  bool filtersDone() const {
    return filtersDone_;
  }

  /// Arena for buffers that the host reads after a sync, like the element
  /// counts of arrays.
  GpuArena& arena() {
    return waveStream->arena();
  }

  /// Arena for device only buffers.
  GpuArena& deviceArena() {
    return waveStream->deviceArena();
  }

  StructColumnReader* reader() const {
    return reader_;
  }

  StripeBinding* binding() const {
    return binding_.get();
  }

  /// Reads the stripe of 'binding' in the next batches. 'binding' has the
  /// tree of 'this'. Call between batches, when no kernel of 'this' runs.
  /// 'ioStatistics' and 'fileInfo' are those of the split of 'binding'.
  void attachBinding(
      std::shared_ptr<StripeBinding> binding,
      velox::io::IoStatistics* ioStatistics,
      FileInfo& fileInfo);

  /// The FormatData of 'reader' for the stripe of 'this'.
  FormatData* formatData(const ColumnReader& reader) const {
    return binding_->formatData(reader);
  }

  /// Returns host memory for 'count' array or map element counts that the
  /// device writes and the host reads after a sync. Valid until the next
  /// launch of 'this'.
  int32_t* allocateTotals(int32_t count);

  /// Returns 'bytes' of device memory for the prepare ops of the griddize of
  /// the stripe. The memory is in one buffer per stripe, sized by the
  /// auxBytes() of all FormatData, and lives as long as the stripe's
  /// binding, since the ops of all batches of the stripe read it.
  char* allocateAux(int32_t bytes);

 private:
  // Makes the memory of allocateTotals() free. Keeps one buffer of the size
  // that the last launch used.
  void resetTotals();

  // Adds a SplitStaging to 'binding_' and makes it 'currentStaging_'.
  void newStaging();

  // Adds the bytes of 'currentStaging_' to the WaveStats and, if
  // countBytesToDevice(), to the IoStatistics.
  void recordBytesToDevice();

  // Computes starting points for multiple TBs per column if more rows are
  // needed than is good per TB.
  // Returns true if it launched prepare ops on 'stream'.
  bool makeGrid(Stream* stream);

  // Sets consistent blockStatus and temp across 'programs_'.
  void setBlockStatusAndTemp();

  // Points the block statuses of the griddize ops in 'programs_' to
  // 'gridStatus_', which has a status for each kBlockSize rows they cover.
  // Clears 'gridStatus_' on 'stream'.
  void setGridStatus(Stream& stream);

  /// Makes column dependencies.
  void makeOps();
  // Sets the ops to 'offset_' and 'rows_'. Call before each batch.
  void prepareRead();
  void makeControl();

  // Enqueues waits on stream for the transfers the 'currentStaging_'
  // depends on. Fist batch on stripe enqueues transfer, next batches
  // are enqueued on a different stream but still depend on the first
  // transfers completing on the first stream.
  void syncStaging(Stream& stream);

  io::IoStatistics* ioStats_;

  // Makes steps to align values from non-last filters to the selection of the
  // last filter.
  void makeCompact(bool isSerial);

  // True if non-filter columns will be done sequentially in the
  // filters kernel. This will never loose if there is an always read
  // single column. This may loose if it were better to take the
  // launch cost but run all non-filter columns in their own TBs.
  bool decodenonFiltersInFiltersKernel();

  void initializeResultNulls(Stream& stream);

  // Reads the elements of the arrays and maps that are not below an array or
  // map, level by level.
  void readNested(Stream* stream);

  // Updates the device operands of the arrays and maps among the outputs
  // with their element vectors, which readNested() makes after makeControl()
  // filled the operands. Expressions that read elements need them.
  void refreshNestedOperands(Stream& stream);

  // Adds the ops for 'op' and the columns below it to 'programs_'. Appends
  // the ops of arrays and maps to 'arrays'.
  void addNestedOps(NestedOp op, std::vector<NestedOp>& arrays);

  // Makes the vector for 'numRows' rows of 'reader' below an array or map,
  // with the vectors of the fields of a struct.
  std::unique_ptr<WaveVector> makeNestedVector(
      const ColumnReader& reader,
      int32_t numRows);

  // Transfers the staging and launches 'programs_' for nested columns.
  void launchNested(Stream* stream);

  StructColumnReader* reader_;
  std::shared_ptr<StripeBinding> binding_;
  // The readers below 'reader_' in depth first order.
  std::vector<ColumnReader*> allReaders_;
  // The readers in 'allReaders_' that have no children.
  std::vector<ColumnReader*> leaves_;

  // Offset in top level rows from start of split.
  int32_t row_;

  // Row numbers to read relative to 'row_'.
  RowSet rows_;

  // Non-filter columns.
  std::vector<ColumnOp> ops_;

  // Filter columns in filter order.
  std::vector<ColumnOp> filters_;

  // Count of KBlockSize blocks in max top level rows.
  int32_t numBlocks_{0};

  // Pointer to staging owned by 'binding_'. Not owned here because lifetime is
  // the stripe, not the batch.
  SplitStaging* currentStaging_;

  // Data to be copied from device, e.g. filter selectivities.
  ResultStaging resultStaging_;

  // Intermediate data to stay on device, e.g. selected rows.
  ResultStaging deviceStaging_;
  // Owning references to decode programs. Must be live for duration of kernels.
  std::vector<LaunchParams> commands_;
  // Reusable control block for launching decode kernels.
  DecodePrograms programs_;
  // If no filters, the starting RowSet directly initializes the BlockStatus'es
  // at the end of the ReadStream.
  bool hasFilters_{false};
  bool filtersDone_{false};
  //  Sequence number of kernel launch.
  int32_t nthWave_{0};

  // Leading bytes in control_->deviceData used for BlockStatus. Cleared on
  // device. The bytes after that are set in the host image and copied to
  // device.
  int32_t statusBytes_{0};

  // Block statuses of the griddize ops. These cover the whole stripe, which
  // may have more rows than the batch the control buffer is sized for.
  WaveBufferPtr gridStatus_;
  int32_t gridStatusBytes_{0};
  LaunchControl* control_{nullptr};

  // True after makeOps(). The ops depend only on the tree.
  bool opsMade_{false};
  // True after the griddize of the stripe of 'binding_'.
  bool stripeInited_{false};
  FileInfo fileInfo_;

  bool filtersCompacted_{false};

  // Element rows of arrays and maps. Live until the kernels that read them
  // complete.
  std::vector<WaveBufferPtr> nestedBuffers_;

  // Memory for allocateTotals(). Reused by each launch.
  std::vector<WaveBufferPtr> totalsBuffers_;
  int32_t totalsFill_{0};

  // The unused part of the aux buffer of the griddize. See allocateAux().
  char* auxFill_{nullptr};
  char* auxEnd_{nullptr};
};

} // namespace facebook::velox::wave
