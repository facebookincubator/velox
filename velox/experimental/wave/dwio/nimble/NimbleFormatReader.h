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

#include <folly/container/F14Map.h>
#include <deque>

#include "velox/dwio/nimble/common/SchemaReader.h"
#include "velox/experimental/wave/dwio/ColumnReader.h"
#include "velox/experimental/wave/dwio/nimble/NimbleStream.h"
#include "velox/type/Subfield.h"

namespace facebook::velox::wave {

/// The bytes of a Nimble stream in host memory. They are followed by
/// NimbleStripe::kStreamPadding readable bytes.
struct NimbleStreamBytes {
  std::string_view data;
  /// True if 'data' is in pinned host memory, from where it is copied to the
  /// device as is.
  bool pinned{false};
  /// The pinned buffer of the stripe that contains 'data', staged to the
  /// device in one transfer for all its streams. nullptr if 'data' is not in
  /// the pinned buffer of a stripe.
  std::shared_ptr<StagedBuffers> stripeBuffers;
  /// Offset of 'data' in the buffer of 'stripeBuffers'.
  int64_t stripeOffset{0};
};

/// The streams of a Nimble stripe that a scan reads, in host memory.
struct NimbleStripe {
  /// Bytes after each stream. Bit unpacking reads whole words that may extend
  /// past the last value.
  static constexpr int32_t kStreamPadding = 16;

  /// Returns the bytes of stream 'streamId', nullopt if the stripe does not
  /// have the stream.
  std::optional<NimbleStreamBytes> stream(uint32_t streamId) const;

  int32_t numRows{0};
  /// Pinned host memory with the streams of the file.
  WaveBufferPtr pinned;
  /// The streams in 'pinned' by stream id.
  folly::F14FastMap<uint32_t, NimbleStreamBytes> streams;
  /// Streams made on the host for columns without a stream in the stripe.
  /// Each is followed by kStreamPadding bytes. See
  /// NimbleFormatParams::nullStream().
  std::deque<std::string> nullStreams;
};

/// FormatData of a column of a Nimble stripe. A scalar column has one stream.
class NimbleFormatData : public FormatData {
 public:
  /// 'filter' is the filter of the column or nullptr. 'isNested' is true
  /// below an array or map. 'withOffsets' is true for an array with offsets
  /// (Nimble ArrayWithOffsets), which stores each distinct array once. Its
  /// offsets stream has the index of the distinct array of each row and its
  /// lengths stream has the length of each distinct array. For example, rows
  /// [1, 2], [1, 2], null, [3] have offsets 0, 0, null, 1 and lengths 2, 1.
  /// The offsets stream is the stream of 'this'.
  NimbleFormatData(
      WaveTypeKind kind,
      const common::Filter* filter,
      ColumnRole role,
      bool isNested,
      bool withOffsets);

  /// Binds 'this' to the stream of a stripe of 'totalRows' rows. 'stream' is
  /// nullopt for a column without a data stream, e.g. the root struct.
  /// 'levels' are the nulls of the nullable structs between the column and
  /// the enclosing array or map or the top level that have nulls in the
  /// stripe. 'arrayLengths' is the lengths stream of an array with offsets,
  /// nullopt for other columns or a stripe without the stream. Compressed
  /// payloads are decompressed with memory from 'pool'.
  void bind(
      int32_t totalRows,
      std::optional<NimbleStreamBytes> stream,
      std::vector<const FormatData*> levels,
      std::optional<NimbleStreamBytes> arrayLengths,
      memory::MemoryPool& pool);

  void clear() override;

  /// True if the column has nulls in its stream or an enclosing struct has
  /// nulls.
  bool hasNulls() const override {
    return stream_.hasNulls || !levels_.empty();
  }

  /// Number of rows in the stream.
  int32_t numEncodedRows() const override {
    return stream_.numRows;
  }

  /// Returns the sum of the lengths of an array or map, i.e. the number of
  /// rows of its elements. For an array with offsets, these are the elements
  /// of the distinct arrays. Decodes the lengths on the host.
  int64_t sumOfLengths(memory::MemoryPool& pool) const;

  int32_t totalRows() const override {
    return totalRows_;
  }

  /// Adds a prepare op for each node that needs aux data: run ends, rank
  /// bitmaps of nulls and of MainlyConstant, and the alphabet filter bitmap.
  int32_t auxBytes() const override;

  void griddize(
      ColumnOp& op,
      int32_t blockSize,
      int32_t numBlocks,
      ResultStaging& deviceStaging,
      ResultStaging& resultStaging,
      SplitStaging& staging,
      DecodePrograms& programs,
      ReadStream& stream) override;

 protected:
  void stage(ResultStaging& /*deviceStaging*/, SplitStaging& staging) override {
    stageBuffers(staging);
  }

  WaveTypeKind stepKind() const override {
    return role_ == ColumnRole::kLengths ? WaveTypeKind::INTEGER : kind_;
  }

  void setDecode(
      GpuDecode& step,
      ColumnOp& op,
      int32_t blockIdx,
      SplitStaging& staging) override;

  void setNestedDecode(GpuDecode& step, SplitStaging& staging) override;

 private:
  // Indices of the buffers in 'buffers_'. The data is in 'buffers_' only if it
  // is not in the pinned buffer of the stripe.
  static constexpr int32_t kDescriptors = 0;
  static constexpr int32_t kData = 1;

  // Stages the stripe's pinned buffer, if the data is there, and 'buffers_'.
  void stageBuffers(SplitStaging& staging);

  // Appends the prepare ops of the stream to 'program', using 'aux' as the
  // aux data. The ops run in one TB in order. A node may read the aux data of
  // the nodes below it, which are before it.
  void addPrepareSteps(
      ColumnOp& op,
      ResultStaging& deviceStaging,
      SplitStaging& staging,
      ReadStream& stream,
      char* aux,
      std::vector<std::unique_ptr<GpuDecode>>& program);

  // Returns the size of the aux data of the element starts, null flags and,
  // for an array with offsets, element ends of the rows of a lengths stream.
  int32_t lengthsAuxBytes() const;

  // Sets 'pointer' to the device address of the data of the stream.
  void setDataPointer(const char*& pointer, SplitStaging& staging) const;

  // Decides which part of 'filter_' is evaluated on the host for the stream
  // and which dictionaries get an alphabet filter prepare op.
  void setFilterPreparation();

  // Returns the size of the aux data of 'node'.
  int32_t auxBytes(const NimbleNode& node) const;

  // Sets the device address of the bitmap or hash table of an IN or NOT IN
  // filter or of the strings of a string filter in 'step'.
  void setFilterValues(GpuDecode& step, SplitStaging& staging) const;

  // Sets the device addresses of the stream, the 'numChunks' chunks from
  // 'firstChunk', the nodes and the aux data in 'nimble'.
  void setPointers(
      GpuDecode::Nimble& nimble,
      int32_t firstChunk,
      int32_t numChunks,
      SplitStaging& staging) const;

  const WaveTypeKind kind_;
  const common::Filter* const filter_;
  const bool isNested_;
  int32_t totalRows_{0};
  // The bytes copied to device: the stream or 'withDecompressed_'.
  std::optional<NimbleStreamBytes> data_;
  // The stream followed by the decompressed payloads of compressed leaves.
  std::string withDecompressed_;
  NimbleStream stream_;
  // Nodes with a prepare op.
  std::vector<int32_t> prepareNodes_;
  // Total size of the aux data.
  int32_t auxSize_{0};
  // The chunks of 'stream_', the nodes and 'filterValues_', copied to device.
  std::string descriptors_;
  // Offset of the nodes in 'descriptors_'.
  int64_t nodesOffset_{0};
  // The bitmap or hash table of an IN or NOT IN filter on integers or the
  // strings of a string filter. Empty for other filters. The same for all
  // stripes.
  std::vector<int64_t> filterValues_;
  // Offset of 'filterValues_' in 'descriptors_'.
  int64_t filterValuesOffset_{0};
  int32_t accessorsId_{0};
  // The accessor list of 'accessorsId_'. Successive stripes mostly have the
  // same encodings, so this saves the lookup in the shared registry.
  std::string accessors_;
  // 'descriptors_' and 'data_' if 'data_' is not in the stripe's pinned
  // buffer.
  StagedBuffers buffers_;
  // The lengths stream of an array with offsets. nullptr for other columns.
  std::unique_ptr<NimbleFormatData> arrayLengths_;
  // Offset of the aux data of 'arrayLengths_' in the aux data of 'this'.
  int32_t arrayLengthsAux_{0};
};

/// FormatSlot of a Nimble column: where its stream is and what a stripe
/// without the stream has.
struct NimbleSlot : public FormatSlot {
  /// What the FormatData of a stripe without the stream of the column has.
  enum class Missing {
    /// No stream. The FormatData has no rows, e.g. the nulls of a struct
    /// without nulls in the stripe or a flat map key that is in all rows.
    kNoStream,
    /// A stream made on the host where all values are null.
    kNullValues,
    /// A stream of struct nulls made on the host where all rows are null.
    kNullStruct,
  };

  ColumnRole role{ColumnRole::kValues};
  /// Type of the values of a kValues column.
  WaveTypeKind kind{WaveTypeKind::UNKNOWN};
  const common::Filter* filter{nullptr};
  bool isNested{false};
  /// The stream of the column, nullopt for a column that is not in the file.
  /// For an array with offsets, the offsets stream.
  std::optional<uint32_t> streamId;
  /// The lengths stream of an array with offsets. nullopt for other columns.
  std::optional<uint32_t> arrayLengthsStreamId;
  Missing missing{Missing::kNoStream};
};

/// Makes the slots of a Nimble reader tree and binds them to stripes.
class NimbleFormatParams : public FormatParams {
 public:
  /// Value for setInMapStream() for a flat map key that is not in the file.
  static constexpr int32_t kMissingKey = -2;
  static constexpr int32_t kNoInMap = -1;

  /// Makes the slots of a tree.
  NimbleFormatParams(
      memory::MemoryPool& pool,
      dwio::common::ColumnRuntimeStats& stats)
      : FormatParams(pool, stats) {}

  /// Binds the slots of a tree to 'stripe'.
  NimbleFormatParams(
      memory::MemoryPool& pool,
      dwio::common::ColumnRuntimeStats& stats,
      NimbleStripe& stripe)
      : FormatParams(pool, stats), stripe_(&stripe) {}

  /// Sets the Nimble schema node of the column for the next addSlot().
  /// nullptr for a column that is not in the file. Its rows are null.
  void setNimbleType(const nimble::Type* type) {
    nimbleType_ = type;
  }

  /// Makes the next addSlot() use the in-map stream 'streamId' of a flat map
  /// key as the nulls of a struct. kMissingKey makes nulls without a stream,
  /// i.e. no nulls. kNoInMap returns to schema nodes.
  void setInMapStream(int32_t streamId) {
    inMapStream_ = streamId;
  }

  void bindSlot(
      const FormatSlot& slot,
      std::vector<const FormatData*> levels,
      const FormatData* nestedLengths,
      std::unique_ptr<FormatData>& data) override;

 protected:
  std::unique_ptr<FormatSlot> makeSlot(
      const std::shared_ptr<const dwio::common::TypeWithId>& type,
      const velox::common::ScanSpec& scanSpec,
      OperandId operand) override;

 private:
  // Returns the stream of 'slot' in the stripe, or the stream made on the
  // host for a stripe without it.
  std::optional<NimbleStreamBytes> stripeStream(
      const NimbleSlot& slot,
      const FormatData* nestedLengths);

  // Returns a stream made on the host where all rows are null, for a column
  // without a stream in the stripe. The number of rows is rowBound(). If
  // 'isNulls' is true, the stream is the bool nulls of a struct.
  NimbleStreamBytes nullStream(
      nimble::DataType dataType,
      bool isNulls,
      const FormatData* nestedLengths);

  // Returns an upper bound for the number of rows of the stream of a column:
  // the rows of the stripe, or below an array or map with 'nestedLengths', the
  // number of elements.
  int32_t rowBound(const FormatData* nestedLengths);

  NimbleStripe* const stripe_{nullptr};
  const nimble::Type* nimbleType_{nullptr};
  // In-map stream for the next addSlot(), kNoInMap if none.
  int32_t inMapStream_{kNoInMap};
  // The number of elements of each array or map that encloses a column.
  folly::F14FastMap<const FormatData*, int64_t> numElements_;
};

class NimbleFormatReader {
 public:
  /// Makes the reader tree for the stripes of a file. 'nimbleType' is the
  /// Nimble schema node that corresponds to 'fileType'. nullptr for a column
  /// that is not in the file. Its rows are null.
  static std::unique_ptr<ColumnReader> build(
      const TypePtr& requestedType,
      const std::shared_ptr<const dwio::common::TypeWithId>& fileType,
      const nimble::Type* nimbleType,
      NimbleFormatParams& params,
      common::ScanSpec& scanSpec,
      std::vector<std::unique_ptr<common::Subfield::PathElement>>& path,
      const DefinesMap& defines,
      bool isRoot = false);

  /// Appends the ids of the streams of 'type' that the scan reads to
  /// 'streamIds'. 'scanSpec' selects the struct fields and the flat map keys
  /// to read. nullptr selects all.
  static void addStreamIds(
      const nimble::Type& type,
      const common::ScanSpec* scanSpec,
      std::vector<uint32_t>& streamIds);

  /// Returns true if the scan reads key 'key' of a flat map with
  /// 'scanSpec'. A flat map read as a struct reads the keys that are fields
  /// of the struct. Otherwise, a filter on the keys selects the keys.
  static bool isKeySelected(
      const common::ScanSpec* scanSpec,
      const std::string& key);
};

} // namespace facebook::velox::wave
