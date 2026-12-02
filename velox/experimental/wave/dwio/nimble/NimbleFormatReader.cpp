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

#include "velox/experimental/wave/dwio/nimble/NimbleFormatReader.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <optional>

#include "velox/dwio/nimble/common/ChunkHeader.h"
#include "velox/dwio/nimble/encodings/common/EncodingFactory.h"
#include "velox/experimental/wave/common/IntSet.h"
#include "velox/experimental/wave/dwio/StructColumnReader.h"
#include "velox/experimental/wave/dwio/decode/ReaderKernel.h"

// NOLINTNEXTLINE(facebook-hte-PreventUseOfDeclareGflag)
DECLARE_int32(wave_reader_rows_per_tb);

namespace facebook::velox::wave {

using common::Subfield;

std::optional<NimbleStreamBytes> NimbleStripe::stream(uint32_t streamId) const {
  auto it = streams.find(streamId);
  if (it == streams.end()) {
    return std::nullopt;
  }
  return it->second;
}

namespace {

using nimble::DataType;
using nimble::EncodingType;

bool isEncoding(const NimbleNode& node, EncodingType encoding) {
  return node.encoding == static_cast<uint8_t>(encoding);
}

// Returns the result of 'filter' on 'bits', a non-null value of a node of
// 'dataType'. Returns nullopt for strings and bools.
std::optional<bool>
testOnHost(const common::Filter& filter, uint8_t dataType, int64_t bits) {
  switch (
      static_cast<DataType>(dataType)) { // NOLINT(clang-diagnostic-switch-enum)
    case DataType::Int8:
      return filter.testInt64(static_cast<int8_t>(bits));
    case DataType::Uint8:
      return filter.testInt64(static_cast<uint8_t>(bits));
    case DataType::Int16:
      return filter.testInt64(static_cast<int16_t>(bits));
    case DataType::Uint16:
      return filter.testInt64(static_cast<uint16_t>(bits));
    case DataType::Int32:
      return filter.testInt64(static_cast<int32_t>(bits));
    case DataType::Uint32:
      return filter.testInt64(static_cast<uint32_t>(bits));
    case DataType::Int64:
    case DataType::Uint64:
      return filter.testInt64(bits);
    case DataType::Float:
      return filter.testFloat(
          std::bit_cast<float>(static_cast<uint32_t>(bits)));
    case DataType::Double:
      return filter.testDouble(std::bit_cast<double>(bits));
    default:
      return std::nullopt;
  }
}

// Returns true if the device tests 'filter' on each alphabet entry of a
// dictionary of 'dataType'. Null filters need no test of values.
bool hasAlphabetFilter(const common::Filter& filter, uint8_t dataType) {
  switch (filter.kind()) { // NOLINT(clang-diagnostic-switch-enum)
    case common::FilterKind::kBigintRange:
    case common::FilterKind::kNegatedBigintRange:
    case common::FilterKind::kBigintValuesUsingBitmask:
    case common::FilterKind::kBigintValuesUsingHashTable:
    case common::FilterKind::kNegatedBigintValuesUsingBitmask:
    case common::FilterKind::kNegatedBigintValuesUsingHashTable:
    case common::FilterKind::kFloatRange:
    case common::FilterKind::kDoubleRange:
      return dataType != static_cast<uint8_t>(DataType::String) &&
          dataType != static_cast<uint8_t>(DataType::Bool);
    default:
      return false;
  }
}

// Returns true if the device tests 'filter' on the value of each run of an
// RLE with values of 'dataType'. Null filters need no test of values.
bool hasRunFilter(const common::Filter& filter, uint8_t dataType) {
  switch (filter.kind()) { // NOLINT(clang-diagnostic-switch-enum)
    case common::FilterKind::kBytesRange:
    case common::FilterKind::kNegatedBytesRange:
    case common::FilterKind::kBytesValues:
    case common::FilterKind::kNegatedBytesValues:
      return dataType == static_cast<uint8_t>(DataType::String);
    default:
      return hasAlphabetFilter(filter, dataType);
  }
}

// Returns the type that alphabet values of 'dataType' are read as and the
// type they are tested as, e.g. "int8_t, int64_t". Floats and doubles are
// tested as their bits.
const char* alphabetTypes(uint8_t dataType) {
  switch (
      static_cast<DataType>(dataType)) { // NOLINT(clang-diagnostic-switch-enum)
    case DataType::Int8:
      return "int8_t, int64_t";
    case DataType::Uint8:
      return "uint8_t, int64_t";
    case DataType::Int16:
      return "int16_t, int64_t";
    case DataType::Uint16:
      return "uint16_t, int64_t";
    case DataType::Int32:
      return "int32_t, int64_t";
    case DataType::Uint32:
      return "uint32_t, int64_t";
    case DataType::Float:
      return "int32_t, int32_t";
    case DataType::Double:
    case DataType::Int64:
      return "int64_t, int64_t";
    case DataType::String:
      return "StringView, StringView";
    default:
      return "uint64_t, int64_t";
  }
}

// Returns the prepare function of 'nodeIdx' and its template arguments after
// the block size, e.g. "prepareRunEnds, NFbw<uint32_t>". See
// DecodeSignature::call().
std::string prepareFunction(const NimbleStream& stream, int32_t nodeIdx) {
  if (nodeIdx == GpuDecode::Nimble::kLengths) {
    return fmt::format("prepareLengths, {}", stream.accessorList());
  }
  if (nodeIdx == GpuDecode::Nimble::kArrayOffsets) {
    return fmt::format("prepareArrayOffsets, {}", stream.accessorList());
  }
  if (nodeIdx == GpuDecode::Nimble::kStructNulls) {
    return "prepareStructNulls";
  }
  VELOX_CHECK_LT(nodeIdx, stream.nodes.size());
  const auto& node = stream.nodes[nodeIdx];
  const auto& accessors = stream.nodeAccessors;
  // NOLINTNEXTLINE(clang-diagnostic-switch-enum)
  switch (static_cast<EncodingType>(node.encoding)) {
    case EncodingType::Trivial:
      return fmt::format(
          "prepareStringOffsets, {}", accessors[node.children[0]]);
    case EncodingType::Nullable:
      return fmt::format(
          "prepareRankBitmap, true, {}", accessors[node.children[1]]);
    case EncodingType::MainlyConstant:
      return fmt::format(
          "prepareRankBitmap, false, {}", accessors[node.children[0]]);
    case EncodingType::RLE:
      if (node.flags & NimbleNodeFlags::kRunFilter) {
        return fmt::format(
            "prepareRunFilter, {}, {}, {}",
            alphabetTypes(stream.nodes[node.children[1]].dataType),
            accessors[node.children[0]],
            accessors[node.children[1]]);
      }
      return fmt::format("prepareRunEnds, {}", accessors[node.children[0]]);
    case EncodingType::Varint:
      return "prepareVarintOffsets";
    case EncodingType::Delta:
      return fmt::format(
          "prepareDelta, {}, {}, {}",
          accessors[node.children[0]],
          accessors[node.children[1]],
          accessors[node.extra]);
    case EncodingType::DeltaBlock:
      return "prepareDeltaBlock";
    case EncodingType::Dictionary: {
      const auto alphabet = node.children[0];
      return fmt::format(
          "prepareAlphabet, {}, {}",
          alphabetTypes(stream.nodes[alphabet].dataType),
          accessors[alphabet]);
    }
    default:
      VELOX_UNREACHABLE(
          "Nimble encoding has no prepare op: {}",
          static_cast<int32_t>(node.encoding));
  }
}

// Size of the aux data of a Nullable or MainlyConstant node. See
// RankBitmap.
int32_t rankBitmapSize(int32_t numRows) {
  constexpr int32_t kWindow = 256;
  const int32_t numWindows = bits::divRoundUp(numRows, kWindow);
  return static_cast<int32_t>(
      bits::roundUp(numWindows * sizeof(int32_t), sizeof(int64_t)) +
      numWindows * kWindow / 8);
}

} // namespace

NimbleFormatData::NimbleFormatData(
    WaveTypeKind kind,
    const common::Filter* filter,
    ColumnRole role,
    bool isNested,
    bool withOffsets)
    : FormatData(role), kind_(kind), filter_(filter), isNested_(isNested) {
  if (withOffsets) {
    // The lengths of the distinct arrays are not rows of the stripe.
    arrayLengths_ = std::make_unique<NimbleFormatData>(
        WaveTypeKind::INTEGER,
        nullptr,
        ColumnRole::kLengths,
        /*isNested=*/true,
        /*withOffsets=*/false);
  }
  if (!filter_) {
    return;
  }
  if (const auto layout = bigintSetLayout(*filter_)) {
    filterValues_ = bigintSetWords(*filter_, *layout);
  } else if (const auto strings = stringFilterData(*filter_)) {
    filterValues_.resize(strings->size() / sizeof(int64_t));
    std::memcpy(filterValues_.data(), strings->data(), strings->size());
  }
}

void NimbleFormatData::clear() {
  FormatData::clear();
  totalRows_ = 0;
  data_.reset();
  withDecompressed_.clear();
  prepareNodes_.clear();
  auxSize_ = 0;
  descriptors_.clear();
  buffers_.clear();
  if (arrayLengths_ != nullptr) {
    arrayLengths_->clear();
  }
  arrayLengthsAux_ = 0;
}

void NimbleFormatData::bind(
    int32_t totalRows,
    std::optional<NimbleStreamBytes> stream,
    std::vector<const FormatData*> levels,
    std::optional<NimbleStreamBytes> arrayLengths,
    memory::MemoryPool& pool) {
  clear();
  setStripeLevels(std::move(levels));
  totalRows_ = totalRows;
  data_ = std::move(stream);
  if (arrayLengths_ != nullptr) {
    arrayLengths_->bind(
        totalRows, std::move(arrayLengths), {}, std::nullopt, pool);
  }
  if (!data_) {
    stream_ = NimbleStream{};
    return;
  }
  NimbleStream::parse(
      data_->data, &pool, role_ == ColumnRole::kStructNulls, stream_);
  if (!stream_.decompressed.empty()) {
    // The decompressed payloads follow the stream in one device buffer.
    withDecompressed_.reserve(
        stream_.decompressedOffset() + stream_.decompressed.size() +
        NimbleStripe::kStreamPadding);
    withDecompressed_.append(data_->data.data(), stream_.streamSize);
    withDecompressed_.resize(stream_.decompressedOffset(), 0);
    withDecompressed_.append(stream_.decompressed);
    withDecompressed_.resize(
        withDecompressed_.size() + NimbleStripe::kStreamPadding, 0);
    stream_.decompressed.clear();
    data_ = NimbleStreamBytes{
        .data =
            std::string_view(withDecompressed_)
                .substr(
                    0,
                    withDecompressed_.size() - NimbleStripe::kStreamPadding)};
  }
  if (levels_.empty() && !isNested_) {
    // The rows of a column in a nullable struct are the non-null rows of the
    // struct. The rows of a column below an array or map are elements.
    VELOX_CHECK_EQ(
        stream_.numRows,
        totalRows_,
        "Nimble stream and stripe row counts differ");
  }
  // The nodes of a stream of struct nulls that need a prepare op are Delta or
  // DeltaBlock positions of a SparseBool.
  prepareNodes_ = stream_.prepareNodes;
  if (role_ == ColumnRole::kStructNulls) {
    auxSize_ = rankBitmapSize(stream_.numRows);
  } else {
    auto accessors = stream_.accessorList();
    if (accessors != accessors_ || accessors_.empty()) {
      accessorsId_ = accessorListId(accessors);
      accessors_ = std::move(accessors);
    }
  }
  if (filter_) {
    setFilterPreparation();
  }
  for (auto nodeIdx : prepareNodes_) {
    auto& node = stream_.nodes[nodeIdx];
    node.aux = auxSize_;
    auxSize_ += bits::roundUp(auxBytes(node), sizeof(int64_t));
  }
  if (role_ == ColumnRole::kLengths) {
    lengthsAux_ = auxSize_;
    auxSize_ += lengthsAuxBytes();
    if (arrayLengths_ != nullptr) {
      arrayLengthsAux_ = auxSize_;
      auxSize_ += static_cast<int32_t>(
          bits::roundUp(arrayLengths_->auxSize_, sizeof(int64_t)));
    }
  }
  const auto chunkBytes = stream_.chunks.size() * sizeof(ChunkDesc);
  nodesOffset_ =
      static_cast<int64_t>(bits::roundUp(chunkBytes, sizeof(int64_t)));
  // NimbleNode has 8 byte alignment, so the filter values after the nodes are
  // aligned.
  filterValuesOffset_ = static_cast<int64_t>(
      nodesOffset_ + stream_.nodes.size() * sizeof(NimbleNode));
  descriptors_.resize(
      filterValuesOffset_ + filterValues_.size() * sizeof(int64_t));
  memcpy(descriptors_.data(), stream_.chunks.data(), chunkBytes);
  memcpy(
      descriptors_.data() + nodesOffset_,
      stream_.nodes.data(),
      stream_.nodes.size() * sizeof(NimbleNode));
  memcpy(
      descriptors_.data() + filterValuesOffset_,
      filterValues_.data(),
      filterValues_.size() * sizeof(int64_t));
  buffers_.add(Staging(
      descriptors_.data(),
      static_cast<int32_t>(descriptors_.size()),
      common::Region{}));
  if (data_->stripeBuffers) {
    return;
  }
  Staging dataStaging(
      data_->data.data(),
      static_cast<int32_t>(data_->data.size() + NimbleStripe::kStreamPadding),
      common::Region{});
  dataStaging.pinned = data_->pinned;
  buffers_.add(dataStaging);
}

void NimbleFormatData::stageBuffers(SplitStaging& staging) {
  if (data_ && data_->stripeBuffers) {
    data_->stripeBuffers->stage(staging);
  }
  buffers_.stage(staging);
}

void NimbleFormatData::setDataPointer(
    const char*& pointer,
    SplitStaging& staging) const {
  if (data_->stripeBuffers) {
    data_->stripeBuffers->setPointer(0, pointer, data_->stripeOffset, staging);
  } else {
    buffers_.setPointer(kData, pointer, 0, staging);
  }
}

int32_t NimbleFormatData::auxBytes(const NimbleNode& node) const {
  if (isEncoding(node, EncodingType::RLE)) {
    const int32_t numRuns = stream_.nodes[node.children[0]].numRows;
    const auto ends =
        static_cast<int32_t>(bits::roundUp(numRuns * sizeof(int32_t), 8));
    if (node.flags & NimbleNodeFlags::kRunFilter) {
      // A bit per run that passes the filter, written 32 bits per warp.
      return ends + bits::roundUp(numRuns, 256) / 8;
    }
    return ends;
  }
  if (isEncoding(node, EncodingType::Delta)) {
    // The values, a number per restatement and a bitmap of restatements.
    return static_cast<int32_t>(
        (node.numRows + stream_.nodes[node.children[1]].numRows +
         bits::nwords(node.numRows)) *
        sizeof(uint64_t));
  }
  if (isEncoding(node, EncodingType::DeltaBlock)) {
    // The values and a number per block.
    return static_cast<int32_t>((node.numRows + node.extra) * sizeof(uint64_t));
  }
  if (isEncoding(node, EncodingType::Dictionary)) {
    // A bit per alphabet entry, written 32 bits per warp.
    return bits::roundUp(stream_.nodes[node.children[0]].numRows, 256) / 8;
  }
  if (isEncoding(node, EncodingType::Trivial)) {
    // Strings: the offset of each string and the end of the last.
    return static_cast<int32_t>((node.numRows + 1) * sizeof(int32_t));
  }
  if (isEncoding(node, EncodingType::Varint)) {
    // The offset of each value.
    return static_cast<int32_t>(node.numRows * sizeof(int32_t));
  }
  return rankBitmapSize(node.numRows);
}

int32_t NimbleFormatData::lengthsAuxBytes() const {
  const int32_t numRows = stream_.numRows;
  if (arrayLengths_ != nullptr) {
    return lengthsEndsOffset(numRows) +
        static_cast<int32_t>(numRows * sizeof(int32_t));
  }
  // Start of each row's elements, end of the last, null flag of each row.
  return static_cast<int32_t>(bits::roundUp(
      (numRows + 1) * sizeof(int32_t) + numRows, sizeof(int64_t)));
}

int64_t NimbleFormatData::sumOfLengths(memory::MemoryPool& pool) const {
  VELOX_CHECK(role_ == ColumnRole::kLengths);
  if (arrayLengths_ != nullptr) {
    return arrayLengths_->sumOfLengths(pool);
  }
  if (!data_) {
    return 0;
  }
  const std::string_view stream(data_->data.data(), stream_.streamSize);
  nimble::EncodingFactory factory;
  std::vector<uint32_t> lengths;
  int64_t sum = 0;
  int64_t offset = 0;
  while (offset < stream.size()) {
    const char* pos = stream.data() + offset;
    const auto header = nimble::readChunkHeader(pos);
    offset += nimble::kChunkHeaderSize;
    auto encoding =
        factory.create(pool, stream.substr(offset, header.length), nullptr);
    lengths.resize(encoding->rowCount());
    encoding->materialize(
        static_cast<uint32_t>(lengths.size()), lengths.data());
    for (auto length : lengths) {
      sum += length;
    }
    offset += header.length;
  }
  return sum;
}

void NimbleFormatData::setFilterPreparation() {
  const auto& filter = *filter_;
  for (const auto& chunk : stream_.chunks) {
    int32_t top = chunk.root;
    if (isEncoding(stream_.nodes[top], EncodingType::Nullable)) {
      top = stream_.nodes[top].children[0];
    }
    auto& node = stream_.nodes[top];
    if (isEncoding(node, EncodingType::Constant) ||
        isEncoding(node, EncodingType::MainlyConstant)) {
      // The single value is tested here instead of on every row.
      if (auto passes = testOnHost(filter, node.dataType, node.value)) {
        node.flags = NimbleNodeFlags::kHasVerdict |
            (*passes ? NimbleNodeFlags::kPasses : 0);
      }
    } else if (isEncoding(node, EncodingType::Dictionary)) {
      // The filter is tested on the alphabet by a prepare op.
      const auto& alphabet = stream_.nodes[node.children[0]];
      const bool isScalar = isEncoding(alphabet, EncodingType::Trivial) ||
          isEncoding(alphabet, EncodingType::FixedBitWidth) ||
          isEncoding(alphabet, EncodingType::Constant) ||
          isEncoding(alphabet, EncodingType::Varint) ||
          isEncoding(alphabet, EncodingType::SimdForBitpack) ||
          isEncoding(alphabet, EncodingType::BlockBitPacking) ||
          isEncoding(alphabet, EncodingType::BlockBitPackingV2);
      if (isScalar && hasAlphabetFilter(filter, alphabet.dataType)) {
        prepareNodes_.push_back(top);
      }
    } else if (
        isEncoding(node, EncodingType::RLE) &&
        hasRunFilter(filter, stream_.nodes[node.children[1]].dataType)) {
      // The prepare op of the RLE also tests the value of each run.
      node.flags |= NimbleNodeFlags::kRunFilter;
    }
  }
}

void NimbleFormatData::setPointers(
    GpuDecode::Nimble& nimble,
    int32_t firstChunk,
    int32_t numChunks,
    SplitStaging& staging) const {
  auto& column = nimble.column;
  column.aux = deviceAux_;
  column.numChunks = numChunks;
  setDataPointer(column.base, staging);
  buffers_.setPointer(
      kDescriptors,
      column.chunks,
      firstChunk * static_cast<int64_t>(sizeof(ChunkDesc)),
      staging);
  buffers_.setPointer(kDescriptors, nimble.nodes, nodesOffset_, staging);
}

void NimbleFormatData::setFilterValues(GpuDecode& step, SplitStaging& staging)
    const {
  switch (step.filterKind) { // NOLINT(clang-diagnostic-switch-enum)
    case WaveFilterKind::kBigintBitmap:
    case WaveFilterKind::kNegatedBigintBitmap:
      VELOX_CHECK_EQ(
          intBitmapSetWords(step.filter._.bitmap.range), filterValues_.size());
      buffers_.setPointer(
          kDescriptors,
          step.filter._.bitmap.bits,
          filterValuesOffset_,
          staging);
      break;
    case WaveFilterKind::kBigintHash:
    case WaveFilterKind::kNegatedBigintHash:
      VELOX_CHECK_EQ(step.filter._.hashSet.size, filterValues_.size());
      buffers_.setPointer(
          kDescriptors,
          step.filter._.hashSet.table,
          filterValuesOffset_,
          staging);
      break;
    case WaveFilterKind::kBytesRange:
    case WaveFilterKind::kNegatedBytesRange:
    case WaveFilterKind::kBytesValues:
    case WaveFilterKind::kNegatedBytesValues:
      VELOX_CHECK(!filterValues_.empty());
      buffers_.setPointer(
          kDescriptors,
          step.filter._.strings.table,
          filterValuesOffset_,
          staging);
      break;
    default:
      break;
  }
}

int32_t NimbleFormatData::auxBytes() const {
  if (griddized_ || !data_ ||
      (prepareNodes_.empty() && role_ != ColumnRole::kStructNulls &&
       role_ != ColumnRole::kLengths)) {
    return 0;
  }
  return auxSize_;
}

void NimbleFormatData::griddize(
    ColumnOp& op,
    int32_t /*blockSize*/,
    int32_t /*numBlocks*/,
    ResultStaging& deviceStaging,
    ResultStaging& /*resultStaging*/,
    SplitStaging& staging,
    DecodePrograms& programs,
    ReadStream& stream) {
  if (griddized_) {
    return;
  }
  griddized_ = true;
  if (!data_ ||
      (prepareNodes_.empty() && role_ != ColumnRole::kStructNulls &&
       role_ != ColumnRole::kLengths)) {
    return;
  }
  allocateAux(stream, auxSize_);
  programs.programs.emplace_back();
  auto& program = programs.programs.back();
  if (arrayLengths_ != nullptr) {
    // The element starts of the distinct arrays come before the rows that
    // refer to them.
    arrayLengths_->addPrepareSteps(
        op,
        deviceStaging,
        staging,
        stream,
        deviceAux_ + arrayLengthsAux_,
        program);
  }
  addPrepareSteps(op, deviceStaging, staging, stream, deviceAux_, program);
}

void NimbleFormatData::addPrepareSteps(
    ColumnOp& op,
    ResultStaging& deviceStaging,
    SplitStaging& staging,
    ReadStream& stream,
    char* aux,
    std::vector<std::unique_ptr<GpuDecode>>& program) {
  deviceAux_ = aux;
  if (!data_) {
    return;
  }
  std::vector<int32_t> nodes = prepareNodes_;
  if (role_ == ColumnRole::kStructNulls) {
    // One op makes the bitmap of all chunks.
    nodes.push_back(GpuDecode::Nimble::kStructNulls);
  } else if (role_ == ColumnRole::kLengths) {
    nodes.push_back(
        arrayLengths_ != nullptr ? GpuDecode::Nimble::kArrayOffsets
                                 : GpuDecode::Nimble::kLengths);
  }
  stageBuffers(staging);
  for (auto nodeIdx : nodes) {
    // The alphabet step has the filter of the column.
    auto step =
        makePrepareStep(op, filter_ != nullptr, deviceStaging, staging, stream);
    VELOX_CHECK_NOT_NULL(step);
    step->step = DecodeStep::kNimblePrepare;
    step->encoding = DecodeStep::kNimble;
    auto& nimble = step->data.nimble;
    setPointers(
        nimble, 0, static_cast<int32_t>(stream_.chunks.size()), staging);
    setFilterValues(*step, staging);
    // Only a dictionary and an RLE with kRunFilter test the filter.
    if (nodeIdx < 0 ||
        !(isEncoding(stream_.nodes[nodeIdx], EncodingType::Dictionary) ||
          (stream_.nodes[nodeIdx].flags & NimbleNodeFlags::kRunFilter))) {
      step->filterKind = WaveFilterKind::kAlwaysTrue;
    }
    nimble.column.accessorsId =
        accessorListId(prepareFunction(stream_, nodeIdx));
    nimble.node = nodeIdx;
    nimble.column.numLevels = 0;
    if (nodeIdx == GpuDecode::Nimble::kLengths ||
        nodeIdx == GpuDecode::Nimble::kArrayOffsets) {
      nimble.column.streamRows = stream_.numRows;
      nimble.column.offsets =
          reinterpret_cast<int32_t*>(deviceAux_ + lengthsAux_);
    }
    if (nodeIdx == GpuDecode::Nimble::kArrayOffsets && arrayLengths_ &&
        arrayLengths_->data_) {
      nimble.arrayStarts = reinterpret_cast<const int32_t*>(
          arrayLengths_->deviceAux_ + arrayLengths_->lengthsAux_);
      nimble.numArrays = arrayLengths_->stream_.numRows;
    }
    program.push_back(std::move(step));
  }
}

void NimbleFormatData::setNestedDecode(GpuDecode& step, SplitStaging& staging) {
  step.encoding = DecodeStep::kNimble;
  auto& nimble = step.data.nimble;
  nimble.column.hasEnds = arrayLengths_ != nullptr;
  if (data_) {
    setPointers(
        nimble, 0, static_cast<int32_t>(stream_.chunks.size()), staging);
  }
  nimble.column.accessorsId = accessorsId_;
  nimble.node = 0;
}

void NimbleFormatData::setDecode(
    GpuDecode& step,
    ColumnOp& op,
    int32_t blockIdx,
    SplitStaging& staging) {
  if (role_ == ColumnRole::kStructNulls) {
    // IS NULL or IS NOT NULL of the struct. Its own nulls are the last level,
    // as for its children. See NimbleStructColumnReader.
    step.step = DecodeStep::kStructNullFilter;
    step.encoding = DecodeStep::kNimble;
    auto& column = step.data.nimble.column;
    setLevels(column);
    if (hasNulls() && numEncodedRows() > 0) {
      VELOX_CHECK_LT(column.numLevels, kMaxLevels);
      column.levelAux[column.numLevels] = deviceAux();
      VELOX_CHECK_NOT_NULL(column.levelAux[column.numLevels]);
      column.levelRows[column.numLevels] = numEncodedRows();
      ++column.numLevels;
    }
    return;
  }
  VELOX_CHECK(data_.has_value());
  const auto rowsPerBlock = FLAGS_wave_reader_rows_per_tb;
  const auto numRows = static_cast<int32_t>(op.rows.size());
  const int32_t firstRow = currentRow_ + blockIdx * rowsPerBlock;
  const int32_t lastRow =
      currentRow_ + std::min(numRows, (blockIdx + 1) * rowsPerBlock) - 1;
  step.encoding = DecodeStep::kNimble;
  auto& nimble = step.data.nimble;
  nimble.column.accessorsId = accessorsId_;
  nimble.column.hasEnds = arrayLengths_ != nullptr;
  nimble.node = 0;
  setLevels(nimble.column);
  const auto [firstChunk, numChunks] =
      tbChunks(stream_.chunks, firstRow, lastRow);
  setPointers(nimble, firstChunk, numChunks, staging);
  setFilterValues(step, staging);
}

namespace {

nimble::DataType nimbleDataType(TypeKind kind) {
  switch (kind) { // NOLINT(clang-diagnostic-switch-enum)
    case TypeKind::TINYINT:
      return DataType::Int8;
    case TypeKind::SMALLINT:
      return DataType::Int16;
    case TypeKind::INTEGER:
      return DataType::Int32;
    case TypeKind::BIGINT:
      return DataType::Int64;
    case TypeKind::REAL:
      return DataType::Float;
    case TypeKind::DOUBLE:
      return DataType::Double;
    case TypeKind::VARCHAR:
    case TypeKind::VARBINARY:
      return DataType::String;
    default:
      VELOX_NYI(
          "Type of a missing column is not supported in the Wave Nimble reader: {}",
          kind);
  }
}

class EncodingWriter {
 public:
  explicit EncodingWriter(std::string& out) : out_(out) {}

  template <typename T>
  void append(T value) {
    out_.append(reinterpret_cast<const char*>(&value), sizeof(T));
  }

  void prefix(EncodingType encoding, DataType dataType, uint32_t numRows) {
    append(static_cast<uint8_t>(encoding));
    append(static_cast<uint8_t>(dataType));
    append(numRows);
  }

 private:
  std::string& out_;
};

} // namespace

int32_t NimbleFormatParams::rowBound(const FormatData* nestedLengths) {
  if (!nestedLengths) {
    return stripe_->numRows;
  }
  auto [it, isNew] = numElements_.emplace(nestedLengths, 0);
  if (isNew) {
    it->second = static_cast<const NimbleFormatData*>(nestedLengths)
                     ->sumOfLengths(pool());
  }
  VELOX_CHECK_LE(it->second, std::numeric_limits<int32_t>::max());
  return static_cast<int32_t>(it->second);
}

NimbleStreamBytes NimbleFormatParams::nullStream(
    DataType dataType,
    bool isNulls,
    const FormatData* nestedLengths) {
  // A stream of 0 rows has no chunks. 1 row makes a chunk that is never read.
  const uint32_t numRows = std::max<int32_t>(1, rowBound(nestedLengths));
  std::string encoding;
  EncodingWriter writer(encoding);
  if (!isNulls) {
    // Nullable over 0 non-null values.
    std::string values;
    EncodingWriter valuesWriter(values);
    valuesWriter.prefix(EncodingType::Constant, dataType, 0);
    switch (dataType) { // NOLINT(clang-diagnostic-switch-enum)
      case DataType::Int32:
      case DataType::Uint32:
      case DataType::Float:
      case DataType::String:
        // A String constant is its size and bytes.
        valuesWriter.append<uint32_t>(0);
        break;
      default:
        valuesWriter.append<uint64_t>(0);
        break;
    }
    writer.prefix(EncodingType::Nullable, dataType, numRows);
    writer.append<uint32_t>(static_cast<uint32_t>(values.size()));
    encoding.append(values);
  }
  // The non-null flags.
  writer.prefix(EncodingType::Constant, DataType::Bool, numRows);
  writer.append<uint8_t>(0);
  auto& stream = stripe_->nullStreams.emplace_back();
  EncodingWriter streamWriter(stream);
  streamWriter.append<uint32_t>(static_cast<uint32_t>(encoding.size()));
  streamWriter.append(
      static_cast<uint8_t>(nimble::CompressionType::Uncompressed));
  stream.append(encoding);
  const auto size = stream.size();
  stream.resize(size + NimbleStripe::kStreamPadding, 0);
  return NimbleStreamBytes{.data = std::string_view(stream.data(), size)};
}

std::unique_ptr<FormatSlot> NimbleFormatParams::makeSlot(
    const std::shared_ptr<const dwio::common::TypeWithId>& type,
    const velox::common::ScanSpec& scanSpec,
    OperandId /*operand*/) {
  auto slot = std::make_unique<NimbleSlot>();
  slot->isNested = isNested();
  const auto kind = type->type()->kind();
  if (inMapStream_ != kNoInMap ||
      (nimbleType_ && (nimbleType_->isRow() || nimbleType_->isFlatMap())) ||
      (!nimbleType_ && kind == TypeKind::ROW)) {
    // The stripe has the nulls stream of a struct or flat map below the root
    // if it has nulls. A key of a flat map has an in-map stream unless the
    // key is in all rows. A struct that is not in the file is null.
    slot->role = ColumnRole::kStructNulls;
    if (inMapStream_ >= 0) {
      slot->streamId = inMapStream_;
    } else if (inMapStream_ == kMissingKey) {
      slot->missing = NimbleSlot::Missing::kNoStream;
    } else if (!nimbleType_) {
      slot->missing = NimbleSlot::Missing::kNullStruct;
    } else {
      slot->streamId = nimbleType_->isRow()
          ? nimbleType_->asRow().nullsDescriptor().offset()
          : nimbleType_->asFlatMap().nullsDescriptor().offset();
    }
    return slot;
  }
  if (kind == TypeKind::ARRAY || kind == TypeKind::MAP) {
    VELOX_CHECK(
        !nimbleType_ || nimbleType_->isArray() ||
            nimbleType_->isArrayWithOffsets() || nimbleType_->isMap(),
        "Only arrays and maps are supported in the Wave Nimble reader");
    slot->role = ColumnRole::kLengths;
    slot->kind = WaveTypeKind::INTEGER;
    if (nimbleType_ && nimbleType_->isArrayWithOffsets()) {
      const auto& array = nimbleType_->asArrayWithOffsets();
      slot->streamId = array.offsetsDescriptor().offset();
      slot->arrayLengthsStreamId = array.lengthsDescriptor().offset();
    } else if (nimbleType_) {
      slot->streamId = nimbleType_->isArray()
          ? nimbleType_->asArray().lengthsDescriptor().offset()
          : nimbleType_->asMap().lengthsDescriptor().offset();
    }
    // All rows are null in a stripe without the lengths.
    slot->missing = NimbleSlot::Missing::kNullValues;
    return slot;
  }
  const auto* filter = scanSpec.filter();
  if (slot->isNested) {
    // Keys of maps are not null. Other filters below arrays and maps are not
    // supported.
    VELOX_CHECK(
        !filter || filter->kind() == common::FilterKind::kIsNotNull,
        "Filters below arrays and maps are not supported in the Wave Nimble reader");
    filter = nullptr;
  }
  slot->kind = static_cast<WaveTypeKind>(kind);
  slot->filter = filter;
  if (nimbleType_) {
    slot->streamId = nimbleType_->asScalar().scalarDescriptor().offset();
  }
  // The column is not in the file or has no non-null value in the stripe.
  slot->missing = NimbleSlot::Missing::kNullValues;
  return slot;
}

std::optional<NimbleStreamBytes> NimbleFormatParams::stripeStream(
    const NimbleSlot& slot,
    const FormatData* nestedLengths) {
  std::optional<NimbleStreamBytes> stream;
  if (slot.streamId.has_value()) {
    stream = stripe_->stream(*slot.streamId);
  }
  if (stream) {
    return stream;
  }
  switch (slot.missing) {
    case NimbleSlot::Missing::kNoStream:
      return std::nullopt;
    case NimbleSlot::Missing::kNullStruct:
      return nullStream(DataType::Bool, true, nestedLengths);
    case NimbleSlot::Missing::kNullValues:
      return nullStream(
          slot.role == ColumnRole::kLengths
              ? DataType::Uint32
              : nimbleDataType(static_cast<TypeKind>(slot.kind)),
          false,
          nestedLengths);
  }
  VELOX_UNREACHABLE();
}

void NimbleFormatParams::bindSlot(
    const FormatSlot& slot,
    std::vector<const FormatData*> levels,
    const FormatData* nestedLengths,
    std::unique_ptr<FormatData>& data) {
  VELOX_CHECK_NOT_NULL(stripe_);
  const auto& nimbleSlot = static_cast<const NimbleSlot&>(slot);
  if (!data) {
    data = std::make_unique<NimbleFormatData>(
        nimbleSlot.kind,
        nimbleSlot.filter,
        nimbleSlot.role,
        nimbleSlot.isNested,
        nimbleSlot.arrayLengthsStreamId.has_value());
  }
  std::optional<NimbleStreamBytes> arrayLengths;
  if (nimbleSlot.arrayLengthsStreamId.has_value()) {
    arrayLengths = stripe_->stream(*nimbleSlot.arrayLengthsStreamId);
  }
  VELOX_CHECK_NOT_NULL(data);
  static_cast<NimbleFormatData&>(*data).bind(
      stripe_->numRows,
      stripeStream(nimbleSlot, nestedLengths),
      std::move(levels),
      std::move(arrayLengths),
      pool());
}

namespace {

// Returns the child 'name' of 'row', nullptr if 'row' is nullptr or has no
// child 'name'.
const nimble::Type* FOLLY_NULLABLE
nimbleChild(const nimble::Type* row, const std::string& name, int32_t index) {
  if (!row) {
    return nullptr;
  }
  const auto& names = row->asRow().names();
  // The file type has the children of the Nimble schema in the same order.
  if (index >= 0 && index < names.size() && names[index] == name) {
    return row->asRow().childAt(index).get();
  }
  auto it = std::find(names.begin(), names.end(), name);
  return it == names.end() ? nullptr
                           : row->asRow().childAt(it - names.begin()).get();
}

class NimbleStructColumnReader : public StructColumnReader {
 public:
  NimbleStructColumnReader(
      const TypePtr& requestedType,
      const std::shared_ptr<const dwio::common::TypeWithId>& fileType,
      const nimble::Type* nimbleType,
      NimbleFormatParams& params,
      common::ScanSpec& scanSpec,
      Path& path,
      const DefinesMap& defines,
      bool isRoot)
      : StructColumnReader(
            requestedType,
            fileType,
            structOperand(defines, path, isRoot, params.isNested()),
            params,
            scanSpec,
            isRoot),
        nimbleType_(nimbleType),
        params_(params) {
    params.pushLevel(formatIndex_, LevelRule::kIfNulls);
    addChildren(scanSpec, path, defines);
    params.popLevel();
  }

 protected:
  std::unique_ptr<ColumnReader> makeChild(
      common::ScanSpec& childSpec,
      int32_t fileChildIdx,
      const TypePtr& requestedType,
      const std::shared_ptr<const dwio::common::TypeWithId>& fileType,
      Path& path,
      const DefinesMap& defines) override {
    return NimbleFormatReader::build(
        requestedType,
        fileType,
        fileChildIdx < 0
            ? nullptr
            : nimbleChild(nimbleType_, childSpec.fieldName(), fileChildIdx),
        params_,
        childSpec,
        path,
        defines);
  }

 private:
  const nimble::Type* const nimbleType_;
  NimbleFormatParams& params_;
};

// Reads the values of one key of a flat map. The in-map stream of the key is
// the nulls of the reader. The only child is the value column.
class NimbleFlatMapKeyReader : public StructColumnReader {
 public:
  // 'keyIdx' is -1 for a key that is not in the file. Its values are null.
  NimbleFlatMapKeyReader(
      const TypePtr& valueType,
      const std::shared_ptr<const dwio::common::TypeWithId>& mapFileType,
      const nimble::FlatMapType& flatMap,
      int32_t keyIdx,
      NimbleFormatParams& params,
      common::ScanSpec& valuesSpec,
      std::vector<std::unique_ptr<Subfield::PathElement>>& path,
      const DefinesMap& defines)
      : StructColumnReader(
            valueType,
            mapFileType,
            nullptr,
            withInMap(
                params,
                keyIdx < 0 ? NimbleFormatParams::kMissingKey
                           : static_cast<int32_t>(
                                 flatMap.inMapDescriptorAt(keyIdx).offset())),
            valuesSpec,
            false) {
    params.setInMapStream(NimbleFormatParams::kNoInMap);
    params.pushLevel(formatIndex_, LevelRule::kIfRows);
    addChild(
        NimbleFormatReader::build(
            valueType,
            mapFileType->childAt(1),
            keyIdx < 0 ? nullptr : flatMap.childAt(keyIdx).get(),
            params,
            valuesSpec,
            path,
            defines));
    params.popLevel();
  }

 private:
  static NimbleFormatParams& withInMap(
      NimbleFormatParams& params,
      int32_t streamId) {
    params.setInMapStream(streamId);
    return params;
  }
};

// Returns the key of the map element at the end of 'path' and whether 'path'
// is 'prefix' followed by a subscript.
std::optional<int64_t> subscriptKey(
    const std::vector<std::unique_ptr<Subfield::PathElement>>& path,
    const std::vector<std::unique_ptr<Subfield::PathElement>>& prefix) {
  if (path.size() != prefix.size() + 1) {
    return std::nullopt;
  }
  for (auto i = 0; i < prefix.size(); ++i) {
    if (!(*path[i] == *prefix[i])) {
      return std::nullopt;
    }
  }
  auto* subscript =
      dynamic_cast<const Subfield::LongSubscript*>(path.back().get());
  if (!subscript) {
    return std::nullopt;
  }
  return subscript->index();
}

// Reads a flat map as the struct of the keys that the scan reads. For a flat
// map read as a struct, these are the fields of the requested struct.
// Otherwise these are the keys that the scan defines operands for, e.g.
// element_at(m, 12). The nulls of the flat map are the nulls of the struct.
class NimbleFlatMapColumnReader : public StructColumnReader {
 public:
  NimbleFlatMapColumnReader(
      const TypePtr& requestedType,
      const std::shared_ptr<const dwio::common::TypeWithId>& fileType,
      const nimble::Type& nimbleType,
      NimbleFormatParams& params,
      common::ScanSpec& scanSpec,
      std::vector<std::unique_ptr<Subfield::PathElement>>& path,
      const DefinesMap& defines)
      : StructColumnReader(
            requestedType,
            fileType,
            nullptr,
            params,
            scanSpec,
            false) {
    const auto& flatMap = nimbleType.asFlatMap();
    params.pushLevel(formatIndex_, LevelRule::kIfRows);
    if (requestedType->isRow()) {
      addStructFields(
          flatMap, requestedType->asRow(), params, scanSpec, path, defines);
    } else {
      addSubscripts(flatMap, params, scanSpec, path, defines);
    }
    params.popLevel();
  }

 private:
  void addStructFields(
      const nimble::FlatMapType& flatMap,
      const RowType& requestedRow,
      NimbleFormatParams& params,
      common::ScanSpec& scanSpec,
      std::vector<std::unique_ptr<Subfield::PathElement>>& path,
      const DefinesMap& defines) {
    VELOX_CHECK(
        scanSpec.isFlatMapAsStruct(),
        "A map read as a struct must be a flat map as struct");
    const auto stableChildren = scanSpec.stableChildren();
    for (const auto& childSpec : *stableChildren) {
      const auto& name = childSpec->fieldName();
      auto childIdx = requestedRow.getChildIdxIfExists(name);
      VELOX_CHECK(
          childIdx.has_value(), "No field {} in flat map as struct", name);
      path.push_back(std::make_unique<Subfield::NestedField>(name));
      addChild(
          std::make_unique<NimbleFlatMapKeyReader>(
              requestedRow.childAt(childIdx.value()),
              fileType_,
              flatMap,
              findKey(flatMap, name),
              params,
              *childSpec,
              path,
              defines));
      path.pop_back();
      childSpec->setSubscript(static_cast<int64_t>(children_.size()) - 1);
    }
  }

  void addSubscripts(
      const nimble::FlatMapType& flatMap,
      NimbleFormatParams& params,
      common::ScanSpec& scanSpec,
      std::vector<std::unique_ptr<Subfield::PathElement>>& path,
      const DefinesMap& defines) {
    auto* valuesSpec =
        scanSpec.childByName(common::ScanSpec::kMapValuesFieldName);
    VELOX_CHECK_NOT_NULL(valuesSpec);
    const auto& valueType = requestedType_->childAt(1);
    for (const auto& [value, operand] : defines) {
      if (!value.subfield) {
        continue;
      }
      auto key = subscriptKey(value.subfield->path(), path);
      if (!key.has_value()) {
        continue;
      }
      const auto keyIdx = findKey(flatMap, std::to_string(*key));
      path.push_back(std::make_unique<Subfield::LongSubscript>(*key));
      addChild(
          std::make_unique<NimbleFlatMapKeyReader>(
              valueType,
              fileType_,
              flatMap,
              keyIdx,
              params,
              *valuesSpec,
              path,
              defines));
      path.pop_back();
    }
  }

  // Returns the index of 'key' in 'flatMap', -1 if the file has no 'key'.
  static int32_t findKey(
      const nimble::FlatMapType& flatMap,
      const std::string& key) {
    for (auto i = 0; i < flatMap.childrenCount(); ++i) {
      if (flatMap.nameAt(i) == key) {
        return i;
      }
    }
    return -1;
  }
};

// Reads an array or a map. The children read the elements of the selected
// rows.
class NimbleRepeatedColumnReader : public RepeatedColumnReader {
 public:
  NimbleRepeatedColumnReader(
      const TypePtr& requestedType,
      const std::shared_ptr<const dwio::common::TypeWithId>& fileType,
      const nimble::Type* nimbleType,
      NimbleFormatParams& params,
      common::ScanSpec& scanSpec,
      Path& path,
      const DefinesMap& defines)
      : RepeatedColumnReader(
            requestedType,
            fileType,
            params,
            scanSpec,
            path,
            defines),
        nimbleType_(nimbleType),
        params_(params) {
    addElements(params, scanSpec, path, defines);
  }

 protected:
  std::unique_ptr<ColumnReader> makeChild(
      common::ScanSpec& childSpec,
      int32_t fileChildIdx,
      const TypePtr& requestedType,
      const std::shared_ptr<const dwio::common::TypeWithId>& fileType,
      Path& path,
      const DefinesMap& defines) override {
    const nimble::Type* child = nullptr;
    if (nimbleType_ && nimbleType_->isArray()) {
      child = nimbleType_->asArray().elements().get();
    } else if (nimbleType_ && nimbleType_->isArrayWithOffsets()) {
      child = nimbleType_->asArrayWithOffsets().elements().get();
    } else if (nimbleType_) {
      const auto& map = nimbleType_->asMap();
      child = fileChildIdx == 0 ? map.keys().get() : map.values().get();
    }
    // NOLINTNEXTLINE(facebook-hte-NullableDereference)
    return NimbleFormatReader::build(
        requestedType, fileType, child, params_, childSpec, path, defines);
  }

 private:
  const nimble::Type* const nimbleType_;
  NimbleFormatParams& params_;
};

} // namespace

// static
std::unique_ptr<ColumnReader> NimbleFormatReader::build(
    const TypePtr& requestedType,
    const std::shared_ptr<const dwio::common::TypeWithId>& fileType,
    const nimble::Type* nimbleType,
    NimbleFormatParams& params,
    common::ScanSpec& scanSpec,
    std::vector<std::unique_ptr<Subfield::PathElement>>& path,
    const DefinesMap& defines,
    bool isRoot) {
  params.setNimbleType(nimbleType);
  switch (fileType->type()->kind()) { // NOLINT(clang-diagnostic-switch-enum)
    case TypeKind::TINYINT:
    case TypeKind::SMALLINT:
    case TypeKind::INTEGER:
    case TypeKind::BIGINT:
    case TypeKind::REAL:
    case TypeKind::DOUBLE:
    case TypeKind::VARCHAR:
    case TypeKind::VARBINARY:
      VELOX_CHECK(!nimbleType || nimbleType->isScalar());
      return std::make_unique<ColumnReader>(
          requestedType,
          fileType,
          ColumnReader::scalarOperand(defines, path, params),
          params,
          scanSpec);
    case TypeKind::ARRAY:
      VELOX_CHECK(
          !nimbleType || nimbleType->isArray() ||
              nimbleType->isArrayWithOffsets(),
          "Only arrays and arrays with offsets are supported in the Wave Nimble reader");
      return std::make_unique<NimbleRepeatedColumnReader>(
          requestedType, fileType, nimbleType, params, scanSpec, path, defines);
    case TypeKind::ROW:
      VELOX_CHECK(!nimbleType || nimbleType->isRow());
      return std::make_unique<NimbleStructColumnReader>(
          requestedType,
          fileType,
          nimbleType,
          params,
          scanSpec,
          path,
          defines,
          isRoot);
    case TypeKind::MAP:
      if (!nimbleType || nimbleType->isMap()) {
        VELOX_CHECK(
            requestedType->isMap(),
            "Maps read as structs must be flat maps in the Wave Nimble reader");
        return std::make_unique<NimbleRepeatedColumnReader>(
            requestedType,
            fileType,
            nimbleType,
            params,
            scanSpec,
            path,
            defines);
      }
      VELOX_CHECK(
          nimbleType->isFlatMap(),
          "Only maps and flat maps are supported in the Wave Nimble reader");
      VELOX_CHECK(
          !params.isNested(),
          "Flat maps below arrays and maps are not supported in the Wave Nimble reader");
      return std::make_unique<NimbleFlatMapColumnReader>(
          requestedType,
          fileType,
          *nimbleType,
          params,
          scanSpec,
          path,
          defines);
    default:
      VELOX_NYI(
          "Type not supported in the Wave Nimble reader: {}",
          fileType->type()->toString());
  }
}

// static
bool NimbleFormatReader::isKeySelected(
    const common::ScanSpec* scanSpec,
    const std::string& key) {
  if (!scanSpec) {
    return true;
  }
  if (scanSpec->isFlatMapAsStruct()) {
    return scanSpec->childByName(key) != nullptr;
  }
  auto* keysSpec = scanSpec->childByName(common::ScanSpec::kMapKeysFieldName);
  if (!keysSpec || !keysSpec->filter()) {
    return true;
  }
  const auto* filter = keysSpec->filter();
  if (auto value = folly::tryTo<int64_t>(key); value.hasValue()) {
    return filter->testInt64(value.value());
  }
  return filter->testBytes(key.data(), static_cast<int32_t>(key.size()));
}

// static
void NimbleFormatReader::addStreamIds(
    const nimble::Type& type,
    const common::ScanSpec* scanSpec,
    std::vector<uint32_t>& streamIds) {
  auto child = [&](const std::string& name) -> const common::ScanSpec* {
    return scanSpec ? scanSpec->childByName(name) : nullptr;
  };
  if (type.isScalar()) {
    streamIds.push_back(type.asScalar().scalarDescriptor().offset());
    return;
  }
  if (type.isArray()) {
    streamIds.push_back(type.asArray().lengthsDescriptor().offset());
    addStreamIds(
        *type.asArray().elements(),
        child(common::ScanSpec::kArrayElementsFieldName),
        streamIds);
    return;
  }
  if (type.isArrayWithOffsets()) {
    const auto& array = type.asArrayWithOffsets();
    streamIds.push_back(array.offsetsDescriptor().offset());
    streamIds.push_back(array.lengthsDescriptor().offset());
    addStreamIds(
        *array.elements(),
        child(common::ScanSpec::kArrayElementsFieldName),
        streamIds);
    return;
  }
  if (type.isMap()) {
    streamIds.push_back(type.asMap().lengthsDescriptor().offset());
    addStreamIds(
        *type.asMap().keys(),
        child(common::ScanSpec::kMapKeysFieldName),
        streamIds);
    addStreamIds(
        *type.asMap().values(),
        child(common::ScanSpec::kMapValuesFieldName),
        streamIds);
    return;
  }
  if (type.isFlatMap()) {
    const auto& flatMap = type.asFlatMap();
    streamIds.push_back(flatMap.nullsDescriptor().offset());
    const bool asStruct = scanSpec && scanSpec->isFlatMapAsStruct();
    for (auto i = 0; i < flatMap.childrenCount(); ++i) {
      const auto& key = flatMap.nameAt(i);
      if (!isKeySelected(scanSpec, key)) {
        continue;
      }
      streamIds.push_back(flatMap.inMapDescriptorAt(i).offset());
      addStreamIds(
          *flatMap.childAt(i),
          asStruct ? child(key) : child(common::ScanSpec::kMapValuesFieldName),
          streamIds);
    }
    return;
  }
  VELOX_CHECK(
      type.isRow(),
      "Only scalars, structs, arrays and maps are supported in Wave Nimble");
  const auto& row = type.asRow();
  streamIds.push_back(row.nullsDescriptor().offset());
  for (auto i = 0; i < row.childrenCount(); ++i) {
    const common::ScanSpec* childSpec = nullptr;
    if (scanSpec) {
      childSpec = scanSpec->childByName(row.nameAt(i));
      if (!childSpec) {
        // The reader reads only the fields in the ScanSpec.
        continue;
      }
    }
    // NOLINTNEXTLINE(facebook-hte-NullableDereference)
    addStreamIds(*row.childAt(i), childSpec, streamIds);
  }
}

} // namespace facebook::velox::wave
