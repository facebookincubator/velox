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
#include "velox/serializers/ArrowSerializer.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#include <arrow/buffer.h>
#include <arrow/c/bridge.h>
#include <arrow/io/memory.h>
#include <arrow/ipc/options.h>
#include <arrow/ipc/reader.h>
#include <arrow/ipc/writer.h>
#include <arrow/record_batch.h>
#include <arrow/result.h>
#include <folly/Range.h>
#include <folly/ScopeGuard.h>
#include <folly/io/IOBuf.h>

#include "velox/buffer/Buffer.h"
#include "velox/common/base/Exceptions.h"
#include "velox/vector/ComplexVector.h"
#include "velox/vector/arrow/Bridge.h"

namespace facebook::velox::serializer::arrow {
namespace {

// Arrow IPC pads buffers to 8-byte boundaries relative to the stream start, and
// Velox Buffer requires bitmaps and 64-bit scalars to start 8-byte aligned.
constexpr uintptr_t kArrowBufferAlignment{8};
constexpr size_t kArrowIpcHeaderOverhead{1'024};
constexpr size_t kArrowIpcColumnOverhead{64};

// Adds 'bytes' to '*size', saturating at INT32_MAX so wide vectors or large
// ranges cannot overflow vector_size_t.
void addSaturatedSize(vector_size_t* size, uint64_t bytes) {
  constexpr uint64_t kMaxSize = std::numeric_limits<vector_size_t>::max();
  const auto current = static_cast<uint64_t>(std::max<vector_size_t>(*size, 0));
  if (bytes >= kMaxSize - current) {
    *size = std::numeric_limits<vector_size_t>::max();
  } else {
    *size = static_cast<vector_size_t>(current + bytes);
  }
}

// Estimates average serialized bytes per row from the vector's flat size,
// rounding up so non-empty vectors estimate at least one byte per row.
size_t estimateBytesPerRow(const BaseVector& vector) {
  const auto numRows = vector.size();
  if (numRows == 0) {
    return 0;
  }
  const auto estimatedFlatSize = vector.estimateFlatSize();
  return estimatedFlatSize / numRows + (estimatedFlatSize % numRows != 0);
}

// Adapts a Velox OutputStream to an arrow::io::OutputStream so Arrow IPC writes
// flow directly into the Velox output without an intermediate buffer.
class VeloxArrowOutputStream : public ::arrow::io::OutputStream {
 public:
  explicit VeloxArrowOutputStream(velox::OutputStream* sink) : sink_(sink) {}

  ::arrow::Status Write(const void* data, int64_t nbytes) override {
    if (closed_) {
      return ::arrow::Status::Invalid(
          "Cannot write to closed VeloxArrowOutputStream.");
    }
    if (nbytes < 0) {
      return ::arrow::Status::Invalid("Write byte count must be non-negative.");
    }
    if (nbytes > 0) {
      sink_->write(reinterpret_cast<const char*>(data), nbytes);
      position_ += nbytes;
    }
    return ::arrow::Status::OK();
  }

  ::arrow::Result<int64_t> Tell() const override {
    return position_;
  }

  ::arrow::Status Close() override {
    closed_ = true;
    return ::arrow::Status::OK();
  }

  bool closed() const override {
    return closed_;
  }

 private:
  velox::OutputStream* const sink_;

  int64_t position_{0};

  bool closed_{false};
};

// Returns true if 'ranges' cover [0, vectorSize) contiguously in order,
// allowing export without copying into a compacted vector.
bool rangesCoverVector(
    const folly::Range<const IndexRange*>& ranges,
    vector_size_t vectorSize) {
  vector_size_t nextRow{0};
  for (const auto& range : ranges) {
    if (range.begin != nextRow) {
      return false;
    }
    nextRow += range.size;
  }
  return nextRow == vectorSize;
}

// Verifies that every range in 'ranges' lies within [0, vectorSize].
void validateRanges(
    const folly::Range<const IndexRange*>& ranges,
    vector_size_t vectorSize) {
  for (const auto& range : ranges) {
    VELOX_CHECK_GE(range.begin, 0, "IndexRange begin must be non-negative.");
    VELOX_CHECK_GE(range.size, 0, "IndexRange size must be non-negative.");
    VELOX_CHECK_LE(
        range.begin,
        vectorSize - range.size,
        "IndexRange exceeds vector size.");
  }
}

// Returns true if 'vector' has any top-level row null bit set within 'ranges'.
bool hasNullInRanges(
    const RowVector& vector,
    const folly::Range<const IndexRange*>& ranges) {
  const auto* rawNulls = vector.rawNulls();
  if (rawNulls == nullptr) {
    return false;
  }
  for (const auto& range : ranges) {
    if (range.size > 0 &&
        !bits::isAllSet(
            rawNulls, range.begin, range.begin + range.size, bits::kNotNull)) {
      return true;
    }
  }
  return false;
}

// Loads any lazy children and strips an all-valid row-level nulls buffer so
// 'vector' can be exported directly as an Arrow RecordBatch.
RowVectorPtr prepareFullVectorForExport(
    const RowVectorPtr& vector,
    memory::MemoryPool* pool) {
  const auto numChildren = static_cast<column_index_t>(vector->childrenSize());
  bool hasLazyChild{false};
  for (column_index_t i = 0; i < numChildren; ++i) {
    const auto& child = vector->childAt(i);
    if (child != nullptr && (child->isLazy() || isLazyNotLoaded(*child))) {
      hasLazyChild = true;
      break;
    }
  }
  if (!hasLazyChild && vector->nulls() == nullptr) {
    return vector;
  }

  std::vector<VectorPtr> loadedChildren;
  loadedChildren.reserve(numChildren);
  for (column_index_t i = 0; i < numChildren; ++i) {
    loadedChildren.push_back(
        BaseVector::loadedVectorShared(vector->childAt(i)));
  }
  return std::make_shared<RowVector>(
      pool,
      vector->type(),
      BufferPtr{},
      vector->size(),
      std::move(loadedChildren));
}

// Validates 'ranges', rejects row-level nulls within the selected rows, and
// returns either 'vector' ready for direct export or a compacted copy of the
// selected ranges.
RowVectorPtr extractRanges(
    const RowVectorPtr& vector,
    const folly::Range<const IndexRange*>& ranges,
    memory::MemoryPool* pool) {
  validateRanges(ranges, vector->size());
  VELOX_CHECK(
      !hasNullInRanges(*vector, ranges),
      "Arrow IPC serializer does not support row-level RowVector nulls.");

  if (rangesCoverVector(ranges, vector->size())) {
    return prepareFullVectorForExport(vector, pool);
  }

  vector_size_t totalRows{0};
  std::vector<BaseVector::CopyRange> copyRanges;
  copyRanges.reserve(ranges.size());
  for (const auto& range : ranges) {
    if (range.size == 0) {
      continue;
    }
    copyRanges.push_back(
        BaseVector::CopyRange{range.begin, totalRows, range.size});
    totalRows += range.size;
  }

  auto rowType = asRowType(vector->type());
  const auto numChildren = static_cast<column_index_t>(vector->childrenSize());
  std::vector<VectorPtr> children;
  children.reserve(numChildren);
  for (column_index_t columnIndex = 0; columnIndex < numChildren;
       ++columnIndex) {
    const auto& loadedChild =
        BaseVector::loadedVectorShared(vector->childAt(columnIndex));
    auto newChild = BaseVector::create(loadedChild->type(), totalRows, pool);
    if (!copyRanges.empty()) {
      newChild->copyRanges(loadedChild.get(), copyRanges);
    }
    children.push_back(std::move(newChild));
  }

  return std::make_shared<RowVector>(
      pool, rowType, BufferPtr{}, totalRows, std::move(children));
}

// Exports the selected 'ranges' of 'vector' through the Arrow C Data Interface
// and writes a single-batch Arrow IPC stream to 'stream'.
void serializeToArrowIpc(
    const RowVectorPtr& vector,
    const folly::Range<const IndexRange*>& ranges,
    memory::MemoryPool* pool,
    OutputStream* stream) {
  auto toSerialize = extractRanges(vector, ranges, pool);

  ArrowArray arrowArray{};
  ArrowSchema arrowSchema{};
  auto releaseArrowArray = folly::makeGuard([&]() {
    if (arrowArray.release != nullptr) {
      arrowArray.release(&arrowArray);
    }
  });
  auto releaseArrowSchema = folly::makeGuard([&]() {
    if (arrowSchema.release != nullptr) {
      arrowSchema.release(&arrowSchema);
    }
  });
  exportToArrow(toSerialize, arrowArray, pool);
  exportToArrow(toSerialize, arrowSchema);

  auto batch = ::arrow::ImportRecordBatch(&arrowArray, &arrowSchema);
  if (!batch.ok()) {
    VELOX_FAIL("Arrow ImportRecordBatch failed: {}", batch.status().ToString());
  }
  releaseArrowArray.dismiss();
  releaseArrowSchema.dismiss();

  auto writeOptions = ::arrow::ipc::IpcWriteOptions::Defaults();
  writeOptions.use_threads = false;

  auto sink = std::make_shared<VeloxArrowOutputStream>(stream);
  auto writer =
      ::arrow::ipc::MakeStreamWriter(sink, (*batch)->schema(), writeOptions);
  VELOX_CHECK(
      writer.ok(),
      "Arrow MakeStreamWriter failed: {}",
      writer.status().ToString());
  auto writeStatus = (*writer)->WriteRecordBatch(**batch);
  VELOX_CHECK(
      writeStatus.ok(),
      "Arrow WriteRecordBatch failed: {}",
      writeStatus.ToString());
  auto closeStatus = (*writer)->Close();
  VELOX_CHECK(
      closeStatus.ok(),
      "Arrow writer Close failed: {}",
      closeStatus.ToString());
}

// Serializes a RowVector subset into a single-batch Arrow IPC stream in one
// pass.
class ArrowBatchVectorSerializer : public BatchVectorSerializer {
 public:
  ArrowBatchVectorSerializer(memory::MemoryPool* pool, VectorSerde* serde)
      : pool_(pool), serde_(serde) {}

  void serialize(
      const RowVectorPtr& vector,
      const folly::Range<const IndexRange*>& ranges,
      Scratch& /*scratch*/,
      OutputStream* stream) override {
    serializeToArrowIpc(vector, ranges, pool_, stream);
  }

  void estimateSerializedSize(
      VectorPtr vector,
      const folly::Range<const IndexRange*>& ranges,
      vector_size_t** sizes,
      Scratch& scratch) override {
    serde_->estimateSerializedSize(vector.get(), ranges, sizes, scratch);
  }

 private:
  memory::MemoryPool* const pool_;

  VectorSerde* const serde_;
};

// Accumulates appended row ranges eagerly into owned column vectors and writes
// a single-batch Arrow IPC stream on flush().
class ArrowIterativeVectorSerializer : public IterativeVectorSerializer {
 public:
  ArrowIterativeVectorSerializer(RowTypePtr type, StreamArena* streamArena)
      : type_(std::move(type)), pool_(streamArena->pool()) {}

  void append(
      const RowVectorPtr& vector,
      const folly::Range<const IndexRange*>& ranges,
      Scratch& /*scratch*/) override {
    VELOX_CHECK(
        vector->type()->equivalent(*type_),
        "Arrow IPC serializer type mismatch: expected {}, got {}.",
        type_->toString(),
        vector->type()->toString());
    validateRanges(ranges, vector->size());
    VELOX_CHECK(
        !hasNullInRanges(*vector, ranges),
        "Arrow IPC serializer does not support row-level RowVector nulls.");

    vector_size_t addedRows{0};
    std::vector<BaseVector::CopyRange> copyRanges;
    copyRanges.reserve(ranges.size());
    for (const auto& range : ranges) {
      if (range.size == 0) {
        continue;
      }
      copyRanges.push_back(
          BaseVector::CopyRange{
              range.begin,
              numRows_ + addedRows,
              range.size,
          });
      addedRows += range.size;
    }
    if (addedRows == 0) {
      return;
    }

    const auto numChildren = type_->size();
    std::vector<VectorPtr> loadedSources;
    loadedSources.reserve(numChildren);
    for (uint32_t columnIndex = 0; columnIndex < numChildren; ++columnIndex) {
      loadedSources.push_back(
          BaseVector::loadedVectorShared(vector->childAt(columnIndex)));
    }

    auto rollbackColumns = folly::makeGuard([&]() {
      if (numRows_ == 0) {
        columns_.clear();
      } else {
        for (auto& column : columns_) {
          if (column != nullptr && column->size() > numRows_) {
            column->resize(numRows_);
          }
        }
      }
    });

    if (columns_.empty()) {
      columns_.resize(numChildren);
      for (uint32_t columnIndex = 0; columnIndex < numChildren; ++columnIndex) {
        columns_[columnIndex] =
            BaseVector::create(type_->childAt(columnIndex), addedRows, pool_);
      }
    } else {
      for (uint32_t columnIndex = 0; columnIndex < numChildren; ++columnIndex) {
        columns_[columnIndex]->resize(numRows_ + addedRows);
      }
    }

    for (size_t columnIndex = 0; columnIndex < loadedSources.size();
         ++columnIndex) {
      columns_[columnIndex]->copyRanges(
          loadedSources[columnIndex].get(), copyRanges);
    }
    numRows_ += addedRows;
    rollbackColumns.dismiss();
  }

  void append(
      const RowVectorPtr& vector,
      const folly::Range<const vector_size_t*>& rows,
      Scratch& scratch) override {
    if (rows.empty()) {
      return;
    }
    std::vector<IndexRange> ranges;
    ranges.reserve(rows.size());
    vector_size_t rangeStart = rows[0];
    vector_size_t rangeSize{1};
    for (size_t i = 1; i < rows.size(); ++i) {
      if (rows[i] == rangeStart + rangeSize) {
        ++rangeSize;
      } else {
        ranges.push_back(IndexRange{rangeStart, rangeSize});
        rangeStart = rows[i];
        rangeSize = 1;
      }
    }
    ranges.push_back(IndexRange{rangeStart, rangeSize});
    append(vector, folly::Range(ranges.data(), ranges.size()), scratch);
  }

  bool supportsAppendRows() const override {
    return true;
  }

  size_t maxSerializedSize() const override {
    size_t estimatedBytes{0};
    for (const auto& column : columns_) {
      estimatedBytes += column->estimateFlatSize();
    }
    return kArrowIpcHeaderOverhead + type_->size() * kArrowIpcColumnOverhead +
        estimatedBytes;
  }

  void flush(OutputStream* stream) override {
    const auto numRows = numRows_;
    auto columns = std::move(columns_);
    clear();

    if (numRows == 0) {
      auto empty = BaseVector::create<RowVector>(type_, 0, pool_);
      IndexRange fullRange{0, 0};
      serializeToArrowIpc(empty, folly::Range(&fullRange, 1), pool_, stream);
      return;
    }

    auto merged = std::make_shared<RowVector>(
        pool_, type_, BufferPtr{}, numRows, std::move(columns));

    IndexRange fullRange{0, numRows};
    serializeToArrowIpc(merged, folly::Range(&fullRange, 1), pool_, stream);
  }

  void clear() override {
    columns_.clear();
    numRows_ = 0;
  }

 private:
  const RowTypePtr type_;

  memory::MemoryPool* const pool_;

  std::vector<VectorPtr> columns_;

  vector_size_t numRows_{0};
};

// Retains a Velox BufferPtr as an arrow::Buffer so copied or streamed Arrow
// IPC payloads are accounted against the caller's Velox memory pool.
class VeloxArrowBuffer : public ::arrow::Buffer {
 public:
  explicit VeloxArrowBuffer(BufferPtr buffer)
      : ::arrow::Buffer(nullptr, 0), ownedBuf_(std::move(buffer)) {
    data_ = ownedBuf_->as<uint8_t>();
    size_ = static_cast<int64_t>(ownedBuf_->size());
    capacity_ = size_;
  }

  ~VeloxArrowBuffer() override = default;

  VeloxArrowBuffer(const VeloxArrowBuffer&) = delete;
  VeloxArrowBuffer& operator=(const VeloxArrowBuffer&) = delete;
  VeloxArrowBuffer(VeloxArrowBuffer&&) = delete;
  VeloxArrowBuffer& operator=(VeloxArrowBuffer&&) = delete;

 private:
  BufferPtr ownedBuf_;
};

// Adapts a Velox ByteInputStream to an arrow::io::InputStream so Arrow's IPC
// stream reader consumes only up to the stream's EOS marker without draining
// trailing pages.
class VeloxArrowInputStream : public ::arrow::io::InputStream {
 public:
  VeloxArrowInputStream(
      velox::ByteInputStream* source,
      velox::memory::MemoryPool* pool)
      : source_(source), pool_(pool) {}

  ::arrow::Result<int64_t> Read(int64_t nbytes, void* out) override {
    if (closed_) {
      return ::arrow::Status::Invalid(
          "Cannot read from closed VeloxArrowInputStream.");
    }
    if (nbytes < 0) {
      return ::arrow::Status::Invalid("Read byte count must be non-negative.");
    }
    const auto toRead =
        std::min<size_t>(static_cast<size_t>(nbytes), source_->remainingSize());
    if (toRead == 0) {
      return 0;
    }
    if (toRead > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
      return ::arrow::Status::Invalid(
          "Arrow IPC read chunk exceeds INT32_MAX.");
    }
    source_->readBytes(
        reinterpret_cast<uint8_t*>(out), static_cast<int32_t>(toRead));
    position_ += static_cast<int64_t>(toRead);
    return static_cast<int64_t>(toRead);
  }

  ::arrow::Result<std::shared_ptr<::arrow::Buffer>> Read(
      int64_t nbytes) override {
    if (closed_) {
      return ::arrow::Status::Invalid(
          "Cannot read from closed VeloxArrowInputStream.");
    }
    if (nbytes < 0) {
      return ::arrow::Status::Invalid("Read byte count must be non-negative.");
    }
    const auto toRead =
        std::min<size_t>(static_cast<size_t>(nbytes), source_->remainingSize());
    if (toRead > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
      return ::arrow::Status::Invalid(
          "Arrow IPC read chunk exceeds INT32_MAX.");
    }
    auto buffer = AlignedBuffer::allocate<uint8_t>(toRead, pool_);
    if (toRead > 0) {
      source_->readBytes(
          buffer->asMutable<uint8_t>(), static_cast<int32_t>(toRead));
      position_ += static_cast<int64_t>(toRead);
    }
    return std::make_shared<VeloxArrowBuffer>(std::move(buffer));
  }

  ::arrow::Result<int64_t> Tell() const override {
    if (closed_) {
      return ::arrow::Status::Invalid(
          "Cannot tell on closed VeloxArrowInputStream.");
    }
    return position_;
  }

  ::arrow::Status Close() override {
    closed_ = true;
    return ::arrow::Status::OK();
  }

  bool closed() const override {
    return closed_;
  }

 private:
  velox::ByteInputStream* const source_;

  velox::memory::MemoryPool* const pool_;

  int64_t position_{0};

  bool closed_{false};
};

// Parses a single-batch Arrow IPC stream from 'inputStream' and imports it as
// a Velox RowVector.
RowVectorPtr deserializeFromStream(
    const std::shared_ptr<::arrow::io::InputStream>& inputStream,
    velox::memory::MemoryPool* pool,
    const RowTypePtr& type) {
  auto readOptions = ::arrow::ipc::IpcReadOptions::Defaults();
  readOptions.use_threads = false;
  auto reader =
      ::arrow::ipc::RecordBatchStreamReader::Open(inputStream, readOptions);
  VELOX_CHECK(
      reader.ok(),
      "Arrow IPC reader open failed: {}",
      reader.status().ToString());

  std::shared_ptr<::arrow::RecordBatch> batch;
  auto readStatus = (*reader)->ReadNext(&batch);
  VELOX_CHECK(
      readStatus.ok(), "Arrow IPC ReadNext failed: {}", readStatus.ToString());
  VELOX_CHECK_NOT_NULL(batch, "Arrow IPC stream contained no record batches.");

  std::shared_ptr<::arrow::RecordBatch> extraBatch;
  readStatus = (*reader)->ReadNext(&extraBatch);
  VELOX_CHECK(
      readStatus.ok(), "Arrow IPC ReadNext failed: {}", readStatus.ToString());
  VELOX_CHECK_NULL(
      extraBatch,
      "Arrow IPC stream contains multiple record batches, which ArrowVectorSerde does not support.");

  ArrowArray arrowArray{};
  ArrowSchema arrowSchema{};
  auto releaseArrowArray = folly::makeGuard([&]() {
    if (arrowArray.release != nullptr) {
      arrowArray.release(&arrowArray);
    }
  });
  auto releaseArrowSchema = folly::makeGuard([&]() {
    if (arrowSchema.release != nullptr) {
      arrowSchema.release(&arrowSchema);
    }
  });
  auto exportStatus =
      ::arrow::ExportRecordBatch(*batch, &arrowArray, &arrowSchema);
  if (!exportStatus.ok()) {
    VELOX_FAIL("Arrow ExportRecordBatch failed: {}", exportStatus.ToString());
  }

  auto imported = importFromArrowAsOwner(arrowSchema, arrowArray, pool);
  releaseArrowArray.dismiss();
  releaseArrowSchema.dismiss();
  auto importedRow = std::dynamic_pointer_cast<RowVector>(imported);
  VELOX_CHECK_NOT_NULL(
      importedRow, "Arrow IPC deserialized data is not a RowVector.");
  VELOX_CHECK(
      importedRow->type()->equivalent(*type),
      "Arrow IPC schema mismatch: expected {}, got {}.",
      type->toString(),
      importedRow->type()->toString());

  return std::make_shared<RowVector>(
      pool,
      type,
      importedRow->nulls(),
      importedRow->size(),
      importedRow->children());
}

// Retains a single contiguous, refcounted folly::IOBuf as an arrow::Buffer.
class IOBufArrowBuffer : public ::arrow::Buffer {
 public:
  explicit IOBufArrowBuffer(const folly::IOBuf& ioBuf)
      : ::arrow::Buffer(nullptr, 0), ownedBuf_(ioBuf.cloneOneAsValue()) {
    data_ = ownedBuf_.data();
    size_ = static_cast<int64_t>(ownedBuf_.length());
    capacity_ = size_;
  }

  ~IOBufArrowBuffer() override = default;

  IOBufArrowBuffer(const IOBufArrowBuffer&) = delete;
  IOBufArrowBuffer& operator=(const IOBufArrowBuffer&) = delete;
  IOBufArrowBuffer(IOBufArrowBuffer&&) = delete;
  IOBufArrowBuffer& operator=(IOBufArrowBuffer&&) = delete;

 private:
  folly::IOBuf ownedBuf_;
};

// Wraps a contiguous, managed, 8-byte aligned IOBuf without copying; otherwise
// copies the IOBuf chain into an aligned Velox buffer accounted against 'pool'.
std::shared_ptr<::arrow::Buffer> wrapIOBufAsArrowBuffer(
    const folly::IOBuf& source,
    size_t totalLength,
    velox::memory::MemoryPool* pool) {
  const bool isAligned =
      (reinterpret_cast<uintptr_t>(source.data()) % kArrowBufferAlignment) == 0;
  if (!source.isChained() && source.isManaged() && isAligned) {
    return std::make_shared<IOBufArrowBuffer>(source);
  }

  VELOX_CHECK_LE(
      totalLength,
      static_cast<size_t>(std::numeric_limits<int64_t>::max()),
      "Arrow IPC payload too large: {}",
      totalLength);
  auto buffer = AlignedBuffer::allocate<uint8_t>(totalLength, pool);
  auto* destination = buffer->asMutable<uint8_t>();
  size_t copyOffset{0};
  for (const auto& range : source) {
    if (!range.empty()) {
      std::memcpy(destination + copyOffset, range.data(), range.size());
      copyOffset += range.size();
    }
  }
  return std::make_shared<VeloxArrowBuffer>(std::move(buffer));
}

} // namespace

void ArrowVectorSerde::estimateSerializedSize(
    const BaseVector* vector,
    const folly::Range<const IndexRange*>& ranges,
    vector_size_t** sizes,
    Scratch& /*scratch*/) {
  VELOX_CHECK_NOT_NULL(vector);
  const auto bytesPerRow = estimateBytesPerRow(*vector);
  for (size_t i = 0; i < ranges.size(); ++i) {
    if (ranges[i].size <= 0 || bytesPerRow == 0) {
      continue;
    }
    const auto numRows = static_cast<uint64_t>(ranges[i].size);
    const auto rangeBytes =
        numRows > std::numeric_limits<uint64_t>::max() / bytesPerRow
        ? std::numeric_limits<uint64_t>::max()
        : numRows * bytesPerRow;
    addSaturatedSize(sizes[i], rangeBytes);
  }
}

void ArrowVectorSerde::estimateSerializedSize(
    const BaseVector* vector,
    const folly::Range<const vector_size_t*>& rows,
    vector_size_t** sizes,
    Scratch& /*scratch*/) {
  VELOX_CHECK_NOT_NULL(vector);
  const auto bytesPerRow = estimateBytesPerRow(*vector);
  for (size_t i = 0; i < rows.size(); ++i) {
    addSaturatedSize(sizes[i], bytesPerRow);
  }
}

std::unique_ptr<IterativeVectorSerializer>
ArrowVectorSerde::createIterativeSerializer(
    RowTypePtr type,
    int32_t /*numRows*/,
    StreamArena* streamArena,
    const Options* /*options*/) {
  return std::make_unique<ArrowIterativeVectorSerializer>(
      std::move(type), streamArena);
}

std::unique_ptr<BatchVectorSerializer> ArrowVectorSerde::createBatchSerializer(
    memory::MemoryPool* pool,
    const Options* /*options*/) {
  return std::make_unique<ArrowBatchVectorSerializer>(pool, this);
}

void ArrowVectorSerde::deserialize(
    ByteInputStream* source,
    velox::memory::MemoryPool* pool,
    RowTypePtr type,
    RowVectorPtr* result,
    const Options* /*options*/) {
  VELOX_CHECK_GT(
      source->remainingSize(), 0, "Empty input to Arrow IPC deserializer.");
  auto inputStream = std::make_shared<VeloxArrowInputStream>(source, pool);
  *result = deserializeFromStream(inputStream, pool, type);
}

void ArrowVectorSerde::deserialize(
    const folly::IOBuf& source,
    velox::memory::MemoryPool* pool,
    RowTypePtr type,
    RowVectorPtr* result,
    const Options* /*options*/) {
  const auto totalLength = source.computeChainDataLength();
  VELOX_CHECK_GT(totalLength, 0, "Empty input to Arrow IPC deserializer.");

  auto arrowBuffer = wrapIOBufAsArrowBuffer(source, totalLength, pool);
  auto bufferReader = std::make_shared<::arrow::io::BufferReader>(arrowBuffer);
  auto output = deserializeFromStream(bufferReader, pool, type);
  const auto positionResult = bufferReader->Tell();
  VELOX_CHECK(
      positionResult.ok(),
      "Arrow BufferReader Tell failed: {}",
      positionResult.status().ToString());
  VELOX_CHECK_EQ(
      *positionResult,
      arrowBuffer->size(),
      "Arrow IPC stream contains unexpected trailing bytes.");
  *result = std::move(output);
}

void ArrowVectorSerde::registerVectorSerde() {
  velox::registerVectorSerde(std::make_unique<ArrowVectorSerde>());
}

void ArrowVectorSerde::registerNamedVectorSerde() {
  velox::registerNamedVectorSerde(
      std::string(kSerdeName), std::make_unique<ArrowVectorSerde>());
}

void ArrowVectorSerde::tryRegisterNamedVectorSerde() {
  if (!velox::isRegisteredNamedVectorSerde(std::string(kSerdeName))) {
    registerNamedVectorSerde();
  }
}

void ArrowVectorSerde::registerVectorSerdeFactory() {
  velox::registerVectorSerdeFactory(
      kSerdeName, [] { return std::make_unique<ArrowVectorSerde>(); });
}

} // namespace facebook::velox::serializer::arrow
