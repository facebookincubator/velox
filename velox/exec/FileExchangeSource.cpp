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

#include "velox/exec/FileExchangeSource.h"

#include <mutex>

#include <folly/hash/Checksum.h>
#include <folly/hash/Hash.h>
#include <folly/io/IOBuf.h>
#include "velox/common/base/Exceptions.h"
#include "velox/common/future/VeloxPromise.h"
#include "velox/exec/FileExchangeFormat.h"
#include "velox/serializers/PrestoSerializer.h"

namespace facebook::velox::exec {

FileExchangeSource::FileExchangeSource(
    const std::string& taskId,
    int32_t destination,
    std::shared_ptr<ExchangeQueue> queue,
    memory::MemoryPool* pool)
    : ExchangeSource(taskId, destination, queue, pool) {
  auto outputFile = file_exchange::ExchangeOutputFile::deserialize(taskId);
  filePath_ = std::move(outputFile.path);
  expectedFileSize_ = outputFile.size;
  expectedChecksum_ = outputFile.checksum;
  readEnd_ = expectedFileSize_;
  if (outputFile.chunkRange.has_value()) {
    const auto [first, end] = outputFile.chunkRange.value();
    fileBytesRead_ = outputFile.chunks[first].offset;
    readEnd_ = outputFile.chunkEnd(end - 1);
    pageIndex_ = outputFile.chunks[first].firstPage;
    currentChunk_ = first;
    chunkRangeEnd_ = end;
    chunks_ = std::move(outputFile.chunks);
  }
  subset_ = std::move(outputFile.subset);
  if (subset_.has_value() &&
      subset_->way == file_exchange::ExchangeRowSubset::Way::kHash2 &&
      subset_->numParts > 1) {
    keyFilter_ = std::make_shared<KeyHashPartFilter>(
        std::vector<column_index_t>(
            subset_->keyChannels.begin(), subset_->keyChannels.end()),
        subset_->seed,
        subset_->numParts,
        subset_->part);
  }
}

std::shared_ptr<const ExchangeRowFilter> FileExchangeSource::rowFilter(
    uint64_t pageIndex) const {
  if (!subset_.has_value()) {
    return nullptr;
  }
  using Way = file_exchange::ExchangeRowSubset::Way;
  const auto& subset = subset_.value();
  const auto pageHash = subset.pageHash(pageIndex);
  const auto rowPageHash = folly::hash::hash_combine(pageHash, 1);
  std::shared_ptr<const ExchangeRowFilter> rowLevel;
  if (subset.numRowParts > 1 &&
      (subset.way != Way::kRow || subset.numParts == 1)) {
    rowLevel = std::make_shared<RowPartFilter>(
        rowPageHash, subset.numRowParts, subset.rowPart);
  }
  switch (subset.way) {
    case Way::kAll:
      return rowLevel;
    case Way::kRow:
      if (subset.numParts == 1) {
        return rowLevel;
      }
      if (subset.numRowParts > 1) {
        return std::make_shared<RowOfRowPartFilter>(
            pageHash,
            subset.numParts,
            subset.part,
            rowPageHash,
            subset.numRowParts,
            subset.rowPart);
      }
      return std::make_shared<RowPartFilter>(
          pageHash, subset.numParts, subset.part);
    case Way::kHash2:
      if (keyFilter_ == nullptr) {
        return rowLevel;
      }
      if (rowLevel == nullptr) {
        return keyFilter_;
      }
      return std::make_shared<ConjunctRowFilter>(
          std::vector<std::shared_ptr<const ExchangeRowFilter>>{
              keyFilter_, rowLevel});
  }
  VELOX_UNREACHABLE();
}

bool FileExchangeSource::shouldRequestLocked() {
  if (atEnd_ || closed_) {
    return false;
  }
  return !requestPending_.exchange(true);
}

void FileExchangeSource::openFile() {
  if (file_ != nullptr) {
    return;
  }
  fileSystem_ = filesystems::getFileSystem(filePath_, nullptr);
  file_ = fileSystem_->openFileForRead(filePath_);
  const auto fileSize = file_->size();
  VELOX_CHECK_EQ(
      fileSize,
      expectedFileSize_,
      "File exchange size mismatch for {}",
      filePath_);
}

std::unique_ptr<SerializedPageBase> FileExchangeSource::readPage() {
  if (fileBytesRead_ == readEnd_) {
    return nullptr;
  }
  VELOX_CHECK_GE(
      readEnd_ - fileBytesRead_,
      sizeof(file_exchange::PageSize),
      "Incomplete page-size header in file: {}",
      filePath_);

  file_exchange::PageSize encodedPageSize;
  const auto encodedPageSizeData = file_->pread(
      fileBytesRead_, sizeof(file_exchange::PageSize), &encodedPageSize);
  VELOX_CHECK_EQ(
      encodedPageSizeData.size(),
      sizeof(file_exchange::PageSize),
      "Incomplete page-size header in file: {}",
      filePath_);
  fileChecksum_ = folly::crc32c(
      reinterpret_cast<const uint8_t*>(&encodedPageSize),
      sizeof(file_exchange::PageSize),
      fileChecksum_);
  fileBytesRead_ += sizeof(file_exchange::PageSize);

  const auto pageSize = file_exchange::decodePageSize(encodedPageSize);
  VELOX_CHECK_LE(
      pageSize,
      readEnd_ - fileBytesRead_,
      "Incomplete page payload in file: {}",
      filePath_);
  auto buffer = folly::IOBuf::create(pageSize);
  const auto pageData =
      file_->pread(fileBytesRead_, pageSize, buffer->writableData());
  VELOX_CHECK_EQ(
      pageData.size(),
      pageSize,
      "Incomplete page payload in file: {}",
      filePath_);
  fileChecksum_ =
      folly::crc32c(buffer->writableData(), pageSize, fileChecksum_);
  fileBytesRead_ += pageSize;
  buffer->append(pageSize);
  endChunk();
  auto page = std::make_unique<PrestoSerializedPage>(std::move(buffer));
  page->setRowFilter(rowFilter(pageIndex_++));
  return page;
}

void FileExchangeSource::endChunk() {
  if (chunks_.empty()) {
    return;
  }
  const auto chunkEnd = currentChunk_ + 1 < chunks_.size()
      ? chunks_[currentChunk_ + 1].offset
      : expectedFileSize_;
  VELOX_CHECK_LE(
      fileBytesRead_,
      chunkEnd,
      "A page crosses the end of chunk {} in file: {}",
      currentChunk_,
      filePath_);
  if (fileBytesRead_ < chunkEnd) {
    return;
  }
  VELOX_CHECK_EQ(
      fileChecksum_,
      chunks_[currentChunk_].checksum,
      "File exchange checksum mismatch for chunk {} of {}",
      currentChunk_,
      filePath_);
  fileChecksum_ = ~0U;
  ++currentChunk_;
}

void FileExchangeSource::verifyChecksum() const {
  if (!chunks_.empty()) {
    VELOX_CHECK_EQ(
        currentChunk_,
        chunkRangeEnd_,
        "File exchange chunk range of {} not read to its end",
        filePath_);
    return;
  }
  VELOX_CHECK_EQ(
      fileChecksum_,
      expectedChecksum_,
      "File exchange checksum mismatch for {}",
      filePath_);
}

void FileExchangeSource::enqueuePage(std::unique_ptr<SerializedPageBase> page) {
  std::vector<ContinuePromise> promises;
  {
    std::lock_guard<std::mutex> lock(queue_->mutex());
    queue_->enqueueLocked(std::move(page), promises);
  }
  for (auto& promise : promises) {
    promise.setValue();
  }
}

void FileExchangeSource::enqueueEnd() {
  std::vector<ContinuePromise> promises;
  {
    std::lock_guard<std::mutex> lock(queue_->mutex());
    if (endEnqueued_) {
      return;
    }
    verifyChecksum();
    endEnqueued_ = true;
    atEnd_ = true;
    queue_->enqueueLocked(nullptr, promises);
  }
  for (auto& promise : promises) {
    promise.setValue();
  }
}

folly::SemiFuture<ExchangeSource::Response> FileExchangeSource::request(
    uint32_t maxBytes,
    std::chrono::microseconds /*maxWait*/) {
  if (closed_) {
    requestPending_ = false;
    return folly::makeSemiFuture(
        Response{.bytes = 0, .atEnd = false, .remainingBytes = {}});
  }

  openFile();
  int64_t bytes{0};
  bool atEnd{false};
  while (bytes == 0 || bytes < maxBytes) {
    auto page = readPage();
    if (page == nullptr) {
      enqueueEnd();
      atEnd = true;
      break;
    }
    bytes += page->size();
    enqueuePage(std::move(page));
  }
  requestPending_ = false;
  return folly::makeSemiFuture(
      Response{.bytes = bytes, .atEnd = atEnd, .remainingBytes = {}});
}

void FileExchangeSource::close() {
  closed_ = true;
}

// --- Factory ---

std::shared_ptr<ExchangeSource> FileExchangeSourceFactory::operator()(
    const std::string& taskId,
    int32_t destination,
    std::shared_ptr<ExchangeQueue> queue,
    memory::MemoryPool* pool) {
  if (file_exchange::ExchangeOutputFile::serialized(taskId)) {
    return std::make_shared<FileExchangeSource>(
        taskId, destination, std::move(queue), pool);
  }
  return nullptr;
}

} // namespace facebook::velox::exec
