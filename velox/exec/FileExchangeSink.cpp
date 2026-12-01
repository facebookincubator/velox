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

#include "velox/exec/FileExchangeSink.h"

#include <folly/Conv.h>
#include <folly/dynamic.h>
#include <folly/hash/Checksum.h>
#include <folly/json.h>

#include "velox/common/base/Exceptions.h"
#include "velox/exec/FileExchangeFormat.h"

namespace facebook::velox::exec {
namespace {

std::string partitionPath(
    const std::string& rootDir,
    const std::string& exchangeId,
    int32_t partition) {
  return fmt::format("{}/{}/partition_{}", rootDir, exchangeId, partition);
}

std::string manifestPath(
    const std::string& rootDir,
    const std::string& exchangeId,
    const std::string& sinkId) {
  return fmt::format("{}/{}/manifests/{}.json", rootDir, exchangeId, sinkId);
}

} // namespace

void FileExchangeSink::PartitionWriter::append(
    const void* data,
    size_t numBytes,
    uint64_t chunkBytes) {
  VELOX_CHECK_NOT_NULL(file);
  if (chunkBytes > 0 &&
      (chunks.empty() || size - chunks.back().offset >= chunkBytes)) {
    if (!chunks.empty()) {
      chunks.back().checksum = chunkChecksum;
    }
    chunks.push_back({.offset = size, .firstPage = numPages, .checksum = 0});
    chunkChecksum = ~0U;
  }
  file->append(std::string_view{reinterpret_cast<const char*>(data), numBytes});
  size += numBytes;
  ++numPages;
  const auto* bytes = reinterpret_cast<const uint8_t*>(data);
  checksum = folly::crc32c(bytes, numBytes, checksum);
  if (chunkBytes > 0) {
    chunkChecksum = folly::crc32c(bytes, numBytes, chunkChecksum);
  }
}

FileExchangeSink::FileExchangeSink(
    std::string rootDir,
    std::string exchangeId,
    std::string sinkId,
    int32_t numPartitions,
    bool writeManifest,
    uint64_t chunkBytes)
    : rootDir_(std::move(rootDir)),
      exchangeId_(std::move(exchangeId)),
      sinkId_(std::move(sinkId)),
      numPartitions_(numPartitions),
      writeManifest_(writeManifest),
      chunkBytes_(chunkBytes),
      fileSystem_(filesystems::getFileSystem(rootDir_, nullptr)),
      writers_(numPartitions) {
  for (int32_t partition = 0; partition < numPartitions_; ++partition) {
    fileSystem_->mkdir(partitionDir(partition));
  }
}

std::string FileExchangeSink::partitionDir(int32_t partition) const {
  return partitionPath(rootDir_, exchangeId_, partition);
}

std::string FileExchangeSink::partitionFile(int32_t partition) const {
  return fmt::format("{}/{}.bin", partitionDir(partition), sinkId_);
}

FileExchangeSink::PartitionWriter& FileExchangeSink::partitionWriter(
    int32_t partition) {
  auto& partitionWriter = writers_[partition];
  if (partitionWriter.file == nullptr) {
    const auto filePath = partitionFile(partition);
    partitionWriter.file = fileSystem_->openFileForWrite(filePath);
  }
  return partitionWriter;
}

std::optional<file_exchange::ExchangeOutputFile> FileExchangeSink::closeWriter(
    int32_t partition) {
  auto& partitionWriter = writers_[partition];
  if (partitionWriter.file == nullptr) {
    return std::nullopt;
  }
  partitionWriter.file->close();
  VELOX_CHECK_EQ(partitionWriter.file->size(), partitionWriter.size);
  if (!partitionWriter.chunks.empty()) {
    partitionWriter.chunks.back().checksum = partitionWriter.chunkChecksum;
  }
  return file_exchange::ExchangeOutputFile{
      .path = partitionFile(partition),
      .size = partitionWriter.size,
      .checksum = partitionWriter.checksum,
      .chunks = std::move(partitionWriter.chunks),
  };
}

void FileExchangeSink::append(int32_t partition, std::string_view page) {
  append(partition, folly::IOBuf::copyBuffer(page.data(), page.size()));
}

void FileExchangeSink::append(
    int32_t partition,
    std::unique_ptr<folly::IOBuf> page) {
  VELOX_CHECK_GE(partition, 0);
  VELOX_CHECK_LT(partition, numPartitions_);
  VELOX_CHECK_NOT_NULL(page);

  // A drained partition is a chain of many small row groups: one write for
  // the size and the chain, not a write per buffer.
  const auto pageSize = page->computeChainDataLength();
  const auto encodedPageSize = file_exchange::encodePageSize(pageSize);
  std::string framed;
  framed.reserve(sizeof(file_exchange::PageSize) + pageSize);
  framed.append(
      reinterpret_cast<const char*>(&encodedPageSize),
      sizeof(file_exchange::PageSize));
  for (const auto& range : *page) {
    framed.append(reinterpret_cast<const char*>(range.data()), range.size());
  }

  std::lock_guard<std::mutex> lock(mutex_);
  VELOX_CHECK(!closed_);
  partitionWriter(partition).append(framed.data(), framed.size(), chunkBytes_);
  totalBytesWritten_ += pageSize;
  ++totalPages_;
}

CommittedExchangeOutput FileExchangeSink::finish() {
  std::lock_guard<std::mutex> lock(mutex_);
  VELOX_CHECK(!closed_, "File exchange sink is already closed");

  CommittedExchangeOutput output;
  for (int32_t partition = 0; partition < numPartitions_; ++partition) {
    if (auto outputFile = closeWriter(partition)) {
      output.locations[partition] = outputFile->serialize();
    }
  }
  if (writeManifest_) {
    writeManifest(output);
  }
  closed_ = true;
  return output;
}

void FileExchangeSink::writeManifest(
    const CommittedExchangeOutput& output) const {
  folly::dynamic locations = folly::dynamic::object;
  for (const auto& [partition, location] : output.locations) {
    locations[std::to_string(partition)] = location;
  }
  fileSystem_->mkdir(fmt::format("{}/{}/manifests", rootDir_, exchangeId_));
  auto file = fileSystem_->openFileForWrite(
      manifestPath(rootDir_, exchangeId_, sinkId_));
  file->append(folly::toJson(locations));
  file->close();
}

std::string FileExchangeSink::unitOfWorkSinkId(int32_t gen, int64_t uow) {
  return fmt::format("g{}_u{}", gen, uow);
}

std::string FileExchangeSink::unitOfWorkOptions(
    const std::string& rootDir,
    const std::string& exchangeId,
    int32_t numPartitions,
    int32_t gen,
    int64_t uow,
    uint64_t chunkBytes) {
  folly::dynamic options =
      folly::dynamic::object("rootDir", rootDir)("exchangeId", exchangeId)(
          "numPartitions", numPartitions)("sinkId", unitOfWorkSinkId(gen, uow));
  if (chunkBytes > 0) {
    options["chunkBytes"] = static_cast<int64_t>(chunkBytes);
  }
  return folly::toJson(options);
}

folly::F14FastMap<int32_t, std::string> FileExchangeSink::readManifest(
    const std::string& rootDir,
    const std::string& exchangeId,
    const std::string& sinkId) {
  const auto path = manifestPath(rootDir, exchangeId, sinkId);
  const auto file =
      filesystems::getFileSystem(path, nullptr)->openFileForRead(path);
  const auto json = file->pread(0, file->size());
  folly::F14FastMap<int32_t, std::string> locations;
  const auto parsed = folly::parseJson(json);
  for (const auto& [partition, location] : parsed.items()) {
    locations[folly::to<int32_t>(partition.asString())] = location.asString();
  }
  return locations;
}

void FileExchangeSink::abort() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (closed_) {
    return;
  }
  for (int32_t partition = 0; partition < numPartitions_; ++partition) {
    closeWriter(partition);
  }
  closed_ = true;
}

folly::F14FastMap<std::string, int64_t> FileExchangeSink::stats() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return {
      {"totalBytesWritten", totalBytesWritten_},
      {"totalPages", totalPages_},
  };
}

std::shared_ptr<ExchangeSink> FileExchangeSink::create(
    const std::string& config,
    const std::string& taskId,
    memory::MemoryPool* /*pool*/) {
  auto parsed = folly::parseJson(config);
  const auto* sinkId = parsed.get_ptr("sinkId");
  const auto* chunkBytes = parsed.get_ptr("chunkBytes");
  return std::make_shared<FileExchangeSink>(
      parsed["rootDir"].asString(),
      parsed["exchangeId"].asString(),
      sinkId != nullptr ? sinkId->asString() : std::string{taskId},
      parsed["numPartitions"].asInt(),
      /*writeManifest=*/sinkId != nullptr,
      chunkBytes != nullptr ? chunkBytes->asInt() : 0);
}

} // namespace facebook::velox::exec
