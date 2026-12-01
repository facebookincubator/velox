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

#include <mutex>
#include <optional>

#include "velox/common/file/File.h"
#include "velox/common/file/FileSystems.h"
#include "velox/exec/ExchangeSink.h"
#include "velox/exec/FileExchangeFormat.h"

namespace facebook::velox::exec {

/// Writes one task attempt's partitioned output to durable files.
///
/// A sink may also write one unit of work of a task that cuts its output
/// into units of work (BatchWave). It is then named by the unit of work
/// rather than the task, and finish() also writes a manifest of the committed
/// locations, so that a reader that knows only the unit of work finds them:
///
///   auto options = FileExchangeSink::unitOfWorkOptions(
///       rootDir, exchangeId, numPartitions, gen, uow);
///   auto sink = FileExchangeSink::create(options, taskId, pool);
///   ...
///   sink->finish();
///   auto locations = FileExchangeSink::readManifest(
///       rootDir, exchangeId, FileExchangeSink::unitOfWorkSinkId(gen, uow));
class FileExchangeSink final : public ExchangeSink {
 public:
  /// Creates a sink from serialized transport options: {rootDir, exchangeId,
  /// numPartitions}, optionally chunkBytes, and 'sinkId' for a unit of work.
  /// Without 'sinkId' the sink is named by 'taskId' and writes no manifest.
  static std::shared_ptr<ExchangeSink> create(
      const std::string& config,
      const std::string& taskId,
      memory::MemoryPool* pool);

  /// Creates paged output files lazily for non-empty destination partitions.
  /// 'sinkId' names the files; a sink with 'writeManifest' writes the
  /// manifest of its committed locations in finish(). With 'chunkBytes', a
  /// file's location lists its chunks, a chunk starting at the first page
  /// after each 'chunkBytes' bytes, so that a reader can read part of it.
  FileExchangeSink(
      std::string rootDir,
      std::string exchangeId,
      std::string sinkId,
      int32_t numPartitions,
      bool writeManifest = false,
      uint64_t chunkBytes = 0);

  /// The sink id of unit of work 'uow' of gen 'gen'.
  static std::string unitOfWorkSinkId(int32_t gen, int64_t uow);

  /// The transport options of the sink of unit of work 'uow' of gen 'gen'.
  static std::string unitOfWorkOptions(
      const std::string& rootDir,
      const std::string& exchangeId,
      int32_t numPartitions,
      int32_t gen,
      int64_t uow,
      uint64_t chunkBytes = 0);

  /// Returns the committed locations, by partition, that the sink 'sinkId'
  /// of 'exchangeId' wrote in its manifest. Throws if the manifest does not
  /// exist: the unit of work was not finished.
  static folly::F14FastMap<int32_t, std::string> readManifest(
      const std::string& rootDir,
      const std::string& exchangeId,
      const std::string& sinkId);

  /// Appends one length-delimited serialized page to a partition file.
  void append(int32_t partition, std::string_view page) override;

  /// Appends one length-delimited serialized page without coalescing its
  /// IOBuf chain.
  void append(int32_t partition, std::unique_ptr<folly::IOBuf> page) override;

  /// Closes all partition files and returns non-empty committed locations.
  CommittedExchangeOutput finish() override;

  /// Closes all open partition files without committing output.
  void abort() override;

  /// Returns payload bytes and page count written by this sink.
  folly::F14FastMap<std::string, int64_t> stats() const override;

 private:
  struct PartitionWriter {
    // Writes one framed page while maintaining the committed size, checksum
    // and chunks.
    void append(const void* data, size_t numBytes, uint64_t chunkBytes);

    std::unique_ptr<WriteFile> file;
    uint64_t size{0};
    uint32_t checksum{~0U};
    uint64_t numPages{0};
    // With a chunk size: the chunks so far, the last one's checksum still
    // growing in 'chunkChecksum'.
    std::vector<file_exchange::ExchangeChunk> chunks;
    uint32_t chunkChecksum{~0U};
  };

  // Writes the manifest of 'output'.
  void writeManifest(const CommittedExchangeOutput& output) const;

  // Returns the directory containing one partition's task files.
  std::string partitionDir(int32_t partition) const;

  // Returns the single paged file written for one partition.
  std::string partitionFile(int32_t partition) const;

  // Returns the partition writer state, opening its file lazily.
  PartitionWriter& partitionWriter(int32_t partition);

  // Closes one partition writer and returns its output file, if non-empty.
  std::optional<file_exchange::ExchangeOutputFile> closeWriter(
      int32_t partition);

  // Root directory for all file exchange data.
  const std::string rootDir_;
  // Identifier shared by all tasks writing one exchange.
  const std::string exchangeId_;
  // Names this sink's files: the task attempt, or the unit of work.
  const std::string sinkId_;
  // Fixed number of destination partitions.
  const int32_t numPartitions_;
  // Writes the manifest of committed locations in finish().
  const bool writeManifest_;
  // Bytes per chunk of a partition file, 0 for no chunks.
  const uint64_t chunkBytes_;
  // Filesystem selected from the root directory URI.
  const std::shared_ptr<filesystems::FileSystem> fileSystem_;

  // Serializes writer lifecycle and append calls.
  mutable std::mutex mutex_;
  // Lazily opened output and integrity state for each partition.
  std::vector<PartitionWriter> writers_;
  // Total payload bytes, excluding page-size headers.
  int64_t totalBytesWritten_{0};
  // Total number of pages written.
  int64_t totalPages_{0};
  // True after finish or abort closes this sink.
  bool closed_{false};
};

} // namespace facebook::velox::exec
