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

#include <limits>

#include "velox/common/EnumDeclare.h"
#include "velox/connectors/common/FileConfig.h"
#include "velox/connectors/common/FileConfigMacrosDefine.h"

namespace facebook::velox::dwio::common {
enum class FileFormat;
}

namespace facebook::velox::connector::hive {

/// Hive connector configs. Extends FileConfig with Hive-specific settings
/// for partitioning, bucketing, write-path options, GCS storage, and other
/// Hive table format concerns.
class HiveConfig : public connector::FileConfig {
 public:
  /// Returns all registered session-overridable properties from both
  /// FileConfig and HiveConfig.
  static const std::vector<config::ConfigProperty>& registeredProperties();

  enum class InsertExistingPartitionsBehavior {
    kError,
    kOverwrite,
  };

  VELOX_DECLARE_EMBEDDED_ENUM_NAME(InsertExistingPartitionsBehavior);

  // --- VELOX_FILE_CONFIG_PROPERTY properties ---

  VELOX_FILE_CONFIG_PROPERTY(
      kInsertExistingPartitionsBehaviorSession,
      "insert_existing_partitions_behavior",
      std::string,
      "ERROR",
      "Behavior when inserting into existing partitions: ERROR, OVERWRITE.")
  static constexpr const char* kInsertExistingPartitionsBehavior =
      "insert-existing-partitions-behavior";

  VELOX_FILE_CONFIG_PROPERTY(
      kSortWriterMaxOutputBytesSession,
      "sort_writer_max_output_bytes",
      std::string,
      "10MB",
      "Maximum output bytes for sort writer.")
  static constexpr const char* kSortWriterMaxOutputBytes =
      "sort-writer-max-output-bytes";

  VELOX_FILE_CONFIG_PROPERTY(
      kParquetMaxTargetFileSizeSession,
      "parquet_writer_max_target_file_size",
      std::string,
      "0B",
      "Maximum target file size. 0 means no limit.")
  static constexpr const char* kParquetMaxTargetFileSize =
      "hive.parquet.writer.max-target-file-size";

  VELOX_FILE_CONFIG_PROPERTY(
      kOrcMaxTargetFileSizeSession,
      "orc_writer_max_target_file_size",
      std::string,
      "0B",
      "Maximum ORC target file size. 0 means no limit.")
  static constexpr const char* kOrcMaxTargetFileSize =
      "hive.orc.writer.max-target-file-size";

  VELOX_FILE_CONFIG_PROPERTY(
      kNimbleMaxTargetFileSizeSession,
      "nimble_writer_max_target_file_size",
      std::string,
      "0B",
      "Maximum nimble target file size. 0 means no limit.")
  static constexpr const char* kNimbleMaxTargetFileSize =
      "hive.nimble.writer.max-target-file-size";

  VELOX_FILE_CONFIG_PROPERTY(
      kAllowInt32NarrowingSession,
      "parquet_allow_int32_narrowing",
      bool,
      false,
      "Allow reading INT32 Parquet columns as a narrower integer type.")
  static constexpr const char* kAllowInt32Narrowing =
      "hive.parquet.allow-int32-narrowing";

  static constexpr uint64_t kDefaultParquetFooterMemoryTrackingThreshold =
      std::numeric_limits<uint64_t>::max();
  VELOX_FILE_CONFIG_PROPERTY(
      kParquetFooterMemoryTrackingThresholdSession,
      "parquet_footer_memory_tracking_threshold",
      uint64_t,
      kDefaultParquetFooterMemoryTrackingThreshold,
      "Serialized footer size in bytes beyond which the Parquet reader "
      "estimates and reports the deserialized footer's heap footprint to "
      "the memory pool. Defaults to disabled (max uint64).")
  static constexpr const char* kParquetFooterMemoryTrackingThreshold =
      "hive.parquet.footer-memory-tracking-threshold";

  // --- VELOX_FILE_CONFIG properties ---

  VELOX_FILE_CONFIG(
      kMaxPartitionsPerWritersSession,
      maxPartitionsPerWriters,
      "max_partitions_per_writers",
      uint32_t,
      128,
      "Maximum partitions per writer.")
  static constexpr const char* kMaxPartitionsPerWriters =
      "max-partitions-per-writers";

  VELOX_FILE_CONFIG(
      kAllowNullPartitionKeysSession,
      allowNullPartitionKeys,
      "allow_null_partition_keys",
      bool,
      true,
      "Allow null partition keys.")
  static constexpr const char* kAllowNullPartitionKeys =
      "allow-null-partition-keys";

  VELOX_FILE_CONFIG_PROPERTY(
      kPartitionPathAsLowerCaseSession,
      "partition_path_as_lower_case",
      bool,
      true,
      "Write partition path segments as lower case.")
  bool isPartitionPathAsLowerCase(const config::ConfigBase* session) const {
    return session->get<bool>(
        kPartitionPathAsLowerCaseSession,
        kPartitionPathAsLowerCaseSessionProperty::defaultValue);
  }

  VELOX_FILE_CONFIG(
      kSortWriterMaxOutputRowsSession,
      sortWriterMaxOutputRows,
      "sort_writer_max_output_rows",
      uint32_t,
      1024,
      "Maximum output rows for sort writer.")
  static constexpr const char* kSortWriterMaxOutputRows =
      "sort-writer-max-output-rows";

  VELOX_FILE_CONFIG(
      kSortWriterFinishTimeSliceLimitMsSession,
      sortWriterFinishTimeSliceLimitMs,
      "sort_writer_finish_time_slice_limit_ms",
      uint64_t,
      5000,
      "Time slice limit in ms for sort writer finish. 0 means no limit.")
  static constexpr const char* kSortWriterFinishTimeSliceLimitMs =
      "sort-writer-finish-time-slice-limit-ms";

  VELOX_FILE_CONFIG(
      kSortWriterNumUniqueKeyColumnsSession,
      sortWriterNumUniqueKeyColumns,
      "sort_writer_num_unique_key_columns",
      uint32_t,
      0,
      "Number of leading sort columns that identify a row in a sorted bucketed write. The writer keeps the first row of each run of equal values in these columns and drops the rest. Zero keeps every row. Any other write fails if this is above zero.")
  static constexpr const char* kSortWriterNumUniqueKeyColumns =
      "sort-writer-num-unique-key-columns";

  VELOX_FILE_CONFIG(
      kClusteredPartitionWriteSession,
      clusteredPartitionWrite,
      "clustered_partition_write",
      bool,
      false,
      "Input of a partitioned write arrives clustered by partition keys. The "
      "sink keeps one open writer and closes it when the partition changes. "
      "Not supported for bucketed tables.")
  static constexpr const char* kClusteredPartitionWrite =
      "clustered-partition-write";

  VELOX_FILE_CONFIG(kUser, user, "user", std::string, "", "User of the query.")

  VELOX_FILE_CONFIG(
      kSource,
      source,
      "source",
      std::string,
      "",
      "Source of the query.")

  VELOX_FILE_CONFIG(
      kSchema,
      schema,
      "schema",
      std::string,
      "",
      "Schema of the query.")

  // --- VELOX_FILE_CONFIG_LEGACY properties ---

  VELOX_FILE_CONFIG_LEGACY(
      kMaxBucketCountSession,
      kMaxBucketCount,
      maxBucketCount,
      "max_bucket_count",
      "max-bucket-count",
      uint32_t,
      100'000,
      "Maximum bucket count.")

  VELOX_FILE_CONFIG_LEGACY(
      kMaxRowsPerIndexRequestSession,
      kMaxRowsPerIndexRequest,
      maxRowsPerIndexRequest,
      "max_rows_per_index_request",
      "max-rows-per-index-request",
      uint32_t,
      0,
      "Maximum rows per index lookup request. 0 means no limit.")
  // --- Server-only properties (no macro) ---

  /// Whether new data can be inserted into an unpartition table.
  /// Velox currently does not support appending data to existing partitions.
  static constexpr const char* kImmutablePartitions = "immutable-partitions";

  /// The GCS storage endpoint server.
  static constexpr const char* kGcsEndpoint = "gcs.endpoint";

  /// The GCS service account configuration JSON key file.
  static constexpr const char* kGcsCredentialsPath = "gcs.json-key-file-path";

  /// The GCS maximum retry counter of transient errors.
  static constexpr const char* kGcsMaxRetryCount = "gcs.max-retry-count";

  /// The GCS maximum time allowed to retry transient errors.
  static constexpr const char* kGcsMaxRetryTime = "gcs.max-retry-time";

  static constexpr const char* kGcsAuthAccessTokenProvider =
      "gcs.auth.access-token-provider";

  /// Config used to create write files. This config is provided to underlying
  /// file system through hive connector and data sink. The config is free form.
  /// The form should be defined by the underlying file system.
  static constexpr const char* kWriteFileCreateConfig =
      "write-file-create-config";

  InsertExistingPartitionsBehavior insertExistingPartitionsBehavior(
      const config::ConfigBase* session) const;

  bool immutablePartitions() const;

  std::string gcsEndpoint() const;

  std::string gcsCredentialsPath() const;

  std::optional<int> gcsMaxRetryCount() const;

  std::optional<std::string> gcsMaxRetryTime() const;

  std::optional<std::string> gcsAuthAccessTokenProvider() const;

  uint64_t fileWriterFlushThresholdBytes() const;

  std::string writeFileCreateConfig() const;

  uint64_t sortWriterMaxOutputBytes(const config::ConfigBase* session) const;

  uint64_t maxTargetFileSizeBytes(
      dwio::common::FileFormat fileFormat,
      const config::ConfigBase* session) const;

  /// Canonical connector name used to scope format-specific config keys.
  static constexpr std::string_view kConnectorName = "hive";

  explicit HiveConfig(std::shared_ptr<const config::ConfigBase> config)
      : connector::FileConfig(
            std::move(config),
            makeConnectorConfigPrefix(kConnectorName)) {}
};

} // namespace facebook::velox::connector::hive

VELOX_EMBEDDED_ENUM_FORMATTER(
    facebook::velox::connector::hive::HiveConfig,
    InsertExistingPartitionsBehavior);

#include "velox/connectors/common/FileConfigMacrosUndef.h"
