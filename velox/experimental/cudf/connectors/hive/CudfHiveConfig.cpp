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

#include "velox/experimental/cudf/connectors/hive/CudfHiveConfig.h"

#include "velox/common/config/Config.h"

#include <optional>

namespace facebook::velox::cudf_velox::connector::hive {

std::size_t CudfHiveConfig::maxChunkReadLimit() const {
  // chunk read limit = 0 means no limit
  return config_->get<std::size_t>(kMaxChunkReadLimit, 0);
}

std::size_t CudfHiveConfig::maxChunkReadLimitSession(
    const config::ConfigBase* session) const {
  // pass read limit = 0 means no limit
  return session->get<std::size_t>(
      kMaxChunkReadLimitSession,
      config_->get<std::size_t>(kMaxChunkReadLimit, 0));
}

std::size_t CudfHiveConfig::maxPassReadLimit() const {
  // pass read limit = 0 means no limit
  return config_->get<std::size_t>(kMaxPassReadLimit, 0);
}

std::size_t CudfHiveConfig::maxPassReadLimitSession(
    const config::ConfigBase* session) const {
  // pass read limit = 0 means no limit
  return session->get<std::size_t>(
      kMaxPassReadLimitSession,
      config_->get<std::size_t>(kMaxPassReadLimit, 0));
}

bool CudfHiveConfig::isConvertStringsToCategories() const {
  return config_->get<bool>(kConvertStringsToCategories, false);
}

bool CudfHiveConfig::isConvertStringsToCategoriesSession(
    const config::ConfigBase* session) const {
  return session->get<bool>(
      kConvertStringsToCategoriesSession,
      config_->get<bool>(kConvertStringsToCategories, false));
}

bool CudfHiveConfig::isUsePandasMetadata() const {
  return config_->get<bool>(kUsePandasMetadata, true);
}

bool CudfHiveConfig::isUsePandasMetadataSession(
    const config::ConfigBase* session) const {
  return session->get<bool>(
      kUsePandasMetadataSession, config_->get<bool>(kUsePandasMetadata, true));
}

bool CudfHiveConfig::isUseArrowSchema() const {
  return config_->get<bool>(kUseArrowSchema, true);
}

bool CudfHiveConfig::isUseArrowSchemaSession(
    const config::ConfigBase* session) const {
  return session->get<bool>(
      kUseArrowSchemaSession, config_->get<bool>(kUseArrowSchema, true));
}

bool CudfHiveConfig::isAllowMismatchedCudfHiveSchemas() const {
  return config_->get<bool>(kAllowMismatchedCudfHiveSchemas, false);
}

bool CudfHiveConfig::isAllowMismatchedCudfHiveSchemasSession(
    const config::ConfigBase* session) const {
  return session->get<bool>(
      kAllowMismatchedCudfHiveSchemasSession,
      config_->get<bool>(kAllowMismatchedCudfHiveSchemas, false));
}

bool CudfHiveConfig::useBufferedInput() const {
  return config_->get<bool>(kUseBufferedInput, true);
}

bool CudfHiveConfig::useBufferedInputSession(
    const config::ConfigBase* session) const {
  return session->get<bool>(
      kUseBufferedInputSession, config_->get<bool>(kUseBufferedInput, true));
}

bool CudfHiveConfig::preloadColumnChunks() const {
  return config_->get<bool>(kPreloadColumnChunks, false);
}

bool CudfHiveConfig::preloadColumnChunksSession(
    const config::ConfigBase* session) const {
  return session->get<bool>(
      kPreloadColumnChunksSession,
      config_->get<bool>(kPreloadColumnChunks, false));
}

bool CudfHiveConfig::serializeIoRequests() const {
  return config_->get<bool>(kSerializeIoRequests, false);
}

bool CudfHiveConfig::serializeIoRequestsSession(
    const config::ConfigBase* session) const {
  return session->get<bool>(
      kSerializeIoRequestsSession,
      config_->get<bool>(kSerializeIoRequests, false));
}

bool CudfHiveConfig::immutableFiles() const {
  return config_->get<bool>(kImmutableFiles, false);
}

uint64_t CudfHiveConfig::sortWriterFinishTimeSliceLimitMs(
    const config::ConfigBase* session) const {
  return session->get<uint64_t>(
      kSortWriterFinishTimeSliceLimitMsSession,
      config_->get<uint64_t>(kSortWriterFinishTimeSliceLimitMs, 5'000));
}

bool CudfHiveConfig::writeTimestampsAsUTC() const {
  return config_->get<bool>(kWriteTimestampsAsUTC, true);
}

bool CudfHiveConfig::writeTimestampsAsUTCSession(
    const config::ConfigBase* session) const {
  return session->get<bool>(
      kWriteTimestampsAsUTCSession,
      config_->get<bool>(kWriteTimestampsAsUTC, true));
}

bool CudfHiveConfig::writeArrowSchema() const {
  return config_->get<bool>(kWriteArrowSchema, false);
}

bool CudfHiveConfig::writeArrowSchemaSession(
    const config::ConfigBase* session) const {
  return session->get<bool>(
      kWriteArrowSchemaSession, config_->get<bool>(kWriteArrowSchema, false));
}

bool CudfHiveConfig::writev2PageHeaders() const {
  return config_->get<bool>(kWritev2PageHeaders, false);
}

bool CudfHiveConfig::writev2PageHeadersSession(
    const config::ConfigBase* session) const {
  return session->get<bool>(
      kWritev2PageHeadersSession,
      config_->get<bool>(kWritev2PageHeaders, false));
}

} // namespace facebook::velox::cudf_velox::connector::hive
