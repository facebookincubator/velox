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

#include "velox/exec/FileExchangeFormat.h"

#include <limits>

#include <folly/Conv.h>
#include <folly/dynamic.h>
#include <folly/hash/Hash.h>
#include <folly/json.h>

#include "velox/common/base/Exceptions.h"

namespace facebook::velox::exec::file_exchange {
namespace {

constexpr std::string_view kExchangeOutputFilePrefix{"file-exchange:"};

folly::dynamic toDynamic(const ExchangeRowSubset& subset) {
  folly::dynamic keys = folly::dynamic::array;
  for (const auto channel : subset.keyChannels) {
    keys.push_back(static_cast<int64_t>(channel));
  }
  // Hashes are written as strings: JSON integers are signed.
  return folly::dynamic::object("way", static_cast<int64_t>(subset.way))(
      "numParts", subset.numParts)("part", subset.part)(
      "numRowParts", subset.numRowParts)("rowPart", subset.rowPart)(
      "keyChannels", std::move(keys))("seed", std::to_string(subset.seed))(
      "fileHash", std::to_string(subset.fileHash));
}

ExchangeRowSubset subsetFromDynamic(const folly::dynamic& value) {
  ExchangeRowSubset subset;
  const auto way = value["way"].asInt();
  VELOX_CHECK_GE(way, 0, "Invalid exchange row subset way");
  VELOX_CHECK_LE(
      way,
      static_cast<int64_t>(ExchangeRowSubset::Way::kHash2),
      "Invalid exchange row subset way");
  subset.way = static_cast<ExchangeRowSubset::Way>(way);
  subset.numParts = static_cast<int32_t>(value["numParts"].asInt());
  subset.part = static_cast<int32_t>(value["part"].asInt());
  subset.numRowParts = static_cast<int32_t>(value["numRowParts"].asInt());
  subset.rowPart = static_cast<int32_t>(value["rowPart"].asInt());
  for (const auto& channel : value["keyChannels"]) {
    subset.keyChannels.push_back(static_cast<uint32_t>(channel.asInt()));
  }
  subset.seed = folly::to<uint64_t>(value["seed"].asString());
  subset.fileHash = folly::to<uint64_t>(value["fileHash"].asString());
  VELOX_CHECK_GT(
      subset.numParts,
      0,
      "Invalid exchange row subset: {}",
      folly::toJson(value));
  VELOX_CHECK_GE(
      subset.part, 0, "Invalid exchange row subset: {}", folly::toJson(value));
  VELOX_CHECK_LT(
      subset.part,
      subset.numParts,
      "Invalid exchange row subset: {}",
      folly::toJson(value));
  VELOX_CHECK_GT(
      subset.numRowParts,
      0,
      "Invalid exchange row subset: {}",
      folly::toJson(value));
  VELOX_CHECK_GE(
      subset.rowPart,
      0,
      "Invalid exchange row subset: {}",
      folly::toJson(value));
  VELOX_CHECK_LT(
      subset.rowPart,
      subset.numRowParts,
      "Invalid exchange row subset: {}",
      folly::toJson(value));
  VELOX_CHECK(
      subset.way != ExchangeRowSubset::Way::kHash2 ||
          !subset.keyChannels.empty(),
      "A key hash subset needs keys");
  return subset;
}

} // namespace

uint64_t ExchangeRowSubset::pageHash(uint64_t pageIndex) const {
  return folly::hash::hash_combine(fileHash, pageIndex);
}

std::string ExchangeOutputFile::serialize() const {
  VELOX_CHECK(!path.empty(), "Exchange output file path cannot be empty");
  VELOX_CHECK_LE(size, std::numeric_limits<int64_t>::max());
  folly::dynamic metadata =
      folly::dynamic::object("path", path)("size", static_cast<int64_t>(size))(
          "checksum", static_cast<int64_t>(checksum));
  if (!chunks.empty()) {
    folly::dynamic list = folly::dynamic::array;
    for (const auto& chunk : chunks) {
      list.push_back(
          folly::dynamic::array(
              static_cast<int64_t>(chunk.offset),
              static_cast<int64_t>(chunk.firstPage),
              static_cast<int64_t>(chunk.checksum)));
    }
    metadata["chunks"] = std::move(list);
  }
  if (chunkRange.has_value()) {
    metadata["chunkRange"] = folly::dynamic::array(
        static_cast<int64_t>(chunkRange->first),
        static_cast<int64_t>(chunkRange->second));
  }
  if (subset.has_value()) {
    metadata["subset"] = toDynamic(subset.value());
  }
  folly::json::serialization_opts options;
  options.sort_keys = true;
  return std::string{kExchangeOutputFilePrefix} +
      folly::json::serialize(metadata, options);
}

bool ExchangeOutputFile::serialized(std::string_view value) {
  return value.starts_with(kExchangeOutputFilePrefix);
}

ExchangeOutputFile ExchangeOutputFile::deserialize(std::string_view value) {
  VELOX_CHECK(serialized(value), "Invalid exchange output file: {}", value);

  folly::dynamic metadata;
  try {
    metadata = folly::parseJson(
        std::string{value.substr(kExchangeOutputFilePrefix.size())});
  } catch (const std::exception& error) {
    VELOX_FAIL("Invalid exchange output file: {}: {}", value, error.what());
  }

  VELOX_CHECK(
      metadata.isObject() && metadata.count("path") == 1 &&
          metadata.count("size") == 1 && metadata.count("checksum") == 1,
      "Incomplete exchange output file: {}",
      value);
  VELOX_CHECK(
      metadata["path"].isString() && !metadata["path"].asString().empty() &&
          metadata["size"].isInt() && metadata["size"].asInt() >= 0 &&
          metadata["checksum"].isInt() && metadata["checksum"].asInt() >= 0 &&
          metadata["checksum"].asInt() <= std::numeric_limits<uint32_t>::max(),
      "Invalid exchange output file metadata: {}",
      value);

  ExchangeOutputFile result{
      .path = metadata["path"].asString(),
      .size = static_cast<uint64_t>(metadata["size"].asInt()),
      .checksum = static_cast<uint32_t>(metadata["checksum"].asInt()),
  };
  if (const auto* chunks = metadata.get_ptr("chunks")) {
    for (const auto& chunk : *chunks) {
      VELOX_CHECK(
          chunk.isArray() && chunk.size() == 3,
          "Invalid exchange chunk: {}",
          value);
      result.chunks.push_back(
          {.offset = static_cast<uint64_t>(chunk[0].asInt()),
           .firstPage = static_cast<uint64_t>(chunk[1].asInt()),
           .checksum = static_cast<uint32_t>(chunk[2].asInt())});
      VELOX_CHECK_LE(result.chunks.back().offset, result.size);
    }
  }
  if (const auto* range = metadata.get_ptr("chunkRange")) {
    result.chunkRange = std::make_pair(
        static_cast<uint32_t>((*range)[0].asInt()),
        static_cast<uint32_t>((*range)[1].asInt()));
    VELOX_CHECK(
        result.chunkRange->first < result.chunkRange->second &&
            result.chunkRange->second <= result.chunks.size(),
        "Invalid exchange chunk range: {}",
        value);
  }
  if (const auto* subset = metadata.get_ptr("subset")) {
    result.subset = subsetFromDynamic(*subset);
  }
  return result;
}

} // namespace facebook::velox::exec::file_exchange
