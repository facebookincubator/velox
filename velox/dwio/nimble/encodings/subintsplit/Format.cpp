/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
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
#include "velox/dwio/nimble/encodings/subintsplit/Format.h"

#include "velox/dwio/nimble/common/Exceptions.h"

namespace facebook::nimble::subintsplit {

StreamHeader readHeaders(
    std::string_view& data,
    int valueBits,
    std::array<SectionHeader, kMaxSections>& sectionHeaders) {
  NIMBLE_CHECK_FILE(
      data.size() >= kStreamHeaderSize,
      "SubIntSplit stream header is truncated.");
  const char* pos = data.data();
  const auto header = readStreamHeader(pos);
  NIMBLE_CHECK_FILE(
      header.numSections > 0,
      "SubIntSplit stream must contain at least one section.");
  NIMBLE_CHECK_FILE(
      header.numSections <= valueBits,
      "SubIntSplit stream has too many sections.");
  NIMBLE_CHECK_FILE(
      (header.flags & ~kKnownFlags) == 0,
      "SubIntSplit stream has unsupported flags.");
  const uint32_t headerSize = specificHeaderSize(header.numSections);
  NIMBLE_CHECK_FILE(
      data.size() >= headerSize, "SubIntSplit section headers are truncated.");

  int expectedBitStart{0};
  uint64_t totalEncodedSize{0};
  for (uint8_t i = 0; i < header.numSections; ++i) {
    const auto section = readSectionHeader(pos);
    NIMBLE_CHECK_FILE(
        section.range.bitStart == expectedBitStart &&
            section.range.bitEnd >= section.range.bitStart &&
            section.range.bitEnd < valueBits,
        "SubIntSplit sections must cover the value bits once in order.");
    expectedBitStart = section.range.bitEnd + 1;
    totalEncodedSize += section.encodedSize;
    sectionHeaders[i] = section;
  }
  NIMBLE_CHECK_FILE(
      expectedBitStart == valueBits,
      "SubIntSplit sections must cover the value bits once in order.");
  data.remove_prefix(headerSize);
  NIMBLE_CHECK_FILE(
      totalEncodedSize == data.size(),
      "SubIntSplit section payload sizes do not match the stream.");
  return header;
}

} // namespace facebook::nimble::subintsplit
