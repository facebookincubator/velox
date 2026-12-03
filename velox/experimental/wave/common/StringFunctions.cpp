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

#include "velox/experimental/wave/common/StringFunctions.h"

#include <cstring>

#include "velox/common/base/Exceptions.h"

namespace facebook::velox::wave {
namespace {

// Appends the bytes of 'value' to 'bytes' and sets 'entry' to 'value' with
// the offset of the bytes as pointer if 'value' is not inline.
void setEntry(StringView& entry, std::string_view value, std::string& bytes) {
  entry.init(value.data(), static_cast<uint32_t>(value.size()));
  if (!entry.isInline()) {
    // The offset in 'bytes' until the address of 'bytes' is known.
    // NOLINTNEXTLINE(performance-no-int-to-ptr)
    entry.setData(reinterpret_cast<const char*>(bytes.size()));
    bytes.append(value);
  }
}

// Returns 'table' followed by 'bytes', padded to a multiple of 8.
std::string concatenate(
    const std::vector<StringView>& table,
    const std::string& bytes) {
  std::string result(table.size() * sizeof(StringView) + bytes.size(), '\0');
  std::memcpy(result.data(), table.data(), table.size() * sizeof(StringView));
  std::memcpy(
      result.data() + table.size() * sizeof(StringView),
      bytes.data(),
      bytes.size());
  result.resize((result.size() + 7) / 8 * 8, '\0');
  return result;
}

// Offsets of the bytes of non-inline entries of 'table' are relative to the
// start of 'bytes'. Makes them relative to the start of 'table'.
void relocate(std::vector<StringView>& table) {
  const auto tableBytes = table.size() * sizeof(StringView);
  for (auto& entry : table) {
    if (entry.size() > 0 && !entry.isInline()) {
      entry.setData(
          // NOLINTNEXTLINE(performance-no-int-to-ptr)
          reinterpret_cast<const char*>(
              reinterpret_cast<uint64_t>(entry.pointer()) + tableBytes));
    }
  }
}

} // namespace

std::string makeStringSet(const std::vector<std::string_view>& values) {
  std::vector<StringView> table(
      stringSetSize(static_cast<int32_t>(values.size())));
  VELOX_CHECK(!table.empty());
  std::memset(table.data(), 0, table.size() * sizeof(StringView));
  const auto tableSize = static_cast<int32_t>(table.size());
  const auto mask = static_cast<uint32_t>(tableSize - 2);
  std::string bytes;
  for (auto value : values) {
    if (value.empty()) {
      // Any non-zero size is the flag.
      table[0].init(" ", 1);
      continue;
    }
    const auto size = static_cast<int32_t>(value.size());
    uint32_t slot = stringHash(value.data(), size) & mask;
    for (;;) {
      auto& entry = table[slot + 1];
      if (entry.size() == 0) {
        setEntry(entry, value, bytes);
        break;
      }
      if (static_cast<int32_t>(entry.size()) == size &&
          (entry.isInline()
               ? compareBytes(entry.data(), value.data(), size)
               : compareBytes(
                     bytes.data() + reinterpret_cast<uint64_t>(entry.pointer()),
                     value.data(),
                     size)) == 0) {
        break;
      }
      slot = (slot + 1) & mask;
    }
  }
  relocate(table);
  return concatenate(table, bytes);
}

std::string makeStringArray(const std::vector<std::string_view>& values) {
  std::vector<StringView> table(values.size());
  std::string bytes;
  for (auto i = 0; i < values.size(); ++i) {
    setEntry(table[i], values[i], bytes);
  }
  relocate(table);
  return concatenate(table, bytes);
}

} // namespace facebook::velox::wave
