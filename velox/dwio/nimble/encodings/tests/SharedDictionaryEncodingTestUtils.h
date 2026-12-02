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
#pragma once

#include <algorithm>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "velox/dwio/nimble/common/Buffer.h"
#include "velox/dwio/nimble/common/Types.h"
#include "velox/dwio/nimble/common/Vector.h"
#include "velox/dwio/nimble/encodings/SharedDictionaryEncoding.h"
#include "velox/dwio/nimble/encodings/selection/EncodingSelectionPolicy.h"

namespace facebook::nimble::test {

/// Encodes values and returns an alphabet reading them back.
template <typename T>
std::shared_ptr<const SharedDictionaryAlphabet> createSharedDictionaryAlphabet(
    std::span<const T> values,
    std::span<const EncodingType> candidateEncodings,
    velox::memory::MemoryPool* pool) {
  Buffer buffer{*pool};
  const auto encoded =
      SharedDictionaryAlphabet::encode<T>(values, candidateEncodings, buffer);
  auto encodedAlphabetOwner = std::make_shared<const std::string>(encoded);
  const std::string_view encodedAlphabet{*encodedAlphabetOwner};
  return SharedDictionaryAlphabet::create(
      encodedAlphabet, std::move(encodedAlphabetOwner), pool);
}

std::string_view encodeSharedDictionary(
    Buffer& buffer,
    const std::vector<uint32_t>& indices);

/// Returns the nested encoding policies the encode helpers here use:
/// FixedBitWidth for Uint32 indices and Trivial for the other types.
EncodingSelectionPolicyCreator sharedDictionaryNestedPolicyCreator();

/// Encodes 'values' as SharedDictionary against the dictionary 'entries',
/// storing each value the dictionary lacks as an exception.
template <typename T>
std::string_view encodeSharedDictionaryWithExceptions(
    std::span<const T> entries,
    std::span<const T> values,
    Buffer& buffer,
    const Encoding::Options& options = {}) {
  auto* pool = &buffer.getMemoryPool();
  Vector<uint32_t> indices{pool};
  Vector<bool> inDictionary{pool};
  Vector<T> exceptions{pool};
  for (const auto& value : values) {
    const auto it = std::find(entries.begin(), entries.end(), value);
    inDictionary.push_back(it != entries.end());
    if (it != entries.end()) {
      indices.push_back(static_cast<uint32_t>(it - entries.begin()));
    } else {
      exceptions.push_back(value);
    }
  }
  // Flags are passed only with exceptions.
  if (exceptions.empty()) {
    inDictionary.clear();
  }
  return SharedDictionaryEncoding<T>::encode(
      std::span<const uint32_t>{indices.data(), indices.size()},
      std::span<const bool>{inDictionary.data(), inDictionary.size()},
      std::span<const T>{exceptions.data(), exceptions.size()},
      sharedDictionaryNestedPolicyCreator(),
      buffer,
      options);
}

} // namespace facebook::nimble::test
