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

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <fmt/core.h>

#include "absl/container/flat_hash_map.h"
#include "velox/dwio/nimble/common/Buffer.h"
#include "velox/dwio/nimble/common/Exceptions.h"
#include "velox/dwio/nimble/common/Vector.h"
#include "velox/dwio/nimble/encodings/SharedDictionaryEncoding.h"
#include "velox/dwio/nimble/encodings/selection/EncodingSelection.h"

#include "velox/common/Casts.h"
#include "velox/common/memory/Memory.h"

namespace facebook::nimble {

/// Maps dictionary values to their encoded shared dictionary indices.
template <typename T>
using DictionaryIndexType = absl::flat_hash_map<T, uint32_t>;

template <typename T>
DictionaryIndexType<T> buildDictionaryIndex(std::span<const T> alphabet) {
  NIMBLE_USER_CHECK_LE(
      alphabet.size(),
      kMaxSharedDictionarySize,
      "Shared dictionary size exceeds maximum.");
  DictionaryIndexType<T> dictionaryIndex;
  dictionaryIndex.reserve(alphabet.size());
  for (uint32_t i = 0; i < alphabet.size(); ++i) {
    const auto [_, inserted] = dictionaryIndex.emplace(alphabet[i], i);
    NIMBLE_USER_CHECK(inserted, "Shared dictionary has duplicate values.");
  }
  return dictionaryIndex;
}

template <typename T>
class StreamingSharedDictionaryBuilder;

template <typename T>
class ExternalSharedDictionaryBuilder;

/// Builds stable indices for one shared dictionary.
template <typename T>
class SharedDictionaryBuilder {
  static_assert(
      !std::is_same_v<T, std::string>,
      "Shared dictionary string values must use std::string_view.");

 public:
  /// Identifies how a writer-side shared dictionary builder owns or resolves
  /// its alphabet.
  enum class Kind : uint8_t {
    /// Builds an alphabet by inserting missing values during lookup.
    Streaming = 0,
    /// Uses an externally supplied alphabet and value-to-index map.
    External = 1,
  };

  virtual ~SharedDictionaryBuilder() = default;

  /// Mapping produced by lookup().
  /// Streaming builders insert missing entries during lookup and report those
  /// entries here so callers can estimate alphabet cost.
  class Mapping {
   public:
    explicit Mapping(velox::memory::MemoryPool* pool)
        : indices_{pool}, inDictionary_{pool} {}

    /// Returns the dictionary index of each input value passed to lookup()
    /// that the dictionary holds, in input order. That is every value, unless
    /// inDictionary() is non-empty.
    std::span<const uint32_t> indices() const {
      return indices_;
    }

    /// Returns one flag per input value, true for a value the dictionary
    /// holds. Empty when the dictionary holds every value, which is always
    /// the case for streaming builders. A value the dictionary lacks is a
    /// miss. E.g. with the alphabet ["us", "ca"], the values ["ca", "mx",
    /// "us"] give inDictionary() [true, false, true] and indices() [1, 0].
    std::span<const bool> inDictionary() const {
      return inDictionary_;
    }

    /// Returns how many distinct values lookup() inserted into a streaming
    /// dictionary. Streaming builders append them, so they are the last
    /// entries of alphabet(); external builders never insert.
    uint32_t newEntryCount() const {
      return newEntryCount_;
    }

   private:
    friend class StreamingSharedDictionaryBuilder<T>;
    friend class ExternalSharedDictionaryBuilder<T>;

    // One dictionary index per input value the dictionary holds.
    Vector<uint32_t> indices_;
    // One flag per input value, or empty when every value is in the
    // dictionary.
    Vector<bool> inDictionary_;
    // Number of distinct values inserted into a streaming dictionary by
    // lookup(), tracked as a count so the values are not copied twice.
    uint32_t newEntryCount_{0};
  };

  virtual Kind kind() const = 0;

  /// Returns a stable debug string for a builder kind.
  static std::string kindString(Kind kind) {
    switch (kind) {
      case Kind::Streaming:
        return "Streaming";
      case Kind::External:
        return "External";
    }
    return fmt::format("Unknown: {}", static_cast<int>(kind));
  }

  /// Returns the lifetime and lookup namespace for this dictionary.
  SharedDictionaryScope scope() const {
    return scope_;
  }

  /// Returns the dictionary id within scope().
  uint32_t dictionaryId() const {
    return dictionaryId_;
  }

  /// Maps values to dictionary indices. Streaming builders insert missing
  /// values immediately. External builders flag them as misses in
  /// Mapping::inDictionary() because their alphabet is prebuilt and cannot
  /// grow.
  Mapping lookup(std::span<const T> values) {
    return lookupImpl(values);
  }

  /// Clears stripe-owned alphabet state before values from the next stripe are
  /// looked up. External builders do not reset because their dictionaries are
  /// prebuilt.
  void reset() {
    resetImpl();
  }

  /// Returns the current alphabet entries.
  virtual std::span<const T> alphabet() const = 0;

 protected:
  SharedDictionaryBuilder(
      SharedDictionaryScope scope,
      uint32_t dictionaryId,
      velox::memory::MemoryPool* pool)
      : scope_{scope},
        dictionaryId_{dictionaryId},
        pool_{velox::checkedNotNull(pool)} {}

  velox::memory::MemoryPool* pool() const {
    return pool_;
  }

  virtual Mapping lookupImpl(std::span<const T> values) = 0;

  virtual void resetImpl() = 0;

 private:
  const SharedDictionaryScope scope_;
  const uint32_t dictionaryId_;
  velox::memory::MemoryPool* const pool_;
};

/// Streaming dictionary builder for stripe/file-owned alphabets.
template <typename T>
class StreamingSharedDictionaryBuilder final
    : public SharedDictionaryBuilder<T> {
 public:
  using Mapping = typename SharedDictionaryBuilder<T>::Mapping;
  using Kind = typename SharedDictionaryBuilder<T>::Kind;

  StreamingSharedDictionaryBuilder(
      SharedDictionaryScope scope,
      uint32_t dictionaryId,
      velox::memory::MemoryPool* pool)
      : SharedDictionaryBuilder<T>{scope, dictionaryId, pool}, alphabet_{pool} {
    NIMBLE_CHECK_NE(
        scope,
        SharedDictionaryScope::External,
        "Streaming shared dictionary builder cannot use external scope.");
    if constexpr (std::is_same_v<T, std::string_view>) {
      stringBuffer_ = std::make_unique<Buffer>(*this->pool());
    }
  }

  Kind kind() const final {
    return Kind::Streaming;
  }

  std::span<const T> alphabet() const final {
    return {alphabet_.data(), alphabet_.size()};
  }

 protected:
  Mapping lookupImpl(std::span<const T> values) final {
    Mapping mapping{this->pool()};
    mapping.indices_.reserve(values.size());

    for (const auto& value : values) {
      const auto it = alphabetIndex_.find(value);
      if (it != alphabetIndex_.end()) {
        mapping.indices_.push_back(it->second);
        continue;
      }

      const auto index = alphabet_.size();
      NIMBLE_USER_CHECK_LT(
          index,
          kMaxSharedDictionarySize,
          "Shared dictionary size exceeds maximum.");
      const auto dictionaryIndex = static_cast<uint32_t>(index);
      const auto storedValue = storeValue(value);
      const auto [alphabetIndexIt, inserted] =
          alphabetIndex_.emplace(storedValue, dictionaryIndex);
      NIMBLE_CHECK(
          inserted,
          "Shared dictionary mapping insertion failed because the value already exists: value={}, existingIndex={}, newIndex={}.",
          value,
          alphabetIndexIt->second,
          dictionaryIndex);
      alphabet_.push_back(storedValue);
      ++mapping.newEntryCount_;
      mapping.indices_.push_back(dictionaryIndex);
    }
    return mapping;
  }

  void resetImpl() final {
    // Clear the views before the storage they point into: Buffer::reset()
    // invalidates every string_view previously handed out.
    alphabet_.clear();
    alphabetIndex_.clear();
    if constexpr (std::is_same_v<T, std::string_view>) {
      stringBuffer_->reset();
    }
  }

 private:
  T storeValue(const T& value) {
    if constexpr (std::is_same_v<T, std::string_view>) {
      return stringBuffer_->writeString(value);
    } else {
      return value;
    }
  }

  Vector<T> alphabet_;
  DictionaryIndexType<T> alphabetIndex_;
  // Backing storage for the alphabet's string bytes. Both alphabet_ and
  // alphabetIndex_ hold string_views into it, so it must keep earlier views
  // valid as it grows; Buffer's chunks never move already-written bytes.
  // Held by pointer, not by value or optional: Buffer embeds a mutex and its
  // chunk bookkeeping, and only string alphabets ever need one. Null for
  // numeric alphabets, which also avoids Buffer allocating its first chunk in
  // its constructor.
  std::unique_ptr<Buffer> stringBuffer_;
};

/// Builder for externally supplied dictionaries.
template <typename T>
class ExternalSharedDictionaryBuilder final
    : public SharedDictionaryBuilder<T> {
 public:
  using Mapping = typename SharedDictionaryBuilder<T>::Mapping;
  using Kind = typename SharedDictionaryBuilder<T>::Kind;

  ExternalSharedDictionaryBuilder(
      SharedDictionaryScope scope,
      std::span<const T> alphabet,
      uint32_t dictionaryId,
      velox::memory::MemoryPool* pool)
      : SharedDictionaryBuilder<T>{checkScope(scope), dictionaryId, pool},
        alphabet_{alphabet},
        dictionaryIndex_{buildDictionaryIndex(alphabet)} {}

  Kind kind() const final {
    return Kind::External;
  }

  std::span<const T> alphabet() const final {
    return alphabet_;
  }

 protected:
  // A pruned dictionary, which keeps only some of a column's values, misses
  // the rest. Safe to call from several threads at once: the
  // dictionary never changes.
  Mapping lookupImpl(std::span<const T> values) final {
    Mapping mapping{this->pool()};
    mapping.indices_.reserve(values.size());
    for (size_t i = 0; i < values.size(); ++i) {
      const auto it = dictionaryIndex_.find(values[i]);
      const bool found = it != dictionaryIndex_.end();
      if (found) {
        mapping.indices_.push_back(it->second);
        if (!mapping.inDictionary_.empty()) {
          mapping.inDictionary_.push_back(true);
        }
      } else {
        if (mapping.inDictionary_.empty()) {
          // Flags start at the first miss: every value before it was found.
          mapping.inDictionary_.reserve(values.size());
          mapping.inDictionary_.resize(i, true);
        }
        mapping.inDictionary_.push_back(false);
      }
    }
    return mapping;
  }

  void resetImpl() final {
    NIMBLE_UNSUPPORTED(
        "{} shared dictionary builder does not support reset().",
        SharedDictionaryBuilder<T>::kindString(this->kind()));
  }

 private:
  static SharedDictionaryScope checkScope(SharedDictionaryScope scope) {
    NIMBLE_CHECK(
        scope == SharedDictionaryScope::File ||
            scope == SharedDictionaryScope::External,
        "External shared dictionary builder requires file or external scope.");
    return scope;
  }

  const std::span<const T> alphabet_;
  const DictionaryIndexType<T> dictionaryIndex_;
};

} // namespace facebook::nimble
