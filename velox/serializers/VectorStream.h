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

#include "velox/common/memory/StreamArena.h"
#include "velox/serializers/PrestoSerializer.h"
#include "velox/vector/BaseVector.h"
#include "velox/vector/FlatMapVector.h"

namespace facebook::velox::serializer::presto::detail {
// Appendable container for serialized values. To append a value at a
// time, call appendNull or appendNonNull first. Then call appendLength if the
// type has a length. A null value has a length of 0. Then call appendValue if
// the value was not null.
class VectorStream {
 public:
  // This constructor takes an optional encoding and vector. In cases where the
  // vector (data) is not available when the stream is created, callers can also
  // manually specify the encoding, which only applies to the top level stream.
  // If both are specified, `encoding` takes precedence over the actual
  // encoding of `vector`. Only 'flat' encoding can take precedence over the
  // input data encoding.
  VectorStream(
      const TypePtr& type,
      std::optional<VectorEncoding::Simple> encoding,
      std::optional<VectorPtr> vector,
      StreamArena* streamArena,
      int32_t initialNumRows,
      const PrestoVectorSerde::PrestoOptions& opts);

  void flattenStream(const VectorPtr& vector, int32_t initialNumRows);

  std::optional<VectorEncoding::Simple> getEncoding(
      std::optional<VectorEncoding::Simple> encoding,
      std::optional<VectorPtr> vector) {
    if (encoding.has_value()) {
      return encoding;
    } else if (vector.has_value()) {
      return vector.value()->encoding();
    } else {
      return std::nullopt;
    }
  }

  std::optional<VectorPtr> getChildAt(
      std::optional<VectorPtr> vector,
      size_t idx) {
    if (!vector.has_value()) {
      return std::nullopt;
    }

    if ((*vector)->encoding() == VectorEncoding::Simple::ROW) {
      return (*vector)->as<RowVector>()->childAt(idx);
    }
    return std::nullopt;
  }

  void initializeHeader(std::string_view name, StreamArena& streamArena) {
    // Allocations from stream arena must be aligned size.
    static constexpr uint32_t kHeaderSize = 64;
    VELOX_CHECK_GE(kHeaderSize, name.size() + sizeof(int32_t));
    streamArena.newRange(kHeaderSize, nullptr, &header_);
    if (header_.size < kHeaderSize) {
      // StreamArena::newRange() does not guarantee the size. If returned range
      // does not have enough space, allocate a new one. The second arena
      // allocation will allocate a new slab which must have enough size.
      streamArena.newRange(kHeaderSize, nullptr, &header_);
      VELOX_CHECK_EQ(header_.size, kHeaderSize);
    }
    header_.size = name.size() + sizeof(int32_t);
    folly::storeUnaligned<int32_t>(
        header_.buffer, static_cast<int32_t>(name.size()));
    ::memcpy(header_.buffer + sizeof(int32_t), &name[0], name.size());
  }

  void appendNull() {
    if (nonNullCount_ && nullCount_ == 0) {
      nulls_.appendBool(false, nonNullCount_);
    }
    nulls_.appendBool(true, 1);
    ++nullCount_;
    if (hasLengths_) {
      appendLength(0);
    }
  }

  void appendNonNull(int32_t count = 1) {
    if (nullCount_ > 0) {
      nulls_.appendBool(false, count);
    }
    nonNullCount_ += count;
  }

  // Throws if the end offset would not fit the page's 32-bit offsets. Callers
  // append a value after its length, so a value that does not fit is never
  // copied.
  void appendLength(int32_t length) {
    const int64_t totalLength = static_cast<int64_t>(totalLength_) + length;
    VELOX_CHECK_LE(
        totalLength,
        std::numeric_limits<int32_t>::max(),
        "Serialized page exceeds 2GB");
    totalLength_ = static_cast<int32_t>(totalLength);
    lengths_.appendOne<int32_t>(totalLength_);
  }

  void appendNulls(
      const uint64_t* nulls,
      int32_t begin,
      int32_t end,
      int32_t numNonNull);

  // Appends a zero length for each null bit and a length from lengthFunc(row)
  // for non-nulls in rows.
  template <typename LengthFunc>
  void appendLengths(
      const uint64_t* nulls,
      folly::Range<const vector_size_t*> rows,
      int32_t numNonNull,
      LengthFunc lengthFunc) {
    const auto numRows = static_cast<int32_t>(rows.size());
    if (nulls == nullptr) {
      appendNonNull(numRows);
    } else {
      appendNulls(nulls, 0, numRows, numNonNull);
    }
    if (numRows == 0) {
      return;
    }

    Scratch scratch;
    AppendWindow<int32_t> window(lengths_, scratch);
    auto* output = reinterpret_cast<int32_t*>(window.get(numRows));
    if (nulls == nullptr) {
      for (auto i = 0; i < numRows; ++i) {
        totalLength_ += static_cast<int32_t>(lengthFunc(rows[i]));
        folly::storeUnaligned<int32_t>(output + i, totalLength_);
      }
    } else {
      for (auto i = 0; i < numRows; ++i) {
        if (bits::isBitSet(nulls, i)) {
          totalLength_ += static_cast<int32_t>(lengthFunc(rows[i]));
        }
        folly::storeUnaligned<int32_t>(output + i, totalLength_);
      }
    }
  }

  template <typename T>
  void append(folly::Range<const T*> values) {
    values_.append(values);
  }

  template <typename T>
  void appendOne(const T& value) {
    append(folly::Range(&value, 1));
  }

  bool isDictionaryStream() const {
    return isDictionaryStream_;
  }

  bool isConstantStream() const {
    return isConstantStream_;
  }

  // Switches a map stream to the FLAT_MAP encoding on the first flat map
  // appended to it. Throws if the stream already holds regular maps.
  void startFlatMap();

  bool isFlatMapStream() const {
    return flatMapKeys_ != nullptr;
  }

  // Returns the number of rows appended so far, including nulls.
  int32_t numRows() const {
    return nullCount_ + nonNullCount_;
  }

  // Returns the channel in a FLAT_MAP stream of the key at 'index' in 'keys',
  // and whether the key is new to the stream. The values of the key at a
  // channel go to the child stream after the channel, 1 + channel. The caller
  // appends a new key to the key column, the first child stream.
  std::pair<int32_t, bool> addFlatMapKey(
      const VectorPtr& keys,
      vector_size_t index);

  // Records which of 'numRows' rows starting at 'firstRow' of a FLAT_MAP stream
  // have the key at 'channel', given by a bit per row in 'present'.
  void setFlatMapPresence(
      int32_t channel,
      const uint64_t* present,
      int32_t firstRow,
      int32_t numRows);

  bool preserveEncodings() const {
    return opts_.preserveEncodings;
  }

  VectorStream* childAt(int32_t index) {
    return &children_[index];
  }

  ByteOutputStream& values() {
    return values_;
  }

  auto& nulls() {
    return nulls_;
  }

  // Returns the size to flush to OutputStream before calling `flush`.
  size_t serializedSize();

  // Writes out the accumulated contents. Does not change the state.
  void flush(OutputStream* out);

  void flushNulls(OutputStream* out);

  bool isLongDecimal() const {
    return isLongDecimal_;
  }

  bool isUuid() const {
    return isUuid_;
  }

  bool isIpAddress() const {
    return isIpAddress_;
  }

  bool isIpPrefix() const {
    return isIpPrefix_;
  }

  void clear();

 private:
  void initializeFlatStream(
      std::optional<VectorPtr> vector,
      vector_size_t initialNumRows);

  void flushFlatMap(OutputStream* out);

  const TypePtr type_;
  StreamArena* const streamArena_;
  const bool isLongDecimal_;
  const bool isUuid_;
  const bool isIpAddress_;
  const bool isIpPrefix_;
  const PrestoVectorSerde::PrestoOptions opts_;
  std::optional<VectorEncoding::Simple> encoding_;
  int32_t nonNullCount_{0};
  int32_t nullCount_{0};
  int32_t totalLength_{0};
  bool hasLengths_{false};
  ByteRange header_;
  ByteOutputStream nulls_;
  ByteOutputStream lengths_;
  ByteOutputStream values_;
  std::vector<VectorStream, memory::StlAllocator<VectorStream>> children_;
  bool isDictionaryStream_{false};
  bool isConstantStream_{false};
  // A flat map with no rows whose distinct keys are those of a FLAT_MAP stream,
  // in the order of their channels. The in-map buffer of each key has a bit per
  // row of the stream, set where the row has the key, and ends with the last
  // append that had the key. Set only for a FLAT_MAP stream, so other streams
  // do not grow.
  std::unique_ptr<FlatMapVector> flatMapKeys_;
};

template <>
inline void VectorStream::append(folly::Range<const StringView*> values) {
  for (auto& value : values) {
    auto size = value.size();
    appendLength(size);
    values_.appendStringView(value);
  }
}

template <>
void VectorStream::append(folly::Range<const Timestamp*> values);

template <>
void VectorStream::append(folly::Range<const bool*> values);

template <>
void VectorStream::append(folly::Range<const int128_t*> values);
} // namespace facebook::velox::serializer::presto::detail
