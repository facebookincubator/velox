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

#include <string_view>

#include "velox/vector/VectorStream.h"

namespace facebook::velox::serializer::arrow {

/// Serializes Velox vectors using Arrow IPC stream format. Converts vectors
/// through the Arrow C Data Interface bridge and reads or writes a single-batch
/// Arrow IPC stream. Row-level RowVector nulls are not supported; column-level
/// and nested nulls are preserved.
class ArrowVectorSerde : public VectorSerde {
 public:
  ArrowVectorSerde() : VectorSerde(std::string(kSerdeName)) {}

  /// Estimates the serialized byte size for each range in 'ranges'.
  void estimateSerializedSize(
      const BaseVector* vector,
      const folly::Range<const IndexRange*>& ranges,
      vector_size_t** sizes,
      Scratch& scratch) override;

  /// Estimates the serialized byte size for each row index in 'rows'.
  void estimateSerializedSize(
      const BaseVector* vector,
      const folly::Range<const vector_size_t*>& rows,
      vector_size_t** sizes,
      Scratch& scratch) override;

  /// Creates an iterative serializer that accumulates rows across append()
  /// calls and emits a single Arrow IPC stream on flush().
  std::unique_ptr<IterativeVectorSerializer> createIterativeSerializer(
      RowTypePtr type,
      int32_t numRows,
      StreamArena* streamArena,
      const Options* options) override;

  /// Creates a batch serializer that writes a RowVector subset as a
  /// single-batch Arrow IPC stream.
  std::unique_ptr<BatchVectorSerializer> createBatchSerializer(
      memory::MemoryPool* pool,
      const Options* options) override;

  /// Deserializes a single-batch Arrow IPC stream from 'source' into 'result',
  /// consuming up to the stream's end-of-stream marker.
  void deserialize(
      ByteInputStream* source,
      velox::memory::MemoryPool* pool,
      RowTypePtr type,
      RowVectorPtr* result,
      const Options* options) override;

  /// Deserializes an Arrow IPC stream from 'source' into 'result'. Wraps
  /// contiguous, aligned, refcounted IOBuf memory directly without copying.
  void deserialize(
      const folly::IOBuf& source,
      velox::memory::MemoryPool* pool,
      RowTypePtr type,
      RowVectorPtr* result,
      const Options* options) override;

  /// Registers as the global default vector serde.
  static void registerVectorSerde();

  /// Registers in the named serde registry under kSerdeName.
  static void registerNamedVectorSerde();

  /// Registers in the named serde registry only if not already registered.
  static void tryRegisterNamedVectorSerde();

  /// Registers a factory in the serde factory registry under kSerdeName.
  static void registerVectorSerdeFactory();

  static std::string_view name() {
    return kSerdeName;
  }

 private:
  // Identifier used for registry lookup.
  static constexpr std::string_view kSerdeName{"ArrowIpc"};
};

} // namespace facebook::velox::serializer::arrow
