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

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

namespace facebook::velox::connector::paimon {

/// Roaring bitmap that writes the bytes of Paimon Java 1.4.1's RoaringBitmap32
/// or RoaringBitmap64, which wrap Java's RoaringBitmap and Roaring64Bitmap of
/// RoaringBitmap 1.2.1, to stay compatible with Paimon Java. Operations replay
/// how Java lays out the bitmap, so that serialize() writes Java's bytes.
///
/// A 32-bit bitmap is in the portable Roaring format. Each operation gives
/// every container the kind (array, bitmap or run) that Java's operation gives
/// it. Libraries such as CRoaring read and write the same format, but pick
/// other kinds for some containers.
///
/// A 64-bit bitmap is Java's Roaring64Bitmap serialization: the adaptive radix
/// tree from the high 48 bits of the values to their containers, and the store
/// of the containers, as Java laid them out. This is not the portable 64-bit
/// format of CRoaring and Iceberg.
///
/// Methods throw a user error for bytes that are not a bitmap. Bytes that end
/// early fail as an internal error of the stream that reads them.
class PaimonRoaringBitmap {
 public:
  /// A bitmap of 32-bit values for rbm32, or of 64-bit values for rbm64.
  enum class Type {
    k32Bit,
    k64Bit,
  };

  /// Creates an empty bitmap.
  static std::unique_ptr<PaimonRoaringBitmap> create(Type type);

  /// RoaringBitmap.deserialize or Roaring64Bitmap.deserialize: reads the
  /// bitmap in 'data'.
  static std::unique_ptr<PaimonRoaringBitmap> deserialize(
      Type type,
      std::string_view data);

  virtual ~PaimonRoaringBitmap() = default;

  virtual Type type() const = 0;

  /// Returns the bitmap in its serialized format. Paimon Java's serialize runs
  /// runOptimize first, which optimize() replays.
  virtual std::string serialize() const = 0;

  /// Adds the values of 'other', which must have the same type.
  virtual void orWith(const PaimonRoaringBitmap& other) = 0;

  /// Turns containers into runs where runs take fewer bytes. A 32-bit bitmap
  /// also turns runs into arrays or bitmaps where runs take more, as
  /// RoaringBitmap.runOptimize does; Roaring64Bitmap.runOptimize keeps them.
  virtual void optimize() = 0;

  /// Returns the number of values.
  virtual uint64_t cardinality() const = 0;

  /// Returns whether the bitmap holds 'value'.
  virtual bool contains(uint64_t value) const = 0;
};

} // namespace facebook::velox::connector::paimon
