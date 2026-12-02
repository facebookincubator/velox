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
#include <vector>

#include "velox/type/Type.h"
#include "velox/vector/BaseVector.h"
#include "velox/vector/SimpleVector.h"

namespace facebook::velox::connector::paimon::aggregate {

/// Reference to a value in a vector of any encoding. A null 'vector' stands for
/// a null value.
struct ValueRef {
  const BaseVector* vector{nullptr};
  vector_size_t index{0};

  bool isNull() const {
    return vector == nullptr || vector->isNullAt(index);
  }
};

/// Returns the non-null value 'value', of type T.
template <typename T>
T valueAt(const ValueRef& value) {
  return value.vector->asUnchecked<SimpleVector<T>>()->valueAt(value.index);
}

/// An entry of a map value.
struct MapEntry {
  ValueRef key;
  ValueRef value;
};

/// Returns the elements of the non-null array 'array'.
std::vector<ValueRef> arrayElements(const ValueRef& array);

/// Returns the entries of the non-null map 'map'.
std::vector<MapEntry> mapEntries(const ValueRef& map);

/// Returns field 'field' of the non-null row 'row'.
ValueRef rowField(const ValueRef& row, column_index_t field);

/// Returns the fields of the non-null row 'row'.
std::vector<ValueRef> rowFields(const ValueRef& row);

/// Copies 'value' to row 'index' of 'target'.
void copyValue(const ValueRef& value, vector_size_t index, BaseVector& target);

/// Writes 'elements' to row 'row' of 'output', a flat array vector, after the
/// elements of its other rows.
void writeArray(
    const std::vector<ValueRef>& elements,
    vector_size_t row,
    BaseVector& output);

/// Writes 'entries' to row 'row' of 'output', a flat map vector, after the
/// entries of its other rows.
void writeMap(
    const std::vector<MapEntry>& entries,
    vector_size_t row,
    BaseVector& output);

/// Paimon Java's MurmurHashUtils.hashBytes with seed 42: hashes the 4-byte
/// little-endian words, then each remaining byte, sign-extended, as a word of
/// its own. Equals MurmurHashUtils.hashBytesByWords for sizes that are
/// multiples of 4.
int32_t hashBytes(std::string_view bytes);

/// Whether Java's HashMap and HashSet tell the values of 'type' apart by
/// identity, as Paimon Java's element getters return byte[] for binaries and
/// ColumnarArray, which does not override hashCode, for arrays. Such values
/// are never equal.
bool comparesByIdentity(const Type& type);

/// Java's hashCode of the non-null value 'value' of 'type', a type that
/// Paimon Java's element getters return as a boxed primitive, BinaryString,
/// Decimal or Timestamp.
int32_t javaHashCode(const Type& type, const ValueRef& value);

/// Java's equals of the non-null values 'left' and 'right' of 'type', a type
/// that javaHashCode() takes.
bool javaEquals(const Type& type, const ValueRef& left, const ValueRef& right);

/// Whether Java can hash the values of 'type', which it cannot for rows and
/// maps: their ColumnarRow and ColumnarMap throw on hashCode.
bool isHashable(const Type& type);

/// Equality of the non-null values 'left' and 'right' of 'type' as Paimon
/// Java's generated RecordEqualiser compares fields: primitives with ==, so
/// that NaN is not equal to itself and -0.0 equals 0.0, binaries by content,
/// rows field by field, arrays element by element, where a null element equals
/// no element, and maps as Java maps, where a null value equals no value.
bool generatedEquals(
    const Type& type,
    const ValueRef& left,
    const ValueRef& right);

/// Equality of the non-null rows 'left' and 'right' of 'type' as the
/// RecordEqualiser that Paimon Java generates compares them: two null fields
/// are equal.
bool generatedRowEquals(
    const RowType& type,
    const ValueRef& left,
    const ValueRef& right);

/// Compares two non-null values as Paimon Java's InternalRowUtils.compare
/// does. Takes the types that 'min' and 'max' compare, and the hashed key types
/// whose PaimonHashMap bins can become trees, which excludes booleans.
int32_t compareValues(
    const BaseVector& left,
    vector_size_t leftRow,
    const BaseVector& right,
    vector_size_t rightRow);

} // namespace facebook::velox::connector::paimon::aggregate
