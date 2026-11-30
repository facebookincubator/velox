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
#include "velox/connectors/paimon/aggregate/PaimonValues.h"

#include <cstring>

#include "velox/functions/sparksql/JavaFloatingPoint.h"
#include "velox/vector/ComplexVector.h"

namespace facebook::velox::connector::paimon::aggregate {
namespace {

using functions::sparksql::JavaFloatingPoint;

// MurmurHash3 as Paimon Java's MurmurHashUtils implements it.
uint32_t mixK1(uint32_t k1) {
  k1 *= 0xcc9e2d51;
  k1 = (k1 << 15) | (k1 >> 17);
  return k1 * 0x1b873593;
}

uint32_t mixH1(uint32_t h1, uint32_t k1) {
  h1 ^= k1;
  h1 = (h1 << 13) | (h1 >> 19);
  return h1 * 5 + 0xe6546b64;
}

// Java's Long.hashCode.
int32_t longHashCode(int64_t value) {
  return static_cast<int32_t>(
      value ^ static_cast<int64_t>(static_cast<uint64_t>(value) >> 32));
}

// Java's BigDecimal.hashCode, which Paimon Java's Decimal returns: 31 times
// the hash code of the unscaled BigInteger, whose magnitude hashes as
// big-endian ints, plus the scale.
int32_t decimalHashCode(int128_t unscaled, uint8_t scale) {
  const bool negative = unscaled < 0;
  auto magnitude = negative ? -static_cast<unsigned __int128>(unscaled)
                            : static_cast<unsigned __int128>(unscaled);
  uint32_t hash{0};
  bool leading{true};
  for (int32_t shift = 96; shift >= 0; shift -= 32) {
    const auto word = static_cast<uint32_t>(magnitude >> shift);
    if (leading && word == 0) {
      continue;
    }
    leading = false;
    hash = 31 * hash + word;
  }
  if (negative) {
    hash = 0 - hash;
  }
  return static_cast<int32_t>(31 * hash + scale);
}

// Paimon Java's Timestamp.hashCode, of the epoch milliseconds and the
// nanoseconds within the millisecond.
int32_t timestampHashCode(const Timestamp& value) {
  const auto nanos = static_cast<int64_t>(value.getNanos());
  const int64_t millis = value.getSeconds() * 1'000 + nanos / 1'000'000;
  const auto nanoOfMilli = static_cast<uint32_t>(nanos % 1'000'000);
  const auto hash = static_cast<uint32_t>(
      static_cast<int32_t>(millis) ^ static_cast<int32_t>(millis >> 32));
  return static_cast<int32_t>(31 * hash + nanoOfMilli);
}

// Returns the entry of the Java map that Paimon Java converts 'entries' to
// for key 'key', the last entry of the key, or nullptr if 'key' has none.
// 'keyType' must not compare by identity.
const MapEntry* findJavaMapEntry(
    const Type& keyType,
    const std::vector<MapEntry>& entries,
    const ValueRef& key) {
  for (auto it = entries.rbegin(); it != entries.rend(); ++it) {
    const bool keyNull = key.isNull();
    const bool entryKeyNull = it->key.isNull();
    if (keyNull || entryKeyNull) {
      if (keyNull && entryKeyNull) {
        return &*it;
      }
      continue;
    }
    if (javaEquals(keyType, key, it->key)) {
      return &*it;
    }
  }
  return nullptr;
}

} // namespace

// The functions below read one value, so they peel the dictionary and constant
// wrappers of that value with wrappedVector() and wrappedIndex(), as
// ArrayVector::compare does, rather than decode the whole vector.
std::vector<ValueRef> arrayElements(const ValueRef& array) {
  const auto* base = array.vector->wrappedVector()->asUnchecked<ArrayVector>();
  const auto index = array.vector->wrappedIndex(array.index);
  const auto offset = base->offsetAt(index);
  const auto size = base->sizeAt(index);
  std::vector<ValueRef> elements;
  elements.reserve(size);
  for (vector_size_t i = 0; i < size; ++i) {
    elements.push_back({base->elements().get(), offset + i});
  }
  return elements;
}

std::vector<MapEntry> mapEntries(const ValueRef& map) {
  const auto* base = map.vector->wrappedVector()->asUnchecked<MapVector>();
  const auto index = map.vector->wrappedIndex(map.index);
  const auto offset = base->offsetAt(index);
  const auto size = base->sizeAt(index);
  std::vector<MapEntry> entries;
  entries.reserve(size);
  for (vector_size_t i = 0; i < size; ++i) {
    entries.push_back(
        {{base->mapKeys().get(), offset + i},
         {base->mapValues().get(), offset + i}});
  }
  return entries;
}

ValueRef rowField(const ValueRef& row, column_index_t field) {
  const auto* base = row.vector->wrappedVector()->asUnchecked<RowVector>();
  return {base->childAt(field).get(), row.vector->wrappedIndex(row.index)};
}

std::vector<ValueRef> rowFields(const ValueRef& row) {
  const auto* base = row.vector->wrappedVector()->asUnchecked<RowVector>();
  const auto index = row.vector->wrappedIndex(row.index);
  std::vector<ValueRef> fields;
  fields.reserve(base->childrenSize());
  for (const auto& child : base->children()) {
    fields.push_back({child.get(), index});
  }
  return fields;
}

void copyValue(const ValueRef& value, vector_size_t index, BaseVector& target) {
  if (value.isNull()) {
    target.setNull(index, true);
    return;
  }
  target.copy(value.vector, index, value.index, 1);
}

void writeArray(
    const std::vector<ValueRef>& elements,
    vector_size_t row,
    BaseVector& output) {
  auto* array = output.asChecked<ArrayVector>();
  const auto& outputElements = array->elements();
  const auto offset = outputElements->size();
  const auto size = static_cast<vector_size_t>(elements.size());
  outputElements->resize(offset + size);
  for (vector_size_t i = 0; i < size; ++i) {
    copyValue(elements[i], offset + i, *outputElements);
  }
  array->setOffsetAndSize(row, offset, size);
  array->setNull(row, false);
}

void writeMap(
    const std::vector<MapEntry>& entries,
    vector_size_t row,
    BaseVector& output) {
  auto* map = output.asChecked<MapVector>();
  const auto& keys = map->mapKeys();
  const auto& values = map->mapValues();
  const auto offset = keys->size();
  const auto size = static_cast<vector_size_t>(entries.size());
  keys->resize(offset + size);
  values->resize(offset + size);
  for (vector_size_t i = 0; i < size; ++i) {
    copyValue(entries[i].key, offset + i, *keys);
    copyValue(entries[i].value, offset + i, *values);
  }
  map->setOffsetAndSize(row, offset, size);
  map->setNull(row, false);
}

int32_t hashBytes(std::string_view bytes) {
  uint32_t h1{42};
  const auto aligned = bytes.size() - bytes.size() % 4;
  for (size_t i = 0; i < aligned; i += 4) {
    uint32_t word;
    std::memcpy(&word, bytes.data() + i, sizeof(word));
    h1 = mixH1(h1, mixK1(word));
  }
  for (size_t i = aligned; i < bytes.size(); ++i) {
    h1 = mixH1(h1, mixK1(static_cast<uint32_t>(static_cast<int8_t>(bytes[i]))));
  }
  h1 ^= static_cast<uint32_t>(bytes.size());
  h1 ^= h1 >> 16;
  h1 *= 0x85ebca6b;
  h1 ^= h1 >> 13;
  h1 *= 0xc2b2ae35;
  h1 ^= h1 >> 16;
  return static_cast<int32_t>(h1);
}

bool comparesByIdentity(const Type& type) {
  return type.kind() == TypeKind::VARBINARY || type.kind() == TypeKind::ARRAY;
}

int32_t javaHashCode(const Type& type, const ValueRef& value) {
  if (type.isDecimal()) {
    const auto [_, scale] = getDecimalPrecisionScale(type);
    const int128_t unscaled = type.isShortDecimal() ? valueAt<int64_t>(value)
                                                    : valueAt<int128_t>(value);
    return decimalHashCode(unscaled, scale);
  }
  switch (type.kind()) {
    case TypeKind::BOOLEAN:
      return valueAt<bool>(value) ? 1231 : 1237;
    case TypeKind::TINYINT:
      return valueAt<int8_t>(value);
    case TypeKind::SMALLINT:
      return valueAt<int16_t>(value);
    case TypeKind::INTEGER:
      return valueAt<int32_t>(value);
    case TypeKind::BIGINT:
      return longHashCode(valueAt<int64_t>(value));
    case TypeKind::REAL:
      return static_cast<int32_t>(
          JavaFloatingPoint::bits(valueAt<float>(value)));
    case TypeKind::DOUBLE:
      return longHashCode(
          static_cast<int64_t>(
              JavaFloatingPoint::bits(valueAt<double>(value))));
    case TypeKind::VARCHAR: {
      const auto text = valueAt<StringView>(value);
      return hashBytes(text);
    }
    case TypeKind::TIMESTAMP:
      return timestampHashCode(valueAt<Timestamp>(value));
    case TypeKind::VARBINARY:
    case TypeKind::HUGEINT:
    case TypeKind::ARRAY:
    case TypeKind::MAP:
    case TypeKind::ROW:
    case TypeKind::UNKNOWN:
    case TypeKind::FUNCTION:
    case TypeKind::OPAQUE:
    case TypeKind::INVALID:
      // Callers compare binaries and arrays by identity and never hash rows or
      // maps. HUGEINT holds only long decimals, which return above.
      VELOX_UNREACHABLE(
          "Unexpected type of a hashed value: {}", type.toString());
    default:
      VELOX_FAIL("Unknown TypeKind: {}", static_cast<int>(type.kind()));
  }
}

bool javaEquals(const Type& type, const ValueRef& left, const ValueRef& right) {
  switch (type.kind()) {
    case TypeKind::REAL:
      return JavaFloatingPoint::bits(valueAt<float>(left)) ==
          JavaFloatingPoint::bits(valueAt<float>(right));
    case TypeKind::DOUBLE:
      return JavaFloatingPoint::bits(valueAt<double>(left)) ==
          JavaFloatingPoint::bits(valueAt<double>(right));
    case TypeKind::BOOLEAN:
    case TypeKind::TINYINT:
    case TypeKind::SMALLINT:
    case TypeKind::INTEGER:
    case TypeKind::BIGINT:
    case TypeKind::HUGEINT:
    case TypeKind::TIMESTAMP:
    case TypeKind::VARCHAR:
      // Booleans, integers, decimals, timestamps and strings are equal by
      // value.
      return left.vector->equalValueAt(right.vector, left.index, right.index);
    case TypeKind::VARBINARY:
    case TypeKind::ARRAY:
    case TypeKind::MAP:
    case TypeKind::ROW:
    case TypeKind::UNKNOWN:
    case TypeKind::FUNCTION:
    case TypeKind::OPAQUE:
    case TypeKind::INVALID:
      // javaHashCode() does not take these types.
      VELOX_UNREACHABLE(
          "Unexpected type of compared values: {}", type.toString());
    default:
      VELOX_FAIL("Unknown TypeKind: {}", static_cast<int>(type.kind()));
  }
}

bool generatedRowEquals(
    const RowType& type,
    const ValueRef& left,
    const ValueRef& right) {
  for (column_index_t i = 0; i < type.size(); ++i) {
    const auto leftField = rowField(left, i);
    const auto rightField = rowField(right, i);
    const bool leftNull = leftField.isNull();
    const bool rightNull = rightField.isNull();
    if (leftNull && rightNull) {
      continue;
    }
    if (leftNull || rightNull ||
        !generatedEquals(*type.childAt(i), leftField, rightField)) {
      return false;
    }
  }
  return true;
}

bool isHashable(const Type& type) {
  return type.kind() != TypeKind::ROW && type.kind() != TypeKind::MAP;
}

bool generatedEquals(
    const Type& type,
    const ValueRef& left,
    const ValueRef& right) {
  switch (type.kind()) {
    case TypeKind::REAL:
      return valueAt<float>(left) == valueAt<float>(right);
    case TypeKind::DOUBLE:
      return valueAt<double>(left) == valueAt<double>(right);
    case TypeKind::ROW:
      return generatedRowEquals(type.asRow(), left, right);
    case TypeKind::ARRAY: {
      const auto leftElements = arrayElements(left);
      const auto rightElements = arrayElements(right);
      if (leftElements.size() != rightElements.size()) {
        return false;
      }
      for (size_t i = 0; i < leftElements.size(); ++i) {
        if (leftElements[i].isNull() || rightElements[i].isNull() ||
            !generatedEquals(
                *type.childAt(0), leftElements[i], rightElements[i])) {
          return false;
        }
      }
      return true;
    }
    case TypeKind::MAP: {
      const auto& keyType = *type.childAt(0);
      const auto leftEntries = mapEntries(left);
      const auto rightEntries = mapEntries(right);
      if (leftEntries.size() != rightEntries.size()) {
        return false;
      }
      if (leftEntries.empty()) {
        return true;
      }
      if (comparesByIdentity(keyType)) {
        return false;
      }
      // Java puts the entries in HashMaps, which hash the keys.
      if (!isHashable(keyType)) {
        VELOX_USER_FAIL(
            "Paimon aggregate functions cannot compare maps with keys of type "
            "{}, as Paimon Java cannot",
            keyType.toString());
      }
      for (const auto& entry : leftEntries) {
        const auto* leftEntry =
            findJavaMapEntry(keyType, leftEntries, entry.key);
        const auto* rightEntry =
            findJavaMapEntry(keyType, rightEntries, entry.key);
        if (rightEntry == nullptr || leftEntry->value.isNull() ||
            rightEntry->value.isNull() ||
            !generatedEquals(
                *type.childAt(1), leftEntry->value, rightEntry->value)) {
          return false;
        }
      }
      return true;
    }
    case TypeKind::BOOLEAN:
    case TypeKind::TINYINT:
    case TypeKind::SMALLINT:
    case TypeKind::INTEGER:
    case TypeKind::BIGINT:
    case TypeKind::HUGEINT:
    case TypeKind::TIMESTAMP:
    case TypeKind::VARCHAR:
    case TypeKind::VARBINARY:
      // Booleans, integers, decimals, timestamps, strings and binaries are
      // equal by value.
      return left.vector->equalValueAt(right.vector, left.index, right.index);
    case TypeKind::UNKNOWN:
    case TypeKind::FUNCTION:
    case TypeKind::OPAQUE:
    case TypeKind::INVALID:
      // No Paimon type maps to these types.
      VELOX_UNREACHABLE(
          "Unexpected type of compared values: {}", type.toString());
    default:
      VELOX_FAIL("Unknown TypeKind: {}", static_cast<int>(type.kind()));
  }
}

int32_t compareValues(
    const BaseVector& left,
    vector_size_t leftRow,
    const BaseVector& right,
    vector_size_t rightRow) {
  switch (left.typeKind()) {
    case TypeKind::REAL:
      return functions::sparksql::JavaFloatingPoint::compare(
          left.asUnchecked<SimpleVector<float>>()->valueAt(leftRow),
          right.asUnchecked<SimpleVector<float>>()->valueAt(rightRow));
    case TypeKind::DOUBLE:
      return functions::sparksql::JavaFloatingPoint::compare(
          left.asUnchecked<SimpleVector<double>>()->valueAt(leftRow),
          right.asUnchecked<SimpleVector<double>>()->valueAt(rightRow));
    case TypeKind::TINYINT:
    case TypeKind::SMALLINT:
    case TypeKind::INTEGER:
    case TypeKind::BIGINT:
    case TypeKind::HUGEINT:
    case TypeKind::TIMESTAMP:
    case TypeKind::VARCHAR:
    case TypeKind::VARBINARY:
      // Integers and decimals compare by value, timestamps by time, and
      // strings and binaries by unsigned bytes, as in Java.
      return left.compare(&right, leftRow, rightRow, CompareFlags{}).value();
    case TypeKind::BOOLEAN:
    case TypeKind::ARRAY:
    case TypeKind::MAP:
    case TypeKind::ROW:
    case TypeKind::UNKNOWN:
    case TypeKind::FUNCTION:
    case TypeKind::OPAQUE:
    case TypeKind::INVALID:
      // Neither min and max nor the tree bins of a PaimonHashMap compare these
      // types.
      VELOX_UNREACHABLE();
    default:
      VELOX_FAIL("Unknown TypeKind: {}", static_cast<int>(left.typeKind()));
  }
}

} // namespace facebook::velox::connector::paimon::aggregate
