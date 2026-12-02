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
#include <string>

#include "velox/type/SimpleFunctionTags.h"
#include "velox/type/Type.h"

namespace facebook::velox {

/// C++ equivalent of Spark's CalendarInterval.
/// Three independent fields: months, days, microseconds.
/// Months and days are calendar units and must NOT be normalized.
///
/// Packed into int128_t matching Spark UnsafeRow layout:
///   low  64 bits: months (low 32) | days (high 32)
///   high 64 bits: microseconds
struct CalendarInterval {
  int32_t months{0};
  int32_t days{0};
  int64_t microseconds{0};

  CalendarInterval() = default;

  CalendarInterval(int32_t months, int32_t days, int64_t microseconds)
      : months(months), days(days), microseconds(microseconds) {}

  /// Pack into int128_t for storage in FlatVector<int128_t>.
  int128_t pack() const {
    static_assert(
        sizeof(int128_t) == 16,
        "int128_t must be 16 bytes for CalendarInterval packing");
    // Use unsigned arithmetic to avoid undefined behavior from
    // left-shifting negative signed values.
    const uint64_t low = static_cast<uint64_t>(static_cast<uint32_t>(months)) |
        (static_cast<uint64_t>(static_cast<uint32_t>(days)) << 32);
    using u128 = unsigned __int128;
    const u128 packed = static_cast<u128>(low) |
        (static_cast<u128>(static_cast<uint64_t>(microseconds)) << 64);
    return static_cast<int128_t>(packed);
  }

  /// Unpack from int128_t stored in FlatVector<int128_t>.
  static CalendarInterval unpack(int128_t packed) {
    int64_t low = static_cast<int64_t>(packed);
    int32_t months = static_cast<int32_t>(low);
    int32_t days = static_cast<int32_t>(static_cast<uint64_t>(low) >> 32);
    int64_t microseconds = static_cast<int64_t>(packed >> 64);
    return CalendarInterval(months, days, microseconds);
  }

  bool operator==(const CalendarInterval& other) const {
    return months == other.months && days == other.days &&
        microseconds == other.microseconds;
  }

  bool operator!=(const CalendarInterval& other) const {
    return !(*this == other);
  }

  /// Lexicographic comparison by months, then days, then microseconds.
  /// Used for grouping-like operations (equality partitioning).
  /// Note: CalendarInterval is comparable but NOT orderable in Spark
  /// because months and days are not fixed-duration units.
  int compare(const CalendarInterval& other) const {
    if (months != other.months) {
      return months < other.months ? -1 : 1;
    }
    if (days != other.days) {
      return days < other.days ? -1 : 1;
    }
    if (microseconds != other.microseconds) {
      return microseconds < other.microseconds ? -1 : 1;
    }
    return 0;
  }

  /// Format matching Spark's CalendarInterval.toString().
  /// Examples:
  ///   {0, 0, 0}        -> "0 seconds"
  ///   {14, 0, 0}       -> "1 years 2 months"
  ///   {0, 5, 0}        -> "5 days"
  ///   {0, 0, 3723000000} -> "1 hours 2 minutes 3 seconds"
  ///   {14, 5, 3723000000} -> "1 years 2 months 5 days 1 hours 2 minutes 3
  ///   seconds"
  std::string toString() const;
};

/// Represents Spark's calendar interval using HUGEINT storage.
class CalendarIntervalType final : public HugeintType {
  CalendarIntervalType() = default;

 public:
  static std::shared_ptr<const CalendarIntervalType> get() {
    VELOX_CONSTEXPR_SINGLETON CalendarIntervalType kInstance;
    return {std::shared_ptr<const CalendarIntervalType>{}, &kInstance};
  }

  const char* name() const override {
    return "INTERVAL";
  }

  /// Calendar units have no fixed duration and cannot be ordered.
  bool isOrderable() const override {
    return false;
  }

  bool equivalent(const Type& other) const override {
    return this == &other;
  }

  std::string toString() const override {
    return name();
  }

  /// Formats a packed interval using Spark's interval representation.
  std::string hugeintValueToString(int128_t value) const override;

  std::string valueToJson(int128_t value) const override;

  std::optional<std::string> valueToSql(int128_t value) const override;

  folly::dynamic serialize() const override {
    folly::dynamic obj = folly::dynamic::object;
    obj["name"] = "Type";
    obj["type"] = name();
    return obj;
  }
};

struct CalendarIntervalT {
  using type = int128_t;
  static constexpr const char* typeName = "interval";
};

using CalendarIntervalValue = CustomType<CalendarIntervalT>;

/// Registers the Spark type, casts, and its UnsafeRow representation.
void registerCalendarIntervalType();

/// Explicitly enables the Arrow MonthDayNano mapping for Spark callers.
/// Rejects values that cannot be represented without overflow or precision
/// loss.
void registerCalendarIntervalArrow();

FOLLY_ALWAYS_INLINE std::shared_ptr<const CalendarIntervalType>
CALENDAR_INTERVAL() {
  return CalendarIntervalType::get();
}

FOLLY_ALWAYS_INLINE bool isCalendarIntervalType(const TypePtr& type) {
  return type == CALENDAR_INTERVAL();
}

} // namespace facebook::velox
