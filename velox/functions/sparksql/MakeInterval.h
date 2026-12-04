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

#include "velox/functions/Macros.h"
#include "velox/functions/sparksql/AnsiMode.h"
#include "velox/functions/sparksql/SparkQueryConfig.h"
#include "velox/functions/sparksql/types/CalendarInterval.h"
#include "velox/type/TimestampConversion.h"

namespace facebook::velox::functions::sparksql {

/// Constructs Spark's calendar interval. Omitted fields default to zero.
template <typename T>
struct MakeIntervalFunction {
  VELOX_DEFINE_FUNCTION_TYPES(T);

  template <typename... Args>
  void initialize(
      const std::vector<TypePtr>& /*inputTypes*/,
      const core::QueryConfig& config,
      const Args*... /*constantArgs*/) {
    ansiEnabled_ = SparkQueryConfig{config}.ansiEnabled();
  }

  template <typename... Args>
  bool call(out_type<CalendarIntervalValue>& result, Args... args) {
    return makeInterval(result, args...);
  }

 private:
  bool makeInterval(
      int128_t& result,
      int32_t years = 0,
      int32_t months = 0,
      int32_t weeks = 0,
      int32_t days = 0,
      int32_t hours = 0,
      int32_t minutes = 0,
      int64_t secondsMicros = 0) {
    int32_t totalMonths;
    int32_t totalDays;
    int64_t hoursMicros;
    int64_t minutesMicros;
    int64_t totalMicros;
    // Preserve Spark's intermediate overflow checks, even when a later field
    // would cancel the overflowing component.
    if (__builtin_mul_overflow(years, int32_t{12}, &totalMonths) ||
        __builtin_add_overflow(months, totalMonths, &totalMonths) ||
        __builtin_mul_overflow(weeks, int32_t{7}, &totalDays) ||
        __builtin_add_overflow(days, totalDays, &totalDays) ||
        __builtin_mul_overflow(hours, util::kMicrosPerHour, &hoursMicros) ||
        __builtin_mul_overflow(
            minutes, util::kMicrosPerMinute, &minutesMicros) ||
        __builtin_add_overflow(secondsMicros, hoursMicros, &totalMicros) ||
        __builtin_add_overflow(totalMicros, minutesMicros, &totalMicros)) {
      ansiUserFail(ansiEnabled_, "Integer overflow in make_interval");
      return false;
    }
    result = CalendarInterval(totalMonths, totalDays, totalMicros).pack();
    return true;
  }

  bool ansiEnabled_{false};
};

} // namespace facebook::velox::functions::sparksql
