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

#include "velox/functions/sparksql/AnsiMode.h"
#include "velox/functions/sparksql/DateTimeFunctions.h"
#include "velox/functions/sparksql/SparkQueryConfig.h"

namespace facebook::velox::functions::sparksql {

/// Backs get_timestamp (Timestamp) and to_timestamp_ntz (TimestampUtc).
template <typename T, typename TTimestamp>
struct GetTimestampFunction {
  VELOX_DEFINE_FUNCTION_TYPES(T);

  FOLLY_ALWAYS_INLINE void initialize(
      const std::vector<TypePtr>& /*inputTypes*/,
      const core::QueryConfig& config,
      const arg_type<Varchar>* /*input*/,
      const arg_type<Varchar>* format) {
    if constexpr (std::is_same_v<TTimestamp, Timestamp>) {
      legacyFormatter_ = SparkQueryConfig{config}.legacyDateFormatter();
      auto sessionTimezoneName = config.sessionTimezone();
      if (!sessionTimezoneName.empty()) {
        sessionTimeZone_ = tz::locateZone(sessionTimezoneName);
      }
    } else {
      // Spark's forTimestampNTZ always forces the ISO formatter, ignoring
      // the legacy config; legacyFormatter_ stays false here.
      ansiEnabled_ = SparkQueryConfig{config}.ansiEnabled();
    }
    if (format != nullptr) {
      auto formatter = buildFormatter(std::string_view(*format));
      if (formatter) {
        formatter_ = formatter;
      } else {
        invalidFormat_ = true;
      }
      isConstantTimeFormat_ = true;
    }
  }

  FOLLY_ALWAYS_INLINE bool call(
      out_type<TTimestamp>& result,
      const arg_type<Varchar>& input,
      const arg_type<Varchar>& format) {
    if (invalidFormat_) {
      return false;
    }
    if (!isConstantTimeFormat_) {
      auto formatter = buildFormatter(std::string_view(format));
      if (formatter) {
        formatter_ = formatter;
      } else {
        return false;
      }
    }
    auto dateTimeResult = formatter_->parse(std::string_view(input));
    if (dateTimeResult.hasError()) {
      if constexpr (std::is_same_v<TTimestamp, TimestampUtc>) {
        ansiUserFail(ansiEnabled_, "{}", dateTimeResult.error().message());
      }
      return false;
    }
    if constexpr (std::is_same_v<TTimestamp, Timestamp>) {
      toGMTWithGapCorrection(
          (*dateTimeResult).timestamp, *getTimeZone(*dateTimeResult));
    } else {
      // Spark never catches overflow here, regardless of ANSI mode.
      const auto& timestamp = (*dateTimeResult).timestamp;
      if (timestamp < Timestamp::minMicros() ||
          timestamp > Timestamp::maxMicros()) {
        VELOX_USER_FAIL("Timestamp out of range: {}", timestamp.toString());
      }
    }
    result = (*dateTimeResult).timestamp;
    return true;
  }

 private:
  const tz::TimeZone* getTimeZone(const DateTimeResult& result) const {
    // If timezone was not parsed, fallback to the session timezone. If there's
    // no session timezone, fallback to 0 (GMT).
    return result.timezone ? result.timezone : sessionTimeZone_;
  }

  // Uses SPARK_ISO for to_timestamp_ntz and JODA or legacy for get_timestamp.
  // Invalid formats throw unless get_timestamp uses the legacy formatter.
  std::shared_ptr<DateTimeFormatter> buildFormatter(std::string_view format) {
    if constexpr (std::is_same_v<TTimestamp, Timestamp>) {
      return detail::initializeFormatter(format, legacyFormatter_);
    } else {
      auto formatter = buildSparkIsoDateTimeFormatter(format);
      if (formatter.hasError()) {
        VELOX_USER_FAIL(formatter.error().message());
      }
      return formatter.value();
    }
  }

  // Compiled formatter for the current call. Used by both.
  std::shared_ptr<DateTimeFormatter> formatter_{nullptr};
  // Whether format is a constant, so formatter_ is built once instead of
  // per row. Used by both.
  bool isConstantTimeFormat_{false};
  // Fallback timezone for get_timestamp when none is parsed.
  const tz::TimeZone* sessionTimeZone_{tz::locateZone(0)}; // default to GMT.
  // Legacy formatter setting for get_timestamp; unused by to_timestamp_ntz.
  bool legacyFormatter_{false};
  // Invalid constant format in legacy get_timestamp.
  bool invalidFormat_{false};
  // Only to_timestamp_ntz reads this, to throw instead of returning NULL on
  // a parse error when ANSI mode is enabled.
  bool ansiEnabled_{false};
};

} // namespace facebook::velox::functions::sparksql
