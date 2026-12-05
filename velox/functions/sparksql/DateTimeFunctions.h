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

#include <boost/algorithm/string.hpp>

#include "velox/functions/lib/DateTimeFormatter.h"
#include "velox/functions/lib/TimeUtils.h"
#include "velox/functions/sparksql/AnsiMode.h"
#include "velox/functions/sparksql/SparkQueryConfig.h"
#include "velox/functions/sparksql/TimestampUtils.h"
#include "velox/type/TimestampConversion.h"
#include "velox/type/tz/TimeZoneMap.h"

namespace facebook::velox::functions::sparksql {

namespace detail {
Expected<std::shared_ptr<DateTimeFormatter>> getDateTimeFormatter(
    const std::string_view& format,
    DateTimeFormatterType type) {
  switch (type) {
    case DateTimeFormatterType::STRICT_SIMPLE:
      return buildSimpleDateTimeFormatter(format, /*lenient=*/false);
    case DateTimeFormatterType::LENIENT_SIMPLE:
      return buildSimpleDateTimeFormatter(format, /*lenient=*/true);
    default:
      return buildJodaDateTimeFormatter(
          std::string_view(format.data(), format.size()));
  }
}

// Creates datetime formatter based on the provided format string. When legacy
// formatter is used, returns nullptr for invalid format; otherwise, throws a
// user error.
//
// @param format The format string to be used for initializing the formatter.
// @param legacyFormatter Whether legacy formatter is used.
// @return A shared pointer to a DateTimeFormatter. If the formatter
// initialization fails and the legacy formatter is used, nullptr is returned.
inline std::shared_ptr<DateTimeFormatter> initializeFormatter(
    const std::string_view format,
    bool legacyFormatter) {
  auto formatter = detail::getDateTimeFormatter(
      std::string_view(format),
      legacyFormatter ? DateTimeFormatterType::STRICT_SIMPLE
                      : DateTimeFormatterType::JODA);
  // When legacy formatter is used, returns nullptr for invalid format;
  // otherwise, throws a user error.
  if (formatter.hasError()) {
    if (legacyFormatter) {
      return nullptr;
    }
    VELOX_USER_FAIL(formatter.error().message());
  }
  return formatter.value();
}
} // namespace detail

template <typename T>
struct YearFunction : public InitSessionTimezone<T> {
  VELOX_DEFINE_FUNCTION_TYPES(T);

  FOLLY_ALWAYS_INLINE int32_t getYear(const std::tm& time) {
    return 1900 + time.tm_year;
  }

  FOLLY_ALWAYS_INLINE void call(
      int32_t& result,
      const arg_type<Timestamp>& timestamp) {
    result = getYear(getDateTime(timestamp, this->timeZone_));
  }

  FOLLY_ALWAYS_INLINE void call(int32_t& result, const arg_type<Date>& date) {
    result = getYear(getDateTime(date));
  }
};

template <typename T>
struct WeekFunction : public InitSessionTimezone<T> {
  VELOX_DEFINE_FUNCTION_TYPES(T);

  FOLLY_ALWAYS_INLINE void call(int32_t& result, const arg_type<Date>& date) {
    result = getWeek(Timestamp::fromDate(date), nullptr, false);
  }
};

template <typename T>
struct YearOfWeekFunction : public InitSessionTimezone<T> {
  VELOX_DEFINE_FUNCTION_TYPES(T);

  FOLLY_ALWAYS_INLINE void call(int32_t& result, const arg_type<Date>& date) {
    const auto dateTime = getDateTime(date);

    int isoWeekDay = dateTime.tm_wday == 0 ? 7 : dateTime.tm_wday;
    // The last few days in December may belong to the next year if they are
    // in the same week as the next January 1 and this January 1 is a Thursday
    // or before.
    if (UNLIKELY(
            dateTime.tm_mon == 11 && dateTime.tm_mday >= 29 &&
            dateTime.tm_mday - isoWeekDay >= 31 - 3)) {
      result = 1900 + dateTime.tm_year + 1;
      return;
    }
    // The first few days in January may belong to the last year if they are
    // in the same week as January 1 and January 1 is a Friday or after.
    if (UNLIKELY(
            dateTime.tm_mon == 0 && dateTime.tm_mday <= 3 &&
            isoWeekDay - (dateTime.tm_mday - 1) >= 5)) {
      result = 1900 + dateTime.tm_year - 1;
      return;
    }
    result = 1900 + dateTime.tm_year;
  }
};

template <typename T>
struct UnixDateFunction {
  VELOX_DEFINE_FUNCTION_TYPES(T);

  FOLLY_ALWAYS_INLINE void call(int32_t& result, const arg_type<Date>& date) {
    result = date;
  }
};

template <typename T>
struct UnixTimestampFunction {
  // unix_timestamp();
  // If no parameters, return the current unix timestamp without adjusting
  // timezones.
  FOLLY_ALWAYS_INLINE void call(int64_t& result) {
    result = Timestamp::now().getSeconds();
  }
};

template <typename T>
struct UnixTimestampParseFunction {
  VELOX_DEFINE_FUNCTION_TYPES(T);

  // unix_timestamp(input);
  // If format is not specified, assume kDefaultFormat.
  FOLLY_ALWAYS_INLINE void initialize(
      const std::vector<TypePtr>& /*inputTypes*/,
      const core::QueryConfig& config,
      const arg_type<Varchar>* /*input*/) {
    auto formatter = detail::getDateTimeFormatter(
        kDefaultFormat_,
        SparkQueryConfig{config}.legacyDateFormatter()
            ? DateTimeFormatterType::STRICT_SIMPLE
            : DateTimeFormatterType::JODA);
    VELOX_CHECK(!formatter.hasError(), "Default format should always be valid");
    format_ = formatter.value();
    setTimezone(config);
    ansiEnabled_ = SparkQueryConfig{config}.ansiEnabled();
  }

  FOLLY_ALWAYS_INLINE bool call(
      int64_t& result,
      const arg_type<Varchar>& input) {
    auto dateTimeResult = format_->parse(std::string_view(input));
    if (dateTimeResult.hasError()) {
      ansiUserFail(ansiEnabled_, "{}", dateTimeResult.error().message());
      return false;
    }
    toGMTWithGapCorrection(
        (*dateTimeResult).timestamp, *getTimeZone(*dateTimeResult));
    result = (*dateTimeResult).timestamp.getSeconds();
    return true;
  }

 protected:
  void setTimezone(const core::QueryConfig& config) {
    auto sessionTzName = config.sessionTimezone();
    if (!sessionTzName.empty()) {
      sessionTimeZone_ = tz::locateZone(sessionTzName);
    }
  }

  const tz::TimeZone* getTimeZone(const DateTimeResult& result) {
    // If timezone was not parsed, fallback to the session timezone.
    return result.timezone ? result.timezone : sessionTimeZone_;
  }

  // Default if format is not specified, as per Spark documentation.
  constexpr static std::string_view kDefaultFormat_{"yyyy-MM-dd HH:mm:ss"};
  std::shared_ptr<DateTimeFormatter> format_;
  const tz::TimeZone* sessionTimeZone_{tz::locateZone(0)}; // fallback to GMT.
  bool ansiEnabled_{false};
};

template <typename T>
struct UnixTimestampParseWithFormatFunction
    : public UnixTimestampParseFunction<T> {
  VELOX_DEFINE_FUNCTION_TYPES(T);

  // unix_timestamp(input, format):
  // If format is constant, compile it just once per batch.
  FOLLY_ALWAYS_INLINE void initialize(
      const std::vector<TypePtr>& /*inputTypes*/,
      const core::QueryConfig& config,
      const arg_type<Varchar>* /*input*/,
      const arg_type<Varchar>* format) {
    legacyFormatter_ = SparkQueryConfig{config}.legacyDateFormatter();
    if (format != nullptr) {
      auto formatter = detail::initializeFormatter(
          std::string_view(format->data(), format->size()), legacyFormatter_);
      if (formatter) {
        this->format_ = formatter;
      } else {
        invalidFormat_ = true;
      }
      isConstFormat_ = true;
    }
    this->setTimezone(config);
    this->ansiEnabled_ = SparkQueryConfig{config}.ansiEnabled();
  }

  FOLLY_ALWAYS_INLINE void initialize(
      const std::vector<TypePtr>& /*inputTypes*/,
      const core::QueryConfig& config,
      const arg_type<Date>* /*input*/) {
    this->setTimezone(config);
  }

  FOLLY_ALWAYS_INLINE bool call(
      int64_t& result,
      const arg_type<Varchar>& input,
      const arg_type<Varchar>& format) {
    // Legacy vs. Joda formatter selection is independent of ANSI mode;
    // initializeFormatter() already returns nullptr vs. throws accordingly.
    if (invalidFormat_) {
      return false;
    }

    if (!isConstFormat_) {
      auto formatter = detail::initializeFormatter(
          std::string_view(format.data(), format.size()), legacyFormatter_);
      if (formatter) {
        this->format_ = formatter;
      } else {
        return false;
      }
    }
    auto dateTimeResult =
        this->format_->parse(std::string_view(input.data(), input.size()));
    if (dateTimeResult.hasError()) {
      ansiUserFail(this->ansiEnabled_, "{}", dateTimeResult.error().message());
      return false;
    }
    toGMTWithGapCorrection(
        (*dateTimeResult).timestamp, *this->getTimeZone(*dateTimeResult));
    result = (*dateTimeResult).timestamp.getSeconds();
    return true;
  }

  FOLLY_ALWAYS_INLINE void call(int64_t& result, const arg_type<Date>& input) {
    auto timestamp = Timestamp::fromDate(input);
    toGMTWithGapCorrection(timestamp, *this->sessionTimeZone_);

    int64_t seconds = timestamp.getSeconds();
    // Spark converts days as microseconds and then divide it by 10e6 to get
    // seconds. Spark throws exception if the microseconds overflows.
    int128_t microseconds =
        static_cast<int128_t>(seconds) * Timestamp::kMicrosecondsInSecond;
    if (microseconds < INT64_MIN || microseconds > INT64_MAX) {
      VELOX_USER_FAIL(
          "Could not convert date {} to unix timestamp.",
          DATE()->toString(input));
    }
    result = seconds;
  }

 private:
  bool isConstFormat_{false};
  bool invalidFormat_{false};
  bool legacyFormatter_{false};
};

// Returns the UNIX timestamp in seconds for a Timestamp or TimestampUtc
// input, truncating toward zero like Spark.
template <typename T, typename TTimestamp>
struct UnixTimestampFromTimestampFunction {
  VELOX_DEFINE_FUNCTION_TYPES(T);

  FOLLY_ALWAYS_INLINE void call(
      int64_t& result,
      const arg_type<TTimestamp>& input) {
    auto seconds = input.getSeconds();
    // Spark truncates toward zero; getSeconds() floors for negative timestamps.
    result = (seconds < 0 && input.getNanos() > 0) ? seconds + 1 : seconds;
  }
};

// Parses unix time in seconds to a formatted string.
template <typename T>
struct FromUnixtimeFunction {
  VELOX_DEFINE_FUNCTION_TYPES(T);

  FOLLY_ALWAYS_INLINE void initialize(
      const std::vector<TypePtr>& /*inputTypes*/,
      const core::QueryConfig& config,
      const arg_type<int64_t>* /*unixtime*/,
      const arg_type<Varchar>* format) {
    legacyFormatter_ = SparkQueryConfig{config}.legacyDateFormatter();
    sessionTimeZone_ = getTimeZoneFromConfig(config);
    if (format != nullptr) {
      auto formatter = detail::initializeFormatter(
          std::string_view(*format), legacyFormatter_);
      if (formatter) {
        formatter_ = formatter;
        maxResultSize_ = formatter_->maxResultSize(sessionTimeZone_);
      } else {
        invalidFormat_ = true;
      }
      isConstantTimeFormat_ = true;
    }
  }

  FOLLY_ALWAYS_INLINE bool call(
      out_type<Varchar>& result,
      const arg_type<int64_t>& second,
      const arg_type<Varchar>& format) {
    if (invalidFormat_) {
      return false;
    }
    if (!isConstantTimeFormat_) {
      auto formatter = detail::initializeFormatter(
          std::string_view(format), legacyFormatter_);
      if (formatter) {
        formatter_ = formatter;
        maxResultSize_ = formatter_->maxResultSize(sessionTimeZone_);
      } else {
        return false;
      }
    }
    const Timestamp timestamp{second, 0};
    result.reserve(maxResultSize_);
    int32_t resultSize;
    resultSize = formatter_->format(
        timestamp, sessionTimeZone_, maxResultSize_, result.data(), true);
    result.resize(resultSize);
    return true;
  }

 private:
  const tz::TimeZone* sessionTimeZone_{nullptr};
  std::shared_ptr<DateTimeFormatter> formatter_;
  uint32_t maxResultSize_;
  bool isConstantTimeFormat_{false};
  bool legacyFormatter_{false};
  bool invalidFormat_{false};
};

template <typename T>
struct ToUtcTimestampFunction {
  VELOX_DEFINE_FUNCTION_TYPES(T);

  FOLLY_ALWAYS_INLINE void initialize(
      const std::vector<TypePtr>& /*inputTypes*/,
      const core::QueryConfig& /*config*/,
      const arg_type<Varchar>* /*input*/,
      const arg_type<Varchar>* timezone) {
    if (timezone) {
      timeZone_ = tz::locateZone(std::string_view(*timezone), false);
    }
  }

  FOLLY_ALWAYS_INLINE void call(
      out_type<Timestamp>& result,
      const arg_type<Timestamp>& timestamp,
      const arg_type<Varchar>& timezone) {
    result = timestamp;
    const auto* fromTimezone = timeZone_ != nullptr
        ? timeZone_
        : tz::locateZone(std::string_view(timezone), false);
    VELOX_USER_CHECK_NOT_NULL(
        fromTimezone, "Unknown time zone: '{}'", timezone);
    toGMTWithGapCorrection(result, *fromTimezone);
  }

 private:
  const tz::TimeZone* timeZone_{nullptr};
};

template <typename T>
struct FromUtcTimestampFunction {
  VELOX_DEFINE_FUNCTION_TYPES(T);

  FOLLY_ALWAYS_INLINE void initialize(
      const std::vector<TypePtr>& /*inputTypes*/,
      const core::QueryConfig& /*config*/,
      const arg_type<Varchar>* /*input*/,
      const arg_type<Varchar>* timezone) {
    if (timezone) {
      timeZone_ = tz::locateZone(std::string_view(*timezone), false);
    }
  }

  FOLLY_ALWAYS_INLINE void call(
      out_type<Timestamp>& result,
      const arg_type<Timestamp>& timestamp,
      const arg_type<Varchar>& timezone) {
    result = timestamp;
    const auto* toTimeZone = timeZone_ != nullptr
        ? timeZone_
        : tz::locateZone(std::string_view(timezone), false);
    VELOX_USER_CHECK_NOT_NULL(toTimeZone, "Unknown time zone: '{}'", timezone);
    result.toTimezone(*toTimeZone);
  }

 private:
  const tz::TimeZone* timeZone_{nullptr};
};

/// Converts date string to Timestamp type.
template <typename T>
struct GetTimestampFunction {
  VELOX_DEFINE_FUNCTION_TYPES(T);

  FOLLY_ALWAYS_INLINE void initialize(
      const std::vector<TypePtr>& /*inputTypes*/,
      const core::QueryConfig& config,
      const arg_type<Varchar>* /*input*/,
      const arg_type<Varchar>* format) {
    legacyFormatter_ = SparkQueryConfig{config}.legacyDateFormatter();
    auto sessionTimezoneName = config.sessionTimezone();
    if (!sessionTimezoneName.empty()) {
      sessionTimeZone_ = tz::locateZone(sessionTimezoneName);
    }
    if (format != nullptr) {
      auto formatter = detail::initializeFormatter(
          std::string_view(*format), legacyFormatter_);
      if (formatter) {
        formatter_ = formatter;
      } else {
        invalidFormat_ = true;
      }
      isConstantTimeFormat_ = true;
    }
  }

  FOLLY_ALWAYS_INLINE bool call(
      out_type<Timestamp>& result,
      const arg_type<Varchar>& input,
      const arg_type<Varchar>& format) {
    if (invalidFormat_) {
      return false;
    }
    if (!isConstantTimeFormat_) {
      auto formatter = detail::initializeFormatter(
          std::string_view(format), legacyFormatter_);
      if (formatter) {
        formatter_ = formatter;
      } else {
        return false;
      }
    }
    auto dateTimeResult = formatter_->parse(std::string_view(input));
    // Null as result for parsing error.
    if (dateTimeResult.hasError()) {
      return false;
    }
    toGMTWithGapCorrection(
        (*dateTimeResult).timestamp, *getTimeZone(*dateTimeResult));
    result = (*dateTimeResult).timestamp;
    return true;
  }

 private:
  const tz::TimeZone* getTimeZone(const DateTimeResult& result) const {
    // If timezone was not parsed, fallback to the session timezone. If there's
    // no session timezone, fallback to 0 (GMT).
    return result.timezone ? result.timezone : sessionTimeZone_;
  }

  std::shared_ptr<DateTimeFormatter> formatter_{nullptr};
  bool isConstantTimeFormat_{false};
  const tz::TimeZone* sessionTimeZone_{tz::locateZone(0)}; // default to GMT.
  bool legacyFormatter_{false};
  bool invalidFormat_{false};
};

template <typename T>
struct MakeDateFunction {
  VELOX_DEFINE_FUNCTION_TYPES(T);

  FOLLY_ALWAYS_INLINE bool call(
      out_type<Date>& result,
      const int32_t year,
      const int32_t month,
      const int32_t day) {
    Expected<int64_t> expected = util::daysSinceEpochFromDate(year, month, day);
    if (expected.hasError()) {
      return false;
    }
    int64_t daysSinceEpoch = expected.value();
    if (daysSinceEpoch != static_cast<int32_t>(daysSinceEpoch)) {
      return false;
    }
    result = daysSinceEpoch;
    return true;
  }
};

template <typename T>
struct LastDayFunction {
  VELOX_DEFINE_FUNCTION_TYPES(T);

  FOLLY_ALWAYS_INLINE int64_t getYear(const std::tm& time) {
    return 1900 + time.tm_year;
  }

  FOLLY_ALWAYS_INLINE int64_t getMonth(const std::tm& time) {
    return 1 + time.tm_mon;
  }

  FOLLY_ALWAYS_INLINE int64_t getDay(const std::tm& time) {
    return time.tm_mday;
  }

  FOLLY_ALWAYS_INLINE void call(
      out_type<Date>& result,
      const arg_type<Date>& date) {
    auto dateTime = getDateTime(date);
    int32_t year = getYear(dateTime);
    int32_t month = getMonth(dateTime);
    auto lastDay = util::getMaxDayOfMonth(year, month);
    Expected<int64_t> expected =
        util::daysSinceEpochFromDate(year, month, lastDay);
    if (expected.hasError()) {
      VELOX_DCHECK(expected.error().isUserError());
      VELOX_USER_FAIL(expected.error().message());
    }
    int64_t daysSinceEpoch = expected.value();
    VELOX_USER_CHECK_EQ(
        daysSinceEpoch,
        (int32_t)daysSinceEpoch,
        "Integer overflow in last_day({})",
        DATE()->toString(date));
    result = daysSinceEpoch;
  }
};

template <typename T>
struct DateFromUnixDateFunction {
  VELOX_DEFINE_FUNCTION_TYPES(T);

  FOLLY_ALWAYS_INLINE void call(out_type<Date>& result, const int32_t& value) {
    result = value;
  }
};

/// Truncates a timestamp to a specified time unit. Return NULL if the format is
/// invalid. Format as abbreviated unit string and "microseconds" are allowed.
/// Throws if the result is outside the range of int64 microseconds since the
/// epoch.
template <typename T>
struct DateTruncFunction {
  VELOX_DEFINE_FUNCTION_TYPES(T);

  FOLLY_ALWAYS_INLINE void initialize(
      const std::vector<TypePtr>& /*inputTypes*/,
      const core::QueryConfig& config,
      const arg_type<Varchar>* /*format*/,
      const arg_type<Timestamp>* /*timestamp*/) {
    timeZone_ = getTimeZoneFromConfig(config);
    isVariableTimeZone_ = timeZone_ != nullptr && timeZone_->id() != 0 &&
        !timeZone_->offset().has_value();
  }

  FOLLY_ALWAYS_INLINE bool call(
      out_type<Timestamp>& result,
      const arg_type<Varchar>& format,
      const arg_type<Timestamp>& timestamp) {
    std::optional<DateTimeUnit> unitOption = fromDateTimeUnitString(
        format,
        /*throwIfInvalid=*/false,
        /*allowMicro=*/true,
        /*allowAbbreviated=*/true);
    // Return null if unit is illegal.
    if (!unitOption.has_value()) {
      return false;
    }
    const auto unit = unitOption.value();
    // For variable time zones, historical offsets may not be whole minutes
    // (e.g. Asia/Shanghai before 1901), and offset transitions (e.g. DST or
    // LMT) may lie between the instant and its floored local minute. Spark
    // truncates in session time zone with fallback to ZonedDateTime.truncatedTo
    // when candidate offset differs. UTC and fixed-offset zones (which are
    // whole minutes in Velox) can safely truncate UTC directly.
    if (unit == DateTimeUnit::kMinute && isVariableTimeZone_) {
      const int64_t localSeconds = getSeconds(timestamp, timeZone_);
      const int64_t truncatedLocal =
          truncateEpochTime({localSeconds, 0}, unit).seconds;
      const int64_t secondsDelta = localSeconds - truncatedLocal;
      result = Timestamp(timestamp.getSeconds() - secondsDelta, 0);
      if (getSeconds(result, timeZone_) != truncatedLocal) {
        result = Timestamp(
            timeZone_
                ->correct_nonexistent_time(std::chrono::seconds(truncatedLocal))
                .count(),
            0);
        result.toGMT(*timeZone_);
      }
    } else {
      result = truncateTimestamp(timestamp, unit, timeZone_);
    }
    // Spark timestamps are int64 microseconds since the epoch, so truncating
    // the minimum timestamp to a coarser unit cannot be represented.
    if (result < Timestamp::minMicros() || result > Timestamp::maxMicros()) {
      VELOX_ARITHMETIC_ERROR("long overflow");
    }
    return true;
  }

 private:
  const tz::TimeZone* timeZone_ = nullptr;
  // True when session time zone is neither UTC nor fixed-offset.
  bool isVariableTimeZone_{false};
};

/// Truncates a date to a specified time unit. Return NULL if the format is
/// invalid. Format as abbreviated unit string is allowed.
template <typename T>
struct TruncFunction {
  VELOX_DEFINE_FUNCTION_TYPES(T);

  FOLLY_ALWAYS_INLINE void initialize(
      const std::vector<TypePtr>& /*inputTypes*/,
      const core::QueryConfig& config,
      const arg_type<Date>* /*date*/,
      const arg_type<Varchar>* format) {
    if (format != nullptr) {
      unit_ = fromDateTimeUnitString(
          *format,
          /*throwIfInvalid=*/false,
          /*allowMicro=*/false,
          /*allowAbbreviated=*/true);
    }
  }

  FOLLY_ALWAYS_INLINE bool call(
      out_type<Date>& result,
      const arg_type<Date>& date,
      const arg_type<Varchar>& format) {
    const auto unitOption = unit_.has_value() ? unit_
                                              : fromDateTimeUnitString(
                                                    format,
                                                    /*throwIfInvalid=*/false,
                                                    /*allowMicro=*/false,
                                                    /*allowAbbreviated=*/true);
    // Return NULL if unit is illegal or unit is less than week.
    if (!unitOption.has_value() || unitOption.value() < DateTimeUnit::kWeek) {
      return false;
    }
    auto dateTime = getDateTime(date);
    adjustDateTime(dateTime, unitOption.value());

    result = Timestamp::calendarUtcToEpoch(dateTime) / kSecondsInDay;
    return true;
  }

 private:
  std::optional<DateTimeUnit> unit_;
};

template <typename T>
struct DateAddFunction {
  VELOX_DEFINE_FUNCTION_TYPES(T);

  template <typename TInput>
  FOLLY_ALWAYS_INLINE void call(
      out_type<Date>& result,
      const arg_type<Date>& date,
      const TInput& value) {
    __builtin_add_overflow(date, value, &result);
  }
};

template <typename T>
struct DateSubFunction {
  VELOX_DEFINE_FUNCTION_TYPES(T);

  template <typename TInput>
  FOLLY_ALWAYS_INLINE void call(
      out_type<Date>& result,
      const arg_type<Date>& date,
      const TInput& value) {
    __builtin_sub_overflow(date, value, &result);
  }
};

template <typename T>
struct DayOfWeekFunction {
  VELOX_DEFINE_FUNCTION_TYPES(T);

  // 1 = Sunday, 2 = Monday, ..., 7 = Saturday
  FOLLY_ALWAYS_INLINE int32_t getDayOfWeek(const std::tm& time) {
    return time.tm_wday + 1;
  }

  FOLLY_ALWAYS_INLINE void call(int32_t& result, const arg_type<Date>& date) {
    result = getDayOfWeek(getDateTime(date));
  }
};

template <typename T>
struct DateDiffFunction {
  VELOX_DEFINE_FUNCTION_TYPES(T);

  FOLLY_ALWAYS_INLINE void call(
      int32_t& result,
      const arg_type<Date>& endDate,
      const arg_type<Date>& startDate)
#if defined(__has_feature)
#if __has_feature(__address_sanitizer__)
      __attribute__((__no_sanitize__("signed-integer-overflow")))
#endif
#endif
  {
    result = endDate - startDate;
  }
};

template <typename T>
struct AddMonthsFunction {
  VELOX_DEFINE_FUNCTION_TYPES(T);

  FOLLY_ALWAYS_INLINE void
  call(out_type<Date>& result, const arg_type<Date>& date, int32_t numMonths) {
    const auto dateTime = getDateTime(date);
    const auto year = getYear(dateTime);
    const auto month = getMonth(dateTime);
    const auto day = getDay(dateTime);

    // Similar to handling number in base 12. Here, month - 1 makes it in
    // [0, 11] range.
    int64_t monthAdded = (int64_t)month - 1 + numMonths;
    // Used to adjust month/year when monthAdded is not in [0, 11] range.
    int64_t yearOffset = (monthAdded >= 0 ? monthAdded : monthAdded - 11) / 12;
    // Adjusts monthAdded to natural month number in [1, 12] range.
    auto monthResult = static_cast<int32_t>(monthAdded - yearOffset * 12 + 1);
    // Adjusts year.
    auto yearResult = year + yearOffset;

    auto lastDayOfMonth = util::getMaxDayOfMonth(yearResult, monthResult);
    // Adjusts day to valid one.
    auto dayResult = lastDayOfMonth < day ? lastDayOfMonth : day;

    Expected<int64_t> expected =
        util::daysSinceEpochFromDate(yearResult, monthResult, dayResult);
    if (expected.hasError()) {
      VELOX_DCHECK(expected.error().isUserError());
      VELOX_USER_FAIL(expected.error().message());
    }
    int64_t daysSinceEpoch = expected.value();
    VELOX_USER_CHECK_EQ(
        daysSinceEpoch,
        (int32_t)daysSinceEpoch,
        "Integer overflow in add_months({}, {})",
        DATE()->toString(date),
        numMonths);
    result = daysSinceEpoch;
  }
};

template <typename T>
struct MonthFunction {
  VELOX_DEFINE_FUNCTION_TYPES(T);

  FOLLY_ALWAYS_INLINE void call(int32_t& result, const arg_type<Date>& date) {
    result = getMonth(getDateTime(date));
  }
};

template <typename T>
struct QuarterFunction {
  VELOX_DEFINE_FUNCTION_TYPES(T);

  FOLLY_ALWAYS_INLINE void call(int32_t& result, const arg_type<Date>& date) {
    result = getQuarter(getDateTime(date));
  }
};

template <typename T>
struct DayFunction {
  VELOX_DEFINE_FUNCTION_TYPES(T);

  FOLLY_ALWAYS_INLINE void call(int32_t& result, const arg_type<Date>& date) {
    result = getDateTime(date).tm_mday;
  }
};

template <typename T>
struct DayOfYearFunction {
  VELOX_DEFINE_FUNCTION_TYPES(T);

  FOLLY_ALWAYS_INLINE void call(int32_t& result, const arg_type<Date>& date) {
    result = getDayOfYear(getDateTime(date));
  }
};

template <typename T>
struct WeekdayFunction {
  VELOX_DEFINE_FUNCTION_TYPES(T);

  // 0 = Monday, 1 = Tuesday, ..., 6 = Sunday
  FOLLY_ALWAYS_INLINE int32_t getWeekday(const std::tm& time) {
    return (time.tm_wday + 6) % 7;
  }

  FOLLY_ALWAYS_INLINE void call(int32_t& result, const arg_type<Date>& date) {
    result = getWeekday(getDateTime(date));
  }
};

template <typename T>
struct DayNameFunction {
  VELOX_DEFINE_FUNCTION_TYPES(T);

  static constexpr std::string_view kDayNames[] =
      {"Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"};

  FOLLY_ALWAYS_INLINE void call(
      out_type<Varchar>& result,
      const arg_type<Date>& date) {
    // Based on the fact that the Unix epoch is Thursday.
    auto dayOfWeek = (4 + date) % 7;
    if (dayOfWeek < 0) {
      dayOfWeek += 7;
    }
    result.append(StringView(kDayNames[dayOfWeek]));
  }
};

template <typename T>
struct MonthNameFunction {
  VELOX_DEFINE_FUNCTION_TYPES(T);

  static constexpr std::string_view kMonthNames[] = {
      "Jan",
      "Feb",
      "Mar",
      "Apr",
      "May",
      "Jun",
      "Jul",
      "Aug",
      "Sep",
      "Oct",
      "Nov",
      "Dec"};

  FOLLY_ALWAYS_INLINE void call(
      out_type<Varchar>& result,
      const arg_type<Date>& date) {
    const auto tm = getDateTime(date);
    result.append(kMonthNames[tm.tm_mon]);
  }
};

template <typename T>
struct NextDayFunction {
  VELOX_DEFINE_FUNCTION_TYPES(T);

  FOLLY_ALWAYS_INLINE void initialize(
      const std::vector<TypePtr>& /*inputTypes*/,
      const core::QueryConfig& config,
      const arg_type<Date>* /*startDate*/,
      const arg_type<Varchar>* dayOfWeek) {
    ansiEnabled_ = SparkQueryConfig{config}.ansiEnabled();
    if (dayOfWeek != nullptr) {
      weekDay_ = getDayOfWeekFromString(*dayOfWeek);
      if (!weekDay_.has_value()) {
        invalidFormat_ = true;
      }
    }
  }

  FOLLY_ALWAYS_INLINE bool call(
      out_type<Date>& result,
      const arg_type<Date>& startDate,
      const arg_type<Varchar>& dayOfWeek) {
    // An invalid day of week returns NULL, or throws when ANSI mode is
    // enabled.
    if (invalidFormat_) {
      ansiUserFail(
          ansiEnabled_, "Illegal input for day of week: {}", dayOfWeek);
      return false;
    }
    auto weekDay = weekDay_.has_value() ? weekDay_.value()
                                        : getDayOfWeekFromString(dayOfWeek);
    if (!weekDay.has_value()) {
      ansiUserFail(
          ansiEnabled_, "Illegal input for day of week: {}", dayOfWeek);
      return false;
    }
    auto nextDay = getNextDate(startDate, weekDay.value());
    if (nextDay != (int32_t)nextDay) {
      return false;
    }
    result = nextDay;
    return true;
  }

 private:
  static FOLLY_ALWAYS_INLINE std::optional<int8_t> getDayOfWeekFromString(
      const StringView& dayOfWeek) {
    std::string lowerDayOfWeek =
        boost::algorithm::to_lower_copy(dayOfWeek.str());
    auto it = kDayOfWeekNames.find(lowerDayOfWeek);
    if (it != kDayOfWeekNames.end()) {
      return it->second;
    }
    return std::nullopt;
  }

  static FOLLY_ALWAYS_INLINE int64_t
  getNextDate(int64_t startDay, int8_t dayOfWeek) {
    return startDay + 1 + ((dayOfWeek - 1 - startDay) % 7 + 7) % 7;
  }

  std::optional<int8_t> weekDay_;
  bool invalidFormat_{false};
  bool ansiEnabled_{false};
};

template <typename T, typename TTimestamp>
struct HourFunction : public InitSessionTimezone<T> {
  VELOX_DEFINE_FUNCTION_TYPES(T);

  FOLLY_ALWAYS_INLINE void initialize(
      const std::vector<TypePtr>& inputTypes,
      const core::QueryConfig& config,
      const arg_type<TTimestamp>* timestamp) {
    if constexpr (std::is_same_v<TTimestamp, TimestampUtc>) {
      // TIMESTAMP UTC represents a timestamp in UTC, not subject to session
      // timezone adjustment.
      this->timeZone_ = nullptr;
    } else {
      InitSessionTimezone<T>::initialize(inputTypes, config, timestamp);
    }
  }

  FOLLY_ALWAYS_INLINE void call(
      int32_t& result,
      const arg_type<TTimestamp>& timestamp) {
    result = getDateTime(timestamp, this->timeZone_).tm_hour;
  }
};

template <typename T, typename TTimestamp>
struct MinuteFunction : public InitSessionTimezone<T> {
  VELOX_DEFINE_FUNCTION_TYPES(T);

  FOLLY_ALWAYS_INLINE void initialize(
      const std::vector<TypePtr>& inputTypes,
      const core::QueryConfig& config,
      const arg_type<TTimestamp>* timestamp) {
    if constexpr (std::is_same_v<TTimestamp, TimestampUtc>) {
      // TIMESTAMP UTC represents a timestamp in UTC, not subject to session
      // timezone adjustment.
      this->timeZone_ = nullptr;
    } else {
      InitSessionTimezone<T>::initialize(inputTypes, config, timestamp);
    }
  }

  FOLLY_ALWAYS_INLINE void call(
      int32_t& result,
      const arg_type<TTimestamp>& timestamp) {
    result = getDateTime(timestamp, this->timeZone_).tm_min;
  }
};

template <typename T, typename TTimestamp>
struct SecondFunction {
  VELOX_DEFINE_FUNCTION_TYPES(T);

  FOLLY_ALWAYS_INLINE void call(
      int32_t& result,
      const arg_type<TTimestamp>& timestamp) {
    result = getDateTime(timestamp, nullptr).tm_sec;
  }
};

template <typename T>
struct MakeYMIntervalFunction {
  VELOX_DEFINE_FUNCTION_TYPES(T);

  FOLLY_ALWAYS_INLINE void call(out_type<IntervalYearMonth>& result) {
    result = 0;
  }

  FOLLY_ALWAYS_INLINE void call(
      out_type<IntervalYearMonth>& result,
      const int32_t year) {
    VELOX_USER_CHECK(
        !__builtin_mul_overflow(year, kMonthInYear, &result),
        "Integer overflow in make_ym_interval({})",
        year);
  }

  FOLLY_ALWAYS_INLINE void call(
      out_type<IntervalYearMonth>& result,
      const int32_t year,
      const int32_t month) {
    auto totalMonths = (int64_t)year * kMonthInYear + month;
    VELOX_USER_CHECK_EQ(
        totalMonths,
        (int32_t)totalMonths,
        "Integer overflow in make_ym_interval({}, {})",
        year,
        month);
    result = totalMonths;
  }
};

template <typename T>
struct UnixSecondsFunction {
  VELOX_DEFINE_FUNCTION_TYPES(T);

  FOLLY_ALWAYS_INLINE void call(
      int64_t& result,
      const arg_type<Timestamp>& timestamp) {
    result = timestamp.getSeconds();
  }
};

template <typename T>
struct TimestampToMicrosFunction {
  VELOX_DEFINE_FUNCTION_TYPES(T);

  FOLLY_ALWAYS_INLINE void call(
      int64_t& result,
      const arg_type<Timestamp>& timestamp) {
    result = timestamp.toMicros();
  }
};

template <typename TExec>
struct MicrosToTimestampFunction {
  VELOX_DEFINE_FUNCTION_TYPES(TExec);

  template <typename T>
  FOLLY_ALWAYS_INLINE void call(out_type<Timestamp>& result, const T& micros) {
    result = Timestamp::fromMicrosNoError(micros);
  }
};

template <typename T>
struct TimestampToMillisFunction {
  VELOX_DEFINE_FUNCTION_TYPES(T);

  FOLLY_ALWAYS_INLINE void call(
      int64_t& result,
      const arg_type<Timestamp>& timestamp) {
    result = timestamp.toMillis();
  }
};

template <typename TExec>
struct MillisToTimestampFunction {
  VELOX_DEFINE_FUNCTION_TYPES(TExec);

  template <typename T>
  FOLLY_ALWAYS_INLINE void call(out_type<Timestamp>& result, const T& millis) {
    result = Timestamp::fromMillisNoError(millis);
  }
};

template <typename TExec>
struct SecondsToTimestampFunction {
  VELOX_DEFINE_FUNCTION_TYPES(TExec);

  template <typename T>
  FOLLY_ALWAYS_INLINE bool call(out_type<Timestamp>& result, T seconds) {
    if constexpr (std::is_integral_v<T>) {
      result = Timestamp(static_cast<int64_t>(seconds), 0);
      return true;
    } else {
      if (!std::isfinite(seconds)) [[unlikely]] {
        return false;
      }

      // Cast to double and check bounds to prevent ensuing overflow.
      const double secondsD = static_cast<double>(seconds);

      if (secondsD >= kMaxSecondsD) {
        result = Timestamp::maxMicros();
      } else if (secondsD <= kMinSecondsD) {
        result = Timestamp::minMicros();
      } else {
        // Scale to microseconds and truncate toward zero.
        const double microsD = secondsD * Timestamp::kMicrosecondsInSecond;
        const int64_t micros = static_cast<int64_t>(microsD);

        // Split into whole seconds and remaining microseconds.
        int64_t wholeSeconds = micros / Timestamp::kMicrosecondsInSecond;
        int64_t remainingMicros = micros % Timestamp::kMicrosecondsInSecond;
        if (remainingMicros < 0) {
          wholeSeconds -= 1;
          remainingMicros += Timestamp::kMicrosecondsInSecond;
        }

        const int64_t nano =
            remainingMicros * Timestamp::kNanosecondsInMicrosecond;
        result = Timestamp(wholeSeconds, nano);
      }
      return true;
    }
  }

 private:
  static constexpr double kMaxMicrosD =
      static_cast<double>(std::numeric_limits<int64_t>::max());
  static constexpr double kMinMicrosD =
      static_cast<double>(std::numeric_limits<int64_t>::min());
  static constexpr double kMaxSecondsD =
      kMaxMicrosD / Timestamp::kMicrosecondsInSecond;
  static constexpr double kMinSecondsD =
      kMinMicrosD / Timestamp::kMicrosecondsInSecond;
};

template <typename T>
struct TimestampDiffFunction {
  VELOX_DEFINE_FUNCTION_TYPES(T);

  FOLLY_ALWAYS_INLINE void initialize(
      const std::vector<TypePtr>& /*inputTypes*/,
      const core::QueryConfig& config,
      const arg_type<Varchar>* unitString,
      const arg_type<Timestamp>* /*timestamp1*/,
      const arg_type<Timestamp>* /*timestamp2*/) {
    VELOX_USER_CHECK_NOT_NULL(unitString);
    unit_ = fromDateTimeUnitString(
        *unitString, /*throwIfInvalid=*/true, /*allowMicro=*/true);
    sessionTimeZone_ = getTimeZoneFromConfig(config);
  }

  FOLLY_ALWAYS_INLINE void call(
      int64_t& result,
      const arg_type<Varchar>& /*unitString*/,
      const arg_type<Timestamp>& timestamp1,
      const arg_type<Timestamp>& timestamp2) {
    const auto unit = unit_.value();
    result = diffTimestamp(
        unit,
        timestamp1,
        timestamp2,
        sessionTimeZone_,
        /*respectLastDay=*/false);
  }

 private:
  const tz::TimeZone* sessionTimeZone_ = nullptr;
  std::optional<DateTimeUnit> unit_ = std::nullopt;
};

template <typename T, typename TTimestamp>
struct TimestampAddFunction {
  VELOX_DEFINE_FUNCTION_TYPES(T);

  template <typename TInput>
  FOLLY_ALWAYS_INLINE void initialize(
      const std::vector<TypePtr>& /*inputTypes*/,
      const core::QueryConfig& config,
      const arg_type<Varchar>* unitString,
      const TInput* /*value*/,
      const arg_type<TTimestamp>* /*timestamp*/) {
    VELOX_USER_CHECK_NOT_NULL(unitString);
    std::string unitStr(*unitString);
    folly::toLowerAscii(unitStr);
    if (unitStr == "dayofyear") {
      unit_ = DateTimeUnit::kDay;
    } else {
      unit_ = fromDateTimeUnitString(
          *unitString, /*throwIfInvalid=*/true, /*allowMicro=*/true);
    }
    if constexpr (std::is_same_v<TTimestamp, TimestampUtc>) {
      // TIMESTAMP UTC represents a timestamp in UTC, not subject to session
      // timezone adjustment.
      sessionTimeZone_ = nullptr;
    } else {
      sessionTimeZone_ = getTimeZoneFromConfig(config);
    }
  }

  template <typename TInput>
  FOLLY_ALWAYS_INLINE void call(
      out_type<TTimestamp>& result,
      const arg_type<Varchar>& /*unitString*/,
      const TInput value,
      const arg_type<TTimestamp>& timestamp) {
    const auto unit = unit_.value();
    result = addToTimestamp(unit, value, timestamp, sessionTimeZone_);
  }

 private:
  const tz::TimeZone* sessionTimeZone_ = nullptr;
  std::optional<DateTimeUnit> unit_ = std::nullopt;
};

template <typename TExec>
struct MonthsBetweenFunction {
  VELOX_DEFINE_FUNCTION_TYPES(TExec);

  FOLLY_ALWAYS_INLINE void initialize(
      const std::vector<TypePtr>& /*inputTypes*/,
      const core::QueryConfig& config,
      const arg_type<Timestamp>* /*timestamp1*/,
      const arg_type<Timestamp>* /*timestamp2*/,
      const arg_type<bool>* /*roundOff*/) {
    sessionTimeZone_ = getTimeZoneFromConfig(config);
  }

  FOLLY_ALWAYS_INLINE void call(
      out_type<double>& result,
      const arg_type<Timestamp>& timestamp1,
      const arg_type<Timestamp>& timestamp2,
      const arg_type<bool>& roundOff) {
    result = monthsBetween(timestamp1, timestamp2, roundOff);
  }

 private:
  FOLLY_ALWAYS_INLINE bool isEndDayOfMonth(const std::tm& tm) {
    return tm.tm_mday == util::getMaxDayOfMonth(getYear(tm), getMonth(tm));
  }

  // Returns the seconds from the first instant of the day of 'timestamp' in the
  // session time zone to 'timestamp'. 'localSeconds' and 'tm' are 'timestamp'
  // in the session time zone. The result differs from the time of day in 'tm'
  // if the clocks changed earlier that day.
  FOLLY_ALWAYS_INLINE int64_t secondsInDay(
      const Timestamp& timestamp,
      int64_t localSeconds,
      const std::tm& tm) const {
    const int64_t timeOfDay =
        tm.tm_hour * kSecondsInHour + tm.tm_min * kSecondsInMinute + tm.tm_sec;
    if (sessionTimeZone_ == nullptr) {
      return timeOfDay;
    }
    Timestamp startOfDay(localSeconds - timeOfDay, 0);
    toGMTWithGapCorrection(startOfDay, *sessionTimeZone_);
    return timestamp.getSeconds() - startOfDay.getSeconds();
  }

  FOLLY_ALWAYS_INLINE double monthsBetween(
      const Timestamp& timestamp1,
      const Timestamp& timestamp2,
      bool roundOff) {
    const auto localSeconds1 = getSeconds(timestamp1, sessionTimeZone_);
    const auto localSeconds2 = getSeconds(timestamp2, sessionTimeZone_);
    const auto tm1 = getDateTimeUtc(localSeconds1);
    const auto tm2 = getDateTimeUtc(localSeconds2);
    const double monthDiff =
        (tm1.tm_year - tm2.tm_year) * kMonthInYear + tm1.tm_mon - tm2.tm_mon;
    if (tm1.tm_mday == tm2.tm_mday ||
        (isEndDayOfMonth(tm1) && isEndDayOfMonth(tm2))) {
      return monthDiff;
    }
    const auto secondsDiff = (tm1.tm_mday - tm2.tm_mday) * kSecondsInDay +
        secondsInDay(timestamp1, localSeconds1, tm1) -
        secondsInDay(timestamp2, localSeconds2, tm2);
    const auto diff =
        monthDiff + static_cast<double>(secondsDiff) / kSecondsInMonth;
    if (roundOff) {
      return round(diff * kRoundingPrecision) / kRoundingPrecision;
    }
    return diff;
  }

  // Precision factor for 8 decimal places rounding.
  static constexpr int64_t kRoundingPrecision = 1e8;
  static constexpr int64_t kSecondsInMonth = kSecondsInDay * 31;
  const tz::TimeZone* sessionTimeZone_ = nullptr;
};

template <typename T>
struct DateFormatFunction {
  VELOX_DEFINE_FUNCTION_TYPES(T);

  FOLLY_ALWAYS_INLINE void initialize(
      const std::vector<TypePtr>& /*inputTypes*/,
      const core::QueryConfig& config,
      const arg_type<Timestamp>* /*timestamp*/,
      const arg_type<Varchar>* formatString) {
    legacyFormatter_ = SparkQueryConfig{config}.legacyDateFormatter();
    sessionTimeZone_ = getTimeZoneFromConfig(config);
    if (formatString != nullptr) {
      auto formatter = detail::initializeFormatter(
          std::string_view(*formatString), legacyFormatter_);
      if (formatter) {
        formatter_ = formatter;
        maxResultSize_ = formatter_->maxResultSize(sessionTimeZone_);
      } else {
        invalidFormat_ = true;
      }
      isConstFormat_ = true;
    }
  }

  FOLLY_ALWAYS_INLINE bool call(
      out_type<Varchar>& result,
      const arg_type<Timestamp>& timestamp,
      const arg_type<Varchar>& formatString) {
    if (invalidFormat_) {
      return false;
    }
    if (!isConstFormat_) {
      auto formatter = detail::initializeFormatter(
          std::string_view(formatString), legacyFormatter_);
      if (!formatter) {
        return false;
      }
      formatter_ = formatter;
      maxResultSize_ = formatter_->maxResultSize(sessionTimeZone_);
    }

    format(timestamp, sessionTimeZone_, maxResultSize_, result);
    return true;
  }

 private:
  FOLLY_ALWAYS_INLINE void format(
      const Timestamp& timestamp,
      const tz::TimeZone* timeZone,
      uint32_t maxResultSize,
      out_type<Varchar>& result) const {
    result.reserve(maxResultSize);
    const auto resultSize =
        formatter_->format(timestamp, timeZone, maxResultSize, result.data());
    result.resize(resultSize);
  }

  const tz::TimeZone* sessionTimeZone_{nullptr};
  std::shared_ptr<DateTimeFormatter> formatter_;
  bool isConstFormat_{false};
  bool legacyFormatter_{false};
  bool invalidFormat_{false};
  uint32_t maxResultSize_;
};

} // namespace facebook::velox::functions::sparksql
