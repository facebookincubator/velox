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
#include "velox/functions/lib/RegistrationHelpers.h"
#include "velox/functions/prestosql/DateTimeFunctions.h"
#include "velox/functions/sparksql/ConvertTimezone.h"
#include "velox/functions/sparksql/DateTimeFunctions.h"
#include "velox/functions/sparksql/MakeInterval.h"
#include "velox/functions/sparksql/MakeTimestamp.h"

namespace facebook::velox::functions::sparksql {

namespace {

template <typename T>
using MakeTimestampWithTimestamp =
    MakeTimestampFunction<T, Timestamp, /*kTry=*/false>;

template <typename T>
using TryMakeTimestampWithTimestamp =
    MakeTimestampFunction<T, Timestamp, /*kTry=*/true>;

template <typename T>
using MakeTimestampWithTimestampUtc =
    MakeTimestampFunction<T, TimestampUtc, /*kTry=*/false>;

template <typename T>
using TryMakeTimestampWithTimestampUtc =
    MakeTimestampFunction<T, TimestampUtc, /*kTry=*/true>;

} // namespace

void registerDatetimeFunctions(const std::string& prefix) {
  registerCalendarIntervalType();
  registerFunction<YearFunction, int32_t, Timestamp>({prefix + "year"});
  registerFunction<YearFunction, int32_t, Date>({prefix + "year"});
  registerFunction<WeekFunction, int32_t, Date>({prefix + "week_of_year"});
  registerFunction<YearOfWeekFunction, int32_t, Date>(
      {prefix + "year_of_week"});
  registerFunction<ToUtcTimestampFunction, Timestamp, Timestamp, Varchar>(
      {prefix + "to_utc_timestamp"});
  registerFunction<FromUtcTimestampFunction, Timestamp, Timestamp, Varchar>(
      {prefix + "from_utc_timestamp"});
  registerFunction<
      ConvertTimezoneFunction,
      TimestampUtc,
      Varchar,
      TimestampUtc>({prefix + "convert_timezone"});
  registerFunction<
      ConvertTimezoneFunction,
      TimestampUtc,
      Varchar,
      Varchar,
      TimestampUtc>({prefix + "convert_timezone"});
  registerFunction<UnixDateFunction, int32_t, Date>({prefix + "unix_date"});
  registerFunction<UnixSecondsFunction, int64_t, Timestamp>(
      {prefix + "unix_seconds"});
  registerFunction<UnixTimestampFunction, int64_t>({prefix + "unix_timestamp"});
  registerFunction<UnixTimestampParseFunction, int64_t, Varchar>(
      {prefix + "unix_timestamp", prefix + "to_unix_timestamp"});
  registerFunction<
      UnixTimestampParseWithFormatFunction,
      int64_t,
      Varchar,
      Varchar>({prefix + "unix_timestamp", prefix + "to_unix_timestamp"});
  registerFunction<
      ParameterBinder<UnixTimestampFromTimestampFunction, Timestamp>,
      int64_t,
      Timestamp>({prefix + "unix_timestamp", prefix + "to_unix_timestamp"});
  registerFunction<
      ParameterBinder<UnixTimestampFromTimestampFunction, TimestampUtc>,
      int64_t,
      TimestampUtc>({prefix + "unix_timestamp", prefix + "to_unix_timestamp"});
  registerFunction<UnixTimestampParseWithFormatFunction, int64_t, Date>(
      {prefix + "unix_timestamp", prefix + "to_unix_timestamp"});
  registerFunction<FromUnixtimeFunction, Varchar, int64_t, Varchar>(
      {prefix + "from_unixtime"});
  registerFunction<MakeDateFunction, Date, int32_t, int32_t, int32_t>(
      {prefix + "make_date"});
  registerFunction<DateDiffFunction, int32_t, Date, Date>(
      {prefix + "datediff"});
  registerFunction<LastDayFunction, Date, Date>({prefix + "last_day"});
  registerFunction<AddMonthsFunction, Date, Date, int32_t>(
      {prefix + "add_months"});
  registerFunction<DateAddFunction, Date, Date, int8_t>({prefix + "date_add"});
  registerFunction<DateAddFunction, Date, Date, int16_t>({prefix + "date_add"});
  registerFunction<DateAddFunction, Date, Date, int32_t>({prefix + "date_add"});
  registerFunction<DateFormatFunction, Varchar, Timestamp, Varchar>(
      {prefix + "date_format"});
  registerFunction<DateFromUnixDateFunction, Date, int32_t>(
      {prefix + "date_from_unix_date"});
  registerFunction<DateSubFunction, Date, Date, int8_t>({prefix + "date_sub"});
  registerFunction<DateSubFunction, Date, Date, int16_t>({prefix + "date_sub"});
  registerFunction<DateSubFunction, Date, Date, int32_t>({prefix + "date_sub"});
  registerFunction<DayFunction, int32_t, Date>(
      {prefix + "day", prefix + "dayofmonth"});
  registerFunction<DayNameFunction, Varchar, Date>({prefix + "dayname"});
  registerFunction<DayOfYearFunction, int32_t, Date>({prefix + "dayofyear"});
  registerFunction<DayOfWeekFunction, int32_t, Date>({prefix + "dayofweek"});
  registerFunction<WeekdayFunction, int32_t, Date>({prefix + "weekday"});
  registerFunction<QuarterFunction, int32_t, Date>({prefix + "quarter"});
  registerFunction<MonthFunction, int32_t, Date>({prefix + "month"});
  registerFunction<MonthNameFunction, Varchar, Date>({prefix + "monthname"});
  registerFunction<NextDayFunction, Date, Date, Varchar>({prefix + "next_day"});
  registerFunction<GetTimestampFunction, Timestamp, Varchar, Varchar>(
      {prefix + "get_timestamp"});
  registerFunction<
      ParameterBinder<HourFunction, Timestamp>,
      int32_t,
      Timestamp>({prefix + "hour"});
  registerFunction<
      ParameterBinder<HourFunction, TimestampUtc>,
      int32_t,
      TimestampUtc>({prefix + "hour"});
  registerFunction<
      ParameterBinder<MinuteFunction, Timestamp>,
      int32_t,
      Timestamp>({prefix + "minute"});
  registerFunction<
      ParameterBinder<MinuteFunction, TimestampUtc>,
      int32_t,
      TimestampUtc>({prefix + "minute"});
  registerFunction<
      ParameterBinder<SecondFunction, Timestamp>,
      int32_t,
      Timestamp>({prefix + "second"});
  registerFunction<
      ParameterBinder<SecondFunction, TimestampUtc>,
      int32_t,
      TimestampUtc>({prefix + "second"});
  registerFunction<MakeYMIntervalFunction, IntervalYearMonth>(
      {prefix + "make_ym_interval"});
  registerFunction<MakeYMIntervalFunction, IntervalYearMonth, int32_t>(
      {prefix + "make_ym_interval"});
  registerFunction<MakeYMIntervalFunction, IntervalYearMonth, int32_t, int32_t>(
      {prefix + "make_ym_interval"});
  registerFunction<MakeIntervalFunction, CalendarIntervalValue>(
      {prefix + "make_interval"});
  registerFunction<MakeIntervalFunction, CalendarIntervalValue, int32_t>(
      {prefix + "make_interval"});
  registerFunction<
      MakeIntervalFunction,
      CalendarIntervalValue,
      int32_t,
      int32_t>({prefix + "make_interval"});
  registerFunction<
      MakeIntervalFunction,
      CalendarIntervalValue,
      int32_t,
      int32_t,
      int32_t>({prefix + "make_interval"});
  registerFunction<
      MakeIntervalFunction,
      CalendarIntervalValue,
      int32_t,
      int32_t,
      int32_t,
      int32_t>({prefix + "make_interval"});
  registerFunction<
      MakeIntervalFunction,
      CalendarIntervalValue,
      int32_t,
      int32_t,
      int32_t,
      int32_t,
      int32_t>({prefix + "make_interval"});
  registerFunction<
      MakeIntervalFunction,
      CalendarIntervalValue,
      int32_t,
      int32_t,
      int32_t,
      int32_t,
      int32_t,
      int32_t>({prefix + "make_interval"});
  registerFunction<
      MakeIntervalFunction,
      CalendarIntervalValue,
      int32_t,
      int32_t,
      int32_t,
      int32_t,
      int32_t,
      int32_t,
      ShortDecimal<P1, S1>>(
      {prefix + "make_interval"},
      {
          exec::SignatureVariable(
              P1::name(), "18", exec::ParameterType::kIntegerParameter),
          exec::SignatureVariable(
              S1::name(), "6", exec::ParameterType::kIntegerParameter),
      });
  {
    // Seconds argument is decimal(precision, 6); precision is left free
    // (any short-decimal precision is accepted), scale is pinned to 6.
    std::vector<exec::SignatureVariable> secondsConstraints = {
        exec::SignatureVariable(
            S1::name(), "6", exec::ParameterType::kIntegerParameter),
    };
    registerFunction<
        MakeTimestampWithTimestamp,
        Timestamp,
        int32_t,
        int32_t,
        int32_t,
        int32_t,
        int32_t,
        ShortDecimal<P1, S1>>({prefix + "make_timestamp"}, secondsConstraints);
    registerFunction<
        MakeTimestampWithTimestamp,
        Timestamp,
        int32_t,
        int32_t,
        int32_t,
        int32_t,
        int32_t,
        ShortDecimal<P1, S1>,
        Varchar>({prefix + "make_timestamp"}, secondsConstraints);
    registerFunction<
        TryMakeTimestampWithTimestamp,
        Timestamp,
        int32_t,
        int32_t,
        int32_t,
        int32_t,
        int32_t,
        ShortDecimal<P1, S1>>(
        {prefix + "try_make_timestamp"}, secondsConstraints);
    registerFunction<
        TryMakeTimestampWithTimestamp,
        Timestamp,
        int32_t,
        int32_t,
        int32_t,
        int32_t,
        int32_t,
        ShortDecimal<P1, S1>,
        Varchar>({prefix + "try_make_timestamp"}, secondsConstraints);
    registerFunction<
        MakeTimestampWithTimestampUtc,
        TimestampUtc,
        int32_t,
        int32_t,
        int32_t,
        int32_t,
        int32_t,
        ShortDecimal<P1, S1>>(
        {prefix + "make_timestamp_ntz"}, secondsConstraints);
    registerFunction<
        TryMakeTimestampWithTimestampUtc,
        TimestampUtc,
        int32_t,
        int32_t,
        int32_t,
        int32_t,
        int32_t,
        ShortDecimal<P1, S1>>(
        {prefix + "try_make_timestamp_ntz"}, secondsConstraints);
  }
  registerFunction<TimestampToMicrosFunction, int64_t, Timestamp>(
      {prefix + "unix_micros"});
  registerUnaryIntegralWithTReturn<MicrosToTimestampFunction, Timestamp>(
      {prefix + "timestamp_micros"});
  registerFunction<TimestampToMillisFunction, int64_t, Timestamp>(
      {prefix + "unix_millis"});
  registerUnaryIntegralWithTReturn<MillisToTimestampFunction, Timestamp>(
      {prefix + "timestamp_millis"});
  registerUnaryIntegralWithTReturn<SecondsToTimestampFunction, Timestamp>(
      {prefix + "timestamp_seconds"});
  registerUnaryFloatingPointWithTReturn<SecondsToTimestampFunction, Timestamp>(
      {prefix + "timestamp_seconds"});
  registerFunction<DateTruncFunction, Timestamp, Varchar, Timestamp>(
      {prefix + "date_trunc"});
  registerFunction<TruncFunction, Date, Date, Varchar>({prefix + "trunc"});
  registerFunction<
      TimestampDiffFunction,
      int64_t,
      Varchar,
      Timestamp,
      Timestamp>({prefix + "timestampdiff"});
  registerFunction<
      ParameterBinder<TimestampAddFunction, Timestamp>,
      Timestamp,
      Varchar,
      int32_t,
      Timestamp>({prefix + "timestampadd"});
  registerFunction<
      ParameterBinder<TimestampAddFunction, Timestamp>,
      Timestamp,
      Varchar,
      int64_t,
      Timestamp>({prefix + "timestampadd"});
  registerFunction<
      ParameterBinder<TimestampAddFunction, TimestampUtc>,
      TimestampUtc,
      Varchar,
      int32_t,
      TimestampUtc>({prefix + "timestampadd"});
  registerFunction<
      ParameterBinder<TimestampAddFunction, TimestampUtc>,
      TimestampUtc,
      Varchar,
      int64_t,
      TimestampUtc>({prefix + "timestampadd"});
  registerFunction<MonthsBetweenFunction, double, Timestamp, Timestamp, bool>(
      {prefix + "months_between"});
}

} // namespace facebook::velox::functions::sparksql
