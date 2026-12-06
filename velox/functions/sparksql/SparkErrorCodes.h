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

/// Error codes for Spark error conditions, as defined in Spark's
/// common/utils/src/main/resources/error/error-conditions.json. Each code is
/// "SPARK:<condition>". The "SPARK:" prefix tells them apart from the error
/// codes of other engines. See SparkErrors.h for how to use and add them.
namespace facebook::velox::functions::sparksql::spark_error_code {

inline constexpr std::string_view kArithmeticOverflow =
    "SPARK:ARITHMETIC_OVERFLOW";
inline constexpr std::string_view kCannotParseTimestamp =
    "SPARK:CANNOT_PARSE_TIMESTAMP";
inline constexpr std::string_view kDatetimeFieldOutOfBoundsWithoutSuggestion =
    "SPARK:DATETIME_FIELD_OUT_OF_BOUNDS.WITHOUT_SUGGESTION";
inline constexpr std::string_view kDivideByZero = "SPARK:DIVIDE_BY_ZERO";
inline constexpr std::string_view kIllegalDayOfWeek =
    "SPARK:ILLEGAL_DAY_OF_WEEK";
/// WITHOUT_SUGGESTION is a sub-condition of INTERVAL_ARITHMETIC_OVERFLOW. Spark
/// uses it when no try_* function can be suggested, e.g. negating an interval.
inline constexpr std::string_view kIntervalArithmeticOverflowWithoutSuggestion =
    "SPARK:INTERVAL_ARITHMETIC_OVERFLOW.WITHOUT_SUGGESTION";
inline constexpr std::string_view kInvalidFractionOfSecond =
    "SPARK:INVALID_FRACTION_OF_SECOND";
inline constexpr std::string_view kInvalidTimezone = "SPARK:INVALID_TIMEZONE";
inline constexpr std::string_view kRemainderByZero = "SPARK:REMAINDER_BY_ZERO";

} // namespace facebook::velox::functions::sparksql::spark_error_code
