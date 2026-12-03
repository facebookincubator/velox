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

#include "velox/type/TimestampConversion.h"
#include "velox/type/tz/TimeZoneMap.h"

namespace facebook::velox::functions::sparksql {

/// Parses a Spark timestamp string, retaining any explicit timezone.
/// Trims whitespace, but requires a time-only 'T' prefix to be the first
/// character of the original input.
/// When allowed, time-only input uses today's date in the explicit timezone,
/// or in the session timezone if none is specified.
Expected<util::ParsedTimestampWithTimeZone> parseSparkTimestamp(
    const StringView& input,
    const tz::TimeZone* sessionTimeZone,
    bool allowTimeOnly);

/// Converts parsed local timestamp fields to UTC using Spark's timezone rules.
/// An explicit timezone or offset takes precedence over the session timezone.
/// Nonexistent local times shift forward by the DST gap length, and ambiguous
/// local times resolve to the earlier occurrence.
Timestamp fromParsedSparkTimestamp(
    util::ParsedTimestampWithTimeZone parsed,
    const tz::TimeZone* sessionTimeZone);

/// Lenient conversion of local 'time' to the GMT time.
/// If the 'time' is invalid (DST gap), it will be corrected by
/// shifting forward by the gap length.
void toGMTWithGapCorrection(Timestamp& time, const tz::TimeZone& zone);

} // namespace facebook::velox::functions::sparksql
