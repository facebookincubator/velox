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

#include <gtest/gtest.h>

#include "velox/type/TimestampConversion.h"
#include "velox/type/tz/TimeZoneMap.h"
#include "velox/vector/DecodedVector.h"

namespace facebook::velox::functions::sparksql::test {

/// A date and local time interpreted in either an explicit or session timezone.
/// expectedTimestamp is the UTC instant after Spark's gap/overlap resolution;
/// expectedTimestampUtc retains the local fields without timezone adjustment.
struct TimestampTimeZoneTestCase {
  std::string input;
  std::string timeZone;
  Timestamp expectedTimestamp;
  Timestamp expectedTimestampUtc;
};

/// Shared CAST/from_json cases use fixed UTC expectations, independent of the
/// timezone conversion being tested. Gaps shift forward by their duration;
/// overlaps select the earlier instant. Fixed offsets do not have DST gaps.
inline const std::vector<TimestampTimeZoneTestCase>
    kTimestampTimeZoneTestCases = {
        // Before, within, and after the one-hour Los Angeles spring gap.
        {"2021-03-14T01:30:00",
         "America/Los_Angeles",
         Timestamp(1'615'714'200, 0),
         Timestamp(1'615'685'400, 0)},
        {"2021-03-14T02:30:00",
         "America/Los_Angeles",
         Timestamp(1'615'717'800, 0),
         Timestamp(1'615'689'000, 0)},
        {"2021-03-14T03:30:00",
         "America/Los_Angeles",
         Timestamp(1'615'717'800, 0),
         Timestamp(1'615'692'600, 0)},
        // The overlap uses PDT (UTC-07:00), the earlier of the two instants.
        {"2021-11-07T01:30:00",
         "America/Los_Angeles",
         Timestamp(1'636'273'800, 0),
         Timestamp(1'636'248'600, 0)},
        // Lord Howe's thirty-minute gap shifts 02:15 to 02:45 (UTC+11:00).
        {"2021-10-03T02:15:00",
         "Australia/Lord_Howe",
         Timestamp(1'633'189'500, 0),
         Timestamp(1'633'227'300, 0)},
        // Preserve fractional microseconds while correcting a gap.
        {"2021-03-14T02:30:00.123456789",
         "America/Los_Angeles",
         Timestamp(1'615'717'800, 123'456'000),
         Timestamp(1'615'689'000, 123'456'000)},
        {"2021-03-14T02:30:00",
         "-07:00",
         Timestamp(1'615'714'200, 0),
         Timestamp(1'615'689'000, 0)},
};

/// A time-only input and its resolved timezone, which supplies today's date.
/// secondsOfDay records the parsed local time before timezone adjustment.
struct TimeOnlyTimestampTestCase {
  std::string input;
  std::string effectiveZone;
  int64_t secondsOfDay;
};

/// Successful time-only forms shared by CAST and from_json, including explicit
/// regions, fixed offsets, and accepted surrounding whitespace.
inline const std::vector<TimeOnlyTimestampTestCase>
    kTimeOnlyTimestampTestCases = {
        {"10:20:30", "America/Los_Angeles", 37'230},
        {"T01", "America/Los_Angeles", 3'600},
        {"10:20", "America/Los_Angeles", 37'200},
        {"10:20:30 Asia/Tokyo", "Asia/Tokyo", 37'230},
        {"10:20:30+14:00", "+14:00", 37'230},
        {"10:20:30-12:00", "-12:00", 37'230},
        {"T10:20:30 ", "America/Los_Angeles", 37'230},
        {"T01\t", "America/Los_Angeles", 3'600},
        {" 10:20:30", "America/Los_Angeles", 37'230},
        {"\t10:20:30\t", "America/Los_Angeles", 37'230},
};

/// Spark requires a time-only 'T' prefix at the start of the original input.
/// Leading whitespace remains invalid even when a timezone or legacy GMT text
/// follows the time.
inline const std::vector<std::string> kInvalidTimeOnlyTimestampInputs = {
    " T10:20:30",
    "\tT01",
    "\nT10:20:30",
    "\rT01",
    "\fT01",
    "\vT01",
    "\tT10:20:30Z",
    " T10:20:30 GMT+01:00",
};

/// Evaluates one timestamp vector and checks today's date in the effective
/// timezone, allowing evaluation to cross midnight in that timezone.
template <typename Evaluate>
void assertTimeOnlyTimestamp(
    const TimeOnlyTimestampTestCase& testCase,
    Evaluate&& evaluate) {
  SCOPED_TRACE(testCase.input);
  const auto* zone = tz::locateZone(testCase.effectiveZone);
  const auto before = util::toDate(Timestamp::now(), zone);
  const auto result = evaluate();
  const auto after = util::toDate(Timestamp::now(), zone);
  DecodedVector decoded(*result);
  ASSERT_FALSE(decoded.isNullAt(0));
  const auto actual = decoded.valueAt<Timestamp>(0);
  const auto expected = [&](int32_t day) {
    Timestamp timestamp(int64_t{day} * 86'400 + testCase.secondsOfDay, 0);
    timestamp.toGMT(*zone);
    return timestamp;
  };
  // Permit evaluation to cross midnight in the effective timezone.
  EXPECT_TRUE(actual == expected(before) || actual == expected(after))
      << actual.toString();
}

} // namespace facebook::velox::functions::sparksql::test
