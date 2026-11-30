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

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "velox/common/base/Exceptions.h"
#include "velox/common/base/tests/GTestUtils.h"
#include "velox/common/testutil/TestValue.h"
#include "velox/external/date/date.h"
#include "velox/external/tzdb/time_zone_private.h"
#include "velox/external/tzdb/tzdb_list.h"
#include "velox/type/tz/TimeZoneMap.h"

using facebook::velox::common::testutil::TestValue;

namespace facebook::velox::tz {

// Defined in the generated TimeZoneDatabase.cpp; declared locally as
// TimeZoneMap.cpp does, since the table is not part of the public API.
extern const std::vector<std::pair<int16_t, std::string>>& getTimeZoneEntries();
namespace {

using namespace std::chrono;

facebook::velox::tzdb::time_zone rebuildExternalTimeZoneFromTransition(
    std::string_view name,
    int64_t lastTransition) {
  const auto* zone = facebook::velox::tzdb::locate_zone(name);
  const auto& source = zone->__implementation();
  auto implementation =
      std::make_unique<facebook::velox::tzdb::time_zone::__impl>(source);

  const auto& sourceTtinfos = source.ttinfos();
  auto& clonedTtinfos = implementation->ttinfos();
  auto& clonedTransitions = implementation->transitions();
  for (auto& transition : clonedTransitions) {
    const auto sourceInfo = std::find_if(
        sourceTtinfos.begin(),
        sourceTtinfos.end(),
        [&](const facebook::velox::date::expanded_ttinfo& candidate) {
          return &candidate == transition.info;
        });
    if (sourceInfo == sourceTtinfos.end()) {
      throw std::runtime_error("transition references unknown ttinfo");
    }
    transition.info =
        &clonedTtinfos[std::distance(sourceTtinfos.begin(), sourceInfo)];
  }

  const facebook::velox::date::sys_seconds cutoff{
      seconds{lastTransition}};
  clonedTransitions.erase(
      std::upper_bound(
          clonedTransitions.begin(),
          clonedTransitions.end(),
          cutoff,
          [](const auto& time, const auto& transition) {
            return time < transition.timepoint;
          }),
      clonedTransitions.end());
  if (clonedTransitions.empty() ||
      clonedTransitions.back().timepoint != cutoff) {
    throw std::runtime_error("required transition is missing");
  }

  return facebook::velox::tzdb::time_zone::__create(
      std::move(implementation));
}

const facebook::velox::date::transition& findExternalTransition(
    const facebook::velox::tzdb::time_zone& zone,
    int64_t timestamp) {
  const facebook::velox::date::sys_seconds time{seconds{timestamp}};
  const auto& transitions = zone.__implementation().transitions();
  const auto transition = std::lower_bound(
      transitions.begin(),
      transitions.end(),
      time,
      [](const auto& candidate, const auto& value) {
        return candidate.timepoint < value;
      });
  if (transition == transitions.end() || transition->timepoint != time) {
    throw std::runtime_error("calculated transition is missing");
  }
  return *transition;
}

TEST(TimeZoneMapTest, externalTzdbRuleTransitions) {
  struct ExpectedInfo {
    std::string_view zone;
    int64_t timestamp;
    int64_t offset;
    int64_t saveMinutes;
    std::string_view abbrev;
  };

  const std::vector<ExpectedInfo> cases = {
      {"Africa/Windhoek", 764200799, 7200, 0, "CAT"},
      {"Africa/Windhoek", 764200800, 3600, 0, "WAT"},
      {"Africa/Windhoek", 778640399, 3600, 0, "WAT"},
      {"Africa/Windhoek", 778640400, 7200, 1, "CAT"},
      {"Atlantic/Stanley", 1283666399, -14400, 0, "-04"},
      {"Atlantic/Stanley", 1283666400, -10800, 0, "-03"},
  };

  for (const auto& expected : cases) {
    const auto* zone = facebook::velox::tzdb::locate_zone(expected.zone);
    const facebook::velox::date::sys_seconds time{
        seconds{expected.timestamp}};
    const auto info = zone->get_info(time);
    EXPECT_LT(info.begin, info.end) << expected.zone;
    EXPECT_LE(info.begin, time) << expected.zone;
    EXPECT_GT(info.end, time) << expected.zone;
    EXPECT_EQ(info.offset.count(), expected.offset) << expected.zone;
    EXPECT_EQ(info.save.count(), expected.saveMinutes) << expected.zone;
    EXPECT_EQ(info.abbrev, expected.abbrev) << expected.zone;
  }
}

TEST(TimeZoneMapTest, externalTzdbRebuildsMissingTransitions) {
  const auto windhoek =
      rebuildExternalTimeZoneFromTransition("Africa/Windhoek", 1491091200);
  const auto& windhoekDst = findExternalTransition(windhoek, 1504400400);
  EXPECT_EQ(windhoekDst.info->offset, seconds{7200});
  EXPECT_EQ(windhoekDst.info->abbrev, "CAT");
  EXPECT_TRUE(windhoekDst.info->is_dst);

  const auto& windhoekStandard =
      findExternalTransition(windhoek, 1508796000);
  EXPECT_EQ(windhoekStandard.info->offset, seconds{7200});
  EXPECT_EQ(windhoekStandard.info->abbrev, "CAT");
  EXPECT_FALSE(windhoekStandard.info->is_dst);

  const auto stanley =
      rebuildExternalTimeZoneFromTransition("Atlantic/Stanley", 1271566800);
  const auto& stanleyStandard =
      findExternalTransition(stanley, 1283666400);
  EXPECT_EQ(stanleyStandard.info->offset, seconds{-10800});
  EXPECT_EQ(stanleyStandard.info->abbrev, "-03");
  EXPECT_FALSE(stanleyStandard.info->is_dst);
}

TEST(TimeZoneMapTest, locateZoneID) {
  auto locateZoneID = [&](std::string_view name) {
    const auto* tz = locateZone(name);
    EXPECT_NE(tz, nullptr);
    return tz->id();
  };

  EXPECT_EQ(0, locateZoneID("UTC"));
  EXPECT_EQ(0, locateZoneID("+00:00"));
  EXPECT_EQ(0, locateZoneID("-00:00"));
  EXPECT_EQ(831, locateZoneID("-00:10"));
  EXPECT_EQ(462, locateZoneID("-06:19"));
  EXPECT_EQ(1315, locateZoneID("+07:55"));
  EXPECT_EQ(1680, locateZoneID("+14:00"));
  EXPECT_EQ(1720, locateZoneID("Africa/Maseru"));
  EXPECT_EQ(2141, locateZoneID("Pacific/Marquesas"));
  EXPECT_EQ(2215, locateZoneID("Asia/Chita"));
  EXPECT_EQ(2233, locateZoneID("America/Ciudad_Juarez"));
}

TEST(TimeZoneMapTest, locateZoneUTCAlias) {
  auto locateZoneID = [&](std::string_view name) {
    const auto* tz = locateZone(name);
    EXPECT_NE(tz, nullptr);
    return tz->name();
  };

  // Ensure all of these aliases resolve to a time zone called "UTC".
  EXPECT_EQ("UTC", locateZoneID("UTC"));
  EXPECT_EQ("UTC", locateZoneID("gmt"));
  EXPECT_EQ("UTC", locateZoneID("Z"));
  EXPECT_EQ("UTC", locateZoneID("zulu"));
  EXPECT_EQ("UTC", locateZoneID("Greenwich"));
  EXPECT_EQ("UTC", locateZoneID("gmt0"));
  EXPECT_EQ("UTC", locateZoneID("GMT"));
  EXPECT_EQ("UTC", locateZoneID("uct"));
  EXPECT_EQ("UTC", locateZoneID("+00:00"));
  EXPECT_EQ("UTC", locateZoneID("-00:00"));
}

TEST(TimeZoneMapTest, utcAsOffsetTimezone) {
  {
    const auto* tz = locateZone("UTC");
    ASSERT_NE(tz, nullptr);
    EXPECT_NE(tz->tz(), nullptr);
    EXPECT_FALSE(tz->offset().has_value());
  }

  {
    TimeZone tz("UTC", 0, minutes(0));
    EXPECT_EQ("UTC", tz.name());
    EXPECT_EQ(0, tz.id());
    EXPECT_EQ(tz.tz(), nullptr);
    ASSERT_TRUE(tz.offset().has_value());
    EXPECT_EQ(0, tz.offset()->count());

    EXPECT_EQ(0, tz.to_sys(seconds{0}).count());
    EXPECT_EQ(0, tz.to_local(seconds{0}).count());
    EXPECT_EQ(1'000'000, tz.to_sys(seconds{1'000'000}).count());
    EXPECT_EQ(1'000'000, tz.to_local(seconds{1'000'000}).count());

    EXPECT_EQ("UTC", tz.getShortName(milliseconds{0}));
    EXPECT_EQ("UTC", tz.getLongName(milliseconds{0}));
  }
}

TEST(TimeZoneMapTest, buildTimeZoneDatabase) {
  const std::vector<std::pair<int16_t, std::string>> input = {
      {0, "UTC"},
      {1, "-14:00"},
      {1680, "+14:00"},
      {1720, "Africa/Maseru"},
  };

  const auto database = testingBuildTimeZoneDatabase(input);
  ASSERT_EQ(database.size(), 1721);

  // UTC is tzdb-backed: tz() is non-null and offset() is empty.
  ASSERT_NE(database[0], nullptr);
  EXPECT_EQ("UTC", database[0]->name());
  EXPECT_EQ(0, database[0]->id());
  EXPECT_NE(nullptr, database[0]->tz());
  EXPECT_FALSE(database[0]->offset().has_value());

  // Fixed-offset zones are offset-based.
  ASSERT_NE(database[1], nullptr);
  EXPECT_EQ("-14:00", database[1]->name());
  ASSERT_NE(database[1680], nullptr);
  EXPECT_EQ("+14:00", database[1680]->name());

  // Named zone is tzdb-backed.
  ASSERT_NE(database[1720], nullptr);
  EXPECT_EQ("Africa/Maseru", database[1720]->name());
  EXPECT_NE(nullptr, database[1720]->tz());
}

DEBUG_ONLY_TEST(TimeZoneMapTest, buildTimeZoneDatabaseNoTzdb) {
  TestValue::enable();

  const std::vector<std::pair<int16_t, std::string>> input = {
      {0, "UTC"},
      {1, "-14:00"},
      {1680, "+14:00"},
      {1720, "Africa/Maseru"},
  };

  SCOPED_TESTVALUE_SET(
      "facebook::velox::tz::hasTimeZoneDatabase",
      std::function<void(bool*)>([](bool* available) { *available = false; }));

  const auto database = testingBuildTimeZoneDatabase(input);
  ASSERT_EQ(database.size(), 1721);

  // UTC falls back to a fixed-offset TimeZone (tz()==nullptr, offset==0).
  ASSERT_NE(database[0], nullptr);
  EXPECT_EQ("UTC", database[0]->name());
  EXPECT_EQ(0, database[0]->id());
  EXPECT_EQ(nullptr, database[0]->tz());
  ASSERT_TRUE(database[0]->offset().has_value());
  EXPECT_EQ(0, database[0]->offset()->count());

  // Fixed-offset zones are still present.
  ASSERT_NE(database[1], nullptr);
  EXPECT_EQ("-14:00", database[1]->name());
  ASSERT_NE(database[1680], nullptr);
  EXPECT_EQ("+14:00", database[1680]->name());

  // Named zones are skipped, leaving a nullptr slot.
  EXPECT_EQ(nullptr, database[1720]);
}

TEST(TimeZoneMapTest, offsetToLocal) {
  auto toLocalTime = [&](std::string_view name, size_t ts) {
    const auto* tz = locateZone(name);
    EXPECT_NE(tz, nullptr);
    return tz->to_local(seconds{ts}).count();
  };

  // Ensure all of these aliases resolve to a time zone called "UTC".
  EXPECT_EQ(0, toLocalTime("+00:00", 0));
  EXPECT_EQ(60, toLocalTime("+00:01", 0));
  EXPECT_EQ(-60, toLocalTime("-00:01", 0));
  EXPECT_EQ(3600, toLocalTime("+01:00", 0));
  EXPECT_EQ(-3660, toLocalTime("-01:01", 0));

  // In "2024-07-25", America/Los_Angeles was in daylight savings time (UTC-07).
  size_t ts = 1721890800;
  EXPECT_EQ(toLocalTime("-07:00", ts), toLocalTime("America/Los_Angeles", ts));
  EXPECT_NE(toLocalTime("-08:00", ts), toLocalTime("America/Los_Angeles", ts));

  // In "2024-01-01", it was not (UTC-08).
  ts = 1704096000;
  EXPECT_EQ(toLocalTime("-08:00", ts), toLocalTime("America/Los_Angeles", ts));
  EXPECT_NE(toLocalTime("-07:00", ts), toLocalTime("America/Los_Angeles", ts));
}

TEST(TimeZoneMapTest, offsetToSys) {
  auto toSysTime = [&](std::string_view name, size_t ts) {
    const auto* tz = locateZone(name);
    EXPECT_NE(tz, nullptr);
    return tz->to_sys(seconds{ts}).count();
  };

  // Ensure all of these aliases resolve to a time zone called "UTC".
  EXPECT_EQ(0, toSysTime("+00:00", 0));
  EXPECT_EQ(-60, toSysTime("+00:01", 0));
  EXPECT_EQ(+60, toSysTime("-00:01", 0));
  EXPECT_EQ(-3600, toSysTime("+01:00", 0));
  EXPECT_EQ(+3660, toSysTime("-01:01", 0));

  // In "2024-07-25", America/Los_Angeles was in daylight savings time (UTC-07).
  size_t ts = 1721890800;
  EXPECT_EQ(toSysTime("-07:00", ts), toSysTime("America/Los_Angeles", ts));
  EXPECT_NE(toSysTime("-08:00", ts), toSysTime("America/Los_Angeles", ts));

  // In "2024-01-01", it was not (UTC-08).
  ts = 1704096000;
  EXPECT_EQ(toSysTime("-08:00", ts), toSysTime("America/Los_Angeles", ts));
  EXPECT_NE(toSysTime("-07:00", ts), toSysTime("America/Los_Angeles", ts));
}

TEST(TimeZoneMapTest, timePointBoundary) {
  using namespace date;

  const auto* tz = locateZone("+00:01");
  EXPECT_NE(tz, nullptr);

  auto trySysYear = [&](year y) {
    auto date = year_month_day(y, month(1), day(1));
    return tz->to_sys(seconds(sys_days{date}.time_since_epoch()));
  };

  auto tryLocalYear = [&](year y) {
    auto date = year_month_day(y, month(1), day(1));
    return tz->to_local(seconds(sys_days{date}.time_since_epoch()));
  };

  EXPECT_NO_THROW(trySysYear(year(0)));
  EXPECT_NO_THROW(trySysYear(year::max()));
  EXPECT_NO_THROW(trySysYear(year::min()));

  EXPECT_NO_THROW(tryLocalYear(year(0)));
  EXPECT_NO_THROW(tryLocalYear(year::max()));
  EXPECT_NO_THROW(tryLocalYear(year::min()));

  std::string expected =
      "Timepoint is outside of supported timestamp seconds since epoch range:";
  VELOX_ASSERT_THROW(
      trySysYear(year(int64_t(year::max()) + 1)),
      "Timepoint is outside of supported year range");
  VELOX_ASSERT_THROW(trySysYear(year(int64_t(year::min()) - 1)), expected);

  VELOX_ASSERT_THROW(
      tryLocalYear(year(int64_t(year::max()) + 1)),
      "Timepoint is outside of supported year range");
  VELOX_ASSERT_THROW(tryLocalYear(year(int64_t(year::min()) - 1)), expected);

  // This time point triggers an assertion failure in external/date. Make sure
  // we catch and throw before getting to that point.
  VELOX_ASSERT_THROW(
      tz->to_sys(seconds{std::numeric_limits<int64_t>::max()}),
      "Timepoint is outside of supported timestamp seconds since epoch range:");
}

TEST(TimeZoneMapTest, correctNonexistentTime) {
  using namespace date;

  const auto* tz = locateZone("America/Los_Angeles");
  EXPECT_NE(tz, nullptr);

  // 2021-03-14 02:30 doesn't exist in Los Angeles: clocks go from 02:00 to
  // 03:00. It moves to 03:30. A time that exists is returned as is.
  const auto gapStart =
      seconds(sys_days{year(2021) / 3 / 14}.time_since_epoch());
  EXPECT_EQ(
      gapStart + hours(3) + minutes(30),
      tz->correct_nonexistent_time(gapStart + hours(2) + minutes(30)));
  EXPECT_EQ(
      gapStart + hours(4), tz->correct_nonexistent_time(gapStart + hours(4)));

  // Time points just outside the supported range throw.
  VELOX_ASSERT_THROW(
      tz->correct_nonexistent_time(
          seconds{std::numeric_limits<int64_t>::max() / 1000 + 1}),
      "Timepoint is outside of supported timestamp seconds since epoch range:");
  VELOX_ASSERT_THROW(
      tz->correct_nonexistent_time(
          seconds{std::numeric_limits<int64_t>::min() / 1000 - 1}),
      "Timepoint is outside of supported timestamp seconds since epoch range:");

  // Time points past year INT32_MAX, in both directions, throw too.
  const seconds pastMaxYear{
      int64_t{std::numeric_limits<int32_t>::max()} * 366 * 86400};
  VELOX_ASSERT_THROW(
      tz->correct_nonexistent_time(pastMaxYear),
      "Timepoint is outside of supported timestamp seconds since epoch range:");
  VELOX_ASSERT_THROW(
      tz->correct_nonexistent_time(-pastMaxYear),
      "Timepoint is outside of supported timestamp seconds since epoch range:");
}

TEST(TimeZoneMapTest, getTimeZoneName) {
  EXPECT_EQ("America/Los_Angeles", getTimeZoneName(1825));
  EXPECT_EQ("Europe/Moscow", getTimeZoneName(2079));
  EXPECT_EQ("Pacific/Kanton", getTimeZoneName(2231));
  EXPECT_EQ("Europe/Kyiv", getTimeZoneName(2232));
  EXPECT_EQ("America/Ciudad_Juarez", getTimeZoneName(2233));
  EXPECT_EQ("-00:01", getTimeZoneName(840));
  EXPECT_EQ("UTC", getTimeZoneName(0));
}

TEST(TimeZoneMapTest, getTimeZoneID) {
  EXPECT_EQ(1825, getTimeZoneID("America/Los_Angeles"));
  EXPECT_EQ(2079, getTimeZoneID("Europe/Moscow"));
  EXPECT_EQ(2231, getTimeZoneID("Pacific/Kanton"));
  EXPECT_EQ(2232, getTimeZoneID("Europe/Kyiv"));
  EXPECT_EQ(2233, getTimeZoneID("America/Ciudad_Juarez"));
  EXPECT_EQ(0, getTimeZoneID("UTC"));
  EXPECT_EQ(0, getTimeZoneID("GMT"));
  EXPECT_EQ(0, getTimeZoneID("Z"));
  EXPECT_EQ(0, getTimeZoneID("z"));
  EXPECT_EQ(0, getTimeZoneID("greenwich"));
  EXPECT_EQ(0, getTimeZoneID("ETC/GMT"));
  EXPECT_EQ(0, getTimeZoneID("ETC/GMT0"));
  EXPECT_EQ(0, getTimeZoneID("ETC/UCT"));
  EXPECT_EQ(0, getTimeZoneID("ETC/universal"));
  EXPECT_EQ(0, getTimeZoneID("etc/zulu"));
  EXPECT_EQ(0, getTimeZoneID("UTC+0"));
  EXPECT_EQ(0, getTimeZoneID("UTC-0"));
  EXPECT_EQ(0, getTimeZoneID("GMT+0"));
  EXPECT_EQ(0, getTimeZoneID("GMT-0"));
  EXPECT_EQ(0, getTimeZoneID("UT+0"));
  EXPECT_EQ(0, getTimeZoneID("UT-0"));
  EXPECT_EQ(900, getTimeZoneID("UTC+1"));
  EXPECT_EQ(721, getTimeZoneID("UTC-2"));
  EXPECT_EQ(1440, getTimeZoneID("UTC+10"));
  EXPECT_EQ(1020, getTimeZoneID("GMT+3"));
  EXPECT_EQ(601, getTimeZoneID("GMT-4"));
  EXPECT_EQ(241, getTimeZoneID("GMT-10"));
  EXPECT_EQ(1140, getTimeZoneID("UT+5"));
  EXPECT_EQ(481, getTimeZoneID("UT-6"));
  EXPECT_EQ(1500, getTimeZoneID("UT+11"));

  // (+/-)XX:MM format.
  EXPECT_EQ(840, getTimeZoneID("-00:01"));
  EXPECT_EQ(0, getTimeZoneID("+00:00"));
  EXPECT_EQ(0, getTimeZoneID("-00:00"));
  EXPECT_EQ(454, getTimeZoneID("-06:27"));
  EXPECT_EQ(541, getTimeZoneID("-05:00"));
  EXPECT_EQ(1140, getTimeZoneID("+05:00"));

  // Incomplete time zone offsets.
  EXPECT_EQ(1140, getTimeZoneID("+05"));
  EXPECT_EQ(1140, getTimeZoneID("+0500"));
  EXPECT_EQ(1150, getTimeZoneID("+0510"));
  EXPECT_EQ(181, getTimeZoneID("-1100"));
  EXPECT_EQ(181, getTimeZoneID("-11"));
  EXPECT_EQ(0, getTimeZoneID("+0000"));

  EXPECT_EQ(0, getTimeZoneID("etc/GMT+0"));
  EXPECT_EQ(0, getTimeZoneID("etc/GMT-0"));
  EXPECT_EQ(1020, getTimeZoneID("etc/GMT-3"));
  EXPECT_EQ(301, getTimeZoneID("etc/GMT+9"));
  EXPECT_EQ(1680, getTimeZoneID("etc/GMT-14"));
  EXPECT_EQ(0, getTimeZoneID("etc/UTC+0"));
  EXPECT_EQ(0, getTimeZoneID("etc/UTC-0"));
  EXPECT_EQ(661, getTimeZoneID("etc/UTC-3"));
  EXPECT_EQ(1380, getTimeZoneID("etc/UTC+9"));
  EXPECT_EQ(1, getTimeZoneID("etc/UTC-14"));
  EXPECT_EQ(0, getTimeZoneID("etc/UT+0"));
  EXPECT_EQ(0, getTimeZoneID("etc/UT-0"));
  EXPECT_EQ(301, getTimeZoneID("etc/UT-9"));
  EXPECT_EQ(1020, getTimeZoneID("etc/UT+3"));
  EXPECT_EQ(1680, getTimeZoneID("etc/UT+14"));

  // Case insensitive.
  EXPECT_EQ(0, getTimeZoneID("utc"));
  EXPECT_EQ(1825, getTimeZoneID("america/los_angeles"));
  EXPECT_EQ(1825, getTimeZoneID("aMERICa/los_angeles"));
}

TEST(TimeZoneMapTest, getTimeZoneIDFromOffset) {
  auto nameFromOffset = [&](int32_t offset) {
    return getTimeZoneName(getTimeZoneID(offset));
  };

  // "+00:00" is an alias to UTC.
  EXPECT_EQ("UTC", nameFromOffset(0));
  EXPECT_EQ("+05:30", nameFromOffset(5 * 60 + 30));
  EXPECT_EQ("-08:00", nameFromOffset(-8 * 60));
  EXPECT_EQ("+02:17", nameFromOffset(2 * 60 + 17));

  VELOX_ASSERT_THROW(getTimeZoneID(15'000), "Invalid timezone offset");
  VELOX_ASSERT_THROW(getTimeZoneID(-15'000), "Invalid timezone offset");
}

TEST(TimeZoneMapTest, offset) {
  // Test offset-based timezones - should return the offset value.
  {
    const auto* tz = locateZone("+05:30");
    ASSERT_NE(tz, nullptr);
    auto offset = tz->offset();
    ASSERT_TRUE(offset.has_value());
    EXPECT_EQ(offset->count(), 330); // 5*60 + 30 = 330 minutes
  }

  {
    const auto* tz = locateZone("-08:00");
    ASSERT_NE(tz, nullptr);
    auto offset = tz->offset();
    ASSERT_TRUE(offset.has_value());
    EXPECT_EQ(offset->count(), -480); // -8*60 = -480 minutes
  }

  {
    const auto* tz = locateZone("+00:01");
    ASSERT_NE(tz, nullptr);
    auto offset = tz->offset();
    ASSERT_TRUE(offset.has_value());
    EXPECT_EQ(offset->count(), 1); // 1 minute
  }

  // Test named timezones - should return std::nullopt.
  // Note: UTC is a named timezone with tzdb::time_zone pointer, not
  // offset-based
  {
    const auto* tz = locateZone("UTC");
    ASSERT_NE(tz, nullptr);
    auto offset = tz->offset();
    EXPECT_FALSE(offset.has_value());
  }

  {
    const auto* tz = locateZone("America/Los_Angeles");
    ASSERT_NE(tz, nullptr);
    auto offset = tz->offset();
    EXPECT_FALSE(offset.has_value());
  }

  {
    const auto* tz = locateZone("Europe/London");
    ASSERT_NE(tz, nullptr);
    auto offset = tz->offset();
    EXPECT_FALSE(offset.has_value());
  }
}

TEST(TimeZoneMapTest, invalid) {
  VELOX_ASSERT_THROW(getTimeZoneName(99999999), "Unable to resolve timeZoneID");
  VELOX_ASSERT_THROW(getTimeZoneID("This is a test"), "Unknown time zone");

  VELOX_ASSERT_THROW(getTimeZoneID("ETC/05:00"), "Unknown time zone");
  VELOX_ASSERT_THROW(getTimeZoneID("ETC+05:00"), "Unknown time zone");

  VELOX_ASSERT_THROW(getTimeZoneID("etc/GMT-15"), "Unknown time zone");
  VELOX_ASSERT_THROW(getTimeZoneID("etc/GMT+ab"), "Unknown time zone");
  VELOX_ASSERT_THROW(getTimeZoneID("etc/GMT+300"), "Unknown time zone");
}

TEST(TimeZoneMapTest, outOfRangeID) {
  // The database is a vector sized to the highest generated id plus one, so
  // the id just past it indexes one past the end of the vector. Taken from the
  // generated table, not from getTimeZoneIDs(): when the local tzdata lacks the
  // last zone, that list ends at an earlier id and the probe would hit a hole
  // the old guard already rejected.
  const auto pastTheEnd =
      static_cast<int16_t>(getTimeZoneEntries().back().first + 1);
  for (const int16_t timeZoneID :
       {pastTheEnd,
        std::numeric_limits<int16_t>::max(),
        int16_t{-1},
        std::numeric_limits<int16_t>::min()}) {
    SCOPED_TRACE(timeZoneID);
    EXPECT_EQ(nullptr, locateZone(timeZoneID, false));
    VELOX_ASSERT_THROW(
        locateZone(timeZoneID, true), "Unable to resolve timeZoneID");
    VELOX_ASSERT_THROW(
        getTimeZoneName(timeZoneID), "Unable to resolve timeZoneID");
  }

  // An id that only fits in int64_t must not wrap into a valid int16_t id,
  // from either side of the int16_t range.
  const int64_t losAngeles = getTimeZoneID("America/Los_Angeles");
  for (const int64_t wrapped :
       {(int64_t{1} << 16) + losAngeles,
        -(int64_t{1} << 16) + losAngeles,
        std::numeric_limits<int64_t>::max(),
        std::numeric_limits<int64_t>::min()}) {
    SCOPED_TRACE(wrapped);
    VELOX_ASSERT_THROW(
        getTimeZoneName(wrapped), "Unable to resolve timeZoneID");
  }
}

TEST(TimeZoneMapTest, getShortName) {
  auto toShortName = [&](std::string_view name, size_t ts) {
    const auto* tz = locateZone(name);
    EXPECT_NE(tz, nullptr);
    return tz->getShortName(milliseconds{ts});
  };

  // Test an offset that maps to an actual time zone.
  EXPECT_EQ("UTC", toShortName("+00:00", 0));

  // Test offsets that do not map to named time zones.
  EXPECT_EQ("+00:01", toShortName("+00:01", 0));
  EXPECT_EQ("-00:01", toShortName("-00:01", 0));
  EXPECT_EQ("+01:00", toShortName("+01:00", 0));
  EXPECT_EQ("-01:01", toShortName("-01:01", 0));

  // In "2024-07-25", America/Los_Angeles was in daylight savings time (UTC-07).
  size_t ts = 1721890800000;
  EXPECT_EQ("PDT", toShortName("America/Los_Angeles", ts));

  // In "2024-01-01", it was not (UTC-08).
  ts = 1704096000000;
  EXPECT_EQ("PST", toShortName("America/Los_Angeles", ts));

  // Older versions of the generated names table were missing Europe/Kyiv, so
  // this threw instead of returning a name.
  EXPECT_EQ("EET", toShortName("Europe/Kyiv", ts));
  ts = 1721890800000;
  EXPECT_EQ("EEST", toShortName("Europe/Kyiv", ts));
}

TEST(TimeZoneMapTest, getLongName) {
  auto toLongName = [&](std::string_view name, size_t ts) {
    const auto* tz = locateZone(name);
    EXPECT_NE(tz, nullptr);
    return tz->getLongName(milliseconds{ts});
  };

  // Test an offset that maps to an actual time zone.
  EXPECT_EQ("Coordinated Universal Time", toLongName("+00:00", 0));

  // Test offsets that do not map to named time zones.
  EXPECT_EQ("+00:01", toLongName("+00:01", 0));
  EXPECT_EQ("-00:01", toLongName("-00:01", 0));
  EXPECT_EQ("+01:00", toLongName("+01:00", 0));
  EXPECT_EQ("-01:01", toLongName("-01:01", 0));

  // In "2024-07-25", America/Los_Angeles was in daylight savings time (UTC-07).
  size_t ts = 1721890800000;
  EXPECT_EQ("Pacific Daylight Time", toLongName("America/Los_Angeles", ts));

  // In "2024-01-01", it was not (UTC-08).
  ts = 1704096000000;
  EXPECT_EQ("Pacific Standard Time", toLongName("America/Los_Angeles", ts));

  // Older versions of the generated names table were missing Europe/Kyiv, so
  // this threw instead of returning a name.
  EXPECT_EQ("Eastern European Standard Time", toLongName("Europe/Kyiv", ts));
}

TEST(TimeZoneMapTest, namesAvailableForEveryZone) {
  // TimeZoneNames.cpp and TimeZoneDatabase.cpp are generated from independent
  // sources - a JDK's DateFormatSymbols and Presto's zone-index.properties -
  // so they can drift apart. A zone present only in the latter makes
  // getShortName()/getLongName() throw at runtime.
  for (const int16_t timeZoneID : getTimeZoneIDs()) {
    const auto* timeZone = locateZone(timeZoneID, false);

    // Not every ID resolves; zones absent from the local tzdata are skipped
    // while the database is built.
    if (timeZone == nullptr) {
      continue;
    }

    SCOPED_TRACE(timeZone->name());
    EXPECT_NO_THROW(
        timeZone->getShortName(milliseconds{0}, TimeZone::TChoose::kEarliest));
    EXPECT_NO_THROW(
        timeZone->getLongName(milliseconds{0}, TimeZone::TChoose::kEarliest));
  }
}

} // namespace
} // namespace facebook::velox::tz
