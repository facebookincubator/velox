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
#include "velox/functions/sparksql/types/CalendarInterval.h"

#include "velox/vector/arrow/Bridge.h"

namespace facebook::velox {
namespace {

class CalendarIntervalArrowSerde final : public ArrowHugeintSerde {
 public:
  TypePtr type() const override {
    return CALENDAR_INTERVAL();
  }

  std::string_view format() const override {
    return "tin";
  }

  int128_t toArrow(int128_t value) const override {
    auto interval = CalendarInterval::unpack(value);
    int64_t nanos;
    VELOX_USER_CHECK(
        !__builtin_mul_overflow(interval.microseconds, int64_t{1'000}, &nanos),
        "CalendarInterval microseconds overflow Arrow nanoseconds: {}",
        interval.microseconds);
    interval.microseconds = nanos;
    return interval.pack();
  }

  int128_t fromArrow(int128_t value) const override {
    auto interval = CalendarInterval::unpack(value);
    VELOX_USER_CHECK_EQ(
        interval.microseconds % 1'000,
        0,
        "Arrow nanoseconds lose CalendarInterval microsecond precision: {}",
        interval.microseconds);
    interval.microseconds /= 1'000;
    return interval.pack();
  }
};
} // namespace

void registerCalendarIntervalArrow() {
  registerArrowHugeintSerde(
      std::make_shared<const CalendarIntervalArrowSerde>());
}

} // namespace facebook::velox
