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

#include <fmt/format.h>
#include <cstdlib>

namespace facebook::velox {

namespace {
constexpr int64_t kMicrosPerSecond = 1'000'000L;
constexpr int64_t kMicrosPerMinute = 60 * kMicrosPerSecond;
constexpr int64_t kMicrosPerHour = 60 * kMicrosPerMinute;
} // namespace

std::string CalendarInterval::toString() const {
  char buffer[kMaxStringSize];
  return std::string(buffer, toString(buffer));
}

int32_t CalendarInterval::toString(char* buffer) const {
  if (months == 0 && days == 0 && microseconds == 0) {
    return fmt::format_to(buffer, "0 seconds") - buffer;
  }

  auto* end = buffer;
  auto append = [&](int64_t value, const char* unit) {
    if (value != 0) {
      end = fmt::format_to(end, "{} {} ", value, unit);
    }
  };

  append(months / 12, "years");
  append(months % 12, "months");
  append(days, "days");

  int64_t remaining = microseconds;
  append(remaining / kMicrosPerHour, "hours");
  remaining %= kMicrosPerHour;
  append(remaining / kMicrosPerMinute, "minutes");
  remaining %= kMicrosPerMinute;

  if (remaining != 0) {
    const auto fraction = std::abs(remaining % kMicrosPerSecond);
    if (fraction == 0) {
      append(remaining / kMicrosPerSecond, "seconds");
    } else {
      end = fmt::format_to(
          end,
          "{}{}.{:06}",
          remaining < 0 ? "-" : "",
          std::abs(remaining / kMicrosPerSecond),
          fraction);
      while (*(end - 1) == '0') {
        --end;
      }
      end = fmt::format_to(end, " seconds ");
    }
  }

  return end - buffer - 1;
}

} // namespace facebook::velox
