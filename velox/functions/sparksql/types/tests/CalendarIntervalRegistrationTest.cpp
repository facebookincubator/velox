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

#include "velox/functions/sparksql/types/CalendarInterval.h"
#include "velox/functions/sparksql/types/CalendarIntervalRegistration.h"

namespace facebook::velox {
namespace {

TEST(CalendarIntervalRegistrationTest, explicitRegistration) {
  EXPECT_FALSE(customTypeExists("INTERVAL"));
  registerCalendarIntervalType();
  EXPECT_EQ(getCustomType("INTERVAL", {}), CALENDAR_INTERVAL());
  EXPECT_NE(getCustomTypeCastOperator("INTERVAL"), nullptr);

  registerCalendarIntervalType();
  EXPECT_EQ(getCustomType("INTERVAL", {}), CALENDAR_INTERVAL());
  EXPECT_NE(getCustomTypeCastOperator("INTERVAL"), nullptr);
}

} // namespace
} // namespace facebook::velox
