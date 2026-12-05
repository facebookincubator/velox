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
#include "velox/experimental/ucx-exchange/ExceptionMessage.h"

#include <gtest/gtest.h>

#include <exception>
#include <stdexcept>

#include "velox/common/base/Exceptions.h"

namespace facebook::velox::ucx_exchange {
namespace {

// Returns the exception that 'thrower' throws.
template <typename Thrower>
std::exception_ptr thrown(Thrower thrower) {
  try {
    thrower();
  } catch (...) {
    return std::current_exception();
  }
  return nullptr;
}

TEST(ExceptionMessageTest, veloxExceptionGivesItsMessageOnly) {
  const auto exception = thrown([] { VELOX_FAIL("Injected failure"); });
  EXPECT_EQ(exceptionMessage(exception), "Injected failure");
}

TEST(ExceptionMessageTest, stdExceptionGivesWhat) {
  const auto exception =
      thrown([] { throw std::runtime_error("Injected failure"); });
  EXPECT_EQ(exceptionMessage(exception), "Injected failure");
}

TEST(ExceptionMessageTest, otherExceptionIsUnknown) {
  const auto exception = thrown([] { throw 1; });
  EXPECT_EQ(exceptionMessage(exception), "unknown exception");
}

} // namespace
} // namespace facebook::velox::ucx_exchange
