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

#include <string>
#include <string_view>

#include "velox/common/base/Exceptions.h"
#include "velox/common/base/Status.h"
#include "velox/functions/sparksql/SparkErrorCodes.h"

/// Macros for Spark functions to report an error that Spark raises with an
/// error condition from error-conditions.json, e.g. DIVIDE_BY_ZERO. They work
/// like the VELOX_USER_RETURN* macros in Status.h and also attach the condition
/// to the returned Status as the error code "SPARK:<condition>". The code stays
/// on the error when it is thrown, so engines such as Gluten can raise the
/// matching Spark exception without parsing the message.
///
/// Use them instead of VELOX_USER_RETURN* when Spark raises the error with a
/// condition, and document the code in the function's entry in
/// velox/docs/functions/spark. Other user errors keep using VELOX_USER_RETURN*.
///
/// To add a code, add a constant k<Condition> with the value
/// "SPARK:<CONDITION>" to SparkErrorCodes.h. The macros take the constant's
/// name. For example, CheckedDivideFunction reports DIVIDE_BY_ZERO with:
///
///   SPARK_USER_RETURN_EQ(kDivideByZero, b, 0, "division by zero");
///
/// To check another comparison, add a macro in the same way as
/// SPARK_USER_RETURN_EQ.

namespace facebook::velox::functions::sparksql::detail {

/// Builds the user error Status returned by the SPARK_USER_RETURN* macros.
/// Without a message (error details are skipped, e.g. under TRY), no code is
/// attached to keep TRY cheap.
struct SparkUserError {
  std::string_view errorCode;

  Status operator()() const {
    return Status::UserError();
  }

  Status operator()(std::string message) const {
    return Status::UserError(std::move(message))
        .withErrorCode(std::string(errorCode));
  }
};

} // namespace facebook::velox::functions::sparksql::detail

#define _SPARK_USER_ERROR(errorCode)                                    \
  ::facebook::velox::functions::sparksql::detail::SparkUserError {      \
    ::facebook::velox::functions::sparksql::spark_error_code::errorCode \
  }

/// Same as VELOX_USER_RETURN_EQ(e1, e2, ...), but sets the error code
/// 'errorCode', the name of a constant in SparkErrorCodes.h.
#define SPARK_USER_RETURN_EQ(errorCode, e1, e2, ...) \
  _VELOX_RETURN_OP_HELPER(                           \
      _SPARK_USER_ERROR(errorCode), e1, e2, ==, ##__VA_ARGS__)
