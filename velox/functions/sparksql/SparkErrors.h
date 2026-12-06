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
/// Functions that throw instead of returning a Status use SPARK_USER_FAIL in
/// place of VELOX_USER_FAIL. Functions that build the Status themselves attach
/// the code with Status::withErrorCode().
///
/// To add a code, add a constant k<Condition> with the value
/// "SPARK:<CONDITION>" to SparkErrorCodes.h. The macros take the constant's
/// name as their first argument, followed by the arguments of the matching
/// VELOX_USER_RETURN* macro: SPARK_USER_RETURN, SPARK_USER_RETURN_EQ, _NE,
/// _GT, _GE, _LT and _LE. For example, CheckedDivideFunction reports
/// DIVIDE_BY_ZERO with:
///
///   SPARK_USER_RETURN_EQ(kDivideByZero, b, 0, "division by zero");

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

#define _SPARK_USER_RETURN_OP(errorCode, e1, e2, op, ...) \
  _VELOX_RETURN_OP_HELPER(                                \
      _SPARK_USER_ERROR(errorCode), e1, e2, op, ##__VA_ARGS__)

/// Same as VELOX_USER_RETURN*(...), but sets the error code 'errorCode', the
/// name of a constant in SparkErrorCodes.h.
#define SPARK_USER_RETURN(errorCode, expr, ...) \
  _VELOX_RETURN_IMPL(expr, #expr, _SPARK_USER_ERROR(errorCode), ##__VA_ARGS__)
#define SPARK_USER_RETURN_EQ(errorCode, e1, e2, ...) \
  _SPARK_USER_RETURN_OP(errorCode, e1, e2, ==, ##__VA_ARGS__)
#define SPARK_USER_RETURN_NE(errorCode, e1, e2, ...) \
  _SPARK_USER_RETURN_OP(errorCode, e1, e2, !=, ##__VA_ARGS__)
#define SPARK_USER_RETURN_GT(errorCode, e1, e2, ...) \
  _SPARK_USER_RETURN_OP(errorCode, e1, e2, >, ##__VA_ARGS__)
#define SPARK_USER_RETURN_GE(errorCode, e1, e2, ...) \
  _SPARK_USER_RETURN_OP(errorCode, e1, e2, >=, ##__VA_ARGS__)
#define SPARK_USER_RETURN_LT(errorCode, e1, e2, ...) \
  _SPARK_USER_RETURN_OP(errorCode, e1, e2, <, ##__VA_ARGS__)
#define SPARK_USER_RETURN_LE(errorCode, e1, e2, ...) \
  _SPARK_USER_RETURN_OP(errorCode, e1, e2, <=, ##__VA_ARGS__)

/// Same as VELOX_USER_FAIL(...), but sets the error code 'errorCode', the name
/// of a constant in SparkErrorCodes.h.
#define SPARK_USER_FAIL(errorCode, ...)                                   \
  _VELOX_THROW(                                                           \
      ::facebook::velox::VeloxUserError,                                  \
      ::facebook::velox::error_source::kErrorSourceUser.c_str(),          \
      ::facebook::velox::functions::sparksql::spark_error_code::errorCode \
          .data(),                                                        \
      /* isRetriable */ false,                                            \
      ##__VA_ARGS__)
