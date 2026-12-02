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

#include <exception>
#include <string>
#include <string_view>

namespace facebook::velox::ucx_exchange {

/// Returns the message of 'exception' for a query's error or a log line: for a
/// VeloxException, message(), without the context and stack trace that what()
/// adds; for another std::exception, what(); otherwise "unknown exception".
/// 'exception' must not be null.
std::string exceptionMessage(const std::exception_ptr& exception);

/// Ends the worker process with LOG(FATAL), with 'what', the message of
/// 'exception' and, unless it is empty, 'failure'. For an exception that
/// leaves a channel, a task or the Communicator loop neither failed nor
/// finished, so that its queries would hang.
[[noreturn]] void endWorker(
    std::string_view what,
    const std::exception_ptr& exception,
    std::string_view failure);

} // namespace facebook::velox::ucx_exchange
