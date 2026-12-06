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

#include <glog/logging.h>

#include "velox/common/base/VeloxException.h"

namespace facebook::velox::ucx_exchange {

std::string exceptionMessage(const std::exception_ptr& exception) {
  try {
    std::rethrow_exception(exception);
  } catch (const VeloxException& e) {
    return e.message();
  } catch (const std::exception& e) {
    return e.what();
  } catch (...) {
    return "unknown exception";
  }
}

[[noreturn]] void endWorker(
    std::string_view what,
    const std::exception_ptr& exception,
    std::string_view failure) {
  if (failure.empty()) {
    LOG(FATAL) << what << ": " << exceptionMessage(exception);
  } else {
    LOG(FATAL) << what << ": " << exceptionMessage(exception)
               << ". Its failure: " << failure;
  }
}

} // namespace facebook::velox::ucx_exchange
