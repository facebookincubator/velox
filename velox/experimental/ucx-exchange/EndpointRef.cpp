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
#include "velox/experimental/ucx-exchange/EndpointRef.h"
#include <fmt/format.h>
#include <glog/logging.h>
#include "velox/common/base/Exceptions.h"
#include "velox/common/testutil/TestValue.h"
#include "velox/experimental/ucx-exchange/Communicator.h"
#include "velox/experimental/ucx-exchange/ExceptionMessage.h"

namespace facebook::velox::ucx_exchange {

/* static */
void EndpointRef::onClose(ucs_status_t status, std::shared_ptr<void> arg) {
  // NOTE: This callback is called from within the UCX progress thread.
  // We must NOT call any blocking operations, progress functions, or
  // iterate communicators_ here. All work is deferred to the main
  // Communicator loop via deferEndpointCleanup().

  std::shared_ptr<EndpointRef> ep = std::static_pointer_cast<EndpointRef>(arg);
  ep->closeStatus_ = status;

  // Defer ALL cleanup to the main progress loop.
  // The main loop will:
  //   1. Close all communicators registered with this endpoint
  //   2. Clean up the endpoint itself (closeBlocking, etc.)
  auto c = Communicator::getInstance();
  c->deferEndpointCleanup(ep);
}

bool EndpointRef::addCommElem(std::shared_ptr<CommElement> commElem) {
  if (!commElem) {
    return false; // nothing to do, no commElem.
  }
  std::lock_guard<std::mutex> lock(commMutex_);
  cleanup();
  auto ret = communicators_.insert(commElem);
  return ret.second;
}

void EndpointRef::removeCommElem(std::shared_ptr<CommElement> commElem) {
  if (!commElem) {
    return;
  }
  std::lock_guard<std::mutex> lock(commMutex_);
  communicators_.erase(commElem);
}

void EndpointRef::closeAndDrainCommunicators() {
  // Swap communicators_ to a local copy under the lock, then iterate
  // the local copy without holding the lock. This prevents:
  // - Data races with concurrent addCommElem/removeCommElem
  // - Re-entrancy: onEndpointClosed() may trigger removeCommElem on
  //   this same EndpointRef, but communicators_ is already empty
  //   so removeCommElem will be a no-op.
  std::set<
      std::weak_ptr<CommElement>,
      std::owner_less<std::weak_ptr<CommElement>>>
      localCopy;
  {
    std::lock_guard<std::mutex> lock(commMutex_);
    localCopy.swap(communicators_);
  }

  // Now iterate the local copy -- no lock held, no contention.
  const auto reason =
      fmt::format("UCX endpoint closed: {}", ucs_status_string(closeStatus_));
  for (auto& weakElem : localCopy) {
    std::shared_ptr<CommElement> spt = weakElem.lock();
    if (spt == nullptr) {
      continue;
    }
    // An element that throws is failed, so that its query fails, and the
    // others still learn that the endpoint closed.
    std::string error;
    try {
      common::testutil::TestValue::adjust(
          "facebook::velox::ucx_exchange::EndpointRef::closeAndDrainCommunicators",
          spt.get());
      spt->onEndpointClosed(reason);
      continue;
    } catch (...) {
      error = exceptionMessage(std::current_exception());
    }
    LOG(ERROR) << "Cannot tell a UCX exchange element that its endpoint "
                  "closed: "
               << error;
    Communicator::failElement(*spt, error);
  }
  // localCopy is destroyed here, releasing all weak_ptrs.
}

bool EndpointRef::operator<(EndpointRef const& other) {
  if (endpoint_ == other.endpoint_) {
    return false; // covers the case where both are nullptr
  }
  if (endpoint_ == nullptr) {
    return true; // nullptr comes before anything else.
  }
  if (other.endpoint_ == nullptr) {
    return false;
  }
  return endpoint_->getHandle() < other.endpoint_->getHandle();
}

void EndpointRef::cleanup() {
  for (auto it = communicators_.begin(); it != communicators_.end();) {
    if (it->expired()) {
      it = communicators_.erase(it);
    } else {
      ++it;
    }
  }
}

} // namespace facebook::velox::ucx_exchange
