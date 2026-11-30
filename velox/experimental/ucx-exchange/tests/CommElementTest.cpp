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

#include "velox/experimental/ucx-exchange/CommElement.h"

#include <folly/ScopeGuard.h>
#include <gtest/gtest.h>
#include <ucxx/api.h>

#include <array>
#include <atomic>
#include <chrono>
#include <future>
#include <thread>

#include "velox/experimental/ucx-exchange/Communicator.h"

namespace facebook::velox::ucx_exchange {
namespace {

constexpr auto kTimeout = std::chrono::seconds(10);

// Never strand the shared communicator when an assertion fails.
class DispatchGate {
 public:
  DispatchGate() : future_(promise_.get_future().share()) {}

  ~DispatchGate() {
    release();
  }

  void release() {
    if (!released_) {
      released_ = true;
      promise_.set_value();
    }
  }

  std::shared_future<void> future() const {
    return future_;
  }

 private:
  std::promise<void> promise_;
  std::shared_future<void> future_;
  bool released_{false};
};

struct EventObservations {
  std::promise<std::thread::id> started;
  std::promise<void> destroyed;
  std::atomic<bool> gateTimedOut{false};
};

class EventElement : public CommElement,
                     public std::enable_shared_from_this<EventElement> {
 public:
  EventElement(
      std::shared_ptr<Communicator> communicator,
      std::shared_ptr<EventObservations> observations,
      std::shared_future<void> gate = {})
      : CommElement(std::move(communicator)),
        observations_(std::move(observations)),
        gate_(std::move(gate)) {}

  ~EventElement() override {
    observations_->destroyed.set_value();
  }

  bool post(StateEvent event) {
    return enqueueStateEvent(shared_from_this(), std::move(event));
  }

  void process() override {
    if (++dispatches_ == 1) {
      observations_->started.set_value(std::this_thread::get_id());
      if (gate_.valid()) {
        observations_->gateTimedOut =
            gate_.wait_for(kTimeout) != std::future_status::ready;
      }
    }
    drainStateEvents();
  }

  void close() override {}

  // Accessed only by events on the communicator thread.
  size_t dispatches() const {
    return dispatches_;
  }

 private:
  std::shared_ptr<EventObservations> observations_;
  std::shared_future<void> gate_;
  size_t dispatches_{0};
};

TEST(CommElementTest, eventsRunOnCommunicatorThreadInSeparateSnapshots) {
  auto communicator = Communicator::getInstance();
  DispatchGate gate;
  auto observations = std::make_shared<EventObservations>();
  auto started = observations->started.get_future();
  auto destroyed = observations->destroyed.get_future();
  auto element =
      std::make_shared<EventElement>(communicator, observations, gate.future());
  communicator->registerCommElement(element);
  SCOPE_EXIT {
    gate.release();
    if (element) {
      communicator->unregister(element);
    }
  };
  ASSERT_EQ(started.wait_for(kTimeout), std::future_status::ready);
  const auto communicatorThread = started.get();
  EXPECT_NE(communicatorThread, std::this_thread::get_id());

  struct Result {
    std::thread::id firstThread;
    std::thread::id secondThread;
    size_t firstDispatch{0};
    size_t secondDispatch{0};
    bool secondQueued{false};
    std::promise<void> finished;
  };
  auto result = std::make_shared<Result>();
  auto finished = result->finished.get_future();
  auto* rawElement = element.get();
  ASSERT_TRUE(element->post([rawElement, result] {
    result->firstThread = std::this_thread::get_id();
    result->firstDispatch = rawElement->dispatches();
    result->secondQueued = rawElement->post([rawElement, result] {
      result->secondThread = std::this_thread::get_id();
      result->secondDispatch = rawElement->dispatches();
      result->finished.set_value();
    });
    if (!result->secondQueued) {
      result->finished.set_value();
    }
  }));
  // The communicator is gated: an inline callback would finish here.
  EXPECT_EQ(
      finished.wait_for(std::chrono::seconds(0)), std::future_status::timeout);
  gate.release();
  ASSERT_EQ(finished.wait_for(kTimeout), std::future_status::ready);
  EXPECT_FALSE(observations->gateTimedOut);
  EXPECT_TRUE(result->secondQueued);
  EXPECT_EQ(result->firstThread, communicatorThread);
  EXPECT_EQ(result->secondThread, communicatorThread);
  EXPECT_GT(result->secondDispatch, result->firstDispatch);

  communicator->unregister(element);
  element.reset();
  EXPECT_EQ(destroyed.wait_for(kTimeout), std::future_status::ready);
}

TEST(CommElementTest, abandonedEventDoesNotKeepElementAlive) {
  auto communicator = Communicator::getInstance();
  DispatchGate gate;
  auto blockerObservations = std::make_shared<EventObservations>();
  auto blocked = blockerObservations->started.get_future();
  auto blocker = std::make_shared<EventElement>(
      communicator, blockerObservations, gate.future());
  communicator->registerCommElement(blocker);
  SCOPE_EXIT {
    gate.release();
    communicator->unregister(blocker);
  };
  ASSERT_EQ(blocked.wait_for(kTimeout), std::future_status::ready);

  auto observations = std::make_shared<EventObservations>();
  auto destroyed = observations->destroyed.get_future();
  auto element = std::make_shared<EventElement>(communicator, observations);
  auto called = std::make_shared<std::atomic<bool>>(false);
  SCOPE_EXIT {
    if (element) {
      communicator->unregister(element);
    }
  };
  // post() alone supplies the queued owner. Registering would independently
  // enqueue a second copy, which one unregister() need not remove.
  ASSERT_TRUE(element->post([called] { *called = true; }));
  // Remove the queued owner before the event can be drained. The event
  // queue itself must not own the element through the handoff's self argument.
  communicator->unregister(element);
  element.reset();
  EXPECT_EQ(destroyed.wait_for(kTimeout), std::future_status::ready);
  EXPECT_FALSE(*called);
  EXPECT_FALSE(blockerObservations->gateTimedOut);
}

bool progressUntilComplete(
    const std::shared_ptr<ucxx::Worker>& worker,
    const std::shared_ptr<ucxx::Request>& request) {
  const auto deadline = std::chrono::steady_clock::now() + kTimeout;
  while (!request->isCompleted() &&
         std::chrono::steady_clock::now() < deadline) {
    worker->progress();
    std::this_thread::yield();
  }
  return request->isCompleted();
}

struct DestructionSignal {
  explicit DestructionSignal(std::shared_ptr<std::promise<void>> promise)
      : promise(std::move(promise)) {}

  ~DestructionSignal() {
    promise->set_value();
  }

  std::shared_ptr<std::promise<void>> promise;
};

// A completed request queued after the tested request supplies a cleanup
// barrier without sleeps or assumptions about how many work items are queued.
bool awaitDeferredCleanup(
    const std::shared_ptr<Communicator>& communicator,
    const std::shared_ptr<ucxx::Worker>& worker) {
  auto destroyed = std::make_shared<std::promise<void>>();
  auto future = destroyed->get_future();
  auto marker =
      worker->flushBuilder()
          .callbackData(std::make_shared<DestructionSignal>(destroyed))
          .build();
  if (!progressUntilComplete(worker, marker)) {
    marker->cancel();
    return false;
  }
  communicator->deferRequestCleanup(std::move(marker));
  return future.wait_for(kTimeout) == std::future_status::ready;
}

TEST(
    CommElementTest,
    deferredRequestSurvivesUntilRealUcxxCancellationCompletes) {
  auto communicator = Communicator::getInstance();
  // A separate worker lets this test control completion independently of the
  // communicator's cleanup loop. No peer exists to satisfy the receive.
  auto context = ucxx::contextBuilder(UCP_FEATURE_TAG)
                     .configMap({{"TLS", "self"}})
                     .build();
  auto worker = context->workerBuilder().build();
  auto buffer = std::make_shared<std::array<char, 8>>();
  std::weak_ptr<std::array<char, 8>> weakBuffer = buffer;
  auto status = std::make_shared<std::promise<ucs_status_t>>();
  auto completed = status->get_future();
  auto request =
      worker
          ->tagRecvBuilder(
              buffer->data(), buffer->size(), ucxx::Tag{1}, ucxx::TagMaskFull)
          .callbackData(buffer)
          .callbackFunction(
              [status](ucs_status_t result, std::shared_ptr<void>) {
                status->set_value(result);
              })
          .build();
  SCOPE_EXIT {
    if (request && !request->isCompleted()) {
      request->cancel();
      EXPECT_TRUE(progressUntilComplete(worker, request));
    }
  };
  ASSERT_EQ(request->getStatus(), UCS_INPROGRESS);
  // UCXX also tracks incomplete requests. Merely checking that a weak_ptr
  // survives would not prove that Communicator retained its own reference.
  const auto originalOwners = request.use_count();
  communicator->deferRequestCleanup(request);
  ASSERT_TRUE(awaitDeferredCleanup(communicator, worker));
  EXPECT_EQ(request->getStatus(), UCS_INPROGRESS);
  EXPECT_EQ(request.use_count(), originalOwners + 1);
  buffer.reset();
  EXPECT_FALSE(weakBuffer.expired());

  request->cancel();
  ASSERT_TRUE(progressUntilComplete(worker, request));
  ASSERT_EQ(completed.wait_for(kTimeout), std::future_status::ready);
  EXPECT_EQ(completed.get(), UCS_ERR_CANCELED);
  std::weak_ptr<ucxx::Request> weakRequest = request;
  request.reset();
  ASSERT_TRUE(awaitDeferredCleanup(communicator, worker));
  EXPECT_TRUE(weakRequest.expired());
  EXPECT_TRUE(weakBuffer.expired());
}

} // namespace
} // namespace facebook::velox::ucx_exchange
