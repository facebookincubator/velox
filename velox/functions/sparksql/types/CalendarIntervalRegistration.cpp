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

#include <mutex>

#include "velox/expression/CastExpr.h"
#include "velox/type/CastRegistry.h"

namespace facebook::velox {
namespace {

class CalendarIntervalCastOperator final : public exec::CastOperator {
 public:
  void castTo(
      const BaseVector& input,
      exec::EvalCtx& /*context*/,
      const SelectivityVector& /*rows*/,
      const TypePtr& /*resultType*/,
      VectorPtr& /*result*/) const override {
    VELOX_UNSUPPORTED(
        "Cast from {} to INTERVAL is not supported", input.type()->toString());
  }

  void castFrom(
      const BaseVector& input,
      exec::EvalCtx& context,
      const SelectivityVector& rows,
      const TypePtr& resultType,
      VectorPtr& result) const override {
    VELOX_USER_CHECK(
        resultType->isVarchar(),
        "Cast from INTERVAL to {} is not supported",
        resultType->toString());
    context.ensureWritable(rows, resultType, result);
    auto* output = result->asFlatVector<StringView>();
    const auto* intervals = input.as<SimpleVector<int128_t>>();
    context.applyToSelectedNoThrow(rows, [&](auto row) {
      const auto text =
          CalendarInterval::unpack(intervals->valueAt(row)).toString();
      output->set(row, StringView(text));
    });
  }
};

class CalendarIntervalTypeFactory final : public CustomTypeFactory {
 public:
  TypePtr getType(const std::vector<TypeParameter>& parameters) const override {
    VELOX_CHECK(parameters.empty());
    return CALENDAR_INTERVAL();
  }

  exec::CastOperatorPtr getCastOperator() const override {
    static const auto kCast = std::make_shared<CalendarIntervalCastOperator>();
    return kCast;
  }

  AbstractInputGeneratorPtr getInputGenerator(
      const InputGeneratorConfig& /*config*/) const override {
    return nullptr;
  }
};

} // namespace

void registerCalendarIntervalType() {
  static std::mutex mutex;
  const std::lock_guard<std::mutex> lock(mutex);
  if (!registerCustomType(
          "INTERVAL", std::make_unique<const CalendarIntervalTypeFactory>())) {
    VELOX_USER_CHECK(
        getCustomType("INTERVAL", {}) == CALENDAR_INTERVAL() &&
            std::dynamic_pointer_cast<const CalendarIntervalCastOperator>(
                getCustomTypeCastOperator("INTERVAL")) != nullptr,
        "INTERVAL is already registered by a different custom type factory");
  }
  registerCastRules({
      {.fromType = "INTERVAL", .toType = "VARCHAR"},
  });
}

} // namespace facebook::velox
