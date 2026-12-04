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

#include "velox/connectors/common/PartitionValue.h"

#include <functional>
#include <string>
#include <type_traits>

#include <folly/Conv.h>
#include <folly/json/json.h>

#include "velox/common/base/Exceptions.h"
#include "velox/type/Conversions.h"
#include "velox/type/DecimalUtil.h"

namespace facebook::velox::connector {
namespace {

template <TypeKind kind>
Variant fromStringImpl(
    std::string_view value,
    const Type& type,
    PartitionValue::TimestampMode timestampMode,
    PartitionValue::DateMode dateMode) {
  using NativeType = typename TypeTraits<kind>::NativeType;

  if (type.isDate()) {
    const auto days = dateMode == PartitionValue::DateMode::kDaysSinceEpoch
        ? folly::to<int32_t>(value)
        : DATE()->toDays(value);
    return Variant(days);
  }

  if constexpr (
      std::is_same_v<NativeType, int64_t> ||
      std::is_same_v<NativeType, int128_t>) {
    if (type.isDecimal()) {
      NativeType decimalValue{0};
      const auto [precision, scale] = getDecimalPrecisionScale(type);
      const auto status = DecimalUtil::castFromString(
          StringView(value), precision, scale, decimalValue);
      VELOX_USER_CHECK(status.ok(), "{}", status.message());
      return Variant::create<kind>(decimalValue);
    }
  }

  if constexpr (std::is_same_v<NativeType, StringView>) {
    return Variant::create<kind>(std::string(value));
  } else {
    auto converted = util::Converter<kind>::tryCast(value).thenOrThrow(
        std::identity{},
        [&](const Status& status) { VELOX_USER_FAIL("{}", status.message()); });
    if constexpr (kind == TypeKind::TIMESTAMP) {
      if (type.equivalent(*TIMESTAMP()) &&
          timestampMode == PartitionValue::TimestampMode::kLocalTime) {
        converted.toGMT(Timestamp::defaultTimezone());
      }
    }
    return Variant::create<kind>(converted);
  }
}

} // namespace

// static
Variant PartitionValue::fromString(
    std::string_view value,
    const Type& type,
    TimestampMode timestampMode,
    DateMode dateMode) {
  if (type.isArray()) {
    folly::dynamic array;
    try {
      array = folly::parseJson(value);
    } catch (const folly::json::parse_error& error) {
      VELOX_USER_FAIL("Invalid JSON array: {}", error.what());
    }
    VELOX_USER_CHECK(array.isArray(), "Array value must be a JSON array");
    const auto& elementType = *type.asArray().elementType();
    std::vector<Variant> elements;
    elements.reserve(array.size());
    for (const auto& element : array) {
      elements.push_back(
          element.isNull() ? Variant::null(elementType.kind())
                           : fromString(
                                 element.isString() ? element.getString()
                                                    : folly::toJson(element),
                                 elementType,
                                 timestampMode,
                                 dateMode));
    }
    return Variant::array(std::move(elements));
  }
  return VELOX_DYNAMIC_SCALAR_TYPE_DISPATCH(
      fromStringImpl, type.kind(), value, type, timestampMode, dateMode);
}

} // namespace facebook::velox::connector
