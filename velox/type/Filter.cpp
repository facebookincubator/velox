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

#include <algorithm>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <string>

#include "velox/type/Filter.h"

#include "velox/common/EnumDefine.h"

namespace facebook::velox::common {

namespace {
const auto& filterKindNames() {
  static const folly::F14FastMap<FilterKind, std::string_view> kNames = {
      {FilterKind::kAlwaysFalse, "AlwaysFalse"},
      {FilterKind::kAlwaysTrue, "AlwaysTrue"},
      {FilterKind::kIsNull, "IsNull"},
      {FilterKind::kIsNotNull, "IsNotNull"},
      {FilterKind::kBoolValue, "BoolValue"},
      {FilterKind::kBigintRange, "BigintRange"},
      {FilterKind::kNegatedBigintRange, "NegatedBigintRange"},
      {FilterKind::kBigintValuesUsingHashTable, "BigintValuesUsingHashTable"},
      {FilterKind::kBigintValuesUsingBitmask, "BigintValuesUsingBitmask"},
      {FilterKind::kNegatedBigintValuesUsingHashTable,
       "NegatedBigintValuesUsingHashTable"},
      {FilterKind::kNegatedBigintValuesUsingBitmask,
       "NegatedBigintValuesUsingBitmask"},
      {FilterKind::kDoubleRange, "DoubleRange"},
      {FilterKind::kFloatRange, "FloatRange"},
      {FilterKind::kBytesRange, "BytesRange"},
      {FilterKind::kNegatedBytesRange, "NegatedBytesRange"},
      {FilterKind::kBytesValues, "BytesValues"},
      {FilterKind::kNegatedBytesValues, "NegatedBytesValues"},
      {FilterKind::kBigintMultiRange, "BigintMultiRange"},
      {FilterKind::kMultiRange, "MultiRange"},
      {FilterKind::kHugeintRange, "HugeintRange"},
      {FilterKind::kTimestampRange, "TimestampRange"},
      {FilterKind::kHugeintValuesUsingHashTable, "HugeintValuesUsingHashTable"},
      {FilterKind::kBigintValuesUsingBloomFilter,
       "BigintValuesUsingBloomFilter"},
  };
  return kNames;
}
} // namespace

VELOX_DEFINE_ENUM_NAME(FilterKind, filterKindNames);

std::string Filter::toString() const {
  return fmt::format(
      "Filter({}, {}, {})",
      kindName(),
      deterministic_ ? "deterministic" : "nondeterministic",
      nullAllowed_ ? "with nulls" : "no nulls");
}

namespace {

bool deserializeNullAllowed(const folly::dynamic& obj) {
  return obj["nullAllowed"].asBool();
}

std::vector<int64_t> deserializeValues(const folly::dynamic& obj) {
  std::vector<int64_t> values;
  auto valuesArray = obj["values"];
  values.reserve(valuesArray.size());
  for (const auto& v : valuesArray) {
    values.push_back(v.asInt());
  }
  return values;
}

std::vector<int128_t> deserializeHugeintValues(const folly::dynamic& obj) {
  auto lowerValuesArray = obj["lower_values"];
  auto upperValuesArray = obj["upper_values"];
  auto len = lowerValuesArray.size();
  std::vector<int128_t> values(len);

  for (auto i = 0; i < len; i++) {
    values[i] = HugeInt::build(
        upperValuesArray[i].asInt(), lowerValuesArray[i].asInt());
  }
  return values;
}
} // namespace

void Filter::registerSerDe() {
  auto& registry = deserializationRegistryForUniquePtr();

  registry.Register("AlwaysFalse", AlwaysFalse::create);
  registry.Register("AlwaysTrue", AlwaysTrue::create);
  registry.Register("IsNull", IsNull::create);
  registry.Register("IsNotNull", IsNotNull::create);
  registry.Register("BoolValue", BoolValue::create);
  registry.Register("BigintRange", BigintRange::create);
  registry.Register("NegatedBigintRange", NegatedBigintRange::create);
  registry.Register("HugeintRange", HugeintRange::create);
  registry.Register(
      "BigintValuesUsingHashTable", BigintValuesUsingHashTable::create);
  registry.Register(
      "BigintValuesUsingBitmask", BigintValuesUsingBitmask::create);
  registry.Register(
      "BigintValuesUsingBloomFilter", BigintValuesUsingBloomFilter::create);
  registry.Register(
      "NegatedBigintValuesUsingHashTable",
      NegatedBigintValuesUsingHashTable::create);
  registry.Register(
      "NegatedBigintValuesUsingBitmask",
      NegatedBigintValuesUsingBitmask::create);
  registry.Register(
      "HugeintValuesUsingHashTable", HugeintValuesUsingHashTable::create);
  registry.Register("FloatRange", AbstractRange::create);
  registry.Register("DoubleRange", AbstractRange::create);
  registry.Register("BytesRange", BytesRange::create);
  registry.Register("NegatedBytesRange", NegatedBytesRange::create);
  registry.Register("BytesValues", BytesValues::create);
  registry.Register("BigintMultiRange", BigintMultiRange::create);
  registry.Register("NegatedBytesValues", NegatedBytesValues::create);
  registry.Register("MultiRange", MultiRange::create);
  registry.Register("TimestampRange", TimestampRange::create);
}

folly::dynamic Filter::serializeBase() const {
  folly::dynamic obj = folly::dynamic::object;
  obj["name"] = kindName();
  obj["nullAllowed"] = nullAllowed_;
  return obj;
}

folly::dynamic AlwaysFalse::serialize() const {
  return Filter::serializeBase();
}

std::unique_ptr<Filter> AlwaysFalse::create(const folly::dynamic& /*obj*/) {
  return std::make_unique<AlwaysFalse>();
}

folly::dynamic AlwaysTrue::serialize() const {
  return Filter::serializeBase();
}

std::unique_ptr<Filter> AlwaysTrue::create(const folly::dynamic& /*obj*/) {
  return std::make_unique<AlwaysTrue>();
}

folly::dynamic IsNull::serialize() const {
  return Filter::serializeBase();
}

std::unique_ptr<Filter> IsNull::create(const folly::dynamic& /*obj*/) {
  return std::make_unique<IsNull>();
}

folly::dynamic IsNotNull::serialize() const {
  return Filter::serializeBase();
}

std::unique_ptr<Filter> IsNotNull::create(const folly::dynamic& /*obj*/) {
  return std::make_unique<IsNotNull>();
}

folly::dynamic BoolValue::serialize() const {
  auto obj = Filter::serializeBase();
  obj["value"] = value_;
  return obj;
}

std::unique_ptr<Filter> BoolValue::create(const folly::dynamic& obj) {
  auto value = obj["value"].asBool();
  auto nullAllowed = deserializeNullAllowed(obj);
  return std::make_unique<BoolValue>(value, nullAllowed);
}

bool BoolValue::testingEquals(const Filter& other) const {
  if (const auto* otherBoolValue =
          Filter::testingBaseEquals<BoolValue>(other)) {
    return value_ == otherBoolValue->value_;
  }

  return false;
}

folly::dynamic BigintRange::serialize() const {
  auto obj = Filter::serializeBase();
  obj["lower"] = lower_;
  obj["upper"] = upper_;
  return obj;
}

std::unique_ptr<Filter> BigintRange::create(const folly::dynamic& obj) {
  auto lower = obj["lower"].asInt();
  auto upper = obj["upper"].asInt();
  auto nullAllowed = deserializeNullAllowed(obj);
  return std::make_unique<BigintRange>(lower, upper, nullAllowed);
}

bool BigintRange::testingEquals(const Filter& other) const {
  if (const auto* otherRange = Filter::testingBaseEquals<BigintRange>(other)) {
    return (lower_ == otherRange->lower_) && (upper_ == otherRange->upper_);
  }

  return false;
}

folly::dynamic NegatedBigintRange::serialize() const {
  auto obj = Filter::serializeBase();
  obj["lower"] = nonNegated_->lower();
  obj["upper"] = nonNegated_->upper();
  return obj;
}

std::unique_ptr<Filter> NegatedBigintRange::create(const folly::dynamic& obj) {
  auto lower = obj["lower"].asInt();
  auto upper = obj["upper"].asInt();
  auto nullAllowed = deserializeNullAllowed(obj);
  return std::make_unique<NegatedBigintRange>(lower, upper, nullAllowed);
}

bool NegatedBigintRange::testingEquals(const Filter& other) const {
  if (const auto* otherRange =
          Filter::testingBaseEquals<NegatedBigintRange>(other)) {
    return nonNegated_->testingEquals(*(otherRange->nonNegated_));
  }

  return false;
}

folly::dynamic HugeintRange::serialize() const {
  auto obj = Filter::serializeBase();
  obj["lower"] = std::to_string(lower_);
  obj["upper"] = std::to_string(upper_);
  return obj;
}

std::unique_ptr<Filter> HugeintRange::create(const folly::dynamic& obj) {
  auto lower = HugeInt::parse(obj["lower"].asString());
  auto upper = HugeInt::parse(obj["upper"].asString());
  auto nullAllowed = deserializeNullAllowed(obj);
  return std::make_unique<HugeintRange>(lower, upper, nullAllowed);
}

bool HugeintRange::testingEquals(const Filter& other) const {
  if (const auto* otherRange = Filter::testingBaseEquals<HugeintRange>(other)) {
    return lower_ == otherRange->lower_ && upper_ == otherRange->upper_;
  }

  return false;
}

folly::dynamic TimestampRange::serialize() const {
  auto obj = Filter::serializeBase();
  obj["lower"] = lower_.serialize();
  obj["upper"] = upper_.serialize();
  return obj;
}

std::unique_ptr<Filter> TimestampRange::create(const folly::dynamic& obj) {
  auto lower = ISerializable::deserialize<Timestamp>(obj["lower"]);
  auto upper = ISerializable::deserialize<Timestamp>(obj["upper"]);
  auto nullAllowed = deserializeNullAllowed(obj);
  return std::make_unique<TimestampRange>(lower, upper, nullAllowed);
}

bool TimestampRange::testingEquals(const Filter& other) const {
  if (const auto* otherRange =
          Filter::testingBaseEquals<TimestampRange>(other)) {
    return (lower_ == otherRange->lower_) && (upper_ == otherRange->upper_);
  }

  return false;
}

folly::dynamic BigintValuesUsingHashTable::serialize() const {
  auto obj = Filter::serializeBase();
  obj["min"] = min_;
  obj["max"] = max_;

  folly::dynamic values = folly::dynamic::array;
  for (auto v : values_) {
    values.push_back(v);
  }
  obj["values"] = values;

  return obj;
}

std::unique_ptr<Filter> BigintValuesUsingHashTable::create(
    const folly::dynamic& obj) {
  auto nullAllowed = deserializeNullAllowed(obj);
  auto min = obj["min"].asInt();
  auto max = obj["max"].asInt();
  auto values = deserializeValues(obj);

  return std::make_unique<BigintValuesUsingHashTable>(
      min, max, values, nullAllowed);
}

bool BigintValuesUsingHashTable::testingEquals(const Filter& other) const {
  if (const auto* otherBigintValues =
          Filter::testingBaseEquals<BigintValuesUsingHashTable>(other)) {
    bool res = min_ == otherBigintValues->min_ &&
        max_ == otherBigintValues->max_ &&
        values_.size() == otherBigintValues->values_.size();

    if (!res) {
      return false;
    }

    // values_ can be compared pair-wise since they are sorted.
    for (size_t i = 0; i < values_.size(); ++i) {
      if (values_[i] != otherBigintValues->values_[i]) {
        return false;
      }
    }

    return true;
  }

  return false;
}

folly::dynamic BigintValuesUsingBitmask::serialize() const {
  auto obj = Filter::serializeBase();
  obj["min"] = min_;
  obj["max"] = max_;

  folly::dynamic values = folly::dynamic::array;
  for (size_t i = 0; i < bitmask_.size(); ++i) {
    if (bitmask_[i]) {
      values.push_back(i + min_);
    }
  }
  obj["values"] = values;

  return obj;
}

std::unique_ptr<Filter> BigintValuesUsingBitmask::create(
    const folly::dynamic& obj) {
  auto min = obj["min"].asInt();
  auto max = obj["max"].asInt();
  auto nullAllowed = deserializeNullAllowed(obj);
  auto values = deserializeValues(obj);

  return std::make_unique<BigintValuesUsingBitmask>(
      min, max, values, nullAllowed);
}

bool BigintValuesUsingBitmask::testingEquals(const Filter& other) const {
  if (const auto* otherBigintValues =
          Filter::testingBaseEquals<BigintValuesUsingBitmask>(other)) {
    bool res = min_ == otherBigintValues->min_ &&
        max_ == otherBigintValues->max_ &&
        bitmask_.size() == otherBigintValues->bitmask_.size();

    if (!res) {
      return false;
    }

    for (size_t i = 0; i < bitmask_.size(); ++i) {
      if (bitmask_.at(i) != otherBigintValues->bitmask_.at(i)) {
        return false;
      }
    }

    return true;
  }

  return false;
}

folly::dynamic BigintValuesUsingBloomFilter::serialize() const {
  // A merged bloom filter exists only in a task's scan spec, which is built
  // after the plan is deserialized. Nothing serializes it.
  VELOX_CHECK_NULL(
      exact_, "Serialization of a merged bloom filter is not supported");
  auto obj = Filter::serializeBase();
  folly::dynamic words = folly::dynamic::array;
  for (auto& block : blocks_) {
    for (auto word : block.data) {
      words.push_back(word);
    }
  }
  obj["numHashes"] = xsimd::batch<uint32_t>::size;
  obj["blockWords"] = words;
  return obj;
}

std::unique_ptr<Filter> BigintValuesUsingBloomFilter::create(
    const folly::dynamic& obj) {
  VELOX_USER_CHECK_EQ(
      obj["numHashes"].asInt(),
      xsimd::batch<uint32_t>::size,
      "Cannot deserialize BigintValuesUsingBloomFilter serialized on hardware with different SIMD length");
  auto nullAllowed = deserializeNullAllowed(obj);
  std::vector<SplitBlockBloomFilter::Block> blocks;
  int i = 0;
  SplitBlockBloomFilter::Block current{};
  for (auto& word : obj["blockWords"]) {
    current.data[i++] = word.asInt();
    if (i == xsimd::batch<uint32_t>::size) {
      blocks.push_back(current);
      i = 0;
    }
  }
  return std::unique_ptr<BigintValuesUsingBloomFilter>(
      new BigintValuesUsingBloomFilter(
          nullAllowed, std::move(blocks), /*exact=*/nullptr));
}

std::unique_ptr<Filter> BigintValuesUsingBloomFilter::clone(
    std::optional<bool> nullAllowed) const {
  const bool newNullAllowed = nullAllowed.value_or(nullAllowed_);
  return std::unique_ptr<BigintValuesUsingBloomFilter>(
      new BigintValuesUsingBloomFilter(
          newNullAllowed,
          blocks_,
          exact_ ? exact_->clone(newNullAllowed) : nullptr));
}

bool BigintValuesUsingBloomFilter::testingEquals(const Filter& other) const {
  auto* typedOther =
      Filter::testingBaseEquals<BigintValuesUsingBloomFilter>(other);
  if (!typedOther) {
    return false;
  }
  if ((exact_ == nullptr) != (typedOther->exact_ == nullptr)) {
    return false;
  }
  if (exact_ && !exact_->testingEquals(*typedOther->exact_)) {
    return false;
  }
  return blocks_.size() == typedOther->blocks_.size() &&
      memcmp(
          blocks_.data(),
          typedOther->blocks_.data(),
          blocks_.size() * sizeof(SplitBlockBloomFilter::Block)) == 0;
}

folly::dynamic NegatedBigintValuesUsingHashTable::serialize() const {
  auto obj = Filter::serializeBase();
  obj["nonNegated"] = nonNegated_->serialize();
  return obj;
}

std::unique_ptr<Filter> NegatedBigintValuesUsingHashTable::create(
    const folly::dynamic& obj) {
  auto nullAllowed = deserializeNullAllowed(obj);
  auto nonNegated =
      ISerializable::deserialize<BigintValuesUsingHashTable>(obj["nonNegated"]);
  auto min = nonNegated->min();
  auto max = nonNegated->max();
  auto values = nonNegated->values();
  auto res = std::make_unique<NegatedBigintValuesUsingHashTable>(
      min, max, values, nullAllowed);
  return res;
}

bool NegatedBigintValuesUsingHashTable::testingEquals(
    const Filter& other) const {
  if (const auto* otherNegated =
          Filter::testingBaseEquals<NegatedBigintValuesUsingHashTable>(other)) {
    return nonNegated_->testingEquals(*(otherNegated->nonNegated_));
  }

  return false;
}

folly::dynamic NegatedBigintValuesUsingBitmask::serialize() const {
  auto obj = Filter::serializeBase();
  obj["min"] = min_;
  obj["max"] = max_;
  obj["nonNegated"] = nonNegated_->serialize();
  return obj;
}

std::unique_ptr<Filter> NegatedBigintValuesUsingBitmask::create(
    const folly::dynamic& obj) {
  auto min = obj["min"].asInt();
  auto max = obj["max"].asInt();
  auto nullAllowed = deserializeNullAllowed(obj);
  auto nonNegated =
      ISerializable::deserialize<BigintValuesUsingBitmask>(obj["nonNegated"]);
  auto values = nonNegated->values();
  return std::make_unique<NegatedBigintValuesUsingBitmask>(
      min, max, values, nullAllowed);
}

bool NegatedBigintValuesUsingBitmask::testingEquals(const Filter& other) const {
  if (const auto* otherNegated =
          Filter::testingBaseEquals<NegatedBigintValuesUsingBitmask>(other)) {
    return nonNegated_->testingEquals(*(otherNegated->nonNegated_));
  }

  return false;
}

std::unique_ptr<Filter> AbstractRange::create(const folly::dynamic& obj) {
  auto lowerUnbounded = obj["lowerUnbounded"].asBool();
  auto lowerExclusive = obj["lowerExclusive"].asBool();
  auto upperUnbounded = obj["upperUnbounded"].asBool();
  auto upperExclusive = obj["upperExclusive"].asBool();
  auto lower = obj["lower"].asDouble();
  auto upper = obj["upper"].asDouble();
  auto nullAllowed = deserializeNullAllowed(obj);
  auto name = obj["name"].asString();

  if (name == "DoubleRange") {
    return std::make_unique<FloatingPointRange<double>>(
        lower,
        lowerUnbounded,
        lowerExclusive,
        upper,
        upperUnbounded,
        upperExclusive,
        nullAllowed);
  } else {
    return std::make_unique<FloatingPointRange<float>>(
        static_cast<float>(lower),
        lowerUnbounded,
        lowerExclusive,
        static_cast<float>(upper),
        upperUnbounded,
        upperExclusive,
        nullAllowed);
  }
}

folly::dynamic BytesRange::serialize() const {
  auto obj = AbstractRange::serializeBase();
  obj["lower"] = lower_;
  obj["upper"] = upper_;
  obj["singleValue"] = singleValue_;
  return obj;
}

std::unique_ptr<Filter> BytesRange::create(const folly::dynamic& obj) {
  auto lowerUnbounded = obj["lowerUnbounded"].asBool();
  auto lowerExclusive = obj["lowerExclusive"].asBool();
  auto upperUnbounded = obj["upperUnbounded"].asBool();
  auto upperExclusive = obj["upperExclusive"].asBool();
  auto lower = obj["lower"].asString();
  auto upper = obj["upper"].asString();
  auto nullAllowed = deserializeNullAllowed(obj);
  return std::make_unique<BytesRange>(
      lower,
      lowerUnbounded,
      lowerExclusive,
      upper,
      upperUnbounded,
      upperExclusive,
      nullAllowed);
}

bool BytesRange::testingEquals(const Filter& other) const {
  if (const auto* otherRange =
          AbstractRange::testingBaseEquals<BytesRange>(other)) {
    return lower_ == otherRange->lower_ && upper_ == otherRange->upper_ &&
        singleValue_ == otherRange->singleValue_;
  }

  return false;
}

folly::dynamic NegatedBytesRange::serialize() const {
  auto obj = Filter::serializeBase();
  obj["nonNegated"] = nonNegated_->serialize();
  return obj;
}

std::unique_ptr<Filter> NegatedBytesRange::create(const folly::dynamic& obj) {
  auto nonNegated = ISerializable::deserialize<BytesRange>(obj["nonNegated"]);

  return std::make_unique<NegatedBytesRange>(
      nonNegated->lower(),
      nonNegated->lowerUnbounded(),
      nonNegated->lowerExclusive(),
      nonNegated->upper(),
      nonNegated->upperUnbounded(),
      nonNegated->upperExclusive(),
      nonNegated->testNull());
}

bool NegatedBytesRange::testingEquals(const Filter& other) const {
  if (const auto* otherNegated =
          Filter::testingBaseEquals<NegatedBytesRange>(other)) {
    return nonNegated_->testingEquals(*(otherNegated->nonNegated_));
  }

  return false;
}

folly::dynamic BytesValues::serialize() const {
  auto obj = Filter::serializeBase();
  folly::dynamic values = folly::dynamic::array;
  for (auto v : values_) {
    values.push_back(v);
  }
  obj["values"] = values;
  return obj;
}

std::unique_ptr<Filter> BytesValues::create(const folly::dynamic& obj) {
  auto nullAllowed = deserializeNullAllowed(obj);
  auto arr = obj["values"];
  std::vector<std::string> values;
  values.reserve(arr.size());

  for (const auto& v : arr) {
    values.emplace_back(v.asString());
  }

  return std::make_unique<BytesValues>(values, nullAllowed);
}

bool BytesValues::testingEquals(const Filter& other) const {
  if (const auto* otherBytesValues =
          Filter::testingBaseEquals<BytesValues>(other)) {
    auto res = lower_ == otherBytesValues->lower_ &&
        upper_ == otherBytesValues->upper_ &&
        values_.size() == otherBytesValues->values_.size() &&
        lengths_.size() == otherBytesValues->lengths_.size();

    if (!res) {
      return false;
    }

    for (const auto& v : values_) {
      if (!otherBytesValues->values_.contains(v)) {
        return false;
      }
    }

    for (auto l : lengths_) {
      if (!otherBytesValues->lengths_.contains(l)) {
        return false;
      }
    }

    return true;
  }

  return false;
}

folly::dynamic BigintMultiRange::serialize() const {
  auto obj = Filter::serializeBase();
  folly::dynamic arr = folly::dynamic::array;
  for (const auto& r : ranges_) {
    arr.push_back(r->serialize());
  }
  obj["ranges"] = arr;
  return obj;
}

std::unique_ptr<Filter> BigintMultiRange::create(const folly::dynamic& obj) {
  auto nullAllowed = deserializeNullAllowed(obj);
  auto arr = obj["ranges"];
  std::vector<std::unique_ptr<BigintRange>> ranges;
  ranges.reserve(arr.size());
  for (const auto& r : arr) {
    ranges.push_back(
        std::make_unique<BigintRange>(
            *ISerializable::deserialize<BigintRange>(r)));
  }
  return std::make_unique<BigintMultiRange>(std::move(ranges), nullAllowed);
}

bool BigintMultiRange::testingEquals(const Filter& other) const {
  if (const auto* otherMultiRange =
          Filter::testingBaseEquals<BigintMultiRange>(other)) {
    auto res = ranges_.size() == otherMultiRange->ranges_.size();

    if (!res) {
      return false;
    }

    for (size_t i = 0; i < ranges_.size(); ++i) {
      if (!(ranges_.at(i)->testingEquals(*(otherMultiRange->ranges_.at(i))))) {
        return false;
      }
    }

    return true;
  }

  return false;
}

folly::dynamic NegatedBytesValues::serialize() const {
  auto obj = Filter::serializeBase();
  obj["nonNegated"] = nonNegated_->serialize();
  return obj;
}

std::unique_ptr<Filter> NegatedBytesValues::create(const folly::dynamic& obj) {
  auto nullAllowed = deserializeNullAllowed(obj);
  auto nonNegated = ISerializable::deserialize<BytesValues>(obj["nonNegated"]);
  return std::make_unique<NegatedBytesValues>(
      std::vector<std::string>(
          nonNegated->values().begin(), nonNegated->values().end()),
      nullAllowed);
}

bool NegatedBytesValues::testingEquals(const Filter& other) const {
  if (const auto* otherNegated =
          Filter::testingBaseEquals<NegatedBytesValues>(other)) {
    return nonNegated_->testingEquals((*(otherNegated->nonNegated_)));
  }

  return false;
}

folly::dynamic MultiRange::serialize() const {
  auto obj = Filter::serializeBase();
  folly::dynamic arr = folly::dynamic::array;
  for (const auto& f : filters_) {
    arr.push_back(f->serialize());
  }
  obj["filters"] = arr;
  return obj;
}

std::unique_ptr<Filter> MultiRange::create(const folly::dynamic& obj) {
  auto nullAllowed = deserializeNullAllowed(obj);
  folly::dynamic arr = obj["filters"];
  auto tmpFilters = ISerializable::deserialize<std::vector<Filter>>(arr);

  std::vector<std::unique_ptr<Filter>> filters;
  filters.reserve(tmpFilters.size());
  for (const auto& f : tmpFilters) {
    filters.emplace_back(f->clone());
  }

  return std::make_unique<MultiRange>(std::move(filters), nullAllowed);
}

bool MultiRange::testingEquals(const Filter& other) const {
  if (const auto* otherMultiRange =
          Filter::testingBaseEquals<MultiRange>(other)) {
    auto res = filters_.size() == otherMultiRange->filters_.size();

    if (!res) {
      return false;
    }

    for (size_t i = 0; i < filters_.size(); ++i) {
      if (!filters_.at(i)->testingEquals(
              *(otherMultiRange->filters_.at(i)->clone()))) {
        return false;
      }
    }

    return true;
  }

  return false;
}

BigintValuesUsingBitmask::BigintValuesUsingBitmask(
    int64_t min,
    int64_t max,
    const std::vector<int64_t>& values,
    bool nullAllowed)
    : Filter(true, nullAllowed, FilterKind::kBigintValuesUsingBitmask),
      min_(min),
      max_(max) {
  VELOX_CHECK_LT(
      min,
      max,
      "BigintValuesUsingBitmask min must be less than max. min: {}, max: {}",
      min,
      max);
  VELOX_CHECK_GT(
      values.size(),
      1,
      "values must contain at least 2 entries, current size is {}",
      values.size());

  bitmask_.resize(max - min + 1);

  for (int64_t value : values) {
    bitmask_[value - min] = true;
  }
}

std::vector<int64_t> BigintValuesUsingBitmask::values() const {
  std::vector<int64_t> values;
  for (int i = 0; i < bitmask_.size(); i++) {
    if (bitmask_[i]) {
      values.push_back(min_ + i);
    }
  }
  return values;
}

bool BigintValuesUsingBitmask::testInt64Range(
    int64_t min,
    int64_t max,
    bool hasNull) const {
  if (hasNull && nullAllowed_) {
    return true;
  }

  if (min == max) {
    return testInt64(min);
  }

  return !(min > max_ || max < min_);
}

BigintValuesUsingHashTable::BigintValuesUsingHashTable(
    int64_t min,
    int64_t max,
    const std::vector<int64_t>& values,
    bool nullAllowed)
    : Filter(true, nullAllowed, FilterKind::kBigintValuesUsingHashTable),
      min_(min),
      max_(max),
      values_(values) {
  constexpr int32_t kPaddingElements = 4;
  VELOX_CHECK_LT(
      min,
      max,
      "BigintValuesUsingHashTable min must be less than max. min: {}, max: {}",
      min,
      max);
  VELOX_CHECK_GT(
      values.size(),
      1,
      "values must contain at least 2 entries, current size is {}",
      values.size());

  // Size the hash table to be 2+x the entry count, e.g. 10 entries
  // gets 1 << log2 of 50 == 32. The filter is expected to fail often so we
  // wish to increase the chance of hitting empty on first probe.
  auto size = 1u << static_cast<uint32_t>(std::log2(values.size() * 5));
  hashTable_.resize(size + kPaddingElements);
  sizeMask_ = size - 1;
  std::fill(hashTable_.begin(), hashTable_.end(), kEmptyMarker);
  for (auto value : values) {
    if (value == kEmptyMarker) {
      containsEmptyMarker_ = true;
    } else {
      auto position = ((value * M) & sizeMask_);
      for (auto i = position; i < position + size; i++) {
        uint32_t index = i & sizeMask_;
        if (hashTable_[index] == kEmptyMarker) {
          hashTable_[index] = value;
          break;
        }
      }
    }
  }
  // Replicate the last element of hashTable kPaddingEntries times at 'size_' so
  // that one can load a full vector of elements past the last used index.
  for (auto i = 0; i < kPaddingElements; ++i) {
    hashTable_[sizeMask_ + 1 + i] = hashTable_[sizeMask_];
  }
  std::sort(values_.begin(), values_.end());
}

bool BigintValuesUsingHashTable::testInt64Range(
    int64_t min,
    int64_t max,
    bool hasNull) const {
  if (hasNull && nullAllowed_) {
    return true;
  }

  if (min == max) {
    return testInt64(min);
  }

  if (min > max_ || max < min_) {
    return false;
  }
  auto it = std::lower_bound(values_.begin(), values_.end(), min);
  assert(it != values_.end()); // min is already tested to be <= max_.
  if (min == *it) {
    return true;
  }
  return max >= *it;
}

folly::dynamic HugeintValuesUsingHashTable::serialize() const {
  auto obj = Filter::serializeBase();
  obj["min_lower"] = HugeInt::lower(min_);
  obj["min_upper"] = HugeInt::upper(min_);
  obj["max_lower"] = HugeInt::lower(max_);
  obj["max_upper"] = HugeInt::upper(max_);

  folly::dynamic lowerValues = folly::dynamic::array;
  folly::dynamic upperValues = folly::dynamic::array;
  for (auto v : values_) {
    lowerValues.push_back(HugeInt::lower(v));
    upperValues.push_back(HugeInt::upper(v));
  }
  obj["lower_values"] = lowerValues;
  obj["upper_values"] = upperValues;

  return obj;
}

std::unique_ptr<Filter> HugeintValuesUsingHashTable::create(
    const folly::dynamic& obj) {
  auto nullAllowed = deserializeNullAllowed(obj);
  auto min = HugeInt::build(obj["min_upper"].asInt(), obj["min_lower"].asInt());
  auto max = HugeInt::build(obj["max_upper"].asInt(), obj["max_lower"].asInt());
  auto values = deserializeHugeintValues(obj);

  return std::make_unique<HugeintValuesUsingHashTable>(
      min, max, values, nullAllowed);
}

HugeintValuesUsingHashTable::HugeintValuesUsingHashTable(
    const int128_t& min,
    const int128_t& max,
    const std::vector<int128_t>& values,
    const bool nullAllowed)
    : Filter(true, nullAllowed, FilterKind::kHugeintValuesUsingHashTable),
      min_(min),
      max_(max) {
  VELOX_CHECK(!values.empty(), "values must not be empty");
  VELOX_CHECK_LE(
      min_,
      max_,
      "HugeintValuesUsingHashTable min must not be greater than max. min: {}, max: {}",
      min_,
      max_);
  for (auto value : values) {
    values_.insert(value);
  }
}

bool HugeintValuesUsingHashTable::testInt128(const int128_t& value) const {
  return values_.contains(value);
}

bool HugeintValuesUsingHashTable::testingEquals(const Filter& other) const {
  if (const auto* otherHugeintValues =
          Filter::testingBaseEquals<HugeintValuesUsingHashTable>(other)) {
    bool res = min_ == otherHugeintValues->min_ &&
        max_ == otherHugeintValues->max_ &&
        values_.size() == otherHugeintValues->values_.size();
    if (!res) {
      return false;
    }

    for (auto value : values_) {
      if (!otherHugeintValues->values_.contains(value)) {
        return false;
      }
    }
    return true;
  }

  return false;
}

NegatedBigintValuesUsingBitmask::NegatedBigintValuesUsingBitmask(
    int64_t min,
    int64_t max,
    const std::vector<int64_t>& values,
    bool nullAllowed)
    : Filter(true, nullAllowed, FilterKind::kNegatedBigintValuesUsingBitmask),
      min_(min),
      max_(max) {
  VELOX_CHECK_LE(
      min,
      max,
      "NegatedBigintValuesUsingBitmask min must be no greater than max. min: {}, max: {}",
      min,
      max);

  nonNegated_ = std::make_unique<BigintValuesUsingBitmask>(
      min, max, values, !nullAllowed);
}

bool NegatedBigintValuesUsingBitmask::testInt64Range(
    int64_t min,
    int64_t max,
    bool hasNull) const {
  if (hasNull && nullAllowed_) {
    return true;
  }

  if (min == max) {
    return testInt64(min);
  }

  return true;
}

NegatedBigintValuesUsingHashTable::NegatedBigintValuesUsingHashTable(
    int64_t min,
    int64_t max,
    const std::vector<int64_t>& values,
    bool nullAllowed)
    : Filter(
          true,
          nullAllowed,
          FilterKind::kNegatedBigintValuesUsingHashTable) {
  nonNegated_ = std::make_unique<BigintValuesUsingHashTable>(
      min, max, values, !nullAllowed);
}

bool NegatedBigintValuesUsingHashTable::testInt64Range(
    int64_t min,
    int64_t max,
    bool hasNull) const {
  if (hasNull && nullAllowed_) {
    return true;
  }

  if (min == max) {
    return testInt64(min);
  }

  if (max > nonNegated_->max() || min < nonNegated_->min()) {
    return true;
  }

  auto lo = std::lower_bound(
      nonNegated_->values().begin(), nonNegated_->values().end(), min);
  auto hi = std::lower_bound(
      nonNegated_->values().begin(), nonNegated_->values().end(), max);
  assert(
      lo !=
      nonNegated_->values().end()); // min is already tested to be <= max_.
  if (min != *lo || max != *hi) {
    // at least one of the endpoints of the range succeeds
    return true;
  }
  // Check if all values in this range are in values_ by counting the number
  // of things between min and max
  // if distance is any less, then we are missing an element => something
  // in the range is accepted
  return std::distance(lo, hi) != static_cast<int128_t>(max) - min;
}

namespace {
std::unique_ptr<Filter> nullOrFalse(bool nullAllowed) {
  if (nullAllowed) {
    return std::make_unique<IsNull>();
  }
  return std::make_unique<AlwaysFalse>();
}

std::unique_ptr<Filter> notNullOrTrue(bool nullAllowed) {
  if (nullAllowed) {
    return std::make_unique<AlwaysTrue>();
  }
  return std::make_unique<IsNotNull>();
}

std::unique_ptr<Filter> createBigintValuesFilter(
    const std::vector<int64_t>& values,
    bool nullAllowed,
    bool negated) {
  if (values.empty()) {
    if (!negated) {
      return nullOrFalse(nullAllowed);
    }
    return notNullOrTrue(nullAllowed);
  }
  if (values.size() == 1) {
    if (negated) {
      return std::make_unique<NegatedBigintRange>(
          values.front(), values.front(), nullAllowed);
    }
    return std::make_unique<BigintRange>(
        values.front(), values.front(), nullAllowed);
  }
  int64_t min = values[0];
  int64_t max = values[0];
  for (int i = 1; i < values.size(); ++i) {
    if (values[i] > max) {
      max = values[i];
    } else if (values[i] < min) {
      min = values[i];
    }
  }
  // If bitmap would have more than 4 words per set bit, we prefer a
  // hash table. If bitmap fits in under 32 words, we use bitmap anyhow.
  int64_t range;
  bool overflow = __builtin_sub_overflow(max, min, &range);
  if (LIKELY(!overflow)) {
    // all accepted/rejected values form one contiguous block
    if (static_cast<uint64_t>(range) + 1 == values.size()) {
      if (negated) {
        return std::make_unique<NegatedBigintRange>(min, max, nullAllowed);
      }
      return std::make_unique<BigintRange>(min, max, nullAllowed);
    }

    if (range < 32 * 64 || range < values.size() * 4 * 64) {
      if (negated) {
        return std::make_unique<NegatedBigintValuesUsingBitmask>(
            min, max, values, nullAllowed);
      }
      return std::make_unique<BigintValuesUsingBitmask>(
          min, max, values, nullAllowed);
    }
  }
  if (negated) {
    return std::make_unique<NegatedBigintValuesUsingHashTable>(
        min, max, values, nullAllowed);
  }
  return std::make_unique<BigintValuesUsingHashTable>(
      min, max, values, nullAllowed);
}
} // namespace

std::unique_ptr<Filter> createBigintValues(
    const std::vector<int64_t>& values,
    bool nullAllowed) {
  return createBigintValuesFilter(values, nullAllowed, false);
}

std::unique_ptr<Filter> createHugeintValues(
    const std::vector<int128_t>& values,
    bool nullAllowed) {
  if (values.empty()) {
    if (nullAllowed) {
      return std::make_unique<IsNull>();
    }
    return std::make_unique<AlwaysFalse>();
  }

  int128_t min = *std::min_element(values.begin(), values.end());
  int128_t max = *std::max_element(values.begin(), values.end());

  return std::make_unique<HugeintValuesUsingHashTable>(
      min, max, values, nullAllowed);
}

std::unique_ptr<Filter> createNegatedBigintValues(
    const std::vector<int64_t>& values,
    bool nullAllowed) {
  return createBigintValuesFilter(values, nullAllowed, true);
}

BigintMultiRange::BigintMultiRange(
    std::vector<std::unique_ptr<BigintRange>> ranges,
    bool nullAllowed)
    : Filter(true, nullAllowed, FilterKind::kBigintMultiRange),
      ranges_(std::move(ranges)) {
  VELOX_CHECK(!ranges_.empty(), "ranges is empty");
  VELOX_CHECK_GT(ranges_.size(), 1, "should contain at least 2 ranges.");
  for (const auto& range : ranges_) {
    lowerBounds_.push_back(range->lower());
  }
  for (int i = 1; i < lowerBounds_.size(); i++) {
    VELOX_CHECK_GE(
        lowerBounds_[i],
        ranges_[i - 1]->upper(),
        "bigint ranges must not overlap");
  }
}

std::string BigintMultiRange::toString() const {
  std::ostringstream out;
  out << "BigintMultiRange: [";
  for (auto i = 0; i < ranges_.size(); i++) {
    if (i > 0) {
      out << ", ";
    }
    out << fmt::format("[{}, {}]", ranges_[i]->lower(), ranges_[i]->upper());
  }

  out << "] " << (nullAllowed_ ? "with nulls" : "no nulls");
  return out.str();
}

namespace {
int compareRanges(const char* lhs, size_t length, const std::string& rhs) {
  int size = std::min(length, rhs.length());
  int compare = memcmp(lhs, rhs.data(), size);
  if (compare) {
    return compare;
  }
  return length - rhs.size();
}
} // namespace

bool BytesRange::testBytes(const char* value, int32_t length) const {
  if (length == 0) {
    // Empty string. value is null. This is the smallest possible string.
    // It passes the following filters: < non-empty, <= empty | non-empty, >=
    // empty.
    if (lowerUnbounded_) {
      return !upper_.empty() || !upperExclusive_;
    }

    return lower_.empty() && !lowerExclusive_;
  }

  if (singleValue_) {
    if (length != lower_.size()) {
      return false;
    }
    return memcmp(value, lower_.data(), length) == 0;
  }
  if (!lowerUnbounded_) {
    int compare = compareRanges(value, length, lower_);
    if (compare < 0 || (lowerExclusive_ && compare == 0)) {
      return false;
    }
  }
  if (!upperUnbounded_) {
    int compare = compareRanges(value, length, upper_);
    return compare < 0 || (!upperExclusive_ && compare == 0);
  }
  return true;
}

bool BytesRange::testBytesRange(
    std::optional<std::string_view> min,
    std::optional<std::string_view> max,
    bool hasNull) const {
  if (hasNull && nullAllowed_) {
    return true;
  }
  // clang-format off
  return
    (lowerUnbounded_ || !max.has_value() || compareRanges(max->data(), max->length(), lower_) >=  !!lowerExclusive_) &&
    (upperUnbounded_ || !min.has_value() || compareRanges(min->data(), min->length(), upper_) <= -!!upperExclusive_);
  // clang-format on
}

bool BytesValues::testBytesRange(
    std::optional<std::string_view> min,
    std::optional<std::string_view> max,
    bool hasNull) const {
  if (hasNull && nullAllowed_) {
    return true;
  }

  if (min.has_value() && max.has_value() && min.value() == max.value()) {
    return testBytes(min->data(), min->length());
  }

  // min > upper_
  if (min.has_value() &&
      compareRanges(min->data(), min->length(), upper_) > 0) {
    return false;
  }

  // max < lower_
  if (max.has_value() &&
      compareRanges(max->data(), max->length(), lower_) < 0) {
    return false;
  }

  return true;
}

bool NegatedBytesRange::testBytesRange(
    std::optional<std::string_view> min,
    std::optional<std::string_view> max,
    bool hasNull) const {
  if (hasNull && nullAllowed_) {
    return true;
  }

  if ((!min.has_value() && !isLowerUnbounded()) ||
      (!max.has_value() && !isUpperUnbounded())) {
    return true;
  }

  if (min.has_value() && max.has_value() && min.value() == max.value()) {
    return testBytes(min->data(), min->length());
  }

  // if both min and max are within the negated range then reject
  if (!testBytes(min->data(), min->length()) &&
      !testBytes(max->data(), max->length())) {
    return false;
  }

  return true;
}

std::unique_ptr<Filter> NegatedBytesRange::toMultiRange() const {
  std::vector<std::unique_ptr<Filter>> accepted;
  if (!isLowerUnbounded()) {
    accepted.push_back(
        std::make_unique<BytesRange>(
            "",
            true,
            false,
            lower(),
            false,
            !testBytes(lower().data(), lower().length()),
            false));
  }
  if (!isUpperUnbounded()) {
    accepted.push_back(
        std::make_unique<BytesRange>(
            upper(),
            false,
            !testBytes(upper().data(), upper().length()),
            "",
            true,
            false,
            false));
  }

  if (accepted.size() == 0) {
    return nullOrFalse(nullAllowed_);
  }
  if (accepted.size() == 1) {
    return accepted[0]->clone(nullAllowed_);
  }
  return std::make_unique<MultiRange>(std::move(accepted), nullAllowed_);
}

bool NegatedBytesValues::testBytesRange(
    std::optional<std::string_view> min,
    std::optional<std::string_view> max,
    bool hasNull) const {
  if (hasNull && nullAllowed_) {
    return true;
  }
  if (min.has_value() && max.has_value() && min.value() == max.value()) {
    return testBytes(min->data(), min->length());
  }
  // a range of strings will always contain at least one string not in a set
  return true;
}

namespace {
int32_t binarySearch(const std::vector<int64_t>& values, int64_t value) {
  auto it = std::lower_bound(values.begin(), values.end(), value);
  if (it == values.end() || *it != value) {
    return -std::distance(values.begin(), it) - 1;
  } else {
    return std::distance(values.begin(), it);
  }
}
} // namespace

std::unique_ptr<Filter> BigintMultiRange::clone(
    std::optional<bool> nullAllowed) const {
  std::vector<std::unique_ptr<BigintRange>> ranges;
  ranges.reserve(ranges_.size());
  for (auto& range : ranges_) {
    ranges.emplace_back(std::make_unique<BigintRange>(*range));
  }
  if (nullAllowed) {
    return std::make_unique<BigintMultiRange>(
        std::move(ranges), nullAllowed.value());
  } else {
    return std::make_unique<BigintMultiRange>(std::move(ranges), nullAllowed_);
  }
}

bool BigintMultiRange::testInt64(int64_t value) const {
  int32_t i = binarySearch(lowerBounds_, value);
  if (i >= 0) {
    return true;
  }
  int place = (-i) - 1;
  if (place == 0) {
    // Below first
    return false;
  }
  // When value did not hit a lower bound of a filter, test with the filter
  // before the place where value would be inserted.
  return ranges_[place - 1]->testInt64(value);
}

bool BigintMultiRange::testInt64Range(int64_t min, int64_t max, bool hasNull)
    const {
  if (hasNull && nullAllowed_) {
    return true;
  }

  for (const auto& range : ranges_) {
    if (range->testInt64Range(min, max, hasNull)) {
      return true;
    }
  }

  return false;
}

std::unique_ptr<Filter> MultiRange::clone(
    std::optional<bool> nullAllowed) const {
  std::vector<std::unique_ptr<Filter>> filters;
  for (auto& filter : filters_) {
    filters.push_back(filter->clone());
  }

  if (nullAllowed) {
    return std::make_unique<MultiRange>(
        std::move(filters), nullAllowed.value());
  } else {
    return std::make_unique<MultiRange>(std::move(filters), nullAllowed_);
  }
}

bool MultiRange::testDouble(double value) const {
  for (const auto& filter : filters_) {
    if (filter->testDouble(value)) {
      return true;
    }
  }
  return false;
}

bool MultiRange::testFloat(float value) const {
  for (const auto& filter : filters_) {
    if (filter->testFloat(value)) {
      return true;
    }
  }
  return false;
}

bool MultiRange::testInt128(const int128_t& value) const {
  for (const auto& filter : filters_) {
    if (filter->testInt128(value)) {
      return true;
    }
  }
  return false;
}

bool MultiRange::testBytes(const char* value, int32_t length) const {
  for (const auto& filter : filters_) {
    if (filter->testBytes(value, length)) {
      return true;
    }
  }
  return false;
}

bool MultiRange::testTimestamp(const Timestamp& timestamp) const {
  for (const auto& filter : filters_) {
    if (filter->testTimestamp(timestamp)) {
      return true;
    }
  }
  return false;
}

bool MultiRange::testLength(int32_t length) const {
  for (const auto& filter : filters_) {
    if (filter->testLength(length)) {
      return true;
    }
  }
  return false;
}

bool MultiRange::testBytesRange(
    std::optional<std::string_view> min,
    std::optional<std::string_view> max,
    bool hasNull) const {
  if (hasNull && nullAllowed_) {
    return true;
  }

  for (const auto& filter : filters_) {
    if (filter->testBytesRange(min, max, hasNull)) {
      return true;
    }
  }

  return false;
}

bool MultiRange::testDoubleRange(double min, double max, bool hasNull) const {
  if (hasNull && nullAllowed_) {
    return true;
  }

  for (const auto& filter : filters_) {
    if (filter->testDoubleRange(min, max, hasNull)) {
      return true;
    }
  }

  return false;
}

bool MultiRange::testTimestampRange(
    const Timestamp& min,
    const Timestamp& max,
    bool hasNull) const {
  if (hasNull && nullAllowed_) {
    return true;
  }

  for (const auto& filter : filters_) {
    if (filter->testTimestampRange(min, max, hasNull)) {
      return true;
    }
  }

  return false;
}

std::unique_ptr<Filter> MultiRange::mergeWith(const Filter* other) const {
  switch (other->kind()) {
    // Rules of MultiRange with IsNull/IsNotNull
    // 1. MultiRange(nullAllowed=true) AND IS NULL => IS NULL
    // 2. MultiRange(nullAllowed=true) AND IS NOT NULL =>
    // MultiRange(nullAllowed=false)
    // 3. MultiRange(nullAllowed=false) AND IS NULL
    // => ALWAYS FALS
    // 4. MultiRange(nullAllowed=false) AND IS NOT NULL
    // =>MultiRange(nullAllowed=false)
    case FilterKind::kAlwaysTrue:
    case FilterKind::kAlwaysFalse:
    case FilterKind::kIsNull:
    case FilterKind::kNegatedBytesRange:
      return other->mergeWith(this);
    case FilterKind::kIsNotNull:
      return this->clone(/*nullAllowed=*/false);
    case FilterKind::kDoubleRange:
    case FilterKind::kFloatRange: {
      bool bothNullAllowed = nullAllowed_ && other->testNull();
      std::vector<std::unique_ptr<Filter>> merged;

      for (auto const& filter : this->filters()) {
        auto innerMerged = filter->mergeWith(other);
        switch (innerMerged->kind()) {
          case FilterKind::kAlwaysFalse:
          case FilterKind::kIsNull:
            continue;
          case FilterKind::kMultiRange: {
            auto innerMergedMulti =
                static_cast<const MultiRange*>(innerMerged.get());
            merged.reserve(merged.size() + innerMergedMulti->filters().size());
            for (int i = 0; i < innerMergedMulti->filters().size(); ++i) {
              merged.emplace_back(innerMergedMulti->filters()[i]->clone());
            }
            break;
          }
          default:
            merged.emplace_back(innerMerged.release());
        }
      }

      if (merged.empty()) {
        return nullOrFalse(bothNullAllowed);
      } else if (merged.size() == 1) {
        return merged.front()->clone(bothNullAllowed);
      } else {
        return std::make_unique<MultiRange>(std::move(merged), bothNullAllowed);
      }
    }
    case FilterKind::kBytesValues:
    case FilterKind::kNegatedBytesValues:
    case FilterKind::kBytesRange:
    case FilterKind::kMultiRange: {
      bool bothNullAllowed = nullAllowed_ && other->testNull();
      std::vector<const Filter*> otherFilters;

      if (other->kind() == FilterKind::kMultiRange) {
        auto multiRangeOther = static_cast<const MultiRange*>(other);
        for (auto const& filterOther : multiRangeOther->filters()) {
          otherFilters.emplace_back(filterOther.get());
        }
      } else {
        otherFilters.emplace_back(other);
      }

      std::vector<std::string> byteValues;
      std::vector<std::unique_ptr<Filter>> merged;
      merged.reserve(this->filters().size() + otherFilters.size());

      for (auto const& filter : this->filters()) {
        for (auto const& filterOther : otherFilters) {
          auto innerMerged = filter->mergeWith(filterOther);
          switch (innerMerged->kind()) {
            case FilterKind::kAlwaysFalse:
            case FilterKind::kIsNull:
              continue;
            case FilterKind::kBytesValues: {
              auto mergedBytesValues =
                  static_cast<const BytesValues*>(innerMerged.get());
              byteValues.reserve(
                  byteValues.size() + mergedBytesValues->values().size());
              for (const auto& value : mergedBytesValues->values()) {
                byteValues.emplace_back(value);
              }
              break;
            }
            case FilterKind::kMultiRange: {
              auto innerMergedMulti =
                  static_cast<const MultiRange*>(innerMerged.get());
              merged.reserve(
                  merged.size() + innerMergedMulti->filters().size());
              for (int i = 0; i < innerMergedMulti->filters().size(); ++i) {
                merged.emplace_back(innerMergedMulti->filters()[i]->clone());
              }
              break;
            }
            default:
              merged.emplace_back(innerMerged.release());
          }
        }
      }

      if (!byteValues.empty()) {
        merged.emplace_back(
            std::make_unique<BytesValues>(
                std::move(byteValues), bothNullAllowed));
      }

      if (merged.empty()) {
        return nullOrFalse(bothNullAllowed);
      } else if (merged.size() == 1) {
        return merged.front()->clone(bothNullAllowed);
      } else {
        return std::make_unique<MultiRange>(std::move(merged), bothNullAllowed);
      }
    }
    default:
      VELOX_UNREACHABLE();
  }
}

std::unique_ptr<Filter> IsNull::mergeWith(const Filter* other) const {
  VELOX_CHECK(other->isDeterministic());

  if (other->testNull()) {
    return this->clone();
  }

  return std::make_unique<AlwaysFalse>();
}

std::unique_ptr<Filter> IsNotNull::mergeWith(const Filter* other) const {
  switch (other->kind()) {
    case FilterKind::kAlwaysTrue:
    case FilterKind::kIsNotNull:
      return this->clone();
    case FilterKind::kAlwaysFalse:
    case FilterKind::kIsNull:
      return std::make_unique<AlwaysFalse>();
    default:
      return other->mergeWith(this);
  }
}

std::unique_ptr<Filter> BoolValue::mergeWith(const Filter* other) const {
  switch (other->kind()) {
    case FilterKind::kAlwaysTrue:
    case FilterKind::kAlwaysFalse:
    case FilterKind::kIsNull:
      return other->mergeWith(this);
    case FilterKind::kIsNotNull:
      return std::make_unique<BoolValue>(value_, false);
    case FilterKind::kBoolValue: {
      bool bothNullAllowed = nullAllowed_ && other->testNull();
      if (other->testBool(value_)) {
        return std::make_unique<BoolValue>(value_, bothNullAllowed);
      }

      return nullOrFalse(bothNullAllowed);
    }
    default:
      VELOX_UNREACHABLE();
  }
}

namespace {
std::unique_ptr<Filter> combineBigintRanges(
    std::vector<std::unique_ptr<BigintRange>> ranges,
    bool nullAllowed) {
  if (ranges.empty()) {
    return nullOrFalse(nullAllowed);
  }

  if (ranges.size() == 1) {
    return std::make_unique<BigintRange>(
        ranges.front()->lower(), ranges.front()->upper(), nullAllowed);
  }

  return std::make_unique<BigintMultiRange>(std::move(ranges), nullAllowed);
}

std::unique_ptr<BigintRange> toBigintRange(std::unique_ptr<Filter> filter) {
  return std::unique_ptr<BigintRange>(
      dynamic_cast<BigintRange*>(filter.release()));
}

// takes a sorted vector of ranges and a sorted vector of rejected values, and
// returns a range filter of values accepted by both filters
std::unique_ptr<Filter> combineRangesAndNegatedValues(
    const std::vector<std::unique_ptr<BigintRange>>& ranges,
    std::vector<int64_t>& rejects,
    bool nullAllowed) {
  std::vector<std::unique_ptr<BigintRange>> outRanges;

  for (int i = 0; i < ranges.size(); ++i) {
    const int64_t rangeLower{ranges[i]->lower()};
    const int64_t rangeUpper{ranges[i]->upper()};
    auto begin = std::lower_bound(rejects.begin(), rejects.end(), rangeLower);
    auto end = std::upper_bound(begin, rejects.end(), rangeUpper);

    int64_t start{rangeLower};
    bool finished{false};
    for (auto it = begin; it != end; ++it) {
      if (*it > start) {
        outRanges.emplace_back(
            std::make_unique<common::BigintRange>(start, *it - 1, false));
      }
      if (*it == std::numeric_limits<int64_t>::max()) {
        finished = true;
        break;
      }
      start = *it + 1;
    }
    if (!finished && start <= rangeUpper) {
      outRanges.emplace_back(
          std::make_unique<common::BigintRange>(start, rangeUpper, false));
    }
  }

  return combineBigintRanges(std::move(outRanges), nullAllowed);
}

std::unique_ptr<Filter> combineNegatedBigintLists(
    const std::vector<int64_t>& first,
    const std::vector<int64_t>& second,
    bool nullAllowed) {
  std::vector<int64_t> allRejected;
  allRejected.reserve(first.size() + second.size());

  auto it1 = first.begin();
  auto it2 = second.begin();

  // merge first and second lists
  while (it1 != first.end() && it2 != second.end()) {
    int64_t lo = std::min(*it1, *it2);
    allRejected.emplace_back(lo);
    // remove duplicates
    if (lo == *it1) {
      ++it1;
    }
    if (lo == *it2) {
      ++it2;
    }
  }
  // fill in remaining values from each list
  while (it1 != first.end()) {
    allRejected.emplace_back(*it1);
    ++it1;
  }
  while (it2 != second.end()) {
    allRejected.emplace_back(*it2);
    ++it2;
  }
  return createNegatedBigintValues(allRejected, nullAllowed);
}

std::unique_ptr<Filter> combineNegatedRangeOnIntRanges(
    int64_t negatedLower,
    int64_t negatedUpper,
    const std::vector<std::unique_ptr<BigintRange>>& ranges,
    bool nullAllowed) {
  std::vector<std::unique_ptr<BigintRange>> outRanges;
  // for a sensible set of ranges, at most one creates 2 output ranges
  outRanges.reserve(ranges.size() + 1);
  for (int i = 0; i < ranges.size(); ++i) {
    if (negatedUpper < ranges[i]->lower() ||
        ranges[i]->upper() < negatedLower) {
      outRanges.emplace_back(
          std::make_unique<BigintRange>(
              ranges[i]->lower(), ranges[i]->upper(), false));
    } else {
      if (ranges[i]->lower() < negatedLower) {
        outRanges.emplace_back(
            std::make_unique<BigintRange>(
                ranges[i]->lower(), negatedLower - 1, false));
      }
      if (negatedUpper < ranges[i]->upper()) {
        outRanges.emplace_back(
            std::make_unique<BigintRange>(
                negatedUpper + 1, ranges[i]->upper(), false));
      }
    }
  }

  return combineBigintRanges(std::move(outRanges), nullAllowed);
}

std::vector<std::unique_ptr<BigintRange>> negatedValuesToRanges(
    std::vector<int64_t>& values) {
  VELOX_DCHECK(std::is_sorted(values.begin(), values.end()));
  auto front = ++(values.begin());
  auto back = values.begin();
  std::vector<std::unique_ptr<BigintRange>> res;
  res.reserve(values.size() + 1);
  if (*back > std::numeric_limits<int64_t>::min()) {
    res.emplace_back(
        std::make_unique<BigintRange>(
            std::numeric_limits<int64_t>::min(), *back - 1, false));
  }
  while (front != values.end()) {
    if (*back + 1 <= *front - 1) {
      res.emplace_back(
          std::make_unique<BigintRange>(*back + 1, *front - 1, false));
    }
    ++front;
    ++back;
  }
  if (*back < std::numeric_limits<int64_t>::max()) {
    res.emplace_back(
        std::make_unique<BigintRange>(
            *back + 1, std::numeric_limits<int64_t>::max(), false));
  }
  return res;
}
} // namespace

std::unique_ptr<Filter> BigintRange::mergeWith(const Filter* other) const {
  switch (other->kind()) {
    case FilterKind::kAlwaysTrue:
    case FilterKind::kAlwaysFalse:
    case FilterKind::kIsNull:
      return other->mergeWith(this);
    case FilterKind::kIsNotNull:
      return std::make_unique<BigintRange>(lower_, upper_, false);
    case FilterKind::kBigintRange: {
      bool bothNullAllowed = nullAllowed_ && other->testNull();

      auto otherRange = static_cast<const BigintRange*>(other);

      auto lower = std::max(lower_, otherRange->lower_);
      auto upper = std::min(upper_, otherRange->upper_);

      if (lower <= upper) {
        return std::make_unique<BigintRange>(lower, upper, bothNullAllowed);
      }

      return nullOrFalse(bothNullAllowed);
    }
    case FilterKind::kNegatedBigintRange:
    case FilterKind::kBigintValuesUsingBitmask:
    case FilterKind::kBigintValuesUsingHashTable:
    case FilterKind::kBigintValuesUsingBloomFilter:
      return other->mergeWith(this);
    case FilterKind::kBigintMultiRange: {
      auto otherMultiRange = dynamic_cast<const BigintMultiRange*>(other);
      std::vector<std::unique_ptr<BigintRange>> newRanges;
      for (const auto& range : otherMultiRange->ranges()) {
        // The multi-range ignores the null flags of its ranges.
        auto merged = this->mergeWith(range->clone(false).get());
        if (merged->kind() == FilterKind::kBigintRange) {
          newRanges.push_back(toBigintRange(std::move(merged)));
        } else {
          VELOX_CHECK(merged->kind() == FilterKind::kAlwaysFalse);
        }
      }

      bool bothNullAllowed = nullAllowed_ && other->testNull();
      return combineBigintRanges(std::move(newRanges), bothNullAllowed);
    }
    case FilterKind::kNegatedBigintValuesUsingBitmask:
    case FilterKind::kNegatedBigintValuesUsingHashTable: {
      bool bothNullAllowed = nullAllowed_ && other->testNull();
      if (!other->testInt64Range(lower_, upper_, false)) {
        return nullOrFalse(bothNullAllowed);
      }
      std::vector<int64_t> vals;
      if (other->kind() == FilterKind::kNegatedBigintValuesUsingBitmask) {
        auto otherNegated =
            dynamic_cast<const NegatedBigintValuesUsingBitmask*>(other);
        vals = otherNegated->values();
      } else {
        auto otherNegated =
            dynamic_cast<const NegatedBigintValuesUsingHashTable*>(other);
        vals = otherNegated->values();
      }
      std::vector<std::unique_ptr<common::BigintRange>> rangeList;
      rangeList.emplace_back(
          std::make_unique<common::BigintRange>(lower_, upper_, false));
      return combineRangesAndNegatedValues(rangeList, vals, bothNullAllowed);
    }
    default:
      VELOX_UNREACHABLE();
  }
}

std::unique_ptr<Filter> TimestampRange::mergeWith(const Filter* other) const {
  switch (other->kind()) {
    case FilterKind::kAlwaysTrue:
    case FilterKind::kAlwaysFalse:
    case FilterKind::kIsNull:
      return other->mergeWith(this);
    case FilterKind::kIsNotNull:
      return this->clone(false);
    case FilterKind::kTimestampRange: {
      bool bothNullAllowed = nullAllowed_ && other->testNull();
      auto otherRange = static_cast<const TimestampRange*>(other);

      auto lower = std::max(lower_, otherRange->lower_);
      auto upper = std::min(upper_, otherRange->upper_);

      if (lower <= upper) {
        return std::make_unique<TimestampRange>(lower, upper, bothNullAllowed);
      }

      return nullOrFalse(bothNullAllowed);
    }
    default:
      VELOX_UNREACHABLE();
  }
}

std::unique_ptr<Filter> HugeintRange::mergeWith(const Filter* other) const {
  switch (other->kind()) {
    case FilterKind::kAlwaysTrue:
    case FilterKind::kAlwaysFalse:
    case FilterKind::kIsNull:
      return other->mergeWith(this);
    case FilterKind::kIsNotNull:
      return this->clone(false);
    case FilterKind::kHugeintRange: {
      const bool bothNullAllowed = nullAllowed_ && other->testNull();
      const auto* otherRange = static_cast<const HugeintRange*>(other);

      const auto lower = std::max(lower_, otherRange->lower_);
      const auto upper = std::min(upper_, otherRange->upper_);

      if (lower <= upper) {
        return std::make_unique<HugeintRange>(lower, upper, bothNullAllowed);
      }

      return nullOrFalse(bothNullAllowed);
    }
    case FilterKind::kHugeintValuesUsingHashTable:
      return other->mergeWith(this);
    default:
      VELOX_UNREACHABLE();
  }
}

std::unique_ptr<Filter> NegatedBigintRange::mergeWith(
    const Filter* other) const {
  switch (other->kind()) {
    case FilterKind::kAlwaysTrue:
    case FilterKind::kAlwaysFalse:
    case FilterKind::kIsNull:
      return other->mergeWith(this);
    case FilterKind::kIsNotNull:
      return this->clone(false);
    case FilterKind::kBigintRange: {
      bool bothNullAllowed = nullAllowed_ && other->testNull();
      auto otherRange = static_cast<const BigintRange*>(other);
      std::vector<std::unique_ptr<common::BigintRange>> rangeList;
      rangeList.emplace_back(
          std::make_unique<BigintRange>(
              otherRange->lower(), otherRange->upper(), false));
      return combineNegatedRangeOnIntRanges(
          this->lower(), this->upper(), rangeList, bothNullAllowed);
    }
    case FilterKind::kNegatedBigintRange: {
      bool bothNullAllowed = nullAllowed_ && other->testNull();
      auto otherNegatedRange = static_cast<const NegatedBigintRange*>(other);
      if (this->lower() > otherNegatedRange->lower()) {
        return other->mergeWith(this);
      }
      assert(this->lower() <= otherNegatedRange->lower());
      if (!nonNegated_->upperUnbounded() &&
          this->upper() + 1 < otherNegatedRange->lower()) {
        std::vector<std::unique_ptr<common::BigintRange>> outRanges;
        int64_t smallLower = this->lower();
        int64_t smallUpper = this->upper();
        int64_t bigLower = otherNegatedRange->lower();
        int64_t bigUpper = otherNegatedRange->upper();
        if (!nonNegated_->lowerUnbounded()) {
          outRanges.emplace_back(
              std::make_unique<common::BigintRange>(
                  std::numeric_limits<int64_t>::min(), smallLower - 1, false));
        }
        if (!nonNegated_->upperUnbounded() &&
            !otherNegatedRange->nonNegated_->lowerUnbounded()) {
          outRanges.emplace_back(
              std::make_unique<common::BigintRange>(
                  smallUpper + 1, bigLower - 1, false));
        }
        if (!otherNegatedRange->nonNegated_->upperUnbounded()) {
          outRanges.emplace_back(
              std::make_unique<common::BigintRange>(
                  bigUpper + 1, std::numeric_limits<int64_t>::max(), false));
        }
        return combineBigintRanges(std::move(outRanges), bothNullAllowed);
      }
      return std::make_unique<common::NegatedBigintRange>(
          this->lower(),
          std::max<int64_t>(this->upper(), otherNegatedRange->upper()),
          bothNullAllowed);
    }
    case FilterKind::kBigintMultiRange: {
      bool bothNullAllowed = nullAllowed_ && other->testNull();
      auto otherMultiRanges = static_cast<const BigintMultiRange*>(other);
      return combineNegatedRangeOnIntRanges(
          this->lower(),
          this->upper(),
          otherMultiRanges->ranges(),
          bothNullAllowed);
    }
    case FilterKind::kBigintValuesUsingHashTable:
    case FilterKind::kBigintValuesUsingBitmask:
    case FilterKind::kBigintValuesUsingBloomFilter:
      return other->mergeWith(this);
    case FilterKind::kNegatedBigintValuesUsingHashTable:
    case FilterKind::kNegatedBigintValuesUsingBitmask: {
      bool bothNullAllowed = nullAllowed_ && other->testNull();
      std::vector<int64_t> rejectedValues;
      if (other->kind() == FilterKind::kNegatedBigintValuesUsingHashTable) {
        auto otherHashTable =
            static_cast<const NegatedBigintValuesUsingHashTable*>(other);
        rejectedValues = otherHashTable->values();
      } else {
        auto otherBitmask =
            static_cast<const NegatedBigintValuesUsingBitmask*>(other);
        rejectedValues = otherBitmask->values();
      }
      if (nonNegated_->isSingleValue()) {
        if (other->testInt64(this->lower())) {
          rejectedValues.push_back(this->lower());
        }
        return createNegatedBigintValues(rejectedValues, bothNullAllowed);
      }
      return combineNegatedRangeOnIntRanges(
          this->lower(),
          this->upper(),
          negatedValuesToRanges(rejectedValues),
          bothNullAllowed);
    }
    default:
      VELOX_UNREACHABLE();
  }
}

std::unique_ptr<Filter> BigintValuesUsingHashTable::mergeWith(
    const Filter* other) const {
  switch (other->kind()) {
    case FilterKind::kAlwaysTrue:
    case FilterKind::kAlwaysFalse:
    case FilterKind::kIsNull:
      return other->mergeWith(this);
    case FilterKind::kIsNotNull:
      return std::make_unique<BigintValuesUsingHashTable>(*this, false);
    case FilterKind::kBigintRange: {
      auto otherRange = dynamic_cast<const BigintRange*>(other);
      auto min = std::max(min_, otherRange->lower());
      auto max = std::min(max_, otherRange->upper());

      return mergeWith(min, max, other);
    }
    case FilterKind::kBigintValuesUsingHashTable: {
      auto otherValues = dynamic_cast<const BigintValuesUsingHashTable*>(other);
      auto min = std::max(min_, otherValues->min());
      auto max = std::min(max_, otherValues->max());

      return mergeWith(min, max, other);
    }
    case FilterKind::kBigintValuesUsingBitmask:
    case FilterKind::kBigintValuesUsingBloomFilter:
      return other->mergeWith(this);
    case FilterKind::kBigintMultiRange: {
      auto otherMultiRange = dynamic_cast<const BigintMultiRange*>(other);

      std::vector<int64_t> valuesToKeep;
      if (containsEmptyMarker_ && other->testInt64(kEmptyMarker)) {
        valuesToKeep.emplace_back(kEmptyMarker);
      }
      for (const auto& range : otherMultiRange->ranges()) {
        auto min = std::max(min_, range->lower());
        auto max = std::min(max_, range->upper());

        if (min <= max) {
          for (int64_t v : values_) {
            if (range->testInt64(v)) {
              valuesToKeep.emplace_back(v);
            }
          }
        }
      }

      bool bothNullAllowed = nullAllowed_ && other->testNull();
      return createBigintValues(valuesToKeep, bothNullAllowed);
    }
    case FilterKind::kNegatedBigintRange:
    case FilterKind::kNegatedBigintValuesUsingBitmask:
    case FilterKind::kNegatedBigintValuesUsingHashTable: {
      return mergeWith(min_, max_, other);
    }
    default:
      VELOX_UNREACHABLE();
  }
}

std::unique_ptr<Filter> BigintValuesUsingHashTable::mergeWith(
    int64_t min,
    int64_t max,
    const Filter* other) const {
  bool bothNullAllowed = nullAllowed_ && other->testNull();

  if (max < min) {
    return nullOrFalse(bothNullAllowed);
  }

  if (max == min) {
    if (testInt64(min) && other->testInt64(min)) {
      return std::make_unique<BigintRange>(min, min, bothNullAllowed);
    }

    return nullOrFalse(bothNullAllowed);
  }

  std::vector<int64_t> valuesToKeep;
  valuesToKeep.reserve(values_.size());
  if (containsEmptyMarker_ && other->testInt64(kEmptyMarker)) {
    valuesToKeep.emplace_back(kEmptyMarker);
  }

  for (int64_t v : values_) {
    if (v != kEmptyMarker && other->testInt64(v)) {
      valuesToKeep.emplace_back(v);
    }
  }

  return createBigintValues(valuesToKeep, bothNullAllowed);
}

std::unique_ptr<Filter> HugeintValuesUsingHashTable::mergeWith(
    const Filter* other) const {
  switch (other->kind()) {
    case FilterKind::kAlwaysTrue:
    case FilterKind::kAlwaysFalse:
    case FilterKind::kIsNull:
      return other->mergeWith(this);
    case FilterKind::kIsNotNull:
      return this->clone(false);
    case FilterKind::kHugeintRange:
    case FilterKind::kHugeintValuesUsingHashTable: {
      const bool bothNullAllowed = nullAllowed_ && other->testNull();
      std::vector<int128_t> valuesToKeep;
      valuesToKeep.reserve(values_.size());
      for (const auto value : values_) {
        if (other->testInt128(value)) {
          valuesToKeep.push_back(value);
        }
      }
      return createHugeintValues(valuesToKeep, bothNullAllowed);
    }
    default:
      VELOX_UNREACHABLE();
  }
}

namespace {

// Calls 'callback' for each value in the inclusive range [min, max]. Does
// nothing if min > max.
//
// The obvious loop, 'for (v = min; v <= max; ++v)', is wrong when max is
// INT64_MAX: 'v <= max' is always true, so after visiting INT64_MAX the loop
// increments 'v' past it. Signed overflow is undefined behavior; in practice
// 'v' wraps to INT64_MIN and the loop either runs forever or indexes out of
// bounds.
//
// This comes up in real merges: 'x >= c' is a BigintRange with upper bound
// INT64_MAX, and IN-lists may contain INT64_MAX itself.
//
// To avoid this, loop over the half-open range [min, max), where '++v' never
// goes past max, then visit max separately.
template <typename Callable>
void safeForEachInt64(int64_t min, int64_t max, Callable&& callback) {
  if (min > max) {
    return;
  }
  for (auto value = min; value < max; ++value) {
    callback(value);
  }
  callback(max);
}

} // namespace

std::unique_ptr<Filter> BigintValuesUsingBitmask::mergeWith(
    const Filter* other) const {
  switch (other->kind()) {
    case FilterKind::kAlwaysTrue:
    case FilterKind::kAlwaysFalse:
    case FilterKind::kIsNull:
    case FilterKind::kBigintValuesUsingBloomFilter:
      return other->mergeWith(this);
    case FilterKind::kIsNotNull:
      return std::make_unique<BigintValuesUsingBitmask>(*this, false);
    case FilterKind::kBigintRange: {
      auto otherRange = dynamic_cast<const BigintRange*>(other);

      auto min = std::max(min_, otherRange->lower());
      auto max = std::min(max_, otherRange->upper());

      return mergeWith(min, max, other);
    }
    case FilterKind::kBigintValuesUsingHashTable: {
      auto otherValues = dynamic_cast<const BigintValuesUsingHashTable*>(other);

      auto min = std::max(min_, otherValues->min());
      auto max = std::min(max_, otherValues->max());

      return mergeWith(min, max, other);
    }
    case FilterKind::kBigintValuesUsingBitmask: {
      auto otherValues = dynamic_cast<const BigintValuesUsingBitmask*>(other);

      auto min = std::max(min_, otherValues->min_);
      auto max = std::min(max_, otherValues->max_);

      return mergeWith(min, max, other);
    }
    case FilterKind::kBigintMultiRange: {
      auto otherMultiRange = dynamic_cast<const BigintMultiRange*>(other);

      std::vector<int64_t> valuesToKeep;
      for (const auto& range : otherMultiRange->ranges()) {
        auto min = std::max(min_, range->lower());
        auto max = std::min(max_, range->upper());
        safeForEachInt64(min, max, [&](int64_t value) {
          if (bitmask_[value - min_] && range->testInt64(value)) {
            valuesToKeep.push_back(value);
          }
        });
      }

      bool bothNullAllowed = nullAllowed_ && other->testNull();
      return createBigintValues(valuesToKeep, bothNullAllowed);
    }
    case FilterKind::kNegatedBigintRange:
    case FilterKind::kNegatedBigintValuesUsingBitmask:
    case FilterKind::kNegatedBigintValuesUsingHashTable: {
      return mergeWith(min_, max_, other);
    }
    default:
      VELOX_UNREACHABLE();
  }
}

std::unique_ptr<Filter> BigintValuesUsingBitmask::mergeWith(
    int64_t min,
    int64_t max,
    const Filter* other) const {
  bool bothNullAllowed = nullAllowed_ && other->testNull();

  std::vector<int64_t> valuesToKeep;
  safeForEachInt64(min, max, [&](int64_t value) {
    if (bitmask_[value - min_] && other->testInt64(value)) {
      valuesToKeep.push_back(value);
    }
  });
  return createBigintValues(valuesToKeep, bothNullAllowed);
}

std::unique_ptr<Filter> NegatedBigintValuesUsingHashTable::mergeWith(
    const Filter* other) const {
  // Rules of NegatedBigintValuesUsingHashTable with IsNull/IsNotNull
  // 1. Negated...(nullAllowed=true) AND IS NULL => IS NULL
  // 2. Negated...(nullAllowed=true) AND IS NOT NULL =>
  // Negated...(nullAllowed=false)
  // 3. Negated...(nullAllowed=false) AND IS NULL
  // => ALWAYS FALSE
  // 4. Negated...(nullAllowed=false) AND IS NOT NULL
  // =>Negated...(nullAllowed=false)
  switch (other->kind()) {
    case FilterKind::kAlwaysTrue:
    case FilterKind::kAlwaysFalse:
    case FilterKind::kIsNull:
      return other->mergeWith(this);
    case FilterKind::kIsNotNull:
      return std::make_unique<NegatedBigintValuesUsingHashTable>(*this, false);
    case FilterKind::kBigintValuesUsingHashTable:
    case FilterKind::kBigintValuesUsingBitmask:
    case FilterKind::kBigintRange:
    case FilterKind::kBigintMultiRange:
    case FilterKind::kBigintValuesUsingBloomFilter:
      return other->mergeWith(this);
    case FilterKind::kNegatedBigintValuesUsingHashTable: {
      auto otherNegated =
          static_cast<const NegatedBigintValuesUsingHashTable*>(other);
      bool bothNullAllowed = nullAllowed_ && other->testNull();
      return combineNegatedBigintLists(
          values(), otherNegated->values(), bothNullAllowed);
    }
    case FilterKind::kNegatedBigintRange:
    case FilterKind::kNegatedBigintValuesUsingBitmask: {
      return other->mergeWith(this);
    }
    default:
      VELOX_UNREACHABLE();
  }
}

std::unique_ptr<Filter> NegatedBigintValuesUsingBitmask::mergeWith(
    const Filter* other) const {
  // Rules of NegatedBigintValuesUsingBitmask with IsNull/IsNotNull
  // 1. Negated...(nullAllowed=true) AND IS NULL => IS NULL
  // 2. Negated...(nullAllowed=true) AND IS NOT NULL =>
  // Negated...(nullAllowed=false)
  // 3. Negated...(nullAllowed=false) AND IS NULL
  // => ALWAYS FALSE
  // 4. Negated...(nullAllowed=false) AND IS NOT NULL
  // =>Negated...(nullAllowed=false)
  switch (other->kind()) {
    case FilterKind::kAlwaysTrue:
    case FilterKind::kAlwaysFalse:
    case FilterKind::kIsNull:
      return other->mergeWith(this);
    case FilterKind::kIsNotNull:
      return std::make_unique<NegatedBigintValuesUsingBitmask>(*this, false);
    case FilterKind::kBigintValuesUsingHashTable:
    case FilterKind::kBigintValuesUsingBitmask:
    case FilterKind::kBigintRange:
    case FilterKind::kNegatedBigintRange:
    case FilterKind::kBigintMultiRange:
    case FilterKind::kBigintValuesUsingBloomFilter:
      return other->mergeWith(this);
    case FilterKind::kNegatedBigintValuesUsingHashTable: {
      auto otherHashTable =
          dynamic_cast<const NegatedBigintValuesUsingHashTable*>(other);
      bool bothNullAllowed = nullAllowed_ && other->testNull();
      // kEmptyMarker is already in values for a bitmask
      return combineNegatedBigintLists(
          values(), otherHashTable->values(), bothNullAllowed);
    }
    case FilterKind::kNegatedBigintValuesUsingBitmask: {
      auto otherBitmask =
          dynamic_cast<const NegatedBigintValuesUsingBitmask*>(other);
      bool bothNullAllowed = nullAllowed_ && other->testNull();
      return combineNegatedBigintLists(
          values(), otherBitmask->values(), bothNullAllowed);
    }
    default:
      VELOX_UNREACHABLE();
  }
}

std::unique_ptr<Filter> BigintMultiRange::mergeWith(const Filter* other) const {
  switch (other->kind()) {
    case FilterKind::kAlwaysTrue:
    case FilterKind::kAlwaysFalse:
    case FilterKind::kIsNull:
      return other->mergeWith(this);
    case FilterKind::kIsNotNull: {
      std::vector<std::unique_ptr<BigintRange>> ranges;
      ranges.reserve(ranges_.size());
      for (auto& range : ranges_) {
        ranges.push_back(std::make_unique<BigintRange>(*range));
      }
      return std::make_unique<BigintMultiRange>(std::move(ranges), false);
    }
    case FilterKind::kBigintRange:
    case FilterKind::kNegatedBigintRange:
    case FilterKind::kBigintValuesUsingBitmask:
    case FilterKind::kBigintValuesUsingHashTable:
    case FilterKind::kBigintValuesUsingBloomFilter:
      return other->mergeWith(this);
    case FilterKind::kBigintMultiRange: {
      std::vector<std::unique_ptr<BigintRange>> newRanges;
      for (const auto& range : ranges_) {
        // This multi-range ignores the null flags of its ranges.
        auto merged = range->clone(false)->mergeWith(other);
        if (merged->kind() == FilterKind::kBigintRange) {
          newRanges.push_back(toBigintRange(std::move(merged)));
        } else if (merged->kind() == FilterKind::kBigintMultiRange) {
          auto mergedMultiRange = dynamic_cast<BigintMultiRange*>(merged.get());
          for (const auto& newRange : mergedMultiRange->ranges_) {
            newRanges.push_back(toBigintRange(newRange->clone()));
          }
        } else {
          VELOX_CHECK(merged->kind() == FilterKind::kAlwaysFalse);
        }
      }

      bool bothNullAllowed = nullAllowed_ && other->testNull();
      if (newRanges.empty()) {
        return nullOrFalse(bothNullAllowed);
      }

      if (newRanges.size() == 1) {
        return std::make_unique<BigintRange>(
            newRanges.front()->lower(),
            newRanges.front()->upper(),
            bothNullAllowed);
      }

      return std::make_unique<BigintMultiRange>(
          std::move(newRanges), bothNullAllowed);
    }
    case FilterKind::kNegatedBigintValuesUsingHashTable:
    case FilterKind::kNegatedBigintValuesUsingBitmask: {
      std::vector<std::unique_ptr<BigintRange>> newRanges;
      std::vector<int64_t> rejects;
      if (other->kind() == FilterKind::kNegatedBigintValuesUsingBitmask) {
        auto otherNegated =
            dynamic_cast<const NegatedBigintValuesUsingBitmask*>(other);
        rejects = otherNegated->values();
      } else {
        auto otherNegated =
            dynamic_cast<const NegatedBigintValuesUsingHashTable*>(other);
        rejects = otherNegated->values();
      }

      bool bothNullAllowed = nullAllowed_ && other->testNull();
      return combineRangesAndNegatedValues(ranges_, rejects, bothNullAllowed);
    }
    default:
      VELOX_UNREACHABLE();
  }
}

std::unique_ptr<Filter> BigintValuesUsingBloomFilter::mergeWith(
    const Filter* other) const {
  switch (other->kind()) {
    case FilterKind::kAlwaysFalse:
    case FilterKind::kAlwaysTrue:
    case FilterKind::kIsNull:
      return other->mergeWith(this);
    case FilterKind::kIsNotNull:
      return clone(false);
    case FilterKind::kBigintRange: {
      auto* filter = other->as<BigintRange>();
      const bool bothNullAllowed = nullAllowed_ && other->testNull();
      if (filter->lower() > filter->upper()) {
        return nullOrFalse(bothNullAllowed);
      }
      // If the hash table or bitmask generated is not small enough to fit in
      // cache, we would rather not merging it.
      int64_t range;
      if (__builtin_sub_overflow(filter->upper(), filter->lower(), &range) ||
          range > 100'000) {
        return mergeWithExact(*other);
      }
      std::vector<int64_t> values;
      values.reserve(range + 1);
      safeForEachInt64(filter->lower(), filter->upper(), [&](int64_t value) {
        if (testInt64(value)) {
          values.push_back(value);
        }
      });
      return createBigintValues(values, bothNullAllowed);
    }
    case FilterKind::kBigintValuesUsingHashTable: {
      auto* filter = other->as<BigintValuesUsingHashTable>();
      auto values = filter->values();
      int64_t size = 0;
      for (int64_t i = 0; i < values.size(); ++i) {
        if (testInt64(values[i])) {
          values[size++] = values[i];
        }
      }
      values.resize(size);
      return createBigintValues(values, nullAllowed_ && other->testNull());
    }
    case FilterKind::kBigintValuesUsingBitmask: {
      auto* filter = other->as<BigintValuesUsingBitmask>();
      std::vector<int64_t> values;
      values.reserve(filter->max() - filter->min() + 1);
      safeForEachInt64(filter->min(), filter->max(), [&](int64_t value) {
        if (filter->testInt64(value) && testInt64(value)) {
          values.push_back(value);
        }
      });
      return createBigintValues(values, nullAllowed_ && other->testNull());
    }
    case FilterKind::kNegatedBigintRange:
    case FilterKind::kNegatedBigintValuesUsingHashTable:
    case FilterKind::kNegatedBigintValuesUsingBitmask:
    case FilterKind::kBigintMultiRange:
      return mergeWithExact(*other);
    case FilterKind::kBigintValuesUsingBloomFilter: {
      // Bloom filters allow false positives, so the other bloom filter can be
      // dropped. Its exact filter must still apply.
      const auto* otherBloom = other->as<BigintValuesUsingBloomFilter>();
      if (otherBloom->exact_) {
        return mergeWithExact(*otherBloom->exact_);
      }
      return clone(nullAllowed_ && other->testNull());
    }
    default:
      VELOX_FAIL("Cannot merge {} with {}", kindName(), other->kindName());
  }
}

std::unique_ptr<Filter> BigintValuesUsingBloomFilter::mergeWithExact(
    const Filter& other) const {
  const bool bothNullAllowed = nullAllowed_ && other.testNull();
  std::shared_ptr<const Filter> exact =
      exact_ ? exact_->mergeWith(&other) : other.clone(bothNullAllowed);
  return std::unique_ptr<BigintValuesUsingBloomFilter>(
      new BigintValuesUsingBloomFilter(
          bothNullAllowed, blocks_, std::move(exact)));
}

namespace {
// compareResult = left < right for upper, right < left for lower
bool mergeExclusive(int compareResult, bool left, bool right) {
  return compareResult == 0 ? (left || right)
                            : (compareResult < 0 ? left : right);
}
} // namespace

std::unique_ptr<Filter> BytesRange::mergeWith(const Filter* other) const {
  switch (other->kind()) {
    case FilterKind::kAlwaysTrue:
    case FilterKind::kAlwaysFalse:
    case FilterKind::kIsNull:
      return other->mergeWith(this);
    case FilterKind::kIsNotNull:
      return this->clone(false);
    case FilterKind::kBytesValues:
    case FilterKind::kNegatedBytesValues:
    case FilterKind::kNegatedBytesRange:
    case FilterKind::kMultiRange:
      return other->mergeWith(this);
    case FilterKind::kBytesRange: {
      bool bothNullAllowed = nullAllowed_ && other->testNull();

      auto otherRange = static_cast<const BytesRange*>(other);

      bool upperUnbounded = false;
      bool lowerUnbounded = false;
      bool upperExclusive = false;
      bool lowerExclusive = false;
      std::string upper = "";
      std::string lower = "";

      if (lowerUnbounded_) {
        lowerUnbounded = otherRange->lowerUnbounded_;
        lowerExclusive = otherRange->lowerExclusive_;
        lower = otherRange->lower_;
      } else if (otherRange->lowerUnbounded_) {
        lowerUnbounded = lowerUnbounded_;
        lowerExclusive = lowerExclusive_;
        lower = lower_;
      } else {
        lowerUnbounded = false;
        auto compare = lower_.compare(otherRange->lower_);
        lower = compare < 0 ? otherRange->lower_ : lower_;
        lowerExclusive = mergeExclusive(
            -compare, lowerExclusive_, otherRange->lowerExclusive_);
      }

      if (upperUnbounded_) {
        upperUnbounded = otherRange->upperUnbounded_;
        upperExclusive = otherRange->upperExclusive_;
        upper = otherRange->upper_;
      } else if (otherRange->upperUnbounded_) {
        upperUnbounded = upperUnbounded_;
        upperExclusive = upperExclusive_;
        upper = upper_;
      } else {
        upperUnbounded = false;
        auto compare = upper_.compare(otherRange->upper_);
        upper = compare < 0 ? upper_ : otherRange->upper_;
        upperExclusive = mergeExclusive(
            compare, upperExclusive_, otherRange->upperExclusive_);
      }

      if (!lowerUnbounded && !upperUnbounded &&
          (lower > upper ||
           (lower == upper && (lowerExclusive || upperExclusive)))) {
        return nullOrFalse(bothNullAllowed);
      }

      return std::make_unique<BytesRange>(
          lower,
          lowerUnbounded,
          lowerExclusive,
          upper,
          upperUnbounded,
          upperExclusive,
          bothNullAllowed);
    }

    default:
      VELOX_UNREACHABLE();
  }
}

std::unique_ptr<Filter> NegatedBytesRange::mergeWith(
    const Filter* other) const {
  switch (other->kind()) {
    case FilterKind::kAlwaysTrue:
    case FilterKind::kAlwaysFalse:
    case FilterKind::kIsNull:
      return other->mergeWith(this);
    case FilterKind::kIsNotNull:
      return this->clone(false);
    case FilterKind::kBytesValues:
      return other->mergeWith(this);
    case FilterKind::kNegatedBytesValues:
    case FilterKind::kBytesRange:
    case FilterKind::kNegatedBytesRange:
    case FilterKind::kMultiRange: {
      // these cases are likely to end up as a MultiRange anyway
      return other->mergeWith(toMultiRange().get());
    }
    default:
      VELOX_UNREACHABLE();
  }
}

std::unique_ptr<Filter> BytesValues::mergeWith(const Filter* other) const {
  switch (other->kind()) {
    case FilterKind::kAlwaysTrue:
    case FilterKind::kAlwaysFalse:
    case FilterKind::kIsNull:
    case FilterKind::kMultiRange:
      return other->mergeWith(this);
    case FilterKind::kIsNotNull:
      return this->clone(false);
    case FilterKind::kBytesValues: {
      bool bothNullAllowed = nullAllowed_ && other->testNull();
      auto otherBytesValues = static_cast<const BytesValues*>(other);

      if (this->upper_.compare(otherBytesValues->lower_) < 0 ||
          otherBytesValues->upper_.compare(this->lower_) < 0) {
        return nullOrFalse(bothNullAllowed);
      }
      const BytesValues* smallerFilter = this;
      const BytesValues* largerFilter = otherBytesValues;
      if (this->values().size() > otherBytesValues->values().size()) {
        smallerFilter = otherBytesValues;
        largerFilter = this;
      }

      std::vector<std::string> newValues;
      newValues.reserve(smallerFilter->values().size());

      for (const auto& value : smallerFilter->values()) {
        if (largerFilter->values_.contains(value)) {
          newValues.emplace_back(value);
        }
      }

      if (newValues.empty()) {
        return nullOrFalse(bothNullAllowed);
      }

      return std::make_unique<BytesValues>(
          std::move(newValues), bothNullAllowed);
    }
    case FilterKind::kNegatedBytesValues: {
      bool bothNullAllowed = nullAllowed_ && other->testNull();
      std::vector<std::string> newValues;
      newValues.reserve(values().size());
      for (const auto& value : values()) {
        if (other->testBytes(value.data(), value.length())) {
          newValues.emplace_back(value);
        }
      }

      if (newValues.empty()) {
        return nullOrFalse(bothNullAllowed);
      }

      return std::make_unique<BytesValues>(
          std::move(newValues), bothNullAllowed);
    }
    case FilterKind::kBytesRange: {
      auto otherBytesRange = static_cast<const BytesRange*>(other);
      bool bothNullAllowed = nullAllowed_ && other->testNull();

      if (!testBytesRange(
              otherBytesRange->isLowerUnbounded()
                  ? std::nullopt
                  : std::optional(otherBytesRange->lower()),
              otherBytesRange->isUpperUnbounded()
                  ? std::nullopt
                  : std::optional(otherBytesRange->upper()),
              bothNullAllowed)) {
        return nullOrFalse(bothNullAllowed);
      }

      std::vector<std::string> newValues;
      newValues.reserve(this->values().size());
      for (const auto& value : this->values()) {
        if (otherBytesRange->testBytes(value.data(), value.length())) {
          newValues.emplace_back(value);
        }
      }

      if (newValues.empty()) {
        return nullOrFalse(bothNullAllowed);
      }

      return std::make_unique<BytesValues>(
          std::move(newValues), bothNullAllowed);
    }
    case FilterKind::kNegatedBytesRange: {
      auto otherBytesRange = static_cast<const NegatedBytesRange*>(other);
      bool bothNullAllowed = nullAllowed_ && other->testNull();

      std::vector<std::string> newValues;
      newValues.reserve(this->values().size());
      for (const auto& value : this->values()) {
        if (otherBytesRange->testBytes(value.data(), value.length())) {
          newValues.emplace_back(value);
        }
      }

      if (newValues.empty()) {
        return nullOrFalse(bothNullAllowed);
      }

      return std::make_unique<BytesValues>(
          std::move(newValues), bothNullAllowed);
    }
    default:
      VELOX_UNREACHABLE();
  }
} // namespace facebook::velox::common

std::unique_ptr<Filter> NegatedBytesValues::mergeWith(
    const Filter* other) const {
  switch (other->kind()) {
    case FilterKind::kAlwaysTrue:
    case FilterKind::kAlwaysFalse:
    case FilterKind::kIsNull:
    case FilterKind::kBytesValues:
    case FilterKind::kNegatedBytesRange:
    case FilterKind::kMultiRange:
      return other->mergeWith(this);
    case FilterKind::kIsNotNull:
      return this->clone(false);
    case FilterKind::kNegatedBytesValues: {
      bool bothNullAllowed = nullAllowed_ && other->testNull();
      auto negatedBytesOther = static_cast<const NegatedBytesValues*>(other);
      if (values().size() < negatedBytesOther->values().size()) {
        return other->mergeWith(this);
      }
      std::vector<std::string> rejectedValues;
      rejectedValues.reserve(
          values().size() + negatedBytesOther->values().size());
      rejectedValues.insert(
          rejectedValues.begin(), values().begin(), values().end());
      for (auto value : negatedBytesOther->values()) {
        // put in all values rejected by this filter that pass the other one
        if (testBytes(value.data(), value.length())) {
          rejectedValues.emplace_back(value);
        }
      }
      return std::make_unique<NegatedBytesValues>(
          std::move(rejectedValues), bothNullAllowed);
    }
    case FilterKind::kBytesRange: {
      auto bytesRangeOther = static_cast<const BytesRange*>(other);
      bool bothNullAllowed = nullAllowed_ && other->testNull();
      // ordered set of values in the range that are rejected
      std::set<std::string> rejectedValues;
      for (const auto& value : values()) {
        if (other->testBytes(value.data(), value.length())) {
          rejectedValues.insert(value);
        }
      }
      // edge checks - if an inclusive endpoint is negated, just make exclusive
      // std::set contains is C++ 20, so we use count instead :(
      bool loExclusive = !bytesRangeOther->lowerUnbounded() &&
          (bytesRangeOther->lowerExclusive() ||
           rejectedValues.count(bytesRangeOther->lower()) > 0);
      if (!bytesRangeOther->lowerUnbounded()) {
        rejectedValues.erase(bytesRangeOther->lower());
      }
      bool hiExclusive = !bytesRangeOther->upperUnbounded() &&
          (bytesRangeOther->upperExclusive() ||
           rejectedValues.count(bytesRangeOther->upper()) > 0);
      if (!bytesRangeOther->upperUnbounded()) {
        rejectedValues.erase(bytesRangeOther->upper());
      }
      if (rejectedValues.empty()) {
        return std::make_unique<BytesRange>(
            bytesRangeOther->lower(),
            bytesRangeOther->lowerUnbounded(),
            loExclusive,
            bytesRangeOther->upper(),
            bytesRangeOther->upperUnbounded(),
            hiExclusive,
            bothNullAllowed);
      }

      // accumulate filters in a vector here
      std::vector<std::unique_ptr<Filter>> ranges;
      ranges.reserve(rejectedValues.size() + 1);
      auto back = rejectedValues.begin();
      auto front = ++(rejectedValues.begin());
      ranges.emplace_back(
          std::make_unique<BytesRange>(
              bytesRangeOther->lower(),
              bytesRangeOther->lowerUnbounded(),
              loExclusive,
              *back,
              false, // not unbounded
              true, // exclusive
              false));
      while (front != rejectedValues.end()) {
        ranges.emplace_back(
            std::make_unique<BytesRange>(
                *back, false, true, *front, false, true, false));
        ++front;
        ++back;
      }
      ranges.emplace_back(
          std::make_unique<BytesRange>(
              *back,
              false,
              true,
              bytesRangeOther->upper(),
              bytesRangeOther->upperUnbounded(),
              hiExclusive,
              false));
      return std::make_unique<MultiRange>(std::move(ranges), bothNullAllowed);
    }
    default:
      VELOX_UNREACHABLE();
  }
}

namespace {

bool isBigintRange(const std::unique_ptr<Filter>& filter) {
  return filter->is(FilterKind::kBigintRange);
}

bool isBigintMultiRange(const std::unique_ptr<Filter>& filter) {
  return filter->is(FilterKind::kBigintMultiRange);
}

bool isNegatedBigintRange(const std::unique_ptr<Filter>& filter) {
  return filter->is(FilterKind::kNegatedBigintRange);
}

bool isBytesValues(const std::unique_ptr<Filter>& filter) {
  return filter->is(FilterKind::kBytesValues);
}

bool isBytesRange(const std::unique_ptr<Filter>& filter) {
  return filter->is(FilterKind::kBytesRange);
}

bool isSingleValueBytesRange(const std::unique_ptr<Filter>& filter) {
  if (!isBytesRange(filter)) {
    return false;
  }
  return filter->as<BytesRange>()->isSingleValue();
}

template <typename T, typename U>
std::unique_ptr<T> asUniquePtr(std::unique_ptr<U> ptr) {
  return std::unique_ptr<T>(static_cast<T*>(ptr.release()));
}

std::unique_ptr<BigintRange> asBigintRange(std::unique_ptr<Filter>& ptr) {
  return asUniquePtr<BigintRange>(std::move(ptr));
}

std::unique_ptr<Filter> bigintOrImpl(
    std::vector<std::unique_ptr<Filter>> inputs,
    bool nullAllowed) {
  std::vector<std::unique_ptr<BigintRange>> ranges;
  for (auto& input : inputs) {
    if (input->is(FilterKind::kIsNull)) {
      nullAllowed = true;
    } else if (!input->is(FilterKind::kAlwaysFalse)) {
      VELOX_CHECK(
          isBigintRange(input),
          "Expected BigintRange filter, got: {}",
          input->toString());
      ranges.emplace_back(asBigintRange(input));
    }
  }
  if (ranges.empty()) {
    if (nullAllowed) {
      return std::make_unique<IsNull>();
    }
    return std::make_unique<AlwaysFalse>();
  }
  if (ranges.size() == 1) {
    if (nullAllowed) {
      return std::make_unique<BigintRange>(
          ranges[0]->lower(), ranges[0]->upper(), true);
    }
    return std::move(ranges[0]);
  }
  return std::make_unique<BigintMultiRange>(std::move(ranges), nullAllowed);
}

bool isNullAllowed(const std::vector<std::unique_ptr<Filter>>& disjuncts) {
  return std::any_of(
      disjuncts.begin(), disjuncts.end(), [](const auto& filter) {
        return filter->nullAllowed();
      });
}

// Combines overlapping ranges into one using OR semantic. Returns nullptr if
// ranges do not overlap. Ignores nullAllowed flag.
// @pre a.lower() <= b.lower()
std::unique_ptr<BigintRange> tryMergeOverlappingRanges(
    const BigintRange& a,
    const BigintRange& b,
    bool& alwaysTrue) {
  static constexpr auto kMax = std::numeric_limits<int64_t>::max();
  static constexpr auto kMin = std::numeric_limits<int64_t>::min();

  if (a.upper() == kMax || a.upper() + 1 >= b.lower()) {
    if (a.lower() == kMin && (a.upper() == kMax || b.upper() == kMax)) {
      alwaysTrue = true;
      return nullptr;
    }

    return std::make_unique<BigintRange>(
        a.lower(), std::max(a.upper(), b.upper()), /*nullAllowed=*/false);
  }
  return nullptr;
}

// Returns a single range that represents "a OR b" or nullptr if no such range
// exists.
// @pre a.lower() <= b.lower()
template <typename T>
std::unique_ptr<FloatingPointRange<T>> tryMergeOverlappingRanges(
    const FloatingPointRange<T>& a,
    const FloatingPointRange<T>& b,
    bool& alwaysTrue) {
  if (!a.upperUnbounded() && !b.lowerUnbounded() &&
      (a.upper() < b.lower() ||
       (a.upper() == b.lower() && a.upperExclusive() && b.lowerExclusive()))) {
    return nullptr;
  }

  const bool lowerUnbounded = a.lowerUnbounded() || b.lowerUnbounded();
  const bool upperUnbounded = a.upperUnbounded() || b.upperUnbounded();

  const T lower = lowerUnbounded ? std::numeric_limits<T>::lowest()
                                 : std::min(a.lower(), b.lower());

  bool lowerExclusive = lowerUnbounded;
  if (!lowerUnbounded) {
    if (a.lower() < b.lower()) {
      lowerExclusive = a.lowerExclusive();
    } else {
      lowerExclusive = a.lowerExclusive() && b.lowerExclusive();
    }
  }

  const T upper = upperUnbounded ? std::numeric_limits<T>::max()
                                 : std::max(a.upper(), b.upper());

  bool upperExclusive = upperUnbounded;
  if (!upperUnbounded) {
    if (a.upper() > b.upper()) {
      upperExclusive = a.upperExclusive();
    } else if (a.upper() < b.upper()) {
      upperExclusive = b.upperExclusive();
    } else {
      upperExclusive = a.upperExclusive() && b.upperExclusive();
    }
  }

  if (lowerUnbounded && upperUnbounded) {
    alwaysTrue = true;
    return nullptr;
  }

  return std::make_unique<FloatingPointRange<T>>(
      lower,
      lowerUnbounded,
      lowerExclusive,
      upper,
      upperUnbounded,
      upperExclusive,
      /*nullAllowed=*/false);
}

template <typename T, typename TToMultiRange>
std::unique_ptr<Filter> mergeOverlappingDisjuncts(
    std::vector<std::unique_ptr<T>>& ranges,
    bool nullAllowed,
    const TToMultiRange& toMultiRange) {
  std::vector<std::unique_ptr<T>> newRanges;
  newRanges.emplace_back(asUniquePtr<T>(ranges.front()->clone(nullAllowed)));

  for (auto i = 1; i < ranges.size(); i++) {
    bool alwaysTrue = false;
    if (auto merged = tryMergeOverlappingRanges(
            *newRanges.back(), *ranges[i], alwaysTrue)) {
      newRanges.back() = std::move(merged);
    } else {
      if (alwaysTrue) {
        if (nullAllowed) {
          return std::make_unique<AlwaysTrue>();
        }
        return Filter::isNotNull();
      }
      newRanges.emplace_back(std::move(ranges[i]));
    }
  }

  if (newRanges.size() == 1) {
    return newRanges.front()->clone(nullAllowed);
  }

  return toMultiRange(newRanges, nullAllowed);
}

std::unique_ptr<Filter> tryMergeBigintRanges(
    std::vector<std::unique_ptr<Filter>>& disjuncts) {
  // Check if all filters are single-value equalities: a = 5. Convert these to
  // an IN list.
  if (std::all_of(disjuncts.begin(), disjuncts.end(), [](const auto& filter) {
        return isBigintRange(filter) &&
            filter->template as<BigintRange>()->isSingleValue();
      })) {
    std::vector<int64_t> values;
    values.reserve(disjuncts.size());

    for (auto& filter : disjuncts) {
      values.emplace_back(filter->as<BigintRange>()->lower());
    }

    std::sort(values.begin(), values.end());
    values.erase(std::unique(values.begin(), values.end()), values.end());
    return createBigintValues(values, isNullAllowed(disjuncts));
  }

  if (!std::all_of(disjuncts.begin(), disjuncts.end(), [](const auto& filter) {
        return isBigintRange(filter) || isBigintMultiRange(filter) ||
            isNegatedBigintRange(filter);
      })) {
    return nullptr;
  }

  const bool nullAllowed = isNullAllowed(disjuncts);

  std::vector<std::unique_ptr<BigintRange>> ranges;
  for (auto& filter : disjuncts) {
    if (isBigintRange(filter)) {
      ranges.emplace_back(asBigintRange(filter));
    } else if (isBigintMultiRange(filter)) {
      for (const auto& range : filter->as<BigintMultiRange>()->ranges()) {
        ranges.emplace_back(std::make_unique<BigintRange>(*range));
      }
    } else {
      const auto* negatedRange = filter->as<NegatedBigintRange>();
      if (negatedRange->lower() > std::numeric_limits<int64_t>::min()) {
        ranges.emplace_back(
            std::make_unique<BigintRange>(
                std::numeric_limits<int64_t>::min(),
                negatedRange->lower() - 1,
                false));
      }
      if (negatedRange->upper() < std::numeric_limits<int64_t>::max()) {
        ranges.emplace_back(
            std::make_unique<BigintRange>(
                negatedRange->upper() + 1,
                std::numeric_limits<int64_t>::max(),
                false));
      }
    }
  }

  if (ranges.empty()) {
    if (nullAllowed) {
      return Filter::isNull();
    }
    return std::make_unique<AlwaysFalse>();
  }

  std::sort(ranges.begin(), ranges.end(), [](const auto& a, const auto& b) {
    return a->lower() < b->lower();
  });

  return mergeOverlappingDisjuncts(
      ranges, nullAllowed, [](auto& newRanges, bool nullAllowed) {
        return std::make_unique<BigintMultiRange>(
            std::move(newRanges), nullAllowed);
      });
}

template <typename T>
std::unique_ptr<Filter> tryMergeFloatingPointRanges(
    std::vector<std::unique_ptr<Filter>>& disjuncts) {
  constexpr auto filterKind = std::is_same_v<T, double>
      ? FilterKind::kDoubleRange
      : FilterKind::kFloatRange;

  if (!std::all_of(disjuncts.begin(), disjuncts.end(), [](const auto& filter) {
        return filter->is(filterKind);
      })) {
    return nullptr;
  }

  const bool nullAllowed = isNullAllowed(disjuncts);

  std::vector<std::unique_ptr<FloatingPointRange<T>>> ranges;
  ranges.reserve(disjuncts.size());
  for (auto& filter : disjuncts) {
    ranges.emplace_back(asUniquePtr<FloatingPointRange<T>>(std::move(filter)));
  }

  std::sort(ranges.begin(), ranges.end(), [](const auto& a, const auto& b) {
    if (a->lowerUnbounded() && b->lowerUnbounded()) {
      return false;
    }

    if (a->lowerUnbounded()) {
      return true;
    }

    if (b->lowerUnbounded()) {
      return false;
    }

    return a->lower() < b->lower();
  });

  return mergeOverlappingDisjuncts(
      ranges, nullAllowed, [](auto& newRanges, bool nullAllowed) {
        std::vector<std::unique_ptr<Filter>> filters;
        filters.reserve(newRanges.size());
        for (auto& range : newRanges) {
          filters.emplace_back(std::move(range));
        }
        return std::make_unique<MultiRange>(std::move(filters), nullAllowed);
      });
}

std::unique_ptr<Filter> tryMergeBytesRanges(
    std::vector<std::unique_ptr<Filter>>& disjuncts) {
  if (!std::all_of(disjuncts.begin(), disjuncts.end(), [](const auto& filter) {
        return isBytesRange(filter);
      })) {
    return nullptr;
  }

  const bool nullAllowed = isNullAllowed(disjuncts);
  std::sort(
      disjuncts.begin(), disjuncts.end(), [](const auto& lhs, const auto& rhs) {
        const auto* lhsRange = lhs->template as<BytesRange>();
        const auto* rhsRange = rhs->template as<BytesRange>();
        if (lhsRange->isLowerUnbounded() && rhsRange->isLowerUnbounded()) {
          return false;
        }
        if (lhsRange->isLowerUnbounded()) {
          return true;
        }
        if (rhsRange->isLowerUnbounded()) {
          return false;
        }
        return lhsRange->lower() < rhsRange->lower();
      });
  return std::make_unique<MultiRange>(std::move(disjuncts), nullAllowed);
}

std::unique_ptr<Filter> tryMergeBytesValues(
    std::vector<std::unique_ptr<Filter>>& disjuncts) {
  if (!std::all_of(disjuncts.begin(), disjuncts.end(), [](const auto& filter) {
        return isBytesValues(filter) || isSingleValueBytesRange(filter);
      })) {
    return nullptr;
  }

  const bool nullAllowed = isNullAllowed(disjuncts);

  std::vector<std::string> values;
  for (auto& filter : disjuncts) {
    if (isBytesValues(filter)) {
      const auto* bytesValues = filter->as<BytesValues>();
      for (const auto& value : bytesValues->values()) {
        values.push_back(value);
      }
    } else {
      const auto* bytesRange = filter->as<BytesRange>();
      values.push_back(bytesRange->lower());
    }
  }

  return std::make_unique<BytesValues>(values, nullAllowed);
}

} // namespace

// static
std::unique_ptr<Filter> Filter::bigintOr(
    std::unique_ptr<Filter> a,
    std::unique_ptr<Filter> b,
    bool nullAllowed) {
  std::vector<std::unique_ptr<Filter>> inputs;
  inputs.emplace_back(std::move(a));
  inputs.emplace_back(std::move(b));
  return bigintOrImpl(std::move(inputs), nullAllowed);
}

// static
std::unique_ptr<Filter> Filter::makeOr(
    std::vector<std::unique_ptr<Filter>> disjuncts) {
  VELOX_CHECK_GE(disjuncts.size(), 2);

  if (std::any_of(disjuncts.begin(), disjuncts.end(), [](const auto& filter) {
        return filter->is(FilterKind::kAlwaysTrue);
      })) {
    return Filter::alwaysTrue();
  }

  disjuncts.erase(
      std::remove_if(
          disjuncts.begin(),
          disjuncts.end(),
          [](const auto& filter) {
            return filter->is(FilterKind::kAlwaysFalse);
          }),
      disjuncts.end());
  if (disjuncts.empty()) {
    return std::make_unique<AlwaysFalse>();
  }
  if (disjuncts.size() == 1) {
    return std::move(disjuncts.front());
  }

  const auto firstNotNull =
      std::find_if(disjuncts.begin(), disjuncts.end(), [](const auto& filter) {
        return filter->is(FilterKind::kIsNotNull);
      });
  if (firstNotNull != disjuncts.end()) {
    if (std::any_of(disjuncts.begin(), disjuncts.end(), [](const auto& filter) {
          return filter->testNull();
        })) {
      return Filter::alwaysTrue();
    }
    return Filter::isNotNull();
  }

  const auto firstNull = std::remove_if(
      disjuncts.begin(), disjuncts.end(), [](const auto& filter) {
        return filter->is(FilterKind::kIsNull);
      });
  if (firstNull != disjuncts.end()) {
    disjuncts.erase(firstNull, disjuncts.end());
    if (disjuncts.empty()) {
      return Filter::isNull();
    }
    if (disjuncts.size() == 1) {
      return disjuncts.front()->clone(true);
    }
    disjuncts.front() = disjuncts.front()->clone(true);
  }

  if (auto merged = tryMergeBigintRanges(disjuncts)) {
    return merged;
  }

  if (auto merged = tryMergeFloatingPointRanges<double>(disjuncts)) {
    return merged;
  }

  if (auto merged = tryMergeFloatingPointRanges<float>(disjuncts)) {
    return merged;
  }

  if (auto merged = tryMergeBytesValues(disjuncts)) {
    return merged;
  }

  if (auto merged = tryMergeBytesRanges(disjuncts)) {
    return merged;
  }

  return nullptr;
}

// static
std::unique_ptr<AlwaysTrue> Filter::alwaysTrue() {
  return std::make_unique<AlwaysTrue>();
}

// static
std::unique_ptr<IsNull> Filter::isNull() {
  return std::make_unique<IsNull>();
}

// static
std::unique_ptr<IsNotNull> Filter::isNotNull() {
  return std::make_unique<IsNotNull>();
}

// static
std::unique_ptr<BoolValue> Filter::boolEqual(bool value, bool nullAllowed) {
  return std::make_unique<BoolValue>(value, nullAllowed);
}

namespace {

// Returns the filter for a comparison no value satisfies.
std::unique_ptr<Filter> noValue(bool nullAllowed) {
  if (nullAllowed) {
    return std::make_unique<IsNull>();
  }
  return std::make_unique<AlwaysFalse>();
}

} // namespace

// static
std::unique_ptr<BigintRange> Filter::equal(int64_t value, bool nullAllowed) {
  return std::make_unique<BigintRange>(value, value, nullAllowed);
}

// static
std::unique_ptr<NegatedBigintRange> Filter::notEqual(
    int64_t value,
    bool nullAllowed) {
  return std::make_unique<NegatedBigintRange>(value, value, nullAllowed);
}

// static
std::unique_ptr<Filter> Filter::lessThan(int64_t max, bool nullAllowed) {
  if (max == std::numeric_limits<int64_t>::min()) {
    return noValue(nullAllowed);
  }
  return std::make_unique<BigintRange>(
      std::numeric_limits<int64_t>::min(), max - 1, nullAllowed);
}

// static
std::unique_ptr<BigintRange> Filter::lessThanOrEqual(
    int64_t max,
    bool nullAllowed) {
  return std::make_unique<BigintRange>(
      std::numeric_limits<int64_t>::min(), max, nullAllowed);
}

// static
std::unique_ptr<Filter> Filter::greaterThan(int64_t min, bool nullAllowed) {
  if (min == std::numeric_limits<int64_t>::max()) {
    return noValue(nullAllowed);
  }
  return std::make_unique<BigintRange>(
      min + 1, std::numeric_limits<int64_t>::max(), nullAllowed);
}

// static
std::unique_ptr<BigintRange> Filter::greaterThanOrEqual(
    int64_t min,
    bool nullAllowed) {
  return std::make_unique<BigintRange>(
      min, std::numeric_limits<int64_t>::max(), nullAllowed);
}

// static
std::unique_ptr<BigintRange>
Filter::between(int64_t min, int64_t max, bool nullAllowed) {
  return std::make_unique<BigintRange>(min, max, nullAllowed);
}

// static
std::unique_ptr<NegatedBigintRange>
Filter::notBetween(int64_t lower, int64_t upper, bool nullAllowed) {
  return std::make_unique<NegatedBigintRange>(lower, upper, nullAllowed);
}

// static
std::unique_ptr<Filter> Filter::in(
    const std::vector<int64_t>& values,
    bool nullAllowed) {
  return createBigintValues(values, nullAllowed);
}

// static
std::unique_ptr<Filter> Filter::in(
    std::initializer_list<int64_t> values,
    bool nullAllowed) {
  return in(std::vector<int64_t>(values), nullAllowed);
}

// static
std::unique_ptr<Filter> Filter::notIn(
    const std::vector<int64_t>& values,
    bool nullAllowed) {
  return createNegatedBigintValues(values, nullAllowed);
}

// static
std::unique_ptr<Filter> Filter::notIn(
    std::initializer_list<int64_t> values,
    bool nullAllowed) {
  return notIn(std::vector<int64_t>(values), nullAllowed);
}

// static
std::unique_ptr<HugeintRange> Filter::equalHugeint(
    int128_t value,
    bool nullAllowed) {
  return std::make_unique<HugeintRange>(value, value, nullAllowed);
}

// static
std::unique_ptr<Filter> Filter::lessThanHugeint(
    int128_t max,
    bool nullAllowed) {
  if (max == std::numeric_limits<int128_t>::min()) {
    return noValue(nullAllowed);
  }
  return std::make_unique<HugeintRange>(
      std::numeric_limits<int128_t>::min(), max - 1, nullAllowed);
}

// static
std::unique_ptr<HugeintRange> Filter::lessThanOrEqualHugeint(
    int128_t max,
    bool nullAllowed) {
  return std::make_unique<HugeintRange>(
      std::numeric_limits<int128_t>::min(), max, nullAllowed);
}

// static
std::unique_ptr<Filter> Filter::greaterThanHugeint(
    int128_t min,
    bool nullAllowed) {
  if (min == std::numeric_limits<int128_t>::max()) {
    return noValue(nullAllowed);
  }
  return std::make_unique<HugeintRange>(
      min + 1, std::numeric_limits<int128_t>::max(), nullAllowed);
}

// static
std::unique_ptr<HugeintRange> Filter::greaterThanOrEqualHugeint(
    int128_t min,
    bool nullAllowed) {
  return std::make_unique<HugeintRange>(
      min, std::numeric_limits<int128_t>::max(), nullAllowed);
}

// static
std::unique_ptr<HugeintRange>
Filter::betweenHugeint(int128_t min, int128_t max, bool nullAllowed) {
  return std::make_unique<HugeintRange>(min, max, nullAllowed);
}

namespace {

template <typename T>
std::unique_ptr<FloatingPointRange<T>>
lessThanFloatingPoint(T max, bool inclusive, bool nullAllowed) {
  return std::make_unique<FloatingPointRange<T>>(
      std::numeric_limits<T>::lowest(),
      true,
      true,
      max,
      false,
      !inclusive,
      nullAllowed);
}

template <typename T>
std::unique_ptr<FloatingPointRange<T>>
greaterThanFloatingPoint(T min, bool inclusive, bool nullAllowed) {
  return std::make_unique<FloatingPointRange<T>>(
      min,
      false,
      !inclusive,
      std::numeric_limits<T>::max(),
      true,
      true,
      nullAllowed);
}

} // namespace

// static
std::unique_ptr<DoubleRange> Filter::lessThanDouble(
    double max,
    bool nullAllowed) {
  return lessThanFloatingPoint(max, false, nullAllowed);
}

// static
std::unique_ptr<DoubleRange> Filter::lessThanOrEqualDouble(
    double max,
    bool nullAllowed) {
  return lessThanFloatingPoint(max, true, nullAllowed);
}

// static
std::unique_ptr<DoubleRange> Filter::greaterThanDouble(
    double min,
    bool nullAllowed) {
  return greaterThanFloatingPoint(min, false, nullAllowed);
}

// static
std::unique_ptr<DoubleRange> Filter::greaterThanOrEqualDouble(
    double min,
    bool nullAllowed) {
  return greaterThanFloatingPoint(min, true, nullAllowed);
}

// static
std::unique_ptr<DoubleRange>
Filter::betweenDouble(double min, double max, bool nullAllowed) {
  return std::make_unique<DoubleRange>(
      min, false, false, max, false, false, nullAllowed);
}

// static
std::unique_ptr<FloatRange> Filter::lessThanFloat(float max, bool nullAllowed) {
  return lessThanFloatingPoint(max, false, nullAllowed);
}

// static
std::unique_ptr<FloatRange> Filter::lessThanOrEqualFloat(
    float max,
    bool nullAllowed) {
  return lessThanFloatingPoint(max, true, nullAllowed);
}

// static
std::unique_ptr<FloatRange> Filter::greaterThanFloat(
    float min,
    bool nullAllowed) {
  return greaterThanFloatingPoint(min, false, nullAllowed);
}

// static
std::unique_ptr<FloatRange> Filter::greaterThanOrEqualFloat(
    float min,
    bool nullAllowed) {
  return greaterThanFloatingPoint(min, true, nullAllowed);
}

// static
std::unique_ptr<FloatRange>
Filter::betweenFloat(float min, float max, bool nullAllowed) {
  return std::make_unique<FloatRange>(
      min, false, false, max, false, false, nullAllowed);
}

// static
std::unique_ptr<BytesValues> Filter::equal(
    const std::string& value,
    bool nullAllowed) {
  return std::make_unique<BytesValues>(
      std::vector<std::string>{value}, nullAllowed);
}

// static
std::unique_ptr<BytesRange> Filter::lessThan(
    std::string max,
    bool nullAllowed) {
  return std::make_unique<BytesRange>(
      "", true, false, std::move(max), false, true, nullAllowed);
}

// static
std::unique_ptr<BytesRange> Filter::lessThanOrEqual(
    std::string max,
    bool nullAllowed) {
  return std::make_unique<BytesRange>(
      "", true, false, std::move(max), false, false, nullAllowed);
}

// static
std::unique_ptr<BytesRange> Filter::greaterThan(
    std::string min,
    bool nullAllowed) {
  return std::make_unique<BytesRange>(
      std::move(min), false, true, "", true, false, nullAllowed);
}

// static
std::unique_ptr<BytesRange> Filter::greaterThanOrEqual(
    std::string min,
    bool nullAllowed) {
  return std::make_unique<BytesRange>(
      std::move(min), false, false, "", true, false, nullAllowed);
}

// static
std::unique_ptr<BytesRange>
Filter::between(std::string min, std::string max, bool nullAllowed) {
  return std::make_unique<BytesRange>(
      std::move(min), false, false, std::move(max), false, false, nullAllowed);
}

// static
std::unique_ptr<BytesRange>
Filter::betweenExclusive(std::string min, std::string max, bool nullAllowed) {
  return std::make_unique<BytesRange>(
      std::move(min), false, true, std::move(max), false, true, nullAllowed);
}

// static
std::unique_ptr<NegatedBytesRange>
Filter::notBetween(std::string min, std::string max, bool nullAllowed) {
  return std::make_unique<NegatedBytesRange>(
      std::move(min), false, false, std::move(max), false, false, nullAllowed);
}

// static
std::unique_ptr<NegatedBytesRange> Filter::notBetweenExclusive(
    std::string min,
    std::string max,
    bool nullAllowed) {
  return std::make_unique<NegatedBytesRange>(
      std::move(min), false, true, std::move(max), false, true, nullAllowed);
}

// static
std::unique_ptr<BytesValues> Filter::in(
    const std::vector<std::string>& values,
    bool nullAllowed) {
  return std::make_unique<BytesValues>(values, nullAllowed);
}

// static
std::unique_ptr<BytesValues> Filter::in(
    std::initializer_list<std::string> values,
    bool nullAllowed) {
  return in(std::vector<std::string>(values), nullAllowed);
}

// static
std::unique_ptr<NegatedBytesValues> Filter::notIn(
    const std::vector<std::string>& values,
    bool nullAllowed) {
  return std::make_unique<NegatedBytesValues>(values, nullAllowed);
}

// static
std::unique_ptr<NegatedBytesValues> Filter::notIn(
    std::initializer_list<std::string> values,
    bool nullAllowed) {
  return notIn(std::vector<std::string>(values), nullAllowed);
}

// static
std::unique_ptr<TimestampRange> Filter::equal(
    const Timestamp& value,
    bool nullAllowed) {
  return std::make_unique<TimestampRange>(value, value, nullAllowed);
}

// static
std::unique_ptr<Filter> Filter::lessThan(Timestamp max, bool nullAllowed) {
  if (max == std::numeric_limits<Timestamp>::min()) {
    return noValue(nullAllowed);
  }
  --max;
  return std::make_unique<TimestampRange>(
      std::numeric_limits<Timestamp>::min(), max, nullAllowed);
}

// static
std::unique_ptr<TimestampRange> Filter::lessThanOrEqual(
    const Timestamp& max,
    bool nullAllowed) {
  return std::make_unique<TimestampRange>(
      std::numeric_limits<Timestamp>::min(), max, nullAllowed);
}

// static
std::unique_ptr<Filter> Filter::greaterThan(Timestamp min, bool nullAllowed) {
  if (min == std::numeric_limits<Timestamp>::max()) {
    return noValue(nullAllowed);
  }
  ++min;
  return std::make_unique<TimestampRange>(
      min, std::numeric_limits<Timestamp>::max(), nullAllowed);
}

// static
std::unique_ptr<TimestampRange> Filter::greaterThanOrEqual(
    const Timestamp& min,
    bool nullAllowed) {
  return std::make_unique<TimestampRange>(
      min, std::numeric_limits<Timestamp>::max(), nullAllowed);
}

// static
std::unique_ptr<TimestampRange>
Filter::between(const Timestamp& min, const Timestamp& max, bool nullAllowed) {
  return std::make_unique<TimestampRange>(min, max, nullAllowed);
}

} // namespace facebook::velox::common
