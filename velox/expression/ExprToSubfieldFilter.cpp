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

#include "velox/expression/ExprToSubfieldFilter.h"

#include <cmath>
#include <span>

#include "velox/common/EnumDefine.h"
#include "velox/expression/Expr.h"
#include "velox/expression/ExprConstants.h"

using namespace facebook::velox;

namespace facebook::velox::exec {

namespace {

VectorPtr toConstant(
    const core::TypedExprPtr& expr,
    core::ExpressionEvaluator* evaluator) {
  auto exprSet = evaluator->compile(expr);
  if (!exprSet->exprs()[0]->isConstantExpr()) {
    return nullptr;
  }
  RowVector input(
      evaluator->pool(), ROW({}, {}), nullptr, 1, std::vector<VectorPtr>{});
  SelectivityVector rows(1);
  VectorPtr result;
  try {
    evaluator->evaluate(exprSet.get(), rows, input, result);
  } catch (const VeloxUserError&) {
    return nullptr;
  }
  return result;
}

template <typename T>
T singleValue(const VectorPtr& vector) {
  auto simpleVector = vector->as<SimpleVector<T>>();
  VELOX_CHECK_NOT_NULL(simpleVector);
  return simpleVector->valueAt(0);
}

enum class ComparisonKind { kEq, kNeq, kLt, kLte, kGt, kGte };

using FunctionKind = DefaultSubfieldFilterParser::FunctionKind;

std::optional<ComparisonKind> comparisonKind(FunctionKind functionKind) {
  switch (functionKind) {
    case FunctionKind::kEqual:
      return ComparisonKind::kEq;
    case FunctionKind::kNotEqual:
      return ComparisonKind::kNeq;
    case FunctionKind::kLessThan:
      return ComparisonKind::kLt;
    case FunctionKind::kLessThanOrEqual:
      return ComparisonKind::kLte;
    case FunctionKind::kGreaterThan:
      return ComparisonKind::kGt;
    case FunctionKind::kGreaterThanOrEqual:
      return ComparisonKind::kGte;
    case FunctionKind::kBetween:
    case FunctionKind::kIn:
    case FunctionKind::kIsNull:
    case FunctionKind::kIsNotNull:
    case FunctionKind::kNot:
    case FunctionKind::kRand:
      return std::nullopt;
  }
  VELOX_UNREACHABLE();
}

ComparisonKind negateComparison(ComparisonKind comparison) {
  switch (comparison) {
    case ComparisonKind::kEq:
      return ComparisonKind::kNeq;
    case ComparisonKind::kNeq:
      return ComparisonKind::kEq;
    case ComparisonKind::kLt:
      return ComparisonKind::kGte;
    case ComparisonKind::kLte:
      return ComparisonKind::kGt;
    case ComparisonKind::kGt:
      return ComparisonKind::kLte;
    case ComparisonKind::kGte:
      return ComparisonKind::kLt;
  }
  VELOX_UNREACHABLE();
}

ComparisonKind flipComparison(ComparisonKind comparison) {
  switch (comparison) {
    case ComparisonKind::kEq:
    case ComparisonKind::kNeq:
      return comparison;
    case ComparisonKind::kLt:
      return ComparisonKind::kGt;
    case ComparisonKind::kLte:
      return ComparisonKind::kGte;
    case ComparisonKind::kGt:
      return ComparisonKind::kLt;
    case ComparisonKind::kGte:
      return ComparisonKind::kLte;
  }
  VELOX_UNREACHABLE();
}

// Excludes types with an integral kind that are not integers, such as DATE and
// DECIMAL.
bool isIntegralType(const Type* type) {
  static const Type* const kTinyint = TINYINT().get();
  static const Type* const kSmallint = SMALLINT().get();
  static const Type* const kInteger = INTEGER().get();
  static const Type* const kBigint = BIGINT().get();
  return type == kTinyint || type == kSmallint || type == kInteger ||
      type == kBigint;
}

std::optional<int64_t> integralConstant(
    const VectorPtr& value,
    const Type* expectedType) {
  if (expectedType == nullptr) {
    return std::nullopt;
  }
  if (value->type().get() != expectedType) {
    return std::nullopt;
  }
  const auto expectedKind = expectedType->kind();
  if (expectedKind == TypeKind::TINYINT) {
    return singleValue<int8_t>(value);
  }
  if (expectedKind == TypeKind::SMALLINT) {
    return singleValue<int16_t>(value);
  }
  if (expectedKind == TypeKind::INTEGER) {
    return singleValue<int32_t>(value);
  }
  VELOX_CHECK_EQ(expectedKind, TypeKind::BIGINT);
  return singleValue<int64_t>(value);
}

std::unique_ptr<common::Filter> makeIntegralComparisonFilter(
    ComparisonKind comparison,
    int64_t value,
    const Type* sourceType) {
  VELOX_CHECK_NOT_NULL(sourceType);
  const auto numBits = sourceType->cppSizeInBytes() * 8;
  const auto max = numBits == 64 ? std::numeric_limits<int64_t>::max()
                                 : (int64_t{1} << (numBits - 1)) - 1;
  const auto min = -max - 1;
  // The preimage of a comparison with an out-of-range constant contains
  // either every non-null source value or none of them.
  if (value < min) {
    switch (comparison) {
      case ComparisonKind::kNeq:
      case ComparisonKind::kGt:
      case ComparisonKind::kGte:
        return common::Filter::isNotNull();
      case ComparisonKind::kEq:
      case ComparisonKind::kLt:
      case ComparisonKind::kLte:
        return std::make_unique<common::AlwaysFalse>();
    }
  }
  if (value > max) {
    switch (comparison) {
      case ComparisonKind::kNeq:
      case ComparisonKind::kLt:
      case ComparisonKind::kLte:
        return common::Filter::isNotNull();
      case ComparisonKind::kEq:
      case ComparisonKind::kGt:
      case ComparisonKind::kGte:
        return std::make_unique<common::AlwaysFalse>();
    }
  }

  switch (comparison) {
    case ComparisonKind::kEq:
      return common::Filter::equal(value);
    case ComparisonKind::kNeq:
      return common::Filter::bigintOr(
          common::Filter::lessThan(value), common::Filter::greaterThan(value));
    case ComparisonKind::kLt:
      return common::Filter::lessThan(value);
    case ComparisonKind::kLte:
      return common::Filter::lessThanOrEqual(value);
    case ComparisonKind::kGt:
      return common::Filter::greaterThan(value);
    case ComparisonKind::kGte:
      return common::Filter::greaterThanOrEqual(value);
  }
  VELOX_UNREACHABLE();
}

struct IntegralWideningCast {
  const core::ITypedExpr* sourceExpr;
  const Type* sourceType;
  const Type* targetType;
};

std::optional<IntegralWideningCast> unwrapIntegralWideningCast(
    const core::ITypedExpr* expr) {
  if (expr == nullptr) {
    return std::nullopt;
  }
  const auto* targetType = expr->type().get();
  if (targetType == nullptr || !isIntegralType(targetType)) {
    return std::nullopt;
  }
  const core::ITypedExpr* sourceExpr = expr;
  const Type* sourceType = targetType;
  bool foundCast = false;
  // A widening integral cast chain is lossless and order-preserving, so the
  // comparison can be expressed exactly in the source column domain.
  while (const auto* cast = sourceExpr->asUnchecked<core::CastTypedExpr>()) {
    const auto* castSourceType = cast->inputs()[0]->type().get();
    const auto* castTargetType = cast->type().get();
    if (cast->isTryCast() || castSourceType == nullptr ||
        castTargetType == nullptr || !isIntegralType(castSourceType) ||
        !isIntegralType(castTargetType) ||
        castSourceType->cppSizeInBytes() >= castTargetType->cppSizeInBytes()) {
      return std::nullopt;
    }
    foundCast = true;
    sourceExpr = cast->inputs()[0].get();
    sourceType = castSourceType;
  }
  if (!foundCast || sourceExpr == nullptr) {
    return std::nullopt;
  }
  return IntegralWideningCast{sourceExpr, sourceType, targetType};
}

std::unique_ptr<common::Filter> makeIntegralWideningCastFilter(
    const IntegralWideningCast& cast,
    const core::TypedExprPtr& valueExpr,
    ComparisonKind comparison,
    core::ExpressionEvaluator* evaluator) {
  auto constant = toConstant(valueExpr, evaluator);
  if (constant == nullptr) {
    return nullptr;
  }
  if (constant->isNullAt(0)) {
    return std::make_unique<common::AlwaysFalse>();
  }
  if (auto value = integralConstant(constant, cast.targetType)) {
    return makeIntegralComparisonFilter(comparison, *value, cast.sourceType);
  }

  return nullptr;
}

// Builds an IN (or NOT IN) filter from the collected non-NULL 'values'.
// 'hasNull' records whether the list contained a NULL. An IN over only NULLs,
// and a NOT IN over any list containing a NULL, can never pass (SQL
// three-valued logic: `a [NOT] IN (..., NULL)` is NULL), so both become
// AlwaysFalse. Works for both int64 and string value lists via the overloaded
// in()/notIn() helpers.
template <typename T>
std::unique_ptr<common::Filter>
finishInFilter(std::vector<T> values, bool hasNull, bool negated) {
  if (values.empty()) {
    return std::make_unique<common::AlwaysFalse>();
  }
  if (negated) {
    if (hasNull) {
      return std::make_unique<common::AlwaysFalse>();
    }
    return common::Filter::notIn(values);
  }
  return common::Filter::in(values);
}

template <typename T>
std::unique_ptr<common::Filter> toInt64In(
    const VectorPtr& vector,
    vector_size_t start,
    vector_size_t size,
    bool negated) {
  auto ints = vector->as<SimpleVector<T>>();
  std::vector<int64_t> values;
  values.reserve(size);
  bool hasNull = false;
  if (!ints->mayHaveNulls()) {
    for (auto i = 0; i < size; i++) {
      values.push_back(ints->valueAt(start + i));
    }
  } else {
    for (auto i = 0; i < size; i++) {
      if (!ints->isNullAt(start + i)) {
        values.push_back(ints->valueAt(start + i));
      } else if (!hasNull) {
        hasNull = true;
      }
    }
  }

  return finishInFilter(std::move(values), hasNull, negated);
}

// Builds an int64 IN filter from a list of single-row constant vectors (the
// varargs `in(col, a, b, c, ...)` elements), widening from the integral element
// type 'T'. Counterpart to the range-based toInt64In above.
template <typename T>
std::unique_ptr<common::Filter> toInt64In(
    const std::vector<VectorPtr>& constants,
    bool negated) {
  std::vector<int64_t> values;
  values.reserve(constants.size());
  bool hasNull = false;
  for (const auto& constant : constants) {
    if (constant->isNullAt(0)) {
      hasNull = true;
    } else {
      values.push_back(singleValue<T>(constant));
    }
  }
  return finishInFilter(std::move(values), hasNull, negated);
}

// Builds a string IN filter from the [start, start + size) slice of 'vector'
// (the `in(col, <ARRAY(VARCHAR) constant>)` elements).
std::unique_ptr<common::Filter> toVarcharIn(
    const VectorPtr& vector,
    vector_size_t start,
    vector_size_t size,
    bool negated) {
  auto strings = vector->as<SimpleVector<StringView>>();
  std::vector<std::string> values;
  values.reserve(size);
  bool hasNull = false;
  for (auto i = 0; i < size; i++) {
    if (strings->isNullAt(start + i)) {
      hasNull = true;
    } else {
      values.push_back(std::string(strings->valueAt(start + i)));
    }
  }
  return finishInFilter(std::move(values), hasNull, negated);
}

// Builds a string IN filter from a list of single-row constant vectors (the
// varargs `in(col, a, b, c, ...)` elements). Counterpart to the slice-based
// toVarcharIn above.
std::unique_ptr<common::Filter> toVarcharIn(
    const std::vector<VectorPtr>& constants,
    bool negated) {
  std::vector<std::string> values;
  values.reserve(constants.size());
  bool hasNull = false;
  for (const auto& constant : constants) {
    if (constant->isNullAt(0)) {
      hasNull = true;
    } else {
      values.push_back(std::string(singleValue<StringView>(constant)));
    }
  }
  return finishInFilter(std::move(values), hasNull, negated);
}

} // namespace

std::shared_ptr<ExprToSubfieldFilterParser> ExprToSubfieldFilterParser::parser_;

namespace {
const auto& functionKindNames() {
  static const folly::
      F14FastMap<DefaultSubfieldFilterParser::FunctionKind, std::string_view>
          kNames = {
              {FunctionKind::kEqual, "EQUAL"},
              {FunctionKind::kNotEqual, "NOT_EQUAL"},
              {FunctionKind::kLessThan, "LESS_THAN"},
              {FunctionKind::kLessThanOrEqual, "LESS_THAN_OR_EQUAL"},
              {FunctionKind::kGreaterThan, "GREATER_THAN"},
              {FunctionKind::kGreaterThanOrEqual, "GREATER_THAN_OR_EQUAL"},
              {FunctionKind::kBetween, "BETWEEN"},
              {FunctionKind::kIn, "IN"},
              {FunctionKind::kIsNull, "IS_NULL"},
              {FunctionKind::kIsNotNull, "IS_NOT_NULL"},
              {FunctionKind::kNot, "NOT"},
              {FunctionKind::kRand, "RAND"},
          };
  return kNames;
}
} // namespace

VELOX_DEFINE_EMBEDDED_ENUM_NAME(
    DefaultSubfieldFilterParser,
    FunctionKind,
    functionKindNames)

std::optional<DefaultSubfieldFilterParser::FunctionKind>
DefaultSubfieldFilterParser::functionKind(
    const core::CallTypedExpr& call) const {
  if (auto it = functions_.find(call.name()); it != functions_.end()) {
    return it->second;
  }
  return std::nullopt;
}

bool DefaultSubfieldFilterParser::is(
    const core::ITypedExpr& expr,
    FunctionKind kind) const {
  return expr.isCallKind() &&
      functionKind(*expr.asUnchecked<core::CallTypedExpr>()) == kind;
}

bool DefaultSubfieldFilterParser::isNegation(
    const core::CallTypedExpr& call) const {
  return is(call, FunctionKind::kNot);
}

namespace {

// Returns the fraction of rows 'rand() < rate' keeps. A null comparison keeps
// no rows. NaN is greater than any other value.
double fractionKept(const core::ConstantTypedExpr& rate) {
  if (rate.isNull()) {
    return 0.0;
  }
  const auto value = rate.hasValueVector()
      ? rate.valueVector()->asChecked<SimpleVector<double>>()->valueAt(0)
      : rate.value().value<double>();
  return std::isnan(value) ? 1.0 : std::clamp(value, 0.0, 1.0);
}

} // namespace

std::optional<double> DefaultSubfieldFilterParser::sampleRate(
    const core::CallTypedExpr& call) const {
  if (!is(call, FunctionKind::kLessThan)) {
    return std::nullopt;
  }
  VELOX_CHECK_EQ(call.inputs().size(), 2);
  const auto& rand = call.inputs()[0];
  const auto& rate = call.inputs()[1];
  const bool isUnseededRand =
      is(*rand, FunctionKind::kRand) && rand->inputs().empty();
  if (isUnseededRand && rate->isConstantKind()) {
    return fractionKept(*rate->asUnchecked<core::ConstantTypedExpr>());
  }
  return std::nullopt;
}

namespace {

// Returns 'subfield' and 'filter', or std::nullopt if 'filter' is null.
std::optional<std::pair<common::Subfield, std::unique_ptr<common::Filter>>>
tryMakePair(common::Subfield subfield, std::unique_ptr<common::Filter> filter) {
  if (filter == nullptr) {
    return std::nullopt;
  }
  return std::make_pair(std::move(subfield), std::move(filter));
}

} // namespace

std::optional<std::pair<common::Subfield, std::unique_ptr<common::Filter>>>
DefaultSubfieldFilterParser::toSubfieldFilter(
    const core::ITypedExpr& expr,
    core::ExpressionEvaluator* evaluator,
    bool negated) const {
  if (expr.type()->isBoolean()) {
    if (auto subfield = toSubfield(expr)) {
      return tryMakePair(
          std::move(*subfield), common::Filter::boolEqual(!negated));
    }
  }

  if (expr.isCallKind()) {
    return callToSubfieldFilter(
        *expr.asUnchecked<core::CallTypedExpr>(), evaluator, negated);
  }
  return std::nullopt;
}

namespace {

core::CallTypedExprPtr replaceInputs(
    const core::CallTypedExpr* call,
    std::vector<core::TypedExprPtr>&& inputs) {
  return std::make_shared<core::CallTypedExpr>(
      call->type(), std::move(inputs), call->name());
}

core::TypedExprPtr extractFilters(
    const ExprToSubfieldFilterParser& parser,
    const core::TypedExprPtr& expr,
    core::ExpressionEvaluator* evaluator,
    bool negated,
    common::SubfieldFilters& filters,
    double& sampleRate) {
  common::Filter* oldFilter = nullptr;
  try {
    if (auto subfieldAndFilter =
            parser.toSubfieldFilter(*expr, evaluator, negated)) {
      auto& [subfield, filter] = subfieldAndFilter.value();
      if (auto it = filters.find(subfield); it != filters.end()) {
        oldFilter = it->second.get();
        filter = filter->mergeWith(oldFilter);
      }
      filters.insert_or_assign(std::move(subfield), std::move(filter));
      return nullptr;
    }
  } catch (const VeloxException&) {
    LOG(WARNING) << "Unexpected failure when extracting filter for: "
                 << expr->toString();
    if (oldFilter) {
      LOG(WARNING) << "Merging with " << oldFilter->toString();
    }
  }

  if (!expr->isCallKind()) {
    return expr;
  }
  const auto* call = expr->asUnchecked<core::CallTypedExpr>();

  if (parser.isNegation(*call)) {
    auto inner = extractFilters(
        parser, call->inputs()[0], evaluator, !negated, filters, sampleRate);
    return inner ? replaceInputs(call, {inner}) : nullptr;
  }

  if ((call->name() == expression::kAnd && !negated) ||
      (call->name() == expression::kOr && negated)) {
    std::vector<core::TypedExprPtr> args;
    args.reserve(call->inputs().size());
    for (const auto& input : call->inputs()) {
      if (auto arg = extractFilters(
              parser, input, evaluator, negated, filters, sampleRate)) {
        args.push_back(std::move(arg));
      }
      // If extractFilters returns nullptr, it means
      // everything in input is converted to filters.
    }
    if (args.empty()) {
      return nullptr;
    }
    if (args.size() == 1) {
      return std::move(args[0]);
    }
    return replaceInputs(call, std::move(args));
  }

  if ((call->name() == expression::kAnd && negated) ||
      (call->name() == expression::kOr && !negated)) {
    std::vector<std::unique_ptr<common::Filter>> disjuncts;
    common::Subfield subfield;

    for (const auto& input : call->inputs()) {
      common::SubfieldFilters tmpFilters;
      double tmpSampleRate = 1;
      auto tmpRemaining = extractFilters(
          parser, input, evaluator, negated, tmpFilters, tmpSampleRate);

      if (tmpRemaining != nullptr || tmpSampleRate != 1 ||
          tmpFilters.size() != 1) {
        disjuncts.clear();
        break;
      }

      if (disjuncts.empty()) {
        subfield = tmpFilters.begin()->first.clone();
      } else if (!(subfield == tmpFilters.begin()->first)) {
        disjuncts.clear();
        break;
      }

      disjuncts.push_back(tmpFilters.begin()->second->clone());
    }

    if (!disjuncts.empty()) {
      auto filter = common::Filter::makeOr(std::move(disjuncts));

      if (filter == nullptr) {
        return expr;
      }

      auto it = filters.find(subfield);
      if (it != filters.end()) {
        filter = filter->mergeWith(it->second.get());
      }

      filters.insert_or_assign(std::move(subfield), std::move(filter));

      return nullptr;
    }
  }

  if (!negated) {
    if (auto rate = parser.sampleRate(*call)) {
      sampleRate *= *rate;
      return nullptr;
    }
  }

  return expr;
}
} // namespace

core::TypedExprPtr ExprToSubfieldFilterParser::extractFilters(
    const core::TypedExprPtr& expr,
    core::ExpressionEvaluator* evaluator,
    common::SubfieldFilters& filters,
    double& sampleRate) {
  if (expr == nullptr) {
    return nullptr;
  }
  return exec::extractFilters(
      *getInstance(), expr, evaluator, /*negated=*/false, filters, sampleRate);
}

std::optional<common::Subfield> DefaultSubfieldFilterParser::toSubfield(
    const core::ITypedExpr& field) const {
  std::vector<std::unique_ptr<common::Subfield::PathElement>> path;
  for (const auto* current = &field;;) {
    if (current->isFieldAccessKind()) {
      path.push_back(
          std::make_unique<common::Subfield::NestedField>(
              current->asUnchecked<core::FieldAccessTypedExpr>()->name()));
    } else if (current->isDereferenceKind()) {
      const auto& name =
          current->asUnchecked<core::DereferenceTypedExpr>()->name();
      // When the field name is empty string, it typically means that the
      // field name was not set in the parent type.
      if (name.empty()) {
        return std::nullopt;
      }
      path.push_back(std::make_unique<common::Subfield::NestedField>(name));
    } else if (!current->isInputKind()) {
      return std::nullopt;
    } else {
      break;
    }

    if (current->inputs().empty()) {
      break;
    }
    if (current->inputs().size() != 1) {
      return std::nullopt;
    }
    current = current->inputs()[0].get();
    if (current == nullptr) {
      return std::nullopt;
    }
  }
  std::reverse(path.begin(), path.end());
  return common::Subfield(std::move(path));
}

namespace {

// Creates an equal subfield filter against the given constant.
std::unique_ptr<common::Filter> makeEqualFilter(
    const core::TypedExprPtr& valueExpr,
    core::ExpressionEvaluator* evaluator) {
  auto value = toConstant(valueExpr, evaluator);
  if (!value) {
    return nullptr;
  }
  if (value->isNullAt(0)) {
    return std::make_unique<common::AlwaysFalse>();
  }
  switch (value->typeKind()) {
    case TypeKind::BOOLEAN:
      return common::Filter::boolEqual(singleValue<bool>(value));
    case TypeKind::TINYINT:
      return common::Filter::equal(singleValue<int8_t>(value));
    case TypeKind::SMALLINT:
      return common::Filter::equal(singleValue<int16_t>(value));
    case TypeKind::INTEGER:
      return common::Filter::equal(singleValue<int32_t>(value));
    case TypeKind::BIGINT:
      return common::Filter::equal(singleValue<int64_t>(value));
    case TypeKind::HUGEINT:
      return common::Filter::equalHugeint(singleValue<int128_t>(value));
    case TypeKind::VARCHAR:
      return common::Filter::equal(std::string(singleValue<StringView>(value)));
    case TypeKind::TIMESTAMP:
      return common::Filter::equal(singleValue<Timestamp>(value));
    default:
      return nullptr;
  }
}

// Creates a greater-than subfield filter against the given constant.
std::unique_ptr<common::Filter> makeGreaterThanFilter(
    const core::TypedExprPtr& lowerExpr,
    core::ExpressionEvaluator* evaluator) {
  auto lower = toConstant(lowerExpr, evaluator);
  if (!lower) {
    return nullptr;
  }
  if (lower->isNullAt(0)) {
    return std::make_unique<common::AlwaysFalse>();
  }
  switch (lower->typeKind()) {
    case TypeKind::TINYINT:
      return common::Filter::greaterThan(singleValue<int8_t>(lower));
    case TypeKind::SMALLINT:
      return common::Filter::greaterThan(singleValue<int16_t>(lower));
    case TypeKind::INTEGER:
      return common::Filter::greaterThan(singleValue<int32_t>(lower));
    case TypeKind::BIGINT:
      return common::Filter::greaterThan(singleValue<int64_t>(lower));
    case TypeKind::HUGEINT:
      return common::Filter::greaterThanHugeint(singleValue<int128_t>(lower));
    case TypeKind::DOUBLE:
      return common::Filter::greaterThanDouble(singleValue<double>(lower));
    case TypeKind::REAL:
      return common::Filter::greaterThanFloat(singleValue<float>(lower));
    case TypeKind::VARCHAR:
      return common::Filter::greaterThan(
          std::string(singleValue<StringView>(lower)));
    case TypeKind::TIMESTAMP:
      return common::Filter::greaterThan(singleValue<Timestamp>(lower));
    default:
      return nullptr;
  }
}

// Creates a less-than subfield filter against the given constant.
std::unique_ptr<common::Filter> makeLessThanFilter(
    const core::TypedExprPtr& upperExpr,
    core::ExpressionEvaluator* evaluator) {
  auto upper = toConstant(upperExpr, evaluator);
  if (!upper) {
    return nullptr;
  }
  if (upper->isNullAt(0)) {
    return std::make_unique<common::AlwaysFalse>();
  }
  switch (upper->typeKind()) {
    case TypeKind::TINYINT:
      return common::Filter::lessThan(singleValue<int8_t>(upper));
    case TypeKind::SMALLINT:
      return common::Filter::lessThan(singleValue<int16_t>(upper));
    case TypeKind::INTEGER:
      return common::Filter::lessThan(singleValue<int32_t>(upper));
    case TypeKind::BIGINT:
      return common::Filter::lessThan(singleValue<int64_t>(upper));
    case TypeKind::HUGEINT:
      return common::Filter::lessThanHugeint(singleValue<int128_t>(upper));
    case TypeKind::DOUBLE:
      return common::Filter::lessThanDouble(singleValue<double>(upper));
    case TypeKind::REAL:
      return common::Filter::lessThanFloat(singleValue<float>(upper));
    case TypeKind::VARCHAR:
      return common::Filter::lessThan(
          std::string(singleValue<StringView>(upper)));
    case TypeKind::TIMESTAMP:
      return common::Filter::lessThan(singleValue<Timestamp>(upper));
    default:
      return nullptr;
  }
}

// Creates a less-than-or-equal subfield filter against the given constant.
std::unique_ptr<common::Filter> makeLessThanOrEqualFilter(
    const core::TypedExprPtr& upperExpr,
    core::ExpressionEvaluator* evaluator) {
  auto upper = toConstant(upperExpr, evaluator);
  if (!upper) {
    return nullptr;
  }
  if (upper->isNullAt(0)) {
    return std::make_unique<common::AlwaysFalse>();
  }
  switch (upper->typeKind()) {
    case TypeKind::TINYINT:
      return common::Filter::lessThanOrEqual(singleValue<int8_t>(upper));
    case TypeKind::SMALLINT:
      return common::Filter::lessThanOrEqual(singleValue<int16_t>(upper));
    case TypeKind::INTEGER:
      return common::Filter::lessThanOrEqual(singleValue<int32_t>(upper));
    case TypeKind::BIGINT:
      return common::Filter::lessThanOrEqual(singleValue<int64_t>(upper));
    case TypeKind::HUGEINT:
      return common::Filter::lessThanOrEqualHugeint(
          singleValue<int128_t>(upper));
    case TypeKind::DOUBLE:
      return common::Filter::lessThanOrEqualDouble(singleValue<double>(upper));
    case TypeKind::REAL:
      return common::Filter::lessThanOrEqualFloat(singleValue<float>(upper));
    case TypeKind::VARCHAR:
      return common::Filter::lessThanOrEqual(
          std::string(singleValue<StringView>(upper)));
    case TypeKind::TIMESTAMP:
      return common::Filter::lessThanOrEqual(singleValue<Timestamp>(upper));
    default:
      return nullptr;
  }
}

// Creates a greater-than-or-equal subfield filter against the given constant.
std::unique_ptr<common::Filter> makeGreaterThanOrEqualFilter(
    const core::TypedExprPtr& lowerExpr,
    core::ExpressionEvaluator* evaluator) {
  auto lower = toConstant(lowerExpr, evaluator);
  if (!lower) {
    return nullptr;
  }
  if (lower->isNullAt(0)) {
    return std::make_unique<common::AlwaysFalse>();
  }
  switch (lower->typeKind()) {
    case TypeKind::TINYINT:
      return common::Filter::greaterThanOrEqual(singleValue<int8_t>(lower));
    case TypeKind::SMALLINT:
      return common::Filter::greaterThanOrEqual(singleValue<int16_t>(lower));
    case TypeKind::INTEGER:
      return common::Filter::greaterThanOrEqual(singleValue<int32_t>(lower));
    case TypeKind::BIGINT:
      return common::Filter::greaterThanOrEqual(singleValue<int64_t>(lower));
    case TypeKind::HUGEINT:
      return common::Filter::greaterThanOrEqualHugeint(
          singleValue<int128_t>(lower));
    case TypeKind::DOUBLE:
      return common::Filter::greaterThanOrEqualDouble(
          singleValue<double>(lower));
    case TypeKind::REAL:
      return common::Filter::greaterThanOrEqualFloat(singleValue<float>(lower));
    case TypeKind::VARCHAR:
      return common::Filter::greaterThanOrEqual(
          std::string(singleValue<StringView>(lower)));
    case TypeKind::TIMESTAMP:
      return common::Filter::greaterThanOrEqual(singleValue<Timestamp>(lower));
    default:
      return nullptr;
  }
}

// Creates a non-equal subfield filter against the given constant.
std::unique_ptr<common::Filter> makeNotEqualFilter(
    const core::TypedExprPtr& valueExpr,
    core::ExpressionEvaluator* evaluator) {
  auto value = toConstant(valueExpr, evaluator);
  if (!value) {
    return nullptr;
  }
  if (value->isNullAt(0)) {
    return std::make_unique<common::AlwaysFalse>();
  }

  auto lessThanFilter = makeLessThanFilter(valueExpr, evaluator);
  if (!lessThanFilter) {
    return nullptr;
  }

  auto greaterThanFilter = makeGreaterThanFilter(valueExpr, evaluator);
  if (!greaterThanFilter) {
    return nullptr;
  }

  const auto typeKind = value->typeKind();

  if (typeKind == TypeKind::TINYINT || typeKind == TypeKind::SMALLINT ||
      typeKind == TypeKind::INTEGER || typeKind == TypeKind::BIGINT) {
    if (lessThanFilter->is(common::FilterKind::kAlwaysFalse)) {
      return greaterThanFilter;
    }
    if (greaterThanFilter->is(common::FilterKind::kAlwaysFalse)) {
      return lessThanFilter;
    }
    VELOX_CHECK(lessThanFilter->is(common::FilterKind::kBigintRange));
    VELOX_CHECK(greaterThanFilter->is(common::FilterKind::kBigintRange));
    const auto excluded =
        lessThanFilter->as<common::BigintRange>()->upper() + 1;
    return std::make_unique<common::NegatedBigintRange>(
        excluded, excluded, false);
  }

  VELOX_NYI_CHECK_NE(typeKind, TypeKind::HUGEINT);
  if (lessThanFilter->is(common::FilterKind::kAlwaysFalse) ||
      lessThanFilter->is(common::FilterKind::kIsNull)) {
    return greaterThanFilter;
  }
  if (greaterThanFilter->is(common::FilterKind::kAlwaysFalse) ||
      greaterThanFilter->is(common::FilterKind::kIsNull)) {
    return lessThanFilter;
  }
  std::vector<std::unique_ptr<common::Filter>> filters;
  filters.emplace_back(std::move(lessThanFilter));
  filters.emplace_back(std::move(greaterThanFilter));

  return std::make_unique<common::MultiRange>(std::move(filters), false);
}

// Creates an in subfield filter against the given vector.
std::unique_ptr<common::Filter> makeInFilter(
    const core::TypedExprPtr& expr,
    core::ExpressionEvaluator* evaluator,
    bool negated) {
  auto vector = toConstant(expr, evaluator);
  if (!vector) {
    return nullptr;
  }
  VELOX_CHECK(vector->type()->isArray());

  auto arrayVector = vector->valueVector()->as<ArrayVector>();
  auto index = vector->as<ConstantVector<ComplexType>>()->index();
  auto offset = arrayVector->offsetAt(index);
  auto size = arrayVector->sizeAt(index);
  auto elements = arrayVector->elements();

  auto elementType = arrayVector->type()->asArray().elementType();
  switch (elementType->kind()) {
    case TypeKind::TINYINT:
      return toInt64In<int8_t>(elements, offset, size, negated);
    case TypeKind::SMALLINT:
      return toInt64In<int16_t>(elements, offset, size, negated);
    case TypeKind::INTEGER:
      return toInt64In<int32_t>(elements, offset, size, negated);
    case TypeKind::BIGINT:
      return toInt64In<int64_t>(elements, offset, size, negated);
    case TypeKind::VARCHAR:
      return toVarcharIn(elements, offset, size, negated);
    default:
      VELOX_UNREACHABLE();
  }
}

// Creates an in subfield filter from 'valueExprs', each a constant of the
// column type. Returns nullptr if an element is not constant-foldable. The
// caller guarantees the element type has a subfield IN filter.
std::unique_ptr<common::Filter> makeVarargsInFilter(
    std::span<const core::TypedExprPtr> valueExprs,
    core::ExpressionEvaluator* evaluator,
    bool negated) {
  VELOX_CHECK(!valueExprs.empty());
  const auto kind = valueExprs[0]->type()->kind();

  std::vector<VectorPtr> constants;
  constants.reserve(valueExprs.size());
  for (const auto& expr : valueExprs) {
    auto constant = toConstant(expr, evaluator);
    if (!constant) {
      return nullptr;
    }
    constants.push_back(std::move(constant));
  }

  switch (kind) {
    case TypeKind::TINYINT:
      return toInt64In<int8_t>(constants, negated);
    case TypeKind::SMALLINT:
      return toInt64In<int16_t>(constants, negated);
    case TypeKind::INTEGER:
      return toInt64In<int32_t>(constants, negated);
    case TypeKind::BIGINT:
      return toInt64In<int64_t>(constants, negated);
    case TypeKind::VARCHAR:
      return toVarcharIn(constants, negated);
    default:
      VELOX_UNREACHABLE();
  }
}

// Creates a between subfield filter against the given lower and upper
// bounds.
std::unique_ptr<common::Filter> makeBetweenFilter(
    const core::TypedExprPtr& lowerExpr,
    const core::TypedExprPtr& upperExpr,
    core::ExpressionEvaluator* evaluator,
    bool negated) {
  auto lower = toConstant(lowerExpr, evaluator);
  if (!lower) {
    return nullptr;
  }
  auto upper = toConstant(upperExpr, evaluator);
  if (!upper) {
    return nullptr;
  }
  switch (lower->typeKind()) {
    case TypeKind::INTEGER:
      if (negated) {
        return common::Filter::notBetween(
            singleValue<int32_t>(lower), singleValue<int32_t>(upper));
      }
      return common::Filter::between(
          singleValue<int32_t>(lower), singleValue<int32_t>(upper));
    case TypeKind::BIGINT:
      if (negated) {
        return common::Filter::notBetween(
            singleValue<int64_t>(lower), singleValue<int64_t>(upper));
      }
      return common::Filter::between(
          singleValue<int64_t>(lower), singleValue<int64_t>(upper));
    case TypeKind::DOUBLE:
      return negated
          ? nullptr
          : common::Filter::betweenDouble(
                singleValue<double>(lower), singleValue<double>(upper));
    case TypeKind::REAL:
      return negated
          ? nullptr
          : common::Filter::betweenFloat(
                singleValue<float>(lower), singleValue<float>(upper));
    case TypeKind::VARCHAR:
      if (negated) {
        return common::Filter::notBetween(
            std::string(singleValue<StringView>(lower)),
            std::string(singleValue<StringView>(upper)));
      }
      return common::Filter::between(
          std::string(singleValue<StringView>(lower)),
          std::string(singleValue<StringView>(upper)));
    case TypeKind::TIMESTAMP:
      return negated
          ? nullptr
          : common::Filter::between(
                singleValue<Timestamp>(lower), singleValue<Timestamp>(upper));
    default:
      return nullptr;
  }
}

// True if 'kind' is an IN-list element type for which a subfield filter is
// built (string BytesValues or widened-int BigintValues).
bool isSupportedInElementKind(TypeKind kind) {
  return kind == TypeKind::VARCHAR || kind == TypeKind::TINYINT ||
      kind == TypeKind::SMALLINT || kind == TypeKind::INTEGER ||
      kind == TypeKind::BIGINT;
}

// Creates the filter for 'in' with the arguments after the column, or for NOT
// 'in' if 'negated' is true. Arguments of the column's kind are the varargs
// form 'in(col, a, b, c, ...)'; otherwise it is 'in(col, <ARRAY(colType)
// constant>)'.
std::unique_ptr<common::Filter> makeInListFilter(
    std::span<const core::TypedExprPtr> values,
    TypeKind elementKind,
    core::ExpressionEvaluator* evaluator,
    bool negated) {
  const auto& listType = values[0]->type();
  if (listType->kind() == elementKind) {
    return makeVarargsInFilter(values, evaluator, negated);
  }
  if (listType->isUnknown()) {
    return std::make_unique<common::AlwaysFalse>();
  }
  VELOX_CHECK(listType->isArray());
  if (listType->childAt(0)->isUnknown()) {
    return std::make_unique<common::AlwaysFalse>();
  }
  return makeInFilter(values[0], evaluator, negated);
}

// Creates the filter for 'field <comparison> valueExpr'.
std::unique_ptr<common::Filter> makeComparisonFilter(
    ComparisonKind comparison,
    const core::TypedExprPtr& valueExpr,
    core::ExpressionEvaluator* evaluator) {
  switch (comparison) {
    case ComparisonKind::kEq:
      return makeEqualFilter(valueExpr, evaluator);
    case ComparisonKind::kNeq:
      return makeNotEqualFilter(valueExpr, evaluator);
    case ComparisonKind::kLt:
      return makeLessThanFilter(valueExpr, evaluator);
    case ComparisonKind::kLte:
      return makeLessThanOrEqualFilter(valueExpr, evaluator);
    case ComparisonKind::kGt:
      return makeGreaterThanFilter(valueExpr, evaluator);
    case ComparisonKind::kGte:
      return makeGreaterThanOrEqualFilter(valueExpr, evaluator);
  }
  VELOX_UNREACHABLE();
}

} // namespace

std::optional<std::pair<common::Subfield, std::unique_ptr<common::Filter>>>
DefaultSubfieldFilterParser::callToSubfieldFilter(
    const core::CallTypedExpr& call,
    core::ExpressionEvaluator* evaluator,
    bool negated) const {
  if (call.inputs().empty()) {
    return std::nullopt;
  }
  const auto callKind = functionKind(call);
  if (!callKind.has_value()) {
    return std::nullopt;
  }

  const auto* leftSide = call.inputs()[0].get();
  VELOX_CHECK_NOT_NULL(leftSide);

  if (auto kind = comparisonKind(*callKind)) {
    VELOX_CHECK_EQ(call.inputs().size(), 2);
    if (negated) {
      *kind = negateComparison(*kind);
    }

    const auto& left = call.inputs()[0];
    const auto& right = call.inputs()[1];
    const auto sides = {
        std::tuple{left, right, *kind},
        std::tuple{right, left, flipComparison(*kind)},
    };
    for (const auto& [field, value, comparison] : sides) {
      auto cast = unwrapIntegralWideningCast(field.get());
      if (!cast.has_value()) {
        continue;
      }
      auto subfield = toSubfield(*cast->sourceExpr);
      if (!subfield.has_value()) {
        continue;
      }
      if (auto filter = makeIntegralWideningCastFilter(
              *cast, value, comparison, evaluator)) {
        return std::make_pair(std::move(*subfield), std::move(filter));
      }
    }
    if (auto subfield = toSubfield(*left)) {
      return tryMakePair(
          std::move(*subfield), makeComparisonFilter(*kind, right, evaluator));
    }
  } else if (callKind == FunctionKind::kBetween) {
    VELOX_CHECK_EQ(call.inputs().size(), 3);
    if (auto subfield = toSubfield(*leftSide)) {
      return tryMakePair(
          std::move(*subfield),
          makeBetweenFilter(
              call.inputs()[1], call.inputs()[2], evaluator, negated));
    }
  } else if (callKind == FunctionKind::kIn) {
    const auto elementKind = leftSide->type()->kind();
    VELOX_CHECK_GE(call.inputs().size(), 2);
    if (!isSupportedInElementKind(elementKind)) {
      return std::nullopt;
    }
    if (auto subfield = toSubfield(*leftSide)) {
      return tryMakePair(
          std::move(*subfield),
          makeInListFilter(
              std::span<const core::TypedExprPtr>(call.inputs()).subspan(1),
              elementKind,
              evaluator,
              negated));
    }
  } else if (
      callKind == FunctionKind::kIsNull ||
      callKind == FunctionKind::kIsNotNull) {
    if (auto subfield = toSubfield(*leftSide)) {
      if (negated == (callKind == FunctionKind::kIsNull)) {
        return tryMakePair(std::move(*subfield), common::Filter::isNotNull());
      }
      return tryMakePair(std::move(*subfield), common::Filter::isNull());
    }
  }
  return std::nullopt;
}

} // namespace facebook::velox::exec
