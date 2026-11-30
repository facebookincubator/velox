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

#include <span>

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

// True if 'kind' is an IN-list element type for which a subfield filter is
// built (string BytesValues or widened-int BigintValues).
bool isSupportedInElementKind(TypeKind kind) {
  return kind == TypeKind::VARCHAR || kind == TypeKind::TINYINT ||
      kind == TypeKind::SMALLINT || kind == TypeKind::INTEGER ||
      kind == TypeKind::BIGINT;
}

enum class ComparisonKind { kEq, kNeq, kLt, kLte, kGt, kGte };

std::optional<ComparisonKind> comparisonKind(std::string_view name) {
  if (name == "eq") {
    return ComparisonKind::kEq;
  }
  if (name == "neq") {
    return ComparisonKind::kNeq;
  }
  if (name == "lt") {
    return ComparisonKind::kLt;
  }
  if (name == "lte") {
    return ComparisonKind::kLte;
  }
  if (name == "gt") {
    return ComparisonKind::kGt;
  }
  if (name == "gte") {
    return ComparisonKind::kGte;
  }
  return std::nullopt;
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

bool isPrimitiveIntegralType(const Type* type) {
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
  if (targetType == nullptr || !isPrimitiveIntegralType(targetType)) {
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
        castTargetType == nullptr || !isPrimitiveIntegralType(castSourceType) ||
        !isPrimitiveIntegralType(castTargetType) ||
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

std::shared_ptr<ExprToSubfieldFilterParser>
    ExprToSubfieldFilterParser::parser_ =
        std::make_shared<PrestoExprToSubfieldFilterParser>();

std::optional<std::pair<common::Subfield, std::unique_ptr<common::Filter>>>
ExprToSubfieldFilterParser::leafToSubfieldFilter(
    const core::ITypedExpr& expr,
    core::ExpressionEvaluator* evaluator,
    bool negated) {
  common::Subfield subfield;
  if (expr.type()->isBoolean() && toSubfield(&expr, subfield)) {
    return std::make_pair(
        std::move(subfield), common::Filter::boolEqual(!negated));
  }

  if (expr.isCallKind()) {
    return leafCallToSubfieldFilter(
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

bool isNotExpr(
    const core::TypedExprPtr& expr,
    const core::CallTypedExpr* call,
    core::ExpressionEvaluator* evaluator) {
  if (!call->name().ends_with("not")) {
    return false;
  }
  auto exprs = evaluator->compile(expr);
  VELOX_CHECK_EQ(exprs->size(), 1);
  auto& compiled = exprs->expr(0);
  return compiled->vectorFunction() &&
      compiled->vectorFunction()->getCanonicalName() ==
      FunctionCanonicalName::kNot;
}

double getPrestoSampleRate(
    const core::TypedExprPtr& expr,
    const core::CallTypedExpr* call,
    core::ExpressionEvaluator* evaluator) {
  if (!call->name().ends_with("lt")) {
    return -1;
  }
  VELOX_CHECK_EQ(call->inputs().size(), 2);
  auto exprs = evaluator->compile(expr);
  VELOX_CHECK_EQ(exprs->size(), 1);
  auto& lt = exprs->expr(0);
  if (!(lt->vectorFunction() &&
        lt->vectorFunction()->getCanonicalName() ==
            FunctionCanonicalName::kLt)) {
    return -1;
  }
  auto& rand = lt->inputs()[0];
  if (!(rand->inputs().empty() && rand->vectorFunction() &&
        rand->vectorFunction()->getCanonicalName() ==
            FunctionCanonicalName::kRand)) {
    return -1;
  }
  auto* rate = call->inputs()[1]->asUnchecked<core::ConstantTypedExpr>();
  if (!(rate && rate->type()->isDouble())) {
    return -1;
  }
  return std::max(0.0, std::min(1.0, rate->value().value<double>()));
}

core::TypedExprPtr extractFilters(
    ExprToSubfieldFilterParser& parser,
    const core::TypedExprPtr& expr,
    core::ExpressionEvaluator* evaluator,
    bool negated,
    common::SubfieldFilters& filters,
    double& sampleRate) {
  common::Filter* oldFilter = nullptr;
  try {
    if (auto subfieldAndFilter =
            parser.leafToSubfieldFilter(*expr, evaluator, negated)) {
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

  if (isNotExpr(expr, call, evaluator)) {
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
    double rate = getPrestoSampleRate(expr, call, evaluator);
    if (rate != -1) {
      sampleRate *= rate;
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

// static
bool ExprToSubfieldFilterParser::toSubfield(
    const core::ITypedExpr* field,
    common::Subfield& subfield) {
  std::vector<std::unique_ptr<common::Subfield::PathElement>> path;
  for (auto* current = field;;) {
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
        return false;
      }
      path.push_back(std::make_unique<common::Subfield::NestedField>(name));
    } else if (!current->isInputKind()) {
      return false;
    } else {
      break;
    }

    if (current->inputs().empty()) {
      break;
    }
    if (current->inputs().size() != 1) {
      return false;
    }
    current = current->inputs()[0].get();
    if (current == nullptr) {
      return false;
    }
  }
  std::reverse(path.begin(), path.end());
  subfield = common::Subfield(std::move(path));
  return true;
}

// static
std::unique_ptr<common::Filter> ExprToSubfieldFilterParser::makeNotEqualFilter(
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

// static
std::unique_ptr<common::Filter> ExprToSubfieldFilterParser::makeEqualFilter(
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

// static
std::unique_ptr<common::Filter>
ExprToSubfieldFilterParser::makeGreaterThanFilter(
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

// static
std::unique_ptr<common::Filter> ExprToSubfieldFilterParser::makeLessThanFilter(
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

// static
std::unique_ptr<common::Filter>
ExprToSubfieldFilterParser::makeLessThanOrEqualFilter(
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

// static
std::unique_ptr<common::Filter>
ExprToSubfieldFilterParser::makeGreaterThanOrEqualFilter(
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

// static
std::unique_ptr<common::Filter> ExprToSubfieldFilterParser::makeInFilter(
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

// static
std::unique_ptr<common::Filter> ExprToSubfieldFilterParser::makeVarargsInFilter(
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

// static
std::unique_ptr<common::Filter> ExprToSubfieldFilterParser::makeBetweenFilter(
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

namespace {
std::optional<std::pair<common::Subfield, std::unique_ptr<common::Filter>>>
combine(common::Subfield& subfield, std::unique_ptr<common::Filter>& filter) {
  if (filter != nullptr) {
    return std::make_pair(std::move(subfield), std::move(filter));
  }

  return std::nullopt;
}
} // namespace

std::optional<std::pair<common::Subfield, std::unique_ptr<common::Filter>>>
PrestoExprToSubfieldFilterParser::leafCallToSubfieldFilter(
    const core::CallTypedExpr& call,
    core::ExpressionEvaluator* evaluator,
    bool negated) {
  if (call.inputs().empty()) {
    return std::nullopt;
  }

  const auto* leftSide = call.inputs()[0].get();
  VELOX_CHECK_NOT_NULL(leftSide);

  common::Subfield subfield;
  if (auto kind = comparisonKind(call.name())) {
    if (negated) {
      *kind = negateComparison(*kind);
    }

    auto makeComparisonFilter = [&](ComparisonKind comparison,
                                    const core::TypedExprPtr& valueExpr) {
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
    };

    auto extractThroughIntegralWideningCast =
        [&](const core::ITypedExpr* fieldExpr,
            const core::TypedExprPtr& valueExpr,
            ComparisonKind comparison)
        -> std::optional<
            std::pair<common::Subfield, std::unique_ptr<common::Filter>>> {
      auto cast = unwrapIntegralWideningCast(fieldExpr);
      if (!cast.has_value()) {
        return std::nullopt;
      }

      if (cast->sourceExpr == nullptr) {
        return std::nullopt;
      }
      common::Subfield castSubfield;
      if (!toSubfield(cast->sourceExpr, castSubfield)) {
        return std::nullopt;
      }
      auto filter = makeIntegralWideningCastFilter(
          *cast, valueExpr, comparison, evaluator);
      if (filter == nullptr) {
        return std::nullopt;
      }
      return std::make_pair(std::move(castSubfield), std::move(filter));
    };

    if (auto result = extractThroughIntegralWideningCast(
            leftSide, call.inputs()[1], *kind)) {
      return result;
    }
    const auto* rightSide = call.inputs()[1].get();
    VELOX_CHECK_NOT_NULL(rightSide);
    if (auto result = extractThroughIntegralWideningCast(
            rightSide, call.inputs()[0], flipComparison(*kind))) {
      return result;
    }
    if (toSubfield(leftSide, subfield)) {
      auto filter = makeComparisonFilter(*kind, call.inputs()[1]);
      return combine(subfield, filter);
    }
  } else if (call.name() == "between") {
    if (toSubfield(leftSide, subfield)) {
      auto filter = makeBetweenFilter(
          call.inputs()[1], call.inputs()[2], evaluator, negated);
      return combine(subfield, filter);
    }
  } else if (call.name() == "in") {
    const auto elementKind = leftSide->type()->kind();
    if (isSupportedInElementKind(elementKind) &&
        toSubfield(leftSide, subfield)) {
      const auto& listType = call.inputs()[1]->type();

      // Two encodings. The element kind is a supported scalar, so a second
      // argument of that same kind is the varargs form `in(col, a, b, c, ...)`;
      // otherwise it is the `in(col, <ARRAY(colType) constant>)` form.
      std::unique_ptr<common::Filter> filter;
      if (listType->kind() == elementKind) {
        filter = makeVarargsInFilter(
            std::span<const core::TypedExprPtr>(call.inputs()).subspan(1),
            evaluator,
            negated);
      } else if (listType->isUnknown()) {
        filter = std::make_unique<common::AlwaysFalse>();
      } else {
        VELOX_CHECK(listType->isArray());
        if (listType->childAt(0)->isUnknown()) {
          filter = std::make_unique<common::AlwaysFalse>();
        } else {
          filter = makeInFilter(call.inputs()[1], evaluator, negated);
        }
      }
      if (filter) {
        return combine(subfield, filter);
      }
    }
  } else if (call.name() == "is_null") {
    if (toSubfield(leftSide, subfield)) {
      if (negated) {
        return std::make_pair(std::move(subfield), common::Filter::isNotNull());
      }
      return std::make_pair(std::move(subfield), common::Filter::isNull());
    }
  }
  return std::nullopt;
}

} // namespace facebook::velox::exec
