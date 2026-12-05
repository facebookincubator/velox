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

#include "velox/core/ITypedExpr.h"

#include "velox/common/EnumDefine.h"

namespace facebook::velox::core {

namespace {
const auto& exprKindNames() {
  static const folly::F14FastMap<ExprKind, std::string_view> kNames = {
      {ExprKind::kInput, "INPUT"},
      {ExprKind::kFieldAccess, "FIELD"},
      {ExprKind::kDereference, "DEREFERENCE"},
      {ExprKind::kCall, "CALL"},
      {ExprKind::kCast, "CAST"},
      {ExprKind::kConstant, "CONSTANT"},
      {ExprKind::kConcat, "CONCAT"},
      {ExprKind::kLambda, "LAMBDA"},
  };
  return kNames;
}
} // namespace

VELOX_DEFINE_ENUM_NAME(ExprKind, exprKindNames);

TypedExprPtr ITypedExpr::withInputs(std::vector<TypedExprPtr> inputs) const {
  VELOX_CHECK_EQ(inputs.size(), inputs_.size());
  return withInputsImpl(std::move(inputs));
}

void ITypedExpr::appendToString(std::string& out, ExprToStringContext& /*ctx*/)
    const {
  out += toString();
}

void ITypedExpr::appendWithSharing(std::string& out, ExprToStringContext& ctx)
    const {
  ctx.append(*this, out, [&] { appendToString(out, ctx); });
}

std::string ITypedExpr::toStringWithSharing() const {
  ExprToStringContext ctx;
  ctx.refCounts = ExprDag::countReferences(*this);
  std::string out;
  appendWithSharing(out, ctx);
  return out;
}

size_t ITypedExprHasher::operator()(const ITypedExpr* expr) const {
  return expr->hash();
}

bool ITypedExprComparer::operator()(
    const ITypedExpr* lhs,
    const ITypedExpr* rhs) const {
  return lhs == rhs || *lhs == *rhs;
}

bool ITypedExpr::operator==(const ITypedExpr& other) const {
  if (this == &other) {
    return true;
  }
  EqualityContext ctx;
  return equals(other, ctx);
}

bool ITypedExpr::equals(const ITypedExpr& other, EqualityContext& /*ctx*/)
    const {
  return *this == other;
}

// static
bool ITypedExpr::equal(
    const TypedExprPtr& lhs,
    const TypedExprPtr& rhs,
    EqualityContext& ctx) {
  if (lhs == rhs || ctx.contains({lhs.get(), rhs.get()})) {
    return true;
  }
  if (!lhs->equals(*rhs, ctx)) {
    return false;
  }
  ctx.emplace(lhs.get(), rhs.get());
  return true;
}

bool ITypedExpr::equalInputs(const ITypedExpr& other, EqualityContext& ctx)
    const {
  return std::equal(
      inputs_.begin(),
      inputs_.end(),
      other.inputs_.begin(),
      other.inputs_.end(),
      [&](const TypedExprPtr& lhs, const TypedExprPtr& rhs) {
        return equal(lhs, rhs, ctx);
      });
}

folly::dynamic ITypedExpr::serialize() const {
  SerializeContext ctx;
  ctx.refCounts = ExprDag::countReferences(*this);
  return serializeNode(ctx);
}

folly::dynamic ITypedExpr::serializeNode(SerializeContext& /*ctx*/) const {
  return serialize();
}
} // namespace facebook::velox::core
