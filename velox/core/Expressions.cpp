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
#include "velox/core/Expressions.h"
#include "velox/common/serialization/DeserializationRegistry.h"

#include <folly/hash/Hash.h>

#include "velox/common/Casts.h"
#include "velox/common/encode/Base64.h"
#include "velox/vector/ComplexVector.h"
#include "velox/vector/ConstantVector.h"
#include "velox/vector/SimpleVector.h"
#include "velox/vector/VectorSaver.h"

namespace facebook::velox::core {

namespace {
// The name of a reference to a shared subexpression written before.
constexpr std::string_view kReferenceName{"TypedExprReference"};

TypePtr deserializeType(const folly::dynamic& obj) {
  return ISerializable::deserialize<Type>(obj["type"]);
}

std::vector<TypedExprPtr> deserializeInputs(
    const folly::dynamic& obj,
    ITypedExpr::DeserializeContext& ctx) {
  std::vector<TypedExprPtr> inputs;
  if (const auto* serializedInputs = obj.get_ptr("inputs")) {
    inputs.reserve(serializedInputs->size());
    for (const auto& input : *serializedInputs) {
      inputs.push_back(ITypedExpr::deserialize(input, ctx));
    }
  }
  return inputs;
}

// Reads an expression through the general deserialization registry, as a new
// expression with 'context' as its memory pool.
std::shared_ptr<const ISerializable> deserializeExpr(
    const folly::dynamic& obj,
    void* context) {
  ITypedExpr::DeserializeContext ctx{
      .pool = static_cast<memory::MemoryPool*>(context), .shared = {}};
  return ITypedExpr::deserialize(obj, ctx);
}

using ExprCreator = TypedExprPtr (*)(
    const folly::dynamic& obj,
    ITypedExpr::DeserializeContext& ctx);

template <typename T>
std::pair<std::string_view, ExprCreator> creator() {
  return {T::getClassName(), &T::create};
}

// Creators of the expression classes defined here, by class name.
const folly::F14FastMap<std::string_view, ExprCreator>& exprCreators() {
  static const folly::F14FastMap<std::string_view, ExprCreator> kCreators{
      creator<CallTypedExpr>(),
      creator<CastTypedExpr>(),
      creator<ConcatTypedExpr>(),
      creator<ConstantTypedExpr>(),
      creator<DereferenceTypedExpr>(),
      creator<FieldAccessTypedExpr>(),
      creator<InputTypedExpr>(),
      creator<LambdaTypedExpr>(),
      creator<NullIfTypedExpr>(),
  };
  return kCreators;
}
} // namespace

folly::dynamic ITypedExpr::serializeBase(
    std::string_view name,
    SerializeContext& ctx) const {
  folly::dynamic obj = folly::dynamic::object;
  obj["name"] = name;
  obj["type"] = type_->serialize();

  if (!inputs_.empty()) {
    folly::dynamic serializedInputs = folly::dynamic::array;
    for (const auto& input : inputs_) {
      if (const auto id = ctx.find(*input)) {
        folly::dynamic reference = folly::dynamic::object;
        reference["name"] = kReferenceName;
        reference["id"] = *id;
        serializedInputs.push_back(std::move(reference));
        continue;
      }

      auto serializedInput = input->serializeNode(ctx);
      if (const auto id = ctx.assignIfShared(*input)) {
        serializedInput["id"] = *id;
      }
      serializedInputs.push_back(std::move(serializedInput));
    }

    obj["inputs"] = std::move(serializedInputs);
  }

  return obj;
}

// static
TypedExprPtr ITypedExpr::deserialize(
    const folly::dynamic& obj,
    DeserializeContext& ctx) {
  const auto& name = obj["name"].asString();
  if (name == kReferenceName) {
    const auto id = obj["id"].asInt();
    const auto it = ctx.shared.find(id);
    VELOX_CHECK(
        it != ctx.shared.end(),
        "Reference to an expression not read yet: {}",
        id);
    return it->second;
  }

  const auto it = exprCreators().find(name);
  VELOX_CHECK(it != exprCreators().end(), "Unknown expression: {}", name);
  auto expr = it->second(obj, ctx);

  if (const auto* id = obj.get_ptr("id")) {
    VELOX_CHECK(
        ctx.shared.emplace(id->asInt(), expr).second,
        "Duplicate expression id: {}",
        id->asInt());
  }
  return expr;
}

// static
void ITypedExpr::registerSerDe() {
  for (const auto& [name, _] : exprCreators()) {
    DeserializationWithContextRegistryForSharedPtr().Register(
        std::string{name}, deserializeExpr);
  }
}

void InputTypedExpr::accept(
    const ITypedExprVisitor& visitor,
    ITypedExprVisitorContext& context) const {
  visitor.visit(*this, context);
}

folly::dynamic InputTypedExpr::serializeNode(SerializeContext& ctx) const {
  return ITypedExpr::serializeBase(getClassName(), ctx);
}

// static
TypedExprPtr InputTypedExpr::create(
    const folly::dynamic& obj,
    DeserializeContext& /*ctx*/) {
  auto type = core::deserializeType(obj);

  return std::make_shared<InputTypedExpr>(std::move(type));
}

std::optional<bool> ConstantTypedExpr::toBool() const {
  VELOX_CHECK(
      this->type()->isBoolean(),
      "Expected boolean expression, but got {}",
      this->type()->toString());

  if (!isNull()) {
    return valueVector_ ? valueVector_->as<ConstantVector<bool>>()->valueAt(0)
                        : value_.value<TypeKind::BOOLEAN>();
  }
  return std::nullopt;
}

Variant ConstantTypedExpr::toVariant() const {
  return valueVector_ ? valueVector_->variantAt(0) : value_;
}

void ConstantTypedExpr::accept(
    const ITypedExprVisitor& visitor,
    ITypedExprVisitorContext& context) const {
  visitor.visit(*this, context);
}

folly::dynamic ConstantTypedExpr::serializeNode(SerializeContext& ctx) const {
  auto obj = ITypedExpr::serializeBase(getClassName(), ctx);
  if (valueVector_) {
    std::ostringstream out;
    saveVector(*valueVector_, out);
    auto serializedValue = out.str();
    obj["valueVector"] = encoding::Base64::encode(
        serializedValue.data(), serializedValue.size());
  } else {
    obj["value"] = value_.serialize();
  }

  return obj;
}

// static
TypedExprPtr ConstantTypedExpr::create(
    const folly::dynamic& obj,
    DeserializeContext& ctx) {
  auto type = core::deserializeType(obj);

  if (obj.count("value")) {
    auto value = Variant::create(obj["value"]);
    return std::make_shared<ConstantTypedExpr>(std::move(type), value);
  }

  auto encodedData = obj["valueVector"].asString();
  auto serializedData = encoding::Base64::decode(encodedData);
  std::istringstream dataStream(serializedData);

  return std::make_shared<ConstantTypedExpr>(
      restoreVector(dataStream, ctx.pool));
}

// static
TypedExprPtr ConstantTypedExpr::makeNull(const TypePtr& type) {
  return std::make_shared<core::ConstantTypedExpr>(
      type, Variant::null(type->kind()));
}

std::string ConstantTypedExpr::toString() const {
  if (hasValueVector()) {
    return valueVector_->toString(0);
  }

  return value_.toStringAsVector(type());
}

namespace {

bool equalsImpl(
    const VectorPtr& vector,
    vector_size_t index,
    const Variant& value);

template <TypeKind Kind>
bool equalsNoNulls(
    const VectorPtr& vector,
    vector_size_t index,
    const Variant& value) {
  using T = typename TypeTraits<Kind>::NativeType;

  const auto thisValue = vector->as<SimpleVector<T>>()->valueAt(index);
  const auto otherValue = T(value.value<Kind>());

  const auto& type = vector->type();

  auto result = type->providesCustomComparison()
      ? SimpleVector<T>::comparePrimitiveAscWithCustomComparison(
            type.get(), thisValue, otherValue)
      : SimpleVector<T>::comparePrimitiveAsc(thisValue, otherValue);
  return result == 0;
}

template <>
bool equalsNoNulls<TypeKind::OPAQUE>(
    const VectorPtr& vector,
    vector_size_t index,
    const Variant& value) {
  using T = std::shared_ptr<void>;
  const auto thisValue = vector->as<SimpleVector<T>>()->valueAt(index);
  const auto& otherValue = value.value<TypeKind::OPAQUE>().obj;

  const auto& type = vector->type();

  auto result = type->providesCustomComparison()
      ? SimpleVector<T>::comparePrimitiveAscWithCustomComparison(
            type.get(), thisValue, otherValue)
      : SimpleVector<T>::comparePrimitiveAsc(thisValue, otherValue);
  return result == 0;
}

template <>
bool equalsNoNulls<TypeKind::ARRAY>(
    const VectorPtr& vector,
    vector_size_t index,
    const Variant& value) {
  auto* wrappedVector = vector->wrappedVector();
  VELOX_CHECK_EQ(VectorEncoding::Simple::ARRAY, wrappedVector->encoding());

  auto* arrayVector = wrappedVector->asUnchecked<ArrayVector>();

  index = vector->wrappedIndex(index);

  const auto offset = arrayVector->offsetAt(index);
  const auto size = arrayVector->sizeAt(index);

  const auto& arrayValue = value.value<TypeKind::ARRAY>();
  if (size != arrayValue.size()) {
    return false;
  }

  for (auto i = 0; i < size; ++i) {
    if (!equalsImpl(arrayVector->elements(), offset + i, arrayValue.at(i))) {
      return false;
    }
  }

  return true;
}

template <>
bool equalsNoNulls<TypeKind::MAP>(
    const VectorPtr& vector,
    vector_size_t index,
    const Variant& value) {
  auto* wrappedVector = vector->wrappedVector();
  VELOX_CHECK_EQ(VectorEncoding::Simple::MAP, wrappedVector->encoding());

  auto* mapVector = wrappedVector->asUnchecked<MapVector>();

  index = vector->wrappedIndex(index);

  const auto size = mapVector->sizeAt(index);

  const auto& mapValue = value.value<TypeKind::MAP>();
  if (size != mapValue.size()) {
    return false;
  }

  const auto sortedIndices = mapVector->sortedKeyIndices(index);

  size_t i = 0;
  for (const auto& [key, value] : mapValue) {
    if (!equalsImpl(mapVector->mapKeys(), sortedIndices[i], key)) {
      return false;
    }

    if (!equalsImpl(mapVector->mapValues(), sortedIndices[i], value)) {
      return false;
    }

    ++i;
  }

  return true;
}

template <>
bool equalsNoNulls<TypeKind::ROW>(
    const VectorPtr& vector,
    vector_size_t index,
    const Variant& value) {
  auto* wrappedVector = vector->wrappedVector();
  VELOX_CHECK_EQ(VectorEncoding::Simple::ROW, wrappedVector->encoding());

  auto* rowVector = wrappedVector->asUnchecked<RowVector>();

  index = vector->wrappedIndex(index);

  const auto size = rowVector->type()->size();

  const auto& rowValue = value.value<TypeKind::ROW>();
  if (size != rowValue.size()) {
    return false;
  }

  for (auto i = 0; i < size; ++i) {
    if (rowVector->childAt(i) == nullptr) {
      return false;
    }

    if (!equalsImpl(rowVector->childAt(i), index, rowValue.at(i))) {
      return false;
    }
  }

  return true;
}

bool equalsImpl(
    const VectorPtr& vector,
    vector_size_t index,
    const Variant& value) {
  static constexpr CompareFlags kEqualValueAtFlags =
      CompareFlags::equality(CompareFlags::NullHandlingMode::kNullAsValue);

  bool thisNull = vector->isNullAt(index);
  bool otherNull = value.isNull();

  if (otherNull || thisNull) {
    return BaseVector::compareNulls(thisNull, otherNull, kEqualValueAtFlags)
               .value() == 0;
  }

  return VELOX_DYNAMIC_TYPE_DISPATCH_ALL(
      equalsNoNulls, vector->typeKind(), vector, index, value);
}
} // namespace

bool ConstantTypedExpr::equals(
    const ITypedExpr& other,
    EqualityContext& /*ctx*/) const {
  const auto* casted = dynamic_cast<const ConstantTypedExpr*>(&other);
  if (!casted) {
    return false;
  }

  if (*this->type() != *casted->type()) {
    return false;
  }

  if (this->hasValueVector() != casted->hasValueVector()) {
    return this->hasValueVector()
        ? equalsImpl(this->valueVector_, 0, casted->value_)
        : equalsImpl(casted->valueVector_, 0, this->value_);
  }

  if (this->hasValueVector()) {
    return this->valueVector_->equalValueAt(casted->valueVector_.get(), 0, 0);
  }

  return this->value_ == casted->value_;
}

namespace {

uint64_t hashImpl(const TypePtr& type, const Variant& value);

template <TypeKind Kind>
uint64_t hashImpl(const TypePtr& type, const Variant& value) {
  using T = typename TypeTraits<Kind>::NativeType;

  const auto& v = value.value<Kind>();

  if (type->providesCustomComparison()) {
    return SimpleVector<T>::hashValueAtWithCustomType(type, T(v));
  }

  if constexpr (std::is_floating_point_v<T>) {
    return util::floating_point::NaNAwareHash<T>{}(T(v));
  } else {
    return folly::hasher<T>{}(T(v));
  }
}

template <>
uint64_t hashImpl<TypeKind::OPAQUE>(const TypePtr& type, const Variant& value) {
  return value.hash();
}

template <>
uint64_t hashImpl<TypeKind::ARRAY>(const TypePtr& type, const Variant& value) {
  const auto& arrayValue = value.value<TypeKind::ARRAY>();

  const auto& elementType = type->childAt(0);

  uint64_t hash = BaseVector::kNullHash;
  for (auto i = 0; i < arrayValue.size(); ++i) {
    hash = bits::hashMix(hash, hashImpl(elementType, arrayValue.at(i)));
  }
  return hash;
}

template <>
uint64_t hashImpl<TypeKind::MAP>(const TypePtr& type, const Variant& value) {
  const auto& mapValue = value.value<TypeKind::MAP>();

  const auto& keyType = type->childAt(0);
  const auto& valueType = type->childAt(1);

  uint64_t hash = BaseVector::kNullHash;
  for (const auto& [key, value] : mapValue) {
    const auto keyValueHash =
        bits::hashMix(hashImpl(keyType, key), hashImpl(valueType, value));
    hash = bits::commutativeHashMix(hash, keyValueHash);
  }

  return hash;
}

template <>
uint64_t hashImpl<TypeKind::ROW>(const TypePtr& type, const Variant& value) {
  const auto& rowValue = value.value<TypeKind::ROW>();

  uint64_t hash = BaseVector::kNullHash;
  for (auto i = 0; i < rowValue.size(); ++i) {
    const auto value = hashImpl(type->childAt(i), rowValue.at(i));
    if (i == 0) {
      hash = value;
    } else {
      hash = bits::hashMix(hash, value);
    }
  }
  return hash;
}

uint64_t hashImpl(const TypePtr& type, const Variant& value) {
  if (value.isNull()) {
    return BaseVector::kNullHash;
  }

  return VELOX_DYNAMIC_TYPE_DISPATCH_ALL(hashImpl, type->kind(), type, value);
}

} // namespace

size_t ConstantTypedExpr::localHash() const {
  static const size_t kBaseHash =
      folly::hasher<std::string_view>()(getClassName());

  uint64_t h;

  if (hasValueVector()) {
    h = valueVector_->hashValueAt(0);
  } else {
    h = hashImpl(type(), value_);
  }

  return bits::hashMix(kBaseHash, h);
}

std::string CallTypedExpr::toString() const {
  return toStringWithSharing();
}

void CallTypedExpr::appendToString(std::string& out, ExprToStringContext& ctx)
    const {
  out += name();
  out += "(";
  for (size_t i = 0; i < inputs().size(); ++i) {
    if (i != 0) {
      out += ",";
    }
    inputs().at(i)->appendWithSharing(out, ctx);
  }
  out += ")";
}

void CallTypedExpr::accept(
    const ITypedExprVisitor& visitor,
    ITypedExprVisitorContext& context) const {
  visitor.visit(*this, context);
}

folly::dynamic CallTypedExpr::serializeNode(SerializeContext& ctx) const {
  auto obj = ITypedExpr::serializeBase(getClassName(), ctx);
  obj["functionName"] = name_;
  return obj;
}

// static
TypedExprPtr CallTypedExpr::create(
    const folly::dynamic& obj,
    DeserializeContext& ctx) {
  auto type = core::deserializeType(obj);
  auto inputs = deserializeInputs(obj, ctx);

  return std::make_shared<CallTypedExpr>(
      std::move(type), std::move(inputs), obj["functionName"].asString());
}

TypedExprPtr FieldAccessTypedExpr::withInputsImpl(
    std::vector<TypedExprPtr> inputs) const {
  // A column reference has no inputs.
  if (inputs.empty()) {
    return std::make_shared<FieldAccessTypedExpr>(*this);
  }

  // A field access by name on an input expression.
  return std::make_shared<FieldAccessTypedExpr>(
      type(), std::move(inputs[0]), name_);
}

TypedExprPtr FieldAccessTypedExpr::rewriteInputNames(
    const std::unordered_map<std::string, TypedExprPtr>& mapping) const {
  if (inputs().empty()) {
    auto it = mapping.find(name_);
    return it != mapping.end()
        ? it->second
        : std::make_shared<FieldAccessTypedExpr>(type(), name_);
  }

  auto newInputs = rewriteInputsRecursive(mapping);
  VELOX_CHECK_EQ(1, newInputs.size());
  // Only rewrite name if input in InputTypedExpr. Rewrite in other
  // cases(like dereference) is unsound.
  if (!newInputs[0]->isInputKind()) {
    return std::make_shared<FieldAccessTypedExpr>(type(), newInputs[0], name_);
  }
  auto it = mapping.find(name_);
  auto newName = name_;
  if (it != mapping.end()) {
    if (auto name =
            std::dynamic_pointer_cast<const FieldAccessTypedExpr>(it->second)) {
      newName = name->name();
    }
  }
  return std::make_shared<FieldAccessTypedExpr>(type(), newInputs[0], newName);
}

std::string FieldAccessTypedExpr::toString() const {
  return toStringWithSharing();
}

void FieldAccessTypedExpr::appendToString(
    std::string& out,
    ExprToStringContext& ctx) const {
  std::stringstream ss;
  ss << std::quoted(name(), '"', '"');
  if (inputs().empty()) {
    out += ss.str();
    return;
  }

  inputs()[0]->appendWithSharing(out, ctx);
  out += "[";
  out += ss.str();
  out += "]";
}

void FieldAccessTypedExpr::accept(
    const ITypedExprVisitor& visitor,
    ITypedExprVisitorContext& context) const {
  visitor.visit(*this, context);
}

folly::dynamic FieldAccessTypedExpr::serializeNode(
    SerializeContext& ctx) const {
  auto obj = ITypedExpr::serializeBase(getClassName(), ctx);
  obj["fieldName"] = name_;
  return obj;
}

// static
TypedExprPtr FieldAccessTypedExpr::create(
    const folly::dynamic& obj,
    DeserializeContext& ctx) {
  auto type = core::deserializeType(obj);
  auto inputs = deserializeInputs(obj, ctx);
  VELOX_CHECK_LE(inputs.size(), 1);

  auto name = obj["fieldName"].asString();

  if (inputs.empty()) {
    return std::make_shared<FieldAccessTypedExpr>(std::move(type), name);
  } else {
    return std::make_shared<FieldAccessTypedExpr>(
        std::move(type), std::move(inputs[0]), name);
  }
}

void DereferenceTypedExpr::accept(
    const ITypedExprVisitor& visitor,
    ITypedExprVisitorContext& context) const {
  visitor.visit(*this, context);
}

folly::dynamic DereferenceTypedExpr::serializeNode(
    SerializeContext& ctx) const {
  auto obj = ITypedExpr::serializeBase(getClassName(), ctx);
  obj["fieldIndex"] = index_;
  return obj;
}

// static
TypedExprPtr DereferenceTypedExpr::create(
    const folly::dynamic& obj,
    DeserializeContext& ctx) {
  auto type = core::deserializeType(obj);
  auto inputs = deserializeInputs(obj, ctx);
  VELOX_CHECK_EQ(inputs.size(), 1);

  uint32_t index = obj["fieldIndex"].asInt();

  return std::make_shared<DereferenceTypedExpr>(
      std::move(type), std::move(inputs[0]), index);
}

namespace {
TypePtr toRowType(
    const std::vector<std::string>& names,
    const std::vector<TypedExprPtr>& expressions) {
  std::vector<TypePtr> types;
  types.reserve(expressions.size());
  for (const auto& expr : expressions) {
    types.push_back(expr->type());
  }

  auto namesCopy = names;
  return ROW(std::move(namesCopy), std::move(types));
}
} // namespace

ConcatTypedExpr::ConcatTypedExpr(
    const std::vector<std::string>& names,
    const std::vector<TypedExprPtr>& inputs)
    : ITypedExpr{ExprKind::kConcat, toRowType(names, inputs), inputs} {}

std::string ConcatTypedExpr::toString() const {
  return toStringWithSharing();
}

void ConcatTypedExpr::appendToString(std::string& out, ExprToStringContext& ctx)
    const {
  out += "CONCAT(";
  for (size_t i = 0; i < inputs().size(); ++i) {
    if (i != 0) {
      out += ",";
    }
    inputs().at(i)->appendWithSharing(out, ctx);
  }
  out += ")";
}

void ConcatTypedExpr::accept(
    const ITypedExprVisitor& visitor,
    ITypedExprVisitorContext& context) const {
  visitor.visit(*this, context);
}

folly::dynamic ConcatTypedExpr::serializeNode(SerializeContext& ctx) const {
  return ITypedExpr::serializeBase(getClassName(), ctx);
}

// static
TypedExprPtr ConcatTypedExpr::create(
    const folly::dynamic& obj,
    DeserializeContext& ctx) {
  auto type = core::deserializeType(obj);
  auto inputs = deserializeInputs(obj, ctx);

  return std::make_shared<ConcatTypedExpr>(
      type->asRow().names(), std::move(inputs));
}

TypedExprPtr LambdaTypedExpr::rewriteInputNames(
    const std::unordered_map<std::string, TypedExprPtr>& mapping) const {
  for (const auto& name : signature_->names()) {
    if (mapping.count(name)) {
      VELOX_USER_FAIL("Ambiguous variable: {}", name);
    }
  }
  return std::make_shared<LambdaTypedExpr>(
      signature_, body_->rewriteInputNames(mapping));
}

void LambdaTypedExpr::accept(
    const ITypedExprVisitor& visitor,
    ITypedExprVisitorContext& context) const {
  visitor.visit(*this, context);
}

folly::dynamic LambdaTypedExpr::serializeNode(SerializeContext& ctx) const {
  auto obj = ITypedExpr::serializeBase(getClassName(), ctx);
  obj["signature"] = signature_->serialize();
  // The body is not an input: it is written with sharing of its own.
  obj["body"] = body_->serialize();
  return obj;
}

// static
TypedExprPtr LambdaTypedExpr::create(
    const folly::dynamic& obj,
    DeserializeContext& ctx) {
  auto signature = ISerializable::deserialize<Type>(obj["signature"]);
  DeserializeContext bodyCtx{.pool = ctx.pool, .shared = {}};
  auto body = ITypedExpr::deserialize(obj["body"], bodyCtx);

  return std::make_shared<LambdaTypedExpr>(
      asRowType(signature), std::move(body));
}

std::string CastTypedExpr::toString() const {
  return toStringWithSharing();
}

void CastTypedExpr::appendToString(std::string& out, ExprToStringContext& ctx)
    const {
  out += isTryCast_ ? "try_cast(" : "cast(";
  inputs()[0]->appendWithSharing(out, ctx);
  out += fmt::format(" as {})", type()->toString());
}

void CastTypedExpr::accept(
    const ITypedExprVisitor& visitor,
    ITypedExprVisitorContext& context) const {
  visitor.visit(*this, context);
}

folly::dynamic CastTypedExpr::serializeNode(SerializeContext& ctx) const {
  auto obj = ITypedExpr::serializeBase(getClassName(), ctx);
  obj["isTryCast"] = isTryCast_;
  return obj;
}

// static
TypedExprPtr CastTypedExpr::create(
    const folly::dynamic& obj,
    DeserializeContext& ctx) {
  auto type = core::deserializeType(obj);
  auto inputs = deserializeInputs(obj, ctx);

  return std::make_shared<CastTypedExpr>(
      std::move(type), std::move(inputs), obj["isTryCast"].asBool());
}

NullIfTypedExpr::NullIfTypedExpr(
    TypedExprPtr value,
    TypedExprPtr comparand,
    TypePtr commonType)
    : ITypedExpr{ExprKind::kNullIf, value->type(), {std::move(value), std::move(comparand)}},
      commonType_(std::move(commonType)) {}

TypedExprPtr NullIfTypedExpr::rewriteInputNames(
    const std::unordered_map<std::string, TypedExprPtr>& mapping) const {
  auto newInputs = rewriteInputsRecursive(mapping);
  return std::make_shared<NullIfTypedExpr>(
      std::move(newInputs[0]), std::move(newInputs[1]), commonType_);
}

size_t NullIfTypedExpr::localHash() const {
  static const size_t kBaseHash =
      folly::hasher<std::string_view>()(getClassName());
  return bits::hashMix(kBaseHash, commonType_->hashKind());
}

bool NullIfTypedExpr::equals(const ITypedExpr& other, EqualityContext& ctx)
    const {
  const auto* otherNullIf = dynamic_cast<const NullIfTypedExpr*>(&other);
  if (!otherNullIf) {
    return false;
  }
  return *type() == *otherNullIf->type() &&
      *commonType_ == *otherNullIf->commonType_ &&
      equalInputs(*otherNullIf, ctx);
}

std::string NullIfTypedExpr::toString() const {
  return toStringWithSharing();
}

void NullIfTypedExpr::appendToString(std::string& out, ExprToStringContext& ctx)
    const {
  out += "nullif(";
  inputs()[0]->appendWithSharing(out, ctx);
  out += ", ";
  inputs()[1]->appendWithSharing(out, ctx);
  out += ")";
}

void NullIfTypedExpr::accept(
    const ITypedExprVisitor& visitor,
    ITypedExprVisitorContext& context) const {
  visitor.visit(*this, context);
}

folly::dynamic NullIfTypedExpr::serializeNode(SerializeContext& ctx) const {
  auto obj = ITypedExpr::serializeBase(getClassName(), ctx);
  obj["commonType"] = commonType_->serialize();
  return obj;
}

// static
TypedExprPtr NullIfTypedExpr::create(
    const folly::dynamic& obj,
    DeserializeContext& ctx) {
  auto type = core::deserializeType(obj);
  auto inputs = deserializeInputs(obj, ctx);
  auto commonType = ISerializable::deserialize<Type>(obj["commonType"]);

  VELOX_CHECK_EQ(inputs.size(), 2);
  return std::make_shared<NullIfTypedExpr>(
      std::move(inputs[0]), std::move(inputs[1]), std::move(commonType));
}

} // namespace facebook::velox::core
