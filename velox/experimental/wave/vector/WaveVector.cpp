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

#include "velox/experimental/wave/vector/WaveVector.h"

#include <gflags/gflags.h>

#include <atomic>

#include "velox/common/base/SimdUtil.h"
#include "velox/experimental/wave/common/Cuda.h"
#include "velox/experimental/wave/common/StringView.h"
#include "velox/vector/ComplexVector.h"
#include "velox/vector/FlatVector.h"
#include "velox/vector/VectorTypeUtils.h"

DEFINE_int64(
    wave_max_string_copy_bytes,
    1LL << 30,
    "Maximum bytes of device memory referenced by the strings of a vector "
    "that are copied to host when making a Velox vector");

namespace facebook::velox::wave {

static_assert(sizeof(StringView) == sizeof(velox::StringView));

template <TypeKind Kind>
static int32_t kindSize() {
  return sizeof(typename KindToFlatVector<Kind>::WrapperType);
}

int32_t waveTypeKindSize(WaveTypeKind waveKind) {
  TypeKind kind = static_cast<TypeKind>(waveKind);
  if (is_string_kind(kind)) {
    return sizeof(StringView);
  }
  if (kind == TypeKind::UNKNOWN) {
    return sizeof(UnknownValue);
  }

  return VELOX_DYNAMIC_TYPE_DISPATCH(kindSize, kind);
}

WaveVector::WaveVector(
    const TypePtr& type,
    GpuArena& arena,
    std::vector<std::unique_ptr<WaveVector>> children,
    bool notNull)
    : type_(type),
      kind_(type_->kind()),
      arena_(&arena),
      children_(std::move(children)) {
  encoding_ = encodingOf(kind_);
  VELOX_CHECK(
      encoding_ != VectorEncoding::Simple::FLAT,
      "Vector with children must be a ROW, ARRAY or MAP: {}",
      kind_);
  if (!children_.empty()) {
    size_ = children_[0]->size();
  }
}

// static
VectorEncoding::Simple WaveVector::encodingOf(TypeKind kind) {
  switch (kind) { // NOLINT(clang-diagnostic-switch-enum)
    case TypeKind::ROW:
      return VectorEncoding::Simple::ROW;
    case TypeKind::ARRAY:
      return VectorEncoding::Simple::ARRAY;
    case TypeKind::MAP:
      return VectorEncoding::Simple::MAP;
    default:
      return VectorEncoding::Simple::FLAT;
  }
}

void WaveVector::resize(
    vector_size_t size,
    bool nullable,
    WaveBufferPtr* backing,
    int64_t* backingOffset) {
  VELOX_CHECK_GE(size, 0);
  auto capacity = values_ ? values_->capacity() : 0;
  size_ = size;

  // Round to next block. A cardinality expanding plan can produce up to full
  // block for a partial block.
  size = bits::roundUp(size, kBlockSize);
  int32_t bytesNeeded = backingSize(type_, size, nullable);
  if (bytesNeeded > capacity) {
    if (backing) {
      values_ = WaveBufferView<WaveBufferPtr>::create(
          (*backing)->as<uint8_t>() + *backingOffset, bytesNeeded, *backing);
      *backingOffset += bytesNeeded;
    } else {
      values_ = arena_->allocateBytes(bytesNeeded);
    }
  }
  if (nullable && bytesNeeded > 0) {
    nulls_ = values_->as<uint8_t>() + bytesNeeded - size;
  } else {
    nulls_ = nullptr;
  }
}

void WaveVector::toOperand(Operand* operand) const {
  operand->size = size_;
  operand->nulls = nulls_;
  if (encoding_ == VectorEncoding::Simple::CONSTANT) {
    operand->indexMask = 0;
    operand->base = values_->as<uint64_t>();
    operand->indices = nullptr;
    return;
  }
  operand->indexMask = ~0;
  operand->indices = nullptr;
  operand->sizes = nullptr;
  operand->childOverride = overrides_ ? overrides_->as<Operand*>() : nullptr;
  operand->children = nullptr;
  operand->varlen = varlen();
  if (encoding_ == VectorEncoding::Simple::FLAT) {
    // A child vector with no rows, e.g. the elements of an all null or empty
    // column, has no values.
    operand->base = values_ ? values_->as<int64_t>() : nullptr;
    return;
  }
  operand->base = values_ ? values_->as<int64_t>() : nullptr;
  if ((kind_ == TypeKind::ARRAY || kind_ == TypeKind::MAP) && values_) {
    operand->sizes = values_->as<int32_t>() + bits::roundUp(size_, kBlockSize);
  }
  if (!children_.empty()) {
    auto bytes = sizeof(Operand) * children_.size();
    if (!childOperands_ || childOperands_->capacity() < bytes) {
      childOperands_ = arena_->allocateBytes(bytes);
    }
    auto* childOps = childOperands_->as<Operand>();
    for (auto i = 0; i < children_.size(); ++i) {
      children_[i]->toOperand(&childOps[i]);
    }
    operand->children = childOps;
  }
}

void WaveVector::ensureFields() {
  VELOX_CHECK_EQ(kind_, TypeKind::ROW);
  const auto& rowType = type_->asRow();
  if (children_.empty()) {
    for (const auto& field : rowType.children()) {
      children_.push_back(std::make_unique<WaveVector>(field, *arena_));
    }
  }
  for (auto& child : children_) {
    child->resize(size_, true);
    if (child->kind_ == TypeKind::ARRAY || child->kind_ == TypeKind::MAP) {
      child->ensureOverrides();
    } else if (child->kind_ == TypeKind::ROW) {
      child->ensureFields();
    }
  }
}

void WaveVector::ensureOverrides() {
  VELOX_CHECK(kind_ == TypeKind::ARRAY || kind_ == TypeKind::MAP);
  auto bytes = sizeof(Operand*) * bits::roundUp(size_, kBlockSize);
  if (!overrides_ || overrides_->capacity() < bytes) {
    overrides_ = arena_->allocateBytes(bytes);
  }
}

namespace {
std::atomic<int64_t> varlenUnitsAllocated{0};
std::atomic<int64_t> varlenInstallments{0};

// True if a function result of 'type' allocates: the bytes of a string or
// the elements of an array or map.
bool allocatesElements(const Type& type) {
  return type.isVarchar() || type.isVarbinary() || type.isArray() ||
      type.isMap();
}
} // namespace

int64_t WaveVector::numVarlenUnitsAllocated() {
  return varlenUnitsAllocated;
}

// static
int64_t WaveVector::numVarlenInstallments() {
  return varlenInstallments;
}

VarlenAllocator* WaveVector::varlen(int32_t level) const {
  if (level >= varlenLevels_.size()) {
    return nullptr;
  }
  return varlenLevels_[level].allocator->as<VarlenAllocator>();
}

void WaveVector::countVarlenUnits() {
  for (auto& level : varlenLevels_) {
    auto* allocator = level.allocator->as<VarlenAllocator>();
    // 'fill' includes the attempts that did not fit, 'unitsNeeded' is their
    // sum. 'unitsWasted' fit but are unused because another level of the row
    // did not fit.
    const auto used = static_cast<int64_t>(
        allocator->fill - allocator->unitsNeeded - allocator->unitsWasted);
    varlenUnitsAllocated += used - level.unitsCounted;
    level.unitsCounted = used;
  }
}

void WaveVector::clearVarlenOutcome() {
  for (auto& level : varlenLevels_) {
    auto* allocator = level.allocator->as<VarlenAllocator>();
    allocator->unitsNeeded = 0;
    allocator->giveUpElements = 0;
    allocator->numNoSpace = 0;
    allocator->numGiveUp = 0;
  }
}

void WaveVector::setupVarlenLevels(
    int32_t numLevels,
    const std::vector<BodySite>& body) {
  const auto numRows = bits::roundUp(size_, kBlockSize);
  int32_t totalLevels = numLevels;
  for (auto& site : body) {
    totalLevels += site.levels;
  }
  if (varlenLevels_.size() == totalLevels && varlenRows_ >= numRows &&
      varlenBody_ == body) {
    return;
  }
  varlenLevels_.clear();
  varlenRows_ = numRows;
  varlenBody_ = body;
  // Adds 'count' levels for 'top' and its elements. The first is linked from
  // 'link', the others from the 'next' of the level before.
  auto addLevels = [&](const Type* top,
                       int32_t count,
                       bool isBody,
                       int64_t unitsPerRow,
                       VarlenAllocator** link) {
    const Type* type = top;
    for (auto i = 0; i < count; ++i) {
      VELOX_CHECK(
          i == 0 || allocatesElements(*type),
          "Allocating level {} of {} has no elements",
          i,
          top->toString());
      const bool isFirst = varlenLevels_.empty();
      VarlenLevel level;
      level.type = type;
      level.isBody = isBody;
      level.unitsPerRow = unitsPerRow;
      // Row states, give up rows and their work are for level 0.
      auto bytes = sizeof(VarlenAllocator);
      if (isFirst) {
        bytes += bits::roundUp(numRows, 8) + 2 * sizeof(int32_t) * numRows;
      }
      level.allocator = arena_->allocateBytes(bytes);
      auto* allocator = level.allocator->as<VarlenAllocator>();
      memset(allocator, 0, sizeof(VarlenAllocator));
      if (isFirst) {
        allocator->rowState = reinterpret_cast<uint8_t*>(allocator + 1);
        allocator->giveUpRows = reinterpret_cast<int32_t*>(
            allocator->rowState + bits::roundUp(numRows, 8));
        allocator->giveUpWork = allocator->giveUpRows + numRows;
      } else if (i == 0) {
        *link = allocator;
      } else {
        varlenLevels_.back().allocator->as<VarlenAllocator>()->next = allocator;
      }
      varlenLevels_.push_back(std::move(level));
      if (type->isArray() || type->isMap()) {
        type = type->childAt(0).get();
      }
    }
  };
  addLevels(type_.get(), numLevels, false, 0, nullptr);
  VarlenAllocator** link = &varlen(0)->body;
  for (auto& site : body) {
    addLevels(site.type, site.levels, true, site.unitsPerRow, link);
    link = &varlenLevels_[varlenLevels_.size() - site.levels]
                .allocator->as<VarlenAllocator>()
                ->body;
  }
}

void WaveVector::prepareVarlen(
    int64_t unitsPerRow,
    bool isRetry,
    int32_t numLevels,
    const std::vector<BodySite>& body) {
  if (isRetry && !varlenLevels_.empty()) {
    return;
  }
  // The allocators may be replaced below and their fill is reset.
  countVarlenUnits();
  setupVarlenLevels(numLevels, body);
  clearVarlenOutcome();
  for (auto i = 0; i < varlenLevels_.size(); ++i) {
    auto& level = varlenLevels_[i];
    auto* allocator = level.allocator->as<VarlenAllocator>();
    level.unitsCounted = 0;
    if (allocator->fill > 0 && size_ > 0) {
      level.lastUnitsPerRow = static_cast<double>(allocator->fill) / size_;
    }
    allocator->fill = 0;
    allocator->unitsWasted = 0;
    allocator->giveUpError = 0;
    allocator->deferredError = 0;
    if (!allocatesElements(*level.type)) {
      continue;
    }
    int64_t units = std::max<int64_t>(
        (level.isBody ? level.unitsPerRow : unitsPerRow) * size_,
        static_cast<int64_t>(level.lastUnitsPerRow * 1.25 * size_));
    units = std::max<int64_t>(units, 64);
    // Keep the current installment if large enough. Results of earlier
    // batches are consumed before the vector is reused.
    if (!level.installments.empty() && allocator->capacity >= units) {
      level.installments.erase(
          level.installments.begin(),
          level.installments.begin() + level.currentInstallment);
      level.currentInstallment = 0;
      continue;
    }
    level.installments.clear();
    addInstallment(i, units);
  }
}

bool WaveVector::varlenNeedsRetry() const {
  if (varlenLevels_.empty()) {
    return false;
  }
  if (varlen()->numGiveUp > 0) {
    return true;
  }
  for (auto i = 0; i < varlenLevels_.size(); ++i) {
    if (varlen(i)->numNoSpace > 0) {
      return true;
    }
  }
  return false;
}

bool WaveVector::growVarlen() {
  bool grown = false;
  for (auto i = 0; i < varlenLevels_.size(); ++i) {
    const auto& level = varlenLevels_[i];
    auto* allocator = varlen(i);
    if (allocator->numNoSpace == 0) {
      continue;
    }
    // Rows that did not fit get a new installment. Rows already written keep
    // pointing to the earlier ones. A row that did not fit in a body level
    // starts again, and 'unitsNeeded' has only the units of its failed
    // allocation, so the installment doubles: a row needs O(log(units))
    // retries.
    const auto units = std::max<int64_t>(
        level.isBody ? 2 * allocator->capacity : allocator->capacity,
        static_cast<int64_t>(
            allocator->unitsNeeded + allocator->unitsNeeded / 4));
    addInstallment(i, units + 64);
    grown = true;
  }
  return grown;
}

void WaveVector::addInstallment(int32_t levelIdx, int64_t units) {
  countVarlenUnits();
  auto& level = varlenLevels_[levelIdx];
  auto* allocator = level.allocator->as<VarlenAllocator>();
  allocator->fill = 0;
  allocator->unitsWasted = 0;
  level.unitsCounted = 0;
  allocator->capacity = units;
  level.currentInstallment = static_cast<int32_t>(level.installments.size());
  ++varlenInstallments;
  const auto& type = *level.type;
  if (type.isVarchar() || type.isVarbinary()) {
    auto buffer = arena_->allocateBytes(units);
    allocator->bytes = buffer->as<char>();
    allocator->installment = nullptr;
    level.installments.push_back(std::move(buffer));
    return;
  }
  VELOX_CHECK(type.isArray() || type.isMap());
  const auto numChildren = static_cast<int32_t>(type.size());
  auto operands = arena_->allocateBytes(sizeof(Operand) * numChildren);
  auto* childOps = operands->as<Operand>();
  level.installments.push_back(std::move(operands));
  for (auto i = 0; i < numChildren; ++i) {
    allocateElements(*type.childAt(i), units, childOps[i], level.installments);
  }
  allocator->installment = childOps;
  allocator->bytes = nullptr;
}

void WaveVector::allocateElements(
    const Type& type,
    int64_t units,
    Operand& op,
    std::vector<WaveBufferPtr>& buffers) {
  memset(&op, 0, sizeof(Operand));
  op.indexMask = ~0;
  op.size = static_cast<int32_t>(units);
  if (type.isRow()) {
    auto buffer = arena_->allocateBytes(sizeof(Operand) * type.size() + units);
    auto* fields = buffer->as<Operand>();
    op.nulls = reinterpret_cast<uint8_t*>(fields + type.size());
    op.children = fields;
    buffers.push_back(std::move(buffer));
    for (auto i = 0; i < type.size(); ++i) {
      allocateElements(*type.childAt(i), units, fields[i], buffers);
    }
    return;
  }
  if (type.isArray() || type.isMap()) {
    // Offsets, sizes and the elements of each row in childOverride. Elements
    // are referenced, so there is no child operand.
    const auto offsetBytes = bits::roundUp(sizeof(int32_t) * units, 8);
    auto buffer = arena_->allocateBytes(
        2 * offsetBytes + sizeof(Operand*) * units + units);
    auto* data = buffer->as<char>();
    op.base = data;
    op.sizes = reinterpret_cast<int32_t*>(data + offsetBytes);
    op.childOverride = reinterpret_cast<Operand**>(data + 2 * offsetBytes);
    op.nulls = reinterpret_cast<uint8_t*>(op.childOverride + units);
    buffers.push_back(std::move(buffer));
    return;
  }
  const auto width = waveTypeKindSize(static_cast<WaveTypeKind>(type.kind()));
  const auto valueBytes = bits::roundUp(width * units, 8);
  auto buffer = arena_->allocateBytes(valueBytes + units);
  op.base = buffer->as<char>();
  op.nulls = buffer->as<uint8_t>() + valueBytes;
  buffers.push_back(std::move(buffer));
}

void toBits(uint64_t* words, int32_t numBytes) {
  auto data = reinterpret_cast<uint8_t*>(words);
  auto zero = xsimd::broadcast<uint8_t>(0);
  for (auto i = 0; i < numBytes; i += xsimd::batch<uint8_t>::size) {
    auto flags = xsimd::batch<uint8_t>::load_unaligned(data + i) != zero;
    uint32_t bits = simd::toBitMask(flags);
    reinterpret_cast<uint32_t*>(words)[i / sizeof(flags)] = bits;
  }
}

namespace {
template <TypeKind kind>
static VectorPtr toVeloxTyped(
    vector_size_t size,
    velox::memory::MemoryPool* pool,
    const TypePtr& type,
    const WaveBufferPtr& values,
    const uint8_t* nulls) {
  using T = typename TypeTraits<kind>::NativeType;

  BufferPtr nullsView;
  if (nulls) {
    nullsView = BufferView<NoopReleaser>::create(nulls, size, NoopReleaser{});
    toBits(
        const_cast<uint64_t*>(nullsView->as<uint64_t>()),
        nullsView->capacity());
  }
  BufferPtr valuesView;
  if (values) {
    valuesView = VeloxWaveBufferView::create(values);
    if constexpr (kind == TypeKind::BOOLEAN) {
      // Booleans are a byte per row on device and bits in Velox.
      toBits(
          const_cast<uint64_t*>(valuesView->as<uint64_t>()),
          bits::roundUp(size, 64));
    }
  }

  return std::make_shared<FlatVector<T>>(
      pool,
      type,
      std::move(nullsView),
      size,
      std::move(valuesView),
      std::vector<BufferPtr>());
}

bool isDenselyFilled(const BlockStatus* status, int32_t numBlocks) {
  for (int32_t i = 0; i < numBlocks; ++i) {
    if (status[i].numRows != kBlockSize) {
      return false;
    }
  }
  return true;
}
} // namespace

namespace {
// A value to copy to host: row 'row' of 'operand'.
struct OperandRow {
  const Operand* operand;
  int32_t row;
};

bool isOperandNull(const OperandRow& item) {
  return item.operand == nullptr ||
      (item.operand->nulls && item.operand->nulls[item.row] == kNull);
}

template <TypeKind Kind>
void copyScalars(const std::vector<OperandRow>& items, BaseVector& result) {
  using T = typename TypeTraits<Kind>::NativeType;
  auto* flat = result.asUnchecked<FlatVector<T>>();
  for (auto i = 0; i < items.size(); ++i) {
    if (isOperandNull(items[i])) {
      flat->setNull(i, true);
      continue;
    }
    flat->set(
        i, reinterpret_cast<const T*>(items[i].operand->base)[items[i].row]);
  }
}

const Operand* elementsOf(const Operand* op, int32_t row) {
  if (op->childOverride && op->childOverride[row]) {
    return op->childOverride[row];
  }
  return op->children;
}

// Returns a flat Velox vector with one row for each element of 'items'. The
// device memory is unified memory and is read in place.
VectorPtr copyRows(
    const TypePtr& type,
    const std::vector<OperandRow>& items,
    memory::MemoryPool* pool) {
  const auto numRows = static_cast<vector_size_t>(items.size());
  auto result = BaseVector::create(type, numRows, pool);
  switch (type->kind()) { // NOLINT(clang-diagnostic-switch-enum)
    case TypeKind::VARCHAR:
    case TypeKind::VARBINARY: {
      auto* flat = result->asUnchecked<FlatVector<velox::StringView>>();
      for (auto i = 0; i < numRows; ++i) {
        if (isOperandNull(items[i])) {
          flat->setNull(i, true);
          continue;
        }
        auto& string = reinterpret_cast<const StringView*>(
            items[i].operand->base)[items[i].row];
        flat->set(
            i,
            velox::StringView(
                string.data(), static_cast<int32_t>(string.size())));
      }
      return result;
    }
    case TypeKind::ARRAY:
    case TypeKind::MAP: {
      const bool isMap = type->kind() == TypeKind::MAP;
      std::vector<OperandRow> keys;
      std::vector<OperandRow> values;
      auto* offsets = result->asUnchecked<ArrayVectorBase>()
                          ->mutableOffsets(numRows)
                          ->asMutable<vector_size_t>();
      auto* sizes = result->asUnchecked<ArrayVectorBase>()
                        ->mutableSizes(numRows)
                        ->asMutable<vector_size_t>();
      for (auto i = 0; i < numRows; ++i) {
        offsets[i] = static_cast<vector_size_t>(keys.size());
        if (isOperandNull(items[i])) {
          result->setNull(i, true);
          sizes[i] = 0;
          continue;
        }
        auto* op = items[i].operand;
        auto* elements = elementsOf(op, items[i].row);
        auto offset = reinterpret_cast<const int32_t*>(op->base)[items[i].row];
        auto size = op->sizes[items[i].row];
        sizes[i] = size;
        for (auto j = 0; j < size; ++j) {
          keys.push_back({elements, offset + j});
          if (isMap) {
            values.push_back({elements + 1, offset + j});
          }
        }
      }
      if (isMap) {
        auto* map = result->asUnchecked<MapVector>();
        map->setKeysAndValues(
            copyRows(type->childAt(0), keys, pool),
            copyRows(type->childAt(1), values, pool));
      } else {
        result->asUnchecked<ArrayVector>()->setElements(
            copyRows(type->childAt(0), keys, pool));
      }
      return result;
    }
    case TypeKind::ROW: {
      auto* row = result->asUnchecked<RowVector>();
      for (auto field = 0; field < type->size(); ++field) {
        std::vector<OperandRow> fieldItems;
        fieldItems.reserve(numRows);
        for (auto i = 0; i < numRows; ++i) {
          if (isOperandNull(items[i])) {
            fieldItems.push_back({nullptr, 0});
          } else {
            fieldItems.push_back(
                {&items[i].operand->children[field], items[i].row});
          }
        }
        row->childAt(field) = copyRows(type->childAt(field), fieldItems, pool);
      }
      for (auto i = 0; i < numRows; ++i) {
        if (isOperandNull(items[i])) {
          row->setNull(i, true);
        }
      }
      return result;
    }
    default:
      VELOX_DYNAMIC_SCALAR_TYPE_DISPATCH(
          copyScalars, type->kind(), items, *result);
      return result;
  }
}
} // namespace

VectorPtr WaveVector::copyToVelox(
    memory::MemoryPool* pool,
    int32_t size,
    const std::vector<bool>* selected) {
  Operand operand{};
  toOperand(&operand);
  std::vector<OperandRow> items(size);
  for (auto i = 0; i < size; ++i) {
    if (selected && !(*selected)[i]) {
      items[i] = {nullptr, 0};
    } else {
      items[i] = {&operand, i};
    }
  }
  return copyRows(type_, items, pool);
}

int32_t statusNumRows(const BlockStatus* status, int32_t numBlocks) {
  int32_t numRows = 0;
  for (auto i = 0; i < numBlocks; ++i) {
    numRows += status[i].numRows;
  }
  return numRows;
}

// static
int32_t WaveVector::alignment(const TypePtr& type) {
  switch (type->kind()) {
    case TypeKind::VARCHAR:
    case TypeKind::VARBINARY:
    case TypeKind::ARRAY:
    case TypeKind::MAP:
    case TypeKind::ROW:
      return sizeof(void*);
    default:
      return type->cppSizeInBytes();
  }
}

//    static
int64_t
WaveVector::backingSize(const TypePtr& type, int32_t size, bool nullable) {
  int64_t bytes;
  if (type->kind() == TypeKind::VARCHAR ||
      type->kind() == TypeKind::VARBINARY) {
    bytes = sizeof(StringView) * size;
  } else if (type->kind() == TypeKind::ARRAY || type->kind() == TypeKind::MAP) {
    // Offsets and sizes.
    bytes = 2 * static_cast<int64_t>(sizeof(int32_t)) * size;
  } else if (type->kind() == TypeKind::ROW) {
    bytes = 0;
  } else {
    bytes = type->cppSizeInBytes() * size;
  }
  return bits::roundUp(bytes, sizeof(void*)) + (nullable ? size : 0);
}

BufferPtr WaveVector::veloxNulls(int32_t size) {
  if (!nulls_) {
    return nullptr;
  }
  auto nulls = BufferView<NoopReleaser>::create(nulls_, size, NoopReleaser{});
  toBits(
      const_cast<uint64_t*>(nulls->as<uint64_t>()),
      static_cast<int32_t>(nulls->capacity()));
  return nulls;
}

VectorPtr WaveVector::stringsToVelox(
    memory::MemoryPool* pool,
    int32_t size,
    const std::vector<bool>* selected) {
  auto result =
      BaseVector::create<FlatVector<velox::StringView>>(type_, size, pool);
  auto* strings = values_->as<StringView>();
  auto isSkipped = [&](int32_t i) {
    return (selected && !(*selected)[i]) || (nulls_ && nulls_[i] == kNull);
  };
  // Strings that are not inline point to device memory, e.g. to results of
  // functions or to literals of a kernel module. Each range of nearby strings
  // is copied to host at once.
  struct Range {
    const char* low;
    const char* high;
    const char* host{nullptr};
  };
  std::vector<Range> ranges;
  for (auto i = 0; i < size; ++i) {
    if (isSkipped(i) || strings[i].isInline()) {
      continue;
    }
    const char* data = strings[i].data();
    ranges.push_back({data, data + strings[i].size()});
  }
  std::sort(ranges.begin(), ranges.end(), [](const auto& a, const auto& b) {
    return a.low < b.low;
  });
  // A copy may not cross the end of a device allocation, e.g. from one
  // literal of a kernel module to the next.
  constexpr int64_t kMaxGap = 64 << 10;
  std::vector<Range> merged;
  const char* allocationEnd = nullptr;
  for (const auto& range : ranges) {
    if (!merged.empty() && range.low <= merged.back().high + kMaxGap &&
        range.high <= allocationEnd) {
      merged.back().high = std::max(merged.back().high, range.high);
    } else {
      merged.push_back(range);
      allocationEnd = deviceAllocationEnd(range.low);
      if (!allocationEnd) {
        allocationEnd = range.high;
      }
    }
  }
  int64_t totalBytes = 0;
  for (const auto& range : merged) {
    totalBytes += range.high - range.low;
  }
  VELOX_CHECK_LE(
      totalBytes,
      FLAGS_wave_max_string_copy_bytes,
      "Strings of a vector reference too much device memory, likely corrupt "
      "string views");
  if (!merged.empty()) {
    auto hostCopy = AlignedBuffer::allocate<char>(totalBytes, pool);
    auto* host = hostCopy->asMutable<char>();
    Stream stream;
    for (auto& range : merged) {
      range.host = host;
      stream.deviceToHostAsync(host, range.low, range.high - range.low);
      host += range.high - range.low;
    }
    stream.wait();
    result->addStringBuffer(hostCopy);
  }
  // The views have the layout of velox::StringView. Only the pointers of
  // strings that are not inline change.
  auto* rawValues = result->mutableRawValues();
  for (auto i = 0; i < size; ++i) {
    if (isSkipped(i)) {
      result->setNull(i, true);
      continue;
    }
    StringView string = strings[i];
    if (!string.isInline()) {
      auto it = std::upper_bound(
          merged.begin(),
          merged.end(),
          string.data(),
          [](const char* data, const Range& range) {
            return data < range.low;
          });
      --it;
      string.setData(it->host + (string.data() - it->low));
    }
    memcpy(&rawValues[i], &string, sizeof(string));
  }
  return result;
}

VectorPtr WaveVector::toVeloxBase(
    memory::MemoryPool* pool,
    int32_t size,
    const std::vector<bool>* selected) {
  if (size == 0) {
    return BaseVector::create(type_, 0, pool);
  }
  switch (kind_) { // NOLINT(clang-diagnostic-switch-enum)
    case TypeKind::VARCHAR:
    case TypeKind::VARBINARY:
      if (!varlenLevels_.empty()) {
        return copyToVelox(pool, size, selected);
      }
      return stringsToVelox(pool, size, selected);
    case TypeKind::ARRAY:
    case TypeKind::MAP: {
      if (overrides_ || children_.empty()) {
        return copyToVelox(pool, size, selected);
      }
      std::vector<VectorPtr> children;
      children.reserve(type_->size());
      for (auto i = 0; i < type_->size(); ++i) {
        children.push_back(
            i < children_.size()
                ? children_[i]->toVeloxBase(pool, children_[i]->size())
                : BaseVector::create(type_->childAt(i), 0, pool));
      }
      const auto bytes = static_cast<int32_t>(size * sizeof(int32_t));
      auto offsets = VeloxWaveBufferView::create(values_, 0, bytes);
      auto sizes = VeloxWaveBufferView::create(
          values_,
          static_cast<int64_t>(bits::roundUp(size_, kBlockSize)) *
              static_cast<int64_t>(sizeof(int32_t)),
          bytes);
      VELOX_CHECK_EQ(children.size(), kind_ == TypeKind::ARRAY ? 1 : 2);
      if (kind_ == TypeKind::ARRAY) {
        return std::make_shared<ArrayVector>(
            pool,
            type_,
            veloxNulls(size),
            size,
            std::move(offsets),
            std::move(sizes),
            children.at(0));
      }
      return std::make_shared<MapVector>(
          pool,
          type_,
          veloxNulls(size),
          size,
          std::move(offsets),
          std::move(sizes),
          children.at(0),
          children.at(1));
    }
    case TypeKind::ROW: {
      std::vector<VectorPtr> children;
      children.reserve(children_.size());
      for (auto& child : children_) {
        children.push_back(child->toVeloxBase(pool, size));
      }
      return std::make_shared<RowVector>(
          pool, type_, veloxNulls(size), size, std::move(children));
    }
    default:
      // NOLINTNEXTLINE(clang-diagnostic-switch-enum)
      return VELOX_DYNAMIC_SCALAR_TYPE_DISPATCH_ALL(
          toVeloxTyped, kind_, size, pool, type_, values_, nulls_);
  }
}

VectorPtr WaveVector::toVelox(
    memory::MemoryPool* pool,
    int32_t numBlocks,
    const BlockStatus* status,
    const Operand* operand) {
  if (!status || !operand) {
    return toVeloxBase(pool, size_);
  }
  auto operandIndices = operand->indices;
  // If there is a wrap, any row can be referenced, so the vector is
  // with size_ of WaveVector. If there is no wrap, it is mapped to
  // the end of the last BlockStatus. If the blocks are densely filled
  // we have the vector at right size with no wrap on top.
  int32_t filledSize = operandIndices
      ? size_
      : (kBlockSize * (numBlocks - 1)) + status[numBlocks - 1].numRows;

  // Translate the BlockStatus and indices in Operand to a host side dictionary
  // wrap.
  int maxRow = std::min<int32_t>(filledSize, numBlocks * kBlockSize);
  numBlocks = bits::roundUp(maxRow, kBlockSize) / kBlockSize;
  int numActive = statusNumRows(status, numBlocks);
  if (!operandIndices) {
    // Vector sizes are >= active in status because they are allocated
    // before the row count in status becomes known. There is always
    // space up to the end of a full block in a partly filled vector.
    VELOX_CHECK_LE(
        numActive,
        bits::roundUp(size_, kBlockSize),
        "If there is no indirection in Operand, vector size must be >= BlockStatus");
    // If all blocks except last are full we return base without wrap.
    if (isDenselyFilled(status, numBlocks)) {
      return toVeloxBase(pool, filledSize);
    }
  }
  auto indices = AlignedBuffer::allocate<vector_size_t>(numActive, pool);
  auto rawIndices = indices->asMutable<vector_size_t>();
  int32_t fill = 0;
  for (auto block = 0; block < numBlocks; ++block) {
    auto blockIndices = operandIndices ? operandIndices[block] : nullptr;
    if (!blockIndices) {
      for (auto i = 0; i < status[block].numRows; ++i) {
        rawIndices[fill++] = block * kBlockSize + i;
      }
    } else {
      memcpy(
          rawIndices + fill,
          blockIndices,
          status[block].numRows * sizeof(int32_t));
      fill += status[block].numRows;
    }
  }
  // Rows that are not selected may never have been written. Strings must not
  // follow their pointers.
  std::vector<bool> selected(filledSize, false);
  for (auto i = 0; i < numActive; ++i) {
    selected[rawIndices[i]] = true;
  }
  auto base = toVeloxBase(pool, filledSize, &selected);
  return BaseVector::wrapInDictionary(
      BufferPtr(nullptr), indices, numActive, base);
}

} // namespace facebook::velox::wave
