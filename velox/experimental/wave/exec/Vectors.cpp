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

#include "velox/experimental/wave/exec/Vectors.h"
#include "velox/experimental/wave/common/StringView.h"
#include "velox/vector/ComplexVector.h"

namespace facebook::velox::wave {

WaveVectorPtr allocateWaveVector(const BaseVector* source, GpuArena& arena) {
  auto result = WaveVector::create(source->type(), arena);
  result->resize(source->size(), source->mayHaveNulls());
  return result;
}

void ensureWaveVector(
    WaveVectorPtr& waveVector,
    const BaseVector* vector,
    GpuArena& arena) {
  if (!waveVector) {
    waveVector = allocateWaveVector(vector, arena);
  } else {
    waveVector->resize(vector->size(), vector->mayHaveNulls());
  }
}

void ensureWaveVector(
    WaveVectorPtr& waveVector,
    const TypePtr& type,
    vector_size_t size,
    bool nullable,
    GpuArena& arena) {
  if (!waveVector) {
    waveVector = WaveVector::create(type, arena);
  }
  waveVector->resize(size, nullable);
}

void ensureVectors(
    folly::Range<vector_size_t*> sizes,
    const std::vector<TypePtr>& types,
    folly::Range<bool*> nullable,
    std::vector<WaveVectorPtr> vectors,
    folly::Range<Operand*> operands,
    GpuArena& arena) {
  if (vectors.size() < operands.size()) {
    vectors.resize(operands.size());
  }
  for (auto i = 0; i < operands.size(); ++i) {
    vector_size_t size = sizes.size() > i ? sizes[i] : sizes.back();
    bool isNullable = nullable.empty() ? true
        : nullable.size() > i          ? nullable[i]
                                       : nullable.back();
    ensureWaveVector(vectors[i], types[i], size, isNullable, arena);
    vectors[i]->toOperand(&operands[i]);
  }
}

namespace {
// Fills 'target' with a copy of 'source'. The device memory is unified, so
// the host writes it directly, except for flat values, which are added to
// 'transfers'.
void fillWaveVector(
    const BaseVector* source,
    WaveVector& target,
    std::vector<Transfer>& transfers,
    GpuArena& arena,
    int64_t& totalBytes) {
  const auto size = source->size();
  target.resize(size, source->mayHaveNulls());
  if (auto* rawNulls = source->rawNulls()) {
    auto* nulls = target.nulls();
    for (auto i = 0; i < size; ++i) {
      nulls[i] = bits::isBitNull(rawNulls, i) ? kNull : kNotNull;
    }
    totalBytes += size;
  }
  auto& type = source->type();
  switch (type->kind()) { // NOLINT(clang-diagnostic-switch-enum)
    case TypeKind::BOOLEAN: {
      auto* flat = source->asUnchecked<FlatVector<bool>>();
      auto* values = target.values<bool>();
      for (auto i = 0; i < size; ++i) {
        values[i] = flat->valueAtFast(i);
      }
      totalBytes += size;
      return;
    }
    case TypeKind::VARCHAR:
    case TypeKind::VARBINARY: {
      auto* strings =
          source->asUnchecked<FlatVector<velox::StringView>>()->rawValues();
      int64_t numBytes = 0;
      for (auto i = 0; i < size; ++i) {
        if (!strings[i].isInline() && !source->isNullAt(i)) {
          numBytes += static_cast<int64_t>(strings[i].size());
        }
      }
      char* chars = nullptr;
      if (numBytes > 0) {
        auto buffer = arena.allocateBytes(numBytes);
        chars = buffer->as<char>();
        target.addStringBuffer(std::move(buffer));
      }
      auto* values = target.values<StringView>();
      for (auto i = 0; i < size; ++i) {
        if (source->isNullAt(i)) {
          memset(&values[i], 0, sizeof(StringView));
          continue;
        }
        memcpy(&values[i], &strings[i], sizeof(StringView));
        if (!strings[i].isInline()) {
          VELOX_CHECK_NOT_NULL(chars);
          memcpy(chars, strings[i].data(), strings[i].size());
          values[i].setData(chars);
          chars += strings[i].size();
        }
      }
      totalBytes += numBytes + static_cast<int64_t>(size * sizeof(StringView));
      return;
    }
    case TypeKind::ARRAY:
    case TypeKind::MAP: {
      auto* base = source->asUnchecked<ArrayVectorBase>();
      auto* rawOffsets = base->rawOffsets();
      auto* rawSizes = base->rawSizes();
      for (auto i = 0; i < size; ++i) {
        const bool isNull = source->isNullAt(i);
        target.offsets()[i] = isNull ? 0 : rawOffsets[i];
        target.sizes()[i] = isNull ? 0 : rawSizes[i];
      }
      totalBytes += static_cast<int64_t>(2 * sizeof(int32_t) * size);
      std::vector<VectorPtr> sources;
      if (type->kind() == TypeKind::ARRAY) {
        sources.push_back(source->asUnchecked<ArrayVector>()->elements());
      } else {
        sources.push_back(source->asUnchecked<MapVector>()->mapKeys());
        sources.push_back(source->asUnchecked<MapVector>()->mapValues());
      }
      std::vector<std::unique_ptr<WaveVector>> children;
      for (auto& child : sources) {
        auto flat = child;
        BaseVector::flattenVector(flat);
        children.push_back(WaveVector::create(flat->type(), arena));
        fillWaveVector(
            flat.get(), *children.back(), transfers, arena, totalBytes);
      }
      target.setChildren(std::move(children));
      return;
    }
    case TypeKind::ROW: {
      auto* row = source->asUnchecked<RowVector>();
      std::vector<std::unique_ptr<WaveVector>> children;
      for (auto& child : row->children()) {
        auto flat = child;
        BaseVector::flattenVector(flat);
        children.push_back(WaveVector::create(flat->type(), arena));
        fillWaveVector(
            flat.get(), *children.back(), transfers, arena, totalBytes);
      }
      target.setChildren(std::move(children));
      return;
    }
    default: {
      auto bytes = size * type->cppSizeInBytes();
      transfers.emplace_back(
          source->values()->as<char>(), target.values<char>(), bytes);
      totalBytes += static_cast<int64_t>(bytes);
      return;
    }
  }
}
} // namespace

void transferVector(
    const BaseVector* source,
    int32_t index,
    std::vector<Transfer>& transfers,
    std::vector<WaveVectorPtr>& waveVectors,
    std::vector<Operand>& operands,
    GpuArena& arena,
    int64_t& totalBytes) {
  if (waveVectors.size() <= index) {
    waveVectors.resize(index + 1);
  }
  if (!waveVectors[index]) {
    waveVectors[index] = WaveVector::create(source->type(), arena);
  }
  fillWaveVector(source, *waveVectors[index], transfers, arena, totalBytes);
  if (operands.size() <= index) {
    operands.resize(index + 1);
  }
  waveVectors[index]->toOperand(&operands[index]);
}

void vectorsToDevice(
    folly::Range<const BaseVector**> source,
    const OperandSet& ids,
    WaveStream& stream) {
  std::vector<Transfer> transfers;
  int64_t bytes = 0;
  std::vector<Operand> operandVector;
  std::vector<WaveVectorPtr> waveVectors;
  auto& arena = stream.arena();
  for (auto i = 0; i < source.size(); ++i) {
    transferVector(
        source[i], i, transfers, waveVectors, operandVector, arena, bytes);
  }
  Executable::startTransfer(
      ids, std::move(waveVectors), std::move(transfers), stream);
}

// Patches the position 'ofet' in 'code' to be a new uninitialized device
// array of int32_t of at least 'size' elements.
void allocateIndirection(
    GpuArena& arena,
    vector_size_t size,
    const WaveBufferPtr& code,
    int32_t offset);

} // namespace facebook::velox::wave
