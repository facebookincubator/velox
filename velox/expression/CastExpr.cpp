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

#include "velox/expression/CastExpr.h"

#include <fmt/format.h>
#include <folly/Likely.h>
#include <folly/container/F14Map.h>
#include <optional>
#include <stdexcept>
#include <type_traits>

#include "velox/common/base/Exceptions.h"
#include "velox/core/CoreTypeSystem.h"
#include "velox/expression/PeeledEncoding.h"
#include "velox/expression/PrestoCastHooks.h"
#include "velox/expression/ScopedVarSetter.h"
#include "velox/external/tzdb/time_zone.h"
#include "velox/functions/lib/RowsTranslationUtil.h"
#include "velox/functions/sparksql/types/CalendarInterval.h"
#include "velox/type/CastRegistry.h"
#include "velox/type/CppToType.h"
#include "velox/type/Type.h"
#include "velox/type/tz/TimeZoneMap.h"
#include "velox/vector/ComplexVector.h"
#include "velox/vector/ConstantVector.h"
#include "velox/vector/FlatVector.h"
#include "velox/vector/FunctionVector.h"
#include "velox/vector/LazyVector.h"
#include "velox/vector/SelectivityVector.h"
#include "velox/vector/VectorMap.h"

namespace facebook::velox::exec {

namespace {

const tz::TimeZone* getTimeZoneFromConfig(const core::QueryConfig& config) {
  if (config.adjustTimestampToTimezone()) {
    const auto sessionTzName = config.sessionTimezone();
    if (!sessionTzName.empty()) {
      return tz::locateZone(sessionTzName);
    }
  }
  return nullptr;
}

bool isDecimalReinterpretCast(const TypePtr& fromType, const TypePtr& toType) {
  if (!fromType->isDecimal() || !toType->isDecimal()) {
    return false;
  }

  if (fromType->isShortDecimal() != toType->isShortDecimal() ||
      fromType->isLongDecimal() != toType->isLongDecimal()) {
    return false;
  }

  const auto [fromPrecision, fromScale] = getDecimalPrecisionScale(*fromType);
  const auto [toPrecision, toScale] = getDecimalPrecisionScale(*toType);
  return fromScale == toScale && toPrecision >= fromPrecision;
}

template <typename T>
VectorPtr relabelConstant(
    const SelectivityVector& rows,
    const BaseVector& input,
    exec::EvalCtx& context,
    const TypePtr& toType) {
  static_assert(
      !std::is_same_v<T, StringView>,
      "Relabeling is only supported for fixed-width types.");

  VELOX_CHECK_EQ(
      input.type()->kind(),
      CppToType<T>::typeKind,
      "Cannot relabel constant unless the input type uses the requested physical C++ representation: {}.",
      input.type());
  VELOX_CHECK_EQ(
      toType->kind(),
      CppToType<T>::typeKind,
      "Cannot relabel constant unless the target type uses the requested physical C++ representation: {}.",
      toType);

  const auto* constantInput = input.as<ConstantVector<T>>();
  if (constantInput->isNullAt(0)) {
    return BaseVector::createNullConstant(toType, rows.end(), context.pool());
  }

  return std::make_shared<ConstantVector<T>>(
      context.pool(), rows.end(), false, toType, T(constantInput->valueAt(0)));
}

// Reinterprets a flat vector as 'toType' without changing the underlying value
// or null buffers. This is valid only when both types have the same fixed-width
// physical representation T.
template <typename T>
VectorPtr reinterpret(const BaseVector& input, const TypePtr& toType) {
  static_assert(
      !std::is_same_v<T, StringView>,
      "Reinterpretation is only supported for fixed-width types.");

  VELOX_CHECK_EQ(
      input.type()->kind(),
      CppToType<T>::typeKind,
      "Cannot reinterpret vector unless the input type uses the requested physical C++ representation: {}.",
      input.type());
  VELOX_CHECK_EQ(
      toType->kind(),
      CppToType<T>::typeKind,
      "Cannot reinterpret vector unless the target type uses the requested physical C++ representation: {}.",
      toType);

  const auto* flatInput = input.asFlatVector<T>();
  VELOX_CHECK_NOT_NULL(
      flatInput,
      "Cannot reinterpret vector unless it has flat encoding: {}.",
      input.encoding());
  return std::make_shared<FlatVector<T>>(
      flatInput->pool(),
      toType,
      flatInput->nulls(),
      flatInput->size(),
      flatInput->values(),
      std::vector<BufferPtr>());
}

} // namespace

VectorPtr CastExpr::castFromDate(
    const SelectivityVector& rows,
    const BaseVector& input,
    exec::EvalCtx& context,
    const TypePtr& toType) {
  VectorPtr castResult;
  context.ensureWritable(rows, toType, castResult);
  (*castResult).clearNulls(rows);

  auto* inputFlatVector = input.as<SimpleVector<int32_t>>();
  switch (toType->kind()) {
    case TypeKind::VARCHAR: {
      auto* resultFlatVector = castResult->as<FlatVector<StringView>>();
      applyToSelectedNoThrowLocal(context, rows, castResult, [&](int row) {
        try {
          // TODO Optimize to avoid creating an intermediate string.
          auto output = DATE()->toString(inputFlatVector->valueAt(row));
          auto writer = exec::StringWriter(resultFlatVector, row);
          writer.resize(output.size());
          ::memcpy(writer.data(), output.data(), output.size());
          writer.finalize();
        } catch (const VeloxException& ue) {
          if (!ue.isUserError()) {
            throw;
          }
          VELOX_USER_FAIL(
              makeErrorMessage(input, row, toType) + " " + ue.message());
        } catch (const std::exception& e) {
          VELOX_USER_FAIL(
              makeErrorMessage(input, row, toType) + " " + e.what());
        }
      });
      return castResult;
    }
    case TypeKind::TIMESTAMP: {
      auto* resultFlatVector = castResult->as<FlatVector<Timestamp>>();
      if (toType->equivalent(*TIMESTAMP_UTC())) {
        // Use applyToSelected to retain the exception even when isTryCast_ is
        // enabled.
        rows.applyToSelected([&](vector_size_t row) {
          const auto date = inputFlatVector->valueAt(row);
          if (hooks_->isDateOverflowForTimestampUtc(date)) [[unlikely]] {
            if (hooks_->truncate()) {
              VELOX_USER_FAIL(
                  makeErrorMessage(input, row, toType) +
                  " Date value is out of range for TIMESTAMP_UTC.");
            }
            resultFlatVector->setNull(row, true);
            return;
          }
          resultFlatVector->set(row, Timestamp::fromDate(date));
        });
        return castResult;
      }

      const auto* timeZone =
          getTimeZoneFromConfig(context.execCtx()->queryCtx()->queryConfig());
      applyToSelectedNoThrowLocal(context, rows, castResult, [&](int row) {
        auto timestamp = Timestamp::fromDate(inputFlatVector->valueAt(row));
        if (timeZone) {
          hooks_->castDateTimestampToGMT(timestamp, *timeZone);
        }
        resultFlatVector->set(row, timestamp);
      });

      return castResult;
    }
    default:
      VELOX_UNSUPPORTED(
          "Cast from DATE to {} is not supported", toType->toString());
  }
}

VectorPtr CastExpr::castToDate(
    const SelectivityVector& rows,
    const BaseVector& input,
    exec::EvalCtx& context,
    const TypePtr& fromType) {
  VectorPtr castResult;
  context.ensureWritable(rows, DATE(), castResult);
  (*castResult).clearNulls(rows);
  auto* resultFlatVector = castResult->as<FlatVector<int32_t>>();
  switch (fromType->kind()) {
    case TypeKind::VARCHAR: {
      auto* inputVector = input.as<SimpleVector<StringView>>();
      applyToSelectedNoThrowLocal(context, rows, castResult, [&](int row) {
        bool wrapException = true;
        try {
          const auto result =
              hooks_->castStringToDate(inputVector->valueAt(row));
          setResultOrError(
              row,
              result,
              [&](const std::string& details) {
                return makeErrorMessage(input, row, DATE(), details);
              },
              context,
              resultFlatVector,
              wrapException);
        } catch (const VeloxUserError& ue) {
          if (!wrapException) {
            throw;
          }
          VELOX_USER_FAIL(
              makeErrorMessage(input, row, DATE()) + " " + ue.message());
        } catch (const std::exception& e) {
          VELOX_USER_FAIL(
              makeErrorMessage(input, row, DATE()) + " " + e.what());
        }
      });

      return castResult;
    }
    case TypeKind::TIMESTAMP: {
      auto* inputVector = input.as<SimpleVector<Timestamp>>();
      if (fromType->equivalent(*TIMESTAMP_UTC())) {
        // See castFromDate: use applyToSelected to retain the exception even
        // when isTryCast_ is enabled.
        rows.applyToSelected([&](vector_size_t row) {
          const auto& timestamp = inputVector->valueAt(row);
          const auto days = timestamp.getSeconds() / 86'400;
          if (hooks_->isDateOverflowForTimestampUtc(days)) [[unlikely]] {
            if (hooks_->truncate()) {
              VELOX_USER_FAIL(
                  makeErrorMessage(input, row, DATE()) +
                  " Date value is out of range for TIMESTAMP_UTC.");
            }
            resultFlatVector->setNull(row, true);
            return;
          }
          resultFlatVector->set(row, util::toDate(timestamp, nullptr));
        });
        return castResult;
      }

      const auto* timeZone =
          getTimeZoneFromConfig(context.execCtx()->queryCtx()->queryConfig());
      applyToSelectedNoThrowLocal(context, rows, castResult, [&](int row) {
        const auto days = util::toDate(inputVector->valueAt(row), timeZone);
        resultFlatVector->set(row, days);
      });
      return castResult;
    }
    default:
      VELOX_UNSUPPORTED(
          "Cast from {} to DATE is not supported", fromType->toString());
  }
}

VectorPtr CastExpr::castToTimestampUTC(
    const SelectivityVector& rows,
    const BaseVector& input,
    exec::EvalCtx& context,
    const TypePtr& fromType) {
  VELOX_USER_CHECK(
      hooks_->supportsTimestampUtc(),
      "Cast from {} to {} is not supported",
      fromType->toString(),
      TIMESTAMP_UTC()->toString());
  if (fromType->equivalent(*TIMESTAMP())) {
    return applyTimestampTimestampUtcCast<true>(rows, context, input);
  }
  if (fromType->isDate()) {
    return castFromDate(rows, input, context, TIMESTAMP_UTC());
  }
  if (fromType->kind() == TypeKind::VARCHAR) {
    VectorPtr result;
    applyCastPrimitivesDispatch<TypeKind::TIMESTAMP>(
        fromType, TIMESTAMP_UTC(), rows, context, input, result);
    return result;
  }
  VELOX_UNSUPPORTED(
      "Cast from {} to {} is not supported",
      fromType->toString(),
      TIMESTAMP_UTC()->toString());
}

VectorPtr CastExpr::castFromTimestampUTC(
    const SelectivityVector& rows,
    const BaseVector& input,
    exec::EvalCtx& context,
    const TypePtr& toType) {
  VELOX_USER_CHECK(
      hooks_->supportsTimestampUtc(),
      "Cast from {} to {} is not supported",
      TIMESTAMP_UTC()->toString(),
      toType->toString());
  if (toType->equivalent(*TIMESTAMP())) {
    return applyTimestampTimestampUtcCast<false>(rows, context, input);
  }
  if (toType->isDate()) {
    return castToDate(rows, input, context, TIMESTAMP_UTC());
  }
  if (toType->kind() == TypeKind::VARCHAR ||
      toType->kind() == TypeKind::VARBINARY) {
    return applyTimestampToVarcharCast(
        toType, rows, context, input, hooks_->timestampUtcToStringOptions());
  }
  VELOX_UNSUPPORTED(
      "Cast from {} to {} is not supported",
      TIMESTAMP_UTC()->toString(),
      toType->toString());
}

VectorPtr CastExpr::castFromIntervalDayTime(
    const SelectivityVector& rows,
    const BaseVector& input,
    exec::EvalCtx& context,
    const TypePtr& toType) {
  VectorPtr castResult;
  context.ensureWritable(rows, toType, castResult);
  (*castResult).clearNulls(rows);

  auto* inputFlatVector = input.as<SimpleVector<int64_t>>();
  switch (toType->kind()) {
    case TypeKind::VARCHAR: {
      auto* resultFlatVector = castResult->as<FlatVector<StringView>>();
      applyToSelectedNoThrowLocal(context, rows, castResult, [&](int row) {
        try {
          // TODO Optimize to avoid creating an intermediate string.
          auto output =
              INTERVAL_DAY_TIME()->valueToString(inputFlatVector->valueAt(row));
          auto writer = exec::StringWriter(resultFlatVector, row);
          writer.resize(output.size());
          ::memcpy(writer.data(), output.data(), output.size());
          writer.finalize();
        } catch (const VeloxException& ue) {
          if (!ue.isUserError()) {
            throw;
          }
          VELOX_USER_FAIL(
              makeErrorMessage(input, row, toType) + " " + ue.message());
        } catch (const std::exception& e) {
          VELOX_USER_FAIL(
              makeErrorMessage(input, row, toType) + " " + e.what());
        }
      });
      return castResult;
    }
    default:
      VELOX_UNSUPPORTED(
          "Cast from {} to {} is not supported",
          INTERVAL_DAY_TIME()->toString(),
          toType->toString());
  }
}

VectorPtr CastExpr::castFromTime(
    const SelectivityVector& rows,
    const BaseVector& input,
    exec::EvalCtx& context,
    const TypePtr& toType) {
  switch (toType->kind()) {
    case TypeKind::VARCHAR: {
      VectorPtr castResult;
      context.ensureWritable(rows, toType, castResult);
      (*castResult).clearNulls(rows);
      auto* inputFlatVector = input.as<SimpleVector<int64_t>>();

      // Get session timezone
      const auto* timeZone =
          getTimeZoneFromConfig(context.execCtx()->queryCtx()->queryConfig());
      // Get session start time
      const auto startTimeMs =
          context.execCtx()->queryCtx()->queryConfig().sessionStartTimeMs();
      auto systemDay = std::chrono::milliseconds{startTimeMs} / kMillisInDay;

      auto* resultFlatVector = castResult->as<FlatVector<StringView>>();

      Buffer* buffer = resultFlatVector->getBufferWithSpace(
          rows.countSelected() * TIME()->timeToVarcharRowSize(),
          true /*exactSize*/);
      char* rawBuffer = buffer->asMutable<char>() + buffer->size();

      applyToSelectedNoThrowLocal(context, rows, castResult, [&](int row) {
        try {
          // Use timezone-aware conversion
          auto systemTime =
              systemDay.count() * kMillisInDay + inputFlatVector->valueAt(row);

          int64_t adjustedTime{0};
          if (timeZone) {
            adjustedTime =
                (timeZone->to_local(std::chrono::milliseconds{systemTime}) %
                 kMillisInDay)
                    .count();
          } else {
            adjustedTime = systemTime % kMillisInDay;
          }

          if (adjustedTime < 0) {
            adjustedTime += kMillisInDay;
          }

          auto output = TIME()->valueToString(adjustedTime, rawBuffer);
          resultFlatVector->setNoCopy(row, output);
          rawBuffer += output.size();
        } catch (const VeloxException& ue) {
          if (!ue.isUserError()) {
            throw;
          }
          VELOX_USER_FAIL(
              makeErrorMessage(input, row, toType) + " " + ue.message());
        } catch (const std::exception& e) {
          VELOX_USER_FAIL(
              makeErrorMessage(input, row, toType) + " " + e.what());
        }
      });

      buffer->setSize(rawBuffer - buffer->asMutable<char>());
      return castResult;
    }
    case TypeKind::BIGINT: {
      if (input.isConstantEncoding()) {
        return relabelConstant<int64_t>(rows, input, context, toType);
      }
      return reinterpret<int64_t>(input, toType);
    }
    case TypeKind::TIMESTAMP: {
      VectorPtr castResult;
      context.ensureWritable(rows, toType, castResult);
      (*castResult).clearNulls(rows);
      auto* inputFlatVector = input.as<SimpleVector<int64_t>>();

      VELOX_DCHECK(toType->equivalent(*TIMESTAMP()));
      // if input is constant, create a constant output vector
      if (input.isConstantEncoding()) {
        auto constantInput = input.as<ConstantVector<int64_t>>();
        if (constantInput->isNullAt(0)) {
          return BaseVector::createNullConstant(
              toType, rows.end(), context.pool());
        } else {
          auto timeMillis = constantInput->valueAt(0);
          return std::make_shared<ConstantVector<Timestamp>>(
              context.pool(),
              rows.end(),
              false, // isNull
              toType,
              Timestamp::fromMillis(timeMillis));
        }
      }

      // fallback to element-wise copy for non-constant inputs
      auto* resultFlatVector = castResult->as<FlatVector<Timestamp>>();
      applyToSelectedNoThrowLocal(context, rows, castResult, [&](int row) {
        auto timeMillis = inputFlatVector->valueAt(row);
        resultFlatVector->set(row, Timestamp::fromMillis(timeMillis));
      });
      return castResult;
    }
    default:
      VELOX_UNSUPPORTED(
          "Cast from TIME to {} is not supported", toType->toString());
  }
}

VectorPtr CastExpr::castToTime(
    const SelectivityVector& rows,
    const BaseVector& input,
    exec::EvalCtx& context,
    const TypePtr& fromType,
    const TypePtr& toType) {
  switch (fromType->kind()) {
    case TypeKind::VARCHAR: {
      VectorPtr castResult;
      context.ensureWritable(rows, toType, castResult);
      (*castResult).clearNulls(rows);

      // Get session timezone and start time for timezone conversions
      const auto* timeZone =
          getTimeZoneFromConfig(context.execCtx()->queryCtx()->queryConfig());
      const auto sessionStartTimeMs =
          context.execCtx()->queryCtx()->queryConfig().sessionStartTimeMs();

      auto* inputVector = input.as<SimpleVector<StringView>>();
      auto* resultFlatVector = castResult->as<FlatVector<int64_t>>();

      applyToSelectedNoThrowLocal(context, rows, castResult, [&](int row) {
        bool wrapException = true;
        const auto inputString =
            hooks_->removeWhiteSpaces(inputVector->valueAt(row));
        const auto result =
            hooks_->castStringToTime(inputString, timeZone, sessionStartTimeMs);
        setResultOrError(
            row,
            result,
            [&](const std::string& details) {
              return makeErrorMessage(input, row, toType, details);
            },
            context,
            resultFlatVector,
            wrapException);
      });

      return castResult;
    }
    case TypeKind::TIMESTAMP: {
      VELOX_DCHECK(fromType->equivalent(*TIMESTAMP()));
      // TIMESTAMP -> TIME is supported, but TIMESTAMP -> TIME_MICRO_UTC is not.
      VELOX_DCHECK(toType->equivalent(*TIME()));
      VectorPtr castResult;
      context.ensureWritable(rows, TIME(), castResult);
      (*castResult).clearNulls(rows);

      auto* inputVector = input.as<SimpleVector<Timestamp>>();
      auto* resultFlatVector = castResult->as<FlatVector<int64_t>>();

      // Cast from TIMESTAMP to TIME extracts the time-of-day component
      // (milliseconds since midnight) from the timestamp.
      applyToSelectedNoThrowLocal(context, rows, castResult, [&](int row) {
        const auto timestamp = inputVector->valueAt(row);
        // Extract time-of-day using std::chrono.
        // floor() also rounds towards negative infinity, so this correctly
        // handles negative timestamps.
        auto millis = std::chrono::milliseconds{timestamp.toMillis()};
        auto timeOfDay = millis - std::chrono::floor<std::chrono::days>(millis);
        resultFlatVector->set(row, timeOfDay.count());
      });

      return castResult;
    }
    default:
      VELOX_UNSUPPORTED(
          "Cast from {} to TIME is not supported", fromType->toString());
  }
}

namespace {
void propagateErrorsOrSetNulls(
    bool setNullInResultAtError,
    EvalCtx& context,
    const SelectivityVector& nestedRows,
    const BufferPtr& elementToTopLevelRows,
    VectorPtr& result,
    exec::EvalErrorsPtr& oldErrors) {
  if (context.errors()) {
    if (setNullInResultAtError) {
      // Errors in context.errors() should be translated to nulls in
      // the top level rows.
      context.convertElementErrorsToTopLevelNulls(
          nestedRows, elementToTopLevelRows, result);
    } else {
      context.addElementErrorsToTopLevel(
          nestedRows, elementToTopLevelRows, oldErrors);
    }
  }
}
} // namespace

#define VELOX_DYNAMIC_DECIMAL_TYPE_DISPATCH(       \
    TEMPLATE_FUNC, decimalTypePtr, ...)            \
  [&]() {                                          \
    if (decimalTypePtr->isLongDecimal()) {         \
      return TEMPLATE_FUNC<int128_t>(__VA_ARGS__); \
    } else {                                       \
      return TEMPLATE_FUNC<int64_t>(__VA_ARGS__);  \
    }                                              \
  }()

VectorPtr CastExpr::applyMap(
    const SelectivityVector& rows,
    const MapVector* input,
    exec::EvalCtx& context,
    const MapType& fromType,
    const MapType& toType) {
  // Cast input keys/values vector to output keys/values vector using
  // their element selectivity vector

  // Initialize nested rows
  auto mapKeys = input->mapKeys();
  auto mapValues = input->mapValues();

  SelectivityVector nestedRows;
  BufferPtr elementToTopLevelRows;
  if (fromType.keyType() != toType.keyType() ||
      fromType.valueType() != toType.valueType()) {
    nestedRows = functions::toElementRows(mapKeys->size(), rows, input);
    elementToTopLevelRows = functions::getElementToTopLevelRows(
        mapKeys->size(), rows, input, context.pool());
  }

  EvalErrorsPtr oldErrors;
  context.swapErrors(oldErrors);

  // Cast keys
  VectorPtr newMapKeys;
  if (*fromType.keyType() == *toType.keyType()) {
    newMapKeys = input->mapKeys();
  } else {
    {
      ScopedVarSetter holder(&inTopLevel, false);
      apply(
          nestedRows,
          mapKeys,
          context,
          fromType.keyType(),
          toType.keyType(),
          newMapKeys);
    }
  }

  // Cast values
  VectorPtr newMapValues;
  if (*fromType.valueType() == *toType.valueType()) {
    newMapValues = mapValues;
  } else {
    {
      ScopedVarSetter holder(&inTopLevel, false);
      apply(
          nestedRows,
          mapValues,
          context,
          fromType.valueType(),
          toType.valueType(),
          newMapValues);
    }
  }

  // Returned map vector should be addressable for every element, even
  // those that are not selected.
  BufferPtr sizes = input->sizes();
  if (newMapKeys->isConstantEncoding() && newMapValues->isConstantEncoding()) {
    // We extends size since that is cheap.
    newMapKeys->resize(input->mapKeys()->size());
    newMapValues->resize(input->mapValues()->size());
  } else if (
      newMapKeys->size() < input->mapKeys()->size() ||
      newMapValues->size() < input->mapValues()->size()) {
    sizes =
        AlignedBuffer::allocate<vector_size_t>(rows.end(), context.pool(), 0);
    auto* inputSizes = input->rawSizes();
    auto* rawSizes = sizes->asMutable<vector_size_t>();

    rows.applyToSelected(
        [&](vector_size_t row) { rawSizes[row] = inputSizes[row]; });
  }

  // Assemble the output map
  VectorPtr result = std::make_shared<MapVector>(
      context.pool(),
      MAP(toType.keyType(), toType.valueType()),
      input->nulls(),
      rows.end(),
      input->offsets(),
      sizes,
      newMapKeys,
      newMapValues);

  propagateErrorsOrSetNulls(
      setNullInResultAtError(),
      context,
      nestedRows,
      elementToTopLevelRows,
      result,
      oldErrors);

  // Restore original state.
  context.swapErrors(oldErrors);
  return result;
}

namespace {
// The channels of a cast flat map: the input channel each kept key comes
// from, and the values and in-map of each kept key.
struct FlatMapChannels {
  std::vector<vector_size_t> keptKeyIndices;
  std::vector<VectorPtr> mapValues;
  std::vector<BufferPtr> inMaps;
};

// Casts every distinct key of a flat map once without throwing and returns
// the cast keys. Keys that fail to cast are recorded in the key errors.
VectorPtr castFlatMapKeys(
    CastExpr& castExpr,
    const FlatMapVector& input,
    exec::EvalCtx& context,
    const TypePtr& fromType,
    const TypePtr& toType,
    EvalErrorsPtr& keyErrors) {
  VectorPtr newKeys;
  {
    ScopedVarSetter noThrow(context.mutableThrowOnError(), false);
    ScopedVarSetter details(context.mutableCaptureErrorDetails(), true);
    castExpr.apply(
        SelectivityVector(input.numDistinctKeys()),
        input.distinctKeys(),
        context,
        fromType,
        toType,
        newKeys);
  }
  context.swapErrors(keyErrors);
  return newKeys;
}

// Casts the values of every flat map key on the rows that hold the key. Keys
// that failed to cast throw or record their error on those rows, and keys
// that cast to the same value are merged into one channel.
FlatMapChannels castFlatMapValues(
    CastExpr& castExpr,
    const SelectivityVector& rows,
    const FlatMapVector& input,
    const BaseVector& newDistinctKeys,
    const EvalErrors* keyErrors,
    exec::EvalCtx& context,
    const MapType& fromType,
    const MapType& toType) {
  const auto numDistinctKeys = input.numDistinctKeys();
  const bool castKeys = *fromType.keyType() != *toType.keyType();
  const bool castValues = *fromType.valueType() != *toType.valueType();
  const bool throwOnError = *context.mutableThrowOnError();
  bool throwOnDuplicateKeys{false};
  if (auto* queryCtx = context.execCtx()->queryCtx()) {
    throwOnDuplicateKeys =
        queryCtx->queryConfig().throwExceptionOnDuplicateMapKeys();
  }

  auto rowsToCast = [&](vector_size_t channel) {
    SelectivityVector rowsWithKey = rows;
    if (const auto* rawInMap = input.rawInMapsAt(channel)) {
      rowsWithKey.deselectNulls(rawInMap, rows.begin(), rows.end());
    }
    return rowsWithKey;
  };

  folly::F14FastMap<
      VectorValueSetEntry,
      vector_size_t,
      VectorValueSetHasher,
      VectorValueSetComparer>
      channelByKey(numDistinctKeys);
  FlatMapChannels channels;
  channels.keptKeyIndices.reserve(numDistinctKeys);
  channels.mapValues.reserve(numDistinctKeys);
  channels.inMaps.reserve(numDistinctKeys);
  for (vector_size_t channel = 0; channel < numDistinctKeys; ++channel) {
    const auto rowsWithKey = rowsToCast(channel);
    if (keyErrors && keyErrors->hasErrorAt(channel)) {
      if (throwOnError && rowsWithKey.hasSelections()) {
        keyErrors->throwIfErrorAt(channel);
      }
      context.ensureErrorsVectorSize(rows.end());
      rowsWithKey.applyToSelected([&](vector_size_t row) {
        context.errors()->copyError(*keyErrors, channel, row);
      });
      continue;
    }
    if (!rowsWithKey.hasSelections()) {
      continue;
    }
    std::optional<vector_size_t> collidedChannel;
    if (castKeys) {
      auto [it, inserted] = channelByKey.try_emplace(
          VectorValueSetEntry{&newDistinctKeys, channel},
          channels.keptKeyIndices.size());
      if (!inserted) {
        collidedChannel = it->second;
      }
    }
    const auto& values = input.mapValuesAt(channel);
    VectorPtr newValues = values;
    if (castValues && values != nullptr) {
      newValues = nullptr;
      castExpr.apply(
          rowsWithKey,
          values,
          context,
          fromType.valueType(),
          toType.valueType(),
          newValues);
      if (newValues->size() < input.size()) {
        newValues->resize(input.size());
      }
    }
    auto inMap =
        channel < input.inMaps().size() ? input.inMaps()[channel] : nullptr;
    if (collidedChannel.has_value()) {
      auto& collidedValues = channels.mapValues[*collidedChannel];
      auto& collidedInMap = channels.inMaps[*collidedChannel];
      if (newValues != nullptr && collidedValues == nullptr) {
        collidedValues = std::move(newValues);
        collidedInMap = std::move(inMap);
      } else if (newValues != nullptr) {
        FlatMapVector::mergeChannels(
            rows,
            newValues,
            std::move(inMap),
            true,
            input.size(),
            context.pool(),
            throwOnDuplicateKeys,
            newDistinctKeys,
            channel,
            collidedValues,
            collidedInMap);
      }
      channels.keptKeyIndices[*collidedChannel] = channel;
    } else {
      channels.keptKeyIndices.push_back(channel);
      channels.inMaps.push_back(std::move(inMap));
      channels.mapValues.push_back(std::move(newValues));
    }
  }
  return channels;
}
} // namespace

VectorPtr CastExpr::applyFlatMap(
    const SelectivityVector& rows,
    const FlatMapVector* input,
    exec::EvalCtx& context,
    const MapType& fromType,
    const MapType& toType) {
  const auto numDistinctKeys = input->numDistinctKeys();
  auto* pool = context.pool();

  EvalErrorsPtr oldErrors;
  context.swapErrors(oldErrors);

  VectorPtr newDistinctKeys = input->distinctKeys();
  EvalErrorsPtr keyErrors;
  // Skip casting the keys if the key type doesn't change.
  if (*fromType.keyType() != *toType.keyType()) {
    ScopedVarSetter holder(&inTopLevel, false);
    newDistinctKeys = castFlatMapKeys(
        *this,
        *input,
        context,
        fromType.keyType(),
        toType.keyType(),
        keyErrors);
  }

  FlatMapChannels channels;
  {
    ScopedVarSetter holder(&inTopLevel, false);
    channels = castFlatMapValues(
        *this,
        rows,
        *input,
        *newDistinctKeys,
        keyErrors.get(),
        context,
        fromType,
        toType);
  }

  // Wrap the keys in a dictionary over the kept channels if any were dropped
  // by collisions, failed key casts or keys with no selected rows.
  if (channels.keptKeyIndices.size() < numDistinctKeys) {
    auto indices = allocateIndices(channels.keptKeyIndices.size(), pool);
    std::copy(
        channels.keptKeyIndices.begin(),
        channels.keptKeyIndices.end(),
        indices->asMutable<vector_size_t>());
    newDistinctKeys = BaseVector::wrapInDictionary(
        nullptr, indices, channels.keptKeyIndices.size(), newDistinctKeys);
  }

  auto result = std::make_shared<FlatMapVector>(
      pool,
      MAP(toType.keyType(), toType.valueType()),
      input->nulls(),
      input->size(),
      std::move(newDistinctKeys),
      std::move(channels.mapValues),
      std::move(channels.inMaps));
  result->shareKeyIndex(*input);

  if (context.errors()) {
    if (setNullInResultAtError()) {
      auto* rawNulls = result->mutableRawNulls();
      rows.applyToSelected([&](vector_size_t row) {
        if (context.errors()->hasErrorAt(row)) {
          bits::setNull(rawNulls, row, true);
        }
      });
    } else {
      context.addErrors(rows, *context.errorsPtr(), oldErrors);
    }
  }

  // Restore original state.
  context.swapErrors(oldErrors);
  return result;
}

VectorPtr CastExpr::applyArray(
    const SelectivityVector& rows,
    const ArrayVector* input,
    exec::EvalCtx& context,
    const ArrayType& fromType,
    const ArrayType& toType) {
  // Cast input array elements to output array elements based on their
  // types using their linear selectivity vector
  auto arrayElements = input->elements();

  auto nestedRows =
      functions::toElementRows(arrayElements->size(), rows, input);
  auto elementToTopLevelRows = functions::getElementToTopLevelRows(
      arrayElements->size(), rows, input, context.pool());

  EvalErrorsPtr oldErrors;
  context.swapErrors(oldErrors);

  VectorPtr newElements;
  {
    ScopedVarSetter holder(&inTopLevel, false);
    apply(
        nestedRows,
        arrayElements,
        context,
        fromType.elementType(),
        toType.elementType(),
        newElements);
  }

  // Returned array vector should be addressable for every element,
  // even those that are not selected.
  BufferPtr sizes = input->sizes();
  if (newElements->isConstantEncoding()) {
    // If the newElements we extends its size since that is cheap.
    newElements->resize(input->elements()->size());
  } else if (newElements->size() < input->elements()->size()) {
    sizes =
        AlignedBuffer::allocate<vector_size_t>(rows.end(), context.pool(), 0);
    auto* inputSizes = input->rawSizes();
    auto* rawSizes = sizes->asMutable<vector_size_t>();
    rows.applyToSelected(
        [&](vector_size_t row) { rawSizes[row] = inputSizes[row]; });
  }

  VectorPtr result = std::make_shared<ArrayVector>(
      context.pool(),
      ARRAY(toType.elementType()),
      input->nulls(),
      rows.end(),
      input->offsets(),
      sizes,
      newElements);

  propagateErrorsOrSetNulls(
      setNullInResultAtError(),
      context,
      nestedRows,
      elementToTopLevelRows,
      result,
      oldErrors);
  // Restore original state.
  context.swapErrors(oldErrors);
  return result;
}

VectorPtr CastExpr::applyRow(
    const SelectivityVector& rows,
    const RowVector* input,
    exec::EvalCtx& context,
    const RowType& fromType,
    const TypePtr& toType) {
  const RowType& toRowType = toType->asRow();
  int numInputChildren = input->children().size();
  int numOutputChildren = toRowType.size();

  // Extract the flag indicating matching of children must be done by
  // name or position
  auto matchByName =
      context.execCtx()->queryCtx()->queryConfig().isMatchStructByName();

  // Cast each row child to its corresponding output child
  std::vector<VectorPtr> newChildren;
  newChildren.reserve(numOutputChildren);

  EvalErrorsPtr oldErrors;
  if (setNullInResultAtError()) {
    // We need to isolate errors that happen during the cast from
    // previous errors since those translate to nulls, unlike
    // exisiting errors.
    context.swapErrors(oldErrors);
  }

  for (auto toChildrenIndex = 0; toChildrenIndex < numOutputChildren;
       toChildrenIndex++) {
    // For each child, find the corresponding column index in the
    // output
    const auto& toFieldName = toRowType.nameOf(toChildrenIndex);
    bool matchNotFound = false;

    // If match is by field name and the input field name is not found
    // in the output row type, do not consider it in the output
    int fromChildrenIndex = -1;
    if (matchByName) {
      if (!fromType.containsChild(toFieldName)) {
        matchNotFound = true;
      } else {
        fromChildrenIndex = fromType.getChildIdx(toFieldName);
        toChildrenIndex = toRowType.getChildIdx(toFieldName);
      }
    } else {
      fromChildrenIndex = toChildrenIndex;
      if (fromChildrenIndex >= numInputChildren) {
        matchNotFound = true;
      }
    }

    // Updating output types and names
    VectorPtr outputChild;
    const auto& toChildType = toRowType.childAt(toChildrenIndex);

    if (matchNotFound) {
      // Create a vector for null for this child
      context.ensureWritable(rows, toChildType, outputChild);
      outputChild->addNulls(rows);
    } else {
      const auto& inputChild = input->children()[fromChildrenIndex];
      if (*toChildType == *inputChild->type()) {
        outputChild = inputChild;
      } else {
        // Apply cast for the child.
        ScopedVarSetter holder(&inTopLevel, false);
        apply(
            rows,
            inputChild,
            context,
            inputChild->type(),
            toChildType,
            outputChild);
      }
    }
    newChildren.emplace_back(std::move(outputChild));
  }

  // Assemble the output row
  VectorPtr result = std::make_shared<RowVector>(
      context.pool(),
      toType,
      input->nulls(),
      rows.end(),
      std::move(newChildren));

  if (setNullInResultAtError()) {
    // Set errors as nulls.
    if (auto errors = context.errors()) {
      rows.applyToSelected([&](auto row) {
        if (errors->hasErrorAt(row)) {
          result->setNull(row, true);
        }
      });
    }
    // Restore original state.
    context.swapErrors(oldErrors);
  }

  return result;
}

template <typename toDecimalType>
VectorPtr CastExpr::applyDecimal(
    const SelectivityVector& rows,
    const BaseVector& input,
    exec::EvalCtx& context,
    const TypePtr& fromType,
    const TypePtr& toType) {
  if (isDecimalReinterpretCast(fromType, toType)) {
    if (toType->isShortDecimal()) {
      if (input.isConstantEncoding()) {
        return relabelConstant<int64_t>(rows, input, context, toType);
      }
      return reinterpret<int64_t>(input, toType);
    }
    if (input.isConstantEncoding()) {
      return relabelConstant<int128_t>(rows, input, context, toType);
    }
    return reinterpret<int128_t>(input, toType);
  }

  VectorPtr castResult;
  context.ensureWritable(rows, toType, castResult);
  (*castResult).clearNulls(rows);

  // toType is a decimal
  switch (fromType->kind()) {
    case TypeKind::BOOLEAN:
      applyIntToDecimalCastKernel<bool, toDecimalType>(
          rows, input, context, toType, castResult);
      break;
    case TypeKind::TINYINT:
      applyIntToDecimalCastKernel<int8_t, toDecimalType>(
          rows, input, context, toType, castResult);
      break;
    case TypeKind::SMALLINT:
      applyIntToDecimalCastKernel<int16_t, toDecimalType>(
          rows, input, context, toType, castResult);
      break;
    case TypeKind::INTEGER:
      applyIntToDecimalCastKernel<int32_t, toDecimalType>(
          rows, input, context, toType, castResult);
      break;
    case TypeKind::REAL:
      applyFloatingPointToDecimalCastKernel<float, toDecimalType>(
          rows, input, context, toType, castResult);
      break;
    case TypeKind::DOUBLE:
      applyFloatingPointToDecimalCastKernel<double, toDecimalType>(
          rows, input, context, toType, castResult);
      break;
    case TypeKind::BIGINT: {
      if (fromType->isShortDecimal()) {
        applyDecimalCastKernel<int64_t, toDecimalType>(
            rows, input, context, fromType, toType, castResult);
        break;
      }
      applyIntToDecimalCastKernel<int64_t, toDecimalType>(
          rows, input, context, toType, castResult);
      break;
    }
    case TypeKind::HUGEINT: {
      if (fromType->isLongDecimal()) {
        applyDecimalCastKernel<int128_t, toDecimalType>(
            rows, input, context, fromType, toType, castResult);
        break;
      }
      [[fallthrough]];
    }
    case TypeKind::VARCHAR:
      applyVarcharToDecimalCastKernel<toDecimalType>(
          rows, input, context, toType, castResult);
      break;
    default:
      VELOX_UNSUPPORTED(
          "Cast from {} to {} is not supported",
          fromType->toString(),
          toType->toString());
  }
  return castResult;
}

bool CastExpr::verifyToTimestampCast(
    const TypePtr& fromType,
    const TypePtr& toType) {
  bool isSupported = fromType->kind() == TypeKind::VARCHAR &&
      toType->equivalent(*TIMESTAMP_UTC());
  if (isSupported) {
    VELOX_USER_CHECK(
        hooks_->supportsTimestampUtc(),
        "Cast from {} to {} is not supported",
        fromType->toString(),
        toType->toString());
  } else {
    VELOX_DCHECK(toType->equivalent(*TIMESTAMP()));
  }
  return isSupported;
}

void CastExpr::applyPeeled(
    const SelectivityVector& rows,
    const BaseVector& input,
    exec::EvalCtx& context,
    const TypePtr& fromType,
    const TypePtr& toType,
    VectorPtr& result) {
  auto castFromOperator = getCastOperator(fromType);
  auto castToOperator = getCastOperator(toType);

  // CastRulesRegistry is the source of truth for all custom type cast
  // validation, including container types (e.g., ARRAY<T> → JSON).
  if ((castFromOperator || castToOperator) &&
      !CastRulesRegistry::instance().canCast(fromType, toType)) {
    VELOX_USER_FAIL(
        "Cannot cast {} to {}.", fromType->toString(), toType->toString());
  }

  if (castFromOperator || castToOperator) {
    VELOX_USER_CHECK(
        *fromType != *toType,
        "Attempting to cast from {} to itself.",
        fromType->toString());

    auto applyCustomCast = [&]() {
      if (castToOperator) {
        castToOperator->castTo(input, context, rows, toType, result, hooks_);
      } else {
        castFromOperator->castFrom(input, context, rows, toType, result);
      }
    };

    if (setNullInResultAtError()) {
      // This can be optimized by passing setNullInResultAtError() to
      // castTo and castFrom operations.

      EvalErrorsPtr oldErrors;
      context.swapErrors(oldErrors);

      applyCustomCast();

      if (context.errors()) {
        auto errors = context.errors();
        auto rawNulls = result->mutableRawNulls();

        rows.applyToSelected([&](auto row) {
          if (errors->hasErrorAt(row)) {
            bits::setNull(rawNulls, row, true);
          }
        });
      };
      // Restore original state.
      context.swapErrors(oldErrors);

    } else {
      applyCustomCast();
    }
  } else if (toType->equivalent(*TIMESTAMP_UTC())) {
    result = castToTimestampUTC(rows, input, context, fromType);
  } else if (fromType->equivalent(*TIMESTAMP_UTC())) {
    result = castFromTimestampUTC(rows, input, context, toType);
  } else if (fromType->isDate()) {
    result = castFromDate(rows, input, context, toType);
  } else if (toType->isDate()) {
    result = castToDate(rows, input, context, fromType);
  } else if (fromType->isIntervalDayTime()) {
    result = castFromIntervalDayTime(rows, input, context, toType);
  } else if (toType->isIntervalDayTime()) {
    VELOX_UNSUPPORTED(
        "Cast from {} to {} is not supported",
        fromType->toString(),
        toType->toString());
  } else if (
      isCalendarIntervalType(fromType) || isCalendarIntervalType(toType)) {
    if (isCalendarIntervalType(fromType) &&
        toType->kind() == TypeKind::VARCHAR) {
      // CalendarInterval -> VARCHAR: use valueToString.
      context.ensureWritable(rows, toType, result);
      auto* flatResult = result->as<FlatVector<StringView>>();
      auto* inputVector = input.as<SimpleVector<int128_t>>();
      auto calendarType = CALENDAR_INTERVAL();
      rows.applyToSelected([&](auto row) {
        if (inputVector->isNullAt(row)) {
          flatResult->setNull(row, true);
        } else {
          auto str = calendarType->valueToString(inputVector->valueAt(row));
          flatResult->set(row, StringView(str));
        }
      });
    } else {
      VELOX_UNSUPPORTED(
          "Cast from {} to {} is not supported",
          fromType->toString(),
          toType->toString());
    }
  } else if (fromType->isTime()) {
    VELOX_DCHECK(fromType->equivalent(*TIME()));
    result = castFromTime(rows, input, context, toType);
  } else if (toType->isTime()) {
    result = castToTime(rows, input, context, fromType, toType);
  } else if (toType->isShortDecimal()) {
    result = applyDecimal<int64_t>(rows, input, context, fromType, toType);
  } else if (toType->isLongDecimal()) {
    result = applyDecimal<int128_t>(rows, input, context, fromType, toType);
  } else if (fromType->isDecimal()) {
    switch (toType->kind()) {
      case TypeKind::VARCHAR:
        result = VELOX_DYNAMIC_DECIMAL_TYPE_DISPATCH(
            applyDecimalToVarcharCast,
            fromType,
            rows,
            input,
            context,
            fromType);
        break;
      default:
        result = VELOX_DYNAMIC_DECIMAL_TYPE_DISPATCH(
            applyDecimalToPrimitiveCast,
            fromType,
            rows,
            input,
            context,
            fromType,
            toType);
    }
  } else if (
      fromType->kind() == TypeKind::TIMESTAMP &&
      (toType->kind() == TypeKind::VARCHAR ||
       toType->kind() == TypeKind::VARBINARY)) {
    result = applyTimestampToVarcharCast(
        toType, rows, context, input, hooks_->timestampToStringOptions());
  } else if (toType->kind() == TypeKind::VARBINARY) {
    switch (fromType->kind()) {
      case TypeKind::TINYINT:
        result = applyIntToBinaryCast<int8_t>(rows, context, input);
        break;
      case TypeKind::SMALLINT:
        result = applyIntToBinaryCast<int16_t>(rows, context, input);
        break;
      case TypeKind::INTEGER:
        result = applyIntToBinaryCast<int32_t>(rows, context, input);
        break;
      case TypeKind::BIGINT:
        result = applyIntToBinaryCast<int64_t>(rows, context, input);
        break;
      default:
        // Handle primitive type conversions.
        applyCastPrimitivesDispatch<TypeKind::VARBINARY>(
            fromType, toType, rows, context, input, result);
        break;
    }
  } else {
    switch (toType->kind()) {
      case TypeKind::MAP:
        if (input.encoding() == VectorEncoding::Simple::FLAT_MAP) {
          result = applyFlatMap(
              rows,
              input.asUnchecked<FlatMapVector>(),
              context,
              fromType->asMap(),
              toType->asMap());
        } else {
          result = applyMap(
              rows,
              input.asUnchecked<MapVector>(),
              context,
              fromType->asMap(),
              toType->asMap());
        }
        break;
      case TypeKind::ARRAY:
        result = applyArray(
            rows,
            input.asUnchecked<ArrayVector>(),
            context,
            fromType->asArray(),
            toType->asArray());
        break;
      case TypeKind::ROW:
        result = applyRow(
            rows,
            input.asUnchecked<RowVector>(),
            context,
            fromType->asRow(),
            toType);
        break;
      default: {
        // Handle primitive type conversions.
        VELOX_DYNAMIC_SCALAR_TYPE_DISPATCH(
            applyCastPrimitivesDispatch,
            toType->kind(),
            fromType,
            toType,
            rows,
            context,
            input,
            result);
      }
    }
  }
}

VectorPtr CastExpr::applyTimestampToVarcharCast(
    const TypePtr& toType,
    const SelectivityVector& rows,
    exec::EvalCtx& context,
    const BaseVector& input,
    const TimestampToStringOptions& options) {
  VectorPtr result;
  context.ensureWritable(rows, toType, result);
  (*result).clearNulls(rows);
  auto flatResult = result->asFlatVector<StringView>();
  const auto simpleInput = input.as<SimpleVector<Timestamp>>();

  const uint32_t rowSize = getMaxStringLength(options);

  Buffer* buffer = flatResult->getBufferWithSpace(
      rows.countSelected() * rowSize, true /*exactSize*/);
  char* rawBuffer = buffer->asMutable<char>() + buffer->size();

  applyToSelectedNoThrowLocal(context, rows, result, [&](vector_size_t row) {
    // Adjust input timestamp according the session timezone when required.
    Timestamp inputValue(simpleInput->valueAt(row));
    if (options.timeZone) {
      inputValue.toTimezone(*(options.timeZone));
    }
    const auto stringView =
        Timestamp::tsToStringView(inputValue, options, rawBuffer);
    flatResult->setNoCopy(row, stringView);
    // The result of both Presto and Spark contains more than 12
    // digits even when 'zeroPaddingYear' is disabled.
    VELOX_DCHECK(!stringView.isInline());
    rawBuffer += stringView.size();
  });

  // Update the exact buffer size.
  buffer->setSize(rawBuffer - buffer->asMutable<char>());
  return result;
}

template <bool kToUtc>
VectorPtr CastExpr::applyTimestampTimestampUtcCast(
    const SelectivityVector& rows,
    exec::EvalCtx& context,
    const BaseVector& input) {
  const auto* sessionTimeZone =
      getTimeZoneFromConfig(context.execCtx()->queryCtx()->queryConfig());
  if (!sessionTimeZone) {
    if constexpr (kToUtc) {
      if (input.isConstantEncoding()) {
        return relabelConstant<Timestamp>(
            rows, input, context, TIMESTAMP_UTC());
      }
      return reinterpret<Timestamp>(input, TIMESTAMP_UTC());
    } else {
      if (input.isConstantEncoding()) {
        return relabelConstant<Timestamp>(rows, input, context, TIMESTAMP());
      }
      return reinterpret<Timestamp>(input, TIMESTAMP());
    }
  }

  VectorPtr result;
  if constexpr (kToUtc) {
    context.ensureWritable(rows, TIMESTAMP_UTC(), result);
  } else {
    context.ensureWritable(rows, TIMESTAMP(), result);
  }
  (*result).clearNulls(rows);
  auto* resultVector = result->asFlatVector<Timestamp>();
  const auto& inputVector = *input.as<SimpleVector<Timestamp>>();
  applyToSelectedNoThrowLocal(context, rows, result, [&](vector_size_t row) {
    Timestamp ts = inputVector.valueAt(row);
    if constexpr (kToUtc) {
      ts.toTimezone(*sessionTimeZone);
    } else {
      // Convert from local timestamp representation to UTC, applying DST gap
      // correction for spring-forward transitions.
      hooks_->castDateTimestampToGMT(ts, *sessionTimeZone);
    }
    resultVector->set(row, ts);
  });
  return result;
}

template <typename TInput>
VectorPtr CastExpr::applyIntToBinaryCast(
    const SelectivityVector& rows,
    exec::EvalCtx& context,
    const BaseVector& input) {
  auto result = BaseVector::create(VARBINARY(), rows.end(), context.pool());
  const auto flatResult = result->asFlatVector<StringView>();
  const auto simpleInput = input.as<SimpleVector<TInput>>();

  // The created string view is always inlined for int types.
  char inlined[sizeof(TInput)];
  applyToSelectedNoThrowLocal(context, rows, result, [&](vector_size_t row) {
    TInput input = simpleInput->valueAt(row);
    if constexpr (std::is_same_v<TInput, int8_t>) {
      inlined[0] = static_cast<char>(input & 0xFF);
    } else {
      for (int i = sizeof(TInput) - 1; i >= 0; --i) {
        inlined[i] = static_cast<char>(input & 0xFF);
        input >>= 8;
      }
    }
    const auto stringView = StringView(inlined, sizeof(TInput));
    flatResult->setNoCopy(row, stringView);
  });

  return result;
}

void CastExpr::apply(
    const SelectivityVector& rows,
    const VectorPtr& input,
    exec::EvalCtx& context,
    const TypePtr& fromType,
    const TypePtr& toType,
    VectorPtr& result) {
  LocalSelectivityVector remainingRows(context, rows);

  context.deselectErrors(*remainingRows);

  LocalDecodedVector decoded(context, *input, *remainingRows);
  auto* rawNulls = decoded->nulls(remainingRows.get());

  if (rawNulls) {
    remainingRows->deselectNulls(
        rawNulls, remainingRows->begin(), remainingRows->end());
  }

  VectorPtr localResult;
  if (!remainingRows->hasSelections()) {
    localResult =
        BaseVector::createNullConstant(toType, rows.end(), context.pool());
  } else if (decoded->isIdentityMapping()) {
    applyPeeled(
        *remainingRows,
        *decoded->base(),
        context,
        fromType,
        toType,
        localResult);
  } else {
    withContextSaver([&](ContextSaver& saver) {
      LocalSelectivityVector newRowsHolder(*context.execCtx());

      LocalDecodedVector localDecoded(context);
      std::vector<VectorPtr> peeledVectors;
      auto peeledEncoding = PeeledEncoding::peel(
          {input}, *remainingRows, localDecoded, true, peeledVectors);
      VELOX_CHECK_EQ(peeledVectors.size(), 1);
      if (peeledVectors[0]->isLazy()) {
        peeledVectors[0] =
            peeledVectors[0]->as<LazyVector>()->loadedVectorShared();
      }
      auto newRows =
          peeledEncoding->translateToInnerRows(*remainingRows, newRowsHolder);
      // Save context and set the peel.
      context.saveAndReset(saver, *remainingRows);
      context.setPeeledEncoding(peeledEncoding);
      applyPeeled(
          *newRows, *peeledVectors[0], context, fromType, toType, localResult);

      localResult = context.getPeeledEncoding()->wrap(
          toType, context.pool(), localResult, *remainingRows);
    });
  }
  context.moveOrCopyResult(localResult, *remainingRows, result);
  context.releaseVector(localResult);

  // If there are nulls or rows that encountered errors in the input,
  // add nulls to the result at the same rows.
  VELOX_CHECK_NOT_NULL(result);
  if (rawNulls || context.errors()) {
    EvalCtx::addNulls(
        rows, remainingRows->asRange().bits(), context, toType, result);
  }
}

void CastExpr::evalSpecialForm(
    const SelectivityVector& rows,
    EvalCtx& context,
    VectorPtr& result) {
  VectorPtr input;
  inputs_[0]->eval(rows, context, input);
  auto fromType = inputs_[0]->type();
  auto toType = std::const_pointer_cast<const Type>(type_);

  inTopLevel = true;
  if (isTryCast()) {
    ScopedVarSetter holder{context.mutableThrowOnError(), false};
    ScopedVarSetter captureErrorDetails(
        context.mutableCaptureErrorDetails(), false);

    ScopedThreadSkipErrorDetails skipErrorDetails(true);

    apply(rows, input, context, fromType, toType, result);
  } else {
    apply(rows, input, context, fromType, toType, result);
  }
  // Return 'input' back to the vector pool in 'context' so it can be
  // reused.
  context.releaseVector(input);
}

std::string CastExpr::toString(bool recursive) const {
  if (recursive) {
    return toStringWithSharing();
  }
  return fmt::format(
      "{}({} as {})", name(), inputs_[0]->toString(false), type_->toString());
}

void CastExpr::appendToString(std::string& out, ToStringContext& ctx) const {
  out += name();
  out += "(";
  appendInputs(out, ctx);
  out += " as ";
  out += type_->toString();
  out += ")";
}

std::string CastExpr::toSql(std::vector<VectorPtr>* complexConstants) const {
  std::stringstream out;
  out << name() << "(";
  appendInputsSql(out, complexConstants);
  out << " as ";
  toTypeSql(type_, out);
  out << ")";
  return out.str();
}

CastOperatorPtr CastExpr::getCastOperator(const TypePtr& type) {
  const auto* key = type->name();

  auto it = castOperators_.find(key);
  if (it != castOperators_.end()) {
    return it->second;
  }

  auto castOperator = getCustomTypeCastOperator(key);
  if (castOperator == nullptr) {
    return nullptr;
  }

  castOperators_.emplace(key, castOperator);
  return castOperator;
}

TypePtr CastCallToSpecialForm::resolveType(
    const std::vector<TypePtr>& /* argTypes */) {
  VELOX_FAIL("CAST expressions do not support type resolution.");
}

ExprPtr CastCallToSpecialForm::constructSpecialForm(
    const TypePtr& type,
    std::vector<ExprPtr>&& compiledChildren,
    bool trackCpuUsage,
    const core::QueryConfig& config) {
  VELOX_CHECK_EQ(
      compiledChildren.size(),
      1,
      "CAST statements expect exactly 1 argument, received {}.",
      compiledChildren.size());
  const auto inputKind = compiledChildren[0]->type()->kind();
  if (type->kind() == TypeKind::VARBINARY &&
      (inputKind == TypeKind::TINYINT || inputKind == TypeKind::SMALLINT ||
       inputKind == TypeKind::INTEGER || inputKind == TypeKind::BIGINT)) {
    VELOX_UNSUPPORTED(
        "Cannot cast {} to VARBINARY.",
        compiledChildren[0]->type()->toString());
  }
  return std::make_shared<CastExpr>(
      type,
      std::move(compiledChildren[0]),
      trackCpuUsage,
      false,
      std::make_shared<PrestoCastHooks>(config));
}

TypePtr TryCastCallToSpecialForm::resolveType(
    const std::vector<TypePtr>& /* argTypes */) {
  VELOX_FAIL("TRY CAST expressions do not support type resolution.");
}

ExprPtr TryCastCallToSpecialForm::constructSpecialForm(
    const TypePtr& type,
    std::vector<ExprPtr>&& compiledChildren,
    bool trackCpuUsage,
    const core::QueryConfig& config) {
  VELOX_CHECK_EQ(
      compiledChildren.size(),
      1,
      "TRY CAST statements expect exactly 1 argument, received {}.",
      compiledChildren.size());
  return std::make_shared<CastExpr>(
      type,
      std::move(compiledChildren[0]),
      trackCpuUsage,
      true,
      std::make_shared<PrestoCastHooks>(config));
}
} // namespace facebook::velox::exec
