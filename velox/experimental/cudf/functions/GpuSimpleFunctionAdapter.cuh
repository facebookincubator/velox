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
#pragma once

// Turns a Velox simple function into a CUDA kernel and registers it, as
// velox/functions/Registerer.h does on the CPU. Include only from a translation
// unit compiled with the gpu_shadows/ include path.

#include "velox/experimental/cudf/functions/GpuErrorSink.cuh"
#include "velox/experimental/cudf/functions/GpuExec.h"
#include "velox/experimental/cudf/functions/GpuFunctionRegistry.h"
#include "velox/experimental/cudf/functions/GpuVariadicView.h"

#include "velox/core/Metaprogramming.h"
#include "velox/functions/prestosql/types/TimestampWithTimeZoneType.h"
#include "velox/type/StringView.h"
#include "velox/type/Timestamp.h"
#include "velox/type/TypeKind.h"
#include "velox/type/tz/TimeZoneMap.h"

#include <cudf/column/column_factories.hpp>
#include <cudf/detail/utilities/vector_factories.hpp>
#include <cudf/transform.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/device_uvector.hpp>

#include <algorithm>
#include <cctype>
#include <cstring>
#include <new>
#include <optional>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>

namespace facebook::velox::memory {
class MemoryPool;
} // namespace facebook::velox::memory

namespace facebook::velox::cudf_velox::gpu_sfi {

namespace detail {

constexpr int kBlockSize = 256;

// Rounds up in 64 bits: the largest row count plus a block overflows int32_t.
inline int gridSize(cudf::size_type numRows) {
  return static_cast<int>(
      (static_cast<int64_t>(numRows) + kBlockSize - 1) / kBlockSize);
}

/// Lowercases SimpleTypeTrait<T>::name into a signature string, as Velox does.
inline std::string lowercase(const char* name) {
  std::string result(name);
  std::transform(
      result.begin(), result.end(), result.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
      });
  return result;
}

template <typename T>
struct isVariadicArg : std::false_type {};

template <typename T>
struct isVariadicArg<Variadic<T>> : std::true_type {};

/// Whether a function declared over T may resolve a zone through the device
/// time zone database. A TIMESTAMP WITH TIME ZONE value carries its zone as an
/// id, which the shadow tz::locateZone() looks up per row; every other type
/// reaches a zone only through the pointer initialize() resolved on the host.
template <typename T>
struct readsTimeZoneDatabase : std::is_same<T, TimestampWithTimezone> {};

template <typename T>
struct readsTimeZoneDatabase<Constant<T>> : readsTimeZoneDatabase<T> {};

template <typename T>
struct readsTimeZoneDatabase<Variadic<T>> : readsTimeZoneDatabase<T> {};

/// How one declared type appears in a signature, like Velox's TypeAnalysis. A
/// parameterised type such as ShortDecimal<P, S> spells out its parameters and
/// declares them as variables; its SimpleTypeTrait name would say "bigint".
template <typename T>
struct SignatureType {
  static std::string name() {
    return lowercase(SimpleTypeTrait<T>::name);
  }
  static void collectVariables(std::vector<std::string>&) {}
  /// The physical type the kernel is compiled for, which name() cannot
  /// always express.
  static constexpr TypeKind kind() {
    return SimpleTypeTrait<T>::typeKind;
  }
};

template <typename P, typename S>
struct SignatureType<ShortDecimal<P, S>> {
  static std::string name() {
    return "decimal(" + P::name() + "," + S::name() + ")";
  }
  static void collectVariables(std::vector<std::string>& variables) {
    variables.push_back(P::name());
    variables.push_back(S::name());
  }
  static constexpr TypeKind kind() {
    return TypeKind::BIGINT;
  }
};

template <typename P, typename S>
struct SignatureType<LongDecimal<P, S>> {
  static std::string name() {
    return "decimal(" + P::name() + "," + S::name() + ")";
  }
  static void collectVariables(std::vector<std::string>& variables) {
    variables.push_back(P::name());
    variables.push_back(S::name());
  }
  static constexpr TypeKind kind() {
    return TypeKind::HUGEINT;
  }
};

/// A variadic pack contributes its element type; the signature marks it with
/// variableArity.
template <typename T>
struct SignatureType<Variadic<T>> {
  static std::string name() {
    return SignatureType<T>::name();
  }
  static void collectVariables(std::vector<std::string>& variables) {
    SignatureType<T>::collectVariables(variables);
  }
  static constexpr TypeKind kind() {
    return SignatureType<T>::kind();
  }
};

/// A constant argument contributes its underlying type; the signature marks
/// the position constant, as Velox's TypeAnalysis does for Constant<T>.
template <typename T>
struct SignatureType<Constant<T>> {
  static std::string name() {
    return SignatureType<T>::name();
  }
  static void collectVariables(std::vector<std::string>& variables) {
    SignatureType<T>::collectVariables(variables);
  }
  static constexpr TypeKind kind() {
    return SignatureType<T>::kind();
  }
};

/// Every variable named anywhere in the signature, in declaration order. May
/// contain duplicates; the host drops them.
template <typename... T>
std::vector<std::string> signatureVariables() {
  std::vector<std::string> variables;
  (SignatureType<T>::collectVariables(variables), ...);
  return variables;
}

/// The entry for argument `i`, or an absent one past the end: the host
/// supplies one entry per argument of the call, and a variadic function
/// declares fewer.
inline GpuConstantArgument constantAt(
    const std::vector<GpuConstantArgument>& constants,
    std::size_t i) {
  return i < constants.size() ? constants[i] : GpuConstantArgument{nullptr, 0};
}

/// A constant argument's value in the form initialize() takes it, rebuilt on
/// the host from the bytes the real-Velox side supplied, as
/// SimpleFunctionAdapter decodes one row of the constant vector. Holds the
/// value only for the initialize() call, like Velox's.
template <typename TIn>
class ConstantArgument {
 public:
  explicit ConstantArgument(const GpuConstantArgument& constant) {
    if (constant.data == nullptr) {
      return;
    }
    if constexpr (isGpuVariadicView<TIn>::value) {
      // A pack has no single value.
    } else if constexpr (std::is_same_v<TIn, Timestamp>) {
      // Seconds then nanoseconds, as GpuConstantArgument lays them out.
      int64_t parts[2];
      if (constant.size == sizeof(parts)) {
        std::memcpy(parts, constant.data, sizeof(parts));
        value_.emplace(parts[0], static_cast<uint64_t>(parts[1]));
      }
    } else if constexpr (std::is_same_v<TIn, StringView>) {
      value_.emplace(static_cast<const char*>(constant.data), constant.size);
    } else if constexpr (isGpuCustomTypeView<TIn>::value) {
      // The physical value, wrapped as the kernel wraps a column element.
      typename TIn::physical_type value;
      if (constant.size == sizeof(value)) {
        std::memcpy(&value, constant.data, sizeof(value));
        value_.emplace(value);
      }
    } else if (constant.size == sizeof(TIn)) {
      TIn value;
      std::memcpy(&value, constant.data, sizeof(TIn));
      value_.emplace(value);
    }
  }

  /// Null when the argument is not a constant, as Velox passes it.
  const TIn* pointer() const {
    return value_.has_value() ? &*value_ : nullptr;
  }

 private:
  std::optional<TIn> value_;
};

} // namespace detail

/// Resolves which entry point a simple function defines and adapts it to one
/// device-callable signature, mirroring core::UDFHolder's dispatch. Returning
/// false marks the output row null, as a Velox simple function does.
template <typename Fn, typename TReturn, typename... TArgs>
struct GpuUDFHolder {
  /// The instance type, as UDFHolder::udf_struct_t names it.
  using udf_struct_t = Fn;

  using exec_return_type = typename GpuExec::resolver<TReturn>::out_type;

  template <typename T>
  using exec_arg_type = typename GpuExec::resolver<T>::in_type;

  template <typename T>
  using exec_null_free_arg_type =
      typename GpuExec::resolver<T>::null_free_in_type;

  /// How an argument reaches callNullable(): a scalar as a pointer, null when
  /// the input is null, and a variadic pack as its view.
  template <typename T>
  using exec_nullable_arg_type = std::conditional_t<
      isGpuVariadicView<exec_arg_type<T>>::value,
      exec_arg_type<T>,
      const exec_arg_type<T>*>;

  DECLARE_METHOD_RESOLVER(call_resolver, call);
  DECLARE_METHOD_RESOLVER(call_nullable_resolver, callNullable);
  DECLARE_METHOD_RESOLVER(call_null_free_resolver, callNullFree);

  static constexpr bool hasCallVoid = util::has_method<
      Fn,
      call_resolver,
      void,
      exec_return_type&,
      const exec_arg_type<TArgs>&...>::value;

  static constexpr bool hasCallBool = util::has_method<
      Fn,
      call_resolver,
      bool,
      exec_return_type&,
      const exec_arg_type<TArgs>&...>::value;

  static constexpr bool hasCallNullFreeVoid = util::has_method<
      Fn,
      call_null_free_resolver,
      void,
      exec_return_type&,
      const exec_null_free_arg_type<TArgs>&...>::value;

  static constexpr bool hasCallNullFreeBool = util::has_method<
      Fn,
      call_null_free_resolver,
      bool,
      exec_return_type&,
      const exec_null_free_arg_type<TArgs>&...>::value;

  static constexpr bool hasCallNullableVoid = util::has_method<
      Fn,
      call_nullable_resolver,
      void,
      exec_return_type&,
      exec_nullable_arg_type<TArgs>...>::value;

  static constexpr bool hasCallNullableBool = util::has_method<
      Fn,
      call_nullable_resolver,
      bool,
      exec_return_type&,
      exec_nullable_arg_type<TArgs>...>::value;

  static constexpr bool hasCall = hasCallVoid || hasCallBool;
  static constexpr bool hasCallNullFree =
      hasCallNullFreeVoid || hasCallNullFreeBool;
  static constexpr bool hasCallNullable =
      hasCallNullableVoid || hasCallNullableBool;

  static_assert(
      hasCall || hasCallNullFree || hasCallNullable,
      "Function defines none of call(), callNullable() or callNullFree() with "
      "a signature matching the registered types. Note that Status-returning "
      "entry points are not supported on GPU: Status carries a heap-allocated "
      "message, and per-row error reporting from device code is not "
      "implemented yet.");

  /// True when nulls are handled by the framework rather than the function, in
  /// which case the caller can skip null rows entirely.
  static constexpr bool isDefaultNullBehavior = !hasCallNullable;

  /// True when the struct declares the template initialize() Velox calls once
  /// per compiled call site, detected as core::UDFHolder detects it.
  template <typename U, typename = void>
  struct hasTemplateInitialize : std::false_type {};

  template <typename U>
  struct hasTemplateInitialize<
      U,
      std::void_t<decltype(std::declval<U>().initialize(
          std::declval<const std::vector<TypePtr>&>(),
          std::declval<const core::QueryConfig&>(),
          static_cast<const exec_arg_type<TArgs>*>(nullptr)...))>>
      : std::true_type {};

  static constexpr bool hasInitialize = hasTemplateInitialize<Fn>::value;

  // A template initialize() can take the MemoryPool* by deducing its first
  // argument type, as RoundFunction's does for round(x) over INTEGER, so the
  // same position is also probed with an unrelated pointer.
  struct InitializeProbeArgument {};

  template <typename U, typename = void>
  struct hasAnyArgumentInitialize : std::false_type {};

  template <typename U>
  struct hasAnyArgumentInitialize<
      U,
      std::void_t<decltype(std::declval<U>().initialize(
          std::declval<const std::vector<TypePtr>&>(),
          std::declval<const core::QueryConfig&>(),
          std::declval<const InitializeProbeArgument*>(),
          static_cast<const exec_arg_type<TArgs>*>(nullptr)...))>>
      : std::true_type {};

  template <typename U, typename = void>
  struct hasMemoryPoolInitialize : std::false_type {};

  template <typename U>
  struct hasMemoryPoolInitialize<
      U,
      std::void_t<decltype(std::declval<U>().initialize(
          std::declval<const std::vector<TypePtr>&>(),
          std::declval<const core::QueryConfig&>(),
          std::declval<memory::MemoryPool*>(),
          static_cast<const exec_arg_type<TArgs>*>(nullptr)...))>>
      : std::true_type {};

  /// True when the struct declares the initialize() overload that takes a
  /// MemoryPool* after config for these argument types. Unlike core::UDFHolder,
  /// a template that only deduces MemoryPool there does not count.
  static constexpr bool hasPoolInitialize =
      !hasAnyArgumentInitialize<Fn>::value &&
      hasMemoryPoolInitialize<Fn>::value;

  /// True when the result for a TIMESTAMP argument depends on the session time
  /// zone: the struct runs initialize(), where Velox hands it the QueryConfig,
  /// over a TIMESTAMP argument. InitSessionTimezone's descendants are the
  /// common case; DateTruncFunction reads the zone into a member of its own,
  /// which a test on the base class alone would miss.
  static constexpr bool dependsOnSessionTimeZone =
      hasInitialize && (std::is_same_v<exec_arg_type<TArgs>, Timestamp> || ...);

  // TODO(gpu-sfi-initialize): Run the initialize() overload that takes a
  // memory::MemoryPool* when no pool-free one matches, as UDFHolder does.
  // Registration rejects such a function until then.

  /// Runs initialize() with the value of each constant argument and null for
  /// the others, as SimpleFunctionAdapter does.
  static void initializeInstance(
      void* storage,
      const std::vector<TypePtr>& inputTypes,
      const core::QueryConfig& config,
      const std::vector<GpuConstantArgument>& constants) {
    auto* fn = new (storage) Fn{};
    if constexpr (hasInitialize) {
      initializeWithConstants(
          *fn,
          inputTypes,
          config,
          constants,
          std::index_sequence_for<TArgs...>{});
    }
  }

  template <std::size_t... I>
  static void initializeWithConstants(
      Fn& fn,
      const std::vector<TypePtr>& inputTypes,
      const core::QueryConfig& config,
      const std::vector<GpuConstantArgument>& constants,
      std::index_sequence<I...>) {
    std::tuple<detail::ConstantArgument<exec_arg_type<TArgs>>...> values{
        detail::ConstantArgument<exec_arg_type<TArgs>>(
            detail::constantAt(constants, I))...};
    fn.initialize(inputTypes, config, std::get<I>(values).pointer()...);
  }

  /// The instance is trivially copyable and small, so it reaches the device by
  /// value as a kernel argument.
  static_assert(
      std::is_trivially_copyable_v<Fn>,
      "A GPU simple function's instance is memcpy'd to the device, so any "
      "state initialize() sets has to be trivially copyable. A member holding "
      "a pointer, a std::string or a std::optional of a non-trivial type "
      "cannot cross that boundary.");

  __device__ static bool
  invoke(Fn fn, exec_return_type& out, const exec_arg_type<TArgs>&... args) {
    if constexpr (hasCallBool) {
      return fn.call(out, args...);
    } else if constexpr (hasCallVoid) {
      fn.call(out, args...);
      return true;
    } else if constexpr (hasCallNullFreeBool) {
      return fn.callNullFree(out, args...);
    } else {
      fn.callNullFree(out, args...);
      return true;
    }
  }

  __device__ static bool invokeNullable(
      Fn fn,
      exec_return_type& out,
      exec_nullable_arg_type<TArgs>... args) {
    if constexpr (hasCallNullableBool) {
      return fn.callNullable(out, args...);
    } else {
      fn.callNullable(out, args...);
      return true;
    }
  }

  /// The signature Velox would derive from the same template arguments.
  static GpuFunctionSignature signature() {
    return GpuFunctionSignature{
        detail::SignatureType<TReturn>::name(),
        {detail::SignatureType<TArgs>::name()...},
        (detail::isVariadicArg<TArgs>::value || ...),
        {isConstantType<TArgs>::value...},
        detail::signatureVariables<TReturn, TArgs...>(),
        /*variableConstraints=*/{},
        {detail::SignatureType<TArgs>::kind()...},
        detail::SignatureType<TReturn>::kind()};
  }
};

namespace detail {

/// True when the argument at slot I is null at this row. A variadic slot is
/// never null; the function reads nullity per element.
template <typename TIn>
__device__ inline bool
slotIsNull(const GpuArgView* arguments, std::size_t i, cudf::size_type row) {
  if constexpr (isGpuVariadicView<TIn>::value) {
    return false;
  } else {
    return argIsNull(arguments[i], row);
  }
}

/// The argument to pass for slot I to call() or callNullFree(). A variadic
/// pack is last in a signature, so it is the tail of the descriptor array. A
/// scalar comes back as a reference into the column, a view by value.
template <typename TIn>
__device__ inline decltype(auto) slotArg(
    const GpuArgView* arguments,
    int32_t numArgs,
    std::size_t i,
    cudf::size_type row) {
  if constexpr (isGpuVariadicView<TIn>::value) {
    return TIn{arguments + i, numArgs - static_cast<int32_t>(i), row};
  } else if constexpr (std::is_same_v<TIn, Timestamp>) {
    return argTimestamp(arguments[i], row);
  } else if constexpr (std::is_same_v<TIn, StringView>) {
    // A string slot is a Constant<> that initialize() has already read, and
    // GpuArgView cannot describe a strings column, so nothing is read here.
    return StringView{};
  } else if constexpr (isGpuCustomTypeView<TIn>::value) {
    // Wrapped on the way out of the column, so the view need not share the
    // element's layout.
    return TIn{argValue<typename TIn::physical_type>(arguments[i], row)};
  } else {
    return argValue<TIn>(arguments[i], row);
  }
}

/// The argument to pass for slot I to callNullable(): a null scalar is a null
/// pointer, and a variadic pack is passed by value.
template <typename TIn>
__device__ inline auto slotNullableArg(
    const GpuArgView* arguments,
    int32_t numArgs,
    std::size_t i,
    cudf::size_type row) {
  // A null pointer stands for a null input here, and a converted timestamp or
  // a wrapped custom-type value has no storage in the column to point at.
  static_assert(
      !std::is_same_v<TIn, Timestamp>,
      "Timestamp arguments to callNullable() are not supported yet");
  static_assert(
      !std::is_same_v<TIn, StringView>,
      "String arguments to callNullable() are not supported yet");
  static_assert(
      !isGpuCustomTypeView<TIn>::value,
      "Custom type arguments to callNullable() are not supported yet");
  if constexpr (isGpuVariadicView<TIn>::value) {
    return TIn{arguments + i, numArgs - static_cast<int32_t>(i), row};
  } else {
    return argIsNull(arguments[i], row) ? static_cast<const TIn*>(nullptr)
                                        : &argValue<TIn>(arguments[i], row);
  }
}

/// The element type of the output column for a function result type: cuDF
/// holds a timestamp as one integer in the column's unit.
template <typename TOut>
using stored_t =
    std::conditional_t<std::is_same_v<TOut, Timestamp>, int64_t, TOut>;

/// Evaluates one row. The row is null until the body returns a value, since a
/// failed check in the body ends the thread without coming back here.
/// `initializeError` is the class of the check the instance's initialize()
/// failed, or kNone. `outputTicksPerSecond` is read only for a timestamp
/// result.
template <typename Holder, typename TOut, typename... TIn, std::size_t... I>
__device__ void evaluateRow(
    typename Holder::udf_struct_t fn,
    GpuErrorKind initializeError,
    stored_t<TOut>* out,
    int64_t outputTicksPerSecond,
    bool* valid,
    const GpuArgView* arguments,
    int32_t numArgs,
    cudf::size_type row,
    std::index_sequence<I...>) {
  valid[row] = false;
  TOut result{};

  if constexpr (Holder::isDefaultNullBehavior) {
    // call() and callNullFree() are never shown a null.
    if ((slotIsNull<TIn>(arguments, I, row) || ...)) {
      return;
    }
  }

  bool ok = false;
  if (initializeError != GpuErrorKind::kNone) {
    // Velox raises a failed initialize() on every row it would call the
    // function for, which are the rows that reach here. Each ends as a failed
    // check does, without running the body on what initialize() left.
    gpuRaiseAndStop(initializeError);
  } else if constexpr (Holder::isDefaultNullBehavior) {
    ok =
        Holder::invoke(fn, result, slotArg<TIn>(arguments, numArgs, I, row)...);
  } else {
    // callNullable() asked to see nulls, which arrive as null pointers.
    ok = Holder::invokeNullable(
        fn, result, slotNullableArg<TIn>(arguments, numArgs, I, row)...);
  }

  if (ok) {
    stored_t<TOut> stored{};
    if constexpr (std::is_same_v<TOut, Timestamp>) {
      // An instant the column's unit cannot hold is declined, so the CPU
      // answers for the row as for any value a kernel cannot represent. A
      // runtime error, so that no TRY turns a value the CPU has into a null.
      if (!timestampTicks(result, outputTicksPerSecond, stored)) {
        gpuRaiseAndStop(GpuErrorKind::kRuntimeError);
      }
    } else {
      stored = result;
    }
    out[row] = stored;
  }
  valid[row] = ok;
}

template <typename Holder, typename TOut, typename... TIn>
__global__ void simpleFunctionKernel(
    typename Holder::udf_struct_t fn,
    GpuErrorKind initializeError,
    stored_t<TOut>* out,
    int64_t outputTicksPerSecond,
    bool* valid,
    uint8_t* declinedRows,
    const GpuArgView* arguments,
    int32_t numArgs,
    cudf::size_type numRows) {
  auto const blockFirstRow = static_cast<std::size_t>(blockIdx.x) *
      static_cast<std::size_t>(blockDim.x);
  // Before the bounds check, since every thread of the block takes part in its
  // barrier.
  gpuEnterBlock(
      declinedRows == nullptr ? nullptr : declinedRows + blockFirstRow);
  auto const row = static_cast<cudf::size_type>(blockFirstRow + threadIdx.x);
  if (row >= numRows) {
    return;
  }
  // The body may end this thread, so nothing after this call may wait on the
  // rest of the warp or block.
  evaluateRow<Holder, TOut, TIn...>(
      fn,
      initializeError,
      out,
      outputTicksPerSecond,
      valid,
      arguments,
      numArgs,
      row,
      std::index_sequence_for<TIn...>{});
}

} // namespace detail

/// Evaluates one registered function over whole columns. The registry stores
/// its instantiations.
template <typename Holder, typename TReturn, typename... TArgs>
struct GpuSimpleFunctionAdapter {
  using TOut = typename GpuExec::resolver<TReturn>::out_type;

  static std::unique_ptr<cudf::column> launch(
      const std::vector<GpuArgView>& arguments,
      const GpuFunctionInstance& instance,
      cudf::size_type numRows,
      cudf::data_type outputType,
      uint8_t* declinedRows,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) {
    // Retypes the instance in the only translation unit that can name its
    // type. The registered size comes from the same instantiation.
    using Fn = typename Holder::udf_struct_t;
    Fn fn{};
    if (instance.data != nullptr && instance.size == sizeof(Fn)) {
      std::memcpy(&fn, instance.data, sizeof(Fn));
    }

    auto out = cudf::make_fixed_width_column(
        outputType, numRows, cudf::mask_state::UNALLOCATED, stream, mr);
    if (numRows == 0) {
      return out;
    }

    // Copied before returning: `arguments` is the caller's host memory, which
    // cudf may read in stream order, after the caller has moved on.
    auto deviceArguments = cudf::detail::make_device_uvector(
        arguments, stream, cudf::get_current_device_resource_ref());

    // Recorded for every launch: any body can end its thread at a failed
    // check, which leaves its row without a value even when no argument is
    // nullable and the launch does not collect.
    rmm::device_uvector<bool> valid(
        numRows, stream, cudf::get_current_device_resource_ref());

    // The device the stream belongs to has to hold this unit's view of the
    // time zone database before a kernel resolves a zone from it.
    if constexpr (
        detail::readsTimeZoneDatabase<TReturn>::value ||
        (detail::readsTimeZoneDatabase<TArgs>::value || ...)) {
      tz::gpu_shadow_detail::uploadDeviceTimeZoneDatabase(stream.get());
    }

    detail::simpleFunctionKernel<
        Holder,
        TOut,
        typename GpuExec::resolver<TArgs>::in_type...>
        <<<detail::gridSize(numRows), detail::kBlockSize, 0, stream.get()>>>(
            fn,
            static_cast<GpuErrorKind>(instance.initializeError),
            out->mutable_view().template data<detail::stored_t<TOut>>(),
            ticksPerSecond(outputType),
            valid.data(),
            declinedRows,
            deviceArguments.data(),
            static_cast<int32_t>(arguments.size()),
            numRows);

    auto validColumn = cudf::column_view(
        cudf::data_type{cudf::type_id::BOOL8},
        numRows,
        valid.data(),
        nullptr,
        0);
    auto [mask, nullCount] = cudf::bools_to_mask(validColumn, stream, mr);
    out->set_null_mask(std::move(*mask), nullCount);
    return out;
  }
};

/// Registers a Velox simple function to run on GPU. Func<GpuExec> is
/// instantiated here, so each dialect registers its own implementation under a
/// shared name by naming its own type.
///
/// `constraints` gives Velox's constraint on a signature variable, such as a
/// decimal result scale computed from the argument scales.
template <template <class> typename Func, typename TReturn, typename... TArgs>
bool registerGpuFunction(
    const std::vector<std::string>& aliases,
    std::vector<std::pair<std::string, std::string>> constraints = {},
    bool overwrite = true) {
  using Fn = Func<GpuExec>;
  using Holder = GpuUDFHolder<Fn, TReturn, TArgs...>;
  using Adapter = GpuSimpleFunctionAdapter<Holder, TReturn, TArgs...>;

  static_assert(
      Holder::hasInitialize || !Holder::hasPoolInitialize,
      "Function's initialize() for these argument types takes a MemoryPool*, "
      "which GPU SFI does not run yet, so call() would see a "
      "default-constructed instance.");

  // The kernel never reads a string slot; see the resolver for Varchar.
  static_assert(
      ((!std::
            is_same_v<typename GpuExec::resolver<TArgs>::in_type, StringView> ||
        isConstantType<TArgs>::value) &&
       ...),
      "A VARCHAR argument has to be declared Constant<Varchar>: a kernel "
      "cannot read a strings column, so only a literal that initialize() "
      "resolves is supported.");

  auto signature = Holder::signature();
  signature.variableConstraints = std::move(constraints);

  return registerGpuKernel(
      aliases,
      std::move(signature),
      &Adapter::launch,
      GpuFunctionInstanceSpec{
          Holder::hasInitialize ? &Holder::initializeInstance : nullptr,
          static_cast<int32_t>(sizeof(Fn)),
          static_cast<int32_t>(alignof(Fn))},
      Holder::dependsOnSessionTimeZone,
      overwrite);
}

} // namespace facebook::velox::cudf_velox::gpu_sfi
