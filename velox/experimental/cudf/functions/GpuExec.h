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

#include "velox/experimental/cudf/types/GpuCustomTypeView.cuh"

#include <cstdint>
#include <type_traits>

namespace facebook::velox {
template <typename P, typename S>
struct ShortDecimal;
template <typename P, typename S>
struct LongDecimal;
struct Date;
struct IntervalDayTime;
struct IntervalYearMonth;
struct Time;
struct TimeMicroUtc;
struct Timestamp;
struct StringView;
struct Varchar;
template <typename T>
struct Variadic;
template <typename T>
struct Constant;
template <typename T, bool providesCustomComparison>
struct CustomType;
} // namespace facebook::velox

namespace facebook::velox::cudf_velox::gpu_sfi {

/// Declared, not included: the resolver only names it, and its definition
/// pulls in the cudf headers.
template <typename T>
class GpuVariadicView;

namespace detail {

// Maps a Velox simple-function type tag to the physical type a kernel reads
// and writes for it. Each tag with a device representation has a
// specialization below, and a primitive maps to itself. Every other tag also
// maps to itself, because VELOX_DEFINE_FUNCTION_TYPES defines aliases such as
// VarcharVal and VarbinaryVal in every function struct, so instantiating any
// struct for GpuExec resolves those tags whether or not the GPU runs them.
template <typename T>
struct resolver {
  using in_type = T;
  using out_type = T;
  using null_free_in_type = T;
};

template <typename P, typename S>
struct resolver<ShortDecimal<P, S>> {
  using in_type = int64_t;
  using out_type = int64_t;
  using null_free_in_type = int64_t;
};

template <typename P, typename S>
struct resolver<LongDecimal<P, S>> {
  using in_type = __int128;
  using out_type = __int128;
  using null_free_in_type = __int128;
};

template <>
struct resolver<Date> {
  using in_type = int32_t;
  using out_type = int32_t;
  using null_free_in_type = int32_t;
};

template <>
struct resolver<IntervalDayTime> {
  using in_type = int64_t;
  using out_type = int64_t;
  using null_free_in_type = int64_t;
};

template <>
struct resolver<IntervalYearMonth> {
  using in_type = int32_t;
  using out_type = int32_t;
  using null_free_in_type = int32_t;
};

template <>
struct resolver<Time> {
  using in_type = int64_t;
  using out_type = int64_t;
  using null_free_in_type = int64_t;
};

/// Velox's own Timestamp, as on the CPU: its members are device-callable, and
/// the adapter converts a cuDF column's one integer per row to and from it.
template <>
struct resolver<TimeMicroUtc> {
  using in_type = int64_t;
  using out_type = int64_t;
  using null_free_in_type = int64_t;
};

template <>
struct resolver<Timestamp> {
  using in_type = Timestamp;
  using out_type = Timestamp;
  using null_free_in_type = Timestamp;
};

/// Velox's own StringView, as on the CPU. Only a constant VARCHAR argument is
/// supported, read by initialize() on the host; a kernel hands a body an empty
/// view, since it cannot read a strings column. There is no out_type: a kernel
/// cannot write one either.
template <>
struct resolver<Varchar> {
  using in_type = StringView;
  using out_type = void;
  using null_free_in_type = StringView;
};

/// A constant argument resolves as its underlying type; the registration marks
/// it constant in the signature so that only a literal binds to it.
template <typename T>
struct resolver<Constant<T>> : resolver<T> {};

/// A custom type resolves to its physical type, so TimestampWithTimezone is
/// the packed int64 the column holds. As on the CPU, one with a custom
/// comparison arrives in a view a body dereferences with operator*, and whose
/// comparisons follow the type's order. A result is always the physical type.
template <typename T, bool providesCustomComparison>
struct resolver<CustomType<T, providesCustomComparison>> {
  using in_type = std::conditional_t<
      providesCustomComparison,
      GpuCustomTypeView<T>,
      typename resolver<typename T::type>::in_type>;
  using out_type = typename resolver<typename T::type>::out_type;
  using null_free_in_type = in_type;
};

/// A variadic pack resolves to a view over its element type. Only in_type is
/// meaningful: a pack is never a return type, and the view reports nullity per
/// element.
template <typename T>
struct resolver<Variadic<T>> {
  using in_type = GpuVariadicView<typename resolver<T>::in_type>;
  using out_type = void;
  using null_free_in_type = in_type;
};

} // namespace detail

/// The TExec a Velox simple function is instantiated with to run on the GPU.
/// VELOX_DEFINE_FUNCTION_TYPES(GpuExec) gives the function's call() the device
/// types of its arguments and result, as VectorExec gives it the CPU ones.
struct GpuExec {
  /// Resolves a type tag to its device type; see detail::resolver.
  template <typename T>
  using resolver = detail::resolver<T>;
};

} // namespace facebook::velox::cudf_velox::gpu_sfi
