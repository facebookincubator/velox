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

#include "velox/core/QueryCtx.h"
#include "velox/expression/CastHooks.h"

namespace facebook::velox::functions::sparksql {

/// Selects how a Spark cast handles failures and out-of-range values, and how
/// it formats decimals as strings.
enum class SparkCastMode {
  /// Returns NULL on failures, truncates out-of-range values where Spark
  /// allows it, and formats small decimals in scientific notation. Used by
  /// 'cast' with ANSI mode off and by 'spark_legacy_cast', and for cast pairs
  /// without ANSI support.
  kLegacy,

  /// Throws on failures, including out-of-range values. Used by 'cast' with
  /// ANSI mode on and by 'spark_ansi_cast'.
  kAnsi,

  /// Returns NULL on failures, including out-of-range values. Used by
  /// 'try_cast'.
  kTry,
};

// This class provides cast hooks following Spark semantics.
class SparkCastHooks : public exec::CastHooks {
 public:
  explicit SparkCastHooks(
      const velox::core::QueryConfig& config,
      SparkCastMode mode);

  // TODO: Spark hook allows more string patterns than Presto.
  Expected<Timestamp> castStringToTimestamp(
      const StringView& view,
      bool adjustTimezone) const override;

  /// When casting integral value as timestamp, the input is treated as the
  /// number of seconds since the epoch (1970-01-01 00:00:00 UTC).
  Expected<Timestamp> castIntToTimestamp(int64_t seconds) const override;

  Expected<int64_t> castTimestampToBigint(Timestamp timestamp) const override;

  /// When casting double as timestamp, the input is treated as
  /// the number of seconds since the epoch (1970-01-01 00:00:00 UTC).
  Expected<std::optional<Timestamp>> castDoubleToTimestamp(
      double value) const override;

  /// 1) Removes all leading and trailing UTF8 white-spaces before cast. 2) Uses
  /// non-standard cast mode to cast from string to date.
  Expected<int32_t> castStringToDate(
      const StringView& dateString) const override;

  /// Casts string to TIME (microseconds since midnight as BIGINT).
  /// Supports format: H:m[:s[.SSSSSS]] where:
  ///   - H is hour (0-23)
  ///   - m is minute (0-59)
  ///   - s is an optional second (0-59); omitted seconds default to zero
  ///   - SSSSSS is optional fractional seconds (up to 6 digits for
  ///   microseconds)
  /// Expects timeString to be trimmed by CastExpr::removeWhiteSpaces.
  Expected<int64_t> castStringToTime(
      StringView timeString,
      const tz::TimeZone* timeZone,
      int64_t sessionStartTimeMs) const override;

  // Allows casting 'NaN', 'Infinity', '-Infinity', 'Inf', '-Inf', and these
  // strings with different letter cases to real.
  Expected<float> castStringToReal(const StringView& data) const override;

  // Allows casting 'NaN', 'Infinity', '-Infinity', 'Inf', '-Inf', and these
  // strings with different letter cases to double.
  Expected<double> castStringToDouble(const StringView& data) const override;

  /// When casting from string to integral, floating-point, decimal, date, and
  /// timestamp types, Spark hook trims all leading and trailing UTF8
  /// whitespaces before cast.
  StringView removeWhiteSpaces(const StringView& view) const override;

  // Supports Spark boolean to timestamp cast.
  Expected<Timestamp> castBooleanToTimestamp(bool seconds) const override;

  const TimestampToStringOptions& timestampToStringOptions() const override {
    return timestampToStringOptions_;
  }

  TimestampToStringOptions timestampUtcToStringOptions() const override;

  bool truncate() const override {
    return mode_ == SparkCastMode::kLegacy;
  }

  bool applyTryCastRecursively() const override {
    return true;
  }

  bool decimalToFloatHighPrecisionCastEnabled() const override;

  exec::PolicyType getPolicy() const override;

  // Spark supports TIMESTAMP_UTC casts.
  bool supportsTimestampUtc() const override {
    return true;
  }

  void castDateTimestampToGMT(
      Timestamp& timestamp,
      const tz::TimeZone& timeZone) const override;

  bool isDateOverflowForTimestampUtc(int64_t days) const override;

  /// Spark formats small decimals in scientific notation only in legacy mode.
  /// ANSI and try casts return plain strings.
  bool isScientific() const override {
    return mode_ == SparkCastMode::kLegacy;
  }

 private:
  // Casts a number to a timestamp. The number is treated as the number of
  // seconds since the epoch (1970-01-01 00:00:00 UTC).
  // Supports integer and floating-point types.
  template <typename T>
  Expected<Timestamp> castNumberToTimestamp(T value, bool allowOverflow) const;

  const core::QueryConfig& config_;

  // Legacy casts truncate out-of-range values and format small decimals in
  // scientific notation. ANSI and try casts do neither.
  const SparkCastMode mode_;

  /// 1) Does not follow 'isLegacyCast'. 2) The conversion precision is
  /// microsecond. 3) Does not append trailing zeros. 4) Adds a positive
  /// sign at first if the year exceeds 9999. 5) Respects the configured
  /// session timezone.
  TimestampToStringOptions timestampToStringOptions_ = {
      .precision = TimestampToStringOptions::Precision::kMicroseconds,
      .leadingPositiveSign = true,
      .skipTrailingZeros = true,
      .zeroPaddingYear = true,
      .dateTimeSeparator = ' '};
};
} // namespace facebook::velox::functions::sparksql
