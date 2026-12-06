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

#include "velox/expression/CastHooks.h"
#include "velox/expression/EvalCtx.h"

namespace facebook::velox::exec {

// This class provides cast hooks following Presto semantics.
class PrestoCastHooks : public CastHooks {
 public:
  explicit PrestoCastHooks(const core::QueryConfig& config);

  // Uses the default implementation of 'castFromDateString'.
  Expected<Timestamp> castStringToTimestamp(
      const StringView& view,
      bool adjustTimezone) const override;

  Expected<Timestamp> castIntToTimestamp(int64_t seconds) const override;

  Expected<Timestamp> castBooleanToTimestamp(bool seconds) const override;

  Expected<int64_t> castTimestampToBigint(Timestamp timestamp) const override;

  Expected<std::optional<Timestamp>> castDoubleToTimestamp(
      double seconds) const override;

  // Uses standard cast mode to cast from string to date.
  Expected<int32_t> castStringToDate(
      const StringView& dateString) const override;

  Expected<int64_t> castStringToTime(
      StringView timeString,
      const tz::TimeZone* timeZone,
      int64_t sessionStartTimeMs) const override;

  // Allows casting 'NaN', 'Infinity', and '-Infinity' to real, but not 'Inf' or
  // these strings with different letter cases unless the
  // cast_string_to_floating_point_lenient_inf_nan query config is set.
  Expected<float> castStringToReal(const StringView& data) const override;

  // Allows casting 'NaN', 'Infinity', and '-Infinity' to double, but not 'Inf'
  // or these strings with different letter cases unless the
  // cast_string_to_floating_point_lenient_inf_nan query config is set.
  Expected<double> castStringToDouble(const StringView& data) const override;

  // Returns the input as is.
  StringView removeWhiteSpaces(const StringView& view) const override;

  // Removes the leading and trailing bytes 0x01 through 0x20 and Unicode white
  // spaces.
  StringView removeWhiteSpacesForIntegral(
      const StringView& view) const override;

  // Returns cast options following 'isLegacyCast' and session timezone.
  const TimestampToStringOptions& timestampToStringOptions() const override;

  // Presto does not support TIMESTAMP_UTC casts.
  TimestampToStringOptions timestampUtcToStringOptions() const override {
    VELOX_UNSUPPORTED("Cast from TIMESTAMP_UTC to VARCHAR is not supported");
  }

  bool truncate() const override {
    return false;
  }

  bool applyTryCastRecursively() const override {
    return false;
  }

  PolicyType getPolicy() const override;

  // Presto does not support TIMESTAMP_UTC casts.
  bool supportsTimestampUtc() const override {
    return false;
  }

  bool isScientific() const override {
    return false;
  }

 private:
  const bool legacyCast_;
  // See QueryConfig::kCastStringToFloatingPointLenientInfNan.
  const bool lenientInfNan_;
  TimestampToStringOptions options_ = {
      .precision = TimestampToStringOptions::Precision::kMilliseconds};
};
} // namespace facebook::velox::exec
