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

#include "velox/functions/sparksql/FormatNumber.h"

#include <fmt/format.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <locale>
#include <string_view>

#include "velox/functions/sparksql/JavaFloatingDecimal.h"

namespace facebook::velox::functions::sparksql::detail {

namespace {

// Java DecimalFormat internally caps fraction digits at 340.
constexpr int32_t kMaxFractionDigits = 340;

// Custom numpunct that provides US-style thousands grouping without
// depending on system locale availability.
struct UsNumpunct : std::numpunct<char> {
  char do_thousands_sep() const override {
    return ',';
  }
  std::string do_grouping() const override {
    return "\3";
  }
  char do_decimal_point() const override {
    return '.';
  }
};

// Locale with US-style thousands grouping for fmt.
const std::locale& usLocale() {
  static const std::locale loc(std::locale::classic(), new UsNumpunct());
  return loc;
}

// Appends 0.<digits> * 10^decimalExponent using a comma as thousands separator
// and exactly 'places' fraction digits. Digits beyond 'digits' are zeros.
void appendFixed(
    std::string_view digits,
    int32_t decimalExponent,
    int32_t places,
    fmt::memory_buffer& buf) {
  const auto numDigits = static_cast<int32_t>(digits.size());
  const auto digitAt = [&](int32_t index) {
    return index >= 0 && index < numDigits ? digits[index] : '0';
  };
  if (decimalExponent <= 0) {
    buf.push_back('0');
  } else {
    for (int32_t i = 0; i < decimalExponent; ++i) {
      if (i > 0 && (decimalExponent - i) % 3 == 0) {
        buf.push_back(',');
      }
      buf.push_back(digitAt(i));
    }
  }
  if (places > 0) {
    buf.push_back('.');
    for (int32_t i = decimalExponent; i < decimalExponent + places; ++i) {
      buf.push_back(digitAt(i));
    }
  }
}

} // namespace

void formatInteger(
    int64_t value,
    int32_t decimalPlaces,
    exec::StringWriter& out) {
  int32_t cappedPlaces = std::min(decimalPlaces, kMaxFractionDigits);

  // Use fmt::memory_buffer (stack-allocated for typical sizes) to avoid
  // per-row heap allocation.
  fmt::memory_buffer buf;
  fmt::format_to(std::back_inserter(buf), usLocale(), "{:Ld}", value);

  if (cappedPlaces > 0) {
    buf.push_back('.');
    for (int32_t i = 0; i < cappedPlaces; ++i) {
      buf.push_back('0');
    }
  }

  out.append(std::string_view(buf.data(), buf.size()));
}

void formatFloatingPoint(
    double value,
    int32_t decimalPlaces,
    exec::StringWriter& out) {
  if (std::isnan(value)) {
    out.append("NaN");
    return;
  }
  if (std::isinf(value)) {
    // Java DecimalFormat with US locale uses the infinity symbol (U+221E).
    if (value < 0) {
      out.append("-\xE2\x88\x9E");
    } else {
      out.append("\xE2\x88\x9E");
    }
    return;
  }

  int32_t cappedPlaces = std::min(decimalPlaces, kMaxFractionDigits);

  // Use fmt::memory_buffer (stack-allocated for typical sizes) to avoid
  // per-row heap allocation.
  fmt::memory_buffer buf;
  if (std::signbit(value)) {
    buf.push_back('-');
  }

  // Zero has no digits.
  const double magnitude = std::abs(value);
  const auto javaDigits =
      magnitude == 0 ? JavaDecimalDigits{} : toJavaDecimalDigits(magnitude);

  // DecimalFormat rounds Java's digits with HALF_EVEN when they extend past
  // 'cappedPlaces'. It breaks a tie on a final 5 by whether Java rounded the
  // digits up or derived them exactly, which matches rounding the exact value.
  // Before Java 25.0.3, it skips that check when Java's digits are 5.0E-n
  // (JDK-8369050), so it formats 5.0E-5 to 4 places as 0.0000.
  if (cappedPlaces < javaDigits.size - javaDigits.decimalExponent) {
    fmt::format_to(
        std::back_inserter(buf),
        usLocale(),
        "{:.{}Lf}",
        magnitude,
        cappedPlaces);
  } else {
    appendFixed(
        std::string_view(javaDigits.digits.data(), javaDigits.size),
        javaDigits.decimalExponent,
        cappedPlaces,
        buf);
  }
  out.append(std::string_view(buf.data(), buf.size()));
}

} // namespace facebook::velox::functions::sparksql::detail
