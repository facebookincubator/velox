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

#include "velox/type/Conversions.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <iterator>
#include <string_view>

#include "velox/functions/lib/string/StringImpl.h"

DEFINE_bool(
    experimental_enable_legacy_cast,
    false,
    "Experimental feature flag for backward compatibility with previous output"
    " format of type conversions used for casting. This is a temporary solution"
    " that aims to facilitate a seamless transition for users who rely on the"
    " legacy behavior and hence can change in the future.");

namespace facebook::velox::util {

namespace {

// Holds a float or double formatted by fmt, or its significant digits, without
// heap allocation.
using FormatBuffer = fmt::basic_memory_buffer<char, 32>;

// Parses 'formatted', a finite non-zero floating-point value formatted by fmt,
// e.g. '-1032205760', '0.0001234' or '1.2e-05'. Stores its significant digits
// without leading and trailing zeros in 'digits' and returns the decimal
// exponent of the first one.
int32_t parseDecimal(std::string_view formatted, FormatBuffer& digits) {
  auto mantissa = formatted;
  int32_t exponent{0};
  if (const auto exponentPosition = mantissa.find('e');
      exponentPosition != std::string_view::npos) {
    auto exponentText = mantissa.substr(exponentPosition + 1);
    if (exponentText.front() == '+') {
      exponentText.remove_prefix(1);
    }
    std::from_chars(
        exponentText.data(),
        exponentText.data() + exponentText.size(),
        exponent);
    mantissa = mantissa.substr(0, exponentPosition);
  }
  if (mantissa.front() == '-') {
    mantissa.remove_prefix(1);
  }

  // Decimal exponent of the first character of 'mantissa'.
  exponent +=
      static_cast<int32_t>(std::min(mantissa.find('.'), mantissa.size())) - 1;
  digits.clear();
  for (const auto character : mantissa) {
    if (character == '.') {
      continue;
    }
    if (digits.size() == 0 && character == '0') {
      --exponent;
      continue;
    }
    digits.push_back(character);
  }
  VELOX_DCHECK_GT(digits.size(), 0, "Value must be non-zero: {}", formatted);
  while (digits[digits.size() - 1] == '0') {
    digits.resize(digits.size() - 1);
  }
  return exponent;
}

template <typename T>
std::string toScientificNotationImpl(T value) {
  // The default format of fmt uses the shortest decimal that rounds to
  // 'value', e.g. '1032205760' or '5e-324'.
  FormatBuffer formatted;
  fmt::format_to(std::back_inserter(formatted), FMT_COMPILE("{}"), value);
  FormatBuffer digits;
  auto exponent = parseDecimal({formatted.data(), formatted.size()}, digits);
  if (digits.size() == 1 && std::fpclassify(value) == FP_SUBNORMAL) {
    // The closest decimal with two digits differs from the shortest one only
    // for subnormal values. Then it is closer to 'value', so it rounds to
    // 'value' as well.
    formatted.clear();
    fmt::format_to(std::back_inserter(formatted), FMT_COMPILE("{:.1e}"), value);
    exponent = parseDecimal({formatted.data(), formatted.size()}, digits);
  }

  FormatBuffer result;
  if (value < 0) {
    result.push_back('-');
  }
  result.push_back(digits[0]);
  result.push_back('.');
  if (digits.size() == 1) {
    result.push_back('0');
  } else {
    result.append(digits.data() + 1, digits.data() + digits.size());
  }
  result.push_back('E');
  fmt::format_to(std::back_inserter(result), FMT_COMPILE("{}"), exponent);
  return std::string(result.data(), result.size());
}

} // namespace

std::string toScientificNotation(float value) {
  return toScientificNotationImpl(value);
}

std::string toScientificNotation(double value) {
  return toScientificNotationImpl(value);
}

/// folly's tryTo doesn't ignore control characters or other unicode whitespace.
/// We trim the string for control and unicode whitespace
/// from both directions and return a StringView of the result.
std::string_view trimWhiteSpace(const char* data, size_t length) {
  if (length == 0) {
    return std::string_view(data, 0);
  }

  int startIndex = 0;
  int endIndex = length - 1;
  const auto end = data + length;
  int size = 0;

  // We need to trim unicode chars and control chars
  // from left side of the string.
  for (auto i = 0; i < length;) {
    size = 0;
    auto isWhiteSpaceOrControlChar = false;

    if (data[i] & 0x80) {
      // Unicode - only check for whitespace.
      auto codePoint = utf8proc_codepoint(data + i, end, size);
      isWhiteSpaceOrControlChar =
          velox::functions::stringImpl::isUnicodeWhiteSpace(codePoint);
    } else {
      // Ascii - Check for both whitespace and control chars
      isWhiteSpaceOrControlChar =
          velox::functions::stringImpl::isAsciiWhiteSpace(data[i]) ||
          (data[i] > 0 && data[i] < 32);
    }

    if (!isWhiteSpaceOrControlChar) {
      startIndex = i;
      break;
    }

    i += size > 0 ? size : 1;
  }

  // Trim whitespace from right side.
  for (int i = length - 1; i >= startIndex; i--) {
    size = 0;
    auto isWhiteSpaceOrControlChar = false;

    if (data[i] & 0x80) {
      // Unicode - only check for whitespace.
      utf8proc_int32_t codePoint;
      // Find the right codepoint
      while ((codePoint = utf8proc_codepoint(data + i, end, size)) < 0 &&
             i > startIndex) {
        i--;
      }
      isWhiteSpaceOrControlChar =
          velox::functions::stringImpl::isUnicodeWhiteSpace(codePoint);
    } else {
      // Ascii - check if control char or whitespace
      isWhiteSpaceOrControlChar =
          velox::functions::stringImpl::isAsciiWhiteSpace(data[i]) ||
          (data[i] > 0 && data[i] < 32);
    }

    if (!isWhiteSpaceOrControlChar) {
      endIndex = i;
      break;
    }
  }

  // If we end on a unicode char make sure we add that to the end.
  auto charSize = size > 0 ? size : 1;
  return std::string_view(data + startIndex, endIndex - startIndex + charSize);
}

} // namespace facebook::velox::util
