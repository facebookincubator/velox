/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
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

#include "velox/dwio/nimble/encodings/tests/EncodingViewTestUtils.h"

#include <cstdint>
#include <cstring>
#include <string>

#include <gtest/gtest.h>

#include "velox/dwio/nimble/common/tests/GTestUtils.h"
#include "velox/dwio/nimble/encodings/DeltaBlockEncoding.h"
#include "velox/dwio/nimble/encodings/common/EncodingPrefix.h"

using namespace facebook;

using DeltaBlockEncodingViewTest = nimble::test::EncodingViewTest;

TEST_P(DeltaBlockEncodingViewTest, readsDeltaBlockEncoding) {
  nimble::Encoding::Options options;
  options.deltaBlockSize = 4;

  expectReads<nimble::DeltaBlockEncoding<int32_t>>(
      makeVector<int32_t>({-10, -9, -9, -1, 0, 2, 2, 17, 18, 40, 41}),
      {10, 0, 3, 4, 7, 8},
      options);
  expectReads<nimble::DeltaBlockEncoding<uint64_t>>(
      makeVector<uint64_t>({0, 0, 1, 5, 9, 9, 100, 150, 151, 1000}),
      {9, 0, 1, 4, 6, 8},
      options);
}

TEST_P(DeltaBlockEncodingViewTest, concurrent) {
  nimble::Encoding::Options options;
  options.deltaBlockSize = 64;

  nimble::Vector<uint64_t> values{pool_.get()};
  values.reserve(kConcurrentRows);
  uint64_t value{1000};
  for (uint32_t i = 0; i < kConcurrentRows; ++i) {
    value += 1 + (i % 7);
    values.push_back(value);
  }

  expectConcurrentReads<nimble::DeltaBlockEncoding<uint64_t>>(
      values, randomizedPositions(/*seed=*/41), options);
}

TEST_P(DeltaBlockEncodingViewTest, rebindReadsNewValuesAtTheSameAddress) {
  using Encoder = nimble::test::Encoder<nimble::DeltaBlockEncoding<int32_t>>;
  const nimble::Encoding::Options options{
      .cacheEncodingView = cacheEncodingView()};
  // The encodings differ only in their block base, so that the second,
  // written over the first, puts its packed data at the same address.
  const auto first = Encoder::encode(
      *buffer_,
      makeVector<int32_t>({10, 11, 12, 13}),
      nimble::CompressionType::Uncompressed,
      options);
  const auto second = Encoder::encode(
      *buffer_,
      makeVector<int32_t>({20, 21, 22, 23}),
      nimble::CompressionType::Uncompressed,
      options);
  ASSERT_EQ(first.size(), second.size());
  std::string bytes{first};
  auto view = nimble::createEncodingView(bytes, pool_.get(), options);
  // Leaves the third row in the read cache of this thread.
  int32_t value{0};
  view->readAt(2, &value);
  ASSERT_EQ(value, 12);

  std::memcpy(bytes.data(), second.data(), second.size());
  ASSERT_TRUE(view->rebind(bytes, options));
  view->readAt(2, &value);
  EXPECT_EQ(value, 22);
  view->readAt(3, &value);
  EXPECT_EQ(value, 23);
}

TEST_P(DeltaBlockEncodingViewTest, rejectsTruncatedData) {
  nimble::Encoding::Options options;
  options.cacheEncodingView = cacheEncodingView();
  options.deltaBlockSize = 3;
  const auto values = makeVector<uint32_t>({0, 3, 6, 9, 12});
  const auto encoded =
      nimble::test::Encoder<nimble::DeltaBlockEncoding<uint32_t>>::encode(
          *buffer_, values, nimble::CompressionType::Uncompressed, options);
  // Keeps the prefix, the block size, the block count and the two one-byte
  // block bases, and drops the bit widths.
  const auto bitWidthsIndex = nimble::EncodingPrefix::serializedSize(
                                  static_cast<uint32_t>(values.size()),
                                  /*useVarint=*/false) +
      4;
  const std::string truncated{encoded.substr(0, bitWidthsIndex)};
  NIMBLE_ASSERT_FILE_THROW(
      nimble::createEncodingView(truncated, pool_.get(), options),
      "Truncated DeltaBlock bit widths.");
}

INSTANTIATE_ENCODING_VIEW_TEST_SUITE(DeltaBlockEncodingViewTest);
