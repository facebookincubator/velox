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

#include "folly/Benchmark.h"
#include "velox/dwio/nimble/encodings/DictionaryEncoding.h"
#include "velox/dwio/nimble/encodings/benchmarks/BenchmarkUtils.h"

using namespace facebook::nimble;
using namespace facebook::nimble::benchmarks;

#define DICT_BENCH(Pattern, DataExpr)                        \
  BENCHMARK(Dict_Encode_##Pattern, iters) {                  \
    Vector<uint32_t> data{benchmarkPool().get()};            \
    BENCHMARK_SUSPEND {                                      \
      data = DataExpr;                                       \
    }                                                        \
    encodeBenchmark<DictionaryEncoding<uint32_t>>(           \
        EncodingType::Dictionary, data, iters);              \
  }                                                          \
  BENCHMARK(Dict_Decode_##Pattern, iters) {                  \
    std::string encoded;                                     \
    BENCHMARK_SUSPEND {                                      \
      auto data = DataExpr;                                  \
      encoded = encodeData<DictionaryEncoding<uint32_t>>(    \
          EncodingType::Dictionary, data);                   \
    }                                                        \
    decodeBenchmark<uint32_t>(encoded, kNumElements, iters); \
  }                                                          \
  BENCHMARK_DRAW_LINE()

DICT_BENCH(Random, makeRandom<uint32_t>());
DICT_BENCH(Narrow8bit, makeNarrow<uint32_t>(8));
DICT_BENCH(Constant, makeConstant<uint32_t>(42));
DICT_BENCH(MainlyConstant, makeMainlyConstant<uint32_t>(42));
DICT_BENCH(RunLength, makeRunLength<uint32_t>());
DICT_BENCH(Increasing, makeIncreasing<uint32_t>());
DICT_BENCH(LowCardinality64, makeLowCardinality<uint32_t>(64));
DICT_BENCH(LowCardinality1024, makeLowCardinality<uint32_t>(1024));

#undef DICT_BENCH

// Encodes with a sorted alphabet. Random values are nearly all distinct, so
// their alphabet is as long as the input. Increasing values, such as
// timestamps, have an alphabet that is sorted already in first-occurrence
// order.
#define DICT_SORTED_ALPHABET_BENCH(Type, Pattern, DataExpr)        \
  BENCHMARK(Dict_EncodeSortedAlphabet_##Type##_##Pattern, iters) { \
    Vector<Type> data{benchmarkPool().get()};                      \
    BENCHMARK_SUSPEND {                                            \
      data = DataExpr;                                             \
    }                                                              \
    encodeBenchmark<DictionaryEncoding<Type>>(                     \
        EncodingType::Dictionary,                                  \
        data,                                                      \
        iters,                                                     \
        Encoding::Options{.sortDictionaryAlphabet = true});        \
  }

DICT_SORTED_ALPHABET_BENCH(uint32_t, Random, makeRandom<uint32_t>());
DICT_SORTED_ALPHABET_BENCH(
    uint32_t,
    LowCardinality1024,
    makeLowCardinality<uint32_t>(1024));
DICT_SORTED_ALPHABET_BENCH(uint32_t, Increasing, makeIncreasing<uint32_t>());
DICT_SORTED_ALPHABET_BENCH(uint64_t, Random, makeRandom<uint64_t>());
DICT_SORTED_ALPHABET_BENCH(
    uint64_t,
    LowCardinality1024,
    makeLowCardinality<uint64_t>(1024));
DICT_SORTED_ALPHABET_BENCH(uint64_t, Increasing, makeIncreasing<uint64_t>());

#undef DICT_SORTED_ALPHABET_BENCH

int main() {
  facebook::velox::memory::MemoryManager::initialize({});
  folly::runBenchmarks();
}
