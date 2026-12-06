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

import java.math.BigDecimal;
import java.math.RoundingMode;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashSet;
import java.util.Locale;
import java.util.Random;
import java.util.Set;

/**
 * Regenerate from this directory with Java 17 on PATH:
 *
 *   java GenerateJava17CastCorpus.java Java17CastCorpus.h
 *
 * Verify determinism by generating to a temporary file and comparing it with
 * Java17CastCorpus.h. Java is needed only for regeneration, never for GPU tests.
 * Java 17 is required because newer Double.toString implementations can differ.
 */
class GenerateJava17CastCorpus {
  private static final long SEED = 0x5EEDCA57L;
  private static final int[][] TARGETS = {
    {1, 0}, {5, 2}, {15, 4}, {18, 2}, {18, 18},
    {38, 0}, {38, 9}, {38, 19}, {38, 38}
  };

  // Halfway values, fast-path guards, integer rendering transitions and
  // precision boundaries. Include adjacent representable values and both signs.
  private static final double[] BOUNDARIES = {
    0.00005, 0.0001, 0.1, 0.5, 1.23445, 9.5, 9.995, 999.995, 37.175,
    45035996273704.96, 18014398509481984.0, 9223372036854775808.0,
    1e-38, 1e-19, 1e19, 1e23, 2e25, 1e38
  };

  private static Set<Long> doubleBits() {
    Set<Long> bits = new LinkedHashSet<>();
    for (long magnitude : new long[] {
        0L, 1L, 0x000fffffffffffffL, 0x0010000000000000L,
        0x7fefffffffffffffL, 0x7ff0000000000000L, 0x7ff8000000000000L,
        0x7ff0000000000001L}) {
      bits.add(magnitude);
      bits.add(magnitude | Long.MIN_VALUE);
    }
    for (double value : BOUNDARIES) {
      for (double neighbor : new double[] {
          Math.nextDown(value), value, Math.nextUp(value)}) {
        bits.add(Double.doubleToRawLongBits(neighbor));
        bits.add(Double.doubleToRawLongBits(-neighbor));
      }
    }
    Random random = new Random(SEED);
    // Sample all bits, then stratify exponent fields to keep the corpus rich
    // in finite decimal results as well as tiny values and overflow.
    for (int i = 0; i < 32; ++i) {
      bits.add(random.nextLong());
    }
    for (int[] range : new int[][] {
        {0, 0}, {1, 767}, {768, 895}, {896, 959}, {960, 1022},
        {1023, 1075}, {1076, 1150}, {1151, 2046}}) {
      for (int i = 0; i < 12; ++i) {
        long exponent = range[0] + random.nextInt(range[1] - range[0] + 1);
        bits.add((random.nextLong() & 0x800fffffffffffffL) | (exponent << 52));
      }
    }
    return bits;
  }

  private static Set<Integer> realBits() {
    Set<Integer> bits = new LinkedHashSet<>();
    for (int magnitude : new int[] {
        0, 1, 0x007fffff, 0x00800000, 0x7f7fffff, 0x7f800000,
        0x7fc00000, 0x7f800001}) {
      bits.add(magnitude);
      bits.add(magnitude | Integer.MIN_VALUE);
    }
    for (double boundary : BOUNDARIES) {
      float value = (float) boundary;
      for (float neighbor : new float[] {
          Math.nextDown(value), value, Math.nextUp(value)}) {
        bits.add(Float.floatToRawIntBits(neighbor));
        bits.add(Float.floatToRawIntBits(-neighbor));
      }
    }
    Random random = new Random(SEED);
    for (int i = 0; i < 32; ++i) {
      bits.add(random.nextInt());
    }
    for (int[] range : new int[][] {
        {0, 0}, {1, 31}, {32, 63}, {64, 100}, {101, 126},
        {127, 150}, {151, 191}, {192, 254}}) {
      for (int i = 0; i < 12; ++i) {
        int exponent = range[0] + random.nextInt(range[1] - range[0] + 1);
        bits.add((random.nextInt() & 0x807fffff) | (exponent << 23));
      }
    }
    return bits;
  }

  private static String expected(double value, int precision, int scale) {
    if (!Double.isFinite(value)) {
      return "nullptr";
    }
    BigDecimal rounded = new BigDecimal(Double.toString(value))
        .setScale(scale, RoundingMode.HALF_UP);
    if (rounded.precision() > precision) {
      return "nullptr";
    }
    return "\"" + rounded.unscaledValue().toString() + "\"";
  }

  private static void appendCase(StringBuilder out, String bits, double value) {
    out.append("    {").append(bits).append(", {");
    for (int i = 0; i < TARGETS.length; ++i) {
      if (i > 0) {
        out.append(", ");
      }
      out.append(expected(value, TARGETS[i][0], TARGETS[i][1]));
    }
    out.append("}},\n");
  }

  public static void main(String[] args) throws Exception {
    if (Runtime.version().feature() != 17) {
      throw new IllegalStateException("Regeneration requires Java 17");
    }
    if (args.length != 1) {
      throw new IllegalArgumentException(
          "Usage: java GenerateJava17CastCorpus.java Java17CastCorpus.h");
    }
    StringBuilder out = new StringBuilder("""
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

        // Generated with Java 17 and seed 0x5EEDCA57. Do not edit by hand.
        // Regenerate from this directory:
        //   java GenerateJava17CastCorpus.java Java17CastCorpus.h
        // Expectations: new BigDecimal(Double.toString(value)), then
        // setScale(scale, HALF_UP); precision overflow and nonfinite => nullptr.
        // REAL values are widened to double before Double.toString, as in Spark.

        #pragma once

        #include <cstdint>

        namespace facebook::velox::cudf_velox::java17_cast {

        struct DecimalTarget {
          int precision;
          int scale;
        };

        // clang-format off
        inline constexpr DecimalTarget kTargets[] = {
        """);
    for (int[] target : TARGETS) {
      out.append("    {").append(target[0]).append(", ")
          .append(target[1]).append("},\n");
    }
    out.append("""
        };

        template <typename Bits>
        struct DecimalCase {
          Bits bits;
          const char* unscaled[sizeof(kTargets) / sizeof(kTargets[0])];
        };

        inline constexpr DecimalCase<uint64_t> kDoubleCases[] = {
        """);
    for (long bits : doubleBits()) {
      appendCase(out, String.format(Locale.ROOT, "0x%016xULL", bits),
          Double.longBitsToDouble(bits));
    }
    out.append("};\n\ninline constexpr DecimalCase<uint32_t> kRealCases[] = {\n");
    for (int bits : realBits()) {
      appendCase(out, String.format(Locale.ROOT, "0x%08xU", bits),
          (double) Float.intBitsToFloat(bits));
    }
    out.append("""
        };
        // clang-format on

        } // namespace facebook::velox::cudf_velox::java17_cast
        """);
    Files.writeString(Path.of(args[0]), out, StandardCharsets.UTF_8);
  }
}
