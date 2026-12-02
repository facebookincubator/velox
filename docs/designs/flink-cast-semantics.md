# Flink CAST semantics vs. Velox Presto hooks

Compares CAST behavior of Flink 2.0 (batch mode) with Velox's
`PrestoCastHooks` and `PrestoCastPolicy`, and lists what `FlinkCastHooks` and
`FlinkCastPolicy` change or still need to change.

The Flink column is measured. The Presto column is read from `Conversions.h` and
`PrestoCastHooks`; it was not run, because the local Velox build was unavailable.

## Differences and where each one is handled

| # | Conversion | Flink (measured) | Presto (current) | Where it is handled | Status |
|---|---|---|---|---|---|
| 1 | DECIMAL to integer | Cuts the fraction toward zero (2.5 is 2, -2.5 is -2). | Rounds half away from zero. | Existing hook `truncate()` | Done: returns `true` |
| 2 | REAL/DOUBLE to integer | Cuts toward zero, NaN is 0, out-of-range saturates, TINYINT/SMALLINT wrap through INT. | Rounds. NaN and overflow are errors. | `getPolicy()` returns `FlinkCastPolicy`, implemented in `Converter` | Done |
| 3 | Integer narrowing, e.g. `CAST(2147483648 AS INT)`, `CAST(300 AS TINYINT)` | Wraps (-2147483648, 44). | Overflow error. | `Converter` integer branch gated by `TPolicy::truncate`: add `FlinkCastPolicy` | To do, a few lines |
| 4 | String to BOOLEAN: `y`, `yes`, `n`, `no` | Accepted, case-insensitive. | Rejected. | `castToBoolean<TPolicy>`: add `FlinkCastPolicy` to the Spark condition | To do, a few lines |
| 5 | BOOLEAN to STRING | `TRUE` / `FALSE` | `true` / `false` | New hook `booleanToStringUpperCase()` (default `false`), or a `FlinkCastPolicy` branch in `Converter<VARCHAR>` | To do |
| 6 | String to DATE, e.g. `'2020-1-2'` | Accepted. | Complete ISO 8601 only. | Existing hook `castStringToDate`, overridden in `FlinkCastHooks` | To do |
| 7 | String to DOUBLE/REAL | `Infinity` accepted, `inf` and `nan` rejected. | Same. | `castStringToDouble`, `castStringToReal` | Already consistent |
| 8 | TIMESTAMP to/from numeric | Not allowed. | Not allowed. | `castIntToTimestamp`, `castTimestampToBigint` | Already consistent |
| 9 | Numeric to STRING (`1.0`, `1.5E10`) | As shown. | Same. | No hook needed | Already consistent |
| 10 | Whitespace before string to INT (`' 12 '`) | 12 | `removeWhiteSpaces` returns the input unchanged. | Existing hook `removeWhiteSpaces` | To confirm: the frontend may already apply `BTRIM` |
| 11 | TIMESTAMP_UTC | Not exercised. | `supportsTimestampUtc()` is `false`. | Existing hook | Keep as is |

## New hooks needed

| Hook | Kind | Purpose | Default |
|---|---|---|---|
| `booleanToStringUpperCase()` | New virtual on `CastHooks` | Print BOOLEAN as `TRUE` / `FALSE`. | `false`, keeps Presto |
| `castStringToDate` | Existing, override in `FlinkCastHooks` | Accept non-ISO forms such as `'2020-1-2'`. | Presto: strict ISO |
| `removeWhiteSpaces` | Existing, only if the frontend does not trim | `' 12 '` to 12. | Returns the input |

Items 3 and 4 need no hook. They change the `std::is_same_v<TPolicy, ...>` conditions in
`Conversions.h`.

## Fuzz results

Inputs were evaluated by Flink at runtime and compared with a model of `FlinkCastPolicy`.
To stop the planner from folding them, each input was multiplied by `RAND_INTEGER(1) + 1`
(always 1, but not a constant). The same inputs gave identical results on open-source Flink
2.0.0 and on another Flink 2.0 build.

| Conversion | Cases per target | Mismatches |
|---|---|---|
| BIGINT to INT/SMALLINT/TINYINT (wrap) | 51 | 0 |
| DECIMAL to the four integer types (truncate, wrap on overflow) | 14 | 0 |
| DOUBLE to the four integer types | 123 | 0 |
| FLOAT to the four integer types | 123 | 0 |

The inputs include 0.5, -0.5, 2.5, the int and long limits and their neighbors, 2^63,
1e30, 1e300, NaN and both infinities.

### Pitfalls when testing Flink

- Constant expressions are folded by the planner, and the folding is not consistent with
  runtime. `CAST(1e30 AS BIGINT)` folds to `Long.MAX`, but `CAST(CAST('1e30' AS DOUBLE) AS BIGINT)`
  folds to 5076964154930102272 (the low 64 bits). At runtime both saturate to `Long.MAX`.
  Test with non-constant inputs.
- `CAST('NaN' AS FLOAT)` throws `NumberFormatException: Infinite or NaN` in Flink, so a FLOAT
  NaN or infinity cannot be built from a string. Build it from a DOUBLE instead.

### String to BOOLEAN (24 inputs)

| Input | Flink | Presto (current) |
|---|---|---|
| `t`, `T`, `1`, `true`, `TRUE` | true | true |
| `f`, `F`, `0`, `False` | false | false |
| `y`, `Y`, `yes`, `YES` | true | error |
| `n`, `N`, `no`, `No` | false | error |
| `on`, `off`, `2`, empty string, `' true'`, `'true '`, `abc` | error | error |

Flink is case-insensitive and does not trim. Its accepted set equals Spark's.
