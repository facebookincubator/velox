====================
Conversion Functions
====================

.. spark:function:: cast(value AS type) -> type

    Explicitly cast a ``value`` to a specified ``type``.

    Behavior depends on the source and target types. Unless otherwise noted
    below, examples reflect behavior when Spark ANSI mode is disabled.

    * If the ``value`` exceeds the range of the ``type``, behavior is
      type-dependent and documented in the corresponding section below.

    * If the ``value`` has an invalid format or contains characters incompatible
      with the target ``type``, the result is type-dependent and documented in
      the corresponding section below.

.. spark:function:: try_cast(value AS type) -> type

    Returns the ``value`` cast to ``type`` if possible, or NULL if not possible.
    Its behavior is independent of the ANSI mode setting, and it acts identically
    to cast with ANSI mode enabled but returns NULL rather than throwing errors
    for failure to cast.
    ``try_cast`` differs from ``cast`` function with ANSI mode disabled in following case:

    * If the ``value`` cannot fit within the domain of ``type``, the result is NULL. ::

        SELECT try_cast(128 as tinyint); -- NULL
        SELECT try_cast(cast(550000.0 as DECIMAL(8, 1)) as smallint); -- NULL
        SELECT try_cast(1e12 as int); -- NULL

Expression-level cast modes
---------------------------

``spark_ansi_cast`` and ``spark_legacy_cast`` are internal special form names
registered with Spark SQL functions to preserve Spark's per-expression cast
mode. These are not Spark SQL functions. ``spark_ansi_cast`` applies ANSI
behavior for supported cast pairs regardless of the session ANSI setting.
``spark_legacy_cast`` applies non-ANSI Spark cast behavior regardless of the
session ANSI setting.

String boundary trimming
------------------------

Casts from strings to integral, floating-point, DECIMAL, BOOLEAN, DATE,
TIMESTAMP, TIMESTAMP_NTZ and TIME types remove the bytes ``0x00`` through
``0x20``, which are the C0 control characters and the space, from both ends of
the string before parsing. Other characters at the ends are not removed, so DEL
(``0x7F``) or a Unicode space such as ``U+2000`` at either end makes the string
invalid.

::

  SELECT cast('\t 123 \n' as int); -- 123
  SELECT cast('123\u007F' as int); -- NULL (ANSI OFF) / ERROR (ANSI ON)
  SELECT cast('\u2000123' as int); -- NULL (ANSI OFF) / ERROR (ANSI ON)

.. note::
   Spark 4.3 also removes DEL from both ends in casts to integral, BOOLEAN,
   DATE, TIMESTAMP, TIMESTAMP_NTZ and TIME types, and returns 123 for
   ``cast('123\u007F' as int)``. `SPARK-59182`_ proposes to remove only the
   bytes ``0x00`` through ``0x20`` in all casts from strings.

.. _SPARK-59182: https://issues.apache.org/jira/browse/SPARK-59182

Cast from UNKNOWN Type
----------------------

Casting from UNKNOWN type to all other scalar types is supported, e.g., cast(NULL as int).

Cast to Integral Types
----------------------

Integral types include bigint, integer, smallint, and tinyint.

From integral types
^^^^^^^^^^^^^^^^^^^

*(ANSI compliant)*

Casting one integral type to another is allowed. When the input value exceeds the range of result type,
a value of the result type is created forcedly with the input value when ANSI mode is disabled;
throws an error when ANSI mode is enabled.

Valid examples:

::

  SELECT cast(1234567 as bigint); -- 1234567
  SELECT cast(12 as tinyint); -- 12
  SELECT cast(1234 as tinyint); -- -46 (ANSI OFF) / ERROR (ANSI ON)
  SELECT cast(1234567 as smallint); -- -10617 (ANSI OFF) / ERROR (ANSI ON)

From floating-point types
^^^^^^^^^^^^^^^^^^^^^^^^^

*(ANSI compliant)*

Casting from floating-point input to an integral type truncates the input value.
It is allowed when the truncated result exceeds the range of result type when ANSI mode
is disabled; throws an error when ANSI mode is enabled.

Valid examples

::

  SELECT cast(12345.12 as bigint); -- 12345
  SELECT cast(12345.67 as bigint); -- 12345
  SELECT cast(127.1 as tinyint); -- 127
  SELECT cast(127.8 as tinyint); -- 127
  SELECT cast(1234567.89 as smallint); -- -10617 (ANSI OFF) / ERROR (ANSI ON)
  SELECT cast(cast('inf' as double) as bigint); -- 9223372036854775807 (ANSI OFF) / ERROR (ANSI ON)
  SELECT cast(cast('nan' as double) as integer); -- 0 (ANSI OFF) / ERROR (ANSI ON)
  SELECT cast(cast('nan' as double) as smallint); -- 0 (ANSI OFF) / ERROR (ANSI ON)
  SELECT cast(cast('nan' as double) as tinyint); -- 0 (ANSI OFF) / ERROR (ANSI ON)
  SELECT cast(cast('nan' as double) as bigint); -- 0 (ANSI OFF) / ERROR (ANSI ON)

From strings
^^^^^^^^^^^^

*(ANSI compliant)*

Casting a string to an integral type is allowed if the string represents a number within the range of result type.
Casting from strings that represent floating-point numbers truncates the
decimal part of the input value when ANSI mode is disabled; throws an
error otherwise.

Leading and trailing bytes ``0x00`` through ``0x20`` are removed before parsing.

Casting from other invalid strings returns NULL when ANSI mode is disabled;
throws an error otherwise.

Valid examples

::

  SELECT cast('12345' as bigint); -- 12345
  SELECT cast('+1' as tinyint); -- 1
  SELECT cast('-1' as tinyint); -- -1
  SELECT cast('12345.67' as bigint); -- 12345 (ANSI OFF) / ERROR (ANSI ON)
  SELECT cast('1.2' as tinyint); -- 1 (ANSI OFF) / ERROR (ANSI ON)
  SELECT cast('-1.8' as tinyint); -- -1 (ANSI OFF) / ERROR (ANSI ON)
  SELECT cast('+1' as tinyint); -- 1
  SELECT cast('1.' as tinyint); -- 1 (ANSI OFF) / ERROR (ANSI ON)
  SELECT cast('-1' as tinyint); -- -1
  SELECT cast('-1.' as tinyint); -- -1 (ANSI OFF) / ERROR (ANSI ON)
  SELECT cast('0.' as tinyint); -- 0 (ANSI OFF) / ERROR (ANSI ON)
  SELECT cast('.' as tinyint); -- 0 (ANSI OFF) / ERROR (ANSI ON)
  SELECT cast('-.' as tinyint); -- 0 (ANSI OFF) / ERROR (ANSI ON)

Invalid examples

::

  SELECT cast('1234567' as tinyint); -- NULL (ANSI OFF) / ERROR (ANSI ON)
  SELECT cast('1a' as tinyint); -- NULL (ANSI OFF) / ERROR (ANSI ON)
  SELECT cast('' as tinyint); -- NULL (ANSI OFF) / ERROR (ANSI ON)
  SELECT cast('1,234,567' as bigint); -- NULL (ANSI OFF) / ERROR (ANSI ON)
  SELECT cast('1'234'567' as bigint); -- NULL (ANSI OFF) / ERROR (ANSI ON)
  SELECT cast('nan' as bigint); -- NULL (ANSI OFF) / ERROR (ANSI ON)
  SELECT cast('infinity' as bigint); -- NULL (ANSI OFF) / ERROR (ANSI ON)

From decimal
^^^^^^^^^^^^

*(ANSI compliant)*

The decimal part will be truncated for casting to an integer.
It is allowed when the truncated result exceeds the range of result type when ANSI mode
is disabled; throws an error when ANSI mode is enabled.

.. note::

    When ANSI mode is enabled, Spark converts a long decimal (precision greater than
    18) to DOUBLE before casting it to TINYINT, SMALLINT or INTEGER, while Velox
    truncates the exact decimal value. Short decimals are cast exactly in both. Results can differ when the DOUBLE conversion rounds the
    value up to the next integer. For example,
    ``cast(cast(127.999999999999999999 as DECIMAL(21, 18)) as tinyint)`` throws an
    error in Spark but returns 127 in Velox. Casting to BIGINT is exact in both.

Valid examples

::

  SELECT cast(cast(2.56 as DECIMAL(6, 2)) as bigint); -- 2
  SELECT cast(cast(3.46 as DECIMAL(6, 2)) as bigint); -- 3
  SELECT cast(cast(5500.0 as DECIMAL(5, 1)) as tinyint); -- 124 (ANSI OFF) / ERROR (ANSI ON)
  SELECT cast(cast(2147483648.90 as DECIMAL(12, 2)) as tinyint); -- 0 (ANSI OFF) / ERROR (ANSI ON)
  SELECT cast(cast(2147483648.90 as DECIMAL(12, 2)) as integer); -- -2147483648 (ANSI OFF) / ERROR (ANSI ON)
  SELECT cast(cast(2147483648.90 as DECIMAL(12, 2)) as bigint); -- 2147483648

From timestamp
^^^^^^^^^^^^^^

*(ANSI compliant)*

Casting timestamp as integral types returns the number of seconds by converting timestamp as microseconds,
dividing by the number of microseconds in a second, and then rounding down to the nearest second since the
epoch (1970-01-01 00:00:00 UTC).

In ANSI mode, conversion overflow causes an exception to be thrown; otherwise, returns NULL.

Valid examples

::

  SELECT cast(cast('1970-01-01 00:00:00' as timestamp) as bigint); -- 0
  SELECT cast(cast('1970-01-01 00:00:00' as timestamp) as smallint); -- 0
  SELECT cast(cast('1970-01-01 00:00:00' as timestamp) as tinyint); -- 0
  SELECT cast(cast('2000-01-01 12:21:56' as timestamp) as bigint); -- 946684916
  SELECT cast(cast('2025-02-25 08:00:26.88' as timestamp) as bigint); -- 1740470426
  SELECT cast(cast('2025-02-25 08:00:26.88' as timestamp) as integer); -- 1740470426

Invalid examples

::

  SELECT cast(cast('2025-02-25 08:00:26.88' as timestamp) as smallint); -- NULL (ANSI OFF) / ERROR (ANSI ON)
  SELECT cast(cast('2025-02-25 08:00:26.88' as timestamp) as tinyint); -- NULL (ANSI OFF) / ERROR (ANSI ON)

Cast to Floating-Point Types
----------------------------

From strings
^^^^^^^^^^^^

*(ANSI compliant)*

Casting a string to ``REAL`` or ``DOUBLE`` accepts decimal and scientific
notation, an optional leading sign, and the case-insensitive special literals
``nan``, ``inf``, ``infinity`` (optionally signed). Values that overflow the
target type produce ``Infinity`` rather than an error, matching Spark.

Casting from invalid strings returns NULL when ANSI mode is disabled; throws an
error otherwise.
Leading and trailing bytes ``0x00`` through ``0x20`` are removed before parsing.

Valid examples

::

  SELECT cast('1.5' as double); -- 1.5
  SELECT cast('-3.14E-2' as real); -- -0.0314
  SELECT cast('1.5e10' as double); -- 1.5E10
  SELECT cast('nan' as double); -- NaN (case insensitive)
  SELECT cast('-Infinity' as double); -- -Infinity (case insensitive)
  SELECT cast('1e39' as real); -- Infinity (overflow)
  SELECT cast('1e309' as double); -- Infinity (overflow)

Invalid examples

::

  SELECT cast('abc' as double); -- NULL (ANSI OFF) / ERROR (ANSI ON)
  SELECT cast('1.2a' as double); -- NULL (ANSI OFF) / ERROR (ANSI ON)
  SELECT cast('1.2.3' as real); -- NULL (ANSI OFF) / ERROR (ANSI ON)
  SELECT cast('' as double); -- NULL (ANSI OFF) / ERROR (ANSI ON)

From floating-point types
^^^^^^^^^^^^^^^^^^^^^^^^^

Casting DOUBLE to REAL rounds to the nearest REAL value and never fails, in
every cast mode including ``try_cast``. Values beyond the REAL range become
``Infinity`` or ``-Infinity``, except values less than half an ulp beyond the
REAL maximum, which round to it. NaN and +/-Infinity are preserved.

::

  SELECT cast(1.5D as real); -- 1.5
  SELECT cast(3.4028235E38D as real); -- 3.4028235E38
  SELECT cast(3.4028236E38D as real); -- Infinity
  SELECT try_cast(-1.7E308D as real); -- -Infinity
  SELECT cast(cast('nan' as double) as real); -- NaN

Cast to Boolean
---------------

From VARCHAR
^^^^^^^^^^^^

*(ANSI compliant)*

The strings `t, f, y, n, 1, 0, yes, no, true, false` and their upper case
equivalents are allowed to be cast to boolean.
Casting from invalid strings throws an error when ANSI mode is enabled,
or returns NULL when ANSI mode is disabled.
Leading and trailing bytes ``0x00`` through ``0x20`` are removed before parsing.

Valid examples

::

  SELECT cast('1' as boolean); -- true
  SELECT cast('0' as boolean); -- false
  SELECT cast('t' as boolean); -- true (case insensitive)
  SELECT cast('true' as boolean); -- true (case insensitive)
  SELECT cast('f' as boolean); -- false (case insensitive)
  SELECT cast('false' as boolean); -- false (case insensitive)
  SELECT cast('y' as boolean); -- true (case insensitive)
  SELECT cast('yes' as boolean); -- true (case insensitive)
  SELECT cast('n' as boolean); -- false (case insensitive)
  SELECT cast('no' as boolean); -- false (case insensitive)

Invalid examples

::

  SELECT cast('1.7E308' as boolean); -- NULL (ANSI OFF) / ERROR (ANSI ON)
  SELECT cast('nan' as boolean); -- NULL (ANSI OFF) / ERROR (ANSI ON)
  SELECT cast('infinity' as boolean); -- NULL (ANSI OFF) / ERROR (ANSI ON)
  SELECT cast('12' as boolean); -- NULL (ANSI OFF) / ERROR (ANSI ON)
  SELECT cast('-1' as boolean); -- NULL (ANSI OFF) / ERROR (ANSI ON)
  SELECT cast('tr' as boolean); -- NULL (ANSI OFF) / ERROR (ANSI ON)
  SELECT cast('tru' as boolean); -- NULL (ANSI OFF) / ERROR (ANSI ON)

Cast to String
--------------
From floating-point types
^^^^^^^^^^^^^^^^^^^^^^^^^

Casting a finite non-zero REAL or DOUBLE to STRING returns plain notation if the absolute value is at least
:math:`10^{-3}` and less than :math:`10^7`, and computerized scientific notation otherwise. The result is the closest
decimal to the input value among those with the fewest digits that round-trip to it. If one digit is enough, the result
is the closest two-digit decimal instead, e.g. '4.9E-324' rather than '5.0E-324' for the smallest positive DOUBLE. On
Java 18 and earlier, Spark returns different digits for some values, mostly large ones, e.g. '3.0000001E10' for REAL
3.0E10 and '9.999999999999999E22' for DOUBLE 1.0E23. Positive and negative zero return '0.0' and '-0.0'. Positive and
negative infinity return 'Infinity' and '-Infinity', and NaN returns 'NaN'.

Valid examples

::

  SELECT cast(12345.0D as string); -- '12345.0'
  SELECT cast(1.0E-5 as string); -- '1.0E-5'
  SELECT cast(1.0E23 as string); -- '1.0E23'
  SELECT cast(cast(1032205760 as float) as string); -- '1.03220576E9'
  SELECT cast(-0.0D as string); -- '-0.0'
  SELECT cast(cast('NaN' as double) as string); -- 'NaN'

From DECIMAL
^^^^^^^^^^^^

*(ANSI compliant)*

Casting a DECIMAL to STRING returns a plain decimal value.
The scale is preserved and trailing zeros are kept for normal (non-scientific) form.
When the absolute value is less than:math:`10^{-6}`, the result is formatted in scientific notation (e.g. ``1.23E-8``).

The conversion always succeeds with identical results for both ANSI ON and OFF modes.

Valid examples

::

  SELECT cast(cast(1.00 as decimal(10, 2)) as string); -- '1.00'
  SELECT cast(cast(12.30 as decimal(10, 2)) as string); -- '12.30'
  SELECT cast(cast(0.00000012 as decimal(10, 8)) as string); -- '0.00000012'
  SELECT cast(cast(-1.00 as decimal(10, 2)) as string); -- '-1.00'
  SELECT cast(cast(123456789.123456789 as decimal(18, 9)) as string); -- '123456789.123456789'
  SELECT cast(cast(0.00 as decimal(5, 2)) as string); -- '0.00'
  SELECT cast(cast(999.99 as decimal(5, 2)) as string); -- '999.99'
  SELECT cast(cast(-0.01 as decimal(3, 2)) as string); -- '-0.01'
  SELECT cast(cast(1 as decimal(38, 20)) as string);   -- '1E-20'
  SELECT cast(cast(0 as decimal(10, 7)) as string);   -- '0E-7'
  SELECT cast(cast(123 as decimal(38, 10)) as string); -- '1.23E-8'

From TIMESTAMP
^^^^^^^^^^^^^^

Casting a timestamp to a string returns ISO 8601 format with space as separator between date and time,
and the year part is padded with zeros to 4 characters.
The conversion precision is microsecond, and trailing zeros are not appended.
When the year exceeds 9999, a positive sign is added.

Valid examples

::

  SELECT cast(cast('1970-01-01 00:00:00' as timestamp) as string); -- '1970-01-01 00:00:00'
  SELECT cast(cast('2000-01-01 12:21:56.129' as timestamp) as string); -- '2000-01-01 12:21:56.129'
  SELECT cast(cast('2000-01-01 12:21:56.100000' as timestamp) as string); -- '2000-01-01 12:21:56.1'
  SELECT cast(cast('2000-01-01 12:21:56.129900' as timestamp) as string); -- '2000-01-01 12:21:56.1299'
  SELECT cast(cast('10000-02-01 16:00:00.000' as timestamp) as string); -- '+10000-02-01 16:00:00'
  SELECT cast(cast('0384-01-01 08:00:00.000' as timestamp) as string); -- '0384-01-01 08:00:00'
  SELECT cast(cast('-0010-02-01 10:00:00.000' as timestamp) as string); -- '-0010-02-01 10:00:00'

From TIMESTAMP_UTC
^^^^^^^^^^^^^^^^^^

Casting a timestamp_utc to a string uses the same ISO 8601 format as TIMESTAMP,
but is not subject to session timezone adjustment.
The conversion precision is microsecond, and trailing zeros are not appended.
When the year exceeds 9999, a positive sign is added.

Valid examples

::

  SELECT cast(TIMESTAMP_NTZ '1970-01-01 00:00:00' as string); -- '1970-01-01 00:00:00'
  SELECT cast(TIMESTAMP_NTZ '2000-01-01 12:21:56.129' as string); -- '2000-01-01 12:21:56.129'
  SELECT cast(TIMESTAMP_NTZ '2000-01-01 12:21:56.100000' as string); -- '2000-01-01 12:21:56.1'
  SELECT cast(TIMESTAMP_NTZ '2000-01-01 12:21:56.129900' as string); -- '2000-01-01 12:21:56.1299'
  SELECT cast(TIMESTAMP_NTZ '10000-02-01 16:00:00.000' as string); -- '+10000-02-01 16:00:00'
  SELECT cast(TIMESTAMP_NTZ '0384-01-01 08:00:00.000' as string); -- '0384-01-01 08:00:00'
  SELECT cast(TIMESTAMP_NTZ '-0010-02-01 10:00:00.000' as string); -- '-0010-02-01 10:00:00'

Cast to Date
------------

From strings
^^^^^^^^^^^^

*(ANSI compliant)*

All Spark supported patterns are allowed:

  * ``[+-](YYYY-MM-DD)``
  * ``[+-]yyyy*``
  * ``[+-]yyyy*-[m]m``
  * ``[+-]yyyy*-[m]m-[d]d``
  * ``[+-]yyyy*-[m]m-[d]d *``
  * ``[+-]yyyy*-[m]m-[d]dT*``

The asterisk ``*`` in ``yyyy*`` stands for any numbers.
For the last two patterns, the trailing ``*`` can represent none or any sequence of characters, e.g:

  * "1970-01-01 123"
  * "1970-01-01 (BC)"

Leading and trailing bytes ``0x00`` through ``0x20`` are removed before cast.

When ANSI mode is enabled, casting from invalid input values throws an error.
When ANSI mode is disabled, casting from invalid input values returns NULL.

Valid examples

::

  SELECT cast('1970' as date); -- 1970-01-01
  SELECT cast('1970-01' as date); -- 1970-01-01
  SELECT cast('1970-01-01' as date); -- 1970-01-01
  SELECT cast('1970-01-01T123' as date); -- 1970-01-01
  SELECT cast('1970-01-01 ' as date); -- 1970-01-01
  SELECT cast('1970-01-01 (BC)' as date); -- 1970-01-01

Invalid examples

::

  SELECT cast('2012-Oct-23' as date); -- NULL // Invalid argument
  SELECT cast('2012/10/23' as date); -- NULL // Invalid argument
  SELECT cast('2012.10.23' as date); -- NULL // Invalid argument

From TIMESTAMP_UTC
^^^^^^^^^^^^^^^^^^

*(ANSI compliant)*

Casting a timestamp_utc to date extracts the date from the stored timestamp
fields without applying the session timezone.

``cast`` throws when the value is too far from the epoch to fit in a date
(regardless of ANSI mode); ``try_cast`` returns NULL instead.

Valid examples

::

  SELECT cast(TIMESTAMP_NTZ '2020-01-01 15:30:00' as date); -- 2020-01-01
  SELECT cast(TIMESTAMP_NTZ '2020-01-01 00:00:00' as date); -- 2020-01-01

Under session timezone ``America/Los_Angeles`` (UTC-8): ::

  SELECT cast(TIMESTAMP_NTZ '2020-01-01 00:00:00' as date); -- 2020-01-01

Cast to Time
------------

.. note::
   The TIME type was introduced in Apache Spark 4.1.0.

From strings
^^^^^^^^^^^^

*(ANSI compliant)*

Supported format is ``H:m[:s[.SSSSSS]]`` where:

  * ``H`` is hour (0-23)
  * ``m`` is minute (0-59)
  * ``s`` is an optional second (0-59); omitted seconds default to zero
  * ``SSSSSS`` is optional fractional seconds (0-999999, up to microseconds)

Leading and trailing bytes ``0x00`` through ``0x20`` are removed before casting.
Velox represents Spark ``TIME`` using ``TIME MICRO UTC``, whose values are
stored as microseconds since midnight (0 to 86,399,999,999).

**ANSI mode behavior:**

  * **ANSI ON**: Invalid time strings throw an error.
  * **ANSI OFF**: Invalid time strings return NULL.

Valid examples

::

  SELECT cast('00:00:00' as time); -- 0 (midnight)
  SELECT cast('12:30' as time); -- 45000000000 (seconds default to zero)
  SELECT cast('12:30:45' as time); -- 45045000000 (12:30:45 in microseconds)
  SELECT cast('23:59:59' as time); -- 86399000000
  SELECT cast('12:03:17.123' as time); -- 43397123000 (with milliseconds)
  SELECT cast('12:03:17.123456' as time); -- 43397123456 (with microseconds)
  SELECT cast(' 12:30:45 ' as time); -- 45045000000 (whitespace trimmed)

Invalid examples

::

  SELECT cast('24:00:00' as time); -- NULL / throws error (hour out of range)
  SELECT cast('12:60:00' as time); -- NULL / throws error (minute out of range)
  SELECT cast('12:30:60' as time); -- NULL / throws error (second out of range)

Cast to Decimal
---------------

From varchar
^^^^^^^^^^^^

*(ANSI compliant)*

Casting varchar to a decimal of given precision and scale is allowed. The
string may use plain or scientific notation, such as ``1.5`` or ``-3E+2``. The
value is rounded to the target scale, with halves rounded away from zero.
Leading and trailing bytes ``0x00`` through ``0x20`` are removed before parsing.

When ANSI mode is enabled, casting from an invalid input value or a value that
overflows the target precision and scale throws an error. Otherwise, such casts
return NULL.

Valid examples

::

  SELECT cast(' 1.23' as decimal(38, 0)); -- 1
  SELECT cast('1.23 ' as decimal(38, 0)); -- 1
  SELECT cast('  1.23  ' as decimal(38, 0)); -- 1
  SELECT cast(' -3E+2' as decimal(12, 2)); -- -300.00
  SELECT cast('-3E+2 ' as decimal(12, 2)); -- -300.00
  SELECT cast('  -3E+2  ' as decimal(12, 2)); -- -300.00
  SELECT cast('1.556' as decimal(12, 2)); -- 1.56
  SELECT cast('3.5E-2' as decimal(12, 2)); -- 0.04

Invalid examples

::

  SELECT cast('0.0444a' as decimal(38, 0)); -- NULL (ANSI OFF) / ERROR (ANSI ON) // Value is not a number
  SELECT cast('' as decimal(38, 0)); -- NULL (ANSI OFF) / ERROR (ANSI ON) // Value is not a number
  SELECT cast('1. 23' as decimal(38, 0)); -- NULL (ANSI OFF) / ERROR (ANSI ON) // Interior whitespace is invalid
  SELECT cast('1.23e67' as decimal(38, 0)); -- NULL (ANSI OFF) / ERROR (ANSI ON) // Value too large
  SELECT cast('111111111111111111.23' as decimal(38, 38)); -- NULL (ANSI OFF) / ERROR (ANSI ON) // Value too large

From integral types
^^^^^^^^^^^^^^^^^^^

*(ANSI compliant)*

Casting an integral value to a decimal of given precision and scale is allowed.
Supported types are tinyint, smallint, integer and bigint.

When ANSI mode is enabled, casting a value that overflows the target precision
and scale throws an error. Otherwise, such casts return NULL.

Valid examples

::

  SELECT cast(cast(55 as tinyint) as decimal(6, 2)); -- 55.00
  SELECT cast(cast(-3 as smallint) as decimal(6, 2)); -- -3.00
  SELECT cast(cast(72 as integer) as decimal(20, 10)); -- 72.0000000000
  SELECT cast(cast(0 as bigint) as decimal(6, 2)); -- 0.00

Invalid examples

::

  SELECT cast(cast(-128 as tinyint) as decimal(3, 1)); -- NULL (ANSI OFF) / ERROR (ANSI ON) // Value too large
  SELECT cast(cast(100 as integer) as decimal(17, 16)); -- NULL (ANSI OFF) / ERROR (ANSI ON) // Value too large
  SELECT cast(cast(-100 as bigint) as decimal(17, 16)); -- NULL (ANSI OFF) / ERROR (ANSI ON) // Value too large

From decimal types
^^^^^^^^^^^^^^^^^^

*(ANSI compliant)*

Casting a decimal value to a decimal of a different precision and scale is
allowed.

When ANSI mode is enabled, casting a value that overflows the target precision
and scale throws an error. Otherwise, such casts return NULL.

Valid examples

::

  SELECT cast(cast(-0.03 as decimal(2, 2)) as decimal(4, 4)); -- -0.0300
  SELECT cast(cast(1.05 as decimal(20, 2)) as decimal(10, 5)); -- 1.05000
  SELECT cast(cast(55.00 as decimal(6, 2)) as decimal(20, 10)); -- 55.0000000000
  SELECT cast(cast(1.2345 as decimal(6, 4)) as decimal(20, 1)); -- 1.2

Invalid examples

::

  SELECT cast(cast(-1000.000 as decimal(20, 3)) as decimal(6, 4)); -- NULL (ANSI OFF) / ERROR (ANSI ON) // Value too large
  SELECT cast(cast(99999999999999999999999999999999999999 as decimal(38, 0)) as decimal(38, 1)); -- NULL (ANSI OFF) / ERROR (ANSI ON) // Value too large
  SELECT cast(cast(-99999999999999999999999999999999999999 as decimal(38, 0)) as decimal(38, 1)); -- NULL (ANSI OFF) / ERROR (ANSI ON) // Value too large

From floating-point types
^^^^^^^^^^^^^^^^^^^^^^^^^

*(ANSI compliant)*

Casting a floating-point value to a decimal of given precision and scale is
allowed. Supported types are real and double.

When ANSI mode is enabled, casting a value that overflows the target precision
and scale or is not finite throws an error. Otherwise, such casts return NULL.

.. note::

    For non-finite inputs (NaN, Infinity, and -Infinity), this is not aligned
    with Spark, which returns NULL even in ANSI mode. Since a decimal cannot
    represent these values, throwing in ANSI mode follows ANSI semantics and is
    consistent with how Velox handles overflow in this cast. Spark's NULL comes
    from catching an internal error before its ANSI check, which we treat as an
    implementation artifact.

Valid examples

::

  SELECT cast(cast(99999.99 as double) as decimal(10, 4)); -- 99999.9900
  SELECT cast(cast(-1.0 as double) as decimal(10, 4)); -- -1.0000
  SELECT cast(cast(10.03 as real) as decimal(10, 4)); -- 10.0300
  SELECT cast(cast(0.0 as real) as decimal(10, 4)); -- 0.0000

Invalid examples

::

  SELECT cast(cast(1e22 as double) as decimal(10, 2)); -- NULL (ANSI OFF) / ERROR (ANSI ON) // Result overflows
  SELECT cast(cast(1e38 as double) as decimal(20, 2)); -- NULL (ANSI OFF) / ERROR (ANSI ON) // Result overflows
  SELECT cast(cast('inf' as double) as decimal(38, 2)); -- NULL (ANSI OFF) / ERROR (ANSI ON) // Value is not finite
  SELECT cast(cast('nan' as double) as decimal(38, 2)); -- NULL (ANSI OFF) / ERROR (ANSI ON) // Value is not finite

From boolean
^^^^^^^^^^^^

*(ANSI compliant)*

Casting a boolean to a decimal of given precision and scale is allowed.
``true`` becomes 1 and ``false`` becomes 0.

When ANSI mode is enabled, casting a value that overflows the target precision
and scale throws an error. Otherwise, such casts return NULL. Only ``true`` can
overflow, and only when the target has no integer digits (precision equals
scale), since 1 cannot be represented there. ``false`` becomes 0, which fits any
precision and scale.

Valid examples

::

  SELECT cast(true as decimal(6, 2)); -- 1.00
  SELECT cast(false as decimal(6, 2)); -- 0.00
  SELECT cast(true as decimal(20, 10)); -- 1.0000000000
  SELECT cast(false as decimal(1, 1)); -- 0.0

Invalid examples

::

  SELECT cast(true as decimal(1, 1)); -- NULL (ANSI OFF) / ERROR (ANSI ON) // Value too large
  SELECT cast(true as decimal(38, 38)); -- NULL (ANSI OFF) / ERROR (ANSI ON) // Value too large

Cast to Varbinary
-----------------

From integral types
^^^^^^^^^^^^^^^^^^^

Casting integral value to varbinary type is allowed.
Bytes of input value are converted into an array of bytes in little-endian order.
Supported types are tinyint, smallint, integer and bigint.

Valid example

::

  SELECT cast(cast(18 as tinyint) as binary); -- [12]
  SELECT cast(cast(180 as smallint) as binary); -- [00 B4]
  SELECT cast(cast(180000 as integer) as binary); -- [00 02 BF 20]
  SELECT cast(cast(180000 as bigint) as binary); -- [00 00 00 00 00 02 BF 20]

Cast to Timestamp
-----------------

From integral types
^^^^^^^^^^^^^^^^^^^

Casting integral value to timestamp type is allowed.
The input value is treated as the number of seconds since the epoch (1970-01-01 00:00:00 UTC).
Supported types are tinyint, smallint, integer and bigint.

Valid example

::

  SELECT cast(0 as timestamp); -- 1970-01-01 00:00:00
  SELECT cast(1727181032 as timestamp); -- 2024-09-24 12:30:32
  SELECT cast(9223372036855 as timestamp); -- 294247-01-10 04:00:54.775807
  SELECT cast(-9223372036855 as timestamp); -- 290308-12-21 19:59:05.224192

From floating-point types
^^^^^^^^^^^^^^^^^^^^^^^^^

*(ANSI compliant)*

Casting from floating-point input to timestamp type is allowed.
The input value is treated as the number of seconds since the epoch
(``1970-01-01 00:00:00 UTC``) and converted to microseconds by truncating
the fractional part.

When ANSI mode is disabled:

* overflow is allowed and the result is saturated to the minimum or maximum
  representable timestamp
* ``NaN`` and ``Infinity`` return NULL

When ANSI mode is enabled:

* overflow throws an error
* malformed floating-point values such as ``NaN`` and ``Infinity`` throw an
  error

Valid examples

::

  SELECT cast(0.0 as timestamp); -- 1970-01-01 00:00:00
  SELECT cast(1727181032.0 as timestamp); -- 2024-09-24 12:30:32
  SELECT cast(-1727181032.0 as timestamp); -- 1915-04-09 11:29:28

Overflow examples

::

  SELECT cast(cast(9223372036855.999 as double) as timestamp); -- 294247-01-10 04:00:54.775807 (ANSI OFF) / ERROR (ANSI ON)
  SELECT cast(cast(-9223372036856.999 as double) as timestamp); -- -290308-12-21 19:59:05.224192 (ANSI OFF) / ERROR (ANSI ON)
  SELECT cast(cast(1.79769e+308 as double) as timestamp); -- 294247-01-10 04:00:54.775807 (ANSI OFF) / ERROR (ANSI ON)

Malformed examples

::

  SELECT cast(cast('inf' as double) as timestamp); -- NULL (ANSI OFF) / ERROR (ANSI ON)
  SELECT cast(cast('nan' as double) as timestamp); -- NULL (ANSI OFF) / ERROR (ANSI ON)

From strings
^^^^^^^^^^^^

*(ANSI compliant)*

Casting from strings to timestamp uses Spark-compatible timestamp parsing.
The parser accepts date-only values, both ``' '`` and ``'T'`` as date-time
separators, fractional seconds, and leading or trailing spaces. Both ``' '``
and ``'T'`` date-time separators must be followed immediately by a digit.
Leading and trailing bytes ``0x00`` through ``0x20`` are removed before the
parser runs, so a bare trailing separator such as ``"2015-03-18 "`` is handled
as a date-only value.

Casting from invalid strings returns NULL when ANSI mode is disabled and throws
an error when ANSI mode is enabled.

Valid examples

::

  SELECT cast('1970-01-01' as timestamp); -- 1970-01-01 00:00:00
  SELECT cast('2000-01-01 12:21:56' as timestamp); -- 2000-01-01 12:21:56
  SELECT cast('2000-01-01T12:21:56' as timestamp); -- 2000-01-01 12:21:56
  SELECT cast(' 2000-01-01 12:21:56 ' as timestamp); -- 2000-01-01 12:21:56
  SELECT cast('2015-03-18 12:03:17.123' as timestamp); -- 2015-03-18 12:03:17.123

Invalid examples

::

  SELECT cast('INVALID' as timestamp); -- NULL (ANSI OFF) / ERROR (ANSI ON)
  SELECT cast('2012-Oct-01' as timestamp); -- NULL (ANSI OFF) / ERROR (ANSI ON)
  SELECT cast('2015-03-18T' as timestamp); -- NULL (ANSI OFF) / ERROR (ANSI ON)
  SELECT cast('2015-03-18T 12:00:00' as timestamp); -- NULL (ANSI OFF) / ERROR (ANSI ON)
  SELECT cast('2015-03-18 Z' as timestamp); -- NULL (ANSI OFF) / ERROR (ANSI ON)

From boolean
^^^^^^^^^^^^

Casting from boolean to timestamp is supported.

* ``true`` - cast to **1970-01-01 00:00:00.000001**
* ``false`` - cast to **1970-01-01 00:00:00** (epoch)

Valid examples

::

  SELECT cast(true as timestamp); -- 1970-01-01 00:00:00.000001
  SELECT cast(false as timestamp); -- 1970-01-01 00:00:00

From TIMESTAMP_UTC
^^^^^^^^^^^^^^^^^^

Casting a TIMESTAMP_UTC to TIMESTAMP interprets the stored timestamp as a local
timestamp in the session timezone and returns the corresponding UTC epoch. When
the local timestamp falls in a DST spring-forward gap, Spark adjusts to the
post-transition timestamp instead of throwing.

Valid examples

::

  -- Stored epoch 1577808000 represents local 2019-12-31 16:00:00.
  -- In America/Los_Angeles (UTC-8) that is 2020-01-01 00:00:00 UTC.
  SELECT cast(TIMESTAMP_NTZ '2019-12-31 16:00:00' as timestamp); -- 2020-01-01 00:00:00

Cast to TIMESTAMP UTC
---------------------

From TIMESTAMP
^^^^^^^^^^^^^^

Casting a TIMESTAMP to TIMESTAMP_UTC applies the session timezone offset so
that the local timestamp is preserved. The stored epoch in TIMESTAMP_UTC
represents the same timestamp fields as the local timestamp, treated as a UTC
epoch. When no session timezone is configured the cast is an identity operation.

Valid examples

::

  -- 2020-01-01 00:00:00 UTC in America/Los_Angeles is local 2019-12-31 16:00:00.
  -- TIMESTAMP_UTC stores that local time as epoch 1577808000.
  SELECT cast(timestamp '2020-01-01 00:00:00' as timestamp_ntz); -- 2019-12-31 16:00:00

From VARCHAR
^^^^^^^^^^^^

Casting a string to timestamp_utc parses the input as a local timestamp,
not subject to session timezone adjustment.
Any timezone suffix in the string is accepted but ignored — only the
parsed timestamp is stored.
Leading and trailing bytes ``0x00`` through ``0x20`` are removed before parsing.

Valid examples

::

  SELECT cast('1970-01-01' as timestamp_ntz); -- 1970-01-01 00:00:00
  SELECT cast('2000-01-01 12:21:56' as timestamp_ntz); -- 2000-01-01 12:21:56
  SELECT cast('2015-03-18T12:03:17' as timestamp_ntz); -- 2015-03-18 12:03:17
  SELECT cast('2015-03-18 12:03:17.123' as timestamp_ntz); -- 2015-03-18 12:03:17.123
  SELECT cast('1970-01-01 00:00:00-08:00' as timestamp_ntz); -- 1970-01-01 00:00:00
  SELECT cast('2015-03-18T12:03:17Z' as timestamp_ntz); -- 2015-03-18 12:03:17

From DATE
^^^^^^^^^

*(ANSI compliant)*

Casting a date to timestamp_utc returns midnight of the given date, not
subject to the session timezone.

``cast`` throws when the date is too far from the epoch to fit in a
timestamp_utc (regardless of ANSI mode); ``try_cast`` returns NULL instead.

Valid examples

Under session timezone UTC: ::

  SELECT cast(DATE '2020-01-01' as timestamp_ntz); -- 2020-01-01 00:00:00
  SELECT cast(DATE '1970-01-01' as timestamp_ntz); -- 1970-01-01 00:00:00

Under session timezone ``America/Los_Angeles`` (UTC-8): ::

  SELECT cast(DATE '2020-01-01' as timestamp_ntz); -- 2020-01-01 00:00:00
  SELECT cast(DATE '1970-01-01' as timestamp_ntz); -- 1970-01-01 00:00:00
