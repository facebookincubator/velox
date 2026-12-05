================
String Functions
================

.. note::

    Unless specified otherwise, all functions return NULL if at least one of the arguments is NULL.

    These functions assume that input strings contain valid UTF-8 encoded Unicode code points.
    The behavior is undefined if they are not.

.. spark:function:: ascii(string) -> integer

    Returns unicode code point of the first character of ``string``. Returns 0 if ``string`` is empty.

.. spark:function:: base64(expr) -> varchar

    Converts ``expr`` to a base 64 string using RFC2045 Base64 transfer encoding for MIME. ::

        SELECT base64('Spark SQL'); -- 'U3BhcmsgU1FM'

.. spark:function:: bit_length(string/binary) -> integer

    Returns the bit length for the specified string column. ::

        SELECT bit_length('123'); -- 24

.. spark:function:: btrim(string) -> varchar

    Alias for ``trim(string) -> varchar``.

.. spark:function:: btrim(trimCharacters, string) -> varchar
   :noindex:

    Alias for ``trim(trimCharacters, string) -> varchar``.

.. spark:function:: char_type_write_side_check(string, limit) -> varchar

    Ensures that input ``string`` fits within the specified length ``limit`` in characters by padding or trimming spaces as needed.
    If the length of ``string`` is less than ``limit``, it is padded with trailing spaces (ASCII 32) to reach ``limit``.
    If the length of ``string`` is greater than ``limit``, trailing spaces are trimmed to fit within ``limit``.
    Throws exception when ``string`` still exceeds ``limit`` after trimming trailing spaces or when ``limit`` is not greater than 0.
    Note: This function is not directly callable in Spark SQL, but internally used for length check when writing char type columns. ::

        -- Function call examples (this function is not directly callable in Spark SQL).
        char_type_write_side_check("abc", 3) -- "abc"
        char_type_write_side_check("ab", 3) -- "ab "
        char_type_write_side_check("a", 3) -- "a  "
        char_type_write_side_check("abc  ", 3) -- "abc"
        char_type_write_side_check("abcd", 3) -- VeloxUserError: "Exceeds allowed length limitation: '3'"
        char_type_write_side_check("世界", 2) -- "世界"
        char_type_write_side_check("世", 3) -- "世  "
        char_type_write_side_check("世界人", 2) -- VeloxUserError: "Exceeds allowed length limitation: '2'"
        char_type_write_side_check("abc", 0) -- VeloxUserError: "The length limit must be greater than 0."

.. spark:function:: chr(n) -> varchar

    Returns the Unicode code point ``n`` as a single character string.
    If ``n < 0``, the result is an empty string.
    If ``n >= 256``, the result is equivalent to chr(``n % 256``).

.. spark:function:: concat_ws(separator, [string/array<string>], ...) -> varchar

   Returns the concatenation result for ``string`` and all elements in ``array<string>``, separated
   by ``separator``. The first argument is ``separator`` whose type is VARCHAR. Then, this function
   can take variable number of remaining arguments , and it allows mixed use of ``string`` type and
   ``array<string>`` type. Skips NULL argument or NULL array element during the concatenation. If
   ``separator`` is NULL, returns NULL, regardless of the following inputs. For non-NULL ``separator``,
   if no remaining input exists or all remaining inputs are NULL, returns an empty string. ::

        SELECT concat_ws('~', 'a', 'b', 'c'); -- 'a~b~c'
        SELECT concat_ws('~', ['a', 'b', 'c'], ['d']); -- 'a~b~c~d'
        SELECT concat_ws('~', 'a', ['b', 'c']); -- 'a~b~c'
        SELECT concat_ws('~', '', [''], ['a', '']); -- '~~a~'
        SELECT concat_ws(NULL, 'a'); -- NULL
        SELECT concat_ws('~'); -- ''
        SELECT concat_ws('~', NULL, [NULL], 'a', 'b'); -- 'a~b'
        SELECT concat_ws('~', NULL, NULL); -- ''
        SELECT concat_ws('~', [NULL]); -- ''

.. spark:function:: contains(left, right) -> boolean

    Returns true if 'right' is found in 'left'. Otherwise, returns false. ::

        SELECT contains('Spark SQL', 'Spark'); -- true
        SELECT contains('Spark SQL', 'SPARK'); -- false
        SELECT contains('Spark SQL', null); -- NULL
        SELECT contains(x'537061726b2053514c', x'537061726b'); -- true

.. spark:function:: conv(number, fromBase, toBase) -> varchar

    Converts ``number`` represented as a string from ``fromBase`` to ``toBase``.
    ``fromBase`` must be an INTEGER value between 2 and 36 inclusively. ``toBase`` must
    be an INTEGER value between 2 and 36 inclusively or between -36 and -2 inclusively.
    Otherwise, returns NULL.
    Returns a signed number if ``toBase`` is negative. Otherwise, returns an unsigned one.
    Returns NULL if ``number`` is empty.
    Skips leading spaces. ``number`` may contain other characters not valid for ``fromBase``.
    All characters starting from the first invalid character till the end of the string are
    ignored. Only converts valid characters even though ``fromBase`` = ``toBase``. Returns
    '0' if no valid character is found. ::

        SELECT conv('100', 2, 10); -- '4'
        SELECT conv('-10', 16, -10); -- '-16'
        SELECT conv("-1", 10, 16); -- 'FFFFFFFFFFFFFFFF'
        SELECT conv("123", 10, 39); -- NULL
        SELECT conv('', 16, 10); -- NULL
        SELECT conv(' ', 2, 10); -- NULL
        SELECT conv("11", 10, 16); -- 'B'
        SELECT conv("11ABC", 10, 16); -- 'B'
        SELECT conv("11abc", 10, 10); -- '11'
        SELECT conv('H016F', 16, 10); -- '0'

.. spark:function:: elt(n, input1, input2, ...) -> varchar|varbinary (ANSI compliant)

    Returns the ``n``-th input (1-based). The inputs must be all VARCHAR or all VARBINARY,
    and the result has the same type. Spark's analyzer casts other input types to VARCHAR
    before calling this function. Returns NULL if ``n`` is NULL or the selected input is NULL.
    If ``n`` is out of range (zero, negative, or greater than the number of inputs),
    returns NULL when Spark ANSI mode is disabled and throws an exception when Spark ANSI mode
    is enabled. ::

        SELECT elt(1, 'hello', 'world'); -- 'hello'
        SELECT elt(2, 'hello', 'world'); -- 'world'
        SELECT elt(3, 'hello', 'world'); -- NULL (with ANSI mode disabled)
        SELECT elt(3, 'hello', 'world'); -- Error (with ANSI mode enabled)

.. spark:function:: empty2null(input) -> varchar

    Returns NULL if ``input`` is empty. Otherwise, returns ``input``.
    Note: it's an internal Spark function used to convert empty value of a partition column,
    which is then converted to Hive default partition value ``__HIVE_DEFAULT_PARTITION__``. ::

        SELECT empty2null(''); -- NULL
        SELECT empty2null('abc'); -- 'abc'

.. spark:function:: encode(string, charset) -> varbinary

    Encodes the first argument into a binary using the provided ``charset``.
    Returns NULL if either argument is NULL.
    Supported charsets (case-insensitive) are ``US-ASCII``, ``ISO-8859-1``,
    ``UTF-8``, ``UTF-16BE``, ``UTF-16LE``, ``UTF-16``, and ``UTF-32``. Throws
    an exception when ``charset`` is not supported or a character cannot be
    represented by the selected charset, following Spark 4.0's default behavior.
    Other charset names and aliases require the opt-in setting below.

    With ``spark.legacy_java_charsets`` enabled, also accepts JDK 17 names and
    aliases for these standard charsets and the following single-byte encoders:
    ``IBM037``, ``IBM437``, ``ISO-8859-2`` through ``ISO-8859-9``,
    ``x-iso-8859-11``, ``ISO-8859-13``, ``ISO-8859-15``, ``ISO-8859-16``,
    ``KOI8-R``, ``KOI8-U``, and ``windows-1250`` through ``windows-1258``.
    This setting corresponds to Spark's ``spark.sql.legacy.javaCharsets``.
    Spark accepts any JDK charset when enabled; Velox raises an error for names
    outside the subset above.
    Names match ASCII case-insensitively and accept the Kelvin sign (U+212A),
    following Spark's locale-independent lowercasing. Unlike Spark on JDK 17,
    Velox rejects variants containing dotless i (U+0131) or long s (U+017F),
    even for ``IBM037``, ``windows-1255``, ``windows-1256``, and ``windows-1258``,
    where JDK 17 accepts such spellings. Names must otherwise match exactly.
    The allowlist and encoder mappings are generated from JDK 17, including
    encoder-only mappings. The initial subset covers the ISO-8859 and
    Windows-125x families above, KOI8-R/U, IBM437 for DOS, and IBM037 for EBCDIC.
    This is an explicit coverage choice, not every encoder that passes the
    generator's single-byte checks. Other eligible encoders, including
    ``IBM850``, ``IBM852``, ``IBM866``, and ``x-IBM737``, remain outside this
    initial subset.
    Unlisted multibyte and stateful encodings, such as ``Shift_JIS``, ``Big5``,
    ``GBK``, ``EUC-JP``, ``EUC-KR``, and ``ISO-2022-JP``, and decode-only
    charsets remain unsupported.

    ``spark.legacy_coding_error_action`` corresponds to Spark 4.0's
    ``spark.sql.legacy.codingErrorAction``. When enabled, unmappable characters
    in the single-byte encoders are replaced with their JDK replacement byte,
    ``3F`` in hexadecimal. Spark 3.x always replaces unmappable characters; set
    ``spark.legacy_coding_error_action=true`` to match that behavior for the
    supported charsets. This does not enable additional JDK charset names or
    aliases. Unsupported charsets remain errors in either mode.
    ``UTF-16`` prepends a big-endian byte-order mark; ``UTF-32`` emits big-endian
    data without a byte-order mark. Empty input returns empty output without a
    byte-order mark.
    Malformed UTF-8 in ``string`` is normalized to the replacement character
    ``U+FFFD`` before encoding. ::

        SELECT encode('Spark SQL', 'UTF-8'); -- [53 70 61 72 6B 20 53 51 4C]
        SELECT encode('A', 'UTF-16BE'); -- [00 41]
        SELECT encode('A', 'UTF-16LE'); -- [41 00]
        SELECT encode('A', 'UTF-32'); -- [00 00 00 41]

.. spark:function:: endswith(left, right) -> boolean

    Returns true if 'left' ends with 'right'. Otherwise, returns false. ::

        SELECT endswith('js SQL', 'SQL'); -- true
        SELECT endswith('js SQL', 'js'); -- false
        SELECT endswith('js SQL', NULL); -- NULL

.. spark:function:: find_in_set(str, strArray) -> integer

    Returns 1-based index of the given string ``str`` in the comma-delimited list ``strArray``.
    Returns 0, if the string was not found or if the given string ``str`` contains a comma. ::

        SELECT find_in_set('ab', 'abc,b,ab,c,def'); -- 3
        SELECT find_in_set('ab,', 'abc,b,ab,c,def'); -- 0
        SELECT find_in_set('dfg', 'abc,b,ab,c,def'); -- 0
        SELECT find_in_set('', ''); -- 1
        SELECT find_in_set('', '123,'); -- 2
        SELECT find_in_set('', ',123'); -- 1
        SELECT find_in_set(NULL, ',123'); -- NULL
        SELECT find_in_set("abc", NULL); -- NULL

.. spark:function:: format_number(number, decimalPlaces) -> varchar

   Formats ``number`` with commas as thousands separator, dot as decimal
   separator, and ``decimalPlaces`` fixed decimal digits using HALF_EVEN
   (banker's) rounding. Uses the default format pattern
   ``#,###,###,###,###,###,##0``. Returns NULL if ``decimalPlaces`` is negative.

   Unlike ``CAST(number AS VARCHAR)``, this adds thousands separators and
   fixed decimal places. Supports tinyint, smallint, integer, bigint, float,
   and double. Like Java's ``DecimalFormat``, a floating-point ``number`` is
   formatted from the decimal digits Java derives for it rather than from its
   exact binary value, so any further decimal places are zeros. Spark on Java
   before 25.0.3 rounds ``format_number(5E-5D, 4)`` and similar values down to
   '0.0000' (JDK-8369050). Velox returns '0.0001'. ::

        SELECT format_number(12345.678, 2); -- '12,345.68'
        SELECT format_number(12345, 0); -- '12,345'
        SELECT format_number(-1234567.89, 1); -- '-1,234,567.9'
        SELECT format_number(2.5, 0); -- '2' (HALF_EVEN rounds to even)
        SELECT format_number(1D / 3, 20); -- '0.33333333333333330000'
        SELECT format_number(123, -1); -- NULL

.. spark:function:: format_string(format, arguments...) -> varchar

    Formats the arguments using a subset of Java's printf-style syntax.
    ``printf`` is an alias for ``format_string`` and supports the same syntax.
    See `Spark's format_string documentation
    <https://spark.apache.org/docs/latest/api/sql/index.html#format_string>`_
    for the canonical function behavior.
    ``%%`` produces a literal percent sign. Bare ``%s`` accepts VARCHAR,
    BOOLEAN, TINYINT, SMALLINT, INTEGER, and BIGINT arguments. The ``%d``,
    ``%o``, ``%x``, and ``%X`` conversions accept integral arguments.
    ``%d`` supports the ``-``, ``+``, space, and ``0`` flags; ``%o``, ``%x``,
    and ``%X`` support ``-`` and ``0``. A width up to 1,048,576 is supported,
    but precision, argument indexes, and other conversions or flags raise an
    error.

    A NULL format returns NULL without evaluating the remaining arguments.
    NULL arguments render as ``null`` (or ``NULL`` for ``%X``). ::

        SELECT format_string('id=%04d', 42); -- 'id=0042'
        SELECT format_string('%s: %x', 'value', 255); -- 'value: ff'

.. spark:function:: initcap(string) -> varchar

   The ``initcap`` function converts the first character of each word to uppercase
   and all other characters in the word to lowercase. It supports UTF-8 multibyte
   characters, up to four bytes per character.

   A *word* is defined as a sequence of characters separated by whitespace. ::

        SELECT initcap('spark sql'); -- Spark Sql
        SELECT initcap('spARK sQL'); -- Spark Sql
        SELECT initcap('123abc DEF!ghi'); -- 123abc Def!ghi
        SELECT initcap('élan vital für alle'); -- Élan Vital Für Alle
        SELECT initcap('hello-world test_case'); -- Hello-world Test_case

.. spark:function:: instr(string, substring) -> integer

    Returns the starting position of the first instance of ``substring`` in
    ``string``. Positions start with ``1``. Returns 0 if 'substring' is not found.

.. spark:function:: left(string, length) -> string

    Returns the leftmost length characters from the ``string``.
    If ``length`` is less or equal than 0 the result is an empty string.

.. spark:function:: length(string) -> integer

    Returns the length of ``string`` in characters.

.. spark:function:: levenshtein(string1, string2[, threshold]) -> integer

    Returns the `Levenshtein distance <https://en.wikipedia.org/wiki/Levenshtein_distance>`_ between the two given strings.
    If the provided ``threshold`` is negative, or the levenshtein distance exceeds ``threshold``, returns -1. ::

        SELECT levenshtein('kitten', 'sitting'); -- 3
        SELECT levenshtein('kitten', 'sitting', 10); -- 3
        SELECT levenshtein('kitten', 'sitting', 2); -- -1

.. spark:function:: locate(substring, string, start) -> integer

    Returns the 1-based position of the first occurrence of ``substring`` in given ``string``
    after position ``start``. The search is from the beginning of ``string`` to the end.
    ``start`` is the starting character position in ``string`` to search for the ``substring``.
    ``start`` is 1-based and must be at least 1 and at most the characters number of ``string``.
    The following rules on special values are applied to follow Spark's implementation.
    They are listed in order of priority:

    Returns 0 if ``start`` is NULL. Returns NULL if ``substring`` or ``string`` is NULL.
    Returns 0 if ``start`` is less than 1.
    Returns 1 if ``substring`` is empty.
    Returns 0 if ``start`` is greater than the characters number of ``string``.
    Returns 0 if ``substring`` is not found in ``string``. ::

        SELECT locate('aa', 'aaads', 1); -- 1
        SELECT locate('aa', 'aaads', -1); -- 0
        SELECT locate('aa', 'aaads', 2); -- 2
        SELECT locate('aa', 'aaads', 6); -- 0
        SELECT locate('aa', 'aaads', NULL); -- 0
        SELECT locate('', 'aaads', 1); -- 1
        SELECT locate('', 'aaads', 9); -- 1
        SELECT locate('', 'aaads', -1); -- 0
        SELECT locate('', '', 1); -- 1
        SELECT locate('aa', '', 1); -- 0
        SELECT locate(NULL, NULL, NULL); -- 0
        SELECT locate(NULL, NULL, 1); -- NULL
        SELECT locate('\u4FE1', '\u4FE1\u5FF5,\u4FE1\u7231,\u4FE1\u5E0C\u671B', 2); -- 4

.. spark:function:: lower(string) -> string

    Returns string with all characters changed to lowercase. ::

        SELECT lower('SparkSql'); -- sparksql

.. spark:function:: lpad(string, len, pad) -> string

    Returns ``string``, left-padded with pad to a length of ``len``. If ``string`` is
    longer than ``len``, the return value is shortened to ``len`` characters or bytes.
    If ``pad`` is not specified, ``string`` will be padded to the left with space characters
    if it is a character string, and with zeros if it is a byte sequence.
    If ``pad`` is empty, no padding is added and ``string`` is only shortened to ``len``
    characters. If ``len`` is negative, the result is an empty string. A byte that
    does not start a valid UTF-8 character counts as one character. ::

        SELECT lpad('hi', 5, '??'); -- ???hi
        SELECT lpad('hi', 1, '??'); -- h
        SELECT lpad('hi', 4); -- '  hi'
        SELECT lpad('hi', 5, ''); -- hi

.. spark:function:: ltrim(string) -> varchar

    Removes leading 0x20(space) characters from ``string``. ::

        SELECT ltrim('  data  '); -- "data  "

.. spark:function:: ltrim(trimCharacters, string) -> varchar
    :noindex:

    Removes specified leading characters from ``string``. The specified character
    is any character contained in ``trimCharacters``.
    ``trimCharacters`` can be empty and may contain duplicate characters. ::

        SELECT ltrim('ps', 'spark'); -- "ark"

.. spark:function:: luhn_check(string) -> boolean

    Returns true if ``string`` passes the Luhn algorithm check. Otherwise, returns false.
    The Luhn algorithm is a simple check digit formula used to validate a variety of identification numbers,
    defined in US patent 2950048A.
    Returns NULL if ``string`` is NULL. ::

        SELECT luhn_check('4111111111111111'); -- true
        SELECT luhn_check('378282246310006'); -- false
        SELECT luhn_check(NULL); -- NULL

.. spark:function:: mask(string[, upperChar, lowerChar, digitChar, otherChar]) -> string

    Returns a masked version of the input ``string``.
    ``string``: string value to mask.
    ``upperChar``: A single character string used to substitute upper case characters. The default is 'X'. If NULL, upper case characters remain unmasked.
    ``lowerChar``: A single character string used to substitute lower case characters. The default is 'x'. If NULL, lower case characters remain unmasked.
    ``digitChar``: A single character string used to substitute digits. The default is 'n'. If NULL, digits remain unmasked.
    ``otherChar``: A single character string used to substitute any other character. The default is NULL, which leaves these characters unmasked.
    Any invalid UTF-8 characters present in the input string will be treated as a single other character. ::

        SELECT mask('abcd-EFGH-8765-4321');  -- "xxxx-XXXX-nnnn-nnnn"
        SELECT mask('abcd-EFGH-8765-4321', 'Q');  -- "xxxx-QQQQ-nnnn-nnnn"
        SELECT mask('AbCD123-@$#');  -- "XxXXnnn-@$#"
        SELECT mask('AbCD123-@$#', 'Q');  -- "QxQQnnn-@$#"
        SELECT mask('AbCD123-@$#', 'Q', 'q');  -- "QqQQnnn-@$#"
        SELECT mask('AbCD123-@$#', 'Q', 'q', 'd');  -- "QqQQddd-@$#"
        SELECT mask('AbCD123-@$#', 'Q', 'q', 'd', 'o');  -- "QqQQdddoooo"
        SELECT mask('AbCD123-@$#', NULL, 'q', 'd', 'o'); -- "AqCDdddoooo"
        SELECT mask('AbCD123-@$#', NULL, NULL, 'd', 'o'); -- "AbCDdddoooo"
        SELECT mask('AbCD123-@$#', NULL, NULL, NULL, 'o'); -- "AbCD123oooo"
        SELECT mask(NULL, NULL, NULL, NULL, 'o'); -- NULL
        SELECT mask(NULL); -- NULL
        SELECT mask('AbCD123-@$#', NULL, NULL, NULL, NULL); -- "AbCD123-@$#"

.. spark:function:: octet_length(string/binary) -> integer

    Returns the byte length of the specified string or binary value.
    For strings, this is the UTF-8 encoded byte count (not character count).
    See the `Spark documentation
    <https://spark.apache.org/docs/3.5.0/api/sql/index.html#octet_length>`_. ::

        SELECT octet_length('hello'); -- 5
        SELECT octet_length('€'); -- 3

.. spark:function:: overlay(input, replace, pos, len) -> same as input

    Replace a substring of ``input`` starting at ``pos`` character with ``replace`` and
    going for rest ``len`` characters of ``input``.
    Types of ``input`` and ``replace`` must be the same. Supported types are: VARCHAR and VARBINARY.
    When ``input`` types are VARCHAR, ``len`` and ``pos`` are specified in characters, otherwise, bytes.
    Result is constructed from three parts.
    First part is first pos - 1 characters of ``input`` when ``pos`` if greater then zero, otherwise, empty string.
    Second part is ``replace``.
    Third part is rest of ``input`` from indices pos + len which is 1-based,
    if ``len`` is negative, it will be set to size of ``replace``,
    if pos + len is negative, it refers to -(pos + len)th element before the end of ``input``.
    ::

        SELECT overlay('Spark SQL', '_', 6, -1); -- "Spark_SQL"
        SELECT overlay('Spark SQL', 'CORE', 7, -1); -- "Spark CORE"
        SELECT overlay('Spark SQL', 'ANSI ', 7, 0); -- "Spark ANSI SQL"
        SELECT overlay('Spark SQL', 'tructured', 2, 4); -- "Structured SQL"
        SELECT overlay('Spark SQL', '_', -6, 3); -- "_Sql"

.. spark:function:: printf(format, arguments...) -> varchar

    Alias for :spark:func:`format_string`.

.. spark:function:: randstr(length, seed) -> varchar

    Returns a string of the specified ``length`` whose characters are chosen uniformly
    at random from the following pool of characters: 0-9, a-z, A-Z.
    Both ``length`` and ``seed`` must be non-null constants.
    ``length`` must be a non-negative integer (SMALLINT or INT).
    ``seed`` must be an integer (INT or BIGINT).
    With the same ``seed`` and partition ID, the function produces a reproducible sequence
    of outputs, though each row receives a different value from the sequence as the
    internal generator advances.
    The partition ID is retrieved from the ``spark_partition_id`` query configuration.
    It's consistent with Spark's internal assignment for tasks.
    Uses XORShift random number generator matching Spark's implementation.
    Note: Spark's analyzer always provides a seed (either user-specified or
    auto-generated), so only the seeded variant is implemented.
    This function was added in Spark 4.0. ::

        SELECT randstr(5, 0);  -- "ceV0P" (reproducible with seed)
        SELECT randstr(10, 0); -- "ceV0PXaR2I"
        SELECT randstr(0, 42); -- ""

.. spark:function:: read_side_padding(string, limit) -> varchar

    Right-pads the given string with spaces to the specified length ``limit``.
    If the string's length is already greater than or equal to ``limit``, it is returned as-is.
    Throws an exception if ``limit`` is not greater than 0.
    Note: This function is not directly callable in Spark SQL, but is used internally for reading CHAR type columns. ::

        -- Function call examples (this function is not directly callable in Spark SQL).
        read_side_padding("a", 3) -- "a  "
        read_side_padding("abc", 3) -- "abc"
        read_side_padding("abcd", 3) -- "abcd"
        read_side_padding("世", 3) -- "世  "
        read_side_padding("世界", 2) -- "世界"
        read_side_padding("Привет", 8) -- "Привет  "
        read_side_padding("Γειά", 5) -- "Γειά "
        read_side_padding("Приветик", 6) -- "Приветик"
        read_side_padding("a", 0) -- VeloxUserError: "The length limit must be greater than 0."

.. spark:function:: repeat(input, n) -> varchar

    Returns the string which repeats ``input`` ``n`` times.
    Result size must be less than or equal to 1MB.
    If ``n`` is less than or equal to 0, empty string is returned. ::

        SELECT repeat('123', 2); -- 123123

.. spark:function:: replace(input, replaced) -> varchar

    Removes all instances of ``replaced`` from ``input``.
    If ``replaced`` is an empty string, returns the original ``input`` string. ::

        SELECT replace('ABCabc', ''); -- ABCabc
        SELECT replace('ABCabc', 'bc'); -- ABCc

.. spark:function:: replace(input, replaced, replacement) -> varchar

    Replaces all instances of ``replaced`` with ``replacement`` in ``input``.
    If ``replaced`` is an empty string, returns the original ``input`` string. ::

        SELECT replace('ABCabc', '', 'DEF'); -- ABCabc
        SELECT replace('ABCabc', 'abc', ''); -- ABC
        SELECT replace('ABCabc', 'abc', 'DEF'); -- ABCDEF

.. spark:function:: reverse(string) -> varchar

    Returns input string with characters in reverse order.

.. spark:function:: right(string, length) -> string

    Returns the rightmost ``length`` characters from ``string``.
    If ``length`` is less than or equal to 0, the result is an empty string.

.. spark:function:: rpad(string, len, pad) -> string

    Returns ``string``, right-padded with ``pad`` to a length of ``len``.
    If ``string`` is longer than ``len``, the return value is shortened to ``len`` characters.
    If ``pad`` is not specified, ``string`` will be padded to the right with space characters
    if it is a character string, and with zeros if it is a binary string.
    If ``pad`` is empty, no padding is added and ``string`` is only shortened to ``len``
    characters. If ``len`` is negative, the result is an empty string. A byte that
    does not start a valid UTF-8 character counts as one character. ::

        SELECT rpad('hi', 5, '??'); -- hi???
        SELECT rpad('hi', 1, '??'); -- h
        SELECT rpad('hi', 4); -- 'hi  '
        SELECT rpad('hi', 5, ''); -- hi

.. spark:function:: rtrim(string) -> varchar

    Removes trailing 0x20(space) characters from ``string``. ::

        SELECT rtrim('  data  '); -- "  data"

.. spark:function:: rtrim(trimCharacters, string) -> varchar
    :noindex:

    Removes specified trailing characters from ``string``. The specified character
    is any character contained in ``trimCharacters``.
    ``trimCharacters`` can be empty and may contain duplicate characters. ::

        SELECT rtrim('kr', 'spark'); -- "spa"

.. spark:function:: soundex(string) -> string

    Returns `Soundex code <https://en.wikipedia.org/wiki/Soundex>`_ of the string. If first character of ``string`` is not
    a letter, ``string`` is returned. ::

        SELECT soundex('Miller'); -- "M460"

.. spark:function:: split(string, delimiter[, limit]) -> array(string)

    Splits ``string`` around matches of ``delimiter`` and returns an array with at most ``limit`` elements.
    ``delimiter`` is a string pattern, and ``limit`` is an integer that controls how many times the pattern
    is applied. By default, ``limit`` is -1.

    When ``limit`` > 0, the result length is at most ``limit``, and the last element contains the remaining
    input after the final match. When ``limit`` <= 0, the pattern is applied as many times as possible, and
    the result can have any length.

    When ``delimiter`` is empty, the input is split into single characters. If ``limit`` is smaller than
    ``string`` length, only ``limit`` characters are returned. If ``limit`` is not provided or is greater than
    ``string`` length, all characters are returned without an empty trailing element.

    This behavior aligns with Spark 3.4+.

    Note that ``delimiter`` is always interpreted as a regular expression if it contains regex metacharacters.
    An example pitfall is ``split(path, '.')`` splits on any character rather than literal dots.

    For ``delimiter`` without regex metacharacters, Velox uses literal-matching fast paths. In this case, regex
    compilation is skipped and these delimiters do not count toward the ``expression.max_compiled_regexes`` cache
    limit.

    ::

        SELECT split('one', '1'); -- ["one"]
        SELECT split('abcd', ''); -- ["a","b","c","d"]
        SELECT split('abcd', '', 3); -- ["a","b","c"]
        SELECT split('abcd', '', 5); -- ["a","b","c","d"]

.. spark:function:: startswith(left, right) -> boolean

    Returns true if 'left' starts with 'right'. Otherwise, returns false. ::

        SELECT startswith('js SQL', 'js'); -- true
        SELECT startswith('js SQL', 'SQL'); -- false
        SELECT startswith('js SQL', null); -- NULL

.. spark:function:: str_to_map(string[, entryDelimiter[, keyValueDelimiter]]) -> map(string, string)

    Returns a map by splitting ``string`` into entries with ``entryDelimiter`` (defaults to ``','``)
    and splitting each entry into key/value with ``keyValueDelimiter`` (defaults to ``':'``).
    Both ``entryDelimiter`` and ``keyValueDelimiter`` are interpreted as regular
    expressions (like :spark:func:`split`) and can be empty, multi-character, or
    Unicode strings. An example pitfall is using an unescaped regex
    metacharacter such as ``'.'`` or ``'|'``. For delimiters without regex
    metacharacters, Velox uses literal-matching fast paths that skip regex
    compilation and do not count toward ``expression.max_compiled_regexes``.
    Allows ``keyValueDelimiter`` not found when splitting an entry, in which case the
    whole entry is the key and the value is NULL. When a key is repeated within a single row's
    result, the behavior depends on the ``throw_exception_on_duplicate_map_keys`` configuration
    property: if true, throws; otherwise the last value wins and the key keeps the position of its
    first occurrence. ::

        SELECT str_to_map('a:1,b:2,c:3'); -- {"a":"1","b":"2","c":"3"}
        SELECT str_to_map('a:1_b:2_c:3', '_'); -- {"a":"1","b":"2","c":"3"}
        SELECT str_to_map('a:1,b:2,c:3', ',', ':'); -- {"a":"1","b":"2","c":"3"}
        SELECT str_to_map('a=1|b=2', '\\|', '='); -- {"a":"1","b":"2"}
        SELECT str_to_map('a::1__b::2__c::3', '__', '::'); -- {"a":"1","b":"2","c":"3"}
        SELECT str_to_map('a', ',', ':'); -- {"a":NULL}
        SELECT str_to_map('', ',', ':'); -- {"":NULL}
        SELECT str_to_map('a:1,b:2,c:3', ',', ','); -- {"a:1":NULL,"b:2":NULL,"c:3":NULL}
        SELECT str_to_map('a:1,b:2,a:3', ',', ':'); -- {"a":"3","b":"2"} (throws if the property is true)

.. spark:function:: substring(string, start) -> varchar

    Returns the rest of ``string`` from the starting position ``start``.
    Positions start with ``1``. A negative starting position is interpreted
    as being relative to the end of the string. When the starting position is 0,
    the meaning is to refer to the first character.Type of 'start' must be an INTEGER.

.. spark:function:: substring(string, start, length) -> varchar
    :noindex:

    Returns a substring from ``string`` of length ``length`` from the starting
    position ``start``. Positions start with ``1``. A negative starting
    position is interpreted as being relative to the end of the string.
    When the starting position is 0, the meaning is to refer to the first character.
    Type of 'start' must be an INTEGER. ::

        SELECT substring('Spark SQL', 0, 2); -- Sp
        SELECT substring('Spark SQL', 1, 2); -- Sp
        SELECT substring('Spark SQL', 5, 0); -- ""
        SELECT substring('Spark SQL', 5, -1); -- ""
        SELECT substring('Spark SQL', 5, 10000); -- "k SQL"
        SELECT substring('Spark SQL', -9, 3); -- "Spa"
        SELECT substring('Spark SQL', -10, 3); -- "Sp"
        SELECT substring('Spark SQL', -20, 3); -- ""

.. spark:function:: substring_index(string, delim, count) -> varchar

    Returns the substring from ``string`` before ``count`` occurrences of the delimiter ``delim``.
    If ``count`` is positive, returns everything to the left of the final delimiter
    (counting from the left). If ``count`` is negative, returns everything to the right
    of the final delimiter (counting from the right). If ``count`` is 0 or ``delim`` is empty,
    returns empty string.
    If ``delim`` is not found or found fewer times than ``count``, returns the original input string.
    ``delim`` is case-sensitive. It also takes into account overlapping strings. ::

        SELECT substring_index('Spark.SQL', '.', 1); -- "Spark"
        SELECT substring_index('Spark.SQL', '.', 0); -- ""
        SELECT substring_index('Spark.SQL', '.', -1); -- "SQL"
        SELECT substring_index('TEST.Spark.SQL', '.',2); -- "TEST.Spark"
        SELECT substring_index('TEST.Spark.SQL', '', 0); -- ""
        SELECT substring_index('TEST.Spark.SQL', '', -1); -- ""
        SELECT substring_index('TEST.Spark.SQL', '.', -2); -- "Spark.SQL"
        SELECT substring_index('TEST.Spark.SQL', '.', 10); -- "TEST.Spark.SQL"
        SELECT substring_index('TEST.Spark.SQL', '.', -12); -- "TEST.Spark.SQL"
        SELECT substring_index('aaaaa', 'aa', 2); -- "a"
        SELECT substring_index('aaaaa', 'aa', -4); -- "aaa"
        SELECT substring_index('aaaaa', 'aa', 0); -- ""
        SELECT substring_index('aaaaa', 'aa', 5); -- "aaaaa"
        SELECT substring_index('aaaaa', 'aa', -5); -- "aaaaa"

.. spark:function:: to_pretty_string(x) -> varchar

    Returns pretty string for ``x``. All scalar types are supported.
    Adjusts the timestamp input to the given time zone if set through ``session_timezone`` config.
    The result is different from that of casting ``x`` as string in the following aspects.

    - It prints null input as "NULL" rather than producing null output.

    - It prints binary values using the hex format.

    ::

        SELECT to_pretty_string(4); -- "4"
        SELECT to_pretty_string(cast("1.0" as float)); -- "1.0"
        SELECT to_pretty_string("spark"); -- "spark"
        SELECT to_pretty_string(cast('abcdef' as binary)); -- "[61 62 63 64 65 66]"
        SELECT to_pretty_string(null); -- "NULL"
        SELECT to_pretty_string(cast(2347589 as timestamp)); -- "1970-01-28 12:06:29"
        SELECT to_pretty_string(cast('2024-05-08' as date)); -- "2024-05-08"

.. spark:function:: translate(string, match, replace) -> varchar

    Returns a new translated string. It translates the character in ``string`` by a
    character in ``replace``. The character in ``replace`` is corresponding to
    the character in ``match``. The translation will happen when any character
    in ``string`` matching with a character in ``match``. If ``match's`` character
    size is larger than ``replace's``, the extra characters in ``match`` will be
    removed from ``string``. In addition, this function only considers the first
    occurrence of a character in ``match`` and uses its corresponding character in
    ``replace`` for translation.
    Any invalid UTF-8 characters present in the input string will be treated as a
    single character.::

        SELECT translate('spark', 'sa', '12');  -- "1p2rk"
        SELECT translate('spark', 'sa', '1');   -- "1prk"
        SELECT translate('spark', 'ss', '12');  -- "1park"

.. spark:function:: trim(string) -> varchar

    Removes leading and trailing 0x20(space) characters from ``string``. ::

        SELECT trim('  data  '); -- "data"

.. spark:function:: trim(trimCharacters, string) -> varchar
    :noindex:

    Removes specified leading and trailing characters from ``string``.
    The specified character is any character contained in ``trimCharacters``.
    ``trimCharacters`` can be empty and may contain duplicate characters. ::

        SELECT trim('sprk', 'spark'); -- "a"

.. spark:function:: unbase64(expr) -> varbinary

    Returns a decoded base64 string as binary. ::

        SELECT cast(unbase64('U3BhcmsgU1FM') AS STRING); -- 'Spark SQL'

.. spark:function:: upper(string) -> string

    Returns string with all characters changed to uppercase. ::

        SELECT upper('SparkSql'); -- SPARKSQL

.. spark:function:: varchar_type_write_side_check(string, limit) -> varchar

    Removes trailing space characters (ASCII 32) that exceed the length ``limit`` from the end of input ``string``. ``limit`` is the maximum length of characters that can be allowed.
    Throws exception when ``string`` still exceeds ``limit`` after trimming trailing spaces or when ``limit`` is not greater than 0.
    Empty strings are returned as-is since they always satisfy any length ``limit`` greater than 0.
    Note: This function is not directly callable in Spark SQL, but internally used for length check when writing string type columns. ::

        -- Function call examples (this function is not directly callable in Spark SQL).
        varchar_type_write_side_check("abc", 3) -- "abc"
        varchar_type_write_side_check("abc   ", 3) -- "abc"
        varchar_type_write_side_check("abcd", 3) -- VeloxUserError: "Exceeds allowed length limitation: '3'"
        varchar_type_write_side_check("中国", 3) -- "中国"
        varchar_type_write_side_check("中文中国", 3) -- VeloxUserError: "Exceeds allowed length limitation: '3'"
        varchar_type_write_side_check("   ", 0) -- VeloxUserError: "The length limit must be greater than 0."
        varchar_type_write_side_check("", 3) -- ""
