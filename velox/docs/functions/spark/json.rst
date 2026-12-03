==============
JSON Functions
==============

JSON Format
-----------

JSON is a language-independent data format that represents data as
human-readable text. A JSON text can represent a number, a boolean, a
string, an array, an object, or a null. A JSON text representing a string
must escape all characters and enclose the string in double quotes, e.g.,
``"123\n"``, whereas a JSON text representing a number does not need to,
e.g., ``123``. A JSON text representing an array must enclose the array
elements in square brackets, e.g., ``[1,2,3]``. More detailed grammar can
be found in `this JSON introduction`_.

.. _this JSON introduction: https://www.json.org

JSON Functions
--------------

.. spark:function:: from_json(jsonString) -> array / map / row

    Casts ``jsonString`` to an ARRAY, MAP, or ROW type, with the output type
    determined by the expression. An unparsable ARRAY or MAP input returns NULL.
    In permissive mode, a nonempty unparsable ROW input returns a non-null row
    whose fields are all NULL, matching Spark. Supported element types include
    BOOLEAN, TINYINT, SMALLINT, INTEGER, BIGINT, REAL, DOUBLE, DECIMAL, DATE,
    TIMESTAMP, TIMESTAMP_UTC, VARCHAR, ARRAY, MAP and ROW. When casting to ARRAY
    or MAP, the element type of the array or the value type of the map must be
    one of these supported types, and for maps, the key type must be VARCHAR.
    Casting to ROW supports only JSON objects and matches field names exactly.
    A TIMESTAMP string without an explicit time zone uses the session time zone;
    an integer represents seconds since the epoch.

    TIMESTAMP strings share the Spark-compatible parser used by
    ``CAST(... AS TIMESTAMP)``. Hour-only forms such as ``"1970-01-01T01"``
    and forms without seconds such as ``"1970-01-01 10:20"`` are accepted.
    A time zone suffix requires seconds, so ``"1970-01-01T01Z"`` and
    ``"1970-01-01 10:20Z"`` are invalid. Leap seconds are rejected.
    Time zone names are case-sensitive, including ``UTC``, ``Z``, ``Etc/UTC``,
    region IDs such as ``America/Los_Angeles``, and fixed-offset aliases such as
    ``GMT+01:00`` and ``UT+01:00``. Lowercase variants are rejected.

    Time-only strings such as ``"10:20:30"``, ``"T10:20:30"``, and ``"T01"``
    use the current date in the explicit time zone, or in the session time zone
    when no time zone is specified. Numeric offsets follow the same rule:
    ``"10:20:30+01:00"`` uses the current date at UTC+01:00.
    For time-only forms beginning with ``T``, ``T`` must be the first character:
    ``" T10:20:30"`` is invalid. Leading whitespace remains accepted for
    unprefixed time-only values such as ``" 10:20:30"``.

    A TIMESTAMP string containing a local time in a daylight-saving gap is
    shifted forward by the length of the gap, as with ``CAST(... AS TIMESTAMP)``.
    For example, ``"2021-03-14 02:30:00 America/Los_Angeles"`` is interpreted
    as ``2021-03-14 03:30:00`` in that time zone.

    TIMESTAMP_UTC strings require a date component and must not contain a time
    zone. Time-only strings and integer values are rejected for this type.
    Unlike ``CAST(... AS TIMESTAMP_UTC)``, ``from_json`` rejects a time zone
    suffix instead of ignoring it.

    Note that since the result type can be inferred from the expression, in Velox we
    do not need to provide the ``schema`` parameter as required by Spark's from_json
    function. ::

        SELECT from_json('{"a": true}', 'a BOOLEAN'); -- {'a'=true}
        SELECT from_json('{"a": 1}', 'a INT'); -- {'a'=1}
        SELECT from_json('{"a": 1.0}', 'a DOUBLE'); -- {'a'=1.0}
        SELECT from_json('{"a": 5.321E2}', 'a DECIMAL(7, 2)'); -- {'a'=532.10}
        SELECT from_json('{"a":"2021-7-1T"}', 'a DATE'); -- {'a'="2021-07-01"}
        SELECT from_json('{"a":"1"}', 'a DATE'); -- {'a'="1970-01-02"}
        SELECT from_json('{"a":"2021-07-01T10:20:30"}', 'a TIMESTAMP'); -- {'a'=2021-07-01 10:20:30}
        SELECT from_json('{"a":1625134830}', 'a TIMESTAMP'); -- {'a'=2021-07-01 10:20:30}
        SELECT from_json('{"a":"1970-01-01T01"}', 'a TIMESTAMP'); -- {'a'=1970-01-01 01:00:00}
        SELECT from_json('{"a":"10:20:30"}', 'a TIMESTAMP'); -- Current date at 10:20:30 in the session time zone.
        SELECT from_json('{"a":" T10:20:30"}', 'a TIMESTAMP'); -- {'a'=NULL}
        SELECT from_json('{"a":"2016-12-31T23:59:60Z"}', 'a TIMESTAMP'); -- {'a'=NULL}
        SELECT from_json('{"a":"1970-01-01T00:00:00 utc"}', 'a TIMESTAMP'); -- {'a'=NULL}
        SELECT from_json('["name", "age", "id"]', 'ARRAY<STRING>'); -- ['name', 'age', 'id']
        SELECT from_json('{"a": 1, "b": 2}', 'MAP<STRING, INT>'); -- {'a'=1, 'b'=2}
        SELECT from_json('{"a": {"b": 1}}', 'a STRUCT<b INT>'); -- {'a'={b=1}}

    The current implementation has the following limitations.

    * Does not support user provided options, for example, the Spark function below is not supported. ::

        from_json('{"a":1}', 'a INT', map('option', 'value'))

    * Only supports partial result mode, which requires spark configuration spark.sql.json.enablePartialResults = true.

    * Does not support ``spark.sql.legacy.json.allowEmptyString.enabled = true``.

    * DATE schemas require ``spark.sql.legacy.timeParserPolicy=CORRECTED`` and
      ``spark.sql.legacy.json.enableDateTimeParsingFallback`` to be unset or true.

    * Does not support schemas that include a corrupt record column, for example, the Spark function below is not supported. ::

        from_json('{"a":1, "b":0.8}', 'a INT, b DOUBLE, _corrupt_record STRING')

    * Conversion failures inside nested ARRAY-of-ROW values return NULL. Spark
      can throw ``ClassCastException`` or fail the query for some malformed
      inputs.

    * Recovery from malformed JSON may differ from Spark for these parser-specific
      cases:

      * Number artifacts such as ``01``, ``.5``, and ``1.``.
      * Field-name realignment after an error.
      * Malformed nested values in root maps.
      * Malformed values after a conversion error in the same array or map.
      * Invalid escapes inside ignored fields.

.. spark:function:: get_json_object(jsonString, path) -> varchar

    Returns a json object, represented by VARCHAR, from ``jsonString`` by searching ``path``.
    Returns NULL if ``jsonString`` or ``path`` is malformed or ``path`` does not exist. ::

        SELECT get_json_object('{"a":"b"}', '$.a'); -- 'b'
        SELECT get_json_object('{"a":{"b":"c"}}', '$.a'); -- '{"b":"c"}'
        SELECT get_json_object('{"a":3}', '$.b'); -- NULL (unexisting field)
        SELECT get_json_object('{"a"-3}'', '$.a'); -- NULL (malformed JSON string)
        SELECT get_json_object('{"a":3}'', '.a'); -- NULL (malformed JSON path)

    Valid ``path`` syntax:
        * Must start with '$'.
        * Using "[index]", "['field']" or ".field" to navigate to the desired JSON object.
        * Whitespace is allowed **after the dot** and **before the field name**, e.g., "$.  field".
        * Trailing whitespace after '$' is allowed, e.g., "$   ".

    When ``path`` resolves to an object or array, characters in the Unicode
    supplementary planes (code points >= U+10000, e.g. emoji) are escaped as
    ``\uXXXX\uXXXX`` UTF-16 surrogate pairs, while Basic Multilingual Plane
    (BMP) characters (e.g. Chinese/Japanese/Korean, CJK) are left literal.
    Scalar string results are returned literal. ::

        SELECT get_json_object('{"a":{"n":"🧧会员"}}', '$.a'); -- '{"n":"\uD83E\uDDE7会员"}'
        SELECT get_json_object('{"a":["🥇"]}', '$.a'); -- '["\uD83E\uDD47"]'
        SELECT get_json_object('{"a":"🥇"}', '$.a'); -- '🥇'

.. spark:function:: json_array_length(jsonString) -> integer

    Returns the number of elements in the outermost JSON array from ``jsonString``.
    If ``jsonString`` is not a valid JSON array or NULL, the function returns NULL. ::

        SELECT json_array_length('[1,2,3,4]'); -- 4
        SELECT json_array_length('[1,2,3,{"f1":1,"f2":[5,6]},4]'); -- 5
        SELECT json_array_length('[1,2'); -- NULL

.. spark:function:: json_object_keys(jsonString) -> array(string)

    Returns all the keys of the outermost JSON object as an array if a valid JSON object is given.
    If it is any other valid JSON string, an invalid JSON string or an empty string, the function
    returns null. ::

        SELECT json_object_keys('{}'); -- []
        SELECT json_object_keys('{"name": "Alice", "age": 5, "id": "001"}'); -- ['name', 'age', 'id']
        SELECT json_object_keys(''); -- NULL
        SELECT json_object_keys(1); -- NULL
        SELECT json_object_keys('"hello"'); -- NULL
        SELECT json_object_keys("invalid json"); -- NULL

.. spark:function:: to_json(jsonObject) -> jsonString

    Converts a JSON object (ROW, ARRAY, or MAP) into a JSON string.

    Supported primitive types are: BOOLEAN, TINYINT, SMALLINT, INTEGER, BIGINT,
    REAL, DOUBLE, DECIMAL, DATE, TIMESTAMP, TIMESTAMP_UTC, VARCHAR, and VARBINARY.
    ROW, ARRAY, and MAP can be nested. ::

        SELECT to_json(named_struct('c0', 1, 'c1', 'a')); -- {"c0":1,"c1":"a"}
        SELECT to_json(ARRAY(1, 2, 3)); -- [1,2,3]
        SELECT to_json(MAP('x', 1, 'y', 2)); -- {"x":1,"y":2}

    TIMESTAMP_UTC (Spark's TIMESTAMP_NTZ) values retain their local date and
    time, using the format ``yyyy-MM-dd'T'HH:mm:ss.SSS`` without a timezone
    offset. Session and function timezone settings do not affect these values.

    The current implementation has following limitations.

    * Does not support user provided options. ::

        to_json(MAP(1, 'a'), map('option', 'value'))

    * MAP key type cannot be/contain MAP. ::

        to_json(MAP(MAP('a', 1), 10))
