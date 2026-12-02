=============
Map Functions
=============

.. spark:function:: element_at(map(K,V), key) -> V

    Returns value for given ``key``, or ``NULL`` if the key is not contained in the map.

.. spark:function:: map(K, V, K, V, ...) -> map(K,V)

    Returns a map created using the given key/value pairs. If there is duplicate key, by default that
    key's value comes from last value for that key in the arguments.
    If configuration `throw_exception_on_duplicate_map_keys` is set true,
    throws exception for duplicate keys. Keys are not allowed to be null. ::

        SELECT map(1, 2, 3, 4); -- {1 -> 2, 3 -> 4}
        SELECT map(1, 2, 3, 4, 1, 5); -- {1 -> 5, 3 -> 4} (LAST_WIN behavior)
        SELECT map(1, 2, 3, 4, 1, 5); -- "Duplicate map key was found: 1" (EXCEPTION behavior)

        SELECT map(array(1, 2), array(3, 4)); -- {[1, 2] -> [3, 4]}

    Top-level ``REAL`` and ``DOUBLE`` keys ``-0.0`` and ``0.0`` are the same key unless
    ``spark.legacy_disable_map_key_normalization`` is set; all NaN values are one key either way. Unless that
    flag is set, a map that has a repeated key holds its keys normalized to ``0.0`` and the canonical NaN, as in
    Spark; the other maps keep their keys.

.. spark:function:: map_concat(map1(K,V), map2(K,V), ..., mapN(K,V)) -> map(K,V)

    Returns the union of all the given maps. If a key is found in multiple given maps,
    by default that key's value in the resulting map comes from the last one of those maps.
    If configuration `throw_exception_on_duplicate_map_keys` is set true, throws exception
    for duplicate keys. Allows single map input.  ::

        SELECT map_concat(map(1, 'a', 2, 'b'), map(3, 'c')); -- {1 -> 'a', 2 -> 'b', 3 -> 'c'}
        SELECT map_concat(map(1, 'a', 2, 'b'), map(3, NULL)); -- {1 -> 'a', 2 -> 'b', 3 -> NULL}
        SELECT map_concat(map(1, 'a', 2, 'b')); -- {1 -> 'a', 2 -> 'b'}
        SELECT map_concat(map(1, 'a', 2, 'b'), map(3, 'c', 2, 'd')); -- {1 -> 'a', 2 -> 'd', 3 -> 'c'} (LAST_WIN behavior)
        SELECT map_concat(map(1, 'a', 2, 'b'), map(3, 'c', 2, 'd')); --  "Duplicate map key 2 was found" (EXCEPTION behavior)

.. spark:function:: map_entries(map(K,V)) -> array(row(K,V))

    Returns an array of all entries in the given map. ::

        SELECT map_entries(MAP(ARRAY[1, 2], ARRAY['x', 'y'])); -- [ROW(1, 'x'), ROW(2, 'y')]

.. spark:function:: map_filter(map(K,V), func) -> map(K,V)

    Filters entries in a map using the function. ::

        SELECT map_filter(map(1, 0, 2, 2, 3, -1), (k, v) -> k > v); -- {1 -> 0, 3 -> -1}

.. spark:function:: map_from_arrays(array(K), array(V)) -> map(K,V)

    Creates a map by pairing up the given key and value arrays. Returns NULL if either array is
    NULL. Throws if a top-level key is NULL, or if the two arrays have different lengths. Array and
    row keys may contain nested NULL values. When a key is repeated, the behavior depends on the
    ``throw_exception_on_duplicate_map_keys`` configuration
    property: if true, throws; otherwise the last value wins and the key keeps the position of its
    first occurrence. ::

        SELECT map_from_arrays(array(1.0, 3.0), array('2', '4')); -- {1.0 -> 2, 3.0 -> 4}
        SELECT map_from_arrays(array(2, 1, 2), array('a', 'b', 'c')); -- {2 -> 'c', 1 -> 'b'}

    Top-level ``REAL`` and ``DOUBLE`` keys ``-0.0`` and ``0.0`` are the same key unless
    ``spark.legacy_disable_map_key_normalization`` is set; all NaN values are one key either way. Unless that
    flag is set, a map that has a repeated key holds its keys normalized to ``0.0`` and the canonical NaN, as in
    Spark; the other maps keep their keys.

.. spark:function:: map_from_entries(array(struct(K,V))) -> map(K,V)

    Returns a map created from the given array of entries. Throws exception if duplicate key or NULL
    key is found. Returns NULL if NULL entry exists. ::

        SELECT map_from_entries(array(struct(1, 'a'), struct(2, 'null'))); -- {1 -> 'a', 2 -> 'null'}
        SELECT map_from_entries(array(struct(1, 'a'), null)); -- {null}
        SELECT map_from_entries(array(struct(null, 'a'))); -- "map key cannot be null"
        SELECT map_from_entries(array(struct(1, 'a'), struct(1, 'b'))); -- "Duplicate map keys (1) are not allowed"

    Top-level ``REAL`` and ``DOUBLE`` keys ``-0.0`` and ``0.0`` are the same key unless
    ``spark.legacy_disable_map_key_normalization`` is set; all NaN values are one key either way. Unless that
    flag is set, the map holds its keys normalized to ``0.0`` and the canonical NaN, as in Spark.

.. spark:function:: map_keys(x(K,V)) -> array(K)

    Returns all the keys in the map ``x``.

.. spark:function:: map_values(x(K,V)) -> array(V)

    Returns all the values in the map ``x``.

.. spark:function:: map_zip_with(map(K,V1), map(K,V2), function(K,V1,V2,V3)) -> map(K,V3)

    Merges the two given maps into a single map by applying ``function`` to the pair of values with the same key.
    For keys only presented in one map, NULL will be passed as the value for the missing key. ::

        SELECT map_zip_with(MAP(ARRAY[1, 2, 3], ARRAY['a', 'b', 'c']), -- {1 -> ad, 2 -> be, 3 -> cf}
                            MAP(ARRAY[1, 2, 3], ARRAY['d', 'e', 'f']),
                            (k, v1, v2) -> concat(v1, v2));
        SELECT map_zip_with(MAP(ARRAY['k1', 'k2'], ARRAY[1, 2]), -- {k1 -> ROW(1, null), k2 -> ROW(2, 4), k3 -> ROW(null, 9)}
                            MAP(ARRAY['k2', 'k3'], ARRAY[4, 9]),
                            (k, v1, v2) -> (v1, v2));
        SELECT map_zip_with(MAP(ARRAY['a', 'b', 'c'], ARRAY[1, 8, 27]), -- {a -> a1, b -> b4, c -> c9}
                            MAP(ARRAY['a', 'b', 'c'], ARRAY[1, 2, 3]),
                            (k, v1, v2) -> k || CAST(v1/v2 AS VARCHAR));

.. spark:function:: size(map(K,V), legacySizeOfNull) -> integer (ANSI compliant)
    :noindex:

    Returns the size of the input map. Returns null for null input if ``legacySizeOfNull``
    is false. Otherwise, returns -1 for null input. The ``legacySizeOfNull`` argument
    reflects Spark's ``spark.sql.legacy.sizeOfNull`` configuration combined with ANSI
    mode (``spark.sql.legacy.sizeOfNull`` AND NOT ``spark.sql.ansi.enabled``): it is
    true only when Spark ANSI mode is disabled and ``spark.sql.legacy.sizeOfNull`` is
    true, so under Spark ANSI mode null input always returns null. ::

        SELECT size(map(array(1, 2), array(3, 4)), true); -- 2
        SELECT size(NULL, true); -- -1 (Spark ANSI mode disabled)
        SELECT size(NULL, false); -- NULL (e.g. Spark ANSI mode enabled)

.. spark:function:: transform_keys(map(K1,V), func) -> map(K2,V)

    Returns a map that applies ``func`` to each entry of ``map`` and transforms
    the keys. Values are left unchanged. Throws if ``func`` returns a NULL key. Array and
    row keys may contain nested NULL values. When ``func`` returns the same key for more than
    one entry, the behavior depends on the ``throw_exception_on_duplicate_map_keys``
    configuration property: if true, throws; otherwise the last value wins and the key keeps
    the position of its first occurrence. ::

        SELECT transform_keys(map(1, 'a', 2, 'b'), (k, v) -> k + 10); -- {11 -> 'a', 12 -> 'b'}
        SELECT transform_keys(map(1, 'a', 2, 'b', 3, 'c'), (k, v) -> k % 2); -- {1 -> 'c', 0 -> 'b'} (LAST_WIN behavior)
        SELECT transform_keys(map(1, 'a', 2, 'b', 3, 'c'), (k, v) -> k % 2); -- "Duplicate map key was found: 1" (EXCEPTION behavior)

    Top-level ``REAL`` and ``DOUBLE`` keys ``-0.0`` and ``0.0`` are the same key unless
    ``spark.legacy_disable_map_key_normalization`` is set; all NaN values are one key either way. Unless that
    flag is set, a map that has a repeated key holds its keys normalized to ``0.0`` and the canonical NaN, as in
    Spark; the other maps keep their keys.

.. spark:function:: transform_values(map(K,V1), func) -> map(K,V2)

    Returns a map that applies ``func`` to each entry of ``map`` and transforms
    the values. Keys are left unchanged. ::

        SELECT transform_values(map(1, 10, 2, 20), (k, v) -> v * 2); -- {1 -> 20, 2 -> 40}
        SELECT transform_values(map(1, 10, 2, 20), (k, v) -> k + v); -- {1 -> 11, 2 -> 22}
