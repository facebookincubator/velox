========================
Plan Nodes and Operators
========================

Velox query plan is a tree of PlanNode's. Each PlanNode has zero or more child
PlanNode's. To execute a query plan, Velox converts it into a set of pipelines.
Each pipeline is made of a linear sequence of operators that corresponds to a
linear sub-tree of the plan. The plan tree is broken down into a set of linear
sub-trees by disconnecting all but one child node from each node that has two
or more children.

.. image:: images/local-planner.png
    :width: 400
    :align: center

The conversion of plan nodes to operators is mostly one-to-one. Some exceptions are:

* Filter node followed by Project node is converted into a single operator FilterProject
* Nodes with two or more child nodes are converted to multiple operators, e.g. HashJoin node is converted to a pair of operators: HashProbe and HashBuild.

Operators corresponding to leaf nodes are called source operators. Only a subset
of plan nodes can be located at the leaves of the plan tree. These are:

* TableScanNode
* ValuesNode
* ExchangeNode
* MergeExchangeNode
* ArrowStreamNode

Here is a list of supported plan nodes and corresponding operators.

==========================  ==============================================   ===========================
Plan Node                   Operator(s)                                      Leaf Node / Source Operator
==========================  ==============================================   ===========================
TableScanNode               TableScan                                        Y
ArrowStreamNode             ArrowStream                                      Y
FilterNode                  FilterProject
ProjectNode                 FilterProject
AggregationNode             HashAggregation or StreamingAggregation
GroupIdNode                 GroupId
MarkDistinctNode            MarkDistinct
MarkSortedNode              MarkSorted
ObserveNode                 Observe
HashJoinNode                HashProbe and HashBuild
MergeJoinNode               MergeJoin
SpatialJoinNode             SpatialJoinProbe and SpatialJoinBuild
NestedLoopJoinNode          NestedLoopJoinProbe and NestedLoopJoinBuild
VectorSearchJoinNode        VectorSearchJoinProbe and VectorSearchJoinBuild
OrderByNode                 OrderBy
TopNNode                    TopN
LimitNode                   Limit
UnnestNode                  Unnest
TableWriteNode              TableWrite
TableWriteMergeNode         TableWriteMerge
PartitionedOutputNode       PartitionedOutput
ExchangeNode                Exchange                                         Y
ExpandNode                  Expand
MergeExchangeNode           MergeExchange                                    Y
ValuesNode                  Values                                           Y
LocalMergeNode              LocalMerge
LocalPartitionNode          LocalPartition and LocalExchange
EnforceSingleRowNode        EnforceSingleRow
EnforceDistinctNode         EnforceDistinct or StreamingEnforceDistinct
AssignUniqueIdNode          AssignUniqueId
WindowNode                  Window
RowNumberNode               RowNumber
TopNRowNumberNode           TopNRowNumber
MixedUnionNode              MixedUnion
RPCNode                     RPC
PythonCallNode              PythonCall
==========================  ==============================================   ===========================

Plan Nodes
----------

.. _TableScanNode:

TableScanNode
~~~~~~~~~~~~~

The table scan operation reads data from a :doc:`connector </develop/connectors>`. For example, when used
with HiveConnector, table scan reads data from ORC or Parquet files.

.. list-table::
   :widths: 10 30
   :align: left
   :header-rows: 1

   * - Property
     - Description
   * - outputType
     - A list of output columns. This is a subset of columns available in the underlying table. The order of columns may not match the schema of the table.
   * - tableHandle
     - Connector-specific description of the table. May include a pushed down filter.
   * - assignments
     - Connector-specific mapping from the table schema to output columns.

.. _ArrowStream operator:

ArrowStreamNode
~~~~~~~~~~~~~~~

The Arrow stream operation reads data from an Arrow array stream. The ArrowArrayStream structure is defined in Arrow abi,
and provides the required callbacks to interact with a streaming source of Arrow arrays.

.. list-table::
   :widths: 10 30
   :align: left
   :header-rows: 1

   * - Property
     - Description
   * - arrowStream
     - The constructed Arrow array stream. This is a streaming source of data chunks, each with the same schema.

FilterNode
~~~~~~~~~~

The filter operation eliminates one or more records from the input data based
on a boolean filter expression.

.. list-table::
   :widths: 10 30
   :align: left
   :header-rows: 1

   * - Property
     - Description
   * - filter
     - Boolean filter expression.

ProjectNode
~~~~~~~~~~~

The project operation produces one or more additional expressions based on the
inputs of the dataset. The project operation may also drop one or more of the
input columns.

.. list-table::
   :widths: 10 30
   :align: left
   :header-rows: 1

   * - Property
     - Description
   * - names
     - Column names for the output expressions.
   * - expressions
     - Expressions for the output columns.

.. _AggregationNode:

AggregationNode
~~~~~~~~~~~~~~~

The aggregate operation groups input data on a set of grouping keys, calculating
each measure for each combination of the grouping keys. Optionally, inputs for
individual measures are sorted and de-duplicated.

.. list-table::
   :widths: 10 30
   :align: left
   :header-rows: 1

   * - Property
     - Description
   * - step
     - Aggregation step: partial, final, intermediate, single.
   * - groupingKeys
     - Zero or more grouping keys.
   * - preGroupedKeys
     - A subset of the grouping keys on which the input is known to be pre-grouped, i.e. all rows with a given combination of values of the pre-grouped keys appear together one after another. The input is not assumed to be sorted on the pre-grouped keys. If input is pre-grouped on all grouping keys the execution will use the StreamingAggregation operator.
   * - aggregateNames
     - Names for the output columns for the measures.
   * - aggregates
     - One or more measures to compute. Each measure specifies an expression, e.g. count(1), sum(a), avg(b), optional boolean input column that's used to mask out rows for this particular measure, optional list of input columns to sort by before computing the measure, an optional flag to indicate that inputs must be deduplicated before computing the measure. Expressions must be in the form of aggregate function calls over input columns directly, e.g. sum(c) is ok, but sum(c + d) is not.
   * - ignoreNullKeys
     - A boolean flag indicating whether the aggregation should drop rows with nulls in any of the grouping keys. Used to avoid unnecessary processing for an aggregation followed by an inner join on the grouping keys.
   * - globalGroupingSets
     - If the AggregationNode is over a GroupIdNode, then some groups could be global groups which have only GroupId grouping key values. These represent global aggregate values.
   * - groupId
     - GroupId is the grouping key in the AggregationNode for the groupId column generated by an underlying GroupIdNode. It must be of BIGINT type.

Properties of individual measures.

.. list-table::
   :widths: 10 30
   :align: left
   :header-rows: 1

   * - Property
     - Description
   * - call
     - An expression for computing the measure, e.g. count(1), sum(a), avg(b). Expressions must be in the form of aggregate function calls over input columns directly, e.g. sum(c) is ok, but sum(c + d) is not.
   * - rawInputTypes
     - A list of raw input types for the aggregation function. There are used to correctly identify aggregation function, e.g. to decide between min(x) and min(x, n) in case of intermediate aggregation. These can be different from the input types specified in 'call' when aggregation step is intermediate or final.
   * - mask
     - An optional boolean input column that's used to mask out rows for this particular measure. Multiple measures may specify same input column as a mask.
   * - sortingKeys
     - An optional list of input columns to sort by before computing the measure. If specified, sortingOrders must be used to specify the sort order for each sorting key.
   * - sortingOrders
     - A list of sorting orders for each sorting key.
   * - distinct
     - A boolean flag indicating that inputs must be de-duplicated before computing the measure.

Note that if measures specify sorting keys, HashAggregation operator accumulates
all input rows in memory before sorting these and adding to accumulators. This
requires a lot more memory as compared to when inputs do not need to be sorted.

Similarly, if measures request inputs to be de-duplicated, HashAggregation
operator accumulates all distinct input rows in memory before adding these to
accumulators. This requires more memory as compared to when inputs do not need
to be de-duplicated.

Furthermore, many aggregate functions produce same results on sorted and
unsorted inputs, e.g. :func:`min`, :func:`max`, :func:`count`, :func:`sum`.
The query planner should avoid generating plans that request sorted inputs
for such aggregate functions. Some examples of aggregate functions that are
sensitive to the order of inputs include :func:`array_agg` and :func:`min_by`
(in the presence of ties).

Similarly, some aggregate functions produce same results on unique inputs as well
as inputs with duplicates, e.g. :func:`min`, :func:`max`. The query planner
should avoid generating plans that request de-duplicating inputs for such
aggregate functions.

Finally, note that computing measures over sorted input is only possible if
aggregation step is 'single'. Such computations cannot be split into partial + final.

To illustrate the need for globalGroupingSets and groupIdColumn, we examine the following SQL

.. code-block:: sql

  SELECT orderkey, sum(total_quantity) FROM orders GROUP BY CUBE (orderkey);

This is equivalent to the following SQL with GROUPING SETS

.. code-block:: sql

  SELECT orderkey, sum(total_quantity) FROM orders GROUP BY GROUPING SETS ((orderkey), ());

The SQL gives sub-totals of total_quantity for each orderkey along with the global sum (from the empty grouping set).

The optimizer plans the above query as an Aggregation over a GroupId node.

Lets say the orders table has 5 rows:

.. code-block::

  orderkey   total_quantity
     1            5
     2            6
     2            7
     3            8
     4            9

After GroupId for the grouping sets ((orderkey), ()) the table has the following 10 rows

.. code-block::

  orderkey   total_quantity    group_id
     1            5                0
     2            6                0
     2            7                0
     3            8                0
     4            9                0
     null         5                1
     null         6                1
     null         7                1
     null         8                1
     null         9                1

A subsequent aggregation with grouping keys (orderkey, group_id) gives the sub-totals for the query

.. code-block::

  orderkey   total_quantity     group_id
    1           5                  0
    2           13                 0
    3           8                  0
    4           9                  0
    null        35                 1

If there were no input rows for this GROUP BY CUBE, then the expected result is a single row with the default value for the
global aggregation. For the above query that would be:

.. code-block::

  orderkey   total_quantity      group_id
    null           null             1

To generate this special row the AggregationNode needs the groupId for the global grouping set (1 in this case) and it
returns a single row for it with the aggregates default value.

Note: Presto allows multiple global grouping sets in a single SQL query.

.. code-block:: sql

  SELECT orderkey, sum(total_quantity) FROM orders GROUP BY GROUPING SETS ((), ());

Hence, globalGroupingSets is a vector of groupIds.

.. _ExpandNode:

ExpandNode
~~~~~~~~~~~

For each input row, generates N rows with M columns according to specified 'projections'.
'projections' is an N x M matrix of expressions: a vector of N rows each having M columns.
Each expression is either a column reference or a constant. Both null and non-null constants are allowed.
'names' is a list of M new column names. The semantic of this operator matches Spark. Using project and unnest can be
employed to implement the expand functionality. However, the performance is suboptimal when creating an array
constructor within the Project operation.

.. list-table::
   :widths: 10 30
   :align: left
   :header-rows: 1

   * - Property
     - Description
   * - projections
     - A vector of N rows each having M columns. Each expression is either a column reference or a constant.
   * - names
     - A list of new column names.

ExpandNode is typically used to compute GROUPING SETS, CUBE, ROLLUP and COUNT DISTINCT.

To illustrate how ExpandNode works lets examine the following SQL query:

.. code-block:: sql

  SELECT l_orderkey, l_partkey, count(l_suppkey) FROM lineitem GROUP BY ROLLUP(l_orderkey, l_partkey);

In the planning phase, Spark generates an Expand operator with the following projection list:

.. code-block::

  [l_suppkey, l_orderkey, l_partkey, 0],
  [l_suppkey, l_orderkey, null,      1],
  [l_suppkey, null,       null,      3]

Note: The last column serves as a special group ID, indicating the grouping set to which each row belongs. In Spark, this ID is calculated using a bitmask. If a certain column is selected, the bit value is assigned as 0; otherwise, it is assigned as 1. Therefore, the binary representation of the first row is (000), resulting in 0. The binary representation of the second row is (001), resulting in 1. The binary representation of the third row is (011), resulting in 3.

For example, if the input rows are:

.. code-block::

  l_suppkey l_orderkey l_partkey
  93        1          673
  75        2          674
  38        3          22

After the computation by the ExpandNode, each row will generate 3 rows of data. So there will be a total of 9 rows:

.. code-block::

  l_suppkey l_orderkey l_partkey grouping_id_0
  93        1          673       0
  93        1          null      1
  93        null       null      3
  75        2          674       0
  75        2          null      1
  75        null       null      3
  38        3          22        0
  38        3          null      1
  38        null       null      3

Aggregation operator that follows, groups these 9 rows by (l_orderkey, l_partkey, grouping_id_0) and computes count(l_suppkey):

.. code-block::

  l_orderkey l_partkey count(l_suppkey)
  1          673       1
  null       null      3
  1          null      1
  2          null      1
  2          674       1
  3          null      1
  3          22        1

Another example would be COUNT DISTINCT query.

.. code-block:: sql

  SELECT COUNT(DISTINCT l_suppkey), COUNT(DISTINCT l_partkey) FROM lineitem;

In the planning phase, Spark generates an Expand operator with the following projection list:

.. code-block::

  [l_suppkey, null,      1],
  [null,      l_partkey, 2]

For example, if the input rows are:

.. code-block::

  l_suppkey l_partkey
  93        673
  75        674
  38        22

After the computation by the ExpandNode, each row will generate 2 rows of data. So there will be a total of 6 rows:

.. code-block::

  l_suppkey l_partkey grouping_id_0
  93        null      1
  null      673       2
  75        null      1
  null      674       2
  38        null      1
  null      22        2

Aggregation operator that follows, groups these rows by (l_suppkey, l_partkey, grouping_id_0) and produces:

.. code-block::

  l_suppkey l_partkey grouping_id_0
  93        null      1
  75        null      1
  38        null      1
  null      673       2
  null      674       2
  null      22        2

Another Aggregation operator that follows, computes global count(l_suppkey) and count(l_partkey) producing final result:

.. code-block::

  COUNT(DISTINCT l_suppkey) COUNT(DISTINCT l_partkey)
  3                         3

.. _GroupIdNode:

GroupIdNode
~~~~~~~~~~~

Duplicates the input for each of the specified grouping key sets. Used to
implement aggregations over grouping sets.

The output consists of grouping keys, followed by aggregation inputs,
followed by the group ID column. The type of group ID column is BIGINT.

.. list-table::
   :widths: 10 30
   :align: left
   :header-rows: 1

   * - Property
     - Description
   * - groupingSets
     - List of grouping key sets. Keys within each set must be unique, but keys can repeat across the sets. Grouping keys are specified with their output names.
   * - groupingKeyInfos
     - The names and order of the grouping key columns in the output.
   * - aggregationInputs
     - Input columns to duplicate.
   * - groupIdName
     - The name for the group-id column that identifies the grouping set. Zero-based integer corresponding to the position of the grouping set in the 'groupingSets' list.

GroupIdNode is typically used to compute GROUPING SETS, CUBE and ROLLUP.

While usually GroupingSets do not repeat with the same grouping key column, there are some use-cases where
they might. To illustrate why GroupingSets might do so lets examine the following SQL query:

.. code-block:: sql

  SELECT count(orderkey), count(DISTINCT orderkey) FROM orders;

In this query the user wants to compute global aggregates using the same column, though with
and without the DISTINCT clause. With a particular optimization strategy
`optimize.mixed-distinct-aggregations <https://www.qubole.com/blog/presto-optimizes-aggregations-over-distinct-values>`_, Presto uses GroupIdNode to compute these.

First, the optimizer creates a GroupIdNode to duplicate every row assigning one copy
to group 0 and another to group 1. This is achieved using the GroupIdNode with 2 grouping sets
each using orderkey as a grouping key. In order to disambiguate the
groups the orderkey column is aliased as a grouping key for one of the
grouping sets.

Lets say the orders table has 5 rows:

.. code-block::

  orderkey
     1
     2
     2
     3
     4

The GroupIdNode would transform this into:

.. code-block::

    orderkey   orderkey1   group_id
    1             null        0
    2             null        0
    2             null        0
    3             null        0
    4             null        0
    null           1          1
    null           2          1
    null           2          1
    null           3          1
    null           4          1

Then Presto plans an aggregation using (orderkey, group_id) and count(orderkey1).

This results in the following 5 rows:

.. code-block::

    orderkey     group_id     count(orderkey1) as c
    1                0         null
    2                0         null
    3                0         null
    4                0         null
    null             1          5

Then Presto plans a second aggregation with no keys and count(orderkey), arbitrary(c).
Since both aggregations ignore nulls this correctly computes the number of
distinct orderkeys and the count of all orderkeys.

.. code-block::

    count(orderkey)     arbitrary(c)
     4                     5


HashJoinNode and MergeJoinNode
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The join operation combines two separate inputs into a single output, based on a
join expression. A common subtype of joins is an equality join where the join
expression is constrained to a list of equality (or equality + null equality)
conditions between the two inputs of the join.

HashJoinNode represents an implementation that starts by loading all rows from
the right side of the join into a hash table, then streams left side of the
join probing the hash table for matching rows and emitting results.

MergeJoinNode represents an implementation that assumes that both inputs are
sorted on the join keys and streams both join sides looking for matching rows
and emitting results.

.. list-table::
   :widths: 10 30
   :align: left
   :header-rows: 1

   * - Property
     - Description
   * - joinType
     - Join type: inner, left, right, full, left semi filter, left semi project, right semi filter, right semi project, anti. You can read about different join types in this `blog post <https://dataschool.com/how-to-teach-people-sql/sql-join-types-explained-visually/>`_.
   * - nullAware
     - Applies to anti and semi project joins only. Indicates whether the join semantic is IN (nullAware = true) or EXISTS (nullAware = false).
   * - nullAsValue
     - Optional. When true, join keys use IS NOT DISTINCT FROM semantics where NULL equals NULL. Used to implement SQL set operations (EXCEPT, INTERSECT, EXCEPT ALL, INTERSECT ALL). Mutually exclusive with nullAware.
   * - useHashTableCache
     - Optional. Used only by Presto-on-Spark. When true, enables caching of the hash table built for broadcast joins so that subsequent tasks can reuse it.
   * - leftKeys
     - Columns from the left hand side input that are part of the equality condition. At least one must be specified.
   * - rightKeys
     - Columns from the right hand side input that are part of the equality condition. At least one must be specified. The number and order of the rightKeys must match the number and order of the leftKeys.
   * - filter
     - Optional non-equality filter expression that may reference columns from both inputs.
   * - outputType
     - A list of output columns. This is a subset of columns available in the left and right inputs of the join. The columns may appear in different order than in the input.

SpatialJoinNode
~~~~~~~~~~~~~~~

SpatialJoinNode represents a spatial join between two geometries. It executes
as SpatialJoinProbe and SpatialJoinBuild. A bounding-box index provides a quick
``no`` or ``maybe`` filter before the join condition is evaluated for each
candidate.

Supported local predicates include ``ST_Intersects``, DE-9IM predicates other
than ``ST_Disjoint``, and ``ST_Distance(g1, g2) <= d``. Inner and left joins
are supported.

.. list-table::
   :widths: 10 30
   :align: left
   :header-rows: 1

   * - Property
     - Description
   * - joinType
     - Join type: inner or left.
   * - joinCondition
     - Spatial predicate evaluated between probe and build geometries.
   * - probeGeometry
     - Geometry column from the probe input.
   * - buildGeometry
     - Geometry column from the build input.
   * - radius
     - Optional radius expression for distance predicates.
   * - outputType
     - A list of output columns. This is a subset of columns available in the probe and build inputs.

NestedLoopJoinNode
~~~~~~~~~~~~~~~~~~

NestedLoopJoinNode represents an implementation that iterates through each row from
the left side of the join and, for each row, iterates through all rows from the right
side of the join, comparing them based on the join condition to find matching rows
and emitting results. Nested loop join supports non-equality joins, and emit output
rows in the same order as the probe input (for inner and left outer joins) for each
thread of execution.

.. list-table::
   :widths: 10 30
   :align: left
   :header-rows: 1

   * - Property
     - Description
   * - joinType
     - Join type: inner, left, right, full.
   * - joinCondition
     - Expression used as the join condition, may reference columns from both inputs.
   * - outputType
     - A list of output columns. This is a subset of columns available in the left and right inputs of the join. The columns may appear in different order than in the input.

VectorSearchJoinNode
~~~~~~~~~~~~~~~~~~~~

VectorSearchJoinNode joins rows with query embeddings to the nearest entries of
local vector indexes (see :doc:`/functions/presto/vectorindex`). One side of the
join has the index rows, each with a packed local index; the other side has the
query rows, each with an embedding. The equality conditions on the keys match
each query row to index rows, as in a hash join; with no keys, every query row
matches every index row. Within each match, the query embedding, normalized for
the metric, is searched in the index for its k nearest embeddings. Each
embedding found gives an output row with the columns of the query row and the
index row, the embedding's id and its score, where larger is nearer.

Rows with a null key, query rows with a null embedding and index rows with a
null index match nothing. An outer join, left with the query rows on the left
or right with the query rows on the right, outputs a query row that finds no
embeddings once, with nulls for the index row's columns, the id and the score.
A join may not preserve the index rows.
All query embeddings must have the same length, equal to the dimension of every
index, and no embedding may have a null, NaN or infinite element; a violation
is a user error.

The right side is loaded into memory and the left side streams. With the
indexes on the right, each batch of query rows is searched in the indexes it
matches. With the indexes on the left, each streaming index is decoded once per
batch and searched with the query rows it matches. A join other than left
pushes filters on the keys of the right side into the left side's table scan,
and reads no left rows if no right row can match. The output does not preserve
the order of the left side. Available when Velox is built with FAISS
(``VELOX_ENABLE_FAISS``).

.. list-table::
   :widths: 10 30
   :align: left
   :header-rows: 1

   * - Property
     - Description
   * - joinType
     - Join type: inner; left, if the index rows are on the right; or right, if the index rows are on the left.
   * - leftKeys
     - Columns from the left hand side input that are part of the equality condition. May be empty.
   * - rightKeys
     - Columns from the right hand side input that are part of the equality condition. The number and order of the rightKeys must match the number and order of the leftKeys.
   * - indexSide
     - The side with the index rows: PROBE, the left, or BUILD, the right. The other side has the query rows.
   * - embedding
     - Column of the query side, of type ARRAY(REAL), with the query embedding.
   * - index
     - Column of the index side, of type VARBINARY, with the packed local index. May not appear in the output.
   * - format
     - The format of the local indexes: its name in the query's registry of local vector index formats.
   * - metric
     - The metric the indexes were built for.
   * - k
     - The number of embeddings to find in each matching index, at least 1. At most the size of the index are found.
   * - searchOptions
     - Optional search settings that override the ones recorded in the indexes. Their keys and values are the format's.
   * - idName
     - Optional name of the output column, of type BIGINT, with the id of each embedding found.
   * - scoreName
     - Optional name of the output column, of type REAL, with the score of each embedding found.
   * - outputType
     - A list of output columns: columns of the left and right inputs, and the id and score columns, in any order.

OrderByNode
~~~~~~~~~~~

The sort or order by operation reorders a dataset based on one or more
identified sort fields as well as a sorting order.

.. list-table::
   :widths: 10 30
   :align: left
   :header-rows: 1

   * - Property
     - Description
   * - sortingKeys
     - List of one of more input columns to sort by. Sorting keys must be unique.
   * - sortingOrders
     - Sorting order for each of the soring keys. The supported orders are: ascending nulls first, ascending nulls last, descending nulls first, descending nulls last.
   * - isPartial
     - Boolean indicating whether the sort operation processes only a portion of the dataset.

TopNNode
~~~~~~~~

The top-n operation reorders a dataset based on one or more identified sort
fields as well as a sorting order. Rather than sort the entire dataset, the
top-n will only maintain the total number of records required to ensure a
limited output. A top-n is a combination of a logical sort and logical limit
operations.

.. list-table::
   :widths: 10 30
   :align: left
   :header-rows: 1

   * - Property
     - Description
   * - sortingKeys
     - List of one of more input columns to sort by. Must not be empty and must not contain duplicates.
   * - sortingOrders
     - Sorting order for each of the soring keys. See OrderBy for the list of supported orders.
   * - count
     - Maximum number of rows to return.
   * - isPartial
     - Boolean indicating whether the operation processes only a portion of the dataset.

LimitNode
~~~~~~~~~

The limit operation skips a specified number of input rows and then keeps up to a
specified number of rows and drops the rest.

.. list-table::
   :widths: 10 30
   :align: left
   :header-rows: 1

   * - Property
     - Description
   * - offset
     - Number of rows of input to skip.
   * - count
     - Maximum number of rows to return.
   * - isPartial
     - Boolean indicating whether the operation processes only a portion of the dataset.

UnnestNode
~~~~~~~~~~

The unnest operation expands arrays and maps into separate columns. Arrays are
expanded into a single column, and maps are expanded into two columns
(key, value). Can be used to expand multiple columns. In this case produces as
many rows as the highest cardinality array or map (the other columns are padded
with nulls). Optionally, it can include an ordinality column to indicate the row
number starting from 1, and an emptyUnnestValue column to indicate whether an
output row has empty unnest value or not. If the ordinality column is specified
along with the emptyUnnestValue column, the ordinality for the output row with
empty unnest values is set to zero. If the emptyUnnestValue column is not specified,
output rows with empty unnest values are not produced.

.. list-table::
   :widths: 10 30
   :align: left
   :header-rows: 1

   * - Property
     - Description
   * - replicateVariables
     - Input columns that are returned unmodified.
   * - unnestVariables
     - Input columns of type array or map to expand.
   * - unnestNames
     - Names to use for expanded columns. One name per array column. Two names per map column. A name may be absent (null) to prune the corresponding expanded column, which is then neither emitted nor materialized.
   * - ordinalityName
     - Optional name for the ordinality column.
   * - emptyUnnestValueName
     - Optional name for the emptyUnnestValue column.

.. _TableWriteNode:

TableWriteNode
~~~~~~~~~~~~~~

The table write operation consumes one output and writes it to storage via a
:doc:`connector </develop/connectors>`. An example would be writing ORC or Parquet files. The table write
operation return a list of columns containing the metadata of the written
data: the number of rows written to storage, the writer context information,
the written file paths on storage and the collected column stats.

.. list-table::
   :widths: 10 30
   :align: left
   :header-rows: 1

   * - Property
     - Description
   * - columns
     - A list of input columns to write to storage. This may be a subset of the input columns in different order.
   * - columnNames
     - Column names to use when writing to storage. These can be different from the input column names.
   * - aggregationNode
     - Optional Aggregation plan node used to collect column stats for the data written to storage.
   * - insertTableHandle
     - Connector-specific description of the destination table. Its notNullColumns is a subset of columnNames; writing a null into one of them fails the query.
   * - outputType
     - A list of output columns containing the metadata of the data written storage.

TableWriteMergeNode
~~~~~~~~~~~~~~~~~~~

The table write merge operation aggregates the metadata outputs from multiple
table write operations and returns the aggregated result.

.. list-table::
   :widths: 10 30
   :align: left
   :header-rows: 1

   * - Property
     - Description
   * - outputType
     - A list of output columns containing the metadata of the written data aggregated from multiple table write operations.

PartitionedOutputNode
~~~~~~~~~~~~~~~~~~~~~

The partitioned output operation redistributes data based on zero or more
distribution fields.

.. list-table::
   :widths: 10 30
   :align: left
   :header-rows: 1

   * - Property
     - Description
   * - kind
     - Specifies output buffer types: kPartitioned, kBroadcast and kArbitrary. For kPartitioned type, rows are partitioned and each sent to corresponding destination partition. For kBroadcast type, rows are not partitioned and sent to all the destination partitions. For kArbitrary type, rows are not partitioned and each sent to any one of the destination partitions.
   * - keys
     - Zero or more input fields to use for calculating a partition for each row.
   * - numPartitions
     - Number of partitions to split the data into.
   * - replicateNullsAndAny
     - Boolean flag indicating whether rows with nulls in the keys should be sent to all partitions and, in case there are no such rows, whether a single arbitrarily chosen row should be sent to all partitions. Used to provide global-scope information necessary to implement anti join semantics on a single node.
   * - partitionFunctionFactory
     - Factory to make partition functions to use when calculating partitions for input rows.
   * - outputType
     - A list of output columns. This is a subset of input columns possibly in a different order.

ValuesNode
~~~~~~~~~~

The values operation returns specified data.

.. list-table::
   :widths: 10 30
   :align: left
   :header-rows: 1

   * - Property
     - Description
   * - values
     - Set of rows to return.
   * - parallelizable
     - If the same input should be produced by each thread (one per driver).
   * - repeatTimes
     - How many times each vector should be produced as input.

ExchangeNode
~~~~~~~~~~~~

A receiving operation that merges multiple streams in an arbitrary order. Input
streams are coming from remote exchange or shuffle.

.. list-table::
   :widths: 10 30
   :align: left
   :header-rows: 1

   * - Property
     - Description
   * - type
     - A list of columns in the input streams.

MergeExchangeNode
~~~~~~~~~~~~~~~~~

A receiving operation that merges multiple ordered streams to maintain
orderedness. Input streams are coming from remote exchange or shuffle.

.. list-table::
   :widths: 10 30
   :align: left
   :header-rows: 1

   * - Property
     - Description
   * - type
     - A list of columns in the input streams.
   * - sortingKeys
     - List of one of more input columns to sort by.
   * - sortingOrders
     - Sorting order for each of the soring keys. See OrderBy for the list of supported orders.

LocalMergeNode
~~~~~~~~~~~~~~

An operation that merges multiple ordered streams to maintain orderedness. Input
streams are coming from local exchange.

.. list-table::
   :widths: 10 30
   :align: left
   :header-rows: 1

   * - Property
     - Description
   * - sortingKeys
     - List of one of more input columns to sort by.
   * - sortingOrders
     - Sorting order for each of the soring keys. See OrderBy for the list of supported orders.

LocalPartitionNode
~~~~~~~~~~~~~~~~~~

A local exchange operation that partitions input data into multiple streams or
combines data from multiple streams into a single stream.

.. list-table::
   :widths: 10 30
   :align: left
   :header-rows: 1

   * - Property
     - Description
   * - Type
     - Type of the exchange: gather or repartition.
   * - partitionFunctionFactory
     - Factory to make partition functions to use when calculating partitions for input rows.
   * - outputType
     - A list of output columns. This is a subset of input columns possibly in a different order.

EnforceSingleRowNode
~~~~~~~~~~~~~~~~~~~~

The enforce single row operation checks that input contains at most one row and
returns that row unmodified. If input is empty, returns a single row with all
values set to null. If input contains more than one row raises an exception.

Used for queries with non-correlated sub-queries.

EnforceDistinctNode
~~~~~~~~~~~~~~~~~~~

The EnforceDistinct operator ensures that input rows have unique values for
specified key columns. It passes through all input rows unchanged, but throws
an exception with a custom error message if any duplicate key values are
detected. This is useful for validating uniqueness constraints at runtime,
such as ensuring a correlated scalar subquery returns at most one row per group.

When preGroupedKeys equals distinctKeys (i.e., input is clustered on the
distinct keys), the streaming implementation is used which requires only O(1)
memory. Otherwise, the hash-based implementation is used which requires O(n)
memory to track all unique key combinations seen so far.

.. list-table::
   :widths: 10 30
   :align: left
   :header-rows: 1

   * - Property
     - Description
   * - distinctKeys
     - List of columns that must have unique values.
   * - preGroupedKeys
     - Optional subset of distinctKeys that input is already clustered on. When
       equal to distinctKeys, uses streaming enforcement with O(1) memory.
   * - errorMessage
     - Error message to include in the exception when duplicates are found.

AssignUniqueIdNode
~~~~~~~~~~~~~~~~~~

The assign unique id operation adds one column at the end of the input columns
with unique value per row. This unique value marks each output row to be unique
among all output rows of this operator.

The 64-bit unique id is built in following way:
- first 24 bits - task unique id
- next 40 bits - operator counter value

The task unique id is added to ensure the generated id is unique across all
the nodes executing the same query stage in a distributed query execution.

.. list-table::
   :widths: 10 30
   :align: left
   :header-rows: 1

   * - Property
     - Description
   * - idName
     - Column name for the generated unique id column.
   * - taskUniqueId
     - A 24-bit integer to uniquely identify the task id across all the nodes.

.. _WindowNode:

WindowNode
~~~~~~~~~~

The Window operator is used to evaluate window functions. The operator adds columns
for the window functions output at the end of the input columns.

The window operator groups the input data into partitions based on the values
of the partition columns. If no partition columns are specified, then all the input
rows are considered to be in the same partition.
Within each partition rows are ordered by the values of the sorting columns.
The window function is computed for each row at a time in this order.
If no sorting columns are specified then the order of the results is unspecified.

.. list-table::
  :widths: 10 30
  :align: left
  :header-rows: 1

  * - Property
    - Description
  * - partitionKeys
    - Partition by columns for the window functions.
  * - sortingKeys
    - Order by columns for the window functions.
  * - sortingOrders
    - Sorting order for each sorting key above. The supported sort orders are asc nulls first, asc nulls last, desc nulls first and desc nulls last.
  * - windowColumnNames
    - Output column names for each window function invocation in windowFunctions list below.
  * - windowFunctions
    - Window function calls with the frame clause. e.g row_number(), first_value(name) between range 10 preceding and current row. The default frame is between range unbounded preceding and current row.
  * - inputsSorted
    - If true, the Window operator assumes that the inputs are clustered on partition keys and sorted on sorting keys in sorting orders. In this case, the operator splits the window partition and begins processing it as soon as it receives the data. If false, the Window operator accumulates all inputs first, then sorts the data, splits the window partition based on the defined criteria, and then processes each window partition sequentially.

RowNumberNode
~~~~~~~~~~~~~

An optimized version of a WindowNode with a single row_number function, an
optional limit, and no sorting.

Partitions the input using specified partitioning keys and assigns row numbers
within each partition starting from 1. The operator runs in streaming mode. For
each batch of input it computes and returns the results before accepting the
next batch of input.

This operator accumulates state: a hash table mapping partition keys to total
number of rows seen in this partition so far. Returning the row numbers as
a column in the output is optional. This operator supports spilling.

This operator is equivalent to a WindowNode followed by
FilterNode(row_number <= limit), but it uses less memory and CPU and makes
results available before seeing all input.

.. list-table::
  :widths: 10 30
  :align: left
  :header-rows: 1

  * - Property
    - Description
  * - partitionKeys
    - Partition by columns.
  * - rowNumberColumnName
    - Optional output column name for the row numbers. If specified, the generated row numbers are returned as an output column appearing after all input columns.
  * - limit
    - Optional per-partition limit. If specified, the number of rows produced by this node will not exceed this value for any given partition. Extra rows will be dropped.

TopNRowNumberNode
~~~~~~~~~~~~~~~~~

An optimized version of a WindowNode with a single row_number, rank or dense_rank function and a
limit over sorted partitions.

Partitions the input using specified partitioning keys and maintains up to
a 'limit' number of top rows for each partition. After receiving all input,
assigns row numbers within each partition starting from 1.

This operator accumulates state: a hash table mapping partition keys to a list
of top 'limit' rows within that partition.  Returning the row number or rank as
a column in the output is optional. This operator supports spilling as well.

This operator is logically equivalent to a WindowNode followed by
FilterNode(rank/row_number <= limit), but it uses less memory and CPU.

.. list-table::
  :widths: 10 30
  :align: left
  :header-rows: 1

  * - Property
    - Description
  * - partitionKeys
    - Partition by columns for the window functions. May be empty.
  * - sortingKeys
    - Order by columns for the window functions. Must not be empty and must not overlap with 'partitionKeys'.
  * - sortingOrders
    - Sorting order for each sorting key above. The supported sort orders are asc nulls first, asc nulls last, desc nulls first and desc nulls last.
  * - rowNumberColumnName
    - Optional output column name for the row numbers. If specified, the generated row numbers are returned as an output column appearing after all input columns.
  * - limit
    - Per-partition limit. If specified, the number of rows produced by this node will not exceed this value for any given partition. Extra rows will be dropped.

MarkDistinctNode
~~~~~~~~~~~~~~~~

The MarkDistinct operator produces boolean marker columns identifying the first occurrence of each distinct
combination of 'distinctKeys'. It emits one no-mask marker (true on the first occurrence of each distinct key
combination), followed by one marker per entry in 'masks' (true on the first occurrence of each distinct key
combination for which the corresponding mask column is true). This allows MarkDistinct to produce aggregate
mask columns for aggregation over distinct values, with and without filters.

This operator supports spilling. The spill mechanism follows the same pattern as RowNumber: when memory pressure
triggers spilling, the hash table contents and future input are partitioned and written to disk. During restore,
each partition's hash table is rebuilt from the spilled data, preserving knowledge of which keys were already seen.
When masks are present, the per-key bitmask tracking which masks have already fired is spilled alongside the hash
table and restored together. Disabled by default; enable with `mark_distinct_spill_enabled` configuration property.

.. list-table::
  :widths: 10 30
  :align: left
  :header-rows: 1

  * - Property
    - Description
  * - markerNames
    - Names of the output marker columns. The first name is the no-mask marker; the remaining names correspond positionally to entries in 'masks'. Must have exactly one more entry than 'masks'.
  * - distinctKeys
    - Names of grouping keys.
  * - masks
    - List of boolean mask column references. Empty when only the no-mask marker is needed.

MarkSortedNode
~~~~~~~~~~~~~~

The MarkSorted operator appends a boolean marker column, named 'markerName', at the end of
the input columns. For each row, the marker indicates whether the row maintains sort order
relative to the preceding row, based on 'sortingKeys' and 'sortingOrders'. Rows with equal
sorting keys are considered sorted.

The operator runs in streaming mode and preserves the order of its input. The comparison
carries across batches, so only the first row of the entire input is unconditionally marked
true; the first row of each later batch is compared against the last row of the previous
batch.

.. list-table::
  :widths: 10 30
  :align: left
  :header-rows: 1

  * - Property
    - Description
  * - markerName
    - Name of the output boolean marker column, appended after all input columns.
  * - sortingKeys
    - Columns to check for sorted order. Must not be empty.
  * - sortingOrders
    - Sorting order for each sorting key above. The supported sort orders are asc nulls first, asc nulls last, desc nulls first and desc nulls last.

ObserveNode
~~~~~~~~~~~

The Observe operator passes input columns through and computes global aggregates over its
input on the side, for the caller of the task. Each operator instance computes the aggregates' partial (intermediate) state over the rows it sees
and hands that one row to the task's ``onObserved`` callback, keyed by the node's id. The
caller merges the partial rows of all drivers and tasks with a final aggregation. Creating a
task for a plan with an ObserveNode fails without the callback.

The operator hands over its row when its input ends. When the pipeline stops before that,
such as under a LIMIT or after a failure, it hands over the row from what it saw so far; the
caller knows whether the task failed and decides whether to keep the rows of a failed task. The row is allocated from the operator's memory pool:
the callback copies it to keep it past the call.

.. list-table::
  :widths: 10 30
  :align: left
  :header-rows: 1

  * - Property
    - Description
  * - aggregateNames
    - Names of the columns of the partial row, one per aggregate.
  * - aggregates
    - Aggregates to compute. Each aggregate's call type is its intermediate type, as for a partial AggregationNode. Inputs are input columns or constants, and masks are input columns. DISTINCT and ordering are not supported.
  * - outputType
    - Input columns to pass through, a subset of the input in any order. Columns only the aggregates read can be left out.

MixedUnionNode
~~~~~~~~~~~~~~

The mixed union operation combines data from multiple input sources concurrently,
producing a single output stream that interleaves rows from all sources. It does
not enforce a sort order but does attempt to mix input sources according to
specified ratios; after exhaustion it continues with remaining sources.

All sources must produce the same output schema.

MixedUnion runs single-threaded. Each source runs on its own pipeline and feeds
data into the MixedUnion operator via a merge source queue.

This operator performs a UNION ALL. It does not deduplicate rows.

.. list-table::
  :widths: 10 30
  :align: left
  :header-rows: 1

  * - Property
    - Description
  * - sources
    - Two or more input plan nodes. All sources must have the same output type.
  * - batchSizesPerSource
    - Optional list of per-source batch sizes that controls how many rows are
      taken from each source when mixing. If not specified or set to zero for a
      source, a default batch size is used.

Examples
--------

Join
~~~~

A query plan with a join includes a HashJoinNode. Such a plan is translated into
two pipelines: build and probe. Build pipeline is processing input from the
build side of the join and uses HashBuild operator to build a hash table. Probe
pipeline is processing input from the probe side of the join, probes the hash
table and produces rows that match join criteria. Build pipeline provides the
hash table to the probe pipeline via a special mechanism called JoinBridge.
JoinBridge is like a future, where HashBuild operator completes the future with
a HashTable as a result and HashProbe operator receives the HashTable when
future completes.

Each pipeline can run with different levels of parallelism. In the example
below, the probe pipeline runs on 2 threads, while the build pipeline runs on 3
threads. When the build pipeline runs multi-threaded, each pipeline processes a
portion of the build-side input. The last pipeline to finish processing is
responsible for combining the hash tables from the other pipelines and
publishing the final table to the JoinBridge. When the probe pipeline for the
right outer join runs multi-threaded, the last pipeline to finish processing is
responsible for emitting rows from the build side that didn’t match the join
condition.

.. image:: images/join.png
    :width: 400
    :align: center

Local Exchange
~~~~~~~~~~~~~~

A local exchange operation has multiple uses. It is used to change the
parallelism of the data processing from multi-threaded to single-threaded or
vice versa. For example, local exchange can be used in a sort operation where
partial sort runs multi-threaded and then results are merged on a single
thread. Local exchange operation is also used to combine results of multiple
pipelines. For example to combine multiple inputs of the UNION or UNION ALL.

Here are some examples.

N-to-1 local exchange that could be used for combining partially sorted results
for final merge sort.

.. image:: images/local-exchange-N-to-1.png
    :width: 400
    :align: center

1-to-N local exchange to increase parallelism after an operation that must run
single-threaded.

.. image:: images/local-exchange-1-to-N.png
    :width: 400
    :align: center

Local exchange used to combine data from multiple pipelines, e.g. for UNION
ALL.

.. image:: images/local-exchange.png
    :width: 400
    :align: center

.. _RPCNode:

RPCNode
~~~~~~~

The RPC operation calls an external service asynchronously and appends the
response as a new column. ``kPerRow`` dispatches each row independently;
``kBatch`` accumulates rows and passes each flushed group to the function, which
may issue one native or asynchronous batch request or fan out into per-row
requests. It is used for remote inference such as LLM completion and text
embeddings. The corresponding operator class is ``RPCOperator``
(``velox/exec/rpc/``); the business logic is provided by an
:ref:`AsyncRPCFunction <AsyncRPCFunction>` (see
:doc:`/develop/async-rpc-functions`).

An upstream ``ProjectNode`` computes argument expressions into columns before
the RPC node reads them by name.

.. list-table::
   :widths: 10 30
   :align: left
   :header-rows: 1

   * - Property
     - Description
   * - call
     - The registered function call. Its name identifies the
       ``AsyncRPCFunction``, its type is the RPC result type, and its inputs are
       field accesses or constants in argument order.
   * - outputColumn
     - Name of the result column appended to the output.
   * - outputType
     - Full output row type: the passed-through source columns plus the result
       column (stated explicitly to allow column pruning).
   * - streamingMode
     - ``kPerRow`` (one RPC per row, dispatched concurrently) or ``kBatch``
       (rows accumulated and flushed as groups). This is the concrete mode
       selected during planning; the function decides how to serve it on its
       own backend.
   * - dispatchBatchSize
     - In ``kBatch`` mode, sets the flush granularity. ``0`` waits until input
       closes, then flushes everything pending; ``maxRowsPerFlush()`` may split
       that backlog into smaller requests. Not used in ``kPerRow`` mode.

.. note::
   ``streamingMode`` is what the query asked for, not what the function will do
   about it — see :ref:`Execution mode and dispatch path <RPCDispatchPath>`.

.. _PythonCallNode:

PythonCallNode
~~~~~~~~~~~~~~

The Python call operation evaluates Python functions, such as Python UDFs, on
its input and outputs their results next to the input columns it passes
through. The calls run in a Python worker process, one per driver, started in
the node's Python environment. ``velox/exec/python/README.md`` defines the
protocol between Velox and the worker, and how Velox values map to Python
values. The corresponding operator is ``PythonCall``, built when Velox is built
with ``VELOX_ENABLE_PYTHON_CALL``.

An upstream ``ProjectNode`` computes argument expressions into columns;
arguments may also be constants. A call whose argument is another Python call,
as in ``f(g(x))``, runs both functions in the worker, and ``g``'s results reach
``f`` without a round trip through Velox. Equal calls run once: calls of the
same functions on the same arguments, when every function among them is
deterministic. Each call that involves a nondeterministic function runs on its
own.

A query that runs Python calls sets the resolvers of its environment URIs on its
``QueryCtx`` as a ``PythonEnvironmentResolvers`` registry. Each resolver turns
the URIs of one scheme into a Python interpreter to start;
``FileEnvironmentResolver`` handles ``file://<interpreter path>``.

A row whose call fails, because the function raised or returned a value that is
not of the declared type, fails the query. A call wrapped in ``try`` returns
NULL for that row instead. A MAP result whose keys repeat under Velox's
equality, such as REAL keys that differ in Python but are equal once stored,
fails the same way.

.. list-table::
   :widths: 10 30
   :align: left
   :header-rows: 1

   * - Property
     - Description
   * - environmentUri
     - URI of the Python environment the worker runs in, such as
       ``file:///usr/bin/python3``.
   * - pythonVersion
     - The Python major.minor version the functions were pickled with. The
       environment's interpreter must run the same version.
   * - functions
     - The functions the calls run: each function's own name, used in error
       messages, its pickled code, and whether it is deterministic. Each is
       stored under a key unique in the node, which the calls use as their
       name. A function's own name can't serve as the key: two functions can
       share one, as Python lambdas, all named ``<lambda>``, do; and calls of
       one key must have one result type, so a function called for two result
       types needs two keys.
   * - names
     - Names of the calls' output columns, one per call.
   * - calls
     - The calls, each a ``CallTypedExpr`` that names a function in
       ``functions``, possibly wrapped in ``try``. Their arguments are input
       columns, constants, or other Python calls.
   * - outputType
     - The calls' columns and the input columns passed through, in any order
       (stated explicitly to allow column pruning).

GPU Operators (cuDF)
--------------------

When cuDF is enabled, CPU operators are replaced with GPU equivalents at
pipeline construction time via the ``OperatorAdapterRegistry``. For example,
``FilterProject`` becomes ``CudfFilterProject``, ``Aggregation`` becomes
``CudfGroupby`` or ``CudfReduce``, and ``HashJoin`` becomes
``CudfHashJoinBuild``/``CudfHashJoinProbe``.

Adapter operators are automatically inserted at GPU/CPU boundaries:

* ``CudfFromVelox`` — inserted before a GPU operator when the preceding
  operator produces CPU data (host-to-device conversion).
* ``CudfToVelox`` — inserted after a GPU operator when the next operator
  or the pipeline output requires CPU data (device-to-host conversion).

Adapter operators use synthetic planNodeIds (e.g. ``4-to-velox``) at runtime,
but redirect their stats to the parent plan node via ``setStatSplitter``.
This means they appear in ``printPlanWithStats`` output as operator-type
breakdown lines under their parent node (the same mechanism used by
``HashBuild``/``HashProbe`` under ``HashJoinNode``).

All cuDF operators extend ``CudfOperatorBase``, which provides:

* Template method pattern (``doAddInput``/``doGetOutput``/``doClose``)
* NVTX profiling ranges

GPU operators are identified by their ``Cudf`` prefix in operator type names
(e.g. ``CudfFilterProject``, ``CudfLocalPartition``, ``CudfReduceFINAL``).
Operators without this prefix (e.g. ``LocalExchange``) run on CPU.
``TableScan`` uses the cuDF GPU parquet reader via the connector layer but
is not itself a ``CudfOperatorBase`` subclass.

In stats output, "Cpu time" and "Wall time" for GPU operators reflect the
host-side duration of ``addInput``/``getOutput`` calls, which includes
enqueuing GPU work and synchronizing. These are not GPU hardware execution
times.
