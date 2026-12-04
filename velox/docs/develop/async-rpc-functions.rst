=================================
How to add an async RPC function?
=================================

This guide describes the async RPC extension point in Velox: the mechanism used
to call an external service for individual rows or groups of rows and turn the
responses back into a Velox vector. It is used for remote inference workloads
such as LLM completion and text embeddings.

For a runnable example, see ``velox/exec/rpc/tests/DemoRPCFunction.h`` and
``velox/exec/rpc/tests/DemoRPCFunctionRegistration.cpp``.

Overview
--------

Async RPC execution is made of three layers, each in its own directory:

* **Wire types** (``velox/common/rpc/``) — the small vocabulary the framework and
  the function share about a call's outcome: ``RPCResponse``,
  ``RpcPayload``, ``RPCErrorKind``, and ``RPCStreamingMode``. The function
  defines its client and request type.
* **Function** (``velox/expression/rpc/``) — the business-logic extension point,
  :ref:`AsyncRPCFunction <AsyncRPCFunction>`. It defines *what* an RPC function
  is: how to reach a backend, how to turn input rows into requests, and how to
  interpret responses into a result column. This is the interface you implement
  to add a new RPC function, analogous to ``VectorFunction`` for scalar
  expressions.
* **Execution** (``velox/exec/rpc/``) — the :ref:`RPCOperator <RPCNode>` that
  drives async dispatch: admission control, timeouts, row-id assignment,
  congestion control, and passing through the non-RPC columns. This shared
  layer serves every RPC function.

Directory placement and C++ namespaces are independent: the function-layer
interfaces under ``velox/expression/rpc/`` are declared in the
``facebook::velox::exec::rpc`` namespace.

At plan time an :ref:`RPCNode <RPCNode>` is created for the call; at execution
time ``RPCPlanNodeTranslator`` turns it into an ``RPCOperator``, which looks up
your registered ``AsyncRPCFunction`` by name and drives it.

The dividing line is deliberate: **a decision belongs to the layer that holds the
knowledge it needs.** The operator knows how many rows are in flight and how the
backend is responding, so it owns concurrency and timeouts. Only the function
knows which backend it resolved and what that backend's API can do, so it owns
the request format, the dispatch path, and any request-size limits. The operator
never asks which backend is behind a function.

.. list-table:: Where each concern lives
   :widths: 22 22 56
   :align: left
   :header-rows: 1

   * - Layer
     - Directory
     - Owns
   * - Wire types
     - ``velox/common/rpc/``
     - The response envelope: a row id and exactly one function-owned payload
       or ``RpcError`` outcome; the execution mode the coordinator resolved.
   * - Function
     - ``velox/expression/rpc/``
     - The client and the request format; which dispatch path serves the
       requested mode on the backend it resolved; per-request size bounds;
       request retries and retry backoff; interpreting responses into the
       result vector; result type; admission key; classifying a response as
       overloaded.
   * - Execution (operator)
     - ``velox/exec/rpc/``
     - Adaptive concurrency / flow control (AIMD — additive-increase /
       multiplicative-decrease); per-backend admission; per-unit timeout; row-id
       assignment; passthrough of the non-RPC columns.

.. _AsyncRPCFunction:

The AsyncRPCFunction interface
------------------------------

An async RPC function subclasses
``facebook::velox::exec::rpc::AsyncRPCFunction``
(``velox/expression/rpc/AsyncRPCFunction.h``) and implements:

.. list-table::
   :widths: 20 40
   :align: left
   :header-rows: 1

   * - Method
     - Description
   * - ``name()``
     - The registered function name.
   * - ``resultType()``
     - The Velox type of the result column produced by the call.
   * - ``initialize(queryConfig, inputTypes, constantInputs, instruction)``
     - Called once during operator init, before any dispatch. Create/cache the
       client, read session properties from ``queryConfig``, and inspect
       constant arguments. ``constantInputs`` is aligned with ``inputTypes``:
       non-constant arguments are ``nullptr``; constant arguments (e.g. model
       name, options JSON) are single-element ``ConstantVector`` objects.
       ``instruction`` is what the query asked for — see
       :ref:`Execution mode and dispatch path <RPCDispatchPath>`.
   * - ``requiresRowInspectionBeforeAdmission()``
     - Return ``true`` when row values determine admission setup. Constant
       setup returns ``false``, which lets the operator skip per-input row
       inspection. The return value remains stable after initialization.
   * - ``prepareInputForAdmissionAndDispatch(rows, args)``
     - When row inspection is required, resolve and validate input-dependent
       transport and admission configuration before capacity is reserved.
       ``kRequiresAdmission`` binds the input to a backend bucket;
       ``kLocalOnly`` promises immediate, non-exceptional responses for every
       selected row without contacting a backend. The admission key and
       configured ceiling remain stable after the first
       ``kRequiresAdmission`` result.
   * - ``configuredCeiling()``
     - The concurrency ceiling requested by function options, or ``0`` when
       unset.
   * - ``admissionKey()``
     - Key used, together with the query's resolved rate-limiter policy, to
       select a process-wide admission bucket. Empty keys share the default
       ``""`` bucket. Override this method when requests share a
       backend-specific capacity pool.
   * - ``dispatchPerRow(rows, args)``
     - Per-row dispatch. Send one RPC per active row and return one future per
       row, keyed by the original row index. Null-input rows should return an
       immediate ``RPCResponse`` carrying ``RPCErrorKind::kNullInput``.
   * - ``accumulateBatch(rows, args)`` / ``flushBatch(maxRows)`` /
       ``pendingBatchSize()``
     - Batch dispatch. ``accumulateBatch`` unpacks and stores rows across
       ``addInput()`` calls (returning the original row indices for all rows,
       null and non-null); ``flushBatch`` dispatches at most ``maxRows`` of the
       accumulated rows, oldest first, and stamps each response's ``rowId``
       with its index within the flushed batch; ``pendingBatchSize`` reports how
       many rows are waiting. Required only if the function batches.
   * - ``maxRowsPerFlush(desired)``
     - Optional. Return fewer than ``desired`` when the backend caps a single
       request — by serialized bytes, tokens, or a protocol maximum. Which of
       those it is stays inside the function; the framework only ever counts
       rows. Must return at least 1 so the drain always progresses; a row that
       alone exceeds the cap is failed in ``flushBatch()``. The default accepts
       whatever is asked for.
   * - ``admissionUnitsForBatch(numRows)``
     - Number of shared backend-admission slots needed for a flush. Native and
       asynchronous batch APIs normally return ``1``; a client-side fan-out
       returns ``numRows``. The value is positive and nondecreasing, and one row
       requires exactly one unit.
   * - ``buildOutput(responses, pool)``
     - Convert the collected ``RPCResponse`` objects into the result column
       vector (of type ``resultType()``).
   * - ``evaluateCongestion(responses)``
     - Classify a completed unit — see
       :ref:`Adaptive flow control <RPCFlowControl>`.

.. note::
   ``buildOutput`` must produce a vector of exactly ``resultType()``. It does
   **not** coerce to a type the caller declared elsewhere. When the caller
   needs a different type (e.g. ``ARRAY(DOUBLE)`` from an ``ARRAY(REAL)``
   result), a projection above the RPC node performs that conversion.

Responses and payloads
----------------------

``RPCResponse`` (``velox/common/rpc/RPCTypes.h``) carries the row id and exactly
one outcome: a function-owned ``RpcPayload`` on success, or an ``RpcError``
containing an ``RPCErrorKind`` and diagnostic message on failure. A
default-constructed response contains the defensive ``kUnset`` error, so
"neither payload nor error" is not representable. A transport that retries
internally may also report ``numOverloadedAttempts``, the number of earlier
attempts it counted as overloaded, such as rate-limited, timed-out or shed
attempts, and ``lastAttemptNanos``, the duration of its final attempt. The
operator counts the first and does not read the second.

``RpcPayload`` is a move-only, type-erased value whose object representation is
stored inline in the response, avoiding a wrapper allocation. The framework
moves it from the function's dispatch to the function's ``buildOutput`` and
never inspects it. Payload objects must fit the 32-byte inline storage, be
nothrow move-constructible, and may implement ``int64_t retainedBytes() const
noexcept``. The method returns a non-negative estimate of uniquely owned memory
retained outside the inline storage so the execution framework can charge it to
the query's memory pool. A payload that stores all data inline reports zero by
default. Object representations larger than 32 bytes use a handle.

Each function defines its own payload type and casts back on the way out:

.. code-block:: c++

  struct TextPayload {
    std::string text;

    int64_t retainedBytes() const noexcept {
      return static_cast<int64_t>(text.capacity());
    }
  };

  // In buildOutput():
  result->set(i, StringView(responseAs<TextPayload>(responses[i]).text));

``responseAs<T>()`` always checks that a payload is present and has exactly the
type requested.

Keeping the payload out of the framework's vocabulary is what lets a function
hand back the representation it already has: an embedding function carries its
vector of floats directly rather than rendering it to text for a field nothing
in the framework reads. Payloads are plain C++ objects rather than Velox vectors
because they are built on transport threads, while Velox allocation must happen
on the driver thread — ``buildOutput`` is where the crossing happens.

Registration
------------

Register the function with the ``VELOX_REGISTER_RPC_FUNCTION`` macro
(``velox/expression/rpc/AsyncRPCFunctionRegistry.h``):

.. code-block:: c++

  #include "velox/exec/rpc/tests/DemoRPCFunction.h"
  #include "velox/expression/rpc/AsyncRPCFunctionRegistry.h"

  using namespace facebook::velox::exec::rpc;

  VELOX_REGISTER_RPC_FUNCTION(demo_rpc, DemoAsyncRPCFunction);

The first argument is the SQL-visible function name; the second is the
``AsyncRPCFunction`` subclass. The macro registers a factory that the
``RPCOperator`` uses to instantiate the function.

You must also register the plan-node translator once at startup:

.. code-block:: c++

  facebook::velox::exec::rpc::registerRPCPlanNodeTranslator();

.. _RPCDispatchPath:

Execution mode and dispatch path
--------------------------------

Three things are easy to confuse, so they have separate names:

* **Requested mode** — ``PER_ROW``, ``BATCH``, or ``AUTOMATIC`` as requested by
  the caller. Planning resolves ``AUTOMATIC`` to a concrete execution mode; the
  OSS default selects ``PER_ROW``.
* **Execution mode** (``RPCStreamingMode``, on the :ref:`RPCNode <RPCNode>` as
  ``streamingMode``) — the concrete mode selected during planning:
  ``kPerRow`` or ``kBatch``. This is what crosses to the worker, and it is what
  ``initialize()`` receives as ``instruction``.
* **Dispatch path** (``RpcDispatchPath``) — the function-internal description
  of what it will actually do about that instruction on the backend it resolved:

  * ``kPerRow`` — one call per row.
  * ``kNativeBatch`` — one call carrying many rows, answered on the same call.
  * ``kAsyncJob`` — a distinct submit / poll / fetch protocol. Not simply a
    faster batch: its round trip measures queue and execution time rather than
    backend load, which is why it is named separately.

The function makes the last step because it is the only party holding both
facts — the mode the query asked for and what its backend can do. A backend with
a per-row API serves ``kBatch`` through fan-out; a backend whose multi-row API
is an offline job serves it as ``kAsyncJob``. The function expresses the
consequences through ``maxRowsPerFlush()``, ``admissionUnitsForBatch()``, and
``evaluateCongestion()`` while the operator remains backend-agnostic.

``dispatchBatchSize`` on the node sets the flush granularity in ``kBatch`` mode.
``0`` means wait until input closes, then drain everything pending;
``maxRowsPerFlush()`` may split that backlog into smaller requests. The
``kPerRow`` path bypasses this setting. A function applies a private byte,
token, or protocol budget through ``maxRowsPerFlush()``, which converts that
budget into the number of pending rows accepted by the next flush.

The adaptive flow control described below governs how many requests are
outstanding independently of ``streamingMode`` and ``dispatchBatchSize``.

.. note::
   The user-facing spellings are deliberately unchanged: the SQL option is still
   ``streaming_mode`` and the session property is still ``rpc_streaming_mode``.
   Renaming them would break existing queries.

.. _RPCFlowControl:

Adaptive flow control
---------------------

The ``RPCOperator`` regulates how much work is outstanding to the backend with
two AIMD-style (additive-increase / multiplicative-decrease) adaptive
controllers. The per-driver window counts one row in ``kPerRow`` and one flushed
group in ``kBatch``. The shared limiter counts backend admission units: one per
row in ``kPerRow``, and ``admissionUnitsForBatch(numRows)`` in ``kBatch``. A
native or asynchronous batch normally costs one unit, while a fan-out normally
costs one unit per row.

* **Per-driver window** — ``CongestionController`` (held by ``RPCState``): a
  latency-gradient window over units in flight for a single driver. It shrinks
  multiplicatively on an overload verdict (``effective / 2``) and grows
  additively on healthy latency
  (``effective * gradient + stepCoef * sqrt(effective)``, where ``gradient`` is
  derived from the ratio of baseline to observed RTT). Tunables:
  ``rpc.congestion.*`` (see :doc:`/configs`).
* **Per-backend admission** — ``RPCRateLimiter``
  (``velox/exec/rpc/RPCRateLimiter.h``), one instance per admission key and
  policy, obtained from the process-scoped ``RPCRateLimiterRegistry`` and
  keyed by ``admissionKey()`` and the query's resolved policy:
  an adaptive limit shared across every driver hitting that backend under
  that policy — multiplicative decrease on overload, recovery that doubles
  every service horizon below one, and additive increase at or above one. Distinct admission keys adapt
  independently; queries whose functions return the same key, including
  ``""``, share one controller when they resolve to the same policy. The
  worker properties are ``rpc.ratelimiter.adaptive_enabled``,
  ``rpc.ratelimiter.min_limit``,
  ``rpc.ratelimiter.decrease_factor``, and
  ``rpc.ratelimiter.max_limit`` (see :doc:`/configs`).

  At limits of at least one, capacity bounds concurrent in-flight units. Below
  one, the limiter admits one unit at a time and spaces admission starts using
  the smoothed successful RPC duration. The class and configuration names
  retain the historical "rate limiter" terminology.

A query's policy is resolved from its session properties and its function's
stable bounds, and ``rpc.ratelimiter.hard_limit`` selects whose bounds win.
Minus one, the default, keeps the session's precedence: a positive
``rpc.ratelimiter.min_limit`` (default 50) replaces ``configuredAdaptiveFloor()``
and a positive ``rpc.ratelimiter.max_limit`` (default 200) replaces
``configuredCeiling()``. With ``rpc.ratelimiter.tighten_limit`` set to true,
``max_limit`` can only lower ``configuredCeiling()`` instead of replacing it:
the smaller of the two applies. Unless the session sets ``min_limit``, the floor
is then at most the ceiling times ``rpc.ratelimiter.decrease_factor``, so the
first overload can still lower the limit of a function that declares a ceiling
below the default floor. A floor the session sets stays as given.
``hard_limit`` of zero or more lets the function's bounds win, since session
properties apply to every function in the query while a function declares
bounds for its own backend, and ``max_limit`` no longer applies. A positive
value caps ``configuredCeiling()``, the smaller winning, and is the
ceiling when the function declares none. Zero adds no session ceiling: with no
function ceiling, the window starts at 200 and may grow to the 1,000,000 safety
ceiling. To use the function's bounds and keep a cap, set ``hard_limit`` to the
cap, such as 200. ``min_limit`` still applies when the function declares no
floor. Adaptive control defaults to enabled with a decrease factor of 0.5. The
first query to reach an admission key seals its shared limiter with its policy.
A later query whose resolved policy differs runs under a limiter for that
policy, so the limiters for one key can together admit the sum of their
ceilings. Each limiter lives until the worker restarts.

``CAPACITY_PROBING`` cuts and regrows differently only for rejections the
function names as a lack of serving capacity; its faster startup and larger
driver windows apply to every query that opts in. To name such rejections,
return a ``CapacityRetry``
whose ``cause`` is ``CapacityRetryCause::kCapacity`` when the backend is out of
serving capacity, or ``kQuota`` for a rate quota such as requests or tokens per
minute. The default, ``kUnknown``, is answered as a quota is, which is how
``WINDOW_AIMD`` answers every rejection.

With ``rpc.ratelimiter.hard_limit=0`` and no function ceiling,
``rpcRateLimiterHardLimit`` is 1,000,000 while the current and lifetime
low-water windows start at 200. A low-water value of 200 therefore does not
prove overload. With a decrease factor of 0.5, overloads from successive
admission epochs move the window from 200 to 100 to 50; completions admitted in
the same epoch coalesce after the first decrease. If the function floor permits
fractional pacing, successive overload epochs can move the window from 1 to 0.5
to 0.25. They stop at the probe floor, which keeps the gap between probes
within ``rpc.ratelimiter.max_probe_interval_ms`` (60 seconds by default) while
rejections return quickly. A probe that hangs until it times out holds the only
paced slot, so timeouts space probes at least one timeout apart. The floor is
also a minimum load of one probe per interval per worker; zero removes it.
Under ``CAPACITY_PROBING`` a capacity rejection can cut the window below one
call whatever ``rpc.ratelimiter.min_limit`` is, so this floor is what still
admits one call per interval while the backend rejects everything.
Healthy completions never shrink the window: after the first paced success it
doubles every service horizon back to 1, then additive growth resumes, clamped
at the hard limit. A non-overload failure stops that growth until the next
success, and an overload cuts the window as it stood when the rejected call was
admitted.

To see how this query paced, read three per-driver counters per plan node:
``rpcRateLimiterAttachedNanos``, ``rpcRateLimiterPacingNanos``, and
``rpcRateLimiterLimitMilliUnitSeconds``. Sum each across drivers and tasks, then
divide: pacing time over attached time is the share of attached time spent
pacing, and the window integral over attached seconds is the average committed
window in thousandths of a unit; recovery growth counts once the limiter commits
it to the window. Prestissimo publishes them as ``RPC.<planNodeId>.<name>``.

To see whether a query's session limits changed its function's bounds, compare
``rpcFunctionCeiling`` with ``rpcRateLimiterHardLimit``, and
``rpcFunctionFloorMilli`` with ``rpcRateLimiterFloorMilli``. The function's
stats appear only when it declares that bound. ``rpcRateLimiterFloorMilli`` is
the floor the limiter enforces, raised to the probe floor, and appears only
when the limiter adapts and that floor is below its ceiling. Floors are in
thousandths of an admission unit. Every driver reports the same values, so
compare the maximum per plan node; the sum grows with the number of drivers.

``evaluateCongestion()`` returns one of five verdicts. Canonical typed overload
backs off shared admission at completion time before its lease is released; the
driver later consumes the recorded marker to back off its local window without
applying the shared decrease twice. A ``kSuccess`` latency sample may
independently reduce the per-driver gradient window.

.. list-table::
   :widths: 22 58
   :align: left
   :header-rows: 1

   * - Signal
     - Meaning
   * - ``kSuccess``
     - The unit completed cleanly; feed its latency to the gradient window and
       let the limiter recover.
   * - ``kSuccessNoLatency``
     - The unit completed cleanly; let the limiter recover without feeding its
       latency to the gradient window. In BATCH mode, when
       ``rpc.congestion.async_growth_max_window`` is set, it also grows the
       driver window additively on completion count. The shared limiter still
       learns a service horizon for fractional admission pacing. With the
       default 0, overload may shrink the driver window, but clean completions
       do not grow it back.
   * - ``kOverloaded``
     - The backend shed load — rate limited, or timed out under pressure.
       Applies multiplicative decrease to both controllers.
   * - ``kNonOverloadError``
     - The unit failed without explicit evidence of overload. The driver
       window does not react because reducing concurrency would not address
       this signal. A paced window stops recovering until the next success.
   * - ``kNone``
     - Nothing for the driver window to evaluate. A completed BATCH flush in
       which a row succeeded still participates in shared accounting.

The distinction matters: a majority of rows failing on bad input is not a reason
to throttle against a healthy backend. For the same reason, a function on a
``kAsyncJob`` path reports ``kSuccessNoLatency`` for a successful batch, but
preserves typed ``kOverloaded`` and ``kNonOverloadError`` signals. Its successful
round trip includes queue and execution time, so feeding that latency to a
latency window would read a slow queue as an overloaded backend. The success
still recovers shared admission capacity.

Putting it together, for each unit the operator:

#. **Admits** it only when *both* the per-driver window and the per-backend
   limiter have headroom; otherwise it waits.
#. **Dispatches** it under a per-unit timeout.
#. **On completion**, classifies canonical typed overload, applies at most one
   shared decrease for the admission epoch, and releases the shared lease.
#. **On driver consumption**, obtains the function's aggregate verdict.
   ``kSuccess`` feeds round-trip time to the per-driver window and recovers
   shared admission; ``kSuccessNoLatency`` recovers shared admission without
   training the gradient, and, when ``rpc.congestion.async_growth_max_window``
   is set, grows the BATCH driver window additively on completion count. The
   shared limiter independently learns the observed service horizon for
   fractional pacing. A recorded canonical overload shrinks the driver window
   without repeating the shared decrease; a function-specific ``kOverloaded``
   verdict shrinks both controllers; the other verdicts leave the driver
   window unchanged. A completed BATCH flush in which at least one row
   succeeded reports its reserved units and observed duration to
   epoch-guarded shared accounting, as PER_ROW reports only rows that
   succeeded. After a
   canonical overload, a stale success may update the service horizon but
   cannot recover shared capacity.

Retries and error handling
--------------------------

Retry policy belongs to the function or transport; implementations may apply
bounded retry backoff. The ``RPCOperator`` independently enforces a per-unit
timeout and runs the flow control above. Terminal rate-limit and timeout
failures may become ``kOverloaded``; other backend and transport failures
normally become ``kNonOverloadError``. Framework failures are handled below. A
canonical typed overload or a function-specific ``kOverloaded`` verdict causes
admission backoff. This keeps request-level reliability separate from
cluster-level flow control. The overloaded attempts a transport reports are
only counted, in the ``rpcOverloadedAttempts`` and ``rpcSuccessesAfterOverload``
runtime stats, or ``rpcBatchOverloadedAttempts`` for a BATCH flush; they do not
feed flow control.

Classified row failures reach ``buildOutput()``, where the function applies its
configured policy by emitting null or error output, or by failing the query.

A framework failure is different: a wrong response count, a duplicate or
out-of-range batch position, or a response carrying ``kUnset`` or
``kInternalError`` violates the framework contract and fails the query. The
operator cannot safely recover a row-level result from these failures, so the
configured error policy does not apply.

See also
--------

* ``velox/docs/designs/async-rpc.md`` — the design: layering, the threading and
  allocation rule, the flush-boundary row-id protocol, and what the congestion
  signals mean.
* :ref:`RPCNode <RPCNode>` in :doc:`/develop/operators` — the plan node and its
  properties.
* ``velox/exec/rpc/RPCOperator.h`` — operator lifecycle and threading model.
* ``velox/exec/rpc/CongestionController.h`` and
  ``velox/exec/rpc/RPCRateLimiter.h`` — the adaptive flow-control controllers.
* ``velox/common/rpc/RPCTypes.h`` — the response envelope and inline,
  type-erased payload container.
* ``velox/expression/rpc/AsyncRPCFunction.h`` — the extension point itself.
* ``velox/exec/rpc/tests/DemoRPCFunction.h`` — a minimal worked example.
