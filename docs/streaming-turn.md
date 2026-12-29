# Streamed turn composition

`plaino.streaming_turn.StreamingTurn` owns one explicit `ResponsesClient.stream`
stream and the event iterator acquired from it. It routes each provider dictionary,
in arrival order, through the existing `ResponsesEventAdapter` and `TurnTelemetry`
boundaries. The result
keeps detached raw event dictionaries beside source-linked `OutputEvent` values
and a content-free telemetry snapshot.

```python
from plaino.streaming_turn import StreamingTurn

turn = StreamingTurn(
    client,
    {"model": "YOUR_MODEL", "input": "Compare these labels."},
    response_id="resp_7",
)
result = turn.run()
print(result.status, result.telemetry["total_latency_seconds"])
```

A `response.completed` snapshot with non-null `incomplete_details` is rejected,
including empty objects, false, zero, empty strings and arrays. Missing and null
remain compatible; `response.incomplete` keeps its existing semantics. Rejection
returns `status="failed"`, `error="malformed_event"`, `terminal_status=None`.
Only the admitted prefix contributes raw evidence, callbacks, usage and event
counts; the rejected terminal cannot deliver completed output. An earlier
`response.created` retains its exact provider ID, and acquired readers are
released synchronously once.

When composed with `DurableStreamingTurnRunner`, this refusal leaves the model
and publication attempts unresolved, with the admitted prefix retained separately.
No tool dispatch, grant consumption, continuation or chat publication follows.
After reopen, `--state-status --durable-stream` reports `needs_reconciliation`
without changing rows or settling effects. Each stream-evidence effect reports
its admitted provider `response_id` alongside the unchanged local effect IDs;
the field is absent when no provider identity was admitted. Inspection neither
infers an identity from rejected events nor opens a provider request.
New work remains fenced before provider I/O until the existing explicit
reconciliation path is satisfied; inspection is not reconciliation.
The CLI reports `No automatic retry.` and does not print completed output from
the rejected terminal. Any earlier streamed previews remain partial, not a
published answer. Earlier publications remain readable.
Installed loopback checks cover these boundaries and absent/null controls, not
live-provider compatibility or model competence.

Construction also admits caller-supplied `response_id`, `origin` and `turn`
before sampling the clock or calling `client.stream`. Labels must be nonempty
strings of at most 512 code points and contain only Unicode scalar values;
`response_id` and `turn` may instead be `None`, while `origin` is required.
Lone high or low surrogates and adjacent Python high/low surrogate code units
raise `ValueError("<field> must contain only Unicode scalar values")`, with
`<field>` identifying the argument. Diagnostics omit caller labels and request
contents and suppress any active caller exception from the formatted exception
chain, including type and length failures. No stream is constructed, event pulled,
stream closed or result returned on rejection. Supplementary characters,
combining sequences and literal backslash-u text survive exactly; labels are never combined, normalized or
replaced. This constructor boundary applies even when immediate `close()` would
bypass event adaptation. For admitted labels, immediate close records a
`cancelled` result with the original response ID and empty raw/output evidence;
repeated `close()` or `run()` returns that same result.

Construction admits the complete caller request before calling `client.stream`.
Dictionary keys must be strings at every depth, including unknown extension
fields, tool schemas and dictionaries inside lists or tuples. Nonstring keys
are rejected before the JSON snapshot round trip can coerce names or collapse
members such as `1` and `"1"`. Lone surrogates in strings or keys, cycles,
nonfinite numbers and unsupported values are also rejected. These failures raise
`ValueError("payload must contain finite, UTF-8 JSON values with string object keys")`
without constructing a stream, pulling an event, submitting a request or
claiming a turn result. The diagnostic omits request contents; no input is
filtered, repaired or changed. This is JSON admission, not provider schema
validation, and applies equally to custom injected clients.

Request JSON admission, constructor-label admission and per-event adapter
admission are separate checks. Valid constructor labels do not establish the
validity of later provider events; those are admitted during consumption.

Valid string names and values survive unchanged, including numeric-looking and
empty names, Unicode supplementary characters and literal backslash-u text.
Separate objects can reuse names, and shared acyclic containers are accepted.
Tuples retain their JSON-array conversion. The client receives a detached
payload captured during construction, so later edits to the caller's containers
or `turn.payload` cannot change that request. Each admitted turn constructs one
stream; provider iteration remains lazy.

`result.status` is `completed` only for an accepted `response.completed` event,
and `incomplete` only for an accepted `response.incomplete` event. Both require
a response ID, matching status, an output list, valid reported usage, and no
response error. Consumption stops at the first accepted terminal or provider
failure, without pulling a later event. A caller-supplied iterator that reaches
EOF without a terminal produces `partial`; the real `ResponsesClient` rejects
premature EOF or `[DONE]` as a protocol failure. Transport, provider,
malformed-event, and budget failures produce `failed`; a local cancellation
produces `cancelled`. `terminal_status` is set only by the accepted completed or
incomplete event. It can therefore retain that fact when subsequent cleanup
fails and the overall `status` is `failed`. The composition never infers
completion from a delta, `[DONE]`, EOF, usage, or a tool proposal.

Every accepted input is copied into `raw_evidence`. The adapter's output values
retain `SourceRef` locators such as `events/3/response/output/0/content/0` and
preserve tool proposals, unknown metadata, usage, and terminal evidence without
dispatching them. Output text is a preview until the provider's completed
terminal snapshot marks assistant content complete; deltas are not accumulated
into a synthetic answer.

## Require consecutive provider events

Use `NumberedStreamingTurnLimits` only when the endpoint promises an integer
`sequence_number` on **every** decoded event, starting at a known value for
each response and increasing by one. Ordinary `StreamingTurnLimits` keeps
arrival order without requiring numbers or continuity.

```python
from plaino.streaming_turn import NumberedStreamingTurnLimits, StreamingTurn

limits = NumberedStreamingTurnLimits(first_sequence=0, max_events=500)
result = StreamingTurn(client, payload, limits=limits).run()
```

`first_sequence` defaults to zero and must be a nonnegative integer, not a
boolean. Metadata, provider failures and terminal events each count once,
regardless of how many outputs they produce. A missing, invalid, repeated or
out-of-order number stops consumption with `status="failed"` and
`error="sequence_discontinuity"`. Only the accepted prefix contributes to
response identity, evidence, callbacks and event counts. The stream closes
without looking ahead, reordering, fetching missing events or retrying.
Consecutive numbers cannot detect a provider that omits content and renumbers
the rest, or establish completeness without a valid terminal response.

Pass the same `limits=limits` to `DurableStreamingTurnRunner` to record the
policy in the turn proposal and restart numbering on each tool continuation.
A gap before a terminal read proposal prevents dispatch and grant consumption.
A gap in the next response does not undo a completed read or restore its grant.
Inspect the session before submitting more work:

```console
python -m plaino.cli --state stream-gap.sqlite --session-id chat --state-status --durable-stream
```

`needs_reconciliation` means the interrupted model attempt and publication
remain unresolved. Inspect `runner.recover("chat")` for the `stream_evidence`
effect: its `tool_call["arguments"]` links the `observation` to the original
`model_effect_id`. Reconcile against independent outcome evidence before
continuing; neither the prefix nor a new prompt authorizes replay.

## Use SSE with the ordinary Python runner

Given a synchronous `stream(payload)` client and a `ToolRegistry` wired with
`observe=observations`, switch transports without changing tool ownership:

```python
from plaino.session import TurnRunner
from plaino.streaming_turn import StreamedResponsesClient

client = StreamedResponsesClient(stream_client)
runner = TurnRunner(client, tools, tool_observations=observations)
result = runner.run("versions", "Which version?", model="YOUR_MODEL",
                    instructions="Use only the approved read.", max_tool_rounds=1)
print(result.messages[-1]["content"])
```

Assembly sends nothing and rejects declared async callables, including marked
proxies and generator-based coroutines. Awaitable or async-generator streams and
readers are rejected before pulling events. Only unstarted native coroutines and
generator-coroutines are closed on rejection; deferred work stays caller-owned.
Ordinary synchronous generators work. Omit `stream` or pass `True`. Each
`create(payload)` opens one stream without fallback or retry. Only the detached
terminal survives clean closure: completed calls or assistant text/refusals,
never previews alone. [TurnRunner](session.md) owns dispatch and continuation;
it observes clean `incomplete` replies without dispatching or publishing.

`limits`, `on_output` and `cancellation` apply per stream. Cancellation is checked
before preparation and entry; pass the token to `run(cancel=token)` for tools too.
Cancellation, EOF without a terminal, callback, budget and close failures raise
`StreamingTurnError` with `result` when available, never `.response`. Interrupts propagate.

Events are ephemeral. Direct receipts live in memory unless a `TurnStore` journals
attempts, observations and publication. A lost continuation fences new work on
reopen (`needs_reconciliation`) without replay. For persistent stream events use
[DurableStreamingTurnRunner](streaming-store.md).

## Observe admitted output

Pass `on_output=callback` to `StreamingTurn` (or `compose_streamed_turn`) to
present output while the stream is consumed:

```python
def show_output(output):
    if output.event.text is not None:
        print(output.event.text, flush=True)

result = StreamingTurn(client, {"model": "YOUR_MODEL", "input": "Read the notes."},
                       on_output=show_output).run()
```

Omission and `None` preserve the default behavior. The callback receives each
newly admitted `OutputEvent` once, in adapter order, after the entire provider
event passes adapter, telemetry and composition budgets, before the next provider
pull. This includes metadata, previews and terminal content. Rejected events
produce no callbacks. Each delivered value is a deep copy with its exact origin,
turn, response/item identities and source/content locators. Mutating that copy,
including nested references, cannot change retained evidence. Later response
identity binding may update retained earlier outputs but never redelivers them;
an earlier callback can therefore carry the `response` placeholder.

Delivery is ephemeral presentation, not publication or a delivery journal.
Previews never become accumulated answers. Repeated `run()` or `close()` does
not replay callbacks. Callback runtime and any presentation retained by the
host are caller-owned; use a fast synchronous callback. A callback can request
cooperative cancellation through the supplied token to stop before another pull.
Closing the local stream does not establish remote cancellation or quiescence.

Before sampling the clock or accessing `client.stream`, construction rejects
noncallables and recognizable coroutine, generator and async-generator callback
definitions without invoking their bodies. A callback must finish synchronously;
ordinary return values are ignored. Awaitables, coroutines, generators and async
generators returned by an apparently synchronous callback are rejected without
awaiting, scheduling or iterating them. Unstarted native coroutines/generators
are closed without entering their bodies; started objects, custom awaitables and
async generators remain caller-owned.

A callback exception or deferred return stops delivery and consumption, closes
the provider stream once, and records `status="failed"` with the fixed,
payload-free `error="output_callback_failure"`. The whole admitted event remains
in evidence, including outputs not yet delivered; delivery is never retried.
An already admitted terminal and its telemetry retain their provider facts, but
the turn's failed status prevents successful completion. `raise_errors=True`
re-raises the original callback exception (or `TypeError("on_output must be
synchronous")` for a deferred return) after cleanup. Process-control exceptions
always propagate after cleanup. Arbitrary callback exceptions remain caller-owned
diagnostics and can contain sensitive text; the retained failure category does not.

Conflicting output-item identities are malformed events: an item cannot move
between output indices, another item cannot reuse its index, and an accepted
terminal snapshot cannot contain duplicate item IDs or contradict earlier
correlations. The whole conflicting event is rejected before admission. The
result has `status="failed"`, `error="malformed_event"` and
`terminal_status=None`, retaining only earlier admitted raw evidence, output and
provider telemetry. Earlier previews remain incomplete. The provider stream is
closed exactly once; repeated `run()` or `close()` returns that failed result
without another request. A later valid terminal cannot rescue the rejected turn.

An explicit `response_id` must match provider evidence. Otherwise the first
accepted event carrying an identity binds the turn. Earlier identity-free
outputs are rebound to that ID without changing their source locators or
counting their telemetry twice. If no identity arrives, `result.response_id`
remains `None`; output IDs use the adapter-local placeholder `response`, which
is not provider identity evidence. Rejected events cannot establish identity.

`StreamingTurnLimits` bounds admitted input events, serialized raw evidence,
derived output events and selected output characters. Adapter structure budgets
also bound each event's depth, node count and serialized size. Limits reject
the next occurrence instead of truncating it. Raw budgets count compact JSON
with ASCII escaping, including JSON punctuation and escaped Unicode. Output
character budgets count selected text code points; raw JSON has its separate
budget. Structure and size are checked before copying event evidence. A rejected
event adds neither raw evidence, output events nor telemetry. `TurnTelemetry` reports only
provider-reported token counters and monotonic local timings; no token estimate
or provider timestamp is invented. The returned telemetry is JSON-compatible
and contains no event contents or credentials.

`StreamingTurn(..., include_usage_details=False)` keeps the default three-field
usage shape: `input_tokens`, `output_tokens` and `cached_tokens`. Set
`include_usage_details=True` to ask the existing `TurnTelemetry` collector to
also expose provider-reported `total_tokens` and
`output_tokens_details.reasoning_tokens` as `reasoning_tokens`:

```python
from plaino.streaming_turn import compose_streamed_turn

result = compose_streamed_turn(
    client,
    {"model": "YOUR_MODEL", "input": "Compare these labels."},
    include_usage_details=True,
)
print(result.usage["total_tokens"], result.usage["reasoning_tokens"])
```

The same keyword works through `run_streaming_turn` and `stream_turn`. It must
be a `bool`; other values raise `TypeError` before clock sampling or stream
construction. This local option changes neither the provider request nor raw
evidence or assistant output. With it enabled, usage always has exactly five
counters. Missing or null values remain `None`, and reported zero remains zero.
Totals are never calculated from input/output counts, and reasoning counts are
never subtracted from output. These are provider reports, not billed usage or
token estimates. Availability depends on what the provider reports in an
accepted terminal event; no extra request is made to obtain it.

In opt-in mode, detailed counters must be nonnegative integers excluding booleans,
or `None`; `output_tokens_details` must be a mapping or `None`. Rejection returns
`status="failed"`, `error="telemetry_failure"` and no accepted terminal fact,
retaining exactly the previously admitted partial evidence and previews. The
stream is closed once without retry; a later explicit turn remains independent.
With the default option, these detailed fields are ignored even when malformed,
and usage keeps its original three-field shape. This option is exposed by this
composition API; durable-runner and CLI integration are outside this change.

The acquired event reader and provider stream are released on normal terminal
completion, partial EOF, transport/provider/parser failure, cancellation, budget
rejection, and explicit `turn.close()`. `run()` records `iter(stream)` exactly once. Cleanup calls the
reader's `close()` when available, then the distinct stream owner's `close()`;
a wrapper's close may release only wrapper resources. If the stream is its own
iterator, it is closed once. Iterators without a close method remain supported.
Both distinct releases are attempted even if the first raises or returns deferred
work. The first cleanup exception is retained unless a later process-control
exception must propagate. A primary iteration or observer exception remains the
exception re-raised with `raise_errors=True`; process-control exceptions always
propagate after both cleanup attempts and local result recording.
If iterator acquisition fails, only the already-owned stream is closed and the
acquisition exception remains primary. Closing before `run()` never acquires or
pulls a reader and closes only the stream. `run()` defaults to returning a failed
result with a content-free `error` category; pass `raise_errors=True` when the caller also
wants the original exception re-raised after cleanup. The partial detached
result remains available as `turn.result`. Process-control exceptions such as
`KeyboardInterrupt` always propagate after cleanup and recording the local
result. Repeated `run()` or `close()` returns the recorded result without another
submission or close attempt.

`cleanup_error="stream_close_failure"` records a failed close attempt separately
from the primary `error`. Cleanup failure makes an otherwise completed turn
`failed`, while preserving validated terminal evidence and provider telemetry.
Each distinct owned object's `close()` is invoked at most once and must finish
synchronously. A returned coroutine, generator, async generator or other
awaitable is a cleanup failure; nothing returned is awaited, scheduled or
iterated. Unstarted native coroutines and generators are disposed by synchronous
`close()` without entering their bodies. Started native resources, custom
awaitables and async generators remain caller-owned; their finalizers are not
executed by this boundary. Synchronous wrapper effects have already happened and
are neither rolled back nor retried.

Deferred cleanup sets both `error` and `cleanup_error` to
`"stream_close_failure"` when no primary failure exists. After an accepted
completed or incomplete terminal, `status` becomes `failed` while
`terminal_status`, raw evidence, output and provider telemetry retain the
accepted facts. Immediate `turn.close()` instead returns a failed result with
`terminal_status=None` and empty evidence, without pulling events. A primary
stream failure keeps its category and evidence, with cleanup recorded
independently. For cleanup-only deferred returns, `run(raise_errors=True)` raises
`TypeError("stream close must complete synchronously")` after recording the
result, without including payloads in the diagnostic. An existing primary stream
exception remains the exception re-raised. Explicit `close()` returns its failed
result for this error. Repeated calls return the same result without invoking
cleanup again.

A clock failure is visible as `telemetry_failure`; unavailable measurements stay
unknown rather than being invented. Telemetry snapshots and the `metrics` and
`usage` accessors are detached from the collector.

Call `run()` and `close()` serially. While `run()` owns iteration, use the
`cancellation` option: a token with `checkpoint()`, an event with `is_set()`, or
a predicate returning true. Checks occur before each pull and after delivery.
They cannot interrupt a blocking socket read; configure the client's timeout
for that boundary. Local cancellation does not establish remote quiescence.

Cancellation probes must be synchronous. Construction inspects the callable
implementations without invoking them, before sampling the clock or constructing
the provider stream. Recognizable coroutine, async-generator and generator
implementations raise exactly `TypeError("cancellation probes must be synchronous")`
with displayed exception context suppressed. This includes bound methods,
callable instances (including callable non-data descriptors) and nested
`functools.partial` values. Descriptor instances are checked through their
effective `__call__` implementation, including when a descriptor binds a
callable instance as a method's `__func__`, directly or inside partials.
Nested descriptor bindings are inspected with visited objects kept alive, so
temporary bound methods cannot be mistaken for cycles through identity reuse.
Special-method lookup binds the type-defined `__call__` descriptor to the probe
instance, including property-backed implementations. Class-access results and
instance attributes named `__call__` do not determine the effective invocation.
A partial subclass's effective `__call__` override takes precedence over its
wrapped function. When it inherits native partial invocation, admission inspects
the stored native target; a subclass property or attribute lookup named `func`
cannot replace that target. This also applies to nested partials.
Ordinary synchronous functions/methods, `threading.Event`, `CancellationToken`
and synchronous partial overrides are accepted. Static rejection produces no
stream, event pull, close attempt or result, even if the caller intended to close
immediately.

A callable `checkpoint()` takes precedence: its ordinary return is ignored,
and neither `is_set` nor the predicate is inspected or polled. Without a callable
checkpoint, `is_set()` is checked first; a truthy result cancels locally.
Otherwise a callable token is checked as a predicate. Both possible fallback
implementations must be synchronous, even when an event might return true.
Ordinary synchronous return values keep their existing truth-value semantics.

Static inspection cannot predict an arbitrary synchronous wrapper's return.
After every actual probe invocation, the turn rejects awaitable, coroutine,
generator and async-generator objects before ignoring checkpoint returns or
testing event/predicate truthiness. Unstarted native coroutines and generators
are closed synchronously without advancing their bodies. Already-started native
objects remain caller-owned: the turn does not close suspended or running
objects, resume their bodies, or execute their finalizers. The wrapper must
retain and eventually release those resources. Nothing is awaited or scheduled,
and async finalization is not executed by this boundary. Runtime rejection
records `status="failed"`, `error="invalid_cancellation"`,
`terminal_status=None` and failed local telemetry. Only earlier admitted raw/output
evidence and its measurements survive; any delivered but unadmitted event is
discarded, previews remain incomplete, and no terminal is fabricated. The owned
stream is released once. With `raise_errors=True`, the same fixed `TypeError`
is raised after cleanup and recording `turn.result`. A failed close is reported
independently as `cleanup_error="stream_close_failure"`. Repeated `run()` or
`close()` returns the recorded result without another probe or request.

Wrapper executions and caller-owned attribute lookups may already have ordinary
side effects; this boundary does not roll them back. Exceptions raised by caller
probes retain the existing error and process-control behavior, rather than being
reclassified as locally detected deferred returns.

This boundary is deliberately synchronous and standard-library-only. It does
not dispatch tools, publish effects, persist evidence, reconnect, or retry.
Callers that need a different continuation create a new turn and reconcile any
ambiguous provider outcome before submitting it.

Run the focused checks with:

```text
python -m pytest tests/test_streaming_turn.py tests/test_event_output.py tests/test_formatting.py -q -o pythonpath=src
python -m pytest tests/test_streaming_turn.py tests/test_responses.py -q -o pythonpath=src
python -m pytest tests/test_streaming_turn.py tests/test_streaming.py tests/test_event_output.py tests/test_telemetry.py -q -o pythonpath=src
python -m pytest tests/test_streaming_turn.py tests/test_cancellation.py tests/test_streaming.py tests/test_event_output.py -q -o pythonpath=src
python -B -m pytest tests/test_streaming_turn.py tests/test_telemetry.py -q -o pythonpath=src
python -m pytest tests/test_package.py -q -o pythonpath=src
```

Composition fixtures exercise the real client, SSE parser, event adapter and
telemetry with byte splits through UTF-8 characters and frame delimiters.
Eager client fixtures count stream constructions separately from event pulls;
constructor-label fixtures also count clock samples and closes, including the
path with no event adaptation, and strictly UTF-8 encode finite-JSON results.
Label rejection is also exercised while handling a payload-bearing caller error.
Rejected request and label fixtures inspect formatted exception chains and captured
output/logs for private markers. Loopback composition fixtures verify invalid
keys never reach the real client's stream method or produce a POST.
SSE identity-conflict fixtures verify earlier-evidence retention, absent terminal
completion and usage, one stream release, and one request after repeated access
to the failed result. Real loopback HTTP tests observe request cardinality and
peer socket release on
completion, parser/provider failure, cancellation and budget rejection. A wheel
is installed into a temporary target and exercised outside the checkout with
site packages disabled. These are offline provider simulations, not live
provider conformance or billing evidence.

A strongly retained file-backed reader regression checks the literal completed
answer, response identity and source locators, reader closure before return,
wrapper notification and immediate file reuse. Counted fixtures cover distinct
reader cleanup on EOF, malformed events, cancellation, observer/iteration
failures, acquisition failure and synchronous/deferred cleanup failures. These
fixtures establish local resource release, not remote quiescence.

Detailed-usage fixtures compare literal five-counter reports with unchanged
default telemetry, missing/zero values and independently reported totals.
Malformed opt-in reports retain the same prefix as a partial turn, while default
mode accepts those extra fields. Loopback HTTP/SSE checks retain exact provenance,
observe unchanged request bytes, and count one request and one stream cleanup on
completion and detailed-usage failure. The installed-wheel probe exercises the
opt-in helper through the public module outside the checkout.

Cancellation admission fixtures count clocks, eager stream construction, pulls
and closes separately, including immediate close and deferred partial/callable
forms and descriptor-bound callable implementations. Synchronous binding controls
retain complete terminal evidence. Runtime fixtures distinguish wrapper execution
from deferred body entry, retain exact earlier previews and telemetry, and guard
following event pulls.
They inspect formatted errors, output/logs and warnings after garbage collection.
Module setup first collects unreachable resources left by earlier test modules,
under pytest's warning policy, before each scenario captures its own
cleanup warnings.
Started generator/coroutine fixtures retain caller ownership and verify that
neither normal nor failing finalizers execute during rejection, including when
the provider stream's independent cleanup also fails.
A loopback HTTP composition supplies valid earlier evidence and a later terminal,
then observes one POST and peer socket release after a hidden deferred return,
using the real client, parser, adapter and telemetry. This establishes local
cleanup, not provider remote stop.
