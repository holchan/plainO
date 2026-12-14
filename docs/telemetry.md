# Turn telemetry

`plaino.telemetry.TurnTelemetry` collects content-free measurements for one
Responses turn. Create an instance immediately before submission, inject a
monotonic clock returning seconds, and deliver that turn's decoded event
mappings in receipt order. The collector makes no network calls and starts
no work. It uses only the standard library.

```python
import json
from plaino.telemetry import TurnTelemetry

# Deterministic example; use clock=time.monotonic in an application.
turn = TurnTelemetry(clock=iter([10.0, 10.25, 11.0, 12.0]).__next__)
turn.record({"type": "response.created"})
turn.record({"type": "response.output_text.delta", "delta": "Hello"})
turn.record({"type": "response.completed", "response": {"usage": {
    "input_tokens": 120, "output_tokens": 17,
    "input_tokens_details": {"cached_tokens": 80},
}}})
metrics = turn.snapshot()
assert metrics["time_to_first_event_seconds"] == 0.25
assert metrics["time_to_first_text_seconds"] == 1.0
assert metrics["total_latency_seconds"] == 2.0
assert metrics["status"] == "completed"
json.dumps(metrics, allow_nan=False)
```

## API and measurements

- `TurnTelemetry(*, clock, include_usage_details=False)` samples the required
  clock at construction. `include_usage_details` accepts only `bool` values;
  other values raise `TypeError` before clock sampling. There is no global
  collector, default clock, reset, or shared turn state.
- `record(event)` admits the required mapping reads and validates measurements,
  then samples receipt time and increments `event_count` and
  `event_counts`. Counts represent deliveries, including duplicates and events
  arriving after termination; they do not deduplicate by sequence number or ID.
- `finish(status)` explicitly records a local outcome when no provider terminal
  event is available, such as `finish("failed")` after a transport exception or
  `finish("cancelled")` after a local stop. It adds no synthetic event. Accepted
  statuses are `completed`, `failed`, `cancelled`, and `incomplete`.
- `snapshot()` returns a fresh JSON-compatible dictionary, including independent
  nested dictionaries. It neither samples the clock nor advances the turn.

`time_to_first_event_seconds` measures the first accepted event of any type.
`time_to_first_text_seconds` measures the first nonempty string delta in
`response.output_text.delta`. Empty deltas, reasoning, refusal text, tool
arguments and full `response.output_text.done` payloads do not qualify.
Times are relative to construction using local receipt time, never provider
timestamps. They remain `None` (JSON `null`) until observed. Zero is a valid
duration. `total_latency_seconds` remains `None` while `status` is `in_progress`
and freezes at the first terminal observation or explicit `finish`.

By default, the `usage` dictionary contains only `input_tokens`, `output_tokens` and
`cached_tokens`; the last comes from `response.usage.input_tokens_details.cached_tokens`.
Only the first terminal event's `response.usage` is read. Missing or null usage,
details, and individual counters remain independently unknown (`None`), including
after local finalization. Reported zero stays zero. Counters are nonnegative
integers, never estimates or sums of repeated cumulative events. Cached tokens
are an input subset reported by the provider, not additional input tokens.

Set `include_usage_details=True` to add `total_tokens` and `reasoning_tokens`
to every snapshot's `usage` dictionary:

```python
from plaino.telemetry import TurnTelemetry

turn = TurnTelemetry(clock=iter([0.0, 1.0]).__next__, include_usage_details=True)
turn.record({"type": "response.completed", "response": {"usage": {
    "input_tokens": 5, "output_tokens": 3, "total_tokens": 8,
    "output_tokens_details": {"reasoning_tokens": 2},
}}})
metrics = turn.snapshot()
assert metrics["usage"] == {
    "input_tokens": 5, "output_tokens": 3, "cached_tokens": None,
    "total_tokens": 8, "reasoning_tokens": 2,
}
```

These values come only from the first accepted terminal response's
`usage.total_tokens` and `usage.output_tokens_details.reasoning_tokens`.
Missing or null counters, usage or output details leave the corresponding
values `None`; reported zero remains zero. They remain unknown before a
provider terminal or after local finalization. Totals are never derived from
input/output counts, and reasoning tokens are never subtracted from output
tokens. These are provider reports, not estimates or live billing evidence.
No additional provider fields are retained. With the default option, these
two counters and `output_tokens_details` are neither read nor validated, and
the existing snapshot schema is preserved.

## Usage across model and tool rounds

Use `plaino.telemetry.summarize_usage(rounds, *, max_rounds)` to see how
many provider rounds reported each counter. Pass a tuple of `(round_id,
snapshot)` pairs, one per model request, including continuations after tool
calls. A tool invocation itself adds no model round. For a published durable
turn run with tools, use the model effect IDs from the recovered publication.

```python
from plaino.telemetry import summarize_usage

def published_usage(publication):
    rounds = tuple((item["effect_id"], item["telemetry"])
                   for item in publication["telemetry"]["rounds"])
    return summarize_usage(rounds, max_rounds=2)
```

The result has one entry each for `input_tokens`, `output_tokens`,
`cached_tokens`, `total_tokens` and `reasoning_tokens`. Each entry gives
`reported_subtotal` (sum of known values), `reporting_rounds` (including
reported zeros) and `total` (the sum only if every round reported the field).
For example, a cached count of zero followed by a missing count gives
`{"reported_subtotal": 0, "reporting_rounds": 1, "total": null}` in JSON.
With no reports, including an empty tuple, the subtotal and count are zero
and the total is `None`.

Missing or null usage and individual fields stay unknown. Include locally
interrupted rounds even when they have no usage. Completeness covers only
the rounds supplied. Default snapshots lack the two detailed counters.
Enable `include_usage_details=True` during collection to retain them when
reported. The summary never infers provider totals from components, changes
retained evidence or includes IDs, message text or arbitrary metadata.

Choose a positive integer `max_rounds` that includes the initial request.
The function rejects an oversized tuple before reading snapshots. Round IDs
must be unique nonblank strings compared exactly. Snapshots and any non-null
usage must be mappings. Reported counters must be nonnegative integers,
excluding booleans. A non-tuple collection raises `TypeError`. Invalid bounds,
pairs, identities, mappings or counters raise `ValueError`.

## Finalization and invalid inputs

`response.completed`, `response.failed`, `response.cancelled`, and
`response.incomplete` establish their corresponding status; a stream `error`
event establishes `failed`. Other events do not establish completion. Exhausting
an iterator is not success: the owner must explicitly finish an unterminated
turn according to its observed local outcome.

The first terminal observation wins, including local finalization. Later terminal
events cannot change status, usage or latency, even if they conflict or supply
previously missing usage. Repeated `finish` calls are no-ops. Late event deliveries
still count, but cannot establish a first event/text after local termination.
An incomplete response remains `incomplete` rather than claiming success.
Local cancellation describes a local stop; it does not prove remote cancellation,
undo tool effects, or establish a published user outcome.

Events must be mappings with a nonempty string `type`. Invalid counters or
malformed terminal usage containers raise `ValueError`. The clock must return
finite, nondecreasing seconds of exact type `int` or `float`, with finite elapsed
durations. Booleans, numeric subclasses and absolute samples that cannot convert
to a finite float are rejected. Invalid measurement inputs leave collector state
unchanged. Non-mapping events and non-callable clocks raise `TypeError`.
Clock implementation exceptions propagate as the original exception objects.
Error messages for rejected measurements do not interpolate event values.
After finalization, usage and delta contents are ignored, including malformed
late usage; only the event type is read for counting.

Clock result admission is synchronous: coroutine, generator, async-generator
and custom awaitable results are rejected with
`ValueError('clock must return finite monotonic seconds')`, with displayed
exception context suppressed. The clock is called once per requested sample;
its result is never awaited, iterated or scheduled. Newly returned native
coroutines and generators are synchronously closed before rejection, without
entering their fresh bodies. This prevents unawaited-coroutine diagnostics from
exposing caller-selected function names. Async generators receive no asynchronous
finalization. Custom awaitables remain caller-owned: the collector does not call
their `close` methods or run their code. No event loop or static callable
inspection is required; synchronous wrappers returning deferred values follow
the same admission rule.

If a synchronous wrapper already advanced a returned native coroutine or
generator, closing it can execute its finalizer. Exceptions from that disposal
are suppressed so rejection still raises the fixed `ValueError` without
displaying finalizer exception context. Wrapper effects and any finalizer effects
remain factual; the collector cannot roll them back. This disposal rule does not
sanitize exceptions raised directly by the clock callable, which still propagate
unchanged.

Clock order is checked against the original last admitted numeric sample,
before absolute float conversion can hide a backward step. Elapsed differences
are calculated before conversion to float seconds: integer clocks preserve small
increments even at large positive or negative origins. For example, construction
at `2**54` followed by samples at `2**54 + 1`, `2**54 + 3` and `2**54 + 5`
measures 1, 3 and 5 seconds. Mixed integer/float subtraction preserves the
represented numeric difference, so a float start at `float(2**54)` followed by
the integer `2**54 + 1` also measures one second. Float inputs retain only their
supplied binary precision; increments already rounded away by the caller cannot
be recovered. Units and the snapshot schema are unchanged.

A rejected clock sample changes no counters, latencies, status, usage or last
accepted clock boundary, and creates no terminal observation. Caller-owned clock
code has already run; its side effects and consumed samples are not rolled back.
The collector continues to own measurement validation, while the caller owns
clock selection and explicit local finalization. First-terminal ownership and
late-event counting remain as described above.

Before sampling the clock or changing collector state, `record` completes the
mapping lookups needed for that delivery: the event type, usage for an active
terminal event, and delta when it can establish first-text timing. Each required
field is read once. Unrelated fields are not copied, traversed or retained.
If a required lookup raises, the original exception propagates unchanged. The
entire previous snapshot and last accepted clock boundary remain unchanged,
and no clock sample is consumed. A lookup that calls `snapshot()` observes the
preceding complete state. The caller can subsequently record another event or
finish locally; the rejected delivery contributes no count or timing observation.

In the opt-in mode, `total_tokens` and `reasoning_tokens` must also be
nonnegative integers excluding booleans, or `None`. `output_tokens_details`
must be a mapping or `None`. Invalid counters or containers raise `ValueError`
before sampling the clock or changing counters, status, latency or usage.
The caller can then deliver a valid terminal event or explicitly finish the
turn locally.

## Content and ownership boundaries

The collector never stores event dictionaries, text, tool arguments/results,
response IDs, error messages, credentials, or arbitrary metadata. `event_counts`
uses a fixed allowlist of common Responses lifecycle, output item/content part,
text, annotation, refusal, function argument and reasoning summary event names.
All other event names share the `other` bucket: unknown names cannot leak content
through metric keys or create unbounded distinct counters. Unknown events still
contribute to first-event timing and total delivery count.
Opting into usage details preserves this content-free contract: snapshots
contain only the allowlisted counters, and diagnostics never echo payload
values or arbitrary usage field names.

The caller owns event-to-turn routing, serialized access, transport exception
handling and snapshot persistence. A collector represents one turn/request;
create another for a retry or another request in a tool continuation. There is
no automatic provider adapter registration, thread synchronization, persistence,
pricing calculation, wall-clock timestamp, request identity or request dispatch.
Mapping and clock implementations are caller-owned code: their own side effects
are outside collector rollback. Recursive mutation of the same collector from
a mapping lookup or clock callback is unsupported; callers serialize access.
Dictionary, `MappingProxyType`, `UserDict` and custom `Mapping` fixtures are
verified here. A real `StreamingTurn` composed with an injected closeable
dictionary stream also checks large-clock timings, raw evidence, assistant
output and single construction/cleanup. Deferred initial clock results fail
before stream construction. Later rejected samples retain only earlier admitted
evidence, report `telemetry_failure`, and release the owned stream once; a valid
subsequent clock sample permits local failure timing. Repeated result access
does not sample time or construct another stream. Live provider behavior, billing,
network transport and remote cancellation require separate evidence.

From the repository root with the source directory on `PYTHONPATH`, run:

```text
python -m pytest tests/test_telemetry.py -q -o pythonpath=src
python -m pytest tests/test_streaming_turn.py -q -o pythonpath=src
```
