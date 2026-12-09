# Turn telemetry

`plaino.telemetry.TurnTelemetry` collects content-free measurements for one
Responses turn. Create an instance immediately before submission, inject a
monotonic clock returning seconds, and deliver that turn's decoded event
dictionaries in receipt order. The collector makes no network calls and starts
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

- `TurnTelemetry(*, clock)` samples the required clock at construction. There is
  no global collector, default clock, reset, or shared turn state.
- `record(event)` samples receipt time and increments `event_count` and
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

The `usage` dictionary contains `input_tokens`, `output_tokens` and
`cached_tokens`; the last comes from `response.usage.input_tokens_details.cached_tokens`.
Only the first terminal event's `response.usage` is read. Missing or null usage,
details, and individual counters remain independently unknown (`None`), including
after local finalization. Reported zero stays zero. Counters are nonnegative
integers, never estimates or sums of repeated cumulative events. Cached tokens
are an input subset reported by the provider, not additional input tokens.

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
finite, nondecreasing integer or float seconds with finite elapsed durations;
booleans are rejected. Invalid measurement inputs leave collector state
unchanged. Non-mapping events and non-callable clocks raise `TypeError`.
Clock exceptions propagate. Error messages do not interpolate event values.
After finalization, terminal usage is ignored, including malformed late usage.

## Content and ownership boundaries

The collector never stores event dictionaries, text, tool arguments/results,
response IDs, error messages, credentials, or arbitrary metadata. `event_counts`
uses a fixed allowlist of common Responses lifecycle, output item/content part,
text, annotation, refusal, function argument and reasoning summary event names.
All other event names share the `other` bucket: unknown names cannot leak content
through metric keys or create unbounded distinct counters. Unknown events still
contribute to first-event timing and total delivery count.

The caller owns event-to-turn routing, serialized access, transport exception
handling and snapshot persistence. A collector represents one turn/request;
create another for a retry or another request in a tool continuation. There is
no automatic provider adapter registration, thread synchronization, persistence,
pricing calculation, wall-clock timestamp, request identity or request dispatch.
Only dictionary fixtures are verified here; live provider behavior, billing,
transport integration and remote cancellation require separate evidence.

From the repository root with the source directory on `PYTHONPATH`, run:

```text
python -m pytest tests/test_telemetry.py -q
```
