# Streamed turn composition

`plaino.streaming_turn.StreamingTurn` owns one explicit `ResponsesClient.stream`
iterator. It routes each provider dictionary, in arrival order, through the
existing `ResponsesEventAdapter` and `TurnTelemetry` boundaries. The result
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

`result.status` is `completed` only for an accepted `response.completed` event,
and `incomplete` only for an accepted `response.incomplete` event. A stream that
reaches EOF without either terminal is `partial`; transport, provider,
cancellation, malformed-event, and budget failures are `failed` or
`cancelled`. `terminal_status` remains `None` for those local outcomes and for
provider `failed`/`cancelled`/`error` events. The composition never infers
completion from a delta, `[DONE]`, EOF, usage, or a tool proposal.

Every accepted input is copied into `raw_evidence`. The adapter's output values
retain `SourceRef` locators such as `events/3/response/output/0/content/0` and
preserve tool proposals, unknown metadata, usage, and terminal evidence without
dispatching them. Output text is a preview until the provider's completed
terminal snapshot marks assistant content complete; deltas are not accumulated
into a synthetic answer.

`StreamingTurnLimits` bounds admitted input events, serialized raw evidence,
derived output events and selected output characters. Adapter structure budgets
also bound each event's depth, node count and serialized size. Limits reject
the next occurrence instead of truncating it. `TurnTelemetry` reports only
provider-reported token counters and monotonic local timings; no token estimate
or provider timestamp is invented. The returned telemetry is JSON-compatible
and contains no event contents or credentials.

The provider iterator is closed on normal terminal completion, partial EOF,
transport/provider/parser failure, cancellation, budget rejection, and explicit
`turn.close()`. Closing before the first iteration does not start a retry or
external effect. `run()` defaults to returning a failed result with a
content-free `error` category; pass `raise_errors=True` when the caller also
wants the original exception re-raised after cleanup. The partial detached
result remains available as `turn.result`.

This boundary is deliberately synchronous and standard-library-only. It does
not dispatch tools, publish effects, persist evidence, reconnect, or retry.
Callers that need a different continuation create a new turn and reconcile any
ambiguous provider outcome before submitting it.

Run the focused checks with:

```text
python -m pytest tests/test_streaming_turn.py tests/test_streaming.py \
    tests/test_event_output.py tests/test_telemetry.py -q -o pythonpath=src
```
