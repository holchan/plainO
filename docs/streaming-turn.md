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

The provider iterator is closed on normal terminal completion, partial EOF,
transport/provider/parser failure, cancellation, budget rejection, and explicit
`turn.close()`. Closing before the first iteration does not start a retry or
external effect. `run()` defaults to returning a failed result with a
content-free `error` category; pass `raise_errors=True` when the caller also
wants the original exception re-raised after cleanup. The partial detached
result remains available as `turn.result`. Process-control exceptions such as
`KeyboardInterrupt` always propagate after cleanup and recording the local
result. Repeated `run()` or `close()` returns the recorded result without another
submission or close attempt.

`cleanup_error="stream_close_failure"` records a failed close attempt separately
from the primary `error`. Cleanup failure makes an otherwise completed turn
`failed`, while preserving validated terminal evidence and provider telemetry.
A clock failure is visible as `telemetry_failure`; unavailable measurements stay
unknown rather than being invented. Telemetry snapshots and the `metrics` and
`usage` accessors are detached from the collector.

Call `run()` and `close()` serially. While `run()` owns iteration, use the
`cancellation` option: a token with `checkpoint()`, an event with `is_set()`, or
a predicate returning true. Checks occur before each pull and after delivery.
They cannot interrupt a blocking socket read; configure the client's timeout
for that boundary. Local cancellation does not establish remote quiescence.

This boundary is deliberately synchronous and standard-library-only. It does
not dispatch tools, publish effects, persist evidence, reconnect, or retry.
Callers that need a different continuation create a new turn and reconcile any
ambiguous provider outcome before submitting it.

Run the focused checks with:

```text
python -m pytest tests/test_streaming_turn.py tests/test_event_output.py tests/test_formatting.py -q -o pythonpath=src
python -m pytest tests/test_streaming_turn.py tests/test_responses.py -q -o pythonpath=src
python -m pytest tests/test_streaming_turn.py tests/test_streaming.py tests/test_event_output.py tests/test_telemetry.py -q -o pythonpath=src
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
