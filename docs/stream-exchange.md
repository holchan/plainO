# Share one completed streamed read

`plaino.stream_exchange.published_stream_exchange` selects one published streamed
function exchange as four existing immutable `plaino.messages.Message` values:
question, function call, correlated tool output and final assistant answer.
Unlike the direct-only `published_tool_exchange`, it verifies the stream journal's
publication fence and both rounds of terminal evidence. It performs no I/O and
does not require a store or client instance.

The host first checks unresolved work with `TurnStore.unobserved_page`, obtains
a complete bounded `TurnStore.recovery_page` row, and closes the store. Do not
share while related work is unresolved. Select exact session, turn and call IDs;
the row must be detached ordinary `plaino.streaming.proposal/1` evidence without
prepared context, with exactly four distinct observed effects in this order:
initial model, publication fence linked to that model, function, final model.

```python
from plaino.messages import Message, TextPart, to_responses_input
from plaino.stream_exchange import published_stream_exchange

history = published_stream_exchange(
    row, session_id="versions", turn_id=selected_turn, call_id="read-7",
    max_messages=4, max_bytes=4096,
)
question = Message("user", (TextPart("Which revision and version were recorded?"),))
request = {
    "model": "fresh", "instructions": "Use the recorded evidence only.",
    "input": to_responses_input((*history, question), max_messages=5, max_bytes=8192),
}
answer = endpoint.create(request)
```

Here `endpoint` is an explicitly selected `ResponsesProvider` for the new JSON
submission; constructing or selecting history does not send that request.

Selection is not authorization to share: the host must authorize sending the
selected question, arguments, result and answer to the chosen endpoint. Local
session/turn/effect/role references locate originals; they are neither authority
nor remote prompt content. Historical instructions, tool definitions, response
parents and previews are not transferred. Supply current instructions explicitly.
The literal argument and result strings retain the original revision and range;
selection never rereads a file or repeats dispatch, even if the live file changed.

Conflicting copies, wrong identities, missing publication, unknown or reconciled
effects, incomplete terminals, extra effects and over-budget selections fail
closed; no prefix is returned. Both terminal responses must have no error or
non-null `incomplete_details`, even if their status says `completed` and all
retained copies agree. Limits use the existing compact UTF-8 Responses
input accounting and message pairing. This is a consistency verifier, not journal
authentication; it cannot detect a coherently forged row or authorize recovery.
Elapsed times are checked for shape/order, not independently remeasured.

Run `python -B -W error -m pytest -q -s tests/test_stream_exchange.py` from the
checkout. Installed-wheel tests record two loopback SSE requests and one pinned
read, restart after changing `version.txt`, then send one fresh JSON request. A
separate interrupted run preserves the original read and fences sharing/direct
reentry without replay or settlement. Closed journals remain at
`.state/atdd-stream-transfer.sqlite` and `.state/atdd-stream-withheld.sqlite`.
These scripted endpoints prove protocol and persistence behavior, not live-model
understanding or provider conformance. Ordinary text history and the direct
selector are unchanged; this API is not archival import or live continuation.
