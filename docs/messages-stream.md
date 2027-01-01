# Continue saved chat on a Messages text stream

`plaino.messages_stream.MessagesTextStream` is an opt-in Python client for
`StreamingTurn` and `DurableStreamingTurnRunner`. It does not change CLI defaults.
For example, given an existing ordinary CLI session `chat` in `messages.sqlite`
and a host-supplied `native` client:

```python
from plaino.messages_stream import MessagesTextStream
from plaino.providers import ProviderCapabilities
from plaino.store import TurnStore
from plaino.streaming_store import DurableStreamingTurnRunner

capabilities = ProviderCapabilities(message_roles={"user", "assistant"}, streaming=True,
                                    instructions=True, usage=True)
adapter = MessagesTextStream(native, max_tokens=512, capabilities=capabilities)
adapter.require(ProviderCapabilities(streaming=True, instructions=True,
                                     message_roles={"user", "assistant"}))

def preview(output):
    if output.event.kind == "assistant" and not output.event.complete:
        print(output.event.text, end="", flush=True)

with TurnStore("messages.sqlite") as store:
    result = DurableStreamingTurnRunner(adapter, store).run(
        "chat", "And now?", model="host-model", instructions="Use Python 3.14",
        on_output=preview)
    published = result.publication["messages"][-1]["content"]
```

The runner supplies published history once. For selected evidence, instead pass
`prepared_context` and its current `authority` to `run`. Build `recent` from
`prepare_conversation_history(store.messages("chat"))` when preparing that
context: the runner uses the prepared request **instead of** appending history.
Instructions go to `system` once; each user/assistant string or `input_text`
part becomes a native text block. Evidence envelopes stay literal user text,
including quoted roles. The journal keeps the canonical request and provenance.

## Injecting the byte boundary

Implement synchronous `native.stream(native_request)` returning an iterable of
decoded JSON objects. The host selects and authorizes the endpoint, handles
credentials, timeouts, HTTP status, content type, byte limits and connection
cleanup. Inside a generator, after one POST to `/v1/messages`, for example:

```python
from plaino.streaming import iter_sse

def decode(response):
    with response:
        chunks = iter(lambda: response.read1(65536), b"")
        yield from iter_sse(chunks, max_stream_bytes=8 * 1024 * 1024)
```

Use `yield from decode(response)` inside the client's connection scope. SSE
`data` objects must include `type`; event names alone are not used. Construction,
`require`, `validate_request(payload, streaming=True)` and obtaining the adapter
iterator do not send. First pull opens one native stream. Close a partially
consumed iterator; the adapter closes the reader and any distinct iterable
with a synchronous `close`. Local cancellation does not stop remote work.

`max_tokens` is a required positive integer. Defaults bound both request forms
with `request_limits=SnapshotLimits()` (8 MiB), each decoded event with
`event_limits=SnapshotLimits(max_bytes=1048576)`, all native events including
pings with `max_events=10000`, and combined UTF-8 text with
`max_text_bytes=4194304`. Snapshot limits charge escaped JSON, not wire bytes.
Runner and storage budgets still apply independently. Declare `capabilities`
for the endpoint explicitly; streaming is required. Roles, instructions and
usage support may be narrower than the example.
Tools, parent IDs, non-text parts and system/developer messages are unsupported.

## Completion and recovery

Before `message_start`, only bare `{"type":"ping"}` heartbeats are allowed.
They emit nothing and supply no identity or usage. Pass them through to the
adapter: each consumes one `max_events` slot and must fit `event_limits`.
If heartbeats exhaust the allowance, the adapter fails without pulling another
event. EOF before the start also fails. Neither case publishes an answer.

One `message_start` identifies the reply and emits `response.created`.
Contiguous, zero-based
`content_block_start` (text), `content_block_delta` (text_delta) and
`content_block_stop` events assemble one assistant message. Nonempty initial
text and deltas are previews. Interleaved `ping` is inert. Only `message_delta`
with `end_turn` followed by `message_stop` completes the reply. `max_tokens`
produces `response.incomplete`, not a published answer. Reported model, ID and
token counters are not inferred from request settings; final cumulative output
usage replaces the starting count. The adapter neither polls nor retries.

A token limit can arrive before the first text block. An identified
`message_start` with `content=[]`, a consistent `message_delta` with
`stop_reason="max_tokens"`, and `message_stop` produce exactly `response.created`
then `response.incomplete`. The terminal has `output=[]` and
`incomplete_details.reason="max_output_tokens"`; there is no synthetic assistant
message or text. Native ID, reported model, actual usage (including zero output
tokens), and the terminal delta/stop remain evidence. All three native events
count against the event allowance. Owners close synchronously before the
terminal is emitted; failed cleanup does not announce an incomplete terminal.

This exception does not accept a textless `end_turn`, an open block, a foreign
identity, a contradictory stop reason, an exhausted event allowance, or a limit
delta without `message_stop`. Those cases remain unconfirmed, not known stops.

On malformed input, disconnect or missing stop, do not resend. Inspect the
journal with `python -m plaino.cli --state messages.sqlite --durable-stream
--state-status`. A `needs_reconciliation` turn blocks a successor until the
outcome is independently established and reconciled. Preview text is not history.

### Explicitly acknowledge a retained token-limit stop

In durable CLI chat, even a known textless incomplete terminal exits nonzero
with `No automatic retry`. The original model attempt and publication fence
remain unknown alongside the observed diagnostic; the stopped question and
answer are not published. Close and reopen the journal for inspection:

```sh
python -m plaino.cli --state messages.sqlite --session-id chat --durable-stream --state-status
```

After inspecting the retained terminal, an authorized operator can explicitly
acknowledge it using the existing [CLI reconciliation contract](cli.md#governed-durable-streaming).
Use the original turn and two unknown effect IDs from inspection, and the exact
native response ID from the observed diagnostic. Export with `--export-transcript`
to inspect its original terminal evidence. For example, `readback.json`:

```json
{
  "session_id": "chat",
  "turn_id": "TURN_ID_FROM_INSPECTION",
  "effect_ids": ["MODEL_EFFECT_ID", "PUBLICATION_EFFECT_ID"],
  "provider": {"status": "incomplete", "response_id": "NATIVE_RESPONSE_ID", "readback_id": "DIAGNOSTIC_EFFECT_ID"},
  "publication": {"status": "not_published"},
  "authority": {"actor": "local-operator", "decision": "allow_new_turn"}
}
```

```sh
python -m plaino.cli --state messages.sqlite --session-id chat --reconcile-turn TURN_ID_FROM_INSPECTION --reconciliation readback.json
```

Reconciliation checks the matching retained incomplete terminal, settles the
same unknown IDs, and neither sends nor publishes anything. A different response
ID or an unconfirmed stop cannot use this receipt. Only a deliberately new
prompt continues the chat, with current governing rules and published history;
it does not replay the cutoff question or native request. An explicitly separate
conversation can proceed while the original remains unresolved. Receipts are
operator attestations, not authenticated provider lookups or remote cancellation.

`tests/test_messages_stream.py` exercises an installed wheel, real CLI, loopback
HTTP and SQLite, including a server waiting for preview before releasing the
remaining frames. Textless-cutoff cases reopen installed CLI processes, inspect
SQLite independently, reject mismatched receipts, acknowledge confirmed stops,
and continue through Responses under replaced governing rules and a pinned
literal quotation. Unconfirmed stops fence only their dependent conversation.
Replies are scripted; this does not verify live credentials,
service compatibility, model behavior or remote cancellation.
