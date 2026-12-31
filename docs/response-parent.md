# Continue a saved chat on a user-input-only Responses service

Ordinary CLI and `TurnRunner` chat send the full published conversation. If
your service rejects assistant input but retains exchanges, you can opt in to
`plaino.response_parent.prepare_parent_turn` for one new question. The previous
answer stays in local history; the service receives its ID instead of the
dialogue. This is not tool continuation, history trimming or automatic retry.

Use this only with the original trusted endpoint and account. Confirm that a
parent covers the **entire** prior input and answer, and that it does **not**
carry previous instructions forward. Neither a model name nor a matching GET
proves those service properties. The service must also report the actual POST's
`stream` flag as a boolean in its response. Only an explicit `"stream": false`
in the saved provider observation qualifies. This is a service prerequisite,
not a general Responses guarantee. The CLI's ordinary and `--stream` preview
proposals look alike. Without that echo, even a direct exchange cannot be
verified and preparation stops before GET. Do not patch a saved receipt.
Completion must be internally consistent in both the saved observation and its
current readback: `status` is `completed`, `error` is absent or null, and
`incomplete_details` is absent or null. Any non-null `incomplete_details`, even
`{}`, `false`, `0`, `""` or `[]`, contradicts completion. A contradictory saved
receipt raises `ValueError` before GET. A contradictory readback raises a
payload-free `ResponsesProtocolError` after the single GET. Neither rejection
changes the journal or current instructions, submits a follow-up, retries or
falls back to another request.

Keep the session serialized from selection through publication, including
across processes. The adapter has no lease.

## Reopen and ask

Suppose a direct, nonstreaming CLI call saved `Prior?` and `Old.` in session
`release` of `parent.sqlite`, using model `text` and instructions `Use 3.13`.
Supply that publication's turn ID and response ID (for example `r1`) from your
saved records. This Python function performs one inspection, then explicitly
runs the new turn:

```python
from plaino.providers import ProviderCapabilities, ResponsesProvider
from plaino.response_parent import prepare_parent_turn
from plaino.responses import ResponsesClient
from plaino.session import TurnRunner
from plaino.store import TurnStore


def follow_up(base_url, api_key, turn_id, response_id):
    client = ResponsesClient(base_url, api_key=api_key)
    provider = ResponsesProvider(
        client, inspect=client.retrieve,
        capabilities=ProviderCapabilities(
            message_roles={"user"}, instructions=True, outcome_inspection=True,
        ),
    )
    with TurnStore("parent.sqlite") as store:
        question = dict(session_id="release", user_input="Now?", model="text",
                        instructions="Use 3.14")
        adapter = prepare_parent_turn(
            store, provider, turn_id=turn_id, response_id=response_id,
            limit=8, max_effects=8, max_bytes=1_000_000, **question,
        )
        result = TurnRunner(adapter, store=store).run(**question)
        print(result.messages[-1]["content"])
```

Before `run`, you can examine `adapter.logical_request` and
`adapter.native_request` or stop without a submission. Each access returns a
detached copy. The logical input is `Prior?`, `Old.`, `Now?` with their original
roles. The native input is just the user message `Now?` with
`previous_response_id="r1"`, model `text` and instructions `Use 3.14`.
`instructions=None` omits the field; `""` sends an explicit empty string.
`ResponsesClient` adds `stream: false` on the wire.

## Checks and recovery

Preparation reads one fresh `TurnStore.recovery_page` without writing. Its
turn, effect and byte budgets must cover the page through the session tip.
In the default mode, `after_id` (default `0`) can start after a known earlier
row, but cannot select a stale upper bound. The latest turn must be a published
direct text request for the requested model, with one matching observed attempt,
one completed assistant message containing only output text, and a consistent
publication. Tools, prepared requests, streams and ambiguous receipts are not
eligible.

By default (`independent_session=False`), one `unobserved_page` must cover all
outstanding effect identities in the store within `max_effects` and `max_bytes`,
regardless of the cursor. Once the page is complete, only attempts in this
session block preparation.

Pass `independent_session=True` only if the host has established that this
tool-free question has no external dependencies. Keep the session serialized
through publication. A new session, journal or provider does not prove
independence. The flag accepts only a boolean and requires `after_id=0`.
The single fresh recovery page must cover the entire selected session through
its latest turn, with every effect observed. Preparation does not read other
sessions' pending identities. If the release exchange is the only turn and
fits in 16,384 bytes, use `limit=1, max_effects=1, max_bytes=16384`
with this flag even while a separate weather stream awaits reconciliation.
This neither resolves that stream nor authorizes tools or dependent work.

In both modes, one `message_page` must cover the session
from the beginning, within `max_bytes` and at most as many rows as the proposed
prefix has messages. The runner's `prepare_conversation_history` expands those
rows; the result must match the entire prefix. Budgets apply per read. If a
page cannot establish coverage, preparation stops before contacting the service.

After local and native capability checks, preparation calls `inspect_response`
once. A missing parent or differing ID, completion status or output stops there.
If the readback supplies `previous_response_id`, it must match the parent in the
saved provider observation literally, including its JSON type and identifier
case. An absent saved parent means `None` (JSON `null`). Changing or clearing a
saved non-null parent raises the same payload-free `ResponsesProtocolError`
before an adapter is returned. An omitted readback parent remains optional;
a matching non-null parent permits successive parent-based continuations.
The comparison is against the saved response's ancestry, not the new request's
selected response ID. It detects contradictory evidence, not authenticity or
complete server history: the original-endpoint/account prerequisites still apply.
The first `create` consumes the adapter even on a changed request or failure.
A shallow copy refers to the same single-use adapter.
It compares the runner's entire request, including history, before forwarding
anything. There is no second POST or full-history fallback.

`TurnRunner` retains the logical proposal and attempt, the unmodified provider
response and the new exchange. The native mapping lives only on the in-memory
adapter, not in provider evidence or the journal. A mapped request is not a
receipt. The runner records an attempt **before** `create`; even a local mismatch
can therefore leave an unresolved attempt. After a lost reply, inspect and
reconcile the unknown outcome before new work. Reopening does not retry it.
