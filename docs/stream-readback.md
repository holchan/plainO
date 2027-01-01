# Inspect saved model responses

## Check a queued prepared direct response

A prepared `TurnRunner` queue receipt is observed, not published: it still fences
governed chat. Supply exact local IDs from `TurnStore.recovery_page`, not a previous
answer or streamed attempt. Each helper reads one bounded page, never searches.

```python
from plaino.store import TurnStore
from plaino.stream_readback import inspect_prepared_response, prepare_direct_reconciliation

bounds = dict(limit=10, max_effects=100, max_bytes=1_000_000, after_id=0, upper_id=None)
with TurnStore("turns.sqlite", read_only=True) as store:
    receipt = inspect_prepared_response(
        store, provider, session_id=session_id, turn_id=turn_id, effect_id=effect_id, **bounds,
    )
print(receipt.response_id, receipt.local_status, receipt.observation["status"])

# After operator review, in a fresh serialized host:
with TurnStore("turns.sqlite", read_only=True) as store:
    draft = prepare_direct_reconciliation(
        store, receipt, readback_id="operator-lookup-7", actor="local-operator",
        decision="allow_new_turn", **bounds,
    )
```

Configure `client` and `provider` as in the inspection example below, using
`inspect=lambda identity: client.retrieve(identity, include_failed_response=True)`
to retain failures. Neither helper writes, polls, publishes or resumes. One lookup
follows validation of the unpublished single request, binding, provenance/ranges,
layout and empty pending receipt. Tools, parents, extra effects/markers, foreign
links and overflow fail before lookup; selected cross-scope evidence remains valid.
Message/reasoning content/statuses, response links, unique item IDs and standard
usage are rechecked offline. Opaque metadata is evidence; `auto`/`none` tool choices
are compatible. Calls, forced choices and unfinished terminal content are rejected.
Running partial text stays inspectable but never permits a draft. Only `completed`,
structured `failed` or `cancelled` support text-free drafts (64 KiB maximum, no
unknown effects) after a fresh row fingerprint check. Apply reviewed evidence
explicitly through `TurnRunner(client, store=store).reconcile(session_id, turn_id,
draft)` with a writable store. The original remains unpublished; drafting again
fails. Deliberate CLI reentry reloads current rules and published history only.
Serialize all session work, review and reconciliation: no spanning lease exists;
never apply stale drafts. Trust provider/endpoint/account/operator/time externally.
Correlation authenticates none and proves neither quiescence nor exactly-once effects.

## Find local attempts by response ID

If you have a provider response ID but not the local effect ID, start with a
read-only search. No client, credential or provider selection is needed.

```python
from plaino.store import TurnStore
from plaino.stream_readback import locate_interrupted_streams

with TurnStore(".state/locator.sqlite", read_only=True) as store:
    query = dict(session_id="chat", response_id="resp_trace",
                 limit=1, max_effects=20, max_bytes=100_000)
    page = locate_interrupted_streams(store, **query)
    while True:
        for match in page.matches:
            print(match.turn_id, match.effect_id, match.call_id)
        for effect_id in page.unidentifiable_effect_ids:
            print("Unidentifiable:", effect_id)
        if page.exhausted:
            break
        page = locate_interrupted_streams(store, **query, after_id=page.next_after_id,
                                          upper_id=page.upper_id)
```

Each call returns a `StreamLocatorPage` for **one** [recovery page](store.md).
`limit` counts turns, not matches. `max_effects` and `max_bytes` bound all
complete records on that page, including unrelated evidence. Even an empty page
of matches has `after_id`, `upper_id`, `next_after_id` and `exhausted`. For more
pages, keep the upper bound and pass the next cursor as above. New turns are
excluded, but existing effects can settle between reads.

`matches` holds every matching `StreamLocator` in turn and effect insertion order.
These detached values contain only `session_id`, `turn_id`, model `effect_id` and
`call_id`, `evidence_effect_id`, `evidence_call_id` and `response_id`. Only an
unknown streamed model request on an unpublished stream proposal qualifies.
The literal ID must be in its own recorded diagnostic, not a parent request,
raw event or settled round. IDs can collide; the host must decide which attempt
to inspect, not assume the first match is unique.

Check `unidentifiable_effect_ids` on **each** page: a missing diagnostic or
absent/null response ID leaves the attempt unknown, not evidence that no work
ran. Invalid IDs, conflicting or ambiguous links, unrecorded diagnostics and
page budget violations raise `ValueError` without partial results. Discovery
does not look up, settle or replay anything. For a separate authorized inspection,
pass the chosen match's session, turn and model effect IDs with the same budgets
and that page's **input** `after_id` and `upper_id`.

## Inspect one selected attempt

Use `plaino.stream_readback.inspect_stream_attempt` when a streamed turn stopped
without a durable model result. Select the **unknown model effect**, not the
publication, tool call, or an earlier successful model round. For example, after
a tool runs, `previous_response_id` identifies the earlier response, not the
interrupted continuation. The lookup uses only the response ID retained in the
separate diagnostic for the selected effect.

The host chooses the provider. Use the original trusted endpoint, account and
project with permission to retrieve that response. The store does not authenticate
that binding. Never derive the destination or credentials from saved content.
Serialize inspection with execution and reconciliation for this session, including
across processes. A page is a local snapshot, not a lease through the network call.

```python
from plaino.providers import ProviderCapabilities, ResponsesProvider
from plaino.responses import ResponsesClient
from plaino.store import TurnStore
from plaino.stream_readback import inspect_stream_attempt


def inspect_saved(path, client: ResponsesClient, session_id, turn_id, effect_id, *,
                  after_id=0, upper_id=None):
    provider = ResponsesProvider(
        client, capabilities=ProviderCapabilities(outcome_inspection=True),
        inspect=client.retrieve,
    )
    with TurnStore(path, read_only=True) as store:
        return inspect_stream_attempt(
            store, provider, session_id=session_id, turn_id=turn_id, effect_id=effect_id,
            limit=10, max_effects=100, max_bytes=8_000_000,
            after_id=after_id, upper_id=upper_id,
        )
```

Pass a configured `ResponsesClient(base_url, api_key=key, timeout=10)` and IDs
from the interrupted run or a [recovery page](store.md). Supply that page's
**input** `after_id` and its `upper_id` to revisit the same window. The helper
reads one page only. An absent turn, wrong effect, ambiguous or unrecorded
`stream_evidence`, unusable `response_id`, or exceeded budget raises `ValueError`
before lookup. It never widens the window or searches another session.

An alternative adapter must declare `ProviderCapabilities(outcome_inspection=True)`
and provide `inspect_response(response_id)` returning a matching response dict.
Unsupported inspection raises `UnsupportedCapability`. The Responses example sends
one encoded GET; a mismatched reply raises `ResponsesProtocolError`. Transport and
provider errors propagate without retry.

`StreamReadback` pairs session, turn, model effect and call IDs with the evidence
effect and call IDs, `response_id`, `local_status` and the full remote `observation`.
For example, `receipt.observation["status"]` can be `in_progress` or `completed`
while `receipt.local_status` remains `unknown`. Neither causes polling, tool replay,
publication or reconciliation. The [durable runner](streaming-store.md) still
blocks a successor until separate, explicit reconciliation. Keep replies private.

## Prepare explicit terminal reconciliation

For a dropped CLI stream, review the trusted lookup first. Only `completed`,
`failed` and `cancelled` are terminal for this handoff. A matching `completed`
lookup that also reports a cutoff (for example, `max_output_tokens`) remains
inspectable, but cannot yield a usable draft. `prepare_stream_reconciliation`
checks the receipt again and raises a payload-free `ValueError` unless
`incomplete_details` is absent or null on a completion. Any non-null value,
including `{}`, `[]`, `false`, `0` or `""`, contradicts completion. Neither effect
is settled; keep the original receipt and resolve the conflict before continuing
that session. It is not reclassified as `incomplete`.

If you decide to allow a new turn based on a consistent lookup, supply your
name and a nonblank reference to the lookup. Preparation
reads one fresh recovery page. It checks the session, turn, model and diagnostic
effect and call IDs, recorded diagnostic link and remote response ID. It requires
an unpublished `plaino.streaming.proposal/1` with exactly one unknown streamed
model, its unknown publication and one recorded diagnostic. You can inspect a
later tool round, but that lookup alone cannot account for the other effects.
The Python host helper below requires an independent tool receipt as well.

For example, given `receipt` from `inspect_saved` for `turns.sqlite`, reuse the
same page bounds. The detached draft lists unknown IDs in store order and omits
remote text. Preparation checks the CLI's 65,536-byte limit using this compact
UTF-8 encoding (no trailing newline):

```python
import json
from pathlib import Path
from plaino.store import TurnStore
from plaino.stream_readback import prepare_stream_reconciliation

with TurnStore("turns.sqlite", read_only=True) as store:
    draft = prepare_stream_reconciliation(
        store, receipt, readback_id="lookup-73", actor="local-operator",
        decision="allow_new_turn", limit=10, max_effects=100, max_bytes=8_000_000,
        after_id=after_id, upper_id=upper_id,
    )
encoded = json.dumps(draft, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
Path("reconciliation.json").write_bytes(encoded)
print(draft["session_id"], draft["turn_id"])
```

Preparation does not contact the provider, write the store or grant execution.
Review the file. To apply it explicitly, substitute the printed IDs:

```console
python -m plaino.cli --state turns.sqlite --session-id SESSION_ID --reconcile-turn TURN_ID --reconciliation reconciliation.json
```

Serialize these steps with all session work. Only the CLI records reconciliation;
look for `reconciled` before deliberately sending a new prompt. Nothing replays
the old prompt or publishes the preview. If the window, budget or identities no
longer match, inspect current state with `--state-status --durable-stream` and
the same state and session flags. Do not reuse a stale draft.

`actor`, `readback_id`, provider identity/status, and `allow_new_turn` are caller
attestations. Preparation can correlate local durable records with the supplied
observation but cannot authenticate the provider, endpoint, account, operator,
lookup process, or readback time. Use a trusted configured provider and preserve
the lookup provenance outside this text-free draft. Do not interpret the draft or
the CLI's accepted caller statement as proof of remote quiescence or exactly-once
execution.

## Prepare an interrupted tool continuation for a Python host

`prepare_tool_continuation_reconciliation` handles exactly five ordered effects:
one completed initial stream proposing one completed declared function, its pending
publication, one successful correlated dispatch, one unknown follow-up and its
recorded diagnostic. It checks the original request, literal arguments, dispatch
result, exact continuation input and `previous_response_id` together. Extras,
unaccounted tools, competing attempts and changed outcomes remain fenced.

After reopening, use `inspect_stream_attempt` to GET only the interrupted response.
Independently verify the tool effect at its destination and retain an identified
receipt outside the journal. Neither a successful handler nor the provider lookup
substitutes for that independent observation. For example, after checking the
append bytes, while serializing **all** work on this session:

```python
from plaino.stream_readback import prepare_tool_continuation_reconciliation

with TurnStore("turns.sqlite", read_only=True) as store:
    draft = prepare_tool_continuation_reconciliation(
        store, receipt, tool_effect_id=tool_effect_id, tool_call_id=tool_call_id,
        tool_readback_id="verified-file-receipt-42", tool_outcome="confirmed",
        readback_id="provider-lookup-73", actor="local-operator", decision="allow_new_turn",
        limit=1, max_effects=5, max_bytes=100_000,
    )
```

This reads one fresh bounded recovery page, without lookup, dispatch or mutation.
The detached compact UTF-8 JSON is at most 64 KiB: session/turn, ordered unknown
IDs, both model references, tool and diagnostic references, both external receipt
references, terminal status, nonpublication and operator decision. It contains no
arguments, bodies or previews. The terminal lookup must agree with raw-prefix
positions, IDs, item/content kinds and ownership, not necessarily earlier wording.
An empty cancelled lookup is valid. Explicit nested/top-level call IDs are checked
even on extension events; omitted index/type can inherit only from the same item.
The explicit completed initial function is mandatory. Unrelated telemetry stays opaque.
Supported content-part declarations also establish message kinds. Initial progress
snapshots may preview arguments; completed declarations must match the dispatch
exactly. Terminal reasoning may omit its status, but summary/content must use
supported text parts with string payloads and no explicitly unfinished statuses.

Review the JSON. Under the same caller serialization, prepare it again from fresh
state and compare it before explicitly calling `runner.reconcile(session_id,
turn_id, draft)`. Reopen and send only a deliberate new question with current rules.
The old turn remains unpublished and its original partial evidence is unchanged.
These are caller attestations, not authenticated receipts, a session lease, remote
quiescence or exactly-once proof. Leave unsupported turns fenced; never replay to
discover what happened. Queued-direct, single-stream CLI and tool-continuation
helpers reject crossed receipt shapes. The CLI still rejects tool continuations.
This draft is for the Python runner, whose `reconcile` trusts caller evidence;
it does not authenticate these receipts or perform this helper's chain checks.

From a checkout with pytest, exercise a scripted two-round loopback provider
and a real SQLite reopen (no live credentials):

```console
python -B -m pytest -q -s -o pythonpath=src tests/test_stream_readback.py::test_inspect_interrupted_second_round
python -B -m pytest -q -s -W error -o pythonpath=src tests/test_stream_readback.py::test_reconcile_interrupted_tool_continuation_from_readbacks tests/test_stream_readback.py::test_tool_continuation_draft_rejects_unaccounted_effects
python -B -m pytest -q -s -W error -o pythonpath=src tests/test_stream_readback.py::test_terminal_inspection_to_explicit_cli_reconciliation
python -B -W error -m pytest -q -s -p no:cacheprovider -o pythonpath=src tests/test_stream_readback.py::test_installed_cutoff_lookup_cannot_draft_stream_completion
```

The last check uses an isolated wheel and scripted loopback HTTP, not a live
model. It retains `.state/atdd-cutoff-readback.sqlite`: the earlier `3.13` answer
stays published, the interrupted chat stays unresolved, and an independent
rule-only question receives `3.14` under the corrected project rule. That request
uses no tools, lost answer or shared effect; a new session ID alone would not
establish independence. The run captures three POSTs and one GET.
