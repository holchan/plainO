# Prepare governing conversation context

`plaino.conversation_context.prepare_conversation_context` prepares a detached
Responses request for a session governed by an explicitly chosen project
authority revision. Inspect the payload and its local provenance before deciding
whether to submit it. Preparation does not call a provider, dispatch a tool,
adopt a proposal, reconcile an effect, save a message or extract memory.

The caller supplies an immutable `Authority`, recent conversation passages,
explicitly selected optional evidence and any required unresolved-effect facts.
Use `GoverningStore.load` to obtain a durable authority snapshot and
`select_records` to resolve exact evidence revisions and ranges. Neither store
is opened by preparation. Ordinary chat also works with an empty `Authority`
and just the current input; no store or workflow is required.

## Example

Run this example from a writable directory with plainO installed or `src` on
the Python import path. Adoption below represents an earlier explicit user
action, separate from request preparation. The temporary database is reopened
before preparing for a different session.

```python
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from plaino.authority import propose
from plaino.context import Record, Source, select
from plaino.context_budget import OptionalEvidence
from plaino.context_selection import RecordSelection, select_records
from plaino.conversation_context import (
    ConversationBinding, prepare_conversation_context,
)
from plaino.governing_state import GoverningStore

def whole(record):
    return select(record, start=0, end=len(record.text))

rule = Record(Source("catalogue", "storage-rule", "r2", "user"),
              "Keep drafts private.")
decision = Record(Source("catalogue", "approval", "r1", "user"),
                  "Adopt the private storage rule.")
archive = Record(Source("old-chat", "suggestion", "saved-1", "assistant"),
                 "Publish drafts.")
question = Record(Source("chat-2", "draft", "edit-3", "user"),
                  "Where do drafts go?")
unknown = Record(Source("chat-2", "publish/42", "attempt-3", "tool"),
                 "Publishing outcome unknown; reconcile before retry.")

with TemporaryDirectory(dir=".") as directory:
    path = Path(directory) / "governing.sqlite"
    store = GoverningStore(path)
    original = store.load("catalogue")
    store.record_proposal("storage-r2", propose(original, "storage", whole(rule)),
                          original_record=rule)
    store.adopt("catalogue", "storage-r2", expected_revision=0,
                decision=whole(decision), current_record=rule)

    snapshot = GoverningStore(path).load("catalogue")
    evidence = select_records((archive,), (
        RecordSelection("old-chat", "suggestion", "saved-1", 0, 15),
    ))
    prepared = prepare_conversation_context(
        ConversationBinding("catalogue", "chat-2", 1),
        authority=snapshot, current_input=whole(question),
        selected=(OptionalEvidence(evidence[0]),),
        required_effects=(whole(unknown),),
        model="example-model", max_items=5, max_bytes=300,
        max_request_bytes=4000,
    )

    assert prepared.request.payload["instructions"] == "Keep drafts private."
    assert prepared.origins == (
        "governing", "selected", "required_effect", "current_input",
    )
    assert prepared.request.provenance[0].source == rule.source
    assert json.loads(prepared.request.payload["input"][0]["content"][0]["text"])["text"] == "Publish drafts."
    assert prepared.plan.omitted == ()
    assert store.load("catalogue").revision == 1
```

## Trace a reviewed prompt character

Call the bound preparation, rather than the single-scope request tracer, when
project rules govern a different session:

```python
hit = prepared.trace_position(
    authority=snapshot, model="example-model", request_path=("instructions",),
    position=0, max_items=5, max_request_bytes=4000,
)
if hit is not None:
    print(prepared.origins[hit.item_index], hit.source, hit.original_offset)
```

Positions are Python code-point indices in the decoded payload string, not byte
indices in the outer HTTP JSON. For input text use
`("input", message_index, "content", 0, "text")`. Each character of an evidence
JSON escape maps to the same original character. `RequestCharacter` retains the
original source (including scope, role and full revision pin), occurrence index,
kind and absolute source offset. Identical text in different groups or repeated
selections stays distinct. Instruction separators and evidence framing/metadata
return `None`; invalid paths/positions raise `ValueError`.

Before returning any hit, lookup checks the binding, exact current instructions,
origin groups, final user input, complete payload and every provenance coordinate
against the supplied snapshot and limits. Alteration elsewhere also rejects the
lookup. Only instruction sources are temporarily projected to the session for
the existing request tracer; the standalone tracer's scope rule is unchanged.
Lookup does no I/O and neither authenticates caller-supplied history nor grants
permission to submit. Reload/revalidate current authority separately before
sending, and prepare/review again if it has changed. Tracing an old snapshot with
its old authority is inspection, not proof that the rules are still current.

## Scope, order and provenance

`ConversationBinding(project_scope, session_scope, authority_revision)` is an
explicit application of all current rules from that project snapshot to that
session. Its revision must be a nonnegative integer and exactly match the
supplied `Authority.revision`; its project must match `Authority.scope`.
Mismatch raises before reading conversation or optional evidence iterators.
There is no text similarity, rule discovery, implied adoption or hierarchical
scope matching. Superseded, revoked and unaccepted proposals never become
instructions through selection. Explicitly selected foreign rules and quoted
historical approvals stay evidence even when their origin role is `user`.

The payload and local plan preserve these groups in order:

1. Current governing instructions, in `Authority.instructions` order.
2. Admitted optional evidence, in caller order after priority-based admission.
3. All explicitly required effect facts, in caller order, as evidence.
4. Recent conversation, in caller order, with original user/assistant roles.
5. The current user input, last.

`recent` contains `Passage` values from exactly the bound session and must be
supplied chronologically. `current_input` is a separate session-local `Passage`
whose origin role must be `user`. They are required, never truncated or silently
deduplicated. The caller chooses the recent window and keeps the unsent current
input separate from saved history. Preparation does not inspect other sessions.
Preparation acquires each `required_effects` and `recent` iterator once, only
when its group is reached, and closes that acquired iterator if it has `close()`.
It releases each reader on exhaustion or rejection before returning or raising;
rejected inputs are not drained. A separate iterable owner is never closed.
If required effects fail, recent conversation is not opened; if required admission
fails, optional evidence is not opened. Invalid configuration opens no readers.
Keep unsent input and original authority separately so rejection can be corrected
and retried with fresh readers.

Reader cleanup must complete synchronously. A cleanup failure rejects preparation;
if processing also failed, the exact processing exception remains primary and the
cleanup error is its cause. Cleanup returning an awaitable, generator or async
generator is rejected with `TypeError`, without running its deferred body or
retrying cleanup. Fresh native coroutine and generator results are closed
synchronously; arbitrary awaitables and async generators cannot be disposed of
synchronously by this API.

To use `TurnStore.messages(session_id)`, explicitly adapt the chosen rows to
`Record`/`Passage` values with stable message identities and revisions. Assistant
rows contain serialized response JSON: select the desired original text rather
than treating that entire response as a new governing instruction.

`selected` uses existing `OptionalEvidence` values, including priorities; use
`select_records` and `RecordSelection` first when selecting from originals.
Missing or stale selections fail there, without substituting another revision.
Only this explicitly selected optional evidence can originate in arbitrary scopes.
`required_effects` must originate in the bound project or session. The caller
obtains these facts from current recovery evidence, for example
`TurnStore.recover(session_id)` and its associated attempt/observation events,
and supplies exact passages with meaningful source revisions. Preparation neither
discovers missing effects nor establishes their outcome or authorizes a retry.

`PreparedConversationContext` returns:

- `binding`: the exact project, session and authority revision used.
- `request`: the existing `PreparedContextRequest`, containing a mutable detached
  wire `payload` and immutable `RequestProvenance` entries.
- `plan`: the existing `ContextPlan`, with original passages, accounting and
  inspectable `OmittedEvidence` reasons.
- `origins`: one label per plan item and request provenance occurrence:
  `governing`, `selected`, `required_effect`, `recent` or `current_input`.

Original source scopes, keys, revisions, roles and half-open Python character
ranges remain intact. Request provenance identifies the corresponding payload
path and character range. Duplicate selections remain separate occurrences.
Only current rules enter `instructions`; evidence uses the existing JSON text
envelope in user input messages. Origin labels and authority metadata are local
and do not enter the provider payload.

The explicit project/session binding uses temporary session-scoped copies for
the existing single-scope preparation APIs. Returned plan items and provenance
retain original identities. Accordingly, the returned plan describes the bound
composition; it can contain project instructions and session messages. Use the
already prepared `request`, rather than passing that mixed-scope plan into an
unbound `assemble` or `prepare_context_request` call. Mutating the wire payload
does not change the plan, provenance, originals or authority. Provenance refers
to the payload at preparation time; reprepare after changing inputs.

## Choosing recent exchanges

A host can limit what it submits without trimming the journal or changing CLI
defaults. With 128 two-message exchanges, one rule and a new question need 258
items, more than the terminal's 256. First call `runner.recover(session_id)` and
check for unresolved work. Reload the bound project's current authority and use
`authority.verify_instruction_basis` to check the saved instruction passages at
their recorded revision. Do not use those old instructions as today's rules.
Given a `binding` at the current revision, an open journal and a new
`current_input` passage, keep the last exchange like this:

```python
from plaino.session import prepare_conversation_history
from plaino.conversation_context import prepare_conversation_context, select_recent_exchanges

history = prepare_conversation_history(journal.messages(binding.session_scope))
window = select_recent_exchanges(
    history, session_scope=binding.session_scope, max_exchanges=1,
    max_messages=8, max_bytes=64_000,
)
print(window.omitted_exchanges, window.omitted_messages)
prepared = prepare_conversation_context(
    binding, authority=authority, recent=window.recent,
    current_input=current_input, model="example-model",
    max_items=256, max_bytes=1_000_000, max_request_bytes=2_000_000,
)
```

`prepare_conversation_history` validates and expands published receipts. The
selector checks the entire resulting list of plain `role`/`content` records,
including omitted entries. Each user starts an exchange, even after another
user; all assistant parts up to the next user stay with it. An assistant cannot
start history. Empty text and Unicode are preserved. The frozen `RecentExchanges`
result holds a `recent` tuple of full passages and prefix counts. In this
example 127 exchanges (254 messages) are omitted; the retained sources are
`message-254` and `message-255` at revision `published` in the session scope.
Indices count expanded messages from zero, not turns or database rows.

All three limits are required nonnegative integers. Zero exchanges selects
nothing; a count larger than the history selects everything. If the chosen
suffix exceeds `max_messages` or `max_bytes` (summed UTF-8 content only),
selection fails instead of dropping parts. The selector does not copy omitted
bodies or reduce the cost of reading the journal. Current rules, required
effects, selected evidence and new input stay separate. All `recent` passages
are required during preparation, which still applies overall context and wire
limits. To submit, pass `prepared_context=prepared` and `authority=authority`
to `DurableStreamingTurnRunner.run` with the same session, prompt and model.
Even an empty window cannot bypass the runner's recovery and reconciliation checks.

## Budgets and currentness

`max_items` and `max_bytes` go to `plan_context`. Bytes count strict UTF-8 passage
text, including required effect facts. Applicable governing instructions,
required effect facts, recent conversation and current input must fit together
before optional evidence is examined. Internally, effect facts use the planner's
required-message reservation with temporary session-local user-role copies of
the exact final evidence envelope strings. Their original scopes and roles remain
inside those envelopes. The fixed envelope text overhead is excluded from passage
byte accounting, and tokenizer callbacks receive the original concatenated passage
text in its original order; effect facts never
become governing instructions or ordinary conversation messages in the result.

Optional evidence may be omitted whole for `byte_limit`, `item_limit` or
`token_limit`, or `request_byte_limit` when its complete wire representation does
not fit, visible in `plan.omitted` with its exact original passage and
priority. `max_candidates` bounds the optional scan independently; its default
uses `max_items`, as in `plan_context`. Required input and candidate overflow
raise without returning a partial result.

Optional `max_tokens` requires a caller-supplied `tokenizer`. The existing
planner measures concatenated passage text in final order; this is not a count
of provider framing or actual billed usage. `max_request_bytes` independently
bounds the entire compact UTF-8 request JSON through `prepare_context_request`.
Before opening `selected`, preparation validates the complete required request,
including instruction separators, original effect evidence envelopes, recent
messages and current input. The existing planner's wire admission then measures
the same envelope layout against both request capacity and input safety limits. Evidence
envelopes, provenance labels and JSON escaping therefore count when considering
each optional quote. A quote that does not fit is omitted whole, and lower-priority
quotes are still considered; admitted quotes retain caller order. Item, text-byte
and token limits retain their existing precedence before the wire limit. Tokenizer
inputs contain raw passage text, without instruction separators or envelopes.

Required wire overflow raises before optional iteration, even with a zero-byte
allowance. Invalid provenance, malformed inputs and request safety-limit failures
remain errors; only optional complete-request capacity overflow is an omission.
Invalid planner limits or tokenizer configuration reject before required-effect
or recent-message iterators are consumed.
For example, with empty authority, model `m` and current user text `Q`, the compact
required payload occupies 102 UTF-8 bytes. A 102-byte allowance retains that exact
request and records an optional archive quote as `request_byte_limit`.

The revision check validates the supplied snapshot against the explicit binding,
not against a database secretly reread during preparation. Load current authority
at the caller's consumption boundary. Later adoption, supersession or revocation
does not mutate a previously prepared request. Load and bind the new snapshot
for the next preparation, and revalidate material current conditions before an
actual effect. A prepared request is neither submission nor effect authorization.

## Verification

From the repository root in the configured Python dependency environment:

```text
python -B -m pytest tests/test_conversation_context.py tests/test_context_budget.py tests/test_context_request.py -q -o pythonpath=src
```

Tests use public APIs, literal expected payloads, exact source ranges and real
SQLite reopen/readback for governing state, conversation and unknown effects.
They exercise required-state overflow, optional omissions, scope isolation,
detachment, request framing and direct chat. Retained generators with real temporary
file readers check immediate required-reader release on rejection and success;
instrumented readers check acquisition, pull counts and cleanup failure handling.
They do not call a real model or
claim model competence, remote effect settlement or whole-product integration.

The suite also builds a wheel offline, installs it without dependencies into a
fresh temporary virtual environment and launches that environment's Python with
`-I` outside the checkout. It runs the example above and checks the complete
payload and original provenance against literal expected values. A failed build,
installation or interpreter launch fails the test; it has no source-import
fallback. This checks installed preparation independently of source-path tests.
It does not replace the configured whole-product verification gate.
