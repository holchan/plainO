# Durable streamed turns

`plaino.streaming_store.DurableStreamingTurnRunner` optionally composes
`StreamingTurn` with the SQLite `TurnStore`. By default, `run` submits one explicit
streamed model request. Hosts can enable bounded synchronous tool continuation.
Construction and recovery do no network or tool work. The
ordinary `TurnRunner` and direct chat command retain their existing behavior;
this module does not add a CLI option or require durable storage for direct chat.

```python
from plaino.responses import ResponsesClient
from plaino.store import TurnStore
from plaino.streaming_store import DurableStreamingTurnRunner

client = ResponsesClient("https://provider.example/v1", api_key="YOUR_API_KEY")
with TurnStore("conversation.sqlite") as store:
    store.create_session("chat")  # once, when creating this session
    runner = DurableStreamingTurnRunner(client, store)
    result = runner.run("chat", "Compare these labels.", model="YOUR_MODEL",
                        instructions="Compare the supplied label text only.")
    for message in result.publication["messages"]:
        if message["role"] == "assistant":
            print(message["content"])
```

The runner owns submission of the supplied user text. Do not additionally append
that text with `append_user_message`. Before publication it exists in the
proposal, rather than canonical conversation history. Sessions must already
exist. Serialize execution and reconciliation within a session; this API does
not provide a session lease. Different sessions can run concurrently using
separate `TurnStore` connections. The caller owns connection lifetime.

`run(session_id, user_input, *, model="gpt-4.1", instructions=None,
prepared_context=None, authority=None, cancellation=None, max_tool_rounds=8)` accepts optional
`instructions: str | None = None`.
`None` preserves the default request shape exactly by omitting the field. A
supplied string, including `""`, is sent exactly as the separate Responses
`instructions` field; it adds no system/developer or canonical conversation
message. Instructions belong to one invocation. Explicitly supply corrected
instructions on a later turn, or omit them; the runner never reuses an earlier
request's rule. User/assistant content quoting a rule stays ordinary history.

String subclasses, including `enum.StrEnum` constants, are captured once as
built-in text before validation or store/clock access. Their exact contents are
used without calling overridden display or iteration methods.

The caller owns authenticity and currentness. Editing, adopting, assembling and
preparing instructions alone do no provider work. The [direct turn guide's
composition](session.md#explicit-current-instructions) shows real `Authority`
adoption/correction, `assemble` and `prepare_context_request`. The same explicit
handoff works here: `runner.run("chat", "Where do drafts go?",
instructions=prepared.payload["instructions"])`. Only that string enters the
runner; the instruction-only prepared request and its source provenance remain
local, caller-owned values. Submission tests establish exact wire and retained
request evidence, not model instruction-following.

Before any store access, clock sample or stream construction, instructions reject
nonstrings other than `None` with a fixed, payload-free `TypeError`, and every
surrogate code point (including adjacent Python high/low units) with a fixed,
payload-free `ValueError` without displayed payload-bearing exception context.
Invalid admission creates no proposal, attempt or observation and leaves prior
history intact. Empty text, whitespace, controls, supplementary characters,
combining sequences and literal backslash-u text retain their exact spelling.

## Browse streamed recovery after restart

`runner.recovery_page(session_id, *, limit, max_effects, max_bytes, after_id=0,
upper_id=None)` reads bounded, complete turn records using the public
[`TurnStore.recovery_page`](store.md#browse-bounded-recovery-records) operation.
It returns `rows`, `upper_id`, `next_after_id` and `exhausted`, with the store's
argument validation, insertion positions, aggregate effect budget and strict
stored TEXT/JSON admission. It does not call unbounded `recover`, initialize
storage, admit a writer, reconcile, publish or enter the client.

Choose a positive `limit` in turns and nonnegative `max_effects` and `max_bytes`
for the entire page. Use integer values only. A zero effect budget admits only
turns without attempts. A zero byte budget admits only an empty page. After a
budget error, keep the same `after_id` (exclusive) and captured `upper_id`
(inclusive) when requesting fewer turns or increasing the budget.

```python
with TurnStore("conversation.sqlite", read_only=True) as store:
    runner = DurableStreamingTurnRunner(client, store)
    page = runner.recovery_page("chat", limit=10, max_effects=100, max_bytes=262_144)
    boundary = page["upper_id"]
    while True:
        for turn in page["rows"]:
            print(turn["id"], turn["status"], turn.get("unknown"))
        if page["exhausted"]:
            break
        page = runner.recovery_page(
            "chat", limit=10, max_effects=100, max_bytes=262_144,
            after_id=page["next_after_id"], upper_id=boundary,
        )
```

Rows retain the complete request, response and every correlated effect/result,
plus the turn's insertion `id`. Classification matches the runner's `recover`:
published streamed turns remain published; an explicit retained
`stream_reconciliation` marker with a `plaino.streaming.reconciliation/1` result
and all effects observed yields `reconciled`. Every other unpublished streamed
turn is `needs_reconciliation`. Its `unknown` is `model_or_evidence` when a
nonpublication effect remains unknown, otherwise `publication`, including an
observed but unpublished stream. An interrupted reconciliation marker still
fences the turn. Ordinary direct turns keep the store's generic status.

`max_bytes` charges the sum of compact `ensure_ascii=False`, `allow_nan=False`,
`separators=(",", ":")` strict UTF-8 JSON bytes for the **classified row
dictionaries**, including `id`, changed status and added `unknown` fields. Outer
page/list framing is excluded. Exact fits succeed; one byte less raises
`ValueError("recovery page exceeds max_bytes")` without returning a prefix.
Classification can exceed a budget that fits the generic store rows. Effect
overflow raises `ValueError("recovery page exceeds max_effects")`; no effects
are truncated to produce a reassuring status. Malformed evidence keeps the
store's fixed `invalid stored turn text` / `invalid stored turn JSON` errors;
SQLite read errors propagate. Owned cursors and snapshots close on failure,
while a caller's transaction remains owned by that caller.

Each call classifies detached evidence from one store read snapshot. Reusing
`upper_id` excludes later turn inserts, but later pages can see newly committed
observations or publication for included turns. It does not freeze the whole
traversal. Positions may have gaps belonging to other sessions. Exhaustion only
means the captured turn range has been browsed: the host must inspect live
recovery and serialize execution/reconciliation before new work. Page completion
grants no authority to continue and establishes no remote quiescence.

## Reported detailed usage

Construct `DurableStreamingTurnRunner(client, store, include_usage_details=True)`
to retain reported `total_tokens` and `reasoning_tokens` alongside `input_tokens`,
`output_tokens` and `cached_tokens`. This keyword-only option requires an exact
`bool`; other values raise `TypeError("include_usage_details must be a bool")`
before access to injected boundaries. The default `False` preserves the existing
proposal, request and three-counter telemetry shapes and ignores detailed fields.
Enabling it records `include_usage_details: true` in the proposal and applies to
every response, including tool continuation. It adds no provider request field.

Inspect the retained measurements after closing and reopening SQLite:

```python
with TurnStore("conversation.sqlite") as store:
    turn = store.recover("chat")[-1]
    print(turn["request"].get("include_usage_details", False))
    if turn["response"] is not None:
        print(turn["response"]["telemetry"]["usage"])
        for effect in turn["effects"]:
            observation = effect["result"]
            if effect["tool_call"]["type"] == "model_request" and observation is not None:
                print(observation["response_id"], observation["telemetry"]["usage"])
```

With tools enabled, publication `rounds[i]["stream"]["telemetry"]["usage"]`
also retains each response's counters; publication `telemetry["usage"]` sums
each counter only when every round reports it. Missing or null values make only
that aggregate counter `None`; explicit zeros remain zero. Without tools, the
publication contains the single response's telemetry. `total_tokens` is never
computed from input/output counts. These are provider-reported measurements,
not estimates, independently verified consumption or billing guarantees.
Returned telemetry is detached from durable evidence. Telemetry admits only the
five supported counters, not arbitrary usage metadata or response content;
original provider events remain separate evidence.

In enabled mode, invalid detailed counts or a nonmapping `output_tokens_details`
fail existing stream telemetry admission. The owned stream closes, admitted
partial evidence is retained and no canonical answer is published. The model
attempt remains unknown after reopen and fences successors until explicit
caller-established reconciliation; no automatic retry or settlement occurs.

## Explicit tool continuation

Supply both a dispatch boundary and its caller-owned `ToolObservations` bridge
to opt in. Registration, recovery, preparing context and constructing the runner
remain idle. A registry that is merely available elsewhere grants no execution
authority. Without `tools`, even a tool-bearing response makes exactly one model
request and dispatches nothing, preserving the default proposal-only behavior.

```python
from pathlib import Path
from plaino.file_tools import register_file_tools
from plaino.session import ToolObservations
from plaino.tools import ToolRegistry

observations = ToolObservations()
tools = ToolRegistry(observe=observations)
files = register_file_tools(tools, allowed_root=Path("documents"))
# The host deliberately inspects an existing UTF-8 source to pin the selection.
source = files.inspect_file("notes.txt")["source"]
with TurnStore("conversation.sqlite") as store:  # existing "chat" session
    runner = DurableStreamingTurnRunner(client, store, tools=tools,
                                        tool_observations=observations)
    result = runner.run(
        "chat", f"Read notes.txt revision {source['revision']}, characters 7:11, max_bytes 5.",
        model="YOUR_MODEL", instructions="Use only the selected passage as evidence.",
        max_tool_rounds=2,
    )
```

This example assumes `documents/notes.txt` contains `prefix café suffix`.
The source and selection are evidence, not current instructions. See
[file tools](file-tools.md) for explicit revision/range validation and failures.
Supplying a registry delegates dispatch authorization to the host. A host can
wrap its public `specifications()` and `dispatch(call)` APIs to enforce current
permission. A model proposal never grants that permission. Host denials use the
existing correlated failed dispatch observation with `handler_started=False`;
their `function_call_output` can be sent to the next model round.

`max_tool_rounds` must be a finite nonnegative integer (booleans are rejected),
validated before store or provider access. It bounds tool-bearing rounds, not
calls: a completed batch may contain multiple calls, dispatched in advertised
order. At most `max_tool_rounds + 1` streams run. Zero permits an ordinary final
answer but dispatches nothing; a function-call response stops with `tool_limit`.
Exhaustion never publishes a tool-bearing round as a successful conversation.

Enabled continuation supports only `function_call` proposals and correlated
`function_call_output` results. A `custom_tool_call` in any accepted completed
terminal raises `DurableStreamingTurnError.code="unsupported_tool"` before any
handler, continuation request or conversation publication. The whole batch is
rejected, including an otherwise valid assistant message or function call in
either item order. Reasoning and metadata items are not custom proposals. No
custom tool execution dialect is supported. Without `tools`, the single-stream
proposal-only path still retains custom proposals without dispatch.

The completed model observation commits before this rejection, preserving the
original terminal, raw/adapted evidence and exact custom `input` without treating
it as function `arguments`. The model attempt stays observed, the publication
attempt stays unresolved, and canonical history receives no messages. After
SQLite reopen, recovery reports `needs_reconciliation` with `unknown="publication"`.
Changed call identities cannot bypass this fence. Explicit caller-established
reconciliation permits a deliberate new run; it never executes or publishes the
rejected batch.

Only calls in an accepted completed terminal response are considered. Argument
deltas and previews never execute. The whole terminal message/call batch is
preflighted before the first handler: malformed envelopes, duplicate call IDs
within/across rounds, incomplete calls, missing explicit completed item statuses
and missing observation wiring stop dispatch. The underlying stream adapter may
reject invalid identities even earlier. Argument/schema and handler validation
remain owned by the supplied dispatch API. Merely passing an unwired registry
cannot authorize continuation: each returned output must match a newly observed
terminal fact, exact call fields and `handler_started` flag. An unwired bridge
can only be detected after dispatch; the admitted tool attempt remains unknown.

To decline an entire tool round before its first attempt, pass
`approve_tool_batch=callback` to `runner.run`. With tools enabled, the runner
invokes it synchronously once per nonempty tool round, after recording the
completed model observation and checking the round limit, call envelopes,
IDs and observation wiring. The argument is a detached tuple of call dictionaries
in provider order, including the original JSON argument strings. Editing the
copy cannot change dispatch or evidence. Without the callback, dispatch remains
per-call. Final text and proposal-only streams need no decision.

Only the literal `True` continues. Other values, including deferred answers,
stop with `tool_batch_declined`; ordinary callback exceptions stop with
`tool_batch_decision_failed` and retain their cause. Cancellation is checked
before the callback and before each attempt. A stopped decision makes no tool
attempt or follow-up for that batch and publishes no messages. The original
model observation remains recorded; the unresolved publication fences reentry
until [explicit reconciliation](#unknown-outcomes-and-reconciliation).

Keep the decision free of dispatch or claims. For example, [preview all grant
matches](tool-permissions.md#check-an-entire-proposed-round) before letting
`WorldTools` check and claim each operation against current authority. An
accepted batch is not a transaction: earlier rounds or calls are not undone
if a later check fails.

Before each `StreamingTurn` construction the exact request has a committed
`model_request` attempt, with call IDs `<turn_id>:model:0`, `:model:1`, etc.
Before every dispatch the complete terminal call has its own stable effect ID
and committed attempt. There is one continuation owner. Each next stream sends
`previous_response_id` for the preceding response, precisely correlated
`function_call_output` inputs, the invocation's captured instructions (including
prepared-context instructions), requested model and detached tool definitions.
No request or dispatch is retried automatically.

Every round's model observation retains original terminal/raw/adapted evidence,
response identity and telemetry. Attempts retain exact requests. The original
prepared-context binding and source provenance stay in the same turn's proposal;
continuations refer to that basis through their shared turn ID and preceding
response. Enabled publications additionally contain `rounds`, each with `round`,
`effect_id`, `request` and `stream`. Output source paths resolve against that
round's `stream.raw_evidence`; the distinct effect `origin` prevents collisions
between identical `events/0` paths in different rounds. `stream`, `effect_id` and
the returned `stream_result` describe the final round. `responses` retains all
accepted completed rounds; only the final round supplies canonical assistant text.

Enabled telemetry contains `response_count`, `response_ids`, `tool_calls`, and
per-round telemetry identified by round, effect and response ID. Aggregate usage
sums only counters reported by every round; a missing counter produces `None`,
not a partial total or estimate. Provider model/usage remain observed facts,
separate from the requested model. The default single-stream telemetry shape is
unchanged.

Successful dispatch observations store `{result, dispatch}`, preserving both the
correlated output and the terminal observation. Handler-started failures retain
their terminal fact through a separate `dispatch_observation` diagnostic effect
without settling the original call. Failed observation writes and observer
exceptions likewise retain available detached diagnostics and leave original
attempts ambiguous unless durable readback establishes a committed observation.
Diagnostic persistence can itself fail; errors expose `evidence_write_failed`.

Loss of the next stream preserves earlier tool observations and its own unknown
model attempt. Cancellation is checked before each dispatch, between calls and
inside the final publication transaction; it prevents not-yet-started consequences.
Malformed later streams and exhaustion preserve earlier tool evidence. There is
exactly one final atomic publication transaction, after all admitted rounds settle.
No intermediate tool-bearing round enters canonical conversation history.

All these stopped runs retain the existing cross-runner recovery fence, including
fresh direct/streamed runners with changed call IDs. Reopen SQLite, inspect actual
provider and handler consequences, then call `reconcile` with evidence-backed
facts as described below. Reconciliation never executes a retained proposal,
repeats a consequence, continues the old stream or publishes an old answer. Only
a deliberate new `run` sends new work.

## Durable boundaries

For complete scoped submission, pass `prepared_context=prepared` from
`prepare_conversation_context` and `authority=current_authority`, as in the
[direct runner example](session.md#submit-complete-prepared-context). These
keywords validate one detached submission before store, clock or stream access.
The binding, current rules, source provenance, complete payload, model and user
text must agree; edited/stale/mismatched preparation requires deliberate fresh
preparation. The caller loads current authority at this boundary; the runner does
not reread a governing database or substitute newer rules mid-attempt.

The complete prepared input replaces automatic history selection. Its exact
evidence/required-fact/recent-message/current-input ordering is sent with
`stream: true`; current instructions occupy `instructions`. The new user input
is already included and is not appended again. `instructions` and
`prepared_context` cannot be combined. Without explicitly enabled tools the runner
dispatches no tools and makes no continuation request. Later publication adds
only this turn's user and complete assistant text to canonical history.

The existing proposal retains an optional `context` member with schema
`plaino.conversation.submission/1`, preserving the exact prepared request,
authority binding, origins and original source provenance/ranges. This metadata
does not enter the provider payload. `max_request_chars` bounds this submission
snapshot as well as the actual request; `max_stored_chars` bounds the complete
proposal, including repeated request/provenance framing. Submission also limits
context to 4096 items and JSON to depth 64 and 200000 nodes. Failure rejects the
whole submission before writes or provider I/O. Defaults and instruction-only
proposal shapes remain unchanged.

Partial delivery, process loss and failed publication retain the original
submission basis after SQLite reopen. The existing unknown-attempt and
publication fences apply equally to prepared and ordinary streams. An unpublished
prepared direct turn also blocks streamed admission, even when the direct model
receipt committed. Reconcile using the runner owning that earlier proposal:
`TurnRunner.reconcile` for prepared direct turns, this runner's `reconcile` for
streams. Reconciliation never promotes previews into successful answers or
publishes old output. Only an explicit later `run`, with deliberately supplied
current instructions/context, sends new work.

The proposal has schema `plaino.streaming.proposal/1`, containing the captured
`request` and composition `limits`. The request includes the explicit model,
`stream: true`, ordinary text history and the exact `instructions` field when
supplied. The proposal and model attempt retain that field as original request
evidence across SQLite reopen. A stable model attempt follows, using
`type="model_request"`, `name="responses.stream"`,
`call_id="<turn_id>:model:0"` and the request as `arguments`. A second, local
`stream_publication` attempt uses `name="stream.publish"`,
`call_id="<turn_id>:publication"` and the model effect ID in its arguments.
All three commits finish before constructing `StreamingTurn`, including before
an eager custom client's `stream` call. With tools disabled there is exactly one
provider invocation and no request replay. These IDs identify local attempts;
they are not provider idempotency guarantees.

An accepted completed terminal result is detached into a
`plaino.streaming.observation/1` object. It retains `raw_evidence`, serialized
`output_events`, provider response identity, terminal status, telemetry and
content-free error/cleanup categories. This observation commits before
publication. Raw evidence means decoded JSON event dictionaries, not original
SSE bytes or ignored framing metadata. The composition stops at its accepted
terminal; it does not validate bytes beyond that boundary.

Publication uses the existing `plaino.session.turn/1` envelope, with `messages`,
`responses`, `output`, `telemetry`, `requested_model`, `effect_id`, and the
observation under `stream`. Provider model and usage remain original evidence,
separate from the requested model. Only complete assistant content snapshots
become conversation text. Deltas remain previews; without explicit tool opt-in,
proposals remain evidence and are never dispatched or continued. A completed model
response containing tool proposals does not establish their effects.

Durable publication additionally requires **every** `type="message"` item in the
accepted completed response to have `role="assistant"` and an explicit
`status="completed"`. Missing or foreign roles and missing, null, unknown,
`in_progress`, `incomplete`, `failed` or `cancelled` item statuses reject the
entire publication with `DurableStreamingTurnError.code="invalid_response"` and
fixed, content-free diagnostics. Valid messages before or after a rejected item
are not published as a successful subset. The adapter continues to own terminal
message content validation; standalone stream adaptation remains a presentation
primitive. Without `tools`, non-message output, empty output and
tool-proposal-only responses remain supported without dispatch or continuation.

The complete admitted observation, including the original completed response,
commits **before** this publication check. A completed provider terminal can
therefore coexist with rejected local publication: the model attempt is observed,
the publication attempt stays unknown, and no assistant record or published event
is created. The error retains detached stream evidence, without claiming published
messages. Recovery and ordinary turn admission remain fenced until caller-owned
explicit reconciliation; reconciliation never publishes the rejected answer.
If observation persistence fails, the existing `observation_write_failed`
boundary takes precedence and the model attempt remains unresolved unless its
commit is established by durable readback.

The publication attempt stays unobserved while the completed model observation
commits. Publication then uses one short `BEGIN IMMEDIATE` transaction to record
its `stream_publication_recorded` observation, the response, one assistant
database record, and the published event. Failure rolls back these writes;
the completed model observation remains durable and the publication attempt
remains unknown. Ordinary `TurnRunner` admission therefore sees the same fence
through the existing attempt/observation event log after reopen.

This optional runner requires the SQLite `TurnStore`, not a duck-typed or memory
store. Its specialized publication transaction uses `TurnStore._connection` and
the existing SQLite schema directly. This is a scoped exception to the preference
for public store methods: separate `record_observation` and `publish_turn` calls
would expose an unsafe admission window. No schema change, provider I/O, or token
callback other than the synchronous cancellation checkpoint belongs in this
transaction. `TurnStore.publish_turn` overrides are not invoked by this runner.

The assistant record contains the envelope, including the submitted user text
and selected assistant messages. Later turns expand only its user/assistant text
into history. Raw receipts, telemetry and source references do not become
instructions.

With default history selection, before proposing another turn this runner shares
`plaino.session.prepare_conversation_history(rows)` with the direct runner.
An assistant root object with any `schema` member equal to
`plaino.session.turn/1` claims the receipt format, even if a duplicate schema
member conflicts. The entire claimed receipt must have unique decoded object
members recursively (including equal duplicates and escape-equivalent names),
finite numbers and Unicode scalar strings/keys. Its `messages` must be a list
of objects with explicit user/assistant roles and string content. Extensions are
checked too; none become current instructions.

Rejection raises `ValueError("invalid published conversation receipt")` locally,
before a proposal, model/publication attempt or provider request. Decoder
exhaustion (including recursion and numeric conversion limits) uses this same
fixed, payload-free boundary. No successful prefix is returned, even when earlier
rows are valid. Existing store/iterator
exceptions propagate through their original boundaries. Nothing is repaired,
reconciled, dispatched, published or retried automatically.

User rows, plain assistant text, malformed JSON syntax and decoded assistant
JSON with no recognized root schema remain literal, preserving original spelling
and escapes. Nested schema mentions are literal too. JSON inside an admitted
message's content stays text. Prior request instructions, quoted historical rules
and provider metadata are evidence; only explicitly supplied current instructions
govern the next request.

Admission checks structure, not database authenticity or agreement between the
message view and other retained evidence. Coordinated rewriting to valid receipt
contents is not detected. Database integrity and any recovery remain caller-owned.

`DurableStreamingTurnResult` returns `turn_id`, `effect_id`, `stream_result`
(the final composition's `StreamingTurnResult`) and a detached `publication`. Source
references retain the effect ID as `origin`, the turn ID as `turn`, and paths
such as `events/3/response/output/0/content/0`. These paths resolve against
the retained observation's `raw_evidence` array. Returned mutations cannot alter
committed evidence.

## Unknown outcomes and reconciliation

`runner.run(..., on_output=callback)` forwards the optional synchronous observer
to every explicit model round. See [callback admission and failure semantics](streaming-turn.md#observe-admitted-output).
The model attempt and local publication fence commit before stream construction,
so an independent SQLite read inside the callback sees the matching unknown model
attempt and no published assistant. Each output's `reference.origin` is that
round's model effect ID; `reference.turn` is the durable turn ID. The callback is
validated before proposal creation and is never serialized into a proposal.

Callback delivery is ephemeral: evidence is retained through the existing model
observation or stopped-stream diagnostic path, but delivery itself is neither
journaled nor replayed by `recover` or `reconcile`. Callback mutations cannot
alter raw/output evidence or the terminal publication. A completed conversation
publishes only the terminal answer; preview deltas and intermediate tool-round
messages never become a synthesized answer. Tool dispatch and continuation still
belong to this runner; observing a tool proposal does not dispatch it again.

Callback failure produces a failed stream with `error="output_callback_failure"`
and stops the durable run with `DurableStreamingTurnError(code="stream_unknown")`.
Process-control exceptions propagate after cleanup and best-effort evidence
retention. The original model attempt and publication fence remain unresolved;
no assistant is published, and a later run sends no request until explicit
caller-evidenced reconciliation. Synchronous callback effects already performed
are not rolled back or retried. Local stream closure makes no remote cancellation
guarantee.

A disconnect, missing terminal, malformed tail before completion, provider
failure, cancellation, budget failure or process interruption does not settle
the model attempt. Where possible, partial composition evidence is saved
separately through a local `stream_evidence` attempt. Its `arguments` contain
`model_effect_id` and `observation`; its own observation is just
`type="stream_evidence_recorded"`. That local diagnostic receipt never settles
the original request. A hard process exit may leave only the original durable
proposal and unknown attempt.

`runner.recover(session_id)` is read-only. It returns the store's recovery rows
and conservatively reports every unreconciled, unpublished streamed proposal
as `needs_reconciliation`, even if its model observation committed. `unknown`
is `model_or_evidence` when a model, tool or diagnostic attempt lacks an observation,
or `publication` when only publication remains unresolved. The unobserved local
publication attempt preserves `needs_reconciliation` in plain `store.recover`
and blocks ordinary `TurnRunner` admission too. Changing runners cannot authorize
a blind retry after a failed publication, observation acknowledgement loss, or
crash after terminal observation.

The supplied cancellation token is checked again after the publication writer
lock is acquired, immediately before changing records. The same `checkpoint()`,
`is_set()`, and predicate forms supported by `StreamingTurn` work here. A request
observed at this boundary raises `DurableStreamingTurnError` with code
`cancelled`. The completed provider observation stays intact; no assistant is
published, and explicit reconciliation is required. Cancellation is cooperative:
a request after this final checkpoint cannot undo an already committed outcome.

`run` blocks before another proposal or network call if the session has unknown
attempts or an unreconciled unpublished streamed turn. Recovery never resends,
publishes a retained answer, executes tools, or settles effects automatically.
After establishing the actual earlier outcome, explicitly record the facts:

```python
pending = runner.recover("chat")[0]
# First inspect actual provider/publication state outside this API.
runner.reconcile("chat", pending["turn_id"], {
    "provider_lookup": {"status": "cancelled", "receipt": "manual-check-42"},
    "decision": "Allow a deliberate new turn; preserve the earlier evidence.",
})
# Only an explicit later run sends another request.
result = runner.run("chat", "Make a new comparison.", instructions="Use the corrected label rule.")
```

A partial stream or failed publication retains the earlier request's exact
instructions. Supplying a different rule cannot bypass its recovery fence.
Reconciliation never resends the old rule or request, publishes the rejected
answer, or settles tool effects automatically; the later invocation above owns
its newly supplied instructions. Both direct and explicitly enabled streamed
tool continuations resubmit the current invocation's instructions on each request.
The default streamed path continues to submit exactly one request and dispatches
no tools.

`reconcile` requires a nonempty JSON evidence object. Before any write or writer
transaction, it validates every retained string and dictionary key as Unicode
scalar text, including nested evidence. Invalid text raises the fixed,
payload-free `ValueError` message
`stored evidence must contain only valid Unicode scalar values`, suppressing the
encoding exception context. Rejection leaves the
original attempts and recovery fence unchanged and admits no marker.

After validation, it explicitly records an unobserved `stream_reconciliation`
marker before recording caller-owned observations for unknown attempts. Its final
observation has schema
`plaino.streaming.reconciliation/1`. Only that durable marker, with no unknown
attempts remaining, discharges the unpublished-turn fence. The marker remains
unobserved throughout intermediate writes, keeping ordinary runner admission
blocked too. Unlike invalid evidence rejected before admission, a failed write
after valid reconciliation begins can leave a committed marker and earlier
observations. The marker stays unobserved until its final observation commits,
so the recovery fence remains in place.
Reconciliation does not publish the earlier turn, invent an assistant answer,
verify remote quiescence, or automatically
continue. The caller is responsible for the truth of the supplied facts.

Ordinary stopped boundaries raise `DurableStreamingTurnError`. Its `code`
identifies the failed stage; `turn_id`, `effect_id`, `stream_result` and
`pending_observation` retain available local evidence. `evidence_write_failed`
reports failure to save additional diagnostics. An observation/publication
acknowledgement can be lost after its transaction committed: inspect durable
records before attempting any manual write. An already published record is
authoritative after reopen and is never published a second time. Process-control
exceptions propagate unchanged; available diagnostics are saved first when
possible. A hard kill or unavailable database cannot promise partial-event
retention, but a committed attempt still fences subsequent submissions.

## Limits and verification

Pass `limits=StreamingTurnLimits(...)` to bound admitted raw events, serialized
raw characters, derived output events, selected output characters, and per-event
structure. Defaults come from the composition. `max_request_chars` defaults to
1,000,000 and bounds requests and reconciliation observations.
`max_stored_chars` defaults to 8,000,000 and bounds each proposal, detached stream
observation and publication envelope before writing. All these snapshots apply
the same scalar-text validation to every string and key before ASCII escaping.
Lone high/low surrogates and explicit surrogate pairs are rejected; no text is
normalized, replaced, dropped or repaired by escaping. Supplementary characters,
combining text, empty payload strings and literal backslash-u text are retained
exactly. Invalid caller input fails before proposal creation. Invalid returned
evidence cannot settle the model attempt or produce a successful publication;
the attempt remains unknown when its observation cannot be admitted.

JSON is compact with ASCII escaping; budgets count those characters, not wire
bytes. Validation also limits each storage snapshot to depth 64 and 200,000 nodes.
Small fixed attempt/log
envelopes and TurnStore's duplicate event rows add storage overhead. History
retention across turns is caller-owned; this is a per-turn admission bound, not
a database size limit. Over-limit values fail visibly rather than truncating
evidence or manufacturing completion. If evidence cannot fit, the stable model
attempt stays unknown and the exception retains the composition result.

The prerequisite is `plaino.streaming_turn` with `StreamingTurn`,
`StreamingTurnLimits`, and `StreamingTurnResult`, including `cleanup_error`.
There is no fallback composition if that module is absent. These interfaces are
available in the integrated prerequisite `d1aabd1` used by this checkout.

From the repository root, with prerequisites present and `src` on the import path:

```text
python -m pytest tests/test_streaming_store.py tests/test_store.py tests/test_streaming_turn.py tests/test_streaming.py tests/test_event_output.py tests/test_telemetry.py tests/test_session.py tests/test_responses.py tests/test_cli.py -q -o pythonpath=src
```

The focused suite uses real SQLite files, independent reopened reads, SQLite
triggers to reject writes, loopback HTTP with the real client/parser/composition,
and abrupt child-process exits before network I/O, after delivery, after terminal
observation, and inside publication. It checks rollback at each publication write,
late cancellation through all supported token forms, switching to ordinary chat
after failed publication, and admission during incomplete reconciliation. SQL row
snapshots and writer traces check that invalid reconciliation text changes no
durable facts and starts no writer transaction, with recovery read again after
reopen. It also checks concurrent session isolation, bounded evidence, source paths, explicit
reconciliation, ordinary continuation after successful publication or explicit
reconciliation, and absence of automatic replay, tool dispatch or publication.
These are deterministic provider simulations, not live-provider conformance.
Readback and fault-injection connections close explicitly after their
transactions. An isolated cross-runner check disables automatic garbage
collection, then collects after both directions of conversation continuation
and rejects resource warnings from leaked database handles.
Instruction tests additionally compare complete captured POST bodies with
independently reopened proposal/attempt JSON, ordinary canonical history,
deliberate correction and omission, explicit empty text, session isolation,
early invalid admission, partial delivery and failed publication recovery.
Prepared-context tests pin complete POST bodies and reopened binding/provenance,
including a selected artifact passage with identity. They interrupt a partial
stream, reject publication through real SQLite triggers, and kill child processes
after attempt persistence for each runner. Cross-runner fences and explicit
evidence-backed reconciliation are checked before a deliberate later turn;
none of these deterministic fixtures establish real-model competence.
The focused prepared-submission/recovery command is:

```text
python -B -m pytest tests/test_session.py tests/test_streaming_store.py -q -o pythonpath=src
```

For durable tool continuation, with `PYTHONPATH=src`, run:

```text
python -m pytest tests/test_streaming_store.py -q
python -m pytest tests/test_session.py tests/test_streaming_turn.py -q
```

The enabled scenarios use deterministic loopback SSE and a real temporary UTF-8
file, asserting literal POST bodies, pinned revision/range/text, actual handler
invocations and final canonical messages. They reopen SQLite after an independently
counted consequence, handler failure, failed observation persistence and loss of
the next stream. Boundary hooks request cancellation without sleeps; later batch
rejection, explicit reconciliation and cross-runner fences preserve prior facts.
An installed-wheel scenario builds without dependencies/build isolation, installs
into its own temporary target, then exercises the public opt-in API over HTTP
outside the checkout under `python -I -S`. It never installs into the shared
dependency environment. These fixtures establish neither live-provider
compatibility nor model competence. Independent review and configured verification
of the merged candidate remain separate gates.

Run the required conversation compatibility suites with:

```text
python -m pytest tests/test_session.py tests/test_streaming_store.py tests/test_cli.py tests/test_context_request.py -q -o pythonpath=src
```
