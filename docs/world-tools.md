# Authorized world tools

`plaino.world_tools.WorldTools` composes explicitly selected synchronous providers
with `ToolRegistry`, `GrantStore`, `tool_permissions` and the existing turn/effect
owner. It implements the registry's `specifications()` and `dispatch(call)` APIs;
it does not run another conversation loop. Ordinary `TurnRunner(client)` chat
remains available without this composition or any grants.

## Select providers and authorize exact inputs

Supply one `WorldTool` per active tool name. Each definition contains the normal
registry name, description, parameter schema and handler, plus:

- `effect`: trusted `read`, `write` or `external` classification.
- `binding`: a stable host-owned identity for this provider implementation and
  configuration revision, including allowed root, revision semantics, command
  allowlist, timeout/output limits and process ownership policy. Changing any of
  those requires a new binding identity and new authority.
- `preflight(**arguments)`: a synchronous, side-effect-free check of current
  arguments, root and target revisions. Return `None` or raise
  `WorldPreconditionError("static_error_code")` before any consequence.
- `execute(**arguments)`: the selected provider's synchronous handler. It must
  enforce its own native preconditions at its consequential boundary. A separate
  preflight cannot make a filesystem read and a later replacement atomic. If
  that final check refuses before any effect starts, raise
  `WorldPreconditionError("static_error_code")` to return a settled refusal.
  Never raise this error after an effect may have started; use another exception
  for an ambiguous outcome or return evidence with a settlement predicate.
- `settled(call, result)` (optional): decide whether a serialized provider
  result settles this attempt. The predicate and its revision are trusted
  host policy, not model input. Change `binding` when this policy changes.

The provider owns traversal/link protection, revision-checked replacement,
process lifetime, bounded output, deadlines and remote result interpretation.
Use adapters around providers' public APIs when their argument conventions differ;
this composition does not impose a new provider inheritance hierarchy. Binding
identity is an explicit host assertion, not an implementation hash or a sandbox.
Provider configuration and handler closures must stay fixed for that identity.

Select search, evidence inspection, editing and verification by passing their
definitions in the desired presentation order. Unselected providers are absent
from model specifications and cannot be dispatched. Construction and
`specifications()` do not invoke providers. Definitions are captured independently
of caller-owned schema dictionaries. There is no automatic provider fallback.

Construction acquires `iter(tools)` once and owns that selected catalogue reader.
It consumes the acquired reader with `next()` without calling its `__iter__`
again, including when `tools` is itself the reader.
If the acquired iterator has a `close()` method, construction calls it exactly
once after exhaustion or admission/iteration failure, before returning or raising.
It does not close a distinct iterable wrapper; failed iterator acquisition leaves
the wrapper and any unacquired reader with the caller. Lists, tuples and empty
selections remain supported. Acquisition, admission and cleanup invoke no provider,
grant-selection, clock or observation callbacks and write no turn/admission records
or grant consumption.

Reader cleanup must complete synchronously. A cleanup exception prevents
construction from returning a usable adapter. If admission or iteration already
failed, that same exception remains primary, with a cleanup failure as its explicit
cause. Awaitable, coroutine, generator and async-generator cleanup results are
rejected with the payload-free `TypeError` message
`catalogue reader close must complete synchronously`. Construction never awaits,
advances, schedules or retries returned work. It disposes only a fresh native
coroutine without running its body; suspended coroutines and other deferred work
remain producer-owned. A deferred cleanup rejection also becomes the explicit
cause of an earlier admission/iteration failure.

JSON snapshots use the registry's inclusive limits: maximum depth 64 (root at
depth zero) and 200,000 node occurrences. The root, dictionary keys and values,
list elements, and empty containers each count; a shared subtree pays for every
occurrence and is detached independently on capture. Active-path cycles are
rejected. These checks precede serialization or recursive copying of selected
schemas, complete exact-call proposal scopes (including schema and arguments),
and complete dispatch envelopes (including metadata). Ordinary Unicode scalar
strings, exact JSON values and the scope digest encoding remain unchanged.

Rejected snapshots raise payload-free `ValueError` messages:
`JSON value exceeds maximum depth`, `JSON value exceeds maximum node count`, or
`JSON value contains a cycle`. Construction rejects invalid selected schemas
while idle. Proposal and envelope rejection perform no preflight, grant
selection/consumption, registry observation or provider execution and append no
admission evidence. Existing owner records are preserved; rejection does not
settle or reconcile an outstanding effect. The structural limits do not impose
a byte limit on individual strings; parsed call arguments also remain subject
to the registry's JSON/schema/signature admission.

Registry admission checks the provider's effective Python signature before
preflight, grant selection or consumption, including `partial` subclasses with
an overridden `__call__` and bindings on outer partials. A schema-valid call with
missing or extra handler arguments returns `invalid_arguments` with
`handler_started: false`. The turn owner can retain that settled refusal and
continue without reconciliation; the grant remains unused. The original
provider callable is invoked after authorization. A `TypeError` raised inside
that invocation remains `handler_error` with `handler_started: true` and requires
effect reconciliation, even if argument binding succeeded.

Call `world.proposal(name, arguments)` with the exact proposed JSON arguments.
This is pure preview, not permission. After authenticating the user's approval,
create the grant with `grant_permission` and persist it with `GrantStore.create`.
The host's `select_grant(call)` callback selects a `GrantSelection(grant_id,
revision)` or returns `None`; model arguments never select authority. The host
owns user authentication, conversation ownership and a trustworthy epoch clock.

The permission's opaque tool name is `<name>@sha256:<digest>`. The digest covers
compact, sorted-key ASCII-escaped JSON containing `schema="plaino.world.scope/1"`,
`name`, `binding`, `parameters`, `effect` and `arguments`. This uses the existing
permission API's exact opaque-name equality. Object key order is immaterial;
different JSON values, including `1`, `1.0` and `true`, remain distinct.
A plain grant for `edit` or an entire conversation cannot authorize these calls.
Exact arguments include the path, expected revision and replacement text, or
the verification command and its source revision. Do not omit material
preconditions from provider arguments/configuration. No second permission
database or scope store is created.

## Run a small composition

This complete example uses the existing bounded file evidence API. The same
binding mechanism accepts explicitly supplied search/edit/process handlers;
this module does not bundle those provider implementations.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from plaino.file_tools import ScopedFiles
from plaino.grant_store import GrantStore
from plaino.session import ToolObservations, TurnRunner
from plaino.store import TurnStore
from plaino.tool_permissions import grant_permission
from plaino.world_tools import GrantSelection, WorldPreconditionError, WorldTool, WorldTools


class ExampleModel:
    # Deterministic protocol fixture, not a real model or provider competency claim.
    def __init__(self):
        self.requests = 0

    def create(self, payload):
        self.requests += 1
        output = [{"type": "function_call", "call_id": "inspect-1", "name": "inspect",
                   "arguments": '{"path":"note.txt"}'}] if self.requests == 1 else []
        return {"id": f"example-{self.requests}", "status": "completed", "output": output}


with TemporaryDirectory() as directory:
    root = Path(directory)
    (root / "note.txt").write_bytes(b"Review this note.\n")
    files = ScopedFiles(root)

    def check(path):
        if path != "note.txt":
            raise WorldPreconditionError("denied_path")

    selected = WorldTool(
        "inspect", "Inspect the selected UTF-8 file",
        {"type": "object", "properties": {"path": {"type": "string"}},
         "required": ["path"], "additionalProperties": False},
        "read", f"scoped-files-v1:{root.resolve()}", check, files.inspect_file,
    )
    grants = GrantStore(root / "grants.sqlite")
    observations = ToolObservations()
    with TurnStore(root / "turns.sqlite") as store:
        store.create_session("chat")
        world = WorldTools(
            session_id="chat", store=store, grants=grants, tools=[selected],
            select_grant=lambda call: GrantSelection("approval-1", 1),
            observations=observations, clock=lambda: 110,
        )
        grants.create(grant_permission(
            world.proposal("inspect", {"path": "note.txt"}), source="user",
            user_event_id="approved-1", grant_id="approval-1", now=100, expires_at=160,
        ))
        result = TurnRunner(ExampleModel(), world, store,
                            tool_observations=observations).run("chat", "Inspect note.txt", model="fixture")
        assert result.telemetry["status"] == "completed"
        assert store.recover("chat")[0]["status"] == "published"
```

Use the same store, session ID and `ToolObservations` bridge in the composition
and runner. Serialize calls for a session, including grant selection and
reconciliation; this adapter does not implement a session lease. Direct callers
must first use the owner's `begin_turn` and `record_attempt`, then record the
returned observation themselves. Dispatch refuses a missing/mismatched original
call, an already observed call, or another unresolved attempt.

## Bind a durable streamed owner

Use the unchanged `DurableStreamingTurnRunner` with an explicit live binding.
After selecting providers and creating exact-call grants as above, replace the
example's direct runner invocation with:

```python
from plaino.responses import ResponsesClient
from plaino.streaming_store import DurableStreamingTurnRunner

# client is configured by the host; constructing it does not send a request.
client = ResponsesClient("https://api.openai.com/v1", api_key=host_resolved_key)
runner = DurableStreamingTurnRunner(
    client, store, tools=world, tool_observations=observations,
)
with world.bind_stream(runner):
    result = runner.run(
        "chat", "Inspect note.txt", model="gpt-4.1",
        instructions="Use only the explicitly selected evidence.",
    )
```

`bind_stream` requires the runner to share this WorldTools instance, the exact
store object and observation bridge. Use one context around one serialized
`run`, in the WorldTools session. The context captures existing turn identities;
only one newly created turn can own dispatch inside it. It grants no tool
authority itself: each provider call still needs its own exact-call grant.
Opening the context, previewing specifications and recovering do no provider work.

During dispatch, the adapter checks the streamed proposal, the initial model
attempt's exact request and its publication linkage, the single unobserved
publication marker, and the latest completed model observation containing the
original exact call. Only that live owner's publication obligation may remain
unobserved alongside the current tool attempt. Unknown model/tool/admission
effects, foreign/duplicate/malformed markers and abandoned earlier streams stay
fenced before grant consumption. Changing an unknown effect's type to
`stream_publication` cannot authorize it. Admission evidence additionally retains
`active_publication` with the turn, publication effect and initial model effect
identities. The original marker remains unknown through tool execution and model
continuation; the runner alone settles it atomically with final publication.

The runner sends correlated `function_call_output` values with the completed
response's `previous_response_id` and this invocation's current instructions.
It does not resend the user message or turn observations into instructions.
Without `bind_stream`, the ordinary WorldTools unresolved-attempt fence still
rejects streamed dispatch. Without explicit runner tools, the default stream
retains proposals without dispatching them. Direct WorldTools use is unchanged.

This live relationship is a host assertion, not a session lease, authenticated
execution token or restart handle. The host must serialize all execution and
reconciliation in the session, and use the bound runner inside the context.
Exiting clears the binding even after failure. Reopening a context or database
cannot adopt an older unpublished turn. After a lost tool acknowledgement or
failed admission write, inspect original evidence and independently read back
the consequence before `runner.reconcile(session_id, turn_id, evidence)`.
That explicit caller attestation preserves originals and abandons the old
publication; it never replays the handler or publishes an earlier answer.
Only deliberate new work can run afterward, with current authority.

## Cancel during local admission

Pass an optional caller-owned `plaino.cancellation.CancellationToken` as
`WorldTools(..., cancellation=token)`. The default `None` preserves ordinary
dispatch. Unsupported values raise `TypeError` before definitions are consumed
or any store, grant or provider boundary is touched. Construction and
`specifications()` neither request cancellation nor dispatch work.

For a valid owned call, the adapter observes the token before initial preflight,
after host grant selection, after acknowledged admission persistence, and
immediately before provider execution after the second preflight and final grant
lifecycle/revision checks. An observed request returns the existing correlated
`function_call_output` refusal with code `cancelled`. The existing turn owner
records that outcome; the token's reason is not copied into the refusal.
Cancellation before claim leaves authority unused. Cancellation after claim
retains the consumed receipt and original admission evidence, even though the
provider was never entered. Reopening does not restore authority or replay work.

For durable streaming, supply the same token to `WorldTools` and
`runner.run(..., cancellation=token)` inside the existing `bind_stream` context.
Cancellation during admission can settle the world call as refused while leaving
the runner's publication obligation unknown. No continuation request or assistant
answer is sent/published after that observation; inspect and explicitly reconcile
the unpublished turn through the runner before new work.

These are cooperative local checkpoints. A request racing after the final check
cannot atomically prevent provider entry. Once execution starts, its outcome
retains the existing success, native refusal or unknown-effect semantics. A
handler that changes a file and loses acknowledgement remains unknown even if it
requests cancellation. The adapter neither marks the token stopped nor infers
remote quiescence, reconciles effects or retries work. Providers retain their own
cancellation and consequence-boundary responsibilities.

## Evidence and recovery

The existing owner retains the model's original call and assigns its effect ID.
That ID is also the grant claim's attempt ID; the provider call ID is retained
unchanged. Registry validation and provider preflight precede grant consumption.
After a successful atomic claim, the adapter records an auxiliary effect with
ID `<effect_id>:world-admission` in the same turn store. Its attempt and observed
evidence retain the binding, exact arguments, permission scope and committed
claim receipt. Both writes must acknowledge before provider execution.
After those writes, `WorldTools` runs preflight again, samples the host clock,
then reads the current grant. A withdrawal committed by that read, including
one committed during the clock callback, returns `revoked` without entering
the handler. A reusable grant advanced by another claim instead returns
`stale_grant_revision`. The original receipt proves admission, not execution:
a one-use approval stays spent even when the handler never ran. For example,
if a reviewer withdraws a pinned CI lookup during that clock sample, the
continuation carries only the refusal, not the file contents. If the streamed
answer is lost, the lookup remains observed. Inspect the pending model and
publication attempts instead of retrying the lookup.

The grant store holds no transaction across host callbacks or provider work.
Withdrawal after the final local grant check cannot reliably stop execution.
The provider still owns its native preconditions; withdrawal does not settle
an unknown outcome after entry.

Preflight and grant denials return a correlated `function_call_output` whose JSON
value is `{"error":{"code":"expired","message":"World tool refused before provider execution."}}`
(with the relevant code). Expired, revoked, used, stale or mismatched grants
dispatch zero provider effects. Registry schema errors use the registry's existing
receipts. Do not recreate a spent grant automatically. Provider exceptions and invalid
results use the registry's ambiguity semantics, preserving the original effect
as unknown through `TurnRunner`, except for the provider's explicit
`WorldPreconditionError` assertion that its native guard refused before any
consequence. That refusal is recorded as the original effect's observation and
can be reported by the model without unnecessary reconciliation. Its consumed
grant stays spent, and reopening cannot replay the observed call.

Without `settled`, handlers must raise for ambiguity. Share one `ToolObservations` with the runner; only synchronous literal `True` settles.
The predicate receives detached serialized call/output after registry completion; refusals bypass it and failed terminals stay failed.
False, non-boolean, deferred or throwing verdicts retain one failed terminal with completed `registry_observation`. Predicate errors and interrupts propagate through the registry/runner error boundary; the original exception stays primary if delivery also fails.
Delivery failures chain without retrying predicate/sink. Direct dispatch journals the diagnostic before failure escapes; bound streaming delegates to its runner. Neither settles, continues or publishes.

## Select a native verifier

`plaino.process_tools.process_world_tool(world, binding=...)` selects an existing `ProcessWorld` as external `run_process`, reusing its registered schema, `ProcessRequest` and native settlement.
Share observations and use `tools.bind_stream(runner)`, not another observer. Configuration creates no registry/grant/owner/child. Approve `tools.proposal("run_process", arguments)` exactly, including operation ID.
Revise the trusted binding when provider/command/root/limits/authorization/settlement policy changes. At launch, `authorize` must recheck approved request/source revision; the child must check actual bytes or use immutable input.
Retain the owner for readback. Unknown results detach under its lock before another monitor replaces them; sleeps never hold it. A throwing `run_process` cancellation callback marks native uncertainty and re-raises unchanged; registry dispatch records a failed handler, never a completed native result. Nonzero exit settles an attempt, not success.

`registry_observation` requires a failed, handler-started terminal with completed, exactly correlated call/output; malformed/nested/mismatched receipts reject. Direct/paired stream/interrupted-delivery envelopes retain detached originals.
After reopen, pass the complete recovery-page row and pending function to `WorldTools.inspect_admission`. Historical admission (`admission_observed` / `await_readback`) and native readback are not settlement.
Inspection does no provider work, grant consumption, continuation or publication; readback alone cannot clear the fence.

Persistence/observer failure before provider entry executes zero provider effects;
a claim may already be durable. Failure after provider entry may have crossed the
world boundary. Reopening `TurnStore` exposes unknown effects; the runner blocks
new model requests, and the adapter blocks replay when admission evidence already
exists. Neither a local claim nor an observed admission settles the original
effect. A changed call ID, new grant or changed target revision does not clear
the owner's unresolved-effect fence.

The grant claim and admission journal are separate local transactions. A claim
can therefore survive even when no admission journal entry exists. Dispatch
checks for that receipt before registry entry or grant selection and requires
reconciliation; it cannot return a fresh grant refusal as the original attempt's
outcome. Selecting an updated or replacement grant does not bypass this check.

Read back the actual file revision or process/remote result using an independent
observation, correlate it with the original turn, effect and call IDs, then use
the existing owner's `record_observation` to append explicit reconciliation
evidence. Inspect `recover()` and the original records first: a lost write
acknowledgement may mean the observation already committed. Never overwrite an
observation, blindly redispatch, or infer remote completion from grant receipts.
If an admission write is itself unknown, reconcile that auxiliary record too.
Reconciliation does not replay an old call; deliberate later work is a new call
with current preconditions and explicit authority.

Select a complete `TurnStore.recovery_page` row under caller serialization, then call
`tools.inspect_admission(row, turn_id=turn_id, effect_id=effect_id, max_effects=32)`.
The detached report preserves original spelling, identities and the historical receipt: `receipt_only`,
`admission_pending` and `admission_observed` all return `await_readback`, with an optional `admission_effect_id`.
Missing, stale, foreign, inconsistent or changed-binding evidence refuses without authorization or execution.
Opaque bindings have no 512-character limit; both stream-limit variants are checked; unobserved diagnostics stay unknown.
Serialize with execution: stores are not one snapshot, and later target/grant changes settle neither obligation.

For read-only lookup, reopen both `TurnStore` and `GrantStore` with `read_only=True`.
Like direct calls, streamed calls remain identifiable if only `WorldTool.description`
changes (for example, `Read version` becomes `Read CI version`). Inspection uses the
nonblank description saved in the proposal and checks the entire original catalogue
against every recorded model request. The operation, binding, parameter schema
(including nested descriptions), effect and exact arguments must still match the grant.
Finding the admission neither settles the read nor authorizes a resend.

## Verification scope

From the repository root, with the configured Python environment:

```text
python -B -m pytest tests/test_world_tools.py -q -o pythonpath=src
python -m pytest tests/test_world_tools.py tests/test_streaming_store.py -q -o pythonpath=src
```

The suite uses real SQLite reopen/readback, `ScopedFiles`, temporary file edits
and a real bounded verification child, with deterministic model/provider fixtures.
It checks exact refusal receipts and model continuation requests, effect counts,
pre-dispatch durability from a separate connection, expired/revoked/one-use grants,
argument/schema/binding changes, stale revisions, failed observers/persistence,
claims surviving a failed admission journal write, and ambiguous process
completion before and after target changes/reopen. Revision changes after the
last preflight exercise the native edit/process guards, exact refusal output,
zero consequences and durable settlement after reopen. Claim-only recovery checks
stale, current and replacement authority, explicit file readback, and a deliberate
new authorized edit after reconciliation.
Signature regressions check missing/extra arguments, overridden partial
invocation and outer defaults through `TurnRunner`, unused denied grants,
settlement after reopen, and a provider `TypeError` after a real file write that
keeps the original effect unknown and prevents replay.
Snapshot regressions cover the pre-store 1,200-level dispatch failure, inclusive
depth/node accounting over complete schemas/scopes/envelopes, compact shared
graphs rejected before expansion, cycles, unused grants and unchanged evidence
after SQLite reopen, and Unicode/exact-value scope digest compatibility.
Streamed composition checks use real loopback SSE, SQLite grants/turn records
and a pinned UTF-8 passage. They compare both actual POST bodies, handler count,
original model/tool evidence, the consumed grant receipt and atomic publication
after reopen. Real-file acknowledgement loss and a SQLite trigger rejecting
admission persistence establish one and zero consequences respectively, retained
unknown effects, cross-runner fences and explicit reconciliation without replay.
Fixture-provider evidence establishes composition protocol behavior, not live
model competence or production provider conformance. Production adapters require
their own root/revision/process qualification, followed by combined installed
product verification with the selected bindings.
Cancellation checks deterministically stop dispatch, grant selection, committed
admission and the final lifecycle clock callback; they count provider entries
independently and reopen both SQLite stores. Shared-token streaming retains the
original stream, admission, refusal and publication uncertainty. A provider that
requests cancellation before a real edit and lost acknowledgement stays fenced
after reopen. An isolated installed-wheel subprocess verifies admission
cancellation, literal byte preservation and durable receipts outside the checkout.
