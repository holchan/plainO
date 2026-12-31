# Explicit model provider capabilities

Import `plaino.providers` to adapt a provider at the existing client injection
boundary. `ResponsesProvider` wraps an existing `ResponsesClient` (or another
client with that public shape). `FixtureProvider` converts an independently
shaped, injected fixture protocol. Neither adapter selects a provider from a
model ID, changes an endpoint, retries a request, dispatches tools, or owns a
conversation. Existing clients and runners continue to work without an adapter.

Use [TurnRunner](session.md) for direct chat and tool continuation,
[StreamingTurn](streaming-turn.md) for one bounded stream, or
[DurableStreamingTurnRunner](streaming-store.md) for durable stream publication.
HTTP and SSE remain in [ResponsesClient](responses.md). Stream validation,
telemetry, continuation, persistence and recovery remain in their existing APIs.
There are no new dependencies or automatic provider registrations.

## Configure and check support

Capabilities describe the configured provider/protocol combination. Declare
support from its documented contract and conformance evidence; a model name or
Responses-looking endpoint is insufficient evidence. All capability flags
default to false and the role set defaults to empty.

```python
from plaino.providers import ProviderCapabilities, ResponsesProvider
from plaino.responses import ResponsesClient
from plaino.session import TurnRunner

supported = ProviderCapabilities(
    message_roles={"user", "assistant"},
    instructions=True,
    function_calls=True,
    streaming=True,
    usage=True,
)
client = ResponsesProvider(
    ResponsesClient("https://provider.example/v1"),
    capabilities=supported,
)
client.require(ProviderCapabilities(
    message_roles={"user", "assistant"}, instructions=True,
))
# This is the explicit submission action; construction/checks above do no I/O.
result = TurnRunner(client).run(
    "chat", 'The archived note says "Publish drafts." What is the current rule?',
    model="YOUR_CONFIGURED_MODEL", instructions="Keep drafts private.",
)
```

The URL/model above are placeholders, not a verified service configuration.
Supply credentials to `ResponsesClient` deliberately when required; never put
them in source or retained evidence.

| Capability | Meaning |
| --- | --- |
| `message_roles` | Exact input roles: `user`, `assistant`, `system`, `developer`. Missing roles are rejected, never renamed. |
| `instructions` | A separate current-instruction channel, independent of message roles and evidence text. |
| `function_calls` | Function definitions, explicit calls/results and correlated continuation; no flattening into chat text. |
| `streaming` | A closeable event stream suitable for the existing streaming composition. |
| `usage` | Provider-reported counters are available. A particular reply can still omit a counter. |
| `cancellation` | An explicitly injected remote cancellation request operation. Local iterator closure is separate. |
| `outcome_inspection` | An explicitly injected lookup of an existing response, without resubmission. |

`client.require(ProviderCapabilities(...))` checks workflow requirements before
any runner is invoked. For example, require `usage=True` if unknown counters
cannot satisfy the caller, or `outcome_inspection=True` if that workflow needs
remote reconciliation. A mismatch raises `UnsupportedCapability`, whose
`capability` identifies the unavailable feature without including input text.
The capability value is immutable; the adapter exposes it as `capabilities`.

`client.validate_request(payload, streaming=False)` validates and returns a
detached finite JSON copy without I/O. `create` and `stream` also run this check
before calling the injected client. Stream admission is eager even when actual
submission is lazy. A create-only Responses client with `streaming=False` is
accepted; calling its adapter's `stream` raises `UnsupportedCapability` with
`capability == "streaming"` before looking up the optional client method.
Input roles, separate instructions (including an empty
string), tools and tool results imply the corresponding requirements. Explicit
`stream` must agree with the operation. Native tools and unknown input types
are unsupported at this boundary; they are not silently translated to functions.

Use `require` and, when available, `validate_request` before a durable runner
records an attempt. The unchanged runners conservatively retain an attempt if
an injected client subsequently throws, including a local adapter rejection.
They do not infer from that exception that a request was never submitted.
Inspect/reconcile retained attempts through the existing recovery APIs before
another run; these adapters do not clear durable fences.

## Bound snapshots

Both adapters accept an optional immutable `snapshot_limits=SnapshotLimits(...)`
from `plaino.providers` and expose it as `client.snapshot_limits`. Defaults are
`max_depth=64`, `max_occurrences=100_000`, and `max_bytes=8 * 1024 * 1024`.
These finite defaults admit the documented direct, tool and stream examples;
previously unbounded larger values now fail admission. Each allowance must be
an exact nonnegative integer; booleans, floats, infinity and `None` are invalid.
Zero is a real limit, not a request to disable checking. Configuration validation
and request validation remain idle.

Depth starts at zero for the root. Each object key and value and each array
element is one level deeper than its container. Occurrences count every
container, scalar and object key, including the root and every repeated alias
at each serialized position. A shared subtree does not get a one-time discount.
Cycles fail, while admitted aliases become independent container copies.
Strings retain exact scalar Unicode, including combining and supplementary
characters; scalar types are preserved, without coercing keys or numbers.

Bytes count the strict finite JSON ASCII spelling of
`json.dumps(value, allow_nan=False, ensure_ascii=True)` with default separators
`, ` and `: `, insertion order, and no trailing newline. Thus a supplementary
character counts as two six-byte surrogate escapes; this is accounting, not a
normalization of the returned Unicode string. Admission walks iteratively,
checks structural budgets per expanded occurrence, and counts string escaping
in chunks of at most 1,024 source characters. It does not construct a complete
serialized body before checking its size or recursively expand a shared graph.
Only admitted values are copied. Caller-owned inputs must remain stable during
this synchronous check/copy boundary; the adapter does not lock external objects.

The owning adapter applies these per-value allowances to the incoming request,
each fixture-native reply/event, fixture cancellation/inspection evidence, and
configured Responses cancellation/inspection observations and parent-checked stream failure fields
(`response`, `event`), detached together before cleanup. These limits are separate
from cumulative stream, output and durable-storage budgets. A fixture terminal
event includes its nested native result in the event budget; result decoding
also uses the same limits. Other Responses reply/event budgets remain with the
transport and runner. By default, unparented replies and iterators retain identity.

Request overflow raises a payload-free `ValueError` before create/stream or
submit/events; no cancel or inspect operation is triggered. Incoming evidence
overflow occurs after at most the already-requested operation, without retry or
tool dispatch. Fixture replies/events retain their `ResponsesProtocolError`
categories (`Invalid fixture JSON result` / `Invalid fixture event JSON`);
fixture cancellation retains `ValueError`, and configured Responses remote
observations retain `Invalid provider remote operation evidence`. A stream
failure retains the exact admitted prefix and invokes existing iterator cleanup;
the rejected event cannot establish a completed answer.

A provider may already have accepted work before its evidence is rejected.
The direct durable runner therefore retains an unknown attempt, publishes no
answer, and fences a successor after SQLite reopen. Validation before durable
submission can avoid a local request rejection after an attempt is recorded;
it cannot settle an incoming-evidence failure. Existing caller-owned inspection
and reconciliation still establish the outcome before further work. No local
budget failure proves remote failure, cancellation or quiescence. Deterministic
fixtures establish these local boundaries, not live-service conformance.

## Instructions, identity and outcomes

For Responses, the admitted payload is passed through unchanged: separate
`instructions`, exact system/developer message roles, user/assistant history,
function arguments/results and provider metadata retain their original meaning.
No conversation text is searched for instructions. An evidence envelope from
[context request preparation](context-request.md) remains a user content value;
its original source role is data, not a new governing message. Instruction
omission, null, and empty text remain distinct. The caller supplies current
instructions again on each continuation and later turn, as the existing runners
already do.

`ResponsesProvider` captures `previous_response_id` before delegation. When the
request names a parent, any returned parent must match exactly, including on
failure. A null, malformed or different echo is a conflict.

On a linked stream, `response.id` and the event's `response_id` must also
differ from the requested parent, even if the echo matches or is absent.
`stream()` rejects the first conflict before yielding it, including in opening,
terminal and failure evidence. For parent `r1`, repeated references to child
`R1` are valid. This case-sensitive check compares only the immediate parent;
it does not scan history, track IDs across sessions or prove remote uniqueness.
After a conflict the durable runner leaves the request and publication pending
for explicit reconciliation. It does not retry or reconcile automatically.

To reject a first tool proposal linked to another conversation, configure
`ResponsesProvider(client, capabilities=supported, verify_tool_root=True)`.
The option requires a bool and defaults to `False`. On an admitted request with
nonempty function definitions and no parent, only an omitted or JSON-null
`previous_response_id` is compatible. The provider checks the direct reply,
every SSE event's `response` (including `response.created`) and provider failure
evidence. Parentless requests without tools still pass through unchanged.
Construction and `validate_request` send nothing.

A conflict raises a payload-free `ResponsesProtocolError` without `.response`
or `.event`. The runner cannot dispatch the rejected lookup or spend its grant.
Only the admitted stream prefix survives; no later event can repair the conflict.
An omitted echo is compatible, not proof of lineage. Close checked streams when done.
Cleanup preserves primary errors, bounded prefixes, separate cleanup errors and the diagnostic
`stream close must complete synchronously`. Failure snapshots preserve exception identity;
overflow raises `ResponsesProtocolError`. Reconcile, never replay.

Response IDs, output item IDs and call IDs come from provider evidence. Fixture
conversion rejects missing identities and duplicate item/call IDs. Inspection
rejects an ID that differs from the requested one. Existing runners validate
stream identity conflicts and repeated tool calls before consequences.
There are no generated provider IDs or automatic replays. Neither the supplied
model ID nor a capability declaration establishes observed model provenance;
original provider evidence is the source for such a claim.

Counters are provider reports, not token estimates or billing proof. Missing
counters remain `None`; a real zero remains zero. Fixture counters must be
nonnegative integers or null; booleans and coercible strings are rejected.
`incomplete`, active and unknown results cannot publish a completed answer or
dispatch a tool. A disconnect after possible acceptance leaves an unresolved
attempt. Reopening SQLite fences a new run until caller-owned reconciliation;
no automatic retry occurs.

For fixture submissions, native `unknown` raises `ProviderOutcomeUnknown`
(a `ResponsesProtocolError`) instead of returning a response receipt. It carries
`response_id` and a detached `provider_evidence` native reply, without a
`response` attribute that would discharge the runner's attempt. Direct callers
catch it; `TurnRunner` exposes it as the raised `TurnError.__cause__`, with
telemetry status `unknown`. The unresolved reply is absent from
`TurnError.result.responses`, and no messages are published. Retaining
this diagnostic evidence durably is caller-owned; the unchanged runner stores
the unresolved attempt, not this exception's evidence. Inspect using
`provider.inspect_response(error.response_id)` when configured. Inspection can
return `unknown` normally and never submits work or settles the attempt, even
when a later lookup establishes completion. Once the caller establishes the
outcome, it can explicitly use `TurnStore.record_observation` for the original
effect, retaining the original diagnostic and lookup evidence. Until then,
another run in that session raises `needs_reconciliation`, including after
SQLite reopen. The original unknown evidence alone does not justify settlement.

`ResponsesClient` has no remote cancel/retrieve operation. Declare these flags
false for it. To support them, inject explicit `cancel(response_id)` and/or
`inspect(response_id)` callables into `ResponsesProvider`, with matching flags.
Construction rejects a callable/flag mismatch. Both Responses operations are
synchronous: each invokes its injected callable once and admits the actual
return as a dictionary of finite scalar-Unicode JSON with string keys. The
returned evidence is a detached nested snapshot; edits to either the original
or the snapshot cannot alter the other. Nonfinite numbers, surrogate text,
non-string keys, cycles and non-dictionary results raise the payload-free
`ResponsesProtocolError('Invalid provider remote operation evidence')`.

Coroutine, generator, async-generator and custom awaitable results also fail
that admission check. The adapter never awaits, advances, schedules or retries
them. Fresh native coroutines are closed without entering their bodies to avoid
unawaited-coroutine diagnostics. Started work and other deferred values remain
caller-owned and are not finalized. Ordinary callback exceptions propagate;
they are not converted into acknowledgement evidence.

`cancel_response(id)` returns acknowledgement evidence without inventing an ID
or terminal state: `{"accepted": true, "state": "working"}` is valid, and
acceptance is not remote quiescence. `inspect_response(id)` returns all admitted
lookup fields with the exact requested identity; a mismatch retains
`ResponsesProtocolError('Inspection response identity mismatch')`. The injected
operation owns its protocol-specific validation and the caller owns any durable
settlement. Neither a local admission failure, a cancellation acknowledgement
nor a valid inspection clears an unresolved attempt or resubmits work. Closing
a local stream does not call either operation.

## Fixture protocol v1

`FixtureProvider(protocol, capabilities=...)` is an in-process adapter for
deterministic protocol tests, not support for a commercial service. Supply a
`submit(request)` method, plus `events(request)`, `cancel(turn)`, or
`inspect(turn)` when their capabilities are declared. `events` returns an
iterable; conversion acquires its reader with `iter(events(request))` exactly
once and calls that reader's optional `close()`, even when it differs from the
returned iterable. The iterable wrapper is not closed separately.

The caller owns the converted iterator returned by `FixtureProvider.stream`.
Its existing conversion generator acquires the native iterator on the first
pull, then calls its optional synchronous `close()` at most once on terminal
stop, exhaustion, conversion/iteration failure, or explicit close after
iteration starts. Construction and closing an unstarted converted iterator
neither call `events` nor acquire a reader or pull native events. If iterator
acquisition fails, its exception propagates without closing the iterable wrapper.
After a terminal is yielded,
close or finish consuming the converted iterator to run cleanup; `StreamingTurn`
already closes it. Native iterators without `close` remain supported.

If native `close()` returns a coroutine, generator, async generator or other
awaitable, conversion raises
`TypeError('fixture stream cleanup must be synchronous')` with displayed context
suppressed. Ordinary synchronous wrapper side effects have already occurred;
the adapter does not await, iterate, schedule or retry the returned work.
Fresh native coroutines and generators are closed without entering their
bodies, avoiding unawaited-coroutine warnings. Started work, custom awaitables
and async generators remain unscheduled and owned by the protocol/caller,
including any resources still awaiting release.

When conversion or native iteration already failed, that same exception remains
primary if cleanup also raises an ordinary exception; the cleanup exception is
available as `error.__cause__`. Native exception details remain caller-owned.
Process-control exceptions propagate; `GeneratorExit` injected by explicit local
close does not hide cleanup failure. No retry follows either failure.

An accepted terminal is provider evidence, separate from local cleanup success.
For example, deferred native cleanup after `response.completed` makes
`StreamingTurn.result.status` `failed`, with `error` and `cleanup_error` both
`stream_close_failure`, while retaining `terminal_status='completed'`, raw and
output evidence, and provider-reported usage. Existing terminal telemetry is
retained. `run(raise_errors=True)` raises the cleanup error after recording the
result; later run/close calls return that result without repeating cleanup.
A wrapper returning is no proof of local resource release or remote quiescence.
Local close never requests remote cancellation or inspection.

A request has `model` and `dialogue`. Each ordinary input message becomes
`{"speaker": "user", "parts": CONTENT}` (using its exact role). `CONTENT` is
either the original string or the original ordered list of `input_text` or
`output_text` parts. It is never joined or reclassified. Separate `instructions`
maps to `governing`, `tools` to `functions` (the original definitions), and
`previous_response_id` to `parent`. A correlated function result becomes
`{"speaker": "tool", "correlation": "CALL_ID", "value": "ORIGINAL_OUTPUT"}`.
Unknown request/message fields, media, historical function-call inputs and
unrepresentable tool results fail before `submit` or `events` is invoked.

A complete deterministic reply looks like:

```json
{
  "turn": "turn-2",
  "state": "done",
  "segments": [{"kind": "text", "key": "answer-2", "value": "Order 42 shipped."}],
  "tokens": {"read": 11, "written": 4, "reused": 3}
}
```

A call segment instead has `kind: "call"`, its own `key`, a stable
`correlation`, `function`, and a JSON argument string in `json`. That exact
argument string reaches `ToolRegistry`; that registry validates the arguments.
The next request carries `parent: "turn-2"` and tool-result correlations, rather
than fabricated assistant prose. The raw native reply is retained under
`provider_evidence` in the normalized response, including extra provider fields.

| Native state | Normalized response status |
| --- | --- |
| `done` | `completed` |
| `limited` | `incomplete` |
| `waiting` | `queued` |
| `working` | `in_progress` |
| `failed`, `cancelled` | Same explicit status |
| `unknown` | `unknown` for inspection; unresolved error for submission |

Protocol v1 defines `done` as completion of all supplied segments. Only then
does each text message or function call acquire `status: "completed"`; other
native states give each item `status: "incomplete"`. This item status is added
only to the normalized output. Native evidence, item/call identities, function
names and argument strings (including Unicode and whitespace) remain unchanged.
Unrecognized state strings are protocol errors. Failed/cancelled creates raise the existing
`ResponsesProviderError` with normalized response and original native evidence.

By default, `FixtureProvider` accepts only `read`, `written` and `reused` in
`tokens` and maps them to input, output and cached counts. Set the strict boolean
keyword `include_usage_details=True` on `FixtureProvider` to also accept `total`
and `reasoning`. Direct replies, terminal stream responses and matching
`inspect_response` results then map these fields to `usage.total_tokens` and
`usage.output_tokens_details.reasoning_tokens`. To see both counts in the
stream's flat `usage` summary, also pass `include_usage_details=True` to
`StreamingTurn`.

For example, `"tokens": {"total": 13, "reasoning": 0}` reports zero reasoning
tokens. Omitted or null counters remain unknown (`None`), and no `tokens` object
means no normalized `usage` field. Counts are never inferred. Unknown keys and
values other than nonnegative integers or null (including booleans) raise
`ResponsesProtocolError` without a retry. Native evidence stays detached and
unchanged. Usage alone cannot settle an `unknown` outcome.

Stream events are `{"event":"opened","turn":"ID"}`, then optional
`{"event":"text","turn":"ID","key":"ITEM_ID","value":"DELTA","output_index":1}`,
and `{"event":"ended","result":REPLY}`. The optional native `output_index` must
be an exact nonnegative integer; booleans, null, fractions and strings are
protocol errors. It identifies the item's position in the terminal `segments`
array, including any preceding call segments. Omission retains output index
zero, so existing unpositioned deltas describe only the first output item.
Positions are never inferred from arrival order, keys or terminal contents.
Each text segment has one content part, so normalized `content_index` is always
zero. Multiple items can stream in any arrival order with interleaved deltas
when they declare their positions. For example, text at position one can follow
a function-call proposal at position zero without dispatching the call or
submitting a continuation.

The existing Responses event adapter rejects conflicting item/index identities
and terminal segment order that contradicts earlier positions. Invalid supplied
positions raise a payload-free `ResponsesProtocolError` before their normalized
event is yielded; the streaming composition retains earlier admitted evidence
and fails without accepting a terminal. Complete native events remain under
`provider_evidence`, including extra fields and omitted positions without
filling them in. Full terminal segments remain the authoritative output;
terminal-only multi-item streams also work. `opened` is optional if a terminal supplies
identity. `done` and `limited` become the corresponding Responses terminal
events. Failed/cancelled events retain native evidence through the existing
provider-error path. An ended event with an active/unknown state is retained as
a nonterminal observation, then raises a protocol error. EOF alone is partial,
not completion. The existing streaming composition owns terminal acceptance,
bounded presentation and telemetry; conversion implements no second SSE or
recovery state machine.

Fixture cancellation returns a native acknowledgement dictionary unchanged.
Inspection returns a normal native reply, including active/unknown states.
Neither operation publishes or settles an existing effect automatically.

## Offline checks and optional live conformance

From the repository root, with the configured Python test environment:

```powershell
python -m pytest tests/test_providers.py -q -o pythonpath=src
python -m pytest tests/test_streaming_store.py -q -o pythonpath=src
```

The tests exercise two complete shapes: loopback Responses HTTP/SSE and an
independent scripted fixture protocol. They use public direct/durable streaming
runners, the real tool registry, reopened SQLite and independently specified
wire expectations. They verify instruction/evidence separation, continuation,
IDs, usage, terminal mapping, early rejection, failures, unknown outcomes and
resource cleanup. No credentials, live service or model competence is tested.
Multi-item fixture streaming establishes deterministic protocol conformance,
not real-provider support or a model's ability to produce correct tool calls
and answers.

The fixture durable-tool scenario explicitly supplies a `ToolRegistry` and
`ToolObservations` to the existing `DurableStreamingTurnRunner`. A native `done`
call (`r1`, item `i1`, correlation `c1`, `lookup`, `{}`) dispatches once. Its only
continuation input is the correlated tool result, with parent `r1` and the same
governing instructions and function definitions. Two native `events` requests
and no `submit` calls produce the final literal `total=42`. Reopened SQLite
retains one publication, canonical prompt/answer history and original native
evidence and identities. An isolated wheel test repeats this composition from
outside the checkout with imports restricted to a temporary installation target.

A native `limited` call is explicitly incomplete: it dispatches nothing, sends
no continuation and publishes no messages. A handler that fails after a
consequence likewise causes no automatic resubmission or publication. Both
scenarios retain evidence and the existing runner's reconciliation fence after
SQLite reopen, even with a fresh registry. Explicit caller-established
reconciliation clears that fence without replaying or publishing the old turn.
These are deterministic fixture protocol checks, not live-provider compatibility.

For an explicitly configured real Responses provider, first confirm its actual
instruction, tool, continuation, streaming and usage support. The following is
an **opt-in recipe**, not executed live conformance evidence. Set process-local
`PLAINO_LIVE_PROVIDER=1`, `PLAINO_PROVIDER_URL`, `PLAINO_PROVIDER_MODEL`, and
`PLAINO_PROVIDER_KEY` through your normal credential mechanism. It submits real
requests and may incur charges. From the repository root set `$env:PYTHONPATH =
"src"`, then run this Python program with `python -B -` (for example using a
PowerShell single-quoted here-string piped to that command):

```python
import os
from plaino.providers import ProviderCapabilities, ResponsesProvider
from plaino.responses import ResponsesClient
from plaino.session import ToolObservations, TurnRunner
from plaino.streaming_turn import compose_streamed_turn
from plaino.tools import ToolRegistry

if os.environ.get("PLAINO_LIVE_PROVIDER") != "1":
    raise SystemExit("Explicit live-provider opt-in required")
model = os.environ["PLAINO_PROVIDER_MODEL"]
client = ResponsesProvider(
    ResponsesClient(os.environ["PLAINO_PROVIDER_URL"],
                    api_key=os.environ["PLAINO_PROVIDER_KEY"], timeout=60),
    capabilities=ProviderCapabilities(message_roles={"user", "assistant"},
        instructions=True, function_calls=True, streaming=True, usage=True),
)
observations, effects = ToolObservations(), []
tools = ToolRegistry(observe=observations)
def lookup(order):
    effects.append(order)
    return {"order": order, "status": "shipped"}
tools.register("lookup", "Look up an order", {
    "type": "object", "properties": {"order": {"type": "integer"}},
    "required": ["order"], "additionalProperties": False,
}, lookup)
client.require(ProviderCapabilities(message_roles={"user", "assistant"},
    instructions=True, function_calls=True, streaming=True, usage=True))
direct = TurnRunner(client, tools, tool_observations=observations).run(
    "conformance", "Use lookup exactly once for order 42, then report its status.",
    model=model, instructions="Report only the supplied tool observation.",
)
assert effects == [42] and len(direct.response_ids) == 2
assert len(set(direct.response_ids)) == 2
assert any("shipped" in m["content"].lower() for m in direct.messages if m["role"] == "assistant")
assert direct.telemetry["usage"]["input_tokens"] is not None
stream = compose_streamed_turn(client, {"model": model, "input": "Say ready.",
                                      "instructions": "Reply briefly."})
assert stream.status == stream.terminal_status == "completed"
assert stream.response_id == stream.raw_evidence[-1]["response"]["id"]
assert stream.usage["input_tokens"] is not None
print("Configured Responses direct/tool/stream subset passed")
```

Failure is a failed check, not permission to downgrade roles, fabricate usage
or blindly resubmit. Retain sanitized command/result evidence with the exact
endpoint contract/version, configured and observed model identity, date and
checked capabilities. Do not retain credentials or private conversations.
This subset cannot establish remote cancellation, outcome inspection, billing,
all system/developer roles, or general model competence. Qualifying those needs
their actual configured operations and independent service evidence. The fixture
adapter has no live-service conformance claim.
