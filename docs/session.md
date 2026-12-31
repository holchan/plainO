# Direct conversational turns

`plaino.session.TurnRunner(client, tools=None, store=None, *, tool_observations=None,
clock=time.monotonic, include_usage_details=False)`
owns one synchronous model/tool continuation. `run(session_id, user_input, *, model="gpt-4.1",
instructions=None, prepared_context=None, authority=None, max_context_chars=1000000,
max_tool_rounds=8, cancel=None, assistant_history="all_responses")` sends ordinary chat with one `client.create(payload)`
request. It does not construct a workflow or extract memory. Construction and
obtaining tool definitions do not execute work; calling `run` does.

This minimal example uses an explicit deterministic provider boundary:

```python
from plaino.session import TurnRunner

class ExampleClient:
    def create(self, payload):
        return {
            "id": "example-response", "status": "completed",
            "output": [{"type": "message", "role": "assistant", "content": [
                {"type": "output_text", "text": "Hello"},
            ]}],
        }

runner = TurnRunner(ExampleClient())
result = runner.run("chat", "Hi", model="example-model")
assert result.messages[-1] == {"role": "assistant", "content": "Hello"}
assert result.telemetry["response_count"] == 1
```

## Contradictory completion

A new `status="completed"` response is contradictory if `incomplete_details`
is anything other than missing or JSON null (including `{}`, `false`, `0`, `""`
and arrays). `TurnRunner` first retains its detached original model observation,
then raises `TurnError(code="invalid_response")` before attempting a function
call, consuming a grant, continuing or publishing. Telemetry is not completed;
earlier published history is unchanged. The response is not rewritten into a
partial answer. Genuine incomplete responses retain their existing semantics.
Inspect retained attempts before resubmitting; use the existing explicit
reconciliation path for unresolved effects, not an automatic retry.

Each completed model reply in one `TurnRunner.run` must have a distinct
nonblank `id`. The runner compares exact strings across all rounds, separately
from tool call IDs. A matching or omitted `previous_response_id` does not make
reuse valid. For example, if a second reply repeats `a` and requests another
read, both replies remain in the journal but `invalid_response` stops the turn
before the second attempt or grant selection. The first read and its claim
remain recorded. A repeated-ID text answer is not published either.

An unpublished prepared turn still blocks new submissions after reopen. Inspect
the retained observations and reconcile explicitly with `TurnRunner.reconcile`
before sending new work. Reconciliation does not replay reads or add the
disputed reply to history. A separate run may use the same response ID.

## Explicit current instructions

Pass `instructions: str | None = None` separately from ordinary user text:

```python
runner.run("chat", "Where do drafts go?", instructions="Keep drafts private.")
runner.run("chat", "Apply the correction.", instructions="Keep drafts in the review folder.")
runner.run("chat", "Continue.")  # instructions omitted, even after earlier rules
```

`None` preserves the default request shape: there is no `instructions` field.
An empty string explicitly sends `instructions=""`. Every supplied string is sent
exactly in the separate Responses field, with no normalization or synthesized
system/developer message. The value belongs to this invocation and is resubmitted
in **every** model request within it, including tool continuations using
`previous_response_id`. A later invocation must explicitly supply its current
instructions again; it may replace or omit them.

String subclasses, including `enum.StrEnum` constants, are captured once as
built-in text at admission, before validation or clock/store access. Their exact
string contents are used; overridden display and iteration methods are not called.

The proposal and every model attempt's `arguments` retain the exact submitted
field as original request evidence. This adds no canonical conversation message.
Earlier receipts and user/assistant text quoting a rule are ordinary history,
never a source of current instructions. The caller owns the authenticity and
currentness of the supplied rule; wire submission does not establish that a model
followed it. Editing or preparing a rule alone submits nothing.

For example, compose explicit adoption and correction locally, then pass only the
prepared instruction string into the existing runner:

```python
from plaino.authority import Authority, adopt, propose
from plaino.context import Record, Source, assemble, select
from plaino.context_request import prepare_context_request

former = Record(Source("chat", "policy", "1", "user"), "Publish drafts.")
corrected = Record(Source("chat", "policy", "2", "user"), "Keep drafts private.")
decision_record = Record(Source("chat", "decision", "1", "user"), "Adopt this rule.")
decision = select(decision_record, start=0, end=len(decision_record.text))
authority = Authority("chat")
for original in (former, corrected):
    passage = select(original, start=0, end=len(original.text))
    authority = adopt(authority, propose(authority, "storage", passage),
                      decision=decision, current_record=original)

items = assemble("chat", instructions=authority.instructions, max_items=1, max_bytes=100)
prepared = prepare_context_request("chat", items, model="example-model",
                                   max_items=1, max_bytes=1000)
assert prepared.payload == {"model": "example-model", "instructions": "Keep drafts private.", "input": []}
assert prepared.provenance[0].source == corrected.source
# Everything above is local preparation. This call explicitly submits a new turn.
result = runner.run("chat", "Where do drafts go?", model="example-model",
                    instructions=prepared.payload["instructions"])
```

Original records, authority decision history and `prepared.provenance` remain
caller-owned. This instruction-only handoff does not retain the builder's
provenance. Use the complete prepared-context API below to submit selected
evidence and preserve its provenance with the request.

Instructions are validated before a clock sample, store access, tool definitions
or provider call. Nonstrings other than `None` raise a fixed, payload-free
`TypeError`; any surrogate code point, including adjacent Python high/low units,
raises a fixed, payload-free `ValueError` without displayed payload-bearing
exception context. Rejection creates no proposal, attempt or observation,
consumes no tool identity and leaves prior history intact. Empty text, whitespace,
controls, supplementary characters, combining sequences and literal backslash-u
text are preserved exactly.

An ambiguous request retains its original instructions and blocks a later run,
even one supplying a different rule. Caller-owned reconciliation establishes the
earlier outcome; it never resends the old request, publishes an unaccepted answer,
or settles tool effects automatically. Only a deliberate later `run` submits its
newly supplied instructions.

## Submit complete prepared context

Pass a `PreparedConversationContext` from
[`prepare_conversation_context`](conversation-context.md), together with the
current `Authority` snapshot. Preparation remains local; only `run` submits.
The same optional keywords work on the durable streamed runner.

```python
from plaino.context import Passage
from plaino.context_budget import OptionalEvidence
from plaino.conversation_context import ConversationBinding, prepare_conversation_context

# Reuse the explicitly adopted authority and deterministic runner above.
current = Passage(Source("chat", "draft", "edit-1", "user"), 0, 19, "Where do drafts go?")
selected = Passage(Source("archive", "artifact", "r1", "assistant"), 7, 22, "Publish drafts.")
prepared = prepare_conversation_context(
    ConversationBinding("chat", "chat", authority.revision), authority=authority,
    current_input=current, selected=(OptionalEvidence(selected),),
    model="example-model", max_items=10, max_bytes=1000, max_request_bytes=10000,
)
result = runner.run("chat", current.text, model="example-model",
                    prepared_context=prepared, authority=authority)
```

The runner validates and detaches one submission snapshot before clock, store,
tool-definition or provider access. Session, model, current input, project and
authority revision must match. Instructions, original source passages, origins,
provenance and the complete payload must agree with preparation against the
supplied authority, including its actual current rules. Edited payloads and
same-revision authorities containing different rules are rejected. Supplying
`instructions` alongside `prepared_context` is an error. Reprepare after edits;
no rule is silently replaced or normalized.

Load current authority at this consumption boundary, for example with
`GoverningStore.load`. This API checks that supplied immutable snapshot, not a
database secretly reopened by the runner. It cannot discover an authority change
the caller has not loaded, and does not provide a lock against concurrent edits.
Once captured, the same instructions govern every model/tool continuation in this
invocation. Revalidate consequential tool effects against actual current state.

The prepared input is complete: selected evidence envelopes (with identity and
ranges), required effect facts, selected chronological recent messages, then the
current user input. The runner neither prepends stored history nor appends the
input again. A current-input passage also supplied as recent history is rejected.
The caller owns the chosen recent window and stable source identities. Default
chat still expands stored history when no prepared context is supplied.
Publication adds only this turn's user/assistant messages, once; selected evidence
and prepared recent messages are not copied into canonical history. Later ordinary
turns do not inherit the earlier evidence or instructions automatically.

Prepared direct proposals use `plaino.session.proposal/1`, with `request` holding
the actual initial request (including explicitly configured tools) and `context`
holding `plaino.conversation.submission/1`. That detached context contains the
binding, original source provenance/ranges, origin labels and exact prepared
request. It records admitted inputs, not omitted candidates or authority decision
history. Every model attempt separately retains its complete request. None of the
local metadata enters the provider input; current rules use `instructions` and
evidence retains preparation's JSON text envelopes. Default proposals keep their
existing request-only format.

`max_context_chars` bounds the compact ASCII-escaped JSON submission and complete
proposal, including repeated request framing and provenance. Preparation's UTF-8
and token limits still apply at preparation time. Submission additionally admits
at most 4096 context items, depth 64 and 200000 JSON nodes, rejecting overflow
before persistence or dispatch. This bound covers initial context, not later
tool outputs or provider responses. No evidence is silently dropped to fit.

An unpublished prepared direct proposal fences both runners even when all model
observations committed, including a failed publication or a crash after the last
receipt. Inspect `store.recover(session_id)` and its events; the base store may
label an all-observed unpublished proposal `proposed`, while runner admission
still requires reconciliation. Record actual provider/tool/publication facts
explicitly after inspection:

```python
runner.reconcile("chat", pending_turn_id, {
    "provider_lookup": "Receipt established; no outstanding provider work.",
    "local_readback": "No published assistant record.",
})
# Only a deliberate new invocation sends again.
runner.run("chat", "Continue with a new question.", instructions="Keep drafts private.")
```

`TurnRunner.reconcile` accepts only an unpublished prepared direct turn in the
given session and a nonempty JSON evidence object, bounded to 1000000 characters.
Its unknown marker fences admission throughout observation writes; only the final
`plaino.session.reconciliation/1` receipt clears the prepared-proposal fence.
Invalid evidence writes nothing. Failed writes can leave the marker unknown;
inspect durable readback before continuing reconciliation. It never resubmits
old effects, publishes retained output or verifies caller-established facts.
The streamed runner retains its own existing `reconcile` API and recovery fences.
Serialize runs/reconciliation within a session; no session lease is supplied.

## Published history admission

With default history selection, both direct and durable streamed runners use
`plaino.session.prepare_conversation_history(rows)` before proposing another
turn. It returns detached user/assistant text in stored order, stripping local
IDs. An assistant row whose decoded root object has **any** `schema` member
equal to `plaino.session.turn/1` claims that receipt format, including when
another `schema` member conflicts. Before expanding its `messages`, admission
rejects duplicate decoded object members anywhere in the receipt (even equal
values or escape-equivalent names), nonfinite numbers and strings/keys containing
non-scalar Unicode. `messages` must be a list of objects, each with explicit
`role="user"` or `role="assistant"` and string `content`. Unknown extension
fields are structurally checked but do not enter the request.

Invalid claimed receipts raise the fixed, payload-free
`ValueError("invalid published conversation receipt")`. Decoder exhaustion,
including recursion and numeric conversion limits, has the same private boundary.
Direct `run` retains this cause in its usual `TurnError`; no accepted history
prefix, proposal, model/tool attempt or
publication is returned or written. Store and iterator failures retain their
existing error boundaries. Rejection never repairs storage, reconciles or retries.

Ordinary user rows always remain literal. Plain assistant text, malformed JSON
syntax and decoded JSON without a recognized root schema retain their exact
original spelling, including whitespace and escapes. Nested mentions of the tag
are not claims. Assistant content inside an admitted receipt is text, even when
that content itself contains JSON; it is not recursively expanded. Neither
historical instructions nor metadata/provider receipts become current rules.

This validates decoded structure, not authenticity. A coordinated rewrite to
structurally valid database contents can change admitted history without being
detected. Callers own database integrity and recovery; admission does not verify
agreement among messages, proposals, effects and published evidence.

## Public boundaries

The client implements `create(payload: dict) -> dict`, matching
`plaino.responses.ResponsesClient`. Requests contain explicit model and input
messages. The runner reads prior messages from the supplied store, strips local
message IDs, and adds the submitted user text. A continuation uses the returned
`previous_response_id` and correlated tool outputs. There are no implicit retries.

`run` validates `session_id`, `model` and `user_input` as Unicode scalar text
before calling an injected store, obtaining tool specifications or invoking the
client. Empty user text is valid. Session snapshots recursively reject every
surrogate code point, including dictionary keys and unknown extension fields,
before JSON detachment or retention. Adjacent Python high/low surrogate code
units are rejected rather than combined into a supplementary character. Tool
definitions and the assembled request must pass this boundary before a proposal
is recorded. Rejection preserves caller-owned dictionaries and containers.

Snapshots still require strict JSON types, string keys and finite numbers.
They do not normalize, drop or repair evidence. Supplementary characters,
combining sequences, empty payload strings and literal backslash-u text keep
their exact spelling; retained offsets are unchanged. Admitted snapshots can be
encoded with `ensure_ascii=False`, `allow_nan=False` and strict UTF-8. Invalid
Unicode raises a fixed, payload-free `ValueError` without a displayed underlying
exception chain; failures inside a running turn retain the usual `TurnError`
wrapper with that safe cause.

`tools` implements `specifications() -> list[dict]` and `dispatch(call) -> dict`,
matching `plaino.tools.ToolRegistry`. Its definitions are captured for the turn
and supplied in every model request. Only explicit `function_call` output items
are admitted for dispatch. They require a nonempty `call_id`, nonempty name and
JSON-string arguments; an item `id` is never a substitute correlation ID.
The registry validates schemas, arguments and handler results. Successful values
and validation failures before handler entry feed correlated outputs to the model.
A dispatch result must have type
`function_call_output`, the same `call_id`, and a string `output`.

For tools, explicitly connect a `ToolObservations` bridge to the registry's public
`observe` callback and the runner's `tool_observations` argument. The runner uses
terminal `phase` and `handler_started` facts, never the shape of handler data, to
distinguish success from dispatch failure. A successful handler may return an
`error` object. Missing wiring stops before dispatch; missing or mismatched
terminal evidence after dispatch leaves the attempt unknown and stops the turn.
The bridge's `events()` returns detached snapshots. To retain additional caller
observations, compose a callback that calls the bridge and your observer
synchronously. Do not change registry private state. Serialize access to a
bridge/registry/runner pair; it is not an observer subscription or concurrent router.

After retaining a completed response observation, the runner rejects any
`custom_tool_call` output with the fixed, payload-free
`TurnError("custom tool proposals are not supported", code="unsupported_tool")`.
Its result has `telemetry.status="failed"` and no published messages. This applies
with or without a registry or accompanying assistant text. The whole batch is
rejected before any function call in it can dispatch, regardless of item order;
there is no continuation, automatic retry or custom-tool execution. Ordinary
reasoning items and supported function-call continuation remain usable.

The original proposal, model-request attempt and complete model-response
observation remain retained, including custom call identities and exact input.
The custom proposal is never recorded as an attempted effect. SQLite retains
this evidence across reopen, with no published event or canonical assistant
receipt. An unpublished prepared-context turn keeps its existing reconciliation
fence; rejection does not reconcile it or establish remote completion.

For supported calls, the runner preflights every
function-call envelope and call ID in that response before recording any tool
attempt or dispatching its first call. Missing, blank or nonstring `call_id` or
name, nonstring arguments, and explicitly noncompleted call statuses stop the
whole batch with `invalid_call`. Omitted call status remains compatible. Duplicate
IDs within the batch or collisions with IDs dispatched in earlier rounds of the
same turn stop the whole batch with `duplicate_call`. Diagnostics exclude call
values. The tool-round limit is checked before call preflight.

This preflight checks envelopes and turn-local correlations only: it does not
parse or repair argument JSON, reserve registry identities, or invoke handlers.
Valid batches dispatch in their supplied order with exact original envelopes.
Argument JSON/schema validation and correlated failures before handler entry
remain the registry's responsibility at each explicit dispatch. Cancellation is
still checked at every actual consequence; passing preflight does not waive it.

The real registry additionally fences consumed IDs for its lifetime; the durable
store enforces call-ID uniqueness across its database. A duplicate stops the turn
for reconciliation; it does not produce a replacement success or replay a handler.
Rejection of a later response retains effects and observations already recorded
in earlier rounds. If a new valid call precedes a call with an ID dispatched
earlier, neither call in that batch is attempted. The earlier consequence remains
observed; no rollback is claimed. Rejected batches produce no continuation or
publication, and a later deliberate turn reads only previously published
conversation history.
Mappings of callables and SDK keyword-call conventions are not implicit adapters.

`store` implements the transactional public operations:

| Operation | Meaning |
| --- | --- |
| `messages(session_id)` | Read canonical published conversation records |
| `events(session_id)` | Read ordered proposal/attempt/observation/publication events for admission checks |
| `begin_turn(session_id, turn_id, request)` | Commit the captured initial model request as a proposal |
| `record_attempt(turn_id, effect_id, call)` | Commit an invocation identity and input before external work |
| `record_observation(turn_id, effect_id, result)` | Commit the returned observation before any subsequent work |
| `publish_turn(turn_id, response)` | Atomically publish the final envelope into conversation history |

These match `plaino.store.TurnStore`. With that store, create the session explicitly
before calling `run`. Each `run` owns submission of its user text: do not also call
`append_user_message` for that same submission. Until publication, the submitted
text lives in the proposal, and failed turns do not add canonical messages.
Earlier independently appended user messages are read as supplied.

For durable chat with registered order lookup, once the client and store modules
are available:

```python
from plaino.responses import ResponsesClient
from plaino.session import ToolObservations, TurnRunner
from plaino.store import TurnStore
from plaino.tools import ToolRegistry

observations = ToolObservations()
tools = ToolRegistry(observe=observations)
tools.register("lookup", "Look up an order", {
    "type": "object", "properties": {"order": {"type": "integer"}},
    "required": ["order"], "additionalProperties": False,
}, lambda order: {"order": order, "status": "shipped"})

# Configure a provider endpoint and credentials deliberately.
client = ResponsesClient("https://provider.example/v1", api_key="YOUR_API_KEY")
with TurnStore("conversation.sqlite") as store:
    store.create_session("support")  # once per new session
    runner = TurnRunner(client, tools, store, tool_observations=observations)
    result = runner.run("support", "Where is order 42?", model="YOUR_MODEL",
                        assistant_history="final_response")
    for message in result.messages:
        if message["role"] == "assistant":
            print(message["content"])
```

By default, `assistant_history="all_responses"` publishes assistant messages
from every round, including text alongside a tool call. Choose `"final_response"`
to match durable streaming: the new user message appears once, followed only by
text and refusals from the final response, in order. If that response has no
such parts, only the user message is published. A guess before a lookup stays in
`result.responses` and `result.output`, but ordinary CLI chat reopening the same
`--state` and `--session-id` won't resend it as an answer.

This per-run choice affects `result.messages` and the new receipt's `messages`
only. It is not sent to the provider, does not rewrite earlier receipts, and
makes no difference for a single response. Other values raise `ValueError`
before store or provider access. A lost continuation publishes nothing; inspect
and reconcile the unknown attempt before continuing.

## Evidence, publication and recovery

The proposal commits before any model work. Each model request uses the existing
store's generic attempt/observation boundary with this explicit envelope:

```json
{"type":"model_request","call_id":"<turn>:model:0","name":"responses.create","arguments":{"model":"example","input":[]}}
```

Its observation is `{"type":"model_response","response":{...}}`, preserving the
complete original JSON response, including identity, output, observed model and
usage. This record commits before dispatching tools or issuing a continuation.
The attempt envelope is evidence; it is never passed to the tool registry.
Tool attempts contain the original function-call envelope and their observations
contain the registry's returned output. Each boundary receives a detached finite
JSON snapshot. A failed observation write stops further work.

If an injected client returns unusable Unicode (even in an unknown field or key),
the entire response is rejected before it becomes an observation. No tool in
that response is dispatched, even if a valid call precedes the invalid field;
no continuation or publication follows. The admitted model attempt remains
unknown, and a later run stays fenced for caller-owned reconciliation. Earlier
admitted response rounds and observed effects remain retained. The rejected
response is absent from `TurnResult.responses` and `pending_observation`; it
cannot be represented faithfully as a session snapshot. The caller must inspect
actual consequences and supply valid reconciliation evidence through the store,
as before. These semantics apply to the default memory store and to composition
with the SQLite store, including after reopen.

Before settling a tool attempt or sending its output to the model, the runner
requires exactly one terminal dispatch event whose executable `call_id`, `name`
and `arguments` match the captured proposal and whose result matches the returned
`function_call_output`. Argument strings must match exactly: `{"order":42}` and
`{"order": 42}` differ even though they decode to the same JSON. Unrelated provider
metadata, such as item IDs, is excluded from call correlation. Matching completed
events require `handler_started=true`; matching failed events with
`handler_started=false`, such as a host denial before handler entry, may continue.

A mismatched terminal call stops with `TurnError.code == "needs_reconciliation"`
before any remaining dispatch, model continuation or publication. The original
attempt remains unknown. The available terminal event is retained as separate
dispatch evidence, as described below, and in `pending_observation.dispatch`;
neither its returned output nor its completed phase settles the proposed effect.

If the registry reports `phase="failed", handler_started=true` (including
`handler_error` and `invalid_result`), the turn stops with
`TurnError.code == "needs_reconciliation"`. No remaining batch calls, model
continuation or completion publication occur. The original effect attempt stays
unobserved: a failed handler result cannot establish whether its effects settled.
The terminal dispatch fact is retained separately through the same generic store
API, as an attempt with `type="dispatch_observation"`,
`name="tools.dispatch.observation"`, a distinct internal call ID and
`arguments={"effect_id": original_effect_id, "observation": terminal_event}`;
its observation is that terminal event. This evidence record performs no external
dispatch. SQLite recovery therefore retains both the mismatched or failed dispatch
fact and an unknown original effect, with turn status `needs_reconciliation` after
reopen.

Before any new run, ordered store events fence admission if any earlier attempt
in the session lacks an observation. This also blocks changed-ID retries using a
fresh runner or registry. After inspecting actual consequences, the caller may
settle the original attempt through `record_observation` with reconciliation
evidence. Only then can a deliberate new run be admitted. Do not record the
dispatcher error as effect settlement. The runner does not reconcile automatically.

Only an actually `completed` response can dispatch tools or publish completion.
Incomplete, queued, running, failed, cancelled or malformed responses remain
evidence and stop the turn. After `record_observation` retains the original response,
the runner validates every `type="message"` item before admitting any function
call or continuation from that response. Each message requires `role="assistant"`
and a `content` list of dictionaries. Recognized `output_text.text` and
`refusal.refusal` payloads must be strings, including empty strings. An explicitly
supplied message status must be `completed`; omitted item status remains supported
for direct-response compatibility. Missing or foreign roles, unfinished item
statuses and malformed supported content raise `TurnError.code="invalid_response"`
with diagnostics that contain no provider content.

A rejected message stops the entire response, even when a valid function call
precedes it. No tool attempt, continuation, derived message or publication is
created for that response. Original response observations remain retained,
including after SQLite reopen. Effects already attempted and observed in earlier
response rounds also remain evidence; rejection does not undo them. A later turn
uses only previously published conversation history.

No status polling occurs. `max_tool_rounds` counts
responses containing function calls; zero forbids all tool dispatch, while still
allowing one ordinary model request. There are at most `max_tool_rounds + 1` model
requests. The limit does not cap the number of calls in one response; provider
response size and handler resource limits belong to their injected boundaries.

The publication is a JSON object with `schema: "plaino.session.turn/1"`,
`messages`, `responses`, `output` and `telemetry`. The store's assistant record
contains that serialized envelope. On later turns, the runner expands its
`messages` into ordinary user/assistant text inputs; raw provider receipts do not
become instructions or prompt history. Validated text and refusal parts form the
derived assistant text view, preserving their order and empty strings. Unknown
content kinds and non-message output remain original evidence without implicit
dispatch or a derived assistant role. A message with no recognized text/refusal
parts produces no assistant history entry. Multimedia conversation reconstruction
is not supported.

`TurnResult` exposes `turn_id`, all `response_ids`, concatenated original `output`,
published `messages`, full original `responses`, and `telemetry`. Telemetry counts
model responses and admitted dispatches, records the requested model separately
from provider evidence, and reports completion only after publication returns.
Returned nested values and store reads are detached from retained records.

## Direct turn measurements

Inject a callable `clock` returning finite, nondecreasing `int` or `float` seconds
for deterministic measurements. Absolute samples and elapsed durations must fit
finite float seconds. Ordering is checked on the original samples; elapsed
differences are computed before conversion to float seconds, including for mixed
integer/float samples. This preserves the supplied values' represented precision:
integer samples near `2**53` can still measure one-second steps. Precision already
lost in supplied floats cannot be recovered; repeated equal samples are valid.
The default is `time.monotonic`. Timing starts after argument
validation, before history/admission checks and the proposal. No provider timestamp
or wall clock is used.

| Telemetry field | Meaning |
| --- | --- |
| `model` | Requested model; the observed model stays in original response evidence |
| `response_ids` | Original IDs of observed responses, in receipt order |
| `response_count` | JSON responses retained locally, including incomplete/invalid envelopes and responses carried by client exceptions |
| `tool_calls` | Dispatch invocations admitted after recording their attempts, including dispatches that fail |
| `time_to_first_response_seconds` | Elapsed time when the first `create` returns a response or raises with a response dictionary; `None` if none is received |
| `total_latency_seconds` | Elapsed time at local completion or failure, including tool continuations |
| `usage` | Reported `input_tokens`, `output_tokens` and `cached_tokens`, plus `total_tokens` and `reasoning_tokens` when enabled. Each is an integer or `None` |
| `status` | Local terminal category described below |
| `timing_error` | `None`, or the fixed category `invalid_clock` |

The returned total includes the publication acknowledgement. The durable
publication's telemetry measures through publication submission, so it excludes
the write/acknowledgement itself. Neither measurement claims provider compute time
or time to first token: the direct API receives whole responses. Durations are
finite and nonnegative with a valid clock; zero is valid. A broken clock produces
`None` for the affected timing, never a fabricated zero or non-finite JSON value.
Clock exceptions and invalid samples are visible as `timing_error="invalid_clock"`;
clock values and exception text are not copied. Before publication this stops the
turn with `TurnError.code="invalid_clock"`, after retaining any returned response.
If only the acknowledgement sample regresses or is invalid, publication has
already succeeded: the result stays completed with `total_latency_seconds=None`
and `timing_error="invalid_clock"`. The durable publication retains its valid
submission-time measurements. A request or store exception remains the primary
failure when timing also fails; a clock rejection does not erase observed effects
or automatically replay a stopped turn. For a request exception carrying a
response, the response is retained and its provider terminal category is preserved
alongside the timing error. If recording that observation fails, the store failure
remains primary and the outcome stays `unknown` for reconciliation.

`TurnRunner(client, include_usage_details=True)` maps `response.usage.total_tokens`
to `telemetry.usage.total_tokens` and `response.usage.output_tokens_details.reasoning_tokens`
to `telemetry.usage.reasoning_tokens` in both the result and the stored publication.
Non-`bool` values raise `TypeError` before the runner accesses injected dependencies.
The default ignores both fields without validation. Requests and raw evidence are unchanged.

The default counters are `response.usage.input_tokens`, `output_tokens`, and
`input_tokens_details.cached_tokens`. Missing/null containers or counters remain
unknown. Zero stays zero. Booleans, strings, floats, negative integers and malformed
containers stop the turn with `invalid_usage`, after the original JSON response is
observed, before tools, continuation or publication. Non-JSON/non-finite responses
fail at the existing snapshot boundary and can leave an unobserved attempt.
Unrecognized usage metadata is retained only in raw evidence.

For tool continuations, usage sums each counter over responses with validated
usage. If any such response omits a counter, that aggregate stays unknown; it is
never presented as a partial sum. Cached tokens are a reported subset of input
tokens, not additional input. A request that raises without a response adds no
usage: after a continuation timeout, retained usage describes received responses
only, not the unobserved request or billed turn total. No estimates, pricing or
tokenization are performed. The metrics have a fixed set of keys; content, tool
arguments/results, arbitrary metadata and provider error text are never copied
into telemetry. Requested model and response identities retain their existing
provenance fields.

`status="completed"` requires publication acknowledgement. Local cancellation
or a provider-cancelled response yields `cancelled`; this does not prove remote
quiescence. Incomplete, queued and in-progress responses yield `incomplete` with
no polling. Provider-declared errors yield `provider_error`. Invalid response
envelopes/statuses yield `invalid_response`; malformed usage and invalid clocks
have their own categories above. Explicit reconciliation fences yield
`needs_reconciliation`; other runner rejections (such as tool limits) yield
`failed`. Request exceptions without a response and failed store boundaries retain
`unknown` because the attempted consequence may have happened. A terminal category
is a local observation, not effect settlement or permission to retry. Existing
`TurnError.code` values and publication/recovery boundaries are preserved.

Ordinary boundary failures raise `TurnError`, chained from the boundary exception.
Its `code` categorizes runner rejections; `result` retains local response evidence
and terminal telemetry, with no claimed published messages.
`pending_observation` holds an unwritten observation or publication when that
store call failed. For an ambiguous dispatch it instead holds the original
`effect_id`, correlated `result`, terminal `dispatch` fact and
`needs_reconciliation=true`; that result must not be recorded as settlement
without reconciliation. Reconcile against the store before manually recording it: a
lost acknowledgement may mean the write already committed. `BaseException`
interruptions propagate unchanged. An attempted request/handler without an
observation remains unknown; it is not proof of failure or permission to retry.
Recovery reads the store's `recover()` records and performs caller-owned
reconciliation. The runner has no resume/replay operation.

## Limits and verification

`MemoryTurnStore` is the default, with `messages(session_id)` and
`events(session_id)` returning detached reads. It uses the same publication
envelope and separates proposal, attempt, observation and publication, but keeps
everything in process memory. It does not claim crash durability or implement
remote reconciliation. Use the SQLite store for retained recovery evidence.
Its public mutations validate session, turn and effect identity text before
mutation. `begin_turn`, `record_attempt`, `record_observation`, `publish_turn`
and the caller-owned `ToolObservations` bridge also admit all nested snapshot
values and keys before retention. Rejection consumes no turn/effect/call identity,
marks no effect observed and appends no observer event; a later valid operation
can use the intended identities.
Serialize runs for a session in the caller; this runner does not claim a session
lease or concurrent conversation ordering.

`cancel` accepts `None`, the public `plaino.cancellation.CancellationToken`, or
an object with a synchronous `checkpoint()` or `is_set()` method. A callable
`checkpoint()` takes precedence: it returns normally to continue and raises
`CancellationRequested` to stop; its ordinary return value is ignored.
Otherwise `is_set()` uses Event semantics: a truthy synchronous result stops the
turn. Bare callable predicates are unsupported by this direct runner.

```python
from plaino.cancellation import CancellationToken
from plaino.session import TurnError

token = CancellationToken()
token.request()  # Another thread may also request while run() is active.
try:
    runner.run("chat", "Continue", cancel=token)
except TurnError as error:
    assert error.code == "cancelled"
    assert error.result.telemetry["status"] == "cancelled"
    assert error.result.messages == ()
```

The probe interface is validated before clock, store, tool or provider access.
Unsupported interfaces and recognizable coroutine, generator and async-generator
definitions raise payload-free `TypeError` without entering their bodies. A
synchronous probe returning an awaitable, generator or async generator also fails,
without truth-testing or running that result. Unstarted native coroutines and
generators are closed; started resources and custom awaitables stay caller-owned.
This runtime failure raises `TurnError` chained from a payload-free `TypeError`.
Other probe exceptions use the ordinary boundary error path; interrupts propagate
unchanged. Failed probes never fabricate a cancellation observation or retry work.

Cancellation is checked before initial operational access, before model requests,
after their responses, before every new tool dispatch, after recording model/tool
attempts, and before publication. Returned provider and completed tool receipts
are retained before checking subsequent admission. Observed cancellation raises
`TurnError.code="cancelled"` with cancelled telemetry and no published messages;
the token's reason is not included in the diagnostic. The runner only probes the
caller-owned token: it does not subscribe, close it, or mark it stopped/unknown.

Local cancellation fences subsequent admission; it cannot stop a blocking request
or handler, undo effects, or establish provider quiescence. An already-recorded
attempt may remain unknown when cancellation or a probe failure is noticed before
dispatch. Such attempts survive SQLite reopen and block successor runs until
caller-owned reconciliation. Partial/cancelled turns do not enter canonical
messages. Provider socket timeouts and handler deadlines belong to those boundaries.

This API uses `create`, not `stream`: telemetry is retained for the direct turn,
without live deltas or stream aggregation. Tests simulate a provider and do not
claim live-provider conformance. Run the session and compatibility suites from
the repository root:

```powershell
python -m pytest tests/test_session.py tests/test_streaming_store.py tests/test_cli.py tests/test_context_request.py -q -o pythonpath=src
```

The suite uses the real tool registry and explicit malformed/custom boundary controls.
Additional tests use the real provider client on loopback HTTP and the real SQLite
store, including reopen and
abrupt child-process termination. They explicitly skip if those prerequisite
modules are absent; such skips are pending integration evidence, not passing
checks. Immutable prerequisite snapshots can be used for diagnostic runs outside
the checkout, but combined merged-tree verification remains required. Instruction
submission tests require the actual client, registry and SQLite store and use
loopback HTTP, complete request oracles, independent effect counts and reopened
JSON evidence. They cover correction, omission, empty strings, session isolation,
tool continuation, ambiguous-request fences and explicit reconciliation.

Custom-tool rejection tests require the real client and SQLite store, using
loopback HTTP and reopened evidence to verify no dispatch, continuation or
publication. They make no live-provider or custom-tool execution claim. Run them
with the complete session suite:

```text
python -m pytest tests/test_session.py -q -o pythonpath=src
```

Prepared-context verification pins complete provider input and durable source
provenance, exercises attempt-persistence crashes for both runners, interrupted
streams, publication rollback and interrupted reconciliation. Run the focused
contract checks in the configured dependency environment:

```text
python -B -m pytest tests/test_session.py tests/test_streaming_store.py -q -o pythonpath=src
```
