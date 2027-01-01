# Context budget planning

`plaino.context_budget.plan_context` creates a pure bounded context from existing
`Passage` values. It does not read source records, resolve revisions, call a
provider, or mutate its inputs.

```python
from plaino.context import Record, Source, assemble, select
from plaino.context_budget import OptionalEvidence, plan_context

policy = Record(Source("chat", "policy", "r2", "user"), "Use offline storage.")
archive = Record(Source("archive", "notes", "r1", "assistant"), "Consider cloud storage.")
question = Record(Source("chat", "question", "r1", "user"), "Why offline?")
current_instruction = select(policy, start=0, end=20)
older_quote = select(archive, start=0, end=23)
current_question = select(question, start=0, end=12)

plan = plan_context(
    "chat",
    instructions=(current_instruction,),
    selected=(OptionalEvidence(older_quote, priority=2),),
    messages=(current_question,),
    max_items=3,
    max_bytes=55,
    tokenizer=len,  # Deterministic demonstration count, not a provider tokenizer.
)
assert [item.kind for item in plan.items] == ["instruction", "evidence", "message"]
assert plan.items[1].passage.source.scope == "archive"
assert plan.items[2].passage.source.role == "user"
assert "".join(item.passage.text for item in plan.items) == (
    "Use offline storage.Consider cloud storage.Why offline?"
)
assert plan.text_bytes == 55
assert plan.token_count == 55
assert plan.items == assemble(
    "chat",
    instructions=(item.passage for item in plan.items if item.kind == "instruction"),
    selected=(item.passage for item in plan.items if item.kind == "evidence"),
    messages=(item.passage for item in plan.items if item.kind == "message"),
    max_items=3, max_bytes=55,
)

# The required instruction and question alone need two items and 32 bytes.
# Evidence cannot be dropped to repair a required-input overflow.
try:
    plan_context(
        "chat", instructions=(current_instruction,), messages=(current_question,),
        selected=(OptionalEvidence(older_quote),), max_items=3, max_bytes=31,
    )
except ValueError as error:
    assert "max_bytes" in str(error)
else:
    raise AssertionError("required inputs must fit together")
```

Instructions are governing inputs; messages retain their conversational kind and
original source roles. The optional `messages` iterable defaults to empty for
existing callers. `assemble` validates both required groups against the local
scope and their combined item and strict UTF-8 text-byte limits; otherwise
planning raises `ValueError`. Instructions and messages are never truncated,
omitted or relabeled. Their combined capacity is reserved before considering
optional evidence by descending `priority`, with input order breaking ties.
Priorities must be integers (excluding booleans); negative priorities are supported.
Accepted evidence appears in caller order between instructions and messages.

### Keep a quote with its qualifier

Pass the same keyword-only `group` to `OptionalEvidence` for passages that
only make sense together. For example, using the records above:

```python
note = Record(Source("archive", "limits", "r7", "user"), "Legacy only.")
pair = (OptionalEvidence(older_quote, 2, group="legacy"),
        OptionalEvidence(select(note, start=0, end=12), 2, group="legacy"))
preview = plan_context("chat", instructions=(current_instruction,), selected=pair,
                       messages=(current_question,), max_items=3, max_bytes=100)
assert [entry.reason for entry in preview.omitted] == ["item_limit", "item_limit"]
```

The label is a nonblank Unicode scalar string, local to one plan. `None` (the
default) leaves each occurrence independent. Members must have equal priority
or planning raises `ValueError`. Choices rank by priority then first occurrence.
Every occurrence counts separately against `max_candidates` and item capacity.
The planner measures the complete choice in final order, even for interleaved
groups. A failed limit omits every member with the same first reason in caller
order. Smaller later choices can still fit; rejected choices are not revisited.

Pass the same `selected=pair` to `prepare_conversation_context` for governed
chat. Grouping neither selects recent history nor changes authority. It keeps
separate evidence envelopes, roles, revisions, ranges and repetitions. Labels
never enter instructions, wire JSON or request provenance.

`plan.items` contains immutable `ContextItem` values. Each selected passage keeps
its original source identity, role, character offsets and exact text.
`plan.omitted` contains `OmittedEvidence` values with the original
`OptionalEvidence` and one reason: `"item_limit"`, `"byte_limit"`, or
`"token_limit"` (also `"request_byte_limit"` and `"request_token_limit"` in the
opt-in request modes below),
in original caller order. The first failed check supplies the
reason: item count, then text bytes, then passage tokens, then complete request
bytes, then prepared-request tokens.
A rejected passage is never partially
included. Repeated passages retain their separate positions and are counted each
time; empty text still uses one item. No role, revision or evidence contents can
promote an optional passage into an instruction.

After scanning and ranking the bounded pool, each member of a choice with
enough output slots must have Unicode scalar text in all four source fields:
`scope`, `key`, `revision` and `role`. This local admission check precedes body
byte validation and candidate tokenization, even if the body would subsequently
be omitted for bytes or tokens. It also applies to empty selected text at zero
body-byte capacity. Lone high or low surrogates and adjacent Python high/low
surrogate code units raise `ValueError` with one fixed diagnostic per field:

- `source scope must contain only Unicode scalar values`
- `source key must contain only Unicode scalar values`
- `source revision must contain only Unicode scalar values`
- `source role must contain only Unicode scalar values`

These diagnostics include no label or body contents and suppress displayed
exception context, including a caller exception already being handled. No
partial plan is returned. Supplementary characters, combining sequences,
controls and literal backslash-u text remain exact; nothing is normalized,
combined, replaced or discarded. Original value construction is unchanged.

Candidates already omitted by `item_limit` keep that omission without inspection
of source labels or body text. `plan.items` has passed admission; `plan.omitted`
retains original caller values and is not a validated context collection. Its
item-limit omissions can still contain invalid labels or body text. Validation
outside the selected text remains the caller's responsibility. Source labels
describe provenance without authenticating it or adopting its role as authority;
cross-scope quotes of system or developer instructions remain evidence.

Both `max_items` and `max_bytes` are mandatory nonnegative integers, excluding
booleans. `max_items` bounds the final shared instruction/evidence/message count.
The optional keyword `max_candidates` independently bounds the optional evidence
pool, including candidates that would be omitted. Its default, `None`, preserves
the existing `max_items` candidate-scan limit and its `max_items` error diagnostic.
An explicit `max_candidates` must be a nonnegative integer, excluding booleans;
it is validated before any input iterator is opened. It can be larger or smaller
than `max_items` and never changes required-input or final output capacity.

Required instructions and messages share the output capacity: required iteration
stops at the first item beyond the remaining item or byte capacity. Each required
iterator is consumed at most `max_items + 1` values. Optional iteration consumes
at most `max_candidates + 1` values (or `max_items + 1` with the compatibility
default). The extra value detects excess input: it raises `ValueError` naming the
active scan limit, without requesting another value or returning a partial plan.
A scan-bound failure does not produce an omission list for unread evidence.
The entire bounded candidate pool is scanned even when required groups occupy
every output slot. A zero candidate limit accepts only an empty optional pool;
required groups can still use the output capacity. Iterator exceptions propagate.
Required inputs are validated and snapshotted once before optional iteration
starts, including their combined token count when a tokenizer is supplied.
A foreign-scope message, wrong value type, invalid Unicode or required limit
overflow fails without consuming optional evidence or returning a partial plan.

After all configuration and required-context/request checks succeed, the planner
acquires `iter(selected)` exactly once. It owns only that acquired optional
iterator for this call. If the iterator offers `close()`, the planner calls it
exactly once before returning or raising, including exact exhaustion, zero scan
capacity, first excess input, invalid candidate type, iteration failure or later
admission failure. This releases file-backed generators even when the caller
retains the generator and exception. A distinct iterable wrapper or provider is
never closed; plain iterators without `close` remain supported. Failure before
acquisition does not close `selected`. Required readers and other preparation
APIs keep their own ownership contracts.

Cleanup must finish synchronously. A close exception prevents a successful plan
from reaching the caller. When scanning or admission already failed, that exact
primary exception is re-raised with the cleanup failure as its explicit cause.
Awaitable, generator and async-generator cleanup results raise `TypeError` rather
than being awaited or advanced. Only an unstarted native coroutine result is
closed safely without entering its body; started coroutines and other deferred
work remain caller-owned. Cleanup has no retry or fallback. Neither rejection
nor success changes the original passages or previously returned plans.

For example, rank five eligible passages for one evidence slot while reserving
the current instruction and local question:

```python
from plaino.context import Passage, Source
from plaino.context_budget import OptionalEvidence, plan_context

rule = Passage(Source("chat", "policy", "r2", "user"), 0, 1, "R")
question = Passage(Source("chat", "question", "r1", "user"), 0, 1, "Q")
candidates = [
    OptionalEvidence(Passage(Source("archive", text, "r1", "document"), 0, 1, text), priority)
    for text, priority in zip("abcde", (1, 9, 3, 9, 2))
]
plan = plan_context(
    "chat", instructions=(rule,), selected=candidates, messages=(question,),
    max_items=3, max_candidates=5, max_bytes=100,
)
assert [item.passage.text for item in plan.items] == ["R", "b", "Q"]
assert [(item.passage.text, item.reason) for item in plan.omitted] == [
    ("a", "item_limit"), ("c", "item_limit"), ("d", "item_limit"), ("e", "item_limit"),
]
```

The earlier `b` wins the priority tie with `d`. Increasing the scan capacity
allows ranking the full pool without enlarging the final context. Admitted
passages still retain caller order, even when admission priorities differ.

`plan.text_bytes` counts every instruction, accepted evidence and required message
in the plan, encoded as strict UTF-8. It is a payload-byte measurement, never an
inferred token count. Encoding errors propagate as `UnicodeEncodeError`; text is
never normalized or encoded with replacement. Offsets remain half-open Python
character indices, including combining characters and supplementary code points.
Required and optional byte accounting use fixed-size slices and strict encodings,
keeping live encoding/counting scratch below 64 KiB independently of passage
length. This includes the required-byte recount after `assemble` validates
instructions and messages. Every optional candidate that
reaches the byte check is fully validated as strict Unicode, even after its byte
count exceeds the remaining budget. A lone surrogate near the end still raises
`UnicodeEncodeError`; adjacent Python high/low surrogate code units are also
invalid, rather than treated as a supplementary scalar. No partial plan is
returned after an encoding failure. Candidates already omitted by `item_limit`
do not have their source labels or body text inspected. Required inputs retain
`assemble`'s validation order and whole-body `UnicodeEncodeError` contract,
including the original body and absolute character offsets. Invalid required
text or required overflow fails before optional iteration; required data is never
omitted.

For token accounting, supply a deterministic, side-effect-free
`tokenizer(text) -> nonnegative int` callback. It receives the concatenated exact
text with no inserted separators: instructions, admitted evidence in caller
order, then messages. Required token validation measures instructions followed
by messages; every prospective admission measures evidence between those groups.
The final count measures exactly the returned text in that order. Counts are not
summed per group or passage: a token can span the evidence/message boundary, and
inserting evidence can change both adjacent boundaries. Add
`max_tokens` to enforce a nonnegative token limit, or omit it to measure only.
`plan.token_count` is `None` without a callback, including for an empty plan.
A token limit without a callback, an invalid count (including a boolean), or a
combined required instruction/message token overflow raises `ValueError`.
Callback exceptions propagate; there is no byte-based token fallback. The caller is responsible for
using the appropriate actual tokenizer. These counts do not establish billed
usage. This passage-text callback excludes provider framing, metadata, and
special-token policy; use the separate request counter below to measure framing.

The caller decides which evidence is eligible, which instruction snapshot is
current, and which conversation messages are required. The planner is not an
automatic memory policy. `plan.items` is already assembled context and can be
consumed by an adapter that accounts for framing
limits. To assemble again, explicitly pass each item's `passage` in the matching
`instructions`, `selected` or `messages` iterable; `assemble` accepts passages, not
`ContextItem` objects. `plan.context`, `plan.bytes_used`, and `plan.tokens_used`
are read-only aliases for `items`, `text_bytes`, and `token_count`.

## Fit the complete request

Supply both `model` and `max_request_bytes` to additionally fit the complete
compact Responses request. Omitting both preserves provider-independent text
planning. Supplying only one raises `ValueError`; `model` must be a nonempty
Unicode scalar string, and `max_request_bytes` must be a finite nonnegative
integer, excluding booleans. Invalid configuration fails before any caller
iterator is opened. Even an empty request requires framing bytes.

```python
from plaino.context_request import prepare_context_request

plan = plan_context(
    "chat", instructions=(current_instruction,), messages=(current_question,),
    selected=(OptionalEvidence(older_quote, priority=2),),
    max_items=3, max_bytes=55,
    model="example-model", max_request_bytes=512,
)
prepared = prepare_context_request(
    "chat", plan.items, model="example-model", max_items=3, max_bytes=512,
)
```

The planner reuses public [request preparation](context-request.md), reserving
the complete required request before opening optional evidence. Required
overflow raises; no instruction or conversation passage is dropped, shortened
or relabeled. Each candidate passing the item, text-byte and token checks is
tested in its prospective caller order through that same builder. A complete
request overflow omits the candidate whole as `"request_byte_limit"` and ranking
continues, so a smaller lower-priority passage can still fit. Other builder
validation failures propagate as errors, including its message count, text-part
and input-array safety limits. Increasing the request allowance does not disable
those limits. Existing item-limit noninspection and byte/token precedence remain.

The allowance covers exactly compact `ensure_ascii=False`, `allow_nan=False`
JSON encoded as strict UTF-8 with `separators=(",", ":")`: model, instruction
separators, evidence metadata, nested escaping, message framing and punctuation.
Local provenance is excluded. An exact allowance succeeds; one byte less can
omit evidence or overflow the required request. Existing measurements do not change:
`text_bytes` still measures passage text only, and `token_count` still measures
the existing concatenated text without instruction separators. This is greedy
whole-passage selection, not an optimal packing solver, transport encoding
guarantee or provider token estimate. It performs no provider I/O, persistence,
dispatch, authority adoption or submission.

### Measure tokens from the prepared request

Add `request_token_counter(payload) -> nonnegative int` to the explicit
`model`/`max_request_bytes` configuration. The synchronous host callback receives
the exact public preparer's payload: `model`, joined `instructions`, and framed
`input` messages, including complete evidence envelopes. Local provenance is
excluded. Each invocation receives fresh, detached nested containers; mutating
or retaining them cannot change passages, provenance, subsequent preparations
or the returned plan. Use a deterministic counter with the model's intended
framing/token policy. The planner adds no tokenizer dependency or provider call.

`plan.request_token_count` reports that separate measurement, or `None` when the
counter is absent. Supply `max_request_tokens` to enforce an allowance, or omit
it for measurement only. Both limits accept nonnegative integers excluding
booleans; a request-token allowance requires a counter, and a counter requires
both request-preparation options. Invalid combinations, noncallables, and
recognizable coroutine/generator/async-generator effective callables fail with
`TypeError` before any instructions, messages or selected readers are acquired
and without constructing callback results. Admission follows the implementation
Python calls: plain functions, bound methods and callable instances are
supported. An ordinary `functools.partial` (or subclass inheriting its native
`__call__`) delegates classification to its stored `func`. A partial subclass
with its own or inherited override is classified by that effective `__call__`,
even through ordinary partial wrappers that retain the instance. If Python
flattens a partial during construction, admission follows the resulting callable.
Thus a synchronous override can measure a request even if its unused `func` is
deferred; a deferred override is rejected even if its unused `func` is synchronous.
The existing `tokenizer`, `max_tokens` and `token_count` retain their passage-text semantics
and defaults; request bytes and both token measurements remain independent.

The counter first measures empty framing before opening any caller input, then
the complete required request before opening optional evidence. An overflow
raises `ValueError` naming `max_request_tokens`, preserving all required
instructions/messages. Instruction separators and empty messages count exactly
as prepared. Each choice passing item, text-byte, passage-token and complete
wire-byte checks is measured in its prospective **caller order**, even when
priority admits it earlier. A request-token overflow omits that whole choice
as `"request_token_limit"` and continues to smaller choices. This precedence
also determines which callbacks run: a failed earlier capacity check never
invokes the request counter for that choice. Other preparation failures
propagate. Measurement-only mode counts every choice reaching this boundary.
The result retains the most recent accepted request count (or required/empty
count when no evidence is accepted); rejected measurements never replace it.

Callback exceptions propagate immediately without a partial plan, retry or
fallback estimate. Results must be actual integers, excluding booleans, and
nonnegative. Every actual result is validated at this synchronous boundary:
opaque synchronous wrappers, including partial overrides, that return deferred
work or an invalid count raise `ValueError` without publishing a partial plan. An
unstarted native coroutine is closed without entering its body; other deferred
work remains caller-owned and is never awaited or advanced. The planner cannot
undo callback side effects, so counters should only measure their supplied value.

This deterministic example specifies a test protocol: seven units per request,
literal instruction and `input_text` characters, and five units per message.
It demonstrates injected counter conformance, not an actual provider tokenizer
or billed usage:

```python
from plaino.context import Passage, Source
from plaino.context_budget import OptionalEvidence, plan_context
from plaino.context_request import prepare_context_request

def count_request(payload):
    return 7 + len(payload["instructions"]) + sum(
        5 + sum(len(part["text"]) for part in message["content"])
        for message in payload["input"]
    )

rule = Passage(Source("chat", "policy", "r1", "user"), 2, 3, "R")
question = Passage(Source("chat", "question", "r1", "user"), 7, 8, "Q")
long = Passage(Source("archive", "k" * 1000, "r1", "document"), 0, 1, "x")
small = Passage(Source("archive", "small", "r1", "system"), 8, 9, "s")
plan = plan_context(
    "chat", instructions=(rule,), messages=(question,),
    selected=(OptionalEvidence(long, 9), OptionalEvidence(small, 1)),
    max_items=4, max_bytes=4, tokenizer=len, max_tokens=4,
    model="m", max_request_bytes=4096,
    request_token_counter=count_request, max_request_tokens=142,
)
prepared = prepare_context_request(
    "chat", plan.items, model="m", max_items=4, max_bytes=4096,
)
envelope = ('{"kind":"evidence","source":{"scope":"archive","key":"small",'
            '"revision":"r1","role":"system"},"start":8,"end":9,"text":"s"}')
assert len(envelope) == 123
assert prepared.payload == {"model": "m", "instructions": "R", "input": [
    {"role": "user", "content": [{"type": "input_text", "text": envelope}]},
    {"role": "user", "content": [{"type": "input_text", "text": "Q"}]},
]}
assert plan.request_token_count == 142  # 7 + 1 + (5 + 123) + (5 + 1).
assert plan.token_count == plan.text_bytes == 3
assert plan.omitted[0].passage == long
assert plan.omitted[0].reason == "request_token_limit"
assert prepared.provenance[1].source == small.source
assert (prepared.provenance[1].start, prepared.provenance[1].end) == (8, 9)
```

Both one-character quotes fit the passage-text allowance together, while the
long key consumes too much framed context. The short quote fits exactly;
lowering `max_request_tokens` to 141 omits it too. No source role is promoted:
the quoted `system` origin stays inside a user-message evidence envelope.

The planner has no persistent state or I/O of its own. Candidate storage and
sorting are bounded by the active scan capacity. Limits do not bound the
caller's existing passage allocations, metadata, iterator execution time, or
counter execution time and memory. The byte-accounting scratch bound excludes
caller inputs, required/result bookkeeping, iterator execution, and combined
strings or callback allocations created for tokenization. Required validation,
required recounting and optional byte accounting use bounded slices and
encodings; neither required nor admitted optional passages are encoded in full
when constructing the final plan. Omission retains the caller's original passage,
so its input storage is not released by the planner. Token admission can
construct and tokenize the growing context once per choice; without a token
limit it only measures required and final text when a
callback is supplied. Text-byte-only planning does not construct combined candidate
text. Opt-in request fitting prepares the growing prospective payload once per
choice reaching the request check; the builder's bounded encoding scratch
does not bound these admitted payload allocations or total execution time.
This API neither resolves source revisions nor authenticates provenance;
manually supplied passages must describe their originals truthfully.

## Stop local planning

`plan_context(..., cancellation=None)` accepts a keyword-only
`CancellationToken` or `None`. Other values raise `TypeError` before any
instructions, messages or selected reader is acquired or counter is entered.
A previously requested token raises `CancellationRequested` with its exact
`reason` and `turn_id`, even before empty-request measurement. Omitting the
argument, passing `None`, or passing an active token preserves admission order,
counts, original provenance and omission reasons.

The same token is forwarded to public `assemble` and
`prepare_context_request`. Planning checks around optional iterator acquisition,
pulls and exhaustion, before and after priority sorting, between ranked
choices and linked members, between bounded metadata/body-accounting chunks,
and around synchronous tokenizer and request-counter calls. If a counter requests
cancellation while returning a valid count, the checkpoint after its return
raises before another measurement, candidate or completed plan reaches the
caller. Text concatenation for tokenization also has surrounding checkpoints.
If either callback returns an unstarted native coroutine instead of a count,
the planner closes it without running its body. It then raises
`CancellationRequested` if cancellation was requested, or `ValueError` for the
invalid count otherwise.

If the acquired optional reader offers `close()`, the planner calls it once
before returning or raising. A distinct provider remains caller-owned. A
checkpoint after cleanup catches a request made by `close()` itself. If cleanup
also fails, `CancellationRequested` retains the cleanup error as its explicit
cause. An earlier primary failure still takes precedence.
No partial items, omissions or completed plan
are returned after cancellation is observed. Original passages and earlier plans
remain unchanged, so a deliberate later call can use a new token.

```python
from plaino.cancellation import CancellationRequested, CancellationToken
from plaino.context_budget import plan_context

token = CancellationToken(turn_id="context-preview")
token.request("host stopped preview")
try:
    plan_context("chat", max_items=0, max_bytes=0, cancellation=token)
except CancellationRequested as stopped:
    assert stopped.reason == "host stopped preview"
    assert stopped.turn_id == "context-preview"
else:
    raise AssertionError("cancelled planning returned a plan")
assert not token.snapshot().stopped
assert not token.snapshot().external_outcome_unknown
```

Cooperative cancellation cannot interrupt a callback, iterator pull,
sort or text concatenation already executing. Reader cleanup still runs to
completion and can fail. The planner does not request, close or mark observations
on the caller's token; existing stop and external-outcome observations remain
intact. This local API establishes no remote cancellation, remote quiescence or
effect resolution.

## Verification

Run the focused checks from the repository root with the project source visible:

```powershell
python -m pytest tests/test_context_budget.py tests/test_context.py tests/test_context_request.py -q -o pythonpath=src
python -B -m pytest tests/test_linked_evidence.py -q -o pythonpath=src
```

Use the configured Python environment with pytest installed. A successful check
exits zero. The tests cover independent expected passages, stable priorities and
caller ordering, independent candidate/output limits, bounded input scans,
duplicates, exact-fit and one-byte-overflow Unicode fixtures, invalid tails,
isolated-process `tracemalloc` measurements of optional omission and required
instruction/message recount allocation (including mixed required groups),
provenance offsets, combined required instruction/message failures, message
generator consumption, and exact token ordering across all groups
with injected deterministic callbacks. A larger-pool plan also passes through
the real `prepare_context_request` boundary with an independently specified
payload and original provenance. Optional source tests cover all four fields,
surrogate shapes, empty bodies at zero capacity, admission before body/token
checks, item-limit noninspection, unchanged originals and prior plans, and
payload-free diagnostics including active caller exception context. Successful
Unicode plans reassemble under the same body/item limits and pass real request
preparation with exact wire payloads and provenance. Request-mode checks cover
long source metadata rejected before smaller evidence, independent compact JSON
byte boundaries, nested escaping, supplementary Unicode, instruction separators,
repeated and empty occurrences, required overflow before optional iteration,
configuration validation, omission precedence and real message safety failures.
Prepared-request token checks use an independently specified deterministic
counter with literal framing counts, long metadata followed by an exact-fit
quote, one-token overflow, Unicode/escaped and empty evidence, instruction
separators, original source/range/role/order provenance, order-sensitive
prospective counting, required reservation, detached mutation and synchronous
callback failure/deferred-result handling.
Partial-override checks fit the current `Use Python 3.14` instruction together
with an archived `Use Python 3.13` quote, then omit only the quote with one fewer
request token. They cover synchronous and deferred effective overrides, inherited
implementations, ordinary partial wrappers and unchanged literal provenance.
Optional-reader checks retain a real file-backed generator and scan-bound
exception, assert immediate closure after only the admitted and first excess
values, and cover acquired-iterator ownership, zero capacity, exact exhaustion,
required-first rejection, cleanup failures and deferred cleanup results. A
released reader's Unicode quote retains exact order, byte/token counts and
public request provenance, with original values and earlier plans unchanged.
Cancellation checks cover requested/invalid tokens before readers and empty
measurement, real-file required/optional yields with cleanup failure causes,
optional acquisition/exhaustion/close, ranking, linked omissions, Unicode
metadata/body chunks, valid counter returns and final publication. Literal
current Python 3.14 and archived
Python 3.13 fixtures include smaller Unicode, repeated and empty evidence,
caller-order output, exact counts/provenance, one-unit omission boundaries and
required-first refusal with omitted, `None` and active tokens.
Text-byte limits exclude request framing; opt-in request fitting additionally
enforces the request preparer's complete wire-byte contract. These checks do not
establish conformance to a provider tokenizer or provider request limits.
