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
Priorities must be integers (excluding booleans); negative
priorities are supported. Accepted evidence is emitted in the original caller
order, between instructions and messages. Each group retains caller order, so
priority affects admission without rewriting provenance order. This is
a greedy whole-passage policy, not a search for the largest possible context:
rejected candidates are not reconsidered or split, and a smaller later candidate
can still fit.

`plan.items` contains immutable `ContextItem` values. Each selected passage keeps
its original source identity, role, character offsets and exact text.
`plan.omitted` contains `OmittedEvidence` values with the original
`OptionalEvidence` and one reason: `"item_limit"`, `"byte_limit"`, or
`"token_limit"` (also `"request_byte_limit"` in the opt-in request mode below),
in original caller order. The first failed check supplies the
reason: item count, then text bytes, then tokens, then complete request bytes.
A rejected passage is never partially
included. Repeated passages retain their separate positions and are counted each
time; empty text still uses one item. No role, revision or evidence contents can
promote an optional passage into an instruction.

After scanning and ranking the bounded pool, each optional candidate with an
available output slot must have Unicode scalar text in all four source fields:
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
usage. Provider framing, metadata, and special-token policy remain outside this
pure API.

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
omit evidence or overflow the required request. Return fields do not change:
`text_bytes` still measures passage text only, and `token_count` still measures
the existing concatenated text without instruction separators. This is greedy
whole-passage selection, not an optimal packing solver, transport encoding
guarantee or provider token estimate. It performs no provider I/O, persistence,
dispatch, authority adoption or submission.

The planner has no persistent state or I/O of its own. Candidate storage and
sorting are bounded by the active scan capacity. Limits do not bound the
caller's existing passage allocations, metadata, iterator execution time, or
tokenizer execution time and memory. The byte-accounting scratch bound excludes
caller inputs, required/result bookkeeping, iterator execution, and combined
strings or callback allocations created for tokenization. Required validation,
required recounting and optional byte accounting use bounded slices and
encodings; neither required nor admitted optional passages are encoded in full
when constructing the final plan. Omission retains the caller's original passage,
so its input storage is not released by the planner. Token admission can
construct and tokenize the growing context once per candidate; without a token
limit it only measures required and final text when a
callback is supplied. Text-byte-only planning does not construct combined candidate
text. Opt-in request fitting prepares the growing prospective payload once per
candidate reaching the request check; the builder's bounded encoding scratch
does not bound these admitted payload allocations or total execution time.
This API neither resolves source revisions nor authenticates provenance;
manually supplied passages must describe their originals truthfully.

## Verification

Run the focused checks from the repository root with the project source visible:

```powershell
python -B -m pytest tests/test_context_budget.py tests/test_context_request.py -q -o pythonpath=src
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
Text-byte limits exclude request framing; opt-in request fitting additionally
enforces the request preparer's complete wire-byte contract. These checks do not
establish conformance to a provider tokenizer or provider request limits.
