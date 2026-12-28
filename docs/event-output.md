# Responses event output

Use `plaino.event_output` to adapt decoded Responses streaming event dictionaries
into source-linked inputs for the [existing formatter](output-formatting.md).
This is a deterministic, standard-library-only presentation boundary. It neither
opens a provider connection nor dispatches tools, persists evidence, publishes
effects, or continues a model turn. Import it by module path; no registration is
required.

## Adapt a stream

```python
from plaino.event_output import ResponsesEventAdapter
from plaino.formatting import format_events

adapter = ResponsesEventAdapter("resp_7", origin="request-7", turn="turn-2")
partial = adapter.feed({
    "type": "response.output_text.delta", "sequence_number": 1,
    "item_id": "msg_7", "output_index": 0, "content_index": 0,
    "delta": "Store labels as UTF-8.",
})
assert partial[0].event.text == "Store labels as UTF-8."
assert format_events([o.event for o in partial]).text == ""

finished = adapter.feed({
    "type": "response.completed", "sequence_number": 2,
    "response": {
        "id": "resp_7", "status": "completed", "output": [{
            "id": "msg_7", "type": "message", "role": "assistant",
            "status": "completed", "content": [{
                "type": "output_text", "text": "Store labels as UTF-8.",
            }],
        }],
    },
})
view = format_events([o.event for o in partial + finished])
assert view.text == "Assistant:\nStore labels as UTF-8."
assert view.mappings[-1].reference.source == "events/1/response/output/0/content/0"
assert adapter.response_status == "completed"
```

`feed(dictionary)` returns a tuple of immutable `OutputEvent` values for that
occurrence. For a finite iterable, use
`adapt_response_events(events, response_id="resp_7", origin="request-7", turn="turn-2")`.
It returns one tuple with the same semantics. Empty input returns an empty tuple.
The batch function validates adapter configuration before acquiring `iter(events)`
once. It owns only that acquired iterator and calls its optional synchronous
`close()` once after exhaustion or any rejection, before returning or raising.
A distinct iterable is not closed, including when acquisition fails. Iterators
without `close` remain supported. `feed` acquires and closes no reader; its caller
retains reader ownership.

Cleanup failure prevents a successful tuple. If processing and cleanup both fail,
the exact processing exception remains primary with cleanup as its explicit cause.
Recognizable coroutine, generator and async-generator close implementations are
rejected without entering their bodies. Otherwise synchronous close calls that
return awaitables, generators or async generators raise the payload-free
`TypeError("event iterator cleanup must be synchronous")`. The batch function
never awaits, schedules or iterates such results. Fresh native coroutine and
generator results are disposed without running their bodies; started deferred
work and async generators remain caller-owned. Cleanup is never retried and
does not drain additional events.

For finite adaptation of explicitly selected saved evidence, pass keyword-only
`cancellation=token`, where `token` is a
[`CancellationToken`](cancellation.md); omitted or `None` preserves ordinary
batch behavior. Unsupported token types are rejected before reader acquisition.
A token already requested with `token.request("Stop saved preview")` and
`turn_id="saved-preview"` raises `CancellationRequested` with that exact reason
and turn ID without acquiring or pulling input.

Cooperative checkpoints run before acquisition, immediately after acquisition
inside reader cleanup ownership, before and after each pull (including
exhaustion), around each `feed` call, after tuple finalization and after
successful reader cleanup before return. A request observed after acquisition
releases that reader once without pulling; one observed after a yield prevents
feeding that event or pulling another. A request during exhaustion or successful
`close()` prevents a completed batch from returning. No partial tuple is returned.
Normal exhaustion is not an error: a generator's return value does not appear
in the cancellation exception chain.
If cancellation is observed before cleanup fails, the exact
`CancellationRequested` remains primary with cleanup as its explicit cause.
Existing caller exceptions remain primary; input is never retried or drained.

Checkpoints cannot interrupt a blocking pull or an individual `feed`/JSON
operation. They stop only local presentation work: they perform no provider
cancellation or effect reconciliation and do not change the token's `stopped`,
`closed` or `external_outcome_unknown` observations. Original saved evidence and
source paths remain unchanged and can be deliberately adapted with a fresh
token. `feed` gains no cancellation ownership; incremental consumers retain
their existing continuation and reader responsibilities.

Keep an adapter per response and feed it in arrival order. Concurrent calls on
one adapter are unsupported; the caller owns ordering and continuation.

Each `OutputEvent` contains:

| Field | Meaning |
| --- | --- |
| `event` | Existing `FormatEvent`, ready for `format_events` |
| `input_index` | Zero-based admitted dictionary occurrence |
| `event_type` | Original provider type, never used as readable prose |
| `response_id` | Required caller-supplied response identity |
| `item_id`, `call_id` | Event/item identity, or `None` when absent |
| `output_index`, `content_index` | Provider indices or terminal snapshot positions |
| `status` | Observed event/item status: `in_progress`, `completed`, `incomplete`, `error`, or `unknown` |
| `response_status` | Governing first-terminal status, initially `in_progress` |
| `disposition` | `accepted`, `duplicate`, or `late` |

Item `completed` means provider item generation completed. Response `completed`
means provider response generation completed. Neither establishes a tool attempt
or an external effect outcome. `FormatEvent.complete` is deliberately more
conservative than either status: it is true only for assistant content snapshots
from the first accepted completed response, whose message status is also
`completed`. Every tool proposal has `complete=False` and kind `tool_proposal`,
never `tool` (the formatter's tool-observation role).

## Supported dictionary shapes

| Responses events | Adaptation |
| --- | --- |
| `response.output_text.delta` / `.done` | Exact `delta` / `text` as incomplete assistant content |
| `response.refusal.delta` / `.done` | Exact `delta` / `refusal` as incomplete assistant content |
| `response.content_part.added` / `.done` | Dictionary `part`; recognized `output_text` / `refusal` types establish message/content-kind correlations as incomplete metadata |
| `response.function_call_arguments.delta` / `.done` | Exact `delta` / `arguments` as tool proposal content |
| `response.custom_tool_call_input.delta` / `.done` | Exact `delta` / `input` as tool proposal content |
| `response.output_item.added` / `.done` | Item and call correlation; reasoning, tool proposal, or metadata kind |
| `response.created`, `.in_progress`, `.queued` | Progress metadata |
| `response.reasoning.*`, `response.reasoning_text.*`, `response.reasoning_summary_*` | Reasoning kind, no selected readable text |
| `response.completed`, `.incomplete`, `.failed`, `.cancelled` | Explicit terminal metadata and any supplied output snapshots |
| `error` | Terminal error metadata; code/message remain in raw evidence |
| Other event types, including audio/image/search telemetry | Inspectable metadata, no inferred prose or completion |

Text events require `item_id`, `output_index`, and `content_index`; argument
events require the first two. Added/done item events require `item.id` and
`output_index`. Content-part added/done declarations require a dictionary `part`.
When `part.type` is `output_text` or `refusal`, they also require explicit valid
`item_id`, `output_index` and `content_index` fields, even if an earlier event
established the output index. For example:

```python
{
    "type": "response.content_part.done",
    "item_id": "msg_7", "output_index": 0, "content_index": 0,
    "part": {"type": "refusal", "refusal": "Refused"},
}
```

Both declaration families imply item type `message` and establish the declared
content kind at that position. They emit one source-linked metadata occurrence
with `text=None` and `complete=False`; `.done` alone is not a completed answer.
The dictionary, including empty or Unicode text, remains exact in decoded raw
evidence. Declaration text is neither selected nor compared with later text;
the metadata contract does not require a text payload. Unknown `part.type` values
stay opaque and infer neither an item type nor a content kind.

An earlier event's call ID and output index are carried forward
for that item when later events omit them; conflicting supplied identities are
rejected. This also applies to terminal `response.output` items: an omitted
`call_id` retains the established call ID in the derived occurrence without
adding it to raw evidence. Terminal output positions must still match known
item indices. Missing IDs are never invented. A supplied top-level `response_id` or
`response.id` must match the adapter. Events without response identity use the
explicit adapter identity; this does not authenticate their source.

Item IDs and output indices have a one-to-one correlation: an established item
cannot move to another index, and another item cannot claim its index. Repeated
evidence for the same ID/index pair is valid. Each supplied call ID is also bound
to one item ID within the adapter; another item cannot claim that call ID, and
an item cannot change its established call ID. Repeated evidence for the same
item/call pair is valid. These checks apply to top-level identities, nested
added/done items, and every item in the first accepted terminal snapshot,
including function and custom tool calls. An event without an item ID may retain
a supplied call ID as evidence, but neither invents an item nor reserves call
ownership. Separate adapters may use the same call ID.

Each identified item's semantic type is also correlated within the adapter.
Explicit string `item.type` declarations in `response.output_item.added` / `.done`
and item `type` declarations in the first accepted terminal `response.output`
snapshot establish that type. Recognized text/refusal delta and done events and
recognized content-part declarations imply `message`; function-call argument
events imply `function_call`; custom-tool input
events imply `custom_tool_call`. Recognized `response.reasoning.*`,
`response.reasoning_text.*` and `response.reasoning_summary_*` families imply
`reasoning` when an item identity is available. These families establish their
implied type if none is known, and otherwise require the established type to agree.
For example, a `function_call` item cannot later become a completed assistant
`message` under the same ID. A different explicit or implied type raises the
fixed, payload-free `ValueError("item type changed")`, with exception context suppressed.

Missing type declarations remain compatible and never clear an established type.
Unknown explicit string types stay opaque but must remain stable. Unknown event
families do not infer semantic types from arbitrary extension fields, including
nested `item.type`. No omitted type is filled into raw evidence, and an omitted
terminal type does not select assistant content. These correlations check item
kinds, not answer correctness, tool effects or authority; preview text is not
compared with the provider's terminal answer.

For each `function_call`, the first explicit nonblank `name` binds the operation.
The adapter checks typed `response.output_item.added` and `.done` items, the
top-level fields of `response.function_call_arguments.done`, and typed items in
the first accepted terminal snapshot. It binds an `arguments` string only on
`response.function_call_arguments.done` or a function item with `status` set to
`completed` in `response.output_item.done` or that terminal snapshot. Later
declarations must match exactly: `{"start":1}` and `{"start": 1}` differ.
An empty completed string counts; added placeholders, argument deltas and
unfinished item arguments are previews, not complete declarations. Extensions
do not declare operations. Missing fields neither erase earlier declarations
nor get filled in. A mismatch raises `ValueError` with `function name changed`
or `function arguments changed`, without payload data. The adapter never
authorizes or dispatches a proposal. The runner can only extract calls from an
accepted terminal; world grants and current preconditions still apply.

A `response.output_item.done` with type `function_call`, status `completed`,
concrete item/call identities and output position, a nonblank name, and a full
argument string finalizes that proposal. The first `response.completed` must
contain each finalized proposal at its established output position with explicit
matching type, completed status, identities, name and argument text. Missing or
inconsistent proposals reject the entire terminal before any state or budget is
committed. The adapter does not fill in the terminal fields or dispatch a subset.
Added items, argument deltas and argument boundaries alone do not require terminal
membership. Terminal-only calls, unsuccessful-terminal evidence and the
first-terminal policy remain supported.

The same membership rule applies to a completed `custom_tool_call` item
finalization with concrete item/call identities, position, nonblank `name` and
full string `input`. Empty input counts; whitespace and Unicode are compared
literally, not parsed or normalized. A conflicting second finalization raises
the payload-free `ValueError("finalized custom call changed")` without replacing
the original. The first accepted `response.completed` must explicitly preserve
the custom item's type, completed status, IDs, name and input at that position.
An omitted or changed field rejects the whole occurrence; no terminal field is
synthesized. Custom input deltas, input-done boundaries and unfinished items
alone do not require membership. Unsuccessful terminals and late/duplicate
terminal handling retain the first-terminal policy.

Item finalization is proposal evidence, terminal admission checks the declared
batch, and execution remains a separate authorized runner decision. In
particular, a mixed terminal that drops a finalized custom edit cannot expose
only its surviving approved read for dispatch. The durable runner records
`stream_unknown` / `malformed_event`, keeps the admitted prefix, and fences
reentry pending reconciliation without spending the read grant. A consistent
mixed terminal is admitted as evidence but the enabled runner still rejects it
as `unsupported_tool` before any dispatch. This adapter adds no custom executor.

Recognized `response.output_text.delta` / `.done`, `response.refusal.delta` /
`.done` and `response.content_part.added` / `.done` events also establish a
content kind (`output_text` or `refusal`) for
their `(item_id, content_index)` position. Recognized parts of assistant messages
in the first accepted terminal snapshot check or establish the same correlation.
A position cannot change from text to refusal or from refusal to text: either
change raises the fixed, payload-free `ValueError("content part kind changed")`,
with exception context suppressed. Different content indices and different items
may use different kinds. Repeated same-kind evidence and changed wording remain
valid, including empty strings and Unicode; no preview/terminal text comparison
occurs. Empty delta and done payloads establish their declared content kind too;
a later terminal may supply different wording but must keep that kind.
Unknown content types and arbitrary extension
fields do not establish or clear content kinds. Separate adapters own separate
correlations.

The first accepted terminal snapshot validates every output item against both
earlier evidence and the other items in that snapshot, including items without
assistant content.
Duplicate IDs within its output list are rejected even when their contents
match. Distinct items sharing a call ID reject the entire snapshot even when
their output positions are otherwise valid. Item, index, call ownership,
function declarations, finalized custom calls, semantic type and content-kind
correlations are staged together and committed only after the whole event validates.
Any correlation conflict raises `ValueError` before
returning any source or derived occurrence; it consumes no occurrence number,
character budget, item identity, output index, call ownership, function declaration,
finalized custom call, semantic type, content kind or terminal status.
This includes a conflict after valid items and assistant content in the same
terminal array: no prefix escapes. Valid subsequent events may reuse the rejected event's staged
identities and exact remaining budget.
Previously returned output stays valid. Late and duplicate terminals still
follow the first-terminal policy below and derive no snapshots.

Terminal event type and `response.status` must agree. `failed` normalizes to
`error`; `cancelled` normalizes to `incomplete`, while the original status stays
in raw evidence. A completed response requires `response.output` as a list.
Other terminals may omit output. Each output item receives a metadata occurrence
retaining its item/call identity and output position. Only assistant `message`
items have selected content: `output_text.text` and `refusal.refusal` become
separate occurrences in content order. Empty strings remain empty strings.
Other content types remain available in the terminal event's raw evidence.
Incomplete/failed terminal snapshots retain text but never become completed
formatter messages, even if an included item reports `completed`.

There is no delta accumulation, synthetic final text, timestamp sorting, or
sequence-based deduplication. `.done` text remains incomplete for readable
selection until the terminal snapshot arrives. A disconnected stream of deltas
stays partial. Use `OutputEvent.event.text` for a caller-owned streaming preview;
do not label it completed output. `format_events` handles completed-message
selection and defensive text escaping.

The first accepted terminal determines `response_status`. Subsequent identical
terminal dictionaries (ignoring `sequence_number` and object-key order) are
`duplicate`; conflicting terminals and nonterminal events after termination are
`late`. They remain raw source-linked occurrences but emit no new snapshots and
cannot change governing status. Thus a late completion after an error cannot
upgrade partial output, and a repeated completion cannot repeat the final answer.
Callers can inspect late errors without treating them as a state transition.
Validated late source occurrences still establish item/index/call/type correlations
from top-level identities or nested added/done items. A call ID first observed
after termination therefore stays owned by that item, and later omission carries
it forward without changing raw evidence. Rejected late occurrences commit no
correlations or budgets. Output arrays in late or duplicate terminals are not
revalidated for item/content semantics or used to establish correlations; they
remain raw evidence only. Recursive JSON, Unicode and budget validation still
applies to the entire event, including those arrays.
Late recognized nonterminal item, content-part declaration and payload events
must still agree with an established semantic type and content kind; they cannot
change the accepted terminal or publish another assistant snapshot.

## Evidence and limits

Each input dictionary emits its source occurrence first. Terminal item/content
derivations follow at that input position, in array order. Source references use
`origin`, `turn` (defaulting to the response ID), original `sequence_number` or
`None`, and `source="events/N"`. Terminal derivations append JSON field/index
paths such as `events/N/response/output/0/content/0`. Choose an origin that
identifies the caller-owned evidence stream; retain the original dictionaries
under these locators. There is no automatic source registry or persistence.

The source occurrence's `raw` is a detached compact JSON serialization with
Unicode escapes, not the original SSE bytes, whitespace or object identity.
It preserves JSON values and key order. Derived item/content occurrences have
`raw=None` and refer back into that serialized evidence; the formatter reports
`missing_raw` for these in raw view. The readable `text` retains exact Unicode
code points, including combining marks and emoji. Formatting can escape unsafe
controls without changing this evidence.

All retained Python strings must contain only Unicode scalar values, including
object keys, unknown fields, deltas, terminal content and late evidence. The same
rule applies to the constructor's `response_id`, `origin` and `turn` labels.
Surrogate code points U+D800 through U+DFFF raise the fixed, payload-free
`ValueError("text must contain only Unicode scalar values")` without a
payload-bearing exception chain. Validation precedes serialization: even adjacent
Python surrogate code units such as `"\ud83d\ude80"` are rejected rather than
silently combined by a JSON round-trip. Rejection emits no occurrences and changes
no terminal status, correlations or admission budgets.

An actual supplementary character such as `"\U0001f680"` is one valid Python
scalar and remains exact when raw evidence is JSON-decoded. Its ASCII JSON
serialization may spell that scalar as `"\ud83d\ude80"`; those JSON escape
characters are distinct from surrogate code points in an input Python string.
Literal backslash-u text such as Python `r"\ud800"` is also valid and remains
literal text, as do combining text and empty payload strings. No normalization,
repair or mutation of caller dictionaries occurs.

When composed through `StreamingTurn`, rejected Unicode produces a failed
`malformed_event` result containing only earlier admitted evidence and output.
The stream closes without a terminal completion. `DurableStreamingTurnRunner`
can retain that safe partial evidence in SQLite; this is an adapter failure,
not an evidence write failure. The model and publication attempts remain
unresolved, no assistant message is published, and recovery requires explicit
reconciliation before another request.

Raw view intentionally includes tool arguments, hidden reasoning, provider error
messages and unknown fields. It is a diagnostic evidence view. The caller owns
access control, sensitivity, retention and redaction; do not expose it as ordinary
chat or place credentials in event payloads. The adapter performs no logging and
validation errors do not interpolate payloads.

`EventOutputLimits` defaults to 1,000 admitted input events, 100,000 serialized
JSON characters per event, 1,000,000 total serialized characters, depth 32 and
10,000 JSON nodes per event (including keys). All limits must be positive
integers. JSON dictionaries/lists, strings, finite numbers, booleans and null
are accepted; unsupported objects, non-string keys and cyclic/deep structures
fail validation. Names are bounded to 512 code points. JSON escaping counts
toward serialized budgets; these are neither byte nor grapheme budgets.

Configured structural allowances are distinct from Python's runtime JSON
capacity. Enlarging `max_depth` and the other budgets does not guarantee that
the local runtime can traverse, serialize or decode that nesting. Runtime
`RecursionError` from the adapter's JSON traversal, serialization, detached
decoding or terminal canonicalization becomes exactly
`ValueError("event exceeds JSON structure budget")`, with the original exception
chain suppressed. This applies to fresh, partial and already terminated
adapters, including deep extension fields in late evidence. Rejection is atomic:
it emits no occurrences, charges no event or character budget, reserves no item,
index or call identity, and changes no terminal state. Earlier raw evidence,
preview text and completed output stay valid. The adapter does not change
interpreter recursion settings, truncate nesting or retry the event.

Through `StreamingTurn`, this local rejection produces a failed result with
`error="malformed_event"` and only earlier admitted raw/output evidence. The
owned stream closes without pulling a later terminal or publishing a completed
assistant occurrence. `run(raise_errors=True)` raises the fixed `ValueError`
after the same cleanup.

Limits bound admitted evidence, item correlation state and derived output.
Inputs are never silently truncated. Over-budget or malformed events raise
`ValueError`/`TypeError` before changing adapter counters, identities or status.
Repair the input or choose explicit larger budgets before retrying. Already
returned occurrences remain valid. The batch API raises rather than returning a
success-shaped partial tuple; use `feed` when partial progress must be retained.
It pulls at most `max_events + 1` inputs, using one overflow event to detect an
oversized iterable. Caller iterator exceptions, including caller-raised
`RecursionError`, propagate unchanged. Arbitrary time spent
inside a caller iterator and caller-owned input allocation are outside these
bounds. The adapter implements no timeout, provider cancellation or reconnection
policy; finite local cancellation is cooperative as described above.

## Verification

From the repository root, with the documented development environment:

```powershell
python -m pytest tests/test_event_output.py tests/test_streaming_turn.py tests/test_formatting.py -q -o pythonpath=src
```

Hand-authored protocol-shaped dictionaries test exact Unicode/deltas, source
paths and identities, proposal/reasoning exclusion, incomplete/error handling,
late and duplicate terminals, terminal call-ID carry-forward and conflict
rejection, invalid identities, atomic rejection, resource
limits and iterator failure against the real formatter. Identity regressions also
cover output-index collisions, duplicate terminal IDs, call-ID ownership
conflicts, and rejection after staging a new correlation, followed by valid
evidence using the same remaining budgets. Late-evidence regressions cover call
ownership first learned after termination, conflicting claims, omitted call IDs,
unchanged terminal publication and atomic rejection with exact remaining budgets.
Unicode regressions reject lone and adjacent surrogate code units in nested
values/keys and the last item of a terminal array, before and after termination,
then reuse rejected identities, calls and indices with exact remaining budgets.
Valid scalar text and literal escape spellings retain exact raw-decoded evidence,
derived text and source paths without mutating caller dictionaries.
Isolated subprocesses use the supplied interpreter with unchanged recursion
settings to establish real standard-library JSON nesting exhaustion, then test
atomic adapter rejection and stream cleanup with larger configured allowances.
Prerequisite exhaustion must occur; it is never skipped. These checks cover
arrays, objects, terminal extension evidence, dictionary/list/mixed cycles,
fresh/partial/terminated adapters, exact remaining budgets, guarded batch
iteration, private diagnostic markers and exception-based stream failures.
Moderate nesting and small shared acyclic subtrees retain complete source-linked
results and exact raw-decoded values; source identities and cyclic links remain
intact. Configured structural exact limits and their first excess remain distinct
from runtime exhaustion. Input allocation and effects still belong to the caller;
finite batch adaptation owns the acquired reader's synchronous cleanup.
A closeable fixture stream through the real `StreamingTurn` verifies that a call
ownership conflict, semantic-kind conflict or invalid Unicode fails local
composition, retains only earlier admitted evidence, publishes no completion and
closes the one constructed stream exactly once. Diagnostics omit provider
content and call/argument values; no retry, handler dispatch or effect settlement
occurs.
Semantic-kind regressions cover explicit added/done/terminal declarations,
implied text/refusal/argument/input/reasoning types, omitted and unknown types,
types first learned late, distinct items and separate adapters. A rejected terminal
with a valid prefix leaves exact event/character budgets and staged types/identities
available for deliberate valid reuse. Counted dictionary streams check exact
prior raw/output evidence and deterministic telemetry, stop before a later
terminal, and retain failure and cleanup when `raise_errors=True` rethrows the
fixed error. Repeated run/close calls do not consume or retry the stream.
Content-position regressions cover text/refusal changes in both directions across
delta/done families and terminal snapshots, including rejection after valid
terminal items and content. Subsequent valid evidence reuses staged item/call/type
and content correlations with exact remaining budgets and publishes the literal
terminal answer once. Terminal-only mixed parts, independent items/indices,
changed wording, empty text, Unicode, exact source paths, opaque metadata,
late/duplicate terminals and adapter isolation remain covered. A counted provider
iterator through the real `StreamingTurn` stops at conflicting refusal evidence,
retains the admitted text only, reports `malformed_event`, emits no completed
answer and closes exactly once.
Content-part declaration regressions cover both lifecycle families, exact raw
empty/Unicode text, matching repeated declarations, independent positions and
contradictions with payloads and terminal snapshots in both directions. Malformed
declarations and semantic conflicts leave admission budgets, identities and
first-terminal status unchanged. A refusal declaration followed by a completed
text snapshot rejects before returning any completed output; a matching refusal
retains literal text and terminal content provenance. Deterministic closeable
providers through the real `StreamingTurn` and formatter check visible
`malformed_event` failure, only admitted original evidence, one close and no
completed answer or retry; a matching stream yields exactly one completed answer.
These are deterministic dictionary-protocol checks, not live provider conformance.
Finite batch regressions retain a generator reading a real UTF-8 file across an
event-budget rejection and verify closure and its finalizer before the error is
observed, with exactly two pulls. Distinct iterable/iterator fixtures check single
acquisition and cleanup, configuration/acquisition failures, bounded rejection,
caller exception identity and combined processing/cleanup failures. Successful
batch output keeps literal assistant text and exact formatter provenance. Deferred
cleanup tests check fixed diagnostics, no deferred body execution and disposal of
fresh native coroutine/generator results.
Cancellation regressions retain a generator over real UTF-8 JSONL evidence,
request a stop on its first pull and independently verify one pull, no feed or
terminal consumption and file release before exception delivery. Reopening the
unchanged evidence with a fresh token retains the literal saved answer,
supplementary/combining Unicode, complete state and original formatter source
paths. Counted readers cover acquisition, feed, exhaustion and successful-close
requests, caller failure precedence, exact cancellation exception identity and
synchronous/deferred cleanup failures without retries or draining.
CLI HTTP/subprocess checks use same-kind empty/done prefixes for successful
terminal text and refusal rendering and durable publication. Separate conflicting
refusal events and terminal snapshots retain the earlier preview without
publication or automatic retry.
Reasoning-family regressions reject a later assistant delta or terminal message
under the same item identity, including after valid terminal items. They also
reject reasoning evidence for established message items before and after a
terminal. Unknown extension fields do not override the family's implied type;
reasoning metadata without an item identity establishes no item correlation.

Verify the durable consumer separately:

```powershell
python -m pytest tests/test_streaming_store.py -q -o pythonpath=src
```

These regressions read safe partial evidence through an independent SQLite
connection, reopen the store read-only, and verify unresolved model/publication
attempts, no assistant publication, one stream close and both continuation fences.
Direct storage rejection and actual SQLite write-failure coverage remain separate
from early adapter rejection.

The installed-world regression sends two finalized scoped reads over scripted
loopback SSE. Omitting one from the terminal leaves the admitted prefix and an
unresolved `malformed_event` attempt, with no handler entry, grant receipt,
continuation or publication. Reopening the session preserves the replay fence.
The complete control reads both pinned ranges, consumes two exact grants and
sends both correlated outputs in one continuation before publishing the answer.
This exercises the installed HTTP, file and SQLite boundaries, not a live model.

An offline wheel build and temporary target installation exercise adapter
imports and formatting with
isolated Python outside the checkout. These establish local dictionary and
installed-package formatting behavior, not live provider conformance. No
provider SDK, browser renderer or external network connection is needed.
