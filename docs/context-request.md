# Prepare a scoped Responses request

`plaino.context_request.prepare_context_request(scope, items, *, model,
max_items, max_bytes, cancellation=None)` bridges explicitly assembled
`ContextItem` values to a Responses request dictionary. Import the module directly. It prepares values
only: it does not call a provider, read files or archives, select memory, adopt
authority, dispatch tools, or change a session. A caller still owns current
instructions, deliberate evidence selection, token budgeting and submission.
This is structural request preparation; it does not guarantee that a model will
follow instructions or disregard quoted instructions.

## Complete example

This example uses real [Authority](authority.md) decisions, a correction,
[explicit selection](context-selection.md) of an archived assistant suggestion,
and local user/assistant history. All records are supplied in memory; the
archive identity does not cause an archive read.

```python
from plaino.authority import Authority, adopt, propose
from plaino.context import Record, Source, assemble, select
from plaino.context_request import prepare_context_request
from plaino.context_selection import RecordSelection, select_records

def whole(record):
    return select(record, start=0, end=len(record.text))

old = Record(Source("chat", "policy", "1", "user"), "Publish drafts.")
correction = Record(Source("chat", "policy", "2", "user"), "Keep drafts private.")
decision = Record(Source("chat", "decision", "1", "user"), "Adopt this rule.")
archive = Record(
    Source("archive", "suggestion", "saved-3", "assistant"),
    "omit|Publish drafts.|tail",
)
question = Record(Source("chat", "question", "1", "user"), "Where do drafts go?")
reply = Record(Source("chat", "reply", "1", "assistant"), "They stay private.")

authority = Authority("chat")
for current_record in (old, correction):
    proposal = propose(authority, "storage", whole(current_record))
    authority = adopt(
        authority, proposal, decision=whole(decision), current_record=current_record,
    )

selected = select_records(
    (archive,), (RecordSelection("archive", "suggestion", "saved-3", 5, 20),),
)
items = assemble(
    "chat", instructions=authority.instructions, selected=selected,
    messages=(whole(question), whole(reply)), max_items=4, max_bytes=200,
)
prepared = prepare_context_request(
    "chat", items, model="example-model", max_items=4, max_bytes=4096,
)
assert prepared.payload["instructions"] == "Keep drafts private."
assert [message["role"] for message in prepared.payload["input"]] == [
    "user", "user", "assistant",
]
assert prepared.provenance[1].source == archive.source
assert prepared.provenance[1].request_path == ("input", 0, "content", 0, "text")
```

`prepared.payload` has exactly `model`, `instructions`, and `input` keys. The
model is the supplied nonempty string, not a provider catalogue lookup.
Instructions are joined in supplied order with two LF characters (`"\n\n"`)
between passages, including empty passages; absent instructions produce `""`.
Evidence and conversation passages use the [messages](messages.md) schema and
public safety limits, one text message per occurrence. Conversation
origin roles must be `user` or `assistant` and remain those provider roles.
`system`, `developer`, `tool`, and other conversation roles fail explicitly;
these passages cannot represent correlated tool calls/results.

## Evidence and provenance

Each evidence passage becomes a **user** message whose single `input_text`
part is a compact, strict JSON evidence envelope. The example's first input
text is:

```json
{"kind":"evidence","source":{"scope":"archive","key":"suggestion","revision":"saved-3","role":"assistant"},"start":5,"end":20,"text":"Publish drafts."}
```

Scope, key, revision, original role, half-open source offsets and selected text
are preserved. Text is JSON escaped, including quotes, backslashes and control
characters. Roles such as `system`, `assistant` and `tool` inside this envelope
are data; they never choose a provider instruction role. Only evidence may
cross scopes. Instruction and conversation source scopes must match `scope`.
The builder verifies structural scope and ordering, not the authenticity or
currentness of caller-supplied source claims.

`prepared.provenance` is an immutable tuple of `RequestProvenance` entries in
input occurrence order, not a dictionary keyed by source. Each entry contains:

- `item_index` and `kind`: the zero-based supplied occurrence and its context kind;
- `source`, `start`, `end`: the original `Source` and half-open source range;
- `request_path`: keys/indices locating a string inside `prepared.payload`;
- `request_start`, `request_end`: half-open Python character offsets in that string.

For instructions, the target range selects just that passage inside the joined
instructions string, excluding joining LFs. For conversation it selects the
entire message text. For evidence it selects the **entire envelope string**;
parse that string with `json.loads` and read `text` to recover the selected
passage. Source and request offsets count Python Unicode characters, not UTF-8
bytes, so a supplementary character counts as one character. Duplicate ranges
and empty passages retain separate entries and distinct request locations.

The payload contains fresh mutable dictionaries/lists. Editing it cannot change
the original records, assembled tuple, or another prepared request. Provenance
is local metadata and is excluded from the provider payload. It describes the
payload at preparation time; callers that edit the payload must prepare again
before relying on its locations.

## Recover a sent passage

`read_submitted_passage` recovers one explicitly selected evidence occurrence
from one complete, published `TurnStore.recovery_page` row. It takes the saved
`session_id`, `turn_id`, zero-based `item_index`, and explicit `max_items`,
`max_envelope_bytes`, and `max_selected_bytes` allowances:

```python
from plaino.context_budget import OptionalEvidence
from plaino.context_request import read_submitted_passage
from plaino.store import TurnStore

with TurnStore("quotes.sqlite", read_only=True) as store:
    page = store.recovery_page("original", limit=1, max_effects=16, max_bytes=500_000)
    row, = page["rows"]
passage = read_submitted_passage(
    row, session_id="original", turn_id=row["turn_id"], item_index=1,
    max_items=32, max_envelope_bytes=4096, max_selected_bytes=512,
)
selected = [OptionalEvidence(passage)]
```

Here the first turn has one governing item followed by the quote. Count all
retained occurrences, including instructions, not just `input` messages.
Pass `selected=selected` to `prepare_conversation_context` with the later
session's binding and current authority. This does not submit a turn.

The reader accepts the shipped direct and durable-stream proposal shapes only.
It checks the saved session binding, `plaino.conversation.submission/1`, aligned
origins and provenance, the exact initial model request in the proposal and
attempt (including JSON types in tool definitions), all four source fields,
evidence framing, and half-open offsets. Governing sources must belong to the
project, required effects to the project or session, and messages to the session
with matching roles. Only selected evidence can come from outside both scopes.

For streams, the observed publication marker must name the initial model effect.
The reader matches its terminal response to the first published response and
its observation to the published stream. With tools enabled it checks the
effect, request and stream in round zero, not the final continuation. It
charges the compact envelope's strict UTF-8 bytes before decoding and charges
the decoded passage before returning a detached `Passage`. Duplicate selected
occurrences remain separately addressable by `item_index`. All limits are
nonnegative integers (not booleans). A missing, omitted, mismatched, malformed
or over-budget selection raises `ValueError` without returning partial text.

This is historical evidence from the sent request. It does not read or refresh
the source file, authenticate the original file, adopt a rule, access a store,
call a model, or execute an effect. A governing item, required effect, recent
message, current input, or matching JSON in a later continuation is not a
selection. Unlike live file selection, this returns the old text and original
character range even if the file changed. The file revision identifies the
whole original; the passage is not a whole-record archive. Unlike
`trace_position`, this reader needs no in-memory preparation or original items.

## Find published quotes by original source position

If the file has changed, use the saved `Source` (exact scope, key, revision and
role) and a zero-based Python character position in that revision. For example,
the governed CLI selected `version.txt:4:20` and `version.txt:15:19` from
`old Use Python 3.13. private`. Given the page and imports from the passage
example, choose the shorter quote at the first digit:

```python
from plaino.context_request import find_submitted_quotes

def select_version(page, saved_source):
    limits = dict(max_items=32, max_envelope_bytes=4096, max_selected_bytes=512)
    quotes = find_submitted_quotes(
        page, session_id="original", source=saved_source, position=15,
        max_matches=8, **limits,
    )
    chosen, = (hit for hit in quotes if (hit.start, hit.end) == (15, 19))
    row, = (row for row in page["rows"] if row["turn_id"] == chosen.turn_id)
    passage = read_submitted_passage(
        row, session_id="original", turn_id=chosen.turn_id,
        item_index=chosen.item_index, **limits,
    )
    return OptionalEvidence(passage)
```

The tuple contains detached `SubmittedQuote` locators in page then item order.
Overlaps and duplicates remain separate; only `selected` evidence covering
`start <= position < end` qualifies. At 19 only the longer quote matches.
The example requires exactly one short quote; if several match, choose by turn
and item too. Pass the result as `selected=[select_version(page, saved_source)]`
to `prepare_conversation_context` under the later session's current authority.
Only an explicit runner call sends it. Lookup itself never opens files, reads
an archive, contacts a provider or adopts a rule.

All limits and the position are nonnegative integers, not booleans. `max_items`
counts all items across published preparations, including nonselections.
`max_matches` counts matching occurrences; `max_envelope_bytes` and
`max_selected_bytes` total their strict UTF-8 envelope and decoded text bytes
respectively. Keep the recovery page's own `max_bytes` bounded: even selections
outside the filter are checked against their canonical envelopes, without
spending the matching byte allowances. A contradictory source or range cannot
hide a quote. Wrong-session rows, invalid claims, failed passage checks or
excess budgets raise `ValueError` without a partial result. Unpublished and
unprepared turns are skipped. An empty tuple says nothing about other pages:
continue with `next_after_id` and the same `upper_id` if needed.

The installed-wheel scenario uses a temporary journal and scripted loopback
HTTP. To retain its journal, run pytest from a fresh working directory with
the explicit selector `tests/test_submitted_sources.py::test_installed_reuse_by_original_position`
(use the absolute test path outside the checkout). This copies the closed
journal to `.state/source-position.sqlite` and refuses an existing destination.
Ordinary suite runs keep the journal in pytest's temporary directory.

## Trace a selected character

Call `prepared.trace_position` with the original assembled items, scope and
model. Supply a tuple path and a zero-based Python character position in the
payload string at that path. Continuing the example, select the first letter
of the archived quote in its envelope.

```python
path = ("input", 0, "content", 0, "text")
envelope = prepared.payload["input"][0]["content"][0]["text"]
hit = prepared.trace_position(
    items, scope="chat", model="example-model", request_path=path,
    position=envelope.index("Publish"), max_items=4, max_bytes=4096,
)
assert (hit.item_index, hit.kind) == (1, "evidence")
assert hit.source == archive.source
assert hit.original_offset == 5
```

The immutable `RequestCharacter` identifies the occurrence in `items`, its
kind, the exact `Source` including original role, and the absolute character
offset in that revision. Duplicate passages have distinct item indices.

- `("instructions",)` addresses joined instructions. Each inserted LF returns
  `None`. LFs inside an instruction retain their source.
- `("input", index, "content", 0, "text")` addresses a conversation string or
  evidence envelope. Conversation characters map directly. Only the contents
  of the evidence `text` field map to the passage. Metadata, punctuation and
  the enclosing quotes return `None`. Both characters of `\n` and all six of
  `\u0000` map to their respective single source characters. A supplementary
  character occupies one position. Use the string before outer wire encoding.

Each lookup rebuilds the complete request using the preparation limits below
and compares the payload and all provenance before attributing any character.
Pass explicit `max_items` and `max_bytes` for that rebuild. The same iterator
consumption and cleanup rules apply, so retain the assembled tuple for repeated
lookups. The lookup leaves the prepared request and originals unchanged and
sends nothing. A mismatch, unsupported path, missing index or position outside
the string raises `ValueError`. Indices and positions require nonnegative
integers and reject booleans. After a mismatch, check the original inputs and
prepare again.

## Bounds and failure behavior

Pass a caller-owned [CancellationToken](cancellation.md) as `cancellation` to
stop local preparation cooperatively. Only `CancellationToken` or `None` is
accepted; unsupported values fail before acquiring the items iterator. A token
already requested raises `CancellationRequested` before acquisition, retaining
the exact `reason` and `turn_id`. Omitting the token or passing `None` preserves
the same payload, provenance and byte accounting as an active token.

Preparation checkpoints before and after each item pull, between fixed chunks
of at most 256 characters during nonblank/scalar validation, strict UTF-8
counting and both layers of JSON escaping, and before returning the completed
request. Cancellation during evidence materialization also stops before the
next chunk. Observing cancellation raises without returning a partial request
or pulling later items. The acquired iterator is released once before that
exception reaches the caller; a distinct iterable wrapper remains caller-owned.
If cleanup also fails, the cancellation exception remains primary and cleanup
is its explicit cause. Cancellation requested during successful cleanup also
prevents publication.

These checkpoints do not interrupt a blocked caller iterator or cleanup, start
threads, retry work, submit requests, or record `stopped` or
`external_outcome_unknown` on the token. The host owns those observations.
Original inputs remain unchanged and can be deliberately prepared again with a
new active token. Construction of the token and request preparation initiate
no provider work.

The caller must retain `assemble`'s group order: instructions, then evidence,
then conversation (`message` kind), with any group optionally absent. Unknown
kinds and out-of-order groups fail rather than being reclassified or sorted.
Supply an ordered iterable; strings, bytes, mappings and sets are rejected.
Input iteration consumes at most `max_items + 1` occurrences and fails on the
first excess occurrence. A known capacity failure stops preparation before the
next occurrence is requested. A source failure encountered before any known
limit violation propagates unchanged; an unreachable later source failure
cannot replace a limit error. No partial prepared result is returned and no
provider is called on any failure.

Once `iter(items)` succeeds, preparation releases that acquired iterator exactly
once through its optional `close()` before returning a result or raising an
admission/iteration failure. It does not separately close the supplied iterable,
drain unread occurrences, or reacquire the iterator. Plain iterators without
`close` remain supported. Invalid configuration and an oversized empty request
do not acquire or close anything; a failed `__iter__` does not trigger cleanup
of the unacquired iterable. Acquisition failures propagate as the same exception
object, including `StopIteration` raised by `__iter__`. Caller reader code may
perform I/O during iteration and cleanup; preparation does not interpret source
keys as file paths.

Cleanup must finish synchronously. Recognizable coroutine, generator and async
generator close functions (including callable objects) are rejected before
invocation. Awaitable, generator and async generator results from apparently
synchronous close functions are also rejected without executing deferred work.
An unstarted native coroutine result is disposed without running its body;
suspended deferred work is never resumed or finalized by preparation.
Unsupported deferred cleanup raises
`TypeError("request iterator cleanup must be synchronous")`. A cleanup failure
blocks successful preparation and propagates unchanged, including `StopIteration`
raised by `close()`. If admission or iteration already failed, that
same original exception remains primary and cleanup failure is retained as its
explicit cause. No partial payload is returned in either case. Reader release
does not alter admitted text, roles, original ranges or provenance.

Both limits must be nonnegative integers, excluding booleans. Scope and model
must be nonempty strings. At this standalone boundary, scope, model, retained
source fields and selected passage text must contain only Unicode scalar values.
Lone high or low surrogates and adjacent Python high/low surrogate code units
are rejected without combining, replacing, normalizing or dropping text. A real
supplementary character remains valid. Only retained values are checked; invalid
unselected text in a caller-owned original does not invalidate a valid passage.

Invalid Unicode raises a fixed, payload-free `ValueError` with one of these
messages, without a displayed encoding-exception chain:

- `scope must contain only Unicode scalar values`
- `model must contain only Unicode scalar values`
- `source scope must contain only Unicode scalar values`
- `source key must contain only Unicode scalar values`
- `source revision must contain only Unicode scalar values`
- `source role must contain only Unicode scalar values`
- `passage text must contain only Unicode scalar values`

These checks apply even to local-only provenance and metadata accompanying empty
selected text. Invalid scope/model fails before opening the items iterator.
Existing type/nonblank checks, structural checks and capacity precedence remain
in place. This sanitization covers locally detected unusable text; exceptions
raised by caller iterator code propagate unchanged. Other malformed values raise
`TypeError` or `ValueError`. Repair invalid input or deliberately select less
context instead of expecting truncation, automatic role changes, or a fallback
request. Originals remain caller-owned, successful values and provenance retain
their exact text and offsets, and preparation never submits work.

`max_bytes` bounds the entire request as:

```python
import json

encoded = json.dumps(
    prepared.payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"),
).encode("utf-8", errors="strict")
assert len(encoded) <= 4096
```

This includes model, instructions, joining LFs, evidence envelopes, message
framing, JSON punctuation and escaping (including the envelope's escaping as
a JSON string inside the request). An exact byte limit succeeds; one byte less
fails. Even an empty context needs request framing bytes. Local provenance is
excluded. A later transport's encoding may differ; this is the specified local
compact representation, not a provider token estimate. `assemble`'s text byte
budget remains separate and does not account for these request bytes.

After configuration validation, preparation checks the complete empty request
with the supplied model, empty instructions and an empty input array. If that
already exceeds `max_bytes`, it raises `ValueError("request exceeds max_bytes")`
without opening the items iterator. Each valid occurrence then adds its exact
compact wire contribution, including escaped joining LFs, message framing and
commas, and evidence metadata and double escaping. The first accumulated
overrun raises the same request-byte error before another occurrence is pulled.
Counting never serializes the entire growing prefix, and instructions are joined
only after every occurrence fits. Evidence is counted both as UTF-8 envelope
text and as a JSON-escaped string inside the outer request. An envelope is
materialized only after that occurrence passes its text, input-array and request
limits. Rejected models and instructions likewise need no complete encoded or
escaped copy.

The messages value layer's additional limits remain enforced: at most 1,000
evidence/conversation messages, 262,144 UTF-8 bytes per text part (including an
evidence envelope), and 1,000,000 bytes for the compact input array. Raising the
request limits does not disable those limits. These are checked while preparing
each message, before requesting another occurrence. Message validation, count
and input-array errors remain visible, taking precedence over the full-request
byte check on the same occurrence. The item bound and structural/Unicode
validation precede serialization of that occurrence; the existing obvious text
length rejection may detect request overflow before message validation.

Preparation uses at most 64 KiB of live encoding, escaping and counting scratch,
independent of individual model, instruction, selected body or source-label
length. It validates retained Unicode in full and counts character-local JSON
escapes and strict UTF-8 in bounded chunks, including both layers of evidence
escaping. This scratch bound excludes caller-owned inputs, actual admitted
payload strings, final joined instructions, local provenance and per-item
bookkeeping. It is not a bound on total memory or execution time. Iterator
execution can perform arbitrary work before yielding; this API neither limits
that work nor interrupts a blocked iterator. Preparation does not choose which
passages to drop or take ownership of
[context budget policy](context-budget.md).

From the checkout root, verify with:

```console
python -B -m pytest tests/test_context_request.py -q -o pythonpath=src
```
