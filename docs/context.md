# Scoped context

`plaino.context` implements pure selection and assembly operations. It does not run a
conversation, extract decisions, store memory, read files or call a model.

`Source(scope, key, revision, role)` identifies caller-supplied original evidence.
Keys and revisions are opaque strings, not paths to resolve. Roles are preserved
verbatim; `document`, `user` or an adapter-specific role can all describe origins.
`Record(source, text)` holds the original text. These values are immutable.

`select(record, start=..., end=...)` copies exactly one passage. Offsets are
zero-based, half-open Python Unicode character indices, not UTF-8 byte offsets,
grapheme indices or tokens. Both bounds are required. Invalid bounds raise
`ValueError`; nothing is clamped or normalized. Empty passages are permitted.
The resulting `Passage` retains source identity, origin role and offsets, with only
the selected text. It does not retain the rest of the record. Selecting an old
revision uses that old text even when a newer record is also available.

## Quote a hit with its qualification

Use `select_line_window` when you know the exact hit but want the condition
on the following line. Keep the SHA-256 of the **entire original** at acquisition,
independently of the record you will check later. No archive or index is required.

```python
from hashlib import sha256
from plaino.context import Record, Source, select, select_line_window

text = "Draft only.\r\nUse Python 3.13\r\nUntil Friday.\r\nOther work."
pin = sha256(text.encode("utf-8")).hexdigest()
original = Record(Source("past", "note", "1", "user"), text)
hit = select(original, start=24, end=28)
quote = select_line_window(original, hit, expected_sha256=pin,
                           before=0, after=1, max_bytes=32)
assert (quote.start, quote.end) == (13, 45)
assert quote.text == "Use Python 3.13\r\nUntil Friday.\r\n"
```

The nonempty anchor must match all four source fields and the exact text at
its offsets. Selection never searches for a replacement occurrence. The pin
must be 64 lowercase hexadecimal digits and match even unquoted text. All
lines touched by `[start, end)` are included; an end at the next line's start
does not touch that line. CRLF is one ending, lone CR and LF also end lines,
and a final terminator creates no extra line. Endings are retained. `before`
and `after` count available neighboring lines, stopping at the record edges.
Both counts and `max_bytes` must be nonnegative integers, not booleans.
The full original is hashed in strict UTF-8 chunks, but only the window is
charged. At 31 bytes this example raises `ValueError` before copying the
result; it never drops the condition to fit.

For saved chat, try this in a fresh directory with the same `original` and
`pin`. Reopen the [archive](evidence-store.md) and use a [literal index](retrieval.md)
to acquire just the four-byte occurrence before choosing its neighbors:

```python
from dataclasses import asdict
import json
from plaino.evidence_store import EvidenceStore
from plaino.retrieval import LiteralIndex, RetrievalLimits, RetrievalQuery, retrieve

EvidenceStore("past.sqlite", allowed_scopes=("past",)).archive((original,))
store = EvidenceStore("past.sqlite", allowed_scopes=("past",))
records = store.records("past", max_records=1, max_archive_bytes=4096)
limits = RetrievalLimits(1, 4096, 5, 5, 4)
query = RetrievalQuery("3.13", ("past",), "pinned", limits, (original.source,), ("user",))
index = LiteralIndex(unit="occurrence")
index.rebuild(records, limits=limits)
hit, = retrieve(records, query, index).hits
quote = select_line_window(records[0], hit.passage, expected_sha256=pin,
                           before=0, after=1, max_bytes=32)

selection = {**asdict(quote.source), "start": quote.start, "end": quote.end}
args = ["--evidence-archive", "past.sqlite", "--evidence-scope", "past",
        "--archive-evidence", json.dumps(selection), "--max-evidence-bytes", "32"]
```

After inspecting `quote`, the host can add `args` to a [governed durable CLI](cli.md)
invocation. The CLI reads the pinned range from the archive, not a caller-written summary.
The old user's words remain evidence under the current rule `Use Python 3.14`.
Selection alone neither reads the archive nor submits a turn.

## Combine selected quotes

Call `plaino.context.combine_overlapping_passages` explicitly before assembly
or conversation preparation. It returns an immutable tuple of `Passage` values
using only the supplied text. For example, given a reopened `EvidenceStore` and
an assistant source `pin` for `old Python 3.13 private`:

```python
from plaino.context import combine_overlapping_passages
from plaino.context_budget import OptionalEvidence

quotes = (store.select(pin, start=11, end=15), store.select(pin, start=4, end=12))
combined = combine_overlapping_passages(
    quotes, max_inputs=2, max_input_bytes=12, max_result_bytes=11,
)
selected = tuple(OptionalEvidence(passage) for passage in combined)
```

Pass `selected` to `prepare_conversation_context` alongside current authority.
Only `Python 3.13` at `[4, 15)` remains as historical evidence. It does not
become an instruction. Direct `assemble` still retains and charges repetitions.

Only nonempty ranges sharing at least one character and the same scope, key,
revision and origin role can merge. Source labels are compared by their literal
built-in string contents, never host-defined equality, hashing or display conversion.
Shared characters must agree exactly or `ValueError` is raised. Duplicates,
contained ranges and chains of overlaps
produce one union, retaining original character offsets. Results follow each
group's first input position. Empty, touching and disjoint selections stay
separate; no original is fetched and no intervening text is filled in.

All three keyword limits are required nonnegative integers. `max_inputs` counts
actual tuple entries including empty ones; tuple-subclass length and iteration
overrides do not change admission or consumption. `max_input_bytes` counts all
input text, including repetitions; `max_result_bytes` counts all returned text. Both use
strict UTF-8, excluding metadata and provider framing. Exceeding a limit raises
`ValueError` without a partial result. Supply a tuple of passages, not a reader
or a list; invalid input types raise `TypeError`.

## Assemble context

`assemble(scope, instructions=(), selected=(), messages=(), max_items=...,
max_bytes=..., cancellation=None)` returns an immutable tuple of
`ContextItem(kind, passage)` values. All arguments after `scope` are keyword-only:

1. Current instructions, in supplied order, marked `instruction`.
2. Deliberately selected passages, in supplied order, marked `evidence`.
3. Local messages, in supplied order, marked `message`.

Instructions and messages must belong to the requested scope; a mismatch fails.
Only `selected` permits deliberate evidence from another scope. Repeated passages
are retained and counted each time. Calling again starts from the supplied inputs;
there is no global conversation, inherited batch or implicit archive selection.

Assembly acquires each group with `iter` only when that group is reached, after
validating the top-level scope and limits. It owns that exact acquired iterator
for the call and invokes its optional synchronous `close()` once on exhaustion or
rejection, before opening the next group or returning context. It does not close
the iterable wrapper separately or acquire later groups after a failure. Retain
original records separately; a fresh explicit call needs fresh readers when the
previous ones have been consumed or closed.

To stop local assembly cooperatively, pass a caller-owned
`plaino.cancellation.CancellationToken` as `cancellation`. Only that type or `None`
is accepted; invalid values fail before any group is acquired. An already requested
token raises `CancellationRequested` before iteration, retaining its literal
`reason` and `turn_id`. Omitting the argument, passing `None`, and passing an active
token produce identical context and enforce identical item and UTF-8 byte limits.
`Source`, `Record`, `Passage` and `select` do not require a token.

Assembly checkpoints before and immediately after each group acquisition, before
and after each pull (including exhaustion), between source-label validation and
body accounting chunks of at most 4096 characters, after cleanup, and before
returning. A request observed at a checkpoint stops further consumption and local
validation, closes only the exact acquired reader once, and raises without returning
a partial or completed tuple. A request from `iter`, `next` or `close` is observed
at the next checkpoint; execution inside caller code cannot be interrupted.
Cancellation remains primary if cleanup also fails, with cleanup retained as its
`__cause__`, including when cleanup itself requests cancellation and then fails.
Assembly never marks the token stopped, closes it, settles an effect, or mutates
originals or earlier contexts. The host owns stop and outcome observations; these
checkpoints provide no external cancellation or atomic admission guarantee.

Iteration and admission errors remain the primary exception, with their identity
preserved. If cleanup also fails, its exception is retained as the explicit
`__cause__`. A cleanup-only failure propagates instead of returning a successful
tuple; cleanup is never retried. A cleanup return that is awaitable, a generator
or an async generator raises `TypeError` (`context iterator cleanup must be
synchronous`). Assembly does not await or advance deferred work. It synchronously
disposes only fresh native coroutine and generator returns without running their
bodies. Other deferred returns, including suspended work and async generators,
remain caller-owned; cleanup implementations must retain them for explicit
disposal. Cleanup exceptions can contain caller-supplied diagnostics.

Assembly admits only Unicode scalar text in its `scope` and every retained source's
`scope`, `key`, `revision` and `role`. It checks the assembly scope before opening
any group iterator, even for empty context. It checks source fields as each passage
is consumed, including empty passages in all three groups, before comparing scopes
or encoding body text. Lone high/low surrogates and adjacent Python surrogate code
units raise `ValueError` naming only the field category, without source labels or
payload-bearing displayed exception chains. Rejection stops consumption without
returning a partial tuple. Valid supplementary characters, combining sequences and
literal backslash-u names are preserved exactly, without normalization or repair.

This admission belongs to `assemble`, not the original-value constructors or
`select`. Callers may retain original records and source labels containing
surrogates; selection still copies the exact requested range. Assembly checks no
unselected text, so a valid passage remains usable when its original record contains
surrogate text elsewhere. Originals and previously returned contexts are unchanged.

The caller owns the current instruction snapshot. To apply a correction, pass the
new current passages on the next call; keep the former records separately as
evidence. Assembly does not infer acceptance, resolve conflicting instructions,
choose the highest revision, or turn a brainstorm into authority. Manually authored
`Passage` values must describe the source truthfully; these pure operations do not
authenticate an external archive or decide whether a supplied instruction is current.

`kind` and the source's origin `role` serve different purposes. Selecting an old
assistant statement marks it as evidence while retaining its assistant origin.
No provider role mapping or text quoting format is universal. An adapter
must explicitly map these items, keep evidence distinct from instructions, validate
supported roles and tool-call/result relationships, and account for its own framing
and token limits. This module does not validate tool exchanges or produce a
provider-ready request on its own.

Both limits are mandatory nonnegative integers. `max_items` bounds the number of
items; `max_bytes` bounds the sum of selected text encoded as strict UTF-8. Metadata,
provider framing and tokens are excluded; metadata admission does not charge bytes
against this text-only budget. A body whose character count already exceeds the
remaining byte allowance is rejected without scanning its Unicode. Otherwise the
entire body receives strict UTF-8 validation: invalid Unicode raises
`UnicodeEncodeError` even after a valid prefix exceeds the byte allowance. The
error retains the full selected body and absolute, half-open character offsets
within that body, including adjacent surrogate code units without repair.
An excess raises `ValueError` naming the limit, before any result is returned.
Every supplied passage is required: there is no silent
truncation or optional-history dropping. Select fewer/smaller passages or deliberately
increase the limit. Empty text still counts as an item.

Assembly visits at most `max_items + 1` input items before rejecting excess count,
and holds only the bounded result and selected-text references. Strict UTF-8 body
accounting uses at most 64 KiB of live scratch independently of passage length;
it never encodes a whole large passage at once. This bounds accounting scratch,
not caller-owned text or metadata, result bookkeeping, execution inside a
caller-supplied iterator, or total process memory. No archive scan or persistent
cache occurs.

Run [the focused example](../examples/context.py) after the local installation in
the [README](../README.md). It leaves a rejected cloud-database brainstorm among
the originals, uses a current offline instruction, selects only an old UTF-8 label
passage, and assembles an independent arithmetic question separately.

## Integration limits

These operations are ordinary Python functions with no runtime dependencies.
They return context values to the caller. Persistence, provider requests, tool
dispatch, recovery and chat presentation belong to [other APIs](../README.md).
