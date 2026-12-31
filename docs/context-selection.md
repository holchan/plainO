# Explicit context selection

Use the selection API when context should be derived from an explicit set of
caller-provided records. It resolves only in-memory `Record` objects; source
keys are opaque identifiers, never paths to open. It does not determine which
record is authoritative, read archives or files, or treat quoted text as an
instruction.

Source identity uses the literal Unicode values of scope, key and revision on
both records and pins, not a host string subclass's equality, hashing or display
conversion. `CI` and `ci` are distinct keys in either input order; an absent
literal scope/key raises `MissingSourceError`, and a case-only different revision
raises `StaleSourceError`. Equal roles and whole-body digests cannot substitute
another discussion. No case folding or Unicode normalization is performed.
Confirmed malformed aliases retain scope/key/revision diagnostic order across
multiple fields. Comparison type/value errors preserve missing/stale lookup;
cancellation and callback failures propagate, with cleanup failures as causes.

```python
from plaino.context import Record, Source, assemble
from plaino.context_selection import RecordSelection, select_records

current_rule = Record(Source("chat", "policy", "2", "user"), "Keep drafts private.")
archived_note = Record(Source("archive", "notes", "5", "assistant"), "idea|Quoted text.|tail")

passages = select_records(
    (current_rule, archived_note),
    (
        RecordSelection("chat", "policy", "2", 0, len(current_rule.text)),
        RecordSelection("archive", "notes", "5", 5, 17),
    ),
)
context = assemble("chat", instructions=passages[:1], selected=passages[1:], max_items=2, max_bytes=64)
```

`RecordSelection(scope, key, revision, start, end, expected_sha256=None, *,
expected_role=None)` pins one source revision
and a zero-based, half-open range of Python Unicode character indices. Add a
cross-scope record only by including a selection that explicitly names its
scope, key and revision. Output follows the selection entries' order regardless
of record collection order. Repeating a selection repeats its passage. Duplicate
input records with the same scope, key and revision fail as ambiguous rather
than selecting whichever appeared first.

`select_records(records, selections, *, max_records=1000, max_selections=1000,
max_selected_bytes=1000000, cancellation=None)` returns an immutable tuple of existing
`Passage` values. Each passage retains the matched record's original `Source`
(including its role) and exact offsets; the record and its text are not changed.
Out-of-bounds ranges raise `ValueError` and are never clamped. Invalid collection
entries raise `TypeError`. If the collection has no matching scope and key,
`MissingSourceError` is raised; if it has that source at a different revision,
`StaleSourceError` raises the fixed diagnostic `requested pinned revision is
unavailable`. Both remain distinct `LookupError` subclasses. The stale diagnostic
intentionally no longer enumerates revisions; neither error includes supplied or
requested revisions, scopes, keys, roles or text. Callers can inspect their own
original records to choose an available pin. Neither error silently switches to a
newer record. Repeated revision labels in the same scope and key are ambiguous
even if their origin roles differ.

To carry a browsed quotation into another conversation, retain both
`RetrievalHit.passage.source` and `RetrievalHit.sha256`. Use
`RecordSelection.from_source(source, *, start, end, expected_sha256=None)` to
pin the exact scope, key, revision and original speaker:

```python
pin = RecordSelection.from_source(
    hit.passage.source, start=4, end=15, expected_sha256=hit.sha256,
)
passage, = select_records(replacement_records, (pin,), max_selected_bytes=11)
```

For an original user discussion `Use Python 3.13`, this returns `Python 3.13`
at `[4,15)` in 11 UTF-8 bytes. A replacement assistant record with the same
scope, key, revision and text raises
`StaleSourceError("requested source role does not match")`.
A changed unquoted prefix such as `Not Python 3.13` instead fails the original
digest. Neither failure returns earlier passages or pulls a later selection.
Check the original evidence before deliberately choosing a different pin.

An explicit `expected_role` must be nonblank Unicode scalar text. After finding
a unique triple and validating its source labels, selection compares the role
literally, without normalization or caller-defined string comparison, before
any body access, even for empty ranges. Diagnostics contain no supplied labels
or body. Omitting the role or passing `None` preserves legacy role-agnostic
selection; all six original positional arguments remain valid. Duplicate
triples remain ambiguous even when a role pin could distinguish them.

A host can convert only a verified passage into the existing CLI
`--archive-evidence` JSON: its source's `scope`, `key`, `revision`, `role`, plus
`start` and `end`. The digest remains a host-side check, not a new CLI field.
Use `--evidence-archive`, `--evidence-scope` and governed `--durable-stream`
options to submit it as historical evidence, not current instructions. This
handoff is not atomic with a later replacement of the archive before CLI use.

For example, reopen governed chat after explicitly adopting `Use Python 3.14`.
Given past user records `past/CI@r1` and `past/ci@r1`, both containing
`Use Python 3.13`, pin the reviewed `CI` source and whole-body digest, then select
`[11,15)` with `max_selected_bytes=4`. The returned passage retains `CI`, role
`user` and text `3.13`, even with a case-insensitive host ID. Serialize only that
passage's source and offsets into `--archive-evidence`. A missing exact `CI` or
three-byte allowance must fail selection before invoking the CLI; no new send or
journal change occurs. The quotation remains evidence under the corrected rule,
not a governing adoption or an extra copy of conversation history.

`expected_sha256` must be exactly 64 lowercase hexadecimal characters representing SHA-256
of the original text encoded as strict UTF-8, with no normalization. Malformed
pins raise `ValueError` at construction. The digest excludes source metadata,
including the role; `expected_role` is a separate pin. The digest checks equality
with caller-retained evidence and cannot authenticate a source or establish
instruction authority.

After the character precheck and range validation, each pinned occurrence scans
the whole body in chunks of at most 4096 characters, even for an empty quote.
Invalid Unicode anywhere in that body raises `ValueError` with `original text
must be valid UTF-8`. A digest mismatch reports `requested original digest does
not match`. Neither diagnostic includes text or digest values. Either failure
stops selection immediately and discards any earlier passages. The byte limit
applies only to selected ranges and does not bound total verification work.
Omitting the digest or passing `None` keeps body validation local to the range.

Pin labels (`scope`, `key`, `revision`) must be nonempty strings containing
only Unicode scalar values. `RecordSelection` rejects surrogate code points,
including adjacent high/low surrogates, with a fixed `ValueError` diagnostic:
`<field> must contain only Unicode scalar values`. After finding a pinned record,
`select_records` checks all four retained source fields (`scope`, `key`,
`revision`, `role`), even for an empty selected range. Invalid selected metadata
raises `ValueError` with `source <field> must contain only Unicode scalar values`
before range checks, body slicing or encoding. These diagnostics include no
supplied values and suppress displayed exception context, including an active
caller exception. No passage tuple is returned and no later selection is read.

`Source` and `Record` construction remains unchanged. Unselected source labels
and bodies are caller-owned and are not subject to Unicode admission here.
Literal supplementary characters, combining sequences and backslash-u strings
remain exact; labels and text are never normalized, combined or repaired.

Both collections may be generators. The keyword limits accept nonnegative
integers, excluding booleans; invalid limits raise `ValueError` before either
input is opened. Callers may explicitly choose other finite limits. Counters are:

- `max_records`: all input record entries scanned to build the index, including
  unselected sources and distinct revisions. The full admitted collection is
  indexed before selections are read, so unselected duplicate identities still
  fail as ambiguous.
- `max_selections`: all selection entries, including repeated and empty ranges.
- `max_selected_bytes`: the aggregate strict UTF-8 bytes of the selected ranges,
  counting repeated occurrences separately. Offsets remain character indices.
  Empty ranges cost zero bytes. Digest verification adds no byte charge.
  Source metadata and later provider framing are excluded.

After validating limits, `select_records` acquires `iter(records)` exactly once
and calls that iterator's optional `close()` exactly once on exhaustion or
failure. Only after the source snapshot is admitted and released does it acquire
`iter(selections)`, also exactly once, and finalize that acquired iterator before
returning or raising. Iterable wrappers are not closed in place of their
iterators. Lists and tuples need no cleanup method. A generator that opens a
reader in a `with` block can therefore release it before the caller receives a
result or rejection, even if the caller retains the generator. Cleanup does not
consume further entries or undo entries already consumed.

Cleanup must finish synchronously. A cleanup-only exception propagates and no
passage tuple is published. If admission or iteration also failed, that exact
original exception object remains primary and the cleanup exception becomes its
explicit cause. Source admission or cleanup failure leaves selections unopened.
Coroutine, generator, async-generator and custom-awaitable cleanup returns raise
`TypeError("selection iterator cleanup must be synchronous")`; they are never
awaited, advanced, scheduled or retried. An unstarted native coroutine is closed
without executing its body to prevent an unawaited warning. Other returned work,
including suspended coroutines and generators, remains caller-owned and is not
closed by the selector. Cleanup exceptions are caller-owned diagnostics and are
not sanitized by this API.

Count overflow raises `ValueError` upon receiving the first excess entry:
at most `max_records + 1` records or `max_selections + 1` selection entries are
consumed. The excess entry is not indexed or materialized, and nothing after it
is requested. Record overflow does not open or consume the selections input.
With a zero count limit, an empty collection succeeds and its first entry fails.
Determining that a generator ends at an exact limit still requires its normal
end-of-iteration probe; iterator failures propagate unchanged.

Byte overflow raises `ValueError` without truncating text. After selected source
metadata admission, the range's character length is checked against the remaining
byte allowance before range validation, slicing or encoding. The exact half-open
range is then validated and counted directly from the original text in fixed-size
strict UTF-8 encoding chunks,
with at most 64 KiB of live encoding/counting scratch independently of passage
length. Only after byte admission is the complete requested substring copied
into a `Passage`; rejected ranges allocate neither a full substring nor a full
encoded copy. This bound excludes caller-owned strings and input containers,
admitted substring and output storage, source indexes, result bookkeeping,
iterator execution and total process memory. It does not bound the admitted
substrings or returned passages.
Without a digest pin, a selected range containing surrogate code points raises
`ValueError` with `selected text must be valid UTF-8` during byte counting.
With a digest pin, the earlier whole-body check reports invalid original text.
The underlying `UnicodeEncodeError` is not exposed as the selection error, and
its displayed exception context is suppressed so ordinary exception strings,
representations and formatted tracebacks contain no selected payload. Text is
never normalized, combined or repaired. Only a digest pin extends body validation
outside the quote. Item limits, range validation and the obvious byte-overflow precheck
keep their relative order; `assemble` retains its separately owned admission
behavior.
Once a candidate reaches strict UTF-8 admission, its entire selected text is
validated before reporting byte overflow. A surrogate near its end therefore
still raises the invalid-text diagnostic even when an earlier valid prefix
already exceeds the byte allowance. An obvious character overrun fails at the
precheck without inspecting an invalid tail.
An exact aggregate byte limit succeeds, including for multibyte characters.
Every failure returns no partial tuple. Inputs are not modified, but already
consumed generator entries cannot be restored; retry with fresh inputs and an
appropriate explicit limit or a smaller caller-selected collection.
For unusable labels, choose a source with scalar labels or supply a replacement
record with usable provenance and a fresh explicit pin; originals are never
rewritten to repair labels. Retry with fresh iterators. Missing and stale pins
retain their distinct errors, and recovery never silently selects another revision.
Stale, invalid-metadata and invalid-text failures request no later selections.
Caller iterator exceptions still propagate as the original exception objects;
their diagnostics are caller-owned and are not sanitized by this API.

Pass an optional `plaino.cancellation.CancellationToken` to stop local selection
cooperatively. Other values raise `TypeError` before either input is acquired.
After argument validation, an already requested token raises
`CancellationRequested` before `iter(records)`. The exception preserves the
token's literal reason and `turn_id`. Omitting the keyword or passing `None`
retains the same selection behavior and admission limits.

Checkpoints run before and immediately after source and selection iterator pulls
(including normal exhaustion), between bounded hashing and range encoding chunks,
before acquiring selections and before returning the complete tuple after cleanup.
A request during iterator acquisition is observed before its first pull. Blocking
iterator code, cleanup and an individual encoding chunk must return control before
the next checkpoint can observe cancellation; the API does not interrupt them.
An observed request returns no prefix, consumes no later entry, and releases each
acquired iterator exactly once. Unacquired inputs remain untouched. Cancellation
stays primary if that cleanup fails, with the cleanup exception as its cause.
A cleanup-only failure also prevents publication.

The selector never retries reads or calls `mark_stopped`, `mark_unknown`, or
`close` on the token. The host owns those observations and token lifetime. Original
records, pins and earlier completed selections remain unchanged. Cancellation
does not adopt source text as instructions or interpret source labels as paths.

For example, this generator-backed selection preserves an archive quote and
an explicit empty occurrence within an exact six-byte allowance. Run the Python
examples from the repository root with `src` on `PYTHONPATH`, or with the package
installed:

```python
from plaino.context import Record, Source, assemble
from plaino.context_selection import RecordSelection, select_records

def records():
    yield Record(Source("archive", "notes", "3", "assistant"), "prefix|\u00e9\U0001f642|tail")

def selections():
    yield RecordSelection("archive", "notes", "3", 7, 9)
    yield RecordSelection("archive", "notes", "3", 9, 9)

passages = select_records(
    records(), selections(), max_records=1, max_selections=2, max_selected_bytes=6,
)
assert [p.text for p in passages] == ["\u00e9\U0001f642", ""]
context = assemble("chat", selected=passages, max_items=2, max_bytes=6)
assert context[0].kind == "evidence"
assert context[0].passage.source.role == "assistant"

try:
    select_records(records(), selections(), max_selected_bytes=5)
except ValueError as error:
    assert "max_selected_bytes" in str(error)
else:
    raise AssertionError("the six-byte quote must exceed a five-byte allowance")
```

Selection criteria are the caller's allowlist, not a search query. The selector
does not rank records or infer relevance from their contents. An assistant-origin passage
remains assistant-origin evidence; pass it through `assemble(..., selected=...)`
to keep its context kind as `evidence`. A quoted request inside that passage
does not acquire instruction authority through selection.

These operations are deterministic local transformations. They do not
authenticate archive revision claims, establish instruction currentness, resolve
conflicts, enforce an overall context budget or call a model. Selection admission
limits do not authorize cross-scope instructions or replace that final budget. Apply
`assemble`'s item and UTF-8 byte bounds after selection. The caller remains
responsible for supplying a current instruction snapshot and intentionally
choosing any evidence to include.

## Find a reviewed quote in another revision

Reusing old offsets after a line insertion can select different words. Give
`locate_quote_in_revision` the retained `Passage` and two `Record` values, for
example from `archive.get(original_pin)` and `archive.get(target_pin)`. Supply
the separately retained SHA-256 of each complete UTF-8 body, not hashes computed
from the bodies being checked now. Use 64 lowercase hex digits without a
`sha256:` prefix. The two source revisions must differ; their scope, key and
role must agree. Revision labels imply no order.

```python
from dataclasses import asdict
import json
from plaino.context import Passage, Record, Source
from plaino.context_selection import locate_quote_in_revision

original = Record(Source("archive", "notes.txt", "a", "tool"), "Use Python 3.13")
target = Record(Source("archive", "notes.txt", "b", "tool"), "Note:\r\nUse Python 3.13")
reviewed = Passage(original.source, 0, 15, "Use Python 3.13")
moved = locate_quote_in_revision(
    reviewed, original, target,
    original_sha256="b7280aeda60813580c29ff4fb0dd9040cae48d6301b9be2af1f0b9492c9c7854",
    target_sha256="32adffe3126b50aecda3c13e76ee991b716dc9911330e83cde5a89e74cb276a3",
    max_source_bytes=37, max_selected_bytes=15,
)
assert moved == Passage(target.source, 7, 22, reviewed.text)
pin = json.dumps({**asdict(moved.source), "start": moved.start, "end": moved.end})
```

The source limit covers both bodies together. The selected limit charges the
quote once. Both are required nonnegative integer UTF-8 byte limits. Offsets
are half-open Unicode character indices; CRLF counts as two characters. The
match is literal: no case folding, newline conversion or Unicode normalization.
Source labels, bodies, quote text and digest pins use built-in string values,
including when callers supply string subclasses. Overridden equality, string
conversion or search cannot change source identity or the text charged to the
byte limits. The returned passage contains literal strings; inputs stay unchanged.

`StaleSourceError` means the reviewed source or text no longer agrees at the
retained range, or a whole-body digest differs. Recheck the originals and
receipts, including unquoted text. Empty quotes, invalid ranges, incompatible
targets, malformed digests and budget overruns raise `ValueError`.
`QuoteNotFoundError` means no match; `AmbiguousQuoteError` means multiple
matches, even overlapping ones. Review the target yourself rather than
falling back to the old range or choosing the nearest occurrence.

Matching words cannot establish equivalent meaning. The operation does not
read files, change either original, adopt a rule or send a request. Only after
reviewing the surrounding text and confirming the target, pass `pin` as one
`--archive-evidence` argument to the [governed CLI](cli.md) with that archive
and allowed scope. The quote remains historical evidence under current rules.
