# Revision-pinned textual evidence

`plaino.evidence_store.EvidenceStore` optionally archives original `Record`
values in an explicitly selected SQLite file. Reopen that file in another
session or process to retrieve an exact `Source` revision or character range.
Original text, source scope, key, revision and origin role are preserved, without
summarizing, normalizing or promoting historical text into current instructions.
Direct chat and pure context APIs do not require an archive.

## Archive and reuse

Run this example with the package installed or `src` on `PYTHONPATH`. The
temporary directory is only for the example; use an application-owned path in an
existing directory to retain evidence across application restarts.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from plaino.context import Record, Source, assemble
from plaino.evidence_store import EvidenceStore

source = Source("earlier-chat", "storage-notes", "draft-1", "assistant")
original = Record(source, "idea|Publish drafts?|tail")

with TemporaryDirectory() as directory:
    path = Path(directory) / "evidence.sqlite"
    writer = EvidenceStore(path, allowed_scopes=["earlier-chat"])
    assert writer.archive([original]) == 1

    # This constructor can instead run in a later process using the same path.
    reader = EvidenceStore(path, allowed_scopes=["earlier-chat"])
    assert reader.get(source) == original
    assert reader.revisions("earlier-chat", "storage-notes") == (source,)
    quote = reader.select(source, start=5, end=20, max_selected_bytes=15)
    context = assemble("current-chat", selected=[quote], max_items=1, max_bytes=15)
    assert context[0].kind == "evidence"
    assert context[0].passage.source.role == "assistant"
    assert context[0].passage.text == "Publish drafts?"
```

The source remains assistant-origin evidence, including a quoted request. Obtain
current accepted instructions separately through the governing-state API and
apply final context budgets when assembling context. The archive does not
authenticate source claims, select relevant history, decide authority, send
context, call a model or dispatch effects.

## Browse pins before selecting original text

Use `sources` when you know the allowed archive scope but have not chosen a key
or revision. It returns source metadata under explicit pin and byte allowances,
without scanning or loading original bodies. Then deliberately select a bounded
quote from a discovered pin and prepare it as evidence:

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from plaino.context import Record, Source, assemble
from plaino.context_request import prepare_context_request
from plaino.evidence_store import EvidenceStore

with TemporaryDirectory() as directory:
    path = Path(directory) / "evidence.sqlite"
    writer = EvidenceStore(path, allowed_scopes=["earlier-chat", "private"])
    writer.archive([
        Record(Source("earlier-chat", "storage-notes", "10", "assistant"),
               "idea|Publish drafts?|tail"),
        Record(Source("earlier-chat", "storage-notes", "2", "user"),
               "Keep drafts private."),
        Record(Source("private", "other-note", "1", "user"), "Private observation."),
    ])

    # Reopen with deliberately narrower scope policy; no known key is needed.
    reader = EvidenceStore(path, allowed_scopes=["earlier-chat"])
    pins = reader.sources("earlier-chat", max_sources=2, max_metadata_bytes=100)
    assert [(pin.key, pin.revision) for pin in pins] == [
        ("storage-notes", "10"), ("storage-notes", "2"),
    ]
    # Here the caller chooses the older assistant observation explicitly.
    quote = reader.select(pins[0], start=5, end=20, max_selected_bytes=15)
    context = assemble("current-chat", selected=[quote], max_items=1, max_bytes=15)
    request = prepare_context_request(
        "current-chat", context, model="example", max_items=1, max_bytes=1000,
    )
    assert request.payload["instructions"] == ""
    assert quote.text == "Publish drafts?"
    assert quote.source.role == "assistant"

    page = reader.source_page("earlier-chat", limit=1, max_metadata_bytes=100)
    assert page["rows"] == (pins[0],) and not page["exhausted"]
    cursor = {"after_id": page["next_after_id"], "upper_id": page["upper_id"]}
    reopened = EvidenceStore(path, allowed_scopes=["earlier-chat"])
    page = reopened.source_page("earlier-chat", limit=1, max_metadata_bytes=100, **cursor)
    assert page["rows"] == (pins[1],) and page["exhausted"]
    assert reopened.select(page["rows"][0], start=0, end=4, max_selected_bytes=4).text == "Keep"
```

Browsing does not rank pins, choose current revisions, validate original bodies
or promote historical requests into governing instructions. An admitted pin can
still have a malformed original; the bounded `select` validates the entire body
when it is actually acquired. Binary ordering is deterministic, not chronology.
Selection, current authority and provider submission remain caller decisions.
`prepare_context_request` preserves the complete evidence envelope and original
provenance; it performs no provider request. Metadata, selected-text and final
request byte allowances are separate boundaries.

For a large archive, start directly with `source_page`; `sources` is not a
prerequisite. Save the two cursor integers between processes and resume on the
same append-only archive and scope. The cursor grants no access. Start over to
see later inserts, or if the archive is replaced or rowids are renumbered.
To quote a chosen pin in governed chat, pass its scope, key, revision and role
with explicit `start` and `end` offsets to `--archive-evidence`.

## Verify a quote after a file changes

Keep the `Source` returned by `acquire_files` in your capture receipt, outside
the archive you will check. File capture pins the complete UTF-8 file as
`sha256:` followed by the digest. For other records, retain a digest of the
complete original text encoded as strict UTF-8 at capture time; arbitrary
revision labels have no digest semantics. Do not derive the expected digest
from the archive being checked.

For a version inside a long line starting with `{"python":"3.13",`, use the
retained `old/ci.json` file pin `saved_ci` and the known character offsets:

```python
from plaino.evidence_store import EvidenceStore

reader = EvidenceStore("saved.sqlite", allowed_scopes=["old"])
quote = reader.select(
    saved_ci, start=11, end=15, max_selected_bytes=4,
    expected_sha256=saved_ci.revision.removeprefix("sha256:"),
)
assert (quote.start, quote.end, quote.text) == (11, 15, "3.13")
```

Only the four quoted bytes count against the allowance. Verification still
scans the entire archived file. If even the unquoted tail differs, stop on
`StaleSourceError` before preparing or submitting the comparison. Check the
receipt and archive rather than retrying without the digest.

For a whole-line quote, suppose the captured `notes.txt` started with two identical
`Use Python 3.13` lines ending in CRLF. In a later session, use the retained
file pin `saved_note` to select the second occurrence, even if the live file
now says `Use Python 3.14` or has been deleted:

```python
from plaino.evidence_store import EvidenceStore

reader = EvidenceStore("saved.sqlite", allowed_scopes=["old"])
quote = reader.select_lines(
    saved_note, start_line=2, end_line=2, max_selected_bytes=17,
    expected_sha256=saved_note.revision.removeprefix("sha256:"),
)
assert (quote.start, quote.end, quote.text) == (17, 34, "Use Python 3.13\r\n")
```

The quote keeps the old revision and tool role. Pass it as `OptionalEvidence`
to `prepare_conversation_context` separately from the current governing rules.
Selection neither opens the live file nor builds an index, dispatches a tool,
sends a request or adopts a rule. An equal archive copy works: matching content
does **not** authenticate the source, the archive or the capture receipt.

## Rebuild a scoped retrieval index

`records` enumerates every original in one explicitly allowed scope without
requiring known source keys. Supply finite record and byte limits; the operation
returns a complete tuple or raises, never a truncated prefix. Use that tuple to
rebuild the existing replaceable [`LexicalIndex`](retrieval.md):

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from plaino.context import Passage, Record, Source
from plaino.evidence_store import EvidenceStore
from plaino.retrieval import LexicalIndex, RetrievalLimits, RetrievalQuery, retrieve

with TemporaryDirectory() as directory:
    path = Path(directory) / "evidence.sqlite"
    r1 = Source("project", "deployment", "r1", "user")
    r2 = Source("project", "deployment", "r2", "user")
    writer = EvidenceStore(path, allowed_scopes=["project", "private"])
    writer.archive([
        Record(r1, "Falcon timeout is 10 seconds."),
        Record(r2, "Falcon timeout is 30 seconds, only for staging."),
        Record(Source("project", "z-notes", "opaque", "assistant"), "Grow tomatoes."),
        Record(Source("private", "deployment", "r3", "user"), "Private observation."),
    ])

    # Reopen after restart with only the deliberately selected scope allowed.
    reader = EvidenceStore(path, allowed_scopes=["project"])
    limits = RetrievalLimits(3, 1000, 10, 10, 1000)
    originals = reader.records("project", max_records=limits.max_records,
                               max_archive_bytes=limits.max_archive_bytes)
    assert tuple(record.source for record in originals) == (
        r1, r2, Source("project", "z-notes", "opaque", "assistant"),
    )
    index = LexicalIndex()
    index.rebuild(originals, limits=limits)
    query = RetrievalQuery("Falcon timeout", ("project",), "all", limits)
    assert retrieve(originals, query, index).passages == (
        Passage(r1, 0, 29, "Falcon timeout is 10 seconds."),
        Passage(r2, 0, 47, "Falcon timeout is 30 seconds, only for staging."),
    )
    current = RetrievalQuery("Falcon timeout", ("project",), "current", limits, pins=(r2,))
    assert retrieve(originals, current, index).passages == (
        Passage(r2, 0, 47, "Falcon timeout is 30 seconds, only for staging."),
    )
```

The archive retains both revisions. Binary source-key then revision ordering
provides repeatability, not chronology or currentness (`"10"` sorts before
`"2"`). A `current` query requires caller-selected pins; no pins means no
results. Enumeration neither promotes historical instructions nor creates
another canonical store. The derived index can be discarded and rebuilt.

## Public API

- `EvidenceStore(db_path, *, allowed_scopes)` initializes archive schema version
  1 at that exact file. Relative paths are pinned at construction. Blank paths
  and `:memory:` are rejected; parent directories are not created. Importing the
  module performs no storage access or database discovery. Each operation closes
  its own connection; no `close()` call is needed.
- `allowed_scopes` is a read-only `frozenset` copied from the required iterable
  of scope strings. An empty allowlist denies every scope. A bare string is
  rejected, rather than interpreted as individual scope names. Each write,
  lookup, range selection, revision listing and enumeration checks the allowlist.
  Changing the caller's original collection does not change an existing instance.
- `archive(records) -> int` explicitly stores a batch of original `Record`
  values and returns the number newly inserted after commit. The identity is
  `(scope, key, revision)`. An identical repeat, within a batch or across
  processes, is idempotent. Different text or role for the same identity raises
  `SourceConflictError` and rolls back the entire batch. New revisions preserve
  old revisions, even when the new revision has a different origin role.
  The store binds source fields and original text as literal SQLite `TEXT`,
  without changing or applying the host's `sqlite3` adapter for `str`. For
  example, even if that adapter converts CRLF to LF, capturing
  `b"CI\r\n3.13!\r\n"` preserves both line endings and the range `[4, 8)`
  still quotes `3.13`. This cannot restore text changed before capture or
  repair previously altered rows. Check a retained digest before relying on
  old offsets; on mismatch, recover a verified original from a trusted copy.
- `get(source: Source) -> Record` requires all source fields, including the
  revision and role. It never substitutes a different revision or reads a source
  key as a path. Editing or deleting an external source file cannot alter an
  archived original.
- `select(source, *, start, end, max_selected_bytes=None, expected_sha256=None) -> Passage` reads the pinned original and copies
  a zero-based, half-open range of Python Unicode character indices. Supplementary
  characters count as one character; combining characters retain their separate
  offsets. Empty ranges are valid. Negative, reversed, noninteger or out-of-range
  bounds raise `ValueError`; ranges are never clamped or text truncated.
  Without either option, selection preserves the full-original read.
  `expected_sha256` is optional. When supplied, it must be exactly 64 lowercase
  hexadecimal digits (no prefix), validated before database access. Selection
  hashes the complete strict UTF-8 text in the same snapshot as the pin, role
  and range, even without a byte limit or for an empty range. A mismatch raises
  `StaleSourceError` without returning a passage. With `None` there is no digest
  check, even for a revision starting with `sha256:`.
  A finite `max_selected_bytes` must be a nonnegative integer excluding `bool`,
  validated before database access. It counts only the selected text's strict
  UTF-8 bytes, independently of SQLite's file encoding. An exact fit succeeds;
  overflow raises `ValueError("selection exceeds max_selected_bytes")` without
  returning a partial passage. An explicit empty range with allowance zero
  succeeds, including at the end of the original.
  This mode reads the exact identity, role and body through one SQLite snapshot,
  decoding and validating the entire stored original in fixed-size chunks while
  retaining only admitted selected text. Invalid stored evidence outside the
  range still fails, including after selected-byte overflow. Lookup, provenance
  and range errors remain failures; no revision is substituted. The allowance
  bounds retained body bytes, not source metadata, Python object overhead,
  SQLite's native page cache, total scan I/O or time. Large originals still
  require a complete validation scan. With small metadata and allowance, tiny
  selection and oversized-range rejection avoid full-body Python allocation.
- `select_lines(source, *, start_line, end_line, max_selected_bytes, expected_sha256) -> Passage`
  uses **one-based inclusive** positive integer line numbers. CRLF, lone CR and
  lone LF end physical lines and remain in the quote. A final unterminated line
  counts; a trailing terminator does not create another line. Empty originals,
  reversed windows and missing lines raise `ValueError`, never a clamped result.
  The returned offsets are zero-based, half-open Python character indices.
  The required nonnegative integer allowance counts strict UTF-8 bytes including
  terminators. Booleans are not integers here. `expected_sha256` must contain
  exactly 64 lowercase hexadecimal digits, without a prefix. One read snapshot
  covers the pin, role, line boundaries and digest of the complete UTF-8 text,
  including the unquoted suffix. A mismatch raises `StaleSourceError` without
  a passage. Selection opens the existing archive read-only. If it moves after
  store construction, selection fails without recreating it. Construction itself
  can still create an archive. SQLite compares the role before returning it;
  a conflicting role is validated in chunks, not copied into Python in full.
  The body scan through EOF uses fixed decoding space plus admitted text, not
  a list of lines or a copy of the original.
- `revisions(scope, key) -> tuple[Source, ...]` lists all archived revision pins
  for that allowed source without loading original text. An unseen source
  returns `()`. Binary revision ordering provides deterministic output, not
  chronology: revision strings are opaque and there is no implicit latest pin.
- `sources(scope, *, max_sources, max_metadata_bytes) -> tuple[Source, ...]`
  browses all pins in exactly one allowed scope through one SQLite snapshot,
  in binary source-key then opaque-revision order. It reads only source fields;
  it never projects or incrementally scans `original_text`. An empty allowed
  scope returns `()`, including with zero allowances. Both required limits must
  be nonnegative integers excluding `bool`, checked before database access.
  Each pin counts once, including multiple revisions. Metadata bytes count
  strict UTF-8 encodings of scope, key, revision and origin role, including
  repeated fields, independently of file encoding. An exact fit succeeds;
  the first excess raises `ValueError("sources exceeds max_sources")` or
  `ValueError("sources exceeds max_metadata_bytes")` without publishing a prefix.
  Before loading each admitted pin, incremental reads validate and measure its
  four nonblank TEXT fields with fixed-size scratch. Malformed metadata uses
  the payload-free `invalid stored evidence record` error, taking precedence
  over byte overflow in that row. Pin overflow stops before validating the
  excess pin; no later rows are admitted after any excess. Rejected large labels
  are never materialized whole. These limits bound retained UTF-8 metadata,
  not Python object overhead, SQLite's native cache, validation I/O or time.
  Unlike `records`, this operation does not attest original-body validity.
- `source_page(scope, *, limit, max_metadata_bytes, after_id=0, upper_id=None)`
  returns a dictionary. `rows` is a tuple of detached `Source` pins in increasing
  insertion rowid order, strictly after `after_id` through `upper_id` inclusive.
  The first call captures that scope's highest rowid (zero for an empty scope).
  Each call uses one SQLite snapshot and the same metadata-only validation and
  strict UTF-8 byte accounting as `sources`. `limit` must be a positive integer;
  the byte allowance and supplied positions are nonnegative integers. Booleans
  are not accepted. A page stops before the first pin that would exceed either
  allowance. If even the first pin cannot fit, `ValueError` names
  `max_metadata_bytes`; increase it and retry from the same position.
  When `exhausted` is false, pass `next_after_id` as `after_id` and retain
  `upper_id`. Otherwise `next_after_id` is `None`, including for empty pages.
  Sparse scopes may require scanning intervening rows; limits bound returned
  metadata, not elapsed time.
  Scope predicates preserve literal text even if the host registers a SQLite
  string adapter; neither a cursor nor an adapter grants access to another scope.
- `records(scope, *, max_records, max_archive_bytes) -> tuple[Record, ...]`
  reads all originals for exactly one allowed scope through one SQLite read
  snapshot. An empty allowed scope returns `()`, including with zero limits.
  Both required limits must be nonnegative integers (excluding `bool`) and are
  validated before database reads. Each original counts once; bytes are the sum
  of strict UTF-8 sizes of scope, key, revision, role and original text, including
  repeated metadata and empty bodies. This is independent of file encoding and
  SQLite storage overhead. Exact fits succeed. The first excess raises
  `ValueError("archive exceeds max_records")` or
  `ValueError("archive exceeds max_archive_bytes")`; no tuple or prefix is
  returned. Record overflow is detected without fetching the excess original's
  fields. Before loading each admitted original, a read-only incremental scan
  validates and measures all five fields in fixed-size chunks, decoding the file
  encoding and counting strict UTF-8 bytes. Rejected payloads are never loaded
  whole into Python. Validation finishes for that row even if it exceeds the
  byte budget, so malformed stored evidence still takes precedence over byte
  overflow; these limits bound retained payloads, not validation I/O or time.
  No later rows are admitted after an excess. A deliberate larger-limit
  call starts a new snapshot and can succeed. Malformed rows use the same stored
  evidence validation as `get`; SQLite errors propagate. Reads and reopen leave
  archive rows, schema, file encoding, unrelated scopes and other owners intact.

Source labels must be nonblank strings. Text may be empty. All stored strings
must contain Unicode scalar values; surrogate code points raise `ValueError`
before writes. Subject to the file-encoding restriction below, Unicode, whitespace,
NUL, line endings and distinct composed and decomposed spellings round trip
exactly. Caller iterables are consumed and validated before acquiring a write
lock; encoding compatibility is checked within the transaction before inserts.
Callers must bound batches and original
sizes; `get` and `select` without a finite allowance load the full original.
Bounded selection remains original evidence; use `assemble(selected=[quote], ...)`
and `prepare_context_request` to preserve its literal envelope and provenance.
The selected-text allowance does not budget the complete serialized request;
apply that boundary's own limits separately. Iterator exceptions propagate
without committing pending records; independently performed caller effects are
outside the batch transaction.

Existing SQLite files may use UTF-8, UTF-16le or UTF-16be encoding. Readback uses
SQLite's UTF-8 text interface independently of the file encoding, preserving
originals, character offsets and source pins without changing that encoding.
SQLite replaces U+FFFE and U+FFFF with U+FFFD when converting UTF-8 bindings to
UTF-16. For UTF-16le and UTF-16be files, `archive` therefore rejects either scalar
in any source field or original text with `ValueError`, rejecting the entire
batch before any inserts. `get`, `select`, `revisions`, `sources` and `records` also reject
those scalars in requested pins or scopes before lookup so distinct identities
cannot alias.
Scope denial still precedes lookup validation. UTF-8 files preserve both scalars
exactly, including ranges and idempotent repeats. Use a new UTF-8 database if
these values are needed; the archive never converts a shared file's encoding.
This check cannot recover originals already replaced by an earlier writer;
rearchive those from their original source into a UTF-8 file.
Stored non-TEXT cells and invalid UTF-8 interface values are rejected with
payload-free archive diagnostics.

## Errors and recovery

| Error | Meaning and caller action |
| --- | --- |
| `ScopeDeniedError` (`PermissionError`) | The explicit allowlist excludes the scope. Denial happens before existence lookup; choose scope policy deliberately. |
| `MissingSourceError` (`LookupError`) | No archived record has this allowed scope and key. Archive an original explicitly or correct the reference. |
| `StaleSourceError` (`LookupError`) | The revision is unavailable or the complete original differs from the retained digest. Check the archive and trusted receipt; nothing automatically advances the pin. |
| `SourceConflictError` (`ValueError`) | A pinned identity has different original text or role, or lookup requests a mismatched role. Preserve the existing original and use the correct identity or a distinct revision. |
| `ValueError` | Invalid labels, Unicode, ranges, limits, stored cells or unsupported schema version. An excess names `max_selected_bytes`, `max_sources`, `max_metadata_bytes`, `max_records` or `max_archive_bytes`; deliberately choose larger finite limits if appropriate. Correct inputs, restore a valid archive or use compatible software; unsupported versions are not migrated or overwritten. |
| `sqlite3.Error` | SQLite rejected the operation, for example because of locking, storage failure or an incompatible schema. The batch rolls back; resolve the underlying cause before retrying. |

Missing and stale errors are the existing classes from
[`context_selection`](context-selection.md), also importable from
`plaino.evidence_store`. Archive-owned diagnostics do not include source labels
or evidence bodies. Caller iterator exceptions and SQLite diagnostics remain
owned by those boundaries.

## Persistence and ownership

The only owned tables are `plaino_evidence_meta` (schema version) and
`plaino_evidence_records` (complete originals). The primary key addresses an
original by scope, key and revision. There is no separate authoritative search
index, current-revision pointer, global discovery location or persisted context
cache. Derived indexes and [`ContextCache`](context-cache.md) values can be
discarded and rebuilt from original records. Back up the explicit SQLite file;
losing a cache does not lose originals, but losing the archive does.

The file may be shared with the existing optional `GoverningStore`, `TurnStore`
and `GrantStore`. The archive does not change their tables, SQLite's global
`user_version`, journal mode, accepted governing history, conversation/effect
rows or permission receipts. It archives only caller-supplied textual evidence;
it does not import or mirror those owners' operational histories.

Writes use short `BEGIN IMMEDIATE` transactions with full synchronous commits;
reads use a consistent SQLite transaction. Independent instances, threads and
processes coordinate through SQLite locking, with its default five-second busy
timeout and no automatic application retry. A batch commits entirely or not at
all, including on a later conflict or database error. Original records are
immutable through this API. The allowlist is caller-supplied access policy, not
database authentication, encryption or protection against direct database
modification. Readback rejects invalid stored TEXT cells but cannot authenticate
coordinated rewriting by another database writer.

## Verification

From the checkout root with the project's configured Python environment:

```powershell
python -B -m pytest tests/test_evidence_store.py -q -o pythonpath=src
```

Tests use real SQLite files, child-process writer exit and fresh-process readback,
independent expected Unicode passages, concurrent duplicate/conflict writers,
cross-scope denials, failed batch rollback (including a real SQLite trigger
failure), unsupported versions and malformed stored cells. They also exercise
coexistence with the other SQLite owners, rebuilding context after cache loss,
deleted external sources, pinned relative paths and import without storage
access. These are deterministic persistence and API checks; they make no claims
about real-model competence.
An isolated wheel check captures a file, reopens its second line and compares it
with a revision-checked live read through `TurnRunner` and a scripted loopback
HTTP peer. Changing only the unquoted tail prevents submission and dispatch.
Another installed check resumes a governed CLI conversation in a Python host,
submits only `3.13` as evidence under the corrected `Use Python 3.14` rule,
then continues in the CLI without resending the quote. Replacing the version
or just its suffix leaves the prior publication intact with no comparison POST.
UTF-8, UTF-16le and UTF-16be file regressions cover fresh-process originals,
ranges and revision pins, idempotent duplicates and atomic conflict rollback.
They also cover U+FFFE/U+FFFF in every stored field, whole-batch rejection for
both UTF-16 byte orders, replacement-character identity and scope isolation,
and exact UTF-8 readback and repeat archival from a fresh process.
Scoped enumeration regressions cover exact metadata-inclusive byte limits,
empty originals, first-excess failures without prefixes, scope denial before
database access, real WAL snapshot isolation across a concurrent commit,
unchanged shared SQLite owners, and a fresh-process rebuild of the real
`LexicalIndex` with explicit current pins and exact original passages.
Large-original and metadata regressions measure Python allocations during
rejected reads with zero and small budgets in all three supported file encodings;
they exclude fixture construction and SQLite's native page cache. Unicode split
across incremental read boundaries retains exact metadata-inclusive byte limits.
Bounded passage regressions reopen originals of at least 8 MiB and measure tiny
selection and oversized-range rejection below 512 KiB of Python peak allocation
with `tracemalloc`. Measurements exclude caller-owned fixture construction and
SQLite's native page cache; they establish no scan-time bound. All three file
encodings exercise supplementary and combining characters at decoder boundaries,
exact and insufficient allowances, empty ranges, malformed unselected tails,
and unchanged archive rows and shared owners. A coordinated real WAL commit
between provenance read and body validation verifies a single read snapshot.
Composition checks assert the literal evidence envelope and original provenance
through `assemble` and `prepare_context_request`.
Metadata browsing checks forbid body access at both SQLite query and incremental
BLOB boundaries, reopen a multi-megabyte archive below 512 KiB incremental Python
allocation, reject oversized labels with bounded scratch, and distinguish valid
pins from malformed bodies that fail upon bounded selection. Fresh-process
reopen and an isolated installed-wheel run exercise browse/select/request
composition. Exact repeated metadata accounting, snapshot consistency, scope
denial and unchanged stored rows are checked independently.
