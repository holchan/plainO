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
    quote = reader.select(source, start=5, end=20)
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

## Public API

- `EvidenceStore(db_path, *, allowed_scopes)` initializes archive schema version
  1 at that exact file. Relative paths are pinned at construction. Blank paths
  and `:memory:` are rejected; parent directories are not created. Importing the
  module performs no storage access or database discovery. Each operation closes
  its own connection; no `close()` call is needed.
- `allowed_scopes` is a read-only `frozenset` copied from the required iterable
  of scope strings. An empty allowlist denies every scope. A bare string is
  rejected, rather than interpreted as individual scope names. Each write,
  lookup, range selection and revision listing checks the allowlist. Changing
  the caller's original collection does not change an existing instance.
- `archive(records) -> int` explicitly stores a batch of original `Record`
  values and returns the number newly inserted after commit. The identity is
  `(scope, key, revision)`. An identical repeat, within a batch or across
  processes, is idempotent. Different text or role for the same identity raises
  `SourceConflictError` and rolls back the entire batch. New revisions preserve
  old revisions, even when the new revision has a different origin role.
- `get(source: Source) -> Record` requires all source fields, including the
  revision and role. It never substitutes a different revision or reads a source
  key as a path. Editing or deleting an external source file cannot alter an
  archived original.
- `select(source, *, start, end) -> Passage` reads the pinned original and copies
  a zero-based, half-open range of Python Unicode character indices. Supplementary
  characters count as one character; combining characters retain their separate
  offsets. Empty ranges are valid. Negative, reversed, noninteger or out-of-range
  bounds raise `ValueError`; ranges are never clamped or text truncated.
- `revisions(scope, key) -> tuple[Source, ...]` lists all archived revision pins
  for that allowed source without loading original text. An unseen source
  returns `()`. Binary revision ordering provides deterministic output, not
  chronology: revision strings are opaque and there is no implicit latest pin.

Source labels must be nonblank strings. Text may be empty. All stored strings
must contain Unicode scalar values; surrogate code points raise `ValueError`
before writes. Subject to the file-encoding restriction below, Unicode, whitespace,
NUL, line endings and distinct composed and decomposed spellings round trip
exactly. Caller iterables are consumed and validated before acquiring a write
lock; encoding compatibility is checked within the transaction before inserts.
Callers must bound batches and original
sizes; `get` and `select` load the full original. Iterator exceptions propagate
without committing pending records; independently performed caller effects are
outside the batch transaction.

Existing SQLite files may use UTF-8, UTF-16le or UTF-16be encoding. Readback uses
SQLite's UTF-8 text interface independently of the file encoding, preserving
originals, character offsets and source pins without changing that encoding.
SQLite replaces U+FFFE and U+FFFF with U+FFFD when converting UTF-8 bindings to
UTF-16. For UTF-16le and UTF-16be files, `archive` therefore rejects either scalar
in any source field or original text with `ValueError`, rejecting the entire
batch before any inserts. `get`, `select` and `revisions` also reject those
scalars in requested pins before lookup so distinct identities cannot alias.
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
| `StaleSourceError` (`LookupError`) | The source exists, but the requested revision is unavailable. Inspect `revisions` and deliberately select a pin; nothing automatically advances it. |
| `SourceConflictError` (`ValueError`) | A pinned identity has different original text or role, or lookup requests a mismatched role. Preserve the existing original and use the correct identity or a distinct revision. |
| `ValueError` | Invalid labels, Unicode, ranges, stored cells or unsupported schema version. Correct inputs, restore a valid archive or use compatible software; unsupported versions are not migrated or overwritten. |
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
UTF-8, UTF-16le and UTF-16be file regressions cover fresh-process originals,
ranges and revision pins, idempotent duplicates and atomic conflict rollback.
They also cover U+FFFE/U+FFFF in every stored field, whole-batch rejection for
both UTF-16 byte orders, replacement-character identity and scope isolation,
and exact UTF-8 readback and repeat archival from a fresh process.
