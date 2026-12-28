# Retain selected file originals

`plaino.file_memory.acquire_files` deliberately captures complete UTF-8 files
through an existing [`ScopedFiles`](file-tools.md) and publishes one atomic batch
to an existing [`EvidenceStore`](evidence-store.md). The caller selects exact
root-relative paths and whole-file content revisions. Search results help select
a revision; a matched excerpt is never presented as the complete original.

The operation is independently usable. Importing the module or constructing an
immutable `FileSelection` performs no file scan or model request. Acquisition
does not rebuild an index, create grants, adopt rules, dispatch tools or submit
context. Direct chat requires none of these operations.

## Select, capture and reopen

Run with plainO installed or `src` on `PYTHONPATH`. This example uses a temporary
root and database; retain the database in an application-owned directory when
originals must survive application exit.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from plaino.evidence_store import EvidenceStore
from plaino.file_memory import FileSelection, acquire_files
from plaino.file_tools import ScopedFiles
from plaino.retrieval import LexicalIndex, RetrievalLimits, RetrievalQuery, retrieve
from plaino.search_tools import ScopedSearch

with TemporaryDirectory() as directory:
    root = Path(directory) / "live"
    root.mkdir()
    file = root / "notes.txt"
    file.write_bytes(b"Use Python 3.13")
    database = Path(directory) / "originals.sqlite"
    archive = EvidenceStore(database, allowed_scopes=("earlier-files",))

    observed = ScopedSearch(root).search_text("Python", 1, 100, 1)
    assert observed["status"] == "complete"
    match, = observed["results"]
    selection = FileSelection(match["source"]["path"], match["source"]["revision"])
    files = ScopedFiles(root, max_source_bytes=100, max_read_bytes=100)
    pins = acquire_files(
        files, archive, scope="earlier-files", selections=(selection,),
        max_files=1, max_archive_bytes=1000,
    )
    pin, = pins
    file.unlink()

    # This can run in another process. Reading the pin uses only the archive.
    reopened = EvidenceStore(database, allowed_scopes=("earlier-files",))
    original = reopened.get(pin)
    assert original.text == "Use Python 3.13"
    assert reopened.select(pin, start=0, end=15).text == "Use Python 3.13"

    # Indexing is a separate, explicit derived action.
    limits = RetrievalLimits(1, 1000, 10, 1, 100)
    originals = reopened.records("earlier-files", max_records=1, max_archive_bytes=1000)
    index = LexicalIndex()
    index.rebuild(originals, limits=limits)
    query = RetrievalQuery("Python", ("earlier-files",), "pinned", limits, pins)
    assert retrieve(originals, query, index).passages[0].source == pin
```

For a governed conversation, reopen `GoverningStore` separately and compose it
with the archive using [`MemoryContext`](memory-context.md). Explicitly rebuild
the index from archived originals, call `memory.acquire_pinned(query, index)`
with the saved pins, then call `memory.prepare` with the new session binding and
current accepted governing revision. If today's accepted rule is
`Use Python 3.14`, it enters governing instructions; the literal old file quote
`Use Python 3.13` remains evidence with its archived scope, path, revision,
`tool` role and character range. Submit the prepared request explicitly through
the chosen turn API. Retaining or retrieving the original does not send it.

For a multiline file, keep the complete capture and choose the quote later.
Rebuild [`LiteralIndex(unit="line")`](retrieval.md#choose-a-paragraph-or-a-physical-line)
over reopened records and search with the saved `tool` pin. This needs no live
file and never substitutes a newer revision of the same path. Use the resulting
passage's source fields and `start`/`end` as the [CLI archive selection](cli.md)
for one prompt. The line ending counts toward the byte budget. Prefer the default
paragraph when adjacent lines qualify the statement; line mode omits them.

## Offer a historical line on demand

Use `ScopedFiles.read_lines` to check a **live** file. If the file changed, the
old revision is stale. To let a model request a quote from the **saved** file
instead, select `archived_line_world_tool` for [WorldTools](world-tools.md).
Neither choice falls back to the other. Unlike preparing a quote up front,
presenting this definition exposes the pin and limits but no file contents.

For example, given `archive` and a `pin` returned by `acquire_files` for
`old/release.txt` (scope `old`, key `release.txt`):

```python
from dataclasses import asdict
from plaino.file_memory import archived_line_world_tool

tool = archived_line_world_tool(
    archive, source=pin, binding="old-releases-v1", max_selected_bytes=15,
)
arguments = {"source": asdict(pin), "start_line": 3, "end_line": 3, "max_bytes": 15}
```

Supply `tools=[tool]` to `WorldTools`. Review `world.proposal(tool.name, arguments)`
and issue a one-use grant only after user approval. Select that grant in the host,
not in the call. Pass the same world and `ToolObservations` to `TurnRunner` or
use `with world.bind_stream(runner):` around `DurableStreamingTurnRunner.run`.
Calling the trusted handler directly bypasses world admission. The host owns a
stable, non-secret archive/configuration `binding`; change it when switching
archives or policy. The effective binding includes that label, the whole pin and
the ceiling. A live read grant, another binding or different arguments cannot
authorize this read.

`read_archived_lines` requires the exact `scope`, `key`, `revision` and `role`
inside `source`, positive inclusive line numbers and a nonnegative integer
`max_bytes` no greater than the ceiling. Invalid calls do not consume approval.
After admission, `EvidenceStore.select_lines` checks the entire original against
the file revision in one snapshot. The `historical_evidence` result carries
`source`, `start_line`, `end_line`, half-open character offsets `start` and `end`,
literal `text` and `selected_bytes` (UTF-8, including any line endings). For
`Python draft only.\n\nUse Python 3.13`, line 3 is `Use Python 3.13` at `[20,35)`.
Today's instruction `Use Python 3.14` stays separate on both requests.

A missing or changed original returns `archive_unavailable`; absent lines or
an insufficient byte allowance return `selection_unavailable`. Both omit all
content and leave the one-use grant spent. An unexpected handler failure or
lost continuation acknowledgement requires reconciliation, not another read.

## Public contract and limits

```python
acquire_files(files: ScopedFiles, archive: EvidenceStore, *, scope: str,
              selections: tuple[FileSelection, ...], max_files: int,
              max_archive_bytes: int,
              cancellation: CancellationToken | None = None) -> tuple[Source, ...]
```

`FileSelection(path, revision)` is frozen. Paths use the exact portable,
root-relative spelling accepted by `ScopedFiles`: forward slashes, ordinary
components, no traversal, links, drive paths or alternate streams. No case or
Unicode normalization occurs. Revisions are `sha256:` followed by exactly 64
lowercase hexadecimal digits. The digest covers all original bytes, including
a UTF-8 BOM and CR/LF. The caller's revision is never replaced by an inspection's
newer revision.

Before acquiring any contents, the operation validates store/configuration
types, nonempty scalar scope labels, the destination scope allowlist, the tuple
and selection types, every path/revision, duplicate exact paths and the count.
Both limits must be nonnegative integers; booleans, floats and infinity are
rejected. An empty tuple returns `()` without inspecting, reading or publishing.
The keyword-only `cancellation` accepts only `CancellationToken` or `None` and
is validated before archive access or selection processing. Omission preserves
the existing results and errors. An already requested token raises
`CancellationRequested` before acquisition, even for an empty tuple, preserving
its exact `reason` and `turn_id`.

The aggregate byte allowance counts strict UTF-8 bytes of **scope, path/key,
revision, role and complete original text for every selected file**, including
repeated metadata and already archived identical originals. An exact fit passes;
one-byte or file-count overflow rejects the batch. No prefix is published.
Metadata is charged before source access, and an inspected whole-source byte
count must fit before requesting its text. The capture is bounded by the
aggregate admitted originals plus the existing scoped source buffers; it is not
a bounded-scratch streaming archive API.

Each acquisition uses `inspect_file`, then `read_file` with the caller's expected
revision, range `[0, characters)` and the inspected whole-source byte count.
The complete file must fit the supplied source **and read** ceilings. Acquisition
does not enlarge them or piece together partial reads. It verifies returned
metadata, the complete range, strict UTF-8 size and a fresh SHA-256 of the
captured text. Decoding and re-encoding preserve the original bytes; no BOM
stripping, newline translation, Unicode normalization or lossy decoding occurs.
Archive offsets begin at zero; subsequent ranges use half-open Python character
offsets. Combining marks count separately and supplementary characters count
as one character.

After every file and the aggregate allowance pass, a single
`archive.archive(records)` publishes the batch. Only successful archive acceptance
returns pins, in selection order, as
`Source(scope, path, expected_revision, "tool")`. Identical repeated batches
return the same pins without duplicate originals. Conflicting archived text or
role at an existing identity raises `SourceConflictError`; the existing archive
transaction rolls back the entire batch, including a new record encountered
before the conflict.

### Stop a selected batch

Create a caller-owned token from `plaino.cancellation` and pass it explicitly:

```python
from plaino.cancellation import CancellationToken

token = CancellationToken(turn_id="capture-7")
# A host stop action can call token.request("Stop capture") while capture runs.
pins = acquire_files(
    files, archive, scope="earlier-files", selections=(selection,),
    max_files=1, max_archive_bytes=1000, cancellation=token,
)
```

Checkpoints run before and after each public `inspect_file` and `read_file`,
between admitted selections, around metadata-accounting and digest chunks of
at most 4096 characters, and immediately before the single archive call.
An observed request raises `CancellationRequested` unchanged, returns no pins
and publishes none of the captured prefix. Source-raised cancellation also
propagates unchanged. Previous originals and accepted governing state remain
unchanged. A retry requires a deliberate call with a fresh token; cancellation
does not retry, adopt a rule or request a provider.

Cancellation is cooperative: the composition cannot interrupt a delegated
source call while it runs. For checkpoints inside reads, construct the supplied
`ScopedFiles(root, cancellation=token, ...)` with the same token. Acquisition
does not replace the caller's source token or mutate its configuration. This
does not promise interruption of a blocking OS call or every validation scan.

The last checkpoint is **before archive admission**. Once `archive.archive`
begins, its actual atomic acceptance result governs. A request arriving during
or after a successful commit does not undo it or raise a late cancellation:
the exact pins are returned and the committed originals remain available.
Archive errors still propagate; there is no cancellation rollback of accepted
evidence or guarantee of an atomic race between a stop request and admission.

This captures selected content revisions, not a simultaneous filesystem snapshot
or a declaration that the files remain current. A later edit or deletion does
not rewrite originals, advance pins or cause saved-pin retrieval to open a live
path. A different revision requires another deliberate selection and capture.

## Failures and verification

Invalid configuration raises `TypeError` or `ValueError`; denied destination
scopes raise `ScopeDeniedError`. Expected scoped-file failures raise
`FileAcquisitionError` with admitted relative `path` and `code`, including
`not_found`, `invalid_encoding`, `unsafe_path`, `file_unavailable`,
`source_changed`, `stale_revision`, `source_too_large` or `read_too_large`.
Malformed capture results use `invalid_result`; a captured text digest mismatch
uses `stale_revision`. Diagnostics omit the original body and raw OS error text.
Archive exceptions propagate. No failure returns pins, publishes a partial
batch, widens access, retries or switches providers. Inspect the source and make
a new explicit selection after resolving the failure.

From the repository root, with the declared test/build dependencies installed:

```powershell
python -B -m pytest tests/test_file_memory.py -q -o pythonpath=src
python -B -m pytest -q -s -W error tests/test_archived_line_tool.py -o pythonpath=src
```

The installed historical-read scenario uses real HTTP JSON and SSE with scripted
loopback replies, not a live provider. It retains the closed test journal in
`.state/archive-world.sqlite` for inspection of admissions and publications.

Tests use actual temporary files, archive readback, atomic SQLite conflict
rollback and a deterministic HTTP Responses fixture. They also build an offline
wheel, install it into its own temporary target and run capture and retrieval in
separate isolated processes outside the checkout. The provider-bound request is
captured independently after removal of the live file. These checks establish
local protocol and persistence behavior, not real-model instruction following.
Cancellation tests also interrupt real file reads and incremental Unicode
hashing, reopen SQLite to verify unchanged originals and governing revision,
exercise deliberate retry after cancellation, and request cancellation just
after a real archive commit to verify that successful acceptance remains visible.
