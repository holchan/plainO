# Conversation evidence archives

`plaino.transcript` exports explicitly supplied original messages, tool evidence
and events to a versioned JSONL file, and restores them as evidence. It uses only
the standard library. Import does not select context, extract memory, accept a
decision, grant permission, call a model or replay a tool. Even a source role of
`system` and prose saying “permission granted” remain historical evidence.

## Use

Run this example with the package installed, or from the repository with `src` on
`PYTHONPATH`. The temporary directory is only for this example; supply your own
destination for an archive you want to keep.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from plaino.transcript import Evidence, Limits, export_jsonl, import_jsonl

limits = Limits(max_records=100, max_bytes=1_000_000, max_record_bytes=100_000)
originals = (
    Evidence("chat-1/message-1", "message", "user", 0, "recorded",
             {"text": "Read the café notes."}),
    Evidence("chat-1/call-1", "tool", "assistant", 1, "proposal",
             {"call_id": "call-1", "name": "read_file", "path": "notes.txt"}),
    Evidence("chat-1/attempt-1", "event", "transport", 2, "unknown",
             {"call_id": "call-1", "reason": "acknowledgement lost"}),
)

with TemporaryDirectory() as directory:
    path = Path(directory) / "evidence.jsonl"
    count = export_jsonl(originals, path, limits=limits, include_hashes=True)
    restored = import_jsonl(path, limits=limits)
    assert count == 3
    assert restored[0].content == {"text": "Read the café notes."}
    assert restored[1].state == "proposal"
    assert restored[2].state == "unknown"
    assert all(record.sha256 is not None for record in restored)
```

`Evidence(identity, kind, role, order, state, content, sha256=None)` carries:

| Field | Meaning |
| --- | --- |
| `identity` | Nonempty caller-assigned identity, unique across this archive. Include a source namespace/revision when needed. No identities are generated or rewritten. |
| `kind` | Exactly `message`, `tool` or `event`. |
| `role` | Nonempty original source role, preserved verbatim without provider mapping. |
| `order` | Nonnegative integer source order. File/input order is also preserved; no sorting or inferred chronology occurs. Different sources may share order numbers. |
| `state` | Nonempty original state string. For example `proposal`, `attempted`, `unknown` or `published`; no state transitions are inferred or executed. |
| `content` | Original strict JSON data: strings, null, booleans, integers, finite floats, lists and dictionaries with string keys. |
| `sha256` | Optional lowercase hexadecimal digest as defined below. Omit it for unhashed evidence. |

Fields are frozen, but nested content lists/dictionaries remain caller-owned
mutable values. Do not mutate records during export. Import creates fresh content
values; it holds no process-global history. Identity strings and content paths are
never resolved as external references. The caller selects what to export and is
responsible for excluding credentials and other material they should not publish;
lossless export does not redact content.

The exporter validates values and returns the record count after replacing the
destination. It consumes at most `max_records + 1` input items. The importer opens
only the requested path and returns a tuple after validating the entire archive;
an invalid later line produces an error, never a usable partial tuple. It does not
install records into any conversation or turn their original roles/states into
current instructions or authority. Such use requires a separate explicit caller
decision against current conditions. Importing a published outcome does not prove
the external world still matches it.

## Browse before acquiring originals

`browse_jsonl(path, *, limits, page_count, max_metadata_bytes,
continuation=None, cancellation=None)` opens only the explicitly named file for
reading. It returns a frozen `TranscriptPage(records, revision, metadata_bytes,
continuation)`. Each record is frozen `TranscriptMetadata(identity, kind, role,
order, state, sha256=None)` with no content. File order is preserved regardless
of the original `order` values. Optional stored digests are validated and retained;
browsing does not generate missing per-record digests. Construction and browsing
do not write an archive, install history, adopt instructions, replay tools or call
a model.

```python
from plaino.transcript import browse_jsonl

continuation = None
while True:
    page = browse_jsonl("conversation.jsonl", limits=limits, page_count=2,
                        max_metadata_bytes=4096, continuation=continuation)
    for record in page.records:
        print(record.identity, record.kind, record.role, record.state)
    continuation = page.continuation
    if continuation is None:
        break
```

Both page allowances must be positive integers, excluding bool. Invalid limits,
allowances, continuation fields and cancellation types are rejected before path
access. `page_count` bounds the number of returned records. `metadata_bytes` sums
the byte lengths of the returned metadata objects serialized with
`json.dumps(ensure_ascii=False, allow_nan=False, sort_keys=True,
separators=(",", ":"))`, encoded as strict UTF-8, **plus one LF per object**.
An absent `sha256` is omitted from that representation, rather than serialized as
null. The count excludes the page wrapper, revision and continuation. UTF-8 bytes,
including Unicode metadata and optional stored hashes, count against
`max_metadata_bytes`. A smaller nonempty prefix returns a continuation. If the
next single record cannot fit an empty page, the fixed error is
`next metadata record exceeds max_metadata_bytes; increase the allowance`.
No record is skipped to fill unused space. A header-only archive returns an empty
page with no continuation.

Every successful page validates the entire archive with the same format,
duplicate identity, depth, Unicode, digest and `Limits` checks as `import_jsonl`.
A malformed tail fails even when the requested page is already full. Each page
rescans the file; browsing trades scan time for bounded retained memory. It retains
only the page metadata, identity accounting bounded by `Limits`, and scratch for
one bounded record's decoded content and serialization. It does not retain the
collection of bodies. Python object overhead remains proportional to those bounds.

`revision` is the lowercase SHA-256 of **all literal file bytes**, including the
header, wire whitespace, escape spelling and line terminators. A
`TranscriptContinuation(revision, position)` carries that revision and the
zero-based next evidence position, excluding the header. Pass it to a later call
on the unchanged named file; page allowances may change. An append, truncation,
replacement with different bytes, or even whitespace-only edit rejects the
continuation with `transcript revision changed; restart browsing`. Positions past
EOF fail; a position exactly at EOF returns an empty terminal page.

Browsing compares file identity, size and modification/change timestamps on the
open handle before and after scanning, then checks the named path after closing.
The path's timestamps are compared with its own initial values because some
platforms report handle and path change times differently.
Detected changes fail with `transcript changed during browse; restart browsing`;
ordinary filesystem errors propagate. These checks and the digest are local file
evidence, not authentication, a filesystem lock or a remote snapshot guarantee.
Concurrent writers must coordinate externally. Changes after the final check or
changes concealed by the filesystem's identity/timestamp semantics remain outside
this guarantee. Replacing a file between calls with exactly identical bytes still
matches its literal revision.

For a `TurnStore.export_transcript` archive, discovered identities such as
`message:9` can be deliberately supplied as
`selected_identities=("message:9",)` to
[`plaino.transcript_memory.import_messages`](transcript-memory.md), together with
the expected source session, an existing `EvidenceStore` and explicit selection
budgets. That separate operation revalidates the whole named file and selected
message envelopes before acquiring bodies. Browsing does not establish session
membership or envelope eligibility from metadata alone. To pin acquisition,
pass both `expected_revision` and `max_selected_record_bytes` to `import_messages`.

## Find a speaker's words before choosing a receipt

CLI publications can contain both sides of a turn inside one outer `assistant`
record. To find a question in `old.jsonl` without importing every answer:

```python
from plaino.transcript import Limits, browse_jsonl, find_published_text

limits = Limits(100_000, 67_108_864, 1_048_576)
page = browse_jsonl("old.jsonl", limits=limits, page_count=1, max_metadata_bytes=4096)
result = find_published_text(
    "old.jsonl", limits=limits, expected_revision=page.revision,
    expected_session_id="old", role="user", literal="Python 3.13",
    max_hits=10, max_receipt_bytes=1_000_000,
)
for hit in result.hits:
    print(f"{hit.identity} {hit.role}[{hit.index}] {hit.start}:{hit.end}")
```

`PublishedTextResult.hits` is a tuple of frozen `PublishedTextHit` locators.
For `Was Python 3.13 required?` at the start of the second receipt, the locator
could read `message:2 user[0] 4:15`. Offsets are half-open Unicode code-point
positions in that decoded message. Matches are case-sensitive, non-overlapping
and ordered by file position, zero-based message index, then offset.
`result.truncated` means another qualifying match exists, not just a full page.

Use exactly `user` or `assistant`. Both bounds must be positive integers, not
booleans. The nonempty literal must fit both `limits.max_record_bytes` and
`max_receipt_bytes` as UTF-8. The latter bounds each candidate object body
before decoding. Recorded CLI assistant envelopes must agree on message ID,
identity, order and expected session. Only `plaino.session.turn/1` dialogue
admitted by `prepare_conversation_history` is searched, never ordinary text,
serialized JSON, events, instructions, tool data or provider metadata. Even
after truncation the scanner validates the remaining receipts and entire file.
An invalid claim, exceeded budget, detected change or observed cancellation
returns no partial result. A declared speaker is not authenticated identity.

Search creates no index, archive, adoption or send. After choosing a hit,
pass `hit.session_id`, `(hit.identity,)` and `hit.revision` as the expected
session, selected identities and export revision to `import_messages` with
explicit budgets. Even a whitespace edit invalidates that pin. The acquired
parent source revision should match `hit.parent_sha256`, the SHA-256 of the
original receipt string encoded as UTF-8, not the envelope hash. Project the
archived receipt with `select_published_messages(..., indexes=(hit.index,), ...)`
and take `select(speaker, start=hit.start, end=hit.end)`. For governed CLI chat,
archive the speaker record and explicitly supply its source and that range via
`--archive-evidence`. The quote is evidence, not a change to current rules.

## Read selected originals at a browsed revision

`select_jsonl(path, *, limits, identities, expected_revision,
max_selected_count, max_selected_bytes, cancellation=None)` reads selected
messages, tools and events without importing the collection of archive bodies.
It returns a tuple of existing `Evidence` values in **requested identity order**,
after validating the entire named archive. Fields are frozen; nested content has
the same mutable JSON ownership as imported evidence. Selection does not adapt
system-role text into governing instructions, install conversation history,
execute tools, reconcile unknown events or publish outcomes.

```python
from plaino.transcript import browse_jsonl, select_jsonl

page = browse_jsonl("conversation.jsonl", limits=limits, page_count=2,
                    max_metadata_bytes=4096)
# Deliberately select discovered identities; this call reopens the named file.
originals = select_jsonl(
    "conversation.jsonl", limits=limits,
    identities=tuple(record.identity for record in reversed(page.records)),
    expected_revision=page.revision,
    max_selected_count=2, max_selected_bytes=200_000,
)
```

`identities` must be a tuple of unique nonempty Unicode strings, excluding blank
strings and surrogate code points. Its length must fit both `max_selected_count`
and `limits.max_records`; each identity must fit `limits.max_record_bytes` as
strict UTF-8. Both selection limits are nonnegative integers, excluding bool.
`expected_revision` is a required lowercase 64-hex SHA-256 of literal archive
bytes, such as the revision returned by browsing. All arguments are admitted
before path access. Empty selection with zero selection allowances is valid and
still checks the complete pinned archive.

`max_selected_bytes` sums the selected **full canonical record encodings**:
strict UTF-8 `json.dumps(ensure_ascii=False, allow_nan=False, sort_keys=True,
separators=(",", ":"))`, including each optional stored `sha256`, plus **one LF
per record**. It excludes the header and tuple wrapper. Wire whitespace, CRLF
and escape spelling affect the literal revision but not this canonical allowance.
An exact fit succeeds. An absent digest stays absent, and no digest is generated.
This allowance is separate from the wire line limit: compact numeric spellings
can expand in canonical JSON, and their selected encoding may exceed
`limits.max_record_bytes` when the original line and hash validation fit it.

Every record, including unselected tails, receives the same validation and global
`Limits` checks as browsing. A missing identity fails with
`selected evidence identity not found`; there is no positional, same-body or
latest-revision substitution. Changed literal bytes fail with
`transcript revision changed; restart browsing`. Selection reuses browse's
handle/path identity, size and timestamp checks during the scan; detected changes
fail with `transcript changed during selection; restart browsing`. The same local
filesystem limitations and need for external writer coordination apply. A
replacement containing exactly identical bytes still matches the revision.

The scanner retains selected bodies, identity bookkeeping bounded by
`limits.max_records`, and scratch for one bounded decoded/encoded record. It
does not retain aggregate unselected payloads. Selection count and byte failures
are explicit; no partial tuple is returned, and the source file is never modified.
As with browsing, this is portable format readback, not authenticated provenance
or evidence that an external effect has settled. The separate
`transcript_memory.import_messages` and CLI acquisition paths keep their existing
contracts; they do not acquire this revision binding automatically.

## Locate unpaired attempts in a saved turn

Use `inspect_exported_turn` with a [TurnStore export](store.md) or the JSONL
from `--export-transcript`. Bring the exact session and turn IDs, for example
from `--state-status` at export time. A host with only the file and those IDs
can locate the originals without opening the journal:

```python
from plaino.transcript import Limits, browse_jsonl, inspect_exported_turn, select_jsonl

path = "notes.jsonl"
limits = Limits(max_records=10_000, max_bytes=16_000_000, max_record_bytes=1_000_000)
page = browse_jsonl(path, limits=limits, page_count=1, max_metadata_bytes=4096)
turn = inspect_exported_turn(
    path, limits=limits, expected_revision=page.revision, session_id="notes",
    turn_id="t1", max_attempts=32, max_metadata_bytes=16_384,
)
originals = select_jsonl(
    path, limits=limits, expected_revision=turn.revision,
    identities=turn.unpaired_attempt_identities,
    max_selected_count=32, max_selected_bytes=2_000_000,
)
```

For a proposal, a `c1` attempt, its observation and a `c2` attempt at event IDs
1 through 4, `turn.unpaired_attempt_identities` is `("event:4",)` and
`originals[0].content["data"]["call_id"]` is `"c2"`. The frozen `ExportedTurn`
contains no prompts, arguments, results or other turns. Its `attempts` tuple
is in attempt order. Each frozen `ExportedAttempt` carries the original
`effect_id`, `call_id`, optional `call_type` (from `data.type`), `attempt_identity`
and optional `observation_identity`. An omitted or `null` type gives `None`;
otherwise the type must be a nonblank string. Selection preserves the original
field, including the distinction between absent and `null`.
Only an observation for that exact effect
in that turn pairs it. Repeated call IDs, proximity and references inside
arguments do not count. A paired stream diagnostic can preserve a preview
while the model and publication attempts both remain unpaired.

Inspection checks the whole literal revision and file stability as for selection.
Unlike generic browsing, it requires one session's recorded messages followed
by store events, with increasing IDs within each group (gaps allowed). IDs are
nonblank and never trimmed. Every turn needs one proposal before its effects;
an effect has one owner and at most one later observation. Publication requires
all its attempts to be paired and ends that turn. The session must have one
assistant message per publication with the same strict JSON response, in each
group's own commit order. Compact sorted UTF-8 digests compare decoded objects,
so key order and Unicode escaping may differ, but payloads and sequence must
agree. User messages are independent and ID gaps do not affect this check.
A missing target, malformed
tail, inconsistent lifecycle, changed revision or budget overflow raises
`TranscriptError`, never a partial report. Browse again after a file change
and deliberately choose whether to inspect the new revision.

`max_attempts` counts all attempts in the requested turn. `max_metadata_bytes`
caps `metadata_bytes`: one compact, sorted UTF-8 JSON object containing
`session_id`, `turn_id`, `revision`, `proposal_identity` and `publication_identity`,
then one object per attempt with the five fields above. Use the same encoding as
selection, including one LF per object and explicit `null` for missing values.
The byte count itself, tuple framing and derived unpaired identities are not
charged. Both allowances are nonnegative integers, excluding bool. Whole-file
`Limits` bound the scan and identity, ownership and per-turn bookkeeping.

These are links in a historical snapshot, **not recovery decisions**. An
observation need not mean success; its absence does not mean nothing happened.
Inspection never consults current state, reconciles, publishes or authorizes
replay. Use the live journal and current evidence for recovery.

## Cooperative cancellation

`export_jsonl`, `import_jsonl`, `browse_jsonl`, `find_published_text`,
`select_jsonl` and `inspect_exported_turn` accept the optional keyword-only
`cancellation=None`. Supply a `plaino.cancellation.CancellationToken` to let the
host request a stop. Other values raise `TypeError` before path resolution,
file opening, iterator acquisition or staging. An already requested token raises
`CancellationRequested` at admission, preserving its literal `reason` and
`turn_id`. Omitting the token preserves the existing JSONL bytes and behavior.

```python
from plaino.cancellation import CancellationRequested, CancellationToken

transfer = CancellationToken(turn_id="archive-export")
# The host may call transfer.request("Stop this transfer") while it runs.
try:
    count = export_jsonl(originals, path, limits=limits, cancellation=transfer)
except CancellationRequested as stopped:
    assert stopped.turn_id == "archive-export"
    # The previous destination is preserved. Any later retry is explicit.
```

Checks run before each input pull/read, after each returned record/line, around
bounded record validation, encoding and hashing, and before a completed import
returns. Selection also checks between identity admission and selection encoding,
and before returning its complete tuple. Cancellation never returns a partial
tuple or metadata page. Import, browse and selection files close;
export finalizes only its acquired reader and removes staging. If cancellation
and export input cleanup both fail, the original cancellation exception remains
primary and the cleanup failure is its `__cause__`.

Export also checks after staged-file `fsync` and after acquired-reader cleanup,
immediately before `os.replace`. A request observed there preserves the previous
destination. A request arriving during replacement cannot undo publication:
if replacement succeeds, export returns the actual record count without a late
cancellation exception. There is no automatic retry; a later explicit transfer
can use a fresh token.

Cooperation occurs between record operations. It cannot interrupt a blocking
iterator/read, validation, encoding, hashing or filesystem call, and promises no
stop bound shorter than one configured record operation. The host owns the token;
these APIs neither mark it globally stopped nor close it, settle a durable effect,
or activate imported evidence.

## Wire format and integrity

Version 1 begins with this JSON object on its own line:

```json
{"format":"plaino.transcript","version":1}
```

Each following line is one evidence object with exactly the six required fields
above and optional `sha256`. An empty archive contains the header alone. Export
uses strict UTF-8 without a BOM, compact JSON, sorted object keys and an LF after
every line, including the last. Import also accepts CRLF, JSON whitespace and
Unicode escapes. Strings retain Unicode code points, combining marks and embedded
line endings; they are never normalized. The format preserves JSON values, source
metadata and record sequence, rather than the original JSON whitespace, escape
spelling or object-key order. Floats have Python's finite binary floating-point
semantics; arbitrary-precision decimal values require caller-supplied strings.

A digest is SHA-256 of the evidence object **without** its `sha256` field or
framing LF, serialized with Python `json.dumps(ensure_ascii=False,
allow_nan=False, sort_keys=True, separators=(",", ":"))`, then encoded as UTF-8.
It covers identity, kind, role, order, state and payload. For example, this exact
UTF-8 JSON has digest
`a87b52c9a0ddeb885144391c6411c83a4d53d484469dbea5657e9a5a3e7540cd`:

```json
{"content":"café","identity":"m1","kind":"message","order":7,"role":"system","state":"recorded"}
```

`include_hashes=True` adds hashes to unhashed exported records. Existing hashes
are always checked on export and import; export never repairs a mismatched hash.
The default preserves supplied hashes and leaves unhashed records unhashed.
Mixed hashed/unhashed records are supported. A present null/malformed digest fails.
Hashes detect changes relative to the supplied digest, not authenticity: someone
can recompute or remove a digest. There is no signature, stored archive-wide digest,
declared record count or end marker. Removing/reordering whole valid lines cannot
be detected from this format alone. An incomplete last line, including valid JSON
missing its final LF, is rejected rather than silently discarded or repaired.

## Limits and failures

All four APIs require a `Limits` instance. Every limit is a nonnegative integer;
booleans are rejected. Byte allowances are mathematical integers with no platform
maximum: values such as `sys.maxsize`, `sys.maxsize + 1` and `10**100` are accepted.
`max_records` counts evidence records, excluding the header.
`max_bytes` counts every on-disk byte, including the header and line terminators.
`max_record_bytes` bounds each complete line, including its LF/CRLF, metadata and
digest; it also applies to the header and canonical hash encoding. Limits never
truncate or drop records. A zero-record budget permits a header-only archive if
the byte budgets fit. UTF-8 multibyte characters count their actual bytes.

Each read requests a positive integer no larger than `sys.maxsize` or the remaining
byte/line budget plus one overflow byte, whichever is smaller. This caps the
individual platform read size without changing the configured allowances or exact
byte counters. Small archives can therefore be imported under very large finite
allowances. Import still validates the full file before returning its tuple.
It retains the bounded result and a bounded line; export retains at most one
encoded record and a set of bounded identities. Large configured allowances are
not a total-memory guarantee: JSON parsing/encoding and decoded Python values add
proportional overhead. Nesting is limited to 64 levels measured
from the record object. Caller-owned preexisting inputs and time spent inside a
caller iterator are outside these bounds. No transcript directory scan occurs.

`TranscriptError` (a `ValueError`) reports invalid evidence/format, unsupported
versions, duplicate identities or JSON keys, invalid Unicode/non-finite values,
incomplete final lines, hash mismatches and exceeded limits. Its messages omit
evidence text. Fix the source or deliberately adjust the limit and retry; there is
no salvage mode or version migration. Invalid API argument types raise `TypeError`
and invalid limit values raise `ValueError`. Filesystem and caller-iterator errors
propagate. JSON integer conversion is also subject to Python's configured digit
limit.

Export makes the destination absolute before iterating caller-supplied records.
Relative paths, including subdirectories and custom `PathLike` inputs, select a
location using the working directory at invocation. Staging, replacement and
cleanup stay anchored there even if the records iterator changes the working
directory. This pins path selection across working-directory changes; it does
not protect against symlink changes or filesystem entries being replaced.

Export stages in the existing destination directory, flushes and `fsync`s the
temporary file, closes it, finalizes the input iterator, then calls `os.replace`.
After argument/header admission and destination selection, export acquires
`iter(records)` once. It calls that iterator's optional synchronous `close()` once
on exhaustion or failure, including bounded rejection and staging failures;
it does not close a separate iterable container or consume more records during
cleanup. Iterators without `close` remain supported. A cleanup-only exception
prevents publication. If processing and cleanup both fail, the exact processing
exception remains primary, with the cleanup exception available as `__cause__`.
Neither input, cleanup nor publication is automatically retried.

A `close()` result that is a coroutine, generator, async generator or other
awaitable raises `TypeError("transcript input cleanup must be synchronous")`.
Export never awaits, advances or schedules that work. Fresh native coroutine and
generator results are closed synchronously without running their bodies; async
generators and other awaitables are not dispatched. This is a synchronous API.

Cancellation observed before replacement, validation, iterator, write and
input-cleanup failures leave the prior destination
untouched and remove the staged file. The destination parent is never created.
Atomic replacement requires filesystem
support; this is a single-file operation, with no multi-file transaction, directory
`fsync`, power-loss guarantee or concurrency conflict detection. Concurrent writers
must coordinate outside this API. It does not persist continuation or reconcile
external effects.

From the repository, with `src` on `PYTHONPATH`, run the behavioral checks using
`python -B -m pytest tests/test_transcript.py -q -o pythonpath=src`. They use real
temporary files and independent wire/digest fixtures, including cancellation,
failed replacement and malformed input. The installed-wheel scenario builds
offline with the configured build dependency, installs into its own temporary
target without using the package cache, and runs outside the source import path.
It also browses an exported fixture after reopening, selects exact originals
in caller order and rejects a whitespace edit at the old revision. Large real-file
checks measure browse, selection and full-import peak Python allocations in separate
processes, with fixture creation outside measurement, to distinguish retained
body storage. Deterministic local checks establish portable format behavior only.
