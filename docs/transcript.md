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

## Cooperative cancellation

Both `export_jsonl` and `import_jsonl` accept the optional keyword-only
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
returns. Cancellation never returns a partial tuple. The import file closes;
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
can recompute or remove a digest. There is no signature, archive-wide digest,
declared record count or end marker. Removing/reordering whole valid lines cannot
be detected from this format alone. An incomplete last line, including valid JSON
missing its final LF, is rejected rather than silently discarded or repaired.

## Limits and failures

Both APIs require a `Limits` instance. Every limit is a nonnegative integer;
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
