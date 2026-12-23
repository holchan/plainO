# Archive selected saved conversation messages

`plaino.transcript_memory.import_messages` deliberately copies selected messages
from a named `TurnStore.export_transcript` JSONL file into an existing
`EvidenceStore`. Importing the module or constructing its result performs no
acquisition. Call the operation explicitly when you want saved messages to become
searchable originals. It uses only the standard library and public store APIs.

```python
from plaino.evidence_store import EvidenceStore
from plaino.transcript import Limits
from plaino.transcript_memory import import_messages

# conversation.jsonl must already be an export of old-chat. Select actual IDs
# from that export; IDs need not be consecutive within one session.
archive = EvidenceStore("evidence.sqlite", allowed_scopes=("old-chat",))
result = import_messages(
    archive,
    "conversation.jsonl",
    expected_session_id="old-chat",
    selected_identities=("message:3", "message:1"),
    limits=Limits(max_records=100, max_bytes=1_000_000, max_record_bytes=100_000),
    max_selected_count=2,
    max_selected_body_bytes=100_000,
)
for source in result.sources:
    original = archive.get(source)
    assert original.source == source
print(result.inserted_count)
```

For a browsed export, pass the page's `revision` together with a finite
`max_selected_record_bytes` allowance:

```python
from plaino.transcript import browse_jsonl

page = browse_jsonl(
    "conversation.jsonl",
    limits=Limits(max_records=100, max_bytes=1_000_000, max_record_bytes=100_000),
    page_count=100,
    max_metadata_bytes=100_000,
)
result = import_messages(
    archive,
    "conversation.jsonl",
    expected_session_id="old-chat",
    selected_identities=("message:3", "message:1"),
    limits=Limits(max_records=100, max_bytes=1_000_000, max_record_bytes=100_000),
    max_selected_count=2,
    max_selected_body_bytes=100_000,
    expected_revision=page.revision,
    max_selected_record_bytes=200_000,
)
```

The two pinning arguments are an all-or-nothing pair. With both present,
`import_messages` uses `select_jsonl` to validate the complete export against
the browsed revision before selecting records, and bounds the selected
envelopes independently from their decoded message-body allowance. A changed
or replaced export fails before the archive call. Omitting both arguments
retains the deliberate unpinned import behavior.

The result is a frozen `TranscriptAcquisition(sources, inserted_count)`. `sources`
is an immutable tuple in caller selection order, even if file order differs.
`inserted_count` counts new originals; repeating the same import returns the same
pins and zero insertions. There is no truncation, latest-revision substitution or
scope remapping.

## Selection and original pins

Supply an existing `EvidenceStore`, a string or string-valued `PathLike` naming
one file, a nonblank Unicode `expected_session_id`, and a tuple of unique
`message:<positive integer>` identities. IDs use canonical decimal spelling,
without signs or leading zeroes. Configuration and the complete selection tuple
are validated before opening the transcript or accessing archive storage.

The operation calls [`import_jsonl`](transcript.md) on only that file and validates
the entire archive, including unselected records, its tail and any present hashes,
before archiving anything. Every selected identity must be present. Each selected
envelope must have kind `message`, state `recorded`, role `user` or `assistant`,
and exactly these content fields:

```json
{"message_id":1,"session_id":"old-chat","content":"Use Python 3.13"}
```

`message_id` must be a positive integer excluding bool, match the selected
`message:<id>` identity, and equal the envelope's integer `order`. `session_id`
must exactly equal `expected_session_id`; `content` must be a string. Selected
tool/event envelopes, unsupported roles, missing/extra fields and mismatches fail.
Unselected valid envelopes remain inert, including messages from other sessions.
An empty selection still validates the entire file and creates no originals.

For every selected message, the archived `Record` has:

| Field | Value |
| --- | --- |
| `source.scope` | Exact exported `session_id` |
| `source.key` | Exact `message:<id>` identity |
| `source.revision` | Lowercase SHA-256 of the content string encoded as strict UTF-8 |
| `source.role` | Exact exported message role |
| `text` | Complete literal content string |

Unicode and embedded CR/LF survive unchanged. Assistant publication content is
the saved receipt JSON **string**, preserving its spelling, whitespace and escapes;
the adapter never decodes that receipt into an invented assistant answer. The
content hash pin differs from an optional transcript envelope digest, which covers
the envelope metadata as well. These hashes detect differences, not authenticity.
No string contained in evidence is opened as a file or followed as a reference.

## Allowances, atomicity and failures

`max_selected_count` and `max_selected_body_bytes` are required finite nonnegative
integers; bool, floats, infinity and negative values fail. Python's arbitrarily
large finite integers are supported. The count bounds the selection tuple before
file access. The body allowance charges every selected content string's complete
strict UTF-8 byte length, including repeat imports of already archived originals.
Metadata is excluded from this allowance; the required transcript `Limits` bound
all on-disk bytes, per-line metadata/digests and the total record count. Full-file
validation materializes the bounded transcript; allowances are not a guarantee of
constant scratch memory. JSON and Python objects add overhead.

After validating all selected envelopes and charging their bodies, the operation
calls [`EvidenceStore.archive`](evidence-store.md) once with the complete batch.
The archive's scope allowlist applies without widening it. A conflicting existing
pin rolls back all new originals in that batch, including originals preceding the
conflict. There is no partial result or automatic retry. A later deliberate valid
selection may use the same archive after a failure.

`TranscriptMemoryError` (a `ValueError`) reports invalid selections, selected
envelopes, session mismatches and selected allowance overflow with fixed messages
that omit payloads and identities. Invalid argument types can raise `TypeError`.
`TranscriptError`, `ScopeDeniedError`, `SourceConflictError` and filesystem errors
propagate from their owning boundaries. Correct the named file, selection or
explicit allowance/scope policy before retrying. No salvage import occurs.

## Search and later conversations

Use the returned pins with the existing public [`LexicalIndex` and
`retrieve`](retrieval.md) APIs. Rebuilding an index is a separate explicit action;
import neither builds nor changes one. [`MemoryContext.prepare`](memory-context.md)
can include retrieved passages in a different session under that session's current
governing project. An imported old user message saying `Use Python 3.13` remains
quoted evidence with its pin, role and character range while a reopened project
requiring `Use Python 3.14` supplies the current instructions.

Acquisition, retrieval and preparation make no model calls, dispatch no tools,
adopt no instructions and submit no conversation. The adapter never opens the
source TurnStore, restores sessions, changes original publications, reconciles
unknown effects or replays attempted work. Resolve unknown effects through their
own recovery API; importing an old receipt does not settle them.

Run the focused behavioral checks from the repository using the configured Python
environment:

```text
python -m pytest tests/test_transcript_memory.py -q -o pythonpath=src
```

Tests use literal JSONL fixtures and real temporary reopened stores, including
whole-file rejection, transactional conflict rollback, explicit retrieval and
current-rule preparation. They provide offline evidence, without live-provider
conformance claims.
