# Quote one applied replacement

`plaino.edit_citations.select_applied_change` joins two explicitly supplied
file-memory `Record` originals to a completed `LocalPatchProvider.apply_edit`
receipt. It returns `(before_passage, after_passage)`, both ordinary public
`Passage` values. Nothing is selected for a conversation automatically.

## Public composition

The host explicitly authorizes the edit. Capture the complete file before and
after it with `acquire_files`, retaining the two returned `Source` pins and the
apply receipt. Independently read the resulting bytes and SHA-256 digest when
establishing that the filesystem effect occurred. See [file memory](file-memory.md)
and [patch tools](patch-tools.md) for those separate operations and their limits.

The following runs with caller-supplied `before_pin`, `after_pin`, `receipt`
and an existing `originals.sqlite` archive. These are explicit inputs, not names
resolved from the live filesystem:

```python
import json
from dataclasses import asdict
from plaino.edit_citations import select_applied_change
from plaino.evidence_store import EvidenceStore

archive = EvidenceStore("originals.sqlite", allowed_scopes=["past"])
before = archive.get(before_pin)
after = archive.get(after_pin)
old, new = select_applied_change(
    before, after, receipt,
    operation_id="release-edit", edit_index=1,
    max_edits=2, max_source_bytes=4096, max_selected_bytes=8,
)
selection_json = json.dumps({
    **asdict(new.source), "start": new.start, "end": new.end,
})
```

For `CI\r\nPython 3.13\r\nowner=team`, first replace `CI` with `release`,
then `3.13` with `3.14`. The second edit produces old `3.13` at `[11,15)`
and new `3.14` at `[16,20)`. The old offsets on the new original select `thon`,
not the replacement. Both returned passages retain their own whole-byte digest
and tool origin. Eight aggregate selected UTF-8 bytes suffice; seven fail.

Only deliberately passing `selection_json` to the existing governed CLI brings
that historical passage into the next prompt. With an already adopted project
rule `Use Python 3.14`, use `--durable-stream --state cited.sqlite
--session-id release --governing-state rules.sqlite --project-scope catalogue
--evidence-archive originals.sqlite --evidence-scope past
--archive-evidence <selection_json>`, plus the usual explicit model, base URL,
credential environment name and question. Pass the JSON as one process argument;
see [CLI evidence](cli.md) for shell-specific JSON handling. The CLI does not
receive either whole file or the edit receipt. A later process can reopen the
same session without another selection; retained conversation history is not a
new evidence acquisition. The original file need not exist.

## Validation and failure

The selector checks both tool-origin scoped file identities, portable relative
paths, strict UTF-8 originals and lowercase `sha256:` whole-byte revisions.
The receipt must match the requested nonblank operation ID, path and revisions,
have status `applied`, `requires_readback` exactly false, no error, equal ordered
`edits`/`applied_edits`, and consistent observed path, revision, identity, encoding,
byte count and character count. Unrecognized receipt fields are rejected.

Every original range, expected string and unchanged gap/suffix must reconstruct
the complete after original exactly. No diff, text search, normalization,
relocation or sorting is used. `edit_index` is zero-based in receipt order.
Offsets count Python characters, preserving CRLF, BOM, combining characters and
repeated text. Insertions/deletions return an empty passage on the appropriate
side at its actual boundary. A no-op may retain the same digest on both sides.

All three limits and the index are required nonnegative integers no greater
than `sys.maxsize`; booleans are rejected. Source bytes charge both complete
original bodies together; selected bytes charge both passages together. Edit
count charges the ordered list. Zero limits only admit zero consumption.
Invalid input raises `ValueError` and returns neither passage. Preview, unknown,
rejected, stale, reversed or conflicting evidence cannot be used as an applied
citation. Retain the original receipt and reconcile an unknown effect through
its existing owner; never apply again merely to obtain a citation.

## Trust boundary and verification

This is consistency verification of caller-supplied evidence, not proof of
authorship, authenticated provenance, authorization, filesystem currentness or
remote completion. A caller can fabricate a coherent receipt and originals.
No live I/O, grants, archival, adoption, provider calls or submission occur here.
Current rules remain owned by `GoverningStore`, not historical tool text.

Run `python -B -m pytest -q -s -W error -p no:cacheprovider
tests/test_edit_citations.py::test_installed_cli_quotes_applied_replacement`.
The installed-wheel scenario captures real local edits, removes their live
files, reopens the archive in a fresh isolated process, then invokes the ordinary
governed CLI twice. It inspects loopback Responses requests and persisted
provenance/publications independently and relays actual CLI stdout. Responses
are scripted fixtures, not authorized live model calls or evidence of model
instruction following.
