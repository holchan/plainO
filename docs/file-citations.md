# Check a submitted file quote

Use `plaino.file_citations.compare_submitted_file_quote` to check whether the
characters you sent still occupy the same positions. A match does not mean the
whole file is unchanged. Neither observation is a governing instruction.

For example, suppose a governed CLI question used `--evidence-root . --evidence
version.txt:7:11` with `python=3.13` followed by LF. The example assumes one
published durable turn in `quotes.sqlite`, one governing item before the file
quote, and the same approved directory as the working directory. Supply the
turn ID you selected and the original file revision you approved, not a path
or a new revision inferred from a saved message.

```python
from plaino.file_citations import FileQuoteComparison, compare_submitted_file_quote
from plaino.store import TurnStore


def check_version(turn_id, original_revision):
    with TurnStore("quotes.sqlite", read_only=True) as store:
        page = store.recovery_page("chat", limit=1, max_effects=2, max_bytes=100_000)
        row, = page["rows"]
    result = compare_submitted_file_quote(
        row, session_id="chat", turn_id=turn_id, item_index=1,
        allowed_root=".", path="version.txt", revision=original_revision,
        start=7, end=11, max_items=3, max_envelope_bytes=4096,
        max_selected_bytes=16, max_source_bytes=1048576,
    )
    if isinstance(result, FileQuoteComparison):
        print(result.matches, result.submitted.text, result.current.text)
        print(result.submitted.source.revision, result.current.source.revision)
    else:
        print(result["error"]["code"])
```

Appending a second line prints `True 3.13 3.13` with different revisions.
Replacing the first line's version with `3.14` prints `False 3.13 3.14`.
Offsets are zero-based, half-open Python character positions, including literal
CR and LF. The operation does not search for a moved quote or normalize text.

- Pass the `session_id` and `turn_id` you selected, not IDs copied from a
  candidate row. Both must match the published row exactly, and the session
  must match the submission's session binding. The literal Unicode characters
  count even when a host label displays lowercase or ignores case in comparisons.
  For example, selecting `CI` with a `ci` row raises `ValueError` before any
  file inspection. Fetch the selected conversation's own row and original file
  pin, then request a fresh comparison. The same path and offsets can refer to
  different versions in the two conversations.
- `item_index` counts all submitted items, including instructions. The existing
  `read_submitted_passage` reader validates the published occurrence. Its source
  must match the resolved root URI, portable relative path, original lowercase
  `sha256:` whole-file revision and `tool` role. This checks recorded identity,
  not the authenticity of a caller-supplied journal. Invalid pins, empty or
  mismatched ranges and rejected submissions raise `ValueError` before a file
  is inspected. Comparison records the caller's directory identity before
  resolving the root. The resolved directory and the configured reader must
  match that identity, even if a different directory takes the same name.
  Comparison rechecks the bound directory's URI and identity after setup.
  A mismatch or failed resolution raises `ValueError` before file inspection.
  The original submission records a URI, not a historical directory identity.
- `max_items` and `max_envelope_bytes` bound submission inspection. The selected
  UTF-8 byte limit applies separately to each quote; the source limit bounds
  the whole live file. Each call inspects the approved path and reads under
  that fresh revision. `ScopedFiles` errors return only the error dictionary:
  `not_found` for a missing file, `invalid_range` if it became too short, or
  `stale_revision` if the revision changed between reads. Request a new check
  explicitly; a failed read is not a mismatch.
- The result describes the read, not future file contents. Comparison does not
  publish, send a prompt, use a grant, consult a cache or change saved evidence.
  Select any new evidence separately under current project rules.
