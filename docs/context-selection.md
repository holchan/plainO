# Explicit context selection

Use the selection API when context should be derived from an explicit set of
caller-provided records. It resolves only in-memory `Record` objects; source
keys are opaque identifiers, never paths to open. It does not determine which
record is authoritative, read archives or files, or treat quoted text as an
instruction.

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

`RecordSelection(scope, key, revision, start, end)` pins one source revision
and a zero-based, half-open range of Python Unicode character indices. Add a
cross-scope record only by including a selection that explicitly names its
scope, key and revision. Output follows the selection entries' order regardless
of record collection order. Repeating a selection repeats its passage. Duplicate
input records with the same scope, key and revision fail as ambiguous rather
than selecting whichever appeared first.

`select_records(records, selections)` returns an immutable tuple of existing
`Passage` values. Each passage retains the matched record's original `Source`
(including its role) and exact offsets; the record and its text are not changed.
Out-of-bounds ranges raise `ValueError` and are never clamped. Invalid collection
entries raise `TypeError`. If the collection has no matching scope and key,
`MissingSourceError` is raised; if it has that source at a different revision,
`StaleSourceError` reports the available revisions. Neither error silently
switches to a newer record. Repeated revision labels in the same scope and key
are ambiguous even if their origin roles differ.

Selection criteria are the caller's allowlist, not a search query. The selector
does not rank records or inspect their contents. An assistant-origin passage
remains assistant-origin evidence; pass it through `assemble(..., selected=...)`
to keep its context kind as `evidence`. A quoted request inside that passage
does not acquire instruction authority through selection.

These operations are deterministic local transformations. They do not
authenticate archive revision claims, establish instruction currentness, resolve
conflicts, enforce an overall context budget or call a model. Apply
`assemble`'s item and UTF-8 byte bounds after selection. The caller remains
responsible for supplying a current instruction snapshot and intentionally
choosing any evidence to include.
