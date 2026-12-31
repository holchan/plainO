# Quote the reason for an old proposal

An adopted passage may omit its explanation. Search the **whole originals** of
selected proposals, then decide which lines to quote. No second archive, model
client or current authority is needed for the search.

For example, suppose `rules.sqlite` contains two `catalogue` proposals from
the same assistant record, `notes@v1`:

```text
Use Python 3.13
Temporary for plugins.
No installs.
```

`p1` proposes the first line for `runtime`; `p2` proposes the last for `setup`.
Only `p1` was adopted, and a later decision changed `runtime` to Python 3.14.
If you don't know the IDs, inspect `GoverningStore.proposal_page` first. Choose
the IDs explicitly; a search never expands them to other proposals.

```python
from plaino.context_budget import OptionalEvidence
from plaino.governing_state import GoverningStore
from plaino.proposal_search import find_proposal_lines
from plaino.retrieval import RetrievalLimits

store = GoverningStore("rules.sqlite", read_only=True)
result = find_proposal_lines(
    store, scope="catalogue", proposal_ids=("p2", "p1"), text="plugins",
    limits=RetrievalLimits(max_records=1, max_archive_bytes=76, max_candidates=2,
                           max_results=1, max_context_bytes=23),
    max_proposals=2, max_metadata_bytes=16,
)
for match in result.matches:
    print(match.hit.passage.text, end="")
    print(match.hit.sha256, match.proposals)
print(result.metrics)
```

The single `RetrievalHit` retains `notes@v1`, the assistant role, the original
character range `[16, 39)` including LF, and the SHA-256 of the **full** UTF-8
record. The `ProposalSummary` values link that source to `p2` then `p1`, not
necessarily to the matched range. `authority_revision` is the revision the
proposal was based on, not an adoption revision or a statement of current status.

To use the line, pass `selected=(OptionalEvidence(match.hit.passage),)` to
`prepare_conversation_context` for a deliberately chosen match. Load current
authority with `store.load("catalogue")` and bind its revision to the new
session. Preparation does not send anything. Only an explicit submission of
that preparation uses the quote as evidence under the current rule.

## When a cache returns the wrong original

Suppose `ci` proposes `Use Python 3.13` from `release/notes@r1`, but a cache
returns the documentation record `release/notes@r0` with the same first line.
Search raises `ValueError` instead of linking `ci` to the documentation reason.
For **each** ID, the passage must match the original's literal scope, key,
revision and role, and its exact text at the recorded half-open character range.
This check also applies to shared originals and zero-result searches. It cannot
authenticate a fabricated but internally consistent pair.

Search does not retry or submit a question. Explicitly choose a coherent reader
and search `("ci",)` again for `Reason:`. With the correct original, you can
select `notes@r1 [16,34): Reason: CI plugin.` even though it follows the proposed
sentence. Submit just that line as evidence under the current Python 3.14 rule.

## Limits and failures

- Supply a tuple of distinct, nonblank IDs. Search uses exact, case-sensitive
  string values for validation and lookup, not host-specific comparison or
  SQLite adaptation. For example, `A` and `a` select separate proposals.
  Each link carries the stored ID. The returned ID, proposal scope and original
  source scope must match the requested pin; a mismatch aborts the whole search
  with `ValueError`, including a host store's cross-scope fallback.
- Counts and all six retrieval allowances must be nonnegative integers. Search
  validates and snapshots the public fields of `RetrievalLimits` before any
  proposal read, including for host subclasses. Later host changes do not alter
  the admitted query, index or retrieval budgets.
  `max_metadata_bytes` counts strict UTF-8 bytes of each
  selected ID and instruction key. The count, all IDs and query (literal text
  plus scope against `max_query_bytes`) are checked before any proposal read.
- Search calls `proposal(scope, id)` once per selected ID. Each read
  **materializes one full original** before admission. This is not a streaming
  database byte limit or a single transaction across IDs. `max_records` counts
  unique revisions;
  `max_archive_bytes` counts scope, source key, revision, role and body in
  UTF-8 once per unique original. The index is temporary.
- Missing IDs raise `KeyError`. Conflicting roles or bodies for one
  `(scope, key, revision)` and selection or archive overflows raise `ValueError`.
  They never yield a partial selection, even with no output budget.
- `LiteralIndex(unit="line")` matches case-sensitive text within line bodies.
  Retrieval order, candidate cutoff, digest checks and result/context limits
  apply unchanged. Check `result.metrics` for omissions: with 22 context bytes
  this example returns no matches and one context omission, not a clipped line.
