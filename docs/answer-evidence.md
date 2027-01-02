# Check a recovered answer before reconciliation

Serialize session work. Use [the `inspect_saved` example](stream-readback.md) with a `ResponsesClient` explicitly configured for the original endpoint and account. It calls `inspect_stream_attempt` once; it cannot authenticate that choice. For a session with one interrupted turn:

```python
from plaino import answer_evidence, store as journal
receipt = inspect_saved(path, client, session_id, turn_id, effect_id)
with journal.TurnStore(path, read_only=True) as store:
    row, = store.recovery_page(session_id, limit=1, max_effects=3, max_bytes=100_000)["rows"]
parts = answer_evidence.select_inspected_answer(row, receipt)
```

Only an unpublished no-tools stream with unknown model and publication effects qualifies. `EventOutputLimits` bounds the prefix plus a validation-only completion envelope, never an original. Display `parts` using their `kind`, `content_path` and `text`; these frozen text and refusal values identify the session, turn, model, diagnostic and original GET paths. Wording can change, not item positions or part kinds. Reasoning may omit private text.

On `ValueError` (including tool-bearing extension events, contradictory incomplete details, ambiguity or excess input), **stop before drafting**. Opaque metrics remain inspectable. Otherwise the operator may consider `prepare_stream_reconciliation` with the unchanged receipt. That independent status check does not verify the answer. Neither inspection nor drafting settles, publishes or replays. Explicit reconciliation permits a fresh prompt under current rules.
