# Check the prompt after a dropped stream

For an unpublished, no-tool CLI `--durable-stream` first round, use the IDs from
`--state-status` and trusted readers for the same service and account:

```python
from plaino.response_input_readback import compare_response_inputs
from plaino.store import TurnStore
from plaino.stream_readback import inspect_stream_attempt

window = dict(limit=10, max_effects=40, max_bytes=2_000_000)
with TurnStore("chat.sqlite", read_only=True) as store:
    receipt = inspect_stream_attempt(store, provider, session_id="chat", turn_id=turn_id,
                                     effect_id=model_effect_id, **window)
    report = compare_response_inputs(store, receipt, read_page=read_page, max_pages=10,
                                     max_items=100, max_input_bytes=1_000_000, **window)
print("Matched" if report.matched else f"Input mismatch at item {report.first_difference}")
```

Serialize session work; use a fresh connection and consistent recovery cursors.
Before fetching and returning, plainO checks the pending attempt and diagnostic IDs,
then compares the proposal, including source ranges, with its original journal event.
`max_bytes` bounds the recovery page and, separately, the full session event log.

Synchronous `read_page(response_id, *, after, limit, order="asc")` makes one GET to
`/responses/{encoded_id}/input_items`. Encode the path segment and query separately;
omit `after` for `None`, then use the last item ID.
The host owns trust, authentication, timeouts, raw byte limits, strict JSON decoding
and error privacy. Do not redirect or retry. Return a plain dictionary:

```json
{"object":"list","first_id":"m1","last_id":"m1","has_more":false,"data":[{"id":"m1","type":"message","role":"user","status":"completed","content":[{"type":"input_text","text":"Which version?"}]}]}
```

`limit` bounds local turns and page size (also capped at 100 and remaining items).
IDs are unique opaque cursors; empty final pages use null cursors. `max_items` bounds
each list. `max_input_bytes` counts all page envelopes as compact UTF-8 JSON without
ASCII escaping. Bad pages, stale state or insufficient budgets raise, never partially match.

Roles, Unicode, part order and evidence envelopes compare literally. A string equals
one `input_text` part. Explicit type/status must be `message`/`completed`. The report
contains response and effect IDs, remote count and the first differing index (including
missing or extra items), not private text. Leave mismatches unresolved.

A match cannot certify instructions, answer correctness, service ownership, billing,
completion or quiescence. Comparison never drafts, settles, publishes, calls tools or
POSTs. Review terminal evidence and `prepare_stream_reconciliation` separately. Only
an authorized CLI reconciliation permits a fresh send; it never replays the old turn.
