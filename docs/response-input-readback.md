# Check the prompt after a dropped stream

For an unpublished, no-tool first round from CLI `--durable-stream` or a Python
`DurableStreamingTurnRunner`, use the IDs from
`--state-status` and trusted readers for the same service and account:

```python
from plaino.response_input_readback import compare_response_inputs
from plaino.store import TurnStore
from plaino.stream_readback import inspect_stream_attempt

window = dict(limit=1, max_effects=3, max_bytes=100_000, after_id=1)
with TurnStore("chat.sqlite", read_only=True) as store:
    receipt = inspect_stream_attempt(store, provider, session_id="chat", turn_id=turn_id,
                                     effect_id=model_effect_id, **window)
    report = compare_response_inputs(store, receipt, read_page=read_page, max_pages=10,
                                     max_items=100, max_input_bytes=1_000_000, **window)
print("Matched" if report.matched else f"Input mismatch at item {report.first_difference}")
```

To require consecutive provider events, pass `limits=NumberedStreamingTurnLimits(first_sequence=7)`
from `plaino.streaming_turn` when constructing the Python runner. The comparator
uses the saved policy without a new option. Before reading input pages and again
before returning, it requires integer `sequence_number` values starting at the
saved number (including zero), with no gaps or duplicates. Ordinary limits do not
require event numbers. These numbers identify the retained response prefix, not
input page cursors. A valid prefix does not establish that the answer finished.

Serialize session work; use a fresh connection and consistent recovery cursors.
Before fetching and returning, plainO checks the pending attempt and diagnostic IDs,
then compares the proposal, including source ranges, with its original journal event.
`max_bytes` bounds the selected recovery page and, separately, all original event
envelopes for that exact session/turn, both before the input reader and on the
final recheck. Exactly one original proposal must match the retained request,
including prepared source/provenance bindings. Other turns' payloads are not
decoded or charged; an older reconciled large answer need not consume this allowance.
The selected attempt and events must still fit completely. Missing, duplicate,
conflicting, stale or over-budget selected evidence fails without a partial report.

The example deliberately skips recovery row 1 with exclusive `after_id=1` to select
a later interrupted question. Use the actual recovery cursor for your journal,
not an event ID or a provider response ID; retain an optional captured `upper_id`
when continuing that recovery traversal. Event selection uses the receipt's exact
turn ID internally and keeps its own event boundary. A first-turn comparison uses
`after_id=0`. These reads never load settled history into the current prompt or
change current rules. They preserve original model, publication and diagnostic IDs.

Synchronous `read_page(response_id, *, after, limit, order="asc")` makes one GET to
`/responses/{encoded_id}/input_items`. Encode the path segment and query separately;
omit `after` for `None`, then use the last item ID.
The host owns trust, authentication, timeouts, raw byte limits, strict JSON decoding
and error privacy. Do not redirect or retry. Return a plain dictionary:

```json
{"object":"list","first_id":"m1","last_id":"m1","has_more":false,"data":[{"id":"m1","type":"message","role":"user","status":"completed","content":[{"type":"input_text","text":"Which version?"}]}]}
```

`limit` bounds local turns and page size (also capped at 100 and remaining items).
IDs are unique opaque cursors; empty final pages use null cursors. `max_pages` bounds
the number of reads. `max_items` bounds both the submitted list and the total
remote item count. `max_input_bytes` counts all page envelopes as compact UTF-8 JSON without
ASCII escaping. Bad pages, stale state or insufficient budgets raise, never partially match.

Roles, Unicode, part order and evidence envelopes compare literally. A string equals
one `input_text` part. Explicit type/status must be `message`/`completed`. The report
contains response and effect IDs, remote count and the first differing index (including
missing or extra items), not private text. Leave mismatches unresolved.

A match cannot certify instructions, answer correctness, service ownership, billing,
completion or quiescence. Comparison never drafts, settles, publishes, calls tools or
POSTs. Review terminal evidence and `prepare_stream_reconciliation` separately.
The session still needs explicit, authorized reconciliation before a fresh send;
comparison never authorizes a retry or replays the old turn.
