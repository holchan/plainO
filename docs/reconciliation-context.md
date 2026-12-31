# Carry an unpublished outcome into a governed question

After explicit CLI reconciliation, select the original turn by its saved ID.
Use the runner's page limits to bound the journal read independently of the
fact budget. An unresolved stream is not a fact: inspect and reconcile it
before preparing a new question. A rejected projection raises `ValueError`;
do not substitute the discarded preview.

`plaino.reconciliation_context.read_reconciled_effect` reads one detached row
from `DurableStreamingTurnRunner.recovery_page` and returns a bounded
`Passage` for an explicitly reconciled CLI incomplete reply. It accepts only
the no-tool CLI shape: one model attempt, one linked publication attempt, one
retained `response.incomplete` diagnostic and one reconciliation marker. The
session, turn, response, ordered original effect pair, publication status,
operator decision and retained reconciliation results must agree.

The CLI request has no parent. Every retained response snapshot, from creation
through the incomplete terminal, must omit `previous_response_id` or set it to
`null`. An explicit `response_id` on an event item or a response output item
must match the observed response. Text and metadata are not protocol links.
Neither a later matching snapshot nor the operator's receipt resolves a conflict.
If the fact is required, stop before submitting the follow-up and inspect the
original stream evidence and reconciliation marker. The local settlement stays
intact; unrelated conversations can continue.

The projection contains only a compact JSON fact with `response_id`, `status`,
`publication` and `readback_id`. Its source is the reconciliation marker, with
the marker effect ID as the source revision. The full UTF-8 fact is charged to
`max_bytes`; `max_effects` must admit the complete four-effect row. Partial,
ambiguous, foreign, published, tool-bearing or mismatched rows are rejected.

This readback does not authenticate the provider or operator, make a decision,
change storage, publish the old reply or send a request. A host explicitly
passes the returned passage to `prepare_conversation_context(required_effects=...)`
when it wants the next governed turn to know the recorded outcome. Without that
explicit selection, ordinary chat and published history are unchanged.

```python
from plaino.conversation_context import prepare_conversation_context
from plaino.reconciliation_context import read_reconciled_effect

page = runner.recovery_page(
    "chat", limit=1, max_effects=4, max_bytes=100_000,
)
row, = page["rows"]
fact = read_reconciled_effect(
    row, session_id="chat", turn_id=saved_turn_id,
    max_effects=4, max_bytes=512,
)
prepared = prepare_conversation_context(
    binding, authority=authority, current_input=question,
    required_effects=(fact,), model="fixture-model",
    max_items=3, max_bytes=2_000, max_request_bytes=4_000,
)
```

Here the page contains just the chosen turn. Load current project authority
and bind its revision before preparation. With one instruction, the required
fact and the question need three slots. Optional quotes in `selected` can
lose their slot; `recent` messages are required. Only an explicit
`runner.run("chat", question.text, model="fixture-model", prepared_context=prepared,
authority=authority)` submits the new question.
