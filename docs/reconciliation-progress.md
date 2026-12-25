# What survived an interrupted stream reconciliation?

If recording a decision failed, keep the session idle. Run
`python -m plaino.cli --state resume.sqlite --session-id chat --state-status --durable-stream`.
Find the interrupted turn and its final unknown effect with call ID
`TURN_ID:reconcile:MARKER_ID`. To see which earlier writes committed, pass
those IDs as arguments to the following script (`python progress.py TURN_ID MARKER_ID`):

```python
import sys
from plaino.reconciliation_progress import inspect_reconciliation_progress
from plaino.store import TurnStore

with TurnStore("resume.sqlite", read_only=True) as store:
    facts = inspect_reconciliation_progress(
        store, session_id="chat", turn_id=sys.argv[1], marker_effect_id=sys.argv[2],
        limit=10, max_effects=40, max_bytes=2_000_000,
    )
print(facts.response_id, facts.observed_effect_ids, facts.remaining_unknown_effect_ids)
print(facts.readback_id, facts.actor, facts.terminal_disposition)
```

The frozen result identifies the model and publication attempts separately
(`model_effect_id`, `publication_effect_id`). The recorded diagnostic is not a
decision. The original decision names both attempts, **not** the later marker.

| Observations saved | Still unknown, in order | Readback, actor and disposition |
| --- | --- | --- |
| Neither | Model, publication, marker | All `None`; the marker alone says nothing about a check |
| Model | Publication, marker | From the model receipt |
| Model and publication | Marker | From both matching receipts |

For example, a lone pending marker and `check-7` mean the decision survived
but its final local acknowledgement did not. Observing the publication attempt
with `not_published` does **not** publish the partial answer. These are local
attestations, not authenticated remote facts or permission to resume.

The reader uses one `TurnStore.recovery_page`. Supply `after_id` (exclusive)
and `upper_id` (inclusive) to select another turn window. Limits apply to the
whole page. A missing selection, insufficient budget, inconsistent receipts,
terminal stream, tool or continuation work, repeated marker or settled turn
raises `ValueError`. The request and attempt must match, including JSON types.
Messages contain direct text or a single prepared `input_text` part; any
instructions must be text. The reader checks the saved previews against the
original events. It never polls, writes, retries or grants access.

Serialize session work and check current state again before acting. Confirm
the terminal provider outcome and local nonpublication independently. If
authorized, make a **fresh** [CLI decision](cli.md) using every currently
unknown ID in status order (only the marker in the last row), then run
`python -m plaino.cli --state resume.sqlite --session-id chat --reconcile-turn TURN_ID --reconciliation decision.json`.
Check for `reconciled` before deliberately submitting a new prompt. Do not
resend the original decision file or replay the interrupted request.
