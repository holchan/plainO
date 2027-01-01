# Quote a read after losing a streamed follow-up

Find effect IDs with `python -B -m plaino.cli --state chat.sqlite --session-id old --state-status --durable-stream`.

```python
from plaino.context_budget import OptionalEvidence
from plaino.interrupted_file_read import select_interrupted_file_read
from plaino.store import TurnStore
with TurnStore("chat.sqlite", read_only=True) as store:
    receipt = select_interrupted_file_read(store, session_id="old", turn_id=turn_id, read_effect_id=read_id,
        followup_effect_id=unknown_model_id, tool_name="read_file", binding="manual-v1",
        source_scope="manual", limit=10, max_effects=60, max_bytes=500_000, max_selected_bytes=4)
selected = [OptionalEvidence(receipt.passage)]
```

Authorize disclosure before passing `selected` to `prepare_conversation_context` under current authority.
The tool passage reports character offsets and a whole-file pin, not an authenticated original or proof of delivery.
Serialize session work. One recovery page must correlate parent streams, approvals, completed admitted
handlers and attempted outputs. Conflicting bindings, invalid schema arguments or insufficient bounds raise
`ValueError`. The final diagnostic may be missing or unacknowledged. All unknowns remain fenced.

Selection validates the original request (ordinary history or prepared context), registered-tool
definition constraints, completed parent event sequences, usage and cleanup, and each supplied
response/parent identity. A retained diagnostic prefix must obey the same event and output budgets;
it need not have a terminal event, and absent or null progress identities are allowed.
Successful reads for the same tool, binding, path and pin anywhere on the bounded page must agree
on source counts and overlapping characters. Consistent repeats, other pins and recorded refusals
do not turn a historical quote into a reconstructed whole file. No live path is acquired, no response
is looked up, and no attempt is settled by this operation.
