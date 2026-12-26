# Inspect a lost direct follow-up

If a direct `TurnRunner` recorded tool results but lost the next model reply,
inspect the local attempt before deciding what still needs independent readback.
First identify the unpublished turn and its unknown `:model:1` effect:

```console
python -m plaino.cli --state continuation.sqlite --session-id release --state-status
```

For a session with one such turn, this example reads the journal without a
provider, registry, or access to the original files:

```python
from plaino.continuation_inputs import inspect_direct_inputs
from plaino.store import TurnStore

with TurnStore("continuation.sqlite", read_only=True) as store:
    page = store.recovery_page("release", limit=1, max_effects=4, max_bytes=32768)
    if not page["exhausted"]:
        raise ValueError("Select the intended turn by ID across pages")
    row, = page["rows"]

lost, = [effect for effect in row["effects"] if effect["status"] == "unknown"]
report = inspect_direct_inputs(
    row, session_id="release", turn_id=row["turn_id"], model_effect_id=lost["effect_id"],
    max_effects=4, max_calls=2, max_output_bytes=2048,
)
print(report.parent_response_id, report.local_status)
for entry in report.entries:
    print(entry.index, entry.effect_id, entry.call_id, entry.name)
```

`initial_model_effect_id` identifies the model observation that proposed the
calls. `model_effect_id` identifies the unknown follow-up. The immutable entries
use zero-based proposal order. Each `entry.output` is the literal, potentially
sensitive string from the observation and attempted input. It may describe an
error; the report does not infer handler success or interpret the string.

Pass a complete `recovery_page` row, not a `recover` row or a slice of effects.
The page byte budget bounds the whole source. The inspector counts both model
effects, counts function calls separately, and sums UTF-8 bytes of outputs only.
Limits are nonnegative integers. Invalid, inconsistent or over-budget evidence
raises `ValueError` or `TypeError` without a partial report. Only an ordinary
direct first request, observed calls and one unknown follow-up are supported,
not prepared context, streaming, diagnostics, reconciliation or later rounds.

The journal records the attempt **before** network I/O. Even if both version
reads are present, the endpoint might never have received the follow-up.
The parent ID belongs to the first reply, not the missing one. Inspection does
not send anything, publish a message, settle the attempt or authorize replay.
The session remains `needs_reconciliation`; obtain independent evidence rather
than repeating the reads or treating the local inputs as an answer.
