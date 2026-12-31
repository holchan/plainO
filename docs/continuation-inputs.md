# Inspect a lost direct follow-up

If a direct `TurnRunner` recorded tool results but lost the next model reply,
inspect the local attempt before deciding what still needs independent readback.
For example, the first response (`r1`) requests a release lookup. The next
response (`r2`) requests a CI lookup. The answer to that second lookup is lost.
Find the unpublished turn and its unknown `:model:2` effect:

```console
python -m plaino.cli --state release.sqlite --session-id release --state-status
```

With one unknown attempt in the database, select its turn by position. The first
turn in the session may be an older publication. No provider, registry or
access to the original files is needed:

```python
from plaino.continuation_inputs import inspect_direct_inputs
from plaino.store import TurnStore

with TurnStore("release.sqlite", read_only=True) as store:
    pending = store.unobserved_page(limit=1, max_metadata_bytes=1024)
    if not pending["exhausted"] or not pending["rows"]:
        raise ValueError("Select the intended unknown effect by ID across pages")
    lost, = pending["rows"]
    if lost["session_id"] != "release" or lost["call_id"] != lost["turn_id"] + ":model:2":
        raise ValueError("Expected the second follow-up in release")
    position = lost["turn_position"]
    page = store.recovery_page("release", after_id=position - 1, upper_id=position,
                               limit=1, max_effects=5, max_bytes=32768)
    row, = page["rows"]

report = inspect_direct_inputs(
    row, session_id="release", turn_id=lost["turn_id"], model_effect_id=lost["effect_id"],
    max_effects=5, max_calls=2, max_output_bytes=2048,
)
print(report.parent_response_id, report.local_status)
for entry in report.entries:
    print(entry.index, entry.effect_id, entry.call_id, entry.name)
```

The report gives `r2 unknown` and only `call-ci` at index zero. If CI changed
from 3.14 to 3.15, the recorded output still contains 3.14 and its original
revision. `initial_model_effect_id` identifies `:model:0`, `model_effect_id`
identifies the unknown request, and `parent_response_id` identifies the reply
that proposed this batch. The immutable entries use zero-based proposal order
within that batch. Each `entry.output` is the literal, potentially
sensitive string from the observation and attempted input. It may describe an
error; the report does not infer handler success or interpret the string.

Pass a complete `recovery_page` row, not a `recover` row or a slice of effects.
The page byte budget bounds the whole source. Across **all** rounds the inspector
counts every effect, every function call and the UTF-8 bytes of each observed
output once. Limits are nonnegative integers. It checks consecutive model
requests, distinct responses, parent links, unchanged model, instructions and
tools, and each ordered proposal, attempt, result and follow-up input. An earlier
mismatch or exceeded limit raises `ValueError` or `TypeError` without a partial
report. Only ordinary direct registry chains ending in an unknown follow-up
are supported. Do not strip extra effects: prepared context, streams, separate
grant admissions, diagnostics and reconciliation records are outside this read.

The journal records the attempt **before** network I/O. Even if both version
reads are present, the endpoint might never have received the follow-up.
Inspection does not send anything, publish a message, settle the attempt or
authorize replay.
The session remains `needs_reconciliation`; obtain independent evidence rather
than repeating the reads or treating the local inputs as an answer.
