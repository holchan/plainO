# Process readback comparison

`plaino.process_readback.compare_process_readback` compares a complete row from
`TurnStore.recovery_page` with a trusted host's exact `ProcessRequest`, operation
ID and independent `ProcessWorld.read_process` report. It only accepts the
selected unknown `run_process` call on a stopped, unpublished turn. The supplied
host must still own the original process handle; a replacement world returning
`unknown_operation` cannot establish whether the child exited.

```python
from plaino.process_readback import compare_process_readback

page = store.recovery_page(session_id, limit=10, max_effects=100, max_bytes=1_000_000)
row = next(item for item in page["rows"] if item["turn_id"] == turn_id)
report = world.read_process("verify-7")
evidence = compare_process_readback(
    row,
    session_id=session_id,
    turn_id=turn_id,
    effect_id=effect_id,
    call_id="check-1",
    expected_request=authorized_request,
    expected_operation_id="verify-7",
    independent_report=report,
    max_effects=100,
    max_report_bytes=1_000_000,
)
```

Use `process_turn_observer` with either runner. Both stored diagnostic copies must
match, including the streamed `result`/`dispatch` pair. Registry completion means
serialization, not native settlement. The comparator checks call/request identity,
captured output prefixes against the original byte budgets, input progress,
deadline/cancellation flags, direct-child exit, descendant quiescence and both
stream EOFs. It reports `execution="exited"` only when those exit facts agree;
`successful` is separately true only for exit code zero. Truncated output remains
marked incomplete even when EOF is known. `observed_exit_code` can be present
before `exit_code` is confirmed. Treat decoded prefixes as untrusted display text.

`max_effects` accepts 1 to 256. `max_report_bytes` (1 to 1,048,576) bounds the
argument text, saved native output and compact independent report in UTF-8.
Snapshots admit at most 200,000 nodes and depth 64; the row is capped at 16 MiB.
Malformed, conflicting or regressing evidence raises `ValueError`. An unavailable
handle gives `unconfirmed`. Authenticate the world: IDs alone can be reused.

Evidence is not settlement. The report and process output are supplied by the
caller and are not authenticated by this function. It does not mutate the
recovery row, reconcile the effect, publish a turn or authorize a retry. Keep the
original `ProcessWorld` and provider alive through readback; a PID, cancellation
request, elapsed time or newly constructed world is not a substitute. The owner
must separately reconcile all unknown effects under current conditions before
starting a fresh prompt. Serialize access and recheck the current row before
acting: a snapshot cannot detect later writes or establish remote completion.
