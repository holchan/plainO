# Finish an interrupted incomplete-response reconciliation

Only for unpublished no-tool CLI `response.incomplete`: both matching receipts and diagnostic saved, only `stream.reconcile` unknown. Serialize session execution, inspection and completion across hosts; no lease spans these calls.
Run `python -B -W error -m plaino.cli --durable-stream --state resume.sqlite --state-status`.
Supply the selected `turn_id`, unknown `marker_id` and original parsed reconciliation JSON `receipt`:

```python
from plaino.reconciliation_resume import inspect_incomplete_marker, finish_incomplete_marker
from plaino.store import TurnStore
window = dict(limit=10, max_effects=100, max_bytes=8_000_000)
with TurnStore("resume.sqlite", read_only=True) as store:
    reviewed = inspect_incomplete_marker(store, session_id="chat", turn_id=turn_id, marker_id=marker_id, **window)
print(reviewed)
with TurnStore("resume.sqlite") as store:
    finish_incomplete_marker(store, reviewed, receipt=receipt, **window)
```

Review the text-free summary first: actor/readback/decision are operator attestations, not remote proof; the hash detects changes.
Each call reads one bounded [recovery page](store.md); `after_id`/`upper_id` select its window. Missing, changed, settled, extra or over-budget evidence raises `ValueError`; captured stream limits have local caps.
Raw/derived events, counts and item identities must agree. Declarations use the adapter-correlated item ID (top-level or nested); actual `response.output` items require nested IDs. Text/refusal parts imply messages across snapshots; omitted types retain meaning. Conflicting IDs and cleanup/tool evidence fail closed.
Optional null response identities are absent; the final incomplete snapshot requires its matching ID. A null call ID is not a call; non-null call IDs and real tool declarations remain rejected.
Unknown metadata stays opaque, including `_call` names and extension `response.output`/`response.status` fields. Opaque items need no identity; supplied top-level/nested IDs correlate, but `name`/`arguments`/`input` imply no operation.
Completion revalidates identities/receipt and observes only that marker: no replay, attempt or history. Reopen status: `reconciled`; repeats are rejected. After write/acknowledgement errors reopen, never infer success. Only a deliberate new prompt uses current rules; the old preview stays unpublished. Never resubmit the reconciliation.
