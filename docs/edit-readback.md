# Compare a pending edit after restart

After a direct `TurnRunner` crash, keep exclusive session use and choose a trusted root:

```python
from plaino.edit_readback import compare_pending_edit
from plaino.patch_tools import LocalPatchProvider
from plaino.store import TurnStore

limits = dict(max_effects=8, max_bytes=131072)
with TurnStore("edit.sqlite", read_only=True) as store:
    turn, = store.recovery_page("edit", limit=2, **limits)["rows"]
    ids = {effect["call_id"]: effect["effect_id"] for effect in turn["effects"]}
    report = compare_pending_edit(store, LocalPatchProvider("."), session_id="edit",
        turn_id=turn["turn_id"], turn_position=turn["id"],
        preview_effect_id=ids["preview-1"], effect_id=ids["apply-1"], **limits)

state = report.comparison.get("observed_state", report.comparison["status"])
print(f"{report.operation_id}: {state}; awaiting reconciliation")
```

Both calls must match in one bounded row. Missing, settled, diagnostic or conflicting
evidence raises `ValueError`. A malformed proposal with a correlated `invalid_arguments`
refusal isn't a competing plan. A claimed success for it is contradictory.
`compare_edit` verifies both revisions before reading: `expected` means proposed bytes,
`original` means old identity and revision, `other` means neither, `unknown` means unavailable.
Inspection never retries or clears the fence. Matching bytes don't prove causation.
Settle separately with independent evidence and recheck current authority before later work.
