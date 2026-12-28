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

## Repeated previews

Two successful previews of the same change in one direct turn remain separate receipts.
For example, `preview-1` and `preview-2` may both review `change-1`, replacing `[0,3)`
`red` with `blue` in `note.txt`, before one `apply-1` attempt loses its acknowledgement.
With `max_effects=6` and `max_bytes=131072`, select either preview's exact effect ID in
the example above. Each call returns the selected preview identity and compares the file
once; it never chooses a preferred or most recent preview. If the file still has its
original identity and `red` plus LF, the state is `original`; the apply remains unknown.

Equivalence requires strictly decoded matching arguments and the complete matching
successful native preview: path, source identity, both revisions, ordered edits and
proposed text, including the other native result fields. JSON formatting and distinct
call IDs may differ. A second preview of `change-1` proposing `green`, changing a revision,
omitting text or reporting a refusal conflicts, even if the selected preview matches
the apply. Conflicting evidence, duplicate identities and exceeded bounds fail before
current file access. Both preview outputs and every model continuation must still
correlate exactly. Inspection preserves both receipts, target bytes and the journal's
`needs_reconciliation` fence; it neither replays the apply nor authorizes dependent work.
