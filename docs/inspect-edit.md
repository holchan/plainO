# Inspect an interrupted file edit

Return to a pending direct edit without writing Python glue. With plainO installed,
close the original host, keep exclusive use of the session, and run:

```powershell
python -B -m plaino.inspect_edit --state .\edit.sqlite --session-id edit --turn-id selected --root .
```

Replace the journal, session, turn and trusted project directory with your exact
references. The command requires an existing journal, an unresolved direct
`apply_edit`, and a retained successful native `preview_edit`. It uses public
`compare_pending_edit` and a read-only `TurnStore`; it does not send a prompt,
execute a tool, apply again, publish, reconcile, or create another journal.
It prints neither file bodies nor prompts, model replies or unrelated journal
contents. The target path and relevant identities are JSON-escaped for terminals.

## Understand the observation

The default report names the target, describes the current comparison and keeps
the uncertainty visible:

| Observation | Verified now |
| --- | --- |
| `original` | The file has the retained original identity and revision. |
| `expected` | Current bytes match the retained proposal. |
| `other` | The file matches neither the original identity/revision nor the proposed bytes. |
| `unknown` | The current file cannot be verified within this root and these limits. |

For example, the first report can say `Observation (original)`. If an outside editor
writes the proposed bytes, another invocation says `Observation (expected)`. If
that editor writes different bytes, it says `Observation (other)`. The pending
apply stays unresolved in all three cases. Matching bytes do **not** establish
whether the apply ran or caused those bytes. A missing file or a narrower root
can produce `unknown`, not proof of failure or permission to retry.

`other` does not necessarily mean different text from the original: an outside
editor can replace a file with identical original bytes but a different identity.
The report distinguishes the original identity/revision from a content match to
the proposal; neither observation establishes who wrote the file.

Use `--json` to obtain the `EditReadback` fields plus `target`: session/turn and
position, preview/apply effect and call identities, operation identity, and the
native comparison with source identities/revisions or an unavailable-file error
code. There is no file text. Inspection exits 0 even for a current `unknown`
observation; invalid selection, unsupported evidence, exceeded evidence bounds
or argument errors exit 2, with a refusal on stderr and no report on stdout.

## Select without guessing

The session, turn and root are always explicit. There is no latest-turn default.
The command discovers a position from at most 100 pending-effect metadata entries
and 65,536 identity bytes, then reads only the selected turn's recovery row.
If discovery cannot reach your turn, supply its exact public recovery position:

```powershell
python -B -m plaino.inspect_edit --state .\edit.sqlite --session-id edit --turn-id selected --root . --turn-position 101
```

The position is checked against the session and turn; it is not a replacement
for either. `TurnStore.unobserved_page` exposes `turn_position`, and
`TurnStore.recovery_page` exposes the same position as `id` for advanced callers.
This bounded discovery can refuse before reaching a turn in a busy journal;
it never silently picks another turn or expands the search.

Several retained successful previews require a choice. The refusal lists their
bounded effect identities, not their contents. Choose the intended receipt and,
optionally, assert the pending apply identity:

```powershell
python -B -m plaino.inspect_edit --state .\edit.sqlite --session-id edit --turn-id selected --root . --preview-effect-id preview-effect-0 --effect-id pending-apply --json
```

Selection does not make conflicting previews valid. The existing comparison API
still validates the complete direct rounds, matching arguments, successful native
preview and final pending apply before current file access. Missing previews are
refused, not reconstructed. Foreign references and already-observed applies are
also refused. A newly created provider's empty in-memory attempt table is never
used as evidence that an older apply did not run.

## Bounds and independent checks

Defaults are 64 effects and 1,048,576 bytes for the selected recovery row, and
1,048,576 bytes each for source/proposed file admission. Explicit positive
`--max-effects`, `--max-bytes` and `--max-file-bytes` override them. These reuse the
store/provider's existing admission bounds, not a new hard process-memory cap.
Paths, file kinds, identities and revisions retain `LocalPatchProvider`'s trusted
root rules. A different existing root is an explicit caller choice, not an
authenticated project binding. Inspection does not search parent directories.

For a disposable project, record a native preview and an unobserved apply through
the public host/store APIs and close the writer. Hash the journal and target
before each invocation and compare afterward. An outside write between invocations
must change the observation without changing the pending effect or adding an
apply. Inspect `TurnStore.recovery_page` read-only to independently confirm that
the apply result is still absent and the turn still needs reconciliation.

The installed regression in `tests/test_inspect_edit.py` performs this scenario
outside the checkout: an installed `TurnRunner` dispatches a native preview and
the setup process exits after recording the apply attempt, before dispatching it.
A wheel-installed command then observes original, proposed and
divergent bytes in both plain language and JSON; independent byte/mtime/identity
snapshots check every target and journal file. The installed command also refuses
foreign references and insufficient evidence bounds, and reports a subsequently
missing target as unknown without settling the apply. A subprocess audit hook
rejects socket activity. Its local
model client is scripted and its native preview and filesystem readback
are real; it makes no claim about a live model or remote provider. Additional
checks exercise ambiguous receipts, foreign references, missing previews, wrong
roots, missing files, explicit bounds and unchanged recovery fences.

Run the installed check with the test dependencies and build backend available:

```powershell
python -B -m pytest tests/test_inspect_edit.py -q -s -p no:cacheprovider -W error
```

The installed check also requires an exact preview choice for ambiguous retained
receipts. It builds and installs a wheel into pytest's disposable directory, not
the invoking Python environment. Its snapshots and temporary projects stay
outside the checkout. Separate cases verify identical original bytes under a
replacement file identity and refuse an already-observed apply before comparison.

Limitation: this is a momentary local observation under caller-exclusive session
use, not a file lock, durable effect readback, authenticated causality proof or
settlement. Concurrent external writers may change the file after observation.
Reconcile separately with independent evidence and recheck current authorization
before any later consequential work.
