# Effect recovery plans

`plaino.recovery` plans recovery for one effect or a caller-owned turn snapshot.
It does not open a store, contact an external service, perform
a readback, dispatch an effect, or publish an outcome. A store can serialize
`RecoveryPlan.to_mapping()` into its own recovery record and perform the returned
actions at its durability boundary.

## Inspect a pending function dispatch

After restart, use `TurnStore.unobserved_page` to locate unresolved effects
without loading turn payloads. For one pending function, call
`store.read_pending_dispatch(locator, max_effects=16, max_bytes=4096)` on the
reopened store. This [bounded lookup](store.md) returns `PendingDispatch`
without a live registry or a complete turn. A recorded `TimeoutError` with
`phase="failed"` and `handler_started=True` tells you the handler ran, not
whether the external operation took effect. Keep dependent work fenced.

If you already need the complete row, pass it from one bounded
`TurnStore.recovery_page` read to `inspect_pending_dispatch`. A complete row may
contain several independently attempted calls; `effect_id` selects exactly one
of them and the other calls remain evidence in the admitted row. The turn's `id`
is a page position, not its `turn_id`. For a locator chosen by the host:

```python
from plaino.recovery import inspect_pending_dispatch
from plaino.store import TurnStore

with TurnStore("chat.sqlite", read_only=True) as store:
    pending = store.unobserved_page(limit=20, max_metadata_bytes=8192)
    for locator in pending["rows"]:
        position = locator["turn_position"]
        page = store.recovery_page(
            locator["session_id"], limit=1, after_id=position - 1,
            upper_id=position, max_effects=16, max_bytes=65536,
        )
        row, = page["rows"]
        matches = [effect for effect in row["effects"] if effect["effect_id"] == locator["effect_id"]]
        effect, = matches
        if effect["effect_id"] != locator["effect_id"] or effect["call_id"] != locator["call_id"]:
            raise RuntimeError("stale locator; rediscover from a fresh metadata page")
        if effect["tool_call"].get("type") != "function_call":
            continue
        report = inspect_pending_dispatch(
            row, session_id=locator["session_id"], turn_id=locator["turn_id"],
            effect_id=locator["effect_id"], max_effects=16,
        )
        # Use report.tool_call to identify the original target; do not replay it.
```

Use `next_after_id` and `upper_id` to continue scanning metadata if necessary.
Page reads do not freeze status across calls. A stale locator, an incomplete
row, a budget overrun or inconsistent evidence must not authorize a readback
target; refresh the read or investigate before proceeding.

`PendingDispatch` holds the session, turn, effect and call IDs and a detached
`tool_call` with the original argument string and provider fields intact.
Its action is `await_readback`. A dispatch diagnostic is correlated only when
its exact `turn_id:dispatch:<effect_id>` call ID and linked effect match the
selected call; diagnostics for sibling calls do not affect selection.

- Missing diagnostic: `diagnostic_effect_id` and `diagnostic_status` are `None`.
- Attempted diagnostic with an explicit null result and `unknown` status:
  `diagnostic_effect_id` identifies that separate attempt and `diagnostic_status`
  is `"unknown"`. The original call remains available for independent readback,
  even when saving the diagnostic result rolled back after callback delivery.
  The attempted terminal must match the exact call ID, name, original argument
  string and correlated result, in either the direct or paired streamed shape.
- Observed diagnostic: `diagnostic_status` is `"observed"`; `diagnostic` holds
  the recorded evidence, and `phase`, `handler_started` and `output` expose its
  correlated registry terminal reported by either runner.

For both missing and unknown diagnostics, `diagnostic`, `phase`,
`handler_started` and `output` remain `None`: an attempted diagnostic is not an
observed result. This does not mean the handler did not start. Duplicate links,
contradictory evidence and inconsistent states are rejected without changing the
row. Even an observed terminal diagnostic is not proof of the external outcome,
and an unknown stream publication is not a function dispatch.

Obtain a fresh, independent observation of the exact external target, then
explicitly reconcile with the owner before starting work that could duplicate
the consequence. Inspection does not read the target, contact a provider,
replay, write a reconciliation record or publish, and it does not clear the
unknown-effect reentry fence. Reconciliation remains a caller-owned boundary.
Treat the returned call and diagnostic as potentially private evidence.

## Records and states

Use `TurnRecord` for the turn ID and current revision, and `EffectRecord` for the
effect ID, owning turn, original proposal, attempts, observations and optional
published outcome. The `from_mapping` constructors accept JSON-compatible mappings
and copy their data. `to_mapping()` returns a JSON-compatible copy suitable for
storage. Retain and append original attempts and observations rather than replacing
them during recovery.

Admission requires Unicode scalar values in every string and mapping key:
lone high/low surrogates are rejected in identities, revisions, proposals,
attempt requests, observations, readback evidence and uninterpreted extension
fields. Supplementary characters, combining text, empty payload strings and
literal backslash-u text are preserved exactly, without Unicode normalization.
Mappings must have string keys and contain only finite numbers and ordinary JSON
values. Admitted plans can be serialized with
`json.dumps(plan.to_mapping(), ensure_ascii=False, allow_nan=False).encode("utf-8", errors="strict")`.

Public record constructors and `from_mapping` validate their inputs.
Classification and planning also revalidate and copy typed records. They detach
the plan from its source inputs, but the plan's nested evidence dictionaries
remain mutable even though the dataclasses are frozen. Direct attribute reads
and mutations of those dictionaries remain caller-owned.

Typed optional receipt identities (`EffectObservation.observation_id`,
`PublishedOutcome.publication_id` and `.observation_id`, and
`ReadbackEvidence.readback_id`) require strings. The empty string is the absent-ID
sentinel and its field is omitted from exported mappings. Nonempty IDs must be
nonblank Unicode scalar text and are retained exactly, without normalization.
Nonstrings, including `0`, `False`, `None` and empty containers, raise a fixed
field-category `ValueError` at construction, dataclass replacement or export,
before a usable record or recovery plan is returned. For compatibility,
`from_mapping` accepts absent or null optional IDs as the empty-string sentinel,
under canonical names or supported aliases; supplied numbers and containers
are rejected rather than coerced to missing IDs.

Every record's `to_mapping()` re-admits the evidence it currently retains
before returning a fresh detached mapping. Export applies the same JSON,
identity, history and structural-limit checks used at construction. A recovery
plan also rechecks its complete disposition and, when reconciled, that the
readback and proposed observation still match exactly, including JSON scalar
types. Invalid edits raise the existing fixed boundary error and return no
partial mapping; export does not repair a record or change its action list. If
both sides are deliberately edited to the same valid evidence, export accepts
that coherent snapshot without authenticating where the evidence came from.
The plan's `as_mapping()` and `to_record()` aliases apply the same checks.
Separate successful exports are detached from the retained plan, source inputs
and one another.

Export validation applies when producing a mapping. It does not make arbitrary
direct use of caller-edited attributes safe and does not protect against
concurrent mutation during export.

Recovery's own validation diagnostics use fixed boundary categories and declared schema fields.
They do not include arbitrary evidence keys, values or identities, including in
formatted exception chains. Locate invalid payload contents in the caller-owned
original snapshot rather than relying on a diagnostic path through private keys.
Exceptions raised by caller-defined mappings or iterators remain caller-owned
and propagate unchanged.

### Structural admission limits

Each JSON admission traversal allows a maximum nesting depth of **64** and
**200000 visited nodes**. The root is depth zero and counts as one node. Every
mapping key, mapping value and list element counts as another node at its
parent's depth plus one, including scalar values and empty containers. All
recursive children share that traversal's counter. For example, a root mapping
`{"items": [None, None]}` has five nodes and maximum depth two. The limits are
inclusive; depth 65 or node 200001 raises `ValueError` before a copy,
classification or plan is returned.

Revisiting a mapping or list on the active ancestor path is a cycle and raises
`ValueError`. A shared subtree reached through different completed branches is
valid: each occurrence counts in full against the same node budget and is
copied independently. A compact graph with exponentially many serialized
occurrences therefore fails at the node ceiling rather than expanding fully.
Checks stop at the first excess node; an excess mapping key is rejected before
requesting its value, and later keys/elements are not requested.

The fixed, payload-free structural error messages are
`recovery JSON depth limit exceeded`, `recovery JSON node limit exceeded` and
`recovery JSON container cycle`. Admission does not change the original input or
infer a recovery action on rejection. An invalid readback leaves an unknown
attempt unknown; supply valid explicit readback in a separate call to reconcile.

`from_mapping` traverses the entire supplied record, including uninterpreted
extension fields, before interpreting it. Constructors also admit their JSON
proposal/request/evidence fields, and re-admit typed children. Classification,
planning, plan construction and mapping export recheck caller-mutated typed evidence. Each
admission traversal starts its own budget; these are structural limits per
traversal, not a cumulative quota for an API call or its returned plan.

These limits bound the copier's structural traversal and expansion. They do not
bound caller-owned input allocation, string/key lengths or Unicode scanning,
integer magnitude, the aggregate cost of multiple admissions, or work performed
inside caller-defined mapping lookups, iterators and scalar methods. The copier
must request the first excess key/element to detect it; custom input code may
itself allocate, block, mutate state or raise while yielding that item. This pure
API does not sandbox that code or enforce a byte/time budget.

### Record spellings and classification

Each semantic field accepts at most one recognized spelling in a mapping. Use
either the canonical name or its supported alias, including in nested attempts,
observations, publications and readback evidence. For example, `attempts` and
`original_attempts` cannot appear together, nor can `outcome` and `status`. This
rule applies even when both values are equal, empty or null. A single spelling
retains its existing meaning, and omitted fields retain their defaults.

Ambiguous records raise `ValueError` before classification or a recovery plan is
returned. The error identifies the conflicting field names without including
their values or payloads. Supply one authoritative spelling for each field;
the planner does not choose between conflicting histories or outcomes and does
not modify the input to repair them.

`classify_effect(turn, effect)` returns one of these facts:

| Classification | Required evidence | Safe plan action |
| --- | --- | --- |
| `proposed_only` | Proposal and no attempts | `dispatch` the first attempt |
| `attempted_outcome_unknown` | Latest attempt has no observation | `await_readback` |
| `observed_failure` | Latest attempt has an observed failure | `publish_failure` |
| `observed_success` | Latest attempt has an observed success | `publish_success` |
| `published` | Published outcome matches the latest observation | `already_published` |

For example, a process may crash after an external write takes effect but before
the local store records its acknowledgement. Recovery cannot tell whether the
write happened. A plan without readback evidence asks its caller to read the
external target; it never returns `dispatch` for that ambiguous attempt.

## Reconcile an ambiguous effect

The caller performs an appropriate readback against the external system and
supplies the observed result explicitly. The evidence should identify what was
read and enough observed target state to support `success` or `failure`; this
module does not authenticate the source or decide which evidence is sufficient.
The effect ID, turn ID, latest attempt ID, and optional turn revision/attempt
sequence must match the snapshot.

```python
from plaino.recovery import plan_recovery

turn = {"turn_id": "turn-17", "revision": "r4"}
effect = {
    "effect_id": "effect-8",
    "turn_id": "turn-17",
    "proposal": {"operation": "write", "target": "report.txt"},
    "attempts": [{
        "attempt_id": "attempt-1", "sequence": 1, "revision": "r4",
        "request": {"target": "report.txt"},
    }],
    "observations": [],
    "published": None,
}

plan = plan_recovery(turn, effect)
assert plan.actions == ("await_readback",)  # enum values serialize to strings

reconciled = plan_recovery(turn, effect, readback={
    "effect_id": "effect-8",
    "turn_id": "turn-17",
    "turn_revision": "r4",
    "attempt_id": "attempt-1",
    "attempt_sequence": 1,
    "outcome": "success",
    "readback_id": "target-check-1",
    "evidence": {"target": "report.txt", "observed_contents": "ready"},
})
record = reconciled.to_mapping()
assert record["actions"] == ["record_readback", "publish_success"]
assert record["effect"]["attempts"][0]["attempt_id"] == "attempt-1"
assert record["effect"]["observations"] == []  # append reconciled_observation
```

The store must append `reconciled_observation` to its observation history and
apply the publication action transactionally. The returned effect snapshot still
contains the exact original attempt and prior observations. This API only plans
that transition; it does not claim an observation was durably recorded or the
outcome published.

An already-observed success or failure can be published from its stored
observation. A matching published record makes subsequent recovery a no-op. The
planner rejects duplicate attempt IDs, repeated/out-of-order sequences,
observations for unknown attempts, an attempt after an unobserved attempt,
publication without a matching latest observation, wrong-turn data, stale turn
revisions, and mismatched or stale readback.

## Check all effects before resuming a turn

Load the complete turn and its effects from one consistent snapshot. Pass a
`TurnRecord`, an ordered tuple of `EffectRecord` values and, optionally, a tuple
of `ReadbackEvidence` values. For example, after reopening caller-owned JSON
with unknown `edit` and `verify` attempts and an already published `backup`:

```python
from plaino.recovery import EffectRecord, ReadbackEvidence, TurnRecord, plan_turn_recovery

current = TurnRecord.from_mapping(snapshot["turn"])
effects = tuple(EffectRecord.from_mapping(item) for item in snapshot["effects"])
receipt = ReadbackEvidence.from_mapping(edit_readback)
result = plan_turn_recovery(current, effects, readbacks=(receipt,))
assert result.unknown_effect_ids == ("edit", "verify")
assert result.awaiting_readback_ids == ("verify",)
```

`TurnRecoveryPlan.turn` identifies the snapshot. `effect_plans` contains one
detached `RecoveryPlan` per effect in input order. Both ID tuples follow that
order too. Readbacks match by effect ID in any order. A successful readback for
`edit` proposes `record_readback` then `publish_success`. The original attempt
remains unknown in storage. Reopening the unchanged snapshot without readbacks
returns both IDs in `awaiting_readback_ids`.

Each input tuple accepts **0 to 256** entries. Oversized tuples, duplicate
effect IDs, multiple readbacks for one effect, repeated nonempty readback IDs,
and readbacks without a matching unknown attempt reject the whole call with
`ValueError`. The same turn, revision, attempt and evidence checks as
`plan_recovery` apply, including any supplied attempt sequence. Use typed
records and plain tuples or the call raises `TypeError`. No partial plan is
returned. The per-traversal JSON limits still apply.

An empty awaiting list means no further external readback is identified for
the supplied effects. The planner cannot detect omitted effects or authorize
resumption. It makes no provider request, dispatch, retry or publication.
Record and publish proposed outcomes at the store boundary, then recheck the
current durable state before continuing.

## Construct plans directly

`RecoveryPlan(...)` and `dataclasses.replace(plan, ...)` re-admit and detach their
typed record children before checking disposition coherence. Supply
`EffectClassification`, `RecoveryDecision` and an ordered tuple of
`RecoveryAction` members. Strings, lists and unsupported disposition values are
rejected with fixed, payload-free errors. A contradictory disposition raises
`ValueError`; construction never substitutes a different plan.

Without readback, only these combinations are admitted:

| Classification | Decision | Complete ordered actions |
| --- | --- | --- |
| `proposed_only` | `dispatch_proposal` | `(dispatch,)` |
| `attempted_outcome_unknown` | `await_readback` | `(await_readback,)` |
| `observed_success` | `publish_observed` | `(publish_success,)` |
| `observed_failure` | `publish_observed` | `(publish_failure,)` |
| `published` | `already_published` | `(already_published,)` |

The classification must follow from the retained effect, whose owning turn and
every attempt revision must match the supplied turn. Neither `readback` nor
`reconciled_observation` may accompany these dispositions.

For `reconcile_readback`, the original effect must have an unknown latest attempt.
Both readback and reconciled observation are required. Readback must match the
owning turn, effect and latest attempt, including its optional revision and
sequence constraints. The proposed observation must retain exactly the readback's
attempt ID, outcome, evidence and readback ID (as `observation_id`). JSON scalar
types in that evidence must also match; a boolean cannot replace a number.
The classification is `observed_success` or `observed_failure` according to that
readback, and the complete ordered actions are `record_readback` followed by
`publish_success` or `publish_failure`, respectively. Empty, extra or reordered
actions are rejected.

The retained proposal, attempts and original observations remain unchanged.
Reconciliation proposes an appended observation; it never rewrites the original
effect snapshot. After rejected construction, the caller can deliberately invoke
`plan_recovery` on the unchanged inputs to obtain the safe disposition.

The caller remains responsible for evidence authenticity and sufficiency; scalar
admission does not establish either. The store owns durable I/O, transactions,
effect admission, any external readback and durable observation/publication.
This module does not provide exactly-once effects, remote idempotency, a policy
for judging readback evidence, retries, a database schema, or an authenticated
external system adapter. In particular, `dispatch` is only an instruction for a
proposal with no recorded attempt; the store must durably record a new attempt
before crossing the effect boundary.

## Verification

From the repository root, run the recovery, store and session behavior checks.
Set `PYTHONPATH` for the crash-test subprocesses as well as pytest itself:

```powershell
$env:PYTHONPATH = "src"
.venv/Scripts/python -m pytest tests/test_recovery.py tests/test_store.py tests/test_session.py -q -o pythonpath=src
```

On POSIX, use `.venv/bin/python` in place of `.venv/Scripts/python`.

The recovery tests cover proposal dispatch, crash windows before acknowledgement and after
observation/publication, caller-provided success/failure readback, stale evidence,
contradictory histories, JSON validation and preservation of original records.
They also reject co-present field aliases at the public classification/planning
boundaries and check canonical-only and alias-only recovery actions.
Scalar admission tests cover identities, nested payloads, extension fields and
typed evidence modified after construction. They inspect formatted exception
chains for private markers, independently encode plans as strict UTF-8 JSON and
check that source and returned mappings remain detached.
Structural admission tests exercise exact depth/node boundaries, guarded mapping
and list traversal, cycles, repeated acyclic subtrees and mutable typed evidence.
They also check rejection preserves original snapshots and the unknown-effect
fence, followed by deliberate success/failure reconciliation with valid evidence.
They are pure boundary tests; they do not establish a store transaction or a real
external system's readback semantics.
Direct-construction and dataclass-replacement tests independently specify complete
valid mappings, reject dispositions that contradict retained evidence, and check
readback/observation identities, exact evidence and action order. They inspect
formatted diagnostics and captured output for fake private markers and preserve
the unknown-attempt fence after rejection.
Export tests mutate retained proposal, attempt, observation and readback evidence
after construction. They check all plan export aliases reject contradictions
and invalid JSON structure without changing the plan, its actions, earlier
exports or original unknown attempt, while identical valid edits on both sides
remain exportable as a detached mapping.
