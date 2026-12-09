# Effect recovery plans

`plaino.recovery` classifies a caller-owned snapshot of one turn and one proposed
effect. It is pure: it does not open a store, contact an external service, perform
a readback, dispatch an effect, or publish an outcome. A store can serialize
`RecoveryPlan.to_mapping()` into its own recovery record and perform the returned
actions at its durability boundary.

## Records and states

Use `TurnRecord` for the turn ID and current revision, and `EffectRecord` for the
effect ID, owning turn, original proposal, attempts, observations and optional
published outcome. The `from_mapping` constructors accept JSON-compatible mappings
and copy their data. `to_mapping()` returns a JSON-compatible copy suitable for
storage. Retain and append original attempts and observations rather than replacing
them during recovery.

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
revisions, and mismatched or stale readback. JSON boundary values must have string
mapping keys and contain only finite numbers and ordinary JSON values.

The store owns durable I/O, transactions, admission and any external readback.
This module does not provide exactly-once effects, remote idempotency, a policy
for judging readback evidence, retries, a database schema, or an authenticated
external system adapter. In particular, `dispatch` is only an instruction for a
proposal with no recorded attempt; the store must durably record a new attempt
before crossing the effect boundary.

## Verification

From the repository root, run the focused recovery behavior checks:

```powershell
$env:PYTHONPATH = "src"
.venv/Scripts/python -m pytest tests/test_recovery.py -q
```

On POSIX, use `.venv/bin/python` in place of `.venv/Scripts/python`.

The tests cover proposal dispatch, crash windows before acknowledgement and after
observation/publication, caller-provided success/failure readback, stale evidence,
contradictory histories, JSON validation and preservation of original records.
They are pure boundary tests; they do not establish a store transaction or a real
external system's readback semantics.
