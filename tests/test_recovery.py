from copy import deepcopy

import pytest

from plaino.recovery import (
    EffectClassification,
    RecoveryAction,
    RecoveryDecision,
    classify_effect,
    plan_recovery,
)


def turn(revision="turn-r4"):
    return {"turn_id": "turn-17", "revision": revision}


def proposal(*, attempt=None, observation=None, published=None, revision="turn-r4"):
    attempts = [] if attempt is None else [attempt]
    observations = [] if observation is None else [observation]
    return {
        "effect_id": "effect-write-8",
        "turn_id": "turn-17",
        "proposal": {"operation": "write", "target": "report.txt", "value": "ready"},
        "attempts": attempts,
        "observations": observations,
        "published": published,
    }


ATTEMPT = {
    "attempt_id": "attempt-1",
    "sequence": 1,
    "revision": "turn-r4",
    "request": {"target": "report.txt", "value": "ready"},
}


def observation(outcome="success"):
    return {
        "observation_id": "obs-1",
        "attempt_id": "attempt-1",
        "outcome": outcome,
        "evidence": {"target_value": "ready"} if outcome == "success" else {"target_value": "old"},
    }


def test_crash_after_proposal_allows_initial_dispatch():
    plan = plan_recovery(turn(), proposal())

    assert plan.classification is EffectClassification.PROPOSED_ONLY
    assert plan.decision is RecoveryDecision.DISPATCH_PROPOSAL
    assert plan.actions == (RecoveryAction.DISPATCH,)
    assert plan.to_mapping()["effect"]["attempts"] == []


def test_crash_after_attempt_before_acknowledgement_requires_readback_and_never_dispatches():
    original = proposal(attempt=ATTEMPT)
    before = deepcopy(original)

    plan = plan_recovery(turn(), original)

    assert plan.classification is EffectClassification.ATTEMPTED_OUTCOME_UNKNOWN
    assert plan.decision is RecoveryDecision.AWAIT_READBACK
    assert plan.actions == (RecoveryAction.AWAIT_READBACK,)
    assert RecoveryAction.DISPATCH not in plan.actions
    assert original == before
    assert plan.to_mapping()["effect"]["attempts"] == [ATTEMPT]


@pytest.mark.parametrize(
    "outcome,expected_state,expected_action",
    [
        ("success", EffectClassification.OBSERVED_SUCCESS, RecoveryAction.PUBLISH_SUCCESS),
        ("failure", EffectClassification.OBSERVED_FAILURE, RecoveryAction.PUBLISH_FAILURE),
    ],
)
def test_crash_after_observation_publishes_recorded_fact(outcome, expected_state, expected_action):
    plan = plan_recovery(turn(), proposal(attempt=ATTEMPT, observation=observation(outcome)))

    assert plan.classification is expected_state
    assert plan.decision is RecoveryDecision.PUBLISH_OBSERVED
    assert plan.actions == (expected_action,)


def test_crash_after_publication_does_not_publish_twice():
    record = proposal(
        attempt=ATTEMPT,
        observation=observation("success"),
        published={"attempt_id": "attempt-1", "observation_id": "obs-1", "outcome": "success"},
    )

    plan = plan_recovery(turn(), record)

    assert plan.classification is EffectClassification.PUBLISHED
    assert plan.decision is RecoveryDecision.ALREADY_PUBLISHED
    assert plan.actions == (RecoveryAction.ALREADY_PUBLISHED,)


def test_caller_readback_reconciles_exact_ambiguous_attempt_without_erasing_original():
    original = proposal(attempt=ATTEMPT)
    readback = {
        "effect_id": "effect-write-8",
        "turn_id": "turn-17",
        "turn_revision": "turn-r4",
        "attempt_id": "attempt-1",
        "attempt_sequence": 1,
        "readback_id": "remote-check-22",
        "outcome": "success",
        "evidence": {"target": "report.txt", "observed_contents": "ready"},
    }
    before = deepcopy(original)

    plan = plan_recovery(turn(), original, readback=readback)
    encoded = plan.to_mapping()

    assert plan.classification is EffectClassification.OBSERVED_SUCCESS
    assert plan.decision is RecoveryDecision.RECONCILE_READBACK
    assert plan.actions == (RecoveryAction.RECORD_READBACK, RecoveryAction.PUBLISH_SUCCESS)
    assert encoded["effect"]["attempts"] == [ATTEMPT]
    assert encoded["effect"]["observations"] == []
    assert encoded["reconciled_observation"] == {
        "attempt_id": "attempt-1",
        "outcome": "success",
        "evidence": {"target": "report.txt", "observed_contents": "ready"},
        "observation_id": "remote-check-22",
    }
    assert original == before


def test_caller_readback_can_establish_that_ambiguous_effect_failed():
    plan = plan_recovery(
        turn(), proposal(attempt=ATTEMPT),
        readback={
            "effect_id": "effect-write-8", "turn_id": "turn-17", "attempt_id": "attempt-1",
            "outcome": "failure", "evidence": {"target_exists": False},
        },
    )

    assert plan.classification is EffectClassification.OBSERVED_FAILURE
    assert plan.actions == (RecoveryAction.RECORD_READBACK, RecoveryAction.PUBLISH_FAILURE)


def test_readback_is_required_and_never_synthesized_from_an_empty_response():
    with pytest.raises(ValueError, match="readback evidence"):
        plan_recovery(
            turn(), proposal(attempt=ATTEMPT),
            readback={
                "effect_id": "effect-write-8", "turn_id": "turn-17", "attempt_id": "attempt-1",
                "outcome": "success", "evidence": {},
            },
        )
    assert plan_recovery(turn(), proposal(attempt=ATTEMPT)).actions == (RecoveryAction.AWAIT_READBACK,)


@pytest.mark.parametrize(
    "readback,match",
    [
        ({"effect_id": "other", "turn_id": "turn-17", "attempt_id": "attempt-1", "outcome": "success", "evidence": {"found": True}}, "different effect"),
        ({"effect_id": "effect-write-8", "turn_id": "other", "attempt_id": "attempt-1", "outcome": "success", "evidence": {"found": True}}, "different turn"),
        ({"effect_id": "effect-write-8", "turn_id": "turn-17", "attempt_id": "old-attempt", "outcome": "success", "evidence": {"found": True}}, "stale"),
        ({"effect_id": "effect-write-8", "turn_id": "turn-17", "turn_revision": "turn-r3", "attempt_id": "attempt-1", "outcome": "success", "evidence": {"found": True}}, "revision is stale"),
        ({"effect_id": "effect-write-8", "turn_id": "turn-17", "attempt_id": "attempt-1", "attempt_sequence": 2, "outcome": "success", "evidence": {"found": True}}, "sequence is stale"),
    ],
)
def test_stale_or_mismatched_readback_is_rejected(readback, match):
    with pytest.raises(ValueError, match=match):
        plan_recovery(turn(), proposal(attempt=ATTEMPT), readback=readback)


def test_readback_cannot_override_an_existing_observation_or_publication():
    with pytest.raises(ValueError, match="not ambiguous"):
        plan_recovery(
            turn(), proposal(attempt=ATTEMPT, observation=observation()),
            readback={
                "effect_id": "effect-write-8", "turn_id": "turn-17", "attempt_id": "attempt-1",
                "outcome": "failure", "evidence": {"found": False},
            },
        )


def test_contradictory_history_is_rejected_instead_of_retried():
    with pytest.raises(ValueError, match="after an unobserved attempt"):
        classify_effect(turn(), {
            **proposal(attempt=ATTEMPT),
            "attempts": [ATTEMPT, {**ATTEMPT, "attempt_id": "attempt-2", "sequence": 2}],
        })

    with pytest.raises(ValueError, match="match its observed outcome"):
        classify_effect(turn(), proposal(
            attempt=ATTEMPT,
            observation=observation("failure"),
            published={"attempt_id": "attempt-1", "outcome": "success"},
        ))

    with pytest.raises(ValueError, match="different observation"):
        classify_effect(turn(), proposal(
            attempt=ATTEMPT,
            observation=observation("success"),
            published={"attempt_id": "attempt-1", "outcome": "success", "observation_id": "stale-observation"},
        ))


def test_stale_turn_snapshot_and_non_json_values_are_rejected():
    with pytest.raises(ValueError, match="revision is stale"):
        plan_recovery(turn("turn-r5"), proposal(attempt=ATTEMPT))

    with pytest.raises(TypeError, match="JSON-compatible"):
        plan_recovery(turn(), proposal() | {"proposal": {"target": object()}})


def test_pure_records_copy_mutable_caller_evidence():
    original = {"evidence": {"exists": True}}
    plan = plan_recovery(
        turn(), proposal(attempt=ATTEMPT),
        readback={
            "effect_id": "effect-write-8", "turn_id": "turn-17", "attempt_id": "attempt-1",
            "outcome": "success", "evidence": original["evidence"],
        },
    )
    original["evidence"]["exists"] = False

    assert plan.reconciled_observation.evidence == {"exists": True}


def recovery_snapshot(record_kind):
    """Provide a valid snapshot at the boundary containing the selected record."""
    effect = proposal()
    inputs = {"turn": turn(), "effect": effect}
    if record_kind == "turn":
        return inputs, inputs["turn"]
    if record_kind == "effect":
        return inputs, effect
    effect["attempts"] = [deepcopy(ATTEMPT)]
    if record_kind == "attempt":
        return inputs, effect["attempts"][0]
    if record_kind == "readback":
        inputs["readback"] = {
            "effect_id": "effect-write-8", "turn_id": "turn-17", "attempt_id": "attempt-1",
            "outcome": "success", "evidence": {"target_value": "ready"},
            "turn_revision": "turn-r4", "attempt_sequence": 1, "readback_id": "check-1",
        }
        return inputs, inputs["readback"]
    effect["observations"] = [observation()]
    if record_kind == "observation":
        return inputs, effect["observations"][0]
    assert record_kind == "publication"
    effect["published"] = {
        "attempt_id": "attempt-1", "outcome": "success",
        "publication_id": "publication-1", "observation_id": "obs-1",
    }
    return inputs, effect["published"]


# Each supported alias is exercised at its public classification/planning boundary.
# Alternate values deliberately include foreign identities and stale revisions/sequences.
RECORD_ALIASES = [
    ("turn", "turn_id", "id", "foreign-private-identity"),
    ("turn", "revision", "turn_revision", "stale-private-revision"),
    ("effect", "effect_id", "id", "foreign-private-identity"),
    ("effect", "turn_id", "turn", "foreign-private-identity"),
    ("effect", "proposal", "operation", {"private_request": "alternate"}),
    ("effect", "attempts", "original_attempts", [ATTEMPT]),
    ("effect", "observations", "original_observations", [observation()]),
    ("attempt", "attempt_id", "id", "foreign-private-identity"),
    ("attempt", "sequence", "attempt_sequence", 2),
    ("attempt", "revision", "turn_revision", "stale-private-revision"),
    ("attempt", "request", "payload", {"private_request": "alternate"}),
    ("observation", "attempt_id", "attempt", "foreign-private-identity"),
    ("observation", "outcome", "status", "failure"),
    ("observation", "evidence", "details", {"private_evidence": "alternate"}),
    ("observation", "observation_id", "id", "foreign-private-identity"),
    ("publication", "attempt_id", "attempt", "foreign-private-identity"),
    ("publication", "outcome", "status", "failure"),
    ("publication", "publication_id", "id", "foreign-private-identity"),
]
READBACK_ALIASES = [
    ("readback", "effect_id", "effect", "foreign-private-identity"),
    ("readback", "turn_id", "turn", "foreign-private-identity"),
    ("readback", "attempt_id", "attempt", "foreign-private-identity"),
    ("readback", "outcome", "status", "failure"),
    ("readback", "evidence", "details", {"private_evidence": "alternate"}),
    ("readback", "turn_revision", "revision", "stale-private-revision"),
    ("readback", "attempt_sequence", "sequence", 2),
    ("readback", "readback_id", "id", "foreign-private-identity"),
]


@pytest.mark.parametrize("operation", [classify_effect, plan_recovery])
@pytest.mark.parametrize("equal_values", [False, True], ids=["conflicting", "equal"])
@pytest.mark.parametrize("record_kind,canonical,alias,alternate", RECORD_ALIASES)
def test_public_recovery_rejects_record_alias_collisions(
    operation, equal_values, record_kind, canonical, alias, alternate,
):
    inputs, record = recovery_snapshot(record_kind)
    record[alias] = deepcopy(record[canonical] if equal_values else alternate)
    before = deepcopy(inputs)

    with pytest.raises(ValueError) as error:
        operation(**inputs)

    # Only field names may appear, never identity values, requests or evidence.
    assert str(error.value) == f"ambiguous recovery fields: '{canonical}', '{alias}'"
    assert inputs == before


@pytest.mark.parametrize("equal_values", [False, True], ids=["conflicting", "equal"])
@pytest.mark.parametrize("record_kind,canonical,alias,alternate", READBACK_ALIASES)
def test_planner_rejects_readback_alias_collisions(
    equal_values, record_kind, canonical, alias, alternate,
):
    inputs, record = recovery_snapshot(record_kind)
    record[alias] = deepcopy(record[canonical] if equal_values else alternate)
    before = deepcopy(inputs)

    with pytest.raises(ValueError) as error:
        plan_recovery(**inputs)

    assert str(error.value) == f"ambiguous recovery fields: '{canonical}', '{alias}'"
    assert inputs == before


@pytest.mark.parametrize("operation", [classify_effect, plan_recovery])
@pytest.mark.parametrize("canonical_populated", [False, True])
@pytest.mark.parametrize("history,alias", [
    ("attempts", "original_attempts"), ("observations", "original_observations"),
])
def test_ambiguous_histories_cannot_hide_attempts_or_observations(
    operation, canonical_populated, history, alias,
):
    original = proposal(attempt=deepcopy(ATTEMPT))
    populated = [deepcopy(ATTEMPT)] if history == "attempts" else [observation()]
    original[history] = populated if canonical_populated else []
    original[alias] = [] if canonical_populated else populated
    before = deepcopy(original)

    with pytest.raises(ValueError) as error:
        operation(turn(), original)

    assert str(error.value) == f"ambiguous recovery fields: '{history}', '{alias}'"
    assert original == before


@pytest.mark.parametrize("operation", [classify_effect, plan_recovery])
def test_alias_collision_rejection_does_not_use_python_value_equality(operation):
    # False == 0 in Python, and both were accepted as an absent optional ID.
    original = proposal(attempt=deepcopy(ATTEMPT), observation=observation())
    original["observations"][0].update(observation_id=False, id=0)
    before = deepcopy(original)

    with pytest.raises(ValueError, match="'observation_id', 'id'"):
        operation(turn(), original)

    assert original == before


@pytest.mark.parametrize("operation", [classify_effect, plan_recovery])
@pytest.mark.parametrize("canonical_outcome,alias_outcome", [
    ("success", "failure"), ("failure", "success"),
])
def test_conflicting_observation_histories_cannot_select_a_publication(
    operation, canonical_outcome, alias_outcome,
):
    original = proposal(attempt=deepcopy(ATTEMPT), observation=observation(canonical_outcome))
    original["original_observations"] = [observation(alias_outcome)]
    before = deepcopy(original)

    with pytest.raises(ValueError, match="'observations', 'original_observations'"):
        operation(turn(), original)

    assert original == before


def use_aliases(inputs):
    effect = inputs["effect"]
    records = {"turn": inputs["turn"], "effect": effect}
    if effect.get("attempts"):
        records["attempt"] = effect["attempts"][0]
    if effect.get("observations"):
        records["observation"] = effect["observations"][0]
    if effect.get("published") is not None:
        records["publication"] = effect["published"]
    if "readback" in inputs:
        records["readback"] = inputs["readback"]
    for record_kind, canonical, alias, _ in RECORD_ALIASES + READBACK_ALIASES:
        if record_kind in records and canonical in records[record_kind]:
            record = records[record_kind]
            record[alias] = record.pop(canonical)


@pytest.mark.parametrize("alias_only", [False, True], ids=["canonical", "alias"])
@pytest.mark.parametrize("scenario,outcome,expected_classification,expected_actions", [
    ("proposal", None, "proposed_only", ["dispatch"]),
    ("unknown", None, "attempted_outcome_unknown", ["await_readback"]),
    ("readback", "success", "observed_success", ["record_readback", "publish_success"]),
    ("readback", "failure", "observed_failure", ["record_readback", "publish_failure"]),
    ("observed", "success", "observed_success", ["publish_success"]),
    ("observed", "failure", "observed_failure", ["publish_failure"]),
    ("published", "success", "published", ["already_published"]),
    ("published", "failure", "published", ["already_published"]),
])
def test_single_spelling_records_preserve_expected_recovery_behavior(
    alias_only, scenario, outcome, expected_classification, expected_actions,
):
    kind = {
        "proposal": "effect", "unknown": "attempt", "readback": "readback",
        "observed": "observation", "published": "publication",
    }[scenario]
    inputs, _ = recovery_snapshot(kind)
    effect = inputs["effect"]
    for observed in effect["observations"]:
        observed.update(observation(outcome))
    if effect["published"] is not None:
        effect["published"]["outcome"] = outcome
    if "readback" in inputs:
        inputs["readback"]["outcome"] = outcome

    if alias_only:
        use_aliases(inputs)

    before = deepcopy(inputs)
    if scenario != "readback":
        assert classify_effect(**inputs).value == expected_classification
    encoded = plan_recovery(**inputs).to_mapping()
    assert encoded["classification"] == expected_classification
    assert encoded["actions"] == expected_actions
    assert inputs == before


@pytest.mark.parametrize("alias_only", [False, True], ids=["canonical", "alias"])
def test_single_spelling_records_keep_omitted_field_defaults(alias_only):
    inputs = {
        "turn": {"turn_id": "turn-17"},
        "effect": {"effect_id": "effect-write-8", "turn_id": "turn-17"},
    }
    if alias_only:
        use_aliases(inputs)
    encoded = plan_recovery(**inputs).to_mapping()
    assert encoded["turn"] == {"turn_id": "turn-17", "revision": "0"}
    assert encoded["effect"] == {
        "effect_id": "effect-write-8", "turn_id": "turn-17", "proposal": {},
        "attempts": [], "observations": [], "published": None,
    }
    assert encoded["actions"] == ["dispatch"]

    inputs = {
        "turn": {"turn_id": "turn-17"},
        "effect": {
            "effect_id": "effect-write-8", "turn_id": "turn-17",
            "attempts": [{"attempt_id": "attempt-1"}],
            "observations": [{"attempt_id": "attempt-1", "outcome": "success"}],
            "published": {"attempt_id": "attempt-1", "outcome": "success"},
        },
    }
    if alias_only:
        use_aliases(inputs)
    encoded = plan_recovery(**inputs).to_mapping()
    assert encoded["effect"]["attempts"] == [
        {"attempt_id": "attempt-1", "sequence": 1, "revision": "0", "request": {}},
    ]
    assert encoded["effect"]["observations"] == [
        {"attempt_id": "attempt-1", "outcome": "success", "evidence": {}},
    ]
    assert encoded["effect"]["published"] == {"attempt_id": "attempt-1", "outcome": "success"}
    assert encoded["actions"] == ["already_published"]

    inputs = {
        "turn": {"turn_id": "turn-17"},
        "effect": {
            "effect_id": "effect-write-8", "turn_id": "turn-17",
            "attempts": [{"attempt_id": "attempt-1"}],
        },
        "readback": {
            "effect_id": "effect-write-8", "turn_id": "turn-17", "attempt_id": "attempt-1",
            "outcome": "success", "evidence": {"found": True},
        },
    }
    if alias_only:
        use_aliases(inputs)
    encoded = plan_recovery(**inputs).to_mapping()
    assert encoded["readback"] == {
        "effect_id": "effect-write-8", "turn_id": "turn-17", "attempt_id": "attempt-1",
        "outcome": "success", "evidence": {"found": True},
    }
    assert encoded["actions"] == ["record_readback", "publish_success"]
