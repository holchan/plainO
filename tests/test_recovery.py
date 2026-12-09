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
