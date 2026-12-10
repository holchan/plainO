from collections import UserDict
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import replace
import json
import pickle
import traceback

import pytest

from plaino.recovery import (
    EffectAttempt,
    EffectClassification,
    EffectObservation,
    EffectRecord,
    PublishedOutcome,
    ReadbackEvidence,
    RecoveryAction,
    RecoveryDecision,
    RecoveryPlan,
    TurnRecord,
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


RECORD_TYPES = {
    "turn": TurnRecord, "effect": EffectRecord, "attempt": EffectAttempt,
    "observation": EffectObservation, "publication": PublishedOutcome,
    "readback": ReadbackEvidence,
}
IDENTITY_FIELDS = [
    ("turn", "turn_id"), ("turn", "revision"),
    ("effect", "effect_id"), ("effect", "turn_id"),
    ("attempt", "attempt_id"), ("attempt", "revision"),
    ("observation", "attempt_id"), ("observation", "observation_id"),
    ("publication", "attempt_id"), ("publication", "publication_id"),
    ("publication", "observation_id"),
    ("readback", "effect_id"), ("readback", "turn_id"), ("readback", "attempt_id"),
    ("readback", "turn_revision"), ("readback", "readback_id"),
]
DIAGNOSTIC_BOUNDARIES = {
    "turn", "effect", "attempt", "observation", "published", "readback",
    "proposal", "attempt request", "observation evidence", "readback evidence",
    "turn_id", "revision", "effect_id", "effect turn_id", "attempt_id",
    "attempt revision", "observation attempt_id", "observation_id",
    "published attempt_id", "publication_id", "readback effect_id",
    "readback turn_id", "readback attempt_id", "readback turn_revision", "readback_id",
}


def admit_record(kind, record, *, constructor):
    record_type = RECORD_TYPES[kind]
    if not constructor:
        if kind == "attempt":
            return record_type.from_mapping(record, default_sequence=1)
        return record_type.from_mapping(record)
    if kind == "effect":
        record = {
            **record,
            "attempts": tuple(EffectAttempt(**item) for item in record["attempts"]),
            "observations": tuple(EffectObservation(**item) for item in record["observations"]),
            "published": PublishedOutcome(**record["published"]) if record["published"] else None,
        }
    return record_type(**record)


def assert_private_rejection(operation, source):
    before = deepcopy(source)
    with pytest.raises((TypeError, ValueError)) as error:
        operation()
    diagnostic = "".join(traceback.format_exception(error.value))
    # Check the whole displayed chain, including any UnicodeEncodeError cause.
    for marker in ("private-key", "private-value", "private-identity", "78173"):
        assert marker not in diagnostic
    assert str(error.value) in {
        boundary + reason
        for boundary in DIAGNOSTIC_BOUNDARIES
        for reason in (
            " must be JSON-compatible", " mapping keys must be strings",
            " must contain finite JSON numbers", " must contain only Unicode scalar values",
        )
    }
    assert source == before
    return str(error.value)


@pytest.mark.parametrize("constructor", [False, True], ids=["from-mapping", "constructor"])
@pytest.mark.parametrize("kind,field", IDENTITY_FIELDS)
@pytest.mark.parametrize("surrogate", ["\ud800", "\udfff"], ids=["high", "low"])
def test_record_admission_rejects_surrogate_identities(constructor, kind, field, surrogate):
    inputs, record = recovery_snapshot(kind)
    record[field] = "private-identity" + surrogate
    assert_private_rejection(lambda: admit_record(kind, record, constructor=constructor), record)
    assert_private_rejection(lambda: plan_recovery(**inputs), inputs)
    if kind != "readback":
        assert_private_rejection(lambda: classify_effect(**inputs), inputs)


INVALID_PAYLOADS = [
    pytest.param(("private-value",), id="unsupported-type"),
    pytest.param(float("nan"), id="nan"),
    pytest.param(float("inf"), id="positive-infinity"),
    pytest.param(float("-inf"), id="negative-infinity"),
    pytest.param({78173: "private-value"}, id="nonstring-key"),
    pytest.param("private-value\ud800", id="high-surrogate-value"),
    pytest.param("private-value\udfff", id="low-surrogate-value"),
    pytest.param({"private-key\ud800": "private-value"}, id="high-surrogate-key"),
    pytest.param({"private-key\udfff": "private-value"}, id="low-surrogate-key"),
]
PAYLOAD_FIELDS = [
    ("effect", "proposal"), ("attempt", "request"),
    ("observation", "evidence"), ("readback", "evidence"),
]


def private_payload(invalid):
    return {"private-key-outer": [{"private-key-inner": invalid}], "label": "private-value"}


@pytest.mark.parametrize("constructor", [False, True], ids=["from-mapping", "constructor"])
@pytest.mark.parametrize("kind,field", PAYLOAD_FIELDS)
@pytest.mark.parametrize("invalid", INVALID_PAYLOADS)
def test_record_payload_admission_keeps_diagnostics_private(constructor, kind, field, invalid):
    _, record = recovery_snapshot(kind)
    record[field] = private_payload(invalid)
    assert_private_rejection(lambda: admit_record(kind, record, constructor=constructor), record)


@pytest.mark.parametrize("kind", RECORD_TYPES)
@pytest.mark.parametrize("invalid", INVALID_PAYLOADS)
def test_uninterpreted_extensions_are_validated_without_disclosing_keys(kind, invalid):
    inputs, record = recovery_snapshot(kind)
    record["private-key-extension"] = private_payload(invalid)
    assert_private_rejection(lambda: admit_record(kind, record, constructor=False), inputs)
    assert_private_rejection(lambda: plan_recovery(**inputs), inputs)
    if kind != "readback":
        assert_private_rejection(lambda: classify_effect(**inputs), inputs)


@pytest.mark.parametrize("kind,field", PAYLOAD_FIELDS)
@pytest.mark.parametrize("invalid", INVALID_PAYLOADS)
@pytest.mark.parametrize("typed", [False, True], ids=["mapping", "mutated-typed"])
def test_public_planning_rechecks_every_evidence_boundary(kind, field, invalid, typed):
    inputs, record = recovery_snapshot(kind)
    if typed:
        inputs = {
            "turn": TurnRecord.from_mapping(inputs["turn"]),
            "effect": EffectRecord.from_mapping(inputs["effect"]),
            **({"readback": ReadbackEvidence.from_mapping(inputs["readback"])}
               if "readback" in inputs else {}),
        }
        record = {
            "effect": inputs["effect"],
            "attempt": inputs["effect"].attempts[0] if inputs["effect"].attempts else None,
            "observation": inputs["effect"].observations[0] if inputs["effect"].observations else None,
            "readback": inputs.get("readback"),
        }[kind]
        payload = getattr(record, field)
    else:
        payload = record[field]
    payload["private-key-extension"] = private_payload(invalid)

    # A typed record's frozen attributes do not freeze its caller-visible dicts.
    # Invalid evidence cannot yield a classification, dispatch or publication plan.
    assert_private_rejection(lambda: plan_recovery(**inputs), inputs)
    if kind != "readback":
        assert_private_rejection(lambda: classify_effect(**inputs), inputs)


@pytest.mark.parametrize("kind,field", [("attempt", "request"), ("observation", "evidence")])
def test_effect_constructor_rechecks_mutated_typed_children(kind, field):
    inputs, _ = recovery_snapshot(kind)
    effect = EffectRecord.from_mapping(inputs["effect"])
    child = effect.attempts[0] if kind == "attempt" else effect.observations[0]
    getattr(child, field)["private-key-extension"] = {"private-key": "private-value\ud800"}
    assert_private_rejection(lambda: replace(effect), effect)


@pytest.mark.parametrize("boundary", ["effect", "readback", "reconciled_observation"])
@pytest.mark.parametrize("contradictory", [False, True])
def test_plan_constructor_rechecks_mutated_nested_evidence(boundary, contradictory):
    inputs, _ = recovery_snapshot("readback")
    plan = plan_recovery(**inputs)
    record = getattr(plan, boundary)
    payload = record.proposal if boundary == "effect" else record.evidence
    payload["private-key"] = "private-value\udfff"
    changes = {"classification": EffectClassification.PROPOSED_ONLY} if contradictory else {}
    assert_private_rejection(lambda: replace(plan, **changes), plan)


VALID_PAYLOAD = {
    "\U0001f680e\u0301": [None, True, False, 0, -17, 2.5, "", "\U0001f680", "e\u0301", r"\ud800"],
    "nested": UserDict({"empty": UserDict(), "items": []}),
}


@pytest.mark.parametrize("constructor", [False, True], ids=["from-mapping", "constructor"])
@pytest.mark.parametrize("kind,field", IDENTITY_FIELDS)
def test_scalar_identity_text_is_preserved_exactly(constructor, kind, field):
    _, record = recovery_snapshot(kind)
    record[field] = "\U0001f680e\u0301" + r"\ud800"
    admitted = admit_record(kind, record, constructor=constructor)
    assert admitted.to_mapping()[field] == record[field]


@pytest.mark.parametrize("alias_only", [False, True], ids=["canonical", "alias"])
@pytest.mark.parametrize("typed", [False, True], ids=["mapping", "typed"])
@pytest.mark.parametrize("admission", ["planner", "constructor", "replace"])
@pytest.mark.parametrize("kind,outcome,classification,decision,actions", [
    ("effect", None, "proposed_only", "dispatch_proposal", ["dispatch"]),
    ("attempt", None, "attempted_outcome_unknown", "await_readback", ["await_readback"]),
    ("observation", "success", "observed_success", "publish_observed", ["publish_success"]),
    ("observation", "failure", "observed_failure", "publish_observed", ["publish_failure"]),
    ("readback", "success", "observed_success", "reconcile_readback", ["record_readback", "publish_success"]),
    ("readback", "failure", "observed_failure", "reconcile_readback", ["record_readback", "publish_failure"]),
    ("publication", "success", "published", "already_published", ["already_published"]),
])
def test_admitted_plans_are_strict_utf8_json_and_detached(
    alias_only, typed, admission, kind, outcome, classification, decision, actions,
):
    inputs, _ = recovery_snapshot(kind)
    effect = inputs["effect"]
    effect["proposal"] = UserDict(deepcopy(VALID_PAYLOAD))
    for attempt in effect["attempts"]:
        attempt["request"] = UserDict(deepcopy(VALID_PAYLOAD))
    for observed in effect["observations"]:
        observed.update(outcome=outcome, evidence=UserDict(deepcopy(VALID_PAYLOAD)))
    if effect["published"]:
        effect["published"]["outcome"] = outcome
    if "readback" in inputs:
        inputs["readback"].update(outcome=outcome, evidence=UserDict(deepcopy(VALID_PAYLOAD)))
    records = [inputs["turn"], effect, *effect["attempts"], *effect["observations"]]
    records += [effect["published"]] if effect["published"] else []
    records += [inputs["readback"]] if "readback" in inputs else []
    for record in records:
        for field in {name for _, name in IDENTITY_FIELDS}:
            if field in record:
                record[field] += "\U0001f680e\u0301" + r"\ud800"
    if alias_only:
        use_aliases(inputs)
    inputs = {name: UserDict(record) for name, record in inputs.items()}
    if typed:
        inputs = {
            name: {"turn": TurnRecord, "effect": EffectRecord, "readback": ReadbackEvidence}[name].from_mapping(record)
            for name, record in inputs.items()
        }
    before = deepcopy(inputs)

    if admission == "planner":
        plan = plan_recovery(**inputs)
    else:
        records = inputs if typed else {
            name: {"turn": TurnRecord, "effect": EffectRecord, "readback": ReadbackEvidence}[name].from_mapping(record)
            for name, record in inputs.items()
        }
        readback = records.get("readback")
        reconciled = (EffectObservation(readback.attempt_id, readback.outcome, readback.evidence, readback.readback_id)
                      if readback is not None else None)
        plan = RecoveryPlan(
            **records, classification=EffectClassification(classification), decision=RecoveryDecision(decision),
            actions=tuple(RecoveryAction(action) for action in actions), reconciled_observation=reconciled,
        )
        if admission == "replace":
            plan = replace(plan)
    encoded = plan.to_mapping()
    assert encoded["classification"] == classification
    assert encoded["decision"] == decision
    assert encoded["actions"] == actions
    assert encoded["effect"]["proposal"] == VALID_PAYLOAD
    for attempt in encoded["effect"]["attempts"]:
        assert attempt["request"] == VALID_PAYLOAD
    for observed in encoded["effect"]["observations"]:
        assert observed["evidence"] == VALID_PAYLOAD
    if kind == "readback":
        assert encoded["effect"]["observations"] == []
        assert encoded["readback"]["evidence"] == VALID_PAYLOAD
        assert encoded["reconciled_observation"]["evidence"] == VALID_PAYLOAD
    wire = json.dumps(encoded, ensure_ascii=False, allow_nan=False).encode("utf-8", errors="strict")
    assert json.loads(wire) == encoded
    assert inputs == before

    # Every returned mapping is independent, and typed inputs must not become
    # the plan's owner merely because they already passed a constructor once.
    expected = deepcopy(encoded)
    for snapshot in (encoded, plan.to_mapping()):
        snapshot["effect"]["proposal"]["nested"]["items"].append("changed")
        for attempt in snapshot["effect"]["attempts"]:
            attempt["request"]["nested"]["items"].append("changed")
        for observed in snapshot["effect"]["observations"]:
            observed["evidence"]["nested"]["items"].append("changed")
        if snapshot["readback"]:
            snapshot["readback"]["evidence"]["nested"]["items"].append("changed")
            snapshot["reconciled_observation"]["evidence"]["nested"]["items"].append("changed")
    assert plan.to_mapping() == expected
    assert inputs == before
    if typed:
        source_effect = inputs["effect"]
        source_payloads = [source_effect.proposal]
        source_payloads += [item.request for item in source_effect.attempts]
        source_payloads += [item.evidence for item in source_effect.observations]
        source_payloads += [inputs["readback"].evidence] if "readback" in inputs else []
    else:
        source_effect = inputs["effect"]
        source_payloads = [source_effect["operation" if alias_only else "proposal"]]
        source_payloads += [item["payload" if alias_only else "request"]
                            for item in source_effect["original_attempts" if alias_only else "attempts"]]
        source_payloads += [item["details" if alias_only else "evidence"]
                            for item in source_effect["original_observations" if alias_only else "observations"]]
        source_payloads += [inputs["readback"]["details" if alias_only else "evidence"]] if "readback" in inputs else []
    for payload in source_payloads:
        payload["nested"]["items"].append("source changed")
    assert plan.to_mapping() == expected


def nested_evidence(depth, leaf="private-value"):
    value = leaf
    for _ in range(depth):
        value = {"private-key": value}
    return value


STRUCTURAL_ERRORS = {
    "dict-cycle": "recovery JSON container cycle",
    "list-cycle": "recovery JSON container cycle",
    "mixed-cycle": "recovery JSON container cycle",
    "depth": "recovery JSON depth limit exceeded",
    "nodes": "recovery JSON node limit exceeded",
}


def structural_evidence(case):
    if case == "dict-cycle":
        value = {}
        value["private-key"] = value
        return value
    if case == "list-cycle":
        value = []
        value.append(value)
        return {"private-key": value}
    if case == "mixed-cycle":
        value = {}
        value["private-key"] = [value]
        return value
    if case == "depth":
        return nested_evidence(65)
    # Only 30 distinct lists, but over a billion serialized occurrences.
    value = "private-value"
    for _ in range(30):
        value = [value, value]
    return {"private-key": value}


def assert_structural_rejection(operation, source, case):
    # Pickle's memo records cycles and sharing without expanding the graph or
    # relying on recursive equality of cyclic/compact exponential fixtures.
    before = pickle.dumps(source)
    with pytest.raises(ValueError) as error:
        operation()
    assert str(error.value) == STRUCTURAL_ERRORS[case]
    diagnostic = "".join(traceback.format_exception(error.value))
    assert "private-key" not in diagnostic
    assert "private-value" not in diagnostic
    assert pickle.dumps(source) == before


@pytest.mark.parametrize("constructor", [False, True], ids=["from-mapping", "constructor"])
@pytest.mark.parametrize("kind,field", PAYLOAD_FIELDS)
@pytest.mark.parametrize("case", STRUCTURAL_ERRORS)
def test_record_admission_bounds_recursive_evidence(constructor, kind, field, case):
    _, record = recovery_snapshot(kind)
    record[field] = structural_evidence(case)
    assert_structural_rejection(
        lambda: admit_record(kind, record, constructor=constructor), record, case,
    )


@pytest.mark.parametrize("typed", [False, True], ids=["mapping", "mutated-typed"])
@pytest.mark.parametrize("kind,field", PAYLOAD_FIELDS)
@pytest.mark.parametrize("case", STRUCTURAL_ERRORS)
def test_planning_bounds_recursive_evidence_at_every_boundary(typed, kind, field, case):
    inputs, record = recovery_snapshot(kind)
    if typed:
        inputs = {
            name: {"turn": TurnRecord, "effect": EffectRecord, "readback": ReadbackEvidence}[name].from_mapping(value)
            for name, value in inputs.items()
        }
        effect = inputs["effect"]
        record = {
            "effect": effect,
            "attempt": effect.attempts[0] if effect.attempts else None,
            "observation": effect.observations[0] if effect.observations else None,
            "readback": inputs.get("readback"),
        }[kind]
        getattr(record, field).update(structural_evidence(case))
    else:
        record[field] = structural_evidence(case)
    assert_structural_rejection(lambda: plan_recovery(**inputs), inputs, case)
    if kind != "readback":
        assert_structural_rejection(lambda: classify_effect(**inputs), inputs, case)


@pytest.mark.parametrize("kind", RECORD_TYPES)
@pytest.mark.parametrize("case", STRUCTURAL_ERRORS)
def test_recursive_extensions_cannot_bypass_admission(kind, case):
    inputs, record = recovery_snapshot(kind)
    record["private-key-extension"] = structural_evidence(case)
    assert_structural_rejection(lambda: admit_record(kind, record, constructor=False), inputs, case)
    assert_structural_rejection(lambda: plan_recovery(**inputs), inputs, case)
    if kind != "readback":
        assert_structural_rejection(lambda: classify_effect(**inputs), inputs, case)


@pytest.mark.parametrize("kind,field", [("attempt", "request"), ("observation", "evidence")])
@pytest.mark.parametrize("case", STRUCTURAL_ERRORS)
def test_effect_constructor_bounds_mutated_children(kind, field, case):
    inputs, _ = recovery_snapshot(kind)
    effect = EffectRecord.from_mapping(inputs["effect"])
    child = effect.attempts[0] if kind == "attempt" else effect.observations[0]
    getattr(child, field).update(structural_evidence(case))
    assert_structural_rejection(lambda: replace(effect), effect, case)


@pytest.mark.parametrize("boundary", ["effect", "readback", "reconciled_observation"])
@pytest.mark.parametrize("case", STRUCTURAL_ERRORS)
def test_plan_constructor_bounds_mutated_evidence(boundary, case):
    inputs, _ = recovery_snapshot("readback")
    plan = plan_recovery(**inputs)
    record = getattr(plan, boundary)
    payload = record.proposal if boundary == "effect" else record.evidence
    payload.update(structural_evidence(case))
    assert_structural_rejection(lambda: replace(plan), plan, case)


@pytest.mark.parametrize("leaf", [None, {}, []], ids=["scalar", "mapping", "list"])
def test_depth_64_is_admitted_and_depth_65_is_rejected(leaf):
    evidence = nested_evidence(64, leaf)
    record = EffectObservation("attempt-1", "success", evidence)
    assert record.evidence == evidence
    assert record.evidence is not evidence
    assert_structural_rejection(
        lambda: EffectObservation("attempt-1", "success", nested_evidence(65, leaf)), evidence, "depth",
    )


class GuardedList(list):
    def __init__(self, values, *, sentinel=False):
        super().__init__(values)
        self.visited = 0
        self.sentinel = sentinel

    def __iter__(self):
        for item in super().__iter__():
            self.visited += 1
            yield item
        if self.sentinel:
            raise AssertionError("traversal requested a later list sentinel")


@pytest.mark.parametrize("excess", [False, True], ids=["exact-limit", "first-excess"])
def test_node_budget_counts_root_key_list_and_each_element(excess):
    # Root mapping + key + list = 3; 199997 elements reach exactly 200000.
    items = GuardedList([None] * (199997 + excess), sentinel=excess)
    evidence = {"items": items}
    if excess:
        with pytest.raises(ValueError, match="^recovery JSON node limit exceeded$"):
            EffectObservation("attempt-1", "success", evidence)
    else:
        record = EffectObservation("attempt-1", "success", evidence)
        assert record.evidence == {"items": [None] * 199997}
        assert record.evidence["items"] is not items
    assert items.visited == 199997 + excess
    assert len(items) == 199997 + excess


class GuardedMapping(Mapping):
    def __init__(self, *, excess_at_key):
        self.excess_at_key = excess_at_key
        self.keys_visited = 0
        self.values_visited = 0

    def __len__(self):
        return 100000

    def __iter__(self):
        for key in ["head", *map(str, range(99998)), "excess"]:
            self.keys_visited += 1
            yield key
        raise AssertionError("traversal requested a later mapping sentinel")

    def __getitem__(self, key):
        if key == "excess" and self.excess_at_key:
            raise AssertionError("traversal requested the value after an excess key")
        self.values_visited += 1
        if key == "head":
            return [None] if self.excess_at_key else []
        return None


@pytest.mark.parametrize("excess_at_key", [False, True], ids=["excess-value", "excess-key"])
def test_mapping_keys_and_values_share_the_node_budget(excess_at_key):
    # Head consumes 3 nodes (or 4 with its element); 99998 key/value pairs
    # consume 199996 more. The last pair exceeds at its value (or its key).
    evidence = GuardedMapping(excess_at_key=excess_at_key)
    with pytest.raises(ValueError, match="^recovery JSON node limit exceeded$"):
        EffectObservation("attempt-1", "success", evidence)
    assert evidence.keys_visited == 100000
    assert evidence.values_visited == 100000 - excess_at_key


def test_depth_excess_key_does_not_request_its_value_or_a_later_key():
    evidence = nested_evidence(64, GuardedMapping(excess_at_key=True))
    with pytest.raises(ValueError, match="^recovery JSON depth limit exceeded$"):
        EffectObservation("attempt-1", "success", evidence)
    deepest = evidence
    for _ in range(64):
        deepest = deepest["private-key"]
    assert deepest.keys_visited == 1
    assert deepest.values_visited == 0


def test_depth_excess_list_element_does_not_request_a_later_sentinel():
    items = GuardedList([None], sentinel=True)
    evidence = nested_evidence(64, items)
    with pytest.raises(ValueError, match="^recovery JSON depth limit exceeded$"):
        EffectObservation("attempt-1", "success", evidence)
    assert items.visited == 1
    assert len(items) == 1


@pytest.mark.parametrize("excess", [False, True], ids=["exact-limit", "first-excess"])
def test_from_mapping_counts_the_record_root_and_uninterpreted_extension_nodes(excess):
    # Root, two keys, turn ID and extension list consume five nodes.
    items = GuardedList([None] * (199995 + excess), sentinel=excess)
    source = {"turn_id": "turn-17", "extension": items}
    if excess:
        with pytest.raises(ValueError, match="^recovery JSON node limit exceeded$"):
            TurnRecord.from_mapping(source)
    else:
        assert TurnRecord.from_mapping(source).to_mapping() == {"turn_id": "turn-17", "revision": "0"}
    assert items.visited == 199995 + excess
    assert source["extension"] is items
    assert len(items) == 199995 + excess


def test_from_mapping_depth_includes_the_record_wrapper():
    source = {"turn_id": "turn-17", "extension": nested_evidence(63)}
    assert TurnRecord.from_mapping(source).to_mapping() == {"turn_id": "turn-17", "revision": "0"}
    source["extension"] = nested_evidence(64)
    assert_structural_rejection(lambda: TurnRecord.from_mapping(source), source, "depth")


def test_node_budget_is_shared_across_sibling_subtrees_and_counts_repeated_occurrences():
    # 1 root + 4 keys + 4 lists + 4*49998 scalars = 200001 nodes.
    # The compact source has only one list. The fourth occurrence must fail
    # at its last scalar, rather than reset its budget or reuse a cached copy.
    child = GuardedList([None] * 49998)
    evidence = dict.fromkeys(("a", "b", "c", "d"), child)
    with pytest.raises(ValueError, match="^recovery JSON node limit exceeded$"):
        EffectObservation("attempt-1", "success", evidence)
    assert child.visited == 4 * 49998
    assert all(value is child for value in evidence.values())


def test_small_shared_subtrees_are_copied_as_independent_values():
    child = {"items": ["original"]}
    evidence = {"left": child, "right": child}
    record = EffectObservation("attempt-1", "success", evidence)
    assert record.evidence == {"left": {"items": ["original"]}, "right": {"items": ["original"]}}
    record.evidence["left"]["items"].append("copy edit")
    assert record.evidence["right"] == {"items": ["original"]}
    assert child == {"items": ["original"]}
    child["items"].append("source edit")
    assert record.evidence["right"] == {"items": ["original"]}


@pytest.mark.parametrize("case", STRUCTURAL_ERRORS)
@pytest.mark.parametrize("outcome,actions", [
    ("success", ["record_readback", "publish_success"]),
    ("failure", ["record_readback", "publish_failure"]),
])
def test_rejected_readback_preserves_unknown_fence_and_allows_deliberate_reconciliation(case, outcome, actions):
    inputs, readback = recovery_snapshot("readback")
    original = deepcopy(inputs["effect"])
    valid = deepcopy(readback)
    valid["outcome"] = outcome
    readback["evidence"] = structural_evidence(case)
    assert_structural_rejection(lambda: plan_recovery(**inputs), inputs, case)
    assert inputs["effect"] == original
    assert plan_recovery(inputs["turn"], inputs["effect"]).to_mapping()["actions"] == ["await_readback"]
    assert plan_recovery(inputs["turn"], inputs["effect"], readback=valid).to_mapping()["actions"] == actions
    assert inputs["effect"] == original


DIRECT_DISPOSITIONS = [
    ("proposal", "proposed_only", "dispatch_proposal", ["dispatch"]),
    ("unknown", "attempted_outcome_unknown", "await_readback", ["await_readback"]),
    ("success", "observed_success", "publish_observed", ["publish_success"]),
    ("failure", "observed_failure", "publish_observed", ["publish_failure"]),
    ("published", "published", "already_published", ["already_published"]),
    ("reconcile_success", "observed_success", "reconcile_readback", ["record_readback", "publish_success"]),
    ("reconcile_failure", "observed_failure", "reconcile_readback", ["record_readback", "publish_failure"]),
]


def direct_plan_fixture(scenario):
    _, classification, decision, actions = next(row for row in DIRECT_DISPOSITIONS if row[0] == scenario)
    original = proposal(attempt=deepcopy(ATTEMPT) if scenario != "proposal" else None)
    original["proposal"] = deepcopy(VALID_PAYLOAD)
    readback = None
    reconciled = None
    if scenario in ("success", "failure", "published"):
        original["observations"] = [observation("failure" if scenario == "failure" else "success")]
    if scenario == "published":
        original["published"] = {"attempt_id": "attempt-1", "outcome": "success", "observation_id": "obs-1"}
    if scenario.startswith("reconcile_"):
        # Preserve a previous failed attempt as well as the latest unknown one.
        original["observations"] = [observation("failure")]
        original["attempts"].append({**deepcopy(ATTEMPT), "attempt_id": "attempt-2", "sequence": 2})
        outcome = "success" if scenario == "reconcile_success" else "failure"
        readback = {
            "effect_id": "effect-write-8", "turn_id": "turn-17", "attempt_id": "attempt-2",
            "outcome": outcome, "evidence": deepcopy(VALID_PAYLOAD),
            "readback_id": "check-2", "turn_revision": "turn-r4", "attempt_sequence": 2,
        }
        reconciled = {
            "attempt_id": "attempt-2", "outcome": outcome,
            "evidence": deepcopy(VALID_PAYLOAD), "observation_id": "check-2",
        }
    expected = {
        "turn": turn(), "effect": original, "classification": classification,
        "decision": decision, "actions": actions, "readback": readback,
        "reconciled_observation": reconciled,
    }
    values = {
        "turn": TurnRecord(**turn()), "effect": EffectRecord.from_mapping(original),
        "classification": EffectClassification(classification), "decision": RecoveryDecision(decision),
        "actions": tuple(RecoveryAction(action) for action in actions),
        "readback": ReadbackEvidence(**readback) if readback else None,
        "reconciled_observation": EffectObservation(**reconciled) if reconciled else None,
    }
    return values, expected


@pytest.mark.parametrize("scenario,classification,decision,actions", DIRECT_DISPOSITIONS)
def test_direct_plan_has_complete_independent_mapping(scenario, classification, decision, actions):
    values, expected = direct_plan_fixture(scenario)
    before = deepcopy(values)
    plan = RecoveryPlan(**values)
    copied = replace(plan)
    assert plan.to_mapping() == copied.to_mapping() == expected
    assert json.loads(json.dumps(plan.to_mapping(), ensure_ascii=False, allow_nan=False).encode("utf-8")) == expected
    for candidate in (plan, copied):
        exported = candidate.to_mapping()
        exported["effect"]["proposal"]["nested"]["items"].append("changed")
        if exported["reconciled_observation"]:
            exported["readback"]["evidence"]["nested"]["items"].append("changed")
            exported["reconciled_observation"]["evidence"]["nested"]["items"].append("changed")
        assert candidate.to_mapping() == expected
    assert values == before
    values["effect"].proposal["nested"]["items"].append("caller edit")
    if values["readback"]:
        values["readback"].evidence["nested"]["items"].append("caller edit")
        values["reconciled_observation"].evidence["nested"]["items"].append("caller edit")
    assert plan.to_mapping() == copied.to_mapping() == expected


def assert_disposition_rejected(values, changes, via_replace, message, capsys):
    before = deepcopy(values)
    changed_before = deepcopy(changes)
    with pytest.raises((TypeError, ValueError)) as error:
        if via_replace:
            replace(RecoveryPlan(**values), **changes)
        else:
            RecoveryPlan(**{**values, **changes})
    assert str(error.value) == message
    diagnostic = "".join(traceback.format_exception(error.value))
    output = capsys.readouterr()
    for marker in ("private-identity", "private-key", "private-value"):
        assert marker not in diagnostic + output.out + output.err
    assert values == before
    assert changes == changed_before


@pytest.mark.parametrize("via_replace", [False, True], ids=["constructor", "replace"])
@pytest.mark.parametrize("scenario,changes", [
    # This fixture exported ['dispatch'] successfully before constructor validation.
    ("unknown", {"classification": EffectClassification.PROPOSED_ONLY,
                 "decision": RecoveryDecision.DISPATCH_PROPOSAL, "actions": (RecoveryAction.DISPATCH,)}),
    ("failure", {"actions": (RecoveryAction.PUBLISH_SUCCESS,)}),
    ("success", {"actions": (RecoveryAction.PUBLISH_FAILURE,)}),
    ("unknown", {"classification": EffectClassification.PUBLISHED,
                 "decision": RecoveryDecision.ALREADY_PUBLISHED, "actions": (RecoveryAction.ALREADY_PUBLISHED,)}),
    ("published", {"decision": RecoveryDecision.PUBLISH_OBSERVED, "actions": (RecoveryAction.PUBLISH_SUCCESS,)}),
    ("proposal", {"classification": EffectClassification.ATTEMPTED_OUTCOME_UNKNOWN}),
    ("unknown", {"actions": ()}),
    ("unknown", {"actions": (RecoveryAction.AWAIT_READBACK, RecoveryAction.DISPATCH)}),
    ("reconcile_success", {"actions": (RecoveryAction.PUBLISH_SUCCESS, RecoveryAction.RECORD_READBACK)}),
    ("reconcile_failure", {"actions": (RecoveryAction.RECORD_READBACK, RecoveryAction.PUBLISH_SUCCESS)}),
    ("reconcile_success", {"classification": EffectClassification.OBSERVED_FAILURE}),
    ("reconcile_success", {"actions": (RecoveryAction.RECORD_READBACK,)}),
    ("reconcile_success", {"actions": (RecoveryAction.RECORD_READBACK, RecoveryAction.PUBLISH_SUCCESS, RecoveryAction.DISPATCH)}),
])
def test_plan_rejects_contradictory_disposition(via_replace, scenario, changes, capsys):
    values, expected = direct_plan_fixture(scenario)
    assert_disposition_rejected(values, changes, via_replace, "recovery plan disposition contradicts its evidence", capsys)
    # Rejection cannot repair the inputs or remove the unknown-attempt fence.
    safe_actions = ["await_readback"] if scenario.startswith("reconcile_") else expected["actions"]
    assert plan_recovery(values["turn"], values["effect"]).to_mapping()["actions"] == safe_actions


@pytest.mark.parametrize("via_replace", [False, True], ids=["constructor", "replace"])
@pytest.mark.parametrize("field,value,message", [
    ("classification", "private-identity", "classification must be an EffectClassification"),
    ("decision", {"private-key": "private-value"}, "decision must be a RecoveryDecision"),
    ("actions", [RecoveryAction.AWAIT_READBACK], "actions must be a tuple of RecoveryAction values"),
    ("actions", [], "actions must be a tuple of RecoveryAction values"),
    ("actions", "private-value", "actions must be a tuple of RecoveryAction values"),
    ("actions", None, "actions must be a tuple of RecoveryAction values"),
    ("actions", ("private-identity",), "actions must be a tuple of RecoveryAction values"),
    ("actions", ({"private-key": "private-value"},), "actions must be a tuple of RecoveryAction values"),
])
def test_plan_rejects_unsupported_disposition_values(via_replace, field, value, message, capsys):
    values, _ = direct_plan_fixture("unknown")
    assert_disposition_rejected(values, {field: value}, via_replace, message, capsys)


@pytest.mark.parametrize("via_replace", [False, True], ids=["constructor", "replace"])
@pytest.mark.parametrize("child", ["turn", "effect", "attempt"])
def test_plan_checks_turn_ownership_and_all_attempt_revisions(via_replace, child, capsys):
    values, _ = direct_plan_fixture("reconcile_success")
    if child == "turn":
        changes = {"turn": replace(values["turn"], turn_id="private-identity")}
    elif child == "effect":
        changes = {"effect": replace(values["effect"], turn_id="private-identity")}
    else:
        attempts = values["effect"].attempts
        changes = {"effect": replace(values["effect"], attempts=(replace(attempts[0], revision="private-identity"), attempts[1]))}
    message = "effect attempt revision is stale for this turn" if child == "attempt" else "effect belongs to a different turn"
    assert_disposition_rejected(values, changes, via_replace, message, capsys)


@pytest.mark.parametrize("via_replace", [False, True], ids=["constructor", "replace"])
@pytest.mark.parametrize("field,value,message", [
    ("effect_id", "private-identity", "readback belongs to a different effect"),
    ("turn_id", "private-identity", "readback belongs to a different turn"),
    ("attempt_id", "attempt-1", "readback is stale; it must identify the latest attempt"),
    ("turn_revision", "private-identity", "readback revision is stale"),
    ("attempt_sequence", 1, "readback attempt sequence is stale"),
])
def test_direct_reconciliation_checks_readback_ownership(via_replace, field, value, message, capsys):
    values, _ = direct_plan_fixture("reconcile_success")
    changes = {"readback": replace(values["readback"], **{field: value})}
    assert_disposition_rejected(values, changes, via_replace, message, capsys)
    assert plan_recovery(values["turn"], values["effect"]).to_mapping()["actions"] == ["await_readback"]


@pytest.mark.parametrize("via_replace", [False, True], ids=["constructor", "replace"])
@pytest.mark.parametrize("field,value", [
    ("attempt_id", "private-identity"), ("outcome", "failure"), ("observation_id", "private-identity"),
    ("evidence", {"private-key": "private-value"}),
])
def test_reconciliation_requires_exact_observation(via_replace, field, value, capsys):
    values, _ = direct_plan_fixture("reconcile_success")
    changes = {"reconciled_observation": replace(values["reconciled_observation"], **{field: value})}
    assert_disposition_rejected(values, changes, via_replace, "reconciled observation must match readback", capsys)


@pytest.mark.parametrize("via_replace", [False, True], ids=["constructor", "replace"])
@pytest.mark.parametrize("scenario,change_kind", [
    ("unknown", "observation_only"), ("unknown", "readback_only"),
    ("unknown", "facts_without_decision"),
    ("reconcile_success", "missing_readback"), ("reconcile_success", "missing_observation"),
    ("success", "reconciliation"), ("failure", "reconciliation"),
    ("published", "reconciliation"), ("proposal", "reconciliation"),
])
def test_plan_rejects_missing_or_extraneous_reconciliation(via_replace, scenario, change_kind, capsys):
    values, _ = direct_plan_fixture(scenario)
    reconciliation, _ = direct_plan_fixture("reconcile_success")
    if change_kind == "observation_only":
        changes = {"reconciled_observation": reconciliation["reconciled_observation"]}
    elif change_kind == "readback_only":
        changes = {"readback": reconciliation["readback"]}
    elif change_kind == "missing_readback":
        changes = {"readback": None}
    elif change_kind == "missing_observation":
        changes = {"reconciled_observation": None}
    elif change_kind == "facts_without_decision":
        changes = {key: reconciliation[key] for key in ("readback", "reconciled_observation")}
    else:
        changes = {key: reconciliation[key] for key in (
            "readback", "reconciled_observation", "classification", "decision", "actions",
        )}
    message = ("readback is stale because the effect is not ambiguous" if change_kind == "reconciliation"
               else "recovery plan reconciliation facts contradict its decision")
    assert_disposition_rejected(values, changes, via_replace, message, capsys)


@pytest.mark.parametrize("scenario", ["reconcile_success", "reconcile_failure"])
def test_direct_reconciliation_allows_omitted_optional_readback_constraints(scenario):
    values, expected = direct_plan_fixture(scenario)
    values["readback"] = replace(values["readback"], turn_revision=None, attempt_sequence=None, readback_id="")
    values["reconciled_observation"] = replace(values["reconciled_observation"], observation_id="")
    for field in ("turn_revision", "attempt_sequence", "readback_id"):
        expected["readback"].pop(field)
    expected["reconciled_observation"].pop("observation_id")
    assert RecoveryPlan(**values).to_mapping() == expected
    assert replace(RecoveryPlan(**values)).to_mapping() == expected


@pytest.mark.parametrize("via_replace", [False, True], ids=["constructor", "replace"])
@pytest.mark.parametrize("read_value,observation_value", [(True, 1), (False, 0), (1, 1.0)])
def test_reconciliation_evidence_preserves_json_scalar_types(via_replace, read_value, observation_value, capsys):
    values, _ = direct_plan_fixture("reconcile_success")
    evidence = {"private-key": [{"private-value": read_value}]}
    values["readback"] = replace(values["readback"], evidence=evidence)
    values["reconciled_observation"] = replace(values["reconciled_observation"], evidence=evidence)
    changes = {"reconciled_observation": replace(
        values["reconciled_observation"], evidence={"private-key": [{"private-value": observation_value}]},
    )}
    assert_disposition_rejected(values, changes, via_replace, "reconciled observation must match readback", capsys)
    assert plan_recovery(values["turn"], values["effect"], readback=values["readback"]).to_mapping()["actions"] == [
        "record_readback", "publish_success",
    ]


@pytest.mark.parametrize("via_replace", [False, True], ids=["constructor", "replace"])
@pytest.mark.parametrize("field,message", [
    ("turn", "turn must be a TurnRecord"), ("effect", "effect must be an EffectRecord"),
    ("readback", "readback must be a ReadbackEvidence or None"),
    ("reconciled_observation", "reconciled_observation must be an EffectObservation or None"),
])
def test_plan_requires_typed_record_children(via_replace, field, message, capsys):
    values, _ = direct_plan_fixture("reconcile_success")
    assert_disposition_rejected(values, {field: {"private-key": "private-value"}}, via_replace, message, capsys)
