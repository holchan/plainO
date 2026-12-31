"""Pure classification and planning for effects that cross a crash boundary.

The store owns durable records.  This module accepts a snapshot of those records,
checks their identities and ordering, and returns a plan that a store can append
to its recovery journal.  In particular, an attempt without an observation is
ambiguous: recovery may ask the caller to read the external world, but it never
dispatches that effect again.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
from enum import Enum
from math import isfinite
import re
from typing import Any, Literal, TypeAlias

JSONValue: TypeAlias = None | bool | int | float | str | list["JSONValue"] | dict[str, "JSONValue"]
JSONMapping: TypeAlias = dict[str, JSONValue]

_MAX_JSON_DEPTH = 64
_MAX_JSON_NODES = 200_000
_MAX_TURN_EFFECTS = 256


class EffectClassification(str, Enum):
    """The durable facts currently known about one proposed effect."""

    PROPOSED_ONLY = "proposed_only"
    ATTEMPTED_OUTCOME_UNKNOWN = "attempted_outcome_unknown"
    OBSERVED_FAILURE = "observed_failure"
    OBSERVED_SUCCESS = "observed_success"
    PUBLISHED = "published"

    # Short aliases make the enum convenient without changing the serialized
    # vocabulary used by recovery records.
    PROPOSED = PROPOSED_ONLY
    UNKNOWN = ATTEMPTED_OUTCOME_UNKNOWN
    FAILURE = OBSERVED_FAILURE
    SUCCESS = OBSERVED_SUCCESS


RecoveryState = EffectClassification


class RecoveryDecision(str, Enum):
    """What the caller can safely do with the current snapshot."""

    DISPATCH_PROPOSAL = "dispatch_proposal"
    AWAIT_READBACK = "await_readback"
    RECONCILE_READBACK = "reconcile_readback"
    PUBLISH_OBSERVED = "publish_observed"
    ALREADY_PUBLISHED = "already_published"


class RecoveryAction(str, Enum):
    """Explicit store actions; there is deliberately no retry-unknown action."""

    DISPATCH = "dispatch"
    AWAIT_READBACK = "await_readback"
    RECORD_READBACK = "record_readback"
    PUBLISH_SUCCESS = "publish_success"
    PUBLISH_FAILURE = "publish_failure"
    ALREADY_PUBLISHED = "already_published"


Outcome: TypeAlias = Literal["success", "failure"]


def _scalar_text(value: str, *, name: str) -> str:
    if any(0xD800 <= ord(character) <= 0xDFFF for character in value):
        raise ValueError(f"{name} must contain only Unicode scalar values")
    return value


def _json_value(value: Any, *, path: str = "value") -> JSONValue:
    """Copy JSON with one depth/node budget and active path per traversal.

    The root is depth zero and one node. Each mapping key/value and list
    element adds a node at its parent's depth + 1, including shared occurrences.
    """
    nodes = 0
    ancestors: set[int] = set()

    def visit(depth: int) -> None:
        nonlocal nodes
        nodes += 1
        if nodes > _MAX_JSON_NODES:
            raise ValueError("recovery JSON node limit exceeded")
        if depth > _MAX_JSON_DEPTH:
            raise ValueError("recovery JSON depth limit exceeded")

    def copy(item: Any, depth: int) -> JSONValue:
        visit(depth)
        if isinstance(item, str):
            return _scalar_text(item, name=path)
        if item is None or isinstance(item, (bool, int)):
            return deepcopy(item)
        if isinstance(item, float):
            if not isfinite(item):
                raise ValueError(f"{path} must contain finite JSON numbers")
            return item
        if isinstance(item, (Mapping, list)):
            identity = id(item)
            if identity in ancestors:
                raise ValueError("recovery JSON container cycle")
            ancestors.add(identity)
            try:
                if isinstance(item, Mapping):
                    result: JSONMapping = {}
                    for key in item:
                        # Admit keys before requesting their values. Evidence
                        # keys are data, never diagnostic paths.
                        visit(depth + 1)
                        if not isinstance(key, str):
                            raise TypeError(f"{path} mapping keys must be strings")
                        _scalar_text(key, name=path)
                        result[key] = copy(item[key], depth + 1)
                    return result
                return [copy(child, depth + 1) for child in item]
            finally:
                ancestors.remove(identity)
        raise TypeError(f"{path} must be JSON-compatible")

    return copy(value, 0)


def _mapping(value: Any, *, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a JSON-compatible mapping")
    # Validate even fields that this version does not interpret.  A future store
    # cannot accidentally smuggle a non-serializable value through this boundary.
    _json_value(value, path=name)
    return value


def _text(value: Any, *, name: str, required: bool = True, default: str = "") -> str:
    if not required and (value is None or value == ""):
        return default
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return _scalar_text(value, name=name)


def _field(record: Mapping[str, Any], *names: str, default: Any = None) -> Any:
    """Accept one spelling per field, regardless of the supplied values."""
    present = [name for name in names if name in record]
    if len(present) > 1:
        raise ValueError("ambiguous recovery fields: " + ", ".join(repr(name) for name in present))
    return record[present[0]] if present else default


def _positive_int(value: Any, *, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _sequence(value: Any, *, name: str) -> Sequence[Any]:
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"{name} must be a JSON array")
    return value


@dataclass(frozen=True, slots=True)
class TurnRecord:
    """The turn identity and revision against which an effect was proposed."""

    turn_id: str
    revision: str = "0"

    def __post_init__(self) -> None:
        _text(self.turn_id, name="turn_id")
        _text(self.revision, name="revision")

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "TurnRecord":
        record = _mapping(value, name="turn")
        return cls(
            _text(_field(record, "turn_id", "id"), name="turn_id"),
            _text(_field(record, "revision", "turn_revision", default="0"), name="revision"),
        )

    def to_mapping(self) -> JSONMapping:
        admitted = replace(self)
        return {"turn_id": admitted.turn_id, "revision": admitted.revision}


@dataclass(frozen=True, slots=True)
class EffectAttempt:
    """One original dispatch attempt, retained even after reconciliation."""

    attempt_id: str
    sequence: int
    revision: str
    request: JSONMapping

    def __post_init__(self) -> None:
        _text(self.attempt_id, name="attempt_id")
        _positive_int(self.sequence, name="attempt sequence")
        _text(self.revision, name="attempt revision")
        request = _mapping(self.request, name="attempt request")
        object.__setattr__(self, "request", deepcopy(dict(_json_value(request, path="attempt request"))))

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any], *, default_sequence: int) -> "EffectAttempt":
        record = _mapping(value, name="attempt")
        request = _field(record, "request", "payload", default={})
        request_mapping = _mapping(request, name="attempt request")
        return cls(
            _text(_field(record, "attempt_id", "id"), name="attempt_id"),
            _positive_int(_field(record, "sequence", "attempt_sequence", default=default_sequence), name="attempt sequence"),
            _text(_field(record, "revision", "turn_revision", default="0"), name="attempt revision"),
            deepcopy(dict(_json_value(request_mapping, path="attempt request"))),
        )

    def to_mapping(self) -> JSONMapping:
        admitted = replace(self)
        return {
            "attempt_id": admitted.attempt_id,
            "sequence": admitted.sequence,
            "revision": admitted.revision,
            "request": admitted.request,
        }


@dataclass(frozen=True, slots=True)
class EffectObservation:
    """A terminal observation tied to exactly one attempt."""

    attempt_id: str
    outcome: Outcome
    evidence: JSONMapping
    observation_id: str = ""

    def __post_init__(self) -> None:
        _text(self.attempt_id, name="observation attempt_id")
        if self.outcome not in ("success", "failure"):
            raise ValueError("observation outcome must be 'success' or 'failure'")
        if not isinstance(self.evidence, Mapping):
            raise TypeError("observation evidence must be a JSON-compatible mapping")
        evidence = _json_value(self.evidence, path="observation evidence")
        object.__setattr__(self, "evidence", deepcopy(dict(evidence)))
        if not isinstance(self.observation_id, str) or self.observation_id:
            _text(self.observation_id, name="observation_id")

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "EffectObservation":
        record = _mapping(value, name="observation")
        evidence = _field(record, "evidence", "details", default={})
        evidence_mapping = _mapping(evidence, name="observation evidence")
        return cls(
            _text(_field(record, "attempt_id", "attempt"), name="observation attempt_id"),
            _field(record, "outcome", "status"),
            deepcopy(dict(_json_value(evidence_mapping, path="observation evidence"))),
            _text(_field(record, "observation_id", "id", default=""), name="observation_id", required=False),
        )

    def to_mapping(self) -> JSONMapping:
        admitted = replace(self)
        result: JSONMapping = {
            "attempt_id": admitted.attempt_id,
            "outcome": admitted.outcome,
            "evidence": admitted.evidence,
        }
        if admitted.observation_id:
            result["observation_id"] = admitted.observation_id
        return result


@dataclass(frozen=True, slots=True)
class PublishedOutcome:
    """The local publication fact, which can only follow a matching observation."""

    attempt_id: str
    outcome: Outcome
    publication_id: str = ""
    observation_id: str = ""

    def __post_init__(self) -> None:
        _text(self.attempt_id, name="published attempt_id")
        if self.outcome not in ("success", "failure"):
            raise ValueError("published outcome must be 'success' or 'failure'")
        for name, value in (("publication_id", self.publication_id), ("observation_id", self.observation_id)):
            if not isinstance(value, str) or value:
                _text(value, name=name)

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "PublishedOutcome":
        record = _mapping(value, name="published")
        return cls(
            _text(_field(record, "attempt_id", "attempt"), name="published attempt_id"),
            _field(record, "outcome", "status"),
            _text(_field(record, "publication_id", "id", default=""), name="publication_id", required=False),
            _text(_field(record, "observation_id", default=""), name="observation_id", required=False),
        )

    def to_mapping(self) -> JSONMapping:
        admitted = replace(self)
        result: JSONMapping = {"attempt_id": admitted.attempt_id, "outcome": admitted.outcome}
        if admitted.publication_id:
            result["publication_id"] = admitted.publication_id
        if admitted.observation_id:
            result["observation_id"] = admitted.observation_id
        return result


@dataclass(frozen=True, slots=True)
class EffectRecord:
    """A detached effect snapshot whose nested evidence remains mutable."""

    effect_id: str
    turn_id: str
    proposal: JSONMapping
    attempts: tuple[EffectAttempt, ...] = ()
    observations: tuple[EffectObservation, ...] = ()
    published: PublishedOutcome | None = None

    def __post_init__(self) -> None:
        _text(self.effect_id, name="effect_id")
        _text(self.turn_id, name="effect turn_id")
        proposal = _mapping(self.proposal, name="proposal")
        object.__setattr__(self, "proposal", deepcopy(dict(_json_value(proposal, path="proposal"))))
        if not isinstance(self.attempts, tuple) or not all(isinstance(item, EffectAttempt) for item in self.attempts):
            raise TypeError("attempts must be a tuple of EffectAttempt values")
        if not isinstance(self.observations, tuple) or not all(isinstance(item, EffectObservation) for item in self.observations):
            raise TypeError("observations must be a tuple of EffectObservation values")
        if self.published is not None and not isinstance(self.published, PublishedOutcome):
            raise TypeError("published must be a PublishedOutcome or None")
        # Frozen records still expose mutable evidence. Re-admit and detach
        # children before this snapshot acquires classification or plan meaning.
        object.__setattr__(self, "attempts", tuple(replace(item) for item in self.attempts))
        object.__setattr__(self, "observations", tuple(replace(item) for item in self.observations))
        if self.published is not None:
            object.__setattr__(self, "published", replace(self.published))
        _validate_history(self)

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "EffectRecord":
        record = _mapping(value, name="effect")
        attempts_value = _field(record, "attempts", "original_attempts", default=[])
        observations_value = _field(record, "observations", "original_observations", default=[])
        attempts = tuple(
            EffectAttempt.from_mapping(item, default_sequence=index)
            for index, item in enumerate(_sequence(attempts_value, name="attempts"), start=1)
        )
        observations = tuple(
            EffectObservation.from_mapping(item)
            for item in _sequence(observations_value, name="observations")
        )
        published_value = _field(record, "published", default=None)
        if published_value is not None and not isinstance(published_value, Mapping):
            raise TypeError("published must be a JSON-compatible mapping or null")
        return cls(
            _text(_field(record, "effect_id", "id"), name="effect_id"),
            _text(_field(record, "turn_id", "turn"), name="effect turn_id"),
            deepcopy(dict(_json_value(_mapping(_field(record, "proposal", "operation", default={}), name="proposal"), path="proposal"))),
            attempts,
            observations,
            PublishedOutcome.from_mapping(published_value) if published_value is not None else None,
        )

    def to_mapping(self) -> JSONMapping:
        admitted = replace(self)
        return {
            "effect_id": admitted.effect_id,
            "turn_id": admitted.turn_id,
            "proposal": admitted.proposal,
            "attempts": [attempt.to_mapping() for attempt in admitted.attempts],
            "observations": [observation.to_mapping() for observation in admitted.observations],
            "published": admitted.published.to_mapping() if admitted.published else None,
        }


def _validate_history(effect: EffectRecord) -> None:
    attempts_by_id: dict[str, EffectAttempt] = {}
    previous_sequence = 0
    for attempt in effect.attempts:
        if attempt.attempt_id in attempts_by_id:
            raise ValueError("attempt_id values must be unique")
        if attempt.sequence <= previous_sequence:
            raise ValueError("attempt sequences must be strictly increasing")
        attempts_by_id[attempt.attempt_id] = attempt
        previous_sequence = attempt.sequence

    observations_by_attempt: dict[str, EffectObservation] = {}
    for observation in effect.observations:
        if observation.attempt_id not in attempts_by_id:
            raise ValueError("observation refers to an unknown attempt")
        if observation.attempt_id in observations_by_attempt:
            raise ValueError("each attempt may have at most one observation")
        observations_by_attempt[observation.attempt_id] = observation

    # An unobserved attempt is an ambiguity fence.  A later attempt would be a
    # blind retry, so reject such a record rather than silently selecting a row.
    for attempt in effect.attempts[:-1]:
        if attempt.attempt_id not in observations_by_attempt:
            raise ValueError("an attempt after an unobserved attempt is stale or contradictory")

    if effect.published is not None:
        latest = effect.attempts[-1] if effect.attempts else None
        observation = observations_by_attempt.get(effect.published.attempt_id)
        if latest is None or effect.published.attempt_id != latest.attempt_id:
            raise ValueError("published outcome must refer to the latest attempt")
        if observation is None or observation.outcome != effect.published.outcome:
            raise ValueError("published outcome must match its observed outcome")
        if effect.published.observation_id and effect.published.observation_id != observation.observation_id:
            raise ValueError("published outcome refers to a different observation")


@dataclass(frozen=True, slots=True)
class ReadbackEvidence:
    """Caller-provided external readback used exactly once to resolve UNKNOWN."""

    effect_id: str
    turn_id: str
    attempt_id: str
    outcome: Outcome
    evidence: JSONMapping
    turn_revision: str | None = None
    attempt_sequence: int | None = None
    readback_id: str = ""

    def __post_init__(self) -> None:
        _text(self.effect_id, name="readback effect_id")
        _text(self.turn_id, name="readback turn_id")
        _text(self.attempt_id, name="readback attempt_id")
        if self.outcome not in ("success", "failure"):
            raise ValueError("readback outcome must be 'success' or 'failure'")
        if not isinstance(self.evidence, Mapping) or not self.evidence:
            raise ValueError("readback evidence must be a nonempty JSON mapping")
        evidence = _json_value(self.evidence, path="readback evidence")
        object.__setattr__(self, "evidence", deepcopy(dict(evidence)))
        if self.turn_revision is not None:
            _text(self.turn_revision, name="readback turn_revision")
        if self.attempt_sequence is not None:
            _positive_int(self.attempt_sequence, name="readback attempt_sequence")
        if not isinstance(self.readback_id, str) or self.readback_id:
            _text(self.readback_id, name="readback_id")

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "ReadbackEvidence":
        record = _mapping(value, name="readback")
        evidence = _field(record, "evidence", "details", default=None)
        if not isinstance(evidence, Mapping):
            raise ValueError("readback requires explicit mapping evidence")
        return cls(
            _text(_field(record, "effect_id", "effect"), name="readback effect_id"),
            _text(_field(record, "turn_id", "turn"), name="readback turn_id"),
            _text(_field(record, "attempt_id", "attempt"), name="readback attempt_id"),
            _field(record, "outcome", "status"),
            deepcopy(dict(_json_value(evidence, path="readback evidence"))),
            _text(_field(record, "turn_revision", "revision", default=""), name="readback turn_revision", required=False, default="") or None,
            (_positive_int(_field(record, "attempt_sequence", "sequence"), name="readback attempt_sequence")
             if _field(record, "attempt_sequence", "sequence") is not None else None),
            _text(_field(record, "readback_id", "id", default=""), name="readback_id", required=False),
        )

    def to_mapping(self) -> JSONMapping:
        admitted = replace(self)
        result: JSONMapping = {
            "effect_id": admitted.effect_id,
            "turn_id": admitted.turn_id,
            "attempt_id": admitted.attempt_id,
            "outcome": admitted.outcome,
            "evidence": admitted.evidence,
        }
        if admitted.turn_revision is not None:
            result["turn_revision"] = admitted.turn_revision
        if admitted.attempt_sequence is not None:
            result["attempt_sequence"] = admitted.attempt_sequence
        if admitted.readback_id:
            result["readback_id"] = admitted.readback_id
        return result


@dataclass(frozen=True, slots=True)
class RecoveryPlan:
    """A pure, appendable recovery decision over an effect snapshot."""

    turn: TurnRecord
    effect: EffectRecord
    classification: EffectClassification
    decision: RecoveryDecision
    actions: tuple[RecoveryAction, ...]
    readback: ReadbackEvidence | None = None
    reconciled_observation: EffectObservation | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.turn, TurnRecord):
            raise TypeError("turn must be a TurnRecord")
        if not isinstance(self.effect, EffectRecord):
            raise TypeError("effect must be an EffectRecord")
        if self.readback is not None and not isinstance(self.readback, ReadbackEvidence):
            raise TypeError("readback must be a ReadbackEvidence or None")
        if self.reconciled_observation is not None and not isinstance(self.reconciled_observation, EffectObservation):
            raise TypeError("reconciled_observation must be an EffectObservation or None")
        object.__setattr__(self, "turn", replace(self.turn))
        object.__setattr__(self, "effect", replace(self.effect))
        if self.readback is not None:
            object.__setattr__(self, "readback", replace(self.readback))
        if self.reconciled_observation is not None:
            object.__setattr__(self, "reconciled_observation", replace(self.reconciled_observation))
        # Admit mutable child evidence before assigning operational meaning to
        # the supplied disposition. Contradictions are rejected, never repaired.
        if not isinstance(self.classification, EffectClassification):
            raise TypeError("classification must be an EffectClassification")
        if not isinstance(self.decision, RecoveryDecision):
            raise TypeError("decision must be a RecoveryDecision")
        if not isinstance(self.actions, tuple) or not all(isinstance(action, RecoveryAction) for action in self.actions):
            raise TypeError("actions must be a tuple of RecoveryAction values")
        original_classification = classify_effect(self.turn, self.effect)
        if self.decision is RecoveryDecision.RECONCILE_READBACK:
            if self.readback is None or self.reconciled_observation is None:
                raise ValueError("recovery plan reconciliation facts contradict its decision")
            _assert_readback(self.readback, self.turn, self.effect, original_classification)
            observation = self.reconciled_observation
            if (
                observation.attempt_id != self.readback.attempt_id
                or observation.outcome != self.readback.outcome
                or observation.observation_id != self.readback.readback_id
                or not _same_json(observation.evidence, self.readback.evidence)
            ):
                raise ValueError("reconciled observation must match readback")
            classification = (
                EffectClassification.OBSERVED_SUCCESS if self.readback.outcome == "success"
                else EffectClassification.OBSERVED_FAILURE
            )
            action = RecoveryAction.PUBLISH_SUCCESS if self.readback.outcome == "success" else RecoveryAction.PUBLISH_FAILURE
            actions = (RecoveryAction.RECORD_READBACK, action)
            decision = RecoveryDecision.RECONCILE_READBACK
        else:
            if self.readback is not None or self.reconciled_observation is not None:
                raise ValueError("recovery plan reconciliation facts contradict its decision")
            classification = original_classification
            decision, actions = _unreconciled_disposition(classification)
        if self.classification is not classification or self.decision is not decision or self.actions != actions:
            raise ValueError("recovery plan disposition contradicts its evidence")

    @property
    def state(self) -> EffectClassification:
        """Alias used by stores that call the classification a state."""
        return self.classification

    def to_mapping(self) -> JSONMapping:
        # Reuse admission on a detached snapshot, including the disposition and
        # exact readback/observation match. Never repair the retained plan.
        admitted = replace(self)
        result: JSONMapping = {
            "turn": admitted.turn.to_mapping(),
            "effect": admitted.effect.to_mapping(),
            "classification": admitted.classification.value,
            "decision": admitted.decision.value,
            "actions": [action.value for action in admitted.actions],
            "readback": admitted.readback.to_mapping() if admitted.readback else None,
            "reconciled_observation": (
                admitted.reconciled_observation.to_mapping() if admitted.reconciled_observation else None
            ),
        }
        return result

    as_mapping = to_mapping
    to_record = to_mapping


def _coerce_turn(value: TurnRecord | Mapping[str, Any]) -> TurnRecord:
    return replace(value) if isinstance(value, TurnRecord) else TurnRecord.from_mapping(value)


def _coerce_effect(value: EffectRecord | Mapping[str, Any]) -> EffectRecord:
    return replace(value) if isinstance(value, EffectRecord) else EffectRecord.from_mapping(value)


def _coerce_readback(value: ReadbackEvidence | Mapping[str, Any] | None) -> ReadbackEvidence | None:
    if value is None:
        return None
    return replace(value) if isinstance(value, ReadbackEvidence) else ReadbackEvidence.from_mapping(value)


def _assert_turn(effect: EffectRecord, turn: TurnRecord) -> None:
    if effect.turn_id != turn.turn_id:
        raise ValueError("effect belongs to a different turn")
    for attempt in effect.attempts:
        if attempt.revision != turn.revision:
            raise ValueError("effect attempt revision is stale for this turn")


def _assert_readback(
    readback: ReadbackEvidence, turn: TurnRecord, effect: EffectRecord,
    classification: EffectClassification,
) -> None:
    if classification is not EffectClassification.ATTEMPTED_OUTCOME_UNKNOWN:
        raise ValueError("readback is stale because the effect is not ambiguous")
    latest = effect.attempts[-1]
    if readback.effect_id != effect.effect_id:
        raise ValueError("readback belongs to a different effect")
    if readback.turn_id != turn.turn_id:
        raise ValueError("readback belongs to a different turn")
    if readback.attempt_id != latest.attempt_id:
        raise ValueError("readback is stale; it must identify the latest attempt")
    if readback.turn_revision is not None and readback.turn_revision != turn.revision:
        raise ValueError("readback revision is stale")
    if readback.attempt_sequence is not None and readback.attempt_sequence != latest.sequence:
        raise ValueError("readback attempt sequence is stale")


def _same_json(left: JSONValue, right: JSONValue) -> bool:
    """Compare admitted evidence without conflating JSON booleans and numbers."""
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_same_json(value, right[key]) for key, value in left.items())
    if isinstance(left, list):
        return len(left) == len(right) and all(_same_json(a, b) for a, b in zip(left, right))
    return left == right


def _unreconciled_disposition(
    classification: EffectClassification,
) -> tuple[RecoveryDecision, tuple[RecoveryAction, ...]]:
    return {
        EffectClassification.PROPOSED_ONLY: (RecoveryDecision.DISPATCH_PROPOSAL, (RecoveryAction.DISPATCH,)),
        EffectClassification.ATTEMPTED_OUTCOME_UNKNOWN: (RecoveryDecision.AWAIT_READBACK, (RecoveryAction.AWAIT_READBACK,)),
        EffectClassification.OBSERVED_SUCCESS: (RecoveryDecision.PUBLISH_OBSERVED, (RecoveryAction.PUBLISH_SUCCESS,)),
        EffectClassification.OBSERVED_FAILURE: (RecoveryDecision.PUBLISH_OBSERVED, (RecoveryAction.PUBLISH_FAILURE,)),
        EffectClassification.PUBLISHED: (RecoveryDecision.ALREADY_PUBLISHED, (RecoveryAction.ALREADY_PUBLISHED,)),
    }[classification]


def classify_effect(
    turn: TurnRecord | Mapping[str, Any],
    effect: EffectRecord | Mapping[str, Any],
) -> EffectClassification:
    """Classify a validated snapshot without performing I/O or changing it."""
    turn_record = _coerce_turn(turn)
    effect_record = _coerce_effect(effect)
    _assert_turn(effect_record, turn_record)
    if effect_record.published is not None:
        return EffectClassification.PUBLISHED
    if not effect_record.attempts:
        return EffectClassification.PROPOSED_ONLY
    latest = effect_record.attempts[-1]
    observation = next(
        (item for item in effect_record.observations if item.attempt_id == latest.attempt_id),
        None,
    )
    if observation is None:
        return EffectClassification.ATTEMPTED_OUTCOME_UNKNOWN
    return (
        EffectClassification.OBSERVED_SUCCESS
        if observation.outcome == "success"
        else EffectClassification.OBSERVED_FAILURE
    )


def plan_recovery(
    turn: TurnRecord | Mapping[str, Any],
    effect: EffectRecord | Mapping[str, Any],
    *,
    readback: ReadbackEvidence | Mapping[str, Any] | None = None,
) -> RecoveryPlan:
    """Return safe recovery actions for a turn/effect snapshot.

    A supplied readback is accepted only for the latest unobserved attempt.  It
    becomes a proposed observation in the returned plan; the store must append
    it and publish the matching outcome.  No plan for an ambiguous attempt ever
    contains :attr:`RecoveryAction.DISPATCH`.
    """
    turn_record = _coerce_turn(turn)
    effect_record = _coerce_effect(effect)
    _assert_turn(effect_record, turn_record)
    readback_record = _coerce_readback(readback)
    original_classification = classify_effect(turn_record, effect_record)

    if readback_record is not None:
        _assert_readback(readback_record, turn_record, effect_record, original_classification)
        latest = effect_record.attempts[-1]
        observation = EffectObservation(
            attempt_id=latest.attempt_id,
            outcome=readback_record.outcome,
            evidence=deepcopy(readback_record.evidence),
            observation_id=readback_record.readback_id,
        )
        classification = (
            EffectClassification.OBSERVED_SUCCESS
            if observation.outcome == "success"
            else EffectClassification.OBSERVED_FAILURE
        )
        action = RecoveryAction.PUBLISH_SUCCESS if observation.outcome == "success" else RecoveryAction.PUBLISH_FAILURE
        return RecoveryPlan(
            turn_record,
            effect_record,
            classification,
            RecoveryDecision.RECONCILE_READBACK,
            (RecoveryAction.RECORD_READBACK, action),
            readback_record,
            observation,
        )

    decision, actions = _unreconciled_disposition(original_classification)
    return RecoveryPlan(
        turn_record, effect_record, original_classification, decision, actions,
    )


@dataclass(frozen=True, slots=True)
class TurnRecoveryPlan:
    """Ordered proposals for one snapshot, without authority to resume the turn."""

    turn: TurnRecord
    effect_plans: tuple[RecoveryPlan, ...]

    @property
    def unknown_effect_ids(self) -> tuple[str, ...]:
        """Include attempts whose readback is only proposed for recording."""
        return tuple(
            plan.effect.effect_id for plan in self.effect_plans
            if plan.decision in (RecoveryDecision.AWAIT_READBACK, RecoveryDecision.RECONCILE_READBACK)
        )

    @property
    def awaiting_readback_ids(self) -> tuple[str, ...]:
        return tuple(
            plan.effect.effect_id for plan in self.effect_plans
            if plan.decision is RecoveryDecision.AWAIT_READBACK
        )


def plan_turn_recovery(
    turn: TurnRecord,
    effects: tuple[EffectRecord, ...],
    *,
    readbacks: tuple[ReadbackEvidence, ...] = (),
) -> TurnRecoveryPlan:
    """Match readbacks by effect ID and plan the entire supplied turn or raise."""
    if not isinstance(turn, TurnRecord):
        raise TypeError("turn must be a TurnRecord")
    if type(effects) is not tuple or type(readbacks) is not tuple:
        raise TypeError("effects and readbacks must be tuples")
    if len(effects) > _MAX_TURN_EFFECTS or len(readbacks) > _MAX_TURN_EFFECTS:
        raise ValueError("turn recovery count limit exceeded")

    turn = replace(turn)
    by_effect: dict[str, ReadbackEvidence] = {}
    receipt_ids: set[str] = set()
    for readback in readbacks:
        if not isinstance(readback, ReadbackEvidence):
            raise TypeError("readbacks must contain ReadbackEvidence values")
        if readback.effect_id in by_effect:
            raise ValueError("duplicate readback for effect")
        if readback.readback_id:
            if readback.readback_id in receipt_ids:
                raise ValueError("duplicate readback_id")
            receipt_ids.add(readback.readback_id)
        by_effect[readback.effect_id] = readback

    plans: list[RecoveryPlan] = []
    seen: set[str] = set()
    for effect in effects:
        if not isinstance(effect, EffectRecord):
            raise TypeError("effects must contain EffectRecord values")
        if effect.effect_id in seen:
            raise ValueError("duplicate effect_id")
        seen.add(effect.effect_id)
        plans.append(plan_recovery(turn, effect, readback=by_effect.pop(effect.effect_id, None)))
    if by_effect:
        raise ValueError("unclaimed readback for missing effect")
    return TurnRecoveryPlan(turn, tuple(plans))


@dataclass(frozen=True, slots=True)
class PendingDispatch:
    """An unresolved native call, not a determination of its external outcome."""

    session_id: str
    turn_id: str
    effect_id: str
    call_id: str
    tool_call: JSONMapping
    diagnostic_effect_id: str | None = None
    diagnostic: JSONMapping | None = None
    phase: str | None = None
    handler_started: bool | None = None
    output: JSONMapping | None = None
    action: RecoveryAction = RecoveryAction.AWAIT_READBACK
    diagnostic_status: Literal["unknown", "observed"] | None = None


def _dispatch_terminal(evidence: dict, call: dict) -> tuple[dict, dict]:
    """Admit the direct terminal or a streamed outcome paired with its terminal."""
    streamed = set(evidence) == {"result", "dispatch"}
    terminal = evidence["dispatch"] if streamed or set(evidence) == {"dispatch"} else evidence
    if set(evidence) == {"observations"}:
        events = evidence["observations"]
        if (not isinstance(events, list) or len(events) != 2
                or not isinstance(events[0], dict) or not isinstance(events[1], dict)
                or set(events[0]) != {"phase", "call"} or events[0]["phase"] != "attempted"
                or not _same_json(events[0]["call"], events[1].get("call"))):
            raise ValueError("invalid dispatch observations")
        terminal = events[1]
    if (not isinstance(terminal, dict)
            or (set(evidence) in ({"dispatch"}, {"observations"}) and "registry_observation" not in terminal)
            or set(terminal) not in ({"phase", "handler_started", "call", "result"},
                                     {"phase", "handler_started", "call", "result", "registry_observation"})
            or terminal["phase"] not in ("failed", "completed")
            or type(terminal["handler_started"]) is not bool
            or (terminal["phase"] == "completed" and not terminal["handler_started"])
            or not isinstance(terminal["call"], dict)
            or any(terminal["call"].get(key) != call[key] for key in ("call_id", "name", "arguments"))):
        raise ValueError("invalid or mismatched dispatch terminal")
    output = terminal["result"]
    if (not isinstance(output, dict) or output.get("type") != "function_call_output"
            or output.get("call_id") != call["call_id"] or not isinstance(output.get("output"), str)
            or (streamed and not _same_json(output, evidence["result"]))):
        raise ValueError("invalid or mismatched dispatch output")
    if "registry_observation" in terminal:
        registry = terminal["registry_observation"]
        if (terminal["phase"] != "failed" or not terminal["handler_started"]
                or not _same_json(registry, {"phase": "completed", "handler_started": True,
                                             "call": terminal["call"], "result": output})):
            raise ValueError("invalid or mismatched registry diagnostic")
    return terminal, output


def inspect_pending_dispatch(
    turn: Mapping[str, Any], *, session_id: str, turn_id: str, effect_id: str, max_effects: int,
) -> PendingDispatch:
    """Inspect one complete TurnStore.recovery_page row without performing readback."""
    _text(session_id, name="session_id")
    _text(turn_id, name="turn_id")
    _text(effect_id, name="effect_id")
    _positive_int(max_effects, name="max_effects")
    if not isinstance(turn, Mapping) or type(turn.get("effects")) is not list:
        raise TypeError("expected a recovery page row with an effects array")
    if len(turn["effects"]) > max_effects:
        raise ValueError("recovery row exceeds max_effects")
    row = _json_value(turn, path="turn")
    if len(row["effects"]) > max_effects:
        raise ValueError("recovery row exceeds max_effects")
    _positive_int(row.get("id"), name="turn position")
    if (row.get("session_id") != session_id or row.get("turn_id") != turn_id
            or row.get("status") != "needs_reconciliation" or "response" not in row or row["response"] is not None
            or not isinstance(row.get("request"), dict)):
        raise ValueError("expected the selected unpublished turn")

    return _inspect_dispatch_effects(row["effects"], session_id=session_id, turn_id=turn_id, effect_id=effect_id)


def _inspect_dispatch_effects(
    effects: list[dict[str, Any]], *, session_id: str, turn_id: str, effect_id: str,
) -> PendingDispatch:
    """Check detached effects including every possible link to the selected attempt."""
    effect_ids: set[str] = set()
    call_ids: set[str] = set()
    selected = diagnostic = None
    diagnostic_call_id = f"{turn_id}:dispatch:{effect_id}"
    for effect in effects:
        if not isinstance(effect, dict) or not isinstance(effect.get("tool_call"), dict):
            raise ValueError("invalid recovery effect")
        identity = _text(effect.get("effect_id"), name="effect_id")
        call_id = _text(effect.get("call_id"), name="call_id")
        call = effect["tool_call"]
        if identity in effect_ids or call_id in call_ids or call_id != call.get("call_id"):
            raise ValueError("duplicate or mismatched recovery identity")
        effect_ids.add(identity)
        call_ids.add(call_id)
        status, result = effect.get("status"), effect.get("result")
        unknown = status == "unknown" and "result" in effect and result is None
        if not unknown and not (status == "observed" and isinstance(result, dict)):
            raise ValueError("inconsistent recovery effect status")
        kind = call.get("type")
        if kind == "function_call" and unknown:
            name = _text(call.get("name"), name="function name")
            if (re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name) is None
                    or not isinstance(call.get("arguments"), str)
                    or call.get("status", "completed") != "completed"):
                raise ValueError("invalid unknown function call")
            if identity == effect_id:
                selected = call
        arguments = call.get("arguments")
        linked_effect_id = arguments.get("effect_id") if isinstance(arguments, dict) else None
        is_dispatch_observation = (
            kind == "dispatch_observation" or call.get("name") == "tools.dispatch.observation"
        )
        if call_id == diagnostic_call_id or (is_dispatch_observation and linked_effect_id == effect_id):
            if (diagnostic is not None
                    or kind != "dispatch_observation" or call_id != diagnostic_call_id
                    or call.get("name") != "tools.dispatch.observation" or not isinstance(arguments, dict)
                    or arguments.get("effect_id") != effect_id
                    or not isinstance(arguments.get("observation"), dict)
                    or (not unknown and not _same_json(arguments["observation"], result))):
                raise ValueError("invalid or mismatched dispatch observation")
            diagnostic = effect
    if selected is None:
        raise ValueError("missing selected unknown function call")
    report = PendingDispatch(session_id, turn_id, effect_id, selected["call_id"], selected)
    if diagnostic is None:
        return report
    terminal, output = _dispatch_terminal(diagnostic["tool_call"]["arguments"]["observation"], selected)
    report = replace(report, diagnostic_effect_id=diagnostic["effect_id"], diagnostic_status=diagnostic["status"])
    if diagnostic["status"] == "unknown":
        return report
    return replace(report, diagnostic=diagnostic["result"],
                   phase=terminal["phase"], handler_started=terminal["handler_started"], output=deepcopy(output))


# Concise names for callers that already use "classify"/"plan" terminology.
classify = classify_effect
plan = plan_recovery


__all__ = [
    "EffectAttempt", "EffectClassification", "EffectObservation", "EffectRecord",
    "JSONMapping", "JSONValue", "Outcome", "PublishedOutcome", "ReadbackEvidence",
    "PendingDispatch", "inspect_pending_dispatch",
    "RecoveryAction", "RecoveryDecision", "RecoveryPlan", "RecoveryState", "TurnRecord",
    "TurnRecoveryPlan", "classify", "classify_effect", "plan", "plan_recovery", "plan_turn_recovery",
]
