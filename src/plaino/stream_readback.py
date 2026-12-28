"""Locate unresolved streamed model attempts and explicitly inspect one remote outcome."""

from dataclasses import dataclass
import json
from typing import Protocol

from .providers import ProviderCapabilities, UnsupportedCapability
from .responses import ResponsesProtocolError
from .store import TurnStore


class InspectionProvider(Protocol):
    @property
    def capabilities(self) -> ProviderCapabilities: ...

    def inspect_response(self, response_id: str) -> dict: ...


@dataclass(frozen=True, slots=True)
class StreamLocator:
    """Local identities only, not a provider observation or permission to continue."""

    session_id: str
    turn_id: str
    effect_id: str
    call_id: str
    evidence_effect_id: str
    evidence_call_id: str
    response_id: str


@dataclass(frozen=True, slots=True)
class StreamLocatorPage:
    matches: tuple[StreamLocator, ...]
    unidentifiable_effect_ids: tuple[str, ...]
    after_id: int
    upper_id: int
    next_after_id: int | None
    exhausted: bool


@dataclass(frozen=True, slots=True)
class StreamReadback:
    """Local snapshot identities and status, separate from the provider reply."""

    session_id: str
    turn_id: str
    effect_id: str
    call_id: str
    local_status: str
    evidence_effect_id: str
    evidence_call_id: str
    response_id: str
    observation: dict


def _identifier(name: str, value: object) -> str:
    if (type(value) is not str or not value.strip()
            or any(0xD800 <= ord(char) <= 0xDFFF for char in value)):
        raise ValueError(f"{name} must be a nonblank Unicode scalar string")
    return value


def _diagnostics(effects: list[dict]) -> dict[str, list[dict]]:
    linked = {}
    for effect in effects:
        call = effect["tool_call"]
        arguments = call.get("arguments")
        if call.get("type") != "stream_evidence":
            continue
        if not isinstance(arguments, dict):
            raise ValueError("Missing stream_evidence arguments")
        model_id = _identifier("model_effect_id", arguments.get("model_effect_id"))
        linked.setdefault(model_id, []).append(effect)
    return linked


def _diagnostic(linked: list[dict]) -> tuple[dict, str | None]:
    if len(linked) != 1:
        raise ValueError("Expected exactly one linked stream_evidence effect")
    evidence = linked[0]
    if (evidence["status"] != "observed"
            or evidence["result"].get("type") != "stream_evidence_recorded"):
        raise ValueError("Linked stream_evidence was not recorded")
    observation = evidence["tool_call"]["arguments"].get("observation")
    if not isinstance(observation, dict):
        raise ValueError("Missing stream_evidence observation")
    return evidence, observation.get("response_id")


def _check_call(effect: dict) -> None:
    if effect["tool_call"].get("call_id") != _identifier("call_id", effect["call_id"]):
        raise ValueError("Inconsistent stored call identity")


def locate_interrupted_streams(
    store: TurnStore, *, session_id: str, response_id: str, limit: int, max_effects: int,
    max_bytes: int, after_id: int = 0, upper_id: int | None = None,
) -> StreamLocatorPage:
    """Find every literal diagnostic match on one local page, without contacting a provider."""
    _identifier("session_id", session_id)
    _identifier("response_id", response_id)
    page = store.recovery_page(session_id, limit=limit, max_effects=max_effects,
                               max_bytes=max_bytes, after_id=after_id, upper_id=upper_id)
    matches = []
    unidentifiable = []
    for turn in page["rows"]:
        if turn["response"] is not None or turn["request"].get("schema") != "plaino.streaming.proposal/1":
            continue
        models = {effect["effect_id"]: effect for effect in turn["effects"]
                  if effect["tool_call"].get("type") == "model_request"}
        diagnostics = _diagnostics(turn["effects"])
        if diagnostics.keys() - models.keys():
            raise ValueError("stream_evidence does not link to a model in this turn")
        for effect_id, model in models.items():
            arguments = model["tool_call"].get("arguments")
            if (model["status"] != "unknown" or not isinstance(arguments, dict)
                    or arguments.get("stream") is not True):
                continue
            _check_call(model)
            if effect_id not in diagnostics:
                unidentifiable.append(effect_id)
                continue
            evidence, identity = _diagnostic(diagnostics[effect_id])
            _check_call(evidence)
            if identity is None:
                unidentifiable.append(effect_id)
            elif _identifier("response_id", identity) == response_id:
                matches.append(StreamLocator(
                    session_id=session_id, turn_id=turn["turn_id"], effect_id=effect_id,
                    call_id=model["call_id"], evidence_effect_id=evidence["effect_id"],
                    evidence_call_id=evidence["call_id"], response_id=identity,
                ))
    return StreamLocatorPage(tuple(matches), tuple(unidentifiable), after_id, page["upper_id"],
                             page["next_after_id"], page["exhausted"])


def _stream_attempt(
    store: TurnStore, *, session_id: str, turn_id: str,
    effect_id: str, limit: int, max_effects: int, max_bytes: int,
    after_id: int, upper_id: int | None,
) -> tuple[dict, dict, dict, str]:
    """Resolve one unknown model effect within one bounded recovery page."""
    _identifier("session_id", session_id)
    _identifier("turn_id", turn_id)
    _identifier("effect_id", effect_id)
    page = store.recovery_page(session_id, limit=limit, max_effects=max_effects,
                               max_bytes=max_bytes, after_id=after_id, upper_id=upper_id)
    turns = [row for row in page["rows"]
             if row["turn_id"] == turn_id and row["session_id"] == session_id]
    if len(turns) != 1:
        raise ValueError("Expected one matching turn in the recovery page")
    effects = turns[0]["effects"]
    matches = [effect for effect in effects if effect["effect_id"] == effect_id]
    if (len(matches) != 1 or matches[0]["status"] != "unknown"
            or matches[0]["tool_call"].get("type") != "model_request"):
        raise ValueError("Expected one matching unknown model_request effect")
    model = matches[0]
    evidence, response_id = _diagnostic(_diagnostics(effects).get(effect_id, []))
    return turns[0], model, evidence, _identifier("response_id", response_id)


def inspect_stream_attempt(
    store: TurnStore, provider: InspectionProvider, *, session_id: str, turn_id: str,
    effect_id: str, limit: int, max_effects: int, max_bytes: int,
    after_id: int = 0, upper_id: int | None = None,
) -> StreamReadback:
    """Inspect once within one recovery page. The caller serializes session work."""
    _, model, evidence, response_id = _stream_attempt(
        store, session_id=session_id, turn_id=turn_id, effect_id=effect_id,
        limit=limit, max_effects=max_effects, max_bytes=max_bytes, after_id=after_id, upper_id=upper_id,
    )
    capabilities = getattr(provider, "capabilities", None)
    if not isinstance(capabilities, ProviderCapabilities) or not capabilities.outcome_inspection:
        raise UnsupportedCapability("outcome_inspection")
    inspect = getattr(provider, "inspect_response", None)
    if not callable(inspect):
        raise UnsupportedCapability("outcome_inspection")
    observation = inspect(response_id)
    if not isinstance(observation, dict) or observation.get("id") != response_id:
        raise ResponsesProtocolError("Inspection response identity mismatch")
    return StreamReadback(
        session_id=session_id, turn_id=turn_id, effect_id=effect_id, call_id=model["call_id"],
        local_status=model["status"], evidence_effect_id=evidence["effect_id"],
        evidence_call_id=evidence["call_id"], response_id=response_id, observation=observation,
    )


def prepare_stream_reconciliation(
    store: TurnStore, readback: StreamReadback, *, readback_id: str, actor: str, decision: str,
    limit: int, max_effects: int, max_bytes: int, after_id: int = 0, upper_id: int | None = None,
) -> dict:
    """Draft CLI evidence from one fresh page, without lookup, settlement or replay."""
    if not isinstance(readback, StreamReadback):
        raise TypeError("readback must be a StreamReadback")
    _identifier("readback_id", readback_id)
    _identifier("actor", actor)
    if type(decision) is not str or decision != "allow_new_turn":
        raise ValueError("Expected explicit allow_new_turn decision")
    turn, model, evidence, response_id = _stream_attempt(
        store, session_id=readback.session_id, turn_id=readback.turn_id, effect_id=readback.effect_id,
        limit=limit, max_effects=max_effects, max_bytes=max_bytes, after_id=after_id, upper_id=upper_id,
    )
    if (readback.local_status != model["status"] or readback.call_id != model["call_id"]
            or readback.evidence_effect_id != evidence["effect_id"]
            or readback.evidence_call_id != evidence["call_id"]
            or readback.response_id != response_id or not isinstance(readback.observation, dict)
            or readback.observation.get("id") != response_id):
        raise ValueError("Readback does not match the recorded stream attempt")
    status = readback.observation.get("status")
    if type(status) is not str or status not in ("completed", "failed", "cancelled"):
        raise ValueError("Expected a terminal provider status")
    arguments = model["tool_call"].get("arguments")
    publications = [effect for effect in turn["effects"]
                    if effect["tool_call"].get("type") == "stream_publication"]
    if (turn["request"].get("schema") != "plaino.streaming.proposal/1" or turn["response"] is not None
            or not isinstance(arguments, dict) or arguments.get("stream") is not True
            or len(turn["effects"]) != 3 or len(publications) != 1
            or publications[0]["status"] != "unknown"
            or publications[0]["tool_call"].get("arguments") != {"model_effect_id": model["effect_id"]}):
        raise ValueError("Expected a single unpublished stream with a linked unknown publication")
    for effect in turn["effects"]:
        _check_call(effect)
    draft = {
        "session_id": turn["session_id"], "turn_id": turn["turn_id"],
        "effect_ids": [_identifier("effect_id", effect["effect_id"]) for effect in turn["effects"]
                       if effect["status"] == "unknown"],
        "provider": {"response_id": response_id, "status": status, "readback_id": readback_id},
        "publication": {"status": "not_published"},
        "authority": {"actor": actor, "decision": decision},
    }
    if len(json.dumps(draft, ensure_ascii=False, separators=(",", ":")).encode("utf-8")) > 65536:
        raise ValueError("Reconciliation exceeds 64 KiB")
    return draft
