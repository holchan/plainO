"""Correlate one unresolved streamed model attempt with one remote observation."""

from dataclasses import dataclass
from typing import Protocol

from .providers import ProviderCapabilities, UnsupportedCapability
from .responses import ResponsesProtocolError
from .store import TurnStore


class InspectionProvider(Protocol):
    @property
    def capabilities(self) -> ProviderCapabilities: ...

    def inspect_response(self, response_id: str) -> dict: ...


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


def _diagnostic(effects: list[dict], effect_id: str) -> tuple[dict, str]:
    linked = []
    for effect in effects:
        call = effect["tool_call"]
        arguments = call.get("arguments")
        if (call.get("type") == "stream_evidence" and isinstance(arguments, dict)
                and arguments.get("model_effect_id") == effect_id):
            linked.append(effect)
    if len(linked) != 1:
        raise ValueError("Expected exactly one linked stream_evidence effect")
    evidence = linked[0]
    if (evidence["status"] != "observed"
            or evidence["result"].get("type") != "stream_evidence_recorded"):
        raise ValueError("Linked stream_evidence was not recorded")
    observation = evidence["tool_call"]["arguments"].get("observation")
    if not isinstance(observation, dict):
        raise ValueError("Missing stream_evidence observation")
    return evidence, _identifier("response_id", observation.get("response_id"))


def inspect_stream_attempt(
    store: TurnStore, provider: InspectionProvider, *, session_id: str, turn_id: str,
    effect_id: str, limit: int, max_effects: int, max_bytes: int,
    after_id: int = 0, upper_id: int | None = None,
) -> StreamReadback:
    """Inspect once within one recovery page. The caller serializes session work."""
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
    evidence, response_id = _diagnostic(effects, effect_id)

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
