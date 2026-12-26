"""Local disposition of an observed, tool-free direct model failure."""

from dataclasses import dataclass
from hashlib import sha256
import json

from .store import TurnStore


@dataclass(frozen=True, slots=True)
class DirectFailureReview:
    """Detached identities, bounded read window and fingerprint of the original turn."""

    session_id: str
    turn_id: str
    effect_id: str
    call_id: str
    provider_id: str
    provider_status: str
    limit: int
    max_effects: int
    max_bytes: int
    after_id: int
    upper_id: int
    fingerprint: str


def _identifier(name: str, value: object) -> None:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{name} must be a nonblank string")
    value.encode("utf-8", errors="strict")


def _ordinary_request(request: dict) -> bool:
    messages = request.get("input")
    return (
        request.keys() <= {"model", "input", "instructions"}
        and isinstance(request.get("model"), str) and bool(request["model"].strip())
        and isinstance(request.get("instructions", ""), str)
        and isinstance(messages, list) and bool(messages)
        and all(isinstance(item, dict) and item.keys() == {"role", "content"}
                and item["role"] in ("user", "assistant") and isinstance(item["content"], str)
                for item in messages)
        and messages[-1]["role"] == "user"
    )


def _structured_error(error: object) -> bool:
    if not isinstance(error, dict):
        return False
    fields = error.keys() & {"code", "type", "message"}
    return any(isinstance(error[key], str) and error[key].strip() for key in fields)


def _observed_failure(turn: dict, effect_id: str) -> dict:
    if (turn["status"] != "proposed" or turn["response"] is not None
            or not _ordinary_request(turn["request"]) or len(turn["effects"]) != 1):
        raise ValueError("expected an unpublished tool-free direct turn with one attempt")
    effect = turn["effects"][0]
    call_id = f"{turn['turn_id']}:model:0"
    expected = {"type": "model_request", "name": "responses.create",
                "call_id": call_id, "arguments": turn["request"]}
    if (effect["effect_id"] != effect_id or effect["status"] != "observed"
            or effect["call_id"] != call_id or effect["tool_call"] != expected):
        raise ValueError("expected the matching observed responses.create attempt")
    result = effect["result"]
    if (result.keys() != {"type", "response"} or result["type"] != "model_response"
            or not isinstance(result["response"], dict)):
        raise ValueError("expected a model response observation")
    response = result["response"]
    if (response.get("status") != "failed" or response.get("output") != []
            or not _structured_error(response.get("error"))):
        raise ValueError("expected a failed response with empty output and a structured error")
    _identifier("provider_id", response.get("id"))
    return response


def inspect_direct_failure(
    store: TurnStore, *, session_id: str, turn_id: str, effect_id: str,
    limit: int, max_effects: int, max_bytes: int, after_id: int = 0,
    upper_id: int | None = None,
) -> DirectFailureReview:
    """Inspect one recovery page without publishing, replaying or returning private text."""
    _identifier("session_id", session_id)
    _identifier("turn_id", turn_id)
    _identifier("effect_id", effect_id)
    page = store.recovery_page(session_id, limit=limit, max_effects=max_effects,
                               max_bytes=max_bytes, after_id=after_id, upper_id=upper_id)
    matches = [row for row in page["rows"]
               if row["session_id"] == session_id and row["turn_id"] == turn_id]
    if len(matches) != 1:
        raise ValueError("expected one matching turn in the recovery page")
    turn = matches[0]
    response = _observed_failure(turn, effect_id)
    window = (limit, max_effects, max_bytes, after_id, page["upper_id"])
    encoded = json.dumps((window, turn), sort_keys=True, allow_nan=False,
                         ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return DirectFailureReview(session_id, turn_id, effect_id, turn["effects"][0]["call_id"],
                               response["id"], response["status"], *window, sha256(encoded).hexdigest())


def acknowledge_direct_failure(
    store: TurnStore, review: DirectFailureReview, *, actor: str, decision: str,
) -> dict:
    """Recheck under caller serialization and publish only a local host disposition."""
    if type(review) is not DirectFailureReview:
        raise TypeError("expected a DirectFailureReview")
    _identifier("actor", actor)
    if type(decision) is not str or decision != "allow_new_turn":
        raise ValueError("expected explicit allow_new_turn decision")
    current = inspect_direct_failure(
        store, session_id=review.session_id, turn_id=review.turn_id, effect_id=review.effect_id,
        limit=review.limit, max_effects=review.max_effects, max_bytes=review.max_bytes,
        after_id=review.after_id, upper_id=review.upper_id,
    )
    if current != review:
        raise ValueError("reviewed direct failure facts changed")
    return store.publish_turn(current.turn_id, {
        "schema": "plaino.session.turn/1", "messages": [],
        "host_reconciliation": {
            "actor": actor, "decision": decision, "effect_id": current.effect_id,
            "provider_id": current.provider_id, "provider_status": current.provider_status,
        },
    })
