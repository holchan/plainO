"""Inspect local inputs to a lost direct follow-up, without settling any effect."""

from dataclasses import dataclass, field

from .recovery import _json_value, _same_json


@dataclass(frozen=True, slots=True)
class DirectInput:
    index: int
    effect_id: str
    call_id: str
    name: str
    output: str = field(repr=False)


@dataclass(frozen=True, slots=True)
class DirectInputs:
    session_id: str
    turn_id: str
    initial_model_effect_id: str
    model_effect_id: str
    parent_response_id: str
    local_status: str
    entries: tuple[DirectInput, ...]


def _identifier(value: object) -> str:
    if type(value) is not str or not value.strip():
        raise ValueError("expected a nonblank identifier")
    return value


def _check_effects(effects: list, model_effect_id: str) -> None:
    identities, calls = set(), set()
    for index, effect in enumerate(effects):
        if (type(effect) is not dict
                or effect.keys() != {"effect_id", "call_id", "tool_call", "status", "result"}
                or type(effect["tool_call"]) is not dict):
            raise ValueError("expected complete recovery effects")
        identity = _identifier(effect["effect_id"])
        call_id = _identifier(effect["call_id"])
        if identity in identities or call_id in calls or effect["tool_call"].get("call_id") != call_id:
            raise ValueError("duplicate or mismatched effect or call identity")
        identities.add(identity)
        calls.add(call_id)
        if index == len(effects) - 1:
            if identity != model_effect_id or effect["status"] != "unknown" or effect["result"] is not None:
                raise ValueError("expected the selected unknown successor")
        elif effect["status"] != "observed" or type(effect["result"]) is not dict:
            raise ValueError("expected observed effects before the follow-up")


def _model_request(effect: dict, turn_id: str, number: int) -> dict:
    call = effect["tool_call"]
    if (call.keys() != {"type", "name", "call_id", "arguments"}
            or call["type"] != "model_request" or call["name"] != "responses.create"
            or call["call_id"] != f"{turn_id}:model:{number}" or type(call["arguments"]) is not dict):
        raise ValueError("expected an ordered direct model attempt")
    return call["arguments"]


def _check_initial_request(row: dict, first: dict) -> None:
    request = _model_request(first, row["turn_id"], 0)
    history = request.get("input")
    tools = request.get("tools", [])
    _identifier(request.get("model"))
    if (not _same_json(request, row["request"])
            or request.keys() - {"model", "input", "instructions", "tools"}
            or type(request.get("instructions", "")) is not str
            or type(tools) is not list or ("tools" in request and not tools)
            or any(type(tool) is not dict for tool in tools)
            or type(history) is not list or not history
            or any(type(item) is not dict or item.keys() != {"role", "content"}
                   or item["role"] not in ("user", "assistant") or type(item["content"]) is not str
                   for item in history) or history[-1]["role"] != "user"):
        raise ValueError("expected the original direct proposal and matching attempt")


def _round_proposals(effect: dict, parent: str | None) -> tuple[str, list[dict]]:
    result = effect["result"]
    response = result.get("response")
    if (result.keys() != {"type", "response"} or result["type"] != "model_response"
            or type(response) is not dict or response.get("status") != "completed"
            or response.get("error") is not None or response.get("incomplete_details") is not None
            or response.get("previous_response_id", parent) != parent
            or type(response.get("output")) is not list):
        raise ValueError("expected a completed model response with matching parent")
    proposals = []
    for item in response["output"]:
        if (type(item) is not dict or item.get("type") == "custom_tool_call"
                or (item.get("type") == "message" and item.get("status", "completed") != "completed")):
            raise ValueError("invalid model output item")
        if item.get("type") == "function_call":
            proposals.append(item)
    if not proposals:
        raise ValueError("expected a nonempty function batch")
    return _identifier(response.get("id")), proposals


def _entry(index: int, proposal: dict, effect: dict) -> DirectInput:
    if (not _same_json(proposal, effect["tool_call"])
            or proposal.get("status", "completed") != "completed"
            or type(proposal.get("arguments")) is not str):
        raise ValueError("function attempt does not match the original proposal")
    name = _identifier(proposal.get("name"))
    result = effect["result"]
    if (result.keys() != {"type", "call_id", "output"} or result["type"] != "function_call_output"
            or result["call_id"] != effect["call_id"] or type(result["output"]) is not str):
        raise ValueError("expected a correlated function output")
    return DirectInput(index, effect["effect_id"], effect["call_id"], name, result["output"])


def inspect_direct_inputs(
    row: dict, *, session_id: str, turn_id: str, model_effect_id: str,
    max_effects: int, max_calls: int, max_output_bytes: int,
) -> DirectInputs:
    """Check one complete recovery_page row; never infer remote receipt or replay rights."""
    for identity in (session_id, turn_id, model_effect_id):
        _identifier(identity)
    for limit in (max_effects, max_calls, max_output_bytes):
        if type(limit) is not int or limit < 0:
            raise ValueError("limits must be nonnegative integers")
    if (type(row) is not dict or type(row.get("effects")) is not list
            or row.keys() != {"id", "session_id", "turn_id", "status", "request", "response", "effects"}
            or type(row["id"]) is not int or row["id"] < 1
            or row["session_id"] != session_id or row["turn_id"] != turn_id
            or row["status"] != "needs_reconciliation" or row["response"] is not None):
        raise ValueError("expected the selected unpublished recovery page row")
    count = len(row["effects"])
    if count < 3 or count > max_effects:
        raise ValueError("expected a bounded direct continuation chain")
    row = _json_value(row, path="recovery row")
    effects = row["effects"]
    _check_effects(effects, model_effect_id)
    first, last = effects[0], effects[-1]
    _check_initial_request(row, first)
    responses = set()
    parent = None
    position = 0
    remaining = max_output_bytes
    while True:
        parent, proposals = _round_proposals(effects[position], parent)
        if parent in responses:
            raise ValueError("duplicate model response identity")
        responses.add(parent)
        max_calls -= len(proposals)
        successor = position + 1 + len(proposals)
        if max_calls < 0 or successor >= count:
            raise ValueError("unaccounted or over-budget function proposals")
        entries, outputs = [], []
        for index, proposal in enumerate(proposals):
            effect = effects[position + 1 + index]
            entry = _entry(index, proposal, effect)
            if len(entry.output) > remaining:
                raise ValueError("outputs exceed max_output_bytes")
            remaining -= len(entry.output.encode("utf-8"))
            if remaining < 0:
                raise ValueError("outputs exceed max_output_bytes")
            entries.append(entry)
            outputs.append(effect["result"])
        followup = _model_request(effects[successor], turn_id, len(responses))
        if not _same_json(followup, {**row["request"], "previous_response_id": parent, "input": outputs}):
            raise ValueError("mismatched follow-up request")
        if successor == count - 1:
            return DirectInputs(session_id, turn_id, first["effect_id"], model_effect_id,
                                parent, last["status"], tuple(entries))
        position = successor
