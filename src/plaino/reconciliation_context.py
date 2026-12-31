"""Read a compact, required fact from one reconciled CLI stream outcome."""

import json

from .context import Passage, Source


def _require(condition):
    if not condition:
        raise ValueError("expected a reconciled, unpublished no-tool CLI incomplete reply")


def _object(value):
    _require(type(value) is dict)
    return value


def _identifier(value):
    _require(type(value) is str and value.strip()
             and not any("\ud800" <= char <= "\udfff" for char in value))
    return value


def _attempt(effect, turn_id, kind, name, suffix):
    call = _object(effect.get("tool_call"))
    _require(effect.get("status") == "observed" and call.get("type") == kind
             and call.get("name") == name
             and effect.get("call_id") == call.get("call_id") == f"{turn_id}:{suffix}")
    return _object(call.get("arguments"))


def _check_messages(messages):
    _require(type(messages) is list and messages)
    for message in messages:
        _require(_object(message).get("role") in ("user", "assistant")
                 and set(message) == {"role", "content"})
        content = message["content"]
        if type(content) is not str:
            _require(type(content) is list and len(content) == 1
                     and _object(content[0]).get("type") == "input_text"
                     and type(content[0].get("text")) is str)
    _require(messages[-1]["role"] == "user")


def _check_output_item(item, response_id):
    _require(_object(item).get("type") in ("message", "reasoning")
             and item.get("response_id", response_id) == response_id)


def _incomplete_response(observation):
    response_id = _identifier(observation.get("response_id"))
    raw = observation.get("raw_evidence")
    _require(observation.get("schema") == "plaino.streaming.observation/1"
             and observation.get("status") == observation.get("terminal_status") == "incomplete"
             and type(raw) is list and raw)
    for index, event in enumerate(raw):
        kind = _identifier(_object(event).get("type"))
        _require(event.get("response_id", response_id) == response_id
                 and not any(token in kind for token in ("_call", ".tool")))
        if "response" in event:
            response = _object(event["response"])
            _require(response.get("id") == response_id and not response.get("tools")
                     and response.get("previous_response_id") is None)
            output = response.get("output", [])
            _require(type(output) is list)
            for item in output:
                _check_output_item(item, response_id)
        if "item" in event:
            _check_output_item(event["item"], response_id)
        if kind in ("response.completed", "response.incomplete", "response.failed",
                    "response.cancelled", "error"):
            _require(index == len(raw) - 1)
    terminal = _object(raw[-1].get("response"))
    _require(raw[-1]["type"] == "response.incomplete" and terminal.get("status") == "incomplete")
    return response_id


def _readback(result, session_id, turn_id, original_ids, response_id):
    _require(result.get("schema") == "plaino.streaming.reconciliation/1")
    evidence = _object(result.get("evidence"))
    provider = _object(evidence.get("provider"))
    authority = _object(evidence.get("authority"))
    _require(evidence.get("session_id") == session_id and evidence.get("turn_id") == turn_id
             and evidence.get("effect_ids") == original_ids
             and evidence.get("publication") == {"status": "not_published"}
             and authority.get("decision") == "allow_new_turn"
             and provider.get("status") == "incomplete" and provider.get("response_id") == response_id)
    _identifier(authority.get("actor"))
    return _identifier(provider.get("readback_id"))


def read_reconciled_effect(row: dict, *, session_id: str, turn_id: str,
                           max_effects: int, max_bytes: int) -> Passage:
    """Project one detached recovery_page row without authenticating or replaying it."""
    if type(max_effects) is not int or max_effects < 0:
        raise ValueError("max_effects must be a nonnegative integer")
    if type(max_bytes) is not int or max_bytes < 0:
        raise ValueError("max_bytes must be a nonnegative integer")
    _require(_object(row).get("session_id") == _identifier(session_id)
             and row.get("turn_id") == _identifier(turn_id)
             and type(row.get("id")) is int and row["id"] > 0
             and row.get("status") == "reconciled" and "unknown" not in row
             and "response" in row and row["response"] is None)
    effects = row.get("effects")
    if type(effects) is not list or len(effects) > max_effects or len(effects) != 4:
        raise ValueError("expected the complete no-tool CLI effect set within max_effects")
    ids = [_identifier(_object(effect).get("effect_id")) for effect in effects]
    _require(len(set(ids)) == 4)
    model, publication, diagnostic, marker = effects
    proposal = _object(row.get("request"))
    request = _attempt(model, turn_id, "model_request", "responses.stream", "model:0")
    _require(proposal.get("schema") == "plaino.streaming.proposal/1"
             and "max_tool_rounds" not in proposal and proposal.get("request") == request
             and request.get("stream") is True and set(request) <= {"model", "stream", "input", "instructions"})
    _identifier(request.get("model"))
    _check_messages(request.get("input"))
    link = _attempt(publication, turn_id, "stream_publication", "stream.publish", "publication")
    retained = _attempt(diagnostic, turn_id, "stream_evidence", "stream.evidence", f"evidence:{ids[2]}")
    settlement = _attempt(marker, turn_id, "stream_reconciliation", "stream.reconcile", f"reconcile:{ids[3]}")
    _require(link == {"model_effect_id": ids[0]} and retained.get("model_effect_id") == ids[0]
             and diagnostic.get("result") == {"type": "stream_evidence_recorded"} and not settlement)
    response_id = _incomplete_response(_object(retained.get("observation")))
    result = _object(marker.get("result"))
    _require(model.get("result") == publication.get("result") == result)
    readback_id = _readback(result, session_id, turn_id, ids[:2], response_id)
    text = json.dumps({
        "response_id": response_id, "status": "incomplete",
        "publication": "not_published", "readback_id": readback_id,
    }, ensure_ascii=False, separators=(",", ":"))
    if len(text.encode("utf-8")) > max_bytes:
        raise ValueError("reconciled fact exceeds max_bytes")
    return Passage(Source(session_id, turn_id, ids[3], "tool"), 0, len(text), text)
