"""Finish only the last local observation of an interrupted CLI reconciliation."""

from dataclasses import asdict, dataclass
from hashlib import sha256
import json

from .event_output import EventOutputLimits, adapt_response_events
from .store import TurnStore
from .streaming_turn import StreamingTurnLimits
from .telemetry import TurnTelemetry


@dataclass(frozen=True, slots=True)
class IncompleteMarker:
    """Reviewed identities and operator attestation, without conversation bodies."""

    session_id: str
    turn_id: str
    model_id: str
    publication_id: str
    diagnostic_id: str
    marker_id: str
    response_id: str
    provider_status: str
    readback_id: str
    publication_status: str
    actor: str
    decision: str
    snapshot_sha256: str


def _identifier(value):
    if type(value) is not str or not value.strip():
        raise ValueError("Expected a nonblank reconciliation identity")
    return value


def _object(value):
    if not isinstance(value, dict):
        raise ValueError("Missing or malformed reconciliation evidence")
    return value


def _encoded(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")


def _check_call(effect, kind, name, call_id, arguments):
    expected = {"type": kind, "name": name, "call_id": call_id, "arguments": arguments}
    if effect["call_id"] != call_id or effect["tool_call"] != expected:
        raise ValueError("Mismatched streaming attempt or arguments")


def _text_message(item):
    if not isinstance(item, dict) or item.keys() != {"role", "content"} or item["role"] not in ("user", "assistant"):
        return False
    content = item["content"]
    if isinstance(content, str):
        return True
    if not isinstance(content, list) or len(content) != 1:
        return False
    part = _object(content[0])
    return part.keys() == {"type", "text"} and part["type"] == "input_text" and isinstance(part["text"], str)


def _request(proposal, session_id):
    request = _object(proposal.get("request"))
    inputs = request.get("input")
    if (proposal.get("schema") != "plaino.streaming.proposal/1"
            or proposal.keys() - {"schema", "request", "limits", "include_usage_details", "context"}
            or request.get("stream") is not True or request.keys() - {"stream", "model", "input", "instructions"}
            or not isinstance(request.get("instructions", ""), str)
            or not isinstance(inputs, list) or not inputs or not all(map(_text_message, inputs))
            or inputs[-1]["role"] != "user"):
        raise ValueError("Expected a no-tool streamed chat proposal")
    _identifier(request.get("model"))
    if "context" in proposal:
        context = _object(proposal["context"])
        if (context.get("schema") != "plaino.conversation.submission/1"
                or _object(context.get("binding")).get("session_scope") != session_id
                or context.get("request") != {key: value for key, value in request.items() if key != "stream"}):
            raise ValueError("Inconsistent prepared stream request")
    return request


def _check_diagnostic(observation, response_id, turn_id, model_id, proposal):
    caps = asdict(StreamingTurnLimits())
    saved = _object(proposal.get("limits"))
    if saved.keys() != caps.keys():
        raise ValueError("Expected complete captured stream limits")
    try:
        bounds = {name: min(value, caps[name]) for name, value in asdict(StreamingTurnLimits(**saved)).items()}
    except TypeError:
        raise ValueError("Malformed captured stream limits") from None
    limits = EventOutputLimits(
        max_events=bounds["max_events"], max_event_chars=min(bounds["max_event_chars"],
        bounds["max_raw_evidence_chars"]), max_total_chars=bounds["max_raw_evidence_chars"],
        max_depth=bounds["max_depth"], max_nodes=bounds["max_nodes"],
    )
    raw = observation.get("raw_evidence")
    if (observation.get("schema") != "plaino.streaming.observation/1"
            or observation.get("status") != "incomplete" or observation.get("terminal_status") != "incomplete"
            or observation.get("response_id") != response_id or not isinstance(raw, list) or not raw
            or observation.get("error") is not None or observation.get("cleanup_error") is not None):
        raise ValueError("Expected a retained incomplete stream")
    try:
        outputs = adapt_response_events(raw, response_id=response_id, turn=turn_id, origin=model_id, limits=limits)
    except TypeError:
        raise ValueError("Malformed retained stream evidence") from None
    if (len(outputs) > bounds["max_output_events"]
            or sum(len(output.event.text or "") for output in outputs) > bounds["max_output_chars"]):
        raise ValueError("Retained stream exceeds captured output limits")
    if any(output.event.kind == "tool_proposal" or output.call_id is not None for output in outputs):
        raise ValueError("Expected retained stream without tool evidence")
    if _encoded(observation.get("output_events")) != _encoded([asdict(output) for output in outputs]):
        raise ValueError("Output evidence does not match the retained stream")
    positions, identities, types = {}, {}, {}

    def correlate(identity, position, kind):
        _identifier(identity)
        if (position is not None and (positions.get(position, identity) != identity
                or identities.get(identity, position) != position)
                or kind is not None and types.get(identity, kind) != kind):
            raise ValueError("Conflicting stream item identity, position or type")
        if position is not None:
            positions[position], identities[identity] = identity, position
        if kind is not None:
            types[identity] = kind

    telemetry = TurnTelemetry(clock=lambda: 0)
    occurrences = iter(outputs)
    occurrence = next(occurrences, None)
    for index, event in enumerate(raw):
        kind = _identifier(_object(event).get("type"))
        response = _object(event.get("response", {}))
        output = response.get("output", [])
        snapshot = kind in ("response.created", "response.queued", "response.in_progress", "response.incomplete")
        if (kind in ("response.completed", "response.failed", "response.cancelled", "error")
                or (kind == "response.incomplete") != (index == len(raw) - 1)
                or (snapshot and (not isinstance(output, list) or index < len(raw) - 1
                    and response.get("status") not in (None, "queued", "in_progress")))
                or (kind.startswith("response.") and kind.split(".")[1] in (
                    "function_call_arguments", "custom_tool_call_input", "web_search_call", "file_search_call",
                    "code_interpreter_call", "code_interpreter_call_code", "image_generation_call",
                    "mcp_call", "mcp_list_tools", "mcp_approval_request", "mcp_call_arguments"))):
            raise ValueError("Conflicting stream identity, terminal or tool evidence")
        declarations = list(enumerate(output)) if snapshot else []
        if kind in ("response.output_item.added", "response.output_item.done"):
            declarations.append((event.get("output_index"), event.get("item")))
        for position, item in declarations:
            item = _object(item)
            item_type = item.get("type")
            if (item_type not in (None, "message", "reasoning")
                    or item.get("call_id") is not None or any(key in item for key in ("name", "arguments", "input"))):
                raise ValueError("Expected retained stream without tool evidence")
            correlate(item.get("id") if snapshot else occurrence.item_id, position, item_type)
        if (kind in ("response.content_part.added", "response.content_part.done")
                and event["part"].get("type") in ("output_text", "refusal")):
            correlate(event["item_id"], event["output_index"], "message")
        while occurrence is not None and occurrence.input_index == index:
            if occurrence.item_id is not None:
                implied = {"assistant": "message", "reasoning": "reasoning"}.get(occurrence.event.kind)
                correlate(occurrence.item_id, occurrence.output_index, implied)
            occurrence = next(occurrences, None)
        telemetry.record(event)
    saved_telemetry = _object(observation.get("telemetry"))
    actual = telemetry.snapshot()
    if any(_encoded(saved_telemetry.get(key)) != _encoded(actual[key])
           for key in ("status", "event_count", "event_counts")):
        raise ValueError("Telemetry does not match the retained stream")
    terminal = raw[-1].get("response", {})
    if (terminal.get("status") != "incomplete" or terminal.get("id") != response_id
            or "output" not in terminal or terminal.get("error") is not None):
        raise ValueError("Missing matching response.incomplete snapshot")


def _inspect(store, session_id, turn_id, marker_id, **window):
    for identity in (session_id, turn_id, marker_id):
        _identifier(identity)
    page = store.recovery_page(session_id, **window)
    matches = [row for row in page["rows"] if row["session_id"] == session_id and row["turn_id"] == turn_id]
    if len(matches) != 1:
        raise ValueError("Expected one selected turn in the recovery page")
    turn = matches[0]
    effects = turn["effects"]
    if (turn["response"] is not None or turn["status"] != "needs_reconciliation"
            or [effect["status"] for effect in effects] != ["observed", "observed", "observed", "unknown"]
            or len({_identifier(effect["effect_id"]) for effect in effects}) != 4
            or effects[-1]["effect_id"] != marker_id):
        raise ValueError("Expected only the selected reconciliation marker to be outstanding")
    model, publication, diagnostic, marker = effects
    model_id, publication_id, diagnostic_id = (effect["effect_id"] for effect in effects[:3])
    request = _request(turn["request"], session_id)
    _check_call(model, "model_request", "responses.stream", f"{turn_id}:model:0", request)
    _check_call(publication, "stream_publication", "stream.publish", f"{turn_id}:publication",
                {"model_effect_id": model_id})
    arguments = _object(diagnostic["tool_call"].get("arguments"))
    observation = _object(arguments.get("observation"))
    _check_call(diagnostic, "stream_evidence", "stream.evidence", f"{turn_id}:evidence:{diagnostic_id}",
                {"model_effect_id": model_id, "observation": observation})
    _check_call(marker, "stream_reconciliation", "stream.reconcile", f"{turn_id}:reconcile:{marker_id}", {})

    result = _object(model["result"])
    if (diagnostic["result"] != {"type": "stream_evidence_recorded"}
            or result.get("schema") != "plaino.streaming.reconciliation/1"
            or result.keys() != {"schema", "evidence"} or _encoded(result) != _encoded(publication["result"])):
        raise ValueError("Expected two identical reconciliation results and a recorded diagnostic")
    evidence = _object(result["evidence"])
    provider = _object(evidence.get("provider"))
    authority = _object(evidence.get("authority"))
    if (evidence.get("session_id") != session_id or evidence.get("turn_id") != turn_id
            or evidence.get("effect_ids") != [model_id, publication_id] or provider.get("status") != "incomplete"
            or evidence.get("publication") != {"status": "not_published"}
            or authority.get("decision") != "allow_new_turn"):
        raise ValueError("Mismatched reconciliation identities, status or decision")
    response_id = _identifier(provider.get("response_id"))
    _check_diagnostic(observation, response_id, turn_id, model_id, turn["request"])
    reviewed = IncompleteMarker(
        session_id=session_id, turn_id=turn_id, model_id=model_id, publication_id=publication_id,
        diagnostic_id=diagnostic_id, marker_id=marker_id, response_id=response_id,
        provider_status=provider["status"], readback_id=_identifier(provider.get("readback_id")),
        publication_status=evidence["publication"]["status"], actor=_identifier(authority.get("actor")),
        decision=authority["decision"], snapshot_sha256=sha256(_encoded(turn)).hexdigest(),
    )
    return reviewed, result


def inspect_incomplete_marker(
    store: TurnStore, *, session_id: str, turn_id: str, marker_id: str,
    limit: int, max_effects: int, max_bytes: int, after_id: int = 0, upper_id: int | None = None,
) -> IncompleteMarker:
    """Inspect a single bounded page. The recorded readback is not independent proof."""
    reviewed, _ = _inspect(store, session_id, turn_id, marker_id, limit=limit, max_effects=max_effects,
                           max_bytes=max_bytes, after_id=after_id, upper_id=upper_id)
    return reviewed


def finish_incomplete_marker(
    store: TurnStore, reviewed: IncompleteMarker, *, receipt: dict,
    limit: int, max_effects: int, max_bytes: int, after_id: int = 0, upper_id: int | None = None,
) -> None:
    """Under caller serialization, confirm the original CLI receipt and observe only the marker."""
    if type(reviewed) is not IncompleteMarker:
        raise TypeError("Expected a reviewed IncompleteMarker")
    expected = _encoded(_object(receipt))
    if json.loads(expected) != receipt:
        raise ValueError("Expected the original JSON receipt")
    current, result = _inspect(store, reviewed.session_id, reviewed.turn_id, reviewed.marker_id,
                               limit=limit, max_effects=max_effects, max_bytes=max_bytes,
                               after_id=after_id, upper_id=upper_id)
    if current != reviewed or _encoded(result["evidence"]) != expected:
        raise ValueError("Review or original receipt does not match the stored reconciliation")
    store.record_observation(current.turn_id, current.marker_id, result)
