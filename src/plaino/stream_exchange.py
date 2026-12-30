"""Select one published streamed function exchange without continuing it."""

from dataclasses import asdict
import math

from .event_output import EventOutputLimits, ResponsesEventAdapter
from .messages import FunctionCallPart, Message, SourceReference, TextPart, to_responses_input
from .streaming_turn import NumberedStreamingTurnLimits, StreamingTurnLimits
from .telemetry import TurnTelemetry


def _require(condition):
    if not condition:
        raise ValueError("expected one unambiguous published streamed exchange")


def _same(left, right):
    _require(type(left) is type(right))
    if type(left) is dict:
        _require(left.keys() == right.keys())
        for key in left:
            _same(left[key], right[key])
    elif type(left) is list:
        _require(len(left) == len(right))
        for member, other in zip(left, right):
            _same(member, other)
    else:
        _require(left == right)


def _name(value):
    _require(type(value) is str and bool(value.strip()))


def _keys(value, keys):
    _require(type(value) is dict and set(value) == set(keys.split()))


def _round(effect, request, turn_id, index, limits, details):
    _same(effect["tool_call"], {"type": "model_request", "name": "responses.stream",
          "call_id": f"{turn_id}:model:{index}", "arguments": request})
    _same(effect["call_id"], f"{turn_id}:model:{index}")
    observed = effect["result"]
    _keys(observed, "schema status terminal_status response_id raw_evidence output_events telemetry error cleanup_error")
    _same([observed[key] for key in ("schema", "status", "terminal_status", "error", "cleanup_error")],
          ["plaino.streaming.observation/1", "completed", "completed", None, None])
    raw = observed["raw_evidence"]
    _require(type(raw) is list and 0 < len(raw) <= limits.max_events)
    _require(all(type(event) is dict for event in raw))
    _require([event.get("type") for event in raw if event.get("type") in {
        "response.completed", "response.incomplete", "response.failed", "response.cancelled", "error"
    }] == ["response.completed"] and raw[-1].get("type") == "response.completed")
    response = raw[-1].get("response")
    _require(type(response) is dict and response.get("status") == "completed"
             and response.get("error") is None and response.get("incomplete_details") is None
             and type(response.get("output")) is list
             and len(response["output"]) == 1)
    _name(response.get("id"))
    _same(observed["response_id"], response["id"])
    _same(response.get("previous_response_id", request.get("previous_response_id")),
          request.get("previous_response_id"))
    adapter = ResponsesEventAdapter(response["id"], origin=effect["effect_id"], turn=turn_id,
        limits=EventOutputLimits(max_events=limits.max_events,
            max_event_chars=min(limits.max_event_chars, limits.max_raw_evidence_chars),
            max_total_chars=limits.max_raw_evidence_chars, max_depth=limits.max_depth,
            max_nodes=limits.max_nodes))
    telemetry = TurnTelemetry(clock=lambda: 0, include_usage_details=details)
    outputs = []
    for position, event in enumerate(raw):
        if isinstance(limits, NumberedStreamingTurnLimits):
            _same(event.get("sequence_number"), limits.first_sequence + position)
        outputs.extend(adapter.feed(event))
        telemetry.record(event)
    _require(len(outputs) <= limits.max_output_events
             and sum(len(output.event.text or "") for output in outputs) <= limits.max_output_chars)
    _same(observed["output_events"], [asdict(output) for output in outputs])
    measured = observed["telemetry"]
    expected = telemetry.snapshot()
    _keys(measured, " ".join(expected))
    for key in expected:
        if key.endswith("_seconds"):
            value = measured[key]
            _require((value is None) == (expected[key] is None))
            if value is not None:
                _require(type(value) in (float, int) and math.isfinite(value) and value >= 0)
    for key in expected:
        if key.endswith("_seconds"):
            value = measured[key]
            if value is not None:
                _require(value <= measured["total_latency_seconds"])
        else:
            _same(measured[key], expected[key])
    if measured["time_to_first_text_seconds"] is not None:
        _require(measured["time_to_first_event_seconds"] <= measured["time_to_first_text_seconds"])
    item = response["output"][0]
    _require(type(item) is dict and item.get("status") == "completed")
    return response


def published_stream_exchange(
    row: dict, *, session_id: str, turn_id: str, call_id: str,
    max_messages: int, max_bytes: int,
) -> tuple[Message, ...]:
    """Verify a detached recovery-page row and return four immutable messages.

    No store, provider, dispatch, reconciliation or authorization is performed.
    The caller selects identities and authorizes sharing under current policy.
    """
    for value in (session_id, turn_id, call_id):
        _name(value)
    _keys(row, "id session_id turn_id status request response effects")
    _require(type(row["id"]) is int and row["id"] > 0)
    _same([row["session_id"], row["turn_id"], row["status"]], [session_id, turn_id, "published"])
    effects = row["effects"]
    _require(type(effects) is list and len(effects) == 4)
    for effect in effects:
        _keys(effect, "effect_id call_id status tool_call result")
        _name(effect["effect_id"])
        _same(effect["status"], "observed")
    _require(len({effect["effect_id"] for effect in effects}) == 4)
    first, fence, tool, last = effects
    _require(call_id not in {f"{turn_id}:model:0", f"{turn_id}:model:1", f"{turn_id}:publication"})
    _same(fence["call_id"], f"{turn_id}:publication")
    _same(fence["tool_call"], {"type": "stream_publication", "name": "stream.publish",
          "call_id": f"{turn_id}:publication", "arguments": {"model_effect_id": first["effect_id"]}})
    _same(fence["result"], {"type": "stream_publication_recorded"})
    proposal = row["request"]
    _require(type(proposal) is dict and set(proposal) in (
        {"schema", "request", "limits", "max_tool_rounds"},
        {"schema", "request", "limits", "max_tool_rounds", "include_usage_details"}))
    _same(proposal["schema"], "plaino.streaming.proposal/1")
    _require(type(proposal["max_tool_rounds"]) is int and proposal["max_tool_rounds"] >= 1)
    details = proposal.get("include_usage_details", False)
    _require(type(details) is bool)
    saved_limits = proposal["limits"]
    _require(type(saved_limits) is dict)
    variant = NumberedStreamingTurnLimits if "first_sequence" in saved_limits else StreamingTurnLimits
    try:
        limits = variant(**saved_limits)
    except (TypeError, ValueError):
        raise ValueError("invalid retained stream limits") from None
    _same(saved_limits, asdict(limits))
    request = proposal["request"]
    _require(type(request) is dict and set(request) in (
        {"model", "input", "stream", "tools"}, {"model", "input", "stream", "tools", "instructions"}))
    _name(request["model"])
    _same(request["stream"], True)
    _require(type(request.get("instructions", "")) is str and type(request["tools"]) is list
             and all(type(spec) is dict for spec in request["tools"]))
    inputs = request["input"]
    _require(type(inputs) is list and bool(inputs))
    for item in inputs:
        _keys(item, "role content")
        _require(item["role"] in ("user", "assistant") and type(item["content"]) is str)
    _same(inputs[-1]["role"], "user")
    initial = _round(first, request, turn_id, 0, limits, details)
    call = initial["output"][0]
    _require(call.get("type") == "function_call" and call.get("role", "assistant") == "assistant"
             and "content" not in call)
    _same(call.get("call_id"), call_id)
    function = FunctionCallPart(call_id, call.get("name"), call.get("arguments"))
    _same(tool["call_id"], call_id)
    _same(tool["tool_call"], call)
    _keys(tool["result"], "result dispatch")
    output = tool["result"]["result"]
    _keys(output, "type call_id output")
    _same([output["type"], output["call_id"]], ["function_call_output", call_id])
    _require(type(output["output"]) is str)
    _same(tool["result"]["dispatch"], {"phase": "completed", "handler_started": True,
          "call": {key: call[key] for key in ("call_id", "name", "arguments")}, "result": output})
    continuation = {**request, "previous_response_id": initial["id"], "input": [output]}
    final = _round(last, continuation, turn_id, 1, limits, details)
    _require(final["id"] != initial["id"])
    answer = final["output"][0]
    _require(answer.get("type") == "message" and answer.get("role") == "assistant")
    content = answer.get("content")
    _require(type(content) is list and bool(content) and all(
        type(part) is dict and part.get("type") == "output_text" and type(part.get("text")) is str
        for part in content))
    text = "".join(part["text"] for part in content)
    rounds = [{"round": index, "effect_id": effect["effect_id"], "request": payload,
               "stream": effect["result"]} for index, effect, payload in (
                   (0, first, request), (1, last, continuation))]
    usage = first["result"]["telemetry"]["usage"]
    final_usage = last["result"]["telemetry"]["usage"]
    telemetry = {"status": "completed", "response_count": 2, "tool_calls": 1,
        "response_ids": [initial["id"], final["id"]],
        "rounds": [{"round": index, "effect_id": effect["effect_id"],
                    "response_id": response["id"], "telemetry": effect["result"]["telemetry"]}
                   for index, effect, response in ((0, first, initial), (1, last, final))],
        "usage": {key: None if usage[key] is None or final_usage[key] is None
                  else usage[key] + final_usage[key] for key in final_usage}}
    _same(row["response"], {"schema": "plaino.session.turn/1",
        "messages": [inputs[-1], {"role": "assistant", "content": text}],
        "responses": [initial, final], "output": final["output"], "telemetry": telemetry,
        "requested_model": request["model"], "stream": last["result"],
        "effect_id": last["effect_id"], "rounds": rounds})
    history = tuple(Message(role, (part,), (SourceReference(
        session_id, turn_id, effect["effect_id"], role),), call_id if role == "tool" else None)
        for role, part, effect in (("user", TextPart(inputs[-1]["content"]), first),
            ("assistant", function, first), ("tool", TextPart(output["output"]), tool),
            ("assistant", TextPart(text), last)))
    to_responses_input(history, max_messages=max_messages, max_bytes=max_bytes)
    return history
