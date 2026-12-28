"""Recover a submitted question locally, without resolving the interrupted turn."""

from dataclasses import asdict, dataclass

from .context import Passage, Source
from .conversation_context import ConversationBinding
from .event_output import EventOutputLimits, adapt_response_events
from .store import TurnStore


@dataclass(frozen=True, slots=True)
class InterruptedPrompt:
    """Detached question and local attempt identities; offsets are character indices."""

    session_id: str
    turn_id: str
    initial_effect_id: str
    effect_id: str
    text: str
    source: Source | None = None
    start: int | None = None
    end: int | None = None


def _require(condition):
    if not condition:
        raise ValueError("Inconsistent interrupted submission")


def _nonnegative(value):
    _require(type(value) is int and value >= 0)


def _identity(value):
    _require(type(value) is str and value.strip())
    value.encode("utf-8")
    return value


def _same(left, right):
    if type(left) is not type(right):
        return False
    if type(left) is dict:
        return left.keys() == right.keys() and all(_same(value, right[key]) for key, value in left.items())
    if type(left) is list:
        return len(left) == len(right) and all(_same(first, second) for first, second in zip(left, right))
    return left == right


def _current_passage(context, request, session_id):
    binding = ConversationBinding(**context["binding"])
    prepared = context["request"]
    _require(context["schema"] == "plaino.conversation.submission/1"
             and binding.session_scope == session_id
             and set(prepared) == {"model", "input", "instructions"}
             and _same(prepared, {key: request[key] for key in prepared}))
    origins, entries = context["origins"], context["provenance"]
    _require(type(origins) is list and type(entries) is list and len(origins) == len(entries)
             and origins[-1] == "current_input" and origins.count("current_input") == 1)
    groups = ("governing", "selected", "required_effect", "recent", "current_input")
    kinds = ("instruction", "evidence", "evidence", "message", "message")
    messages = []
    group = position = 0
    for index, (origin, entry) in enumerate(zip(origins, entries)):
        group = groups.index(origin, group)
        path = ["instructions"] if group == 0 else ["input", position, "content", 0, "text"]
        _require(type(entry["item_index"]) is int and entry["item_index"] == index
                 and entry["kind"] == kinds[group] and _same(entry["request_path"], path))
        source = Source(**entry["source"])
        for field in ("start", "end", "request_start", "request_end"):
            _nonnegative(entry[field])
        _require(entry["start"] <= entry["end"])
        if origin == "governing":
            _require(source.scope == binding.project_scope)
            continue
        message = request["input"][position]
        text = message["content"][0]["text"]
        _require(entry["request_start"] == 0 and entry["request_end"] == len(text))
        if origin == "required_effect":
            _require(source.scope in (binding.project_scope, session_id))
        if origin in ("recent", "current_input"):
            _require(source.scope == session_id and source.role in ("user", "assistant")
                     and message == {"role": source.role, "content": [{"type": "input_text", "text": text}]})
            messages.append(Passage(source, entry["start"], entry["end"], text))
        position += 1
    current = messages.pop()
    _require(position == len(request["input"]) and current.source.role == "user" and current not in messages)
    return current


def _stream_effects(records, turn_id):
    previous = None
    for item in records:
        call = item["tool_call"]
        if call["type"] == "world_admission":
            evidence = call["arguments"]
            _require(previous is not None and previous["tool_call"]["type"] == "function_call"
                     and item["effect_id"] == call["call_id"] == previous["effect_id"] + ":world-admission"
                     and evidence["attempt_id"] == evidence["effect_id"] == previous["effect_id"]
                     and evidence["call_id"] == previous["call_id"]
                     and evidence["active_publication"] == {"turn_id": turn_id, "effect_id": records[1]["effect_id"],
                                                         "model_effect_id": records[0]["effect_id"]}
                     and _same(item["result"], {"type": "world_admission", "evidence": evidence}))
        else:
            yield item
        previous = item


def _completed_response(model, turn_id, limits):
    observation = model["result"]
    raw = observation["raw_evidence"]
    _require(model["status"] == "observed" and observation["schema"] == "plaino.streaming.observation/1"
             and observation["status"] == observation["terminal_status"] == "completed"
             and type(raw) is list and raw[-1]["type"] == "response.completed"
             and not any(event["type"] in ("response.completed", "response.failed", "response.incomplete",
                                           "response.cancelled", "error") for event in raw[:-1]))
    response = raw[-1]["response"]
    identity = _identity(response["id"])
    _require(identity == observation["response_id"]
             and response["status"] == "completed" and response.get("error") is None)
    bounds = EventOutputLimits(max_events=limits["max_events"], max_event_chars=limits["max_event_chars"],
                               max_total_chars=limits["max_raw_evidence_chars"],
                               max_depth=limits["max_depth"], max_nodes=limits["max_nodes"])
    adapted = adapt_response_events(raw, response_id=identity, turn=turn_id, origin=model["effect_id"], limits=bounds)
    _require(_same(observation["output_events"], [asdict(event) for event in adapted]))
    return response


def _continuation(response, effects, initial):
    for item in response["output"]:
        _require(item.get("type") != "custom_tool_call")
        if item.get("type") == "message":
            _require(item.get("role") == "assistant" and item.get("status") == "completed")
    outputs = []
    for call in response["output"]:
        if call.get("type") != "function_call":
            continue
        _identity(call["name"])
        tool = next(effects)
        result = tool["result"]
        output, dispatch = result["result"], result["dispatch"]
        _require((dispatch["phase"] == "completed" and dispatch["handler_started"] is True)
                 or (dispatch["phase"] == "failed" and dispatch["handler_started"] is False))
        _require(call["status"] == "completed" and type(call["arguments"]) is str and _same(tool["tool_call"], call)
                 and tool["status"] == "observed" and output["type"] == "function_call_output"
                 and output["call_id"] == call["call_id"] and type(output["output"]) is str
                 and _same(dispatch["result"], output)
                 and dispatch["call"] == {key: call[key] for key in ("call_id", "name", "arguments")})
        outputs.append(output)
    _require(outputs and type(initial["tools"]) is list)
    return {**initial, "previous_response_id": response["id"], "input": outputs}


def _validate_attempts(row, effect_id):
    turn_id, proposal = row["turn_id"], row["request"]
    initial = proposal["request"]
    _require(row["status"] == "needs_reconciliation" and row["response"] is None
             and proposal["schema"] == "plaino.streaming.proposal/1" and type(proposal["limits"]) is dict
             and initial["stream"] is True and type(initial["input"]) is list and initial["input"]
             and set(initial) <= {"model", "stream", "input", "instructions", "tools"}
             and type(initial.get("instructions", "")) is str)
    _identity(initial["model"])
    records = row["effects"]
    _require(len({_identity(item["effect_id"]) for item in records}) == len(records)
             and len({_identity(item["call_id"]) for item in records}) == len(records)
             and all(item["call_id"] == item["tool_call"]["call_id"] for item in records))
    effects = _stream_effects(records, turn_id)
    model, marker = next(effects), next(effects)
    initial_id = model["effect_id"]
    _require(marker["status"] == "unknown" and marker["result"] is None and marker["tool_call"] == {
        "type": "stream_publication", "name": "stream.publish", "call_id": f"{turn_id}:publication",
        "arguments": {"model_effect_id": initial_id},
    })
    expected, response_ids = initial, set()
    while True:
        _require(_same(model["tool_call"], {
            "type": "model_request", "name": "responses.stream",
            "call_id": f"{turn_id}:model:{len(response_ids)}", "arguments": expected,
        }))
        if model["status"] == "unknown":
            _require(model["effect_id"] == effect_id and model["result"] is None)
            break
        _require(type(proposal["max_tool_rounds"]) is int and len(response_ids) < proposal["max_tool_rounds"])
        response = _completed_response(model, turn_id, proposal["limits"])
        _require(response["id"] not in response_ids)
        response_ids.add(response["id"])
        expected = _continuation(response, effects, initial)
        model = next(effects)
    diagnostic = next(effects, None)
    if diagnostic is not None:
        call = diagnostic["tool_call"]
        _require(call["type"] == "stream_evidence" and call["name"] == "stream.evidence"
                 and call["call_id"] == f"{turn_id}:evidence:{diagnostic['effect_id']}"
                 and call["arguments"]["model_effect_id"] == effect_id
                 and diagnostic["result"] == {"type": "stream_evidence_recorded"}
                 and next(effects, None) is None)
    return initial_id


def read_interrupted_prompt(
    store: TurnStore, *, session_id: str, turn_id: str, effect_id: str,
    limit: int, max_effects: int, max_bytes: int, max_prompt_bytes: int,
    after_id: int = 0, upper_id: int | None = None,
) -> InterruptedPrompt:
    """Select one unknown streamed model attempt in a single bounded recovery page."""
    for value in (session_id, turn_id, effect_id):
        _identity(value)
    _nonnegative(max_prompt_bytes)
    page = store.recovery_page(session_id, limit=limit, max_effects=max_effects, max_bytes=max_bytes,
                               after_id=after_id, upper_id=upper_id)
    try:
        row, = [item for item in page["rows"] if item["session_id"] == session_id and item["turn_id"] == turn_id]
        initial_id = _validate_attempts(row, effect_id)
        proposal = row["request"]
        request = proposal["request"]
        if "context" in proposal:
            passage = _current_passage(proposal["context"], request, session_id)
            prompt = InterruptedPrompt(session_id, turn_id, initial_id, effect_id, passage.text,
                                       passage.source, passage.start, passage.end)
        else:
            message = request["input"][-1]
            text = message["content"]
            _require(type(text) is str and message == {"role": "user", "content": text})
            prompt = InterruptedPrompt(session_id, turn_id, initial_id, effect_id, text)
    except (KeyError, IndexError, TypeError, ValueError, StopIteration, RecursionError, AttributeError):
        raise ValueError("No matching interrupted prompt in recovery page") from None
    if len(prompt.text.encode("utf-8")) > max_prompt_bytes:
        raise ValueError("Interrupted prompt exceeds max_prompt_bytes")
    return prompt
