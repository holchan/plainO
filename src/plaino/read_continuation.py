"""Measure one reviewed WorldTools read before selecting a grant."""

from dataclasses import dataclass, fields
from hashlib import sha256
import json
import re

from .answer_continuation import AnswerContinuation
from .conversation_context import ConversationBinding
from .event_output import EventOutputLimits, ResponsesEventAdapter
from .file_tools import _FileError, _parts
from .responses import ResponsesClient
from .session import TurnError, _validate_messages
from .streaming_turn import NumberedStreamingTurnLimits, StreamingTurnLimits
from .tools import ToolRegistry, _arguments, _encode, _equal, _pairs
from .world_tools import _refusal


@dataclass(frozen=True, slots=True)
class ReadContinuation:
    session_id: str
    turn_id: str
    effect_id: str
    call_id: str
    previous_response_id: str
    stream: bool
    max_post_bytes: int
    success_bytes: int
    refusal_bytes: int

    @property
    def success_fits(self) -> bool:
        return self.success_bytes <= self.max_post_bytes

    @property
    def refusal_fits(self) -> bool:
        return self.refusal_bytes <= self.max_post_bytes


def _identity(value):
    if type(value) is not str or not value.strip():
        raise ValueError("Expected a nonblank identity")
    value.encode("utf-8")
    return value


def _wire(left, right):
    return _encode({key: left[key] for key in sorted(left)}) == _encode(
        {key: right[key] for key in sorted(right)})


def _review(arguments, reviewed, allowance):
    source = reviewed["source"]
    start, end, text = reviewed["start"], reviewed["end"], reviewed["text"]
    selected, size, characters = reviewed["selected_bytes"], source["bytes"], source["characters"]
    try:
        _parts(source["path"])
    except _FileError as error:
        raise ValueError("Reviewed source path is invalid") from error
    if (set(reviewed) != {"kind", "source", "start", "end", "text", "selected_bytes"}
            or set(source) != {"path", "revision", "encoding", "bytes", "characters"}
            or reviewed["kind"] != "evidence" or source["encoding"] != "utf-8"
            or not re.fullmatch(r"sha256:[0-9a-f]{64}", source["revision"])
            or type(text) is not str or type(arguments) is not dict):
        raise ValueError("Expected ScopedFiles.read_file evidence")
    numbers = (start, end, selected, size, characters, allowance,
               arguments["start"], arguments["end"], arguments["max_bytes"])
    expected = {"path": source["path"], "revision": source["revision"],
                "start": start, "end": end, "max_bytes": allowance}
    if any(type(number) is not int for number in numbers) or arguments != expected:
        raise ValueError("Expected the exact reviewed range and allowance")
    encoded = text.encode("utf-8")
    remaining = characters - len(text)
    if (not 0 <= start <= end <= characters or len(text) != end - start
            or len(encoded) != selected or selected > allowance
            or not remaining <= size - selected <= 4 * remaining):
        raise ValueError("Inconsistent character or byte counts")
    if not remaining and source["revision"] != "sha256:" + sha256(encoded).hexdigest():
        raise ValueError("Whole-file evidence differs from the reviewed revision")


def _stream_response(marker, model, turn_id, bounds):
    publication = f"{turn_id}:publication"
    if (marker["status"] != "unknown" or marker["result"] is not None
            or marker["call_id"] != publication or marker["tool_call"] != {
                "type": "stream_publication", "name": "stream.publish", "call_id": publication,
                "arguments": {"model_effect_id": model["effect_id"]}}):
        raise ValueError("Expected the live publication marker for this stream")
    observation = model["result"]
    events = observation["raw_evidence"]
    if (observation["schema"] != "plaino.streaming.observation/1"
            or observation["status"] != "completed" or observation["terminal_status"] != "completed"
            or observation.get("error") is not None or type(events) is not list or not events
            or events[-1]["type"] != "response.completed"
            or any(event["type"] in ("response.completed", "response.failed", "response.incomplete",
                                     "response.cancelled", "error") for event in events[:-1])):
        raise ValueError("Expected a single completed stream terminal")
    response = events[-1]["response"]
    parent = observation["response_id"]
    if parent != response["id"]:
        raise ValueError("Stream response identity mismatch")
    limits_type = NumberedStreamingTurnLimits if "first_sequence" in bounds else StreamingTurnLimits
    if type(bounds) is not dict or set(bounds) != {field.name for field in fields(limits_type)}:
        raise ValueError("Expected the complete recorded stream limits")
    limits = limits_type(**bounds)
    adapter = ResponsesEventAdapter(parent, origin=model["effect_id"], turn=turn_id, limits=EventOutputLimits(
        max_events=limits.max_events, max_event_chars=min(limits.max_event_chars, limits.max_raw_evidence_chars),
        max_total_chars=limits.max_raw_evidence_chars, max_depth=limits.max_depth, max_nodes=limits.max_nodes))
    output_events = output_chars = 0
    for index, event in enumerate(events):
        if isinstance(limits, NumberedStreamingTurnLimits):
            sequence = event.get("sequence_number")
            if type(sequence) is not int or sequence != limits.first_sequence + index:
                raise ValueError("Stream sequence discontinuity")
        outputs = adapter.feed(event)
        output_events += len(outputs)
        output_chars += sum(len(item.event.text or "") for item in outputs)
        if output_events > limits.max_output_events or output_chars > limits.max_output_chars:
            raise ValueError("Stream exceeds recorded output budget")
    return response


def _sole_call(response, call):
    output = response["output"]
    if response["status"] != "completed" or response.get("error") is not None or type(output) is not list:
        raise ValueError("Expected a completed response")
    if any(item["type"] not in ("reasoning", "message", "function_call")
           or item.get("status", "completed") != "completed" for item in output):
        raise ValueError("Unsupported or incomplete response output")
    _validate_messages(output)
    proposed, = [item for item in output if item["type"] == "function_call"]
    if (not _equal(proposed, call) or call["name"] != "read_file" or call["status"] != "completed"
            or type(call["arguments"]) is not str):
        raise ValueError("Expected the exact completed read_file call")
    if "id" in call:
        _identity(call["id"])


def _round(row, session_id, turn_id, effect_id, call):
    if (type(row["id"]) is not int or row["id"] < 1 or row["session_id"] != session_id
            or row["turn_id"] != turn_id or row["status"] != "needs_reconciliation"
            or row["response"] is not None):
        raise ValueError("Expected the active recovery page row")
    proposal = row["request"]
    stream = proposal.get("schema") == "plaino.streaming.proposal/1"
    if stream and (type(proposal["max_tool_rounds"]) is not int or proposal["max_tool_rounds"] < 1):
        raise ValueError("Expected a stream with tool continuation enabled")
    wrapped = stream or proposal.get("schema") == "plaino.session.proposal/1"
    request = proposal["request"] if wrapped else proposal
    if wrapped and (not stream or "context" in proposal):
        context = proposal["context"]
        binding = ConversationBinding(**context["binding"])
        if (context["schema"] != "plaino.conversation.submission/1" or binding.session_scope != session_id
                or set(context["request"]) != {"model", "input", "instructions"}
                or not _wire(context["request"], {key: value for key, value in request.items()
                                                 if key not in ("tools", "stream")})):
            raise ValueError("Prepared submission differs from the initial request")
    effects = row["effects"]
    if (type(effects) is not list or len(effects) != (3 if stream else 2)
            or len({_identity(effect["effect_id"]) for effect in effects}) != len(effects)
            or len({effect["call_id"] for effect in effects}) != len(effects)):
        raise ValueError("Expected only the first round and one pending read")
    model, pending = effects[0], effects[-1]
    recorded = model["tool_call"]["arguments"]
    if not _wire(recorded, request):
        raise ValueError("The recorded Responses attempt differs from the proposal")
    model_call = f"{turn_id}:model:0"
    if (model["status"] != "observed" or model["call_id"] != model_call
            or not _equal(model["tool_call"], {
                "type": "model_request", "name": "responses.stream" if stream else "responses.create",
                "call_id": model_call, "arguments": request})
            or set(request) - {"model", "input", "instructions", "tools", "stream"}
            or type(request["input"]) is not list or not request["input"]
            or (request.get("stream") is not True if stream else "stream" in request)
            or ("instructions" in request and type(request["instructions"]) is not str)):
        raise ValueError("Expected the recorded initial Responses request")
    if stream:
        response = _stream_response(effects[1], model, turn_id, proposal["limits"])
    else:
        if model["result"]["type"] != "model_response":
            raise ValueError("Expected an observed Responses result")
        response = model["result"]["response"]
    _sole_call(response, call)
    if (pending["effect_id"] != effect_id or pending["status"] != "unknown"
            or pending["result"] is not None or pending["call_id"] != _identity(call["call_id"])
            or not _equal(pending["tool_call"], call)):
        raise ValueError("Expected a matching pending effect")
    return request, _identity(response["id"]), stream


def measure_read_continuation(
    row: dict, *, session_id: str, turn_id: str, effect_id: str, call: dict,
    reviewed: dict, reviewed_max_bytes: int, max_post_bytes: int,
    presentation: AnswerContinuation | None = None,
) -> ReadContinuation:
    """Forecast POST two without granting or sending. Use the runner's answer adapter, if any."""
    if type(max_post_bytes) is not int or max_post_bytes <= 0:
        raise ValueError("max_post_bytes must be a positive integer")
    if presentation is not None and type(presentation) is not AnswerContinuation:
        raise ValueError("Expected an AnswerContinuation or None")
    for identity in (session_id, turn_id, effect_id):
        _identity(identity)
    try:
        request, parent, stream = _round(row, session_id, turn_id, effect_id, call)
        arguments = json.loads(call["arguments"], object_pairs_hook=_pairs)
        _review(arguments, reviewed, reviewed_max_bytes)
        registry = ToolRegistry()
        registry.register_many((tool["name"], tool["description"], tool["parameters"], lambda **args: None)
                               for tool in request["tools"])
        if not _wire({"tools": request["tools"]}, {"tools": registry.specifications()}):
            raise ValueError("Expected complete WorldTools definitions")
        definition, = [tool for tool in request["tools"] if tool["name"] == "read_file"]
        _arguments(arguments, definition["parameters"])
        followup = {"model": request["model"], "previous_response_id": parent, "tools": request["tools"]}
        if "instructions" in request:
            followup["instructions"] = request["instructions"]
        if presentation is not None and stream:
            if row["request"]["max_tool_rounds"] != 1:
                raise ValueError("AnswerContinuation requires one tool round")
            followup["stream"] = True

        def size(result):
            output = {"type": "function_call_output", "call_id": call["call_id"], "output": _encode(result)}
            payload = {**followup, "input": [output]}
            if presentation is not None:
                payload = presentation.validate_request(payload, streaming=stream)
            return len(ResponsesClient._body(payload, stream))

        return ReadContinuation(session_id, turn_id, effect_id, call["call_id"], parent, stream,
                                max_post_bytes, size(reviewed), size(_refusal("no_grant")))
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, RecursionError, TurnError):
        raise ValueError("Invalid or unsupported reviewed read continuation") from None
