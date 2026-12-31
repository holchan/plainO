"""Compare retained Responses input items without resolving a dropped stream."""

from dataclasses import asdict, dataclass, replace
import inspect
import json
from typing import Protocol

from .context import ContextItem, Passage, Source
from .context_request import _json_string_chunks, _same_json, prepare_context_request
from .conversation_context import ConversationBinding
from .event_output import EventOutputLimits, adapt_response_events
from .store import TurnStore
from .stream_readback import StreamReadback, _identifier, _stream_attempt
from .streaming_turn import NumberedStreamingTurnLimits, StreamingTurnLimits, _response_identity


class InputPageReader(Protocol):
    def __call__(self, response_id: str, *, after: str | None, limit: int, order: str) -> dict: ...


@dataclass(frozen=True, slots=True)
class ResponseInputComparison:
    """Remote item count and first differing zero-based position, never message bodies."""

    response_id: str
    effect_id: str
    evidence_effect_id: str
    publication_effect_id: str
    item_count: int
    first_difference: int | None

    @property
    def matched(self) -> bool:
        return self.first_difference is None


def _message(item, *, remote):
    fields = {"role", "content"}
    if remote:
        fields.update(("id", "type", "status"))
    if (type(item) is not dict or item.keys() - fields
            or item.get("role") not in ("user", "assistant")
            or item.get("type", "message") != "message"
            or item.get("status", "completed") != "completed"):
        raise ValueError("Expected a text input message")
    content = item.get("content")
    if type(content) is str:
        return item["role"], (content,)
    if type(content) is not list or not content:
        raise ValueError("Expected nonempty input_text parts")
    for part in content:
        if (type(part) is not dict or part.keys() != {"type", "text"}
                or part["type"] != "input_text" or type(part["text"]) is not str):
            raise ValueError("Unsupported input content")
    return item["role"], tuple(part["text"] for part in content)


def _check_diagnostic(diagnostic, response_id, turn_id, effect_id, limits):
    raw = diagnostic["raw_evidence"]
    variant = NumberedStreamingTurnLimits if "first_sequence" in limits else StreamingTurnLimits
    budget = variant(**limits)
    if (diagnostic["schema"] != "plaino.streaming.observation/1" or type(raw) is not list
            or not _same_json(asdict(budget), limits)):
        raise ValueError("Expected retained stream evidence")
    bounds = EventOutputLimits(budget.max_events, budget.max_event_chars, budget.max_raw_evidence_chars,
                               budget.max_depth, budget.max_nodes)
    outputs = adapt_response_events(raw, response_id=response_id, turn=turn_id, origin=effect_id, limits=bounds)
    if isinstance(budget, NumberedStreamingTurnLimits):
        for expected, event in enumerate(raw, start=budget.first_sequence):
            sequence = event.get("sequence_number")
            if type(sequence) is not int or sequence != expected:
                raise ValueError("Invalid retained stream sequence")
    if (not any(_response_identity(event) == response_id for event in raw)
            or len(outputs) > budget.max_output_events
            or sum(len(output.event.text or "") for output in outputs) > budget.max_output_chars
            or not _same_json(diagnostic["output_events"], [asdict(output) for output in outputs])):
        raise ValueError("Conflicting stream evidence")


def _check_prepared(context, session_id, request, max_bytes):
    binding = ConversationBinding(**context["binding"])
    origins, entries = context["origins"], context["provenance"]
    if (context["schema"] != "plaino.conversation.submission/1" or binding.session_scope != session_id
            or type(origins) is not list or type(entries) is not list or not 0 < len(origins) == len(entries) <= 4096
            or origins[-1] != "current_input" or origins.count("current_input") != 1
            or not _same_json(context["request"], {key: value for key, value in request.items() if key != "stream"})):
        raise ValueError("Invalid prepared submission")
    groups = ("governing", "selected", "required_effect", "recent", "current_input")
    items = []
    group = cursor = input_index = 0
    for origin, entry in zip(origins, entries, strict=True):
        group = groups.index(origin, group)
        source = Source(**entry["source"])
        kind = ("instruction", "evidence", "evidence", "message", "message")[group]
        if origin == "governing":
            if source.scope != binding.project_scope:
                raise ValueError("Invalid governing source")
            source = replace(source, scope=session_id)
            end = cursor + entry["end"] - entry["start"]
            text = request["instructions"][cursor:end]
            cursor = end + 2
        else:
            text = request["input"][input_index]["content"][0]["text"]
            input_index += 1
            if origin == "required_effect" and source.scope not in (binding.project_scope, session_id):
                raise ValueError("Invalid required effect scope")
            if kind == "evidence":
                text = json.loads(text)["text"]
        items.append(ContextItem(kind, Passage(source, entry["start"], entry["end"], text)))
    rebuilt = prepare_context_request(session_id, items, model=request["model"], max_items=4096, max_bytes=max_bytes)
    if items[-1] in items[:-1] or not _same_json(rebuilt.payload, context["request"]):
        raise ValueError("Input differs from provenance")
    for entry, expected in zip(entries, rebuilt.provenance, strict=True):
        record = dict(asdict(expected), request_path=list(expected.request_path))
        if expected.kind == "instruction":
            record["source"]["scope"] = binding.project_scope
        if not _same_json(entry, record):
            raise ValueError("Misaligned request provenance")


def _check_proposal(store, turn, max_bytes):
    journal = store.event_page(turn["session_id"], turn_id=turn["turn_id"],
                              limit=max_bytes, max_bytes=max_bytes)
    events = journal["rows"]
    if (not journal["exhausted"] or not events or events[0]["type"] != "proposal"
            or events[0]["effect_id"] is not None or not _same_json(events[0]["data"], turn["request"])
            or any(event["type"] == "proposal" for event in events[1:])):
        raise ValueError("Missing or conflicting stream proposal event")


def _selection(store, readback, window):
    for name in ("response_id", "call_id", "evidence_call_id", "evidence_effect_id"):
        _identifier(name, getattr(readback, name))
    turn, model, evidence, response_id = _stream_attempt(
        store, session_id=readback.session_id, turn_id=readback.turn_id,
        effect_id=readback.effect_id, **window,
    )
    if (turn["response"] is not None or len(turn["effects"]) != 3
            or readback.local_status != "unknown" or readback.response_id != response_id
            or readback.call_id != model["call_id"] or readback.evidence_call_id != evidence["call_id"]
            or readback.evidence_effect_id != evidence["effect_id"]
            or type(readback.observation) is not dict or readback.observation.get("id") != response_id):
        raise ValueError("Readback does not identify one pending stream")

    first, publication, last = turn["effects"]
    turn_id = turn["turn_id"]
    if (first is not model or last is not evidence or publication["status"] != "unknown"
            or publication["tool_call"].get("arguments") != {"model_effect_id": model["effect_id"]}
            or evidence["result"] != {"type": "stream_evidence_recorded"}):
        raise ValueError("Expected a linked unpublished first round")
    for effect, kind, name, suffix in (
        (model, "model_request", "responses.stream", "model:0"),
        (publication, "stream_publication", "stream.publish", "publication"),
        (evidence, "stream_evidence", "stream.evidence", "evidence:" + evidence["effect_id"]),
    ):
        _identifier("effect_id", effect["effect_id"])
        call = effect["tool_call"]
        if (effect["call_id"] != f"{turn_id}:{suffix}" or call.get("call_id") != effect["call_id"]
                or call.get("type") != kind or call.get("name") != name):
            raise ValueError("Inconsistent stream call identity")

    proposal = turn["request"]
    request = model["tool_call"].get("arguments")
    if (proposal.get("schema") != "plaino.streaming.proposal/1" or type(proposal.get("limits")) is not dict
            or proposal.get("include_usage_details", True) is not True
            or proposal.keys() - {"schema", "limits", "request", "context", "include_usage_details"}
            or type(request) is not dict or request.keys() - {"model", "input", "instructions", "stream"}
            or request.get("stream") is not True or type(request.get("instructions", "")) is not str
            or not _same_json(proposal.get("request"), request)):
        raise ValueError("Expected matching no-tool streaming requests")
    _identifier("model", request.get("model"))
    _check_proposal(store, turn, window["max_bytes"])
    try:
        _check_diagnostic(evidence["tool_call"]["arguments"]["observation"], response_id,
                          turn_id, model["effect_id"], proposal["limits"])
        if "context" in proposal:
            _check_prepared(proposal["context"], readback.session_id, request, window["max_bytes"])
    except (KeyError, IndexError, TypeError, ValueError, RecursionError):
        raise ValueError("Invalid retained stream evidence or prepared submission") from None
    items = request.get("input")
    if type(items) is not list or not items:
        raise ValueError("Expected a chat input list")
    messages = [_message(item, remote=False) for item in items]
    if messages[-1][0] != "user" or not any(part.strip() for part in messages[-1][1]):
        raise ValueError("Expected a final user question")
    return turn, messages


def _charge_page(value, remaining, depth=0):
    """Charge compact UTF-8 JSON before expanding any potentially large part list."""
    if depth > 5:
        raise ValueError("Unsupported input page nesting")
    if type(value) in (list, dict):
        remaining -= 2 + max(0, len(value) - 1)
        if type(value) is dict:
            for key in value:
                if type(key) is not str:
                    raise ValueError("Invalid input page key")
                remaining = _charge_page(key, remaining - 1, depth + 1)
            value = value.values()
        for child in value:
            remaining = _charge_page(child, remaining, depth + 1)
    elif type(value) is str:
        for chunk in _json_string_chunks(value):
            remaining -= len(chunk.encode("utf-8"))
            if remaining < 0:
                break
    elif value is None or type(value) is bool:
        remaining -= 5 if value is False else 4
    else:
        raise ValueError("Unsupported input page value")
    if remaining < 0:
        raise ValueError("Input pages exceed max_input_bytes")
    return remaining


def _validate_page(page, response_id, after, limit):
    if inspect.iscoroutine(page) and inspect.getcoroutinestate(page) == inspect.CORO_CREATED:
        page.close()
    if type(page) is not dict:
        raise TypeError("Expected a synchronous input list page")
    required = {"object", "data", "first_id", "last_id", "has_more"}
    if (len(page) > 8 or not required <= page.keys() or page.keys() - required - {"order", "after", "response_id"}
            or page["object"] != "list" or type(page["has_more"]) is not bool
            or page.get("response_id", response_id) != response_id
            or page.get("order", "asc") != "asc" or page.get("after", after) != after
            or type(page["data"]) is not list or len(page["data"]) > limit):
        raise ValueError("Invalid ascending input list page or item limit exceeded")
    items = page["data"]
    if not items:
        if page["has_more"] or page["first_id"] is not None or page["last_id"] is not None:
            raise ValueError("Invalid empty input page")
    elif (type(items[0]) is not dict or type(items[-1]) is not dict
          or page["first_id"] != items[0].get("id") or page["last_id"] != items[-1].get("id")):
        raise ValueError("Inconsistent input page cursors")


def compare_response_inputs(
    store: TurnStore, readback: StreamReadback, *, read_page: InputPageReader,
    limit: int, max_effects: int, max_bytes: int, max_pages: int, max_items: int,
    max_input_bytes: int, after_id: int = 0, upper_id: int | None = None,
) -> ResponseInputComparison:
    """Compare one complete ascending list. The caller serializes session work."""
    if not isinstance(readback, StreamReadback) or not callable(read_page):
        raise TypeError("Expected a StreamReadback and a synchronous page reader")
    for name, value in (("max_pages", max_pages), ("max_items", max_items),
                        ("max_input_bytes", max_input_bytes)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    window = dict(limit=limit, max_effects=max_effects, max_bytes=max_bytes,
                  after_id=after_id, upper_id=upper_id)
    turn, expected = _selection(store, readback, window)
    if len(expected) > max_items:
        raise ValueError("Input pages exceed max_items")
    seen = set()
    after = difference = None
    remaining = max_input_bytes
    for page_index in range(max_pages):
        page_limit = min(limit, 100, max_items - len(seen))
        page = read_page(readback.response_id, after=after, limit=page_limit, order="asc")
        _validate_page(page, readback.response_id, after, page_limit)
        try:
            remaining = _charge_page(page, remaining)
        except UnicodeError:
            raise ValueError("Invalid UTF-8 input page") from None
        for item in page["data"]:
            message = _message(item, remote=True)
            identity = _identifier("input item id", item.get("id"))
            if identity in seen:
                raise ValueError("Repeated input item id")
            index = len(seen)
            if difference is None and (index >= len(expected) or message != expected[index]):
                difference = index
            seen.add(identity)
        if not page["has_more"]:
            break
        if len(seen) == max_items or not remaining or page_index + 1 == max_pages:
            raise ValueError("Insufficient budget for remaining input pages")
        after = page["last_id"]
    if difference is None and len(seen) < len(expected):
        difference = len(seen)
    current, _ = _selection(store, readback, window)
    if not _same_json(current, turn):
        raise ValueError("Stream attempt changed during input comparison")
    return ResponseInputComparison(readback.response_id, readback.effect_id,
                                   readback.evidence_effect_id, turn["effects"][1]["effect_id"],
                                   len(seen), difference)
