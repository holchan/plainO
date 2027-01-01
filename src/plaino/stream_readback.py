"""Inspect saved direct responses and unresolved streamed model attempts explicitly."""

from dataclasses import asdict, dataclass, replace
import hashlib
import json
from typing import Protocol

from .context import ContextItem, Passage, Source
from .context_request import prepare_context_request
from .event_output import EventOutputLimits, adapt_response_events
from .providers import ProviderCapabilities, UnsupportedCapability
from .recovery import _same_json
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


@dataclass(frozen=True, slots=True)
class PreparedResponseReadback:
    """Detached direct receipt identity, original status and separate remote evidence."""

    session_id: str
    turn_id: str
    effect_id: str
    call_id: str
    local_status: str
    response_id: str
    local_fingerprint: str
    observation: dict


def _fingerprint(turn: object) -> str:
    encoded = json.dumps(turn, ensure_ascii=False, sort_keys=True, allow_nan=False,
                         separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _prepared_provenance(context: dict, max_bytes: int) -> None:
    try:
        origins, provenance, request = context["origins"], context["provenance"], context["request"]
        groups = ("governing", "selected", "required_effect", "recent", "current_input")
        if (type(origins) is not list or type(provenance) is not list
                or not 0 < len(origins) == len(provenance) <= 4096 or origins[-1] != "current_input"):
            raise ValueError("Missing preparation provenance")
        items, projected, group = [], [], 0
        for index, (origin, entry) in enumerate(zip(origins, provenance, strict=True)):
            group = groups.index(origin, group)
            kind = ("instruction", "evidence", "evidence", "message", "message")[group]
            source = Source(**entry["source"])
            text = request
            for part in entry["request_path"]:
                text = text[part]
            text = text[entry["request_start"]:entry["request_end"]]
            text = json.loads(text)["text"] if kind == "evidence" else text
            passage = Passage(source, entry["start"], entry["end"], text)
            scope = context["binding"]["session_scope"]
            if ((origin == "governing" and source.scope != context["binding"]["project_scope"])
                    or (origin == "required_effect" and source.scope not in (scope, context["binding"]["project_scope"]))
                    or (origin in ("recent", "current_input") and source.scope != scope)
                    or (origin == "current_input" and (index != len(origins) - 1 or source.role != "user"
                        or any(item.passage.source == source and item.passage.start == passage.start
                               and item.passage.end == passage.end for item in items)))):
                raise ValueError("Invalid preparation source binding")
            items.append(ContextItem(kind, passage))
            projected.append(ContextItem(kind, replace(passage, source=replace(source, scope=scope)))
                             if kind == "instruction" else items[-1])
        rebuilt = prepare_context_request(scope, projected, model=request["model"],
                                           max_items=4096, max_bytes=max_bytes)
        expected = [asdict(replace(entry, source=item.passage.source, request_path=list(entry.request_path)))
                    for entry, item in zip(rebuilt.provenance, items, strict=True)]
        if _fingerprint(expected) != _fingerprint(provenance) or rebuilt.payload != request:
            raise ValueError("Preparation differs from captured request")
    except (KeyError, IndexError, TypeError, ValueError, UnicodeError) as error:
        raise ValueError("Invalid saved preparation provenance") from error


def _prepared_attempt(store: TurnStore, *, session_id: str, turn_id: str, effect_id: str,
                      limit: int, max_effects: int, max_bytes: int, after_id: int,
                      upper_id: int | None) -> tuple[dict, dict, dict]:
    for name, value in (("session_id", session_id), ("turn_id", turn_id), ("effect_id", effect_id)):
        _identifier(name, value)
    page = store.recovery_page(session_id, limit=limit, max_effects=max_effects,
                               max_bytes=max_bytes, after_id=after_id, upper_id=upper_id)
    turns = [row for row in page["rows"]
             if row["turn_id"] == turn_id and row["session_id"] == session_id]
    if len(turns) != 1:
        raise ValueError("Expected one matching prepared turn in the recovery page")
    turn = turns[0]
    proposal, effects = turn["request"], turn["effects"]
    if (turn["response"] is not None or type(proposal) is not dict
            or proposal.get("schema") != "plaino.session.proposal/1" or len(effects) != 1):
        raise ValueError("Expected a single unpublished prepared model request")
    context, request = proposal.get("context"), proposal.get("request")
    if (type(context) is not dict or context.get("schema") != "plaino.conversation.submission/1"
            or type(context.get("binding")) is not dict
            or context["binding"].get("session_scope") != session_id
            or type(request) is not dict or context.get("request") != request
            or type(request.get("input")) is not list
            or ("instructions" in request and type(request["instructions"]) is not str)
            or any(key in request for key in ("tools", "tool_choice", "previous_response_id", "conversation"))
            or request.get("stream", False) is not False):
        raise ValueError("Expected a tool-free direct request with matching session binding")
    _identifier("project_scope", context["binding"].get("project_scope"))
    _identifier("model", request.get("model"))
    revision = context["binding"].get("authority_revision")
    if type(revision) is not int or revision < 0:
        raise ValueError("Expected a valid prepared authority revision")
    _prepared_provenance(context, max_bytes)
    model = effects[0]
    call, result = model["tool_call"], model["result"]
    if (model["effect_id"] != effect_id or model["status"] != "observed"
            or type(call) is not dict or call.get("type") != "model_request"
            or call.get("name") != "responses.create" or model["call_id"] != f"{turn_id}:model:0"
            or type(call.get("arguments")) is not dict or call["arguments"] != request
            or type(result) is not dict or result.get("type") != "model_response"):
        raise ValueError("Expected the matching observed responses.create model_response")
    _check_call(model)
    response = result.get("response")
    if (type(response) is not dict or type(response.get("status")) is not str
            or response["status"] not in ("queued", "in_progress")
            or type(response.get("output")) is not list or response["output"]
            or response.get("error") is not None or response.get("incomplete_details") is not None):
        raise ValueError("Expected an empty queued or in_progress model_response")
    _identifier("response_id", response.get("id"))
    try:
        _direct_observation(response, response["id"])
    except ResponsesProtocolError as error:
        raise ValueError("Invalid saved queue acknowledgement") from error
    return turn, model, response


def _response_links(value: object, response_id: str) -> None:
    if type(value) is list:
        for part in value:
            _response_links(part, response_id)
    elif type(value) is dict:
        if "response_id" in value and value["response_id"] != response_id:
            raise ValueError("Conflicting response link")
        for field in ("error", "output", "content", "summary"):
            _response_links(value.get(field), response_id)


def _direct_observation(value: object, response_id: str) -> dict:
    if type(value) is not dict or value.get("id") != response_id:
        raise ResponsesProtocolError("Inspection response identity mismatch")
    status, output, error = value.get("status"), value.get("output"), value.get("error")
    if (type(status) is not str or status not in ("queued", "in_progress", "completed", "failed", "cancelled")
            or type(output) is not list or value.get("incomplete_details") is not None
            or (status != "failed" and error is not None)
            or (status == "failed" and (type(error) is not dict or any(
                type(error.get(key)) is not str or not error[key].strip() for key in ("code", "message"))))):
        raise ResponsesProtocolError("Unusable direct inspection status or conflicting fields")
    try:
        _response_links(value, response_id)
        if (value.get("tools") not in (None, []) or value.get("tool_choice") not in (None, "auto", "none")
                or any(value.get(field) is not None for field in ("previous_response_id", "conversation", "parent_response_id"))):
            raise ValueError("Conflicting tool or parent fields")
        usage = value.get("usage")
        if usage is not None:
            if type(usage) is not dict or type(usage.get("input_tokens_details", {})) not in (dict, type(None)):
                raise ValueError("Invalid usage containers")
            counters = [usage.get("input_tokens"), usage.get("output_tokens"),
                        (usage.get("input_tokens_details") or {}).get("cached_tokens")]
            if any(counter is not None and (type(counter) is not int or counter < 0) for counter in counters):
                raise ValueError("Invalid usage counters")
        identifiers = [_identifier("item id", item["id"]) for item in output if type(item) is dict and "id" in item]
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("Duplicate output identity")
    except (ValueError, RecursionError) as error:
        raise ResponsesProtocolError("Conflicting direct response evidence") from error
    _inspection_output(output, status)
    try:
        return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8"))
    except (TypeError, ValueError, UnicodeError) as error:
        raise ResponsesProtocolError("Inspection must be Unicode JSON evidence") from error


def _inspection_output(output: list, status: str) -> None:
    allowed_states = ("completed", "in_progress", "incomplete") if status in ("queued", "in_progress") else ("completed",)
    for item in output:
        if type(item) is not dict or item.get("status", "completed") not in allowed_states:
            raise ResponsesProtocolError("Unfinished or invalid direct output item")
        if type(item) is dict and item.get("type") == "reasoning":
            for field, kind in (("summary", "summary_text"), ("content", "reasoning_text")):
                parts = item.get(field, [] if field == "content" else None)
                if (type(parts) is not list or any(type(part) is not dict or part.get("type") != kind
                        or type(part.get("text")) is not str or part.get("status", "completed") not in allowed_states
                        for part in parts)):
                    raise ResponsesProtocolError("Unusable direct inspection reasoning content")
            continue
        if (type(item) is not dict or item.get("type") != "message"
                or item.get("role") != "assistant"
                or type(item.get("content")) is not list):
            raise ResponsesProtocolError("Direct inspection requires assistant messages without calls")
        for part in item["content"]:
            if (type(part) is not dict or part.get("type") not in ("output_text", "refusal")
                    or part.get("status", "completed") not in allowed_states
                    or type(part.get("text" if part["type"] == "output_text" else "refusal")) is not str):
                raise ResponsesProtocolError("Unusable direct inspection message content")


def inspect_prepared_response(
    store: TurnStore, provider: InspectionProvider, *, session_id: str, turn_id: str,
    effect_id: str, limit: int, max_effects: int, max_bytes: int,
    after_id: int = 0, upper_id: int | None = None,
) -> PreparedResponseReadback:
    """Look up one retained queued direct response, without writes, polling or publication."""
    turn, model, response = _prepared_attempt(
        store, session_id=session_id, turn_id=turn_id, effect_id=effect_id, limit=limit,
        max_effects=max_effects, max_bytes=max_bytes, after_id=after_id, upper_id=upper_id,
    )
    local_fingerprint = _fingerprint(turn)
    capabilities = getattr(provider, "capabilities", None)
    inspect = getattr(provider, "inspect_response", None)
    if (not isinstance(capabilities, ProviderCapabilities) or not capabilities.outcome_inspection
            or not callable(inspect)):
        raise UnsupportedCapability("outcome_inspection")
    observation = _direct_observation(inspect(response["id"]), response["id"])
    return PreparedResponseReadback(session_id, turn_id, effect_id, model["call_id"],
                                    response["status"], response["id"], local_fingerprint, observation)


def prepare_direct_reconciliation(
    store: TurnStore, readback: PreparedResponseReadback, *, readback_id: str, actor: str, decision: str,
    limit: int, max_effects: int, max_bytes: int, after_id: int = 0, upper_id: int | None = None,
) -> dict:
    """Recheck a direct receipt and draft text-free evidence for TurnRunner.reconcile."""
    if not isinstance(readback, PreparedResponseReadback):
        raise TypeError("readback must be a PreparedResponseReadback")
    _identifier("readback_id", readback_id)
    _identifier("actor", actor)
    if type(decision) is not str or decision != "allow_new_turn":
        raise ValueError("Expected explicit allow_new_turn decision")
    turn, model, response = _prepared_attempt(
        store, session_id=readback.session_id, turn_id=readback.turn_id, effect_id=readback.effect_id,
        limit=limit, max_effects=max_effects, max_bytes=max_bytes, after_id=after_id, upper_id=upper_id,
    )
    if (readback.call_id != model["call_id"] or readback.local_status != response["status"]
            or readback.response_id != response["id"] or readback.local_fingerprint != _fingerprint(turn)):
        raise ValueError("Readback no longer matches the recorded direct attempt")
    observation = _direct_observation(readback.observation, response["id"])
    if observation["status"] not in ("completed", "failed", "cancelled"):
        raise ValueError("Expected a terminal provider status")
    draft = {
        "session_id": readback.session_id, "turn_id": readback.turn_id, "effect_ids": [],
        "provider": {"response_id": response["id"], "status": observation["status"], "readback_id": readback_id},
        "publication": {"status": "not_published"}, "authority": {"actor": actor, "decision": decision},
    }
    if len(json.dumps(draft, ensure_ascii=False, separators=(",", ":")).encode("utf-8")) > 65536:
        raise ValueError("Reconciliation exceeds 64 KiB")
    return draft


def _continuation_stream(observation: dict, response_id: str, turn_id: str, effect_id: str,
                         limits: EventOutputLimits, call: dict | None, previous_id: str | None) -> list:
    events = observation.get("raw_evidence")
    complete = call is not None
    if (observation.get("schema") != "plaino.streaming.observation/1"
            or observation.get("response_id") != response_id or type(events) is not list or not events
            or observation.get("status") not in (("completed",) if complete else ("partial", "failed"))
            or observation.get("terminal_status") != ("completed" if complete else None)
            or (complete and observation.get("error") is not None)):
        raise ValueError("Unexpected retained stream observation")
    try:
        sources = adapt_response_events(events, response_id=response_id, origin=effect_id,
                                        turn=turn_id, limits=limits)
    except TypeError as error:
        raise ValueError("Invalid retained stream events") from error
    records = observation.get("output_events", [])
    if type(records) is not list or (records and not _same_json(records, [asdict(source) for source in sources])):
        raise ValueError("Retained output records differ from raw evidence")
    positions = {source.input_index: source for source in reversed(sources)}
    kinds, identified = {}, False
    for index, event in enumerate(events):
        response, item, kind = event.get("response", {}), event.get("item", {}), event["type"]
        source = positions[index]
        if "output_index" in event and (type(event["output_index"]) is not int or event["output_index"] < 0):
            raise ValueError("Invalid explicit output index")
        if (response.get("id", response_id) != response_id
                or response.get("previous_response_id", previous_id) != previous_id
                or event.get("response_id", response_id) != response_id):
            raise ValueError("Conflicting retained response identity")
        identified |= "id" in response or "response_id" in event
        _response_links(response, response_id)
        _response_links(item, response_id)
        for declaration in (event, item):
            if "call_id" in declaration and (call is None or declaration["call_id"] != call["call_id"]):
                raise ValueError("Unaccounted explicit call identity")
        arguments = kind.startswith("response.function_call_arguments.")
        family = kind.removeprefix("response.").partition(".")[0]
        if kind.startswith("response.") and not arguments and (
                "call" in family.split("_") or family.startswith(("tool_", "mcp_"))):
            raise ValueError("Unsupported tool event")
        occurrence = kind in ("response.output_item.added", "response.output_item.done")
        declared = item.get("type") if occurrence else None
        if arguments:
            declared = "function_call"
        elif kind.startswith(("response.output_text.", "response.refusal.")) or (
                kind in ("response.content_part.added", "response.content_part.done")
                and event["part"].get("type") in ("output_text", "refusal")):
            declared = "message"
        elif kind.startswith(("response.reasoning.", "response.reasoning_text.", "response.reasoning_summary_")):
            declared = "reasoning"
        if source.item_id is not None and declared is not None:
            if source.item_id in kinds and kinds[source.item_id] != declared:
                raise ValueError("Conflicting item kind")
            kinds[source.item_id] = declared
        if occurrence or arguments or "call_id" in event or "call_id" in item:
            if call is None:
                if kinds.get(source.item_id) not in ("message", "reasoning") or source.call_id is not None:
                    raise ValueError("Unsupported follow-up item")
            elif (source.item_id != call["id"] or type(source.output_index) is not int
                  or source.output_index != 0 or (occurrence and kinds.get(source.item_id) != "function_call")
                  or event.get("name", call["name"]) != call["name"]
                  or item.get("name", call["name"]) != call["name"]
                  or (kind.endswith(".done") and (arguments or (occurrence and item.get("status") == "completed"))
                      and (event if arguments else item).get("arguments") != call["arguments"])):
                raise ValueError("Retained event differs from dispatched function")
        _continuation_items(response.get("output", []), call, completed=kind == "response.completed")
        if kind in ("response.completed", "response.failed", "response.cancelled", "response.incomplete", "error"):
            if not complete or index != len(events) - 1 or kind != "response.completed":
                raise ValueError("Unexpected retained terminal")
        elif response.get("status") in ("completed", "failed", "cancelled", "incomplete"):
            raise ValueError("Unexpected terminal declaration")
    if not identified or (complete and events[-1]["type"] != "response.completed"):
        raise ValueError("Missing retained response identity or terminal")
    return events


def _continuation_items(items: object, call: dict | None, *, completed: bool = True) -> None:
    if type(items) is not list:
        raise ValueError("Expected response output list")
    for item in items:
        if type(item) is not dict:
            raise ValueError("Invalid output item")
        if call is not None:
            if completed or item.get("status") == "completed":
                matches = _same_json(items, [call])
            else:
                matches = (len(items) == 1 and item.get("id") == call["id"]
                    and item.get("status") == "in_progress" and type(item.get("arguments", "")) is str
                    and all(item.get(key, call[key]) == call[key] for key in ("type", "call_id", "name")))
            if not matches:
                raise ValueError("Initial output differs from dispatched function")
        elif item.get("type") not in ("message", "reasoning") or "call_id" in item:
            raise ValueError("Unsupported follow-up output")


def prepare_tool_continuation_reconciliation(
    store: TurnStore, readback: StreamReadback, *, tool_effect_id: str, tool_call_id: str,
    tool_readback_id: str, tool_outcome: str, readback_id: str, actor: str, decision: str,
    limit: int, max_effects: int, max_bytes: int, after_id: int = 0, upper_id: int | None = None,
) -> dict:
    """Prepare detached runner-only evidence; the caller verifies receipts and serializes work."""
    if not isinstance(readback, StreamReadback):
        raise TypeError("readback must be a StreamReadback")
    for name, value in (("tool_effect_id", tool_effect_id), ("tool_call_id", tool_call_id),
                        ("tool_readback_id", tool_readback_id), ("readback_id", readback_id), ("actor", actor)):
        _identifier(name, value)
    if type(tool_outcome) is not str or tool_outcome != "confirmed" or decision != "allow_new_turn":
        raise ValueError("Expected confirmed tool outcome and explicit allow_new_turn")
    turn, model, evidence, response_id = _stream_attempt(
        store, session_id=readback.session_id, turn_id=readback.turn_id, effect_id=readback.effect_id,
        limit=limit, max_effects=max_effects, max_bytes=max_bytes, after_id=after_id, upper_id=upper_id)
    remote = readback.observation
    if (readback.local_status != model["status"] or readback.call_id != model["call_id"]
            or readback.evidence_effect_id != evidence["effect_id"]
            or readback.evidence_call_id != evidence["call_id"] or readback.response_id != response_id
            or type(remote) is not dict or remote.get("id") != response_id
            or remote.get("status") not in ("completed", "failed", "cancelled")
            or (remote.get("status") != "failed" and remote.get("error") is not None)
            or remote.get("incomplete_details") is not None):
        raise ValueError("Expected a matching terminal stream readback")
    effects, proposal, turn_id = turn["effects"], turn["request"], turn["turn_id"]
    if (proposal.get("schema") != "plaino.streaming.proposal/1" or turn["response"] is not None
            or len(effects) != 5 or effects[3] is not model or effects[4] is not evidence):
        raise ValueError("Expected exactly one unpublished two-round tool turn")
    initial, publication, tool = effects[:3]
    identities = [("model_request", "responses.stream", f"{turn_id}:model:0", "observed"),
                  ("stream_publication", "stream.publish", f"{turn_id}:publication", "unknown"),
                  ("function_call", tool["tool_call"].get("name"), tool_call_id, "observed"),
                  ("model_request", "responses.stream", f"{turn_id}:model:1", "unknown"),
                  ("stream_evidence", "stream.evidence", f"{turn_id}:evidence:{evidence['effect_id']}", "observed")]
    for effect, identity in zip(effects, identities, strict=True):
        _identifier("effect_id", effect["effect_id"])
        _check_call(effect)
        if (effect["tool_call"].get("type"), effect["tool_call"].get("name"), effect["call_id"], effect["status"]) != identity:
            raise ValueError("Unexpected attempt identity or settlement")
    if (tool["effect_id"] != tool_effect_id or len({effect["call_id"] for effect in effects}) != 5
            or publication["tool_call"].get("arguments") != {"model_effect_id": initial["effect_id"]}
            or evidence["result"] != {"type": "stream_evidence_recorded"}):
        raise ValueError("Conflicting tool, publication or diagnostic link")
    request, call = proposal.get("request"), tool["tool_call"]
    if (type(request) is not dict or request.get("stream") is not True
            or type(request.get("input")) is not list or not request["input"]
            or "previous_response_id" in request or not _same_json(initial["tool_call"].get("arguments"), request)
            or type(proposal.get("max_tool_rounds")) is not int or proposal["max_tool_rounds"] < 1):
        raise ValueError("Invalid original tool request")
    _identifier("model", request.get("model"))
    for field in ("id", "name", "arguments"):
        _identifier(field, call.get(field))
    definitions = request.get("tools")
    if (call.get("status") != "completed" or type(definitions) is not list
            or sum(type(item) is dict and item.get("type") == "function" and item.get("name") == call["name"]
                   for item in definitions) != 1):
        raise ValueError("Expected one completed declared function")
    result = tool["result"]
    output, dispatch = result.get("result"), result.get("dispatch")
    if (type(output) is not dict or output.get("type") != "function_call_output"
            or output.get("call_id") != tool_call_id or type(output.get("output")) is not str
            or type(dispatch) is not dict or dispatch.get("phase") != "completed"
            or dispatch.get("handler_started") is not True or not _same_json(dispatch.get("result"), output)
            or dispatch.get("call") != {key: call[key] for key in ("call_id", "name", "arguments")}):
        raise ValueError("Expected a successful correlated dispatch")
    bounds = proposal.get("limits")
    if type(bounds) is not dict:
        raise ValueError("Missing original stream bounds")
    limits = EventOutputLimits(**{key: bounds[key] for key in ("max_events", "max_event_chars", "max_depth", "max_nodes")
                                 if key in bounds}, max_total_chars=bounds.get("max_raw_evidence_chars", 1_000_000))
    first_id = _identifier("initial response_id", initial["result"].get("response_id"))
    first = _continuation_stream(initial["result"], first_id, turn_id, initial["effect_id"], limits, call, None)
    terminal = first[-1].get("response", {})
    if (terminal.get("id") != first_id or terminal.get("status") != "completed"
            or terminal.get("error") is not None or terminal.get("incomplete_details") is not None
            or not _same_json(terminal.get("output"), [call])):
        raise ValueError("Expected the explicit completed initial function")
    continuation = {key: request[key] for key in ("model", "stream", "tools", "instructions") if key in request}
    continuation.update(previous_response_id=first_id, input=[output])
    if (not _same_json(model["tool_call"].get("arguments"), continuation) or first_id == response_id
            or remote.get("previous_response_id", first_id) != first_id):
        raise ValueError("Conflicting continuation request or receipt")
    diagnostic = evidence["tool_call"]["arguments"]["observation"]
    prefix = _continuation_stream(diagnostic, response_id, turn_id, model["effect_id"], limits, None, first_id)
    _response_links(remote, response_id)
    _continuation_items(remote.get("output"), None)
    for item in remote["output"]:
        if item["type"] == "message" and item.get("status") != "completed":
            raise ValueError("Unfinished terminal output item")
    try:
        _inspection_output(remote["output"], remote["status"])
    except ResponsesProtocolError as error:
        raise ValueError("Invalid terminal output content") from error
    if len(json.dumps(remote, ensure_ascii=False, allow_nan=False).encode("utf-8")) > max_bytes:
        raise ValueError("Provider readback exceeds byte bound")
    try:
        adapt_response_events([*prefix, {"type": "response." + remote["status"], "response": remote}],
                              response_id=response_id, origin=model["effect_id"], turn=turn_id,
                              limits=replace(limits, max_events=limits.max_events + 1,
                                             max_total_chars=limits.max_total_chars + max_bytes * 6,
                                             max_event_chars=max(limits.max_event_chars, max_bytes * 6)))
    except TypeError as error:
        raise ValueError("Invalid terminal readback") from error
    def reference(effect):
        return {"effect_id": effect["effect_id"], "call_id": effect["call_id"]}
    draft = {"session_id": turn["session_id"], "turn_id": turn_id,
             "effect_ids": [effect["effect_id"] for effect in effects if effect["status"] == "unknown"],
             "initial_model": {**reference(initial), "response_id": first_id},
             "tool": {**reference(tool), "readback_id": tool_readback_id, "outcome": tool_outcome},
             "provider": {**reference(model), "response_id": response_id, "status": remote["status"], "readback_id": readback_id},
             "diagnostic": reference(evidence), "publication": {**reference(publication), "status": "not_published"},
             "authority": {"actor": actor, "decision": decision}}
    if len(json.dumps(draft, ensure_ascii=False, separators=(",", ":")).encode("utf-8")) > 65536:
        raise ValueError("Reconciliation exceeds 64 KiB")
    return draft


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
    if status == "completed" and readback.observation.get("incomplete_details") is not None:
        raise ValueError("completed response declares incomplete details")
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
