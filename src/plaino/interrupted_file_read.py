"""Select recorded file evidence without resolving an interrupted stream."""

from dataclasses import asdict, dataclass
import hashlib
import json
import re
from types import SimpleNamespace

from .context import Passage, Source
from .event_output import EventOutputLimits, ResponsesEventAdapter
from .file_tools import _FileError, _parts
from .session import TurnError, _preflight_calls
from .store import TurnStore, _identifier, _stored_json
from .streaming_turn import NumberedStreamingTurnLimits, StreamingTurnLimits
from .telemetry import TurnTelemetry
from .tool_permissions import PermissionGrant, PermissionProposal
from .tools import ToolRegistry, _arguments
from .world_tools import _initial_request

@dataclass(frozen=True, slots=True)
class InterruptedFileRead:
    """Local correlation, not proof of the whole file or of remote delivery."""

    session_id: str
    turn_id: str
    read_effect_id: str
    call_id: str
    tool_name: str
    binding: str
    admission_effect_id: str
    publication_effect_id: str
    parent_effect_id: str
    parent_response_id: str
    followup_effect_id: str
    passage: Passage

def _canonical(value):
    """World scope encoding; distinguish JSON true, 1 and 1.0 in repeated facts."""
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"))

def _dispatch_output(attempt):
    call, observed = attempt["tool_call"], attempt["result"]
    output, dispatch = observed["result"], observed["dispatch"]
    if (set(observed) != {"result", "dispatch"}
            or set(output) != {"type", "call_id", "output"}
            or output["type"] != "function_call_output"
            or output["call_id"] != call["call_id"] or type(output["output"]) is not str
            or dispatch["phase"] not in ("completed", "failed")
            or dispatch["handler_started"] is not (dispatch["phase"] == "completed")
            or dispatch["call"] != {key: call[key] for key in ("call_id", "name", "arguments")}
            or dispatch["result"] != output):
        raise ValueError("Uncorrelated function dispatch")
    return output

def _events(observation, proposal, parent):
    variant = NumberedStreamingTurnLimits if "first_sequence" in proposal["limits"] else StreamingTurnLimits
    limits, identity, raw = variant(**proposal["limits"]), observation["response_id"], observation["raw_evidence"]
    if proposal["limits"] != asdict(limits) or type(raw) is not list:
        raise ValueError("Invalid stream limits or evidence")
    if identity is not None:
        _identifier("response_id", identity)
    adapter = ResponsesEventAdapter(identity or "response", limits=EventOutputLimits(
        max_events=limits.max_events, max_depth=limits.max_depth, max_nodes=limits.max_nodes,
        max_event_chars=min(limits.max_event_chars, limits.max_raw_evidence_chars),
        max_total_chars=limits.max_raw_evidence_chars))
    telemetry = TurnTelemetry(clock=lambda: 0, include_usage_details=proposal.get("include_usage_details", False))
    count = chars = 0
    for index, event in enumerate(raw):
        if adapter.response_status != "in_progress":
            raise ValueError("Evidence after a terminal event")
        if isinstance(limits, NumberedStreamingTurnLimits) and (
                type(event.get("sequence_number")) is not int or event["sequence_number"] != limits.first_sequence + index):
            raise ValueError("Invalid stream sequence")
        outputs = adapter.feed(event)
        response = event.get("response", {})
        if (any(value not in (None, identity) for value in (event.get("response_id"), response.get("id")))
                or any(value not in (None, parent) for value in (
                    event.get("previous_response_id"), response.get("previous_response_id")))):
            raise ValueError("Conflicting stream identity or parent")
        if event["type"] in ("response.completed", "response.incomplete") and (
                not response.get("id") or type(response.get("output")) is not list
                or response.get("error") is not None or event["type"] == "response.completed"
                and response.get("incomplete_details") is not None):
            raise ValueError("Invalid terminal snapshot")
        telemetry.record(event)
        count += len(outputs)
        chars += sum(len(output.event.text or "") for output in outputs)
        if (outputs[0].disposition != "accepted" or count > limits.max_output_events
                or chars > limits.max_output_chars):
            raise ValueError("Late or over-budget parent event")
    return telemetry.snapshot()

def _parent_response(effect, proposal):
    observation, raw = effect["result"], effect["result"]["raw_evidence"]
    measured = _events(observation, proposal, effect["tool_call"]["arguments"].get("previous_response_id"))
    response = raw[-1]["response"]
    if (observation["schema"] != "plaino.streaming.observation/1" or observation["error"] is not None
            or observation.get("cleanup_error") is not None or observation["status"] != "completed"
            or observation["terminal_status"] != "completed" or raw[-1]["type"] != "response.completed"
            or response["id"] != _identifier("response_id", observation["response_id"])
            or any(_canonical(observation["telemetry"][key]) != _canonical(measured[key])
                   for key in ("status", "usage", "event_count", "event_counts"))):
        raise ValueError("Expected a completed stream parent")
    for item in response["output"]:
        _identifier("output item id", item["id"])
        if item.get("type") == "custom_tool_call" or (item.get("type") == "message" and (
                item.get("role") != "assistant" or item.get("status") != "completed")):
            raise ValueError("Invalid streamed tool batch")
    return response

def _models(turn, followup_id):
    proposal, effects, turn_id = turn["request"], turn["effects"], turn["turn_id"]
    initial, publication = effects[:2]
    marker = {"type": "stream_publication", "name": "stream.publish",
              "call_id": f"{turn_id}:publication", "arguments": {"model_effect_id": initial["effect_id"]}}
    if (turn["status"] != "needs_reconciliation" or turn["response"] is not None
            or proposal["schema"] != "plaino.streaming.proposal/1" or proposal["request"]["stream"] is not True
            or type(proposal["request"]["tools"]) is not list
            or any(type(tool) is not dict for tool in proposal["request"]["tools"])
            or publication["tool_call"] != marker or publication["status"] != "unknown"
            or type(proposal["max_tool_rounds"]) is not int):
        raise ValueError("Expected an unpublished streamed proposal")
    models, grants, approval_events, world_scopes = [], {}, {}, {}
    for key in ("effect_id", "call_id"):
        if len({_identifier(key, row[key]) for row in effects}) != len(effects):
            raise ValueError("Duplicate attempt identity")
    for index, effect in enumerate(effects):
        call = effect["tool_call"]
        pending = effect["effect_id"] in (publication["effect_id"], followup_id)
        if call["call_id"] != effect["call_id"] or (call["type"] != "stream_evidence"
                and (effect["status"] == "unknown") != pending):
            raise ValueError("Ambiguous attempt identity or outcome")
        if call["type"] == "model_request":
            models.append(index)
        elif call["type"] == "world_admission":
            _admission(turn, effects[index - 1], effect, grants, approval_events, world_scopes)
    if (not 2 <= len(models) <= proposal["max_tool_rounds"] + 1 or models[0] != 0
            or effects[models[-1]]["effect_id"] != followup_id):
        raise ValueError("Expected the unknown follow-up")
    tail = effects[models[-1] + 1:]
    if not tail:
        return models, None
    row, = tail
    call, diagnostic = row["tool_call"], row["tool_call"]["arguments"]["observation"]
    if (call["type"] != "stream_evidence" or call["name"] != "stream.evidence"
            or call["call_id"] != f"{turn_id}:evidence:{row['effect_id']}"
            or call["arguments"]["model_effect_id"] != followup_id
            or diagnostic["schema"] != "plaino.streaming.observation/1" or type(diagnostic["raw_evidence"]) is not list
            or row["result"] not in (None, {"type": "stream_evidence_recorded"})):
        raise ValueError("Unexpected attempts after the follow-up")
    _events(diagnostic, proposal, effects[models[-1]]["tool_call"]["arguments"]["previous_response_id"])
    identity = diagnostic["response_id"]
    return models, None if identity is None else _identifier("response_id", identity)

def _check_request(turn_id, model, number, request):
    expected = {"type": "model_request", "name": "responses.stream",
                "call_id": f"{turn_id}:model:{number}", "arguments": request}
    if _canonical(model["tool_call"]) != _canonical(expected):
        raise ValueError("Stream request does not match its parent")

def _stream_chain(turn, read_id, followup_id):
    """Follow attempt order, including earlier rounds and sibling tool outputs."""
    effects, request = turn["effects"], turn["request"]["request"]
    models, followup_response_id = _models(turn, followup_id)
    response_ids, dispatched_ids = {followup_response_id}, set()
    _check_request(turn["turn_id"], effects[0], 0, request)
    for number, (position, following) in enumerate(zip(models, models[1:]), 1):
        model = effects[position]
        response = _parent_response(model, turn["request"])
        if response["id"] in response_ids:
            raise ValueError("Duplicate stream response")
        response_ids.add(response["id"])
        proposed = [item for item in response["output"] if item.get("type") == "function_call"]
        batch = effects[max(2, position + 1):following]
        attempts = [item for item in batch if item["tool_call"]["type"] != "world_admission"]
        _preflight_calls(proposed, dispatched_ids)
        if (not proposed or any(call["status"] != "completed" for call in proposed)
                or _canonical(proposed) != _canonical([item["tool_call"] for item in attempts])):
            raise ValueError("Parent calls do not match recorded attempts")
        dispatched_ids.update(attempt["call_id"] for attempt in attempts)
        expected = {key: request[key] for key in ("model", "stream", "tools")}
        if "instructions" in request:
            expected["instructions"] = request["instructions"]
        expected.update(previous_response_id=response["id"], input=[_dispatch_output(row) for row in attempts])
        _check_request(turn["turn_id"], effects[following], number, expected)
        if effects[following]["effect_id"] == followup_id:
            read, = [item for item in attempts if item["effect_id"] == read_id]
            return model, response["id"], read, batch[batch.index(read) + 1]
    raise ValueError("Missing interrupted continuation")

def _admission(turn, attempt, admission, grants, approval_events, world_scopes):
    effects = turn["effects"]
    call, evidence = attempt["tool_call"], admission["tool_call"]["arguments"]
    name, arguments = call["name"], _stored_json(call["arguments"])
    binding, effect = evidence["binding"], evidence["permission"]["effect"]
    scope_key = (_identifier("binding", binding), effect)
    if effect not in ("read", "write", "external") or world_scopes.setdefault(name, scope_key) != scope_key:
        raise ValueError("Conflicting world scope for one tool name")
    definition, = [tool for tool in turn["request"]["request"]["tools"] if tool["name"] == name]
    prepared = ToolRegistry._prepare_tool(name, definition["description"], definition["parameters"], lambda **values: None)
    if _canonical(prepared.specification) != _canonical(definition):
        raise ValueError("Invalid tool definition")
    _initial_request(turn["request"], SimpleNamespace(name=name, parameters=definition["parameters"]), turn["session_id"])
    _arguments(arguments, definition["parameters"])
    scope = {"schema": "plaino.world.scope/1", "name": name, "effect": effect, "binding": binding,
             "parameters": definition["parameters"], "arguments": arguments}
    digest = hashlib.sha256(_canonical(scope).encode("ascii")).hexdigest()
    permission = {"conversation_id": turn["session_id"], "tool_name": f"{name}@sha256:{digest}", "effect": effect}
    attempt_id, call_id = attempt["effect_id"], attempt["call_id"]
    identity = attempt_id + ":world-admission"
    claim = evidence["claim"]
    active = dict(turn_id=turn["turn_id"], effect_id=effects[1]["effect_id"], model_effect_id=effects[0]["effect_id"])
    expected = dict(schema="plaino.world.admission/1", effect_id=attempt_id, attempt_id=attempt_id,
                    call_id=call_id, tool=name, binding=binding, arguments=arguments, permission=permission,
                    claim=claim, active_publication=active)
    marker = dict(type="world_admission", name="world.admission", call_id=identity, arguments=expected)
    if (call["type"] != "function_call" or definition["type"] != "function" or admission["effect_id"] != identity
            or attempt["result"]["dispatch"]["phase"] != "completed"
            or _canonical(admission["tool_call"]) != _canonical(marker)
            or _canonical(admission["result"]) != _canonical(dict(type="world_admission", evidence=expected))):
        raise ValueError("Mismatched world admission")
    snapshot = claim["grant"]
    grant = PermissionGrant(**{**snapshot, "proposal": PermissionProposal(**snapshot["proposal"])})
    when, previous = claim["claimed_at"], grants.get(grant.grant_id)
    event_key = (grant.proposal.conversation_id, grant.user_event_id)
    event_owner = approval_events.setdefault(event_key, grant.grant_id)
    if (claim["attempt_id"] != attempt_id or claim["call_id"] != call_id or snapshot["proposal"] != permission
            or type(claim["revision"]) is not int or claim["revision"] < 2
            or event_owner != grant.grant_id or grant.revoked_at is not None
            or (previous and (grant.one_use or previous[0] != grant or previous[1] >= claim["revision"]))
            or type(when) not in (int, float) or not grant.granted_at <= when < grant.expires_at
            or (grant.one_use and (claim["revision"] != 2 or grant.consumed_at != when))):
        raise ValueError("Mismatched grant claim")
    grants[grant.grant_id] = grant, claim["revision"]

def _passage(read, arguments, scope):
    result = _stored_json(read["result"]["result"]["output"])
    source = result["source"]
    if (set(arguments) != {"path", "revision", "start", "end", "max_bytes"}
            or set(result) != {"kind", "source", "start", "end", "text", "selected_bytes"}
            or set(source) != {"path", "revision", "encoding", "characters", "bytes"}
            or result["kind"] != "evidence" or source["encoding"] != "utf-8"
            or source["path"] != arguments["path"] or source["revision"] != arguments["revision"]
            or not re.fullmatch(r"sha256:[0-9a-f]{64}", source["revision"])):
        raise ValueError("Expected pinned file evidence")
    _parts(source["path"])
    start, end = result["start"], result["end"]
    size = len(result["text"].encode("utf-8"))
    remaining = source["characters"] - (end - start)
    if (any(type(value) is not int or value < 0 for value in (
            start, end, arguments["start"], arguments["end"], arguments["max_bytes"],
            result["selected_bytes"], source["characters"], source["bytes"]))
            or (start, end) != (arguments["start"], arguments["end"])
            or end > source["characters"] or len(result["text"]) != end - start
            or size != result["selected_bytes"] or size > arguments["max_bytes"]
            or not remaining <= source["bytes"] - size <= 4 * remaining):
        raise ValueError("Invalid file range or UTF-8 count")
    return (Passage(Source(scope, source["path"], source["revision"], "tool"), start, end, result["text"]),
            size, (source["characters"], source["bytes"]))

def _consistent_quotes(rows, selected, tool_name, binding, scope):
    quotes = []
    for turn in rows:
        for index, entry in enumerate(turn["effects"]):
            if entry["tool_call"].get("type") != "world_admission":
                continue
            evidence = entry["tool_call"]["arguments"]
            if (evidence["tool"] != tool_name or evidence["binding"] != binding
                    or evidence["permission"]["effect"] != "read"
                    or evidence["arguments"].get("path") != selected.source.key
                    or evidence["arguments"].get("revision") != selected.source.revision):
                continue
            read = turn["effects"][index - 1]
            result = _stored_json(_dispatch_output(read)["output"])
            if result.get("kind") != "evidence":
                continue
            passage, _, counts = _passage(read, evidence["arguments"], scope)
            for previous, source_counts in quotes:
                start, end = max(previous.start, passage.start), min(previous.end, passage.end)
                if counts != source_counts or (start < end and (
                        previous.text[start - previous.start:end - previous.start]
                        != passage.text[start - passage.start:end - passage.start])):
                    raise ValueError("Contradictory pinned file observations")
            quotes.append((passage, counts))

def select_interrupted_file_read(
    store: TurnStore, *, session_id: str, turn_id: str, read_effect_id: str, followup_effect_id: str,
    tool_name: str, binding: str, source_scope: str, limit: int, max_effects: int, max_bytes: int,
    max_selected_bytes: int, after_id: int = 0, upper_id: int | None = None,
) -> InterruptedFileRead:
    """Select one observed ScopedFiles range on one page. The host authorizes disclosure."""
    for value in (session_id, turn_id, read_effect_id, followup_effect_id, tool_name, binding, source_scope):
        _identifier("selection identity", value).encode("utf-8")
    if type(max_selected_bytes) is not int or max_selected_bytes < 0:
        raise ValueError("max_selected_bytes must be a nonnegative integer")
    page = store.recovery_page(session_id, limit=limit, max_effects=max_effects, max_bytes=max_bytes,
                               after_id=after_id, upper_id=upper_id)
    try:
        turn, = [row for row in page["rows"] if row["turn_id"] == turn_id and row["session_id"] == session_id]
        parent, response_id, read, admission = _stream_chain(turn, read_effect_id, followup_effect_id)
        call = read["tool_call"]
        evidence = admission["tool_call"]["arguments"]
        if (call["name"] != tool_name or admission["tool_call"]["type"] != "world_admission"
                or evidence["binding"] != binding or evidence["permission"]["effect"] != "read"):
            raise ValueError("Unexpected tool")
        passage, size, _ = _passage(read, evidence["arguments"], source_scope)
        _consistent_quotes(page["rows"], passage, tool_name, binding, source_scope)
    except (LookupError, TypeError, ValueError, AttributeError, RecursionError, OverflowError, _FileError, TurnError):
        raise ValueError("No matching approved read in the interrupted stream on this page") from None
    if size > max_selected_bytes:
        raise ValueError("Excerpt exceeds max_selected_bytes")
    return InterruptedFileRead(session_id, turn_id, read_effect_id, read["call_id"], tool_name, binding,
                               admission["effect_id"], turn["effects"][1]["effect_id"], parent["effect_id"],
                               response_id, followup_effect_id, passage)
