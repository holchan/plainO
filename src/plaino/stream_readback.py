"""Inspect saved direct responses and unresolved streamed model attempts explicitly."""

from dataclasses import asdict, dataclass, replace
import hashlib
import json
from typing import Protocol

from .context import ContextItem, Passage, Source
from .context_request import prepare_context_request
from .providers import ProviderCapabilities, UnsupportedCapability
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
    try:
        return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8"))
    except (TypeError, ValueError, UnicodeError) as error:
        raise ResponsesProtocolError("Inspection must be Unicode JSON evidence") from error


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
