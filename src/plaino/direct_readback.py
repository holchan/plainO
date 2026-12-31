"""Explicit native lookup capture and readback for an unknown direct submission."""

from dataclasses import dataclass
import dis
import math
import uuid

from .providers import ProviderCapabilities, ProviderOutcomeUnknown, UnsupportedCapability
from .responses import ResponsesProtocolError
from .session import TurnError, TurnResult, TurnRunner
from .store import TurnStore

@dataclass(frozen=True, slots=True)
class DirectReadback:
    """Journal identities and status, separate from a detached inspection reply."""

    session_id: str
    turn_id: str
    effect_id: str
    call_id: str
    local_status: str
    diagnostic_effect_id: str
    diagnostic_call_id: str
    provider_binding: str
    response_id: str
    observation: dict

def _identity(value: object) -> str:
    if (type(value) is not str or len(value) > 512 or not value.strip()
            or not value.isprintable() or len(value.encode("utf-8")) > 512):
        raise ValueError("Expected a nonblank printable identity of at most 512 UTF-8 bytes")
    return value

def _ordinary_request(request: dict) -> bool:
    inputs = request.get("input")
    return (not request.keys() - {"model", "input", "instructions"}
            and isinstance(request.get("model"), str) and bool(request["model"].strip())
            and isinstance(request.get("instructions", ""), str)
            and isinstance(inputs, list) and bool(inputs)
            and all(isinstance(item, dict) and item.keys() == {"role", "content"}
                    and item["role"] in ("user", "assistant") and isinstance(item["content"], str)
                    for item in inputs) and inputs[-1]["role"] == "user")

def _submitted_request(failure, session_id, effect_id):
    """Require this invocation to have propagated the cause at its create CALL."""
    trace = failure.__cause__.__traceback__
    if not trace or trace.tb_frame.f_code is not TurnRunner.run.__code__ or not trace.tb_next:
        raise ValueError("Missing direct provider invocation")
    invocation = trace.tb_frame.f_locals
    steps = list(dis.get_instructions(TurnRunner.run))
    current = next(step for step in reversed(steps) if step.offset <= trace.tb_lasti)
    sites = [step.positions for index, step in enumerate(steps) if index >= 2
             and step.opname in ("LOAD_ATTR", "LOAD_METHOD") and step.argval == "create"
             and steps[index - 1].opname == "LOAD_ATTR" and steps[index - 1].argval == "client"
             and steps[index - 2].argval == "self"]
    dispatched = current.opname == "CALL" and any(
        site.col_offset is not None and site.lineno == current.positions.lineno
        and site.col_offset == current.positions.col_offset for site in sites)
    if (not dispatched or invocation.get("failure") is not failure or invocation.get("session_id") != session_id
            or invocation.get("turn_id") != failure.result.turn_id or invocation.get("effect_id") != effect_id):
        raise ValueError("Failure does not identify this provider submission")
    return invocation["request"]

def _detach_json(value):
    root = {}
    active = set()
    stack = [(None, root, iter([("reply", value)]))]
    while stack:
        source, target, children = stack[-1]
        try:
            key, item = next(children)
        except StopIteration:
            active.discard(id(source))
            stack.pop()
            continue
        if type(source) is dict and type(key) is not str:
            raise ResponsesProtocolError("Inspection evidence contains a non-string key")
        kind = type(item)
        for text in ([key] if type(source) is dict else []) + ([item] if kind is str else []):
            if any(0xD800 <= ord(character) <= 0xDFFF for character in text):
                raise ResponsesProtocolError("Inspection evidence contains invalid Unicode")
        if kind in (dict, list):
            if id(item) in active:
                raise ResponsesProtocolError("Inspection evidence contains a cycle")
            active.add(id(item))
            target[key] = {} if kind is dict else [None] * len(item)
            children = iter(item.items()) if kind is dict else enumerate(item)
            stack.append((item, target[key], children))
        elif kind in (str, int, bool, type(None)) or (kind is float and math.isfinite(item)):
            target[key] = item
        else:
            raise ResponsesProtocolError("Inspection evidence contains an unsupported value")
    return root["reply"]

def _attempt(store, session_id, turn_id, effect_id, limit, max_effects, max_bytes, after_id, upper_id):
    for identity in (session_id, turn_id, effect_id):
        _identity(identity)
    page = store.recovery_page(session_id, limit=limit, max_effects=max_effects, max_bytes=max_bytes,
                               after_id=after_id, upper_id=upper_id)
    matches = [row for row in page["rows"]
               if row["session_id"] == session_id and row["turn_id"] == turn_id]
    if len(matches) != 1:
        raise ValueError("Expected one matching turn in the recovery page")
    turn = matches[0]
    if (turn["status"] != "needs_reconciliation" or turn["response"] is not None
            or not turn["effects"] or not _ordinary_request(turn["request"])):
        raise ValueError("Expected an unpublished ordinary, tool-free direct turn")
    model, *remaining = turn["effects"]
    call_id = f"{turn_id}:model:0"
    if (model["effect_id"] != effect_id or model["call_id"] != call_id
            or model["status"] != "unknown" or model["result"] is not None
            or model["tool_call"] != {"type": "model_request", "call_id": call_id,
                                      "name": "responses.create", "arguments": turn["request"]}):
        raise ValueError("Expected the unknown initial responses.create attempt")
    return model, remaining

def _diagnostic(model, diagnostic_id, binding, response_id):
    return {
        "type": "direct_lookup", "name": "direct_lookup.capture",
        "call_id": f"{model['call_id']}:lookup:{diagnostic_id}",
        "arguments": {"schema": "plaino.direct_lookup/1", "model_effect_id": model["effect_id"],
                      "model_call_id": model["call_id"], "provider_binding": binding,
                      "response_id": response_id},
    }

def retain_direct_lookup(
    store: TurnStore, failure: TurnError, *, session_id: str, effect_id: str,
    provider_binding: str, limit: int, max_effects: int, max_bytes: int,
    after_id: int = 0, upper_id: int | None = None,
) -> str:
    """Record a diagnostic in two commits. The caller serializes the session."""
    if (not isinstance(failure, TurnError) or failure.code != "boundary_error"
            or not isinstance(failure.result, TurnResult) or failure.pending_observation is not None
            or not isinstance(failure.__cause__, ProviderOutcomeUnknown)):
        raise ValueError("Expected a direct native unknown submission failure")
    request = _submitted_request(failure, session_id, effect_id)
    result = failure.result
    telemetry = result.telemetry
    if (result.response_ids != () or result.responses != () or result.messages != () or result.output != ()
            or not isinstance(telemetry, dict) or telemetry.get("status") != "unknown"
            or telemetry.get("response_count") != 0 or telemetry.get("response_ids") != []
            or telemetry.get("tool_calls") != 0):
        raise ValueError("Expected an unknown turn without prior responses or tools")
    binding = _identity(provider_binding)
    response_id = _identity(failure.__cause__.response_id)
    model, remaining = _attempt(store, session_id, result.turn_id, effect_id, limit, max_effects,
                                max_bytes, after_id, upper_id)
    if remaining or request != model["tool_call"]["arguments"] or telemetry.get("model") != request["model"]:
        raise ValueError("Expected a sole matching attempt without prior capture")
    diagnostic_id = uuid.uuid4().hex
    call = _diagnostic(model, diagnostic_id, binding, response_id)
    store.record_attempt(result.turn_id, diagnostic_id, call)
    store.record_observation(result.turn_id, diagnostic_id, {
        "type": "direct_lookup_recorded", "call_id": call["call_id"],
    })
    return diagnostic_id

def inspect_direct_lookup(
    store: TurnStore, provider, *, session_id: str, turn_id: str, effect_id: str,
    provider_binding: str, limit: int, max_effects: int, max_bytes: int,
    after_id: int = 0, upper_id: int | None = None,
) -> DirectReadback:
    """Inspect once under caller serialization, without settling any effect."""
    binding = _identity(provider_binding)
    model, remaining = _attempt(store, session_id, turn_id, effect_id, limit, max_effects,
                                max_bytes, after_id, upper_id)
    if len(remaining) != 1:
        raise ValueError("Expected exactly one direct lookup diagnostic")
    diagnostic = remaining[0]
    diagnostic_id = _identity(diagnostic["effect_id"])
    arguments = diagnostic["tool_call"].get("arguments")
    if not isinstance(arguments, dict) or arguments.get("provider_binding") != binding:
        raise ValueError("Direct lookup provider binding mismatch")
    response_id = _identity(arguments.get("response_id"))
    expected = _diagnostic(model, diagnostic_id, binding, response_id)
    if (diagnostic_id == effect_id or diagnostic["status"] != "observed"
            or diagnostic["call_id"] != expected["call_id"] or diagnostic["tool_call"] != expected
            or diagnostic["result"] != {"type": "direct_lookup_recorded", "call_id": expected["call_id"]}):
        raise ValueError("Incomplete or mismatched direct lookup diagnostic")
    capabilities = getattr(provider, "capabilities", None)
    if not isinstance(capabilities, ProviderCapabilities) or not capabilities.outcome_inspection:
        raise UnsupportedCapability("outcome_inspection")
    inspect = getattr(provider, "inspect_response", None)
    if not callable(inspect):
        raise UnsupportedCapability("outcome_inspection")
    observation = inspect(response_id)
    detached_observation = _detach_json(observation)
    if type(detached_observation) is not dict:
        raise ResponsesProtocolError("Inspection response must be an object")
    if detached_observation.get("id") != response_id:
        raise ResponsesProtocolError("Inspection response identity mismatch")
    return DirectReadback(
        session_id=session_id, turn_id=turn_id, effect_id=effect_id, call_id=model["call_id"],
        local_status=model["status"], diagnostic_effect_id=diagnostic_id,
        diagnostic_call_id=diagnostic["call_id"], provider_binding=binding, response_id=response_id,
        observation=detached_observation,
    )
