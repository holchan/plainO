"""Inspect the saved prefix of one interrupted CLI stream reconciliation."""

from dataclasses import asdict, dataclass
import json

from .event_output import EventOutputLimits, ResponsesEventAdapter
from .store import TurnStore


@dataclass(frozen=True, slots=True)
class ReconciliationProgress:
    """Detached identities and decision facts; never includes stored payloads."""

    session_id: str
    turn_id: str
    model_effect_id: str
    publication_effect_id: str
    marker_effect_id: str
    response_id: str
    observed_effect_ids: tuple[str, ...]
    remaining_unknown_effect_ids: tuple[str, ...]
    readback_id: str | None
    actor: str | None
    terminal_disposition: str | None


def _identifier(value: object, name: str) -> str:
    if (type(value) is not str or not value.strip()
            or any(0xD800 <= ord(char) <= 0xDFFF for char in value)):
        raise ValueError(f"{name} must be a nonblank Unicode scalar string")
    return value


def _call(effect: dict, kind: str, name: str, call_id: str, arguments: dict) -> None:
    if effect["call_id"] != call_id or effect["tool_call"] != {
        "type": kind, "name": name, "call_id": call_id, "arguments": arguments,
    }:
        raise ValueError("Inconsistent stream attempt or call identity")


def _dropped_response(observation: dict, turn_id: str, model_id: str) -> str:
    raw = observation.get("raw_evidence")
    output = observation.get("output_events")
    if (observation.get("schema") != "plaino.streaming.observation/1"
            or "terminal_status" not in observation or observation["terminal_status"] is not None
            or (observation.get("status"), observation.get("error")) not in (
                ("failed", "malformed_event"), ("failed", "transport_failure"), ("partial", None))
            or not isinstance(raw, list) or not isinstance(output, list) or len(raw) != len(output)):
        raise ValueError("Expected a dropped stream without a terminal response")
    response_id = _identifier(observation.get("response_id"), "response_id")
    raw_chars = sum(len(json.dumps(event, ensure_ascii=True, allow_nan=False,
                                   separators=(",", ":"))) for event in raw)
    if not raw or raw_chars < len(raw):
        raise ValueError("Invalid stream evidence")
    try:
        adapter = ResponsesEventAdapter(
            response_id, origin=model_id, turn=turn_id,
            limits=EventOutputLimits(max_events=len(raw), max_event_chars=raw_chars,
                                     max_total_chars=raw_chars),
        )
        expected_output = [asdict(item) for event in raw for item in adapter.feed(event)]
    except (TypeError, ValueError, RecursionError, UnicodeError):
        raise ValueError("Invalid stream evidence") from None
    if len(expected_output) != len(output):
        raise ValueError("Inconsistent output event evidence")
    for expected, actual in zip(expected_output, output, strict=True):
        try:
            expected_json = json.dumps(expected, sort_keys=True, ensure_ascii=True,
                                       allow_nan=False, separators=(",", ":"))
            actual_json = json.dumps(actual, sort_keys=True, ensure_ascii=True,
                                     allow_nan=False, separators=(",", ":"))
        except (TypeError, ValueError, RecursionError, UnicodeError):
            raise ValueError("Invalid output event evidence") from None
        if actual_json != expected_json:
            raise ValueError("Inconsistent output event evidence")
    identified = False
    for index, (event, entry) in enumerate(zip(raw, output, strict=True)):
        if not isinstance(event, dict) or not isinstance(event.get("type"), str):
            raise ValueError("Invalid stream evidence")
        kind = event["type"]
        if kind in ("response.completed", "response.incomplete", "response.failed",
                    "response.cancelled", "error") or "call" in kind or "call_id" in event:
            raise ValueError("Unexpected terminal or tool evidence")
        if "item" in event:
            item = event["item"]
            if not isinstance(item, dict) or item.get("type") not in ("message", "reasoning"):
                raise ValueError("Unexpected stream item")
        if "response" in event:
            response = event["response"]
            if (not isinstance(response, dict) or response.get("id") != response_id
                    or response.get("status") not in (None, "queued", "in_progress")
                    or response.get("output", []) != []):
                raise ValueError("Conflicting stream response")
            identified = True
        if "response_id" in event:
            if event["response_id"] != response_id:
                raise ValueError("Conflicting stream response identity")
            identified = True
        rendered = entry.get("event") if isinstance(entry, dict) else None
        reference = rendered.get("reference") if isinstance(rendered, dict) else None
        if (not isinstance(reference, dict) or reference.get("turn") != turn_id
                or reference.get("origin") != model_id or entry.get("call_id") is not None
                or reference.get("source") != f"events/{index}" or entry.get("input_index") != index
                or entry.get("event_type") != kind or entry.get("response_id") != response_id
                or rendered.get("kind") == "tool_proposal"):
            raise ValueError("Inconsistent output event identity")
    if not identified:
        raise ValueError("No response identity in original stream evidence")
    return response_id


def _receipt(result: dict, session_id: str, turn_id: str, original_ids: list[str],
             response_id: str) -> tuple[str, str, str]:
    evidence = result.get("evidence")
    if not isinstance(evidence, dict):
        raise ValueError("Missing CLI reconciliation evidence")
    provider, authority = evidence.get("provider"), evidence.get("authority")
    if not isinstance(provider, dict) or not isinstance(authority, dict):
        raise ValueError("Missing provider or operator facts")
    readback_id = _identifier(provider.get("readback_id"), "readback_id")
    actor = _identifier(authority.get("actor"), "actor")
    disposition = provider.get("status")
    if disposition not in ("completed", "failed", "cancelled"):
        raise ValueError("Expected a terminal readback for a dropped stream")
    expected = {
        "session_id": session_id, "turn_id": turn_id, "effect_ids": original_ids,
        "provider": {"response_id": response_id, "readback_id": readback_id, "status": disposition},
        "publication": {"status": "not_published"},
        "authority": {"actor": actor, "decision": "allow_new_turn"},
    }
    if result != {"schema": "plaino.streaming.reconciliation/1", "evidence": expected}:
        raise ValueError("Reconciliation does not match the original attempts")
    return readback_id, actor, disposition


def inspect_reconciliation_progress(
    store: TurnStore, *, session_id: str, turn_id: str, marker_effect_id: str,
    limit: int, max_effects: int, max_bytes: int, after_id: int = 0,
    upper_id: int | None = None,
) -> ReconciliationProgress:
    """Read one bounded journal page and describe a surviving reconciliation prefix.

    This inspection requires an already-open read-only store. It does not verify
    remote state, settle effects, authorize work, or include retained payloads.
    """
    if not isinstance(store, TurnStore) or not store._read_only:
        raise ValueError("store must be an existing read-only TurnStore")
    for name, value in (("session_id", session_id), ("turn_id", turn_id),
                         ("marker_effect_id", marker_effect_id)):
        _identifier(value, name)
    page = store.recovery_page(
        session_id, limit=limit, max_effects=max_effects, max_bytes=max_bytes,
        after_id=after_id, upper_id=upper_id,
    )
    matches = [row for row in page["rows"] if row["turn_id"] == turn_id]
    if len(matches) != 1 or matches[0]["session_id"] != session_id:
        raise ValueError("expected one matching turn in the bounded recovery page")
    turn = matches[0]
    proposal = turn["request"]
    request = proposal.get("request")
    if (turn["status"] != "needs_reconciliation" or turn["response"] is not None
            or len(turn["effects"]) != 4
            or proposal.get("schema") != "plaino.streaming.proposal/1" or "max_tool_rounds" in proposal
            or not isinstance(request, dict) or request.get("stream") is not True
            or not set(request) <= {"model", "input", "stream", "instructions"}
            or not isinstance(request.get("input"), list) or not request["input"]
            or any(not isinstance(item, dict) or item.get("role") not in ("user", "assistant")
                   or set(item) != {"role", "content"} for item in request["input"])
            or request["input"][-1]["role"] != "user"):
        raise ValueError("Expected an unpublished initial no-tool stream")
    _identifier(request.get("model"), "model")
    model, publication, diagnostic, marker = turn["effects"]
    ids = [_identifier(effect["effect_id"], "effect_id") for effect in turn["effects"]]
    model_id, publication_id, diagnostic_id, marker_id = ids
    if len(set(ids)) != 4 or marker_id != marker_effect_id or marker["status"] != "unknown":
        raise ValueError("Expected the selected final unknown marker")
    _call(model, "model_request", "responses.stream", f"{turn_id}:model:0", request)
    link = {"model_effect_id": model_id}
    _call(publication, "stream_publication", "stream.publish", f"{turn_id}:publication", link)
    _call(marker, "stream_reconciliation", "stream.reconcile", f"{turn_id}:reconcile:{marker_id}", {})
    arguments = diagnostic["tool_call"].get("arguments")
    observation = arguments.get("observation") if isinstance(arguments, dict) else None
    if (diagnostic["status"] != "observed" or not isinstance(observation, dict)
            or diagnostic["result"] != {"type": "stream_evidence_recorded"}):
        raise ValueError("Expected one recorded stream diagnostic")
    _call(diagnostic, "stream_evidence", "stream.evidence", f"{turn_id}:evidence:{diagnostic_id}",
          {**link, "observation": observation})
    response_id = _dropped_response(observation, turn_id, model_id)

    original_ids = [model_id, publication_id]
    observed = []
    decision = None
    for effect in (model, publication):
        if effect["status"] == "unknown":
            break
        current = _receipt(effect["result"], session_id, turn_id, original_ids, response_id)
        if decision is not None and current != decision:
            raise ValueError("Recorded reconciliation decisions disagree")
        decision = current
        observed.append(effect["effect_id"])
    pending = tuple(effect["effect_id"] for effect in turn["effects"] if effect["status"] == "unknown")
    if pending != (*original_ids[len(observed):], marker_id):
        raise ValueError("Reconciliation observations are not a contiguous prefix")
    readback_id, actor, disposition = decision or (None, None, None)
    return ReconciliationProgress(
        session_id=session_id, turn_id=turn_id, model_effect_id=model_id,
        publication_effect_id=publication_id, marker_effect_id=marker_id, response_id=response_id,
        observed_effect_ids=tuple(observed), remaining_unknown_effect_ids=pending,
        readback_id=readback_id, actor=actor, terminal_disposition=disposition,
    )
