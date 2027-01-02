"""Pin a selected tool observation from a published streamed turn."""

from dataclasses import dataclass
import hashlib
import json

from .context import Record, Source
from .evidence_store import EvidenceStore, ScopeDeniedError
from .event_output import ResponsesEventAdapter
from .store import TurnStore


class ToolMemoryError(ValueError):
    """The selection does not establish an admissible tool observation."""


@dataclass(frozen=True, slots=True)
class ToolAcquisition:
    source: Source
    inserted_count: int


def _check_receipt(turn: dict, initial_effect: str) -> None:
    markers = [item for item in turn["effects"] if item["tool_call"].get("type") == "stream_publication"]
    if len(markers) != 1:
        raise ToolMemoryError("expected one stream publication attempt")
    marker = markers[0]
    expected = {"type": "stream_publication", "name": "stream.publish",
                "call_id": f'{turn["turn_id"]}:publication', "arguments": {"model_effect_id": initial_effect}}
    if (marker["tool_call"] != expected or marker["call_id"] != expected["call_id"]
            or marker["status"] != "observed" or marker["result"] != {"type": "stream_publication_recorded"}):
        raise ToolMemoryError("missing or mismatched stream publication receipt")


_FAILURE_EVENTS = frozenset({"error", "response.failed", "response.cancelled", "response.incomplete"})


def _check_stream(round_stream: dict, response: dict) -> None:
    evidence = round_stream.get("raw_evidence")
    if not isinstance(evidence, list):
        raise ToolMemoryError("missing streamed model attempt or observation")
    terminals = [event for event in evidence
                 if isinstance(event, dict) and event.get("type") == "response.completed"]
    if (len(terminals) != 1 or not evidence or evidence[-1] is not terminals[0]
            or terminals[0].get("response") != response
            or any(not isinstance(event, dict) or event.get("type") in _FAILURE_EVENTS
                   for event in evidence)
            or response.get("error") is not None
            or response.get("incomplete_details") is not None
            or round_stream.get("error") is not None):
        raise ToolMemoryError("published response does not match its completed model observation")
    try:
        adapter = ResponsesEventAdapter(response["id"])
        for event in evidence:
            adapter.feed(event)
        functions = {item["id"]: item for item in response["output"] if item.get("type") == "function_call"}
        for event in evidence:
            kind = event["type"]
            item = event.get("item", {})
            if kind in ("response.output_item.added", "response.output_item.done") and item.get("type") == "function_call":
                final = functions.get(event.get("item_id", item.get("id")))
                if final is None or ("name" in item and item["name"] != final.get("name")):
                    raise ValueError("function declaration differs from completed response")
                if kind == "response.output_item.done" and item.get("status") == "completed":
                    if any(item.get(field) != final.get(field) for field in ("call_id", "name", "arguments")):
                        raise ValueError("completed function declaration changed")
            elif kind == "response.function_call_arguments.done":
                final = functions.get(event.get("item_id", item.get("id")))
                if final is None or event["arguments"] != final.get("arguments"):
                    raise ValueError("completed function arguments changed")
    except (TypeError, ValueError) as error:
        raise ToolMemoryError("invalid retained stream correlations") from error


def _check_publication(turn: dict, call: dict, result: dict) -> None:
    publication = turn["response"]
    if (turn["status"] != "published"
            or turn["request"].get("schema") != "plaino.streaming.proposal/1"
            or not isinstance(publication, dict)
            or publication.get("schema") != "plaino.session.turn/1"):
        raise ToolMemoryError("a published streamed turn is required")
    responses = publication.get("responses")
    rounds = publication.get("rounds")
    proposed = turn["request"].get("request")
    if (not isinstance(proposed, dict) or proposed.get("stream") is not True
            or not isinstance(responses, list) or not isinstance(rounds, list)
            or not rounds or len(rounds) != len(responses)
            or not all(isinstance(item, dict) and isinstance(item.get("effect_id"), str) for item in rounds)
            or proposed != rounds[0].get("request") or publication.get("effect_id") != rounds[-1]["effect_id"]
            or publication.get("stream") != rounds[-1].get("stream")):
        raise ToolMemoryError("missing or mismatched streamed rounds")
    _check_receipt(turn, rounds[0]["effect_id"])

    effects = {item["effect_id"]: item for item in turn["effects"]}
    matched = False
    for index, response in enumerate(responses):
        if (not isinstance(response, dict) or response.get("status") != "completed"
                or not isinstance(response.get("id"), str) or not response["id"].strip()
                or not isinstance(response.get("output"), list)):
            raise ToolMemoryError("invalid published response")
        round_value = rounds[index]
        model_effect = effects.get(round_value["effect_id"])
        round_stream = round_value.get("stream")
        request = round_value.get("request")
        if (model_effect is None or not isinstance(round_stream, dict)
                or not isinstance(request, dict) or request.get("stream") is not True):
            raise ToolMemoryError("missing streamed model attempt or observation")
        _check_stream(round_stream, response)
        if index and request.get("previous_response_id") != responses[index - 1]["id"]:
            raise ToolMemoryError("published round does not continue its predecessor")
        call_envelope = model_effect["tool_call"]
        if (round_stream.get("schema") != "plaino.streaming.observation/1"
                or round_stream.get("status") != "completed"
                or round_stream.get("terminal_status") != "completed"
                or round_stream.get("response_id") != response["id"]
                or model_effect["status"] != "observed" or model_effect["result"] != round_stream
                or model_effect["call_id"] != f'{turn["turn_id"]}:model:{index}'
                or call_envelope.get("type") != "model_request"
                or call_envelope.get("name") != "responses.stream"
                or call_envelope.get("call_id") != model_effect["call_id"]
                or call_envelope.get("arguments") != request or call_envelope["arguments"].get("stream") is not True):
            raise ToolMemoryError("published response does not match its completed model observation")
        for item in response["output"]:
            if (not isinstance(item, dict) or item.get("type") != "function_call"
                    or item.get("call_id") != call["call_id"]):
                continue
            if matched or item != call or index + 1 == len(rounds):
                raise ToolMemoryError("attempt does not match a unique continued call")
            _check_continuation(rounds[index + 1], response["id"], result)
            matched = True
    if not matched:
        raise ToolMemoryError("selected call is missing from the publication")


def _check_continuation(following: dict, response_id: str, result: dict) -> None:
    request = following.get("request")
    if (not isinstance(request, dict) or request.get("previous_response_id") != response_id
            or not isinstance(request.get("input"), list)):
        raise ToolMemoryError("missing published continuation")
    outputs = [item for item in request["input"] if isinstance(item, dict)
               and item.get("call_id") == result["call_id"]]
    if outputs != [result]:
        raise ToolMemoryError("dispatch result does not match the published continuation")


def _dispatch_result(effect: dict, call_id: str) -> dict:
    call = effect["tool_call"]
    observation = effect["result"]
    if (effect["status"] != "observed" or effect["call_id"] != call_id
            or call.get("type") != "function_call" or call.get("status") != "completed"
            or call.get("call_id") != call_id or not isinstance(call.get("name"), str)
            or not call["name"].strip() or not isinstance(call.get("arguments"), str)
            or not isinstance(observation, dict) or set(observation) != {"dispatch", "result"}):
        raise ToolMemoryError("an observed function call with a dispatch result is required")

    dispatch, result = observation["dispatch"], observation["result"]
    attempted = {key: call[key] for key in ("call_id", "name", "arguments")}
    if (not isinstance(dispatch, dict) or dispatch.get("phase") != "completed"
            or dispatch.get("handler_started") is not True or dispatch.get("call") != attempted
            or not isinstance(result, dict) or result.get("type") != "function_call_output"
            or result.get("call_id") != call_id or not isinstance(result.get("output"), str)
            or dispatch.get("result") != result):
        raise ToolMemoryError("missing or mismatched completed dispatch")
    return result


def import_tool_output(
    archive: EvidenceStore, turns: TurnStore, *, session_id: str, turn_id: str,
    effect_id: str, call_id: str, limit: int, max_effects: int, max_bytes: int,
    max_output_bytes: int, after_id: int = 0, upper_id: int | None = None,
) -> ToolAcquisition:
    """Read one recovery page and archive only the selected literal output.

    Both stores belong to the caller. Completion describes handler dispatch
    only and cannot establish the outcome of an external effect.
    """
    if not isinstance(archive, EvidenceStore) or not isinstance(turns, TurnStore):
        raise TypeError("expected an EvidenceStore and a TurnStore")
    for identity in (session_id, turn_id, effect_id, call_id):
        if (type(identity) is not str or not identity.strip()
                or any("\ud800" <= char <= "\udfff" for char in identity)):
            raise ToolMemoryError("selection requires nonempty Unicode identifiers")
    if type(max_output_bytes) is not int or max_output_bytes < 0:
        raise ToolMemoryError("max_output_bytes must be a nonnegative integer")
    if session_id not in archive.allowed_scopes:
        raise ScopeDeniedError("source scope is not allowed")

    page = turns.recovery_page(session_id, limit=limit, max_effects=max_effects,
                               max_bytes=max_bytes, after_id=after_id, upper_id=upper_id)
    turn = next((row for row in page["rows"] if row["session_id"] == session_id
                 and row["turn_id"] == turn_id), None)
    if turn is None:
        raise ToolMemoryError("selected turn is absent from the recovery page")
    effect = next((item for item in turn["effects"] if item["effect_id"] == effect_id), None)
    if effect is None:
        raise ToolMemoryError("selected effect is absent from the turn")
    result = _dispatch_result(effect, call_id)
    call = effect["tool_call"]
    _check_publication(turn, call, result)
    output = result["output"]
    body = output.encode("utf-8")
    if len(body) > max_output_bytes:
        raise ToolMemoryError("tool output exceeds max_output_bytes")
    key = "tool-output/1:" + json.dumps([turn_id, effect_id, call_id, call["name"]],
                                        ensure_ascii=False, separators=(",", ":"))
    source = Source(session_id, key, hashlib.sha256(body).hexdigest(), "tool")
    return ToolAcquisition(source, archive.archive((Record(source, output),)))
