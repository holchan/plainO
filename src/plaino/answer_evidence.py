"""Read a remote answer against an interrupted stream without settling either."""

from dataclasses import dataclass
import re

from .event_output import EventOutputLimits, ResponsesEventAdapter
from .stream_readback import StreamReadback

_UNSUPPORTED = re.compile(
    r"response\.(?:(?:web_search|file_search|tool_search|function|custom_tool|computer|local_shell|shell|"
    r"code_interpreter|image_generation|apply_patch|mcp|tool)_call(?:_arguments|_code|_input|_command|_output_content)?"
    r"|mcp_list_tools|mcp_approval_request|apply_patch_operation_diff|compaction)\.")


@dataclass(frozen=True, slots=True)
class InspectedAnswerPart:
    """One assistant part, with paths relative to the original GET object."""

    session_id: str
    turn_id: str
    model_effect_id: str
    model_call_id: str
    evidence_effect_id: str
    evidence_call_id: str
    response_id: str
    item_id: str
    output_index: int
    content_index: int
    kind: str
    text: str

    @property
    def output_path(self) -> str:
        return f"/output/{self.output_index}"

    @property
    def content_path(self) -> str:
        return f"{self.output_path}/content/{self.content_index}"


def _require(condition: bool) -> None:
    if not condition:
        raise ValueError("Inconsistent answer evidence")


def _identity(value: str) -> str:
    _require(type(value) is str and bool(value.strip()))
    value.encode("utf-8")
    return value


def _prefix(row: dict, receipt: StreamReadback) -> list[dict]:
    proposal = row["request"]
    request = proposal["request"]
    _require(row["status"] == "needs_reconciliation" and row["response"] is None
             and (_identity(row["session_id"]), _identity(row["turn_id"])) == (receipt.session_id, receipt.turn_id)
             and proposal["schema"] == "plaino.streaming.proposal/1"
             and "max_tool_rounds" not in proposal and "tools" not in proposal
             and "tools" not in request and "previous_response_id" not in request and request["stream"] is True)
    effects = row["effects"]
    _require(type(effects) is list)
    model, publication, evidence = effects
    model_call, publication_call, diagnostic = (effect["tool_call"] for effect in effects)
    for key in ("effect_id", "call_id"):
        _require(len({_identity(effect[key]) for effect in effects}) == 3)
    _require(all(effect["tool_call"]["call_id"] == effect["call_id"] for effect in effects))
    _require([(effect["status"], effect["result"]) for effect in effects] == [
        ("unknown", None), ("unknown", None), ("observed", {"type": "stream_evidence_recorded"})])
    _require(model_call["type"] == "model_request" and model_call["arguments"]["stream"] is True
             and model_call["arguments"] == request and receipt.local_status == "unknown"
             and (model["effect_id"], model["call_id"]) == (receipt.effect_id, receipt.call_id)
             and publication_call["type"] == "stream_publication"
             and publication_call["arguments"] == {"model_effect_id": receipt.effect_id}
             and diagnostic["type"] == "stream_evidence"
             and diagnostic["arguments"]["model_effect_id"] == receipt.effect_id
             and (evidence["effect_id"], evidence["call_id"]) == (receipt.evidence_effect_id, receipt.evidence_call_id))
    observation = diagnostic["arguments"]["observation"]
    _require(observation["schema"] == "plaino.streaming.observation/1"
             and observation["status"] in ("partial", "failed", "cancelled")
             and observation["terminal_status"] is None
             and _identity(observation["response_id"]) == receipt.response_id
             and type(observation["raw_evidence"]) is list)
    return observation["raw_evidence"]


def _no_calls(item: dict) -> bool:
    return "call_id" not in item and item.get("tool_calls", []) == [] and item.get("function_call") is None


def _check_snapshot(item: dict, final: dict | None = None, *, partial: bool = False) -> None:
    """Nested snapshots can name parts without separate content events."""
    content = item.get("content", [])
    _require(_no_calls(item) and type(content) is list and all(map(_no_calls, content)))
    summary = item.get("summary", [])
    if final is not None:
        _require(item["id"] == final["id"] and all(item[key] == final[key]
                                                   for key in ("type", "role") if key in item))
    if (final or item)["type"] == "reasoning":
        _require(type(summary) is list and all(_no_calls(part) and part["type"] == "summary_text" for part in summary))
        _require(all(part["type"] == "reasoning_text" for part in content))
    else:
        _require("summary" not in item)
        if final is not None:
            _require((partial or len(content) == len(final["content"]))
                     and all(part["type"] == final["content"][index]["type"]
                             for index, part in enumerate(content)))


def _checked_output(events: list[dict], receipt: StreamReadback, limits: EventOutputLimits) -> list[dict]:
    """Keep prefix positions separate: a GET cannot supply a missing binding."""
    adapter = ResponsesEventAdapter(receipt.response_id, limits=limits)
    prefix = [adapter.feed(event)[0] for event in events]
    _require(adapter.response_status == "in_progress")
    response = receipt.observation
    terminal = adapter.feed({"type": "response.completed", "response": response})
    _require(all(entry.call_id is None for entry in terminal))
    _require(response["id"] == receipt.response_id and response.get("error") is None and _no_calls(response))
    output = response["output"]
    positions, owners, identified = {}, {}, False

    def bind(index: int, identity: str) -> None:
        _require(output[index]["id"] == identity and positions.get(identity, index) == index
                 and owners.get(index, identity) == identity)
        positions[identity], owners[index] = index, identity

    for event, seen in zip(events, prefix):
        _require(seen.event.kind != "tool_proposal" and not _UNSUPPORTED.match(seen.event_type))
        snapshot = event.get("response", {})
        identified |= receipt.response_id in (snapshot.get("id"), event.get("response_id"))
        _require(snapshot.get("status") in (None, "in_progress", "queued")
                 and snapshot.get("error") is None and _no_calls(snapshot))
        for index, item in enumerate(snapshot.get("output", [])):
            _check_snapshot(item, output[index])
            bind(index, item["id"])
        name = seen.event_type
        if seen.event.kind == "metadata" and name not in ("response.output_item.added", "response.output_item.done",
                "response.content_part.added", "response.content_part.done", "response.output_text.annotation.added"):
            continue
        index = seen.output_index if seen.output_index is not None else positions[seen.item_id]
        identity = seen.item_id or owners[index]
        final, part = output[index], event.get("part", {})
        _require(seen.call_id is None and _no_calls(event) and _no_calls(part))
        bind(index, identity)
        if "item" in event:
            _check_snapshot(event["item"], final, partial=name == "response.output_item.added")
        if name.startswith("response.output_item."):
            continue
        kind = part["type"] if name.startswith("response.content_part.") else name.split(".")[1]
        if seen.event.kind == "reasoning" or kind == "reasoning_text":
            _require(final["type"] == "reasoning" and part.get("type") in (None, "summary_text", "reasoning_text"))
        else:
            _require(final["type"] == "message" and final["content"][seen.content_index]["type"] == kind)
    _require(identified and owners == {index: item["id"] for index, item in enumerate(output)})
    return output


def _select(row: dict, receipt: StreamReadback, limits: EventOutputLimits) -> tuple[InspectedAnswerPart, ...]:
    output = _checked_output(_prefix(row, receipt), receipt, limits)
    parts = []
    for position, item in enumerate(output):
        _check_snapshot(item)
        item_id = _identity(item["id"])
        _require(item["status"] == "completed")
        if item["type"] == "reasoning":
            continue
        _require(item["type"] == "message" and item["role"] == "assistant" and bool(item["content"]))
        for index, part in enumerate(item["content"]):
            kind = part["type"]
            field = {"output_text": "text", "refusal": "refusal"}[kind]
            parts.append(InspectedAnswerPart(
                receipt.session_id, receipt.turn_id, receipt.effect_id, receipt.call_id,
                receipt.evidence_effect_id, receipt.evidence_call_id, receipt.response_id,
                item_id, position, index, kind, part[field],
            ))
    _require(bool(parts))
    return tuple(parts)


def select_inspected_answer(
    row: dict, readback: StreamReadback, *, limits: EventOutputLimits = EventOutputLimits(),
) -> tuple[InspectedAnswerPart, ...]:
    """Check a fresh recovery row and detached GET. Reject the entire answer on conflict."""
    if not isinstance(readback, StreamReadback) or not isinstance(limits, EventOutputLimits):
        raise TypeError("Expected StreamReadback and EventOutputLimits")
    try:
        return _select(row, readback, limits)
    except (KeyError, IndexError, AttributeError, TypeError, ValueError, RecursionError):
        pass
    raise ValueError("Cannot verify the inspected answer against the interrupted stream")
