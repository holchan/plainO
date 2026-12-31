"""Read one numbered SSE suffix without settling the interrupted turn."""

from collections.abc import Iterable
from contextlib import ExitStack, closing
from dataclasses import asdict, dataclass
from typing import Protocol

from .cancellation import CancellationToken
from .context_request import _same_json
from .event_output import EventOutputLimits, OutputEvent, ResponsesEventAdapter
from .streaming import _close_chunks, iter_sse
from .streaming_turn import NumberedStreamingTurnLimits, StreamingTurnLimits


class TailReader(Iterable[bytes], Protocol):
    def close(self) -> None: ...


class OpenTail(Protocol):
    def __call__(self, response_id: str, *, starting_after: int) -> TailReader: ...


@dataclass(frozen=True, slots=True)
class ResponseTail:
    """One source occurrence per new wire event, with the terminal separate."""

    session_id: str
    turn_id: str
    effect_id: str
    evidence_effect_id: str
    response_id: str
    starting_after: int
    events: tuple[OutputEvent, ...]
    terminal: OutputEvent | None

    @property
    def complete(self) -> bool:
        return self.terminal is not None and self.terminal.event_type == "response.completed"


def _identifier(value: object) -> str:
    if type(value) is not str or not value.strip() or any(0xD800 <= ord(char) <= 0xDFFF for char in value):
        raise ValueError("expected a nonblank recovery identifier")
    return value


def _initial_request(proposal: dict, session_id: str) -> dict:
    request = proposal["request"]
    _identifier(request["model"])
    if (proposal["schema"] != "plaino.streaming.proposal/1" or "max_tool_rounds" in proposal
            or request["stream"] is not True or type(request["input"]) is not list or not request["input"]
            or set(request) - {"model", "input", "stream", "instructions"}
            or type(request.get("instructions", "")) is not str):
        raise ValueError("expected an initial no-tools stream request")
    prepared = "context" in proposal
    if prepared:
        context = proposal["context"]
        if (context["schema"] != "plaino.conversation.submission/1"
                or context["binding"]["session_scope"] != session_id
                or set(context["request"]) != {"model", "instructions", "input"}
                or not _same_json({**context["request"], "stream": True}, request)):
            raise ValueError("foreign or inconsistent prepared request")
    for message in request["input"]:
        if (type(message) is not dict or set(message) != {"role", "content"}
                or message["role"] not in ("user", "assistant")):
            raise ValueError("expected an initial chat message")
        content = message["content"]
        if prepared:
            if (type(content) is not list or len(content) != 1 or type(content[0]) is not dict
                    or set(content[0]) != {"type", "text"} or content[0]["type"] != "input_text"):
                raise ValueError("expected one prepared input_text part")
            content = content[0]["text"]
        if type(content) is not str:
            raise ValueError("expected text content")
    if request["input"][-1]["role"] != "user":
        raise ValueError("expected a final user message")
    return request


def _recorded_limits(saved: object) -> StreamingTurnLimits:
    if type(saved) is not dict:
        raise ValueError("expected recorded stream limits")
    variant = NumberedStreamingTurnLimits if "first_sequence" in saved else StreamingTurnLimits
    try:
        limits = variant(**saved)
    except TypeError:
        raise ValueError("invalid recorded stream limits") from None
    if not _same_json(asdict(limits), saved):
        raise ValueError("invalid recorded stream limits")
    return limits


def _prefix_limits(saved: StreamingTurnLimits, read: EventOutputLimits) -> EventOutputLimits:
    """Each retained nonterminal event has exactly one output occurrence."""
    return EventOutputLimits(
        max_events=min(read.max_events, saved.max_events, saved.max_output_events),
        max_event_chars=min(read.max_event_chars, saved.max_event_chars, saved.max_raw_evidence_chars),
        max_total_chars=min(read.max_total_chars, saved.max_raw_evidence_chars),
        max_depth=min(read.max_depth, saved.max_depth),
        max_nodes=min(read.max_nodes, saved.max_nodes),
    )


def _prefix(row: dict, session_id: str, turn_id: str, effect_id: str) -> tuple[str, str, list, list]:
    """Check the durable runner's three ordered calls, including both copies of each call ID."""
    try:
        if (row["session_id"] != _identifier(session_id) or row["turn_id"] != _identifier(turn_id)
                or row["status"] != "needs_reconciliation" or row["response"] is not None
                or type(row["id"]) is not int or row["id"] < 1):
            raise ValueError("expected the selected unpublished recovery row")
        request = _initial_request(row["request"], session_id)
        effects = row["effects"]
        if type(effects) is not list or len(effects) != 3:
            raise ValueError("expected exactly three interrupted stream effects")
        model, publication, evidence = effects
        evidence_id = _identifier(evidence["effect_id"])
        if (model["effect_id"] != _identifier(effect_id)
                or not _same_json(model["tool_call"]["arguments"], request)
                or len({effect_id, _identifier(publication["effect_id"]), evidence_id}) != 3):
            raise ValueError("ambiguous or foreign model effect")
        observation = evidence["tool_call"]["arguments"]["observation"]
        link = {"model_effect_id": effect_id}
        expected = (
            (model, "model:0", "model_request", "responses.stream", request, None),
            (publication, "publication", "stream_publication", "stream.publish", link, None),
            (evidence, f"evidence:{evidence_id}", "stream_evidence", "stream.evidence",
             {**link, "observation": observation}, {"type": "stream_evidence_recorded"}),
        )
        for effect, suffix, kind, name, arguments, result in expected:
            call_id = f"{turn_id}:{suffix}"
            if (effect["call_id"] != call_id or effect["result"] != result
                    or effect["status"] != ("unknown" if result is None else "observed")
                    or effect["tool_call"] != {"call_id": call_id, "type": kind,
                                               "name": name, "arguments": arguments}):
                raise ValueError("inconsistent interrupted stream effect")
        prefix = observation["raw_evidence"]
        if (observation["schema"] != "plaino.streaming.observation/1"
                or observation["status"] not in ("partial", "failed", "cancelled")
                or observation["terminal_status"] is not None or type(prefix) is not list or not prefix):
            raise ValueError("expected an interrupted stream prefix")
        retained = observation["output_events"]
        if type(retained) is not list or len(retained) != len(prefix):
            raise ValueError("missing or ambiguous retained stream occurrences")
        return evidence_id, _identifier(observation["response_id"]), prefix, retained
    except (KeyError, TypeError) as error:
        raise ValueError("malformed stream recovery row") from error


_TERMINALS = {"response.completed", "response.incomplete", "response.failed", "response.cancelled"}
_PROGRESS = {"response.created", "response.queued", "response.in_progress"}
_OUTPUT = {f"response.{name}.{phase}" for name in ("output_item", "content_part")
           for phase in ("added", "done")} | {"response.output_text.delta", "response.output_text.done"}


def _check_message(item: dict, *, completed: bool) -> None:
    content = item.get("content", [])
    if (item.get("type") != "message" or item.get("role") != "assistant"
            or (completed and item.get("status") != "completed") or type(content) is not list
            or any(type(part) is not dict or part.get("type") != "output_text"
                   or type(part.get("text")) is not str for part in content)):
        raise ValueError("unsupported assistant output")


def _admit(adapter: ResponsesEventAdapter, event: dict, expected: int) -> OutputEvent:
    number = event.get("sequence_number") if type(event) is dict else None
    if type(number) is not int or number != expected:
        raise ValueError(f"response tail sequence gap: expected {expected}")
    response = event.get("response", {})
    if type(response) is dict and response.get("previous_response_id") is not None:
        raise ValueError("response tail parent mismatch")
    adapted = adapter.feed(event)
    occurrence = adapted[0]
    kind = occurrence.event_type
    initial = occurrence.input_index == 0
    if ((kind == "response.created") != initial
            or event.get("response_id", adapter.response_id) != adapter.response_id
            or (("response" in event or initial or kind in _TERMINALS)
                and response.get("id") != adapter.response_id)):
        raise ValueError("response tail identity mismatch")
    if kind in _PROGRESS or kind in _OUTPUT:
        if (response.get("status", "in_progress") not in ("queued", "in_progress")
                or response.get("output", []) != [] or response.get("error") is not None):
            raise ValueError("unexpected snapshot in stream progress")
        if kind.startswith("response.output_item."):
            _check_message(event.get("item", {}), completed=False)
        if kind.startswith("response.content_part.") and event["part"].get("type") != "output_text":
            raise ValueError("unsupported stream output")
    elif kind in _TERMINALS:
        completed = kind == "response.completed"
        for item in response.get("output", []):
            _check_message(item, completed=completed)
        if completed and response.get("incomplete_details") is not None:
            raise ValueError("completed response declares incomplete details")
        if completed and (response.get("error") is not None or not any(
                item.event.complete for item in adapted)):
            raise ValueError("missing completed assistant text")
    else:
        raise ValueError("unsupported response tail event")
    return occurrence


def read_response_tail(
    row: dict, *, session_id: str, turn_id: str, effect_id: str, open_tail: OpenTail,
    limits: EventOutputLimits, max_stream_bytes: int, cancellation: CancellationToken | None = None,
) -> ResponseTail:
    """Observe once using a host-authorized, same-provider, gap-free cursor."""
    if type(max_stream_bytes) is not int or max_stream_bytes < 1:
        raise ValueError("max_stream_bytes must be a positive integer")
    if cancellation is not None and not isinstance(cancellation, CancellationToken):
        raise TypeError("expected a CancellationToken or None")
    evidence_id, response_id, prefix, retained = _prefix(row, session_id, turn_id, effect_id)
    saved = _recorded_limits(row["request"].get("limits"))
    first_sequence = saved.first_sequence if isinstance(saved, NumberedStreamingTurnLimits) else 0
    adapter = ResponsesEventAdapter(response_id, origin=effect_id, turn=turn_id, limits=limits)
    adapter.limits = _prefix_limits(saved, limits)
    output_chars = 0
    for index, event in enumerate(prefix):
        if cancellation is not None:
            cancellation.checkpoint()
        occurrence = _admit(adapter, event, first_sequence + index)
        if occurrence.event_type in _TERMINALS:
            raise ValueError("retained prefix already contains a terminal")
        output_chars += len(occurrence.event.text or "")
        if output_chars > saved.max_output_chars:
            raise ValueError("retained prefix exceeds output character budget")
        if not _same_json(asdict(occurrence), retained[index]):
            raise ValueError("foreign or conflicting retained stream occurrence")
    adapter.limits = limits
    cursor = first_sequence + len(prefix) - 1
    events = []
    terminal = None
    if cancellation is not None:
        cancellation.checkpoint()
    reader = open_tail(response_id, starting_after=cursor)
    owned = ExitStack()
    try:
        if cancellation is not None:
            cancellation.checkpoint()
        chunks = iter(reader)
        if chunks is not reader:
            owned.callback(_close_chunks, chunks)
        parser = owned.enter_context(closing(iter_sse(
            chunks, cancellation=cancellation, max_stream_bytes=max_stream_bytes,
        )))
        for number, event in enumerate(parser, cursor + 1):
            if terminal is not None:
                raise ValueError("event after response terminal")
            occurrence = _admit(adapter, event, number)
            if occurrence.event_type in _TERMINALS:
                terminal = occurrence
            else:
                events.append(occurrence)
    except BaseException as primary:
        try:
            try:
                owned.close()
            finally:
                reader.close()
        except BaseException as cleanup:
            raise primary from cleanup
        raise
    else:
        try:
            owned.close()
        finally:
            reader.close()
    if cancellation is not None:
        cancellation.checkpoint()
    return ResponseTail(session_id, turn_id, effect_id, evidence_id, response_id,
                        cursor, tuple(events), terminal)
