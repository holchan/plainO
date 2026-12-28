"""Deterministic presentation adaptation of one Responses event sequence.

No transport, tool dispatch or effect settlement occurs here. Original event
dictionaries are serialized as evidence; only terminal assistant snapshots can
become completed readable messages.
"""

from dataclasses import dataclass
import inspect
import json
import math
from collections.abc import Iterable, Iterator

from plaino.cancellation import CancellationToken
from plaino.formatting import FormatEvent, SourceRef


@dataclass(frozen=True)
class EventOutputLimits:
    """Hard admission budgets; over-budget input raises without changing state."""

    max_events: int = 1000
    max_event_chars: int = 100_000
    max_total_chars: int = 1_000_000
    max_depth: int = 32
    max_nodes: int = 10_000

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True)
class OutputEvent:
    """One source-linked occurrence, with presentation and protocol facts apart."""

    event: FormatEvent
    input_index: int
    event_type: str
    response_id: str
    item_id: str | None
    call_id: str | None
    output_index: int | None
    content_index: int | None
    status: str
    response_status: str
    disposition: str = "accepted"


_TERMINALS = {
    "response.completed": ("completed", "completed"),
    "response.incomplete": ("incomplete", "incomplete"),
    "response.failed": ("failed", "error"),
    "response.cancelled": ("cancelled", "incomplete"),
    "error": (None, "error"),
}
_TEXT = {
    "response.output_text.delta": "delta",
    "response.output_text.done": "text",
    "response.refusal.delta": "delta",
    "response.refusal.done": "refusal",
}
_ARGUMENTS = {
    "response.function_call_arguments.delta": "delta",
    "response.function_call_arguments.done": "arguments",
    "response.custom_tool_call_input.delta": "delta",
    "response.custom_tool_call_input.done": "input",
}


def _validate_scalar_text(text: str) -> None:
    if any(0xD800 <= ord(char) <= 0xDFFF for char in text):
        raise ValueError("text must contain only Unicode scalar values")


def _name(value: object, field: str) -> str:
    if not isinstance(value, str) or not value or len(value) > 512:
        raise ValueError(f"{field} must be a nonempty string of at most 512 characters")
    _validate_scalar_text(value)
    return value


def _index(value: object, field: str) -> int | None:
    if value is not None and (type(value) is not int or value < 0):
        raise ValueError(f"{field} must be a nonnegative integer or None")
    return value


def _serialize(event: dict, limits: EventOutputLimits) -> str:
    # Validate before serialization: depth, width and large strings/numbers must
    # not make json.dumps traverse an unbounded or cyclic caller object.
    nodes = 0
    chars = 0

    def visit(value: object, depth: int) -> None:
        nonlocal nodes, chars
        nodes += 1
        if nodes > limits.max_nodes or depth > limits.max_depth:
            raise ValueError("event exceeds JSON structure budget")
        if type(value) is str:
            chars += len(value)
            # Check Python code points before a JSON round-trip can combine
            # adjacent surrogate code units into a different scalar value.
            _validate_scalar_text(value)
        elif value is None or type(value) is bool:
            pass
        elif type(value) is int:
            if value.bit_length() > limits.max_event_chars * 4:
                raise ValueError("event exceeds character budget")
        elif type(value) is float:
            if not math.isfinite(value):
                raise ValueError("event must contain finite JSON numbers")
        elif type(value) is dict:
            for key, child in value.items():
                if type(key) is not str:
                    raise TypeError("event JSON keys must be strings")
                visit(key, depth + 1)
                visit(child, depth + 1)
        elif type(value) is list:
            for child in value:
                visit(child, depth + 1)
        else:
            raise TypeError("event must contain only JSON values")
        if chars > limits.max_event_chars:
            raise ValueError("event exceeds character budget")

    # Configured structure budgets may exceed the local Python/JSON stack.
    # Keep that runtime boundary inside the same atomic admission contract.
    try:
        visit(event, 0)
        raw = json.dumps(event, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    except RecursionError:
        raise ValueError("event exceeds JSON structure budget") from None
    if len(raw) > limits.max_event_chars:
        raise ValueError("event exceeds character budget")
    return raw


class ResponsesEventAdapter:
    """Own adaptation state for exactly one response, in supplied arrival order.

    feed returns metadata first, followed by any terminal assistant content
    snapshots. response_id is explicit even for events which omit it. There is
    no delta accumulation: the provider's completed response.output is the
    authoritative snapshot. A first terminal wins; later evidence stays visible.
    """

    def __init__(
        self, response_id: str, *, origin: str = "responses",
        turn: str | None = None, limits: EventOutputLimits = EventOutputLimits(),
    ) -> None:
        self.response_id = _name(response_id, "response_id")
        self.origin = _name(origin, "origin")
        self.turn = _name(turn, "turn") if turn is not None else response_id
        if not isinstance(limits, EventOutputLimits):
            raise TypeError("limits must be EventOutputLimits")
        self.limits = limits
        self._count = 0
        self._chars = 0
        self._status = "in_progress"
        self._terminal: str | None = None
        self._terminal_evidence: str | None = None
        self._items: dict[str, tuple[str | None, int | None]] = {}
        self._output_items: dict[int, str] = {}
        self._call_items: dict[str, str] = {}
        self._item_types: dict[str, str] = {}
        self._functions: dict[str, tuple[str | None, str | None]] = {}
        self._finalized_functions: dict[str, tuple[str, int, str, str]] = {}
        self._finalized_custom_calls: dict[str, tuple[str, int, str, str]] = {}
        self._content_kinds: dict[tuple[str, int], str] = {}

    @property
    def response_status(self) -> str:
        return self._status

    def feed(self, event: dict) -> tuple[OutputEvent, ...]:
        """Admit one JSON dictionary atomically, or raise TypeError/ValueError.

        Rejected events consume no budget or identities. Caller iterator errors
        propagate through adapt_response_events; no retry or execution is implied.
        """
        if type(event) is not dict:
            raise TypeError("event must be a JSON dictionary")
        if self._count >= self.limits.max_events:
            raise ValueError("stream exceeds event budget")
        raw = _serialize(event, self.limits)
        if self._chars + len(raw) > self.limits.max_total_chars:
            raise ValueError("stream exceeds total character budget")
        # Work on a detached JSON snapshot, not mutable caller-owned evidence.
        try:
            data = json.loads(raw)
        except RecursionError:
            raise ValueError("event exceeds JSON structure budget") from None
        event_type = _name(data.get("type"), "event type")
        sequence = _index(data.get("sequence_number"), "sequence_number")
        response = data.get("response", {})
        item = data.get("item", {})
        if type(response) is not dict or type(item) is not dict:
            raise TypeError("response and item must be JSON dictionaries when supplied")
        for identity in (data.get("response_id"), response.get("id")):
            if identity is not None and identity != self.response_id:
                raise ValueError("event response identity does not match adapter")
        item_id = data.get("item_id", item.get("id"))
        call_id = data.get("call_id", item.get("call_id"))
        for field, nested in (("item_id", "id"), ("call_id", "call_id")):
            if field in data and nested in item and data[field] != item[nested]:
                raise ValueError("event and nested item identities disagree")
        if item_id is not None:
            item_id = _name(item_id, "item_id")
        if call_id is not None:
            call_id = _name(call_id, "call_id")
        output_index = _index(data.get("output_index"), "output_index")
        content_index = _index(data.get("content_index"), "content_index")
        prior_call, prior_index = self._items.get(item_id, (None, None))
        if call_id is not None and prior_call is not None and call_id != prior_call:
            raise ValueError("item call identity changed")
        if output_index is not None and prior_index is not None and output_index != prior_index:
            raise ValueError("item output index changed")
        call_id = call_id if call_id is not None else prior_call
        output_index = output_index if output_index is not None else prior_index
        if item_id is not None and output_index is not None:
            owner = self._output_items.get(output_index)
            if owner is not None and owner != item_id:
                raise ValueError("output index claimed by another item")
        # Stage correlations for this whole occurrence, including snapshot items.
        # A later validation failure must not reserve an ID, output position or call.
        pending_items: dict[str, tuple[str | None, int | None]] = {}
        pending_output_items: dict[int, str] = {}
        pending_call_items: dict[str, str] = {}
        pending_item_types: dict[str, str] = {}
        pending_functions: dict[str, tuple[str | None, str | None]] = {}
        pending_finalized_functions: dict[str, tuple[str, int, str, str]] = {}
        pending_finalized_custom_calls: dict[str, tuple[str, int, str, str]] = {}
        pending_content_kinds: dict[tuple[str, int], str] = {}

        def correlate_type(identity: str, item_type: object) -> None:
            # Only recognized declarations and payload families supply types.
            # Missing declarations never erase an earlier explicit/implied type.
            if isinstance(item_type, str):
                previous = pending_item_types.get(identity, self._item_types.get(identity))
                if previous is not None and previous != item_type:
                    raise ValueError("item type changed") from None
                pending_item_types[identity] = item_type

        def correlate_function(identity: str, declaration: dict, *, complete: bool) -> None:
            name, arguments = pending_functions.get(
                identity, self._functions.get(identity, (None, None)),
            )
            supplied_name = declaration.get("name")
            if isinstance(supplied_name, str) and supplied_name.strip():
                if name is not None and name != supplied_name:
                    raise ValueError("function name changed") from None
                name = supplied_name
            supplied_arguments = declaration.get("arguments")
            if complete and isinstance(supplied_arguments, str):
                if arguments is not None and arguments != supplied_arguments:
                    raise ValueError("function arguments changed") from None
                arguments = supplied_arguments
            pending_functions[identity] = (name, arguments)

        def correlate_content(identity: str, index: int, content_kind: str) -> None:
            position = (identity, index)
            previous = pending_content_kinds.get(position, self._content_kinds.get(position))
            if previous is not None and previous != content_kind:
                raise ValueError("content part kind changed") from None
            pending_content_kinds[position] = content_kind

        if item_id is not None:
            if call_id is not None:
                owner = self._call_items.get(call_id)
                if owner is not None and owner != item_id:
                    raise ValueError("call identity claimed by another item")
                pending_call_items[call_id] = item_id
            pending_items[item_id] = (call_id, output_index)
            if output_index is not None:
                pending_output_items[output_index] = item_id

        terminal = _TERMINALS.get(event_type)
        status = "unknown"
        disposition = "late" if self._terminal else "accepted"
        response_status = self._status
        terminal_evidence = None
        if terminal:
            expected, status = terminal
            try:
                terminal_evidence = json.dumps(
                    {key: value for key, value in data.items() if key != "sequence_number"},
                    sort_keys=True, ensure_ascii=True, separators=(",", ":"),
                )
            except RecursionError:
                raise ValueError("event exceeds JSON structure budget") from None
            if expected is not None and response.get("status") != expected:
                raise ValueError("terminal response status does not match event type")
            if self._terminal:
                disposition = "duplicate" if terminal_evidence == self._terminal_evidence else "late"
            else:
                response_status = status

        kind, text = "metadata", None
        if event_type in ("response.content_part.added", "response.content_part.done"):
            part = data.get("part")
            if type(part) is not dict:
                raise TypeError("content part event requires a part dictionary")
            if part.get("type") in ("output_text", "refusal"):
                if (data.get("item_id") is None or data.get("output_index") is None
                    or content_index is None):
                    raise ValueError("content part event requires item_id, output_index and content_index")
                correlate_type(item_id, "message")
                correlate_content(item_id, content_index, part["type"])
        elif event_type in _TEXT or event_type in _ARGUMENTS:
            field = (_TEXT | _ARGUMENTS)[event_type]
            text = data.get(field)
            if not isinstance(text, str):
                raise TypeError("text or argument event requires a string payload")
            if item_id is None or output_index is None:
                raise ValueError("text or argument event requires item_id and output_index")
            if event_type in _TEXT and content_index is None:
                raise ValueError("text event requires content_index")
            if event_type in _TEXT:
                implied_type = "message"
                correlate_content(item_id, content_index, event_type.split(".")[1])
            elif event_type.startswith("response.function_call_arguments."):
                implied_type = "function_call"
                if event_type == "response.function_call_arguments.done":
                    correlate_function(item_id, data, complete=True)
            else:
                implied_type = "custom_tool_call"
            correlate_type(item_id, implied_type)
            kind = "assistant" if event_type in _TEXT else "tool_proposal"
            status = "completed" if event_type.endswith(".done") else "in_progress"
        elif event_type in ("response.output_item.added", "response.output_item.done"):
            if item_id is None or output_index is None:
                raise ValueError("output item event requires item identity and output_index")
            correlate_type(item_id, item.get("type"))
            kind = "reasoning" if item.get("type") == "reasoning" else "metadata"
            if item.get("type") in ("function_call", "custom_tool_call"):
                kind = "tool_proposal"
            status = _status(item.get("status"))
            if item.get("type") == "function_call":
                complete = event_type == "response.output_item.done" and status == "completed"
                correlate_function(item_id, item, complete=complete)
                name = item.get("name")
                arguments = item.get("arguments")
                if (complete and call_id is not None and isinstance(name, str) and name.strip()
                        and isinstance(arguments, str)):
                    pending_finalized_functions[item_id] = (call_id, output_index, name, arguments)
            elif (item.get("type") == "custom_tool_call"
                  and event_type == "response.output_item.done" and status == "completed"):
                name, payload = item.get("name"), item.get("input")
                if (call_id is not None and isinstance(name, str) and name.strip()
                        and isinstance(payload, str)):
                    finalized = (call_id, output_index, name, payload)
                    previous = self._finalized_custom_calls.get(item_id)
                    if previous is not None and previous != finalized:
                        raise ValueError("finalized custom call changed") from None
                    pending_finalized_custom_calls[item_id] = finalized
        elif event_type.startswith(("response.reasoning.", "response.reasoning_text.",
                                    "response.reasoning_summary_")):
            if item_id is not None:
                correlate_type(item_id, "reasoning")
            kind = "reasoning"
        elif event_type in ("response.created", "response.in_progress", "response.queued"):
            status = "in_progress"

        source = f"events/{self._count}"

        def occurrence(
            path: str, kind: str, text: str | None, complete: bool,
            *, raw: str | None = None, item_id: str | None = item_id,
            call_id: str | None = call_id, output_index: int | None = output_index,
            content_index: int | None = content_index, status: str = status,
        ) -> OutputEvent:
            return OutputEvent(
                FormatEvent(SourceRef(self.origin, path, self.turn, sequence),
                            kind, text, complete, raw, "json"),
                self._count, event_type, self.response_id, item_id, call_id,
                output_index, content_index, status, response_status, disposition,
            )

        result = [occurrence(source, kind, text, False, raw=raw)]
        if terminal and event_type != "error" and disposition == "accepted":
            output = response.get("output", [] if status != "completed" else None)
            if type(output) is not list:
                raise TypeError("terminal response requires an output list")
            for oi, message in enumerate(output):
                if type(message) is not dict:
                    raise TypeError("response output items must be dictionaries")
                message_id = _name(message.get("id"), "output item id")
                message_call = message.get("call_id")
                if message_call is not None:
                    message_call = _name(message_call, "call_id")
                previous_call, previous_index = pending_items.get(
                    message_id, self._items.get(message_id, (None, None)),
                )
                owner = pending_output_items.get(oi, self._output_items.get(oi))
                if (previous_call is not None and message_call is not None
                    and message_call != previous_call) or (
                    previous_index is not None and oi != previous_index
                ) or (
                    owner is not None and owner != message_id
                ):
                    raise ValueError("terminal item identity does not match stream")
                message_call = message_call if message_call is not None else previous_call
                if message_call is not None:
                    call_owner = pending_call_items.get(
                        message_call, self._call_items.get(message_call),
                    )
                    if call_owner is not None and call_owner != message_id:
                        raise ValueError("call identity claimed by another item")
                    pending_call_items[message_call] = message_id
                pending_items[message_id] = (message_call, oi)
                pending_output_items[oi] = message_id
                correlate_type(message_id, message.get("type"))
                message_status = _status(message.get("status"))
                if message.get("type") == "function_call":
                    correlate_function(message_id, message, complete=message_status == "completed")
                item_kind = {"function_call": "tool_proposal", "custom_tool_call": "tool_proposal",
                             "reasoning": "reasoning"}.get(message.get("type"), "metadata")
                result.append(occurrence(
                    f"{source}/response/output/{oi}", item_kind, None, False,
                    item_id=message_id, call_id=message_call, output_index=oi,
                    content_index=None, status=message_status,
                ))
                if message.get("type") != "message" or message.get("role") != "assistant":
                    continue
                content = message.get("content")
                if type(content) is not list:
                    raise TypeError("assistant message requires a content list")
                for ci, part in enumerate(content):
                    if type(part) is not dict:
                        raise TypeError("message content parts must be dictionaries")
                    field = {"output_text": "text", "refusal": "refusal"}.get(part.get("type"))
                    if field is None:
                        continue
                    if not isinstance(part.get(field), str):
                        raise TypeError("assistant content requires a string payload")
                    correlate_content(message_id, ci, part["type"])
                    result.append(occurrence(
                        f"{source}/response/output/{oi}/content/{ci}", "assistant",
                        part[field], status == message_status == "completed", item_id=message_id,
                        call_id=None, output_index=oi, content_index=ci, status=message_status,
                    ))
            if event_type == "response.completed":
                for identity, (call, index, name, arguments) in (
                        self._finalized_functions | pending_finalized_functions).items():
                    message = output[index] if index < len(output) else {}
                    if (message.get("type") != "function_call"
                            or message.get("status") != "completed" or message.get("id") != identity
                            or message.get("call_id") != call or message.get("name") != name
                            or message.get("arguments") != arguments):
                        raise ValueError("completed response does not preserve finalized function call") from None
                for identity, (call, index, name, payload) in (
                        self._finalized_custom_calls | pending_finalized_custom_calls).items():
                    message = output[index] if index < len(output) else {}
                    if (message.get("type") != "custom_tool_call"
                            or message.get("status") != "completed" or message.get("id") != identity
                            or message.get("call_id") != call or message.get("name") != name
                            or message.get("input") != payload):
                        raise ValueError("completed response does not preserve finalized custom call") from None

        # Commit observed correlations even for late source occurrences, without
        # changing the first terminal or deriving another completed snapshot.
        # No state changes until the whole occurrence has passed validation.
        self._count += 1
        self._chars += len(raw)
        self._items.update(pending_items)
        self._output_items.update(pending_output_items)
        self._call_items.update(pending_call_items)
        self._item_types.update(pending_item_types)
        self._functions.update(pending_functions)
        self._finalized_functions.update(pending_finalized_functions)
        self._finalized_custom_calls.update(pending_finalized_custom_calls)
        self._content_kinds.update(pending_content_kinds)
        if terminal and self._terminal is None:
            self._terminal = event_type
            self._terminal_evidence = terminal_evidence
            self._status = response_status
        return tuple(result)


def _status(value: object) -> str:
    return {"completed": "completed", "incomplete": "incomplete",
            "failed": "error", "in_progress": "in_progress"}.get(value, "unknown")


def _close_event_iterator(iterator: Iterator[dict]) -> None:
    close = getattr(iterator, "close", None)
    if close is None:
        return
    for candidate in (close, getattr(type(close), "__call__", None)):
        if (inspect.iscoroutinefunction(candidate) or inspect.isgeneratorfunction(candidate)
                or inspect.isasyncgenfunction(candidate)):
            raise TypeError("event iterator cleanup must be synchronous") from None
    returned = close()
    if (inspect.isawaitable(returned) or inspect.isgenerator(returned)
            or inspect.isasyncgen(returned)):
        # Dispose fresh native results without executing deferred bodies. Started
        # work stays caller-owned; async generators have no synchronous close.
        if ((inspect.iscoroutine(returned)
             and inspect.getcoroutinestate(returned) == inspect.CORO_CREATED)
                or (inspect.isgenerator(returned)
                    and inspect.getgeneratorstate(returned) == inspect.GEN_CREATED)):
            returned.close()
        raise TypeError("event iterator cleanup must be synchronous") from None


def _checkpoint(cancellation: CancellationToken | None) -> None:
    if cancellation is not None:
        cancellation.checkpoint()


def adapt_response_events(
    events: Iterable[dict], *, response_id: str, origin: str = "responses",
    turn: str | None = None, limits: EventOutputLimits = EventOutputLimits(),
    cancellation: CancellationToken | None = None,
) -> tuple[OutputEvent, ...]:
    """Adapt a finite stream with the same bounds and semantics as feed.

    At most max_events + 1 inputs are pulled: the extra event detects overflow.
    The acquired iterator's optional synchronous close finishes before return
    or rejection. Processing failures remain primary if cleanup also fails.
    Optional cancellation checkpoints reject the whole batch and release the
    reader; they cannot interrupt a blocking pull or an individual feed call.
    The caller retains ownership of token observations and remote cancellation.
    Use feed for incremental consumption, including partial stream presentation.
    """
    if cancellation is not None and not isinstance(cancellation, CancellationToken):
        raise TypeError("cancellation must be a CancellationToken or None")
    _checkpoint(cancellation)
    adapter = ResponsesEventAdapter(response_id, origin=origin, turn=turn, limits=limits)
    result: list[OutputEvent] = []
    _checkpoint(cancellation)
    iterator = iter(events)
    primary: BaseException | None = None
    try:
        while True:
            _checkpoint(cancellation)
            try:
                event = next(iterator)
            except StopIteration:
                break
            _checkpoint(cancellation)
            outputs = adapter.feed(event)
            _checkpoint(cancellation)
            result.extend(outputs)
        _checkpoint(cancellation)
        batch = tuple(result)
        _checkpoint(cancellation)
    except BaseException as error:
        primary = error
        raise
    finally:
        try:
            _close_event_iterator(iterator)
        except BaseException as cleanup_error:
            if primary is not None:
                raise primary from cleanup_error
            raise
    _checkpoint(cancellation)
    return batch
