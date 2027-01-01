"""Immutable, bounded conversation records and OpenAI Responses input conversion.

Current instructions are caller-owned request configuration. They are never
inferred from message text or source references in this history.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
import inspect
import json
import math
import re
from typing import TYPE_CHECKING, Literal, TypeAlias

from .cancellation import CancellationRequested, CancellationToken

if TYPE_CHECKING:
    from .authority import Authority
    from .conversation_context import ConversationBinding
    from .grant_store import ConsumptionReceipt


Role: TypeAlias = Literal["user", "assistant", "tool"]

MAX_TEXT_BYTES = 262_144
MAX_ARGUMENT_BYTES = 262_144
MAX_PARTS = 64
MAX_SOURCE_REFERENCES = 64
MAX_MESSAGES = 1_000
MAX_INPUT_BYTES = 1_000_000
MAX_REFERENCE_CHARS = 512
MAX_CALL_ID_CHARS = 512
_FUNCTION_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}\Z")


def _bounded_text(value: object, name: str, max_bytes: int) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    # A Unicode code point always needs at least one UTF-8 byte. Check length
    # before encoding so a clearly oversized value cannot trigger a copy.
    if len(value) > max_bytes:
        raise ValueError(f"{name} exceeds {max_bytes} UTF-8 bytes") from None
    # Reject code units before encoding can create a payload-bearing exception.
    if any("\ud800" <= char <= "\udfff" for char in value):
        raise ValueError(f"{name} must contain only Unicode scalar values") from None
    size = len(value.encode("utf-8"))
    if size > max_bytes:
        raise ValueError(f"{name} exceeds {max_bytes} UTF-8 bytes") from None
    return value


def _bounded_name(value: object, name: str, *, max_chars: int = MAX_REFERENCE_CHARS) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string") from None
    if len(value) > max_chars:
        raise ValueError(f"{name} exceeds {max_chars} characters") from None
    # Check code points directly so no encoding exception can retain the value.
    if any("\ud800" <= char <= "\udfff" for char in value):
        raise ValueError(f"{name} must contain only Unicode scalar values") from None
    return value


def _checkpoint(cancellation: CancellationToken | None) -> None:
    if cancellation is not None:
        cancellation.checkpoint()


@contextmanager
def _finalize_iterator(iterator: Iterator[object] | _CancellableHistory) -> Iterator[None]:
    """Release an acquired iterator without replacing an admission failure."""
    cancellation = None
    if type(iterator) is _CancellableHistory:
        cancellation = iterator.cancellation
        iterator = iterator.reader
    primary: BaseException | None = None
    try:
        yield
    except BaseException as error:
        primary = error
        raise
    finally:
        try:
            close = getattr(iterator, "close", None)
            if close is not None:
                returned = close()
                if (inspect.isawaitable(returned) or inspect.isgenerator(returned)
                        or inspect.isasyncgen(returned)):
                    # Dispose fresh native work without entering its body. Never
                    # drive deferred cleanup or finalize caller-owned suspended work.
                    if ((inspect.iscoroutine(returned)
                         and inspect.getcoroutinestate(returned) == inspect.CORO_CREATED)
                            or (inspect.isgenerator(returned)
                                and inspect.getgeneratorstate(returned) == inspect.GEN_CREATED)):
                        returned.close()
                    raise TypeError("message iterator cleanup must be synchronous") from None
        except BaseException as cleanup_error:
            if primary is None and not isinstance(cleanup_error, CancellationRequested):
                try:
                    _checkpoint(cancellation)
                except CancellationRequested as cancelled:
                    primary = cancelled
            if primary is not None and primary is not cleanup_error:
                # Nested snapshot guards can attach more than one release
                # failure to the same admission exception. Retain earlier
                # causes rather than overwriting their diagnostic evidence.
                if primary.__cause__ is not None:
                    cleanup_error = BaseExceptionGroup(
                        "message admission and iterator cleanup causes",
                        [primary.__cause__, cleanup_error],
                    )
                raise primary from cleanup_error
            raise


@contextmanager
def _snapshot_tuple(value: object, name: str, limit: int) -> Iterator[tuple[object, ...]]:
    """Snapshot ordered input, retaining cleanup ownership through validation."""
    if isinstance(value, (str, bytes, bytearray, Mapping, set, frozenset)):
        raise TypeError(f"{name} must be an ordered iterable")
    try:
        iterator = iter(value)  # type: ignore[arg-type]
    except TypeError as error:
        raise TypeError(f"{name} must be an iterable") from error
    with _finalize_iterator(iterator):
        items: list[object] = []
        for item in iterator:
            if len(items) == limit:
                raise ValueError(f"{name} exceeds {limit} items")
            items.append(item)
        yield tuple(items)


@dataclass(frozen=True, slots=True)
class SourceReference:
    """Opaque location of original evidence; it is not prompt text or authority."""

    scope: str
    key: str
    revision: str
    role: str
    start: int | None = None
    end: int | None = None

    def __post_init__(self) -> None:
        for field in ("scope", "key", "revision", "role"):
            _bounded_name(getattr(self, field), field)
        if (self.start is None) != (self.end is None):
            raise ValueError("start and end must either both be set or both be omitted")
        if self.start is not None:
            if type(self.start) is not int or type(self.end) is not int:
                raise ValueError("source offsets must be nonnegative integers")
            if self.start < 0 or self.end < self.start:
                raise ValueError("source offsets must satisfy 0 <= start <= end")


@dataclass(frozen=True, slots=True)
class TextPart:
    """A text-only content part. Other content kinds are explicitly unsupported."""

    text: str

    def __post_init__(self) -> None:
        _bounded_text(self.text, "text", MAX_TEXT_BYTES)


def _json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("tool arguments contain a duplicate key")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"tool arguments contain unsupported JSON constant {value}")


def _finite_json_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("tool arguments contain a non-finite number")
    return number


def _validate_json_strings(value: object) -> None:
    # Inspect decoded strings: ASCII JSON escapes can conceal lone surrogates
    # from the original spelling's UTF-8 check. Do not reserialize the input.
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, str):
            if any("\ud800" <= char <= "\udfff" for char in item):
                raise ValueError("arguments must contain only Unicode scalar values")
        elif isinstance(item, dict):
            pending.extend(item.keys())
            pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)


@dataclass(frozen=True, slots=True)
class FunctionCallPart:
    """An explicit assistant function call using Responses API field semantics."""

    call_id: str
    name: str
    arguments: str

    def __post_init__(self) -> None:
        _bounded_name(self.call_id, "call_id", max_chars=MAX_CALL_ID_CHARS)
        if not isinstance(self.name, str) or not _FUNCTION_NAME.fullmatch(self.name):
            raise ValueError("name must contain 1-64 letters, digits, '_' or '-'")
        _bounded_text(self.arguments, "arguments", MAX_ARGUMENT_BYTES)
        try:
            arguments = json.loads(
                self.arguments,
                object_pairs_hook=_json_object,
                parse_constant=_reject_json_constant,
                parse_float=_finite_json_float,
            )
        except RecursionError:
            raise ValueError("arguments exceed JSON decoder nesting capacity") from None
        except (json.JSONDecodeError, ValueError) as error:
            raise ValueError("arguments must be unambiguous valid JSON") from error
        if not isinstance(arguments, dict):
            raise ValueError("arguments must be a JSON object")
        _validate_json_strings(arguments)


ContentPart: TypeAlias = TextPart | FunctionCallPart


@dataclass(frozen=True, slots=True)
class Message:
    """One role-preserving record, detached from mutable caller collections."""

    role: Role
    content: tuple[ContentPart, ...]
    source_references: tuple[SourceReference, ...] = ()
    tool_call_id: str | None = None

    def __post_init__(self) -> None:
        if self.role not in ("user", "assistant", "tool"):
            raise ValueError("role must be 'user', 'assistant', or 'tool'")
        with _snapshot_tuple(self.content, "content", MAX_PARTS) as parts:
            if not parts:
                raise ValueError("content must contain at least one part")
            if not all(isinstance(part, (TextPart, FunctionCallPart)) for part in parts):
                raise TypeError("content supports only TextPart and FunctionCallPart")
            with _snapshot_tuple(
                self.source_references, "source_references", MAX_SOURCE_REFERENCES
            ) as references:
                if not all(isinstance(reference, SourceReference) for reference in references):
                    raise TypeError("source_references must contain SourceReference values")

                if self.role == "user":
                    if not all(isinstance(part, TextPart) for part in parts):
                        raise ValueError("user messages support text parts only")
                    if self.tool_call_id is not None:
                        raise ValueError("user messages cannot have a tool_call_id")
                elif self.role == "assistant":
                    if self.tool_call_id is not None:
                        raise ValueError("assistant messages cannot have a tool_call_id")
                    if any(isinstance(part, FunctionCallPart) for part in parts) and not (
                        len(parts) == 1 and isinstance(parts[0], FunctionCallPart)
                    ):
                        raise ValueError("a function call must be the only assistant content part")
                else:
                    if not isinstance(self.tool_call_id, str):
                        raise ValueError("tool messages require a tool_call_id")
                    _bounded_name(self.tool_call_id, "tool_call_id", max_chars=MAX_CALL_ID_CHARS)
                    if len(parts) != 1 or not isinstance(parts[0], TextPart):
                        raise ValueError("tool messages require exactly one text result part")

                object.__setattr__(self, "content", parts)
                object.__setattr__(self, "source_references", references)


def _bound(name: str, value: int, *, minimum: int = 0) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _json_byte_sizes(value: object) -> Iterable[int]:
    """Count compact JSON for the converter's string/list/dict payload shapes."""
    if isinstance(value, str):
        yield 2  # String quotes.
        # iterencode emits a whole escaped string at once. Scalar strings can
        # instead be escaped independently in bounded slices; omit each slice's
        # quotes so the total matches one ensure_ascii=False JSON string.
        for start in range(0, len(value), 1024):
            chunk = json.dumps(value[start:start + 1024], ensure_ascii=False)
            yield len(chunk.encode("utf-8")) - 2
    elif isinstance(value, list):
        yield 2  # Brackets.
        for index, item in enumerate(value):
            yield int(index > 0)
            yield from _json_byte_sizes(item)
    elif isinstance(value, dict):
        yield 2  # Braces.
        for index, (key, item) in enumerate(value.items()):
            yield int(index > 0)
            yield from _json_byte_sizes(key)
            yield 1  # Colon.
            yield from _json_byte_sizes(item)
    else:
        raise TypeError("unsupported message JSON value")


@dataclass(slots=True)
class _CancellableHistory:
    """Check pulls without moving reader startup inside a generator body."""

    reader: Iterator[Message]
    cancellation: CancellationToken

    def __iter__(self) -> Iterator[Message]:
        return self._checked_pulls(iter(self.reader))

    def _checked_pulls(self, reader: Iterator[Message]) -> Iterator[Message]:
        while True:
            self.cancellation.checkpoint()
            try:
                message = next(reader)
            except StopIteration:
                return
            yield message


def _text_content(message: Message, cancellation: CancellationToken | None) -> list[dict[str, str]]:
    content = []
    for part in message.content:
        _checkpoint(cancellation)
        if isinstance(part, TextPart):
            content.append({"type": "input_text", "text": part.text})
    return content


def to_responses_input(
    messages: Iterable[Message],
    *,
    max_messages: int = MAX_MESSAGES,
    max_bytes: int = MAX_INPUT_BYTES,
    cancellation: CancellationToken | None = None,
) -> list[dict[str, object]]:
    """Convert a complete, bounded history to Responses API ``input`` items.

    Text roles become message items, assistant calls become ``function_call``
    items, and matching tool messages become ``function_call_output`` items.
    Source references remain local metadata on the immutable records: the
    Responses input schema has no source-reference field, so they are neither
    serialized as model-visible text nor silently mapped to unsupported keys.
    Current request instructions are intentionally supplied separately by the
    caller and cannot be selected by message content.

    ``max_bytes`` bounds the UTF-8 encoding of the entire returned input array
    using ``json.dumps(input, ensure_ascii=False, separators=(',', ':'))``.
    This includes JSON framing, escaped strings, names and correlation IDs;
    it excludes other request fields such as the caller's current instructions.
    Optional cancellation releases the acquired history reader and raises
    without returning a prefix or recording stop on the caller-owned token.
    """
    if cancellation is not None and not isinstance(cancellation, CancellationToken):
        raise TypeError("cancellation must be a CancellationToken or None")
    _checkpoint(cancellation)
    _bound("max_messages", max_messages)
    _bound("max_bytes", max_bytes)
    if max_messages > MAX_MESSAGES:
        raise ValueError(f"max_messages cannot exceed {MAX_MESSAGES}")
    if max_bytes > MAX_INPUT_BYTES:
        raise ValueError(f"max_bytes cannot exceed {MAX_INPUT_BYTES}")
    if isinstance(messages, (str, bytes, bytearray, Mapping, set, frozenset)):
        raise TypeError("messages must be an ordered iterable of Message values")
    _checkpoint(cancellation)
    iterator: Iterator[Message] | _CancellableHistory
    try:
        iterator = iter(messages)
    except TypeError as error:
        raise TypeError("messages must be an iterable of Message values") from error

    if cancellation is not None:
        iterator = _CancellableHistory(iterator, cancellation)
    with _finalize_iterator(iterator):
        _checkpoint(cancellation)
        result: list[dict[str, object]] = []
        calls: set[str] = set()
        results: set[str] = set()
        used_bytes = 2  # The outer array's opening and closing brackets.
        if used_bytes > max_bytes:
            raise ValueError("input exceeds max_bytes")
        for message in iterator:
            _checkpoint(cancellation)
            if len(result) >= max_messages:
                raise ValueError("input exceeds max_messages")
            if not isinstance(message, Message):
                raise TypeError("messages must contain Message values")
            part = message.content[0] if message.role == "tool" else None

            if message.role == "user":
                result.append({"role": "user", "content": _text_content(message, cancellation)})
            elif message.role == "assistant" and isinstance(message.content[0], FunctionCallPart):
                call = message.content[0]
                if call.call_id in calls:
                    raise ValueError("duplicate function call id") from None
                calls.add(call.call_id)
                result.append({
                    "type": "function_call",
                    "call_id": call.call_id,
                    "name": call.name,
                    "arguments": call.arguments,
                })
            elif message.role == "assistant":
                result.append({"role": "assistant", "content": _text_content(message, cancellation)})
            else:
                call_id = message.tool_call_id
                assert call_id is not None and isinstance(part, TextPart)
                if call_id not in calls:
                    raise ValueError("tool result has no preceding function call") from None
                if call_id in results:
                    raise ValueError("duplicate tool result for function call") from None
                results.add(call_id)
                result.append({
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": part.text,
                })
            _checkpoint(cancellation)
            used_bytes += int(len(result) > 1)  # Comma between array items.
            for size in _json_byte_sizes(result[-1]):
                _checkpoint(cancellation)
                used_bytes += size
                if used_bytes > max_bytes:
                    raise ValueError("input exceeds max_bytes")

        _checkpoint(cancellation)
        missing_results = calls - results
        if missing_results:
            raise ValueError("function calls are missing results") from None
    _checkpoint(cancellation)
    return result


def _exchange_question(proposal: dict) -> dict:
    if (type(proposal) is not dict or proposal.keys() - {"model", "input", "instructions", "tools"}
            or type(proposal.get("model")) is not str or not proposal["model"].strip()
            or type(proposal.get("instructions", "")) is not str):
        raise ValueError("expected an ordinary direct proposal")
    tools = proposal.get("tools", [])
    if type(tools) is not list or any(type(tool) is not dict for tool in tools):
        raise ValueError("expected direct tool definitions")
    inputs = proposal.get("input")
    if (type(inputs) is not list or not inputs or any(
            type(item) is not dict or set(item) != {"role", "content"}
            or item["role"] not in ("user", "assistant") or type(item["content"]) is not str
            for item in inputs) or inputs[-1]["role"] != "user"):
        raise ValueError("expected direct text history ending in a user question")
    return inputs[-1]


def _same_json(left: object, right: object) -> bool:
    """Compare retained JSON without losing numeric types or the sign of zero."""
    pending = [(left, right)]
    while pending:
        left, right = pending.pop()
        if type(left) is not type(right):
            return False
        if type(left) is dict:
            if left.keys() != right.keys():
                return False
            pending.extend((value, right[key]) for key, value in left.items())
        elif type(left) is list:
            if len(left) != len(right):
                return False
            pending.extend(zip(left, right))
        elif left != right:
            return False
        elif type(left) is float and math.copysign(1, left) != math.copysign(1, right):
            return False
    return True


def _check_telemetry(telemetry: dict, model: str, initial: dict, final: dict) -> None:
    from .telemetry import _usage

    if type(telemetry) is not dict or type(telemetry.get("usage")) is not dict:
        raise ValueError("missing direct telemetry")
    first = telemetry.get("time_to_first_response_seconds")
    total = telemetry.get("total_latency_seconds")
    if (type(first) is not float or type(total) is not float or not 0 <= first <= total < math.inf
            or initial["id"] == final["id"]):
        raise ValueError("invalid direct response timing or identity")
    detailed = "total_tokens" in telemetry["usage"]
    before, after = (_usage(response, include_usage_details=detailed) for response in (initial, final))
    usage = {key: None if value is None or after[key] is None else value + after[key]
             for key, value in before.items()}
    if not _same_json(telemetry, {
        "status": "completed", "model": model, "response_count": 2, "tool_calls": 1,
        "response_ids": [initial["id"], final["id"]], "usage": usage, "timing_error": None,
        "time_to_first_response_seconds": first, "total_latency_seconds": total,
    }):
        raise ValueError("telemetry does not match the observed exchange")


def _exchange_response(effect: dict, model_call_id: str, request: dict) -> dict:
    expected_call = {"type": "model_request", "call_id": model_call_id,
                     "name": "responses.create", "arguments": request}
    result = effect["result"]
    if (effect["call_id"] != model_call_id or not _same_json(effect["tool_call"], expected_call)
            or type(result) is not dict or set(result) != {"type", "response"}
            or result["type"] != "model_response" or type(result["response"]) is not dict):
        raise ValueError("model effect does not match the direct request")
    response = result["response"]
    output = response.get("output")
    if (type(response.get("id")) is not str or not response["id"].strip()
            or response.get("status") != "completed" or response.get("error") is not None
            or response.get("incomplete_details") is not None
            or ("previous_response_id" in response
                and response["previous_response_id"] != request.get("previous_response_id"))
            or type(output) is not list or len(output) != 1 or type(output[0]) is not dict
            or output[0].get("status", "completed") != "completed"):
        raise ValueError("expected one completed model output")
    return response


def _exchange_answer(item: dict) -> str:
    content = item.get("content")
    if (item.get("type") != "message" or item.get("role") != "assistant"
            or type(content) is not list or not content
            or any(type(part) is not dict or part.get("type") != "output_text"
                   or type(part.get("text")) is not str for part in content)):
        raise ValueError("expected a text-only assistant answer")
    return "".join(part["text"] for part in content)


def _exchange_effects(row: dict, session_id: str, turn_id: str, count: int) -> list[dict]:
    if (type(row) is not dict or set(row) != {
            "id", "session_id", "turn_id", "status", "request", "response", "effects"}
            or type(row["id"]) is not int or row["id"] <= 0
            or row["session_id"] != session_id or row["turn_id"] != turn_id
            or row["status"] != "published"):
        raise ValueError("expected the selected published recovery row")
    effects = row["effects"]
    if type(effects) is not list or len(effects) != count:
        expected = "three" if count == 3 else "four"
        raise ValueError(f"expected exactly {expected} effects")
    for effect in effects:
        if (type(effect) is not dict or set(effect) != {
                "effect_id", "call_id", "status", "tool_call", "result"}
                or type(effect["call_id"]) is not str or effect["status"] != "observed"):
            raise ValueError("expected complete observed effects")
        _bounded_name(effect["effect_id"], "effect_id")
    if any(len({effect[key] for effect in effects}) != count for key in ("effect_id", "call_id")):
        raise ValueError("ambiguous exchange identities")
    return effects


def _check_read_admission(
    entry: dict, receipt: ConsumptionReceipt, session_id: str, effect_id: str,
    function: FunctionCallPart, proposal: dict,
) -> None:
    from .grant_store import ConsumptionReceipt
    from .tool_permissions import PermissionGrant
    from .tools import _arguments, _schema
    from .world_tools import _admission_call, _permission

    if not isinstance(receipt, ConsumptionReceipt):
        raise TypeError("admission_receipt must be a ConsumptionReceipt")
    try:
        definition, = [tool for tool in proposal["tools"] if tool.get("name") == function.name]
        evidence = entry["tool_call"]["arguments"]
        binding = evidence["binding"]
        if (definition["type"] != "function" or definition["strict"] is not False
                or type(binding) is not str or not binding.strip()
                or entry["effect_id"] != effect_id + ":world-admission" or entry["call_id"] != entry["effect_id"]
                or receipt.attempt_id != effect_id or receipt.call_id != function.call_id
                or type(receipt.revision) is not int or receipt.revision < 2
                or type(receipt.claimed_at) not in (int, float)
                or not isinstance(receipt.grant, PermissionGrant) or receipt.grant.revoked_at is not None):
            raise ValueError("invalid read admission identity")
        parameters, arguments = definition["parameters"], json.loads(function.arguments)
        permission = _permission(session_id, function.name, binding, parameters, "read", arguments)
        _schema(parameters)
        _arguments(arguments, parameters)
        expected = _admission_call(function.name, binding, arguments, receipt, evidence["claim"]["claimed_at"], None)
        if (receipt.grant.proposal != permission or not _same_json(entry["tool_call"], expected)
                or not _same_json(entry["result"], {"type": "world_admission", "evidence": expected["arguments"]})):
            raise ValueError("inconsistent read admission")
    except (KeyError, OverflowError, TypeError, ValueError):
        raise ValueError("expected a matching observed world read admission and receipt") from None


def _governed_exchange(
    proposal: dict, binding: ConversationBinding | None, authority: Authority | None, session_id: str,
) -> tuple[dict, dict]:
    from dataclasses import asdict, replace

    from .authority import Authority
    from .context import ContextItem, Passage, Source
    from .context_request import prepare_context_request
    from .conversation_context import ConversationBinding

    if not isinstance(binding, ConversationBinding) or not isinstance(authority, Authority):
        raise TypeError("governed exchange requires ConversationBinding and Authority")
    try:
        if type(proposal) is not dict:
            raise ValueError("invalid governed exchange proposal")
        context, request = proposal["context"], proposal["request"]
        if type(context) is not dict or type(request) is not dict or type(context["request"]) is not dict:
            raise ValueError("invalid governed exchange request")
        captured = context["request"]
        if (set(proposal) != {"schema", "context", "request"}
                or proposal["schema"] != "plaino.session.proposal/1"
                or set(context) != {"schema", "binding", "request", "origins", "provenance"}
                or context["schema"] != "plaino.conversation.submission/1"
                or not _same_json(context["binding"], asdict(binding))
                or binding.session_scope != session_id or authority.scope != binding.project_scope
                or binding.authority_revision > authority.revision
                or set(captured) != {"model", "instructions", "input"}
                or request.keys() - captured.keys() - {"tools"}
                or not _same_json(captured, {key: request[key] for key in captured})):
            raise ValueError("mismatched governed exchange binding or request")
        _bounded_name(request["model"], "model")
        _bounded_text(captured["instructions"], "instructions", MAX_INPUT_BYTES)
        tools = request.get("tools", [])
        origins, entries = context["origins"], context["provenance"]
        if (type(tools) is not list or any(type(tool) is not dict for tool in tools)
                or type(origins) is not list or type(entries) is not list
                or not 0 < len(origins) == len(entries) <= 4096
                or origins[-1] != "current_input" or origins.count("current_input") != 1
                or type(captured["input"]) is not list):
            raise ValueError("invalid governed exchange context")
        groups = ("governing", "selected", "required_effect", "recent", "current_input")
        items, passages, governing, recent = [], [], [], []
        group = input_index = 0
        for origin, entry in zip(origins, entries, strict=True):
            group = groups.index(origin, group)
            source = Source(**entry["source"])
            if origin == "governing":
                start, end = entry["request_start"], entry["request_end"]
                if type(start) is not int or type(end) is not int or source.scope != binding.project_scope:
                    raise ValueError("invalid historical instruction provenance")
                text = captured["instructions"][start:end]
            else:
                text = captured["input"][input_index]["content"][0]["text"]
                input_index += 1
                _bounded_text(text, "context text", MAX_INPUT_BYTES)
                if origin in ("selected", "required_effect"):
                    text = json.loads(text)["text"]
                if origin == "required_effect" and source.scope not in (session_id, binding.project_scope):
                    raise ValueError("foreign required effect")
                if origin in ("recent", "current_input") and (
                        source.scope != session_id or source.role not in (
                            ("user",) if origin == "current_input" else ("user", "assistant"))):
                    raise ValueError("foreign session message")
            passage = Passage(source, entry["start"], entry["end"], text)
            passages.append(passage)
            if origin == "governing":
                governing.append(passage)
                passage = replace(passage, source=replace(source, scope=session_id))
            elif origin == "recent":
                recent.append(passage)
            items.append(ContextItem(("instruction", "evidence", "evidence", "message", "message")[group], passage))
        authority.verify_instruction_basis(binding.authority_revision, tuple(governing))
        if passages[-1] in recent:
            raise ValueError("repeated current input")
        rebuilt = prepare_context_request(session_id, items, model=request["model"],
                                          max_items=4096, max_bytes=MAX_INPUT_BYTES)
        provenance = [dict(asdict(entry), source=asdict(passage.source), request_path=list(entry.request_path))
                      for entry, passage in zip(rebuilt.provenance, passages, strict=True)]
        if not _same_json(rebuilt.payload, captured) or not _same_json(provenance, entries):
            raise ValueError("misaligned governed exchange provenance")
        return request, {"role": "user", "content": passages[-1].text}
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError("invalid governed exchange context") from error


def published_tool_exchange(
    row: dict, *, session_id: str, turn_id: str, call_id: str,
    max_messages: int, max_bytes: int,
    binding: ConversationBinding | None = None, authority: Authority | None = None,
    admission_receipt: ConsumptionReceipt | None = None,
) -> tuple[Message, ...]:
    """Select one finished direct tool exchange from a recovery row.

    Governed rows require the saved binding and the current authority together.
    A WorldTools read additionally requires its independent grant receipt.
    References locate journal effects, not authority. This projection neither
    reads a store nor continues a response; the host owns subsequent submission.
    """
    _bounded_name(session_id, "session_id")
    _bounded_name(turn_id, "turn_id")
    _bounded_name(call_id, "call_id", max_chars=MAX_CALL_ID_CHARS)
    if (binding is None) != (authority is None):
        raise ValueError("binding and authority must be supplied together")
    count = 3 if admission_receipt is None else 4
    first, tool, *admissions, last = _exchange_effects(row, session_id, turn_id, count)
    proposal = row["request"]
    if binding is not None or authority is not None:
        proposal, question = _governed_exchange(proposal, binding, authority, session_id)
    else:
        question = _exchange_question(proposal)
    initial = _exchange_response(first, f"{turn_id}:model:0", proposal)
    call = initial["output"][0]
    result = tool["result"]
    if (call.get("type") != "function_call" or call.get("call_id") != call_id
            or call.get("role", "assistant") != "assistant" or "content" in call
            or type(call.get("arguments")) is not str
            or tool["call_id"] != call_id or not _same_json(tool["tool_call"], call)
            or type(result) is not dict or set(result) != {"type", "call_id", "output"}
            or result["type"] != "function_call_output" or result["call_id"] != call_id
            or type(result["output"]) is not str):
        raise ValueError("expected the selected function call and its exact output")
    function = FunctionCallPart(call_id, call.get("name"), call["arguments"])
    if admission_receipt is not None:
        _check_read_admission(admissions[0], admission_receipt, session_id, tool["effect_id"], function, proposal)
    continuation = {**proposal, "previous_response_id": initial["id"], "input": [result]}
    final = _exchange_response(last, f"{turn_id}:model:1", continuation)
    answer = final["output"][0]
    text = _exchange_answer(answer)
    publication = row["response"]
    if (type(publication) is not dict or set(publication) != {
            "schema", "messages", "responses", "output", "telemetry"}
            or publication["schema"] != "plaino.session.turn/1"
            or not _same_json(publication["messages"], [question, {"role": "assistant", "content": text}])
            or not _same_json(publication["responses"], [initial, final])
            or not _same_json(publication["output"], [call, answer])):
        raise ValueError("publication does not match the observed exchange")
    _check_telemetry(publication["telemetry"], proposal["model"], initial, final)

    def message(role: Role, part: ContentPart, effect: dict) -> Message:
        source = SourceReference(session_id, turn_id, effect["effect_id"], role)
        return Message(role, (part,), (source,), call_id if role == "tool" else None)

    history = (message("user", TextPart(question["content"]), first),
               message("assistant", function, first),
               message("tool", TextPart(result["output"]), tool),
               message("assistant", TextPart(text), last))
    to_responses_input(history, max_messages=max_messages, max_bytes=max_bytes)
    return history
