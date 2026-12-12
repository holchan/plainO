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
from typing import Literal, TypeAlias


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


@contextmanager
def _finalize_iterator(iterator: Iterator[object]) -> Iterator[None]:
    """Release an acquired iterator without replacing an admission failure."""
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
            if primary is not None:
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


def to_responses_input(
    messages: Iterable[Message],
    *,
    max_messages: int = MAX_MESSAGES,
    max_bytes: int = MAX_INPUT_BYTES,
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
    """
    _bound("max_messages", max_messages)
    _bound("max_bytes", max_bytes)
    if max_messages > MAX_MESSAGES:
        raise ValueError(f"max_messages cannot exceed {MAX_MESSAGES}")
    if max_bytes > MAX_INPUT_BYTES:
        raise ValueError(f"max_bytes cannot exceed {MAX_INPUT_BYTES}")
    if isinstance(messages, (str, bytes, bytearray, Mapping, set, frozenset)):
        raise TypeError("messages must be an ordered iterable of Message values")
    try:
        iterator = iter(messages)
    except TypeError as error:
        raise TypeError("messages must be an iterable of Message values") from error

    with _finalize_iterator(iterator):
        result: list[dict[str, object]] = []
        calls: set[str] = set()
        results: set[str] = set()
        used_bytes = 2  # The outer array's opening and closing brackets.
        if used_bytes > max_bytes:
            raise ValueError("input exceeds max_bytes")
        for message in iterator:
            if len(result) >= max_messages:
                raise ValueError("input exceeds max_messages")
            if not isinstance(message, Message):
                raise TypeError("messages must contain Message values")
            part = message.content[0] if message.role == "tool" else None

            if message.role == "user":
                content = [part for part in message.content if isinstance(part, TextPart)]
                result.append({
                    "role": "user",
                    "content": [{"type": "input_text", "text": item.text} for item in content],
                })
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
                content = [part for part in message.content if isinstance(part, TextPart)]
                result.append({
                    "role": "assistant",
                    "content": [{"type": "input_text", "text": item.text} for item in content],
                })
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
            used_bytes += int(len(result) > 1)  # Comma between array items.
            for size in _json_byte_sizes(result[-1]):
                used_bytes += size
                if used_bytes > max_bytes:
                    raise ValueError("input exceeds max_bytes")

        missing_results = calls - results
        if missing_results:
            raise ValueError("function calls are missing results") from None
        return result
