"""Incremental decoding for Responses API server-sent events."""

from collections.abc import Iterable, Iterator
from functools import partial
import codecs
import inspect
import json
import math
import re
from typing import Any

from .cancellation import CancellationToken


MAX_FRAME_BYTES = 1_048_576
"""Maximum UTF-8 size of one SSE frame, including its line endings."""

_DECODE_CHUNK_BYTES = 4096
_LINE_ENDINGS = re.compile(b"[\r\n]")
_SURROGATES = re.compile(r"[\ud800-\udfff]")


class SSEFrameTooLargeError(ValueError):
    """Raised when an SSE frame exceeds :data:`MAX_FRAME_BYTES`."""


class SSEStreamTooLargeError(ValueError):
    """Raised when consumed SSE bytes exceed the caller's stream limit."""


class IncompleteSSEFrameError(ValueError):
    """Raised when the stream ends before a pending SSE frame is delimited."""


def _reject_json_constant(_: str) -> None:
    raise ValueError("non-standard JSON constant")


def _parse_finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("JSON number exceeds finite float range")
    return number


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name, value in pairs:
        if name in result:
            raise ValueError("duplicate JSON object member")
        result[name] = value
    return result


def _validate_unicode_scalars(value: Any) -> None:
    # Decoded JSON can approach the parser's recursion limit. Walk it without
    # consuming another Python call frame for each nested container.
    pending = [value]
    while pending:
        current = pending.pop()
        if isinstance(current, str):
            if _SURROGATES.search(current):
                raise ValueError("SSE data event contains a lone surrogate")
        elif isinstance(current, dict):
            pending.extend(current.keys())
            pending.extend(current.values())
        elif isinstance(current, list):
            pending.extend(current)


def _apply_event_name(event: dict[str, Any], name: str | None) -> None:
    if "type" not in event:
        if name is None:
            raise ValueError("SSE event has no type")
        event["type"] = name
        return
    kind = event["type"]
    if not isinstance(kind, str) or not kind.strip():
        raise ValueError("SSE event type must be a nonblank string")
    if name is not None and kind != name:
        raise ValueError("SSE event name and type disagree")


def _decode_segments(chunk: bytes) -> Iterator[bytes]:
    """Bound decoding work without decoding past a possible event boundary."""
    for offset in range(0, len(chunk), _DECODE_CHUNK_BYTES):
        block = chunk[offset:offset + _DECODE_CHUNK_BYTES]
        start = 0
        for ending in _LINE_ENDINGS.finditer(block):
            yield block[start:ending.end()]
            start = ending.end()
        if start < len(block):
            yield block[start:]


def _close_chunks(reader: Iterator[bytes]) -> None:
    close = getattr(reader, "close", None)
    if close is None:
        return
    # Inspect the callable itself and callable-instance implementations without
    # invoking deferred bodies or following a synchronous wrapper's __wrapped__.
    probe = close
    seen: list[object] = []
    while not any(probe is previous for previous in seen):
        seen.append(probe)
        if isinstance(probe, partial):
            implementation = inspect.getattr_static(type(probe), "__call__")
            if implementation is partial.__call__:
                probe = partial.func.__get__(probe)
                continue
            if not inspect.isfunction(implementation):
                break
            probe = implementation
        if (inspect.iscoroutinefunction(probe) or inspect.isgeneratorfunction(probe)
                or inspect.isasyncgenfunction(probe)):
            raise TypeError("SSE chunk reader close must complete synchronously")
        if inspect.isroutine(probe):
            break
        probe = getattr(type(probe), "__call__", None)
        if probe is None:
            break
    result = close()
    if (inspect.isawaitable(result) or inspect.isgenerator(result)
            or inspect.isasyncgen(result)):
        # Dispose a fresh native coroutine without running its deferred body or
        # leaving an unawaited-coroutine warning. Other deferred resources remain
        # caller-owned; advancing them could execute unrelated work.
        if (inspect.iscoroutine(result)
                and inspect.getcoroutinestate(result) == inspect.CORO_CREATED):
            result.close()
        raise TypeError("SSE chunk reader close must complete synchronously")


def _checkpoint(cancellation: CancellationToken | None) -> None:
    if cancellation is not None:
        cancellation.checkpoint()


def _iter_sse(
    chunks: Iterable[bytes], close_chunks: bool, cancellation: CancellationToken | None,
    max_stream_bytes: int | None, event_type_from_name: bool,
) -> Iterator[dict[str, Any]]:
    _checkpoint(cancellation)
    reader = iter(chunks)
    try:
        for event in _parse_sse(reader, cancellation, max_stream_bytes, event_type_from_name):
            _checkpoint(cancellation)
            yield event
            _checkpoint(cancellation)
        _checkpoint(cancellation)
    except BaseException as primary:
        if close_chunks:
            try:
                _close_chunks(reader)
            except BaseException as cleanup:
                if isinstance(primary, GeneratorExit):
                    raise
                raise primary from cleanup
        raise
    else:
        if close_chunks:
            _close_chunks(reader)
        _checkpoint(cancellation)


def iter_sse(
    chunks: Iterable[bytes], *, close_chunks: bool = False,
    cancellation: CancellationToken | None = None,
    max_stream_bytes: int | None = None,
    event_type_from_name: bool = False,
) -> Iterator[dict[str, Any]]:
    """Yield JSON objects from Responses API SSE ``data`` events.

    UTF-8 sequences and protocol lines may cross input chunk boundaries. LF,
    CRLF, and lone CR line endings are accepted. By default only ``data``
    fields matter. Multiple data lines are joined with a newline as
    required by SSE before JSON decoding. The JSON object is yielded without
    filtering, so tool, usage, unknown, and provider error events are retained
    in their original order.

    Complete events are yielded before a later malformed frame is examined,
    even when both arrive in one chunk. ``[DONE]`` ends iteration without
    validating trailing bytes and is not yielded. It is a transport terminator,
    not evidence that a response completed successfully. An unterminated frame,
    invalid UTF-8 or JSON (including decoder recursion exhaustion), duplicate
    object member (at any depth), non-finite number, lone surrogate in any
    decoded string or key, non-object event, or
    frame larger than :data:`MAX_FRAME_BYTES` raises ``ValueError`` (or its
    specific subclass).
    A complete final event must therefore include its SSE blank-line delimiter.
    ``max_stream_bytes`` optionally limits cumulative raw input to a positive
    integer number of bytes, including ignored frames, delimiters and partial
    UTF-8 sequences. Excess input raises ``SSEStreamTooLargeError``. Bytes
    after a delimited ``[DONE]`` are excluded. The default is unlimited.
    ``event_type_from_name`` must be a bool. When true, one nonblank SSE ``event`` field
    supplies a missing top-level ``type`` for that frame only. A supplied JSON
    type must be a nonblank string and match any frame name exactly. Missing,
    repeated or conflicting discriminators raise ``ValueError``. Normalized
    dictionaries are derived events, not the original wire framing.
    ``close_chunks`` must be a bool. By default the acquired chunk iterator is
    borrowed and never closed. With ownership enabled, its optional synchronous
    ``close()`` is called once on exhaustion, failure or started-parser closure.
    The iterable itself is not closed unless it is that acquired iterator.
    Cleanup failures propagate; a concurrent parsing/input failure remains the
    primary exception with the cleanup failure as its explicit cause.
    ``cancellation`` accepts only ``CancellationToken`` or ``None``. Cooperative
    checkpoints run before acquisition, around reader pulls, between bounded
    decoding segments and before event delivery or successful EOF/``[DONE]``.
    A request raises ``CancellationRequested`` with the token's reason/turn ID;
    owned-reader cleanup precedes propagation. Checkpoints cannot preempt a
    blocking input pull or ``json.loads``. No stop or remote outcome is recorded.
    Construction stays lazy, including acquisition and cleanup. This parser
    performs no network access and owns no response or turn lifecycle.
    """
    if type(event_type_from_name) is not bool:
        raise TypeError("event_type_from_name must be a bool")
    if type(close_chunks) is not bool:
        raise TypeError("close_chunks must be a bool")
    if cancellation is not None and not isinstance(cancellation, CancellationToken):
        raise TypeError("cancellation must be a CancellationToken or None")
    if max_stream_bytes is not None:
        if type(max_stream_bytes) is not int:
            raise TypeError("max_stream_bytes must be an integer or None")
        if max_stream_bytes < 1:
            raise ValueError("max_stream_bytes must be positive")
    return _iter_sse(chunks, close_chunks, cancellation, max_stream_bytes, event_type_from_name)


def _parse_sse(
    chunks: Iterator[bytes], cancellation: CancellationToken | None,
    remaining_bytes: int | None, event_type_from_name: bool,
) -> Iterator[dict[str, Any]]:
    decoder = codecs.getincrementaldecoder("utf-8")("strict")
    line: list[str] = []
    data_lines: list[str] = []
    event_name: str | None = None
    frame_bytes = 0
    pending_cr = False
    skip_lf = False
    at_stream_start = True
    terminated = False

    def add_bytes(count: int) -> None:
        nonlocal frame_bytes
        frame_bytes += count
        if frame_bytes > MAX_FRAME_BYTES:
            raise SSEFrameTooLargeError(
                f"SSE frame exceeds {MAX_FRAME_BYTES} bytes"
            )

    def finish_line() -> dict[str, Any] | None:
        nonlocal frame_bytes, data_lines, event_name, terminated
        text = "".join(line)
        line.clear()
        if not text:
            frame_bytes = 0
            name, event_name = event_name, None
            if not data_lines:
                return None
            payload = "\n".join(data_lines)
            data_lines = []
            if payload == "[DONE]":
                terminated = True
                return None
            try:
                event = json.loads(
                    payload,
                    parse_constant=_reject_json_constant,
                    parse_float=_parse_finite_float,
                    object_pairs_hook=_unique_object,
                )
            except (json.JSONDecodeError, ValueError, RecursionError):
                raise ValueError("SSE data event is not valid JSON") from None
            if not isinstance(event, dict):
                raise ValueError("SSE data event must be a JSON object")
            _validate_unicode_scalars(event)
            if event_type_from_name:
                _apply_event_name(event, name)
            return event

        if text.startswith(":"):
            return None
        field, separator, value = text.partition(":")
        if separator and value.startswith(" "):
            value = value[1:]
        if field == "data":
            data_lines.append(value)
        elif event_type_from_name and field == "event":
            if event_name is not None or not value.strip():
                raise ValueError("SSE event name must be unique and nonblank")
            event_name = value
        return None

    def consume(decoded: str) -> Iterator[dict[str, Any]]:
        nonlocal pending_cr, skip_lf, at_stream_start
        for character in decoded:
            width = len(character.encode("utf-8"))
            if at_stream_start:
                at_stream_start = False
                if character == "\ufeff":
                    add_bytes(width)
                    continue
            if skip_lf:
                skip_lf = False
                if character == "\n":
                    continue
            add_bytes(width)
            if character == "\r":
                if line or frame_bytes == MAX_FRAME_BYTES or remaining_bytes == 0:
                    pending_cr = True
                    continue
                skip_lf = True
            elif character == "\n":
                pending_cr = False
            else:
                line.append(character)
                continue
            result = finish_line()
            if terminated:
                return
            if result is not None:
                yield result

    while True:
        _checkpoint(cancellation)
        try:
            chunk = next(chunks)
        except StopIteration:
            _checkpoint(cancellation)
            break
        _checkpoint(cancellation)
        if not isinstance(chunk, bytes):
            raise TypeError("SSE chunks must be bytes")
        for segment in _decode_segments(chunk):
            _checkpoint(cancellation)
            # Resolve a lone CR before decoding the next line. That line may
            # contain invalid UTF-8, while this one may complete an event/DONE.
            if pending_cr and not segment.startswith(b"\n"):
                pending_cr = False
                result = finish_line()
                if terminated:
                    return
                if result is not None:
                    yield result
            overflow = remaining_bytes is not None and len(segment) > remaining_bytes
            if remaining_bytes is not None:
                if overflow:
                    segment = segment[:remaining_bytes]
                remaining_bytes -= len(segment)
            try:
                decoded = decoder.decode(segment, final=False)
            except UnicodeDecodeError:
                raise ValueError("SSE stream is not valid UTF-8") from None
            yield from consume(decoded)
            if terminated:
                return
            # Buffered UTF-8 prefixes already arrived on the wire. Check them
            # now, but count their full character only once when it decodes.
            if frame_bytes + len(decoder.getstate()[0]) > MAX_FRAME_BYTES:
                raise SSEFrameTooLargeError(
                    f"SSE frame exceeds {MAX_FRAME_BYTES} bytes"
                )
            if overflow:
                raise SSEStreamTooLargeError("SSE stream exceeds max_stream_bytes")

    try:
        tail = decoder.decode(b"", final=True)
    except UnicodeDecodeError:
        raise ValueError("SSE stream is not valid UTF-8") from None
    yield from consume(tail)
    if pending_cr:
        pending_cr = False
        result = finish_line()
        if terminated:
            return
        if result is not None:
            yield result
    if line or data_lines or frame_bytes:
        raise IncompleteSSEFrameError("SSE stream ended with an unterminated frame")
