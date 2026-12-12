"""Pure Responses request preparation from explicitly assembled context."""

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from io import StringIO
import inspect
import json
from typing import Literal

from .context import ContextItem, Passage, Source
from .messages import MAX_INPUT_BYTES, MAX_MESSAGES, MAX_TEXT_BYTES


@dataclass(frozen=True, slots=True)
class RequestProvenance:
    """One occurrence's original range and location in the prepared payload.

    Request offsets are half-open Python character indices in the string at
    request_path. For evidence they cover the entire JSON envelope string.
    """

    item_index: int
    kind: Literal["instruction", "evidence", "message"]
    source: Source
    start: int
    end: int
    request_path: tuple[str | int, ...]
    request_start: int
    request_end: int


@dataclass(frozen=True, slots=True)
class PreparedContextRequest:
    """Caller-owned mutable wire payload and immutable local provenance."""

    payload: dict[str, object]
    provenance: tuple[RequestProvenance, ...]


def _close_iterator(iterator: Iterator[ContextItem]) -> None:
    close = getattr(iterator, "close", None)
    if close is None:
        return
    for candidate in (close, getattr(close, "__call__", None)):
        if (inspect.iscoroutinefunction(candidate)
                or inspect.isgeneratorfunction(candidate)
                or inspect.isasyncgenfunction(candidate)):
            raise TypeError("request iterator cleanup must be synchronous")
    returned = close()
    if (inspect.isawaitable(returned) or inspect.isgenerator(returned)
            or inspect.isasyncgen(returned)):
        # Dispose only an unstarted native coroutine, without executing work or
        # caller finalizers belonging to already suspended deferred objects.
        if (inspect.iscoroutine(returned)
                and inspect.getcoroutinestate(returned) == inspect.CORO_CREATED):
            returned.close()
        raise TypeError("request iterator cleanup must be synchronous") from None


def _bound(name: str, value: int) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


def _name(name: str, value: str) -> None:
    if not isinstance(value, str) or not any(not char.isspace() for char in value):
        raise ValueError(f"{name} must be a nonempty string")
    _scalar_text(name, value)


def _scalar_text(name: str, value: str) -> None:
    # Reject code units directly: an encoding exception would retain caller text.
    if any("\ud800" <= char <= "\udfff" for char in value):
        raise ValueError(f"{name} must contain only Unicode scalar values") from None


def _json_string_chunks(value: str) -> Iterator[str]:
    """Yield exactly one ensure_ascii=False JSON string in bounded chunks."""
    yield '"'
    # Escaping is character-local, including for supplementary scalar values.
    # Even six-character control escapes and four-byte Python string storage
    # leave ample room below 64 KiB for simultaneously live inner/outer chunks,
    # slices, UTF-8 encodings and the stdlib encoder's temporary storage.
    for start in range(0, len(value), 256):
        yield json.dumps(
            value[start:start + 256], ensure_ascii=False, allow_nan=False,
        )[1:-1]
    yield '"'


def _json_string_size(value: str) -> int:
    return sum(len(chunk.encode("utf-8")) for chunk in _json_string_chunks(value))


def _utf8_size(value: str) -> int:
    return sum(len(value[start:start + 256].encode("utf-8"))
               for start in range(0, len(value), 256))


def _evidence_chunks(source: Source, passage: Passage) -> Iterator[str]:
    """Yield the compact envelope without constructing its complete text."""
    yield '{"kind":"evidence","source":{"scope":'
    yield from _json_string_chunks(source.scope)
    for name in ("key", "revision", "role"):
        yield f',"{name}":'
        yield from _json_string_chunks(getattr(source, name))
    yield '},"start":'
    yield str(passage.start)
    yield ',"end":'
    yield str(passage.end)
    yield ',"text":'
    yield from _json_string_chunks(passage.text)
    yield '}'


def _evidence_sizes(source: Source, passage: Passage) -> tuple[int, int]:
    """Count both text-part UTF-8 and the outer JSON string, without an envelope."""
    text_bytes, json_bytes = 0, 2  # Outer string quotes.
    for chunk in _evidence_chunks(source, passage):
        text_bytes += len(chunk.encode("utf-8"))
        json_bytes += _json_string_size(chunk) - 2
    return text_bytes, json_bytes


def _evidence_envelope(source: Source, passage: Passage) -> str:
    """Materialize only an admitted payload string; escaping scratch stays bounded."""
    with StringIO() as output:
        output.writelines(_evidence_chunks(source, passage))
        return output.getvalue()


def _text_message_size(role: str, text_json_size: int) -> int:
    return (len('{"role":') + _json_string_size(role)
            + len(',"content":[{"type":"input_text","text":')
            + text_json_size + len('}]}'))


def prepare_context_request(
    scope: str,
    items: Iterable[ContextItem],
    *,
    model: str,
    max_items: int,
    max_bytes: int,
) -> PreparedContextRequest:
    """Prepare all supplied context or raise without publishing a partial result.

    Input must retain assemble's instruction/evidence/message group order.
    Only selected evidence may cross scopes. Byte accounting covers the entire
    compact request JSON (ensure_ascii=False, strict UTF-8), not just text.
    The empty request is checked before opening items, and every occurrence is
    checked before requesting another. The messages value layer's safety limits
    also apply. Each acquired iterator's optional synchronous close finishes
    before returning or raising; cleanup failure blocks success or becomes the
    original failure's cause. Callers own selection, reader I/O, currentness,
    authority decisions and submission.
    """
    _bound("max_items", max_items)
    _bound("max_bytes", max_bytes)
    _name("scope", scope)
    _name("model", model)
    if isinstance(items, (str, bytes, bytearray, Mapping, set, frozenset)):
        raise TypeError("items must be an ordered iterable of ContextItem values")

    used_bytes = (len('{"model":') + _json_string_size(model)
                  + len(',"instructions":"","input":[]}'))
    if used_bytes > max_bytes:
        raise ValueError("request exceeds max_bytes")
    instructions: list[str] = []
    instruction_chars = 0
    messages: list[dict[str, object]] = []
    input_bytes = 2  # The empty array's brackets are already in used_bytes.
    provenance: list[RequestProvenance] = []
    group_order = {"instruction": 0, "evidence": 1, "message": 2}
    last_group = 0

    # Keep acquisition and cleanup outside a generator boundary so caller
    # StopIteration failures retain their identity instead of PEP 479 wrapping.
    iterator = iter(items)
    primary: BaseException | None = None
    try:
        index = 0
        while True:
            try:
                item = next(iterator)
            except StopIteration:
                break
            # Inspect at most one excess occurrence, even for infinite iterators.
            if index >= max_items:
                raise ValueError("request exceeds max_items")
            if not isinstance(item, ContextItem):
                raise TypeError("items must contain ContextItem values")
            if item.kind not in group_order:
                raise ValueError("unknown context kind")
            group = group_order[item.kind]
            if group < last_group:
                raise ValueError("context kind groups must be instruction, evidence, message in order")
            last_group = group
            passage = item.passage
            if not isinstance(passage, Passage):
                raise TypeError("context item must contain a Passage")
            source = passage.source
            for name in ("scope", "key", "revision", "role"):
                _name(f"source {name}", getattr(source, name))
            if item.kind != "evidence" and source.scope != scope:
                raise ValueError(f"{item.kind} scope must match the request scope")
            if len(passage.text) > max_bytes:
                raise ValueError("request exceeds max_bytes")
            _scalar_text("passage text", passage.text)

            if item.kind == "instruction":
                separator = 2 if instructions else 0
                start = instruction_chars + separator
                instruction_chars = start + len(passage.text)
                # Quotes already belong to the empty instructions string. Each LF
                # in the joining separator becomes two bytes in JSON (backslash+n).
                used_bytes += _json_string_size(passage.text) - 2 + 2 * separator
                if used_bytes > max_bytes:
                    raise ValueError("request exceeds max_bytes")
                instructions.append(passage.text)
                path: tuple[str | int, ...] = ("instructions",)
                end = instruction_chars
            else:
                if item.kind == "evidence":
                    role = "user"
                else:
                    if source.role not in ("user", "assistant"):
                        raise ValueError("conversation role must be 'user' or 'assistant'")
                    role = source.role
                if len(messages) >= MAX_MESSAGES:
                    raise ValueError("input exceeds max_messages")
                # This builder only emits one user/assistant text part per message.
                # Enforce the messages layer's public limits before materializing
                # an envelope. Calling its converter here would re-encode whole
                # text strings and allocate scratch proportional to their length.
                if item.kind == "evidence":
                    text_bytes, text_json_size = _evidence_sizes(source, passage)
                else:
                    text_bytes = _utf8_size(passage.text)
                    text_json_size = _json_string_size(passage.text)
                if text_bytes > MAX_TEXT_BYTES:
                    raise ValueError(f"text exceeds {MAX_TEXT_BYTES} UTF-8 bytes")
                contribution = _text_message_size(role, text_json_size) + int(bool(messages))
                input_bytes += contribution
                if input_bytes > MAX_INPUT_BYTES:
                    raise ValueError("input exceeds max_bytes")
                used_bytes += contribution
                if used_bytes > max_bytes:
                    raise ValueError("request exceeds max_bytes")
                text = (_evidence_envelope(source, passage) if item.kind == "evidence"
                        else passage.text)
                message = {"role": role, "content": [{"type": "input_text", "text": text}]}
                path = ("input", len(messages), "content", 0, "text")
                start, end = 0, len(text)
                messages.append(message)

            provenance.append(RequestProvenance(
                index, item.kind, source, passage.start, passage.end, path, start, end,
            ))
            index += 1
    except BaseException as error:
        primary = error
        raise
    finally:
        try:
            _close_iterator(iterator)
        except BaseException as cleanup_error:
            if primary is not None:
                raise primary from cleanup_error
            raise

    payload: dict[str, object] = {
        "model": model,
        "instructions": "\n\n".join(instructions),
        "input": messages,
    }
    return PreparedContextRequest(payload, tuple(provenance))
