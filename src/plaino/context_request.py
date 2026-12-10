"""Pure Responses request preparation from explicitly assembled context."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import json
from typing import Literal

from .context import ContextItem, Passage, Source
from .messages import (
    MAX_INPUT_BYTES, MAX_MESSAGES, Message, TextPart, to_responses_input,
)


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


def _bound(name: str, value: int) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


def _name(name: str, value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    _scalar_text(name, value)


def _scalar_text(name: str, value: str) -> None:
    # Reject code units directly: an encoding exception would retain caller text.
    if any("\ud800" <= char <= "\udfff" for char in value):
        raise ValueError(f"{name} must contain only Unicode scalar values") from None


def _encoded_size(encoder: json.JSONEncoder, value: object) -> int:
    return sum(len(chunk.encode("utf-8", errors="strict")) for chunk in encoder.iterencode(value))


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
    also apply. No I/O or authority decision occurs here; callers own selection,
    currentness and submission.
    """
    _bound("max_items", max_items)
    _bound("max_bytes", max_bytes)
    _name("scope", scope)
    _name("model", model)
    if isinstance(items, (str, bytes, bytearray, Mapping, set, frozenset)):
        raise TypeError("items must be an ordered iterable of ContextItem values")

    encoder = json.JSONEncoder(ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    used_bytes = _encoded_size(encoder, {"model": model, "instructions": "", "input": []})
    if used_bytes > max_bytes:
        raise ValueError("request exceeds max_bytes")
    instructions: list[str] = []
    instruction_chars = 0
    messages: list[dict[str, object]] = []
    input_bytes = 2  # The empty array's brackets are already in used_bytes.
    provenance: list[RequestProvenance] = []
    group_order = {"instruction": 0, "evidence": 1, "message": 2}
    last_group = 0

    for index, item in enumerate(items):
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
            used_bytes += _encoded_size(encoder, passage.text) - 2 + 2 * separator
            if used_bytes > max_bytes:
                raise ValueError("request exceeds max_bytes")
            instructions.append(passage.text)
            path: tuple[str | int, ...] = ("instructions",)
            end = instruction_chars
        else:
            if item.kind == "evidence":
                text = encoder.encode({
                    "kind": "evidence",
                    "source": {
                        "scope": source.scope, "key": source.key,
                        "revision": source.revision, "role": source.role,
                    },
                    "start": passage.start, "end": passage.end,
                    "text": passage.text,
                })
                role = "user"
            else:
                if source.role not in ("user", "assistant"):
                    raise ValueError("conversation role must be 'user' or 'assistant'")
                text = passage.text
                role = source.role
            path = ("input", len(messages), "content", 0, "text")
            start, end = 0, len(text)
            if len(messages) >= MAX_MESSAGES:
                raise ValueError("input exceeds max_messages")
            # Keep value validation and provider framing owned by messages.
            # Only user/assistant text messages occur here, so each conversion
            # is independent; count the combined array limits separately.
            message = to_responses_input((Message(role, (TextPart(text),)),))[0]
            contribution = _encoded_size(encoder, message) + int(bool(messages))
            input_bytes += contribution
            if input_bytes > MAX_INPUT_BYTES:
                raise ValueError("input exceeds max_bytes")
            used_bytes += contribution
            if used_bytes > max_bytes:
                raise ValueError("request exceeds max_bytes")
            messages.append(message)

        provenance.append(RequestProvenance(
            index, item.kind, source, passage.start, passage.end, path, start, end,
        ))

    payload: dict[str, object] = {
        "model": model,
        "instructions": "\n\n".join(instructions),
        "input": messages,
    }
    return PreparedContextRequest(payload, tuple(provenance))
