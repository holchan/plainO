"""Select original evidence characters from a governed conversation preview."""

from dataclasses import replace

from .authority import Authority
from .context import ContextItem, Passage
from .context_budget import ContextPlan, OptionalEvidence
from .context_request import PreparedContextRequest, RequestCharacter
from .conversation_context import (
    ConversationBinding, PreparedConversationContext, prepare_conversation_context,
)


def _validated_projection(
    prepared: PreparedConversationContext, authority: Authority, model: str,
    max_items: int, max_request_bytes: int,
) -> tuple[PreparedContextRequest, tuple[ContextItem, ...]]:
    """Check the governed originals before rebasing only instructions for tracing."""
    if (not isinstance(prepared, PreparedConversationContext)
            or not isinstance(prepared.binding, ConversationBinding)
            or not isinstance(prepared.plan, ContextPlan)
            or not isinstance(prepared.request, PreparedContextRequest)):
        raise TypeError("expected a prepared conversation context")
    items, origins = prepared.plan.items, prepared.origins
    if (type(items) is not tuple or not items or len(items) > max_items
            or type(origins) is not tuple or len(origins) != len(items)):
        raise ValueError("invalid or excessive preview items")
    groups = {name: [] for name in (
        "governing", "selected", "required_effect", "recent", "current_input",
    )}
    for item, origin in zip(items, origins, strict=True):
        if (not isinstance(item, ContextItem) or not isinstance(item.passage, Passage)
                or type(origin) is not str or origin not in groups):
            raise ValueError("invalid preview item or origin")
        groups[origin].append(item.passage)
    if len(groups["current_input"]) != 1:
        raise ValueError("preview must contain one current input")

    binding = prepared.binding
    rebuilt = prepare_conversation_context(
        binding, authority=authority, model=model, current_input=groups["current_input"][0],
        selected=(OptionalEvidence(passage) for passage in groups["selected"]),
        required_effects=groups["required_effect"], recent=groups["recent"],
        max_items=max_items, max_bytes=max_request_bytes, max_request_bytes=max_request_bytes,
    )
    if (rebuilt.origins != origins or rebuilt.plan.items != items
            or rebuilt.request != prepared.request):
        raise ValueError("preview differs from the governed request; prepare again")

    projected = []
    provenance = []
    for item, entry in zip(items, prepared.request.provenance, strict=True):
        if item.kind == "instruction":
            local = replace(item.passage.source, scope=binding.session_scope)
            item = replace(item, passage=replace(item.passage, source=local))
            entry = replace(entry, source=local)
        projected.append(item)
        provenance.append(entry)
    return replace(prepared.request, provenance=tuple(provenance)), tuple(projected)


def select_preview_quote(
    prepared: PreparedConversationContext, *, authority: Authority, model: str,
    request_path: tuple[str | int, ...], start: int, end: int,
    max_items: int, max_request_bytes: int, max_selected_bytes: int,
) -> Passage:
    """Map [start, end) in an input text part to one selected original range.

    Positions count Python characters before outer request encoding. Both edges
    must fall between whole original characters, not inside JSON escapes.
    """
    for name, value in (("start", start), ("end", end), ("max_items", max_items),
                        ("max_request_bytes", max_request_bytes),
                        ("max_selected_bytes", max_selected_bytes)):
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if start >= end:
        raise ValueError("quote must be a nonempty half-open range")
    request, items = _validated_projection(prepared, authority, model, max_items, max_request_bytes)

    def trace(position: int) -> RequestCharacter | None:
        return request.trace_position(
            items, scope=prepared.binding.session_scope, model=model, request_path=request_path,
            position=position, max_items=max_items, max_bytes=max_request_bytes,
        )

    first = trace(start)
    if first is None or prepared.origins[first.item_index] != "selected":
        raise ValueError("quote must start within selected evidence text")
    last = trace(end - 1)
    if last is None or last.item_index != first.item_index:
        raise ValueError("quote must end within the same selected evidence text")
    if trace(start - 1) == first or trace(end) == last:
        raise ValueError("quote boundary splits a JSON escape")

    passage = items[first.item_index].passage
    left, right = first.original_offset, last.original_offset + 1
    text = passage.text[left - passage.start:right - passage.start]
    if len(text.encode("utf-8")) > max_selected_bytes:
        raise ValueError("quote exceeds max_selected_bytes")
    return Passage(passage.source, left, right, text)
