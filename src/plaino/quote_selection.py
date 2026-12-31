"""Select original evidence characters from a governed conversation preview."""

from dataclasses import fields, is_dataclass, replace

from .authority import Authority
from .context import ContextItem, Passage
from .context_budget import ContextPlan, OptionalEvidence
from .context_request import PreparedContextRequest, RequestCharacter
from .conversation_context import (
    ConversationBinding, PreparedConversationContext, prepare_conversation_context,
)


def _matches_preview(actual: object, expected: object) -> bool:
    """Follow the rebuilt structure, comparing strings without host equality or display."""
    if isinstance(expected, str):
        return isinstance(actual, str) and str.__eq__(actual, expected) is True
    if type(actual) is not type(expected):
        return False
    if is_dataclass(expected):
        return all(_matches_preview(getattr(actual, field.name), getattr(expected, field.name))
                   for field in fields(expected))
    if isinstance(expected, (list, tuple)):
        return len(actual) == len(expected) and all(
            _matches_preview(value, original) for value, original in zip(actual, expected)
        )
    if isinstance(expected, dict):
        if len(actual) != len(expected) or not all(isinstance(key, str) for key in actual):
            return False
        literal = {str.__str__(key): value for key, value in actual.items()}
        return literal.keys() == expected.keys() and all(
            _matches_preview(literal[key], value) for key, value in expected.items()
        )
    return actual == expected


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
    binding = prepared.binding
    project = str.__str__(binding.project_scope)
    session = str.__str__(binding.session_scope)
    scopes = {
        "governing": (project,), "selected": None, "required_effect": (project, session),
        "recent": (session,), "current_input": (session,),
    }
    groups = {name: [] for name in scopes}
    for item, origin in zip(items, origins, strict=True):
        if (not isinstance(item, ContextItem) or not isinstance(item.passage, Passage)
                or type(origin) is not str or origin not in groups):
            raise ValueError("invalid preview item or origin")
        allowed = scopes[origin]
        if allowed is not None and str.__str__(item.passage.source.scope) not in allowed:
            raise ValueError("preview source scope differs from binding; prepare again")
        groups[origin].append(item.passage)
    if len(groups["current_input"]) != 1:
        raise ValueError("preview must contain one current input")

    rebuilt = prepare_conversation_context(
        binding, authority=authority, model=model, current_input=groups["current_input"][0],
        selected=(OptionalEvidence(passage) for passage in groups["selected"]),
        required_effects=groups["required_effect"], recent=groups["recent"],
        max_items=max_items, max_bytes=max_request_bytes, max_request_bytes=max_request_bytes,
    )
    if (project != str.__str__(authority.scope) or rebuilt.origins != origins
            or not _matches_preview(items, rebuilt.plan.items)
            or not _matches_preview(prepared.request, rebuilt.request)):
        raise ValueError("preview differs from the governed request; prepare again")

    projected = []
    provenance = []
    for item, entry in zip(rebuilt.plan.items, rebuilt.request.provenance, strict=True):
        if item.kind == "instruction":
            local = replace(item.passage.source, scope=binding.session_scope)
            item = replace(item, passage=replace(item.passage, source=local))
            entry = replace(entry, source=local)
        projected.append(item)
        provenance.append(entry)
    return replace(rebuilt.request, provenance=tuple(provenance)), tuple(projected)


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
