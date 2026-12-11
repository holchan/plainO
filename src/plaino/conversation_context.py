"""Prepare a governed session request from explicit, revision-pinned inputs."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from typing import Literal

from .authority import Authority
from .context import ContextItem, Passage
from .context_budget import ContextPlan, OptionalEvidence, plan_context
from .context_request import PreparedContextRequest, prepare_context_request

_Origin = Literal["governing", "selected", "required_effect", "recent", "current_input"]


@dataclass(frozen=True, slots=True)
class ConversationBinding:
    """Explicitly apply one project authority revision to one session scope."""

    project_scope: str
    session_scope: str
    authority_revision: int

    def __post_init__(self) -> None:
        for name in ("project_scope", "session_scope"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonempty string")
            if any("\ud800" <= char <= "\udfff" for char in value):
                raise ValueError(f"{name} must contain only Unicode scalar values")
        if type(self.authority_revision) is not int or self.authority_revision < 0:
            raise ValueError("authority_revision must be a nonnegative integer")


@dataclass(frozen=True, slots=True)
class PreparedConversationContext:
    """Detached wire request, original context and aligned local origin labels."""

    binding: ConversationBinding
    request: PreparedContextRequest
    plan: ContextPlan
    origins: tuple[_Origin, ...]


def _in_scope(passage: Passage, scope: str) -> Passage:
    return replace(passage, source=replace(passage.source, scope=scope))


def _message(passage: Passage, scope: str, *, current: bool = False) -> None:
    if not isinstance(passage, Passage):
        raise TypeError("conversation inputs must contain Passage values")
    if passage.source.scope != scope:
        raise ValueError("conversation passage scope must match the bound session")
    roles = ("user",) if current else ("user", "assistant")
    if passage.source.role not in roles:
        raise ValueError("current input must have user role" if current else
                         "recent conversation must have user or assistant role")


def prepare_conversation_context(
    binding: ConversationBinding,
    *,
    authority: Authority,
    current_input: Passage,
    model: str,
    recent: Iterable[Passage] = (),
    selected: Iterable[OptionalEvidence] = (),
    required_effects: Iterable[Passage] = (),
    max_items: int,
    max_bytes: int,
    max_request_bytes: int,
    max_candidates: int | None = None,
    max_tokens: int | None = None,
    tokenizer: Callable[[str], int] | None = None,
) -> PreparedConversationContext:
    """Prepare current rules, selected evidence, required facts, history and input.

    All current project rules apply through the explicit binding. Only optional
    selected evidence can be omitted. Required effect facts must originate in
    the bound project or session; they remain evidence, never instructions.
    History is caller-selected, chronological and required, with current_input
    appended last. No archive, store, provider or tool is consulted or changed.

    Text/item/token admission belongs to plan_context. The independent wire
    limit belongs to prepare_context_request and includes JSON framing. Original
    source scopes survive the explicit project-to-session instruction binding in
    the returned plan and provenance; local origin labels never enter the wire.
    """
    if not isinstance(binding, ConversationBinding):
        raise TypeError("binding must be a ConversationBinding")
    if not isinstance(authority, Authority):
        raise TypeError("authority must be an Authority")
    if authority.scope != binding.project_scope:
        raise ValueError("authority scope must match the bound project")
    if authority.revision != binding.authority_revision:
        raise ValueError("authority revision must match the explicit binding")
    _message(current_input, binding.session_scope, current=True)

    effects: list[Passage] = []
    history: list[Passage] = []

    def required_messages():
        # The planner reserves required passages through its messages input.
        # Restore effect evidence kinds before preparing the wire request.
        # Their order and text are unchanged, including for tokenizer accounting.
        for passage in required_effects:
            if not isinstance(passage, Passage):
                raise TypeError("required effects must contain Passage values")
            if passage.source.scope not in (binding.project_scope, binding.session_scope):
                raise ValueError("required effect scope must match the bound project or session")
            effects.append(passage)
            yield _in_scope(passage, binding.session_scope)
        for passage in recent:
            _message(passage, binding.session_scope)
            history.append(passage)
            yield passage
        yield current_input

    governing = authority.instructions
    budget = plan_context(
        binding.session_scope,
        instructions=(_in_scope(passage, binding.session_scope) for passage in governing),
        selected=selected, messages=required_messages(),
        max_items=max_items, max_bytes=max_bytes, max_candidates=max_candidates,
        max_tokens=max_tokens, tokenizer=tokenizer,
    )
    evidence = tuple(item for item in budget.items if item.kind == "evidence")
    items = (
        tuple(ContextItem("instruction", passage) for passage in governing)
        + evidence
        + tuple(ContextItem("evidence", passage) for passage in effects)
        + tuple(ContextItem("message", passage) for passage in history)
        + (ContextItem("message", current_input),)
    )
    request = prepare_context_request(
        binding.session_scope,
        (replace(item, passage=_in_scope(item.passage, binding.session_scope))
         if item.kind == "instruction" else item for item in items),
        model=model, max_items=max_items, max_bytes=max_request_bytes,
    )
    request = replace(request, provenance=tuple(
        replace(entry, source=item.passage.source)
        for entry, item in zip(request.provenance, items, strict=True)
    ))
    origins: tuple[_Origin, ...] = (
        ("governing",) * len(governing) + ("selected",) * len(evidence)
        + ("required_effect",) * len(effects) + ("recent",) * len(history)
        + ("current_input",)
    )
    return PreparedConversationContext(binding, request, replace(budget, items=items), origins)


__all__ = [
    "ConversationBinding", "PreparedConversationContext", "prepare_conversation_context",
]
