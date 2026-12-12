"""Prepare a governed session request from explicit, revision-pinned inputs."""

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, replace
import inspect
from typing import Literal

from .authority import Authority
from .context import ContextItem, Passage, assemble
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


class _RequiredReaders:
    """Own the active required iterator even while its adapter is suspended."""

    def __init__(self) -> None:
        self.active: Iterator[Passage] | None = None

    def __enter__(self):
        return self

    def acquire(self, passages: Iterable[Passage]) -> Iterator[Passage]:
        self.active = iter(passages)
        return self.active

    def close(self) -> None:
        iterator, self.active = self.active, None
        close = getattr(iterator, "close", None)
        if close is None:
            return
        result = close()
        if inspect.isawaitable(result) or inspect.isgenerator(result) or inspect.isasyncgen(result):
            # Dispose fresh native deferred results without running their bodies.
            # Arbitrary awaitables and async generators have no synchronous close.
            if inspect.iscoroutine(result) and inspect.getcoroutinestate(result) == inspect.CORO_CREATED:
                result.close()
            elif inspect.isgenerator(result) and inspect.getgeneratorstate(result) == inspect.GEN_CREATED:
                result.close()
            raise TypeError("required context iterator close() must complete synchronously")

    def __exit__(self, error_type, error, traceback) -> None:
        try:
            self.close()
        except BaseException as cleanup_error:
            if error is not None:
                raise error.with_traceback(traceback) from cleanup_error
            raise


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

    Text/item/token and optional wire admission belong to plan_context. The wire
    limit includes final evidence framing through prepare_context_request.
    Original source scopes survive the explicit project-to-session instruction
    binding in the returned plan and provenance; local origin labels never enter
    the wire.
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
    # Validate planner configuration before consuming caller-owned iterators.
    for name, value in (("max_candidates", max_candidates), ("max_tokens", max_tokens)):
        if value is not None and (type(value) is not int or value < 0):
            raise ValueError(f"{name} must be a nonnegative integer")
    if max_tokens is not None and tokenizer is None:
        raise ValueError("max_tokens requires a tokenizer callback")
    if tokenizer is not None and not callable(tokenizer):
        raise TypeError("tokenizer must be callable")
    # Validate the wire configuration and empty framing before opening inputs.
    prepare_context_request(
        binding.session_scope, (), model=model, max_items=max_items, max_bytes=max_request_bytes,
    )

    effects: list[Passage] = []
    history: list[Passage] = []

    def required_messages():
        # The planner reserves required passages through its messages input.
        # Temporary user-role copies are only planner reservations, never output.
        # Original effect roles/scopes remain in their final evidence envelopes.
        iterator = readers.acquire(required_effects)
        while True:
            try:
                passage = next(iterator)
            except StopIteration:
                break
            if not isinstance(passage, Passage):
                raise TypeError("required effects must contain Passage values")
            if passage.source.scope not in (binding.project_scope, binding.session_scope):
                raise ValueError("required effect scope must match the bound project or session")
            effects.append(passage)
            local = _in_scope(passage, binding.session_scope)
            yield replace(local, source=replace(local.source, role="user"))
        readers.close()
        iterator = readers.acquire(recent)
        while True:
            try:
                passage = next(iterator)
            except StopIteration:
                break
            _message(passage, binding.session_scope)
            history.append(passage)
            yield passage
        readers.close()
        yield current_input

    governing = authority.instructions
    with _RequiredReaders() as readers:
        required = assemble(
            binding.session_scope,
            instructions=(_in_scope(passage, binding.session_scope) for passage in governing),
            messages=required_messages(), max_items=max_items, max_bytes=max_bytes,
        )
    required_items = (
        tuple(item for item in required if item.kind == "instruction")
        + tuple(ContextItem("evidence", passage) for passage in effects)
        + tuple(ContextItem("message", passage) for passage in history)
        + (ContextItem("message", current_input),)
    )
    required_request = prepare_context_request(
        binding.session_scope, required_items, model=model,
        max_items=max_items, max_bytes=max_request_bytes,
    )
    # Reserve the actual envelope strings as user messages. Their wire layout
    # matches evidence, so the builder enforces both request and input safety
    # limits against the final representation, including original provenance.
    required_texts = tuple(message["content"][0]["text"]
                           for message in required_request.payload["input"])
    raw_messages = tuple(item.passage for item in required if item.kind == "message")
    reservations = tuple(
        replace(passage, start=0, end=len(text), text=text)
        for passage, text in zip(raw_messages, required_texts, strict=True)
    )
    text_overhead = sum(len(text.encode("utf-8")) - len(passage.text.encode("utf-8"))
                        for passage, text in zip(raw_messages, required_texts, strict=True))
    raw_suffix = "".join(passage.text for passage in raw_messages)
    wire_suffix = "".join(required_texts)

    def count_raw_tokens(text: str) -> int:
        # Required messages are always the final suffix. Restore raw effect
        # text without searching/replacing matching text in optional evidence.
        return tokenizer(text[:len(text) - len(wire_suffix)] + raw_suffix)

    budget = plan_context(
        binding.session_scope,
        instructions=(item.passage for item in required if item.kind == "instruction"),
        selected=selected,
        messages=reservations,
        max_items=max_items, max_bytes=max_bytes + text_overhead, max_candidates=max_candidates,
        max_tokens=max_tokens, tokenizer=count_raw_tokens if tokenizer is not None else None,
        model=model, max_request_bytes=max_request_bytes,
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
    return PreparedConversationContext(
        binding, request, replace(budget, items=items, text_bytes=budget.text_bytes - text_overhead),
        origins,
    )


__all__ = [
    "ConversationBinding", "PreparedConversationContext", "prepare_conversation_context",
]
