"""Prepare a governed session request from explicit, revision-pinned inputs."""

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, replace
import inspect
import re
from typing import Literal

from .authority import Authority
from .context import ContextItem, Passage, Source, assemble
from .context_budget import ContextPlan, OptionalEvidence, plan_context
from .context_request import (
    PreparedContextRequest, RequestCharacter, RequestProvenance, prepare_context_request,
)

_Origin = Literal["governing", "selected", "required_effect", "recent", "current_input"]
_SURROGATE = re.compile(r"[\ud800-\udfff]")


def _validate_scope(name: str, value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    if _SURROGATE.search(value):
        raise ValueError(f"{name} must contain only Unicode scalar values")


@dataclass(frozen=True, slots=True)
class ConversationBinding:
    """Explicitly apply one project authority revision to one session scope."""

    project_scope: str
    session_scope: str
    authority_revision: int

    def __post_init__(self) -> None:
        _validate_scope("project_scope", self.project_scope)
        _validate_scope("session_scope", self.session_scope)
        if type(self.authority_revision) is not int or self.authority_revision < 0:
            raise ValueError("authority_revision must be a nonnegative integer")


@dataclass(frozen=True, slots=True)
class RecentExchanges:
    """Whole recent exchanges and the size of the excluded history prefix."""

    recent: tuple[Passage, ...]
    omitted_exchanges: int
    omitted_messages: int


def select_recent_exchanges(
    history: list[dict[str, str]],
    *,
    session_scope: str,
    max_exchanges: int,
    max_messages: int,
    max_bytes: int,
) -> RecentExchanges:
    """Select a user-led suffix of prepare_conversation_history's plain records.

    Validate the entire list, but account only selected messages and their UTF-8
    text against the two hard limits. Neither limit shortens the chosen window.
    Each user starts an exchange, including users with no assistant reply.
    Source keys refer to absolute positions in the expanded history.
    """
    _validate_scope("session_scope", session_scope)
    for name, limit in (
        ("max_exchanges", max_exchanges), ("max_messages", max_messages), ("max_bytes", max_bytes),
    ):
        if type(limit) is not int or limit < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if type(history) is not list:
        raise TypeError("history must be a list of published text messages")

    start = len(history)
    exchanges = 0
    for index in reversed(range(len(history))):
        message = history[index]
        if type(message) is not dict or message.keys() != {"role", "content"}:
            raise ValueError(f"invalid published message at index {index}")
        role, text = message["role"], message["content"]
        if type(role) is not str or role not in ("user", "assistant"):
            raise ValueError(f"invalid published role at index {index}")
        if type(text) is not str or _SURROGATE.search(text):
            raise ValueError(f"invalid published text at index {index}")
        if role == "user":
            exchanges += 1
            if exchanges <= max_exchanges:
                start = index
        elif index == 0:
            raise ValueError("history cannot start with an orphan assistant message")

    if len(history) - start > max_messages:
        raise ValueError("recent exchanges exceed max_messages")
    recent: list[Passage] = []
    remaining = max_bytes
    for index in range(start, len(history)):
        message = history[index]
        text = message["content"]
        for offset in range(0, len(text), 4096):
            remaining -= len(text[offset:offset + 4096].encode("utf-8"))
            if remaining < 0:
                raise ValueError("recent exchanges exceed max_bytes")
        source = Source(session_scope, f"message-{index}", "published", message["role"])
        recent.append(Passage(source, 0, len(text), text))
    return RecentExchanges(tuple(recent), max(0, exchanges - max_exchanges), start)


@dataclass(frozen=True, slots=True)
class PreparedConversationContext:
    """Detached wire request, original context and aligned local origin labels."""

    binding: ConversationBinding
    request: PreparedContextRequest
    plan: ContextPlan
    origins: tuple[_Origin, ...]

    def trace_position(
        self,
        *,
        authority: Authority,
        model: str,
        request_path: tuple[str | int, ...],
        position: int,
        max_items: int,
        max_request_bytes: int,
    ) -> RequestCharacter | None:
        """Validate this snapshot and trace a decoded payload character without I/O.

        Origins identify occurrences, not authenticated history. Currentness is
        relative to the supplied authority, not secretly reloaded external state.
        """
        if not isinstance(authority, Authority):
            raise TypeError("authority must be an Authority")
        if (not isinstance(self.binding, ConversationBinding)
                or not isinstance(self.plan, ContextPlan)
                or not isinstance(self.request, PreparedContextRequest)):
            raise ValueError("invalid prepared conversation contract")
        self.binding.__post_init__()
        if (authority.scope != self.binding.project_scope
                or authority.revision != self.binding.authority_revision):
            raise ValueError("authority differs from the bound project revision")
        for name, limit in (("max_items", max_items), ("max_request_bytes", max_request_bytes)):
            if type(limit) is not int or limit < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        items = self.plan.items
        if (type(items) is not tuple or type(self.origins) is not tuple or not items
                or len(items) > max_items or len(items) != len(self.origins)):
            raise ValueError("invalid prepared conversation items")
        groups = {"governing": 0, "selected": 1, "required_effect": 2,
                  "recent": 3, "current_input": 4}
        kinds = ("instruction", "evidence", "evidence", "message", "message")
        last_group = 0
        governing = []
        current_inputs = 0
        for item, origin in zip(items, self.origins, strict=True):
            if (not isinstance(item, ContextItem) or not isinstance(item.passage, Passage)
                    or not isinstance(item.passage.source, Source)
                    or type(origin) is not str or origin not in groups):
                raise ValueError("invalid prepared conversation occurrence")
            group = groups[origin]
            if group < last_group or item.kind != kinds[group]:
                raise ValueError("origin kind or order differs from conversation groups")
            last_group = group
            passage = item.passage
            Passage.__post_init__(passage)
            if origin == "governing":
                if passage.source.scope != self.binding.project_scope:
                    raise ValueError("governing scope must match the bound project")
                governing.append(passage)
            elif origin == "required_effect":
                if passage.source.scope not in (self.binding.project_scope, self.binding.session_scope):
                    raise ValueError("required effect scope must match the bound project or session")
            elif origin in ("recent", "current_input"):
                _message(passage, self.binding.session_scope, current=origin == "current_input")
                current_inputs += origin == "current_input"
        if (tuple(governing) != authority.instructions or current_inputs != 1
                or self.origins[-1] != "current_input"):
            raise ValueError("current instructions or final input differ from the binding")
        provenance = self.request.provenance
        if (type(provenance) is not tuple or len(provenance) != len(items)
                or any(not isinstance(entry, RequestProvenance)
                       or entry.source != item.passage.source
                       for entry, item in zip(provenance, items, strict=True))):
            raise ValueError("request provenance differs from original sources")
        projected = tuple(
            replace(item, passage=_in_scope(item.passage, self.binding.session_scope))
            if item.kind == "instruction" else item for item in items
        )
        request = replace(self.request, provenance=tuple(
            replace(entry, source=item.passage.source)
            for entry, item in zip(provenance, projected, strict=True)
        ))
        hit = request.trace_position(
            projected, scope=self.binding.session_scope, model=model,
            request_path=request_path, position=position, max_items=max_items,
            max_bytes=max_request_bytes,
        )
        return (replace(hit, source=items[hit.item_index].passage.source)
                if hit is not None else None)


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
    "RecentExchanges", "select_recent_exchanges",
]
