"""Pure priority-based planning for bounded context evidence."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from functools import partial
import inspect
from typing import Literal

from .cancellation import CancellationRequested, CancellationToken
from .context import ContextItem, Passage, assemble
from .context_request import prepare_context_request

_OmissionReason = Literal[
    "byte_limit", "token_limit", "item_limit", "request_byte_limit", "request_token_limit",
]


def _limit(name: str, value: int) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


@dataclass(frozen=True, slots=True)
class OptionalEvidence:
    """A ranked passage, optionally linked to others for this plan only."""

    passage: Passage
    priority: int = 0
    group: str | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if not isinstance(self.passage, Passage):
            raise TypeError("optional evidence passage must be a Passage")
        if type(self.priority) is not int:
            raise TypeError("priority must be an integer")
        if self.group is not None:
            if not isinstance(self.group, str):
                raise TypeError("group must be a string or None")
            if not self.group.strip():
                raise ValueError("group must be a nonblank string")
            if any("\ud800" <= char <= "\udfff" for char in self.group):
                raise ValueError("group must contain only Unicode scalar values")


@dataclass(frozen=True, slots=True)
class OmittedEvidence:
    """Optional evidence excluded whole, with its source and omission reason."""

    evidence: OptionalEvidence
    reason: _OmissionReason

    @property
    def passage(self) -> Passage:
        return self.evidence.passage


@dataclass(frozen=True, slots=True)
class ContextPlan:
    """Chosen context with separate passage and prepared-request accounting."""

    items: tuple[ContextItem, ...]
    omitted: tuple[OmittedEvidence, ...]
    text_bytes: int
    token_count: int | None
    request_token_count: int | None = None

    @property
    def context(self) -> tuple[ContextItem, ...]:
        return self.items

    @property
    def bytes_used(self) -> int:
        return self.text_bytes

    @property
    def tokens_used(self) -> int | None:
        return self.token_count


def _checkpoint(cancellation: CancellationToken | None) -> None:
    if cancellation is not None:
        cancellation.checkpoint()


def _checked_count(count: object, cancellation: CancellationToken | None, diagnostic: str) -> int:
    if inspect.iscoroutine(count) and inspect.getcoroutinestate(count) == inspect.CORO_CREATED:
        count.close()
    _checkpoint(cancellation)
    if type(count) is not int or count < 0:
        raise ValueError(diagnostic)
    return count


def _count_tokens(
    tokenizer: Callable[[str], int], passages: Iterable[Passage],
    cancellation: CancellationToken | None,
) -> int:
    _checkpoint(cancellation)
    text = "".join(passage.text for passage in passages)
    _checkpoint(cancellation)
    return _checked_count(
        tokenizer(text), cancellation, "tokenizer must return a nonnegative integer",
    )


def _text_bytes(text: str, cancellation: CancellationToken | None) -> int:
    """Count strict UTF-8 bytes with fixed-size encoding scratch storage."""
    _checkpoint(cancellation)
    count = 0
    # A slice and its encoding each need at most 16 KiB of payload, keeping
    # live counting scratch below 64 KiB including overhead. Do not stop at
    # byte overflow: an invalid Unicode tail must still fail, even for an
    # omitted passage.
    for start in range(0, len(text), 4096):
        _checkpoint(cancellation)
        count += len(text[start:start + 4096].encode("utf-8", errors="strict"))
        _checkpoint(cancellation)
    return count


def _source_scalars(name: str, value: str, cancellation: CancellationToken | None) -> None:
    _checkpoint(cancellation)
    for start in range(0, len(value), 4096):
        _checkpoint(cancellation)
        if any("\ud800" <= char <= "\udfff" for char in value[start:start + 4096]):
            raise ValueError(f"source {name} must contain only Unicode scalar values") from None
        _checkpoint(cancellation)


def _deferred_counter(counter: object) -> bool:
    """Recognize deferred work in the effective callable without invoking it."""
    seen: list[object] = []
    while not any(counter is value for value in seen):
        seen.append(counter)
        # Only partial's native call delegates to func. A subclass may instead
        # define or inherit its own synchronous or deferred implementation.
        if isinstance(counter, partial) and type(counter).__call__ is partial.__call__:
            counter = counter.func
        elif inspect.ismethod(counter):
            counter = counter.__func__
        elif inspect.isfunction(counter) or inspect.isbuiltin(counter):
            return any(check(counter) for check in (
                inspect.iscoroutinefunction, inspect.isasyncgenfunction, inspect.isgeneratorfunction,
            ))
        else:
            counter = getattr(type(counter), "__call__", None)
            if counter is None or inspect.ismethoddescriptor(counter):
                return False
    return False


def _count_request_tokens(
    counter: Callable[[dict[str, object]], int], payload: dict[str, object],
    cancellation: CancellationToken | None,
) -> int:
    # The public builder creates fresh nested containers. This payload is used
    # only by the counter, never retained as the plan or reused for preparation.
    _checkpoint(cancellation)
    return _checked_count(
        counter(payload), cancellation,
        "request_token_counter must return a nonnegative integer synchronously",
    )


def plan_context(
    scope: str,
    *,
    instructions: Iterable[Passage] = (),
    selected: Iterable[OptionalEvidence] = (),
    messages: Iterable[Passage] = (),
    max_items: int,
    max_bytes: int,
    max_candidates: int | None = None,
    max_tokens: int | None = None,
    tokenizer: Callable[[str], int] | None = None,
    model: str | None = None,
    max_request_bytes: int | None = None,
    request_token_counter: Callable[[dict[str, object]], int] | None = None,
    max_request_tokens: int | None = None,
    cancellation: CancellationToken | None = None,
) -> ContextPlan:
    """Reserve required instructions and messages, then fit optional evidence.

    Equal group labels link occurrences into one choice of equal priority.
    Choices rank by descending priority, then first occurrence. Each passage
    consumes a candidate and an item; output retains original caller order.
    Instructions and local messages cannot be dropped or truncated. They are
    validated together before scanning evidence. Output order is instructions,
    admitted evidence, then messages. ``max_candidates`` bounds only the optional
    pool; ``None`` preserves the ``max_items`` scan bound. The selected iterator
    is consumed at most one value beyond that bound, raising ``ValueError`` for
    an excess candidate instead of returning a partial plan. ``max_items`` always
    bounds the combined output, including required instructions and messages.
    After required validation, the acquired selected iterator is closed once
    before returning or raising if it offers ``close``. Distinct iterable
    providers remain caller-owned. Cleanup must complete synchronously; a cleanup
    failure prevents publication, or becomes the cause of an existing failure.

    ``text_bytes`` counts strict UTF-8 passage bytes. ``token_count`` is ``None``
    without a tokenizer. With a tokenizer, it measures the concatenated exact
    candidate text and is never inferred from byte or character counts.
    Supplying both ``model`` and ``max_request_bytes`` additionally fits the
    complete compact request through public request preparation. Its validation
    and message safety limits apply; this mode still performs no submission.
    ``request_token_counter`` requires that request configuration and measures a
    detached prepared payload, excluding local provenance. ``max_request_tokens``
    optionally limits that separate count. Admission checks run in item, text
    byte, text token, request byte, then request token order.

    Cancellation is cooperative around reader, ranking and synchronous counter
    boundaries and between bounded accounting chunks. Cleanup finishes before
    publication; cancellation returns no partial plan and records no stop or
    external outcome on the caller's token. Running pulls, counters and sorting
    cannot be interrupted by this API.
    """
    if cancellation is not None and not isinstance(cancellation, CancellationToken):
        raise TypeError("cancellation must be a CancellationToken or None")
    _checkpoint(cancellation)
    if not isinstance(scope, str) or not scope.strip():
        raise ValueError("scope must be a nonempty string")
    _limit("max_items", max_items)
    _limit("max_bytes", max_bytes)
    if max_candidates is not None:
        _limit("max_candidates", max_candidates)
    scan_limit = max_items if max_candidates is None else max_candidates
    if max_tokens is not None:
        _limit("max_tokens", max_tokens)
        if tokenizer is None:
            raise ValueError("max_tokens requires a tokenizer callback")
    if tokenizer is not None and not callable(tokenizer):
        raise TypeError("tokenizer must be callable")
    if max_request_tokens is not None:
        _limit("max_request_tokens", max_request_tokens)
        if request_token_counter is None:
            raise ValueError("max_request_tokens requires a request_token_counter callback")
    if request_token_counter is not None:
        if not callable(request_token_counter) or _deferred_counter(request_token_counter):
            raise TypeError("request_token_counter must be a synchronous callable")
        if model is None or max_request_bytes is None:
            raise ValueError("request_token_counter requires model and max_request_bytes")
    if (model is None) != (max_request_bytes is None):
        raise ValueError("model and max_request_bytes must be supplied together")
    request_token_count = None
    if max_request_bytes is not None:
        _limit("max_request_bytes", max_request_bytes)
        # Validate configuration and empty framing before opening caller inputs.
        empty_request = prepare_context_request(
            scope, (), model=model, max_items=max_items, max_bytes=max_request_bytes,
            cancellation=cancellation,
        )
        if request_token_counter is not None:
            request_token_count = _count_request_tokens(
                request_token_counter, empty_request.payload, cancellation,
            )
            if max_request_tokens is not None and request_token_count > max_request_tokens:
                raise ValueError("empty request exceeds max_request_tokens")

    required = assemble(
        scope, instructions=instructions, messages=messages,
        max_items=max_items, max_bytes=max_bytes,
        cancellation=cancellation,
    )
    _checkpoint(cancellation)
    instruction_passages = tuple(item.passage for item in required if item.kind == "instruction")
    message_passages = tuple(item.passage for item in required if item.kind == "message")
    required_passages = tuple(item.passage for item in required)
    used_bytes = sum(_text_bytes(passage.text, cancellation) for passage in required_passages)
    if tokenizer is None:
        required_tokens = None
    else:
        required_tokens = _count_tokens(tokenizer, required_passages, cancellation)
        if max_tokens is not None and required_tokens > max_tokens:
            if message_passages:
                raise ValueError("required instructions and messages exceed max_tokens")
            raise ValueError("required instructions exceed max_tokens")
    if max_request_bytes is not None:
        # Reserve every required occurrence before opening optional evidence.
        required_request = prepare_context_request(
            scope, required, model=model, max_items=max_items, max_bytes=max_request_bytes,
            cancellation=cancellation,
        )
        if request_token_counter is not None and required:
            request_token_count = _count_request_tokens(
                request_token_counter, required_request.payload, cancellation,
            )
            if max_request_tokens is not None and request_token_count > max_request_tokens:
                raise ValueError("required request exceeds max_request_tokens")

    _checkpoint(cancellation)
    selected_iterator = iter(selected)
    primary_error = None
    try:
        _checkpoint(cancellation)
        choices: dict[str | int, list[tuple[int, OptionalEvidence]]] = {}
        for index in range(scan_limit + 1):
            _checkpoint(cancellation)
            try:
                candidate = next(selected_iterator)
            except StopIteration:
                _checkpoint(cancellation)
                break
            _checkpoint(cancellation)
            if index >= scan_limit:
                name = "max_items" if max_candidates is None else "max_candidates"
                raise ValueError(f"selected evidence exceeds {name} scan bound")
            if not isinstance(candidate, OptionalEvidence):
                raise TypeError("selected inputs must contain OptionalEvidence values")
            key = index if candidate.group is None else candidate.group
            members = choices.setdefault(key, [])
            if members and members[0][1].priority != candidate.priority:
                raise ValueError("members of an evidence group must have equal priorities")
            members.append((index, candidate))

        accepted: dict[int, OptionalEvidence] = {}
        omitted: dict[int, OmittedEvidence] = {}
        _checkpoint(cancellation)
        ranked_choices = sorted(
            choices.values(), key=lambda members: (-members[0][1].priority, members[0][0]),
        )
        _checkpoint(cancellation)
        for members in ranked_choices:
            _checkpoint(cancellation)
            if len(required) + len(accepted) + len(members) > max_items:
                for index, candidate in members:
                    _checkpoint(cancellation)
                    omitted[index] = OmittedEvidence(candidate, "item_limit")
                continue
            for _, candidate in members:
                for name in ("scope", "key", "revision", "role"):
                    value = getattr(candidate.passage.source, name)
                    _source_scalars(name, value, cancellation)
            choice_bytes = sum(
                _text_bytes(candidate.passage.text, cancellation) for _, candidate in members
            )
            reason: _OmissionReason | None = None
            if used_bytes + choice_bytes > max_bytes:
                reason = "byte_limit"
            elif max_tokens is not None or max_request_bytes is not None:
                combined = accepted.copy()
                combined.update(members)
                prospective_evidence = tuple(combined[index].passage for index in sorted(combined))
                prospective = instruction_passages + prospective_evidence + message_passages
                if (max_tokens is not None and tokenizer is not None
                        and _count_tokens(tokenizer, prospective, cancellation) > max_tokens):
                    reason = "token_limit"
                elif max_request_bytes is not None:
                    prospective_items = (
                        tuple(ContextItem("instruction", passage) for passage in instruction_passages)
                        + tuple(ContextItem("evidence", passage) for passage in prospective_evidence)
                        + tuple(ContextItem("message", passage) for passage in message_passages)
                    )
                    try:
                        prospective_request = prepare_context_request(
                            scope, prospective_items, model=model,
                            max_items=max_items, max_bytes=max_request_bytes,
                            cancellation=cancellation,
                        )
                    except ValueError as error:
                        if str(error) != "request exceeds max_bytes":
                            raise
                        reason = "request_byte_limit"
                    if reason is None and request_token_counter is not None:
                        prospective_tokens = _count_request_tokens(
                            request_token_counter, prospective_request.payload,
                            cancellation,
                        )
                        if max_request_tokens is not None and prospective_tokens > max_request_tokens:
                            reason = "request_token_limit"
                        else:
                            request_token_count = prospective_tokens
            if reason is not None:
                for index, candidate in members:
                    _checkpoint(cancellation)
                    omitted[index] = OmittedEvidence(candidate, reason)
                continue
            accepted.update(members)
            used_bytes += choice_bytes

        ordered = tuple(accepted[index] for index in sorted(accepted))
        final_passages = instruction_passages + tuple(item.passage for item in ordered) + message_passages
        # Required inputs were assembled above; optional inputs have now passed
        # all admission checks. Preserve those exact passages without re-encoding
        # admitted evidence into an unbounded temporary buffer in assemble.
        items = (
            tuple(item for item in required if item.kind == "instruction")
            + tuple(ContextItem("evidence", item.passage) for item in ordered)
            + tuple(item for item in required if item.kind == "message")
        )
        token_count = None if tokenizer is None else _count_tokens(tokenizer, final_passages, cancellation)
        _checkpoint(cancellation)
        plan = ContextPlan(
            items, tuple(omitted[index] for index in sorted(omitted)), used_bytes,
            token_count, request_token_count,
        )
        _checkpoint(cancellation)
    except BaseException as error:
        primary_error = error
        raise
    finally:
        try:
            close = getattr(selected_iterator, "close", None)
            if close is not None:
                result = close()
                if (inspect.isawaitable(result) or inspect.isgenerator(result)
                        or inspect.isasyncgen(result)):
                    # Only an unstarted native coroutine can be disposed without
                    # executing deferred work or taking over started work.
                    if (inspect.iscoroutine(result)
                            and inspect.getcoroutinestate(result) == inspect.CORO_CREATED):
                        result.close()
                    raise TypeError("selected iterator close must complete synchronously")
        except BaseException as cleanup_error:
            if primary_error is not None:
                raise primary_error from cleanup_error
            try:
                _checkpoint(cancellation)
            except CancellationRequested as cancelled:
                raise cancelled from cleanup_error
            raise

    _checkpoint(cancellation)
    return plan


__all__ = ["ContextPlan", "OmittedEvidence", "OptionalEvidence", "plan_context"]
