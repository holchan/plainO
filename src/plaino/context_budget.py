"""Pure priority-based planning for bounded context evidence."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Literal

from .context import ContextItem, Passage, assemble

_OmissionReason = Literal["byte_limit", "token_limit", "item_limit"]


def _limit(name: str, value: int) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


@dataclass(frozen=True, slots=True)
class OptionalEvidence:
    """A caller-selected passage and its stable selection priority."""

    passage: Passage
    priority: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.passage, Passage):
            raise TypeError("optional evidence passage must be a Passage")
        if type(self.priority) is not int:
            raise TypeError("priority must be an integer")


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
    """Chosen context and accounting for its exact passage text."""

    items: tuple[ContextItem, ...]
    omitted: tuple[OmittedEvidence, ...]
    text_bytes: int
    token_count: int | None

    @property
    def context(self) -> tuple[ContextItem, ...]:
        return self.items

    @property
    def bytes_used(self) -> int:
        return self.text_bytes

    @property
    def tokens_used(self) -> int | None:
        return self.token_count


def _count_tokens(tokenizer: Callable[[str], int], passages: Iterable[Passage]) -> int:
    count = tokenizer("".join(passage.text for passage in passages))
    if type(count) is not int or count < 0:
        raise ValueError("tokenizer must return a nonnegative integer")
    return count


def _text_bytes(text: str) -> int:
    """Count strict UTF-8 bytes with fixed-size encoding scratch storage."""
    count = 0
    # A slice and its encoding each need at most 16 KiB of payload, keeping
    # live counting scratch below 64 KiB including overhead. Do not stop at
    # byte overflow: an invalid Unicode tail must still fail, even for an
    # omitted passage.
    for start in range(0, len(text), 4096):
        count += len(text[start:start + 4096].encode("utf-8", errors="strict"))
    return count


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
) -> ContextPlan:
    """Reserve required instructions and messages, then fit optional evidence.

    Optional evidence is considered by descending priority, with input order as
    the tie breaker. Accepted evidence is emitted in the original caller order.
    Instructions and local messages cannot be dropped or truncated. They are
    validated together before scanning evidence. Output order is instructions,
    admitted evidence, then messages. ``max_candidates`` bounds only the optional
    pool; ``None`` preserves the ``max_items`` scan bound. The selected iterator
    is consumed at most one value beyond that bound, raising ``ValueError`` for
    an excess candidate instead of returning a partial plan. ``max_items`` always
    bounds the combined output, including required instructions and messages.

    ``text_bytes`` counts strict UTF-8 passage bytes. ``token_count`` is ``None``
    without a tokenizer. With a tokenizer, it measures the concatenated exact
    candidate text and is never inferred from byte or character counts.
    """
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

    required = assemble(
        scope, instructions=instructions, messages=messages,
        max_items=max_items, max_bytes=max_bytes,
    )
    instruction_passages = tuple(item.passage for item in required if item.kind == "instruction")
    message_passages = tuple(item.passage for item in required if item.kind == "message")
    required_passages = tuple(item.passage for item in required)
    used_bytes = sum(_text_bytes(passage.text) for passage in required_passages)
    if tokenizer is None:
        required_tokens = None
    else:
        required_tokens = _count_tokens(tokenizer, required_passages)
        if max_tokens is not None and required_tokens > max_tokens:
            if message_passages:
                raise ValueError("required instructions and messages exceed max_tokens")
            raise ValueError("required instructions exceed max_tokens")

    candidates: list[tuple[int, OptionalEvidence]] = []
    for index, candidate in enumerate(selected):
        if index >= scan_limit:
            name = "max_items" if max_candidates is None else "max_candidates"
            raise ValueError(f"selected evidence exceeds {name} scan bound")
        if not isinstance(candidate, OptionalEvidence):
            raise TypeError("selected inputs must contain OptionalEvidence values")
        candidates.append((index, candidate))

    accepted: dict[int, OptionalEvidence] = {}
    omitted: dict[int, OmittedEvidence] = {}
    ranked = sorted(candidates, key=lambda pair: (-pair[1].priority, pair[0]))
    for index, candidate in ranked:
        if len(required) + len(accepted) >= max_items:
            omitted[index] = OmittedEvidence(candidate, "item_limit")
            continue
        for name in ("scope", "key", "revision", "role"):
            # Scan labels locally without encoding or chaining payload-bearing
            # exceptions, including a caller exception currently being handled.
            value = getattr(candidate.passage.source, name)
            if any("\ud800" <= char <= "\udfff" for char in value):
                raise ValueError(f"source {name} must contain only Unicode scalar values") from None
        passage_bytes = _text_bytes(candidate.passage.text)
        if used_bytes + passage_bytes > max_bytes:
            omitted[index] = OmittedEvidence(candidate, "byte_limit")
            continue
        if max_tokens is not None and tokenizer is not None:
            # Adjacent text can affect tokenization. Measure the output's
            # caller order, even though priority controls admission.
            prospective_indices = sorted((*accepted, index))
            prospective = instruction_passages + tuple(
                candidate.passage if key == index else accepted[key].passage
                for key in prospective_indices
            ) + message_passages
            if _count_tokens(tokenizer, prospective) > max_tokens:
                omitted[index] = OmittedEvidence(candidate, "token_limit")
                continue
        accepted[index] = candidate
        used_bytes += passage_bytes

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
    token_count = None if tokenizer is None else _count_tokens(tokenizer, final_passages)
    return ContextPlan(items, tuple(omitted[index] for index in sorted(omitted)), used_bytes, token_count)


__all__ = ["ContextPlan", "OmittedEvidence", "OptionalEvidence", "plan_context"]
