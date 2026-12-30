"""Fit optional quotes to version-1 tool-free durable proposal allowances."""

from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
import json

from .authority import Authority
from .context import Passage, Source
from .context_budget import OptionalEvidence
from .conversation_context import (
    ConversationBinding, PreparedConversationContext, prepare_conversation_context,
)
from .streaming_turn import StreamingTurnLimits


def _positive(name: str, value: int) -> None:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True, slots=True)
class DirectSubmissionBudget:
    """TurnRunner's prepared tool-free submission and proposal allowance."""

    max_context_chars: int = 1_000_000

    def __post_init__(self) -> None:
        _positive("max_context_chars", self.max_context_chars)


@dataclass(frozen=True, slots=True)
class StreamingSubmissionBudget:
    """DurableStreamingTurnRunner's tool-free request and saved allowances."""

    max_request_chars: int = 1_000_000
    max_stored_chars: int = 8_000_000
    limits: StreamingTurnLimits = field(default_factory=StreamingTurnLimits)
    include_usage_details: bool = False

    def __post_init__(self) -> None:
        _positive("max_request_chars", self.max_request_chars)
        _positive("max_stored_chars", self.max_stored_chars)
        if not isinstance(self.limits, StreamingTurnLimits):
            raise TypeError("limits must be StreamingTurnLimits")
        if type(self.include_usage_details) is not bool:
            raise TypeError("include_usage_details must be a bool")


@dataclass(frozen=True, slots=True)
class SubmissionCharges:
    """Compact ASCII JSON character counts, not provider or output costs."""

    submission_chars: int
    request_chars: int
    proposal_chars: int


@dataclass(frozen=True, slots=True)
class DisplacedEvidence:
    """An original caller occurrence and its first failed allowance."""

    index: int
    evidence: OptionalEvidence
    reason: str
    charges: SubmissionCharges | None = None


@dataclass(frozen=True, slots=True)
class FittedConversationContext:
    prepared: PreparedConversationContext
    charges: SubmissionCharges
    omitted: tuple[DisplacedEvidence, ...]


def _chars(value: object) -> int:
    return len(json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(",", ":")))


def _measure(prepared, budget):
    if len(prepared.plan.items) > 4096:
        raise ValueError("context exceeds durable submission item safety limit of 4096")
    request = prepared.request.payload
    submission = {
        "schema": "plaino.conversation.submission/1", "binding": asdict(prepared.binding),
        "request": request, "origins": list(prepared.origins),
        "provenance": [asdict(entry) for entry in prepared.request.provenance],
    }
    if isinstance(budget, DirectSubmissionBudget):
        proposal = {"schema": "plaino.session.proposal/1", "request": request,
                    "context": submission}
    else:
        request = {**request, "stream": True}
        proposal = {"schema": "plaino.streaming.proposal/1", "request": request,
                    "limits": asdict(budget.limits), "context": submission}
        if budget.include_usage_details:
            proposal["include_usage_details"] = True
    return SubmissionCharges(_chars(submission), _chars(request), _chars(proposal))


def _failed(charges, budget):
    if isinstance(budget, DirectSubmissionBudget):
        request_limit = stored_limit = budget.max_context_chars
    else:
        request_limit, stored_limit = budget.max_request_chars, budget.max_stored_chars
    for reason, count, limit in (
        ("submission_char_limit", charges.submission_chars, request_limit),
        ("request_char_limit", charges.request_chars, request_limit),
        ("proposal_char_limit", charges.proposal_chars, stored_limit),
    ):
        if count > limit:
            return reason
    return None


def _capture_evidence(evidence: OptionalEvidence) -> OptionalEvidence:
    if not isinstance(evidence, OptionalEvidence):
        raise TypeError("selected must contain OptionalEvidence values")
    OptionalEvidence.__post_init__(evidence)
    passage = evidence.passage
    Passage.__post_init__(passage)
    source = passage.source
    labels = (source.scope, source.key, source.revision, source.role)
    if not all(isinstance(label, str) for label in labels):
        raise ValueError("source fields must be strings")
    literal = tuple(str.__str__(label) for label in labels)
    quote = Passage(Source(*literal), passage.start, passage.end, passage.text)
    for text in (quote.text, *literal):
        if any("\ud800" <= character <= "\udfff" for character in text):
            raise ValueError("optional evidence must contain only Unicode scalar values")
    return OptionalEvidence(quote, evidence.priority, group=evidence.group)


def fit_conversation_context(
    binding: ConversationBinding, *, authority: Authority, current_input: Passage,
    model: str, budget: DirectSubmissionBudget | StreamingSubmissionBudget,
    recent: Iterable[Passage] = (), required_effects: Iterable[Passage] = (),
    selected: tuple[OptionalEvidence, ...] = (), max_items: int, max_bytes: int,
    max_request_bytes: int, max_candidates: int | None = None,
    max_tokens: int | None = None, tokenizer: Callable[[str], int] | None = None,
) -> FittedConversationContext:
    """Reserve required inputs, then try whole optional choices by priority.

    The optional pool is an explicit bounded tuple. Equal group labels form one
    choice, as in plan_context. Selection is stable by descending priority;
    emitted occurrences and diagnostics retain caller order. Preparation errors
    propagate; only optional allowance failures become omissions. No I/O, sending,
    journal mutation, history selection or submitted-snapshot editing occurs.
    """
    if not isinstance(budget, (DirectSubmissionBudget, StreamingSubmissionBudget)):
        raise TypeError("budget must be DirectSubmissionBudget or StreamingSubmissionBudget")
    budget.__post_init__()
    options = dict(binding=binding, authority=authority, current_input=current_input,
                   model=model, max_items=max_items, max_bytes=max_bytes,
                   max_request_bytes=max_request_bytes, max_tokens=max_tokens, tokenizer=tokenizer)
    prepared = prepare_conversation_context(**options, recent=recent, required_effects=required_effects)
    history = tuple(item.passage for item, origin in zip(prepared.plan.items, prepared.origins)
                    if origin == "recent")
    effects = tuple(item.passage for item, origin in zip(prepared.plan.items, prepared.origins)
                    if origin == "required_effect")
    if current_input in history:
        raise ValueError("current input must not also occur in recent history")
    if isinstance(budget, StreamingSubmissionBudget) and (len(model) > 512
                                                        or len(binding.session_scope) > 512):
        raise ValueError("stream model and session scope must be at most 512 characters")
    charges = _measure(prepared, budget)
    reason = _failed(charges, budget)
    if reason is not None:
        raise ValueError(f"required context exceeds {reason}")
    scan_limit = max_items if max_candidates is None else max_candidates
    if type(scan_limit) is not int or scan_limit < 0:
        raise ValueError("max_candidates must be a nonnegative integer")
    if type(selected) is not tuple:
        raise TypeError("selected must be a bounded tuple of OptionalEvidence occurrences")
    if len(selected) > scan_limit:
        raise ValueError("selected exceeds max_candidates")
    captured = tuple(_capture_evidence(evidence) for evidence in selected)
    choices = {}
    for index, evidence in enumerate(captured):
        members = choices.setdefault(index if evidence.group is None else evidence.group, [])
        if members and captured[members[0]].priority != evidence.priority:
            raise ValueError("members of an evidence group must have equal priorities")
        members.append(index)
    options.update(recent=history, required_effects=effects, max_candidates=scan_limit)
    accepted = []
    omitted = []
    for members in sorted(choices.values(), key=lambda group: (-captured[group[0]].priority, group[0])):
        indexes = sorted(accepted + members)
        candidate = prepare_conversation_context(
            **options, selected=tuple(captured[index] for index in indexes),
        )
        candidate_charges = None
        if candidate.plan.omitted:
            reason = candidate.plan.omitted[0].reason
        else:
            candidate_charges = _measure(candidate, budget)
            reason = _failed(candidate_charges, budget)
        if reason is not None:
            omitted.extend(DisplacedEvidence(index, selected[index], reason, candidate_charges)
                           for index in members)
        else:
            accepted, prepared, charges = indexes, candidate, candidate_charges
    return FittedConversationContext(
        prepared, charges, tuple(sorted(omitted, key=lambda item: item.index)),
    )


__all__ = [
    "DirectSubmissionBudget", "StreamingSubmissionBudget", "SubmissionCharges", "DisplacedEvidence",
    "FittedConversationContext", "fit_conversation_context",
]
