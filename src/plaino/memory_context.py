"""Explicit composition of current governing state and archived evidence."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
import hashlib
from itertools import islice
import json
import re

from .cancellation import CancellationToken
from .context import Passage, Record, Source
from .context_budget import OptionalEvidence
from .context_selection import RecordSelection, select_records
from .conversation_context import (
    ConversationBinding, PreparedConversationContext, prepare_conversation_context,
)
from .evidence_store import EvidenceStore, ScopeDeniedError
from .governing_state import GoverningStore, RevisionConflict
from .retrieval import RetrievalProvider, RetrievalQuery, RetrievalResult, retrieve
from .session import prepare_conversation_history


def _require_publication(text: str) -> None:
    """Exclude the ordinary assistant text fallback of conversation history."""
    try:
        root = json.loads(text)
    except (ValueError, RecursionError):
        raise ValueError("invalid published conversation receipt") from None
    if not isinstance(root, dict) or root.get("schema") != "plaino.session.turn/1":
        raise ValueError("expected a plaino.session.turn/1 receipt")


def select_published_messages(
    receipt: Record, *, indexes: tuple[int, ...], max_messages: int,
    max_receipt_bytes: int, max_selected_bytes: int,
) -> tuple[Record, ...]:
    """Project explicit speaker records without archiving, adopting or sending.

    The receipt pin covers the entire original string. Each selected pin binds
    that parent and the zero-based message position to the decoded text, not to
    an authenticated speaker. Byte allowances count strict UTF-8 bodies only.
    """
    if not isinstance(receipt, Record):
        raise TypeError("receipt must be a Record")
    for name, limit in (("max_messages", max_messages), ("max_receipt_bytes", max_receipt_bytes),
                        ("max_selected_bytes", max_selected_bytes)):
        if type(limit) is not int or limit < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if type(indexes) is not tuple:
        raise TypeError("indexes must be a tuple")
    if len(indexes) > max_messages:
        raise ValueError("selection exceeds max_messages")
    if (any(type(index) is not int or index < 0 for index in indexes)
            or len(set(indexes)) != len(indexes)):
        raise ValueError("indexes must be unique nonnegative integers")

    parent = receipt.source
    if parent.role != "assistant" or not re.fullmatch(r"message:[1-9][0-9]*", parent.key):
        raise ValueError("expected an archived assistant message")
    parent.scope.encode("utf-8")
    if len(receipt.text) > max_receipt_bytes:
        raise ValueError("receipt exceeds max_receipt_bytes")
    encoded = receipt.text.encode("utf-8")
    if len(encoded) > max_receipt_bytes:
        raise ValueError("receipt exceeds max_receipt_bytes")
    if hashlib.sha256(encoded).hexdigest() != parent.revision:
        raise ValueError("receipt revision mismatch")
    _require_publication(receipt.text)
    messages = prepare_conversation_history(({"role": parent.role, "content": receipt.text},))

    selected = []
    selected_bytes = 0
    for index in indexes:
        if index >= len(messages):
            raise ValueError("published message index out of range")
        message = messages[index]
        text = message["content"]
        body = text.encode("utf-8")
        selected_bytes += len(body)
        if selected_bytes > max_selected_bytes:
            raise ValueError("selection exceeds max_selected_bytes")
        key = f"published/1:{parent.key}:{parent.revision}:{index}"
        source = Source(parent.scope, key, hashlib.sha256(body).hexdigest(), message["role"])
        selected.append(Record(source, text))
    return tuple(selected)


def _checkpoint(cancellation: CancellationToken | None) -> None:
    if cancellation is not None:
        if not isinstance(cancellation, CancellationToken):
            raise TypeError("cancellation must be a CancellationToken or None")
        cancellation.checkpoint()


@dataclass(frozen=True, slots=True)
class EvidenceAcquisition:
    """The exact query, validated original passages and retrieval accounting."""

    query: RetrievalQuery
    result: RetrievalResult


@dataclass(frozen=True, slots=True)
class PreparedMemoryContext:
    """A prepared conversation plus the acquisitions considered for admission.

    Acquired passages may be omitted by the final context budget. Inspect
    ``context.plan.omitted`` and request provenance for actual admission.
    """

    context: PreparedConversationContext
    acquisitions: tuple[EvidenceAcquisition, ...]


def _literal(value: str) -> str:
    if not isinstance(value, str):
        raise TypeError("verification fields must be strings")
    return str.__str__(value)


def _source_snapshot(source: Source) -> Source:
    return Source(*(_literal(getattr(source, name))
                    for name in ("scope", "key", "revision", "role")))


def _verified_passages(
    archive: EvidenceStore, acquisitions: tuple[EvidenceAcquisition, ...], max_candidates: int,
) -> tuple[Passage, ...]:
    allowed = frozenset(_literal(scope) for scope in archive.allowed_scopes)
    grouped = []
    remaining = max_candidates
    for acquisition in acquisitions:
        original_query = acquisition.query
        query = RetrievalQuery(
            _literal(original_query.text), tuple(map(_literal, original_query.allowed_scopes)),
            _literal(original_query.revision_policy), original_query.limits,
            tuple(map(_source_snapshot, original_query.pins)),
            None if original_query.allowed_roles is None else tuple(map(_literal, original_query.allowed_roles)),
        )
        if not set(query.allowed_scopes) <= allowed:
            raise ScopeDeniedError("acquisition scope is not allowed")
        hits = tuple(islice(acquisition.result.hits, remaining + 1))
        if len(hits) > remaining:
            raise ValueError("selected evidence exceeds max_candidates scan bound")
        if len(hits) > query.limits.max_results:
            raise ValueError("verified acquisitions exceed max_results")
        if len(hits) > query.limits.max_candidates:
            raise ValueError("verified acquisitions exceed max_candidates")
        snapshots = []
        for hit in hits:
            passage = hit.passage
            snapshot = Passage(_source_snapshot(passage.source), passage.start, passage.end,
                               _literal(passage.text))
            source = snapshot.source
            if source.scope not in query.allowed_scopes:
                raise ScopeDeniedError("acquired passage scope is not allowed")
            if query.revision_policy in ("pinned", "current") and source not in query.pins:
                raise ValueError("acquired passage conflicts with revision policy")
            if query.allowed_roles is not None and source.role not in query.allowed_roles:
                raise ValueError("acquired passage conflicts with role filter")
            snapshots.append((snapshot, _literal(hit.sha256)))
        sources = tuple(dict.fromkeys(passage.source for passage, digest in snapshots))
        if len(sources) > query.limits.max_records:
            raise ValueError("verified acquisitions exceed max_records")
        grouped.append((query, snapshots, sources))
        remaining -= len(hits)

    checked = []
    for query, snapshots, sources in grouped:
        originals = []
        archive_bytes = 0
        for source in sources:
            original = archive.get(source)
            original = Record(_source_snapshot(original.source), _literal(original.text))
            archive_bytes += sum(len(value.encode("utf-8")) for value in (
                original.source.scope, original.source.key, original.source.revision,
                original.source.role, original.text,
            ))
            if archive_bytes > query.limits.max_archive_bytes:
                raise ValueError("verified acquisitions exceed max_archive_bytes")
            originals.append(original)
        selections = tuple(RecordSelection(
            passage.source.scope, passage.source.key, passage.source.revision,
            passage.start, passage.end, digest, expected_role=passage.source.role,
        ) for passage, digest in snapshots)
        verified = select_records(
            originals, selections, max_records=query.limits.max_records,
            max_selections=query.limits.max_candidates,
            max_selected_bytes=query.limits.max_context_bytes,
        )
        if tuple(passage for passage, digest in snapshots) != verified:
            raise ValueError("verified acquisition passage differs from archived source")
        checked.extend(verified)
    return tuple(checked)


class MemoryContext:
    """Compose public stores and preparation without adopting or submitting work.

    Stores retain their own facts. This object has no cache, session discovery,
    implicit index rebuild, provider call, effect dispatch or recovery loop.
    Scope names and bindings are exact caller-supplied identities.
    """

    def __init__(self, governing: GoverningStore, archive: EvidenceStore):
        if not isinstance(governing, GoverningStore):
            raise TypeError("governing must be a GoverningStore")
        if not isinstance(archive, EvidenceStore):
            raise TypeError("archive must be an EvidenceStore")
        self.governing = governing
        self.archive = archive

    def records(
        self, query: RetrievalQuery, *, cancellation: CancellationToken | None = None,
    ) -> tuple[Record, ...]:
        """Read explicitly allowed scopes within one aggregate archive budget.

        Each scope is one SQLite snapshot; multiple scopes are not a single
        transaction. Originals are immutable through the archive API. A later
        append is visible on a later read, never substituted for a revision pin.
        The same bounded snapshot can be used for an explicit index rebuild.
        Cancellation checks bracket reads and local record accounting; they do
        not interrupt a synchronous SQLite read or return a completed prefix.
        """
        _checkpoint(cancellation)
        if not isinstance(query, RetrievalQuery):
            raise TypeError("query must be a RetrievalQuery")
        if not set(query.allowed_scopes) <= self.archive.allowed_scopes:
            raise ScopeDeniedError("query scope is not allowed")
        records = []
        remaining_bytes = query.limits.max_archive_bytes
        for scope in query.allowed_scopes:
            _checkpoint(cancellation)
            batch = self.archive.records(
                scope, max_records=query.limits.max_records - len(records),
                max_archive_bytes=remaining_bytes,
            )
            _checkpoint(cancellation)
            for record in batch:
                _checkpoint(cancellation)
                source = record.source
                remaining_bytes -= sum(len(field.encode("utf-8")) for field in (
                    source.scope, source.key, source.revision, source.role, record.text,
                ))
            records.extend(batch)
        _checkpoint(cancellation)
        return tuple(records)

    def acquire(
        self, query: RetrievalQuery, provider: RetrievalProvider,
        *, cancellation: CancellationToken | None = None,
    ) -> EvidenceAcquisition:
        """Acquire original evidence, without changing an earlier preparation.

        Search/index failures propagate. No retry, wider scope, index rebuild or
        instruction adoption follows a failure or cache/index miss.
        Retrieval shares the caller's token for local work and candidate reads.
        Blocking calls to injected providers are not interrupted.
        """
        _checkpoint(cancellation)
        originals = self.records(query, cancellation=cancellation)
        _checkpoint(cancellation)
        result = retrieve(originals, query, provider, cancellation=cancellation)
        _checkpoint(cancellation)
        return EvidenceAcquisition(query, result)

    def acquire_pinned(
        self, query: RetrievalQuery, provider: RetrievalProvider,
        *, cancellation: CancellationToken | None = None,
    ) -> EvidenceAcquisition:
        """Acquire only exact pins from a ``pinned`` or ``current`` query.

        Admit scopes and the unique pin count before reading any original.
        Retrieval charges all five original fields against the aggregate byte
        budget before provider search. A get may materialize one whole selected
        original before byte rejection; this is not a bounded-scratch read API.
        Immutable originals are read in pin order, without a multi-pin snapshot.
        Cancellation checks bracket each get and continue through retrieval.
        They do not undo provider effects or record stop observations.
        """
        _checkpoint(cancellation)
        if not isinstance(query, RetrievalQuery):
            raise TypeError("query must be a RetrievalQuery")
        if query.revision_policy not in ("pinned", "current"):
            raise ValueError("selective acquisition requires pinned or current policy")
        if not set(query.allowed_scopes) <= self.archive.allowed_scopes:
            raise ScopeDeniedError("query scope is not allowed")
        if len(query.pins) > query.limits.max_records:
            raise ValueError("archive exceeds max_records")

        def originals():
            for pin in query.pins:
                _checkpoint(cancellation)
                original = self.archive.get(pin)
                _checkpoint(cancellation)
                yield original
            # Exhaustion precedes provider search in retrieve, including no pins.
            _checkpoint(cancellation)

        _checkpoint(cancellation)
        result = retrieve(originals(), query, provider, cancellation=cancellation)
        _checkpoint(cancellation)
        return EvidenceAcquisition(query, result)

    def prepare(
        self,
        binding: ConversationBinding,
        *,
        current_input: Passage,
        model: str,
        acquisitions: tuple[EvidenceAcquisition, ...] = (),
        hit_choices: tuple[tuple[int, int], ...] | None = None,
        recent: Iterable[Passage] = (),
        required_effects: Iterable[Passage] = (),
        max_items: int,
        max_bytes: int,
        max_request_bytes: int,
        max_candidates: int,
        max_tokens: int | None = None,
        tokenizer: Callable[[str], int] | None = None,
        verify_acquisitions: bool = False,
    ) -> PreparedMemoryContext:
        """Read current rules and require the caller's exact observed revision.

        Reprepare explicitly after acquisition or correction. Only current
        governing rules enter instructions. Acquired originals remain optional
        evidence even if their text quotes a superseded governing rule.
        Required rules, effects, recent messages and input cannot be dropped.
        Opt-in verification rereads candidate originals from this archive and
        checks literal source, range, text and whole-original digest. It does
        not authenticate receipts or lock evidence and governing stores.
        hit_choices selects unique (acquisition_index, hit_index) occurrences
        from this exact receipt tuple, in caller order. None considers all hits;
        an explicit selection must fit whole or preparation fails. These local
        indexes are not portable pins and confer no permission to send.
        """
        if not isinstance(binding, ConversationBinding):
            raise TypeError("binding must be a ConversationBinding")
        if type(verify_acquisitions) is not bool:
            raise TypeError("verify_acquisitions must be a bool")
        if type(max_candidates) is not int or max_candidates < 0:
            raise ValueError("max_candidates must be a nonnegative integer")
        if type(acquisitions) is not tuple:
            raise TypeError("acquisitions must be a tuple")
        if len(acquisitions) > max_candidates:
            raise ValueError("acquisitions exceed max_candidates")
        for acquisition in acquisitions:
            if not isinstance(acquisition, EvidenceAcquisition):
                raise TypeError("acquisitions must contain EvidenceAcquisition values")
            if (not verify_acquisitions
                    and not set(acquisition.query.allowed_scopes) <= self.archive.allowed_scopes):
                raise ScopeDeniedError("acquisition scope is not allowed")

        positions = []
        if hit_choices is not None:
            if type(hit_choices) is not tuple:
                raise TypeError("hit_choices must be a tuple or None")
            if len(hit_choices) > max_candidates:
                raise ValueError("hit_choices exceed max_candidates")
            offsets = []
            offset = 0
            for acquisition in acquisitions:
                if type(acquisition.result.hits) is not tuple:
                    raise TypeError("hit_choices requires immutable hit tuples")
                offsets.append(offset)
                offset += len(acquisition.result.hits)
            seen = set()
            for choice in hit_choices:
                if (type(choice) is not tuple or len(choice) != 2
                        or any(type(index) is not int or index < 0 for index in choice)):
                    raise ValueError("hit_choices must contain nonnegative integer pairs")
                if choice in seen:
                    raise ValueError("duplicate hit choice")
                seen.add(choice)
                acquisition_index, hit_index = choice
                if (acquisition_index >= len(acquisitions)
                        or hit_index >= len(acquisitions[acquisition_index].result.hits)):
                    raise ValueError("hit choice index out of range")
                positions.append(offsets[acquisition_index] + hit_index)

        authority = self.governing.load(binding.project_scope)
        if authority.revision != binding.authority_revision:
            raise RevisionConflict(binding.authority_revision, authority.revision)
        verified = (_verified_passages(self.archive, acquisitions, max_candidates)
                    if verify_acquisitions else None)

        def selected():
            if hit_choices is not None:
                for (acquisition_index, hit_index), position in zip(hit_choices, positions, strict=True):
                    acquisition = acquisitions[acquisition_index]
                    passage = (verified[position] if verified is not None
                               else acquisition.result.hits[hit_index].passage)
                    if (verified is None
                            and passage.source.scope not in acquisition.query.allowed_scopes):
                        raise ScopeDeniedError("acquired passage scope is not allowed")
                    yield OptionalEvidence(passage)
                return
            if verified is not None:
                yield from (OptionalEvidence(passage) for passage in verified)
                return
            # Let the planner stop at its candidate bound, and reserve required
            # governing state before examining optional acquired passages.
            for acquisition in acquisitions:
                for hit in acquisition.result.hits:
                    if hit.passage.source.scope not in acquisition.query.allowed_scopes:
                        raise ScopeDeniedError("acquired passage scope is not allowed")
                    yield OptionalEvidence(hit.passage)

        context = prepare_conversation_context(
            binding, authority=authority, current_input=current_input, model=model,
            selected=selected(),
            recent=recent, required_effects=required_effects,
            max_items=max_items, max_bytes=max_bytes, max_request_bytes=max_request_bytes,
            max_candidates=max_candidates, max_tokens=max_tokens, tokenizer=tokenizer,
        )
        if hit_choices is not None and context.plan.omitted:
            reasons = ", ".join(dict.fromkeys(item.reason for item in context.plan.omitted))
            raise ValueError(f"chosen hits do not fit context: {reasons}")
        return PreparedMemoryContext(context, acquisitions)


__all__ = ["EvidenceAcquisition", "MemoryContext", "PreparedMemoryContext", "select_published_messages"]
