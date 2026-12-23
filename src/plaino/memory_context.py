"""Explicit composition of current governing state and archived evidence."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass

from .cancellation import CancellationToken
from .context import Passage, Record
from .context_budget import OptionalEvidence
from .conversation_context import (
    ConversationBinding, PreparedConversationContext, prepare_conversation_context,
)
from .evidence_store import EvidenceStore, ScopeDeniedError
from .governing_state import GoverningStore, RevisionConflict
from .retrieval import RetrievalProvider, RetrievalQuery, RetrievalResult, retrieve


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
        recent: Iterable[Passage] = (),
        required_effects: Iterable[Passage] = (),
        max_items: int,
        max_bytes: int,
        max_request_bytes: int,
        max_candidates: int,
        max_tokens: int | None = None,
        tokenizer: Callable[[str], int] | None = None,
    ) -> PreparedMemoryContext:
        """Read current rules and require the caller's exact observed revision.

        Reprepare explicitly after acquisition or correction. Only current
        governing rules enter instructions. Acquired originals remain optional
        evidence even if their text quotes a superseded governing rule.
        Required rules, effects, recent messages and input cannot be dropped.
        """
        if not isinstance(binding, ConversationBinding):
            raise TypeError("binding must be a ConversationBinding")
        if type(max_candidates) is not int or max_candidates < 0:
            raise ValueError("max_candidates must be a nonnegative integer")
        if type(acquisitions) is not tuple:
            raise TypeError("acquisitions must be a tuple")
        if len(acquisitions) > max_candidates:
            raise ValueError("acquisitions exceed max_candidates")
        for acquisition in acquisitions:
            if not isinstance(acquisition, EvidenceAcquisition):
                raise TypeError("acquisitions must contain EvidenceAcquisition values")
            if not set(acquisition.query.allowed_scopes) <= self.archive.allowed_scopes:
                raise ScopeDeniedError("acquisition scope is not allowed")

        def selected():
            # Let the planner stop at its candidate bound, and reserve required
            # governing state before examining optional acquired passages.
            for acquisition in acquisitions:
                for hit in acquisition.result.hits:
                    if hit.passage.source.scope not in acquisition.query.allowed_scopes:
                        raise ScopeDeniedError("acquired passage scope is not allowed")
                    yield OptionalEvidence(hit.passage)

        authority = self.governing.load(binding.project_scope)
        if authority.revision != binding.authority_revision:
            raise RevisionConflict(binding.authority_revision, authority.revision)
        context = prepare_conversation_context(
            binding, authority=authority, current_input=current_input, model=model,
            selected=selected(),
            recent=recent, required_effects=required_effects,
            max_items=max_items, max_bytes=max_bytes, max_request_bytes=max_request_bytes,
            max_candidates=max_candidates, max_tokens=max_tokens, tokenizer=tokenizer,
        )
        return PreparedMemoryContext(context, acquisitions)


__all__ = ["EvidenceAcquisition", "MemoryContext", "PreparedMemoryContext"]
