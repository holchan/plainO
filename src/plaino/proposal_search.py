"""Search explicitly selected governing originals without consulting authority."""

from collections.abc import Iterator
from dataclasses import dataclass

from .authority import Proposal
from .context import Record, Source, select
from .governing_state import GoverningStore, ProposalSummary
from .retrieval import (
    LiteralIndex, RetrievalHit, RetrievalLimits, RetrievalMetrics, RetrievalQuery, retrieve,
)


@dataclass(frozen=True, slots=True)
class ProposalLineMatch:
    """One original line and the selected proposals sharing its entire source."""

    hit: RetrievalHit
    proposals: tuple[ProposalSummary, ...]


@dataclass(frozen=True, slots=True)
class ProposalSearchResult:
    matches: tuple[ProposalLineMatch, ...]
    metrics: RetrievalMetrics


def _plain_string(value: str) -> str:
    if not isinstance(value, str):
        raise TypeError("scope, query and proposal IDs must be strings")
    return str.__str__(value)


def _literal_source(source: Source) -> Source:
    return Source(str.__str__(source.scope), str.__str__(source.key),
                  str.__str__(source.revision), str.__str__(source.role))


def _checked_original(scope: str, proposal: Proposal, original: Record) -> Record:
    if not isinstance(original, Record):
        raise ValueError("stored proposal requires an original record")
    source = _literal_source(original.source)
    if _plain_string(proposal.scope) != scope or source.scope != scope:
        raise ValueError("stored proposal or original scope does not match the requested scope")
    passage = proposal.passage
    if _literal_source(passage.source) != source:
        raise ValueError("stored proposal passage source does not match its original")
    record = Record(source, str.__str__(original.text))
    selected = select(record, start=passage.start, end=passage.end)
    if selected.text != str.__str__(passage.text):
        raise ValueError("stored proposal passage text does not match its original")
    return record


def _remaining_bytes(value: str, remaining: int) -> int:
    if len(value) > remaining:
        raise ValueError("selection exceeds max_metadata_bytes")
    try:
        remaining -= len(value.encode("utf-8"))
    except UnicodeEncodeError:
        raise ValueError("proposal metadata must contain only Unicode scalar values") from None
    if remaining < 0:
        raise ValueError("selection exceeds max_metadata_bytes")
    return remaining


def find_proposal_lines(
    governing: GoverningStore, *, scope: str, proposal_ids: tuple[str, ...], text: str,
    limits: RetrievalLimits, max_proposals: int, max_metadata_bytes: int,
) -> ProposalSearchResult:
    """Find literal lines in whole originals, not just proposed passages.

    IDs and instruction keys share the metadata budget. Each proposal() call
    materializes one original before the index can enforce its archive limits.
    A summary's authority_revision is the proposal's basis, not an adoption.
    """
    for name, bound in (("max_proposals", max_proposals),
                        ("max_metadata_bytes", max_metadata_bytes)):
        if type(bound) is not int or bound < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if type(proposal_ids) is not tuple:
        raise TypeError("proposal_ids must be a tuple")
    if len(proposal_ids) > max_proposals:
        raise ValueError("selection exceeds max_proposals")
    scope = _plain_string(scope)
    text = _plain_string(text)
    if not isinstance(limits, RetrievalLimits):
        raise TypeError("limits must be RetrievalLimits")
    limits = RetrievalLimits(
        max_records=limits.max_records, max_archive_bytes=limits.max_archive_bytes,
        max_candidates=limits.max_candidates, max_results=limits.max_results,
        max_context_bytes=limits.max_context_bytes, max_query_bytes=limits.max_query_bytes,
    )
    query = RetrievalQuery(text, (scope,), "all", limits)
    if not text.strip():
        raise ValueError("literal query must be nonblank")
    remaining = max_metadata_bytes
    selected: dict[str, None] = {}
    for supplied_id in proposal_ids:
        proposal_id = _plain_string(supplied_id)
        remaining = _remaining_bytes(proposal_id, remaining)
        if not proposal_id.strip() or proposal_id in selected:
            raise ValueError("proposal_ids must be distinct nonblank strings")
        selected[proposal_id] = None

    originals: dict[tuple[str, str, str], Record] = {}
    links: dict[Source, list[ProposalSummary]] = {}

    def unique_originals() -> Iterator[Record]:
        available = remaining
        for proposal_id in selected:
            evidence = governing.proposal(scope, proposal_id)
            stored_id = evidence.proposal_id
            if type(stored_id) is not str or stored_id != proposal_id:
                raise ValueError("stored proposal ID does not match the requested ID")
            proposal = evidence.proposal
            record = _checked_original(scope, proposal, evidence.original_record)
            source = record.source
            available = _remaining_bytes(proposal.key, available)
            identity = source.scope, source.key, source.revision
            if identity not in originals:
                yield record
                originals[identity] = record
                links[source] = []
            elif originals[identity] != record:
                raise ValueError("conflicting originals for the same source revision")
            links[source].append(ProposalSummary(stored_id, proposal.key, proposal.revision))

    index = LiteralIndex(unit="line")
    index.rebuild(unique_originals(), limits=limits)
    result = retrieve(originals.values(), query, index)
    summaries = {source: tuple(entries) for source, entries in links.items()}
    matches = tuple(ProposalLineMatch(hit, summaries[hit.passage.source]) for hit in result.hits)
    return ProposalSearchResult(matches, result.metrics)
