"""Opt-in casefolded phrase retrieval at original archive offsets."""

from array import array
from bisect import bisect_left
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace

from .context import Record, Source
from .context_selection import _literal_source
from .retrieval import (
    Candidate, RetrievalLimits, RetrievalQuery, _allowed, _close_iterator, _literal_starts, _snapshot,
)


class _LiteralRecords(Iterator[Record]):
    """Expose literal identities to the snapshot while preserving its reader lifecycle."""

    def __init__(self, records: Iterable[Record], max_records: int) -> None:
        self._reader = iter(records)
        self._remaining = max_records

    def __next__(self) -> Record:
        record = next(self._reader)
        if not self._remaining or not isinstance(record, Record):
            return record
        self._remaining -= 1
        return Record(_literal_source(record.source), record.text)

    def close(self) -> None:
        _close_iterator(self._reader, "original")


@dataclass(frozen=True, slots=True)
class _FoldedRecord:
    source: Source
    digest: str
    text: str
    interiors: array

    @classmethod
    def build(cls, record: Record, digest: str) -> "_FoldedRecord":
        folded = record.text.casefold()
        interiors = array("Q")
        if len(folded) != len(record.text):
            offset = 0
            for character in record.text:
                end = offset + len(character.casefold())
                if end > offset + 1:
                    interiors.extend(range(offset + 1, end))
                offset = end
        return cls(record.source, digest, folded, interiors)

    def original_boundary(self, offset: int) -> int | None:
        """Each earlier interior position adds one folded, not original, character."""
        extra = bisect_left(self.interiors, offset)
        if extra < len(self.interiors) and self.interiors[extra] == offset:
            return None
        return offset - extra


def _literal_filters(query: RetrievalQuery) -> RetrievalQuery:
    scopes = tuple(map(str.__str__, query.allowed_scopes))
    roles = None if query.allowed_roles is None else tuple(map(str.__str__, query.allowed_roles))
    pins = tuple(_literal_source(pin) for pin in query.pins if str.__str__(pin.scope) in scopes)
    return replace(query, allowed_scopes=scopes, allowed_roles=roles, pins=pins)


class CaselessOccurrenceIndex:
    """Find overlapping, whole-scalar occurrences without normalizing originals."""

    def __init__(self) -> None:
        self._rows: tuple[_FoldedRecord, ...] = ()

    def rebuild(self, records: Iterable[Record], *, limits: RetrievalLimits) -> None:
        if not isinstance(limits, RetrievalLimits):
            raise TypeError("limits must be RetrievalLimits")
        originals = _snapshot(_LiteralRecords(records, limits.max_records), limits)
        self._rows = tuple(_FoldedRecord.build(*originals[key]) for key in sorted(originals))

    def search(self, query: RetrievalQuery) -> list[Candidate]:
        if not isinstance(query, RetrievalQuery):
            raise TypeError("query must be RetrievalQuery")
        if not query.text or query.text.isspace():
            raise ValueError("caseless query must be nonblank")
        if not query.limits.max_candidates:
            return []
        query = _literal_filters(query)
        phrase = query.text.casefold()
        matches = []
        for row in self._rows:
            if not _allowed(row.source, query):
                continue
            for offset in _literal_starts(row.text, phrase, None):
                start = row.original_boundary(offset)
                end = row.original_boundary(offset + len(phrase))
                if start is None or end is None:
                    continue
                matches.append(Candidate(row.source, start, end, row.digest, 1))
                if len(matches) == query.limits.max_candidates:
                    return matches
        return matches
