"""Opt-in casefolded phrase retrieval at original archive offsets."""

from array import array
from bisect import bisect_left
from collections.abc import Iterable
from dataclasses import dataclass

from .context import Record, Source
from .retrieval import (
    Candidate, RetrievalLimits, RetrievalQuery, _allowed, _literal_starts, _snapshot,
)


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


class CaselessOccurrenceIndex:
    """Find overlapping, whole-scalar occurrences without normalizing originals."""

    def __init__(self) -> None:
        self._rows: tuple[_FoldedRecord, ...] = ()

    def rebuild(self, records: Iterable[Record], *, limits: RetrievalLimits) -> None:
        if not isinstance(limits, RetrievalLimits):
            raise TypeError("limits must be RetrievalLimits")
        originals = _snapshot(records, limits)
        self._rows = tuple(_FoldedRecord.build(*originals[key]) for key in sorted(originals))

    def search(self, query: RetrievalQuery) -> list[Candidate]:
        if not isinstance(query, RetrievalQuery):
            raise TypeError("query must be RetrievalQuery")
        if not query.text or query.text.isspace():
            raise ValueError("caseless query must be nonblank")
        if not query.limits.max_candidates:
            return []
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
