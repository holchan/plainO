"""Literal same-line retrieval with explicit historical qualifiers."""

from collections.abc import Iterable

from .cancellation import CancellationToken
from .context import Record
from .retrieval import (
    Candidate, RetrievalLimits, RetrievalQuery, _DEFAULT_CANCELLATION, _DefaultCancellation,
    _allowed, _bound, _checkpoint, _lines, _literal_starts, _snapshot, _text, _validate_cancellation,
)


def _validate_phrase(name: str, value: str) -> None:
    if not value or value.isspace():
        raise ValueError(f"{name} must be nonblank")
    if "\r" in value or "\n" in value:
        raise ValueError(f"{name} must not contain physical line breaks")


class QualifiedLineIndex:
    """Offer physical lines containing every qualifier and a literal query.

    Qualifiers are configured explicitly and never inferred from a query. The
    index only offers claims; callers must pass them through ``retrieve`` to
    verify the original digest and admit context under its byte budget.
    """

    def __init__(
        self,
        qualifiers: tuple[str, ...],
        *,
        max_qualifiers: int = 64,
        max_qualifier_bytes: int = 4096,
        cancellation: CancellationToken | None = None,
    ) -> None:
        _validate_cancellation(cancellation)
        _checkpoint(cancellation)
        _bound("max_qualifiers", max_qualifiers)
        _bound("max_qualifier_bytes", max_qualifier_bytes)
        if type(qualifiers) is not tuple:
            raise TypeError("qualifiers must be a tuple")
        if not qualifiers:
            raise ValueError("qualifiers must not be empty")
        if len(qualifiers) > max_qualifiers:
            raise ValueError("qualifier count exceeds max_qualifiers")
        remaining = max_qualifier_bytes
        for qualifier in qualifiers:
            if not isinstance(qualifier, str):
                raise TypeError("qualifiers must be strings")
            if len(qualifier) > remaining:
                raise ValueError("qualifiers exceed max_qualifier_bytes")
            _text(qualifier, cancellation)
            _validate_phrase("qualifier", qualifier)
            remaining -= len(qualifier.encode("utf-8"))
            if remaining < 0:
                raise ValueError("qualifiers exceed max_qualifier_bytes")
        if len(set(qualifiers)) != len(qualifiers):
            raise ValueError("qualifiers must be distinct")
        self._qualifiers = qualifiers
        self._cancellation = cancellation
        self._rows: tuple[tuple[Candidate, str], ...] = ()

    @property
    def qualifiers(self) -> tuple[str, ...]:
        return self._qualifiers

    def _operation_cancellation(
        self, cancellation: CancellationToken | None | _DefaultCancellation,
    ) -> CancellationToken | None:
        if cancellation is _DEFAULT_CANCELLATION:
            cancellation = self._cancellation
        _validate_cancellation(cancellation)
        _checkpoint(cancellation)
        return cancellation

    def rebuild(
        self,
        records: Iterable[Record],
        *,
        limits: RetrievalLimits,
        cancellation: CancellationToken | None | _DefaultCancellation = _DEFAULT_CANCELLATION,
    ) -> None:
        """Replace the derived lines atomically after a bounded full rebuild."""
        cancellation = self._operation_cancellation(cancellation)
        if not isinstance(limits, RetrievalLimits):
            raise TypeError("limits must be RetrievalLimits")
        originals = _snapshot(records, limits, cancellation)
        rows = []
        for identity in sorted(originals):
            _checkpoint(cancellation)
            record, digest = originals[identity]
            for start, end in _lines(record.text, cancellation):
                _checkpoint(cancellation)
                body = record.text[start:end].rstrip("\r\n")
                if all(next(_literal_starts(body, phrase, cancellation), None) is not None
                       for phrase in self._qualifiers):
                    rows.append((Candidate(record.source, start, end, digest, 1), body))
        replacement = tuple(rows)
        _checkpoint(cancellation)
        self._rows = replacement

    def search(
        self,
        query: RetrievalQuery,
        *,
        cancellation: CancellationToken | None | _DefaultCancellation = _DEFAULT_CANCELLATION,
    ) -> list[Candidate]:
        """Return at most the query candidate cap after all literal filters."""
        cancellation = self._operation_cancellation(cancellation)
        if not isinstance(query, RetrievalQuery):
            raise TypeError("query must be RetrievalQuery")
        _validate_phrase("query text", query.text)
        matches = []
        for row, body in self._rows:
            _checkpoint(cancellation)
            if len(matches) == query.limits.max_candidates:
                break
            if not _allowed(row.source, query):
                continue
            if next(_literal_starts(body, query.text, cancellation), None) is not None:
                matches.append(row)
        _checkpoint(cancellation)
        return matches


__all__ = ["QualifiedLineIndex"]
