"""Literal same-line retrieval with explicit historical qualifiers."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from .cancellation import CancellationToken
from .context import Record
from .context_selection import _literal_source
from .retrieval import (
    Candidate, RetrievalLimits, RetrievalQuery, _DEFAULT_CANCELLATION, _DefaultCancellation,
    _bound, _checkpoint, _chunks, _close_iterator, _lines, _literal_starts, _snapshot, _text, _validate_cancellation,
)


class _LiteralRecords(Iterator[Record]):
    def __init__(
        self, records: Iterable[Record], max_records: int, cancellation: CancellationToken | None,
    ) -> None:
        self._records = records
        self._reader: Iterator[Record] | None = None
        self._cancellation = cancellation
        self._remaining = max_records

    def __next__(self) -> Record:
        if self._reader is None:
            self._reader = iter(self._records)
            _checkpoint(self._cancellation)
        record = next(self._reader)
        if not self._remaining or not isinstance(record, Record):
            return record
        self._remaining -= 1
        return Record(_literal_source(record.source), record.text)

    def close(self) -> None:
        if self._reader is not None:
            _close_iterator(self._reader, "original")


def _validate_phrase(name: str, value: str) -> None:
    if not value or value.isspace():
        raise ValueError(f"{name} must be nonblank")
    if "\r" in value or "\n" in value:
        raise ValueError(f"{name} must not contain physical line breaks")


@dataclass(frozen=True, slots=True)
class _Line:
    text: str
    boundaries: bytes | None = None

    @classmethod
    def folded(cls, body: str, cancellation: CancellationToken | None) -> "_Line":
        """Mark valid match endpoints only when casefold expands original scalars."""
        text = "".join(chunk.casefold() for chunk in _chunks(body, cancellation))
        if len(text) == len(body):
            return cls(text)
        boundaries = bytearray(len(text) + 1)
        offset = 0
        boundaries[offset] = 1
        for chunk in _chunks(body, cancellation):
            for character in chunk:
                offset += len(character.casefold())
                boundaries[offset] = 1
        return cls(text, bytes(boundaries))

    def contains(self, phrase: str, cancellation: CancellationToken | None) -> bool:
        for start in _literal_starts(self.text, phrase, cancellation):
            if self.boundaries is None or (self.boundaries[start] and self.boundaries[start + len(phrase)]):
                return True
        return False


class QualifiedLineIndex:
    """Offer physical lines containing every qualifier and a literal query.

    Qualifiers are configured explicitly and never inferred from a query.
    ``ignore_case=True`` casefolds all literals at whole-scalar boundaries. The
    index only offers claims; callers must pass them through ``retrieve`` to
    verify the original digest and admit context under its byte budget.
    """

    def __init__(
        self,
        qualifiers: tuple[str, ...],
        *,
        ignore_case: bool = False,
        max_qualifiers: int = 64,
        max_qualifier_bytes: int = 4096,
        cancellation: CancellationToken | None = None,
    ) -> None:
        _validate_cancellation(cancellation)
        _checkpoint(cancellation)
        if type(ignore_case) is not bool:
            raise TypeError("ignore_case must be a boolean")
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
        self._ignore_case = ignore_case
        self._cancellation = cancellation
        self._rows: tuple[tuple[Candidate, _Line], ...] = ()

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
        originals = _snapshot(_LiteralRecords(records, limits.max_records, cancellation), limits, cancellation)
        qualifiers = self._qualifiers
        if self._ignore_case:
            qualifiers = tuple(phrase.casefold() for phrase in qualifiers)
        rows = []
        for identity in sorted(originals):
            _checkpoint(cancellation)
            record, digest = originals[identity]
            for start, end in _lines(record.text, cancellation):
                _checkpoint(cancellation)
                body = record.text[start:end].rstrip("\r\n")
                line = _Line.folded(body, cancellation) if self._ignore_case else _Line(body)
                if all(line.contains(phrase, cancellation) for phrase in qualifiers):
                    rows.append((Candidate(record.source, start, end, digest, 1), line))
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
        scopes = tuple(map(str.__str__, query.allowed_scopes))
        roles = None if query.allowed_roles is None else tuple(map(str.__str__, query.allowed_roles))
        pins = tuple(_literal_source(pin) for pin in query.pins)
        phrase = query.text.casefold() if self._ignore_case else query.text
        matches = []
        for row, line in self._rows:
            _checkpoint(cancellation)
            if len(matches) == query.limits.max_candidates:
                break
            if (row.source.scope not in scopes
                    or (roles is not None and row.source.role not in roles)
                    or (query.revision_policy != "all" and row.source not in pins)):
                continue
            if line.contains(phrase, cancellation):
                matches.append(row)
        _checkpoint(cancellation)
        return matches


__all__ = ["QualifiedLineIndex"]
