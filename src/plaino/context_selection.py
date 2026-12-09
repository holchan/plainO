"""Select pinned source ranges from caller-supplied context records."""

from collections.abc import Iterable
from dataclasses import dataclass

from .context import Passage, Record, select


@dataclass(frozen=True, slots=True)
class RecordSelection:
    """A caller allowlist entry for one exact source revision and text range."""

    scope: str
    key: str
    revision: str
    start: int
    end: int

    def __post_init__(self) -> None:
        for name in ("scope", "key", "revision"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonempty string")
        for name in ("start", "end"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.end < self.start:
            raise ValueError("end must be at least start")


class MissingSourceError(LookupError):
    """No caller-supplied record has the requested scope and key."""


class StaleSourceError(LookupError):
    """The requested source exists, but not at the pinned revision."""


def select_records(
    records: Iterable[Record],
    selections: Iterable[RecordSelection],
) -> tuple[Passage, ...]:
    """Return explicitly allowlisted ranges in selection order.

    Each selection pins a scope, key, revision and half-open character range.
    Its explicit scope permits deliberate cross-scope evidence; no other record
    is selected. Selection order controls output order, independent of record
    iteration order. Repeated selections are preserved. Duplicate records with
    the same pinned identity are rejected as ambiguous. Nothing is read from the
    filesystem and record contents never affect selection or authority.
    """
    by_identity: dict[tuple[str, str, str], Record] = {}
    revisions_by_source: dict[tuple[str, str], set[str]] = {}
    for record in records:
        if not isinstance(record, Record):
            raise TypeError("records must contain Record values")
        source = record.source
        source_identity = (source.scope, source.key)
        identity = (*source_identity, source.revision)
        if identity in by_identity:
            raise ValueError("duplicate record identity makes source selection ambiguous")
        by_identity[identity] = record
        revisions_by_source.setdefault(source_identity, set()).add(source.revision)

    passages: list[Passage] = []
    for selection in selections:
        if not isinstance(selection, RecordSelection):
            raise TypeError("selections must contain RecordSelection values")
        source_identity = (selection.scope, selection.key)
        record = by_identity.get((*source_identity, selection.revision))
        if record is None:
            revisions = revisions_by_source.get(source_identity)
            if revisions is None:
                raise MissingSourceError("no caller-supplied record matches the requested scope and key")
            available = ", ".join(sorted(revisions))
            raise StaleSourceError(
                f"requested revision is unavailable; supplied revisions: {available}"
            )
        passages.append(select(record, start=selection.start, end=selection.end))
    return tuple(passages)
