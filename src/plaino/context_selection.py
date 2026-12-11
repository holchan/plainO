"""Select pinned source ranges from caller-supplied context records."""

from collections.abc import Iterable
from dataclasses import dataclass

from .context import Passage, Record, select


def _scalar_text(name: str, value: str) -> None:
    # Inspect code points directly so no encoding error retains private labels.
    if any("\ud800" <= char <= "\udfff" for char in value):
        raise ValueError(f"{name} must contain only Unicode scalar values") from None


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
            _scalar_text(name, value)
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
    *,
    max_records: int = 1000,
    max_selections: int = 1000,
    max_selected_bytes: int = 1_000_000,
) -> tuple[Passage, ...]:
    """Return explicitly allowlisted ranges in selection order.

    Each selection pins a scope, key, revision and half-open character range.
    Its explicit scope permits deliberate cross-scope evidence; no other record
    is selected. Selection order controls output order, independent of record
    iteration order. Repeated selections are preserved. Duplicate records with
    the same pinned identity are rejected as ambiguous. Nothing is read from the
    filesystem and record contents never affect selection or authority.

    Limits count source entries, selection entries (including empty ranges),
    and aggregate strict UTF-8 passage bytes (including repeated ranges).
    Count source ranges before copying admitted passages. Encoding scratch stays
    within 64 KiB, excluding admitted substring storage.
    Pin labels and all retained source fields must be Unicode scalar text.
    Validate selected provenance before inspecting its body, even for empty ranges.
    Invalid limits fail before opening either input. Count overflow consumes
    only the first excess entry; any failure raises without a partial result.
    """
    for name, value in (
        ("max_records", max_records),
        ("max_selections", max_selections),
        ("max_selected_bytes", max_selected_bytes),
    ):
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")

    by_identity: dict[tuple[str, str, str], Record] = {}
    revisions_by_source: dict[tuple[str, str], set[str]] = {}
    for index, record in enumerate(records):
        if index >= max_records:
            raise ValueError("source scan exceeds max_records; supply fewer records")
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
    selected_bytes = 0
    for index, selection in enumerate(selections):
        if index >= max_selections:
            raise ValueError("selection exceeds max_selections; select fewer passages")
        if not isinstance(selection, RecordSelection):
            raise TypeError("selections must contain RecordSelection values")
        source_identity = (selection.scope, selection.key)
        record = by_identity.get((*source_identity, selection.revision))
        if record is None:
            revisions = revisions_by_source.get(source_identity)
            if revisions is None:
                raise MissingSourceError("no caller-supplied record matches the requested scope and key")
            raise StaleSourceError("requested pinned revision is unavailable")
        for name in ("scope", "key", "revision", "role"):
            _scalar_text(f"source {name}", getattr(record.source, name))
        # Every valid UTF-8 character needs at least one byte. Reject obvious
        # overflow before range validation or encoding allocates bytes.
        remaining = max_selected_bytes - selected_bytes
        if selection.end - selection.start > remaining:
            raise ValueError("selection exceeds max_selected_bytes; select less text")
        if not 0 <= selection.start <= selection.end <= len(record.text):
            raise ValueError("selection must satisfy 0 <= start <= end <= text length")
        try:
            # Each 4096-character slice and its strict encoding need at most
            # 16 KiB of payload apiece, keeping counting scratch below 64 KiB.
            # Finish admission even after byte overflow: an invalid tail must
            # retain precedence over the byte-limit diagnostic.
            for offset in range(selection.start, selection.end, 4096):
                chunk_end = min(offset + 4096, selection.end)
                selected_bytes += len(record.text[offset:chunk_end].encode("utf-8", errors="strict"))
        except UnicodeEncodeError:
            # The encoding exception retains selected text in its repr.
            raise ValueError("selected text must be valid UTF-8") from None
        if selected_bytes > max_selected_bytes:
            raise ValueError("selection exceeds max_selected_bytes; select less text")
        passages.append(select(record, start=selection.start, end=selection.end))
    return tuple(passages)
