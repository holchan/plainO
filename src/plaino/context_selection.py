"""Select pinned source ranges from caller-supplied context records."""

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
import inspect
import re
from typing import Self, TypeVar

from .cancellation import CancellationRequested, CancellationToken
from .context import Passage, Record, Source, select

_Entry = TypeVar("_Entry")
_CHUNK_CHARS = 4096


@contextmanager
def _acquired_iterator(values: Iterable[_Entry]) -> Iterator[Iterator[_Entry]]:
    iterator = iter(values)
    primary: BaseException | None = None
    try:
        yield iterator
    except BaseException as error:
        primary = error
        raise
    finally:
        try:
            close = getattr(iterator, "close", None)
            if close is not None:
                returned = close()
                if (inspect.isawaitable(returned) or inspect.isgenerator(returned)
                        or inspect.isasyncgen(returned)):
                    # Dispose only an unstarted native coroutine. Closing
                    # suspended work could execute caller-owned finalizers.
                    if (inspect.iscoroutine(returned)
                            and inspect.getcoroutinestate(returned) == inspect.CORO_CREATED):
                        returned.close()
                    raise TypeError("selection iterator cleanup must be synchronous") from None
        except BaseException as cleanup_error:
            if primary is not None:
                raise primary from cleanup_error
            raise


def _scalar_text(name: str, value: str) -> None:
    # Inspect code points directly so no encoding error retains private labels.
    if any("\ud800" <= char <= "\udfff" for char in value):
        raise ValueError(f"{name} must contain only Unicode scalar values") from None


def _validate_digest(value: str) -> None:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("expected_sha256 must be a lowercase SHA-256 digest") from None


@dataclass(frozen=True, slots=True)
class RecordSelection:
    """A caller allowlist entry for one exact source revision and text range."""

    scope: str
    key: str
    revision: str
    start: int
    end: int
    expected_sha256: str | None = None
    expected_role: str | None = field(default=None, kw_only=True)

    @classmethod
    def from_source(
        cls, source: Source, *, start: int, end: int, expected_sha256: str | None = None,
    ) -> Self:
        """Retain the complete source identity and an optional original body digest."""
        if not isinstance(source, Source):
            raise TypeError("source must be a Source")
        return cls(source.scope, source.key, source.revision, start, end,
                   expected_sha256=expected_sha256, expected_role=source.role)

    def __post_init__(self) -> None:
        for name in ("scope", "key", "revision", "expected_role"):
            value = getattr(self, name)
            if name == "expected_role" and value is None:
                continue
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonempty string")
            _scalar_text(name, value)
        for name in ("start", "end"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.end < self.start:
            raise ValueError("end must be at least start")
        if self.expected_sha256 is not None:
            _validate_digest(self.expected_sha256)


class MissingSourceError(LookupError):
    """No caller-supplied record has the requested scope and key."""


class StaleSourceError(LookupError):
    """The requested source exists but fails its revision, role or original digest pin."""


class QuoteNotFoundError(LookupError):
    """The verified target has no literal occurrence of the reviewed quote."""


class AmbiguousQuoteError(LookupError):
    """The verified target has more than one occurrence, possibly overlapping."""


def _verify_original(
    text: str, expected: str, cancellation: CancellationToken | None, *, max_source_bytes: int | None = None,
) -> int:
    digest = hashlib.sha256()
    size = 0
    for offset in range(0, len(text), _CHUNK_CHARS):
        if cancellation is not None:
            cancellation.checkpoint()
        try:
            chunk = text[offset:offset + _CHUNK_CHARS].encode("utf-8", errors="strict")
        except UnicodeEncodeError:
            raise ValueError("original text must be valid UTF-8") from None
        size += len(chunk)
        if max_source_bytes is not None and size > max_source_bytes:
            raise ValueError("originals exceed max_source_bytes")
        digest.update(chunk)
        if cancellation is not None:
            cancellation.checkpoint()
    if digest.hexdigest() != expected:
        raise StaleSourceError("requested original digest does not match") from None
    return size


def _literal_identity(source: Source | RecordSelection) -> tuple[str, str, str]:
    return str.__str__(source.scope), str.__str__(source.key), str.__str__(source.revision)


def _check_malformed_aliases(
    by_identity: dict[tuple[str, str, str], Record], requested: tuple[str, str, str],
) -> None:
    """Retain invalid-label diagnostics without using aliases to select records."""
    for identity, record in by_identity.items():
        differences = [index for index in range(3) if identity[index] != requested[index]]
        if len(differences) != 1:
            continue
        index, = differences
        name = ("scope", "key", "revision")[index]
        label = getattr(record.source, name)
        if type(label) is str or not re.search(r"[\ud800-\udfff]", identity[index]):
            continue
        try:
            confirmed = bool(label == requested[index])
        except CancellationRequested:
            raise
        except Exception:
            continue
        if confirmed:
            _scalar_text(f"source {name}", identity[index])


def select_records(
    records: Iterable[Record],
    selections: Iterable[RecordSelection],
    *,
    max_records: int = 1000,
    max_selections: int = 1000,
    max_selected_bytes: int = 1_000_000,
    cancellation: CancellationToken | None = None,
) -> tuple[Passage, ...]:
    """Return explicitly allowlisted ranges in selection order.

    Each selection pins a literal scope, key, revision and half-open character range.
    Its explicit scope permits deliberate cross-scope evidence; no other record
    is selected. Selection order controls output order, independent of record
    iteration order. Repeated selections are preserved. Duplicate records with
    the same pinned identity are rejected as ambiguous. Nothing is read from the
    filesystem. An optional expected_sha256 pin verifies the complete strict
    UTF-8 body without changing instruction authority or selected-byte charges.

    Limits count source entries, selection entries (including empty ranges),
    and aggregate strict UTF-8 passage bytes (including repeated ranges).
    Count source ranges before copying admitted passages. Encoding scratch stays
    within 64 KiB, excluding admitted substring storage.
    Pin labels and all retained source fields must be Unicode scalar text.
    Validate selected provenance before inspecting its body, even for empty ranges.
    Invalid limits fail before opening either input. Count overflow consumes
    only the first excess entry; any failure raises without a partial result.
    Each acquired iterator's optional synchronous close runs before continuing
    or returning. Source admission and release precede opening selections.
    A cleanup failure is raised, or chained as the original failure's cause.
    Optional cancellation is checked before acquiring inputs, around iterator
    pulls, between encoding chunks and before publication. It releases acquired
    iterators without returning a prefix or recording stop on the caller's token.
    """
    if cancellation is not None and not isinstance(cancellation, CancellationToken):
        raise TypeError("cancellation must be a CancellationToken or None")
    for name, value in (
        ("max_records", max_records),
        ("max_selections", max_selections),
        ("max_selected_bytes", max_selected_bytes),
    ):
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")

    if cancellation is not None:
        cancellation.checkpoint()
    by_identity: dict[tuple[str, str, str], Record] = {}
    revisions_by_source: dict[tuple[str, str], set[str]] = {}
    with _acquired_iterator(records) as record_iterator:
        count = 0
        while True:
            if cancellation is not None:
                cancellation.checkpoint()
            try:
                record = next(record_iterator)
            except StopIteration:
                if cancellation is not None:
                    cancellation.checkpoint()
                break
            if cancellation is not None:
                cancellation.checkpoint()
            if count >= max_records:
                raise ValueError("source scan exceeds max_records; supply fewer records")
            count += 1
            if not isinstance(record, Record):
                raise TypeError("records must contain Record values")
            identity = _literal_identity(record.source)
            if identity in by_identity:
                raise ValueError("duplicate record identity makes source selection ambiguous")
            by_identity[identity] = record
            revisions_by_source.setdefault(identity[:2], set()).add(identity[2])

    passages: list[Passage] = []
    selected_bytes = 0
    if cancellation is not None:
        cancellation.checkpoint()
    with _acquired_iterator(selections) as selection_iterator:
        count = 0
        while True:
            if cancellation is not None:
                cancellation.checkpoint()
            try:
                selection = next(selection_iterator)
            except StopIteration:
                if cancellation is not None:
                    cancellation.checkpoint()
                break
            if cancellation is not None:
                cancellation.checkpoint()
            if count >= max_selections:
                raise ValueError("selection exceeds max_selections; select fewer passages")
            count += 1
            if not isinstance(selection, RecordSelection):
                raise TypeError("selections must contain RecordSelection values")
            identity = _literal_identity(selection)
            record = by_identity.get(identity)
            if record is None:
                _check_malformed_aliases(by_identity, identity)
                revisions = revisions_by_source.get(identity[:2])
                if revisions is None:
                    raise MissingSourceError("no caller-supplied record matches the requested scope and key")
                raise StaleSourceError("requested pinned revision is unavailable")
            for name in ("scope", "key", "revision", "role"):
                _scalar_text(f"source {name}", getattr(record.source, name))
            if (selection.expected_role is not None
                    and str.__eq__(record.source.role, selection.expected_role) is not True):
                raise StaleSourceError("requested source role does not match") from None
            # Every valid UTF-8 character needs at least one byte. Reject obvious
            # overflow before range validation or encoding allocates bytes.
            remaining = max_selected_bytes - selected_bytes
            if selection.end - selection.start > remaining:
                raise ValueError("selection exceeds max_selected_bytes; select less text")
            if not 0 <= selection.start <= selection.end <= len(record.text):
                raise ValueError("selection must satisfy 0 <= start <= end <= text length")
            if selection.expected_sha256 is not None:
                _verify_original(record.text, selection.expected_sha256, cancellation)
            try:
                # Each 4096-character slice and its strict encoding need at most
                # 16 KiB of payload apiece, keeping counting scratch below 64 KiB.
                # Finish admission even after byte overflow: an invalid tail must
                # retain precedence over the byte-limit diagnostic.
                for offset in range(selection.start, selection.end, _CHUNK_CHARS):
                    if cancellation is not None:
                        cancellation.checkpoint()
                    chunk_end = min(offset + _CHUNK_CHARS, selection.end)
                    selected_bytes += len(record.text[offset:chunk_end].encode("utf-8", errors="strict"))
                    if cancellation is not None:
                        cancellation.checkpoint()
            except UnicodeEncodeError:
                # The encoding exception retains selected text in its repr.
                raise ValueError("selected text must be valid UTF-8") from None
            if selected_bytes > max_selected_bytes:
                raise ValueError("selection exceeds max_selected_bytes; select less text")
            passages.append(select(record, start=selection.start, end=selection.end))
    result = tuple(passages)
    if cancellation is not None:
        cancellation.checkpoint()
    return result


def _literal_source(source: Source) -> Source:
    identity = Source(*(str.__str__(getattr(source, name)) for name in ("scope", "key", "revision", "role")))
    for name in ("scope", "key", "revision", "role"):
        _scalar_text(f"source {name}", getattr(identity, name))
    return identity


def locate_quote_in_revision(
    quote: Passage,
    original: Record,
    target: Record,
    *,
    original_sha256: str,
    target_sha256: str,
    max_source_bytes: int,
    max_selected_bytes: int,
) -> Passage:
    """Find one literal occurrence in another explicitly pinned revision.

    Charge both complete UTF-8 bodies together and the quote once. A unique
    occurrence is evidence for review, not a claim of equivalent meaning.
    """
    if not isinstance(quote, Passage):
        raise TypeError("quote must be a Passage")
    if not isinstance(original, Record) or not isinstance(target, Record):
        raise TypeError("original and target must be Records")
    original = Record(_literal_source(original.source), str.__str__(original.text))
    target = Record(_literal_source(target.source), str.__str__(target.text))
    quote_source = _literal_source(quote.source)
    quote_text = str.__str__(quote.text)
    if not quote_text:
        raise ValueError("quote must be nonempty")
    if quote_source != original.source:
        raise StaleSourceError("quote source does not match the original")
    source = original.source
    destination = target.source
    if (source.scope, source.key, source.role) != (destination.scope, destination.key, destination.role):
        raise ValueError("target must have the same scope, key and role")
    if source.revision == destination.revision:
        raise ValueError("target must be a different revision")
    _validate_digest(original_sha256)
    _validate_digest(target_sha256)
    if type(max_source_bytes) is not int or max_source_bytes < 0:
        raise ValueError("max_source_bytes must be a nonnegative integer")
    if len(original.text) + len(target.text) > max_source_bytes:
        raise ValueError("originals exceed max_source_bytes")

    pin = RecordSelection(source.scope, source.key, source.revision, quote.start, quote.end)
    reviewed, = select_records((original,), (pin,), max_selected_bytes=max_selected_bytes)
    if reviewed.text != quote_text:
        raise StaleSourceError("quote does not match the retained range")
    used = _verify_original(original.text, str.__str__(original_sha256), None, max_source_bytes=max_source_bytes)
    _verify_original(target.text, str.__str__(target_sha256), None, max_source_bytes=max_source_bytes - used)

    start = target.text.find(reviewed.text)
    if start < 0:
        raise QuoteNotFoundError("quote is absent from the target revision")
    if target.text.find(reviewed.text, start + 1) >= 0:
        raise AmbiguousQuoteError("quote occurs more than once in the target revision")
    return select(target, start=start, end=start + len(reviewed.text))
