"""Explicit passage selection and bounded, provider-independent context assembly."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
import inspect
from typing import Literal

from .cancellation import CancellationRequested, CancellationToken

_Kind = Literal["instruction", "evidence", "message"]


def _bound(name: str, value: int) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


def _checkpoint(cancellation: CancellationToken | None) -> None:
    if cancellation is not None:
        cancellation.checkpoint()


def _scalar_text(name: str, value: str, cancellation: CancellationToken | None) -> None:
    # Scan directly so diagnostics never chain an encoding error carrying labels.
    for start in range(0, len(value), 4096):
        _checkpoint(cancellation)
        if any("\ud800" <= char <= "\udfff" for char in value[start:start + 4096]):
            raise ValueError(f"{name} must contain only Unicode scalar values")
        _checkpoint(cancellation)


def _utf8_size(text: str, cancellation: CancellationToken | None) -> int:
    # A 4096-character slice and its encoding each need at most 16 KiB of
    # payload, keeping live accounting scratch below 64 KiB with overhead.
    total = 0
    for start in range(0, len(text), 4096):
        _checkpoint(cancellation)
        try:
            total += len(text[start:start + 4096].encode("utf-8", errors="strict"))
        except UnicodeEncodeError as error:
            # Match whole-body encoding, including a surrogate run that crosses
            # a chunk boundary. Retain the original body and absolute offsets.
            end = start + error.end
            while end < len(text) and "\ud800" <= text[end] <= "\udfff":
                _checkpoint(cancellation)
                chunk_end = min(end + 4096, len(text))
                while end < chunk_end and "\ud800" <= text[end] <= "\udfff":
                    end += 1
            _checkpoint(cancellation)
            raise UnicodeEncodeError(
                error.encoding, text, start + error.start, end, error.reason,
            ) from None
        _checkpoint(cancellation)
    return total


@dataclass(frozen=True, slots=True)
class Source:
    """Caller-supplied identity of an original revision, including its origin role."""

    scope: str
    key: str
    revision: str
    role: str

    def __post_init__(self) -> None:
        for name in ("scope", "key", "revision", "role"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonempty string")


@dataclass(frozen=True, slots=True)
class Record:
    """Original evidence supplied by the caller; never read from a path implicitly."""

    source: Source
    text: str

    def __post_init__(self) -> None:
        if not isinstance(self.source, Source):
            raise TypeError("record source must be a Source")
        if not isinstance(self.text, str):
            raise TypeError("record text must be a string")


@dataclass(frozen=True, slots=True)
class Passage:
    """Selected text with half-open Python character offsets in its original source."""

    source: Source
    start: int
    end: int
    text: str

    def __post_init__(self) -> None:
        if not isinstance(self.source, Source):
            raise TypeError("passage source must be a Source")
        _bound("start", self.start)
        _bound("end", self.end)
        if self.end < self.start:
            raise ValueError("end must be at least start")
        if not isinstance(self.text, str):
            raise TypeError("passage text must be a string")
        if len(self.text) != self.end - self.start:
            raise ValueError("passage text length must match its offsets")


@dataclass(frozen=True, slots=True)
class ContextItem:
    """One derived context item; kind does not map to a provider message role."""

    kind: _Kind
    passage: Passage


def select(record: Record, *, start: int, end: int) -> Passage:
    """Copy exactly the requested passage, without clamping invalid offsets."""
    if not isinstance(record, Record):
        raise TypeError("selection requires a Record")
    _bound("start", start)
    _bound("end", end)
    if not start <= end <= len(record.text):
        raise ValueError("selection must satisfy 0 <= start <= end <= text length")
    return Passage(record.source, start, end, record.text[start:end])


def _close_reader(reader: Iterator[Passage]) -> None:
    close = getattr(reader, "close", None)
    if close is None:
        return
    returned = close()
    if (inspect.isawaitable(returned) or inspect.isgenerator(returned)
            or inspect.isasyncgen(returned)):
        # Fresh native objects can be disposed without running deferred bodies.
        # Suspended work and other deferred objects remain caller-owned.
        if ((inspect.iscoroutine(returned)
             and inspect.getcoroutinestate(returned) == inspect.CORO_CREATED)
                or (inspect.isgenerator(returned)
                    and inspect.getgeneratorstate(returned) == inspect.GEN_CREATED)):
            returned.close()
        raise TypeError("context iterator cleanup must be synchronous") from None


def assemble(
    scope: str,
    *,
    instructions: Iterable[Passage] = (),
    selected: Iterable[Passage] = (),
    messages: Iterable[Passage] = (),
    max_items: int,
    max_bytes: int,
    cancellation: CancellationToken | None = None,
) -> tuple[ContextItem, ...]:
    """Assemble current instructions, selected evidence, then local messages.

    Order within each input is preserved. Only explicitly selected evidence can
    cross scopes. Every supplied passage is required: excess size raises instead
    of dropping or truncating content. Limits count items and UTF-8 text bytes,
    excluding metadata and any later provider framing. Scope and retained source
    fields must contain only Unicode scalar values; originals remain caller-owned.
    Each acquired iterator's optional synchronous close runs before proceeding,
    including on rejection. Cleanup failure prevents successful assembly.
    Optional cancellation checkpoints release acquired readers and raise without
    returning a prefix or recording stop on the caller-owned token.
    """
    if cancellation is not None and not isinstance(cancellation, CancellationToken):
        raise TypeError("cancellation must be a CancellationToken or None")
    _checkpoint(cancellation)
    if not isinstance(scope, str) or not scope.strip():
        raise ValueError("scope must be a nonempty string")
    _scalar_text("scope", scope, cancellation)
    _bound("max_items", max_items)
    _bound("max_bytes", max_bytes)
    items: list[ContextItem] = []
    text_bytes = 0
    groups: tuple[tuple[_Kind, Iterable[Passage]], ...] = (
        ("instruction", instructions), ("evidence", selected), ("message", messages),
    )
    for kind, passages in groups:
        _checkpoint(cancellation)
        reader = iter(passages)
        try:
            _checkpoint(cancellation)
            while True:
                _checkpoint(cancellation)
                try:
                    passage = next(reader)
                except StopIteration:
                    _checkpoint(cancellation)
                    break
                _checkpoint(cancellation)
                if len(items) >= max_items:
                    raise ValueError("context exceeds max_items; select fewer passages")
                if not isinstance(passage, Passage):
                    raise TypeError("context inputs must contain Passage values")
                for name in ("scope", "key", "revision", "role"):
                    _scalar_text(f"source {name}", getattr(passage.source, name), cancellation)
                _checkpoint(cancellation)
                if kind != "evidence" and passage.source.scope != scope:
                    raise ValueError(f"{kind} scope must match the context scope")
                # Reject obvious overflow before inspecting body Unicode. Otherwise
                # validate the entire body even when a prefix exceeds the allowance.
                remaining = max_bytes - text_bytes
                if len(passage.text) > remaining:
                    raise ValueError("context exceeds max_bytes; select less text")
                text_bytes += _utf8_size(passage.text, cancellation)
                if text_bytes > max_bytes:
                    raise ValueError("context exceeds max_bytes; select less text")
                items.append(ContextItem(kind, passage))
        except BaseException as primary:
            try:
                _close_reader(reader)
            except BaseException as cleanup_error:
                raise primary from cleanup_error
            raise
        else:
            try:
                _close_reader(reader)
            except BaseException as cleanup_error:
                try:
                    _checkpoint(cancellation)
                except CancellationRequested as cancelled:
                    raise cancelled from cleanup_error
                raise
            _checkpoint(cancellation)
    result = tuple(items)
    _checkpoint(cancellation)
    return result
