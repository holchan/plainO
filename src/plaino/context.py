"""Explicit passage selection and bounded, provider-independent context assembly."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
import hashlib
import inspect
import re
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


def _window_bounds(text: str, anchor: Passage, before: int, after: int) -> tuple[int, int]:
    start = anchor.start
    while start:
        previous = text[start - 1]
        if previous == "\n" or (previous == "\r" and text[start] != "\n"):
            if not before:
                break
            before -= 1
        start -= 1

    for ending in re.compile(r"\r\n?|\n").finditer(text, anchor.end - 1):
        if not after:
            return start, ending.end()
        after -= 1
    return start, len(text)


def select_line_window(
    record: Record, anchor: Passage, *, expected_sha256: str, before: int, after: int, max_bytes: int,
) -> Passage:
    """Quote all physical lines touched by a pinned hit and its available neighbors.

    The digest covers the entire strict UTF-8 original. The byte allowance covers
    only the resulting contiguous passage, including its original terminators.
    """
    if not isinstance(record, Record) or not isinstance(anchor, Passage):
        raise TypeError("line selection requires a Record and a Passage")
    _bound("before", before)
    _bound("after", after)
    _bound("max_bytes", max_bytes)
    if not isinstance(expected_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
        raise ValueError("expected_sha256 must be a lowercase SHA-256 digest")
    text = record.text
    if (anchor.source != record.source or not 0 <= anchor.start < anchor.end <= len(text)
            or not text.startswith(anchor.text, anchor.start, anchor.end)):
        raise ValueError("anchor must match a nonempty passage of the supplied record")

    start, end = _window_bounds(text, anchor, before, after)
    digest = hashlib.sha256()

    def account(left: int, right: int) -> int:
        size = 0
        for offset in range(left, right, 4096):
            chunk = text[offset:min(offset + 4096, right)].encode("utf-8")
            digest.update(chunk)
            size += len(chunk)
        return size

    account(0, start)
    selected_bytes = account(start, end)
    account(end, len(text))
    if digest.hexdigest() != expected_sha256:
        raise ValueError("original does not match expected_sha256")
    if selected_bytes > max_bytes:
        raise ValueError("line window exceeds max_bytes")
    return select(record, start=start, end=end)


def combine_overlapping_passages(
    passages: tuple[Passage, ...], *, max_inputs: int, max_input_bytes: int,
    max_result_bytes: int,
) -> tuple[Passage, ...]:
    """Join agreeing strict overlaps per source, ordered by first contribution.

    Count every input, including empty selections. Charge strict UTF-8 text
    bytes separately before and after combining, without consulting originals.
    """
    if not isinstance(passages, tuple):
        raise TypeError("passages must be a tuple")
    _bound("max_inputs", max_inputs)
    _bound("max_input_bytes", max_input_bytes)
    _bound("max_result_bytes", max_result_bytes)
    if tuple.__len__(passages) > max_inputs:
        raise ValueError("passages exceed max_inputs")

    groups: dict[tuple[str, ...], list[tuple[int, Passage]]] = {}
    results: list[tuple[int, Passage]] = []
    input_bytes = 0
    for index, passage in enumerate(tuple.__iter__(passages)):
        if not isinstance(passage, Passage):
            raise TypeError("passages must contain Passage values")
        if len(passage.text) > max_input_bytes - input_bytes:
            raise ValueError("passages exceed max_input_bytes")
        input_bytes += _utf8_size(passage.text, None)
        if input_bytes > max_input_bytes:
            raise ValueError("passages exceed max_input_bytes")
        if passage.start == passage.end:
            results.append((index, passage))
        else:
            source = passage.source
            identity = tuple(str.__str__(getattr(source, name))
                             for name in ("scope", "key", "revision", "role"))
            groups.setdefault(identity, []).append((index, passage))

    result_bytes = 0
    for entries in groups.values():
        entries.sort(key=lambda entry: entry[1].start)
        cursor = 0
        while cursor < len(entries):
            first_index, first = entries[cursor]
            cursor += 1
            rightmost = first
            pieces = [first.text]
            first_bytes = _utf8_size(first.text, None)
            if first_bytes > max_result_bytes - result_bytes:
                raise ValueError("combined passages exceed max_result_bytes")
            result_bytes += first_bytes
            while cursor < len(entries) and entries[cursor][1].start < rightmost.end:
                index, passage = entries[cursor]
                cursor += 1
                first_index = min(first_index, index)
                offset = passage.start - rightmost.start
                shared = min(rightmost.end, passage.end) - passage.start
                if rightmost.text[offset:offset + shared] != passage.text[:shared]:
                    raise ValueError("overlapping passages disagree")
                if passage.end > rightmost.end:
                    suffix = passage.text[shared:]
                    suffix_bytes = _utf8_size(suffix, None)
                    if suffix_bytes > max_result_bytes - result_bytes:
                        raise ValueError("combined passages exceed max_result_bytes")
                    result_bytes += suffix_bytes
                    pieces.append(suffix)
                    rightmost = passage
            combined = Passage(first.source, first.start, rightmost.end, "".join(pieces))
            results.append((first_index, combined))

    results.sort(key=lambda entry: entry[0])
    return tuple(passage for _, passage in results)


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
