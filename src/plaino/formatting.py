"""Bounded, stateless presentation of caller-owned event evidence.

These view inputs are not a provider protocol or a conversation history schema.
The caller owns adaptation, original evidence, access policy and registration.
"""

from bisect import bisect_left
from dataclasses import dataclass, field
from collections.abc import AsyncIterator, Iterable, Iterator
import inspect
import unicodedata

from .cancellation import CancellationRequested, CancellationToken


_LABELS = {
    "assistant": "Assistant",
    "user": "User words",
    "instruction": "Instructions",
    "tool": "Tool observation",
}
_BIDI_CONTROLS = frozenset("\u061c\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069")


def _has_surrogates(value: str) -> bool:
    return any("\ud800" <= char <= "\udfff" for char in value)


def _bounded_name(value: str, field: str) -> None:
    if not isinstance(value, str) or not value or len(value) > 512:
        raise ValueError(f"{field} must be a nonempty string of at most 512 characters")
    if _has_surrogates(value):
        raise ValueError(f"{field} must contain only Unicode scalar values")


@dataclass(frozen=True)
class SourceRef:
    """Opaque original event locator; sequence is local to its origin/source."""

    origin: str
    source: str
    turn: str | None = None
    sequence: int | None = None

    def __post_init__(self) -> None:
        _bounded_name(self.origin, "origin")
        _bounded_name(self.source, "source")
        if self.turn is not None:
            _bounded_name(self.turn, "turn")
        if self.sequence is not None and (
            type(self.sequence) is not int or self.sequence < 0
        ):
            raise ValueError("sequence must be a nonnegative integer or None")


@dataclass(frozen=True)
class FormatEvent:
    """A view input with an explicit role, completion fact and original reference.

    text is selected readable content. raw is optional original serialized text,
    including JSON when raw_format='json'; the formatter never parses it.
    Missing (None) and present-but-empty ('') are different.
    """

    reference: SourceRef
    kind: str
    text: str | None = None
    complete: bool = False
    raw: str | None = None
    raw_format: str = "text"

    def __post_init__(self) -> None:
        if not isinstance(self.reference, SourceRef):
            raise TypeError("reference must be a SourceRef")
        _bounded_name(self.kind, "kind")
        if type(self.complete) is not bool:
            raise TypeError("complete must be a bool")
        for field in ("text", "raw"):
            value = getattr(self, field)
            if value is not None and not isinstance(value, str):
                raise TypeError(f"{field} must be a string or None")
        if self.raw_format not in ("text", "json"):
            raise ValueError("raw_format must be 'text' or 'json'")


@dataclass(frozen=True)
class FormatLimits:
    """Character budgets count Python code points, not bytes or graphemes."""

    max_events: int = 1000
    max_chars: int = 100_000
    max_event_chars: int = 10_000

    def __post_init__(self) -> None:
        for field in ("max_events", "max_chars", "max_event_chars"):
            value = getattr(self, field)
            minimum = 1 if field == "max_events" else 0
            if type(value) is not int or value < minimum:
                raise ValueError(f"{field} must be an integer >= {minimum}")


@dataclass(frozen=True)
class EventMapping:
    """Map a supplied occurrence to a half-open output span or an omission.

    Spans include the generated label, exclude inter-event separators, and are
    whole-event derivations, not character-for-character source maps.
    """

    input_index: int
    reference: SourceRef
    kind: str
    complete: bool
    start: int
    end: int
    omission: str | None = None
    changes: tuple[str, ...] = ()


@dataclass(frozen=True)
class SourceRange:
    """Half-open character offsets in one caller-supplied text or raw field."""

    input_index: int
    reference: SourceRef
    field: str
    start: int
    end: int


@dataclass(frozen=True)
class FormattedOutput:
    text: str
    mappings: tuple[EventMapping, ...]
    input_exhausted: bool

    def source_range(self, start: int, end: int) -> SourceRange:
        """Resolve whole rendered units in one body; requires trace_ranges=True."""
        raise ValueError("source_range requires trace_ranges=True")


@dataclass(frozen=True)
class _BodyTrace:
    input_index: int
    field: str
    boundaries: tuple[int, ...]


@dataclass(frozen=True)
class _TracedOutput(FormattedOutput):
    _bodies: tuple[_BodyTrace, ...] = field(repr=False)

    def source_range(self, start: int, end: int) -> SourceRange:
        if type(start) is not int or type(end) is not int:
            raise TypeError("source_range offsets must be integers")
        if not 0 <= start < end <= len(self.text):
            raise ValueError("selection must be nonempty and within the output")
        index = bisect_left(self._bodies, end, key=lambda body: body.boundaries[-1])
        if index == len(self._bodies) or start < self._bodies[index].boundaries[0]:
            raise ValueError("selection must be inside one rendered body")
        body = self._bodies[index]
        first = bisect_left(body.boundaries, start)
        last = bisect_left(body.boundaries, end)
        if body.boundaries[first] != start or body.boundaries[last] != end:
            raise ValueError("selection splits a rendered character")
        mapping = self.mappings[body.input_index]
        return SourceRange(mapping.input_index, mapping.reference, body.field, first, last)


def _checkpoint(cancellation: CancellationToken | None) -> None:
    if cancellation is not None:
        cancellation.checkpoint()


def _characters(
    text: str, limit: int, cancellation: CancellationToken | None,
) -> Iterator[tuple[str, bool]]:
    # Index the original lazily: a tiny output budget must not copy a large
    # source prefix. Clamp to the string length before using arbitrary limits.
    for index in range(min(len(text), limit)):
        if index % 4096 == 0:
            _checkpoint(cancellation)
        char = text[index]
        unsafe = (
            char != "\n" and unicodedata.category(char) in ("Cc", "Cs")
        ) or char in _BIDI_CONTROLS
        if unsafe:
            yield f"\\u{ord(char):04x}", True
        else:
            yield char, False


def _asciidoc_text(text: str) -> str:
    # No caller punctuation/indentation can become an AsciiDoc directive, block,
    # attribute, link or passthrough. Only our own hard line breaks are markup.
    return "".join(
        char if char.isalnum() else " +\n" if char == "\n" else f"&#{ord(char)};"
        for char in text
    )


def _body(
    text: str, budget: int, limit: int, asciidoc: bool,
    cancellation: CancellationToken | None, boundaries: list[int] | None,
) -> tuple[str, tuple[str, ...]]:
    parts: list[str] = []
    changes: list[str] = []
    if asciidoc:
        changes.append("asciidoc_escaped")
    truncated = len(text) > limit
    for token, escaped in _characters(text, limit, cancellation):
        rendered = _asciidoc_text(token) if asciidoc else token
        if len(rendered) > budget:
            truncated = True
            break
        parts.append(rendered)
        if boundaries is not None:
            boundaries.append(boundaries[-1] + len(rendered))
        budget -= len(rendered)
        if escaped and "controls_escaped" not in changes:
            changes.append("controls_escaped")
    _checkpoint(cancellation)
    if truncated:
        changes.append("truncated")
    return "".join(parts), tuple(changes)


def format_events(
    events: Iterable[FormatEvent],
    *,
    view: str = "messages",
    kinds: frozenset[str] | None = None,
    limits: FormatLimits = FormatLimits(),
    manage_iterator: bool = False,
    cancellation: CancellationToken | None = None,
    trace_ranges: bool = False,
) -> FormattedOutput:
    """Select and format occurrences in supplied order without merging/deduping.

    messages/asciidoc select completed, supported roles with readable text.
    raw selects supplied raw text, including partial/unsupported events, with
    explicit flags. JSON stays unvalidated text, not an executable document.
    trace_ranges records emitted character boundaries for source_range lookups
    without retaining the original fields or reading the input again.

    At most max_events are pulled; input_exhausted is true only if StopIteration
    was observed. A false value means the remainder is unknown, even at an exact
    batch boundary. Iterator errors propagate; there are no hidden retries.

    By default the iterator is borrowed and remains resumable. manage_iterator
    transfers ownership of the acquired iterator for this call: its synchronous
    close, if present, runs before return or propagation of a formatting failure.
    Optional cancellation stops local reading/rendering without returning a prefix
    or recording stop on the caller-owned token. Blocking reader calls must return
    before a checkpoint can observe cancellation.
    """
    if cancellation is not None and not isinstance(cancellation, CancellationToken):
        raise TypeError("cancellation must be a CancellationToken or None")
    _checkpoint(cancellation)
    if type(manage_iterator) is not bool:
        raise TypeError("manage_iterator must be a bool")
    if type(trace_ranges) is not bool:
        raise TypeError("trace_ranges must be a bool")
    if view not in ("messages", "raw", "asciidoc"):
        raise ValueError("view must be 'messages', 'raw' or 'asciidoc'")
    if not isinstance(limits, FormatLimits):
        raise TypeError("limits must be FormatLimits")
    if kinds is not None and (
        not isinstance(kinds, frozenset)
        or len(kinds) > 32
        or any(
            not isinstance(kind, str) or not kind or len(kind) > 512 or _has_surrogates(kind)
            for kind in kinds
        )
    ):
        raise ValueError("kinds must be a frozenset of at most 32 nonempty kind names")

    _checkpoint(cancellation)
    iterator = iter(events)
    try:
        _checkpoint(cancellation)
        result = _format_iterator(
            iterator, view=view, kinds=kinds, limits=limits, cancellation=cancellation,
            trace_ranges=trace_ranges,
        )
    except BaseException as primary:
        if manage_iterator:
            try:
                _close_iterator(iterator)
            except BaseException as cleanup:
                raise primary from cleanup
            try:
                _checkpoint(cancellation)
            except CancellationRequested:
                # Observing a later request must not replace a caller's failure.
                pass
        raise
    if manage_iterator:
        try:
            _close_iterator(iterator)
        except BaseException as cleanup:
            try:
                _checkpoint(cancellation)
            except CancellationRequested as cancelled:
                raise cancelled from cleanup
            raise
    _checkpoint(cancellation)
    return result


def _close_iterator(iterator: Iterator[FormatEvent]) -> None:
    close = getattr(iterator, "close", None)
    if close is None:
        return
    result = close()
    if inspect.isawaitable(result) or isinstance(result, (Iterator, AsyncIterator)):
        # Discard fresh native deferred work without running its body. Arbitrary
        # awaitables/iterators (or already-started work) remain the host's concern.
        if inspect.iscoroutine(result) and inspect.getcoroutinestate(result) == inspect.CORO_CREATED:
            result.close()
        elif inspect.isgenerator(result) and inspect.getgeneratorstate(result) == inspect.GEN_CREATED:
            result.close()
        raise TypeError("iterator close must complete synchronously")


def _format_iterator(
    iterator: Iterator[FormatEvent],
    *,
    view: str,
    kinds: frozenset[str] | None,
    limits: FormatLimits,
    cancellation: CancellationToken | None,
    trace_ranges: bool,
) -> FormattedOutput:
    parts: list[str] = []
    mappings: list[EventMapping] = []
    traces: list[_BodyTrace] = []
    size = 0
    exhausted = False
    for index in range(limits.max_events):
        _checkpoint(cancellation)
        try:
            event = next(iterator)
        except StopIteration:
            exhausted = True
        _checkpoint(cancellation)
        if exhausted:
            break
        if not isinstance(event, FormatEvent):
            raise TypeError(f"event at input index {index} must be a FormatEvent")

        omission = None
        changes: tuple[str, ...] = ()
        content = event.raw if view == "raw" else event.text
        if kinds is not None and event.kind not in kinds:
            omission = "filtered"
        elif view != "raw" and event.kind not in _LABELS:
            omission = "unsupported_kind"
        elif view != "raw" and not event.complete:
            omission = "incomplete"
        elif content is None:
            omission = "missing_raw" if view == "raw" else "missing_text"

        start = end = size
        if omission is None:
            label = _LABELS.get(event.kind, "Unsupported event")
            if view == "raw":
                if event.kind not in _LABELS:
                    changes += ("unsupported_kind",)
                if not event.complete:
                    label += " [incomplete]"
                    changes += ("incomplete",)
                raw_label = "Raw text"
                if event.raw_format == "json":
                    raw_label = "Raw JSON (unvalidated)"
                    changes += ("json_unvalidated",)
                label = f"{raw_label} / {label}"
            header = f"== {label}\n\n" if view == "asciidoc" else f"{label}:\n"
            separator = "\n\n" if size else ""
            available = limits.max_chars - size - len(separator) - len(header)
            if available < 0:
                omission = "output_limit"
            else:
                start = size + len(separator)
                boundaries = [start + len(header)] if trace_ranges else None
                body, body_changes = _body(
                    content, available, limits.max_event_chars, view == "asciidoc", cancellation,
                    boundaries,
                )
                if boundaries is not None and body:
                    source_field = "raw" if view == "raw" else "text"
                    traces.append(_BodyTrace(index, source_field, tuple(boundaries)))
                changes += body_changes
                parts.extend((separator, header, body))
                size = end = start + len(header) + len(body)
        mappings.append(EventMapping(
            index, event.reference, event.kind, event.complete,
            start, end, omission, changes,
        ))
    if trace_ranges:
        return _TracedOutput("".join(parts), tuple(mappings), exhausted, tuple(traces))
    return FormattedOutput("".join(parts), tuple(mappings), exhausted)
