"""Bounded evidence retrieval with replaceable, non-authoritative indexes."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
import hashlib
import heapq
import inspect
import math
import re
from typing import Literal, Protocol

from .cancellation import CancellationToken
from .context import Passage, Record, Source, select
from .context_selection import MissingSourceError, StaleSourceError


def _bound(name: str, value: int) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


class _DefaultCancellation:
    """Distinguish an omitted override from an explicitly uncancelled operation."""


_DEFAULT_CANCELLATION = _DefaultCancellation()


def _validate_cancellation(cancellation: CancellationToken | None) -> None:
    if cancellation is not None and not isinstance(cancellation, CancellationToken):
        raise TypeError("cancellation must be None or CancellationToken")


def _checkpoint(cancellation: CancellationToken | None) -> None:
    if cancellation is not None:
        cancellation.checkpoint()


def _chunks(text: str, cancellation: CancellationToken | None, *,
            start: int = 0, end: int | None = None) -> Iterator[str]:
    end = len(text) if end is None else end
    for offset in range(start, end, 4096):
        _checkpoint(cancellation)
        yield text[offset:min(offset + 4096, end)]
    _checkpoint(cancellation)


def _text(value: str, cancellation: CancellationToken | None = None) -> None:
    if not isinstance(value, str):
        raise TypeError("retrieval text fields must be strings")
    for chunk in _chunks(value, cancellation):
        if any("\ud800" <= char <= "\udfff" for char in chunk):
            raise ValueError("retrieval text must contain only Unicode scalar values")


def _source(source: Source, cancellation: CancellationToken | None = None) -> None:
    if not isinstance(source, Source):
        raise TypeError("source must be a Source")
    for value in (source.scope, source.key, source.revision, source.role):
        _text(value, cancellation)


def _identity(source: Source) -> tuple[str, str, str]:
    return source.scope, source.key, source.revision


def _terms(text: str, cancellation: CancellationToken | None = None) -> frozenset[str]:
    words = set()
    pending = []
    for chunk in _chunks(text, cancellation):
        end = 0
        for match in re.finditer(r"[^\W_]+", chunk):
            _checkpoint(cancellation)
            if pending and match.start() != 0:
                words.add("".join(pending))
                pending = []
            pending.append(match.group().casefold())
            end = match.end()
            if end != len(chunk):
                words.add("".join(pending))
                pending = []
        if pending and end != len(chunk):
            words.add("".join(pending))
            pending = []
    if pending:
        words.add("".join(pending))
    _checkpoint(cancellation)
    return frozenset(words)


def _paragraphs(text: str, cancellation: CancellationToken | None = None) -> Iterator[tuple[int, int]]:
    # Recognize \r?\n[ \t]*\r?\n incrementally, including separators whose
    # whitespace spans chunks. No full-record regex or strip pass is required.
    start = 0
    offset = 0
    separator = None
    pending_cr = False
    previous = ""
    content = False
    for chunk in _chunks(text, cancellation):
        for char in chunk:
            if separator is not None:
                if char == "\n":
                    if content:
                        _checkpoint(cancellation)
                        yield start, separator
                    start = offset + 1
                    content = False
                    separator = None
                    pending_cr = False
                    previous = char
                    offset += 1
                    continue
                if (char in " \t" or char == "\r") and not pending_cr:
                    pending_cr = char == "\r"
                else:
                    separator = None
                    pending_cr = False
            elif char == "\n":
                separator = offset - 1 if previous == "\r" else offset
            if not char.isspace():
                content = True
            previous = char
            offset += 1
    if content:
        yield start, len(text)


def _lines(text: str, cancellation: CancellationToken | None) -> Iterator[tuple[int, int]]:
    start = offset = 0
    for chunk in _chunks(text, cancellation):
        for terminator in re.finditer(r"[\r\n]", chunk):
            end = offset + terminator.end()
            if terminator[0] == "\r" and text.startswith("\n", end):
                continue
            yield start, end
            start = end
        offset += len(chunk)
    if start < len(text):
        yield start, len(text)


@dataclass(frozen=True, slots=True)
class RetrievalLimits:
    """Finite scan, candidate, output and UTF-8 text/metadata allowances."""

    max_records: int
    max_archive_bytes: int
    max_candidates: int
    max_results: int
    max_context_bytes: int
    max_query_bytes: int = 4096

    def __post_init__(self) -> None:
        for name in self.__slots__:
            _bound(name, getattr(self, name))


@dataclass(frozen=True, slots=True)
class RetrievalQuery:
    """Explicit scope, revision and optional original role selection.

    ``all`` admits historical revisions. ``pinned`` admits only the exact pins.
    ``current`` admits only caller-declared heads, one per (scope, key).
    ``allowed_roles`` matches exact source labels. None allows every role.
    Neither revision ordering nor current instruction authority is inferred.
    """

    text: str
    allowed_scopes: tuple[str, ...]
    revision_policy: Literal["all", "pinned", "current"]
    limits: RetrievalLimits
    pins: tuple[Source, ...] = ()
    allowed_roles: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.limits, RetrievalLimits):
            raise TypeError("limits must be RetrievalLimits")
        if type(self.allowed_scopes) is not tuple or type(self.pins) is not tuple:
            raise TypeError("allowed_scopes and pins must be tuples")
        if self.allowed_roles is not None and type(self.allowed_roles) is not tuple:
            raise TypeError("allowed_roles must be a tuple or None")
        if self.revision_policy not in ("all", "pinned", "current"):
            raise ValueError("unknown revision policy")
        if self.revision_policy == "all" and self.pins:
            raise ValueError("all policy cannot contain pins")
        roles = self.allowed_roles or ()
        values = [self.text, *self.allowed_scopes, *roles]
        for pin in self.pins:
            _source(pin)
            if pin.scope not in self.allowed_scopes:
                raise ValueError("pin scope is not allowed")
            values.extend((pin.scope, pin.key, pin.revision, pin.role))
        size = 0
        for value in values:
            if not isinstance(value, str):
                raise TypeError("query fields must be strings")
            if len(value) > self.limits.max_query_bytes - size:
                raise ValueError("query exceeds max_query_bytes")
            _text(value)
            size += len(value.encode("utf-8"))
            if size > self.limits.max_query_bytes:
                raise ValueError("query exceeds max_query_bytes")
        if any(not scope.strip() for scope in self.allowed_scopes):
            raise ValueError("allowed scopes must be nonempty strings")
        if len(set(self.allowed_scopes)) != len(self.allowed_scopes):
            raise ValueError("duplicate allowed scope")
        if any(not role.strip() for role in roles):
            raise ValueError("allowed roles must be nonempty strings")
        if len(set(roles)) != len(roles):
            raise ValueError("duplicate allowed role")
        identities = [_identity(pin) for pin in self.pins]
        if len(set(identities)) != len(identities):
            raise ValueError("duplicate revision pin")
        if self.revision_policy == "current":
            keys = [(pin.scope, pin.key) for pin in self.pins]
            if len(set(keys)) != len(keys):
                raise ValueError("current policy requires one head per source")


@dataclass(frozen=True, slots=True)
class Candidate:
    """Index claim, with a SHA-256 of the complete original UTF-8 text.

    Score is provider-specific, finite and nonnegative; higher ranks first.
    It is not a probability or an assertion of semantic relevance.
    """

    source: Source
    start: int
    end: int
    sha256: str
    score: float

    def __post_init__(self) -> None:
        _source(self.source)
        _bound("start", self.start)
        _bound("end", self.end)
        if self.end <= self.start:
            raise ValueError("candidate range must be nonempty")
        if not isinstance(self.sha256, str) or re.fullmatch(r"[0-9a-f]{64}", self.sha256) is None:
            raise ValueError("candidate requires a lowercase SHA-256 digest")
        try:
            valid_score = type(self.score) in (int, float) and math.isfinite(self.score) and self.score >= 0
        except OverflowError:
            valid_score = False
        if not valid_score:
            raise ValueError("candidate score must be finite and nonnegative")


def _rank(candidate: Candidate) -> tuple:
    source = candidate.source
    return (-candidate.score, source.scope, source.key, source.revision,
            source.role, candidate.start, candidate.end)


class RetrievalProvider(Protocol):
    """A derived index. Rebuild explicitly; offer ranked claims, never originals.

    Search may offer a ranked prefix of at least the candidate budget. Ending
    below that budget must mean exhaustion. Providers own their computation/I/O
    limits and failures; the consumer stops and closes at its candidate budget.
    """

    def rebuild(self, records: Iterable[Record], *, limits: RetrievalLimits) -> None: ...

    def search(self, query: RetrievalQuery) -> Iterable[Candidate]: ...


def _snapshot(
    records: Iterable[Record], limits: RetrievalLimits,
    cancellation: CancellationToken | None = None,
) -> dict[tuple[str, str, str], tuple[Record, str]]:
    originals = {}
    size = 0
    _checkpoint(cancellation)
    iterator = iter(records)
    primary = None
    try:
        while True:
            _checkpoint(cancellation)
            try:
                record = next(iterator)
            except StopIteration:
                break
            _checkpoint(cancellation)
            if len(originals) >= limits.max_records:
                raise ValueError("archive exceeds max_records")
            if not isinstance(record, Record):
                raise TypeError("archive must contain Record values")
            _source(record.source, cancellation)
            identity = _identity(record.source)
            if identity in originals:
                raise ValueError("duplicate archive revision identity")
            digest = hashlib.sha256()
            source = record.source
            for field in (source.scope, source.key, source.revision, source.role, record.text):
                if len(field) > limits.max_archive_bytes - size:
                    raise ValueError("archive exceeds max_archive_bytes")
                _text(field, cancellation)
                for chunk in _chunks(field, cancellation):
                    encoded = chunk.encode("utf-8")
                    size += len(encoded)
                    if size > limits.max_archive_bytes:
                        raise ValueError("archive exceeds max_archive_bytes")
            for chunk in _chunks(record.text, cancellation):
                digest.update(chunk.encode("utf-8"))
            originals[identity] = record, digest.hexdigest()
        _checkpoint(cancellation)
    except BaseException as error:
        primary = error
        raise
    finally:
        try:
            _close_iterator(iterator, "original")
        except BaseException as cleanup:
            if primary is not None:
                raise primary from cleanup
            raise
    _checkpoint(cancellation)
    return originals


def _allowed(source: Source, query: RetrievalQuery) -> bool:
    return (source.scope in query.allowed_scopes
            and (query.allowed_roles is None or source.role in query.allowed_roles)
            and (query.revision_policy == "all" or source in query.pins))


class LexicalIndex:
    """Deterministic paragraph index using distinct Unicode word overlap."""

    def __init__(self, *, cancellation: CancellationToken | None = None) -> None:
        _validate_cancellation(cancellation)
        _checkpoint(cancellation)
        self._cancellation = cancellation
        self._rows: tuple[tuple[Candidate, frozenset[str]], ...] = ()

    def _operation_cancellation(
        self, cancellation: CancellationToken | None | _DefaultCancellation,
    ) -> CancellationToken | None:
        if cancellation is _DEFAULT_CANCELLATION:
            cancellation = self._cancellation
        _validate_cancellation(cancellation)
        _checkpoint(cancellation)
        return cancellation

    def rebuild(self, records: Iterable[Record], *, limits: RetrievalLimits,
                cancellation: CancellationToken | None | _DefaultCancellation = _DEFAULT_CANCELLATION) -> None:
        cancellation = self._operation_cancellation(cancellation)
        if not isinstance(limits, RetrievalLimits):
            raise TypeError("limits must be RetrievalLimits")
        originals = _snapshot(records, limits, cancellation)
        rows = []
        for record, digest in originals.values():
            _checkpoint(cancellation)
            for start, end in _paragraphs(record.text, cancellation):
                _checkpoint(cancellation)
                rows.append((Candidate(record.source, start, end, digest, 0),
                             _terms(record.text[start:end], cancellation)))
        # Failed rebuilds leave the previous derived index intact.
        replacement = tuple(rows)
        _checkpoint(cancellation)
        self._rows = replacement

    def search(self, query: RetrievalQuery, *,
               cancellation: CancellationToken | None | _DefaultCancellation = _DEFAULT_CANCELLATION) -> Iterable[Candidate]:
        cancellation = self._operation_cancellation(cancellation)
        terms = _terms(query.text, cancellation)

        def matches() -> Iterator[Candidate]:
            for row, words in self._rows:
                _checkpoint(cancellation)
                if not _allowed(row.source, query):
                    continue
                overlap = terms & words
                if overlap:
                    yield Candidate(row.source, row.start, row.end, row.sha256,
                                    len(overlap) / len(terms))

        # Exact-budget prefixes conservatively report no proof of exhaustion.
        # Retained ranking memory is O(candidate budget), not O(index size).
        def rank(candidate):
            _checkpoint(cancellation)
            return _rank(candidate)

        result = heapq.nsmallest(query.limits.max_candidates, matches(), key=rank)
        _checkpoint(cancellation)
        return result


def _literal_starts(body: str, phrase: str, cancellation: CancellationToken | None) -> Iterator[int]:
    """Partition possible starts, looking ahead just enough to finish each match."""
    width = len(phrase)
    step = max(4096, width)
    for start in range(0, len(body) - width + 1, step):
        stop = start + step + width - 1
        cursor = start
        while True:
            _checkpoint(cancellation)
            found = body.find(phrase, cursor, stop)
            if found == -1:
                break
            yield found
            cursor = found + 1


class LiteralIndex:
    """Offer matching paragraphs, physical lines or individual literal occurrences."""

    def __init__(self, *, unit: Literal["paragraph", "line", "occurrence"] = "paragraph",
                 cancellation: CancellationToken | None = None) -> None:
        if unit not in ("paragraph", "line", "occurrence"):
            raise ValueError("unit must be 'paragraph', 'line' or 'occurrence'")
        _validate_cancellation(cancellation)
        _checkpoint(cancellation)
        self._unit = unit
        self._cancellation = cancellation
        self._rows: tuple[tuple[Candidate, str], ...] = ()

    def _operation_cancellation(
        self, cancellation: CancellationToken | None | _DefaultCancellation,
    ) -> CancellationToken | None:
        if cancellation is _DEFAULT_CANCELLATION:
            cancellation = self._cancellation
        _validate_cancellation(cancellation)
        _checkpoint(cancellation)
        return cancellation

    def rebuild(self, records: Iterable[Record], *, limits: RetrievalLimits,
                cancellation: CancellationToken | None | _DefaultCancellation = _DEFAULT_CANCELLATION) -> None:
        cancellation = self._operation_cancellation(cancellation)
        if not isinstance(limits, RetrievalLimits):
            raise TypeError("limits must be RetrievalLimits")
        originals = _snapshot(records, limits, cancellation)
        rows = []
        ranges = _lines if self._unit == "line" else _paragraphs
        for record, digest in originals.values():
            if self._unit == "occurrence":
                _checkpoint(cancellation)
                if record.text:
                    rows.append((Candidate(record.source, 0, len(record.text), digest, 1), record.text))
                continue
            for start, end in ranges(record.text, cancellation):
                _checkpoint(cancellation)
                body = record.text[start:end]
                if self._unit == "line":
                    body = body.rstrip("\r\n")
                    if not body or body.isspace():
                        continue
                rows.append((Candidate(record.source, start, end, digest, 1), body))
        replacement = tuple(rows)
        _checkpoint(cancellation)
        self._rows = replacement

    @staticmethod
    def _validate_query(query: RetrievalQuery) -> None:
        if not query.text or query.text.isspace():
            raise ValueError("literal query must be nonblank")

    def search(self, query: RetrievalQuery, *,
               cancellation: CancellationToken | None | _DefaultCancellation = _DEFAULT_CANCELLATION) -> Iterable[Candidate]:
        cancellation = self._operation_cancellation(cancellation)
        self._validate_query(query)

        def matches() -> Iterator[Candidate]:
            for row, body in self._rows:
                _checkpoint(cancellation)
                if not _allowed(row.source, query):
                    continue
                starts = _literal_starts(body, query.text, cancellation)
                for count, start in enumerate(starts, 1):
                    if self._unit != "occurrence":
                        yield row
                        break
                    yield Candidate(row.source, start, start + len(query.text), row.sha256, 1)
                    if count == query.limits.max_candidates:
                        break

        result = heapq.nsmallest(query.limits.max_candidates, matches(), key=_rank)
        _checkpoint(cancellation)
        return result


@dataclass(frozen=True, slots=True)
class RetrievalHit:
    passage: Passage
    sha256: str
    score: float
    matched_terms: tuple[str, ...]
    query_term_coverage: float
    whole_record: bool
    whole_paragraph: bool


@dataclass(frozen=True, slots=True)
class RetrievalMetrics:
    candidates_examined: int
    provider_exhausted: bool
    filtered_candidates: int
    stale_candidates: int
    duplicate_candidates: int
    context_omissions: int
    result_omissions: int
    context_bytes: int


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    hits: tuple[RetrievalHit, ...]
    metrics: RetrievalMetrics

    @property
    def passages(self) -> tuple[Passage, ...]:
        """Exact originals for explicit context.assemble(selected=...)."""
        return tuple(hit.passage for hit in self.hits)


def _close_iterator(iterator: Iterator[object], kind: Literal["original", "candidate"]) -> None:
    close = getattr(iterator, "close", None)
    if close is None:
        return
    result = close()
    if (inspect.isawaitable(result) or inspect.isgenerator(result)
            or inspect.isasyncgen(result)):
        # Only fresh native objects can be disposed without entering user code.
        # Other deferred resources remain caller-owned; never drive or retry them.
        if inspect.iscoroutine(result) and inspect.getcoroutinestate(result) == inspect.CORO_CREATED:
            result.close()
        elif inspect.isgenerator(result) and inspect.getgeneratorstate(result) == inspect.GEN_CREATED:
            result.close()
        raise TypeError(f"{kind} iterator cleanup must be synchronous") from None


def retrieve(
    records: Iterable[Record], query: RetrievalQuery, provider: RetrievalProvider,
    *, cancellation: CancellationToken | None = None,
) -> RetrievalResult:
    """Validate index claims against explicit originals, then admit whole ranges.

    Missing query pins fail even with no hits or zero output budget. Stale index
    rows are counted and excluded; they cannot supply or replace original text.
    No provider is rebuilt implicitly. No instruction/permission/tool API is used.
    """
    _validate_cancellation(cancellation)
    _checkpoint(cancellation)
    if not isinstance(query, RetrievalQuery):
        raise TypeError("query must be RetrievalQuery")
    originals = _snapshot(records, query.limits, cancellation)
    for pin in query.pins:
        _checkpoint(cancellation)
        original = originals.get(_identity(pin))
        if original is None:
            if not any(key[:2] == (pin.scope, pin.key) for key in originals):
                raise MissingSourceError("requested source is unavailable")
            raise StaleSourceError("requested pinned revision is unavailable")
        if original[0].source != pin:
            raise StaleSourceError("requested pinned source role is unavailable")

    candidates = []
    exhausted = False
    if query.limits.max_candidates:
        _checkpoint(cancellation)
        builtin = type(provider) is LexicalIndex or type(provider) is LiteralIndex
        offered = (provider.search(query, cancellation=cancellation)
                   if builtin and cancellation is not None
                   else provider.search(query))
        _checkpoint(cancellation)
        iterator = iter(offered)
        primary = None
        try:
            for _ in range(query.limits.max_candidates):
                _checkpoint(cancellation)
                try:
                    candidate = next(iterator)
                except StopIteration:
                    exhausted = True
                    break
                _checkpoint(cancellation)
                if not isinstance(candidate, Candidate):
                    raise TypeError("provider must return Candidate values")
                candidates.append(candidate)
            _checkpoint(cancellation)
        except BaseException as error:
            primary = error
            raise
        finally:
            try:
                _close_iterator(iterator, "candidate")
            except BaseException as cleanup:
                if primary is not None:
                    raise primary from cleanup
                raise

    elif type(provider) is LiteralIndex:
        provider._validate_query(query)

    filtered = stale = duplicates = context_omissions = result_omissions = used = 0
    seen = set()
    hits = []
    terms = _terms(query.text, cancellation)

    def rank(candidate):
        _checkpoint(cancellation)
        return _rank(candidate)

    for candidate in sorted(candidates, key=rank):
        _checkpoint(cancellation)
        source = candidate.source
        if not _allowed(source, query):
            filtered += 1
            continue
        original = originals.get(_identity(source))
        if (original is None or original[0].source != source
                or original[1] != candidate.sha256
                or candidate.end > len(original[0].text)):
            stale += 1
            continue
        identity = source, candidate.start, candidate.end
        if identity in seen:
            duplicates += 1
            continue
        seen.add(identity)
        if len(hits) >= query.limits.max_results:
            result_omissions += 1
            continue
        if candidate.end - candidate.start > query.limits.max_context_bytes - used:
            context_omissions += 1
            continue
        record = original[0]
        # Count on the original before copying a range that might be omitted.
        # Each slice and strict encoding have at most 16 KiB of payload apiece;
        # live counting scratch stays below 64 KiB regardless of range length.
        size = sum(len(chunk.encode("utf-8", errors="strict")) for chunk in
                   _chunks(record.text, cancellation, start=candidate.start, end=candidate.end))
        if size > query.limits.max_context_bytes - used:
            context_omissions += 1
            continue
        passage = select(record, start=candidate.start, end=candidate.end)
        matched = tuple(sorted(terms & _terms(passage.text, cancellation)))
        hits.append(RetrievalHit(
            passage, candidate.sha256, candidate.score, matched, len(matched) / len(terms) if terms else 0,
            candidate.start == 0 and candidate.end == len(record.text),
            (candidate.start, candidate.end) in _paragraphs(record.text, cancellation),
        ))
        used += size
    _checkpoint(cancellation)
    return RetrievalResult(tuple(hits), RetrievalMetrics(
        len(candidates), exhausted, filtered, stale, duplicates,
        context_omissions, result_omissions, used,
    ))
