"""Bounded evidence retrieval with replaceable, non-authoritative indexes."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
import hashlib
import heapq
import inspect
import math
import re
from typing import Literal, Protocol

from .context import Passage, Record, Source, select
from .context_selection import MissingSourceError, StaleSourceError


def _bound(name: str, value: int) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


def _text(value: str) -> None:
    if not isinstance(value, str):
        raise TypeError("retrieval text fields must be strings")
    if any("\ud800" <= char <= "\udfff" for char in value):
        raise ValueError("retrieval text must contain only Unicode scalar values")


def _source(source: Source) -> None:
    if not isinstance(source, Source):
        raise TypeError("source must be a Source")
    for value in (source.scope, source.key, source.revision, source.role):
        _text(value)


def _identity(source: Source) -> tuple[str, str, str]:
    return source.scope, source.key, source.revision


def _terms(text: str) -> frozenset[str]:
    return frozenset(match.group().casefold() for match in re.finditer(r"[^\W_]+", text))


def _paragraphs(text: str) -> Iterator[tuple[int, int]]:
    start = 0
    for separator in re.finditer(r"\r?\n[ \t]*\r?\n", text):
        if text[start:separator.start()].strip():
            yield start, separator.start()
        start = separator.end()
    if text[start:].strip():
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
    """Explicit scope and revision selection; current pins come from the caller.

    ``all`` admits historical revisions. ``pinned`` admits only the exact pins.
    ``current`` admits only caller-declared heads, one per (scope, key).
    Neither revision ordering nor current instruction authority is inferred.
    """

    text: str
    allowed_scopes: tuple[str, ...]
    revision_policy: Literal["all", "pinned", "current"]
    limits: RetrievalLimits
    pins: tuple[Source, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.limits, RetrievalLimits):
            raise TypeError("limits must be RetrievalLimits")
        if type(self.allowed_scopes) is not tuple or type(self.pins) is not tuple:
            raise TypeError("allowed_scopes and pins must be tuples")
        if self.revision_policy not in ("all", "pinned", "current"):
            raise ValueError("unknown revision policy")
        if self.revision_policy == "all" and self.pins:
            raise ValueError("all policy cannot contain pins")
        # Bound the entire query, including scope/pin metadata, before tokenizing.
        values = [self.text, *self.allowed_scopes]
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
) -> dict[tuple[str, str, str], tuple[Record, str]]:
    originals = {}
    size = 0
    iterator = iter(records)
    primary = None
    try:
        while True:
            try:
                record = next(iterator)
            except StopIteration:
                break
            if len(originals) >= limits.max_records:
                raise ValueError("archive exceeds max_records")
            if not isinstance(record, Record):
                raise TypeError("archive must contain Record values")
            _source(record.source)
            identity = _identity(record.source)
            if identity in originals:
                raise ValueError("duplicate archive revision identity")
            digest = hashlib.sha256()
            source = record.source
            for field in (source.scope, source.key, source.revision, source.role, record.text):
                if len(field) > limits.max_archive_bytes - size:
                    raise ValueError("archive exceeds max_archive_bytes")
                _text(field)
                for start in range(0, len(field), 4096):
                    encoded = field[start:start + 4096].encode("utf-8")
                    size += len(encoded)
                    if size > limits.max_archive_bytes:
                        raise ValueError("archive exceeds max_archive_bytes")
            for start in range(0, len(record.text), 4096):
                digest.update(record.text[start:start + 4096].encode("utf-8"))
            originals[identity] = record, digest.hexdigest()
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
    return originals


def _allowed(source: Source, query: RetrievalQuery) -> bool:
    return (source.scope in query.allowed_scopes
            and (query.revision_policy == "all" or source in query.pins))


class LexicalIndex:
    """Deterministic paragraph index using distinct Unicode word overlap."""

    def __init__(self) -> None:
        self._rows: tuple[tuple[Candidate, frozenset[str]], ...] = ()

    def rebuild(self, records: Iterable[Record], *, limits: RetrievalLimits) -> None:
        if not isinstance(limits, RetrievalLimits):
            raise TypeError("limits must be RetrievalLimits")
        originals = _snapshot(records, limits)
        rows = []
        for record, digest in originals.values():
            for start, end in _paragraphs(record.text):
                rows.append((Candidate(record.source, start, end, digest, 0),
                             _terms(record.text[start:end])))
        # Failed rebuilds leave the previous derived index intact.
        self._rows = tuple(rows)

    def search(self, query: RetrievalQuery) -> Iterable[Candidate]:
        terms = _terms(query.text)

        def matches() -> Iterator[Candidate]:
            for row, words in self._rows:
                if not _allowed(row.source, query):
                    continue
                overlap = terms & words
                if overlap:
                    yield Candidate(row.source, row.start, row.end, row.sha256,
                                    len(overlap) / len(terms))

        # Exact-budget prefixes conservatively report no proof of exhaustion.
        # Retained ranking memory is O(candidate budget), not O(index size).
        return heapq.nsmallest(query.limits.max_candidates, matches(), key=_rank)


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
) -> RetrievalResult:
    """Validate index claims against explicit originals, then admit whole ranges.

    Missing query pins fail even with no hits or zero output budget. Stale index
    rows are counted and excluded; they cannot supply or replace original text.
    No provider is rebuilt implicitly. No instruction/permission/tool API is used.
    """
    if not isinstance(query, RetrievalQuery):
        raise TypeError("query must be RetrievalQuery")
    originals = _snapshot(records, query.limits)
    for pin in query.pins:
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
        iterator = iter(provider.search(query))
        primary = None
        try:
            for _ in range(query.limits.max_candidates):
                try:
                    candidate = next(iterator)
                except StopIteration:
                    exhausted = True
                    break
                if not isinstance(candidate, Candidate):
                    raise TypeError("provider must return Candidate values")
                candidates.append(candidate)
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

    filtered = stale = duplicates = context_omissions = result_omissions = used = 0
    seen = set()
    hits = []
    terms = _terms(query.text)
    for candidate in sorted(candidates, key=_rank):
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
        size = sum(len(record.text[start:min(start + 4096, candidate.end)].encode(
            "utf-8", errors="strict"))
            for start in range(candidate.start, candidate.end, 4096))
        if size > query.limits.max_context_bytes - used:
            context_omissions += 1
            continue
        passage = select(record, start=candidate.start, end=candidate.end)
        matched = tuple(sorted(terms & _terms(passage.text)))
        hits.append(RetrievalHit(
            passage, candidate.sha256, candidate.score, matched, len(matched) / len(terms) if terms else 0,
            candidate.start == 0 and candidate.end == len(record.text),
            (candidate.start, candidate.end) in _paragraphs(record.text),
        ))
        used += size
    return RetrievalResult(tuple(hits), RetrievalMetrics(
        len(candidates), exhausted, filtered, stale, duplicates,
        context_omissions, result_omissions, used,
    ))
