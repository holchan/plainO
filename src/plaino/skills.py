"""Optional, revision-pinned procedural source acquisition without activation."""

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from hashlib import sha256
import inspect
from itertools import chain
import json
from pathlib import Path
from typing import Protocol

from .cancellation import CancellationToken
from .context import Record, Source
from .context_selection import MissingSourceError, RecordSelection, StaleSourceError, select_records
from .transcript import Evidence, Limits, import_jsonl, select_jsonl


def _name(name: str, value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    if any("\ud800" <= char <= "\udfff" for char in value):
        raise ValueError(f"{name} must contain only Unicode scalar values")


def _bound(name: str, value: int) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


def _checkpoint(cancellation: CancellationToken | None) -> None:
    if cancellation is not None:
        cancellation.checkpoint()


def _validate_cancellation(cancellation: CancellationToken | None) -> None:
    if cancellation is not None and not isinstance(cancellation, CancellationToken):
        raise TypeError("cancellation must be a CancellationToken or None")
    _checkpoint(cancellation)


def _charge(
    strings: Iterable[str], remaining: int, cancellation: CancellationToken | None = None,
) -> int:
    for value in strings:
        _checkpoint(cancellation)
        if len(value) > remaining:
            raise ValueError("skill metadata exceeds byte allowance")
        for start in range(0, len(value), 4096):
            _checkpoint(cancellation)
            part = value[start:start + 4096]
            if any("\ud800" <= char <= "\udfff" for char in part):
                raise ValueError("skill metadata must contain only Unicode scalar values")
            remaining -= len(part.encode("utf-8"))
            if remaining < 0:
                raise ValueError("skill metadata exceeds byte allowance")
    return remaining


def _source_strings(source: Source) -> tuple[str, ...]:
    return source.scope, source.key, source.revision, source.role


@dataclass(frozen=True, slots=True)
class SkillDescriptor:
    """Provider-declared applicability tags and the exact original source pin."""

    provider: str
    source: Source
    applicability: tuple[str, ...]

    def __post_init__(self) -> None:
        _name("provider", self.provider)
        if not isinstance(self.source, Source):
            raise TypeError("skill source must be a Source")
        for name in ("scope", "key", "revision", "role"):
            _name(f"source {name}", getattr(self.source, name))
        if not isinstance(self.applicability, tuple):
            raise TypeError("applicability must be a tuple of tags")
        if not self.applicability:
            raise ValueError("at least one applicability tag is required")
        for tag in self.applicability:
            _name("applicability tag", tag)
        if len(set(self.applicability)) != len(self.applicability):
            raise ValueError("applicability tags must be distinct")


@dataclass(frozen=True, slots=True)
class Skill:
    """Original procedural text and supporting records; none is governing state."""

    descriptor: SkillDescriptor
    record: Record
    supporting: tuple[Record, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.descriptor, SkillDescriptor):
            raise TypeError("descriptor must be a SkillDescriptor")
        if not isinstance(self.record, Record):
            raise TypeError("skill record must be a Record")
        if self.record.source != self.descriptor.source:
            raise ValueError("skill record must match its descriptor source")
        if not isinstance(self.supporting, tuple) or any(
            not isinstance(record, Record) for record in self.supporting
        ):
            raise TypeError("supporting evidence must be a tuple of Record values")


class SkillProvider(Protocol):
    """Trusted host adapter. Implementations own their I/O and resource limits."""

    @property
    def identity(self) -> str: ...

    def list(self, scope: str) -> Iterable[SkillDescriptor]: ...

    def read(self, source: Source) -> Skill: ...


class InapplicableSkillError(ValueError):
    """The caller's task tag is absent from declared applicability."""


def _descriptor_strings(descriptor: SkillDescriptor) -> tuple[str, ...]:
    return (descriptor.provider, *_source_strings(descriptor.source), *descriptor.applicability)


@dataclass(frozen=True, slots=True)
class SkillContinuation:
    """Reusable local consistency evidence, not an authenticated capability."""

    catalogue_digest: str
    provider: str
    scope: str
    applicability: str
    next_position: int
    checksum: str


@dataclass(frozen=True, slots=True)
class SkillPage:
    """Whole matching descriptors and an explicit end of the validated catalogue."""

    descriptors: tuple[SkillDescriptor, ...]
    exhausted: bool
    continuation: SkillContinuation | None


class SkillContinuationError(ValueError):
    """Malformed, cross-query or stale paging state; deliberately browse anew."""


def _continuation(
    catalogue_digest: str, provider: str, scope: str, applicability: str, next_position: int,
) -> SkillContinuation:
    fields = (catalogue_digest, provider, scope, applicability, hex(next_position))
    framed = json.dumps(fields, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    checksum = sha256(b"plaino.skill-continuation.v1\0" + framed).hexdigest()
    return SkillContinuation(catalogue_digest, provider, scope, applicability, next_position, checksum)


def _validate_continuation(continuation: SkillContinuation | None) -> None:
    if continuation is None:
        return
    if (type(continuation) is not SkillContinuation
            or type(continuation.checksum) is not str
            or type(continuation.catalogue_digest) is not str
            or len(continuation.catalogue_digest) != 64
            or any(char not in "0123456789abcdef" for char in continuation.catalogue_digest)
            or type(continuation.next_position) is not int or continuation.next_position <= 0):
        raise SkillContinuationError("malformed skill continuation")
    for value in (continuation.provider, continuation.scope, continuation.applicability):
        if (not isinstance(value, str) or not value.strip()
                or any("\ud800" <= char <= "\udfff" for char in value)):
            raise SkillContinuationError("malformed skill continuation")
    expected = _continuation(
        continuation.catalogue_digest, continuation.provider, continuation.scope,
        continuation.applicability, continuation.next_position,
    )
    if continuation.checksum != expected.checksum:
        raise SkillContinuationError("inconsistent skill continuation query, catalogue or position")


def _close_catalogue(iterator: Iterator[SkillDescriptor], inspection_error: BaseException | None) -> None:
    try:
        close = getattr(iterator, "close", None)
        if close is not None:
            returned = close()
            if (inspect.isawaitable(returned) or inspect.isgenerator(returned)
                    or inspect.isasyncgen(returned)):
                if (inspect.iscoroutine(returned)
                        and inspect.getcoroutinestate(returned) == inspect.CORO_CREATED):
                    # Closing suspended work could execute a deferred finalizer.
                    returned.close()
                raise TypeError("skill catalogue cleanup must be synchronous")
    except BaseException as cleanup_error:
        if inspection_error is not None:
            raise inspection_error from cleanup_error
        raise


def discover_skill_page(
    provider: SkillProvider, *, scope: str, applicability: str, limit: int,
    max_page_metadata_bytes: int, max_scanned: int = 1000,
    max_scan_metadata_bytes: int = 1_000_000,
    continuation: SkillContinuation | None = None,
    cancellation: CancellationToken | None = None,
) -> SkillPage:
    """Browse metadata within separate page and complete-catalogue scan budgets.

    Every call validates the complete finite ordered catalogue. Continuations
    bind its framed SHA-256 metadata digest, exact query and next matching index.
    Page capacity may change on resumption. No bodies are acquired or activated.
    Only the obtained iterator is owned and synchronously released. Blocking
    provider calls and provider-internal allocations are outside these bounds.
    """
    _validate_cancellation(cancellation)
    _bound("limit", limit)
    if limit == 0:
        raise ValueError("limit must be a positive integer")
    _bound("max_page_metadata_bytes", max_page_metadata_bytes)
    _bound("max_scanned", max_scanned)
    _bound("max_scan_metadata_bytes", max_scan_metadata_bytes)
    _name("scope", scope)
    _name("applicability", applicability)
    _validate_continuation(continuation)
    if continuation is not None and (continuation.scope, continuation.applicability) != (scope, applicability):
        raise SkillContinuationError("skill continuation query mismatch")
    _checkpoint(cancellation)
    identity = provider.identity
    _name("provider identity", identity)
    if continuation is not None and continuation.provider != identity:
        raise SkillContinuationError("skill continuation provider mismatch")
    _checkpoint(cancellation)
    catalogue = provider.list(scope)
    _checkpoint(cancellation)
    iterator = iter(catalogue)
    inspection_error: BaseException | None = None
    try:
        digest = sha256(b"plaino.skill-catalogue.v1\0")
        seen: set[tuple[str, str, str]] = set()
        descriptors: list[SkillDescriptor] = []
        start = continuation.next_position if continuation is not None else 0
        scanned = matching = page_bytes = 0
        remaining = max_scan_metadata_bytes
        page_full = oversized = False
        while True:
            _checkpoint(cancellation)
            try:
                descriptor = next(iterator)
            except StopIteration:
                break
            _checkpoint(cancellation)
            if scanned >= max_scanned:
                raise ValueError("catalogue exceeds max_scanned")
            scanned += 1
            if not isinstance(descriptor, SkillDescriptor):
                raise TypeError("catalogue must contain SkillDescriptor values")
            if descriptor.provider != identity or descriptor.source.scope != scope:
                raise ValueError("catalogue provider or scope mismatch")
            source = descriptor.source
            fields = (descriptor.provider, *_source_strings(source))
            digest.update((len(fields) + len(descriptor.applicability)).to_bytes(8, "big"))
            before = remaining
            for value in chain(fields, descriptor.applicability):
                field_start = remaining
                try:
                    remaining = _charge((value,), remaining, cancellation)
                except ValueError as error:
                    raise ValueError("catalogue metadata invalid or exceeds max_scan_metadata_bytes") from error
                digest.update((field_start - remaining).to_bytes(8, "big"))
                for offset in range(0, len(value), 4096):
                    _checkpoint(cancellation)
                    digest.update(value[offset:offset + 4096].encode("utf-8"))
            size = before - remaining
            pin = (source.scope, source.key, source.revision)
            if pin in seen:
                raise ValueError("duplicate skill source pin")
            seen.add(pin)
            if applicability not in descriptor.applicability:
                continue
            position = matching
            matching += 1
            if position < start or page_full:
                continue
            if len(descriptors) == limit or page_bytes + size > max_page_metadata_bytes:
                oversized = not descriptors
                page_full = True
            else:
                descriptors.append(descriptor)
                page_bytes += size
        _checkpoint(cancellation)
        catalogue_digest = digest.hexdigest()
        if continuation is not None:
            if continuation.catalogue_digest != catalogue_digest:
                raise SkillContinuationError("skill continuation catalogue changed; browse anew")
            if start >= matching:
                raise SkillContinuationError("skill continuation position is outside the catalogue")
        if oversized:
            raise ValueError("next skill descriptor exceeds max_page_metadata_bytes; increase the page allowance")
        next_position = start + len(descriptors)
        exhausted = next_position == matching
        following = None if exhausted else _continuation(
            catalogue_digest, identity, scope, applicability, next_position,
        )
        page = SkillPage(tuple(descriptors), exhausted, following)
    except BaseException as error:
        inspection_error = error
        raise
    finally:
        _close_catalogue(iterator, inspection_error)
    _checkpoint(cancellation)
    return page


def list_skills(
    provider: SkillProvider, *, scope: str, max_skills: int = 100,
    max_metadata_bytes: int = 65_536, cancellation: CancellationToken | None = None,
) -> tuple[SkillDescriptor, ...]:
    """Inspect a bounded, scope-specific catalogue; never acquire or activate it.

    Different revisions remain separate entries. Duplicate pins are ambiguous.
    Limits count all returned descriptors and their UTF-8 string fields.
    Release the obtained iterator synchronously before returning or raising.
    Cancellation is cooperative; blocking provider calls are not interrupted.
    """
    _validate_cancellation(cancellation)
    _bound("max_skills", max_skills)
    _bound("max_metadata_bytes", max_metadata_bytes)
    return _inspect_catalogue(
        provider, scope=scope, applicability=None, max_scanned=max_skills,
        max_skills=max_skills, max_metadata_bytes=max_metadata_bytes, cancellation=cancellation,
    )


def discover_skills(
    provider: SkillProvider, *, scope: str, applicability: str,
    max_scanned: int = 100, max_skills: int = 100,
    max_metadata_bytes: int = 65_536, cancellation: CancellationToken | None = None,
) -> tuple[SkillDescriptor, ...]:
    """Discover exact-tag descriptors without reading procedural contents.

    Validate and charge every scanned entry, including nonmatches. Scan and
    matching-result limits are independent; overflow rejects the whole result.
    Preserve catalogue order and opaque revisions without ranking or activation.
    Iterator ownership and synchronous cleanup match list_skills.
    """
    _validate_cancellation(cancellation)
    _bound("max_scanned", max_scanned)
    _bound("max_skills", max_skills)
    _bound("max_metadata_bytes", max_metadata_bytes)
    _name("applicability", applicability)
    return _inspect_catalogue(
        provider, scope=scope, applicability=applicability, max_scanned=max_scanned,
        max_skills=max_skills, max_metadata_bytes=max_metadata_bytes, cancellation=cancellation,
    )


def _inspect_catalogue(
    provider: SkillProvider, *, scope: str, applicability: str | None,
    max_scanned: int, max_skills: int, max_metadata_bytes: int,
    cancellation: CancellationToken | None,
) -> tuple[SkillDescriptor, ...]:
    _name("scope", scope)
    _checkpoint(cancellation)
    _name("provider identity", provider.identity)
    descriptors: list[SkillDescriptor] = []
    seen: set[tuple[str, str, str]] = set()
    scanned = 0
    remaining = max_metadata_bytes
    _checkpoint(cancellation)
    catalogue = provider.list(scope)
    _checkpoint(cancellation)
    iterator = iter(catalogue)
    inspection_error: BaseException | None = None
    try:
        while True:
            _checkpoint(cancellation)
            try:
                descriptor = next(iterator)
            except StopIteration:
                break
            _checkpoint(cancellation)
            if scanned >= max_scanned:
                limit = "max_skills" if applicability is None else "max_scanned"
                raise ValueError(f"catalogue exceeds {limit}")
            scanned += 1
            if not isinstance(descriptor, SkillDescriptor):
                raise TypeError("catalogue must contain SkillDescriptor values")
            if descriptor.provider != provider.identity or descriptor.source.scope != scope:
                raise ValueError("catalogue provider or scope mismatch")
            source = descriptor.source
            pin = (source.scope, source.key, source.revision)
            if pin in seen:
                raise ValueError("duplicate skill source pin")
            remaining = _charge(_descriptor_strings(descriptor), remaining, cancellation)
            seen.add(pin)
            if applicability is None or applicability in descriptor.applicability:
                if len(descriptors) >= max_skills:
                    raise ValueError("catalogue exceeds max_skills")
                descriptors.append(descriptor)
        _checkpoint(cancellation)
    except BaseException as error:
        inspection_error = error
        raise
    finally:
        _close_catalogue(iterator, inspection_error)
    _checkpoint(cancellation)
    return tuple(descriptors)


_SELECTION_OVERFLOW = "selection exceeds max_selected_bytes; select less text"


def _validate_records(
    records: tuple[Record, ...], *, max_records: int, remaining: int,
    cancellation: CancellationToken | None,
) -> None:
    def selection(record, start, end):
        return RecordSelection(record.source.scope, record.source.key, record.source.revision, start, end)

    _checkpoint(cancellation)
    if cancellation is None:
        select_records(
            records, (selection(record, 0, len(record.text)) for record in records),
            max_records=max_records, max_selections=max_records, max_selected_bytes=remaining,
        )
        return

    # Admit all pins first, preserving duplicate errors ahead of body errors.
    def checked_records():
        for record in records:
            _checkpoint(cancellation)
            yield record

    select_records(checked_records(), (), max_records=max_records, max_selected_bytes=remaining)
    _checkpoint(cancellation)
    for record in records:
        _checkpoint(cancellation)
        if len(record.text) > remaining:
            # Delegate provenance validation and the selector's early size error.
            select_records((record,), (selection(record, 0, len(record.text)),),
                           max_selected_bytes=remaining)
        size = 0
        for start in range(0, max(1, len(record.text)), 4096):
            _checkpoint(cancellation)
            end = min(start + 4096, len(record.text))
            chunk = Record(record.source, record.text[start:end])
            _checkpoint(cancellation)
            passage, = select_records((chunk,), (selection(chunk, 0, len(chunk.text)),),
                                      max_selected_bytes=4 * len(chunk.text))
            _checkpoint(cancellation)
            size += len(passage.text.encode("utf-8"))
        # As in select_records, invalid tails take precedence over byte overflow.
        if size > remaining:
            raise ValueError(_SELECTION_OVERFLOW)
        remaining -= size
    _checkpoint(cancellation)


def _acquisition_budget(
    provider: SkillProvider, descriptor: SkillDescriptor, *, applicability: str,
    max_records: int, max_bytes: int, cancellation: CancellationToken | None,
) -> int:
    _validate_cancellation(cancellation)
    _bound("max_records", max_records)
    _bound("max_bytes", max_bytes)
    _name("applicability", applicability)
    if not isinstance(descriptor, SkillDescriptor):
        raise TypeError("descriptor must be a SkillDescriptor")
    _checkpoint(cancellation)
    if descriptor.provider != provider.identity:
        raise ValueError("selected provider identity mismatch")
    if applicability not in descriptor.applicability:
        raise InapplicableSkillError("skill does not declare the requested applicability")
    remaining = _charge(_descriptor_strings(descriptor), max_bytes, cancellation)
    if max_records == 0:
        raise ValueError("skill exceeds max_records")
    return remaining


def _read_skill(
    provider: SkillProvider, descriptor: SkillDescriptor, cancellation: CancellationToken | None,
    *, read: Callable[[], Skill] | None = None,
) -> Skill:
    _checkpoint(cancellation)
    skill = provider.read(descriptor.source) if read is None else read()
    _checkpoint(cancellation)
    if not isinstance(skill, Skill):
        raise TypeError("provider must return a Skill")
    if skill.descriptor != descriptor:
        raise StaleSourceError("selected skill descriptor changed; inspect the catalogue")
    return skill


def acquire_skill(
    provider: SkillProvider, descriptor: SkillDescriptor, *, applicability: str,
    max_records: int = 100, max_bytes: int = 1_000_000,
    cancellation: CancellationToken | None = None,
) -> Skill:
    """Read exactly a caller-chosen descriptor, preserving all original records.

    Applicability is exact tag membership, not semantic suitability or authority.
    max_records includes the procedural record and every supporting record.
    max_bytes counts all retained string metadata and complete record text in
    strict UTF-8, excluding container/framing overhead. Nothing is truncated.
    Provider failures propagate; no retry, latest-version fallback or execution
    follows acquisition. Adapter I/O/allocations are outside these result limits.
    Cancellation checkpoints do not interrupt synchronous provider code.
    """
    remaining = _acquisition_budget(
        provider, descriptor, applicability=applicability, max_records=max_records,
        max_bytes=max_bytes, cancellation=cancellation,
    )
    skill = _read_skill(provider, descriptor, cancellation)
    if len(skill.supporting) >= max_records:
        raise ValueError("skill exceeds max_records")
    for record in skill.supporting:
        _checkpoint(cancellation)
        remaining = _charge(_source_strings(record.source), remaining, cancellation)
    records = (skill.record, *skill.supporting)
    # Use the existing selector for revision ambiguity, exact original ranges,
    # strict text encoding and aggregate body admission, without promoting roles.
    _validate_records(records, max_records=max_records, remaining=remaining, cancellation=cancellation)
    _checkpoint(cancellation)
    return skill


def select_skill_records(
    provider: SkillProvider, descriptor: SkillDescriptor, *, applicability: str,
    supporting: tuple[Source, ...], max_scanned: int, max_metadata_bytes: int,
    max_records: int, max_bytes: int, cancellation: CancellationToken | None = None,
) -> tuple[Record, ...]:
    """Read one procedure and only the pinned supporting originals, in caller order.

    Scan limits cover all supporting labels, including excluded records. Result
    limits cover the descriptor, chosen labels and whole admitted texts. Neither
    limits provider I/O or allocations. No partial Skill or authority is created.
    """
    return _select_skill_records(
        provider, descriptor, read=lambda: provider.read(descriptor.source),
        applicability=applicability, supporting=supporting, max_scanned=max_scanned,
        max_metadata_bytes=max_metadata_bytes, max_records=max_records, max_bytes=max_bytes,
        cancellation=cancellation,
    )


def _select_skill_records(
    provider: SkillProvider, descriptor: SkillDescriptor, *, read: Callable[[], Skill],
    applicability: str, supporting: tuple[Source, ...], max_scanned: int,
    max_metadata_bytes: int, max_records: int, max_bytes: int,
    cancellation: CancellationToken | None,
) -> tuple[Record, ...]:
    _bound("max_scanned", max_scanned)
    _bound("max_metadata_bytes", max_metadata_bytes)
    if not isinstance(supporting, tuple):
        raise TypeError("supporting must be a tuple of Source pins")
    if len(supporting) > max_scanned:
        raise ValueError("requested support exceeds max_scanned")
    remaining = _acquisition_budget(
        provider, descriptor, applicability=applicability, max_records=max_records,
        max_bytes=max_bytes, cancellation=cancellation,
    )
    if len(supporting) >= max_records:
        raise ValueError("skill exceeds max_records")
    pins = {_source_strings(descriptor.source)[:3]}
    label_budget = min(remaining, max_metadata_bytes)
    unused = label_budget
    for source in supporting:
        _checkpoint(cancellation)
        if not isinstance(source, Source):
            raise TypeError("supporting pins must be Source values")
        fields = _source_strings(source)
        unused = _charge(fields, unused, cancellation)
        if fields[:3] in pins:
            raise ValueError("duplicate requested skill source pin")
        pins.add(fields[:3])
    remaining -= label_budget - unused

    skill = _read_skill(provider, descriptor, cancellation, read=read)
    if len(skill.supporting) > max_scanned:
        raise ValueError("skill support exceeds max_scanned")
    by_pin = {_source_strings(skill.record.source)[:3]: skill.record}
    available_keys = set()
    scan_remaining = max_metadata_bytes
    for record in skill.supporting:
        _checkpoint(cancellation)
        fields = _source_strings(record.source)
        scan_remaining = _charge(fields, scan_remaining, cancellation)
        if fields[:3] in by_pin:
            raise ValueError("duplicate record identity makes skill selection ambiguous")
        by_pin[fields[:3]] = record
        available_keys.add(fields[:2])

    chosen = [skill.record]
    for source in supporting:
        _checkpoint(cancellation)
        fields = _source_strings(source)
        if fields[:2] not in available_keys:
            raise MissingSourceError("requested supporting source is unavailable")
        record = by_pin.get(fields[:3])
        if record is None or record.source != source:
            raise StaleSourceError("requested supporting revision or role is unavailable")
        chosen.append(record)
    records = tuple(chosen)
    try:
        _validate_records(records, max_records=max_records, remaining=remaining, cancellation=cancellation)
    except ValueError as error:
        if str(error) != _SELECTION_OVERFLOW:
            raise
        raise ValueError("selected skill records exceed max_bytes") from error
    _checkpoint(cancellation)
    return records


class MemorySkillProvider:
    """Caller-owned immutable skill values, without persistence or global state."""

    def __init__(self, identity: str, skills: tuple[Skill, ...]):
        _name("provider identity", identity)
        if not isinstance(skills, tuple) or any(not isinstance(s, Skill) for s in skills):
            raise TypeError("skills must be a tuple of Skill values")
        if any(skill.descriptor.provider != identity for skill in skills):
            raise ValueError("skill provider identity mismatch")
        self._identity = identity
        self._skills = skills

    @property
    def identity(self) -> str:
        return self._identity

    def list(self, scope: str) -> Iterable[SkillDescriptor]:
        return (skill.descriptor for skill in self._skills if skill.record.source.scope == scope)

    def read(self, source: Source) -> Skill:
        candidates = [skill for skill in self._skills
                      if (skill.record.source.scope, skill.record.source.key) == (source.scope, source.key)]
        if not candidates:
            raise MissingSourceError("requested skill source is unavailable")
        matches = [skill for skill in candidates if skill.record.source.revision == source.revision]
        if not matches:
            raise StaleSourceError("requested pinned skill revision is unavailable")
        if len(matches) != 1:
            raise ValueError("duplicate skill source pin")
        return matches[0]


def _record_content(record: Record) -> dict:
    return {"source": dict(zip(("scope", "key", "revision", "role"),
                               _source_strings(record.source))), "text": record.text}


def skill_evidence(skill: Skill, *, identity: str, order: int = 0) -> Evidence:
    """Wrap originals for explicit transcript export; this operation does no I/O.

    Export owns archive validation, hashes and wire-size admission. Acquisition
    limits are separate. Evidence identity/order are caller-owned archive fields.
    """
    if not isinstance(skill, Skill):
        raise TypeError("skill must be a Skill")
    _name("evidence identity", identity)
    _bound("order", order)
    return Evidence(identity, "event", skill.record.source.role, order, "recorded", {
        "format": "plaino.skill", "version": 1,
        "provider": skill.descriptor.provider,
        "applicability": list(skill.descriptor.applicability),
        "record": _record_content(skill.record),
        "supporting": [_record_content(record) for record in skill.supporting],
    })


def _record_from_content(value: object) -> Record:
    if type(value) is not dict or set(value) != {"source", "text"}:
        raise ValueError("invalid skill record fields")
    source = value["source"]
    if type(source) is not dict or set(source) != {"scope", "key", "revision", "role"}:
        raise ValueError("invalid skill source fields")
    return Record(Source(**source), value["text"])


def _skill_from_evidence(evidence: Evidence) -> Skill:
    content = evidence.content
    if type(content) is not dict or set(content) != {
        "format", "version", "provider", "applicability", "record", "supporting",
    }:
        raise ValueError("invalid skill evidence fields")
    if (content["format"] != "plaino.skill" or type(content["version"]) is not int
            or content["version"] != 1):
        raise ValueError("unsupported skill evidence format or version")
    if type(content["applicability"]) is not list or type(content["supporting"]) is not list:
        raise ValueError("skill applicability and supporting must be arrays")
    record = _record_from_content(content["record"])
    if (evidence.kind != "event" or evidence.state != "recorded"
            or evidence.role != record.source.role):
        raise ValueError("skill evidence envelope mismatch")
    return Skill(
        SkillDescriptor(content["provider"], record.source, tuple(content["applicability"])),
        record, tuple(_record_from_content(value) for value in content["supporting"]),
    )


class TranscriptSkillProvider:
    """List/read a dedicated archive or select one event from a pinned transcript.

    Only the explicit archive path is opened. Source keys remain opaque. No
    module loading, path traversal through skill contents or code install occurs.
    """

    def __init__(self, identity: str, path: str | Path, *, limits: Limits):
        _name("provider identity", identity)
        if not isinstance(limits, Limits):
            raise TypeError("limits must be transcript Limits")
        self._identity = identity
        self._path = Path(path).absolute()
        self._limits = limits

    @property
    def identity(self) -> str:
        return self._identity

    def _snapshot(self) -> MemorySkillProvider:
        evidence = import_jsonl(self._path, limits=self._limits)
        return MemorySkillProvider(self.identity, tuple(_skill_from_evidence(e) for e in evidence))

    def list(self, scope: str) -> Iterable[SkillDescriptor]:
        return self._snapshot().list(scope)

    def read(self, source: Source) -> Skill:
        return self._snapshot().read(source)

    def _selected_skill(
        self, identity: str, expected_revision: str, max_selected_bytes: int,
        cancellation: CancellationToken | None,
    ) -> Skill:
        evidence, = select_jsonl(
            self._path, limits=self._limits, identities=(identity,),
            expected_revision=expected_revision, max_selected_count=1,
            max_selected_bytes=max_selected_bytes, cancellation=cancellation,
        )
        return _skill_from_evidence(evidence)

    def select_records(
        self, *, identity: str, expected_revision: str, max_selected_bytes: int,
        descriptor: SkillDescriptor, applicability: str, supporting: tuple[Source, ...],
        max_scanned: int, max_metadata_bytes: int, max_records: int, max_bytes: int,
        cancellation: CancellationToken | None = None,
    ) -> tuple[Record, ...]:
        """Select whole originals from one reviewed event in a pinned transcript.

        max_selected_bytes covers the complete event row, including excluded
        bodies. Scan and result allowances are the same as select_skill_records.
        """
        return _select_skill_records(
            self, descriptor, read=lambda: self._selected_skill(
                identity, expected_revision, max_selected_bytes, cancellation,
            ),
            applicability=applicability, supporting=supporting, max_scanned=max_scanned,
            max_metadata_bytes=max_metadata_bytes, max_records=max_records, max_bytes=max_bytes,
            cancellation=cancellation,
        )

    def acquire_selected(
        self, *, identity: str, expected_revision: str, source: Source,
        applicability: str, max_selected_bytes: int, max_records: int = 100,
        max_bytes: int = 1_000_000, cancellation: CancellationToken | None = None,
    ) -> Skill:
        """Acquire one skill by outer identity and literal transcript revision.

        max_selected_bytes bounds the canonical transcript row. The separate
        acquisition limits cover the procedure and all supporting originals.
        """
        _validate_cancellation(cancellation)
        if not isinstance(source, Source):
            raise TypeError("source must be a Source")
        _name("applicability", applicability)
        _bound("max_records", max_records)
        _bound("max_bytes", max_bytes)
        skill = self._selected_skill(identity, expected_revision, max_selected_bytes, cancellation)
        if skill.record.source != source:
            raise StaleSourceError("selected skill source changed; inspect the transcript")
        provider = MemorySkillProvider(self.identity, (skill,))
        try:
            return acquire_skill(
                provider, skill.descriptor, applicability=applicability,
                max_records=max_records, max_bytes=max_bytes, cancellation=cancellation,
            )
        except ValueError as error:
            if str(error) != _SELECTION_OVERFLOW:
                raise
            raise ValueError("retained skill exceeds max_bytes") from error
