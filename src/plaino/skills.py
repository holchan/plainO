"""Optional, revision-pinned procedural source acquisition without activation."""

from collections.abc import Iterable
from dataclasses import dataclass
import inspect
from pathlib import Path
from typing import Protocol

from .context import Record, Source
from .context_selection import MissingSourceError, RecordSelection, StaleSourceError, select_records
from .transcript import Evidence, Limits, import_jsonl


def _name(name: str, value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    if any("\ud800" <= char <= "\udfff" for char in value):
        raise ValueError(f"{name} must contain only Unicode scalar values")


def _bound(name: str, value: int) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


def _charge(strings: Iterable[str], remaining: int) -> int:
    for value in strings:
        if len(value) > remaining:
            raise ValueError("skill metadata exceeds byte allowance")
        for start in range(0, len(value), 4096):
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


def list_skills(
    provider: SkillProvider, *, scope: str, max_skills: int = 100,
    max_metadata_bytes: int = 65_536,
) -> tuple[SkillDescriptor, ...]:
    """Inspect a bounded, scope-specific catalogue; never acquire or activate it.

    Different revisions remain separate entries. Duplicate pins are ambiguous.
    Limits count all returned descriptors and their UTF-8 string fields.
    Release the obtained iterator synchronously before returning or raising.
    """
    _bound("max_skills", max_skills)
    _bound("max_metadata_bytes", max_metadata_bytes)
    return _inspect_catalogue(
        provider, scope=scope, applicability=None, max_scanned=max_skills,
        max_skills=max_skills, max_metadata_bytes=max_metadata_bytes,
    )


def discover_skills(
    provider: SkillProvider, *, scope: str, applicability: str,
    max_scanned: int = 100, max_skills: int = 100,
    max_metadata_bytes: int = 65_536,
) -> tuple[SkillDescriptor, ...]:
    """Discover exact-tag descriptors without reading procedural contents.

    Validate and charge every scanned entry, including nonmatches. Scan and
    matching-result limits are independent; overflow rejects the whole result.
    Preserve catalogue order and opaque revisions without ranking or activation.
    Iterator ownership and synchronous cleanup match list_skills.
    """
    _bound("max_scanned", max_scanned)
    _bound("max_skills", max_skills)
    _bound("max_metadata_bytes", max_metadata_bytes)
    _name("applicability", applicability)
    return _inspect_catalogue(
        provider, scope=scope, applicability=applicability, max_scanned=max_scanned,
        max_skills=max_skills, max_metadata_bytes=max_metadata_bytes,
    )


def _inspect_catalogue(
    provider: SkillProvider, *, scope: str, applicability: str | None,
    max_scanned: int, max_skills: int, max_metadata_bytes: int,
) -> tuple[SkillDescriptor, ...]:
    _name("scope", scope)
    _name("provider identity", provider.identity)
    descriptors: list[SkillDescriptor] = []
    seen: set[tuple[str, str, str]] = set()
    scanned = 0
    remaining = max_metadata_bytes
    catalogue = provider.list(scope)
    iterator = iter(catalogue)
    inspection_error: BaseException | None = None
    try:
        while True:
            try:
                descriptor = next(iterator)
            except StopIteration:
                break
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
            remaining = _charge(_descriptor_strings(descriptor), remaining)
            seen.add(pin)
            if applicability is None or applicability in descriptor.applicability:
                if len(descriptors) >= max_skills:
                    raise ValueError("catalogue exceeds max_skills")
                descriptors.append(descriptor)
        return tuple(descriptors)
    except BaseException as error:
        inspection_error = error
        raise
    finally:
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
                # Keep inspection primary while exposing a failed local release.
                raise inspection_error from cleanup_error
            raise


def acquire_skill(
    provider: SkillProvider, descriptor: SkillDescriptor, *, applicability: str,
    max_records: int = 100, max_bytes: int = 1_000_000,
) -> Skill:
    """Read exactly a caller-chosen descriptor, preserving all original records.

    Applicability is exact tag membership, not semantic suitability or authority.
    max_records includes the procedural record and every supporting record.
    max_bytes counts all retained string metadata and complete record text in
    strict UTF-8, excluding container/framing overhead. Nothing is truncated.
    Provider failures propagate; no retry, latest-version fallback or execution
    follows acquisition. Adapter I/O/allocations are outside these result limits.
    """
    _bound("max_records", max_records)
    _bound("max_bytes", max_bytes)
    _name("applicability", applicability)
    if not isinstance(descriptor, SkillDescriptor):
        raise TypeError("descriptor must be a SkillDescriptor")
    if descriptor.provider != provider.identity:
        raise ValueError("selected provider identity mismatch")
    if applicability not in descriptor.applicability:
        raise InapplicableSkillError("skill does not declare the requested applicability")
    remaining = _charge(_descriptor_strings(descriptor), max_bytes)
    if max_records == 0:
        raise ValueError("skill exceeds max_records")
    skill = provider.read(descriptor.source)
    if not isinstance(skill, Skill):
        raise TypeError("provider must return a Skill")
    if skill.descriptor != descriptor:
        raise StaleSourceError("selected skill descriptor changed; inspect the catalogue")
    if len(skill.supporting) >= max_records:
        raise ValueError("skill exceeds max_records")
    for record in skill.supporting:
        remaining = _charge(_source_strings(record.source), remaining)
    records = (skill.record, *skill.supporting)
    # Use the existing selector for revision ambiguity, exact original ranges,
    # strict text encoding and aggregate body admission, without promoting roles.
    select_records(
        records,
        (RecordSelection(r.source.scope, r.source.key, r.source.revision, 0, len(r.text))
         for r in records),
        max_records=max_records, max_selections=max_records, max_selected_bytes=remaining,
    )
    return skill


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
    """Read a dedicated, bounded skill archive anew at each list/read boundary.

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
