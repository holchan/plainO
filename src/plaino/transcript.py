"""Bounded JSONL storage of caller-selected original evidence, without activation."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
import hashlib
import hmac
import inspect
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile

from .cancellation import CancellationToken


_HEADER = {"format": "plaino.transcript", "version": 1}
_FIELDS = {"identity", "kind", "role", "order", "state", "content"}
_ENCODER = json.JSONEncoder(ensure_ascii=False, allow_nan=False, sort_keys=True,
                            separators=(",", ":"))
_MAX_DEPTH = 64


class TranscriptError(ValueError):
    """Invalid or over-budget transcript; messages never include evidence text."""


@dataclass(frozen=True, slots=True)
class Limits:
    """Required limits on records, total file bytes and bytes per JSONL line."""

    max_records: int
    max_bytes: int
    max_record_bytes: int

    def __post_init__(self) -> None:
        for name in ("max_records", "max_bytes", "max_record_bytes"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")


@dataclass(frozen=True, slots=True)
class Evidence:
    """Original evidence, including opaque origin role and source state.

    Content is caller-owned strict JSON data. Freezing fields does not freeze
    nested lists/dicts; callers must not mutate inputs during an export.
    Neither role nor state grants instruction authority or permission.
    """

    identity: str
    kind: str
    role: str
    order: int
    state: str
    content: object
    sha256: str | None = None


def _check_json(value: object, budget: int, depth: int = 0) -> int:
    """Reject lossy Python values and oversized scalars before JSON encoding."""
    if depth > _MAX_DEPTH:
        raise TranscriptError("content exceeds maximum nesting depth of 64")
    if type(value) is str:
        if len(value) > budget:
            raise TranscriptError("record exceeds max_record_bytes")
        try:
            size = len(value.encode("utf-8"))
        except UnicodeEncodeError:
            raise TranscriptError("record contains invalid Unicode") from None
        budget -= size
    elif value is None or type(value) in (bool, int):
        pass
    elif type(value) is float:
        if not math.isfinite(value):
            raise TranscriptError("content contains a non-finite number")
    elif type(value) is list:
        budget -= len(value)
        if budget < 0:
            raise TranscriptError("record exceeds max_record_bytes")
        for item in value:
            budget = _check_json(item, budget, depth + 1)
    elif type(value) is dict:
        budget -= len(value)
        if budget < 0:
            raise TranscriptError("record exceeds max_record_bytes")
        for key, item in value.items():
            if type(key) is not str:
                raise TranscriptError("content object keys must be strings")
            budget = _check_json(key, budget, depth + 1)
            budget = _check_json(item, budget, depth + 1)
    else:
        raise TranscriptError("content must contain only JSON values")
    if budget < 0:
        raise TranscriptError("record exceeds max_record_bytes")
    return budget


def _encode(value: object, maximum: int) -> bytes:
    encoded = bytearray()
    try:
        for part in _ENCODER.iterencode(value):
            if len(part) > maximum - len(encoded) - 1:
                raise TranscriptError("record exceeds max_record_bytes")
            encoded.extend(part.encode("utf-8"))
            if len(encoded) + 1 > maximum:
                raise TranscriptError("record exceeds max_record_bytes")
    except (ValueError, UnicodeEncodeError, RecursionError) as error:
        if isinstance(error, TranscriptError):
            raise
        raise TranscriptError("record cannot be encoded as strict UTF-8 JSON") from None
    encoded.append(10)
    return bytes(encoded)


def _record(evidence: Evidence, maximum: int, include_hashes: bool) -> dict:
    if not isinstance(evidence, Evidence):
        raise TypeError("records must contain Evidence values")
    for name in ("identity", "role", "state"):
        value = getattr(evidence, name)
        if type(value) is not str or not value.strip():
            raise TranscriptError(f"{name} must be a nonempty string")
    if evidence.kind not in ("message", "tool", "event"):
        raise TranscriptError("kind must be message, tool or event")
    if type(evidence.order) is not int or evidence.order < 0:
        raise TranscriptError("order must be a nonnegative integer")
    record = {name: getattr(evidence, name) for name in _FIELDS}
    _check_json(record, maximum)
    if evidence.sha256 is not None or include_hashes:
        # The digest covers metadata as well as the original payload. The LF is
        # file framing, not part of the canonical JSON hash input.
        digest = hashlib.sha256(_encode(record, maximum)[:-1]).hexdigest()
        if evidence.sha256 is not None:
            if (type(evidence.sha256) is not str
                    or re.fullmatch(r"[0-9a-f]{64}", evidence.sha256) is None):
                raise TranscriptError("sha256 must contain 64 lowercase hexadecimal digits")
            if not hmac.compare_digest(evidence.sha256, digest):
                raise TranscriptError("sha256 integrity mismatch")
        record["sha256"] = digest
    return record


def _limits(limits: Limits) -> None:
    if not isinstance(limits, Limits):
        raise TypeError("limits must be a Limits value")


def _checkpoint(cancellation: CancellationToken | None) -> None:
    if cancellation is not None:
        if not isinstance(cancellation, CancellationToken):
            raise TypeError("cancellation must be a CancellationToken or None")
        cancellation.checkpoint()


def _close_input(iterator: Iterator[Evidence]) -> None:
    close = getattr(iterator, "close", None)
    if close is None:
        return
    result = close()
    if (inspect.isawaitable(result) or inspect.isgenerator(result)
            or inspect.isasyncgen(result)):
        # Fresh native objects can be disposed without executing their bodies.
        # Async generators have no synchronous close; never invoke aclose().
        if ((inspect.iscoroutine(result)
             and inspect.getcoroutinestate(result) == inspect.CORO_CREATED)
                or (inspect.isgenerator(result)
                    and inspect.getgeneratorstate(result) == inspect.GEN_CREATED)):
            try:
                result.close()
            except BaseException:
                # Disposal must not replace the fixed contract diagnostic.
                pass
        raise TypeError("transcript input cleanup must be synchronous") from None


def export_jsonl(
    records: Iterable[Evidence], path: str | os.PathLike[str], *, limits: Limits,
    include_hashes: bool = False,
    cancellation: CancellationToken | None = None,
) -> int:
    """Validate and atomically replace one file; return its evidence record count.

    Validation/iteration/write/cleanup failures leave the destination unchanged.
    The destination is made absolute before consuming caller-supplied records.
    The acquired iterator's optional synchronous close runs before replacement.
    The temporary file is flushed and fsynced before replacement. The parent
    directory must exist. Filesystem errors propagate to the caller.
    Cancellation cooperates between record operations, never during a blocking
    input pull. A request observed before replacement prevents publication;
    once replacement succeeds, the completed count is returned.
    """
    _checkpoint(cancellation)
    _limits(limits)
    if type(include_hashes) is not bool:
        raise TypeError("include_hashes must be a bool")
    header = _encode(_HEADER, limits.max_record_bytes)
    _checkpoint(cancellation)
    if len(header) > limits.max_bytes:
        raise TranscriptError("transcript exceeds max_bytes")
    destination = Path(path).absolute()
    _checkpoint(cancellation)
    temporary = None
    iterator = iter(records)
    try:
        try:
            _checkpoint(cancellation)
            with tempfile.NamedTemporaryFile(mode="wb", dir=destination.parent,
                                             prefix=".transcript-", delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(header)
                total = len(header)
                seen: set[str] = set()
                while True:
                    _checkpoint(cancellation)
                    try:
                        evidence = next(iterator)
                    except StopIteration:
                        _checkpoint(cancellation)
                        break
                    _checkpoint(cancellation)
                    if len(seen) >= limits.max_records:
                        raise TranscriptError("transcript exceeds max_records")
                    record = _record(evidence, limits.max_record_bytes, include_hashes)
                    _checkpoint(cancellation)
                    if evidence.identity in seen:
                        raise TranscriptError("duplicate evidence identity")
                    seen.add(evidence.identity)
                    _checkpoint(cancellation)
                    line = _encode(record, limits.max_record_bytes)
                    _checkpoint(cancellation)
                    total += len(line)
                    if total > limits.max_bytes:
                        raise TranscriptError("transcript exceeds max_bytes")
                    stream.write(line)
                stream.flush()
                os.fsync(stream.fileno())
                _checkpoint(cancellation)
        except BaseException as error:
            try:
                _close_input(iterator)
            except BaseException as cleanup_error:
                raise error from cleanup_error
            raise
        else:
            _close_input(iterator)
        _checkpoint(cancellation)
        os.replace(temporary, destination)
        return len(seen)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _pairs(pairs: list[tuple[str, object]]) -> dict:
    value = {}
    for key, item in pairs:
        if key in value:
            raise TranscriptError("duplicate JSON object key")
        value[key] = item
    return value


def _constant(_: str) -> None:
    raise TranscriptError("content contains a non-finite number")


def _decode(line: bytes) -> dict:
    try:
        value = json.loads(line.decode("utf-8"), object_pairs_hook=_pairs,
                           parse_constant=_constant)
    except (ValueError, RecursionError) as error:
        if isinstance(error, TranscriptError):
            raise
        raise TranscriptError("invalid UTF-8 JSON record") from None
    if type(value) is not dict:
        raise TranscriptError("each line must contain a JSON object")
    return value


def import_jsonl(
    path: str | os.PathLike[str], *, limits: Limits,
    cancellation: CancellationToken | None = None,
) -> tuple[Evidence, ...]:
    """Read only the named file, returning evidence after full validation.

    No partial result, instructions, permissions, tool execution or context
    assembly is produced. The caller owns any subsequent explicit adaptation.
    Cancellation is checked between bounded reads and record operations; no
    prefix is returned, and a blocking read is not interrupted.
    """
    _checkpoint(cancellation)
    _limits(limits)
    records: list[Evidence] = []
    seen: set[str] = set()
    total = 0
    with open(path, "rb") as stream:
        line_number = 0
        while True:
            _checkpoint(cancellation)
            # Allowances are mathematical integers; readline requires an index-
            # sized request, including when the overflow byte exceeds that size.
            read_size = min(limits.max_record_bytes + 1, limits.max_bytes - total + 1,
                            sys.maxsize)
            line = stream.readline(read_size)
            _checkpoint(cancellation)
            if not line:
                break
            line_number += 1
            total += len(line)
            if total > limits.max_bytes:
                raise TranscriptError("transcript exceeds max_bytes")
            if len(line) > limits.max_record_bytes:
                raise TranscriptError("record exceeds max_record_bytes")
            if not line.endswith(b"\n"):
                raise TranscriptError("truncated final record: LF terminator required")
            value = _decode(line)
            _checkpoint(cancellation)
            if line_number == 1:
                if (set(value) != set(_HEADER)
                        or value.get("format") != _HEADER["format"]):
                    raise TranscriptError("invalid transcript header")
                if type(value["version"]) is not int or value["version"] != 1:
                    raise TranscriptError("unsupported transcript version; expected 1")
                _checkpoint(cancellation)
                continue
            if len(records) >= limits.max_records:
                raise TranscriptError("transcript exceeds max_records")
            if set(value) not in (_FIELDS, _FIELDS | {"sha256"}):
                raise TranscriptError("invalid evidence fields")
            if "sha256" in value and value["sha256"] is None:
                raise TranscriptError("sha256 cannot be null; omit it for unhashed evidence")
            evidence = Evidence(**value)
            _checkpoint(cancellation)
            _record(evidence, limits.max_record_bytes, False)
            _checkpoint(cancellation)
            if evidence.identity in seen:
                raise TranscriptError("duplicate evidence identity")
            seen.add(evidence.identity)
            records.append(evidence)
    _checkpoint(cancellation)
    if line_number == 0:
        raise TranscriptError("missing transcript header")
    result = tuple(records)
    _checkpoint(cancellation)
    return result
