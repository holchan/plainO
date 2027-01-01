"""Bounded JSONL storage of caller-selected original evidence, without activation."""

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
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


@dataclass(frozen=True, slots=True)
class TranscriptMetadata:
    """Original record metadata only; no payload or instruction authority."""

    identity: str
    kind: str
    role: str
    order: int
    state: str
    sha256: str | None = None


@dataclass(frozen=True, slots=True)
class TranscriptContinuation:
    """Literal file SHA-256 and zero-based next evidence position."""

    revision: str
    position: int


@dataclass(frozen=True, slots=True)
class TranscriptPage:
    """Validated metadata in file order with an explicit optional continuation."""

    records: tuple[TranscriptMetadata, ...]
    revision: str
    metadata_bytes: int
    continuation: TranscriptContinuation | None


@dataclass(frozen=True, slots=True)
class ExportedAttempt:
    """Pointers to original events, not an assessment of the effect."""

    effect_id: str
    call_id: str
    call_type: str | None
    attempt_identity: str
    observation_identity: str | None


@dataclass(frozen=True, slots=True)
class ExportedTurn:
    """One turn's metadata at a specific literal export revision."""

    session_id: str
    turn_id: str
    revision: str
    proposal_identity: str
    publication_identity: str | None
    attempts: tuple[ExportedAttempt, ...]
    metadata_bytes: int

    @property
    def unpaired_attempt_identities(self) -> tuple[str, ...]:
        return tuple(attempt.attempt_identity for attempt in self.attempts
                     if attempt.observation_identity is None)


@dataclass(frozen=True, slots=True)
class PublishedTextHit:
    """A decoded speaker range pinned to its export and original receipt body."""

    revision: str
    session_id: str
    identity: str
    parent_sha256: str
    index: int
    role: str
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class PublishedTextResult:
    hits: tuple[PublishedTextHit, ...]
    truncated: bool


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


def _encode(value: object, maximum: int, *,
            overflow_message: str = "record exceeds max_record_bytes") -> bytes:
    encoded = bytearray()
    try:
        for part in _ENCODER.iterencode(value):
            if len(part) > maximum - len(encoded) - 1:
                raise TranscriptError(overflow_message)
            encoded.extend(part.encode("utf-8"))
            if len(encoded) + 1 > maximum:
                raise TranscriptError(overflow_message)
    except (ValueError, UnicodeEncodeError, RecursionError) as error:
        if isinstance(error, TranscriptError):
            raise
        raise TranscriptError("record cannot be encoded as strict UTF-8 JSON") from None
    encoded.append(10)
    return bytes(encoded)


def _unsigned_record(evidence: Evidence) -> dict:
    return {name: getattr(evidence, name) for name in _FIELDS}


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
    record = _unsigned_record(evidence)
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


def _validated_records(stream, limits: Limits, cancellation: CancellationToken | None,
                       digest=None) -> Iterator[Evidence]:
    """Shared wire validation; callers must exhaust before releasing results."""
    seen: set[str] = set()
    total = 0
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
        if digest is not None:
            digest.update(line)
        value = _decode(line)
        del line
        _checkpoint(cancellation)
        if line_number == 1:
            if (set(value) != set(_HEADER)
                    or value.get("format") != _HEADER["format"]):
                raise TranscriptError("invalid transcript header")
            if type(value["version"]) is not int or value["version"] != 1:
                raise TranscriptError("unsupported transcript version; expected 1")
            _checkpoint(cancellation)
            continue
        if len(seen) >= limits.max_records:
            raise TranscriptError("transcript exceeds max_records")
        if set(value) not in (_FIELDS, _FIELDS | {"sha256"}):
            raise TranscriptError("invalid evidence fields")
        if "sha256" in value and value["sha256"] is None:
            raise TranscriptError("sha256 cannot be null; omit it for unhashed evidence")
        evidence = Evidence(**value)
        del value
        _checkpoint(cancellation)
        _record(evidence, limits.max_record_bytes, False)
        _checkpoint(cancellation)
        if evidence.identity in seen:
            raise TranscriptError("duplicate evidence identity")
        seen.add(evidence.identity)
        yield evidence
        del evidence
    _checkpoint(cancellation)
    if line_number == 0:
        raise TranscriptError("missing transcript header")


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
    with open(path, "rb") as stream:
        result = tuple(_validated_records(stream, limits, cancellation))
    _checkpoint(cancellation)
    return result


def _file_stamp(status: os.stat_result) -> tuple[int, ...]:
    return (status.st_dev, status.st_ino, status.st_size,
            status.st_mtime_ns, status.st_ctime_ns)


@contextmanager
def _stable_reader(named_path: Path, cancellation: CancellationToken | None,
                   operation: str):
    """Check the open handle and named path against their own initial stamps."""
    changed = f"transcript changed during {operation}; restart browsing"
    _checkpoint(cancellation)
    with open(named_path, "rb") as stream:
        stamp = _file_stamp(os.fstat(stream.fileno()))
        path_stamp = _file_stamp(named_path.stat())
        # Windows fstat/stat may expose different ctime semantics. Compare
        # each timestamp source to itself, and shared identity fields together.
        if path_stamp[:4] != stamp[:4]:
            raise TranscriptError(changed)
        yield stream
        if _file_stamp(os.fstat(stream.fileno())) != stamp:
            raise TranscriptError(changed)
    _checkpoint(cancellation)
    try:
        current_path_stamp = _file_stamp(named_path.stat())
    except FileNotFoundError:
        raise TranscriptError(changed) from None
    if current_path_stamp != path_stamp:
        raise TranscriptError(changed)


def browse_jsonl(
    path: str | os.PathLike[str], *, limits: Limits, page_count: int,
    max_metadata_bytes: int, continuation: TranscriptContinuation | None = None,
    cancellation: CancellationToken | None = None,
) -> TranscriptPage:
    """Validate the entire named file and return bounded metadata, never bodies.

    Metadata bytes sum compact strict UTF-8 JSON objects, each including an LF,
    with sorted keys and absent sha256 omitted. Continuations pin all literal
    file bytes, including wire whitespace. File identity/size/time checks detect
    local changes during scanning; this is not an authenticated snapshot.
    """
    _checkpoint(cancellation)
    _limits(limits)
    for name, value in (("page_count", page_count),
                        ("max_metadata_bytes", max_metadata_bytes)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if continuation is not None:
        if not isinstance(continuation, TranscriptContinuation):
            raise TypeError("continuation must be a TranscriptContinuation or None")
        if (type(continuation.revision) is not str
                or re.fullmatch(r"[0-9a-f]{64}", continuation.revision) is None
                or type(continuation.position) is not int or continuation.position < 0):
            raise ValueError("continuation requires a SHA-256 revision and nonnegative position")
    named_path = Path(path).absolute()
    start = continuation.position if continuation is not None else 0
    records: list[TranscriptMetadata] = []
    metadata_bytes = count = 0
    full = oversized = False
    digest = hashlib.sha256()
    with _stable_reader(named_path, cancellation, "browse") as stream:
        for evidence in _validated_records(stream, limits, cancellation, digest):
            position = count
            count += 1
            if position >= start and not full:
                value = {name: getattr(evidence, name) for name in _FIELDS - {"content"}}
                if evidence.sha256 is not None:
                    value["sha256"] = evidence.sha256
                # A canonical metadata line is no larger than its validated
                # full record's canonical encoding plus framing.
                size = len(_encode(value, limits.max_record_bytes))
                if len(records) == page_count or size > max_metadata_bytes - metadata_bytes:
                    full = True
                    oversized = not records
                else:
                    records.append(TranscriptMetadata(**value))
                    metadata_bytes += size
                del value
            del evidence
            _checkpoint(cancellation)
    revision = digest.hexdigest()
    if continuation is not None and continuation.revision != revision:
        raise TranscriptError("transcript revision changed; restart browsing")
    if start > count:
        raise TranscriptError("continuation position exceeds transcript record count")
    if oversized:
        raise TranscriptError("next metadata record exceeds max_metadata_bytes; increase the allowance")
    next_position = start + len(records)
    following = TranscriptContinuation(revision, next_position) if next_position < count else None
    result = TranscriptPage(tuple(records), revision, metadata_bytes, following)
    _checkpoint(cancellation)
    return result


def select_jsonl(
    path: str | os.PathLike[str], *, limits: Limits, identities: tuple[str, ...],
    expected_revision: str, max_selected_count: int, max_selected_bytes: int,
    cancellation: CancellationToken | None = None,
) -> tuple[Evidence, ...]:
    """Read selected originals in requested order after full pinned validation.

    Selection bytes sum canonical full record encodings, including optional
    stored hashes and one framing LF per record. Unselected bodies are scanned
    but not retained. An empty selection still validates the entire revision.
    No history, instructions, effects or context are installed or activated.
    """
    _checkpoint(cancellation)
    _limits(limits)
    for name, value in (("max_selected_count", max_selected_count),
                        ("max_selected_bytes", max_selected_bytes)):
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    _require_revision(expected_revision)
    if type(identities) is not tuple:
        raise TypeError("identities must be a tuple")
    if len(identities) > max_selected_count:
        raise TranscriptError("selection exceeds max_selected_count")
    if len(identities) > limits.max_records:
        raise TranscriptError("selection exceeds max_records")
    requested: set[str] = set()
    for identity in identities:
        _checkpoint(cancellation)
        if type(identity) is not str or not identity or identity.isspace():
            raise ValueError("identities must contain nonempty Unicode strings")
        _check_json(identity, limits.max_record_bytes)
        if identity in requested:
            raise ValueError("identities must be unique")
        requested.add(identity)
    _checkpoint(cancellation)
    named_path = Path(path).absolute()
    selected: dict[str, Evidence] = {}
    selected_bytes = 0
    digest = hashlib.sha256()
    with _stable_reader(named_path, cancellation, "selection") as stream:
        for evidence in _validated_records(stream, limits, cancellation, digest):
            _checkpoint(cancellation)
            if evidence.identity in requested:
                record = _unsigned_record(evidence)
                if evidence.sha256 is not None:
                    record["sha256"] = evidence.sha256
                _checkpoint(cancellation)
                selected_bytes += len(_encode(
                    record, max_selected_bytes - selected_bytes,
                    overflow_message="selection exceeds max_selected_bytes"))
                del record
                _checkpoint(cancellation)
                selected[evidence.identity] = evidence
            del evidence
            _checkpoint(cancellation)
    if digest.hexdigest() != expected_revision:
        raise TranscriptError("transcript revision changed; restart browsing")
    if len(selected) != len(identities):
        raise TranscriptError("selected evidence identity not found")
    result = tuple(selected[identity] for identity in identities)
    _checkpoint(cancellation)
    return result


def _require_revision(expected_revision: str) -> None:
    if (type(expected_revision) is not str
            or re.fullmatch(r"[0-9a-f]{64}", expected_revision) is None):
        raise ValueError("expected_revision must contain 64 lowercase hexadecimal digits")


def _speaker_matches(
    evidence: Evidence, session_id: str, max_receipt_bytes: int, role: str, literal: str,
    cancellation: CancellationToken | None,
) -> Iterator[tuple[str, int, int, int]]:
    """Validate one candidate, then yield only ranges in admitted dialogue."""
    if (evidence.kind, evidence.role, evidence.state) != ("message", "assistant", "recorded"):
        return
    envelope = evidence.content
    if not evidence.identity.startswith("message:") and not (
            isinstance(envelope, dict) and "message_id" in envelope):
        return
    if not isinstance(envelope, dict) or set(envelope) != {"message_id", "session_id", "content"}:
        raise TranscriptError("invalid recorded assistant envelope")
    message_id = envelope["message_id"]
    body = envelope["content"]
    if (type(message_id) is not int or message_id <= 0 or evidence.order != message_id
            or evidence.identity != f"message:{message_id}" or type(body) is not str):
        raise TranscriptError("invalid recorded assistant envelope")
    if type(envelope["session_id"]) is not str or envelope["session_id"] != session_id:
        raise TranscriptError("recorded message session mismatch")
    if not body.lstrip(" \t\r\n").startswith("{"):
        return
    if len(body) > max_receipt_bytes:
        raise TranscriptError("receipt exceeds max_receipt_bytes")
    encoded = body.encode("utf-8")
    if len(encoded) > max_receipt_bytes:
        raise TranscriptError("receipt exceeds max_receipt_bytes")
    from .session import prepare_conversation_history

    row = {"role": "assistant", "content": body}
    try:
        messages = prepare_conversation_history((row,))
    except ValueError:
        raise TranscriptError("invalid published conversation receipt") from None
    if messages == [row]:
        return
    parent_sha256 = hashlib.sha256(encoded).hexdigest()
    for index, message in enumerate(messages):
        _checkpoint(cancellation)
        if message["role"] != role:
            continue
        offset = 0
        while (start := message["content"].find(literal, offset)) != -1:
            _checkpoint(cancellation)
            offset = start + len(literal)
            yield parent_sha256, index, start, offset


def find_published_text(
    path: str | os.PathLike[str], *, limits: Limits, expected_revision: str,
    expected_session_id: str, role: str, literal: str, max_hits: int,
    max_receipt_bytes: int, cancellation: CancellationToken | None = None,
) -> PublishedTextResult:
    """Locate non-overlapping speaker text without acquiring or activating it.

    Offsets count Unicode code points in one decoded message. A full result
    still requires admission of all remaining receipts and the literal file pin.
    """
    _checkpoint(cancellation)
    _limits(limits)
    _require_revision(expected_revision)
    for name, value in (("max_hits", max_hits), ("max_receipt_bytes", max_receipt_bytes)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if type(role) is not str or role not in ("user", "assistant"):
        raise ValueError("role must be user or assistant")
    if type(expected_session_id) is not str or not expected_session_id.strip():
        raise ValueError("expected_session_id must be a nonempty Unicode string")
    if type(literal) is not str or not literal:
        raise ValueError("literal must be a nonempty Unicode string")
    _check_json(expected_session_id, limits.max_record_bytes)
    _check_json(literal, min(limits.max_record_bytes, max_receipt_bytes))

    hits = []
    truncated = False
    digest = hashlib.sha256()
    with _stable_reader(Path(path).absolute(), cancellation, "dialogue search") as stream:
        for evidence in _validated_records(stream, limits, cancellation, digest):
            for parent_sha256, index, start, end in _speaker_matches(
                evidence, expected_session_id, max_receipt_bytes, role, literal, cancellation,
            ):
                if len(hits) == max_hits:
                    truncated = True
                    break
                hits.append(PublishedTextHit(expected_revision, expected_session_id,
                                             evidence.identity, parent_sha256, index, role, start, end))
            del evidence
    if digest.hexdigest() != expected_revision:
        raise TranscriptError("transcript revision changed; restart browsing")
    result = PublishedTextResult(tuple(hits), truncated)
    _checkpoint(cancellation)
    return result


def _nonblank(value: object) -> bool:
    return type(value) is str and bool(value.strip())


def _publication_digest(value: dict, maximum: int) -> bytes:
    _check_json(value, maximum)
    return hashlib.sha256(_encode(value, maximum)).digest()


def _store_events(records: Iterable[Evidence], session_id: str, maximum: int) -> Iterator[Evidence]:
    last_message = last_event = 0
    assistant_receipts = hashlib.sha256()
    publications = hashlib.sha256()
    for record in records:
        content = record.content
        if type(content) is not dict or content.get("session_id") != session_id:
            raise TranscriptError("invalid store envelope or session mismatch")
        if record.kind == "message":
            if (last_event or record.order <= last_message
                    or record.identity != f"message:{record.order}"
                    or record.state != "recorded" or record.role not in ("user", "assistant")
                    or set(content) != {"message_id", "session_id", "content"}
                    or type(content["message_id"]) is not int or content["message_id"] != record.order
                    or type(content["content"]) is not str):
                raise TranscriptError("invalid store message envelope or order")
            last_message = record.order
            if record.role == "assistant":
                receipt = _decode(content["content"].encode("utf-8"))
                assistant_receipts.update(_publication_digest(receipt, maximum))
                del receipt
        else:
            if (record.kind != "event" or record.role != "store" or record.order <= last_event
                    or record.identity != f"event:{record.order}"
                    or set(content) != {"event_id", "session_id", "turn_id", "effect_id", "data"}
                    or type(content["event_id"]) is not int or content["event_id"] != record.order
                    or not _nonblank(content["turn_id"]) or type(content["data"]) is not dict):
                raise TranscriptError("invalid store event envelope or order")
            last_event = record.order
            if record.state == "published":
                publications.update(_publication_digest(content["data"], maximum))
            yield record
        del record, content
    if assistant_receipts.digest() != publications.digest():
        raise TranscriptError("store publication receipts do not match assistant messages")


def _check_attempt(data: dict) -> None:
    if (not _nonblank(data.get("call_id")) or not _nonblank(data.get("name"))
            or type(data.get("arguments")) not in (str, dict)
            or (data.get("type") is not None and not _nonblank(data["type"]))):
        raise TranscriptError("invalid store attempt call")


def _turn_links(
    events: Iterable[Evidence], turn_id: str, max_attempts: int,
) -> tuple[str | None, str | None, tuple[ExportedAttempt, ...]]:
    """Validate every lifecycle, retaining call metadata only for the chosen turn."""
    pending: dict[str, int] = {}
    published: set[str] = set()
    owners: dict[str, str | None] = {}
    attempts: dict[str, ExportedAttempt] = {}
    proposal = publication = None
    for event in events:
        owner = event.content["turn_id"]
        effect = event.content["effect_id"]
        if owner in published:
            raise TranscriptError("event after store publication")
        if event.state == "proposal":
            if effect is not None or owner in pending:
                raise TranscriptError("invalid or duplicate store proposal")
            pending[owner] = 0
            if owner == turn_id:
                proposal = event.identity
        elif owner not in pending:
            raise TranscriptError("store event without proposal")
        elif event.state == "published":
            if effect is not None or pending[owner]:
                raise TranscriptError("inconsistent store publication")
            published.add(owner)
            if owner == turn_id:
                publication = event.identity
        elif not _nonblank(effect):
            raise TranscriptError("invalid store effect identity")
        elif event.state == "attempt":
            if effect in owners:
                raise TranscriptError("duplicate store effect")
            _check_attempt(event.content["data"])
            owners[effect] = owner
            pending[owner] += 1
            if owner == turn_id:
                if len(attempts) >= max_attempts:
                    raise TranscriptError("turn exceeds max_attempts")
                call = event.content["data"]
                attempts[effect] = ExportedAttempt(effect, call["call_id"], call.get("type"),
                                                   event.identity, None)
                del call
        elif event.state == "observation":
            if owners.get(effect) != owner:
                raise TranscriptError("orphaned or duplicate store observation")
            owners[effect] = None
            pending[owner] -= 1
            if owner == turn_id:
                attempts[effect] = replace(attempts[effect], observation_identity=event.identity)
        else:
            raise TranscriptError("invalid store event state")
        del event
    return proposal, publication, tuple(attempts.values())


def inspect_exported_turn(
    path: str | os.PathLike[str], *, limits: Limits, expected_revision: str,
    session_id: str, turn_id: str, max_attempts: int, max_metadata_bytes: int,
    cancellation: CancellationToken | None = None,
) -> ExportedTurn:
    """Locate attempts and their observations in one pinned TurnStore export.

    Charge one compact UTF-8 JSON line for the turn identifiers and revision,
    then one per attempt, including nulls and each LF. No recovery is performed.
    """
    _checkpoint(cancellation)
    _limits(limits)
    _require_revision(expected_revision)
    for name, value in (("session_id", session_id), ("turn_id", turn_id)):
        if not _nonblank(value):
            raise ValueError(f"{name} must be a nonblank string")
        _check_json(value, limits.max_record_bytes)
    for name, value in (("max_attempts", max_attempts), ("max_metadata_bytes", max_metadata_bytes)):
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    digest = hashlib.sha256()
    with _stable_reader(Path(path).absolute(), cancellation, "turn inspection") as stream:
        records = _validated_records(stream, limits, cancellation, digest)
        proposal, publication, attempts = _turn_links(
            _store_events(records, session_id, limits.max_record_bytes), turn_id, max_attempts)
    if digest.hexdigest() != expected_revision:
        raise TranscriptError("transcript revision changed; restart browsing")
    if proposal is None:
        raise TranscriptError("exported turn not found")
    header = dict(session_id=session_id, turn_id=turn_id, revision=expected_revision,
                  proposal_identity=proposal, publication_identity=publication)
    overflow = "turn exceeds max_metadata_bytes"
    size = len(_encode(header, max_metadata_bytes, overflow_message=overflow))
    for attempt in attempts:
        _checkpoint(cancellation)
        size += len(_encode(asdict(attempt), max_metadata_bytes - size, overflow_message=overflow))
    _checkpoint(cancellation)
    return ExportedTurn(**header, attempts=attempts, metadata_bytes=size)
