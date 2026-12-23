"""Explicit acquisition of exported conversation messages as pinned originals."""

from dataclasses import dataclass
import hashlib
from os import PathLike, fspath
import re

from .context import Record, Source
from .evidence_store import EvidenceStore
from .transcript import Evidence, Limits, import_jsonl, select_jsonl


class TranscriptMemoryError(ValueError):
    """Invalid selection, exported message or allowance; no payload in errors."""


@dataclass(frozen=True, slots=True)
class TranscriptAcquisition:
    """Exact pins in selection order and the number of newly archived originals."""

    sources: tuple[Source, ...]
    inserted_count: int


def _name(value: object) -> bool:
    return (type(value) is str and bool(value.strip())
            and not any("\ud800" <= char <= "\udfff" for char in value))


def _message(envelope: Evidence, expected_session_id: str) -> str:
    content = envelope.content
    if (envelope.kind != "message" or envelope.state != "recorded"
            or envelope.role not in ("user", "assistant")
            or type(content) is not dict
            or set(content) != {"message_id", "session_id", "content"}):
        raise TranscriptMemoryError("invalid selected message envelope")
    message_id = content["message_id"]
    if (type(message_id) is not int or message_id <= 0
            or envelope.identity != f"message:{message_id}"
            or envelope.order != message_id
            or type(content["session_id"]) is not str
            or type(content["content"]) is not str):
        raise TranscriptMemoryError("invalid selected message envelope")
    if content["session_id"] != expected_session_id:
        raise TranscriptMemoryError("selected message session mismatch")
    return content["content"]


def import_messages(
    archive: EvidenceStore,
    path: str | PathLike[str],
    *,
    expected_session_id: str,
    selected_identities: tuple[str, ...],
    limits: Limits,
    max_selected_count: int,
    max_selected_body_bytes: int,
    expected_revision: str | None = None,
    max_selected_record_bytes: int | None = None,
) -> TranscriptAcquisition:
    """Validate one entire named transcript, then archive one selected batch.

    Configuration and all selection identities are admitted before file/storage
    access. Selected bodies are charged in full as strict UTF-8, even on repeat
    imports. Metadata is excluded from this body allowance and bounded by the
    transcript limits. Empty selection still validates the file but writes nothing.
    No context preparation, index rebuild, instruction adoption or work submission
    occurs. Filesystem, transcript and archive errors propagate without retries.

    Passing both expected_revision and max_selected_record_bytes pins this import
    to the exact browsed export revision via select_jsonl, including its full-file
    validation and independent selected-envelope byte bound. They must be supplied
    as a pair; omitting both keeps the deliberate unpinned import behavior.
    """
    pinned = expected_revision is not None or max_selected_record_bytes is not None
    if pinned and (expected_revision is None or max_selected_record_bytes is None):
        raise TranscriptMemoryError(
            "expected_revision and max_selected_record_bytes must be supplied together"
        )
    if pinned:
        if (type(expected_revision) is not str
                or re.fullmatch(r"[0-9a-f]{64}", expected_revision) is None):
            raise TranscriptMemoryError(
                "expected_revision must contain 64 lowercase hexadecimal digits"
            )
        if type(max_selected_record_bytes) is not int or max_selected_record_bytes < 0:
            raise TranscriptMemoryError(
                "max_selected_record_bytes must be a nonnegative integer"
            )
    if not isinstance(archive, EvidenceStore):
        raise TypeError("archive must be an EvidenceStore")
    if not isinstance(limits, Limits):
        raise TypeError("limits must be Limits")
    for name, value in (("max_selected_count", max_selected_count),
                        ("max_selected_body_bytes", max_selected_body_bytes)):
        if type(value) is not int or value < 0:
            raise TranscriptMemoryError(f"{name} must be a nonnegative integer")
    if not _name(expected_session_id):
        raise TranscriptMemoryError("expected_session_id must be a nonempty Unicode string")
    if type(selected_identities) is not tuple:
        raise TypeError("selected_identities must be a tuple")
    if len(selected_identities) > max_selected_count:
        raise TranscriptMemoryError("selection exceeds max_selected_count")
    selected = set()
    for identity in selected_identities:
        if (type(identity) is not str
                or re.fullmatch(r"message:[1-9][0-9]*", identity) is None):
            raise TranscriptMemoryError("invalid selected message identity")
        if identity in selected:
            raise TranscriptMemoryError("duplicate selected message identity")
        selected.add(identity)
    named_path = fspath(path)
    if not _name(named_path):
        raise TranscriptMemoryError("path must name a Unicode transcript file")

    if pinned:
        chosen = select_jsonl(
            named_path,
            limits=limits,
            identities=selected_identities,
            expected_revision=expected_revision,
            max_selected_count=max_selected_count,
            max_selected_bytes=max_selected_record_bytes,
        )
    else:
        envelopes = import_jsonl(named_path, limits=limits)
        chosen = {item.identity: item for item in envelopes if item.identity in selected}
        if len(chosen) != len(selected):
            raise TranscriptMemoryError("selected message is missing")
    records = []
    body_bytes = 0
    for identity in selected_identities:
        envelope = (chosen[selected_identities.index(identity)] if pinned
                    else chosen[identity])
        text = _message(envelope, expected_session_id)
        encoded = text.encode("utf-8", errors="strict")
        body_bytes += len(encoded)
        if body_bytes > max_selected_body_bytes:
            raise TranscriptMemoryError("selection exceeds max_selected_body_bytes")
        source = Source(expected_session_id, identity,
                        hashlib.sha256(encoded).hexdigest(), envelope.role)
        records.append(Record(source, text))
    inserted = archive.archive(records) if records else 0
    return TranscriptAcquisition(tuple(record.source for record in records), inserted)


__all__ = ["TranscriptAcquisition", "TranscriptMemoryError", "import_messages"]
