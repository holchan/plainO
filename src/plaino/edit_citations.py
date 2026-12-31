"""Select one applied replacement from two explicitly supplied file originals."""

import hashlib
import sys

from .context import Passage, Record, select
from .file_memory import FileSelection


def _integer(value: int) -> bool:
    return type(value) is int and 0 <= value <= sys.maxsize


def _text(value: str) -> bool:
    return (type(value) is str and bool(value.strip())
            and not any("\ud800" <= char <= "\udfff" for char in value))


def _original(record: Record, remaining: int) -> tuple[str, int]:
    if not isinstance(record, Record) or record.source.role != "tool":
        raise ValueError("each original must be a tool-origin Record")
    source = record.source
    if not all(_text(value) for value in (source.scope, source.key, source.revision)):
        raise ValueError("invalid original identity")
    FileSelection(source.key, source.revision)
    digest = hashlib.sha256()
    size = 0
    for offset in range(0, len(record.text), 4096):
        try:
            chunk = record.text[offset:offset + 4096].encode("utf-8")
        except UnicodeEncodeError:
            raise ValueError("original must be strict UTF-8") from None
        size += len(chunk)
        if size > remaining:
            raise ValueError("aggregate source byte limit exceeded")
        digest.update(chunk)
    revision = "sha256:" + digest.hexdigest()
    if revision != source.revision:
        raise ValueError("original revision does not match its bytes")
    return revision, size


def _edits(value: list, max_edits: int, max_source_bytes: int) -> None:
    if type(value) is not list or not 0 < len(value) <= max_edits:
        raise ValueError("invalid edit count")
    for edit in value:
        if (type(edit) is not dict
                or set(edit) != {"start", "end", "expected", "replacement"}
                or not all(_integer(edit[key]) for key in ("start", "end"))
                or any(type(edit[key]) is not str or len(edit[key]) > max_source_bytes
                       for key in ("expected", "replacement"))):
            raise ValueError("malformed edit")


def select_applied_change(
    before: Record,
    after: Record,
    receipt: dict,
    *,
    operation_id: str,
    edit_index: int,
    max_edits: int,
    max_source_bytes: int,
    max_selected_bytes: int,
) -> tuple[Passage, Passage]:
    """Verify the whole application and return (before passage, after passage).

    Ranges are half-open Python character offsets. Limits are mandatory finite
    nonnegative integers, bounded by sys.maxsize; selected bytes charge both
    sides. Invalid or inconsistent evidence raises ValueError, returning neither
    passage. This pure operation does not authenticate a receipt, read live
    files, archive evidence, grant permission or submit conversation context.
    """
    if not all(_integer(value) for value in (
        edit_index, max_edits, max_source_bytes, max_selected_bytes,
    )) or not _text(operation_id):
        raise ValueError("invalid operation, index or limits")
    old_revision, old_bytes = _original(before, max_source_bytes)
    new_revision, new_bytes = _original(after, max_source_bytes - old_bytes)
    if before.source.scope != after.source.scope or before.source.key != after.source.key:
        raise ValueError("originals must identify the same scoped file")
    required = {"operation_id", "path", "old_revision", "new_revision", "edits",
                "applied_edits", "requires_readback", "status", "observed_source"}
    if (type(receipt) is not dict or not required <= receipt.keys()
            or receipt.keys() - required - {"error"}
            or not _text(receipt["operation_id"]) or receipt["operation_id"] != operation_id
            or receipt["status"] != "applied" or receipt["requires_readback"] is not False
            or receipt.get("error") is not None
            or str.__eq__(before.source.key, receipt["path"]) is not True
            or receipt["old_revision"] != old_revision or receipt["new_revision"] != new_revision):
        raise ValueError("receipt is not a matching completed application")
    observed = receipt["observed_source"]
    if (type(observed) is not dict
            or set(observed) != {"path", "identity", "revision", "encoding", "bytes", "characters"}
            or str.__eq__(after.source.key, observed["path"]) is not True
            or not _text(observed["identity"])
            or observed["revision"] != new_revision or observed["encoding"] != "utf-8"
            or not all(_integer(observed[key]) for key in ("bytes", "characters"))
            or observed["bytes"] != new_bytes or observed["characters"] != len(after.text)):
        raise ValueError("inconsistent observed source")
    edits = receipt["edits"]
    _edits(edits, max_edits, max_source_bytes)
    _edits(receipt["applied_edits"], max_edits, max_source_bytes)
    if edits != receipt["applied_edits"] or edit_index >= len(edits):
        raise ValueError("applied edits or selected index do not match")
    old_cursor = new_cursor = 0
    previous_start = -1
    selected_range = None
    for index, edit in enumerate(edits):
        start, end = edit["start"], edit["end"]
        if (not old_cursor <= start <= end <= len(before.text) or start <= previous_start
                or before.text[start:end] != edit["expected"]):
            raise ValueError("invalid original edit range, order or expected text")
        gap = before.text[old_cursor:start]
        replacement = edit["replacement"]
        new_start = new_cursor + len(gap)
        new_end = new_start + len(replacement)
        if (after.text[new_cursor:new_start] != gap
                or new_end > len(after.text) or after.text[new_start:new_end] != replacement):
            raise ValueError("after original does not reconstruct the applied edits")
        if index == edit_index:
            selected_range = (start, end, new_start, new_end)
        old_cursor, new_cursor, previous_start = end, new_end, start
    if after.text[new_cursor:] != before.text[old_cursor:]:
        raise ValueError("after original has a conflicting suffix")
    start, end, new_start, new_end = selected_range
    selected_bytes = (len(before.text[start:end].encode("utf-8"))
                      + len(after.text[new_start:new_end].encode("utf-8")))
    if selected_bytes > max_selected_bytes:
        raise ValueError("aggregate selected byte limit exceeded")
    return (select(before, start=start, end=end), select(after, start=new_start, end=new_end))
