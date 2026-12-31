"""Acquire selected speakers from one reviewed journal publication."""

from contextlib import closing
import re

from .context import Record, Source
from .evidence_store import EvidenceStore, ScopeDeniedError
from .memory_context import select_published_messages
from .store import TurnStore


def _owned_message(store: TurnStore, session_id: str, message_id: int, max_bytes: int) -> dict:
    """Check the owner and read the page in one snapshot, even with nonbinary collations."""
    with closing(store._connection.cursor()) as cursor:
        cursor.execute("SAVEPOINT plaino_journal_quote")
        try:
            columns = cursor.execute("PRAGMA table_info(messages)")
            if [column["name"] for column in columns if column["pk"]] != ["message_id"]:
                raise ValueError("journal requires message_id as the sole primary key")
            owner = cursor.execute(
                "SELECT CAST(session_id AS BLOB) FROM messages "
                "WHERE message_id = ? AND typeof(session_id) = 'text'",
                (message_id,),
            ).fetchone()
            if owner is None or owner[0] != session_id.encode(store._text_encoding):
                raise ValueError("journal message not found in session")
            page = store.message_page(session_id, limit=1, max_bytes=max_bytes,
                                      after_id=message_id - 1, upper_id=message_id)
        finally:
            cursor.execute("RELEASE SAVEPOINT plaino_journal_quote")
    rows = page["rows"]
    if len(rows) != 1 or rows[0]["id"] != message_id:
        raise ValueError("journal message not found in session")
    return rows[0]


def acquire_journal_messages(
    store: TurnStore, archive: EvidenceStore, *, session_id: str, message_id: int,
    expected_receipt_sha256: str, indexes: tuple[int, ...], max_page_bytes: int,
    max_messages: int, max_selected_bytes: int,
) -> tuple[Source, ...]:
    """Read one pinned receipt and archive only the requested messages, in order.

    The page budget covers the complete journal row. The selection budget
    covers the sum of decoded UTF-8 bodies. The digest pins the reviewed
    content, not the identity of its speakers.
    """
    if not isinstance(store, TurnStore):
        raise TypeError("store must be a TurnStore")
    if not isinstance(archive, EvidenceStore):
        raise TypeError("archive must be an EvidenceStore")
    if type(session_id) is not str or not session_id.strip():
        raise ValueError("session_id must be a nonempty string")
    session_id.encode("utf-8")
    if "\ufffe" in session_id or "\uffff" in session_id:
        raise ValueError("session_id cannot contain U+FFFE or U+FFFF: SQLite may substitute U+FFFD")
    if type(message_id) is not int or not 1 <= message_id <= 2 ** 63 - 1:
        raise ValueError("message_id must be a positive SQLite row ID")
    if (type(expected_receipt_sha256) is not str
            or not re.fullmatch(r"[0-9a-f]{64}", expected_receipt_sha256)):
        raise ValueError("expected_receipt_sha256 must contain 64 lowercase hexadecimal digits")
    for name, limit in (("max_page_bytes", max_page_bytes), ("max_messages", max_messages),
                        ("max_selected_bytes", max_selected_bytes)):
        if type(limit) is not int or limit < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if type(indexes) is not tuple:
        raise TypeError("indexes must be a tuple")
    if len(indexes) > max_messages:
        raise ValueError("selection exceeds max_messages")
    if (any(type(index) is not int or index < 0 for index in indexes)
            or len(set(indexes)) != len(indexes)):
        raise ValueError("indexes must be unique nonnegative integers")
    if session_id not in archive.allowed_scopes:
        raise ScopeDeniedError("journal session is outside the allowed archive scopes")

    row = _owned_message(store, session_id, message_id, max_page_bytes)
    if row["role"] != "assistant":
        raise ValueError("expected an assistant publication")
    parent = Source(session_id, f"message:{message_id}", expected_receipt_sha256, "assistant")
    records = select_published_messages(
        Record(parent, row["content"]), indexes=indexes, max_messages=max_messages,
        max_receipt_bytes=max_page_bytes, max_selected_bytes=max_selected_bytes,
    )
    archive.archive(records)
    return tuple(record.source for record in records)


__all__ = ["acquire_journal_messages"]
