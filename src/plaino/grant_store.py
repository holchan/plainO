"""Optional SQLite authority storage; no tool dispatch or effect retry."""

from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass, replace
import json
from math import isfinite
from os import PathLike, fspath
from os.path import abspath
from pathlib import Path
import sqlite3

from plaino.tool_permissions import (
    PermissionGrant, PermissionProposal, authorize, revoke_permission,
)


_GRANT_COLUMNS = """CASE WHEN typeof(payload) = 'text' THEN payload END,
    CASE WHEN typeof(revision) = 'integer' THEN revision END,
    revocation_user_event_id,
    CASE WHEN typeof(grant_id) = 'text' THEN grant_id END,
    CASE WHEN typeof(conversation_id) = 'text' THEN conversation_id END,
    CASE WHEN typeof(user_event_id) = 'text' THEN user_event_id END,
    typeof(revocation_user_event_id)"""

_RECEIPT_COLUMNS = """CASE WHEN typeof(payload) = 'text' THEN payload END,
    CASE WHEN typeof(revision) = 'integer' THEN revision END,
    CASE WHEN typeof(claimed_at) IN ('integer', 'real') THEN claimed_at END,
    CASE WHEN typeof(grant_id) = 'text' THEN grant_id END,
    CASE WHEN typeof(attempt_id) = 'text' THEN attempt_id END,
    CASE WHEN typeof(call_id) = 'text' THEN call_id END"""


class GrantConflict(RuntimeError):
    """A grant/event already exists or an expected revision is stale."""


@dataclass(frozen=True, slots=True)
class StoredGrant:
    grant: PermissionGrant
    revision: int
    revocation_user_event_id: str | None = None


@dataclass(frozen=True, slots=True)
class ConsumptionReceipt:
    """Committed admission evidence, not proof of dispatch or effect success."""

    attempt_id: str
    call_id: str
    grant: PermissionGrant
    revision: int
    claimed_at: float


@dataclass(frozen=True, slots=True)
class ApprovalHistory:
    """Current user authority and original admissions, not execution outcomes."""

    current: StoredGrant
    receipts: tuple[ConsumptionReceipt, ...]


@dataclass(frozen=True, slots=True)
class ReceiptCursor:
    """Conversation-bound insertion boundary and optional binary-ID position."""

    conversation_id: str
    upper_rowid: int
    after_attempt_id: str | None = None
    after_call_id: str | None = None


@dataclass(frozen=True, slots=True)
class ReceiptPage:
    """Bounded historical evidence, a restart boundary and any continuation."""

    receipts: tuple[ConsumptionReceipt, ...]
    boundary: ReceiptCursor
    continuation: ReceiptCursor | None


@dataclass(frozen=True, slots=True)
class ClaimResult:
    allowed: bool
    reason: str
    revision: int
    receipt: ConsumptionReceipt | None = None


@dataclass(frozen=True, slots=True)
class _LiteralText:
    """Supply SQLite TEXT directly, before a host's str adapter can rewrite it."""

    value: str

    def __conform__(self, protocol: object) -> str | None:
        if protocol is sqlite3.PrepareProtocol:
            return self.value
        return None


def _bindings(*values: str | int | float) -> tuple[_LiteralText | int | float, ...]:
    return tuple(_LiteralText(value) if isinstance(value, str) else value for value in values)


def _name(name: str, value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    _validate_value(value)


def _revision(value: int) -> None:
    if type(value) is not int or value < 1:
        raise ValueError("expected_revision must be a positive integer")


def _receipt_cursor(cursor: ReceiptCursor, conversation_id: str) -> None:
    """Validate caller-held paging state before opening or enumerating storage."""
    if (type(cursor) is not ReceiptCursor or cursor.conversation_id != conversation_id
            or type(cursor.upper_rowid) is not int or not 0 <= cursor.upper_rowid < (1 << 63)
            or (cursor.after_attempt_id is None) != (cursor.after_call_id is None)
            or cursor.upper_rowid == 0 and cursor.after_attempt_id is not None):
        raise ValueError("invalid receipt cursor") from None
    if cursor.after_attempt_id is not None:
        try:
            _name("after_attempt_id", cursor.after_attempt_id)
            _name("after_call_id", cursor.after_call_id)
        except ValueError:
            raise ValueError("invalid receipt cursor") from None


def _exact_identities(db: sqlite3.Connection, *values: str) -> None:
    """Reject caller spellings that SQLite's UTF-16 conversion would alias."""
    if (any("\ufffe" in value or "\uffff" in value for value in values)
            and db.execute("PRAGMA encoding").fetchone()[0] != b"UTF-8"):
        raise ValueError("grant store identities must round-trip exactly in the database encoding") from None


def _validate_value(value: object) -> None:
    """Require portable JSON values before storage or authority reconstruction."""
    if (isinstance(value, str) and any(0xD800 <= ord(char) <= 0xDFFF for char in value)
            or isinstance(value, float) and not isfinite(value)):
        raise ValueError("grant store values must use Unicode scalar strings and finite numbers")
    if isinstance(value, dict):
        for key, item in value.items():
            _validate_value(key)
            _validate_value(item)
    elif isinstance(value, list):
        for item in value:
            _validate_value(item)


def _unique_members(pairs: list[tuple[str, object]]) -> dict[str, object]:
    members = {}
    for key, value in pairs:
        if key in members:
            raise ValueError("duplicate JSON member")
        members[key] = value
    return members


def _encode(grant: PermissionGrant) -> str:
    fields = asdict(grant)
    _validate_value(fields)
    return json.dumps(fields, allow_nan=False, sort_keys=True)


def _decode(payload: bytes | None) -> PermissionGrant:
    if not isinstance(payload, bytes):
        raise ValueError("inconsistent grant store record") from None
    try:
        fields = json.loads(payload.decode("utf-8"), object_pairs_hook=_unique_members)
        _validate_value(fields)
        fields["proposal"] = PermissionProposal(**fields["proposal"])
        grant = PermissionGrant(**fields)
        if (grant.one_use and grant.consumed_at is not None
                and not grant.granted_at <= grant.consumed_at < grant.expires_at):
            raise ValueError("consumption outside original grant window")
        return grant
    except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
        # Encoding, JSON and dataclass errors can contain payloads or member names.
        raise ValueError("inconsistent grant store record") from None


def _decode_identity(value: bytes | None) -> str:
    """Admit identity bytes only from SQLite TEXT, without exposing contents."""
    if value is None:
        raise ValueError("inconsistent grant store record")
    try:
        identity = value.decode("utf-8")
        _name("identity", identity)
        return identity
    except ValueError:
        raise ValueError("inconsistent grant store record") from None


class GrantStore:
    """Persist user grants and serialize claim/revocation using local transactions.

    Each operation opens and closes its own connection at the path pinned during
    construction. Supply a real file path; it may be the explicitly selected
    TurnStore database. No turn data is owned here. Authentication and trusted
    scope/clock selection belong to the caller.
    """

    def __init__(self, db_path: str | PathLike[str], *, read_only: bool = False) -> None:
        if type(read_only) is not bool:
            raise TypeError("read_only must be a bool")
        self._read_only = read_only
        self.db_path = fspath(db_path)
        if not self.db_path or self.db_path == ":memory:":
            raise ValueError("db_path must name a persistent SQLite file")
        self.db_path = abspath(self.db_path)
        if read_only:
            with self._transaction() as db:
                self._validate_schema(db)
            return
        with self._transaction(write=True) as db:
            db.execute("CREATE TABLE IF NOT EXISTS plaino_grant_schema (version INTEGER NOT NULL)")
            versions = db.execute("SELECT version FROM plaino_grant_schema").fetchall()
            if not versions:
                db.execute("INSERT INTO plaino_grant_schema VALUES (1)")
            elif versions != [(1,)]:
                raise ValueError("unsupported grant schema version; expected version 1")
            db.execute("""CREATE TABLE IF NOT EXISTS plaino_grants (
                grant_id TEXT PRIMARY KEY,
                conversation_id TEXT NOT NULL,
                user_event_id TEXT NOT NULL,
                revision INTEGER NOT NULL CHECK (revision > 0),
                payload TEXT NOT NULL,
                revocation_user_event_id TEXT,
                UNIQUE (conversation_id, user_event_id)
            )""")
            db.execute("""CREATE TABLE IF NOT EXISTS plaino_grant_receipts (
                attempt_id TEXT NOT NULL,
                call_id TEXT NOT NULL,
                grant_id TEXT NOT NULL REFERENCES plaino_grants(grant_id),
                revision INTEGER NOT NULL,
                claimed_at REAL NOT NULL,
                payload TEXT NOT NULL,
                PRIMARY KEY (attempt_id, call_id)
            )""")
            for operation in ("UPDATE", "DELETE"):
                db.execute(f"""CREATE TRIGGER IF NOT EXISTS plaino_grant_receipts_no_{operation.lower()}
                    BEFORE {operation} ON plaino_grant_receipts BEGIN
                    SELECT RAISE(ABORT, 'consumption receipts are immutable'); END""")

    @staticmethod
    def _validate_schema(db: sqlite3.Connection) -> None:
        """Validate read columns and identity keys without initializing storage."""
        required = {
            "plaino_grant_schema": {b"version": b"INTEGER"},
            "plaino_grants": {
                b"grant_id": b"TEXT", b"conversation_id": b"TEXT", b"user_event_id": b"TEXT",
                b"revision": b"INTEGER", b"payload": b"TEXT", b"revocation_user_event_id": b"TEXT",
            },
            "plaino_grant_receipts": {
                b"attempt_id": b"TEXT", b"call_id": b"TEXT", b"grant_id": b"TEXT",
                b"revision": b"INTEGER", b"claimed_at": b"REAL", b"payload": b"TEXT",
            },
        }
        required_keys = {
            "plaino_grants": {
                ((b"grant_id", b"BINARY"),),
                ((b"conversation_id", b"BINARY"), (b"user_event_id", b"BINARY")),
            },
            "plaino_grant_receipts": {((b"attempt_id", b"BINARY"), (b"call_id", b"BINARY"))},
        }
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_schema WHERE type = 'table'")}
        for table, columns in required.items():
            if table.encode("ascii") not in tables:
                raise sqlite3.DatabaseError("incompatible GrantStore schema")
            actual = {row[1]: row[2].upper() for row in db.execute(f"PRAGMA table_info({table})")}
            if any(actual.get(name) != kind for name, kind in columns.items()):
                raise sqlite3.DatabaseError("incompatible GrantStore schema")
            unique_keys = set()
            for index in db.execute(f"PRAGMA index_list({table})"):
                # A partial or wider key cannot guarantee unambiguous identity.
                if index[2] and not index[4]:
                    keys = db.execute(
                        "SELECT name, coll FROM pragma_index_xinfo(?) WHERE key = 1 ORDER BY seqno",
                        _bindings(index[1].decode("utf-8")),
                    ).fetchall()
                    unique_keys.add(tuple(keys))
            if not required_keys.get(table, set()).issubset(unique_keys):
                raise sqlite3.DatabaseError("incompatible GrantStore schema")
        versions = db.execute(
            "SELECT CASE WHEN typeof(version) = 'integer' THEN version END FROM plaino_grant_schema"
        ).fetchall()
        if versions != [(1,)]:
            raise ValueError("unsupported grant schema version; expected version 1")

    @contextmanager
    def _transaction(self, *, write: bool = False):
        if write and self._read_only:
            raise PermissionError("GrantStore is read-only")
        # Escape literal %, #, ? and Unicode while retaining the selected path.
        database = Path(self.db_path).as_uri() + "?mode=ro" if self._read_only else self.db_path
        db = sqlite3.connect(database, uri=self._read_only, timeout=5, isolation_level=None)
        # sqlite3_column_text supplies UTF-8 regardless of the file encoding.
        # Keep those bytes for strict decoding inside our private error boundary.
        db.text_factory = bytes
        try:
            if not self._read_only:
                db.execute("PRAGMA foreign_keys = ON")
                db.execute("PRAGMA synchronous = FULL")
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    @staticmethod
    def _get(db: sqlite3.Connection, grant_id: str) -> StoredGrant:
        # Gate storage types; TEXT uses SQLite's UTF-8 interface, never a BLOB cast.
        row = db.execute(
            f"SELECT {_GRANT_COLUMNS} FROM plaino_grants WHERE grant_id = ? COLLATE BINARY",
            _bindings(grant_id),
        ).fetchone()
        if row is None:
            raise KeyError(grant_id)
        return GrantStore._stored_grant(row)

    @staticmethod
    def _stored_grant(row: tuple) -> StoredGrant:
        """Admit the same identities, payload and lifecycle for all grant reads."""
        indexed_grant_id = _decode_identity(row[3])
        conversation_id = _decode_identity(row[4])
        user_event_id = _decode_identity(row[5])
        grant = _decode(row[0])
        if (type(row[1]) is not int or row[1] < 1
                or grant.grant_id != indexed_grant_id
                or grant.proposal.conversation_id != conversation_id
                or grant.user_event_id != user_event_id
                or (grant.revoked_at is None) != (row[2] is None)):
            raise ValueError("inconsistent grant store record")
        revocation_event = None
        if row[2] is not None:
            if row[6] != b"text":
                raise ValueError("inconsistent grant store record")
            try:
                # Decode here so malformed SQLite TEXT cannot escape with metadata.
                revocation_event = row[2].decode("utf-8")
                _name("revocation_user_event_id", revocation_event)
            except ValueError:
                raise ValueError("inconsistent grant store record") from None
        return StoredGrant(grant, row[1], revocation_event)

    @staticmethod
    def _receipt(db: sqlite3.Connection, attempt_id: str, call_id: str) -> ConsumptionReceipt | None:
        # Invalid metadata must reach local validation without Python TEXT decoding.
        row = db.execute(
            f"""SELECT {_RECEIPT_COLUMNS} FROM plaino_grant_receipts AS r
                WHERE r.attempt_id = ? COLLATE BINARY AND r.call_id = ? COLLATE BINARY""",
            _bindings(attempt_id, call_id),
        ).fetchone()
        if row is None:
            return None
        return GrantStore._stored_receipt(row)

    @staticmethod
    def _stored_receipt(row: tuple) -> ConsumptionReceipt:
        """Validate immutable admission evidence for both lookup and inventory."""
        attempt_id = _decode_identity(row[4])
        call_id = _decode_identity(row[5])
        grant_id = _decode_identity(row[3])
        grant = _decode(row[0])
        if (type(row[1]) is not int or row[1] < 2
                or type(row[2]) not in (int, float) or not isfinite(row[2])
                or grant.grant_id != grant_id
                or grant.revoked_at is not None
                or grant.one_use and (grant.consumed_at is None
                                      # REAL affinity converts integer timestamps to binary64.
                                      or float(grant.consumed_at) != row[2])):
            raise ValueError("inconsistent grant store record")
        # Reusable snapshots lack exact consumption evidence. Keep rounded endpoints.
        if not grant.one_use and not float(grant.granted_at) <= row[2] <= float(grant.expires_at):
            raise ValueError("inconsistent grant store record") from None
        return ConsumptionReceipt(attempt_id, call_id, grant, row[1], row[2])

    def create(self, grant: PermissionGrant) -> StoredGrant:
        """Insert fresh authenticated user authority, never overwrite/regrant."""
        if not isinstance(grant, PermissionGrant):
            raise TypeError("grant must be a PermissionGrant")
        if grant.consumed_at is not None or grant.revoked_at is not None:
            raise ValueError("create requires a fresh grant")
        for name, value in (("grant_id", grant.grant_id),
                            ("conversation_id", grant.proposal.conversation_id),
                            ("user_event_id", grant.user_event_id)):
            _name(name, value)
        with self._transaction(write=True) as db:
            _exact_identities(db, grant.grant_id, grant.proposal.conversation_id, grant.user_event_id)
            try:
                db.execute("INSERT INTO plaino_grants VALUES (?, ?, ?, 1, ?, NULL)", _bindings(
                    grant.grant_id, grant.proposal.conversation_id, grant.user_event_id, _encode(grant),
                ))
            except sqlite3.IntegrityError as exc:
                raise GrantConflict("grant ID or conversation user event already exists") from exc
        return StoredGrant(grant, 1)

    def get(self, grant_id: str) -> StoredGrant:
        _name("grant_id", grant_id)
        with self._transaction() as db:
            _exact_identities(db, grant_id)
            return self._get(db, grant_id)

    def list_grants(
        self, conversation_id: str, *, max_grants: int, max_bytes: int,
    ) -> tuple[StoredGrant, ...]:
        """Observe a complete, binary-ID-ordered conversation inventory.

        Limits are nonnegative integers, excluding bool. Bytes count a compact
        ensure_ascii=False UTF-8 JSON array of the StoredGrant dataclass fields,
        including its two framing bytes. Either overflow raises ValueError;
        no partial inventory or dispatch authority is returned.
        """
        _name("conversation_id", conversation_id)
        for name, value in (("max_grants", max_grants), ("max_bytes", max_bytes)):
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        size = 2
        if size > max_bytes:
            raise ValueError("grant inventory exceeds max_bytes")
        with self._transaction() as db:
            _exact_identities(db, conversation_id)
            # A retained exception keeps this frame alive. Finalize the cursor
            # before ending the transaction so failed inspection cannot retain a lock.
            with closing(db.execute(
                f"""SELECT {_GRANT_COLUMNS} FROM plaino_grants
                    WHERE conversation_id = ? COLLATE BINARY ORDER BY grant_id COLLATE BINARY""",
                _bindings(conversation_id),
            )) as rows:
                grants = []
                for row in rows:
                    if len(grants) >= max_grants:
                        raise ValueError("grant inventory exceeds max_grants")
                    stored = self._stored_grant(row)
                    encoded = json.dumps(asdict(stored), ensure_ascii=False, allow_nan=False,
                                         separators=(",", ":")).encode("utf-8")
                    size += len(encoded) + bool(grants)
                    if size > max_bytes:
                        raise ValueError("grant inventory exceeds max_bytes")
                    grants.append(stored)
            return tuple(grants)

    def get_receipt(self, attempt_id: str, call_id: str) -> ConsumptionReceipt | None:
        _name("attempt_id", attempt_id)
        _name("call_id", call_id)
        with self._transaction() as db:
            _exact_identities(db, attempt_id, call_id)
            return self._receipt(db, attempt_id, call_id)

    def inspect_approval(
        self, conversation_id: str, user_event_id: str, *, max_receipts: int, max_bytes: int,
    ) -> ApprovalHistory | None:
        """Read one approval and all its admissions in a single snapshot.

        Exact originating identities select authority, never revocation events.
        Nonnegative exact-integer limits bound receipt count and compact
        ensure_ascii=False UTF-8 JSON of the returned dataclass fields.
        Overflow or inconsistent history raises ValueError without a prefix.
        """
        _name("conversation_id", conversation_id)
        _name("user_event_id", user_event_id)
        for name, value in (("max_receipts", max_receipts), ("max_bytes", max_bytes)):
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        with self._transaction() as db:
            _exact_identities(db, conversation_id, user_event_id)
            with closing(db.execute(
                f"""SELECT {_GRANT_COLUMNS} FROM plaino_grants
                    WHERE conversation_id = ? COLLATE BINARY
                    AND user_event_id = ? COLLATE BINARY""",
                _bindings(conversation_id, user_event_id),
            )) as rows:
                row = rows.fetchone()
            if row is None:
                return None
            current = self._stored_grant(row)
            size = len(json.dumps(asdict(ApprovalHistory(current, ())), ensure_ascii=False,
                                  allow_nan=False, separators=(",", ":")).encode("utf-8"))
            if size > max_bytes:
                raise ValueError("approval history exceeds max_bytes")
            admitted = replace(current.grant, revoked_at=None)
            receipts = []
            with closing(db.execute(
                f"""SELECT {_RECEIPT_COLUMNS} FROM plaino_grant_receipts
                    WHERE grant_id = ? COLLATE BINARY ORDER BY revision""",
                _bindings(current.grant.grant_id),
            )) as rows:
                for row in rows:
                    if len(receipts) >= max_receipts:
                        raise ValueError("approval history exceeds max_receipts")
                    receipt = self._stored_receipt(row)
                    if (receipt.grant != admitted or receipt.revision != len(receipts) + 2
                            or admitted.one_use and receipts):
                        raise ValueError("inconsistent grant store record") from None
                    size += len(json.dumps(asdict(receipt), ensure_ascii=False, allow_nan=False,
                                           separators=(",", ":")).encode("utf-8")) + bool(receipts)
                    if size > max_bytes:
                        raise ValueError("approval history exceeds max_bytes")
                    receipts.append(receipt)
            if (current.revision != len(receipts) + 1 + (current.grant.revoked_at is not None)
                    or admitted.one_use and (admitted.consumed_at is not None) != bool(receipts)):
                raise ValueError("inconsistent grant store record") from None
            return ApprovalHistory(current, tuple(receipts))

    def list_receipts(
        self, conversation_id: str, *, max_receipts: int, max_bytes: int,
    ) -> tuple[ConsumptionReceipt, ...]:
        """Discover complete admission evidence from one read snapshot.

        Order is binary attempt ID, then binary call ID. Nonnegative exact-integer
        limits bound count and the compact ensure_ascii=False UTF-8 JSON array of
        receipt dataclass fields (including brackets and commas). Overflow raises
        ValueError without a prefix. Receipts never establish an external outcome.
        """
        _name("conversation_id", conversation_id)
        for name, value in (("max_receipts", max_receipts), ("max_bytes", max_bytes)):
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        size = 2
        if size > max_bytes:
            raise ValueError("receipt inventory exceeds max_bytes")
        with self._transaction() as db:
            _exact_identities(db, conversation_id)
            # Scope by indexed ownership, never by decoding unselected payloads.
            # Finalize even when a retained exception keeps this frame alive.
            with closing(db.execute(
                f"""SELECT {_RECEIPT_COLUMNS} FROM plaino_grant_receipts AS r
                    WHERE EXISTS (SELECT 1 FROM plaino_grants AS g
                        WHERE g.grant_id = r.grant_id COLLATE BINARY
                        AND g.conversation_id = ? COLLATE BINARY)
                    ORDER BY r.attempt_id COLLATE BINARY, r.call_id COLLATE BINARY""",
                _bindings(conversation_id),
            )) as rows:
                receipts = []
                for row in rows:
                    if len(receipts) >= max_receipts:
                        raise ValueError("receipt inventory exceeds max_receipts")
                    receipt = self._stored_receipt(row)
                    if receipt.grant.proposal.conversation_id != conversation_id:
                        raise ValueError("inconsistent grant store record") from None
                    encoded = json.dumps(asdict(receipt), ensure_ascii=False, allow_nan=False,
                                         separators=(",", ":")).encode("utf-8")
                    size += len(encoded) + bool(receipts)
                    if size > max_bytes:
                        raise ValueError("receipt inventory exceeds max_bytes")
                    receipts.append(receipt)
            return tuple(receipts)

    def page_receipts(
        self, conversation_id: str, *, max_receipts: int, max_bytes: int,
        cursor: ReceiptCursor | None = None,
    ) -> ReceiptPage:
        """Read a bounded prefix of historical admissions in binary attempt/call order.

        Limits are positive exact integers (not bool). Bytes count the compact
        ensure_ascii=False UTF-8 JSON array of receipt dataclass fields, including
        brackets and commas. A receipt too large for an empty page raises a fixed
        actionable ValueError. Count or exhausted-byte lookahead reads existence,
        not receipt data. Paging requires an unshadowed physical SQLite rowid.

        With no cursor, capture the receipt table's insertion upper rowid. The
        returned boundary can restart that traversal; continuation resumes after
        its last returned pair under the same boundary and exact conversation.
        Each call owns one read snapshot, not a transaction across page calls.
        Cursors are caller-held observations, never dispatch authority.
        """
        _name("conversation_id", conversation_id)
        for name, value in (("max_receipts", max_receipts), ("max_bytes", max_bytes)):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if cursor is not None:
            _receipt_cursor(cursor, conversation_id)
        if max_bytes < 2:
            raise ValueError("receipt page exceeds max_bytes; allow at least 2 bytes")
        with self._transaction() as db:
            _exact_identities(db, conversation_id)
            self._validate_receipt_rowid(db)
            if cursor is None:
                with closing(db.execute(
                    "SELECT coalesce(max(rowid), 0) FROM plaino_grant_receipts",
                )) as rows:
                    upper_rowid = rows.fetchone()[0]
                cursor = ReceiptCursor(conversation_id, upper_rowid)
            elif cursor.after_attempt_id is not None:
                _exact_identities(db, cursor.after_attempt_id, cursor.after_call_id)
            boundary = ReceiptCursor(conversation_id, cursor.upper_rowid)
            selection = """FROM plaino_grant_receipts AS r
                WHERE r.rowid <= ? AND EXISTS (SELECT 1 FROM plaino_grants AS g
                    WHERE g.grant_id = r.grant_id COLLATE BINARY
                    AND g.conversation_id = ? COLLATE BINARY)"""
            parameters = (cursor.upper_rowid, conversation_id)
            if cursor.after_attempt_id is not None:
                selection += " AND (r.attempt_id COLLATE BINARY, r.call_id COLLATE BINARY) > (?, ?)"
                parameters += (cursor.after_attempt_id, cursor.after_call_id)
            receipts = []
            size = 2
            # Fetch one at a time; stop before reconstruction if even a comma
            # leaves no receipt bytes. Retained tracebacks must not hold cursors.
            with closing(db.execute(
                f"SELECT {_RECEIPT_COLUMNS} {selection} "
                "ORDER BY r.attempt_id COLLATE BINARY, r.call_id COLLATE BINARY LIMIT ?",
                _bindings(*parameters, min(max_receipts, (1 << 63) - 1)),
            )) as rows:
                while len(receipts) < max_receipts and (not receipts or size + 1 < max_bytes):
                    row = rows.fetchone()
                    if row is None:
                        return ReceiptPage(tuple(receipts), boundary, None)
                    receipt = self._stored_receipt(row)
                    if receipt.grant.proposal.conversation_id != conversation_id:
                        raise ValueError("inconsistent grant store record") from None
                    encoded = json.dumps(asdict(receipt), ensure_ascii=False, allow_nan=False,
                                         separators=(",", ":")).encode("utf-8")
                    next_size = size + len(encoded) + bool(receipts)
                    if next_size > max_bytes:
                        if not receipts:
                            raise ValueError("next receipt exceeds max_bytes; increase max_bytes")
                        break
                    receipts.append(receipt)
                    size = next_size
                else:
                    # Probe only presence beyond a count or exhausted-byte limit;
                    # malformed later receipt bytes belong to a later page.
                    last = receipts[-1]
                    with closing(db.execute(
                        f"SELECT 1 {selection} AND "
                        "(r.attempt_id COLLATE BINARY, r.call_id COLLATE BINARY) > (?, ?) LIMIT 1",
                        _bindings(*parameters, last.attempt_id, last.call_id),
                    )) as remaining:
                        if remaining.fetchone() is None:
                            return ReceiptPage(tuple(receipts), boundary, None)
            last = receipts[-1]
            continuation = ReceiptCursor(conversation_id, cursor.upper_rowid,
                                         last.attempt_id, last.call_id)
            return ReceiptPage(tuple(receipts), boundary, continuation)

    @staticmethod
    def _validate_receipt_rowid(db: sqlite3.Connection) -> None:
        """Reject layouts that cannot supply the promised insertion boundary."""
        message = "receipt paging requires an unshadowed SQLite insertion rowid"
        # table_info omits generated columns, which can also shadow rowid.
        with closing(db.execute("PRAGMA table_xinfo(plaino_grant_receipts)")) as columns:
            if any(column[1].lower() == b"rowid" for column in columns):
                raise sqlite3.DatabaseError(message)
        with closing(db.execute("""SELECT wr FROM pragma_table_list
            WHERE schema = 'main' AND name = 'plaino_grant_receipts'""")) as tables:
            if tables.fetchone() != (0,):
                raise sqlite3.DatabaseError(message)

    def revoke(
        self, grant_id: str, *, expected_revision: int, source: str,
        user_event_id: str, now: float,
    ) -> StoredGrant:
        """CAS a user revocation; retain the first revocation event and time."""
        _name("grant_id", grant_id)
        _name("user_event_id", user_event_id)
        _revision(expected_revision)
        with self._transaction(write=True) as db:
            _exact_identities(db, grant_id, user_event_id)
            stored = self._get(db, grant_id)
            if stored.revision != expected_revision:
                raise GrantConflict("stale grant revision")
            revoked = revoke_permission(stored.grant, source=source, now=now)
            if stored.grant.revoked_at is not None:
                return stored
            revision = stored.revision + 1
            db.execute("""UPDATE plaino_grants SET payload = ?, revision = ?,
                          revocation_user_event_id = ? WHERE grant_id = ? COLLATE BINARY""",
                       _bindings(_encode(revoked), revision, user_event_id, grant_id))
            return StoredGrant(revoked, revision, user_event_id)

    def claim(
        self, grant_id: str, call: PermissionProposal, *, expected_revision: int,
        attempt_id: str, call_id: str, now: float,
    ) -> ClaimResult:
        """Commit admission before the caller dispatches; never re-admit a receipt.

        Denial does not mutate authority. Every successful claim increments its
        revision, including reusable grants, and records the exact admitted state.
        A stale revision raises GrantConflict. A repeated identity is denied even
        when a new grant is supplied. Read its receipt to reconcile, never retry.
        """
        for name, value in (("grant_id", grant_id), ("attempt_id", attempt_id), ("call_id", call_id)):
            _name(name, value)
        _revision(expected_revision)
        if not isinstance(call, PermissionProposal):
            raise TypeError("call must be a PermissionProposal")
        if type(now) not in (int, float) or not isfinite(now):
            raise ValueError("now must be a finite timestamp")
        with self._transaction(write=True) as db:
            _exact_identities(db, grant_id, call.conversation_id, attempt_id, call_id)
            stored = self._get(db, grant_id)
            if stored.revision != expected_revision:
                raise GrantConflict("stale grant revision")
            decision = authorize(call, permission=stored.grant, now=now)
            if not decision.allowed:
                return ClaimResult(False, decision.reason, stored.revision)
            previous = self._receipt(db, attempt_id, call_id)
            if previous is not None:
                return ClaimResult(False, "already_claimed", stored.revision, previous)
            consumed = decision.next_grant
            revision = stored.revision + 1
            payload = _encode(consumed)
            db.execute("UPDATE plaino_grants SET payload = ?, revision = ? WHERE grant_id = ? COLLATE BINARY",
                       _bindings(payload, revision, grant_id))
            db.execute("INSERT INTO plaino_grant_receipts VALUES (?, ?, ?, ?, ?, ?)",
                       _bindings(attempt_id, call_id, grant_id, revision, now, payload))
            receipt = ConsumptionReceipt(attempt_id, call_id, consumed, revision, now)
        return ClaimResult(True, "granted", revision, receipt)
