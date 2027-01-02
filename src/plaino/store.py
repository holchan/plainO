"""Durable conversational turns and external-effect evidence using SQLite."""

from __future__ import annotations

import json
import math
import sqlite3
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from typing import Any

from . import recovery
from .transcript import Evidence, Limits, export_jsonl


def _identifier(name: str, value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value


def _validate_json_keys(value: Any) -> None:
    """Reject keys the JSON encoder would coerce, losing original evidence."""
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError("JSON object keys must be strings")
            _validate_json_keys(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _validate_json_keys(item)


def _json_object(name: str, value: Any) -> tuple[str, dict[str, Any]]:
    if not isinstance(value, dict):
        raise TypeError(f"{name} must be a JSON object")
    try:
        _validate_json_keys(value)
        encoded = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        encoded.encode("utf-8", errors="strict")
        decoded = json.loads(encoded)
    except UnicodeEncodeError as error:
        raise ValueError(f"{name} must contain only valid Unicode scalar values") from error
    except (TypeError, ValueError, RecursionError) as error:
        raise ValueError(f"{name} must contain only JSON values") from error
    return encoded, decoded


def _validate_tool_call(call: dict[str, Any]) -> None:
    for name in ("call_id", "name", "arguments"):
        if name not in call:
            raise ValueError(f"tool_call requires {name}")
    _identifier("tool_call.call_id", call["call_id"])
    _identifier("tool_call.name", call["name"])
    if not isinstance(call["arguments"], (str, dict)):
        raise TypeError("tool_call.arguments must be a JSON string or object")


def _stored_object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("invalid stored turn JSON")
        value[key] = item
    return value


def _reject_stored_constant(value: str) -> Any:
    raise ValueError("invalid stored turn JSON")


def _stored_text(row: sqlite3.Row, column: str, encoding: str, *, nullable: bool = False) -> str | None:
    """Admit raw bytes with their original SQLite storage class, before JSON."""
    kind = row[column + "_type"]
    if nullable and kind == "null":
        return None
    if kind != "text":
        raise ValueError("invalid stored turn text") from None
    try:
        # CAST(TEXT AS BLOB) preserves the database encoding, including UTF-16
        # byte order. Decode strictly here, before SQLite can replace malformed
        # text or expose payload-bearing Python decoding errors.
        return row[column].decode(encoding, errors="strict")
    except UnicodeDecodeError:
        raise ValueError("invalid stored turn text") from None


def _stored_json(encoded: str) -> dict[str, Any]:
    """Admit stored evidence without losing members or returning unusable text."""
    try:
        value = json.loads(
            encoded, object_pairs_hook=_stored_object_pairs, parse_constant=_reject_stored_constant,
        )
        if not isinstance(value, dict):
            raise ValueError("invalid stored turn JSON")
        # Iteration adds no recursion limit below the standard decoder's limit.
        # Validate decoded keys as well as values, including escaped surrogates.
        pending = [value]
        while pending:
            item = pending.pop()
            if isinstance(item, dict):
                pending.extend(item.keys())
                pending.extend(item.values())
            elif isinstance(item, list):
                pending.extend(item)
            elif isinstance(item, str):
                item.encode("utf-8", errors="strict")
            elif isinstance(item, float) and not math.isfinite(item):
                raise ValueError("invalid stored turn JSON")
        return value
    except (TypeError, ValueError, RecursionError):
        # Decoder diagnostics may contain original payloads. Keep their displayed
        # context out of inspection errors without catching SQLite failures.
        raise ValueError("invalid stored turn JSON") from None


def _compact_json_bytes(value: Any) -> int:
    """Count an admitted JSON envelope without recursive container encoding."""
    size = 0
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, dict):
            # Braces, one colon per member, and commas between members.
            size += 2 + len(item) + max(0, len(item) - 1)
            pending.extend(item.keys())
            pending.extend(item.values())
        elif isinstance(item, list):
            size += 2 + max(0, len(item) - 1)
            pending.extend(item)
        else:
            # Keep Python's scalar spelling/escaping while avoiding an encoder
            # nesting limit below the existing stored JSON decoder's limit.
            size += len(json.dumps(
                item, ensure_ascii=False, allow_nan=False, separators=(",", ":"),
            ).encode("utf-8", errors="strict"))
    return size


_RECOVERY_COLUMNS = (
    "t.rowid AS id, CAST(t.turn_id AS BLOB) AS turn_id, typeof(t.turn_id) AS turn_id_type, "
    "CAST(t.session_id AS BLOB) AS session_id, typeof(t.session_id) AS session_id_type, "
    "CAST(t.request_json AS BLOB) AS request_json, typeof(t.request_json) AS request_json_type, "
    "CAST(t.response_json AS BLOB) AS response_json, typeof(t.response_json) AS response_json_type "
)

_UNPUBLISHED_SELECT = (
    "SELECT t.rowid AS id, "
    "CAST(t.session_id AS BLOB) AS session_id, typeof(t.session_id) AS session_id_type, "
    "CAST(t.turn_id AS BLOB) AS turn_id, typeof(t.turn_id) AS turn_id_type "
    "FROM turns t "
    "WHERE t.response_json IS NULL AND t.rowid > ? AND t.rowid <= ? "
    "ORDER BY t.rowid LIMIT ?"
)

_EFFECT_COLUMNS = (
    "CAST(effect_id AS BLOB) AS effect_id, typeof(effect_id) AS effect_id_type, "
    "CAST(call_id AS BLOB) AS call_id, typeof(call_id) AS call_id_type, "
    "CAST(tool_call_json AS BLOB) AS tool_call_json, typeof(tool_call_json) AS tool_call_json_type, "
    "CAST(result_json AS BLOB) AS result_json, typeof(result_json) AS result_json_type "
)

_ATTEMPT_IDS = ("session_id", "turn_id", "effect_id", "call_id")
_ATTEMPT_COLUMNS = (
    "e.rowid AS id, t.rowid AS turn_position, "
    "CAST(t.session_id AS BLOB) AS session_id, typeof(t.session_id) AS session_id_type, "
    "CAST(t.turn_id AS BLOB) AS turn_id, typeof(t.turn_id) AS turn_id_type, "
    "CAST(e.effect_id AS BLOB) AS effect_id, typeof(e.effect_id) AS effect_id_type, "
    "CAST(e.call_id AS BLOB) AS call_id, typeof(e.call_id) AS call_id_type"
)

_UNOBSERVED_SELECT = (
    f"SELECT {_ATTEMPT_COLUMNS} FROM effects e LEFT JOIN turns t ON t.turn_id = e.turn_id "
    "WHERE e.result_json IS NULL AND e.rowid > ? AND e.rowid <= ? "
    "ORDER BY e.rowid LIMIT ?"
)

_FUNCTION_FILTER = """
    AND CASE WHEN typeof(e.tool_call_json) = 'text' AND json_valid(e.tool_call_json) THEN (
        SELECT count(*) = 1 AND min(atom) = 'function_call'
        FROM json_each(e.tool_call_json) WHERE key = 'type'
    ) END
"""

_DISPATCH_CONFLICT = """
    SELECT 1 FROM effects
    WHERE (turn_id = :turn_id OR call_id = :dispatch_id) AND CASE
        WHEN turn_id IS NOT :turn_id OR typeof(tool_call_json) != 'text' OR NOT json_valid(tool_call_json) THEN 1
        ELSE (
            WITH fields AS (
                SELECT key, type, atom, value FROM json_each(tool_call_json)
                WHERE key IN ('call_id', 'type', 'name', 'arguments')
            ), arguments AS (
                SELECT key, type, atom FROM json_each((
                    SELECT value FROM fields WHERE key = 'arguments' AND type = 'object'
                )) WHERE key IN ('effect_id', 'observation')
            ), link AS (
                SELECT (SELECT atom FROM fields WHERE key = 'type') IS 'dispatch_observation' AS kind_matches,
                       (SELECT atom FROM fields WHERE key = 'name') IS 'tools.dispatch.observation' AS name_matches,
                       EXISTS (SELECT 1 FROM arguments WHERE key = 'effect_id' AND type = 'text'
                               AND atom = :effect_id) AS effect_matches
            )
            SELECT (SELECT count(*) != count(DISTINCT key) FROM fields)
                OR (SELECT count(*) != count(DISTINCT key) FROM arguments)
                OR NOT EXISTS (SELECT 1 FROM fields WHERE key = 'call_id' AND type = 'text' AND atom = call_id)
                OR CASE WHEN call_id = :dispatch_id THEN
                    NOT (kind_matches AND name_matches AND effect_matches)
                    OR NOT EXISTS (SELECT 1 FROM arguments WHERE key = 'observation' AND type = 'object')
                ELSE (kind_matches OR name_matches) AND effect_matches END
            FROM link
        )
    END LIMIT 1
"""


def _effect_keys(cursor: sqlite3.Cursor, first: int, last: int, max_key_bytes: int):
    """Reject oversized keys before reading their contents, even without an index."""
    if sqlite3.sqlite_version_info >= (3, 43, 0):
        yield from cursor.execute(
            "SELECT CAST(turn_id AS BLOB), typeof(result_json) = 'null' FROM effects "
            "WHERE CASE WHEN octet_length(turn_id) <= ? THEN turn_id END IN ("
            "SELECT turn_id FROM turns WHERE rowid BETWEEN ? AND ? AND response_json IS NULL)",
            (max_key_bytes, first, last),
        )
    else:
        cursor.execute("SELECT rowid, typeof(result_json) = 'null' FROM effects WHERE typeof(turn_id) = 'text'")
        for position, unobserved in cursor:
            with cursor.connection.blobopen("effects", "turn_id", position, readonly=True) as key:
                if len(key) <= max_key_bytes:
                    yield key.read(), unobserved


def _count_page_effects(cursor: sqlite3.Cursor, rows: list[dict[str, Any]], encoding: str) -> None:
    """Scan effect keys and NULL flags without indexing result bodies for a join."""
    by_turn = {row["turn_id"].encode(encoding): row for row in rows}
    for row in rows:
        row.update(attempt_count=0, unobserved_count=0)
    for key, unobserved in _effect_keys(cursor, rows[0]["id"], rows[-1]["id"], max(map(len, by_turn))):
        if key in by_turn:
            by_turn[key]["attempt_count"] += 1
            by_turn[key]["unobserved_count"] += unobserved


def _validate_metadata_page(limit: int, max_metadata_bytes: int, after_id: int, upper_id: int | None) -> None:
    for name, value, minimum in (
        ("limit", limit, 1), ("max_metadata_bytes", max_metadata_bytes, 0),
        ("after_id", after_id, 0), ("upper_id", 0 if upper_id is None else upper_id, 0),
    ):
        if type(value) is not int or value < minimum:
            qualifier = "positive" if minimum else "nonnegative"
            raise ValueError(f"{name} must be a {qualifier} integer")


class TurnStore:
    """Persist sessions, proposed turns, effect attempts, and published results.

    Mutations use short SQLite transactions; recovery reads one snapshot.
    Callers perform model and tool I/O between methods. An attempt without an
    observation remains ambiguous and is reported by :meth:`recover`; this class
    never retries an external effect.
    """

    def __init__(self, path: str | Path, *, read_only: bool = False):
        if type(read_only) is not bool:
            raise TypeError("read_only must be a bool")
        self._read_only = read_only
        # as_uri escapes literal %, #, ? and Unicode in caller-owned paths;
        # mode=ro never creates a missing file (including on Windows).
        database = Path(path).resolve().as_uri() + "?mode=ro" if read_only else str(path)
        self._connection = sqlite3.connect(
            database, uri=read_only, timeout=5.0, isolation_level=None,
        )
        # SQLite fixes this encoding once the schema exists. New stores use
        # SQLite's default UTF-8; existing stores may use either UTF-16 order.
        try:
            try:
                self._connection.row_factory = sqlite3.Row
                with closing(self._connection.execute("PRAGMA encoding")) as encoding:
                    self._text_encoding = encoding.fetchone()[0]
                if read_only:
                    self._validate_schema()
                else:
                    self._initialize_schema()
            except BaseException as error:
                try:
                    self._connection.rollback()
                except BaseException as rollback_error:
                    raise BaseExceptionGroup(
                        "TurnStore initialization and rollback failed", [error, rollback_error],
                    ) from None
                raise
        except BaseException as error:
            try:
                self._connection.close()
            except BaseException as close_error:
                raise BaseExceptionGroup(
                    "TurnStore initialization and close failed", [error, close_error],
                ) from None
            raise

    def _initialize_schema(self) -> None:
        self._connection.execute("PRAGMA foreign_keys = ON")
        self._connection.execute("PRAGMA busy_timeout = 5000")
        definitions = {
            "sessions": """
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY
            )""",
            "messages": """
            CREATE TABLE IF NOT EXISTS messages (
                message_id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL REFERENCES sessions(session_id),
                role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                content TEXT NOT NULL
            )""",
            "turns": """
            CREATE TABLE IF NOT EXISTS turns (
                turn_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL REFERENCES sessions(session_id),
                request_json TEXT NOT NULL,
                response_json TEXT
            )""",
            "effects": """
            CREATE TABLE IF NOT EXISTS effects (
                effect_id TEXT PRIMARY KEY,
                turn_id TEXT NOT NULL REFERENCES turns(turn_id),
                call_id TEXT NOT NULL UNIQUE,
                tool_call_json TEXT NOT NULL,
                result_json TEXT
            )""",
            "events": """
            CREATE TABLE IF NOT EXISTS events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL REFERENCES sessions(session_id),
                turn_id TEXT,
                effect_id TEXT,
                kind TEXT NOT NULL CHECK (kind IN ('proposal', 'attempt', 'observation', 'published')),
                payload_json TEXT NOT NULL,
                FOREIGN KEY (turn_id) REFERENCES turns(turn_id),
                FOREIGN KEY (effect_id) REFERENCES effects(effect_id)
            )""",
            "effects_by_turn": "CREATE INDEX IF NOT EXISTS effects_by_turn ON effects(turn_id)",
            "publications_by_turn": (
                "CREATE INDEX IF NOT EXISTS publications_by_turn ON events(turn_id) WHERE kind = 'published'"
            ),
        }
        with closing(self._connection.execute(
            """
            SELECT lower(name) FROM sqlite_schema
            WHERE (type = 'table' AND name COLLATE NOCASE IN ('sessions', 'messages', 'turns', 'effects', 'events'))
               OR (type = 'index' AND name COLLATE NOCASE IN ('effects_by_turn', 'publications_by_turn'))
            """
        )) as objects:
            existing = {row[0] for row in objects}
        missing = [statement for name, statement in definitions.items() if name not in existing]
        if missing:
            self._connection.executescript("BEGIN DEFERRED;\n" + ";\n".join(missing) + ";\nCOMMIT;")

    def _validate_schema(self) -> None:
        """Check the columns needed by the public reads without schema writes."""
        required = {
            "sessions": {"session_id": "TEXT"},
            "messages": {"message_id": "INTEGER", "session_id": "TEXT", "role": "TEXT", "content": "TEXT"},
            "turns": {"turn_id": "TEXT", "session_id": "TEXT", "request_json": "TEXT", "response_json": "TEXT"},
            "effects": {"effect_id": "TEXT", "turn_id": "TEXT", "call_id": "TEXT",
                        "tool_call_json": "TEXT", "result_json": "TEXT"},
            "events": {"event_id": "INTEGER", "session_id": "TEXT", "turn_id": "TEXT",
                       "effect_id": "TEXT", "kind": "TEXT", "payload_json": "TEXT"},
        }
        tables = {row[0] for row in self._connection.execute(
            "SELECT name FROM sqlite_schema WHERE type = 'table'"
        )}
        for table, columns in required.items():
            if table not in tables:
                raise sqlite3.DatabaseError("incompatible TurnStore schema")
            actual = {row["name"]: row["type"].upper() for row in self._connection.execute(
                f"PRAGMA table_info({table})"
            )}
            if any(actual.get(name) != kind for name, kind in columns.items()):
                raise sqlite3.DatabaseError("incompatible TurnStore schema")
            # Recovery orders turns/effects by rowid. WITHOUT ROWID stores are
            # incompatible even when their declared columns have the same names.
            self._connection.execute(f"SELECT rowid FROM {table} LIMIT 0")

    def _write(self):
        """Start a serializing writer transaction; always pair with commit/rollback."""
        if self._read_only:
            raise PermissionError("TurnStore is read-only")
        self._connection.execute("BEGIN IMMEDIATE")

    def create_session(self, session_id: str) -> None:
        session_id = _identifier("session_id", session_id)
        self._write()
        try:
            self._connection.execute("INSERT INTO sessions(session_id) VALUES (?)", (session_id,))
            self._connection.commit()
        except BaseException:
            self._connection.rollback()
            raise

    def append_user_message(self, session_id: str, content: str) -> dict[str, Any]:
        session_id = _identifier("session_id", session_id)
        if not isinstance(content, str):
            raise TypeError("content must be a string")
        envelope = {"role": "user", "content": content}
        self._write()
        try:
            cursor = self._connection.execute(
                "INSERT INTO messages(session_id, role, content) VALUES (?, 'user', ?)",
                (session_id, content),
            )
            self._connection.commit()
        except BaseException:
            self._connection.rollback()
            raise
        return {"id": cursor.lastrowid, **envelope}

    def sessions(self, *, max_sessions: int, max_metadata_bytes: int) -> tuple[str, ...]:
        """List all session identities in insertion order, or fail on overflow.

        Limits count identities and their strict UTF-8 bytes, not stored payloads.
        This single read owns only its cursor, never the caller's transaction.
        """
        for name, limit in (("max_sessions", max_sessions), ("max_metadata_bytes", max_metadata_bytes)):
            if type(limit) is not int or limit < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        identities = []
        size = 0
        with closing(self._connection.execute(
            "SELECT CAST(session_id AS BLOB) AS session_id, typeof(session_id) AS session_id_type "
            "FROM sessions ORDER BY rowid",
        )) as rows:
            for row in rows:
                if len(identities) >= max_sessions:
                    raise ValueError("sessions exceeds max_sessions")
                identity = _identifier("session_id", _stored_text(row, "session_id", self._text_encoding))
                size += len(identity.encode("utf-8", errors="strict"))
                if size > max_metadata_bytes:
                    raise ValueError("sessions exceeds max_metadata_bytes")
                identities.append(identity)
        return tuple(identities)

    def session_page(
        self, *, limit: int, max_metadata_bytes: int,
        after_id: int = 0, upper_id: int | None = None,
    ) -> dict[str, Any]:
        """Browse complete session identities within count and UTF-8 budgets.

        Reuse upper_id to exclude later inserts. Positions are local catalogue
        locators, not chronology or recovery facts. A byte-limited prefix can
        be continued; an identity too large for an empty page raises ValueError.
        """
        _validate_metadata_page(limit, max_metadata_bytes, after_id, upper_id)

        owns_snapshot = not self._connection.in_transaction
        if owns_snapshot:
            with closing(self._connection.execute("SAVEPOINT plaino_session_page")):
                pass
        try:
            with closing(self._connection.cursor()) as cursor:
                if upper_id is None:
                    cursor.execute("SELECT COALESCE(MAX(rowid), 0) FROM sessions")
                    upper_id = cursor.fetchone()[0]
                # Match the other page APIs without overflowing SQLite bindings.
                sqlite_max = 2**63 - 1
                cursor.execute(
                    "SELECT rowid AS id, CAST(session_id AS BLOB) AS session_id, "
                    "typeof(session_id) AS session_id_type FROM sessions "
                    "WHERE rowid > ? AND rowid <= ? ORDER BY rowid LIMIT ?",
                    (min(after_id, sqlite_max), min(upper_id, sqlite_max), min(limit, sqlite_max)),
                )
                result = []
                size = 0
                for row in cursor:
                    identity = _identifier("session_id", _stored_text(row, "session_id", self._text_encoding))
                    identity_bytes = len(identity.encode("utf-8", errors="strict"))
                    if size + identity_bytes > max_metadata_bytes:
                        if not result:
                            raise ValueError("session identity exceeds max_metadata_bytes; increase max_metadata_bytes")
                        break
                    result.append({"id": row["id"], "session_id": identity})
                    size += identity_bytes
                last_id = result[-1]["id"] if result else after_id
                cursor.execute(
                    "SELECT rowid FROM sessions WHERE rowid > ? AND rowid <= ? ORDER BY rowid LIMIT 1",
                    (min(last_id, sqlite_max), min(upper_id, sqlite_max)),
                )
                exhausted = cursor.fetchone() is None
                return {
                    "rows": result, "upper_id": upper_id,
                    "next_after_id": None if exhausted else last_id, "exhausted": exhausted,
                }
        finally:
            if owns_snapshot:
                with closing(self._connection.execute("RELEASE SAVEPOINT plaino_session_page")):
                    pass

    def messages(self, session_id: str) -> list[dict[str, Any]]:
        session_id = _identifier("session_id", session_id)
        with closing(self._connection.execute(
            "SELECT message_id, CAST(role AS BLOB) AS role, typeof(role) AS role_type, "
            "CAST(content AS BLOB) AS content, typeof(content) AS content_type "
            "FROM messages WHERE session_id = ? ORDER BY message_id",
            (session_id,),
        )) as rows:
            return [
                {"id": row["message_id"], "role": _stored_text(row, "role", self._text_encoding),
                 "content": _stored_text(row, "content", self._text_encoding)}
                for row in rows
            ]

    def events(self, session_id: str) -> list[dict[str, Any]]:
        """Return the append-only proposal, effect, and publication event log."""
        session_id = _identifier("session_id", session_id)
        with closing(self._connection.execute(
            "SELECT event_id, CAST(turn_id AS BLOB) AS turn_id, typeof(turn_id) AS turn_id_type, "
            "CAST(effect_id AS BLOB) AS effect_id, typeof(effect_id) AS effect_id_type, "
            "CAST(kind AS BLOB) AS kind, typeof(kind) AS kind_type, "
            "CAST(payload_json AS BLOB) AS payload_json, typeof(payload_json) AS payload_json_type FROM events "
            "WHERE session_id = ? ORDER BY event_id",
            (session_id,),
        )) as rows:
            return [
                {
                    "id": row["event_id"], "turn_id": _stored_text(row, "turn_id", self._text_encoding, nullable=True),
                    "effect_id": _stored_text(row, "effect_id", self._text_encoding, nullable=True),
                    "type": _stored_text(row, "kind", self._text_encoding),
                    "data": _stored_json(_stored_text(row, "payload_json", self._text_encoding)),
                }
                for row in rows
            ]

    def message_page(
        self, session_id: str, *, limit: int, max_bytes: int,
        after_id: int = 0, upper_id: int | None = None,
    ) -> dict[str, Any]:
        """Read bounded original messages; reuse upper_id to exclude appends.

        The byte budget counts compact UTF-8 JSON for each complete returned
        row envelope. Overflow fails the whole page, never a successful prefix.
        See docs/store.md for continuation and snapshot semantics.
        """
        return self._page(
            "messages", session_id, limit=limit, max_bytes=max_bytes,
            after_id=after_id, upper_id=upper_id,
        )

    def event_page(
        self, session_id: str, *, limit: int, max_bytes: int,
        after_id: int = 0, upper_id: int | None = None, turn_id: str | None = None,
    ) -> dict[str, Any]:
        """Read bounded original events, without deriving effect outcomes.

        Arguments and page envelopes match :meth:`message_page`. Only selected
        rows undergo text/JSON admission; continuation reads identities alone.
        An optional literal turn_id selects only that session's turn events.
        """
        return self._page(
            "events", session_id, limit=limit, max_bytes=max_bytes,
            after_id=after_id, upper_id=upper_id, turn_id=turn_id,
        )

    def _page(
        self, table: str, session_id: str, *, limit: int, max_bytes: int,
        after_id: int, upper_id: int | None, turn_id: str | None = None,
    ) -> dict[str, Any]:
        session_id = _identifier("session_id", session_id)
        selection = "session_id = ?"
        parameters = (session_id,)
        if turn_id is not None:
            turn_id = _identifier("turn_id", turn_id)
            selection += " AND turn_id = ?"
            parameters += (turn_id,)
        for name, value, minimum in (
            ("limit", limit, 1), ("max_bytes", max_bytes, 0), ("after_id", after_id, 0),
            ("upper_id", 0 if upper_id is None else upper_id, 0),
        ):
            if type(value) is not int or value < minimum:
                qualifier = "positive" if minimum else "nonnegative"
                raise ValueError(f"{name} must be a {qualifier} integer")

        if table == "messages":
            identity = "message_id"
            columns = (
                "message_id, CAST(role AS BLOB) AS role, typeof(role) AS role_type, "
                "CAST(content AS BLOB) AS content, typeof(content) AS content_type"
            )
        else:
            identity = "event_id"
            columns = (
                "event_id, CAST(turn_id AS BLOB) AS turn_id, typeof(turn_id) AS turn_id_type, "
                "CAST(effect_id AS BLOB) AS effect_id, typeof(effect_id) AS effect_id_type, "
                "CAST(kind AS BLOB) AS kind, typeof(kind) AS kind_type, "
                "CAST(payload_json AS BLOB) AS payload_json, typeof(payload_json) AS payload_json_type"
            )

        owns_snapshot = not self._connection.in_transaction
        if owns_snapshot:
            with closing(self._connection.execute("SAVEPOINT plaino_page")):
                pass
        try:
            with closing(self._connection.cursor()) as cursor:
                if upper_id is None:
                    cursor.execute(
                        f"SELECT COALESCE(MAX({identity}), 0) FROM {table} WHERE {selection}",
                        parameters,
                    )
                    upper_id = cursor.fetchone()[0]
                # SQLite integer bindings are signed 64-bit; larger caller
                # bounds/limits have the same meaning at the maximum row ID.
                sqlite_max = 2**63 - 1
                cursor.execute(
                    f"SELECT {columns} FROM {table} "
                    f"WHERE {selection} AND {identity} > ? AND {identity} <= ? "
                    f"ORDER BY {identity} LIMIT ?",
                    (*parameters, min(after_id, sqlite_max), min(upper_id, sqlite_max), min(limit, sqlite_max)),
                )
                result = []
                size = 0
                for row in cursor:
                    if table == "messages":
                        value = {
                            "id": row[identity], "role": _stored_text(row, "role", self._text_encoding),
                            "content": _stored_text(row, "content", self._text_encoding),
                        }
                    else:
                        value = {
                            "id": row[identity],
                            "turn_id": _stored_text(row, "turn_id", self._text_encoding, nullable=True),
                            "effect_id": _stored_text(row, "effect_id", self._text_encoding, nullable=True),
                            "type": _stored_text(row, "kind", self._text_encoding),
                            "data": _stored_json(_stored_text(row, "payload_json", self._text_encoding)),
                        }
                    size += _compact_json_bytes(value)
                    if size > max_bytes:
                        raise ValueError("page exceeds max_bytes")
                    result.append(value)
                last_id = result[-1]["id"] if result else after_id
                cursor.execute(
                    f"SELECT {identity} FROM {table} "
                    f"WHERE {selection} AND {identity} > ? AND {identity} <= ? "
                    f"ORDER BY {identity} LIMIT 1",
                    (*parameters, min(last_id, sqlite_max), min(upper_id, sqlite_max)),
                )
                exhausted = cursor.fetchone() is None
                return {
                    "rows": result, "upper_id": upper_id,
                    "next_after_id": None if exhausted else last_id, "exhausted": exhausted,
                }
        finally:
            if owns_snapshot:
                with closing(self._connection.execute("RELEASE SAVEPOINT plaino_page")):
                    pass

    def export_transcript(
        self, session_id: str, path: str | Path, *, limits: Limits,
        include_hashes: bool = False,
    ) -> int:
        """Export messages, then original events, from one read snapshot.

        Each group retains its own source IDs/order, without inferred chronology
        between tables. Import yields inert evidence, not recovered authority.
        The transcript exporter owns budgets, staging and iterator finalization.
        """
        session_id = _identifier("session_id", session_id)
        destination = Path(path).absolute()
        with closing(self._connection.execute("PRAGMA database_list")) as databases:
            source = next(row["file"] for row in databases if row["name"] == "main")
        if source and (destination.resolve() == Path(source).resolve()
                       or (destination.exists() and destination.samefile(source))):
            raise ValueError("transcript destination identifies the source database")

        def originals():
            owns_snapshot = not self._connection.in_transaction
            if owns_snapshot:
                self._connection.execute("SAVEPOINT plaino_export")
            try:
                with closing(self._connection.cursor()) as rows:
                    rows.execute("SELECT 1 FROM sessions WHERE session_id = ?", (session_id,))
                    if rows.fetchone() is None:
                        raise KeyError(f"unknown session_id: {session_id}")
                    rows.execute(
                        "SELECT message_id, CAST(session_id AS BLOB) AS session_id, "
                        "typeof(session_id) AS session_id_type, "
                        "CAST(role AS BLOB) AS role, typeof(role) AS role_type, "
                        "CAST(content AS BLOB) AS content, typeof(content) AS content_type "
                        "FROM messages WHERE session_id = ? ORDER BY message_id", (session_id,),
                    )
                    for row in rows:
                        yield Evidence(
                            f"message:{row['message_id']}", "message",
                            _stored_text(row, "role", self._text_encoding), row["message_id"], "recorded",
                            {"message_id": row["message_id"],
                             "session_id": _stored_text(row, "session_id", self._text_encoding),
                             "content": _stored_text(row, "content", self._text_encoding)},
                        )
                    rows.execute(
                        "SELECT event_id, CAST(session_id AS BLOB) AS session_id, "
                        "typeof(session_id) AS session_id_type, "
                        "CAST(turn_id AS BLOB) AS turn_id, typeof(turn_id) AS turn_id_type, "
                        "CAST(effect_id AS BLOB) AS effect_id, typeof(effect_id) AS effect_id_type, "
                        "CAST(kind AS BLOB) AS kind, typeof(kind) AS kind_type, "
                        "CAST(payload_json AS BLOB) AS payload_json, typeof(payload_json) AS payload_json_type "
                        "FROM events WHERE session_id = ? ORDER BY event_id", (session_id,),
                    )
                    for row in rows:
                        yield Evidence(
                            f"event:{row['event_id']}", "event", "store", row["event_id"],
                            _stored_text(row, "kind", self._text_encoding),
                            {"event_id": row["event_id"],
                             "session_id": _stored_text(row, "session_id", self._text_encoding),
                             "turn_id": _stored_text(row, "turn_id", self._text_encoding, nullable=True),
                             "effect_id": _stored_text(row, "effect_id", self._text_encoding, nullable=True),
                             "data": _stored_json(_stored_text(row, "payload_json", self._text_encoding))},
                        )
            finally:
                if owns_snapshot:
                    self._connection.execute("RELEASE SAVEPOINT plaino_export")

        return export_jsonl(originals(), destination, limits=limits, include_hashes=include_hashes)

    def begin_turn(self, session_id: str, turn_id: str, request: dict[str, Any]) -> dict[str, Any]:
        session_id = _identifier("session_id", session_id)
        turn_id = _identifier("turn_id", turn_id)
        request_json, request_value = _json_object("request", request)
        self._write()
        try:
            self._connection.execute(
                "INSERT INTO turns(turn_id, session_id, request_json) VALUES (?, ?, ?)",
                (turn_id, session_id, request_json),
            )
            self._connection.execute(
                "INSERT INTO events(session_id, turn_id, kind, payload_json) VALUES (?, ?, 'proposal', ?)",
                (session_id, turn_id, request_json),
            )
            self._connection.commit()
        except BaseException:
            self._connection.rollback()
            raise
        return {"turn_id": turn_id, "session_id": session_id, "status": "proposed", "request": request_value}

    def record_attempt(self, turn_id: str, effect_id: str, tool_call: dict[str, Any]) -> dict[str, Any]:
        turn_id = _identifier("turn_id", turn_id)
        effect_id = _identifier("effect_id", effect_id)
        call_json, call_value = _json_object("tool_call", tool_call)
        _validate_tool_call(call_value)
        self._write()
        try:
            turn = self._connection.execute(
                "SELECT session_id, response_json FROM turns WHERE turn_id = ?", (turn_id,)
            ).fetchone()
            if turn is None:
                raise KeyError(f"unknown turn_id: {turn_id}")
            if turn["response_json"] is not None:
                raise ValueError("cannot attempt an effect for a published turn")
            self._connection.execute(
                "INSERT INTO effects(effect_id, turn_id, call_id, tool_call_json) VALUES (?, ?, ?, ?)",
                (effect_id, turn_id, call_value["call_id"], call_json),
            )
            self._connection.execute(
                "INSERT INTO events(session_id, turn_id, effect_id, kind, payload_json) "
                "VALUES (?, ?, ?, 'attempt', ?)",
                (turn["session_id"], turn_id, effect_id, call_json),
            )
            self._connection.commit()
        except BaseException:
            self._connection.rollback()
            raise
        return {"effect_id": effect_id, "turn_id": turn_id, "status": "attempted", "tool_call": call_value}

    def record_observation(self, turn_id: str, effect_id: str, result: dict[str, Any]) -> dict[str, Any]:
        turn_id = _identifier("turn_id", turn_id)
        effect_id = _identifier("effect_id", effect_id)
        result_json, result_value = _json_object("result", result)
        self._write()
        try:
            effect = self._connection.execute(
                "SELECT e.turn_id, e.result_json, t.session_id FROM effects e "
                "JOIN turns t ON t.turn_id = e.turn_id WHERE e.effect_id = ?",
                (effect_id,),
            ).fetchone()
            if effect is None or effect["turn_id"] != turn_id:
                raise KeyError(f"unknown effect {effect_id} for turn {turn_id}")
            if effect["result_json"] is not None:
                raise ValueError("effect already has an observation")
            self._connection.execute("UPDATE effects SET result_json = ? WHERE effect_id = ?", (result_json, effect_id))
            self._connection.execute(
                "INSERT INTO events(session_id, turn_id, effect_id, kind, payload_json) "
                "VALUES (?, ?, ?, 'observation', ?)",
                (effect["session_id"], turn_id, effect_id, result_json),
            )
            self._connection.commit()
        except BaseException:
            self._connection.rollback()
            raise
        return {"effect_id": effect_id, "turn_id": turn_id, "status": "observed", "result": result_value}

    def publish_turn(self, turn_id: str, response: dict[str, Any]) -> dict[str, Any]:
        turn_id = _identifier("turn_id", turn_id)
        response_json, response_value = _json_object("response", response)
        self._write()
        try:
            turn = self._connection.execute(
                "SELECT session_id, response_json FROM turns WHERE turn_id = ?", (turn_id,)
            ).fetchone()
            if turn is None:
                raise KeyError(f"unknown turn_id: {turn_id}")
            if turn["response_json"] is not None:
                raise ValueError("turn is already published")
            unresolved = self._connection.execute(
                "SELECT 1 FROM effects WHERE turn_id = ? AND result_json IS NULL LIMIT 1", (turn_id,)
            ).fetchone()
            if unresolved:
                raise ValueError("cannot publish a turn with an unobserved effect")
            self._connection.execute("UPDATE turns SET response_json = ? WHERE turn_id = ?", (response_json, turn_id))
            self._connection.execute(
                "INSERT INTO messages(session_id, role, content) VALUES (?, 'assistant', ?)",
                (turn["session_id"], response_json),
            )
            self._connection.execute(
                "INSERT INTO events(session_id, turn_id, kind, payload_json) VALUES (?, ?, 'published', ?)",
                (turn["session_id"], turn_id, response_json),
            )
            self._connection.commit()
        except BaseException:
            self._connection.rollback()
            raise
        return {"turn_id": turn_id, "status": "published", "response": response_value}

    def publication(self, session_id: str, turn_id: str, *, max_bytes: int) -> dict[str, Any]:
        """Read one detached published response within a compact UTF-8 JSON budget.

        Require one matching publication event and no pending effects, else KeyError.
        The single statement shares the caller's snapshot without ending it.
        """
        session_id = _identifier("session_id", session_id)
        turn_id = _identifier("turn_id", turn_id)
        if type(max_bytes) is not int or max_bytes < 1:
            raise ValueError("max_bytes must be a positive integer")

        with closing(self._connection.cursor()) as cursor:
            cursor.execute(
                "SELECT CAST(t.response_json AS BLOB) AS response_json, "
                "typeof(t.response_json) AS response_json_type "
                "FROM turns t JOIN sessions s ON s.session_id = t.session_id "
                "WHERE t.session_id = ? AND t.turn_id = ? AND t.response_json IS NOT NULL "
                "AND (SELECT COUNT(*) = 1 AND MIN(p.session_id) = t.session_id AND COUNT(p.effect_id) = 0 "
                "FROM events p WHERE p.turn_id = t.turn_id AND p.kind = 'published') "
                "AND NOT EXISTS (SELECT 1 FROM effects e WHERE e.turn_id = t.turn_id "
                "AND e.result_json IS NULL)",
                (session_id, turn_id),
            )
            row = cursor.fetchone()
        if row is None:
            raise KeyError("no published response for this session and turn")
        response = _stored_json(_stored_text(row, "response_json", self._text_encoding))
        if _compact_json_bytes(response) > max_bytes:
            raise ValueError("publication exceeds max_bytes")
        return response

    def recovery_page(
        self, session_id: str, *, limit: int, max_effects: int, max_bytes: int,
        after_id: int = 0, upper_id: int | None = None,
    ) -> dict[str, Any]:
        """Inspect complete recovery records within explicit aggregate budgets.

        Rows add an insertion-position ``id`` to the :meth:`recover` envelope.
        Reusing upper_id excludes new turns, but does not freeze observations
        between calls. This read never reconciles or authorizes execution.
        """
        session_id = _identifier("session_id", session_id)
        for name, value, minimum in (
            ("limit", limit, 1), ("max_effects", max_effects, 0),
            ("max_bytes", max_bytes, 0), ("after_id", after_id, 0),
            ("upper_id", 0 if upper_id is None else upper_id, 0),
        ):
            if type(value) is not int or value < minimum:
                qualifier = "positive" if minimum else "nonnegative"
                raise ValueError(f"{name} must be a {qualifier} integer")

        owns_snapshot = not self._connection.in_transaction
        if owns_snapshot:
            with closing(self._connection.execute("SAVEPOINT plaino_recovery_page")):
                pass
        try:
            with closing(self._connection.cursor()) as turns, closing(self._connection.cursor()) as effects:
                if upper_id is None:
                    turns.execute("SELECT COALESCE(MAX(rowid), 0) FROM turns WHERE session_id = ?", (session_id,))
                    upper_id = turns.fetchone()[0]
                sqlite_max = 2**63 - 1
                turns.execute(
                    "SELECT " + _RECOVERY_COLUMNS + " FROM turns t "
                    "WHERE t.session_id = ? AND t.rowid > ? AND t.rowid <= ? ORDER BY t.rowid LIMIT ?",
                    (session_id, min(after_id, sqlite_max), min(upper_id, sqlite_max), min(limit, sqlite_max)),
                )
                result = []
                size = effect_count = 0
                for turn in turns:
                    value = {"id": turn["id"], **self._recovery_record(
                        turn, effects, max_effects=max_effects - effect_count,
                    )}
                    effect_count += len(value["effects"])
                    size += _compact_json_bytes(value)
                    if size > max_bytes:
                        raise ValueError("recovery page exceeds max_bytes")
                    result.append(value)
                last_id = result[-1]["id"] if result else after_id
                turns.execute(
                    "SELECT rowid FROM turns WHERE session_id = ? AND rowid > ? AND rowid <= ? "
                    "ORDER BY rowid LIMIT 1",
                    (session_id, min(last_id, sqlite_max), min(upper_id, sqlite_max)),
                )
                exhausted = turns.fetchone() is None
                return {
                    "rows": result, "upper_id": upper_id,
                    "next_after_id": None if exhausted else last_id, "exhausted": exhausted,
                }
        finally:
            if owns_snapshot:
                with closing(self._connection.execute("RELEASE SAVEPOINT plaino_recovery_page")):
                    pass

    def unpublished_page(
        self, *, limit: int, max_metadata_bytes: int,
        after_id: int = 0, upper_id: int | None = None,
    ) -> dict[str, Any]:
        """Locate unpublished turns across sessions, including those without attempts.

        Positions address recovery_page. Counts include local markers and do not
        classify the turn or authorize more work. Reuse upper_id to fence inserts.
        """
        return self._locator_page("turns", limit, max_metadata_bytes, after_id, upper_id)

    def unobserved_page(
        self, *, limit: int, max_metadata_bytes: int,
        after_id: int = 0, upper_id: int | None = None,
    ) -> dict[str, Any]:
        """Locate unobserved effects without decoding their turn payloads.

        The effect row position is the continuation cursor. Reusing the
        captured upper boundary fences later attempts, while each call reads
        the current ``result_json IS NULL`` state.
        """
        return self._locator_page("effects", limit, max_metadata_bytes, after_id, upper_id)

    def _locator_page(
        self, table: str, limit: int, max_metadata_bytes: int, after_id: int, upper_id: int | None,
    ) -> dict[str, Any]:
        _validate_metadata_page(limit, max_metadata_bytes, after_id, upper_id)
        if table == "turns":
            query, outcome, label = _UNPUBLISHED_SELECT, "response_json", "unpublished turn"
            identities = ("session_id", "turn_id")
            numbers = ("id",)
        else:
            query, outcome, label = _UNOBSERVED_SELECT, "result_json", "unobserved effect"
            identities = ("session_id", "turn_id", "effect_id", "call_id")
            numbers = ("id", "turn_position")

        owns_snapshot = not self._connection.in_transaction
        if owns_snapshot:
            with closing(self._connection.execute("SAVEPOINT plaino_locator_page")):
                pass
        try:
            with closing(self._connection.cursor()) as cursor:
                if upper_id is None:
                    cursor.execute(f"SELECT COALESCE(MAX(rowid), 0) FROM {table}")
                    upper_id = cursor.fetchone()[0]
                sqlite_max = 2**63 - 1
                cursor.execute(
                    query,
                    (min(after_id, sqlite_max), min(upper_id, sqlite_max), min(limit, sqlite_max)),
                )
                result = []
                exhausted = False
                size = 0
                for row in cursor:
                    values = {
                        name: _identifier(name, _stored_text(row, name, self._text_encoding))
                        for name in identities
                    }
                    identity_bytes = sum(
                        len(value.encode("utf-8", errors="strict")) for value in values.values()
                    )
                    if size + identity_bytes > max_metadata_bytes:
                        if not result:
                            raise ValueError(
                                f"{label} identities exceed max_metadata_bytes; "
                                "increase max_metadata_bytes"
                            )
                        break
                    result.append({**{name: row[name] for name in numbers}, **values})
                    size += identity_bytes
                else:
                    exhausted = True
                    if len(result) == limit:
                        cursor.execute(
                            f"SELECT rowid FROM {table} WHERE {outcome} IS NULL "
                            "AND rowid > ? AND rowid <= ? ORDER BY rowid LIMIT 1",
                            (result[-1]["id"], min(upper_id, sqlite_max)),
                        )
                        exhausted = cursor.fetchone() is None
                if table == "turns" and result:
                    _count_page_effects(cursor, result, self._text_encoding)
                return {
                    "rows": result, "upper_id": upper_id,
                    "next_after_id": None if exhausted else result[-1]["id"], "exhausted": exhausted,
                }
        finally:
            if owns_snapshot:
                with closing(self._connection.execute("RELEASE SAVEPOINT plaino_locator_page")):
                    pass

    def _attempt_identities(self, row: sqlite3.Row) -> dict[str, str]:
        return {
            name: _identifier(name, _stored_text(row, name, self._text_encoding))
            for name in _ATTEMPT_IDS
        }

    def read_unobserved_attempt(self, locator: dict[str, Any], *, max_bytes: int) -> dict[str, Any]:
        """Read only the original call for a still-unobserved effect in this database."""
        if type(max_bytes) is not int or max_bytes < 0:
            raise ValueError("max_bytes must be a nonnegative integer")
        attempt = self._unobserved_attempt(locator)
        if _compact_json_bytes(attempt) > max_bytes:
            raise ValueError("unobserved attempt exceeds max_bytes")
        return attempt

    def _unobserved_attempt(self, locator: dict[str, Any], *, function_only: bool = False) -> dict[str, Any]:
        if type(locator) is not dict or locator.keys() != {"id", "turn_position", *_ATTEMPT_IDS}:
            raise ValueError("invalid attempt locator")
        locator = locator.copy()
        for name in ("id", "turn_position"):
            if type(locator[name]) is not int or not 0 < locator[name] < 2**63:
                raise ValueError("invalid attempt position")
        for name in _ATTEMPT_IDS:
            if type(locator[name]) is not str or not locator[name].strip():
                raise ValueError("invalid attempt identity")
            try:
                locator[name].encode("utf-8")
            except UnicodeEncodeError:
                raise ValueError("invalid attempt identity") from None
        with closing(self._connection.execute(
            f"SELECT {_ATTEMPT_COLUMNS}, CAST(e.tool_call_json AS BLOB) AS tool_call_json, "
            "typeof(e.tool_call_json) AS tool_call_json_type "
            "FROM effects e JOIN turns t ON t.turn_id = e.turn_id "
            "WHERE e.rowid = :id AND t.rowid = :turn_position "
            "AND t.session_id = :session_id AND t.turn_id = :turn_id "
            "AND e.effect_id = :effect_id AND e.call_id = :call_id "
            "AND e.result_json IS NULL AND t.response_json IS NULL"
            + (_FUNCTION_FILTER if function_only else ""), locator,
        )) as cursor:
            row = cursor.fetchone()
        if row is None:
            raise ValueError("no matching unobserved attempt")
        stored = {"id": row["id"], "turn_position": row["turn_position"], **self._attempt_identities(row)}
        if stored != locator:
            raise ValueError("inconsistent stored attempt identity")
        call = _stored_json(_stored_text(row, "tool_call_json", self._text_encoding))
        try:
            _validate_tool_call(call)
        except (TypeError, ValueError):
            raise ValueError("invalid stored tool call") from None
        if call["call_id"] != stored["call_id"]:
            raise ValueError("inconsistent stored call identity")
        return {**stored, "status": "unknown", "tool_call": call}

    def read_pending_dispatch(
        self, locator: dict[str, Any], *, max_bytes: int, max_effects: int,
    ) -> recovery.PendingDispatch:
        """Inspect one pending function and its diagnostic without loading the turn."""
        if type(max_bytes) is not int or max_bytes < 0:
            raise ValueError("max_bytes must be a nonnegative integer")
        if type(max_effects) is not int or max_effects < 1:
            raise ValueError("max_effects must be a positive integer")
        owns_snapshot = not self._connection.in_transaction
        if owns_snapshot:
            self._connection.execute("SAVEPOINT plaino_pending_dispatch").close()
        try:
            attempt = self._unobserved_attempt(locator, function_only=True)
            turn_id, effect_id = attempt["turn_id"], attempt["effect_id"]
            effects = [{**attempt, "result": None}]
            diagnostic = self._dispatch_diagnostic(turn_id, effect_id, max_effects)
            if diagnostic is not None:
                effects.append(diagnostic)
        finally:
            if owns_snapshot:
                self._connection.execute("RELEASE SAVEPOINT plaino_pending_dispatch").close()
        report = recovery._inspect_dispatch_effects(
            recovery._json_value(effects), session_id=attempt["session_id"], turn_id=turn_id, effect_id=effect_id,
        )
        if _compact_json_bytes(asdict(report)) > max_bytes:
            raise ValueError("pending dispatch exceeds max_bytes")
        return report

    def _dispatch_diagnostic(self, turn_id: str, effect_id: str, max_effects: int) -> dict[str, Any] | None:
        """Check for competing links before fetching only the named diagnostic body."""
        with closing(self._connection.execute(
            "SELECT 1 FROM effects WHERE turn_id = ? LIMIT 1 OFFSET ?",
            (turn_id, min(max_effects, 2**63 - 1)),
        )) as cursor:
            if cursor.fetchone() is not None:
                raise ValueError("pending dispatch exceeds max_effects")
        dispatch_id = f"{turn_id}:dispatch:{effect_id}"
        with closing(self._connection.execute(
            _DISPATCH_CONFLICT, {"turn_id": turn_id, "dispatch_id": dispatch_id, "effect_id": effect_id},
        )) as cursor:
            if cursor.fetchone() is not None:
                raise ValueError("inconsistent dispatch identity")
        with closing(self._connection.execute(
            f"SELECT {_EFFECT_COLUMNS} FROM effects WHERE turn_id = ? AND call_id = ?",
            (turn_id, dispatch_id),
        )) as cursor:
            row = cursor.fetchone()
            if row is None:
                return None
            if cursor.fetchone() is not None:
                raise ValueError("duplicate dispatch observation")
            return self._recovery_effect(row)

    def recover(self, session_id: str | None = None) -> list[dict[str, Any]]:
        """Project turns and effects from one snapshot without replaying effects."""
        if session_id is not None:
            session_id = _identifier("session_id", session_id)
        clauses = []
        parameters: list[str] = []
        if session_id is not None:
            clauses.append("t.session_id = ?")
            parameters.append(session_id)
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        # A savepoint keeps even the final turn's effects on the turn query's
        # snapshot. Inspection does not issue BEGIN or reserve the writer;
        # admission may inspect recovery before validating a new request.
        owns_snapshot = not self._connection.in_transaction
        if owns_snapshot:
            self._connection.execute("SAVEPOINT plaino_recovery")
        try:
            with closing(self._connection.cursor()) as turns, closing(self._connection.cursor()) as effects:
                turns.execute(
                    "SELECT " + _RECOVERY_COLUMNS + " FROM turns t"
                    + where + " ORDER BY t.rowid", parameters,
                )
                recovered = []
                for turn in turns:
                    recovered.append(self._recovery_record(turn, effects))
                return recovered
        finally:
            # Nothing was written, so releasing also handles query/JSON errors.
            # A caller's transaction and its snapshot belong to that caller.
            if owns_snapshot:
                self._connection.execute("RELEASE SAVEPOINT plaino_recovery")

    def _recovery_record(
        self, turn: sqlite3.Row, effects: sqlite3.Cursor, *, max_effects: int | None = None,
    ) -> dict[str, Any]:
        """Admit one complete turn with the caller's snapshot and effect budget."""
        turn_id = _stored_text(turn, "turn_id", self._text_encoding)
        stored_session_id = _stored_text(turn, "session_id", self._text_encoding)
        request = _stored_json(_stored_text(turn, "request_json", self._text_encoding))
        response_text = _stored_text(turn, "response_json", self._text_encoding, nullable=True)
        response = _stored_json(response_text) if response_text is not None else None
        effects.execute(f"SELECT {_EFFECT_COLUMNS} FROM effects WHERE turn_id = ? ORDER BY rowid", (turn_id,))
        effect_values = []
        for effect in effects:
            if max_effects is not None and len(effect_values) >= max_effects:
                raise ValueError("recovery page exceeds max_effects")
            effect_values.append(self._recovery_effect(effect))
        status = "published" if response is not None else "proposed"
        if any(effect["status"] == "unknown" for effect in effect_values):
            status = "needs_reconciliation"
        return {
            "turn_id": turn_id, "session_id": stored_session_id, "status": status,
            "request": request, "response": response,
            "effects": effect_values,
        }

    def _recovery_effect(self, effect: sqlite3.Row) -> dict[str, Any]:
        result_text = _stored_text(effect, "result_json", self._text_encoding, nullable=True)
        return {
            "effect_id": _stored_text(effect, "effect_id", self._text_encoding),
            "call_id": _stored_text(effect, "call_id", self._text_encoding),
            "status": "observed" if result_text is not None else "unknown",
            "tool_call": _stored_json(_stored_text(effect, "tool_call_json", self._text_encoding)),
            "result": _stored_json(result_text) if result_text is not None else None,
        }

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> TurnStore:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
