"""Bind or read the CLI-owned project locator without activating a conversation."""

from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
import sqlite3


@dataclass(frozen=True)
class CliBinding:
    """Original CLI locator, not authority or permission to open its target."""

    session_id: str
    governing_path: str
    project_scope: str


@dataclass(frozen=True)
class _LiteralText:
    """Bind text directly without invoking a host's SQLite adapter for str."""

    value: str

    def __conform__(self, protocol):
        return self.value if protocol is sqlite3.PrepareProtocol else None


def bind_cli_session(
    state_path: str | Path, session_id: str, *, governing_path: str | Path,
    project_scope: str,
) -> CliBinding:
    """Bind an existing empty session; callers serialize same-session use.

    This records a locator only, not authority or permission to send work.
    """
    from plaino.governing_state import GoverningStore
    from plaino.store import TurnStore

    if not isinstance(session_id, str) or not str.__str__(session_id).strip():
        raise ValueError("session_id must be a nonempty string")
    if not isinstance(project_scope, str) or not str.__str__(project_scope).strip():
        raise ValueError("project_scope must be a nonempty string")
    session_id = str.__str__(session_id)
    project_scope = str.__str__(project_scope)
    session_id.encode("utf-8", errors="strict")
    project_scope.encode("utf-8", errors="strict")
    governing_path = str(Path(governing_path).resolve())
    GoverningStore(governing_path, read_only=True)
    store = TurnStore(state_path, read_only=True)
    store.close()
    result = CliBinding(session_id, governing_path, project_scope)
    database = Path(state_path).resolve().as_uri() + "?mode=rw"
    with closing(sqlite3.connect(database, uri=True)) as connection, connection:
        connection.execute("BEGIN IMMEDIATE")
        encoding = connection.execute("PRAGMA encoding").fetchone()[0]
        if encoding in ("UTF-16le", "UTF-16be") and any(
            "\ufffe" in value or "\uffff" in value
            for value in (session_id, governing_path, project_scope)
        ):
            raise ValueError("U+FFFE and U+FFFF are unsupported in UTF-16 CLI bindings; use UTF-8")
        selector = _LiteralText(session_id)
        sessions = connection.execute(
            "SELECT session_id FROM sessions WHERE session_id=? COLLATE BINARY LIMIT 2", (selector,),
        ).fetchall()
        if len(sessions) != 1 or sessions[0][0] != session_id:
            raise KeyError("session not found or ambiguous")
        exists = connection.execute(
            "SELECT type FROM sqlite_schema WHERE name='plaino_cli_bindings' COLLATE BINARY"
        ).fetchone()
        if exists is not None and exists != ("table",):
            raise ValueError("invalid CLI binding metadata")
        rows = connection.execute(
            "SELECT governing_path, project_scope FROM plaino_cli_bindings "
            "WHERE session_id=? COLLATE BINARY LIMIT 2", (selector,),
        ).fetchall() if exists else []
        if rows:
            if len(rows) != 1 or rows[0] != (governing_path, project_scope):
                raise ValueError("session binding differs; use the original project configuration")
            return result
        if connection.execute(
            "SELECT 1 FROM turns WHERE session_id=? COLLATE BINARY LIMIT 1", (selector,),
        ).fetchone():
            raise ValueError("choose a new session ID for this project binding")
        connection.execute("""CREATE TABLE IF NOT EXISTS plaino_cli_bindings (
            session_id TEXT PRIMARY KEY, governing_path TEXT NOT NULL, project_scope TEXT NOT NULL
        )""")
        connection.execute(
            "INSERT INTO plaino_cli_bindings VALUES (?, ?, ?)",
            (selector, _LiteralText(governing_path), _LiteralText(project_scope)),
        )
    return result


def read_cli_binding(
    state_path: str | Path, session_id: str, *, max_metadata_bytes: int,
) -> CliBinding | None:
    """Read one exact session in a read-only snapshot of an existing journal.

    Return None for a known unbound session, including legacy journals. Raise
    KeyError for an absent session and ValueError for invalid/ambiguous metadata,
    overflow or an unreadable journal. Errors never include stored values.
    The budget counts the three returned strings in strict UTF-8, without
    normalization. No governing file, history or attempted effect is read.
    """
    if not isinstance(session_id, str):
        raise ValueError("session_id must be a nonempty string")
    session_id = str.__str__(session_id)
    if not session_id.strip():
        raise ValueError("session_id must be a nonempty string")
    if type(max_metadata_bytes) is not int or max_metadata_bytes < 0:
        raise ValueError("max_metadata_bytes must be a nonnegative integer")
    try:
        session_id.encode("utf-8", errors="strict")
        selector = _LiteralText(session_id)
        database = Path(state_path).resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(database, uri=True, isolation_level=None)) as connection:
            connection.execute("BEGIN")
            encoding = connection.execute("PRAGMA encoding").fetchone()[0]

            def table_exists(name):
                row = connection.execute(
                    "SELECT type FROM sqlite_schema WHERE name=? COLLATE BINARY", (_LiteralText(name),),
                ).fetchone()
                if row is not None and row != ("table",):
                    raise ValueError("invalid CLI binding metadata")
                return row is not None

            def selected_strings(table, columns):
                selection = ", ".join(
                    f"CAST({column} AS BLOB), typeof({column})" for column in columns
                )
                rows = connection.execute(
                    f"SELECT {selection} FROM {table} "
                    "WHERE session_id=? COLLATE BINARY LIMIT 2", (selector,),
                ).fetchall()
                if len(rows) > 1:
                    raise ValueError("ambiguous CLI binding metadata")
                if not rows:
                    return None
                row = rows[0]
                values = []
                for index in range(0, len(row), 2):
                    if row[index + 1] != "text":
                        raise ValueError("invalid CLI binding metadata")
                    value = row[index].decode(encoding, errors="strict")
                    if not value.strip():
                        raise ValueError("invalid CLI binding metadata")
                    values.append(value)
                if values[0] != session_id:
                    raise ValueError("invalid CLI binding metadata")
                return tuple(values)

            if not table_exists("sessions"):
                raise ValueError("invalid CLI binding metadata")
            if selected_strings("sessions", ("session_id",)) is None:
                raise KeyError("session not found")
            if not table_exists("plaino_cli_bindings"):
                return None
            values = selected_strings(
                "plaino_cli_bindings", ("session_id", "governing_path", "project_scope"),
            )
            if values is None:
                return None
            if sum(len(value.encode("utf-8", errors="strict")) for value in values) > max_metadata_bytes:
                raise ValueError("CLI binding exceeds max_metadata_bytes")
            return CliBinding(*values)
    except (sqlite3.Error, UnicodeError):
        raise ValueError("unreadable CLI binding metadata") from None
