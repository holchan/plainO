"""Read the CLI-owned project locator without activating a conversation."""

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
