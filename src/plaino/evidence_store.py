"""Explicit SQLite archival and revision-pinned retrieval of original text."""

from collections.abc import Iterable
import codecs
from contextlib import closing, contextmanager
from hashlib import sha256
from os import PathLike, fspath
from pathlib import Path
import re
import sqlite3

from .context import Passage, Record, Source, select
from .context_selection import MissingSourceError, StaleSourceError


class SourceConflictError(ValueError):
    """A pinned identity has a different origin role or original text."""


class ScopeDeniedError(PermissionError):
    """The source scope is absent from this instance's explicit allowlist."""


class _LiteralText:
    """Adapt once to native SQLite TEXT without invoking the host's str adapter."""

    def __init__(self, value: str):
        self.value = value

    def __conform__(self, protocol):
        if protocol is sqlite3.PrepareProtocol:
            return self.value
        return None


def _text_params(*values: str) -> tuple[_LiteralText, ...]:
    return tuple(map(_LiteralText, values))


def _unicode(value: str) -> None:
    if any("\ud800" <= char <= "\udfff" for char in value):
        raise ValueError("evidence strings must contain only Unicode scalar values")


def _name(name: str, value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    _unicode(value)


def _source(value: Source) -> None:
    if not isinstance(value, Source):
        raise TypeError("source must be a Source")
    for name in ("scope", "key", "revision", "role"):
        _name(f"source {name}", getattr(value, name))


def _validate_digest(expected_sha256: str) -> None:
    if not isinstance(expected_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
        raise ValueError("expected_sha256 must be a lowercase SHA-256 digest")


def _check_encoding(db: sqlite3.Connection, strings: Iterable[str]) -> None:
    # SQLite replaces these scalars with U+FFFD when converting UTF-8 bindings
    # to UTF-16. Check before writes AND predicates, which could alias identities.
    if db.execute("PRAGMA encoding").fetchone()[0] in (b"UTF-16le", b"UTF-16be"):
        if any("\ufffe" in value or "\uffff" in value for value in strings):
            raise ValueError("U+FFFE and U+FFFF are unsupported in UTF-16 evidence databases; use UTF-8")


def _record(row: tuple) -> Record:
    # Decode SQLite's UTF-8 interface bytes ourselves to keep invalid private
    # payloads out of diagnostics. Non-TEXT cells are filtered to NULL by SQL.
    try:
        scope, key, revision, role, text = (cell.decode("utf-8") for cell in row)
        value = Record(Source(scope, key, revision, role), text)
        _source(value.source)
        return value
    except (AttributeError, TypeError, ValueError):
        raise ValueError("invalid stored evidence record") from None


_RECORD_COLUMNS = """
    CASE WHEN typeof(scope) = 'text' THEN scope END,
    CASE WHEN typeof(source_key) = 'text' THEN source_key END,
    CASE WHEN typeof(revision) = 'text' THEN revision END,
    CASE WHEN typeof(role) = 'text' THEN role END,
    CASE WHEN typeof(original_text) = 'text' THEN original_text END
"""


def _stored_text_chunks(db: sqlite3.Connection, column: str, rowid: int, encoding: str):
    """Decode a stored TEXT field strictly with fixed-size Python scratch space."""
    decoder = codecs.getincrementaldecoder(encoding)(errors="strict")
    with db.blobopen("plaino_evidence_records", column, rowid, readonly=True) as blob:
        try:
            while True:
                chunk = blob.read(4096)
                yield decoder.decode(chunk, final=not chunk)
                if not chunk:
                    break
        except UnicodeError:
            raise ValueError("invalid stored evidence record") from None


def _line_chunks(chunks: Iterable[str]):
    """Keep a possible CRLF together without buffering a physical line."""
    pending = ""
    for chunk in chunks:
        text = pending + chunk
        if text.endswith("\r"):
            pending = "\r"
            text = text[:-1]
        else:
            pending = ""
        if text:
            yield text
    if pending:
        yield pending


def _stored_fields_size(
    db: sqlite3.Connection, rowid: int, encoding: str, columns: tuple[str, ...],
) -> int:
    """Validate and measure stored fields without materializing them.

    Incremental BLOB reads expose the file encoding, not SQLite's UTF-8 text
    interface. Decode strictly in fixed chunks and count re-encoded UTF-8 bytes.
    Finish validating even an oversized row, preserving the stored-row error
    precedence without allocating a rejected payload.
    """
    size = 0
    for column in columns:
        nonblank = False
        for text in _stored_text_chunks(db, column, rowid, encoding):
            size += len(text.encode("utf-8", errors="strict"))
            nonblank = nonblank or bool(text.strip())
        if column != "original_text" and not nonblank:
            raise ValueError("invalid stored evidence record")
    return size


class EvidenceStore:
    """Own original records in a caller-selected file, without implicit discovery.

    Each operation opens a fresh connection and short transaction. The caller
    supplies trusted scope policy; the allowlist is not database authentication.
    No connection, background worker, derived cache or current-revision pointer
    is retained. Importing this module performs no file access.
    """

    def __init__(
        self, db_path: str | PathLike[str], *, allowed_scopes: Iterable[str],
    ) -> None:
        if isinstance(allowed_scopes, (str, bytes)):
            raise TypeError("allowed_scopes must be an iterable of scope strings")
        scopes = set()
        for scope in allowed_scopes:
            _name("allowed scope", scope)
            scopes.add(scope)
        self._allowed_scopes = frozenset(scopes)
        path = fspath(db_path)
        _name("db_path", path)
        if path == ":memory:":
            raise ValueError("db_path must name an on-disk SQLite database")
        # Pin relative paths once, even if the caller later changes directory.
        self._db_path = str(Path(path).absolute())
        with self._transaction(write=True) as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS plaino_evidence_meta (
                    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                    schema_version INTEGER NOT NULL
                )
            """)
            versions = db.execute("""
                SELECT singleton, schema_version, typeof(schema_version)
                FROM plaino_evidence_meta
            """).fetchall()
            if not versions:
                db.execute("INSERT INTO plaino_evidence_meta VALUES (1, 1)")
            elif versions != [(1, 1, b"integer")]:
                raise ValueError("unsupported evidence schema version; expected version 1")
            db.execute("""
                CREATE TABLE IF NOT EXISTS plaino_evidence_records (
                    scope TEXT NOT NULL,
                    source_key TEXT NOT NULL,
                    revision TEXT NOT NULL,
                    role TEXT NOT NULL,
                    original_text TEXT NOT NULL,
                    PRIMARY KEY (scope, source_key, revision)
                )
            """)

    @property
    def allowed_scopes(self) -> frozenset[str]:
        return self._allowed_scopes

    def _allow(self, scope: str) -> None:
        if scope not in self._allowed_scopes:
            raise ScopeDeniedError("source scope is not allowed")

    @contextmanager
    def _transaction(self, *, write: bool = False, read_only: bool = False):
        if read_only:
            from urllib.parse import quote

            database = "file:" + quote(self._db_path, safe=":") + "?mode=ro"
        else:
            database = self._db_path
        with closing(sqlite3.connect(database, uri=read_only, isolation_level=None)) as db:
            # TEXT arrives as UTF-8 regardless of the file's PRAGMA encoding.
            # CAST AS BLOB would instead expose the on-disk UTF-8/UTF-16 bytes.
            db.text_factory = bytes
            db.execute("PRAGMA synchronous = FULL")
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            try:
                yield db
                db.commit()
            except BaseException:
                db.rollback()
                raise

    def archive(self, records: Iterable[Record]) -> int:
        """Atomically archive a batch; return the number of newly stored records.

        Exact repeats are idempotent. Reusing (scope, key, revision) with different
        text or role fails the entire batch. Consume and validate caller iterators
        before acquiring a write lock; callers must bound their input batches.
        """
        pending: dict[tuple[str, str, str], Record] = {}
        for value in records:
            if not isinstance(value, Record):
                raise TypeError("records must contain Record values")
            _source(value.source)
            self._allow(value.source.scope)
            _unicode(value.text)
            source = value.source
            identity = (source.scope, source.key, source.revision)
            if identity in pending and pending[identity] != value:
                raise SourceConflictError("pinned source identity conflicts with original evidence")
            pending[identity] = value
        if not pending:
            return 0

        inserted = 0
        with self._transaction(write=True) as db:
            _check_encoding(db, (
                text for value in pending.values()
                for text in (value.source.scope, value.source.key, value.source.revision,
                             value.source.role, value.text)
            ))
            for identity, value in pending.items():
                row = db.execute(f"""
                    SELECT {_RECORD_COLUMNS} FROM plaino_evidence_records
                    WHERE scope = ? AND source_key = ? AND revision = ?
                """, _text_params(*identity)).fetchone()
                if row is not None:
                    if _record(row) != value:
                        raise SourceConflictError("pinned source identity conflicts with original evidence")
                    continue
                db.execute("""
                    INSERT INTO plaino_evidence_records
                        (scope, source_key, revision, role, original_text)
                    VALUES (?, ?, ?, ?, ?)
                """, _text_params(*identity, value.source.role, value.text))
                inserted += 1
        return inserted

    def get(self, source: Source) -> Record:
        """Retrieve an exact revision and role; never substitute a newer revision."""
        _source(source)
        self._allow(source.scope)
        with self._transaction() as db:
            _check_encoding(db, (source.scope, source.key, source.revision, source.role))
            row = db.execute(f"""
                SELECT {_RECORD_COLUMNS} FROM plaino_evidence_records
                WHERE scope = ? AND source_key = ? AND revision = ?
            """, _text_params(source.scope, source.key, source.revision)).fetchone()
            if row is None:
                exists = db.execute("""
                    SELECT 1 FROM plaino_evidence_records
                    WHERE scope = ? AND source_key = ? LIMIT 1
                """, _text_params(source.scope, source.key)).fetchone()
                if exists is None:
                    raise MissingSourceError("no archived source matches the requested scope and key")
                raise StaleSourceError("requested pinned revision is unavailable")
            value = _record(row)
            if value.source != source:
                raise SourceConflictError("pinned source role conflicts with original evidence")
            return value

    @contextmanager
    def _pinned_text(self, source: Source, *, read_only: bool = False):
        """Yield the matching pin (None on role conflict) and body in one snapshot."""
        _source(source)
        self._allow(source.scope)
        with self._transaction(read_only=read_only) as db:
            _check_encoding(db, (source.scope, source.key, source.revision, source.role))
            row = db.execute("""
                SELECT rowid,
                       CASE WHEN typeof(scope) = 'text' THEN scope END,
                       CASE WHEN typeof(source_key) = 'text' THEN source_key END,
                       CASE WHEN typeof(revision) = 'text' THEN revision END,
                       CASE WHEN role = ? COLLATE BINARY THEN role END,
                       typeof(role), typeof(original_text)
                FROM plaino_evidence_records
                WHERE scope = ? AND source_key = ? AND revision = ?
            """, _text_params(source.role, source.scope, source.key, source.revision)).fetchone()
            if row is None:
                exists = db.execute("""
                    SELECT 1 FROM plaino_evidence_records
                    WHERE scope = ? AND source_key = ? LIMIT 1
                """, _text_params(source.scope, source.key)).fetchone()
                if exists is None:
                    raise MissingSourceError("no archived source matches the requested scope and key")
                raise StaleSourceError("requested pinned revision is unavailable")
            if row[5:] != (b"text", b"text") or None in row[1:4]:
                raise ValueError("invalid stored evidence record")
            encoding = {b"UTF-8": "utf-8", b"UTF-16le": "utf-16-le",
                        b"UTF-16be": "utf-16-be"}[db.execute("PRAGMA encoding").fetchone()[0]]
            if row[4] is None:
                _stored_fields_size(db, row[0], encoding, ("role",))
                stored_source = None
            else:
                stored_source = _record((*row[1:5], b"")).source
            with closing(_stored_text_chunks(db, "original_text", row[0], encoding)) as chunks:
                yield stored_source, chunks

    def select(
        self, source: Source, *, start: int, end: int, max_selected_bytes: int | None = None,
        expected_sha256: str | None = None,
    ) -> Passage:
        """Copy a pinned character range, optionally verifying the complete UTF-8 text.

        A finite allowance or digest triggers one incremental snapshot scan.
        The allowance bounds retained text, not scan time, source metadata or
        SQLite's native page cache.
        """
        if max_selected_bytes is None and expected_sha256 is None:
            return select(self.get(source), start=start, end=end)
        if max_selected_bytes is not None and (type(max_selected_bytes) is not int or max_selected_bytes < 0):
            raise ValueError("max_selected_bytes must be a nonnegative integer")
        digest = None
        if expected_sha256 is not None:
            _validate_digest(expected_sha256)
            digest = sha256()
        with self._pinned_text(source, read_only=digest is not None) as (stored_source, chunks):
            valid_bounds = (type(start) is int and type(end) is int
                            and 0 <= start <= end)
            parts = []
            offset = size = 0
            overflow = False
            for text in chunks:
                if digest is not None:
                    digest.update(text.encode("utf-8"))
                next_offset = offset + len(text)
                if valid_bounds and start < next_offset and end > offset and not overflow:
                    part = text[max(0, start - offset):end - offset]
                    if max_selected_bytes is not None:
                        size += len(part.encode("utf-8"))
                        overflow = size > max_selected_bytes
                    if overflow:
                        parts.clear()
                    else:
                        parts.append(part)
                offset = next_offset
            # Finish validating even after overflow or after the selected range.
            if stored_source != source:
                raise SourceConflictError("pinned source role conflicts with original evidence")
            if digest is not None and digest.hexdigest() != expected_sha256:
                raise StaleSourceError("archived original does not match expected_sha256")
            for name, bound in (("start", start), ("end", end)):
                if type(bound) is not int or bound < 0:
                    raise ValueError(f"{name} must be a nonnegative integer")
            if not start <= end <= offset:
                raise ValueError("selection must satisfy 0 <= start <= end <= text length")
            if overflow:
                raise ValueError("selection exceeds max_selected_bytes")
            return Passage(stored_source, start, end, "".join(parts))

    def select_lines(
        self, source: Source, *, start_line: int, end_line: int,
        max_selected_bytes: int, expected_sha256: str,
    ) -> Passage:
        """Quote inclusive physical lines after verifying the complete UTF-8 original."""
        if type(start_line) is not int or type(end_line) is not int or not 1 <= start_line <= end_line:
            raise ValueError("selection must satisfy 1 <= start_line <= end_line")
        if type(max_selected_bytes) is not int or max_selected_bytes < 0:
            raise ValueError("max_selected_bytes must be a nonnegative integer")
        _validate_digest(expected_sha256)

        digest = sha256()
        line = 1
        offset = line_start = 0
        start = 0 if start_line == 1 else None
        end = None
        selected = bytearray()
        overflow = False
        with self._pinned_text(source, read_only=True) as (stored_source, chunks):
            if stored_source != source:
                raise SourceConflictError("pinned source role conflicts with original evidence")
            for text in _line_chunks(chunks):
                digest.update(text.encode("utf-8"))
                if end is not None:
                    continue
                for terminator in re.finditer(r"\r\n?|\n", text):
                    line_start = offset + terminator.end()
                    if line == end_line:
                        end = line_start
                        break
                    line += 1
                    if line == start_line:
                        start = line_start
                if start is not None and not overflow:
                    stop = len(text) if end is None else end - offset
                    part = text[max(0, start - offset):stop].encode("utf-8")
                    if len(selected) + len(part) > max_selected_bytes:
                        overflow = True
                        selected.clear()
                    else:
                        selected.extend(part)
                offset += len(text)

        if digest.hexdigest() != expected_sha256:
            raise StaleSourceError("archived original does not match expected_sha256")
        if end is None and line == end_line and line_start < offset:
            end = offset
        if start is None or end is None:
            raise ValueError("selection exceeds stored line count")
        if overflow:
            raise ValueError("selection exceeds max_selected_bytes")
        return Passage(stored_source, start, end, selected.decode("utf-8"))

    def records(
        self, scope: str, *, max_records: int, max_archive_bytes: int,
    ) -> tuple[Record, ...]:
        """Read all originals in one allowed scope, or fail without a prefix.

        Limits count originals and strict UTF-8 bytes of all five retained fields.
        Binary key/revision order is deterministic, never a current-revision rule.
        """
        _name("scope", scope)
        self._allow(scope)
        for name, limit in (("max_records", max_records),
                            ("max_archive_bytes", max_archive_bytes)):
            if type(limit) is not int or limit < 0:
                raise ValueError(f"{name} must be a nonnegative integer")

        originals = []
        size = 0
        with self._transaction() as db:
            _check_encoding(db, (scope,))
            encoding = {b"UTF-8": "utf-8", b"UTF-16le": "utf-16-le",
                        b"UTF-16be": "utf-16-be"}[db.execute("PRAGMA encoding").fetchone()[0]]
            # Do not project payloads here: cursor stepping may fetch ahead.
            # The identity and type scan shares the transaction with admission
            # and the final read, so concurrent commits cannot change a record.
            rows = db.execute("""
                SELECT rowid, typeof(scope), typeof(source_key), typeof(revision),
                       typeof(role), typeof(original_text) FROM plaino_evidence_records
                WHERE scope = ?
                ORDER BY source_key COLLATE BINARY, revision COLLATE BINARY
            """, _text_params(scope))
            for rowid, *types in rows:
                if len(originals) >= max_records:
                    raise ValueError("archive exceeds max_records")
                if types != [b"text"] * 5:
                    raise ValueError("invalid stored evidence record")
                size += _stored_fields_size(db, rowid, encoding, (
                    "scope", "source_key", "revision", "role", "original_text",
                ))
                if size > max_archive_bytes:
                    raise ValueError("archive exceeds max_archive_bytes")
                row = db.execute(f"""
                    SELECT {_RECORD_COLUMNS} FROM plaino_evidence_records WHERE rowid = ?
                """, (rowid,)).fetchone()
                originals.append(_record(row))
        return tuple(originals)

    def sources(
        self, scope: str, *, max_sources: int, max_metadata_bytes: int,
    ) -> tuple[Source, ...]:
        """Browse every pin in one allowed scope without reading original text.

        Count pins and strict UTF-8 bytes of all four source fields, including
        repeated metadata. Return the complete tuple in binary key/revision
        order or raise without a prefix. Provenance does not attest body validity.
        """
        _name("scope", scope)
        self._allow(scope)
        for name, limit in (("max_sources", max_sources),
                            ("max_metadata_bytes", max_metadata_bytes)):
            if type(limit) is not int or limit < 0:
                raise ValueError(f"{name} must be a nonnegative integer")

        sources = []
        size = 0
        with self._transaction() as db:
            _check_encoding(db, (scope,))
            encoding = {b"UTF-8": "utf-8", b"UTF-16le": "utf-16-le",
                        b"UTF-16be": "utf-16-be"}[db.execute("PRAGMA encoding").fetchone()[0]]
            # Cursor stepping may fetch ahead: project only row identity/types
            # until incremental validation and byte admission have succeeded.
            rows = db.execute("""
                SELECT rowid, typeof(scope), typeof(source_key), typeof(revision), typeof(role)
                FROM plaino_evidence_records WHERE scope = ?
                ORDER BY source_key COLLATE BINARY, revision COLLATE BINARY
            """, _text_params(scope))
            for rowid, *types in rows:
                if len(sources) >= max_sources:
                    raise ValueError("sources exceeds max_sources")
                if types != [b"text"] * 4:
                    raise ValueError("invalid stored evidence record")
                size += _stored_fields_size(db, rowid, encoding, (
                    "scope", "source_key", "revision", "role",
                ))
                if size > max_metadata_bytes:
                    raise ValueError("sources exceeds max_metadata_bytes")
                row = db.execute("""
                    SELECT scope, source_key, revision, role
                    FROM plaino_evidence_records WHERE rowid = ?
                """, (rowid,)).fetchone()
                sources.append(_record((*row, b"")).source)
        return tuple(sources)

    def source_page(
        self, scope: str, *, limit: int, max_metadata_bytes: int,
        after_id: int = 0, upper_id: int | None = None,
    ) -> dict[str, object]:
        """Browse insertion-ordered pins through a bounded resumable cursor.

        Reusing the returned cursor continues a fixed scope window and reads
        source metadata only; later inserts require a fresh traversal.
        """
        _name("scope", scope)
        self._allow(scope)
        for name, value, minimum in (
            ("limit", limit, 1), ("max_metadata_bytes", max_metadata_bytes, 0),
            ("after_id", after_id, 0),
            ("upper_id", 0 if upper_id is None else upper_id, 0),
        ):
            if type(value) is not int or value < minimum:
                qualifier = "positive" if minimum else "nonnegative"
                raise ValueError(f"{name} must be a {qualifier} integer")
        result: list[Source] = []
        size = 0
        last_id = after_id
        sqlite_max = 2**63 - 1
        with self._transaction() as db:
            _check_encoding(db, (scope,))
            encoding = {b"UTF-8": "utf-8", b"UTF-16le": "utf-16-le",
                        b"UTF-16be": "utf-16-be"}[db.execute("PRAGMA encoding").fetchone()[0]]
            if upper_id is None:
                upper_row = db.execute(
                    "SELECT rowid FROM plaino_evidence_records NOT INDEXED "
                    "WHERE scope = ? ORDER BY rowid DESC LIMIT 1",
                    _text_params(scope),
                ).fetchone()
                upper_id = 0 if upper_row is None else upper_row[0]
            rows = db.execute("""
                SELECT rowid, typeof(scope), typeof(source_key), typeof(revision), typeof(role)
                FROM plaino_evidence_records NOT INDEXED
                WHERE rowid > ? AND rowid <= ? AND scope = ? ORDER BY rowid LIMIT ?
            """, (min(after_id, sqlite_max), min(upper_id, sqlite_max), *_text_params(scope),
                  min(limit + 1, sqlite_max)))
            exhausted = True
            for rowid, *types in rows:
                if len(result) == limit:
                    exhausted = False
                    break
                if types != [b"text"] * 4:
                    raise ValueError("invalid stored evidence record")
                pin_size = _stored_fields_size(db, rowid, encoding, (
                    "scope", "source_key", "revision", "role",
                ))
                if size + pin_size > max_metadata_bytes:
                    if not result:
                        raise ValueError("source page exceeds max_metadata_bytes")
                    exhausted = False
                    break
                row = db.execute("""
                    SELECT scope, source_key, revision, role
                    FROM plaino_evidence_records WHERE rowid = ?
                """, (rowid,)).fetchone()
                result.append(_record((*row, b"")).source)
                size += pin_size
                last_id = rowid
            return {"rows": tuple(result), "upper_id": upper_id,
                    "next_after_id": None if exhausted else last_id, "exhausted": exhausted}

    def revisions(self, scope: str, key: str) -> tuple[Source, ...]:
        """List explicit revision pins without text, in binary revision order.

        Empty means no archived source in this allowed scope. Ordering is for
        determinism only: revision strings are opaque and have no latest value.
        """
        _name("scope", scope)
        _name("key", key)
        self._allow(scope)
        with self._transaction() as db:
            _check_encoding(db, (scope, key))
            rows = db.execute("""
                SELECT CASE WHEN typeof(revision) = 'text' THEN revision END,
                       CASE WHEN typeof(role) = 'text' THEN role END
                FROM plaino_evidence_records
                WHERE scope = ? AND source_key = ? ORDER BY revision COLLATE BINARY
            """, _text_params(scope, key)).fetchall()
        # Reuse stored-value admission without loading any original body.
        return tuple(_record((scope.encode("utf-8"), key.encode("utf-8"),
                              revision, role, b"")).source for revision, role in rows)
