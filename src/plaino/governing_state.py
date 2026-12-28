"""Optional SQLite publication of explicit, scoped user instruction decisions."""

from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
import json
from os import PathLike, fspath
from pathlib import Path
import sqlite3

from plaino.authority import Authority, Change, Proposal, adopt, revoke
from plaino.context import Passage, Record, Source, select

_INVALID_EVIDENCE = "proposal passage must match the original record"
_INVALID_UNICODE = "governing strings must contain only Unicode scalar values"
_INVALID_JSON = "stored governing JSON must be valid and have unique object members"
_INVALID_DECISION = "stored governing decision must be a valid passage"
_INVALID_TEXT = "invalid stored governing text"
_UNSUPPORTED_SCHEMA = (
    "unsupported governing schema metadata; expected one integer row "
    "(singleton=1, schema_version=1); use a supported database or restore a known-good backup"
)


class RevisionConflict(ValueError):
    """The persisted authority changed after the caller inspected it."""

    def __init__(self, expected: int, actual: int):
        self.expected = expected
        self.actual = actual
        super().__init__(f"stale authority revision: expected {expected}, actual {actual}")


@dataclass(frozen=True, slots=True)
class ProposalEvidence:
    """An immutable proposal and its full caller-supplied original record."""

    proposal_id: str
    proposal: Proposal
    original_record: Record


@dataclass(frozen=True, slots=True)
class ProposalSummary:
    """Metadata for selecting an archived proposal, without its original body."""

    proposal_id: str
    instruction_key: str
    authority_revision: int


@dataclass(frozen=True, slots=True)
class ProposalPage:
    """Bounded metadata and recording positions for explicit continuation."""

    entries: tuple[ProposalSummary, ...]
    upper_id: int
    next_after_id: int
    exhausted: bool


@dataclass(frozen=True, slots=True)
class ScopePage:
    """Exact project identities and an exclusive name continuation."""

    entries: tuple[str, ...]
    exhausted: bool
    next_after_scope: str | None


@dataclass(frozen=True, slots=True)
class InstructionOrigin:
    """The exact archived adoption that governed one key at a saved revision."""

    adoption_revision: int
    decision: Passage
    evidence: ProposalEvidence


def _unicode(value: str) -> None:
    # Check scalars directly so an encoding exception cannot retain or display
    # caller text in a formatted exception chain.
    if any("\ud800" <= character <= "\udfff" for character in value):
        raise ValueError(_INVALID_UNICODE)


def _name(name: str, value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    _unicode(value)


def _check_encoding(connection: sqlite3.Connection, identities: tuple[str, ...]) -> None:
    # SQLite replaces these scalars with U+FFFD in UTF-8 -> UTF-16 bindings.
    # Reject before predicates as well as writes, so distinct names cannot alias.
    if connection.execute("PRAGMA encoding").fetchone()[0] in (b"UTF-16le", b"UTF-16be"):
        if any("\ufffe" in value or "\uffff" in value for value in identities):
            raise ValueError(
                "U+FFFE and U+FFFF are unsupported in UTF-16 governing identities; use UTF-8"
            )


def _retained(value: Passage | Record) -> None:
    if not isinstance(value, (Passage, Record)):
        raise TypeError("expected a Passage or Record")
    _unicode(value.text)
    for name in ("scope", "key", "revision", "role"):
        _unicode(getattr(value.source, name))


def _expected_revision(value: int) -> None:
    if type(value) is not int or value < 0:
        raise ValueError("expected_revision must be a nonnegative integer")


def _dump(value: Passage | Record) -> str:
    return json.dumps(asdict(value), allow_nan=False)


def _unique_members(pairs: list[tuple[str, object]]) -> dict:
    value = {}
    for name, member in pairs:
        if name in value:
            raise ValueError(_INVALID_JSON)
        value[name] = member
    return value


def _decode(encoded: str):
    try:
        # The hook sees decoded names in every object, including extensions
        # that reconstruction does not otherwise interpret.
        return json.loads(encoded, object_pairs_hook=_unique_members)
    except (TypeError, ValueError, RecursionError):
        raise ValueError(_INVALID_JSON) from None


def _stored_text(storage: bytes, encoded: bytes) -> str:
    # text_factory=bytes uses SQLite's UTF-8 conversion interface independently
    # of the file encoding. Retain typeof: valid UTF-8 in a BLOB is not TEXT.
    # Decode locally so failures cannot display private payloads.
    if storage != b"text":
        raise ValueError(_INVALID_TEXT) from None
    try:
        return encoded.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        raise ValueError(_INVALID_TEXT) from None


def _proposal_summary(row: tuple, encoding: str) -> ProposalSummary:
    id_type, id_bytes, key_type, key_bytes, revision_type, revision = row
    if (id_type != b"text" or key_type != b"text" or
            revision_type != b"integer" or type(revision) is not int or revision < 0):
        raise ValueError("invalid stored governing proposal metadata") from None
    try:
        proposal_id = id_bytes.decode(encoding, errors="strict")
        key = key_bytes.decode(encoding, errors="strict")
    except UnicodeDecodeError:
        raise ValueError("invalid stored governing proposal metadata") from None
    if (not proposal_id.strip() or not key.strip() or
            (encoding != "utf-8" and any(
                "\ufffe" in value or "\uffff" in value for value in (proposal_id, key)
            ))):
        raise ValueError("invalid stored governing proposal metadata") from None
    return ProposalSummary(proposal_id, key, revision)


def _passage(value: dict) -> Passage:
    return Passage(Source(**value.pop("source")), **value)


def _decision(encoded: str) -> Passage:
    value = _decode(encoded)
    try:
        passage = _passage(value)
    except (AttributeError, KeyError, TypeError, ValueError):
        # Constructor diagnostics can contain private member names. Contain
        # stored shape failures before checking retained Unicode or authority.
        raise ValueError(_INVALID_DECISION) from None
    _retained(passage)
    return passage


def _record(value: dict) -> Record:
    record = Record(Source(**value["source"]), value["text"])
    _retained(record)
    return record


def _validate_original(passage: Passage, original: Record) -> None:
    try:
        matches = select(original, start=passage.start, end=passage.end) == passage
    except ValueError:
        matches = False
    if not matches:
        raise ValueError(_INVALID_EVIDENCE) from None


def _evidence(
    scope: str, proposal_id: str, revision: int, key: str, passage: str, original: str,
) -> ProposalEvidence:
    _name("scope", scope)
    _name("proposal_id", proposal_id)
    _name("key", key)
    passage_value, original_value = _decode(passage), _decode(original)
    try:
        selected, retained = _passage(passage_value), _record(original_value)
        _retained(selected)
        _validate_original(selected, retained)
    except (AttributeError, KeyError, TypeError, ValueError):
        # Stored shapes can fail reconstruction before selection, including
        # scalar passage roots. Omit payload-bearing constructor diagnostics.
        raise ValueError(_INVALID_EVIDENCE) from None
    return ProposalEvidence(proposal_id, Proposal(scope, revision, key, selected), retained)


class GoverningStore:
    """Persist authority decisions without running models, tools or ordinary chat.

    Each method owns a fresh connection and a short local transaction. There is
    no long-lived connection to close, cache to invalidate or callback in a lock.
    Callers own authentication, explicit intent and current source selection.
    """

    def __init__(self, db_path: str | PathLike[str], *, read_only: bool = False):
        if type(read_only) is not bool:
            raise TypeError("read_only must be a bool")
        self._read_only = read_only
        path = fspath(db_path)
        _name("db_path", path)
        if path == ":memory:":
            raise ValueError("db_path must name an on-disk SQLite database")
        # Pin relative paths at construction, even if the caller later changes cwd.
        self._db_path = str(Path(path).absolute())
        if read_only:
            with self._transaction() as connection:
                metadata = connection.execute("""
                    SELECT typeof(singleton), singleton,
                           typeof(schema_version), schema_version
                    FROM plaino_governing_meta
                """).fetchall()
                if metadata != [(b"integer", 1, b"integer", 1)]:
                    raise ValueError(_UNSUPPORTED_SCHEMA) from None
                self._validate_schema(connection)
            return
        with self._transaction(write=True) as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS plaino_governing_meta (
                    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                    schema_version INTEGER NOT NULL
                )
            """)
            metadata = connection.execute("""
                SELECT typeof(singleton), singleton,
                       typeof(schema_version), schema_version
                FROM plaino_governing_meta
            """).fetchall()
            if metadata:
                # Storage classes distinguish REAL 1.0 from integer 1; inspect
                # all rows before inserting a marker or creating payload tables.
                if metadata != [(b"integer", 1, b"integer", 1)]:
                    raise ValueError(_UNSUPPORTED_SCHEMA) from None
            else:
                connection.execute("""
                    INSERT INTO plaino_governing_meta VALUES (1, 1)
                """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS plaino_governing_proposals (
                    scope TEXT NOT NULL,
                    proposal_id TEXT NOT NULL,
                    authority_revision INTEGER NOT NULL CHECK (authority_revision >= 0),
                    instruction_key TEXT NOT NULL,
                    passage TEXT NOT NULL,
                    original_record TEXT NOT NULL,
                    PRIMARY KEY (scope, proposal_id)
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS plaino_governing_changes (
                    scope TEXT NOT NULL,
                    revision INTEGER NOT NULL CHECK (revision > 0),
                    instruction_key TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    proposal_id TEXT,
                    PRIMARY KEY (scope, revision),
                    FOREIGN KEY (scope, proposal_id)
                        REFERENCES plaino_governing_proposals (scope, proposal_id)
                )
            """)

    @staticmethod
    def _validate_schema(connection: sqlite3.Connection) -> None:
        """Require the version-1 read surface without creating or repairing it."""
        required = {
            "plaino_governing_meta": {"singleton": b"INTEGER", "schema_version": b"INTEGER"},
            "plaino_governing_proposals": {
                "scope": b"TEXT", "proposal_id": b"TEXT", "authority_revision": b"INTEGER",
                "instruction_key": b"TEXT", "passage": b"TEXT", "original_record": b"TEXT",
            },
            "plaino_governing_changes": {
                "scope": b"TEXT", "revision": b"INTEGER", "instruction_key": b"TEXT",
                "decision": b"TEXT", "proposal_id": b"TEXT",
            },
        }
        tables = {row[0] for row in connection.execute(
            "SELECT name FROM sqlite_schema WHERE type = 'table'"
        )}
        for table, columns in required.items():
            if table.encode("ascii") not in tables:
                raise sqlite3.DatabaseError("incompatible GoverningStore schema")
            actual = {row[1]: row[2].upper()
                      for row in connection.execute(f"PRAGMA table_info({table})")}
            if any(actual.get(name.encode("ascii")) != kind for name, kind in columns.items()):
                raise sqlite3.DatabaseError("incompatible GoverningStore schema")

        # Public lookups require one original per exact scoped identity. A wider,
        # partial or case-insensitive key cannot supply that version-1 contract.
        primary_keys = [row for row in connection.execute(
            "PRAGMA index_list(plaino_governing_proposals)"
        ) if row[3] == b"pk" and row[2] == 1 and row[4] == 0]
        if len(primary_keys) != 1:
            raise sqlite3.DatabaseError("incompatible GoverningStore schema")
        identity = connection.execute(
            "SELECT name, coll FROM pragma_index_xinfo(?) WHERE key = 1 ORDER BY seqno",
            (primary_keys[0][1].decode("utf-8"),),
        ).fetchall()
        if identity != [(b"scope", b"BINARY"), (b"proposal_id", b"BINARY")]:
            raise sqlite3.DatabaseError("incompatible GoverningStore schema")

        # Only an implicit rowid supports recording order. Reject declared
        # shadow columns (including generated ones) before probing it; without
        # a shadow, this query also rejects every WITHOUT ROWID table.
        if any(row[1].lower() == b"rowid" for row in connection.execute(
            "PRAGMA table_xinfo(plaino_governing_proposals)"
        )):
            raise sqlite3.DatabaseError("incompatible GoverningStore schema")
        connection.execute("SELECT rowid FROM plaino_governing_proposals LIMIT 0")

    def _require_writable(self) -> None:
        if self._read_only:
            raise PermissionError("GoverningStore is read-only")

    @contextmanager
    def _transaction(self, *, write: bool = False):
        if write:
            self._require_writable()
        # Escape literal URI delimiters and percent escapes in the pinned path.
        # mode=ro never creates a missing database, including on later reads.
        database = Path(self._db_path).as_uri() + "?mode=ro" if self._read_only else self._db_path
        with closing(sqlite3.connect(
            database, uri=self._read_only, isolation_level=None,
        )) as connection:
            connection.text_factory = bytes
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            try:
                yield connection
                connection.commit()
            except BaseException:
                connection.rollback()
                raise

    @staticmethod
    def _proposal(connection: sqlite3.Connection, scope: str, proposal_id: str) -> ProposalEvidence:
        _check_encoding(connection, (scope, proposal_id))
        # Column collations can differ from the admitted binary primary key.
        # Bind reads and joins to that exact identity rather than column defaults.
        row = connection.execute("""
            SELECT authority_revision,
                   typeof(proposal_id), proposal_id,
                   typeof(instruction_key), instruction_key,
                   typeof(passage), passage,
                   typeof(original_record), original_record
            FROM plaino_governing_proposals
            WHERE scope COLLATE BINARY = ? AND proposal_id COLLATE BINARY = ?
        """, (scope, proposal_id)).fetchone()
        if row is None:
            raise KeyError((scope, proposal_id))
        revision, *cells = row
        proposal_id, key, passage, original = (
            _stored_text(storage, encoded) for storage, encoded in zip(cells[::2], cells[1::2])
        )
        return _evidence(scope, proposal_id, revision, key, passage, original)

    @staticmethod
    def _snapshot(
        connection: sqlite3.Connection, scope: str, *, revision: int | None = None,
        origin_key: str | None = None,
    ) -> tuple[Authority, InstructionOrigin | None]:
        _check_encoding(connection, (scope,) if origin_key is None else (scope, origin_key))
        prefix = "" if revision is None else "AND c.revision <= ?"
        parameters = (scope,) if revision is None else (scope, revision)
        rows = connection.execute(f"""
            SELECT c.revision, p.authority_revision,
                   typeof(c.instruction_key), c.instruction_key,
                   typeof(c.decision), c.decision,
                   typeof(c.proposal_id), c.proposal_id,
                   typeof(p.proposal_id), p.proposal_id,
                   typeof(p.instruction_key), p.instruction_key,
                   typeof(p.passage), p.passage,
                   typeof(p.original_record), p.original_record
            FROM plaino_governing_changes AS c
            LEFT JOIN plaino_governing_proposals AS p
              ON p.scope COLLATE BINARY = c.scope
             AND p.proposal_id COLLATE BINARY = c.proposal_id
            WHERE c.scope COLLATE BINARY = ? {prefix} ORDER BY c.revision
        """, parameters).fetchall()
        admitted = []
        for revision, proposal_revision, *cells in rows:
            key = _stored_text(*cells[:2])
            decision = _stored_text(*cells[2:4])
            # Only SQL NULL denotes revocation. Its unused LEFT JOIN cells are
            # also NULL; every referenced adoption cell must pass admission.
            proposal_id = None if cells[4] == b"null" else _stored_text(*cells[4:6])
            proposal_key = passage = original = None
            if proposal_id is not None:
                _, proposal_key, passage, original = (
                    _stored_text(storage, encoded)
                    for storage, encoded in zip(cells[6::2], cells[7::2])
                )
            admitted.append((revision, key, decision, proposal_id, proposal_revision,
                             proposal_key, passage, original))
        for _, key, _, proposal_id, *_ in admitted:
            _name("key", key)
            if proposal_id is not None:
                _name("proposal_id", proposal_id)
        history = []
        origin = None
        for (revision, key, decision, proposal_id, proposal_revision, proposal_key,
             passage, original) in admitted:
            approval = _decision(decision)
            evidence = None if proposal_id is None else _evidence(
                scope, proposal_id, proposal_revision, proposal_key, passage, original,
            )
            history.append(Change(revision, key, approval, evidence.proposal if evidence else None))
            if key == origin_key:
                origin = InstructionOrigin(revision, approval, evidence) if evidence else None
        return Authority(scope, tuple(history)), origin

    def load(self, scope: str) -> Authority:
        """Read a consistent authority snapshot; an unseen scope is revision zero."""
        _name("scope", scope)
        with self._transaction() as connection:
            authority, _ = self._snapshot(connection, scope)
            return authority

    def load_revision(self, scope: str, revision: int) -> Authority:
        """Inspect an exact accepted prefix without restoring current authority.

        Only the selected prefix and its referenced evidence are validated, in
        one read snapshot. Unavailable revisions raise KeyError. Reload current
        authority with load(scope) before preparing later work.
        """
        authority, _ = self._read_revision(scope, revision)
        return authority

    def instruction_origin(
        self, scope: str, *, revision: int, key: str,
    ) -> InstructionOrigin | None:
        """Resolve the exact adoption that governed one key at a saved revision.

        An inactive key returns None; unavailable history raises KeyError.
        This is evidence only. Reload current authority before preparing work.
        """
        _name("key", key)
        _, origin = self._read_revision(scope, revision, origin_key=str.__str__(key))
        return origin

    def _read_revision(
        self, scope: str, revision: int, *, origin_key: str | None = None,
    ) -> tuple[Authority, InstructionOrigin | None]:
        _name("scope", scope)
        if type(revision) is not int or revision < 0:
            raise ValueError("revision must be a nonnegative integer")
        if revision > 2**63 - 1:
            raise KeyError((scope, revision))
        with self._transaction() as connection:
            authority, origin = self._snapshot(connection, scope, revision=revision, origin_key=origin_key)
            if authority.revision != revision:
                raise KeyError((scope, revision))
            return authority, origin

    def scopes(self, *, max_scopes: int, max_metadata_bytes: int) -> tuple[str, ...]:
        """Discover retained projects without reading bodies or changing authority.

        Return every exact identity in Unicode scalar order from one snapshot.
        Limits count unique identities and their strict UTF-8 bytes; exceeding
        either allowance raises without returning a partial result.
        """
        for name, limit in (("max_scopes", max_scopes),
                            ("max_metadata_bytes", max_metadata_bytes)):
            if type(limit) is not int or limit < 0:
                raise ValueError(f"{name} must be a nonnegative integer")

        scopes = []
        size = 0
        with self._transaction() as connection:
            encoding = {b"UTF-8": "utf-8", b"UTF-16le": "utf-16-le",
                        b"UTF-16be": "utf-16-be"}[
                            connection.execute("PRAGMA encoding").fetchone()[0]]
            # Raw bytes preserve exact identities independently of column
            # collations and expose malformed UTF-16 before SQLite replaces it.
            with closing(connection.execute("""
                SELECT typeof(scope), CAST(scope AS BLOB)
                FROM plaino_governing_proposals
                UNION
                SELECT typeof(scope), CAST(scope AS BLOB)
                FROM plaino_governing_changes
            """)) as rows:
                for storage, encoded in rows:
                    if storage != b"text":
                        raise ValueError("invalid stored governing scope") from None
                    try:
                        scope = encoded.decode(encoding, errors="strict")
                    except UnicodeDecodeError:
                        raise ValueError("invalid stored governing scope") from None
                    if not scope.strip() or (encoding != "utf-8" and
                                            ("\ufffe" in scope or "\uffff" in scope)):
                        raise ValueError("invalid stored governing scope") from None
                    if len(scopes) >= max_scopes:
                        raise ValueError("scopes exceeds max_scopes")
                    size += len(scope.encode("utf-8", errors="strict"))
                    if size > max_metadata_bytes:
                        raise ValueError("scopes exceeds max_metadata_bytes")
                    scopes.append(scope)
        # SQLite BINARY ordering uses the file encoding, not scalar order.
        return tuple(sorted(scopes))

    def scope_page(
        self, *, limit: int, max_metadata_bytes: int, after_scope: str | None = None,
    ) -> ScopePage:
        """Read bounded identities in scalar order, exclusively after a saved name.

        Each page has a current snapshot, not a frozen inventory or authority.
        Later names can appear; earlier inserts require a fresh traversal.
        """
        if type(limit) is not int or limit <= 0:
            raise ValueError("limit must be a positive integer")
        if type(max_metadata_bytes) is not int or max_metadata_bytes < 0:
            raise ValueError("max_metadata_bytes must be a nonnegative integer")
        if after_scope is not None:
            _name("after_scope", after_scope)
        entries = []
        size = 0
        with self._transaction() as connection:
            _check_encoding(connection, () if after_scope is None else (after_scope,))
            encoding = {b"UTF-8": "utf-8", b"UTF-16le": "utf-16-le",
                        b"UTF-16be": "utf-16-be"}[
                            connection.execute("PRAGMA encoding").fetchone()[0]]

            def identity(storage, encoded):
                if storage != "text":
                    return None
                try:
                    scope = encoded.decode(encoding, errors="strict")
                except UnicodeDecodeError:
                    return None
                if not scope.strip() or (encoding != "utf-8" and
                                        ("\ufffe" in scope or "\uffff" in scope)):
                    return None
                return scope.encode("utf-8", errors="strict")

            connection.create_function("plaino_scope_identity", 2, identity, deterministic=True)
            after = b"" if after_scope is None else after_scope.encode("utf-8", errors="strict")
            with closing(connection.execute("""
                SELECT identity FROM (
                    SELECT plaino_scope_identity(typeof(scope), CAST(scope AS BLOB)) AS identity
                    FROM plaino_governing_proposals
                    UNION
                    SELECT plaino_scope_identity(typeof(scope), CAST(scope AS BLOB))
                    FROM plaino_governing_changes
                ) WHERE identity IS NULL OR identity > ? ORDER BY identity LIMIT ?
            """, (after, min(limit + 1, 2**63 - 1)))) as rows:
                for (encoded,) in rows:
                    if encoded is None:
                        raise ValueError("invalid stored governing scope") from None
                    if len(entries) >= limit or size + len(encoded) > max_metadata_bytes:
                        if not entries:
                            raise ValueError("scope_page first entry exceeds max_metadata_bytes")
                        return ScopePage(tuple(entries), False, entries[-1])
                    entries.append(encoded.decode("utf-8", errors="strict"))
                    size += len(encoded)
        return ScopePage(tuple(entries), True, None)

    def record_proposal(
        self, proposal_id: str, proposal: Proposal, *, original_record: Record,
    ) -> ProposalEvidence:
        """Archive original evidence and a proposal; never adopt it implicitly.

        IDs are immutable within a scope, including after supersession/revocation.
        An old revision may be archived, but cannot be adopted over newer state.
        """
        self._require_writable()
        _name("proposal_id", proposal_id)
        if not isinstance(proposal, Proposal):
            raise TypeError("proposal must be a Proposal")
        if not isinstance(original_record, Record):
            raise TypeError("original_record must be a Record")
        _name("scope", proposal.scope)
        _name("key", proposal.key)
        _retained(proposal.passage)
        _retained(original_record)
        _validate_original(proposal.passage, original_record)
        passage, original = _dump(proposal.passage), _dump(original_record)
        with self._transaction(write=True) as connection:
            _check_encoding(connection, (proposal.scope, proposal_id, proposal.key))
            connection.execute("""
                INSERT INTO plaino_governing_proposals
                    (scope, proposal_id, authority_revision, instruction_key, passage, original_record)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (proposal.scope, proposal_id, proposal.revision, proposal.key, passage, original))
        return ProposalEvidence(proposal_id, proposal, original_record)

    def proposal(self, scope: str, proposal_id: str) -> ProposalEvidence:
        """Read one archived proposal, whether adopted, superseded or unaccepted."""
        _name("scope", scope)
        _name("proposal_id", proposal_id)
        with self._transaction() as connection:
            return self._proposal(connection, scope, proposal_id)

    def proposals(self, scope: str) -> tuple[ProposalEvidence, ...]:
        """Read all proposals in recording order, without promoting any to authority."""
        _name("scope", scope)
        with self._transaction() as connection:
            _check_encoding(connection, (scope,))
            ids = connection.execute("""
                SELECT typeof(proposal_id), proposal_id
                FROM plaino_governing_proposals
                WHERE scope COLLATE BINARY = ? ORDER BY rowid
            """, (scope,)).fetchall()
            return tuple(self._proposal(connection, scope, _stored_text(*row)) for row in ids)

    def proposal_summaries(
        self, scope: str, *, max_proposals: int, max_metadata_bytes: int,
    ) -> tuple[ProposalSummary, ...]:
        """Discover one scope's proposal metadata in recording order.

        Admit summaries incrementally from one read snapshot. Limits count
        summaries and strict UTF-8 bytes of IDs and keys; overflow returns no
        partial catalogue. Discovery validates neither bodies nor eligibility
        for adoption. Use proposal() to deliberately inspect one original.
        """
        for name, limit in (("max_proposals", max_proposals),
                            ("max_metadata_bytes", max_metadata_bytes)):
            if type(limit) is not int or limit < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        _name("scope", scope)
        summaries = []
        size = 0
        with self._transaction() as connection:
            _check_encoding(connection, (scope,))
            encoding = {b"UTF-8": "utf-8", b"UTF-16le": "utf-16-le",
                        b"UTF-16be": "utf-16-be"}[
                            connection.execute("PRAGMA encoding").fetchone()[0]]
            # Read file-encoding bytes to reject malformed Unicode before
            # SQLite's text conversion can replace it. Never select bodies.
            with closing(connection.execute("""
                SELECT typeof(proposal_id), CAST(proposal_id AS BLOB),
                       typeof(instruction_key), CAST(instruction_key AS BLOB),
                       typeof(authority_revision), authority_revision
                FROM plaino_governing_proposals
                WHERE scope COLLATE BINARY = ? ORDER BY rowid
            """, (scope,))) as rows:
                for row in rows:
                    if len(summaries) >= max_proposals:
                        raise ValueError("proposal_summaries exceeds max_proposals")
                    summary = _proposal_summary(row, encoding)
                    size += len(summary.proposal_id.encode("utf-8", errors="strict"))
                    size += len(summary.instruction_key.encode("utf-8", errors="strict"))
                    if size > max_metadata_bytes:
                        raise ValueError("proposal_summaries exceeds max_metadata_bytes")
                    summaries.append(summary)
        return tuple(summaries)

    def proposal_page(
        self, scope: str, *, limit: int, max_metadata_bytes: int,
        after_id: int = 0, upper_id: int | None = None,
    ) -> ProposalPage:
        """Read bounded metadata after a recording position, fencing appends.

        Preserve upper_id and next_after_id to resume after reopening. Each call
        owns one read snapshot; the upper bound does not pin snapshots across
        calls or adopt authority. Bodies are acquired only through proposal().
        """
        if type(limit) is not int or limit <= 0:
            raise ValueError("limit must be a positive integer")
        for name, value in (("max_metadata_bytes", max_metadata_bytes), ("after_id", after_id)):
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if upper_id is not None and (type(upper_id) is not int or upper_id < 0):
            raise ValueError("upper_id must be a nonnegative integer or None")
        if upper_id is not None and after_id > upper_id:
            raise ValueError("after_id must not exceed upper_id")
        _name("scope", scope)
        entries = []
        size = 0
        next_after_id = after_id
        with self._transaction() as connection:
            _check_encoding(connection, (scope,))
            encoding = {b"UTF-8": "utf-8", b"UTF-16le": "utf-16-le",
                        b"UTF-16be": "utf-16-be"}[
                            connection.execute("PRAGMA encoding").fetchone()[0]]
            if upper_id is None:
                upper_id = connection.execute("""
                    SELECT COALESCE(MAX(rowid), 0) FROM plaino_governing_proposals
                    WHERE scope COLLATE BINARY = ?
                """, (scope,)).fetchone()[0]
            # Python positions can exceed SQLite's signed rowid range. Clamp
            # only bound parameters, preserving the caller's continuation.
            last_rowid = 2**63 - 1
            with closing(connection.execute("""
                SELECT rowid, typeof(proposal_id), CAST(proposal_id AS BLOB),
                       typeof(instruction_key), CAST(instruction_key AS BLOB),
                       typeof(authority_revision), authority_revision
                FROM plaino_governing_proposals
                WHERE scope COLLATE BINARY = ? AND rowid > ? AND rowid <= ?
                ORDER BY rowid
            """, (scope, min(after_id, last_rowid), min(upper_id, last_rowid)))) as rows:
                for row in rows:
                    # One lookahead establishes exhaustion without validating
                    # metadata beyond the count allowance.
                    if len(entries) >= limit:
                        return ProposalPage(tuple(entries), upper_id, next_after_id, False)
                    position = row[0]
                    summary = _proposal_summary(row[1:], encoding)
                    entry_size = (len(summary.proposal_id.encode("utf-8", errors="strict"))
                                  + len(summary.instruction_key.encode("utf-8", errors="strict")))
                    if size + entry_size > max_metadata_bytes:
                        if not entries:
                            raise ValueError("proposal_page first entry exceeds max_metadata_bytes")
                        return ProposalPage(tuple(entries), upper_id, next_after_id, False)
                    entries.append(summary)
                    size += entry_size
                    next_after_id = position
        return ProposalPage(tuple(entries), upper_id, next_after_id, True)

    @staticmethod
    def _check_revision(authority: Authority, expected_revision: int) -> None:
        if authority.revision != expected_revision:
            raise RevisionConflict(expected_revision, authority.revision)

    def adopt(
        self, scope: str, proposal_id: str, *, expected_revision: int,
        decision: Passage, current_record: Record,
    ) -> Authority:
        """Atomically check scope/revision and publish an explicit user adoption."""
        self._require_writable()
        _name("scope", scope)
        _name("proposal_id", proposal_id)
        _expected_revision(expected_revision)
        _retained(decision)
        with self._transaction(write=True) as connection:
            _check_encoding(connection, (scope, proposal_id))
            authority, _ = self._snapshot(connection, scope)
            self._check_revision(authority, expected_revision)
            proposal = self._proposal(connection, scope, proposal_id).proposal
            updated = adopt(authority, proposal, decision=decision, current_record=current_record)
            connection.execute("""
                INSERT INTO plaino_governing_changes
                    (scope, revision, instruction_key, decision, proposal_id)
                VALUES (?, ?, ?, ?, ?)
            """, (scope, updated.revision, proposal.key, _dump(decision), proposal_id))
        return updated

    def revoke(
        self, scope: str, key: str, *, expected_revision: int, decision: Passage,
    ) -> Authority:
        """Atomically revoke an active key; never revive an earlier adoption."""
        self._require_writable()
        _name("scope", scope)
        _name("key", key)
        _expected_revision(expected_revision)
        _retained(decision)
        with self._transaction(write=True) as connection:
            _check_encoding(connection, (scope, key))
            authority, _ = self._snapshot(connection, scope)
            self._check_revision(authority, expected_revision)
            updated = revoke(authority, key, decision=decision, expected_revision=expected_revision)
            connection.execute("""
                INSERT INTO plaino_governing_changes
                    (scope, revision, instruction_key, decision, proposal_id)
                VALUES (?, ?, ?, ?, NULL)
            """, (scope, updated.revision, key, _dump(decision)))
        return updated
