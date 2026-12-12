from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import FrozenInstanceError, replace
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from threading import Barrier
import traceback

import pytest

from plaino.grant_store import GrantConflict, GrantStore
from plaino.tool_permissions import PermissionProposal, authorize, grant_permission


CALL = PermissionProposal("conversation-7", "send_message", "external")


def grant(**changes):
    values = dict(source="user", user_event_id="user-12", grant_id="grant-1",
                  now=100, expires_at=200)
    values.update(changes)
    return grant_permission(CALL, **values)


@pytest.fixture
def store(tmp_path, request):
    path = tmp_path / "authority.sqlite"
    if hasattr(request, "param"):
        initialize_encoded_database(path, request.param)
    return GrantStore(path)


def claim(store, **changes):
    values = dict(expected_revision=1, attempt_id="attempt-1", call_id="call-1", now=110)
    values.update(changes)
    return store.claim("grant-1", CALL, **values)


def database_records(path):
    """Read exact persisted rows independently of GrantStore decoding."""
    with sqlite3.connect(path) as db:
        db.text_factory = bytes
        storage_types = []
        for table, order in (("plaino_grants", "grant_id"),
                             ("plaino_grant_receipts", "attempt_id, call_id")):
            columns = [row[1].decode() for row in db.execute(f"PRAGMA table_info({table})")]
            expressions = ", ".join(f"typeof({column})" for column in columns)
            storage_types.append(db.execute(f"SELECT {expressions} FROM {table} ORDER BY {order}")
                                 .fetchall())
        return (
            db.execute("SELECT * FROM plaino_grants ORDER BY grant_id").fetchall(),
            db.execute("SELECT * FROM plaino_grant_receipts ORDER BY attempt_id, call_id").fetchall(),
            db.execute("SELECT count(*) FROM plaino_grant_receipts").fetchone()[0],
            db.execute("SELECT * FROM plaino_grant_schema").fetchall(),
            db.execute("SELECT type, name, tbl_name, sql FROM sqlite_schema ORDER BY type, name"
                       ).fetchall(),
            storage_types,
        )


def initialize_encoded_database(path, encoding):
    # Encoding is selected by an independent owner before GrantStore exists.
    with sqlite3.connect(path) as db:
        db.execute(f"PRAGMA encoding = '{encoding}'")
        db.execute("PRAGMA user_version = 42")
        db.execute("CREATE TABLE unrelated_records (value TEXT, body BLOB)")
        db.execute("INSERT INTO unrelated_records VALUES (?, ?)",
                   ("retained-\U0001f680-e\u0301-\\u0065", b"original bytes"))
        assert db.execute("PRAGMA encoding").fetchone() == (encoding,)


@pytest.fixture(params=["UTF-8", "UTF-16le", "UTF-16be"])
def encoded_database(tmp_path, request):
    path = tmp_path / "shared.sqlite"
    initialize_encoded_database(path, request.param)
    return path, request.param


def shared_database_records(path):
    with sqlite3.connect(path) as db:
        return (database_records(path), db.execute("PRAGMA encoding").fetchone(),
                db.execute("PRAGMA user_version").fetchone(),
                db.execute("SELECT * FROM unrelated_records").fetchall())


@pytest.mark.parametrize("one_use", [True, False])
@pytest.mark.parametrize(("start", "timestamp", "expiry", "rounded"), [
    (100, 100, 200, 100.0),
    (9007199254740990, 9007199254740995, 9007199254740996, 9007199254740996.0),
])
def test_selected_sqlite_encoding_preserves_public_authority_lifecycle(
    encoded_database, one_use, start, timestamp, expiry, rounded,
):
    path, encoding = encoded_database
    suffix = "-\U0001f680-e\u0301-\\u0065"
    grant_id, conversation, event, tool, attempt, call_id, revocation = (
        name + suffix for name in ("grant", "conversation", "event", "tool", "attempt", "call", "revoke")
    )
    call = PermissionProposal(conversation, tool, "external")
    original = grant_permission(call, source="user", user_event_id=event, grant_id=grant_id,
                                now=start, expires_at=expiry, one_use=one_use)
    store = GrantStore(path)
    saved = store.create(original)
    assert (saved.grant, saved.revision, saved.revocation_user_event_id) == (original, 1, None)
    before = shared_database_records(path)
    store = GrantStore(path)
    # Pinned pre-repair oracle: successful create must remain exactly readable.
    assert store.get(grant_id) == saved
    assert shared_database_records(path) == before

    def admit(*, revision=1, at=timestamp, pair=call_id, proposal=call):
        return store.claim(grant_id, proposal, expected_revision=revision,
                           attempt_id=attempt, call_id=pair, now=at)

    with pytest.raises(GrantConflict, match="stale"):
        admit(revision=2)
    for at, reason in ((start - 1, "not_yet_valid"), (expiry, "expired")):
        denied = admit(at=at)
        assert (denied.allowed, denied.reason, denied.revision, denied.receipt) == (False, reason, 1, None)
    denied = admit(proposal=replace(call, tool_name="other"))
    assert (denied.allowed, denied.reason, denied.receipt) == (False, "scope_mismatch", None)
    assert shared_database_records(path) == before

    admitted = admit()
    consumed = replace(original, consumed_at=timestamp) if one_use else original
    assert (admitted.allowed, admitted.reason, admitted.revision) == (True, "granted", 2)
    assert (admitted.receipt.attempt_id, admitted.receipt.call_id, admitted.receipt.grant,
            admitted.receipt.revision, admitted.receipt.claimed_at) == (
                attempt, call_id, consumed, 2, timestamp)
    historical = replace(admitted.receipt, claimed_at=rounded)
    current = store.get(grant_id)
    assert (current.grant, current.revision, current.revocation_user_event_id) == (consumed, 2, None)
    with sqlite3.connect(path) as db:
        row = db.execute("SELECT attempt_id, call_id, grant_id, revision, claimed_at, "
                         "typeof(claimed_at), payload FROM plaino_grant_receipts").fetchone()
        assert row[:6] == (attempt, call_id, grant_id, 2, rounded, "real")
        payload = json.loads(row[6])
        assert payload == {
            "grant_id": grant_id, "proposal": {"conversation_id": conversation,
                                                "tool_name": tool, "effect": "external"},
            "source": "user", "user_event_id": event, "granted_at": start, "expires_at": expiry,
            "one_use": one_use, "consumed_at": timestamp if one_use else None, "revoked_at": None,
        }
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
        db.execute("PRAGMA foreign_keys = ON")
        with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
            db.execute("INSERT INTO plaino_grant_receipts VALUES (?, ?, ?, 2, ?, ?)",
                       ("orphan", "orphan", "missing", timestamp, row[6]))
        for statement in ("UPDATE plaino_grant_receipts SET claimed_at = 0",
                          "DELETE FROM plaino_grant_receipts"):
            with pytest.raises(sqlite3.IntegrityError, match="immutable"):
                db.execute(statement)
    before = shared_database_records(path)
    store = GrantStore(path)
    assert store.get_receipt(attempt, call_id) == historical
    with pytest.raises(GrantConflict, match="stale"):
        admit()
    duplicate = admit(revision=2)
    assert (duplicate.allowed, duplicate.reason, duplicate.receipt) == (
        False, "already_used" if one_use else "already_claimed", None if one_use else historical)
    assert shared_database_records(path) == before
    revision = 2
    if not one_use:
        later = admit(revision=2, pair="later" + suffix)
        assert (later.allowed, later.revision, later.receipt.grant) == (True, 3, original)
        revision = 3
    revoked = store.revoke(grant_id, expected_revision=revision, source="user",
                           user_event_id=revocation, now=expiry)
    assert (revoked.grant, revoked.revision, revoked.revocation_user_event_id) == (
        replace(consumed, revoked_at=expiry), revision + 1, revocation)
    assert saved.grant == original and admitted.receipt.grant == consumed
    before = shared_database_records(path)
    store = GrantStore(path)
    assert store.get(grant_id) == revoked
    assert store.get_receipt(attempt, call_id) == historical
    denied = admit(revision=revision + 1)
    assert (denied.allowed, denied.reason, denied.receipt) == (False, "revoked", None)
    assert store.revoke(grant_id, expected_revision=revision + 1, source="user",
                        user_event_id="later-revocation", now=expiry + 10) == revoked
    assert shared_database_records(path) == before
    assert before[1:] == ((encoding,), (42,), [("retained-\U0001f680-e\u0301-\\u0065", b"original bytes")])


@pytest.mark.parametrize("noncharacter", ["\ufffe", "\uffff"])
def test_sqlite_noncharacter_conversion_is_encoding_specific(encoded_database, noncharacter):
    path, encoding = encoded_database
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE conversion_probe (value TEXT)")
        value = "private_indexed_marker-" + noncharacter
        db.execute("INSERT INTO conversion_probe VALUES (?)", (value,))
        expected = value if encoding == "UTF-8" else "private_indexed_marker-\ufffd"
        assert db.execute("SELECT value, typeof(value) FROM conversion_probe").fetchone() == (
            expected, "text")


@pytest.mark.parametrize("encoded_database", ["UTF-16le", "UTF-16be"], indirect=True)
@pytest.mark.parametrize("noncharacter", ["\ufffe", "\uffff"])
@pytest.mark.parametrize(("operation", "field"), [
    ("create", "grant_id"), ("create", "conversation_id"), ("create", "user_event_id"),
    ("get", "grant_id"), ("claim", "grant_id"), ("claim", "conversation_id"),
    ("claim", "attempt_id"), ("claim", "call_id"),
    ("revoke", "grant_id"), ("revoke", "user_event_id"),
    ("get_receipt", "attempt_id"), ("get_receipt", "call_id"),
])
def test_utf16_rejects_aliasing_identity_before_read_or_mutation(
    encoded_database, noncharacter, operation, field, capsys, caplog,
):
    path, _ = encoded_database
    retained = "private_indexed_marker-\ufffd"
    rejected = "private_indexed_marker-" + noncharacter
    call = PermissionProposal(retained, "private_payload_marker", "external")
    original = grant_permission(call, source="user", user_event_id=retained,
                                grant_id=retained, now=100, expires_at=200, one_use=False)
    store = GrantStore(path)
    saved = store.create(original)
    historical = store.claim(retained, call, expected_revision=1,
                             attempt_id=retained, call_id=retained, now=110).receipt
    store = GrantStore(path)
    before = shared_database_records(path)
    with pytest.raises(ValueError) as error:
        if operation == "create":
            proposed = replace(original, grant_id="new-grant", user_event_id="new-event")
            proposed = (replace(proposed, proposal=replace(call, conversation_id=rejected))
                        if field == "conversation_id" else replace(proposed, **{field: rejected}))
            store.create(proposed)
        elif operation == "get":
            store.get(rejected)
        elif operation == "claim":
            values = dict(grant_id=retained, call=call, attempt_id=retained, call_id=retained)
            if field == "conversation_id":
                values["call"] = replace(call, conversation_id=rejected)
            else:
                values[field] = rejected
            store.claim(**values, expected_revision=2, now=110)
        elif operation == "revoke":
            values = dict(grant_id=retained, user_event_id=retained)
            values[field] = rejected
            store.revoke(**values, expected_revision=2, source="user", now=120)
        else:
            values = dict(attempt_id=retained, call_id=retained)
            values[field] = rejected
            store.get_receipt(**values)
    assert type(error.value) is ValueError
    assert str(error.value) == "grant store identities must round-trip exactly in the database encoding"
    captured = capsys.readouterr()
    diagnostics = (str(error.value) + repr(error.value) + "".join(traceback.format_exception(error.value))
                   + captured.out + captured.err + caplog.text)
    assert "private_indexed_marker" not in diagnostics and "private_payload_marker" not in diagnostics
    assert shared_database_records(path) == before
    store = GrantStore(path)
    assert shared_database_records(path) == before
    assert store.get(retained) == replace(saved, revision=2)
    assert store.get_receipt(retained, retained) == historical
    assert store.claim(retained, call, expected_revision=2, attempt_id="deliberate",
                       call_id=retained, now=111).allowed
    assert store.get_receipt(retained, retained) == historical


@pytest.mark.parametrize("noncharacter", ["\ufffe", "\uffff", "\ufdd0", "\U0001fffe", "\U0010ffff"])
def test_noncharacters_preserved_in_escaped_payloads_and_exact_utf8_identities(
    encoded_database, noncharacter,
):
    path, encoding = encoded_database
    # Indexed noncharacters that SQLite can retain, and escaped unindexed source
    # evidence, must not inherit the two UTF-16 identity restrictions.
    identity = "identity-" + (noncharacter if encoding == "UTF-8" or noncharacter not in "\ufffe\uffff"
                              else "\ufffd")
    call = PermissionProposal(identity, "tool-" + noncharacter, "external")
    original = grant_permission(call, source="user", user_event_id=identity,
                                grant_id=identity, now=100, expires_at=200)
    store = GrantStore(path)
    replacement_identity = "identity-\ufffd"
    if identity != replacement_identity:
        replacement_call = replace(call, conversation_id=replacement_identity)
        replacement_original = replace(original, grant_id=replacement_identity,
                                       user_event_id=replacement_identity, proposal=replacement_call)
        store.create(replacement_original)
        replacement_receipt = store.claim(replacement_identity, replacement_call, expected_revision=1,
                                           attempt_id=replacement_identity, call_id=replacement_identity,
                                           now=105).receipt
        replacement_saved = store.get(replacement_identity)
    saved = store.create(original)
    store = GrantStore(path)
    assert store.get(identity) == saved
    admitted = store.claim(identity, call, expected_revision=1,
                           attempt_id=identity, call_id=identity, now=110)
    assert admitted.receipt.grant == replace(original, consumed_at=110)
    revoked = store.revoke(identity, expected_revision=2, source="user",
                           user_event_id=identity, now=120)
    assert revoked.grant == replace(original, consumed_at=110, revoked_at=120)
    store = GrantStore(path)
    assert store.get(identity) == revoked
    assert store.get_receipt(identity, identity) == admitted.receipt
    if identity != replacement_identity:
        assert store.get(replacement_identity) == replacement_saved
        assert store.get_receipt(replacement_identity, replacement_identity) == replacement_receipt
    with sqlite3.connect(path) as db:
        payload = db.execute("SELECT payload FROM plaino_grants WHERE grant_id = ?", (identity,)).fetchone()[0]
        assert json.loads(payload)["proposal"]["tool_name"] == "tool-" + noncharacter
        assert payload.isascii()


# Hand-authored storage fixtures: a default decoder selects valid final values,
# so indexed identity checks cannot detect these ambiguous authority records.
GRANT_JSON = (
    '{"grant_id":"grant-1","proposal":{"conversation_id":"conversation-7",'
    '"tool_name":"send_message","effect":"external"},"source":"user",'
    '"user_event_id":"user-12","granted_at":100,"expires_at":200,'
    '"one_use":false,"consumed_at":null,"revoked_at":null}'
)
AMBIGUOUS_GRANT_JSON = [
    pytest.param(GRANT_JSON.replace(old, new), id=case)
    for case, old, new in [
        ("revoked-conflict", '"revoked_at":null', '"revoked_at":120,"revoked_at":null'),
        ("revoked-equal", '"revoked_at":null', '"revoked_at":null,"revoked_at":null'),
        ("revoked-escaped", '"revoked_at":null', r'"revoked_at":120,"\u0072evoked_at":null'),
        ("revoked-escaped-equal", '"revoked_at":null',
         r'"revoked_at":null,"\u0072evoked_at":null'),
        ("one-use-conflict", '"one_use":false', '"one_use":true,"one_use":false'),
        ("one-use-equal", '"one_use":false', '"one_use":false,"one_use":false'),
        ("one-use-escaped", '"one_use":false', r'"one_use":true,"one_\u0075se":false'),
        ("one-use-escaped-equal", '"one_use":false', r'"one_use":false,"one_\u0075se":false'),
        ("tool-conflict", '"tool_name":"send_message"',
         '"tool_name":"other_tool","tool_name":"send_message"'),
        ("tool-equal", '"tool_name":"send_message"',
         '"tool_name":"send_message","tool_name":"send_message"'),
        ("tool-escaped", '"tool_name":"send_message"',
         r'"tool_name":"other_tool","tool_\u006eame":"send_message"'),
        ("tool-escaped-equal", '"tool_name":"send_message"',
         r'"tool_name":"send_message","tool_\u006eame":"send_message"'),
        ("proposal-escaped", '"proposal":{', r'"proposal":{},"\u0070roposal":{'),
    ]
]
INVALID_GRANT_JSON = [
    pytest.param(payload, id=case) for case, payload in [
        ("syntax", '{"private_payload_marker":'),
        ("array", '[]'),
        ("null", 'null'),
        ("scalar", '"private_payload_marker"'),
        ("missing-proposal", '{}'),
        ("proposal-array", GRANT_JSON.replace('"proposal":{', '"proposal":[],"unused":{')),
        ("unknown-member", GRANT_JSON[:-1] + ',"private_member_marker":true}'),
        ("unknown-proposal-member", GRANT_JSON.replace(
            '"effect":"external"', '"effect":"external","private_member_marker":true')),
        ("bad-one-use", GRANT_JSON.replace('"one_use":false', '"one_use":1')),
        ("bad-lifecycle", GRANT_JSON.replace('"consumed_at":null', '"consumed_at":110')),
        *[(value, GRANT_JSON.replace('"granted_at":100', '"granted_at":' + value))
          for value in ('NaN', 'Infinity', '-Infinity', '1e999')],
        ("high-surrogate", GRANT_JSON.replace('send_message', r'private_payload_marker\ud800')),
        ("low-surrogate", GRANT_JSON.replace('send_message', r'private_payload_marker\udfff')),
        ("surrogate-key", GRANT_JSON[:-1] + r',"private_member_marker\ud800":true}'),
        ("nested-surrogate-key", GRANT_JSON.replace(
            '"effect":"external"', r'"effect":"external","private_member_marker\udfff":true')),
        # SQLite TEXT can retain invalid UTF-8 inserted through CAST, bypassing
        # Python's encoder. Keep identities and all other authority fields valid.
        ("raw-utf8-high-surrogate", GRANT_JSON.encode().replace(
            b'send_message', b'private_payload_marker\xed\xa0\x80')),
        ("raw-utf8-low-surrogate", GRANT_JSON.encode().replace(
            b'send_message', b'private_payload_marker\xed\xbf\xbf')),
        ("raw-utf8-invalid-key", GRANT_JSON.encode()[:-1]
         + b',"private_member_marker\xff":true}'),
        ("raw-utf8-incomplete-sequence", GRANT_JSON.encode().replace(
            b'send_message', b'private_payload_marker\xf0\x9f')),
    ]
]


# Raw malformed UTF-8 is retained only in a UTF-8 file. SQLite converts it on
# insertion into UTF-16, so those files cannot establish the same byte oracle.
STORED_JSON_CASES = [
    pytest.param(encoding, case.values[0], id=f"{case.id}-{encoding}")
    for case in AMBIGUOUS_GRANT_JSON + INVALID_GRANT_JSON
    for encoding in ("UTF-8", "UTF-16le", "UTF-16be")
    if encoding == "UTF-8" or not isinstance(case.values[0], bytes)
]


def assert_stored_json_error(error):
    assert type(error.value) is ValueError
    assert str(error.value) == "inconsistent grant store record"
    formatted = "".join(traceback.format_exception(error.value))
    assert "private_payload_marker" not in formatted
    assert "private_member_marker" not in formatted
    assert "private_metadata_marker" not in formatted
    assert error.value.__cause__ is None


INDEXED_IDENTITY_VALUES = [
    pytest.param(b"private_indexed_marker\xff", "text", id="invalid-byte"),
    pytest.param(b"private_indexed_marker\xed\xa0\x80", "text", id="high-surrogate"),
    pytest.param(b"private_indexed_marker\xed\xbf\xbf", "text", id="low-surrogate"),
    pytest.param(b"private_indexed_marker\xf0\x9f", "text", id="incomplete-sequence"),
    pytest.param(b"", "text", id="empty"),
    pytest.param(" \t\n\u2003".encode(), "text", id="blank"),
    pytest.param(b"private_indexed_marker", "blob", id="blob"),
]


def assert_private_identity_error(error, capsys, caplog):
    assert_stored_json_error(error)
    captured = capsys.readouterr()
    diagnostics = (str(error.value) + repr(error.value)
                   + "".join(traceback.format_exception(error.value))
                   + captured.out + captured.err + caplog.text)
    for marker in ("private_indexed_marker", "private_payload_marker",
                   "private_member_marker", "private_metadata_marker"):
        assert marker not in diagnostics


@pytest.mark.parametrize(("value", "storage_type"), INDEXED_IDENTITY_VALUES)
@pytest.mark.parametrize("column", ["conversation_id", "user_event_id"])
@pytest.mark.parametrize("operation", ["get", "claim", "revoke"])
def test_invalid_indexed_grant_identity_is_private_and_does_not_mutate(
    store, capsys, caplog, value, storage_type, column, operation,
):
    # This valid payload must not mask the indexed-text decoding failure.
    original = grant(one_use=False, user_event_id="private_payload_marker")
    store.create(original)
    assert claim(store, call_id="historical-call").allowed
    unrelated = store.create(grant(grant_id="unrelated-grant", user_event_id="unrelated-event"))
    with sqlite3.connect(store.db_path) as db:
        db.execute("PRAGMA foreign_keys = ON")
        payload_before = db.execute("SELECT payload FROM plaino_grants WHERE grant_id = 'grant-1'"
                                    ).fetchone()[0]
        expression = "CAST(? AS TEXT)" if storage_type == "text" else "?"
        db.execute(f"UPDATE plaino_grants SET {column} = {expression} WHERE grant_id = 'grant-1'",
                   (value,))
        assert db.execute(f"SELECT typeof({column}), CAST({column} AS BLOB) FROM plaino_grants "
                          "WHERE grant_id = 'grant-1'").fetchone() == (storage_type, value)
        assert db.execute("SELECT payload FROM plaino_grants WHERE grant_id = 'grant-1'"
                          ).fetchone() == (payload_before,)
        assert json.loads(payload_before)["user_event_id"] == original.user_event_id
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
    before = database_records(store.db_path)
    reopened = GrantStore(store.db_path)
    assert database_records(store.db_path) == before
    with pytest.raises(ValueError) as error:
        if operation == "get":
            reopened.get("grant-1")
        elif operation == "claim":
            claim(reopened, expected_revision=2)
        else:
            reopened.revoke("grant-1", expected_revision=2, source="user",
                            user_event_id="new-revocation", now=110)
    assert_private_identity_error(error, capsys, caplog)
    assert database_records(store.db_path) == before
    assert reopened.get("unrelated-grant") == unrelated
    assert reopened.claim("unrelated-grant", CALL, expected_revision=1,
                          attempt_id="unrelated-attempt", call_id="call-1", now=110).allowed


@pytest.mark.parametrize(("value", "storage_type"), INDEXED_IDENTITY_VALUES)
def test_invalid_receipt_grant_identity_preserves_evidence_and_denial_order(
    store, capsys, caplog, value, storage_type,
):
    original = store.create(grant(one_use=False))
    parent = store.create(grant(grant_id="receipt-parent", user_event_id="private_payload_marker",
                                one_use=False))
    historical = store.claim("receipt-parent", CALL, expected_revision=1,
                            attempt_id="historical-attempt", call_id="historical-call", now=105)
    assert historical.allowed
    # Keep the public history on its original parent. A distinct parent with the
    # corrupt primary identity must exist before the referencing receipt is added.
    store.create(grant(grant_id="corrupt-parent", user_event_id="corrupt-parent-event"))
    with sqlite3.connect(store.db_path) as db:
        db.execute("PRAGMA foreign_keys = ON")
        payload = db.execute("SELECT payload FROM plaino_grant_receipts"
                             ).fetchone()[0]
        assert json.loads(payload)["grant_id"] == parent.grant.grant_id
        expression = "CAST(? AS TEXT)" if storage_type == "text" else "?"
        db.execute(f"UPDATE plaino_grants SET grant_id = {expression} "
                   "WHERE grant_id = 'corrupt-parent'", (value,))
        db.execute(f"INSERT INTO plaino_grant_receipts VALUES (?, ?, {expression}, ?, ?, ?)",
                   ("attempt-1", "call-1", value, 2, 105.125, payload))
        assert db.execute("SELECT typeof(grant_id), CAST(grant_id AS BLOB), "
                          "typeof(claimed_at), revision FROM plaino_grant_receipts "
                          "WHERE attempt_id = 'attempt-1'"
                          ).fetchone() == (storage_type, value, "real", 2)
        assert db.execute("PRAGMA foreign_keys").fetchone() == (1,)
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
        for statement in ("UPDATE plaino_grant_receipts SET claimed_at = 111",
                          "DELETE FROM plaino_grant_receipts"):
            with pytest.raises(sqlite3.IntegrityError, match="immutable"):
                db.execute(statement)
    before = database_records(store.db_path)
    reopened = GrantStore(store.db_path)
    assert reopened.get("grant-1") == original
    assert reopened.get_receipt("historical-attempt", "historical-call") == historical.receipt
    with pytest.raises(GrantConflict, match="stale"):
        claim(reopened, expected_revision=2)
    for now, reason in ((99, "not_yet_valid"), (200, "expired")):
        denied = claim(reopened, now=now)
        assert (denied.allowed, denied.reason, denied.receipt) == (False, reason, None)
    denied = reopened.claim("grant-1", replace(CALL, tool_name="other_tool"),
                            expected_revision=1, attempt_id="attempt-1", call_id="call-1", now=110)
    assert (denied.allowed, denied.reason, denied.receipt) == (False, "scope_mismatch", None)
    assert database_records(store.db_path) == before
    for operation in (lambda: reopened.get_receipt("attempt-1", "call-1"),
                      lambda: claim(reopened)):
        with pytest.raises(ValueError) as error:
            operation()
        assert_private_identity_error(error, capsys, caplog)
        assert database_records(store.db_path) == before
    assert claim(reopened, attempt_id="distinct-attempt").allowed
    reopened.revoke("grant-1", expected_revision=2, source="user", now=115,
                    user_event_id="revocation-1")
    before = database_records(store.db_path)
    denied = claim(reopened, expected_revision=3)
    assert (denied.allowed, denied.reason, denied.receipt) == (False, "revoked", None)
    assert database_records(store.db_path) == before


@pytest.mark.parametrize("operation", ["get", "claim", "revoke"])
def test_blob_grant_payload_rejects_valid_json_without_mutation(
    encoded_database, operation, capsys, caplog,
):
    path, _ = encoded_database
    store = GrantStore(path)
    original = store.create(grant(user_event_id="private_payload_marker"))
    unrelated = store.create(grant(grant_id="unrelated-grant", user_event_id="unrelated-event",
                                   one_use=False))
    historical = store.claim("unrelated-grant", CALL, expected_revision=1,
                             attempt_id="historical-attempt", call_id="historical-call", now=105)
    assert historical.allowed
    unrelated = replace(unrelated, revision=2)
    assert GrantStore(path).get("grant-1") == original
    with sqlite3.connect(path) as db:
        text = db.execute("SELECT payload FROM plaino_grants WHERE grant_id = 'grant-1'").fetchone()[0]
        payload = text.encode("utf-8")
        assert json.loads(payload)["user_event_id"] == original.grant.user_event_id
        # Change only the storage class of otherwise valid public authority.
        db.execute("UPDATE plaino_grants SET payload = ? WHERE grant_id = 'grant-1'", (payload,))
        assert db.execute("SELECT typeof(payload), payload, revision FROM plaino_grants "
                          "WHERE grant_id = 'grant-1'").fetchone() == ("blob", payload, 1)
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
    before = shared_database_records(path)
    reopened = GrantStore(path)
    assert shared_database_records(path) == before
    with pytest.raises(ValueError) as error:
        if operation == "get":
            reopened.get("grant-1")
        elif operation == "claim":
            claim(reopened)
        else:
            reopened.revoke("grant-1", expected_revision=1, source="user",
                            user_event_id="revocation-1", now=110)
    assert_private_identity_error(error, capsys, caplog)
    reopened = GrantStore(path)
    assert reopened.get("unrelated-grant") == unrelated
    assert reopened.get_receipt("historical-attempt", "historical-call") == historical.receipt
    assert shared_database_records(path) == before
    assert reopened.claim("unrelated-grant", CALL, expected_revision=2,
                          attempt_id="deliberate-attempt", call_id="call-1", now=110).allowed


@pytest.mark.parametrize("operation", ["get_receipt", "duplicate-claim"])
def test_blob_receipt_payload_preserves_evidence_and_denial_order(
    encoded_database, operation, capsys, caplog,
):
    path, _ = encoded_database
    store = GrantStore(path)
    store.create(grant(one_use=False, user_event_id="private_payload_marker"))
    historical = claim(store, attempt_id="historical-attempt", call_id="historical-call", now=105)
    assert historical.allowed
    current = store.get("grant-1")
    unrelated = store.create(grant(grant_id="unrelated-grant", user_event_id="unrelated-event"))
    with sqlite3.connect(path) as db:
        db.execute("PRAGMA foreign_keys = ON")
        snapshot = db.execute("SELECT grant_id, revision, claimed_at, payload "
                              "FROM plaino_grant_receipts").fetchone()
        payload = snapshot[3].encode("utf-8")
        assert json.loads(payload)["user_event_id"] == current.grant.user_event_id
        # Keep the original receipt intact; independently insert its BLOB twin.
        db.execute("INSERT INTO plaino_grant_receipts VALUES (?, ?, ?, ?, ?, ?)",
                   ("attempt-1", "call-1", *snapshot[:3], payload))
        assert db.execute("SELECT typeof(payload), payload, revision, claimed_at "
                          "FROM plaino_grant_receipts WHERE attempt_id = 'attempt-1'"
                          ).fetchone() == ("blob", payload, 2, 105.0)
        assert db.execute("PRAGMA foreign_keys").fetchone() == (1,)
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
        for statement in ("UPDATE plaino_grant_receipts SET claimed_at = 111",
                          "DELETE FROM plaino_grant_receipts"):
            with pytest.raises(sqlite3.IntegrityError, match="immutable"):
                db.execute(statement)
    before = shared_database_records(path)
    reopened = GrantStore(path)
    with pytest.raises(GrantConflict, match="stale"):
        claim(reopened)
    for now, reason in ((99, "not_yet_valid"), (200, "expired")):
        denied = claim(reopened, expected_revision=2, now=now)
        assert (denied.allowed, denied.reason, denied.receipt) == (False, reason, None)
    for call, reason in ((replace(CALL, tool_name="other_tool"), "scope_mismatch"),
                         (replace(CALL, effect=None), "unknown_effect")):
        denied = reopened.claim("grant-1", call, expected_revision=2,
                                attempt_id="attempt-1", call_id="call-1", now=110)
        assert (denied.allowed, denied.reason, denied.receipt) == (False, reason, None)
    assert shared_database_records(path) == before
    with pytest.raises(ValueError) as error:
        if operation == "get_receipt":
            reopened.get_receipt("attempt-1", "call-1")
        else:
            claim(reopened, expected_revision=2)
    assert_private_identity_error(error, capsys, caplog)
    reopened = GrantStore(path)
    assert reopened.get("grant-1") == current
    assert reopened.get("unrelated-grant") == unrelated
    assert reopened.get_receipt("historical-attempt", "historical-call") == historical.receipt
    assert shared_database_records(path) == before
    revoked = reopened.revoke("grant-1", expected_revision=2, source="user",
                              user_event_id="revocation-1", now=115)
    before = shared_database_records(path)
    reopened = GrantStore(path)
    denied = claim(reopened, expected_revision=revoked.revision)
    assert (denied.allowed, denied.reason, denied.receipt) == (False, "revoked", None)
    assert reopened.get_receipt("historical-attempt", "historical-call") == historical.receipt
    assert shared_database_records(path) == before


@pytest.mark.parametrize(("store", "payload"), STORED_JSON_CASES, indirect=["store"])
@pytest.mark.parametrize("operation", ["get", "claim", "revoke"])
def test_strict_stored_grant_json_rejects_without_mutation(store, payload, operation, capsys, caplog):
    store.create(grant(one_use=False))
    unrelated = store.create(grant(grant_id="unrelated-grant", user_event_id="unrelated-event"))
    with sqlite3.connect(store.db_path) as db:
        db.execute("UPDATE plaino_grants SET payload = CAST(? AS TEXT) WHERE grant_id = 'grant-1'",
                   (payload,))
        if isinstance(payload, bytes):
            assert db.execute("SELECT typeof(payload), CAST(payload AS BLOB) FROM plaino_grants "
                              "WHERE grant_id = 'grant-1'").fetchone() == ("text", payload)
    reopened = GrantStore(store.db_path)
    before = database_records(store.db_path)
    assert before[2] == 0
    with pytest.raises(ValueError) as error:
        if operation == "get":
            reopened.get("grant-1")
        elif operation == "claim":
            claim(reopened)
        else:
            reopened.revoke("grant-1", expected_revision=1, source="user",
                            user_event_id="revocation-1", now=110)
    assert_private_identity_error(error, capsys, caplog)
    assert database_records(store.db_path) == before
    assert reopened.get("unrelated-grant") == unrelated
    assert reopened.claim("unrelated-grant", CALL, expected_revision=1,
                          attempt_id="unrelated-attempt", call_id="call-1", now=110).allowed


@pytest.mark.parametrize(("store", "payload"), STORED_JSON_CASES, indirect=["store"])
def test_strict_receipt_json_rejects_reads_and_reusable_duplicate_claims(store, payload, capsys, caplog):
    store.create(grant(one_use=False))
    with sqlite3.connect(store.db_path) as db:
        db.execute("PRAGMA foreign_keys = ON")
        db.execute("INSERT INTO plaino_grant_receipts VALUES (?, ?, ?, ?, ?, CAST(? AS TEXT))",
                   ("attempt-1", "call-1", "grant-1", 2, 105, payload))
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
        if isinstance(payload, bytes):
            assert db.execute("SELECT typeof(payload), CAST(payload AS BLOB) "
                              "FROM plaino_grant_receipts").fetchone() == ("text", payload)
    for statement in ("UPDATE plaino_grant_receipts SET claimed_at = 111",
                      "DELETE FROM plaino_grant_receipts"):
        with sqlite3.connect(store.db_path) as db:
            with pytest.raises(sqlite3.IntegrityError, match="immutable"):
                db.execute(statement)
    reopened = GrantStore(store.db_path)
    before = database_records(store.db_path)
    assert before[2] == 1
    for operation in (lambda: reopened.get_receipt("attempt-1", "call-1"),
                      lambda: claim(reopened)):
        with pytest.raises(ValueError) as error:
            operation()
        assert_private_identity_error(error, capsys, caplog)
        assert database_records(store.db_path) == before
    # An unrelated identity still admits; the invalid receipt is never repaired.
    assert claim(reopened, attempt_id="distinct-attempt").allowed


def test_invalid_receipt_preserves_cas_and_permission_denial_precedence(store):
    store.create(grant(one_use=False))
    payload = GRANT_JSON.replace('"one_use":false', '"one_use":true,"one_use":false')
    with sqlite3.connect(store.db_path) as db:
        db.execute("PRAGMA foreign_keys = ON")
        db.execute("INSERT INTO plaino_grant_receipts VALUES (?, ?, ?, ?, ?, ?)",
                   ("attempt-1", "call-1", "grant-1", 2, 105, payload))
    reopened = GrantStore(store.db_path)
    before = database_records(store.db_path)
    with pytest.raises(GrantConflict, match="stale"):
        claim(reopened, expected_revision=2)
    assert claim(reopened, now=200).reason == "expired"
    assert claim(reopened, now=99).reason == "not_yet_valid"
    denied = reopened.claim("grant-1", replace(CALL, tool_name="other_tool"),
                            expected_revision=1, attempt_id="attempt-1", call_id="call-1", now=110)
    assert not denied.allowed and denied.reason == "scope_mismatch"
    assert database_records(store.db_path) == before
    reopened.revoke("grant-1", expected_revision=1, source="user", now=110,
                    user_event_id="revocation-1")
    before = database_records(store.db_path)
    denied = claim(reopened, expected_revision=2)
    assert not denied.allowed and denied.reason == "revoked"
    assert database_records(store.db_path) == before


@pytest.mark.parametrize("surrogate", ["\ud800", "\udfff"])
@pytest.mark.parametrize("field", ["grant_id", "user_event_id", "conversation_id", "tool_name"])
def test_create_rejects_surrogates_in_retained_strings_without_writes(store, surrogate, field):
    store.create(grant(grant_id="unrelated-grant", user_event_id="unrelated-event"))
    invalid = "private_payload_marker" + surrogate
    original = grant()
    # Corrupt a separate fixture without invoking the validating constructors.
    # GrantStore must independently reject malformed records at its own boundary.
    candidate = deepcopy(original)
    target = candidate.proposal if field in ("conversation_id", "tool_name") else candidate
    object.__setattr__(target, field, invalid)
    before = database_records(store.db_path)
    with pytest.raises(ValueError) as error:
        store.create(candidate)
    assert str(error.value) == "grant store values must use Unicode scalar strings and finite numbers"
    assert "private_payload_marker" not in "".join(traceback.format_exception(error.value))
    assert database_records(store.db_path) == before
    assert original == grant()


@pytest.mark.parametrize("surrogate", ["\ud800", "\udfff"])
@pytest.mark.parametrize(("operation", "field"), [
    ("claim", "grant_id"), ("claim", "attempt_id"), ("claim", "call_id"),
    ("revoke", "grant_id"), ("revoke", "user_event_id"),
    ("get", "grant_id"), ("get_receipt", "attempt_id"), ("get_receipt", "call_id"),
])
def test_indexed_identifiers_reject_surrogates_without_writes(store, surrogate, operation, field):
    store.create(grant())
    invalid = "private_payload_marker" + surrogate
    values = {"grant_id": "grant-1", "attempt_id": "attempt-1", "call_id": "call-1",
              "user_event_id": "revocation-1"}
    values[field] = invalid
    before = database_records(store.db_path)
    with pytest.raises(ValueError) as error:
        if operation == "claim":
            store.claim(values["grant_id"], CALL, expected_revision=1, now=110,
                        attempt_id=values["attempt_id"], call_id=values["call_id"])
        elif operation == "revoke":
            store.revoke(values["grant_id"], expected_revision=1, source="user", now=110,
                         user_event_id=values["user_event_id"])
        elif operation == "get":
            store.get(values["grant_id"])
        else:
            store.get_receipt(values["attempt_id"], values["call_id"])
    assert str(error.value) == "grant store values must use Unicode scalar strings and finite numbers"
    assert "private_payload_marker" not in "".join(traceback.format_exception(error.value))
    assert database_records(store.db_path) == before


@pytest.mark.parametrize("one_use", [True, False])
@pytest.mark.parametrize("suffix", ["\u00e9\u4e16\U0001f680", "e\u0301", r"\ud800\u0065"])
def test_unicode_scalar_grants_and_indexed_identifiers_round_trip_after_reopen(store, one_use, suffix):
    call = PermissionProposal("conversation-" + suffix, "tool-" + suffix, "external")
    original = grant_permission(call, source="user", user_event_id="event-" + suffix,
                                grant_id="grant-" + suffix, now=100, expires_at=200, one_use=one_use)
    store.create(original)
    reopened = GrantStore(store.db_path)
    fetched = reopened.get(original.grant_id)
    assert fetched.grant == original
    assert fetched.grant is not original
    with pytest.raises(FrozenInstanceError):
        fetched.grant.user_event_id = "replacement"
    result = reopened.claim(original.grant_id, call, expected_revision=1, now=110.125,
                            attempt_id="attempt-" + suffix, call_id="call-" + suffix)
    assert result.allowed
    expected_grant = replace(original, consumed_at=110.125) if one_use else original
    assert result.receipt.grant == expected_grant
    assert (result.receipt.attempt_id, result.receipt.call_id,
            result.receipt.revision, result.receipt.claimed_at) == (
        "attempt-" + suffix, "call-" + suffix, 2, 110.125,
    )
    revision = 2
    if not one_use:
        later = reopened.claim(original.grant_id, call, expected_revision=2, now=115,
                               attempt_id="later-attempt", call_id="later-call")
        assert later.allowed and later.revision == 3
        revision = 3
    expired = reopened.claim(original.grant_id, call, expected_revision=revision, now=200,
                             attempt_id="expired-attempt", call_id="expired-call")
    assert not expired.allowed and expired.receipt is None
    assert GrantStore(store.db_path).get_receipt("attempt-" + suffix, "call-" + suffix) == result.receipt
    revoked = reopened.revoke(original.grant_id, expected_revision=revision, source="user", now=201,
                              user_event_id="revocation-" + suffix)
    reopened = GrantStore(store.db_path)
    assert reopened.get(original.grant_id) == revoked
    assert revoked.grant == replace(expected_grant, revoked_at=201)
    assert reopened.get_receipt("attempt-" + suffix, "call-" + suffix) == result.receipt
    with sqlite3.connect(store.db_path) as db:
        assert db.execute("SELECT version FROM plaino_grant_schema").fetchall() == [(1,)]
        assert db.execute("SELECT grant_id, user_event_id, revocation_user_event_id FROM plaino_grants"
                          ).fetchall() == [(original.grant_id, "event-" + suffix, "revocation-" + suffix)]
        assert db.execute("SELECT attempt_id, call_id, grant_id, revision, typeof(claimed_at), claimed_at "
                          "FROM plaino_grant_receipts WHERE attempt_id = ?", ("attempt-" + suffix,)
                          ).fetchall() == [
            ("attempt-" + suffix, "call-" + suffix, "grant-" + suffix, 2, "real", 110.125),
        ]


@pytest.mark.parametrize("grant_id", [b"private_indexed_marker", "", " \t\n\u2003"])
def test_get_boundary_rejects_nontext_or_blank_grant_primary_identity(
    store, capsys, caplog, grant_id,
):
    store.create(grant(user_event_id="private_payload_marker"))
    with sqlite3.connect(store.db_path) as db:
        db.execute("PRAGMA foreign_keys = ON")
        db.execute("UPDATE plaino_grants SET grant_id = ?", (grant_id,))
    before = database_records(store.db_path)
    # Public lookup disallows blank strings and cannot bind malformed Unicode.
    # Exercise the same read boundary with a real connection for stored PKs that
    # are addressable by SQLite but cannot be supplied through that public API.
    with sqlite3.connect(store.db_path) as db:
        db.text_factory = bytes  # Match the store's SQLite UTF-8 read interface.
        with pytest.raises(ValueError) as error:
            GrantStore._get(db, grant_id)
    assert_private_identity_error(error, capsys, caplog)
    assert database_records(store.db_path) == before


@pytest.mark.parametrize(("field", "location", "revoked"), [
    (field, location, False)
    for field in ("grant_id", "conversation_id", "user_event_id")
    for location in ("index", "payload")
] + [
    ("revocation", location, revoked)
    for location in ("index", "payload")
    for revoked in (False, True)
])
@pytest.mark.parametrize("operation", ["get", "claim", "revoke"])
def test_inconsistent_grant_records_reject_without_mutation(
    store, field, location, revoked, operation,
):
    saved = store.create(grant())
    unrelated = store.create(grant(grant_id="unrelated-grant", user_event_id="unrelated-event"))
    if revoked:
        saved = store.revoke("grant-1", expected_revision=1, source="user",
                             user_event_id="rev-1", now=105)

    lookup_id = "grant-1"
    with sqlite3.connect(store.db_path) as db:
        db.execute("PRAGMA foreign_keys = ON")
        if location == "index":
            column = "revocation_user_event_id" if field == "revocation" else field
            value = None if revoked else "different-index-identity"
            db.execute(f"UPDATE plaino_grants SET {column} = ? WHERE grant_id = ?",
                       (value, lookup_id))
            if field == "grant_id":
                lookup_id = value
        else:
            payload = json.loads(db.execute(
                "SELECT payload FROM plaino_grants WHERE grant_id = ?", (lookup_id,),
            ).fetchone()[0])
            if field == "conversation_id":
                payload["proposal"][field] = "different-payload-conversation"
            elif field == "revocation":
                payload["revoked_at"] = None if revoked else 105
            else:
                payload[field] = "different-payload-identity"
            db.execute("UPDATE plaino_grants SET payload = ? WHERE grant_id = ?",
                       (json.dumps(payload), lookup_id))

    reopened = GrantStore(store.db_path)
    before = database_records(store.db_path)
    assert before[2] == 0
    with pytest.raises(ValueError) as error:
        if operation == "get":
            reopened.get(lookup_id)
        elif operation == "claim":
            reopened.claim(lookup_id, CALL, expected_revision=saved.revision,
                           attempt_id="attempt-1", call_id="call-1", now=110)
        else:
            reopened.revoke(lookup_id, expected_revision=saved.revision, source="user",
                            user_event_id="new-revocation", now=110)
    assert str(error.value) == "inconsistent grant store record"
    assert database_records(store.db_path) == before
    assert reopened.get("unrelated-grant") == unrelated
    assert reopened.claim("unrelated-grant", CALL, expected_revision=1,
                          attempt_id="unrelated-attempt", call_id="call-1", now=110).allowed


def test_receipt_with_another_grants_payload_rejects_read_and_repeated_claims(store):
    store.create(grant())
    store.create(grant(grant_id="grant-2", user_event_id="user-13"))
    with sqlite3.connect(store.db_path) as db:
        db.execute("PRAGMA foreign_keys = ON")
        payload = json.loads(db.execute(
            "SELECT payload FROM plaino_grants WHERE grant_id = 'grant-2'",
        ).fetchone()[0])
        payload["consumed_at"] = 110
        db.execute("INSERT INTO plaino_grant_receipts VALUES (?, ?, ?, ?, ?, ?)",
                   ("attempt-1", "call-1", "grant-1", 2, 110, json.dumps(payload)))
    # Production immutability triggers remain active even on this inconsistent row.
    for statement in ("UPDATE plaino_grant_receipts SET claimed_at = 111",
                      "DELETE FROM plaino_grant_receipts"):
        with sqlite3.connect(store.db_path) as db:
            with pytest.raises(sqlite3.IntegrityError, match="immutable"):
                db.execute(statement)

    reopened = GrantStore(store.db_path)
    before = database_records(store.db_path)
    assert before[2] == 1
    with pytest.raises(ValueError) as error:
        reopened.get_receipt("attempt-1", "call-1")
    assert str(error.value) == "inconsistent grant store record"
    assert database_records(store.db_path) == before
    for grant_id in ("grant-1", "grant-2", "grant-1"):
        before = database_records(store.db_path)
        with pytest.raises(ValueError) as error:
            reopened.claim(grant_id, CALL, expected_revision=1,
                           attempt_id="attempt-1", call_id="call-1", now=111)
        assert str(error.value) == "inconsistent grant store record"
        assert database_records(store.db_path) == before
    assert claim(reopened, attempt_id="distinct-attempt", now=111).allowed


@pytest.mark.parametrize("one_use", [True, False])
def test_historical_receipts_survive_later_claims_expiry_revocation_and_reopen(store, one_use):
    original = grant(one_use=one_use)
    store.create(original)
    admitted = claim(store, now=110.125)
    receipt = admitted.receipt
    expected_grant = replace(original, consumed_at=110.125) if one_use else original
    assert receipt.grant == expected_grant
    assert (receipt.revision, receipt.claimed_at) == (2, 110.125)
    if not one_use:
        assert claim(store, expected_revision=2, call_id="call-2", now=115).allowed
        assert GrantStore(store.db_path).get_receipt("attempt-1", "call-1") == receipt
        repeated = claim(store, expected_revision=3, now=120)
        assert not repeated.allowed and repeated.reason == "already_claimed"
        assert repeated.receipt == receipt
    revision = 2 if one_use else 3
    # Expiration is observed at the caller's clock, without rewriting history.
    assert not claim(store, expected_revision=revision, attempt_id="expired", now=200).allowed
    assert GrantStore(store.db_path).get_receipt("attempt-1", "call-1") == receipt
    store.revoke("grant-1", expected_revision=revision, source="user",
                 user_event_id="rev-1", now=201.625)
    reopened = GrantStore(store.db_path)
    assert reopened.get("grant-1").grant.revoked_at == 201.625
    assert reopened.get_receipt("attempt-1", "call-1") == receipt
    assert receipt.grant.revoked_at is None


@pytest.mark.parametrize(("column", "value", "storage_type"), [
    ("revision", 1.5, "real"),
    ("revision", "private_metadata_marker", "text"),
    ("revision", b"private_metadata_marker", "blob"),
    ("revision", b"private_metadata_marker\xed\xa0\x80", "text"),
    ("revision", b"private_metadata_marker\xed\xbf\xbf", "text"),
    ("revision", b"private_metadata_marker\xff", "text"),
    ("revocation_user_event_id", "", "text"),
    ("revocation_user_event_id", " \t\n\u2003", "text"),
    ("revocation_user_event_id", b"private_metadata_marker", "blob"),
    ("revocation_user_event_id", b"private_metadata_marker\xed\xa0\x80", "text"),
    ("revocation_user_event_id", b"private_metadata_marker\xed\xbf\xbf", "text"),
    ("revocation_user_event_id", b"private_metadata_marker\xff", "text"),
])
@pytest.mark.parametrize("operation", ["get", "claim", "revoke"])
def test_invalid_grant_row_metadata_rejects_without_mutation(
    store, capsys, column, value, storage_type, operation,
):
    saved = store.create(grant(one_use=False))
    unrelated = store.create(grant(grant_id="unrelated-grant", user_event_id="unrelated-event"))
    if column == "revocation_user_event_id":
        saved = store.revoke("grant-1", expected_revision=1, source="user",
                             user_event_id="revocation-1", now=105)
    with sqlite3.connect(store.db_path) as db:
        db.execute("PRAGMA foreign_keys = ON")
        expression = "CAST(? AS TEXT)" if isinstance(value, bytes) and storage_type == "text" else "?"
        db.execute(f"UPDATE plaino_grants SET {column} = {expression} WHERE grant_id = 'grant-1'",
                   (value,))
        assert db.execute(f"SELECT typeof({column}) FROM plaino_grants WHERE grant_id = 'grant-1'"
                          ).fetchone() == (storage_type,)
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
    before = database_records(store.db_path)
    reopened = GrantStore(store.db_path)
    assert database_records(store.db_path) == before
    with pytest.raises(ValueError) as error:
        if operation == "get":
            reopened.get("grant-1")
        elif operation == "claim":
            claim(reopened, expected_revision=saved.revision)
        else:
            reopened.revoke("grant-1", expected_revision=saved.revision, source="user",
                            user_event_id="new-revocation", now=110)
    assert_stored_json_error(error)
    captured = capsys.readouterr()
    assert "private_metadata_marker" not in captured.out + captured.err
    assert database_records(store.db_path) == before
    assert reopened.get("unrelated-grant") == unrelated
    assert reopened.claim("unrelated-grant", CALL, expected_revision=1,
                          attempt_id="unrelated-attempt", call_id="call-1", now=110).allowed


@pytest.mark.parametrize(("revision", "claimed_at", "snapshot_changes", "text_column"), [
    pytest.param(value, 110, {}, None, id=f"revision-{label}")
    for label, value in [("zero", 0), ("one", 1), ("negative", -2), ("fraction", 2.5),
                         ("text", "private_metadata_marker"), ("blob", b"private_metadata_marker")]
] + [
    pytest.param(2, value, {}, None, id=f"claimed-at-{label}")
    for label, value in [("text", "private_metadata_marker"), ("blob", b"private_metadata_marker"),
                         ("infinite", float("inf")), ("negative-infinite", float("-inf"))]
] + [
    pytest.param(2, 110, {"revoked_at": 105}, None, id="revoked-snapshot"),
    pytest.param(2, 110, {"one_use": True}, None, id="missing-consumption"),
    pytest.param(2, 110.125, {"one_use": True, "consumed_at": 110.25}, None, id="wrong-consumption"),
    pytest.param(2, 110, {"one_use": True, "consumed_at": 110.00000000000001},
                 None, id="consumption-single-ulp-difference"),
] + [
    pytest.param(value if column == "revision" else 2,
                 value if column == "claimed_at" else 110, {}, column,
                 id=f"{column}-utf8-{label}")
    for column in ("revision", "claimed_at")
    for label, value in [("high-surrogate", b"private_metadata_marker\xed\xa0\x80"),
                         ("low-surrogate", b"private_metadata_marker\xed\xbf\xbf"),
                         ("invalid-byte", b"private_metadata_marker\xff")]
])
def test_invalid_receipt_admission_metadata_preserves_rows_and_precedence(
    store, capsys, revision, claimed_at, snapshot_changes, text_column,
):
    original = store.create(grant(one_use=False))
    unrelated = store.create(grant(grant_id="unrelated-grant", user_event_id="unrelated-event"))
    payload = {**json.loads(GRANT_JSON), **snapshot_changes}
    with sqlite3.connect(store.db_path) as db:
        db.execute("PRAGMA foreign_keys = ON")
        revision_expression = "CAST(? AS TEXT)" if text_column == "revision" else "?"
        claimed_at_expression = "CAST(? AS TEXT)" if text_column == "claimed_at" else "?"
        db.execute(f"""INSERT INTO plaino_grant_receipts VALUES
                       (?, ?, ?, {revision_expression}, {claimed_at_expression}, ?)""",
                   ("attempt-1", "call-1", "grant-1", revision, claimed_at, json.dumps(payload)))
        if text_column is not None:
            assert db.execute(f"SELECT typeof({text_column}) FROM plaino_grant_receipts"
                              ).fetchone() == ("text",)
        assert db.execute("PRAGMA foreign_keys").fetchone() == (1,)
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
    for statement in ("UPDATE plaino_grant_receipts SET claimed_at = 111",
                      "DELETE FROM plaino_grant_receipts"):
        with sqlite3.connect(store.db_path) as db:
            db.execute("PRAGMA foreign_keys = ON")
            with pytest.raises(sqlite3.IntegrityError, match="immutable"):
                db.execute(statement)
    before = database_records(store.db_path)
    reopened = GrantStore(store.db_path)
    assert reopened.get("grant-1") == original
    assert database_records(store.db_path) == before
    with pytest.raises(GrantConflict, match="stale"):
        claim(reopened, expected_revision=2)
    for now, reason in ((99, "not_yet_valid"), (200, "expired")):
        denied = claim(reopened, now=now)
        assert (denied.allowed, denied.reason, denied.receipt) == (False, reason, None)
        assert database_records(store.db_path) == before
    denied = reopened.claim("grant-1", replace(CALL, tool_name="other_tool"),
                            expected_revision=1, attempt_id="attempt-1", call_id="call-1", now=110)
    assert (denied.allowed, denied.reason, denied.receipt) == (False, "scope_mismatch", None)
    assert database_records(store.db_path) == before
    for operation in (lambda: reopened.get_receipt("attempt-1", "call-1"),
                      lambda: claim(reopened)):
        with pytest.raises(ValueError) as error:
            operation()
        assert_stored_json_error(error)
        assert database_records(store.db_path) == before
    captured = capsys.readouterr()
    assert "private_metadata_marker" not in captured.out + captured.err
    reopened.revoke("grant-1", expected_revision=1, source="user", now=110,
                    user_event_id="revocation-1")
    before = database_records(store.db_path)
    denied = claim(reopened, expected_revision=2)
    assert (denied.allowed, denied.reason, denied.receipt) == (False, "revoked", None)
    assert database_records(store.db_path) == before
    assert reopened.get("unrelated-grant") == unrelated
    assert reopened.claim("unrelated-grant", CALL, expected_revision=1,
                          attempt_id="unrelated-attempt", call_id="call-1", now=110).allowed


@pytest.mark.parametrize("store", ["UTF-8", "UTF-16le", "UTF-16be"], indirect=True)
@pytest.mark.parametrize("consumed_at", [200, 201], ids=["at-expiry", "after-expiry"])
@pytest.mark.parametrize("revoked", [False, True], ids=["consumed", "consumed-then-revoked"])
@pytest.mark.parametrize("operation", ["get", "claim", "revoke"])
def test_out_of_window_current_consumption_rejects_without_mutation(
    store, capsys, caplog, consumed_at, revoked, operation,
):
    original = grant(grant_id="private_indexed_marker", user_event_id="private_payload_marker")
    store.create(original)
    admitted = store.claim(original.grant_id, CALL, expected_revision=1,
                           attempt_id="historical-attempt", call_id="historical-call", now=110)
    assert admitted.allowed
    expected = replace(original, consumed_at=110)
    revision = 2
    if revoked:
        store.revoke(original.grant_id, expected_revision=2, source="user",
                     user_event_id="revocation-1", now=210)
        expected = replace(expected, revoked_at=210)
        revision = 3
    assert store.get(original.grant_id).grant == expected
    unrelated = grant(one_use=False)
    store.create(unrelated)
    historical = claim(store, call_id="unrelated-history")
    assert historical.allowed
    decision = authorize(CALL, permission=original, now=consumed_at)
    assert (decision.allowed, decision.reason, decision.next_grant) == (False, "expired", original)

    # Change only exact JSON consumption; retain all public indexes and history.
    with sqlite3.connect(store.db_path) as db:
        db.execute("PRAGMA foreign_keys = ON")
        payload = json.loads(db.execute("SELECT payload FROM plaino_grants WHERE grant_id = ?",
                                        (original.grant_id,)).fetchone()[0])
        assert payload["consumed_at"] == 110
        payload["consumed_at"] = consumed_at
        db.execute("UPDATE plaino_grants SET payload = ? WHERE grant_id = ?",
                   (json.dumps(payload), original.grant_id))
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
    before = database_records(store.db_path)
    for _ in range(2):
        reopened = GrantStore(store.db_path)
        assert database_records(store.db_path) == before
        with pytest.raises(ValueError) as error:
            if operation == "get":
                reopened.get(original.grant_id)
            elif operation == "claim":
                reopened.claim(original.grant_id, CALL, expected_revision=revision,
                               attempt_id="new-attempt", call_id="new-call", now=115)
            else:
                reopened.revoke(original.grant_id, expected_revision=revision, source="user",
                                user_event_id="new-revocation", now=220)
        assert_private_identity_error(error, capsys, caplog)
        assert database_records(store.db_path) == before
        assert reopened.get_receipt("historical-attempt", "historical-call") == admitted.receipt
        assert reopened.get("grant-1").grant == unrelated
        assert reopened.get_receipt("attempt-1", "unrelated-history") == historical.receipt
        assert reopened.get_receipt("new-attempt", "new-call") is None
        assert database_records(store.db_path) == before
    deliberate = claim(reopened, expected_revision=2, call_id="deliberate-call", now=120)
    assert (deliberate.allowed, deliberate.reason, deliberate.revision) == (True, "granted", 3)
    assert GrantStore(store.db_path).get_receipt("attempt-1", "deliberate-call") == deliberate.receipt


@pytest.mark.parametrize("store", ["UTF-8", "UTF-16le", "UTF-16be"], indirect=True)
@pytest.mark.parametrize("consumed_at", [200, 201], ids=["at-expiry", "after-expiry"])
@pytest.mark.parametrize("operation", ["get_receipt", "duplicate-claim"])
def test_out_of_window_receipt_consumption_preserves_evidence_and_denial_order(
    store, capsys, caplog, consumed_at, operation,
):
    parent = grant(grant_id="private_indexed_marker", user_event_id="private_payload_marker")
    store.create(parent)
    historical = store.claim(parent.grant_id, CALL, expected_revision=1,
                             attempt_id="historical-attempt", call_id="historical-call", now=110)
    assert historical.allowed
    store.revoke(parent.grant_id, expected_revision=2, source="user",
                 user_event_id="revocation-1", now=210)
    # Duplicate lookup uses independently valid reusable current authority.
    unrelated = grant(one_use=False)
    store.create(unrelated)
    unrelated_history = claim(store, call_id="unrelated-history")
    assert unrelated_history.allowed
    decision = authorize(CALL, permission=parent, now=consumed_at)
    assert (decision.allowed, decision.reason, decision.next_grant) == (False, "expired", parent)

    with sqlite3.connect(store.db_path) as db:
        db.execute("PRAGMA foreign_keys = ON")
        payload = json.loads(db.execute("SELECT payload FROM plaino_grant_receipts "
                                        "WHERE attempt_id = 'historical-attempt'").fetchone()[0])
        assert (payload["one_use"], payload["consumed_at"], payload["revoked_at"]) == (True, 110, None)
        payload["consumed_at"] = consumed_at
        db.execute("INSERT INTO plaino_grant_receipts VALUES (?, ?, ?, ?, ?, ?)",
                   ("attempt-1", "call-1", parent.grant_id, 2, consumed_at, json.dumps(payload)))
        assert db.execute("SELECT revision, typeof(claimed_at), claimed_at "
                          "FROM plaino_grant_receipts WHERE call_id = 'call-1'"
                          ).fetchone() == (2, "real", consumed_at)
        assert db.execute("PRAGMA foreign_keys").fetchone() == (1,)
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
        for statement in ("UPDATE plaino_grant_receipts SET claimed_at = 111",
                          "DELETE FROM plaino_grant_receipts"):
            with pytest.raises(sqlite3.IntegrityError, match="immutable"):
                db.execute(statement)
    before = database_records(store.db_path)
    for _ in range(2):
        reopened = GrantStore(store.db_path)
        assert database_records(store.db_path) == before
        assert reopened.get(parent.grant_id).grant == replace(parent, consumed_at=110, revoked_at=210)
        assert reopened.get_receipt("historical-attempt", "historical-call") == historical.receipt
        assert reopened.get("grant-1").grant == unrelated
        assert reopened.get_receipt("attempt-1", "unrelated-history") == unrelated_history.receipt
        with pytest.raises(GrantConflict, match="stale"):
            claim(reopened, expected_revision=1)
        for now, reason in ((99, "not_yet_valid"), (200, "expired")):
            denied = claim(reopened, expected_revision=2, now=now)
            assert (denied.allowed, denied.reason, denied.receipt) == (False, reason, None)
        denied = reopened.claim("grant-1", replace(CALL, tool_name="other_tool"),
                                expected_revision=2, attempt_id="attempt-1", call_id="call-1", now=110)
        assert (denied.allowed, denied.reason, denied.receipt) == (False, "scope_mismatch", None)
        denied = reopened.claim(parent.grant_id, CALL, expected_revision=3,
                                attempt_id="attempt-1", call_id="call-1", now=110)
        assert (denied.allowed, denied.reason, denied.receipt) == (False, "revoked", None)
        assert database_records(store.db_path) == before
        with pytest.raises(ValueError) as error:
            if operation == "get_receipt":
                reopened.get_receipt("attempt-1", "call-1")
            else:
                claim(reopened, expected_revision=2)
        assert_private_identity_error(error, capsys, caplog)
        assert database_records(store.db_path) == before
        with sqlite3.connect(store.db_path) as db:
            assert db.execute("PRAGMA foreign_key_check").fetchall() == []
    deliberate = claim(reopened, expected_revision=2, call_id="deliberate-call", now=120)
    assert (deliberate.allowed, deliberate.reason, deliberate.revision) == (True, "granted", 3)
    assert GrantStore(store.db_path).get_receipt("attempt-1", "deliberate-call") == deliberate.receipt


@pytest.mark.parametrize("store", ["UTF-8", "UTF-16le", "UTF-16be"], indirect=True)
@pytest.mark.parametrize(("granted_at", "expires_at", "claimed_at"), [
    pytest.param(100, 200, 99.0, id="before-start"),
    pytest.param(100, 200, 201.0, id="after-expiry"),
    pytest.param(100.125, 200.625, 100.0, id="before-positive-fractional-start"),
    pytest.param(100.125, 200.625, 200.75, id="after-positive-fractional-expiry"),
    pytest.param(-200.625, -100.125, -200.75, id="before-negative-fractional-start"),
    pytest.param(-200.625, -100.125, -100.0, id="after-negative-fractional-expiry"),
])
@pytest.mark.parametrize("operation", ["get_receipt", "duplicate-claim"])
def test_outlying_reusable_receipt_time_preserves_evidence_and_denial_order(
    store, capsys, caplog, granted_at, expires_at, claimed_at, operation,
):
    parent = grant(one_use=False, now=granted_at, expires_at=expires_at,
                   grant_id="private_indexed_marker", user_event_id="private_payload_marker")
    store.create(parent)
    historical = store.claim(parent.grant_id, CALL, expected_revision=1,
                             attempt_id="historical-attempt", call_id="historical-call",
                             now=granted_at)
    assert (historical.allowed, historical.receipt.grant) == (True, parent)
    store.revoke(parent.grant_id, expected_revision=2, source="user",
                 user_event_id="revocation-1", now=expires_at + 10)
    store.create(grant(one_use=False))
    unrelated_history = claim(store, call_id="unrelated-history")
    assert unrelated_history.allowed
    with sqlite3.connect(store.db_path) as db:
        db.execute("PRAGMA foreign_keys = ON")
        # Copy a real public admission, changing only its pair and claimed_at.
        snapshot = db.execute("SELECT grant_id, revision, payload FROM plaino_grant_receipts "
                              "WHERE attempt_id = 'historical-attempt'").fetchone()
        payload = json.loads(snapshot[2])
        assert (payload["one_use"], payload["consumed_at"], payload["revoked_at"]) == (False, None, None)
        db.execute("INSERT INTO plaino_grant_receipts VALUES (?, ?, ?, ?, ?, ?)",
                   ("attempt-1", "call-1", snapshot[0], snapshot[1], claimed_at, snapshot[2]))
        assert db.execute("SELECT revision, typeof(claimed_at), claimed_at, payload "
                          "FROM plaino_grant_receipts WHERE call_id = 'call-1'"
                          ).fetchone() == (2, "real", claimed_at, snapshot[2])
        assert db.execute("PRAGMA foreign_keys").fetchone() == (1,)
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
        for statement in ("UPDATE plaino_grant_receipts SET claimed_at = 111",
                          "DELETE FROM plaino_grant_receipts"):
            with pytest.raises(sqlite3.IntegrityError, match="immutable"):
                db.execute(statement)
    before = database_records(store.db_path)
    for caller_error in (None, RuntimeError(parent.grant_id + parent.user_event_id)):
        reopened = GrantStore(store.db_path)
        assert reopened.get(parent.grant_id).grant == replace(parent, revoked_at=expires_at + 10)
        assert reopened.get_receipt("historical-attempt", "historical-call") == historical.receipt
        assert reopened.get_receipt("attempt-1", "unrelated-history") == unrelated_history.receipt
        with pytest.raises(GrantConflict, match="stale"):
            claim(reopened)
        for now, reason in ((99, "not_yet_valid"), (200, "expired")):
            denied = claim(reopened, expected_revision=2, now=now)
            assert (denied.allowed, denied.reason, denied.receipt) == (False, reason, None)
        for call, reason in ((replace(CALL, tool_name="other_tool"), "scope_mismatch"),
                             (replace(CALL, effect=None), "unknown_effect")):
            denied = reopened.claim("grant-1", call, expected_revision=2,
                                    attempt_id="attempt-1", call_id="call-1", now=110)
            assert (denied.allowed, denied.reason, denied.receipt) == (False, reason, None)
        denied = reopened.claim(parent.grant_id, CALL, expected_revision=3,
                                attempt_id="attempt-1", call_id="call-1", now=granted_at)
        assert (denied.allowed, denied.reason, denied.receipt) == (False, "revoked", None)
        assert database_records(store.db_path) == before
        with pytest.raises(ValueError) as error:
            try:
                if caller_error is not None:
                    raise caller_error
            finally:
                if operation == "get_receipt":
                    reopened.get_receipt("attempt-1", "call-1")
                else:
                    claim(reopened, expected_revision=2)
        assert error.value.__context__ is caller_error
        assert error.value.__suppress_context__ is True
        assert_private_identity_error(error, capsys, caplog)
        assert database_records(store.db_path) == before
        assert reopened.get_receipt("new-attempt", "new-call") is None
    deliberate = claim(reopened, expected_revision=2, call_id="deliberate-call", now=120)
    assert (deliberate.allowed, deliberate.reason, deliberate.revision) == (True, "granted", 3)
    assert GrantStore(store.db_path).get_receipt("attempt-1", "deliberate-call") == deliberate.receipt


@pytest.mark.parametrize("store", ["UTF-8", "UTF-16le", "UTF-16be"], indirect=True)
@pytest.mark.parametrize(("granted_at", "timestamp", "expires_at", "claimed_at"), [
    pytest.param(100, 100, 200, 100.0, id="inclusive-start"),
    pytest.param(100.125, 110.125, 200.625, 110.125, id="positive-fractional"),
    pytest.param(-200.625, -110.125, -100.125, -110.125, id="negative-fractional"),
    pytest.param(9007199254740993, 9007199254740993, 9007199254741000,
                 9007199254740992.0, id="positive-start-rounds-down"),
    pytest.param(9007199254740995, 9007199254740995, 9007199254740996,
                 9007199254740996.0, id="positive-rounds-up-to-expiry"),
    pytest.param(-9007199254740995, -9007199254740995, -9007199254740990,
                 -9007199254740996.0, id="negative-start-rounds-down"),
    pytest.param(-9007199254741010, -9007199254740993, -9007199254740992,
                 -9007199254740992.0, id="negative-rounds-up-to-expiry"),
])
def test_valid_reusable_receipt_survives_complete_lifecycle(
    store, granted_at, timestamp, expires_at, claimed_at,
):
    original = grant(one_use=False, now=granted_at, expires_at=expires_at)
    store.create(original)
    admitted = claim(store, now=timestamp)
    assert (admitted.allowed, admitted.reason, admitted.revision) == (True, "granted", 2)
    assert admitted.receipt.grant == original
    assert admitted.receipt.claimed_at == timestamp
    with sqlite3.connect(store.db_path) as db:
        assert db.execute("SELECT typeof(claimed_at), claimed_at FROM plaino_grant_receipts"
                          ).fetchone() == ("real", claimed_at)
        payload = json.loads(db.execute("SELECT payload FROM plaino_grant_receipts").fetchone()[0])
        assert (payload["granted_at"], payload["expires_at"], payload["consumed_at"]) == (
            granted_at, expires_at, None,
        )
        assert type(payload["granted_at"]) is type(granted_at)
    reopened = GrantStore(store.db_path)
    historical = replace(admitted.receipt, claimed_at=claimed_at)
    assert reopened.get_receipt("attempt-1", "call-1") == historical
    later = claim(reopened, expected_revision=2, call_id="later-call", now=timestamp)
    assert (later.allowed, later.revision, later.receipt.grant) == (True, 3, original)
    before = database_records(store.db_path)
    reopened = GrantStore(store.db_path)
    duplicate = claim(reopened, expected_revision=3, now=timestamp)
    assert (duplicate.allowed, duplicate.reason, duplicate.receipt) == (False, "already_claimed", historical)
    expired = claim(reopened, expected_revision=3, call_id="expired-call", now=expires_at)
    assert (expired.allowed, expired.reason, expired.receipt) == (False, "expired", None)
    assert reopened.get_receipt("attempt-1", "call-1") == historical
    assert database_records(store.db_path) == before
    reopened.revoke("grant-1", expected_revision=3, source="user",
                    user_event_id="revocation-1", now=expires_at)
    before = database_records(store.db_path)
    reopened = GrantStore(store.db_path)
    assert reopened.get_receipt("attempt-1", "call-1") == historical
    assert reopened.get("grant-1").grant == replace(original, revoked_at=expires_at)
    assert database_records(store.db_path) == before


@pytest.mark.parametrize("store", ["UTF-8", "UTF-16le", "UTF-16be"], indirect=True)
@pytest.mark.parametrize(("granted_at", "expires_at", "claimed_at"), [
    pytest.param(100, 200, 100.0, id="equal-start"),
    pytest.param(100, 200, 200.0, id="equal-expiry"),
    pytest.param(9007199254740993, 9007199254741000, 9007199254740992.0, id="below-exact-start"),
    pytest.param(9007199254740990, 9007199254740995, 9007199254740996.0, id="above-exact-expiry"),
    pytest.param(-9007199254740995, -9007199254740990, -9007199254740996.0, id="negative-below-start"),
    pytest.param(-9007199254741000, -9007199254740993, -9007199254740992.0, id="negative-above-expiry"),
])
def test_reusable_receipt_rounded_endpoints_retain_precision_ambiguity(
    store, granted_at, expires_at, claimed_at,
):
    original = grant(one_use=False, now=granted_at, expires_at=expires_at)
    store.create(original)
    admitted = claim(store, now=granted_at)
    assert admitted.allowed
    with sqlite3.connect(store.db_path) as db:
        db.execute("PRAGMA foreign_keys = ON")
        db.execute("""INSERT INTO plaino_grant_receipts
                      SELECT attempt_id, 'ambiguous-call', grant_id, revision, ?, payload
                      FROM plaino_grant_receipts WHERE call_id = 'call-1'""", (claimed_at,))
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
    before = database_records(store.db_path)
    reopened = GrantStore(store.db_path)
    expected = replace(admitted.receipt, call_id="ambiguous-call", claimed_at=claimed_at)
    assert reopened.get_receipt("attempt-1", "ambiguous-call") == expected
    duplicate = claim(reopened, expected_revision=2, call_id="ambiguous-call", now=granted_at)
    assert (duplicate.allowed, duplicate.reason, duplicate.receipt) == (False, "already_claimed", expected)
    assert database_records(store.db_path) == before


@pytest.mark.parametrize("store", ["UTF-8", "UTF-16le", "UTF-16be"], indirect=True)
@pytest.mark.parametrize(("granted_at", "consumed_at", "expires_at", "claimed_at"), [
    pytest.param(100, 100, 200, 100.0, id="inclusive-start"),
    pytest.param(100, 199.99999999999997, 200, 199.99999999999997, id="immediately-before-expiry"),
    pytest.param(100.125, 110.125, 200.625, 110.125, id="fractional"),
    # Exact JSON consumption is below expiry even when REAL rounds up to expiry.
    pytest.param(9007199254740990, 9007199254740995, 9007199254740996,
                 9007199254740996.0, id="large-positive-rounds-to-expiry"),
    pytest.param(-9007199254741010, -9007199254740993, -9007199254740992,
                 -9007199254740992.0, id="large-negative-rounds-to-expiry"),
])
def test_valid_original_consumption_window_survives_complete_lifecycle(
    store, granted_at, consumed_at, expires_at, claimed_at,
):
    original = grant(now=granted_at, expires_at=expires_at)
    saved = store.create(original)
    before = database_records(store.db_path)
    denied = claim(store, now=expires_at)
    assert (denied.allowed, denied.reason, denied.revision, denied.receipt) == (False, "expired", 1, None)
    reopened = GrantStore(store.db_path)
    assert reopened.get("grant-1") == saved  # Expired but unconsumed authority remains inspectable.
    assert database_records(store.db_path) == before
    admitted = claim(reopened, now=consumed_at)
    expected = replace(original, consumed_at=consumed_at)
    assert (admitted.allowed, admitted.reason, admitted.revision) == (True, "granted", 2)
    assert admitted.receipt.grant == expected
    assert admitted.receipt.claimed_at == consumed_at
    with sqlite3.connect(store.db_path) as db:
        assert db.execute("SELECT typeof(claimed_at), claimed_at FROM plaino_grant_receipts"
                          ).fetchone() == ("real", claimed_at)
        for table in ("plaino_grants", "plaino_grant_receipts"):
            payload = json.loads(db.execute(f"SELECT payload FROM {table}").fetchone()[0])
            assert payload["consumed_at"] == consumed_at
            assert type(payload["consumed_at"]) is type(consumed_at)
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
    before = database_records(store.db_path)
    reopened = GrantStore(store.db_path)
    assert reopened.get("grant-1").grant == expected
    receipt = reopened.get_receipt("attempt-1", "call-1")
    assert (receipt.attempt_id, receipt.call_id, receipt.grant, receipt.revision, receipt.claimed_at) == (
        "attempt-1", "call-1", expected, 2, claimed_at,
    )
    denied = claim(reopened, expected_revision=2, now=expires_at)
    assert (denied.allowed, denied.reason, denied.receipt) == (False, "already_used", None)
    assert database_records(store.db_path) == before
    revoked = reopened.revoke("grant-1", expected_revision=2, source="user",
                              user_event_id="revocation-1", now=expires_at + 10)
    expected_revoked = replace(expected, revoked_at=expires_at + 10)
    assert (revoked.grant, revoked.revision, revoked.revocation_user_event_id) == (
        expected_revoked, 3, "revocation-1",
    )
    before = database_records(store.db_path)
    reopened = GrantStore(store.db_path)
    assert reopened.get("grant-1") == revoked
    assert reopened.get_receipt("attempt-1", "call-1") == receipt
    denied = claim(reopened, expected_revision=3, now=expires_at + 20)
    assert (denied.allowed, denied.reason, denied.receipt) == (False, "revoked", None)
    assert database_records(store.db_path) == before


@pytest.mark.parametrize("one_use", [True, False])
def test_large_integer_admission_keeps_json_precision_and_sqlite_real_timestamp(store, one_use):
    # This integer rounds down in binary64, as independently observed in SQL.
    timestamp = 9007199254740993
    original = grant(one_use=one_use, now=timestamp - 10, expires_at=timestamp + 20)
    store.create(original)
    admitted = claim(store, now=timestamp)
    assert (admitted.allowed, admitted.revision, admitted.receipt.claimed_at) == (True, 2, timestamp)
    expected_grant = replace(original, consumed_at=timestamp) if one_use else original
    assert admitted.receipt.grant == expected_grant
    with sqlite3.connect(store.db_path) as db:
        assert db.execute("SELECT typeof(claimed_at), claimed_at FROM plaino_grant_receipts"
                          ).fetchone() == ("real", 9007199254740992.0)
        stored_payload = json.loads(db.execute("SELECT payload FROM plaino_grant_receipts").fetchone()[0])
        assert stored_payload["consumed_at"] == (timestamp if one_use else None)
    reopened = GrantStore(store.db_path)
    historical = reopened.get_receipt("attempt-1", "call-1")
    assert (historical.attempt_id, historical.call_id, historical.revision) == ("attempt-1", "call-1", 2)
    assert historical.grant == expected_grant
    assert historical.claimed_at == 9007199254740992.0
    assert historical.claimed_at != timestamp
    if not one_use:
        assert claim(reopened, expected_revision=2, call_id="call-2", now=timestamp + 2).allowed
        duplicate = claim(reopened, expected_revision=3, now=timestamp + 3)
        assert (duplicate.allowed, duplicate.reason, duplicate.receipt) == (False, "already_claimed", historical)
    else:
        assert claim(reopened, expected_revision=2, now=timestamp + 2).reason == "already_used"
    revision = 2 if one_use else 3
    assert not claim(reopened, expected_revision=revision, now=timestamp + 20).allowed
    reopened.revoke("grant-1", expected_revision=revision, source="user",
                    user_event_id="revocation-1", now=timestamp + 21)
    reopened = GrantStore(store.db_path)
    assert reopened.get_receipt("attempt-1", "call-1") == historical
    assert reopened.get("grant-1").grant == replace(expected_grant, revoked_at=timestamp + 21)


@pytest.mark.parametrize("path_type", [str, Path])
@pytest.mark.parametrize("alternate_exists", [False, True])
def test_relative_path_keeps_authority_after_cwd_change(
    tmp_path, monkeypatch, path_type, alternate_exists,
):
    original_dir = tmp_path / "original"
    alternate_dir = tmp_path / "alternate"
    original_dir.mkdir()
    alternate_dir.mkdir()
    original_path = original_dir / "authority.sqlite"
    alternate_path = alternate_dir / "authority.sqlite"
    if alternate_exists:
        alternate = GrantStore(alternate_path)
        alternate.create(grant(user_event_id="alternate-user", one_use=False))
        claim(alternate, now=105)
        with sqlite3.connect(alternate_path) as db:
            alternate_before = list(db.iterdump())

    monkeypatch.chdir(original_dir)
    store = GrantStore(path_type("authority.sqlite"))
    original = grant()
    saved = store.create(original)
    monkeypatch.chdir(alternate_dir)

    assert store.get("grant-1") == saved
    assert store.get_receipt("attempt-1", "call-1") is None
    created = store.create(grant(grant_id="grant-2", user_event_id="user-13"))
    assert created.revision == 1
    admitted = claim(store)
    assert (admitted.allowed, admitted.reason, admitted.revision) == (True, "granted", 2)
    receipt = admitted.receipt
    assert receipt.grant == replace(original, consumed_at=110)
    assert (receipt.revision, receipt.claimed_at) == (2, 110)
    assert store.get_receipt("attempt-1", "call-1") == receipt
    assert store.get("grant-1").revision == 2
    assert claim(store, expected_revision=2).reason == "already_used"
    revoked = store.revoke("grant-1", expected_revision=2, source="user",
                           user_event_id="rev-1", now=120)
    assert revoked.revision == 3
    assert revoked.grant == replace(original, consumed_at=110, revoked_at=120)
    assert revoked.revocation_user_event_id == "rev-1"
    assert store.get_receipt("attempt-1", "call-1") == receipt

    assert store.db_path == str(original_path)
    reopened = GrantStore(store.db_path)
    assert reopened.get("grant-1") == revoked
    assert reopened.get("grant-2") == created
    assert reopened.get_receipt("attempt-1", "call-1") == receipt
    repeated = claim(reopened, expected_revision=3, now=121)
    assert (repeated.allowed, repeated.reason, repeated.revision) == (False, "revoked", 3)
    assert reopened.get("grant-1") == revoked
    with sqlite3.connect(original_path) as db:
        assert db.execute(
            "SELECT grant_id, revision, revocation_user_event_id FROM plaino_grants ORDER BY grant_id"
        ).fetchall() == [("grant-1", 3, "rev-1"), ("grant-2", 1, None)]
        payload = json.loads(db.execute(
            "SELECT payload FROM plaino_grants WHERE grant_id = 'grant-1'"
        ).fetchone()[0])
        assert (payload["user_event_id"], payload["consumed_at"], payload["revoked_at"]) == (
            "user-12", 110, 120,
        )
        rows = db.execute(
            "SELECT attempt_id, call_id, grant_id, revision, claimed_at, payload "
            "FROM plaino_grant_receipts"
        ).fetchall()
        assert len(rows) == 1
        assert rows[0][:5] == ("attempt-1", "call-1", "grant-1", 2, 110)
        receipt_payload = json.loads(rows[0][5])
        assert receipt_payload == {**payload, "revoked_at": None}
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            db.execute("UPDATE plaino_grant_receipts SET claimed_at = 121")
    if alternate_exists:
        with sqlite3.connect(alternate_path) as db:
            assert list(db.iterdump()) == alternate_before
    else:
        assert not alternate_path.exists()


@pytest.mark.parametrize("path", ["", ":memory:"])
def test_nonpersistent_paths_fail_before_path_pinning(path):
    with pytest.raises(ValueError, match="persistent"):
        GrantStore(path)


@pytest.mark.parametrize("path", ["missing/authority.sqlite", "."])
def test_invalid_file_paths_fail_without_fallback(tmp_path, monkeypatch, path):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(sqlite3.OperationalError):
        GrantStore(path)
    assert list(tmp_path.iterdir()) == []


def test_claim_commits_exact_real_permission_transition_and_immutable_receipt(store):
    original = grant()
    assert store.create(original).revision == 1
    result = claim(store)
    assert result.allowed and result.reason == "granted" and result.revision == 2
    assert result.receipt.grant == authorize(CALL, permission=original, now=110).next_grant
    assert result.receipt.grant.consumed_at == 110
    assert result.receipt.attempt_id == "attempt-1" and result.receipt.call_id == "call-1"
    assert store.get("grant-1").grant.consumed_at == 110
    assert store.get_receipt("attempt-1", "call-1") == result.receipt
    with pytest.raises(FrozenInstanceError):
        result.receipt.revision = 4
    with sqlite3.connect(store.db_path) as db:
        assert db.execute("SELECT count(*) FROM plaino_grant_receipts").fetchone() == (1,)
        for statement in ("DELETE FROM plaino_grant_receipts",
                          "UPDATE plaino_grant_receipts SET claimed_at = 120"):
            with pytest.raises(sqlite3.IntegrityError, match="immutable"):
                db.execute(statement)


@pytest.mark.parametrize(("call", "now", "reason"), [
    (PermissionProposal("another-chat", "send_message", "external"), 110, "scope_mismatch"),
    (PermissionProposal("conversation-7", "other_tool", "external"), 110, "scope_mismatch"),
    (PermissionProposal("conversation-7", "send_message", "write"), 110, "scope_mismatch"),
    (PermissionProposal("conversation-7", "send_message", None), 110, "unknown_effect"),
    (CALL, 99, "not_yet_valid"), (CALL, 200, "expired"),
])
def test_claim_rechecks_current_call_and_validity_without_consuming(store, call, now, reason):
    store.create(grant())
    result = store.claim("grant-1", call, expected_revision=1,
                         attempt_id="attempt-1", call_id="call-1", now=now)
    assert not result.allowed and result.reason == reason
    assert store.get("grant-1").revision == 1
    assert store.get("grant-1").grant.consumed_at is None
    assert store.get_receipt("attempt-1", "call-1") is None
    assert claim(store).allowed


def test_revoke_is_durable_preserves_first_event_and_rejects_stale_claim(store):
    store.create(grant())
    revoked = store.revoke("grant-1", expected_revision=1, source="user",
                           user_event_id="user-13", now=111)
    assert revoked.revision == 2
    reopened = GrantStore(store.db_path)
    assert reopened.get("grant-1") == revoked
    assert revoked.grant.revoked_at == 111 and revoked.revocation_user_event_id == "user-13"
    with pytest.raises(GrantConflict, match="stale"):
        claim(reopened)
    assert claim(reopened, expected_revision=2).reason == "revoked"
    repeated = reopened.revoke("grant-1", expected_revision=2, source="user",
                               user_event_id="user-14", now=120)
    assert repeated == revoked


def test_stale_expected_revisions_cannot_overwrite_consumption_or_revoke(store):
    store.create(grant())
    claim(store)
    with pytest.raises(GrantConflict, match="stale"):
        claim(store, attempt_id="attempt-2")
    with pytest.raises(GrantConflict, match="stale"):
        store.revoke("grant-1", expected_revision=1, source="user", user_event_id="rev-1", now=115)
    assert store.get("grant-1").revision == 2
    assert claim(store, expected_revision=2, attempt_id="attempt-2").reason == "already_used"


def test_revoke_after_consumption_does_not_rewrite_receipt(store):
    store.create(grant())
    receipt = claim(store).receipt
    store.revoke("grant-1", expected_revision=2, source="user", user_event_id="rev-1", now=120)
    assert store.get_receipt("attempt-1", "call-1") == receipt
    assert receipt.grant.revoked_at is None
    assert claim(store, expected_revision=3).reason == "revoked"


@pytest.mark.parametrize("one_use", [True, False])
def test_concurrent_connections_admit_only_one_cas_winner(store, one_use):
    store.create(grant(one_use=one_use))
    barrier = Barrier(8)

    def contender(index):
        other = GrantStore(store.db_path)
        barrier.wait(timeout=10)
        try:
            return claim(other, attempt_id=f"attempt-{index}").allowed
        except GrantConflict:
            return False

    with ThreadPoolExecutor(max_workers=8) as workers:
        results = list(workers.map(contender, range(8)))
    assert results.count(True) == 1
    assert store.get("grant-1").revision == 2
    with sqlite3.connect(store.db_path) as db:
        assert db.execute("SELECT count(*) FROM plaino_grant_receipts").fetchone() == (1,)


def test_reusable_grants_fence_repeated_identity_but_allow_distinct_calls(store):
    store.create(grant(one_use=False))
    first = claim(store)
    repeated = claim(store, expected_revision=2)
    assert not repeated.allowed and repeated.reason == "already_claimed"
    assert repeated.receipt == first.receipt
    assert store.get("grant-1").revision == 2
    next_call = claim(store, expected_revision=2, call_id="call-2")
    assert next_call.allowed and next_call.revision == 3
    assert next_call.receipt.grant.consumed_at is None


def test_attempt_call_pair_cannot_be_reused_with_fresh_authority(store):
    store.create(grant())
    first = claim(store)
    store.create(grant(grant_id="grant-2", user_event_id="user-13"))
    result = store.claim("grant-2", CALL, expected_revision=1,
                         attempt_id="attempt-1", call_id="call-1", now=120)
    assert not result.allowed and result.reason == "already_claimed"
    assert result.receipt == first.receipt
    assert store.get("grant-2").grant.consumed_at is None


def test_create_cannot_replay_grant_id_or_originating_user_event(store):
    original = grant()
    store.create(original)
    claim(store)
    for replay in (original, grant(grant_id="grant-2")):
        with pytest.raises(GrantConflict):
            store.create(replay)
    assert store.get("grant-1").grant.consumed_at == 110
    with pytest.raises(KeyError):
        store.get("grant-2")


@pytest.mark.parametrize("source", ["model", "tool", "assistant"])
def test_untrusted_output_is_not_authority(store, source):
    with pytest.raises(ValueError, match="user"):
        grant(source=source)
    store.create(grant())
    with pytest.raises(ValueError, match="user"):
        store.revoke("grant-1", expected_revision=1, source=source, user_event_id="rev-1", now=120)
    with pytest.raises(TypeError):
        store.create({"source": "user", "grant_id": "grant-1"})
    with pytest.raises(TypeError):
        store.claim("grant-1", {"source": "user", "effect": "external"},
                    expected_revision=1, attempt_id="attempt-1", call_id="call-1", now=110)
    assert store.get("grant-1").revision == 1


@pytest.mark.parametrize("changes", [dict(expected_revision=0), dict(expected_revision=True),
                                      dict(attempt_id=""), dict(call_id=" "),
                                      dict(now=float("nan")), dict(now=True)])
def test_invalid_claim_inputs_do_not_spend_authority(store, changes):
    store.create(grant())
    with pytest.raises(ValueError):
        claim(store, **changes)
    assert store.get("grant-1").revision == 1


def test_insertion_failure_rolls_back_consumption(store):
    store.create(grant())
    with sqlite3.connect(store.db_path) as db:
        db.execute("""CREATE TRIGGER reject_receipt BEFORE INSERT ON plaino_grant_receipts
                   BEGIN SELECT RAISE(ABORT, 'injected storage failure'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="injected storage failure"):
        claim(store)
    assert store.get("grant-1").revision == 1
    assert store.get("grant-1").grant.consumed_at is None
    assert store.get_receipt("attempt-1", "call-1") is None


@pytest.mark.parametrize("operation", ["get", "get_receipt", "claim", "revoke"])
@pytest.mark.parametrize("failure", ["missing-column", "locked"])
def test_sqlite_failures_remain_visible_through_grant_read_boundaries(store, operation, failure):
    store.create(grant(one_use=False))
    assert claim(store).allowed
    with sqlite3.connect(store.db_path, isolation_level=None) as db:
        db.execute("PRAGMA foreign_keys = ON")
        if failure == "missing-column":
            table = "plaino_grant_receipts" if operation == "get_receipt" else "plaino_grants"
            db.execute(f"ALTER TABLE {table} RENAME COLUMN payload TO unavailable_payload")
        before = database_records(store.db_path)
        if failure == "locked":
            db.execute("BEGIN EXCLUSIVE")
        message = "no such column: payload" if failure == "missing-column" else "database is locked"
        try:
            with pytest.raises(sqlite3.OperationalError, match=message) as error:
                if operation == "get":
                    store.get("grant-1")
                elif operation == "get_receipt":
                    store.get_receipt("attempt-1", "call-1")
                elif operation == "claim":
                    claim(store, expected_revision=2, call_id="new-call")
                else:
                    store.revoke("grant-1", expected_revision=2, source="user",
                                 user_event_id="revocation-1", now=115)
            assert type(error.value) is sqlite3.OperationalError
        finally:
            db.rollback()
    assert database_records(store.db_path) == before


def run_child(code, *args):
    # Propagate the imported package location, including an explicitly staged
    # prerequisite when testing a dependency that has not merged locally yet.
    import plaino
    env = dict(os.environ, PYTHONPATH=str(Path(plaino.__file__).resolve().parent.parent))
    return subprocess.run([sys.executable, "-c", code, *map(str, args)], env=env,
                          text=True, capture_output=True, timeout=20, check=False)


@pytest.mark.parametrize("store", ["UTF-8", "UTF-16le", "UTF-16be"], indirect=True)
@pytest.mark.parametrize("after_dispatch", [False, True])
def test_process_failure_after_claim_never_restores_authority(store, tmp_path, after_dispatch):
    store.create(grant())
    external = tmp_path / "external-observation.txt"
    child = run_child("""
import os, sys
from pathlib import Path
from plaino.grant_store import GrantStore
from plaino.tool_permissions import PermissionProposal
store = GrantStore(sys.argv[1])
call = PermissionProposal('conversation-7', 'send_message', 'external')
assert store.claim('grant-1', call, expected_revision=1,
                   attempt_id='attempt-1', call_id='call-1', now=110).allowed
if sys.argv[3] == 'True':
    # A deterministic external boundary accepts, then its acknowledgement is lost.
    Path(sys.argv[2]).write_text('one accepted effect', encoding='utf-8')
os._exit(23)
""", store.db_path, external, after_dispatch)
    assert child.returncode == 23, child.stdout + child.stderr
    recovery = run_child("""
import json, sys
from plaino.grant_store import GrantStore
from plaino.tool_permissions import PermissionProposal
store = GrantStore(sys.argv[1])
current = store.get('grant-1')
decision = store.claim('grant-1', PermissionProposal('conversation-7', 'send_message', 'external'),
                       expected_revision=current.revision, attempt_id='retry', call_id='call-1', now=120)
print(json.dumps([decision.allowed, decision.reason, current.grant.consumed_at,
                  store.get_receipt('attempt-1', 'call-1').revision]))
""", store.db_path)
    assert recovery.returncode == 0, recovery.stdout + recovery.stderr
    assert json.loads(recovery.stdout) == [False, "already_used", 110, 2]
    assert external.exists() == after_dispatch
    if after_dispatch:
        assert external.read_text(encoding="utf-8") == "one accepted effect"


def test_claim_and_revocation_serialize_without_restoring_consumption(store):
    store.create(grant())
    barrier = Barrier(2)

    def operation(revoking):
        other = GrantStore(store.db_path)
        barrier.wait(timeout=10)
        try:
            if revoking:
                other.revoke("grant-1", expected_revision=1, source="user",
                             user_event_id="rev-1", now=110)
                return "revoked"
            return "claimed" if claim(other).allowed else "denied"
        except GrantConflict:
            return "stale"

    with ThreadPoolExecutor(max_workers=2) as workers:
        outcomes = list(workers.map(operation, (False, True)))
    assert outcomes.count("stale") == 1
    current = store.get("grant-1")
    assert current.revision == 2
    receipt = store.get_receipt("attempt-1", "call-1")
    if "claimed" in outcomes:
        assert current.grant.consumed_at == 110 and receipt is not None
    else:
        assert "revoked" in outcomes
        assert current.grant.revoked_at == 110 and receipt is None


def test_namespaced_schema_preserves_other_storage_and_rejects_unknown_version(tmp_path):
    path = tmp_path / "shared.sqlite"
    with sqlite3.connect(path) as db:
        db.execute("PRAGMA user_version = 42")
        db.execute("CREATE TABLE unrelated_records (value TEXT)")
        db.execute("INSERT INTO unrelated_records VALUES ('retained')")
    store = GrantStore(path)
    store.create(grant())
    claim(store)
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT * FROM unrelated_records").fetchall() == [("retained",)]
        assert db.execute("PRAGMA user_version").fetchone() == (42,)
        db.execute("UPDATE plaino_grant_schema SET version = 99")
    with pytest.raises(ValueError, match="unsupported grant schema"):
        GrantStore(path)
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT version FROM plaino_grant_schema").fetchone() == (99,)
        assert db.execute("SELECT count(*) FROM plaino_grant_receipts").fetchone() == (1,)


def test_missing_records_and_nonfresh_grants_fail_explicitly(store):
    with pytest.raises(KeyError):
        store.get("missing")
    with pytest.raises(KeyError):
        claim(store)
    assert store.get_receipt("missing", "call-1") is None
    for snapshot in (replace(grant(), consumed_at=110), replace(grant(), revoked_at=110)):
        with pytest.raises(ValueError, match="fresh"):
            store.create(snapshot)
    with pytest.raises(ValueError, match="persistent"):
        GrantStore(":memory:")
