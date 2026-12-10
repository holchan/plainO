from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from threading import Barrier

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
def store(tmp_path):
    return GrantStore(tmp_path / "authority.sqlite")


def claim(store, **changes):
    values = dict(expected_revision=1, attempt_id="attempt-1", call_id="call-1", now=110)
    values.update(changes)
    return store.claim("grant-1", CALL, **values)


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


def run_child(code, *args):
    # Propagate the imported package location, including an explicitly staged
    # prerequisite when testing a dependency that has not merged locally yet.
    import plaino
    env = dict(os.environ, PYTHONPATH=str(Path(plaino.__file__).resolve().parent.parent))
    return subprocess.run([sys.executable, "-c", code, *map(str, args)], env=env,
                          text=True, capture_output=True, timeout=20, check=False)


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
