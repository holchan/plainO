from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import FrozenInstanceError, asdict, replace
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from threading import Barrier, Thread

import pytest

from plaino.grant_store import ApprovalHistory, GrantStore
from plaino.tool_permissions import PermissionProposal, grant_permission


def approval(store, *, grant_id="chosen", conversation="review", event="approve-17", one_use=True):
    return store.create(grant_permission(
        PermissionProposal(conversation, "read_file", "read"), source="user",
        user_event_id=event, grant_id=grant_id, now=100, expires_at=200, one_use=one_use,
    ))


def inspect(store, conversation="review", event="approve-17", **limits):
    return store.inspect_approval(conversation, event, **dict(
        {"max_receipts": 10, "max_bytes": 100_000}, **limits))


def records(path):
    with closing(sqlite3.connect(path)) as db:
        db.text_factory = bytes
        return tuple(db.execute(query).fetchall() for query in (
            "SELECT * FROM sqlite_schema ORDER BY name", "SELECT * FROM plaino_grants",
            "SELECT * FROM plaino_grant_receipts"))


@pytest.mark.parametrize("encoding", ["UTF-8", "UTF-16le", "UTF-16be"])
@pytest.mark.parametrize("one_use", [True, False])
@pytest.mark.parametrize("read_only", [True, False])
def test_complete_approval_history_bounds_and_original_snapshots(tmp_path, encoding, one_use, read_only):
    path = tmp_path / "grants.sqlite"
    with closing(sqlite3.connect(path)) as db:
        db.execute(f"PRAGMA encoding = '{encoding}'")
        db.execute("CREATE TABLE encoding_fixture (value TEXT)")
    writer = GrantStore(path)
    initial = approval(writer, event="approve-17-\U0001f680-e\u0301", one_use=one_use)
    event = initial.grant.user_event_id
    reader = GrantStore(path, read_only=read_only)
    assert inspect(reader, event=event, max_receipts=0) == ApprovalHistory(initial, ())
    assert inspect(reader, event="missing", max_receipts=0, max_bytes=0) is None
    receipts = []
    for index in range(1 if one_use else 3):
        result = writer.claim("chosen", initial.grant.proposal, expected_revision=index + 1,
                              attempt_id=f"z-{3-index}", call_id=f"read-{index}", now=110 + index)
        assert result.allowed
        receipts.append(result.receipt)
    revoked = writer.revoke("chosen", expected_revision=len(receipts) + 1, source="user",
                            user_event_id="revoke-17", now=120)
    assert writer.revoke("chosen", expected_revision=revoked.revision, source="user",
                         user_event_id="later-revoke", now=130) == revoked
    before = records(path)
    observed = inspect(reader, event=event)
    assert observed == ApprovalHistory(revoked, tuple(receipts))
    assert observed.current.revocation_user_event_id == "revoke-17"
    assert all(receipt.grant.revoked_at is None for receipt in observed.receipts)
    assert [receipt.revision for receipt in observed.receipts] == list(range(2, len(receipts) + 2))
    assert inspect(reader, event="revoke-17") is None
    with pytest.raises(FrozenInstanceError):
        observed.current = initial
    size = len(json.dumps(asdict(observed), ensure_ascii=False, allow_nan=False,
                          separators=(",", ":")).encode("utf-8"))
    assert inspect(reader, event=event, max_receipts=len(receipts), max_bytes=size) == observed
    for limits in ({"max_bytes": size - 1}, {"max_receipts": len(receipts) - 1}):
        with pytest.raises(ValueError, match="exceeds") as failure:
            inspect(reader, event=event, **limits)
        with closing(sqlite3.connect(path, timeout=0)) as exclusive:
            exclusive.execute("BEGIN EXCLUSIVE")
            exclusive.rollback()
        assert failure.value is not None
    assert records(path) == before


@pytest.mark.parametrize("one_use", [True, False])
def test_unused_revoked_approval_has_no_admissions(tmp_path, one_use):
    store = GrantStore(tmp_path / "grants.sqlite")
    approval(store, one_use=one_use)
    revoked = store.revoke("chosen", expected_revision=1, source="user", user_event_id="revoke", now=110)
    reader = GrantStore(store.db_path, read_only=True)
    expected = ApprovalHistory(revoked, ())
    size = len(json.dumps(asdict(expected), ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    assert inspect(reader, max_receipts=0, max_bytes=size) == expected
    with pytest.raises(ValueError, match="max_bytes"):
        inspect(reader, max_receipts=0, max_bytes=size - 1)
    assert revoked.revision == 2 and revoked.grant.consumed_at is None


def test_exact_approval_pair_ignores_unreadable_unrelated_rows(tmp_path):
    path = tmp_path / "grants.sqlite"
    GrantStore(path)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("DROP TABLE plaino_grant_receipts")
        db.execute("DROP TABLE plaino_grants")
        db.execute("""CREATE TABLE plaino_grants (
            grant_id TEXT COLLATE NOCASE, conversation_id TEXT COLLATE NOCASE NOT NULL,
            user_event_id TEXT COLLATE NOCASE NOT NULL, revision INTEGER NOT NULL,
            payload TEXT NOT NULL, revocation_user_event_id TEXT,
            UNIQUE (grant_id COLLATE BINARY),
            UNIQUE (conversation_id COLLATE BINARY, user_event_id COLLATE BINARY))""")
        db.execute("""CREATE TABLE plaino_grant_receipts (
            attempt_id TEXT NOT NULL, call_id TEXT NOT NULL, grant_id TEXT COLLATE NOCASE NOT NULL,
            revision INTEGER NOT NULL, claimed_at REAL NOT NULL, payload TEXT NOT NULL,
            PRIMARY KEY (attempt_id, call_id))""")
    store = GrantStore(path)
    originals = [approval(store), approval(store, grant_id="other", conversation="Review"),
                 approval(store, grant_id="CHOSEN", event="Approve-17")]
    for original in originals:
        store.claim(original.grant.grant_id, original.grant.proposal, expected_revision=1,
                    attempt_id=original.grant.grant_id, call_id="read", now=110)
    approval(store, grant_id="broken", event="unrelated")
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("UPDATE plaino_grants SET payload=CAST(X'80' AS TEXT) WHERE grant_id='broken'")
        db.execute("INSERT INTO plaino_grant_receipts VALUES ('bad', 'bad', 'broken', 2, 110, '{')")
    reader = GrantStore(path, read_only=True)
    before = records(path)
    for original in originals:
        found = inspect(reader, original.grant.proposal.conversation_id, original.grant.user_event_id)
        assert found.current == store.get(original.grant.grant_id)
        assert [receipt.attempt_id for receipt in found.receipts] == [original.grant.grant_id]
    assert inspect(reader, "REVIEW") is None
    assert records(path) == before


@pytest.mark.parametrize("changes", [
    {"max_receipts": True}, {"max_receipts": -1}, {"max_receipts": 1.0},
    {"max_bytes": False}, {"max_bytes": -1}, {"max_bytes": "1000"},
    {"conversation": ""}, {"event": "\ud800"},
])
def test_invalid_limits_and_identities_do_not_open_storage(tmp_path, monkeypatch, changes):
    store = GrantStore(tmp_path / "grants.sqlite")

    def unexpected_transaction(**arguments):
        pytest.fail("invalid input opened storage")

    monkeypatch.setattr(store, "_transaction", unexpected_transaction)
    with pytest.raises(ValueError):
        inspect(store, **changes)


@pytest.mark.parametrize("damage", ["terms", "identity", "gap", "duplicate", "one-use",
                                    "missing", "current-revision", "consumption", "revocation",
                                    "current-json", "receipt-json"])
def test_inconsistent_selected_history_rejects_without_repair(tmp_path, damage):
    path = tmp_path / "grants.sqlite"
    store = GrantStore(path)
    initial = approval(store)
    consumed = replace(initial.grant, consumed_at=110)
    current, snapshot, revision = consumed, consumed, 2
    if damage == "terms":
        current = replace(current, expires_at=201)
    elif damage == "identity":
        snapshot = replace(snapshot, user_event_id="different")
    elif damage == "gap":
        revision = 3
    elif damage == "current-revision":
        revision = 1
    elif damage == "consumption":
        current = initial.grant
    elif damage == "revocation":
        snapshot = replace(snapshot, revoked_at=120)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("UPDATE plaino_grants SET payload=?, revision=?",
                   (json.dumps(asdict(current)), revision))
        if damage != "missing":
            db.execute("INSERT INTO plaino_grant_receipts VALUES ('attempt', 'read', 'chosen', ?, 110, ?)",
                       (3 if damage == "gap" else 2, json.dumps(asdict(snapshot))))
        if damage in ("duplicate", "one-use"):
            db.execute("INSERT INTO plaino_grant_receipts VALUES ('extra', 'read', 'chosen', ?, 110, ?)",
                       (2 if damage == "duplicate" else 3, json.dumps(asdict(snapshot))))
            db.execute("UPDATE plaino_grants SET revision=3")
        if damage == "current-json":
            db.execute("UPDATE plaino_grants SET payload=CAST(X'80' AS TEXT)")
        elif damage == "receipt-json":
            db.execute("UPDATE plaino_grants SET revision=3")
            db.execute("INSERT INTO plaino_grant_receipts VALUES ('bad', 'bad', 'chosen', 3, 110, '{')")
    before = records(path)
    reader = GrantStore(path, read_only=True)
    with pytest.raises(ValueError, match="inconsistent grant store record") as failure:
        inspect(reader)
    with closing(sqlite3.connect(path, timeout=0)) as exclusive:
        exclusive.execute("BEGIN EXCLUSIVE")
        exclusive.rollback()
    assert failure.value is not None
    assert records(path) == before


@pytest.mark.parametrize("preclaimed", [False, True])
def test_wal_claim_and_revocation_between_reads_keep_one_snapshot(tmp_path, monkeypatch, preclaimed):
    store = GrantStore(tmp_path / "grants.sqlite")
    initial = approval(store)
    if preclaimed:
        store.claim("chosen", initial.grant.proposal, expected_revision=1,
                    attempt_id="attempt", call_id="read", now=110)
    with closing(sqlite3.connect(store.db_path)) as db:
        assert db.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
    reader = GrantStore(store.db_path, read_only=True)
    expected = inspect(reader)
    selected, committed = Barrier(2), Barrier(2)
    original = GrantStore._stored_grant
    paused = False

    def pause_after_selection(row):
        nonlocal paused
        result = original(row)
        if not paused:
            paused = True
            selected.wait(timeout=10)
            committed.wait(timeout=10)
        return result

    monkeypatch.setattr(GrantStore, "_stored_grant", staticmethod(pause_after_selection))
    with ThreadPoolExecutor(max_workers=1) as workers:
        pending = workers.submit(inspect, reader)
        selected.wait(timeout=10)
        if not preclaimed:
            store.claim("chosen", initial.grant.proposal, expected_revision=1,
                        attempt_id="attempt", call_id="read", now=110)
        store.revoke("chosen", expected_revision=2, source="user", user_event_id="revoke", now=120)
        committed.wait(timeout=10)
        assert pending.result(timeout=10) == expected
    assert inspect(reader).current.revision == 3
    assert len(inspect(reader).receipts) == 1


INSTALLED_PROBE = r'''
from contextlib import closing
from dataclasses import asdict
import hashlib, json, pathlib, sqlite3, sys
sys.path.insert(0, sys.argv[1])
import plaino.grant_store as module
from plaino.file_tools import ScopedFiles
from plaino.grant_store import GrantConflict, GrantStore
from plaino.responses import ResponsesClient
from plaino.session import ToolObservations, TurnRunner
from plaino.store import TurnStore
from plaino.tool_permissions import grant_permission
from plaino.world_tools import GrantSelection, WorldTool, WorldTools
root = pathlib.Path.cwd()
assert pathlib.Path(module.__file__).resolve().is_relative_to(pathlib.Path(sys.argv[1]))
path = root / "grants.sqlite"
if sys.argv[2] == "execute":
    files = ScopedFiles(root)
    arguments = dict(path="version.txt", revision="sha256:" + hashlib.sha256(b"3.14").hexdigest(),
                     start=0, end=4, max_bytes=4)
    def read(**values):
        with (root / "entries.txt").open("a", encoding="utf-8") as audit:
            audit.write("read-17\n")
        return files.read_file(**values)
    parameters = {"type": "object", "required": list(arguments), "additionalProperties": False,
                  "properties": {name: {"type": "string" if isinstance(value, str) else "integer"}
                                 for name, value in arguments.items()}}
    grants = GrantStore(path)
    with TurnStore(root / "turns.sqlite") as turns:
        turns.create_session("review")
        observations = ToolObservations()
        tools = WorldTools(session_id="review", store=turns, grants=grants,
            tools=[WorldTool("read_file", "Read pinned version", parameters, "read", "scoped-v1",
                             lambda **values: None, read)],
            select_grant=lambda call: GrantSelection("chosen", 1),
            observations=observations, clock=lambda: 110)
        grants.create(grant_permission(tools.proposal("read_file", arguments), source="user",
                      user_event_id="approve-17", grant_id="chosen", now=100, expires_at=200))
        result = TurnRunner(ResponsesClient(sys.argv[3], timeout=5), tools, turns,
                            tool_observations=observations).run("review", "Read the pinned version", model="fixture")
        assert result.telemetry["status"] == "completed"
        publication, = turns.messages("review")
        assert json.loads(publication["content"])["messages"] == [
            {"role": "user", "content": "Read the pinned version"},
            {"role": "assistant", "content": "3.14"}]
        assert len(observations.events()) > 0
    grants.revoke("chosen", expected_revision=2, source="user", user_event_id="revoke-17", now=120)
else:
    reader = GrantStore(path, read_only=True)
    history = reader.inspect_approval("review", "approve-17", max_receipts=1, max_bytes=10000)
    current, = [history.current]
    receipt, = history.receipts
    assert (current.revision, current.grant.revoked_at, current.revocation_user_event_id) == (3, 120, "revoke-17")
    assert (receipt.revision, receipt.grant.consumed_at, receipt.grant.revoked_at) == (2, 110, None)
    with closing(sqlite3.connect(path)) as independent:
        assert independent.execute("SELECT revision FROM plaino_grants WHERE conversation_id='review' AND user_event_id='approve-17'").fetchall() == [(3,)]
        admitted, = independent.execute("SELECT attempt_id,call_id,revision,payload FROM plaino_grant_receipts WHERE grant_id='chosen'").fetchall()
        assert independent.execute("SELECT count(*) FROM plaino_grant_receipts WHERE grant_id='chosen' AND call_id='read-17' AND revision=2").fetchone() == (1,)
        assert admitted[:3] == (receipt.attempt_id, "read-17", 2)
        assert json.loads(admitted[3]) == asdict(receipt.grant)
    with TurnStore(root / "turns.sqlite", read_only=True) as turns:
        turn, = turns.recover("review")
        effect, = [item for item in turn["effects"] if item["tool_call"].get("call_id") == "read-17"]
        assert effect["effect_id"] == receipt.attempt_id
    assert reader.inspect_approval("review", "revoke-17", max_receipts=0, max_bytes=0) is None
    try:
        GrantStore(path).claim("chosen", current.grant.proposal, expected_revision=2,
                              attempt_id="stale", call_id="stale", now=130)
    except GrantConflict:
        pass
    else:
        raise AssertionError("stale claim restored access")
    print(f"{current.grant.user_event_id}: revoked at revision {current.revision}; admitted {receipt.call_id} at revision {receipt.revision}")
'''


def test_installed_trace_approval_after_read_and_revocation(tmp_path):
    root = Path(__file__).resolve().parents[1]

    def run(*arguments):
        completed = subprocess.run([str(value) for value in arguments], cwd=tmp_path, capture_output=True,
                                   text=True, encoding="utf-8", timeout=120)
        assert completed.returncode == 0, completed.stdout + completed.stderr
        return completed.stdout

    wheels, target = tmp_path / "wheels", tmp_path / "installed"
    wheels.mkdir()
    run(sys.executable, "-B", "-m", "pip", "wheel", "--no-index", "--no-deps",
        "--no-build-isolation", "--wheel-dir", wheels, root)
    wheel, = wheels.glob("*.whl")
    run(sys.executable, "-B", "-m", "pip", "install", "--no-index", "--no-deps", "--target", target, wheel)
    (tmp_path / "version.txt").write_bytes(b"3.14")
    arguments = dict(path="version.txt", revision="sha256:" + hashlib.sha256(b"3.14").hexdigest(),
                     start=0, end=4, max_bytes=4)
    requests = []

    class Peer(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, payload))
            output = ([{"type": "function_call", "name": "read_file", "call_id": "read-17",
                        "arguments": json.dumps(arguments)}] if len(requests) == 1 else
                      [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "3.14"}]}])
            raw = json.dumps({"id": f"response-{len(requests)}", "status": "completed", "output": output}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *arguments):
            return

    with HTTPServer(("127.0.0.1", 0), Peer) as peer:
        worker = Thread(target=peer.serve_forever)
        worker.start()
        try:
            base = f"http://127.0.0.1:{peer.server_port}/approval/v1"
            run(sys.executable, "-I", "-B", "-S", "-W", "error", "-c", INSTALLED_PROBE, target, "execute", base)
            assert [path for path, payload in requests] == ["/approval/v1/responses"] * 2
            continuation = requests[1][1]
            assert continuation["previous_response_id"] == "response-1"
            output, = continuation["input"]
            assert output["call_id"] == "read-17"
            evidence = json.loads(output["output"])
            assert evidence == {"kind": "evidence", "source": {"path": "version.txt", "revision": arguments["revision"],
                "encoding": "utf-8", "bytes": 4, "characters": 4}, "start": 0, "end": 4, "text": "3.14", "selected_bytes": 4}
            before = records(tmp_path / "grants.sqlite")
            raw = (tmp_path / "grants.sqlite").read_bytes()
            observed = run(sys.executable, "-I", "-B", "-S", "-W", "error", "-c", INSTALLED_PROBE, target, "inspect", base)
            print(observed, end="")
            assert "approve-17: revoked at revision 3; admitted read-17 at revision 2" in observed
            assert len(requests) == 2
            assert (tmp_path / "entries.txt").read_text(encoding="utf-8") == "read-17\n"
            assert (tmp_path / "version.txt").read_bytes() == b"3.14"
            assert records(tmp_path / "grants.sqlite") == before
            assert (tmp_path / "grants.sqlite").read_bytes() == raw
        finally:
            peer.shutdown()
            worker.join(timeout=10)
            assert not worker.is_alive()


LOST_ANSWER_PROBE = r'''
from contextlib import closing
from dataclasses import asdict
import hashlib, json, pathlib, sqlite3, sys
sys.path.insert(0, sys.argv[1])
import plaino.grant_store as module
from plaino.file_tools import ScopedFiles
from plaino.grant_store import GrantStore
from plaino.responses import ResponsesClient, ResponsesTransportError
from plaino.session import ToolObservations, TurnError, TurnRunner
from plaino.store import TurnStore
from plaino.tool_permissions import grant_permission
from plaino.world_tools import GrantSelection, WorldTool, WorldTools
root = pathlib.Path.cwd()
assert pathlib.Path(module.__file__).resolve().is_relative_to(pathlib.Path(sys.argv[1]))
path = root / "grants.sqlite"
if sys.argv[2] == "execute":
    files = ScopedFiles(root)
    arguments = dict(path="version.txt", revision="sha256:" + hashlib.sha256(b"3.14").hexdigest(),
                     start=0, end=4, max_bytes=4)
    def read(**values):
        with (root / "entries.txt").open("a", encoding="utf-8", newline="\n") as audit:
            audit.write("read-ci\n")
        return files.read_file(**values)
    parameters = {"type": "object", "required": list(arguments), "additionalProperties": False,
                  "properties": {name: {"type": "string" if isinstance(value, str) else "integer"}
                                 for name, value in arguments.items()}}
    grants = GrantStore(path)
    with TurnStore(root / "turns.sqlite") as turns:
        turns.create_session("review")
        observations = ToolObservations()
        tools = WorldTools(session_id="review", store=turns, grants=grants,
            tools=[WorldTool("read_file", "Read pinned version", parameters, "read", "scoped-v1",
                             lambda **values: None, read)],
            select_grant=lambda call: GrantSelection("ci", 1),
            observations=observations, clock=lambda: 110)
        for identity in ("CI", "ci"):
            grants.create(grant_permission(tools.proposal("read_file", arguments), source="user",
                          user_event_id="approve-" + identity, grant_id=identity, now=100, expires_at=200))
        runner = TurnRunner(ResponsesClient(sys.argv[3], timeout=5), tools, turns,
                            tool_observations=observations)
        try:
            runner.run("review", "Read the pinned version", model="fixture")
        except TurnError as error:
            assert isinstance(error.__cause__, ResponsesTransportError)
            assert turns.messages("review") == []
        else:
            raise AssertionError("lost continuation was reported as completed")
        assert len(observations.events()) > 0
else:
    sqlite3.register_adapter(str, str.lower)
    reader = GrantStore(path, read_only=True)
    limits = dict(max_receipts=1, max_bytes=10000)
    unused = reader.inspect_approval("review", "approve-CI", **limits)
    used = reader.inspect_approval("review", "approve-ci", **limits)
    assert (unused.current.grant.grant_id, unused.current.grant.user_event_id) == ("CI", "approve-CI")
    assert (unused.current.revision, unused.current.grant.consumed_at, unused.receipts) == (1, None, ())
    assert (used.current.grant.grant_id, used.current.grant.user_event_id) == ("ci", "approve-ci")
    assert (used.current.revision, used.current.grant.consumed_at) == (2, 110)
    receipt, = used.receipts
    assert receipt.grant == used.current.grant and receipt.revision == 2
    with TurnStore(root / "turns.sqlite", read_only=True) as turns:
        turn, = turns.recover("review")
        assert turn["status"] == "needs_reconciliation" and turn["response"] is None
        assert turns.messages("review") == []
        read, = [effect for effect in turn["effects"] if effect["call_id"] == "read-ci"]
        assert read["status"] == "observed" and read["tool_call"]["name"] == "read_file"
        attempt = read["effect_id"]
        unknown, = [effect for effect in turn["effects"] if effect["status"] == "unknown"]
        assert unknown["tool_call"]["type"] == "model_request" and unknown["result"] is None
        continuation = unknown["tool_call"]["arguments"]
        assert continuation["previous_response_id"] == "response-1"
        output, = continuation["input"]
        assert output["call_id"] == "read-ci" and json.loads(output["output"])["text"] == "3.14"
    assert (receipt.attempt_id, receipt.call_id) == (attempt, "read-ci")
    assert reader.get_receipt(attempt, "read-ci") == receipt
    assert reader.get_receipt(attempt, "read-CI") is None
    with closing(sqlite3.connect(path)) as independent:
        assert independent.execute("SELECT ?", ("HOST",)).fetchone() == ("host",)
        assert independent.execute("SELECT grant_id,user_event_id,revision FROM plaino_grants ORDER BY grant_id").fetchall() == [
            ("CI", "approve-CI", 1), ("ci", "approve-ci", 2)]
        row, = independent.execute("SELECT attempt_id,call_id,grant_id,revision,payload FROM plaino_grant_receipts")
        assert row[:4] == (attempt, "read-ci", "ci", 2) and json.loads(row[4]) == asdict(receipt.grant)
    print("approve-CI: unused; approve-ci: read-ci; read-CI: absent; needs_reconciliation")
'''


def test_installed_exact_approval_after_lost_answer_with_host_adapter(tmp_path):
    root = Path(__file__).resolve().parents[1]

    def run(*arguments):
        completed = subprocess.run([str(value) for value in arguments], cwd=tmp_path, capture_output=True,
                                   text=True, encoding="utf-8", timeout=120)
        assert completed.returncode == 0, completed.stdout + completed.stderr
        return completed.stdout

    wheels, target = tmp_path / "wheels", tmp_path / "installed"
    wheels.mkdir()
    run(sys.executable, "-B", "-m", "pip", "wheel", "--no-index", "--no-deps",
        "--no-build-isolation", "--wheel-dir", wheels, root)
    wheel, = wheels.glob("*.whl")
    run(sys.executable, "-B", "-m", "pip", "install", "--no-index", "--no-deps", "--target", target, wheel)
    (tmp_path / "version.txt").write_bytes(b"3.14")
    arguments = dict(path="version.txt", revision="sha256:" + hashlib.sha256(b"3.14").hexdigest(),
                     start=0, end=4, max_bytes=4)
    expected = {"kind": "evidence", "source": {"path": "version.txt", "revision": arguments["revision"],
        "encoding": "utf-8", "bytes": 4, "characters": 4}, "start": 0, "end": 4, "text": "3.14", "selected_bytes": 4}
    requests, correlated = [], []

    class Peer(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, payload))
            if len(requests) == 2:
                output, = payload["input"]
                correlated.append(payload.get("previous_response_id") == "response-1"
                    and output.get("type") == "function_call_output" and output.get("call_id") == "read-ci"
                    and json.loads(output["output"]) == expected)
                self.close_connection = True
                return
            output = [{"type": "function_call", "name": "read_file", "call_id": "read-ci",
                       "arguments": json.dumps(arguments)}]
            raw = json.dumps({"id": "response-1", "status": "completed", "output": output}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *arguments):
            return

    with HTTPServer(("127.0.0.1", 0), Peer) as peer:
        worker = Thread(target=peer.serve_forever)
        worker.start()
        try:
            base = f"http://127.0.0.1:{peer.server_port}/approval/v1"
            command = (sys.executable, "-I", "-B", "-S", "-W", "error", "-c", LOST_ANSWER_PROBE, target)
            run(*command, "execute", base)
            assert [path for path, payload in requests] == ["/approval/v1/responses"] * 2
            assert correlated == [True]
            before = records(tmp_path / "grants.sqlite")
            journals = [tmp_path / name for name in ("grants.sqlite", "turns.sqlite")]
            raw = [path.read_bytes() for path in journals]
            observed = run(*command, "inspect", base)
            print(observed, end="")
            assert "approve-CI: unused; approve-ci: read-ci; read-CI: absent; needs_reconciliation" in observed
            assert len(requests) == 2
            assert (tmp_path / "entries.txt").read_bytes() == b"read-ci\n"
            assert (tmp_path / "version.txt").read_bytes() == b"3.14"
            assert records(tmp_path / "grants.sqlite") == before
            assert [path.read_bytes() for path in journals] == raw
        finally:
            peer.shutdown()
            worker.join(timeout=10)
            assert not worker.is_alive()
