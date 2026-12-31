"""Read-only CLI locators and deliberate installed CLI reentry."""

from contextlib import closing
from dataclasses import FrozenInstanceError, asdict
import json
import os
import sqlite3
import subprocess
import sys

import pytest

from plaino.cli_binding import read_cli_binding
from test_cli import (
    KEY, adopt_cli_rule, installed_cli, provider, saved_state_snapshot,
    sse_reply, sse_wire, stream_events,
)
from test_string_messages import host as string_host


def rows(path, query, parameters=()):
    with closing(sqlite3.connect(path)) as connection:
        return connection.execute(query, parameters).fetchall()


@pytest.fixture
def journal(tmp_path):
    path = tmp_path / "chat # % é.db"
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.executescript("""
            CREATE TABLE sessions (session_id TEXT COLLATE NOCASE);
            INSERT INTO sessions VALUES ('notes'), ('notes-2'), ('unbound');
            CREATE TABLE plaino_cli_bindings (
                session_id TEXT COLLATE NOCASE, governing_path TEXT, project_scope TEXT);
            INSERT INTO plaino_cli_bindings VALUES
                ('notes', 'offline/../first.db', 'catalogue'), ('notes-2', 'second.db', 'other');
            CREATE TABLE messages (content TEXT);
            INSERT INTO messages VALUES (CAST(x'ff' AS TEXT));
        """)
    return path


@pytest.mark.parametrize("encoding", ["UTF-8", "UTF-16le", "UTF-16be"])
def test_exact_strings_budget_and_immutable_result(tmp_path, encoding):
    path = tmp_path / "encoded.db"
    values = (" notes ", "offline/é/../first.db", "α")
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute(f"PRAGMA encoding='{encoding}'")
        connection.execute("CREATE TABLE sessions (session_id TEXT)")
        connection.execute("INSERT INTO sessions VALUES (?)", values[:1])
        connection.execute("CREATE TABLE plaino_cli_bindings (session_id TEXT, governing_path TEXT, project_scope TEXT)")
        connection.execute("INSERT INTO plaino_cli_bindings VALUES (?, ?, ?)", values)
    budget = sum(len(value.encode("utf-8")) for value in values)
    binding = read_cli_binding(path, values[0], max_metadata_bytes=budget)
    assert tuple(asdict(binding).values()) == values
    with pytest.raises(FrozenInstanceError):
        binding.project_scope = "changed"
    with pytest.raises(ValueError, match="exceeds max_metadata_bytes"):
        read_cli_binding(path, values[0], max_metadata_bytes=budget - 1)


def test_offline_exact_selection_legacy_and_missing_state(journal, tmp_path):
    before = journal.read_bytes()
    binding = read_cli_binding(journal, "notes", max_metadata_bytes=1000)
    assert asdict(binding) == dict(session_id="notes", governing_path="offline/../first.db", project_scope="catalogue")
    assert read_cli_binding(journal, "unbound", max_metadata_bytes=0) is None
    for absent in ("Notes", "note", "missing"):
        with pytest.raises(KeyError):
            read_cli_binding(journal, absent, max_metadata_bytes=1000)
    assert journal.read_bytes() == before
    with closing(sqlite3.connect(journal)) as connection, connection:
        connection.execute("DROP TABLE plaino_cli_bindings")
    assert read_cli_binding(journal, "notes", max_metadata_bytes=0) is None
    with pytest.raises(KeyError):
        read_cli_binding(journal, "absent", max_metadata_bytes=1000)
    missing = tmp_path / "missing.db"
    with pytest.raises(ValueError):
        read_cli_binding(missing, "notes", max_metadata_bytes=1000)
    assert not missing.exists()


@pytest.mark.parametrize("mutation", [
    "UPDATE plaino_cli_bindings SET governing_path=NULL WHERE session_id='notes'",
    "UPDATE plaino_cli_bindings SET project_scope=x'ff' WHERE session_id='notes'",
    "UPDATE plaino_cli_bindings SET governing_path=CAST(x'ff' AS TEXT) WHERE session_id='notes'",
    "UPDATE plaino_cli_bindings SET project_scope='  ' WHERE session_id='notes'",
    "INSERT INTO plaino_cli_bindings SELECT * FROM plaino_cli_bindings WHERE session_id='notes'",
    "INSERT INTO sessions VALUES ('notes')",
    "ALTER TABLE plaino_cli_bindings RENAME COLUMN project_scope TO wrong",
    "DROP TABLE plaino_cli_bindings; CREATE VIEW plaino_cli_bindings AS SELECT 'private-marker'",
])
def test_malformed_metadata_fails_without_payload(journal, mutation):
    with closing(sqlite3.connect(journal)) as connection, connection:
        connection.executescript(mutation)
    before = journal.read_bytes()
    with pytest.raises(ValueError) as caught:
        read_cli_binding(journal, "notes", max_metadata_bytes=1000)
    assert not any(value in str(caught.value) for value in ("offline", "catalogue", "private-marker", "ff"))
    assert journal.read_bytes() == before


@pytest.mark.parametrize("budget", [-1, True, 1.5, "100"])
def test_invalid_budget_does_not_create_state(tmp_path, budget):
    path = tmp_path / "missing.db"
    with pytest.raises(ValueError, match="nonnegative integer"):
        read_cli_binding(path, "notes", max_metadata_bytes=budget)
    assert not path.exists()


@pytest.mark.parametrize("session", ["", " ", b"notes", "\ud800"])
def test_invalid_session_does_not_create_state(tmp_path, session):
    path = tmp_path / "missing.db"
    with pytest.raises(ValueError):
        read_cli_binding(path, session, max_metadata_bytes=1000)
    assert not path.exists()


def test_lookup_uses_one_snapshot_without_a_writer_lock(journal, monkeypatch):
    connect = sqlite3.connect
    with closing(connect(journal)) as writer:
        writer.execute("PRAGMA journal_mode=WAL")

        def connected(*args, **kwargs):
            connection = connect(*args, **kwargs)

            def trace(statement):
                if statement.startswith("SELECT CAST(session_id AS BLOB), typeof(session_id),"):
                    writer.execute("UPDATE plaino_cli_bindings SET governing_path='changed.db' WHERE session_id='notes'")
                    writer.commit()

            connection.set_trace_callback(trace)
            return connection

        monkeypatch.setattr(sqlite3, "connect", connected)
        assert read_cli_binding(journal, "notes", max_metadata_bytes=1000).governing_path == "offline/../first.db"
        assert writer.execute("SELECT governing_path FROM plaino_cli_bindings WHERE session_id='notes'").fetchone() == ("changed.db",)


@pytest.fixture
def terminal(installed_cli, provider):
    destination, target = installed_cli
    bootstrap = (f"import sys,runpy;sys.path.insert(0,{str(target)!r});"
                 "runpy.run_module('plaino.cli',run_name='__main__')")

    def run(state, *options, rules=None, prompt):
        arguments = ["--state", state, "--durable-stream", "--model", "fixture-model",
                     "--base-url", provider[0], "--api-key-env", "CHAT_KEY", *options]
        if rules is not None:
            arguments.extend(["--governing-state", rules, "--project-scope", "catalogue"])
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-W", "error", "-c", bootstrap, *arguments, prompt],
            cwd=destination, env={**os.environ, "CHAT_KEY": KEY}, input="",
            capture_output=True, encoding="utf-8", timeout=15,
        )
        assert KEY not in result.stdout + result.stderr
        print(result.stdout, end="")
        print(result.stderr, end="", file=sys.stderr)
        return result

    return run


@pytest.fixture
def binding_host(installed_cli):
    destination, target = installed_cli
    bootstrap = """
import json, sqlite3, sys
sys.path.insert(0, sys.argv[1])
from dataclasses import asdict
from pathlib import Path
import plaino.cli_binding as adapter
assert Path(adapter.__file__).is_relative_to(Path(sys.argv[1]))
state = sys.argv[2]

class HostID(str):
    def __conform__(self, protocol):
        return self.lower() if protocol is sqlite3.PrepareProtocol else None

    def __str__(self):
        return self.lower()

    def unexpected_hook(self, *args, **kwargs):
        raise AssertionError('lookup consulted a host hook')

    __eq__ = __ne__ = strip = encode = unexpected_hook

def select(session, budget=4096):
    return adapter.read_cli_binding(state, HostID(session), max_metadata_bytes=budget)
"""

    def run(state, program, *args):
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-W", "error", "-c", bootstrap + program, target, state, *args],
            cwd=destination, env={key: value for key, value in os.environ.items()
                                  if key not in ("CHAT_KEY", "OPENAI_API_KEY")},
            capture_output=True, text=True, timeout=15,
        )
        assert (result.returncode, result.stderr) == (0, ""), result.stderr
        return result.stdout

    return run


@pytest.fixture
def lookup(installed_cli):
    destination, target = installed_cli
    script = """
import json, sys
sys.path.insert(0, sys.argv[1])
from dataclasses import asdict
from pathlib import Path
import plaino.cli_binding as adapter
assert Path(adapter.__file__).is_relative_to(Path(sys.argv[1]))
print(json.dumps(asdict(adapter.read_cli_binding(sys.argv[2], sys.argv[3], max_metadata_bytes=4096))))
"""

    def run(state):
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-W", "error", "-c", script, target, state, "notes"],
            cwd=destination, env={key: value for key, value in os.environ.items()
                                  if key not in ("CHAT_KEY", "OPENAI_API_KEY")},
            capture_output=True, text=True, timeout=15,
        )
        assert (result.returncode, result.stderr) == (0, ""), result.stderr
        found = json.loads(result.stdout)
        assert tuple(found.values()) == rows(state, "SELECT * FROM plaino_cli_bindings WHERE session_id='notes'")[0]
        return found

    return run


@pytest.fixture
def case_journal(journal):
    with closing(sqlite3.connect(journal)) as connection, connection:
        connection.executescript("""
            INSERT INTO sessions VALUES ('CI'), ('ci'), ('cI'), ('Solo'), ('Unbound');
            INSERT INTO plaino_cli_bindings VALUES
                ('CI', 'offline/é.db', 'release'), ('ci', 'docs.db', 'docs'),
                ('Solo', 'solo.db', 'build');
        """)
    return journal


def test_installed_host_selects_literal_session(binding_host, case_journal):
    before = case_journal.read_bytes()
    binding_host(case_journal, """
from contextlib import closing
from unittest import TestCase
with closing(sqlite3.connect(':memory:')) as catalogue:
    assert catalogue.execute('SELECT ?', (HostID('CI'),)).fetchone() == ('ci',)
    expected = ('CI', 'offline/é.db', 'release')
    budget = sum(len(value.encode('utf-8')) for value in expected)
    assert tuple(asdict(select('CI', budget)).values()) == expected
    assert select('cI', 0) is None
    with TestCase().assertRaises(KeyError):
        select('Ci')
    with TestCase().assertRaisesRegex(ValueError, 'exceeds max_metadata_bytes'):
        select('CI', budget - 1)
    assert catalogue.execute('SELECT ?', (HostID('CI'),)).fetchone() == ('ci',)
""")
    assert case_journal.read_bytes() == before


def test_installed_lookup_bypasses_host_text_adapters(binding_host, case_journal):
    before = case_journal.read_bytes()
    binding_host(case_journal, """
from contextlib import closing
from unittest import TestCase

class DisplayID(str):
    def __str__(self):
        return self.lower()

sqlite3.register_adapter(str, str.lower)
registry = sqlite3.adapters.copy()
with closing(sqlite3.connect(':memory:')) as catalogue:
    assert catalogue.execute('SELECT ?', ('CI',)).fetchone() == ('ci',)
    expected = adapter.CliBinding('CI', 'offline/é.db', 'release')
    for key in (DisplayID('CI'), HostID('CI'), 'CI'):
        assert adapter.read_cli_binding(state, key, max_metadata_bytes=4096) == expected
    assert select('Solo') == adapter.CliBinding('Solo', 'solo.db', 'build')
    assert select('cI') is None and select('Unbound') is None
    with TestCase().assertRaises(KeyError):
        select('Ci')
    assert sqlite3.adapters == registry
    assert catalogue.execute('SELECT ?', ('CI',)).fetchone() == ('ci',)

sqlite3.register_adapter(str, str.upper)
assert select('ci') == adapter.CliBinding('ci', 'docs.db', 'docs')
""")
    assert case_journal.read_bytes() == before


def test_installed_host_resumes_cli_with_the_bound_rules_file(terminal, lookup, provider, tmp_path):
    state, first, second = (tmp_path / name for name in ("chat.db", "first.db", "second.db"))
    adopt_cli_rule(first, "Use Python 3.13")
    with closing(sqlite3.connect(first)) as source, closing(sqlite3.connect(second)) as target:
        source.backup(target)
    provider[2].append(sse_reply(sse_wire(stream_events("Current rule: 3.13"))))
    initial = terminal(state, "--session-id", "notes", rules=first, prompt="Which Python?")
    assert (initial.returncode, initial.stdout, initial.stderr) == (0, "Current rule: 3.13\n", "")
    for project in (first, second):
        adopt_cli_rule(project, "Use Python 3.14")
    before = saved_state_snapshot(state)
    binding_before = rows(state, "SELECT * FROM plaino_cli_bindings ORDER BY session_id")
    offline = first.with_suffix(".offline")
    first.rename(offline)
    try:
        found = lookup(state)
    finally:
        offline.rename(first)
    assert found == dict(session_id="notes", governing_path=str(first.resolve()), project_scope="catalogue")
    wrong = terminal(state, "--session-id", "notes", rules=second, prompt="Now?")
    assert (wrong.returncode, wrong.stdout, wrong.stderr) == (
        1, "", "plaino: local state operation failed; check the file and its permissions.\n",
    )
    assert saved_state_snapshot(state) == before and len(provider[1]) == 1
    assert rows(state, "SELECT * FROM plaino_cli_bindings ORDER BY session_id") == binding_before
    provider[2].append(sse_reply(sse_wire(stream_events("Current rule: 3.14"))))
    resumed = terminal(state, "--session-id", found["session_id"], "--governing-state", found["governing_path"],
                       "--project-scope", found["project_scope"], prompt="Now?")
    assert (resumed.returncode, resumed.stdout, resumed.stderr) == (0, "Current rule: 3.14\n", "")
    assert len(provider[1]) == 2
    assert [post["path"] for post in provider[1]] == ["/v1/responses"] * 2
    assert [post["body"]["instructions"] for post in provider[1]] == ["Use Python 3.13", "Use Python 3.14"]
    assert provider[1][-1]["body"] == {
        "model": "fixture-model", "stream": True, "instructions": "Use Python 3.14",
        "input": [{"role": role, "content": [{"type": "input_text", "text": text}]}
                  for role, text in (("user", "Which Python?"), ("assistant", "Current rule: 3.13"), ("user", "Now?"))],
    }
    assert rows(state, "SELECT json_extract(request_json, '$.context.binding.authority_revision') FROM turns WHERE session_id='notes' ORDER BY rowid") == [(1,), (2,)]
    assert rows(state, "SELECT COUNT(*) FROM turns WHERE session_id='notes' AND response_json IS NOT NULL") == [(2,)]
    assert rows(state, "SELECT COUNT(*) FROM events WHERE session_id='notes' AND kind='published'") == [(2,)]


def test_installed_binding_survives_rejected_evidence_and_interruption(terminal, lookup, provider, tmp_path):
    state, rules = tmp_path / "chat.db", tmp_path / "first.db"
    adopt_cli_rule(rules, "Use Python 3.13")
    rejected = terminal(state, "--session-id", "notes", "--evidence-root", tmp_path,
                        "--evidence", "missing.txt:0:1", rules=rules, prompt="Which Python?")
    assert rejected.returncode == 1
    assert "selected file evidence rejected" in rejected.stderr and "No work sent" in rejected.stderr
    assert rows(state, "SELECT COUNT(*) FROM turns") == [(0,)] and provider[1] == []
    before = saved_state_snapshot(state)
    found = lookup(state)
    assert saved_state_snapshot(state) == before
    provider[2].append(sse_reply(sse_wire(stream_events("Preview only")[:-1])))
    interrupted = terminal(state, "--session-id", "notes", rules=found["governing_path"], prompt="Which Python?")
    assert interrupted.returncode == 1 and "Preview only" in interrupted.stdout
    original = saved_state_snapshot(state)
    effects = rows(state, "SELECT effect_id, turn_id, call_id, result_json FROM effects WHERE result_json IS NULL ORDER BY rowid")
    assert len(effects) == 2 and all(effect[3] is None for effect in effects)
    assert [effect[2] for effect in effects] == [f"{effects[0][1]}:model:0", f"{effects[0][1]}:publication"]
    assert rows(state, "SELECT COUNT(*) FROM turns") == [(1,)]
    assert lookup(state) == found
    blocked = terminal(state, "--session-id", found["session_id"], rules=found["governing_path"], prompt="Now?")
    assert blocked.returncode == 1 and "retained outcomes require inspection; no work sent" in blocked.stderr
    status = json.loads(blocked.stderr.splitlines()[-1])
    pending, = status["turns"]
    assert pending["turn_id"] == effects[0][1] == effects[1][1]
    assert {effect["effect_id"] for effect in pending["effects"] if effect["status"] == "unknown"} == {effect[0] for effect in effects}
    assert saved_state_snapshot(state) == original
    assert rows(state, "SELECT COUNT(*) FROM messages WHERE session_id='notes'") == [(0,)]
    assert len(provider[1]) == 1 and provider[1][0]["path"] == "/v1/responses"


def peer_snapshot(state):
    with closing(sqlite3.connect(state)) as connection:
        connection.row_factory = sqlite3.Row
        snapshot = {
            table: connection.execute(
                f"SELECT * FROM {table} WHERE session_id='ci' ORDER BY rowid"
            ).fetchall()
            for table in ("turns", "messages", "events")
        }
        snapshot["effects"] = connection.execute(
            "SELECT effect_id, turn_id, call_id, tool_call_json, result_json FROM effects "
            "WHERE turn_id IN (SELECT turn_id FROM turns WHERE session_id='ci') ORDER BY rowid"
        ).fetchall()
        return snapshot


def assert_interrupted_peer(peer, prefix):
    published, pending = peer["turns"]
    assert published["response_json"] is not None and pending["response_json"] is None
    exchange, = peer["messages"]
    assert json.loads(exchange["content"])["messages"] == [
        {"role": "user", "content": "Which Python for docs?"},
        {"role": "assistant", "content": "Docs use Python 3.13."},
    ]
    turn_id = pending["turn_id"]
    model, publication, diagnostic = [effect for effect in peer["effects"] if effect["turn_id"] == turn_id]
    assert model["call_id"] == f"{turn_id}:model:0"
    assert publication["call_id"] == f"{turn_id}:publication"
    assert [effect for effect in peer["effects"] if effect["result_json"] is None] == [model, publication]
    evidence = json.loads(diagnostic["tool_call_json"])["arguments"]
    assert evidence["model_effect_id"] == model["effect_id"]
    assert evidence["observation"]["response_id"] == "resp_docs_pending"
    assert evidence["observation"]["terminal_status"] is None
    assert evidence["observation"]["raw_evidence"] == prefix
    return turn_id, [(effect["effect_id"], effect["call_id"]) for effect in (model, publication)]


def test_installed_host_reopens_exact_session_beside_interrupted_peer(
    installed_cli, terminal, binding_host, provider, tmp_path,
):
    destination, target = installed_cli
    url, posts, replies = provider
    state = tmp_path / "chat.db"
    projects = {"CI": tmp_path / "production.db", "ci": tmp_path / "docs.db"}
    bindings = [(name, str(path.resolve()), "catalogue") for name, path in projects.items()]
    binding_query = "SELECT session_id, governing_path, project_scope FROM plaino_cli_bindings ORDER BY session_id"
    for session, question, answer in (
        ("CI", "Which Python for CI?", "CI uses Python 3.13."),
        ("ci", "Which Python for docs?", "Docs use Python 3.13."),
    ):
        adopt_cli_rule(projects[session], "Use Python 3.13")
        replies.append(sse_reply(sse_wire(stream_events(answer))))
        first = terminal(state, "--session-id", session, rules=projects[session], prompt=question)
        assert (first.returncode, first.stdout, first.stderr) == (0, answer + "\n", "")

    adopt_cli_rule(projects["CI"], "Use Python 3.14")
    prefix = stream_events("Docs preview")[:-1]
    prefix[0]["response"]["id"] = "resp_docs_pending"
    replies.append(sse_reply(sse_wire(prefix)))
    stopped = terminal(state, "--session-id", "ci", rules=projects["ci"], prompt="Build the docs?")
    assert (stopped.returncode, stopped.stdout) == (1, "Docs preview")
    assert "displayed text is partial" in stopped.stderr
    assert [post["body"]["instructions"] for post in posts] == ["Use Python 3.13"] * 3
    assert rows(state, binding_query) == bindings

    peer = peer_snapshot(state)
    turn_id, unknown = assert_interrupted_peer(peer, prefix)

    def reenter(session, prompt):
        locator = json.loads(binding_host(state, """
sqlite3.register_adapter(str, str.lower)
print(json.dumps(asdict(select(sys.argv[3]))))
""", session))
        assert locator == dict(session_id=session, governing_path=str(projects[session].resolve()),
                               project_scope="catalogue")
        return string_host(
            target, destination, "raise SystemExit(cli.main(components=components))",
            "--state", state, "--durable-stream", "--session-id", locator["session_id"],
            "--governing-state", locator["governing_path"], "--project-scope", locator["project_scope"],
            "--base-url", url, "--model", "fixture-model", "--api-key-env", "LOOPBACK_KEY", prompt,
        )

    replies.append(sse_reply(sse_wire(stream_events("CI uses Python 3.14."))))
    resumed = reenter("CI", "Which Python now?")
    print(resumed.stdout, end="")
    assert (resumed.returncode, resumed.stdout, resumed.stderr) == (0, "CI uses Python 3.14.\n", "")
    assert [post["path"] for post in posts] == ["/v1/responses"] * 4
    assert posts[3]["body"] == {
        "model": "fixture-model", "stream": True, "instructions": "Use Python 3.14",
        "input": [
            {"role": "user", "content": "Which Python for CI?"},
            {"role": "assistant", "content": "CI uses Python 3.13."},
            {"role": "user", "content": "Which Python now?"},
        ],
    }
    assert rows(state, "SELECT json_extract(request_json, '$.context.binding.authority_revision'), "
                       "json_extract(request_json, '$.request.instructions'), response_json IS NOT NULL "
                       "FROM turns WHERE session_id='CI' ORDER BY rowid") == [
        (1, "Use Python 3.13", 1), (2, "Use Python 3.14", 1),
    ]
    assert rows(state, "SELECT COUNT(*) FROM events WHERE session_id='CI' AND kind='published'") == [(2,)]
    assert rows(state, binding_query) == bindings
    assert peer_snapshot(state) == peer

    before = saved_state_snapshot(state)
    blocked = reenter("ci", "Retry the docs?")
    print(blocked.stderr, end="", file=sys.stderr)
    assert (blocked.returncode, blocked.stdout) == (1, "")
    assert "retained outcomes require inspection; no work sent" in blocked.stderr
    report = json.loads(blocked.stderr.splitlines()[-1])
    assert report["session_id"] == "ci"
    unresolved, = [turn for turn in report["turns"] if turn["status"] == "needs_reconciliation"]
    assert unresolved["turn_id"] == turn_id
    assert [(effect["effect_id"], effect["call_id"]) for effect in unresolved["effects"]
            if effect["status"] == "unknown"] == unknown
    assert unresolved["effects"][-1]["response_id"] == "resp_docs_pending"
    assert len(posts) == 4
    assert saved_state_snapshot(state) == before
    assert rows(state, binding_query) == bindings
    assert peer_snapshot(state) == peer
