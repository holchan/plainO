"""Read-only CLI locators and deliberate installed CLI reentry."""

from contextlib import closing
from dataclasses import FrozenInstanceError, asdict
import json
import os
import sqlite3
import subprocess
import sys

import pytest

from plaino.cli_binding import bind_cli_session, read_cli_binding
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

    def run(state, *options, rules=None, prompt, route=None):
        arguments = ["--state", state, "--durable-stream", "--model", "fixture-model",
                     "--base-url", (provider[0].removesuffix("/v1") + f"/{route}/v1" if route else provider[0]), "--api-key-env", "CHAT_KEY", *options]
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

    def run(state, session="notes"):
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-W", "error", "-c", script, target, state, session],
            cwd=destination, env={key: value for key, value in os.environ.items()
                                  if key not in ("CHAT_KEY", "OPENAI_API_KEY")},
            capture_output=True, text=True, timeout=15,
        )
        assert (result.returncode, result.stderr) == (0, ""), result.stderr
        found = json.loads(result.stdout)
        assert tuple(found.values()) == rows(state, "SELECT * FROM plaino_cli_bindings WHERE session_id=?", (session,))[0]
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


@pytest.mark.parametrize("encoding", ["UTF-16le", "UTF-16be"])
def test_binding_rejects_lossy_utf16_values_without_changing_journal(tmp_path, encoding):
    from plaino.governing_state import GoverningStore
    from plaino.store import TurnStore

    state, rules = tmp_path / "journal.db", tmp_path / "rules.db"
    GoverningStore(rules)
    with closing(sqlite3.connect(state)) as connection, connection:
        connection.execute(f"PRAGMA encoding='{encoding}'")
        connection.execute("CREATE TABLE encoding_anchor (id INTEGER)")
    with TurnStore(state) as store:
        store.create_session("release")
        store.create_session("release\ufffd")
    original = state.read_bytes()
    for scalar in ("\ufffe", "\uffff"):
        target = tmp_path / f"rules-{scalar}.db"
        GoverningStore(target)
        for session, path, scope in (("release" + scalar, rules, "catalogue"),
                                     ("release", target, "catalogue"),
                                     ("release", rules, "catalogue" + scalar)):
            with pytest.raises(ValueError, match="unsupported in UTF-16"):
                bind_cli_session(state, session, governing_path=path, project_scope=scope)
            assert state.read_bytes() == original
            assert rows(state, "SELECT name FROM sqlite_schema WHERE name='plaino_cli_bindings'") == []
            assert read_cli_binding(state, "release", max_metadata_bytes=4096) is None


@pytest.mark.parametrize("encoding", ["UTF-8", "UTF-16le", "UTF-16be"])
def test_binding_roundtrips_preservable_unicode(tmp_path, encoding):
    from plaino.governing_state import GoverningStore
    from plaino.store import TurnStore

    suffix = "\ufffe\uffff" if encoding == "UTF-8" else "\u00e9\U0001f30d"
    session, scope = "release" + suffix, "catalogue" + suffix
    state, rules = tmp_path / "journal.db", tmp_path / f"rules-{suffix}.db"
    GoverningStore(rules)
    with closing(sqlite3.connect(state)) as connection, connection:
        connection.execute(f"PRAGMA encoding='{encoding}'")
        connection.execute("CREATE TABLE encoding_anchor (id INTEGER)")
    with TurnStore(state) as store:
        store.create_session(session)
    binding = bind_cli_session(state, session, governing_path=rules, project_scope=scope)
    expected = (session, str(rules.resolve()), scope)
    assert tuple(asdict(binding).values()) == expected
    assert rows(state, "SELECT * FROM plaino_cli_bindings") == [expected]
    assert read_cli_binding(state, session, max_metadata_bytes=4096) == binding
    assert bind_cli_session(state, session, governing_path=rules, project_scope=scope) == binding
    for table in ("turns", "messages", "effects", "events"):
        assert rows(state, f"SELECT count(*) FROM {table}") == [(0,)]


def test_explicit_empty_binding_is_immutable_and_does_not_create_targets(tmp_path):
    from plaino.governing_state import GoverningStore
    from plaino.store import TurnStore

    state, rules, other = (tmp_path / name for name in ("state.db", "rules.db", "other.db"))
    GoverningStore(rules)
    GoverningStore(other)
    with TurnStore(state) as store:
        store.create_session("CI")
        store.create_session("ci")
    with pytest.raises(sqlite3.OperationalError):
        bind_cli_session(tmp_path / "missing.db", "CI", governing_path=rules, project_scope="catalogue")
    assert not (tmp_path / "missing.db").exists()
    with pytest.raises(sqlite3.OperationalError):
        bind_cli_session(state, "CI", governing_path=tmp_path / "missing-rules.db", project_scope="catalogue")
    assert not (tmp_path / "missing-rules.db").exists()
    with pytest.raises(KeyError):
        bind_cli_session(state, "absent", governing_path=rules, project_scope="catalogue")
    binding = bind_cli_session(state, "CI", governing_path=rules, project_scope="catalogue")
    assert binding == read_cli_binding(state, "CI", max_metadata_bytes=4096)
    assert bind_cli_session(state, "CI", governing_path=rules, project_scope="catalogue") == binding
    assert read_cli_binding(state, "ci", max_metadata_bytes=4096) is None
    for target, scope in ((other, "catalogue"), (rules, "other"), (rules, " ")):
        with pytest.raises(ValueError):
            bind_cli_session(state, "CI", governing_path=target, project_scope=scope)
    assert rows(state, "SELECT session_id, project_scope FROM plaino_cli_bindings") == [("CI", "catalogue")]
    for table in ("turns", "messages", "effects", "events"):
        assert rows(state, f"SELECT count(*) FROM {table}") == [(0,)]

@pytest.fixture
def native_host(installed_cli, provider):
    destination, target = installed_cli
    script = r'''
import os, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from plaino.cli_binding import bind_cli_session
from plaino.chat_completions import ChatCompletionsProvider
from plaino.chat_http import ChatCompletionsHTTPClient
from plaino.composition import compose_host
from plaino.context import Record, Source, select
from plaino.conversation_context import ConversationBinding, prepare_conversation_context
from plaino.governing_state import GoverningStore
from plaino.providers import ProviderCapabilities
from plaino.store import TurnStore
from plaino.session import TurnError
state, rules, base, mode = sys.argv[2:]
with TurnStore(state) as store:
    if mode != "send-existing":
        store.create_session("release")
    binding = bind_cli_session(state, "release", governing_path=rules, project_scope="catalogue")
    assert binding.session_id == "release"
    if mode == "setup":
        raise SystemExit(0)
    governing = GoverningStore(rules, read_only=True)
    authority = governing.load("catalogue")
    record = Record(Source("release", "question", "1", "user"), "Which Python first?")
    prepared = prepare_conversation_context(
        ConversationBinding("catalogue", "release", authority.revision), authority=authority,
        current_input=select(record, start=0, end=len(record.text)), model="fixture-model",
        max_items=32, max_bytes=10000, max_request_bytes=20000)
    client = ChatCompletionsHTTPClient(base, os.environ["CHAT_KEY"], timeout=5)
    adapter = ChatCompletionsProvider(client, capabilities=ProviderCapabilities(
        message_roles={"developer", "user", "assistant"}, instructions=True), instruction_role="developer")
    host = compose_host(adapter, store=store, governing=governing)
    try:
        host.turns.run("release", record.text, model="fixture-model", prepared_context=prepared, authority=authority)
    except TurnError as error:
        if mode != "drop" or error.__cause__ is None:
            raise
    else:
        assert mode != "drop"
'''

    def run(state, rules, route, mode="send"):
        base = provider[0].removesuffix("/v1") + f"/{route}/v1"
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-W", "error", "-c", script,
             target, state, rules, base, mode], cwd=destination,
            env={**os.environ, "CHAT_KEY": KEY}, capture_output=True, encoding="utf-8", timeout=20)
        assert (result.returncode, result.stderr) == (0, ""), result.stderr
    return run


@pytest.mark.parametrize("initial_rule", ["Use Python 3.13.", "Use Python 3.14."])
def test_installed_host_first_governed_cli_handoff(native_host, installed_cli, provider, lookup, tmp_path, initial_rule):
    state, rules = tmp_path / "review.sqlite", tmp_path / "rules.sqlite"
    adopt_cli_rule(rules, initial_rule)
    native_host(state, rules, "setup", "setup")
    assert provider[1] == []
    assert rows(state, "SELECT count(*) FROM turns") == [(0,)]
    first_answer = initial_rule.replace("Use", "Current")
    provider[2].append({"id": "native-1", "model": "fixture-model", "choices": [{"index": 0,
        "finish_reason": "stop", "message": {"role": "assistant", "content": first_answer}}]})
    native_host(state, rules, "first", "send-existing")
    assert provider[1][0]["path"] == "/first/v1/chat/completions"
    assert provider[1][0]["body"]["messages"] == [
        {"role": "developer", "content": initial_rule},
        {"role": "user", "content": [{"type": "text", "text": "Which Python first?"}]}]
    if initial_rule != "Use Python 3.14.":
        adopt_cli_rule(rules, "Use Python 3.14.")
    locator = lookup(state, "release")
    destination, target = installed_cli
    bootstrap = f"import sys,runpy;sys.path.insert(0,{str(target)!r});runpy.run_module('plaino.cli',run_name='__main__')"
    provider[2].append(sse_reply(sse_wire(stream_events("Current Python 3.14."))))
    result = subprocess.run([sys.executable, "-I", "-S", "-B", "-W", "error", "-c", bootstrap,
        "--state", state, "--session-id", "release", "--durable-stream", "--governing-state", locator["governing_path"],
        "--project-scope", locator["project_scope"], "--model", "fixture-model", "--base-url",
        provider[0].removesuffix("/v1") + "/resume/v1", "--api-key-env", "CHAT_KEY",
        "Now under the corrected rule?"], cwd=destination, env={**os.environ, "CHAT_KEY": KEY},
        capture_output=True, encoding="utf-8", timeout=20)
    print(result.stdout, end="")
    assert (result.returncode, result.stdout, result.stderr) == (0, "Current Python 3.14.\n", "")
    assert [post["path"] for post in provider[1]] == ["/first/v1/chat/completions", "/resume/v1/responses"]
    assert provider[1][1]["body"]["instructions"] == "Use Python 3.14."
    assert provider[1][1]["body"] == {
        "model": "fixture-model", "stream": True, "instructions": "Use Python 3.14.",
        "input": [{"role": role, "content": [{"type": "input_text", "text": text}]}
                  for role, text in (("user", "Which Python first?"),
                                     ("assistant", first_answer),
                                     ("user", "Now under the corrected rule?"))],
    }
    contexts = [json.loads(value[0])["context"] for value in rows(
        state, "SELECT request_json FROM turns ORDER BY rowid")]
    expected_revision = 2 if initial_rule == "Use Python 3.13." else 1
    assert [context["provenance"][0]["source"] for context in contexts] == [
        {"scope": "catalogue", "key": "storage", "revision": str(revision), "role": "user"}
        for revision in (1, expected_revision)]
    assert rows(state, "SELECT json_extract(request_json,'$.context.binding.authority_revision') FROM turns ORDER BY rowid") == [(1,), (expected_revision,)]
    assert rows(state, "SELECT count(*) FROM events WHERE kind='published'") == [(2,)]
    assert rows(state, "SELECT count(*) FROM effects WHERE result_json IS NULL") == [(0,)]

def test_installed_bound_host_reply_loss_fences_cli_reentry(native_host, terminal, provider, tmp_path):
    state, rules = tmp_path / "pending.sqlite", tmp_path / "rules.sqlite"
    adopt_cli_rule(rules, "Use Python 3.14.")
    provider[2].append("disconnect")
    native_host(state, rules, "drop", "drop")
    original = saved_state_snapshot(state)
    unknown = rows(state, "SELECT effect_id, turn_id, call_id FROM effects WHERE result_json IS NULL")
    assert len(unknown) == 1
    binding = read_cli_binding(state, "release", max_metadata_bytes=4096)
    assert bind_cli_session(state, "release", governing_path=rules, project_scope="catalogue") == binding
    with pytest.raises(ValueError):
        bind_cli_session(state, "release", governing_path=rules, project_scope="other")
    omitted = terminal(state, "--session-id", "release", prompt="Retry?", route="retry")
    assert omitted.returncode == 1
    blocked = terminal(state, "--session-id", "release", rules=rules, prompt="Retry?", route="retry")
    print(blocked.stderr, end="", file=sys.stderr)
    assert blocked.returncode == 1
    assert "retained outcomes require inspection; no work sent" in blocked.stderr
    assert saved_state_snapshot(state) == original
    assert rows(state, "SELECT effect_id, turn_id, call_id FROM effects WHERE result_json IS NULL") == unknown
    assert rows(state, "SELECT count(*) FROM messages") == [(0,)]
    assert [post["path"] for post in provider[1]] == ["/drop/v1/chat/completions"]
    safe = tmp_path / "safe.sqlite"
    provider[2].append(sse_reply(sse_wire(stream_events("Current Python 3.14."))))
    result = terminal(safe, "--session-id", "independent", rules=rules, prompt="Separate question?", route="safe")
    print(result.stdout, end="")
    assert (result.returncode, result.stdout) == (0, "Current Python 3.14.\n")
    assert saved_state_snapshot(state) == original
    assert rows(state, "SELECT effect_id, turn_id, call_id FROM effects WHERE result_json IS NULL") == unknown
    assert [post["path"] for post in provider[1]] == ["/drop/v1/chat/completions", "/safe/v1/responses"]


def test_binding_rolls_back_failed_insert(tmp_path):
    from plaino.governing_state import GoverningStore
    from plaino.store import TurnStore

    state, rules = tmp_path / "journal.db", tmp_path / "rules.db"
    GoverningStore(rules)
    with TurnStore(state) as store:
        store.create_session("release")
    with closing(sqlite3.connect(state)) as connection, connection:
        connection.executescript("""
            CREATE TABLE plaino_cli_bindings (session_id TEXT PRIMARY KEY, governing_path TEXT NOT NULL, project_scope TEXT NOT NULL);
            CREATE TRIGGER fail_binding BEFORE INSERT ON plaino_cli_bindings BEGIN SELECT RAISE(ABORT, 'interrupted'); END;
        """)
    with pytest.raises(sqlite3.IntegrityError, match="interrupted"):
        bind_cli_session(state, "release", governing_path=rules, project_scope="catalogue")
    assert read_cli_binding(state, "release", max_metadata_bytes=4096) is None
    assert rows(state, "SELECT count(*) FROM turns") == [(0,)]

def test_unbound_proposed_turn_cannot_be_reinterpreted(tmp_path):
    from plaino.governing_state import GoverningStore
    from plaino.store import TurnStore

    state, rules = tmp_path / "journal.db", tmp_path / "rules.db"
    GoverningStore(rules)
    with TurnStore(state) as store:
        store.create_session("release")
        store.begin_turn("release", "turn-1", {"project_scope": "catalogue"})
    before = saved_state_snapshot(state)
    with pytest.raises(ValueError, match="new session"):
        bind_cli_session(state, "release", governing_path=rules, project_scope="catalogue")
    assert read_cli_binding(state, "release", max_metadata_bytes=4096) is None
    assert saved_state_snapshot(state) == before


def test_installed_binding_initialization_is_explicit_and_immutable(installed_cli, provider, tmp_path):
    destination, target = installed_cli
    state, rules, other = (tmp_path / name for name in ("setup.sqlite", "rules.sqlite", "other.sqlite"))
    adopt_cli_rule(rules, "Use Python 3.14.")
    adopt_cli_rule(other, "Use Python 3.14.")
    script = r'''
import sqlite3, sys
sys.path.insert(0, sys.argv[1])
from plaino.cli_binding import bind_cli_session, read_cli_binding
from plaino.store import TurnStore
state, rules, other = sys.argv[2:]
with TurnStore(state) as store:
    for session in ("CI", "ci", "published", "pending"):
        store.create_session(session)
    store.begin_turn("published", "published-turn", {"project_scope": "catalogue"})
    store.publish_turn("published-turn", {"output": "already published"})
    store.begin_turn("pending", "pending-turn", {"project_scope": "catalogue"})
    store.record_attempt("pending-turn", "effect", {"type": "model_request", "call_id": "call", "name": "responses.create", "arguments": {}})

def refused(exception, operation):
    try:
        operation()
    except exception:
        return
    raise AssertionError("operation unexpectedly accepted")

def bind(session, path=rules, scope="catalogue"):
    return bind_cli_session(state, session, governing_path=path, project_scope=scope)

refused(KeyError, lambda: bind("missing"))
refused(sqlite3.OperationalError, lambda: bind("CI", rules + ".missing"))
refused(sqlite3.OperationalError, lambda: bind_cli_session(state + ".missing", "CI", governing_path=rules, project_scope="catalogue"))
refused(ValueError, lambda: bind("published"))
refused(ValueError, lambda: bind("pending"))
class HostID(str):
    def __str__(self):
        return self.lower()
    def __conform__(self, protocol):
        return self.lower()
sqlite3.register_adapter(str, str.lower)
original = bind(HostID("CI"))
assert bind("CI") == original
assert read_cli_binding(state, "CI", max_metadata_bytes=4096) == original
assert read_cli_binding(state, "ci", max_metadata_bytes=4096) is None
refused(ValueError, lambda: bind("CI", other))
refused(ValueError, lambda: bind("CI", rules, "other"))
'''
    result = subprocess.run([sys.executable, "-I", "-S", "-B", "-W", "error", "-c", script,
        target, state, rules, other], cwd=destination, capture_output=True, encoding="utf-8", timeout=20)
    assert (result.returncode, result.stderr) == (0, ""), result.stderr
    assert not (tmp_path / "setup.sqlite.missing").exists()
    assert not (tmp_path / "rules.sqlite.missing").exists()
    assert rows(state, "SELECT session_id, project_scope FROM plaino_cli_bindings") == [("CI", "catalogue")]
    assert rows(state, "SELECT count(*) FROM turns WHERE session_id IN ('CI', 'ci')") == [(0,)]
    assert rows(state, "SELECT count(*) FROM effects WHERE result_json IS NULL") == [(1,)]
    assert rows(state, "SELECT count(*) FROM events WHERE session_id='published' AND kind='published'") == [(1,)]
    assert provider[1] == []
