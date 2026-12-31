"""Reviewed journal speakers as evidence, never as current instructions."""

from contextlib import closing
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
from unittest.mock import Mock

import pytest

from plaino.context import Record, Source
from plaino.evidence_store import EvidenceStore, ScopeDeniedError, SourceConflictError
from plaino.governing_state import GoverningStore
from plaino.journal_memory import acquire_journal_messages
from plaino.store import TurnStore
from test_cli import KEY, installed_cli, installed_quote_host, provider, sse_reply, sse_wire, stream_events


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def raw_quotes(path):
    with closing(sqlite3.connect(path)) as database:
        return database.execute(
            "SELECT scope, source_key, revision, role, original_text FROM plaino_evidence_records"
        ).fetchall()


@pytest.fixture
def reviewed(tmp_path):
    publication = {
        "schema": "plaino.session.turn/1",
        "messages": [{"role": "user", "content": "e\u0301"},
                     {"role": "assistant", "content": "\U0001f680"}],
        "responses": [{"output_text": "provider only"}],
    }
    path = tmp_path / "journal.sqlite"
    with TurnStore(path) as writer:
        assert writer._connection.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
        writer.create_session("old")
        writer.create_session("other")
        writer.append_user_message("old", json.dumps(publication))
        writer.append_user_message("other", "interleaved")
        for name, body in (("turn", publication), ("plain", {"output_text": "not a turn"}),
                           ("invalid", {**publication, "messages": [publication["messages"][0], {}]})):
            writer.begin_turn("old", name, {})
            writer.publish_turn(name, body)
    archive = EvidenceStore(tmp_path / "quotes.sqlite", allowed_scopes=("old",))
    with TurnStore(path, read_only=True) as store:
        rows = store.message_page("old", limit=4, max_bytes=4096)["rows"]
        receipt = rows[1]
        size = len(json.dumps(receipt, ensure_ascii=False, separators=(",", ":")).encode())
        options = dict(session_id="old", message_id=3, expected_receipt_sha256=digest(receipt["content"]),
                       indexes=(1, 0), max_page_bytes=size, max_messages=2, max_selected_bytes=7)
        yield store, archive, rows, options


def test_only_the_reviewed_position_is_read_and_one_ordered_batch_is_archived(reviewed):
    store, archive, rows, options = reviewed
    store.message_page = Mock(wraps=store.message_page)
    archive.archive = Mock(wraps=archive.archive)
    prefix = f"published/1:message:3:{digest(rows[1]['content'])}:"
    expected = (
        Record(Source("old", prefix + "1", digest("\U0001f680"), "assistant"), "\U0001f680"),
        Record(Source("old", prefix + "0", digest("e\u0301"), "user"), "e\u0301"),
    )
    pins = acquire_journal_messages(store, archive, **options)
    store.message_page.assert_called_once_with("old", limit=1, max_bytes=options["max_page_bytes"],
                                               after_id=2, upper_id=3)
    archive.archive.assert_called_once_with(expected)
    assert pins == tuple(record.source for record in expected)
    assert acquire_journal_messages(store, archive, **options) == pins
    assert tuple(archive.get(pin) for pin in pins) == expected


def test_invalid_arguments_and_denied_scope_do_not_read(reviewed):
    store, archive, _, options = reviewed
    store.message_page = Mock(wraps=store.message_page)
    for change in (
        {"session_id": " "}, {"session_id": "\ud800"}, {"message_id": True}, {"message_id": 0},
        {"expected_receipt_sha256": "A" * 64}, {"expected_receipt_sha256": "a" * 63},
        {"max_page_bytes": float("inf")}, {"max_selected_bytes": -1}, {"max_messages": 1},
        {"indexes": (0, False)}, {"indexes": (1, 1)}, {"indexes": (-1,)},
    ):
        with pytest.raises(ValueError):
            acquire_journal_messages(store, archive, **(options | change))
    with pytest.raises(TypeError):
        acquire_journal_messages(store, archive, **(options | {"indexes": [0]}))
    with pytest.raises(ScopeDeniedError):
        acquire_journal_messages(store, archive, **(options | {"session_id": "other"}))
    store.message_page.assert_not_called()


@pytest.mark.parametrize("encoding", ["UTF-16le", "UTF-16be"])
def test_utf16_session_aliases_cannot_claim_the_exact_owners_quote(tmp_path, encoding):
    path = tmp_path / "journal.sqlite"
    quotes = tmp_path / "quotes.sqlite"
    owner = "team-\ufffd"
    with closing(sqlite3.connect(path)) as database:
        database.execute(f"PRAGMA encoding='{encoding}'")
        database.execute("CREATE TABLE seed(value)")
    with TurnStore(path) as writer:
        writer.create_session(owner)
        writer.begin_turn(owner, "turn", {})
        writer.publish_turn("turn", {
            "schema": "plaino.session.turn/1",
            "messages": [{"role": "user", "content": "private note"}],
        })
    with closing(sqlite3.connect(path)) as database:
        assert database.execute("PRAGMA encoding").fetchone() == (encoding,)
        assert database.execute("SELECT session_id FROM messages").fetchall() == [(owner,)]
    with TurnStore(path, read_only=True) as reader:
        row, = reader.message_page(owner, limit=1, max_bytes=1024)["rows"]
        parent = digest(row["content"])
        options = dict(message_id=row["id"], expected_receipt_sha256=parent, indexes=(0,),
                       max_page_bytes=1024, max_messages=1, max_selected_bytes=12)
        reader.message_page = Mock(wraps=reader.message_page)
        for alias in ("team-\ufffe", "team-\uffff"):
            archive = EvidenceStore(quotes, allowed_scopes=(alias,))
            with pytest.raises(ValueError, match="session_id"):
                acquire_journal_messages(reader, archive, session_id=alias, **options)
            reader.message_page.assert_not_called()
            assert raw_quotes(quotes) == []
        archive = EvidenceStore(quotes, allowed_scopes=(owner,))
        pin, = acquire_journal_messages(reader, archive, session_id=owner, **options)
    key = f"published/1:message:1:{parent}:0"
    assert pin == Source(owner, key, digest("private note"), "user")
    assert raw_quotes(quotes) == [(owner, key, digest("private note"), "user", "private note")]


def test_nocase_page_cannot_relabel_another_sessions_publication(tmp_path):
    path = tmp_path / "journal.sqlite"
    quotes = tmp_path / "quotes.sqlite"
    with closing(sqlite3.connect(path)) as database:
        database.execute("""CREATE TABLE messages (
            message_id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT COLLATE NOCASE NOT NULL REFERENCES sessions(session_id),
            role TEXT NOT NULL CHECK(role IN ('user','assistant')), content TEXT NOT NULL)""")
    with TurnStore(path) as writer:
        for owner in ("Team", "team"):
            writer.create_session(owner)
            writer.begin_turn(owner, owner, {})
            writer.publish_turn(owner, {
                "schema": "plaino.session.turn/1",
                "messages": [{"role": "user", "content": "note for " + owner}],
            })
    archive = EvidenceStore(quotes, allowed_scopes=("team",))
    with TurnStore(path, read_only=True) as reader:
        first, second = reader.message_page("team", limit=2, max_bytes=1024)["rows"]
        assert [first["id"], second["id"]] == [1, 2]
        options = dict(session_id="team", indexes=(0,), max_page_bytes=1024,
                       max_messages=1, max_selected_bytes=13)
        with pytest.raises(ValueError, match="not found"):
            acquire_journal_messages(reader, archive, message_id=1,
                                     expected_receipt_sha256=digest(first["content"]), **options)
        assert raw_quotes(quotes) == []
        pin, = acquire_journal_messages(reader, archive, message_id=2,
                                        expected_receipt_sha256=digest(second["content"]), **options)
    assert raw_quotes(quotes) == [("team", pin.key, digest("note for team"), "user", "note for team")]


def test_ownership_and_page_share_one_snapshot(reviewed, tmp_path):
    store, archive, _, options = reviewed
    read_page = store.message_page

    def move_then_read(*args, **kwargs):
        with closing(sqlite3.connect(tmp_path / "journal.sqlite")) as writer, writer:
            assert writer.execute(
                "UPDATE messages SET session_id='other' WHERE message_id=3 AND session_id='old'"
            ).rowcount == 1
        return read_page(*args, **kwargs)

    store.message_page = move_then_read
    pins = acquire_journal_messages(store, archive, **options)
    assert [pin.scope for pin in pins] == ["old", "old"]
    store.message_page = read_page
    with pytest.raises(ValueError, match="not found"):
        acquire_journal_messages(store, archive, **options)


def test_gap_wrong_role_nonpublication_and_invalid_tail_are_not_quotes(reviewed, tmp_path):
    store, archive, rows, options = reviewed
    with pytest.raises(ValueError, match="not found"):
        acquire_journal_messages(store, archive, **(options | {"message_id": 2}))
    for row, reason in zip((rows[0], rows[2], rows[3]), ("assistant", "schema|turn/1", "invalid")):
        selection = dict(message_id=row["id"], expected_receipt_sha256=digest(row["content"]),
                         indexes=(0,), max_page_bytes=4096)
        with pytest.raises(ValueError, match=reason):
            acquire_journal_messages(store, archive, **(options | selection))
    assert raw_quotes(tmp_path / "quotes.sqlite") == []


def test_overflow_bad_last_index_and_last_conflict_never_leave_a_prefix(reviewed, tmp_path):
    store, archive, _, options = reviewed
    for change, reason in (({"max_page_bytes": options["max_page_bytes"] - 1}, "max_bytes"),
                           ({"max_selected_bytes": 6}, "max_selected_bytes"),
                           ({"indexes": (1, 2)}, "index out of range")):
        with pytest.raises(ValueError, match=reason):
            acquire_journal_messages(store, archive, **(options | change))
    assert raw_quotes(tmp_path / "quotes.sqlite") == []
    key = f"published/1:message:3:{options['expected_receipt_sha256']}:0"
    conflict = Source("old", key, digest("e\u0301"), "assistant")
    archive.archive((Record(conflict, "e\u0301"),))
    with pytest.raises(SourceConflictError):
        acquire_journal_messages(store, archive, **options)
    assert raw_quotes(tmp_path / "quotes.sqlite") == [("old", key, conflict.revision, "assistant", "e\u0301")]


def test_installed_quote_from_cli_journal(tmp_path, installed_cli, provider):
    _, target = installed_cli
    base_url, posts, replies = provider
    endpoint = base_url.removesuffix("/v1") + "/quote/v1"
    bootstrap = f"import runpy, sys; sys.path.insert(0, {str(target)!r})\n"

    def installed(script, *args):
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-c", bootstrap + script, *args], cwd=tmp_path,
            env={**os.environ, "CHAT_KEY": KEY}, capture_output=True, encoding="utf-8", timeout=30,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert result.stderr == ""
        return result.stdout

    cli = "runpy.run_module('plaino.cli', run_name='__main__')"
    chat = ["--durable-stream", "--state", "chat.sqlite", "--model", "fixture",
            "--base-url", endpoint, "--api-key-env", "CHAT_KEY"]
    prompt = "Use Python 3.13"
    excluded = "Old reply: exclude this cobalt marker."
    replies.append(sse_reply(sse_wire(stream_events(excluded))))
    assert installed(cli, *chat, "--session-id", "old", prompt) == excluded + "\n"
    assert posts[0]["body"] == {
        "model": "fixture", "stream": True, "input": [{"role": "user", "content": prompt}],
    }
    state = tmp_path / "chat.sqlite"
    with closing(sqlite3.connect(state)) as database:
        (original,) = database.execute(
            "SELECT message_id, role, content FROM messages WHERE session_id='old'"
        ).fetchall()
    message_id, role, content = original
    assert (message_id, role) == (1, "assistant")
    assert json.loads(content)["messages"] == [
        {"role": "user", "content": prompt}, {"role": "assistant", "content": excluded},
    ]
    parent = digest(content)
    key = f"published/1:message:1:{parent}:0"
    source = {"scope": "old", "key": key, "revision": digest(prompt), "role": "user"}
    acquired = json.loads(installed('''
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from plaino import journal_memory
from plaino.evidence_store import EvidenceStore
from plaino.store import TurnStore

assert Path(journal_memory.__file__).resolve().is_relative_to(Path(sys.path[0]).resolve())
archive = EvidenceStore("quotes.sqlite", allowed_scopes=("old", "other"))
with TurnStore("chat.sqlite", read_only=True) as journal:
    row, = journal.message_page("old", limit=1, max_bytes=65536)["rows"]
    receipt = row["content"]
    reviewed = sha256(receipt.encode()).hexdigest()
    changed = receipt.replace("cobalt marker", "different marker")
    assert changed != receipt
    options = dict(session_id="old", message_id=row["id"], expected_receipt_sha256=reviewed,
                   indexes=(0,), max_page_bytes=65536, max_messages=1, max_selected_bytes=15)
    for change, reason in (
        ({"expected_receipt_sha256": sha256(changed.encode()).hexdigest()}, "revision mismatch"),
        ({"max_selected_bytes": 14}, "max_selected_bytes"),
        ({"session_id": "other"}, "not found"),
    ):
        try:
            journal_memory.acquire_journal_messages(journal, archive, **(options | change))
        except ValueError as error:
            assert reason in str(error), error
        else:
            raise AssertionError(change)
        for scope in archive.allowed_scopes:
            assert archive.records(scope, max_records=0, max_archive_bytes=0) == ()
    pin, = journal_memory.acquire_journal_messages(journal, archive, **options)
    print(json.dumps([reviewed, asdict(pin)]))
'''))
    assert acquired == [parent, source]
    quotes = tmp_path / "quotes.sqlite"
    assert raw_quotes(quotes) == [("old", key, digest(prompt), "user", prompt)]
    installed('''
from plaino.authority import propose
from plaino.context import Record, Source, select
from plaino.governing_state import GoverningStore

rules = GoverningStore("rules.sqlite")
for revision, text in enumerate(("Use Python 3.13", "Use Python 3.14")):
    rule = Record(Source("project", "python", str(revision), "user"), text)
    approval = Record(Source("project", "approval", str(revision), "user"), "Adopt")
    proposal = propose(rules.load("project"), "python", select(rule, start=0, end=len(text)))
    rules.record_proposal(str(revision), proposal, original_record=rule)
    rules.adopt("project", str(revision), expected_revision=revision, current_record=rule,
                decision=select(approval, start=0, end=5))
''')
    assert len(posts) == 1
    question = "What is the current target?"
    envelope = json.dumps({"kind": "evidence", "source": source, "start": 0, "end": 15,
                           "text": prompt}, separators=(",", ":"))
    expected = {
        "model": "fixture", "stream": True, "instructions": "Use Python 3.14",
        "input": [{"role": "user", "content": [{"type": "input_text", "text": text}]}
                  for text in (envelope, question)],
    }
    answer = "Current target: Python 3.14."

    def checked_reply(handler):
        if posts[-1]["body"] != expected:
            handler.send_error(400, "Unexpected governed request")
            return
        sse_reply(sse_wire(stream_events(answer)))(handler)

    replies.append(checked_reply)
    selection = json.dumps({**acquired[1], "start": 0, "end": 15})
    result = installed(cli, *chat, "--session-id", "new", "--governing-state", "rules.sqlite",
                       "--project-scope", "project", "--evidence-archive", "quotes.sqlite",
                       "--evidence-scope", "old", "--archive-evidence", selection, question)
    assert [post["path"] for post in posts] == ["/quote/v1/responses"] * 2
    assert posts[1]["body"] == expected
    assert result == answer + "\n"
    print(result, end="")

    with closing(sqlite3.connect(state)) as database:
        assert database.execute(
            "SELECT message_id, role, content FROM messages WHERE session_id='old'"
        ).fetchall() == [original]
        (request, publication), = database.execute(
            "SELECT request_json, response_json FROM turns WHERE session_id='new'"
        )
    assert json.loads(request)["request"] == expected
    assert json.loads(publication)["messages"] == [
        {"role": "user", "content": question}, {"role": "assistant", "content": answer},
    ]
    rules = GoverningStore(tmp_path / "rules.sqlite", read_only=True).load("project")
    assert [item.proposal.passage.text for item in rules.history] == [prompt, "Use Python 3.14"]
    assert [item.text for item in rules.instructions] == ["Use Python 3.14"]
    assert raw_quotes(quotes) == [("old", key, digest(prompt), "user", prompt)]
    assert not list(tmp_path.rglob("*.jsonl"))


def governed_question(installed, provider, source, prompt):
    _, posts, replies = provider
    installed('''
from plaino.authority import propose
from plaino.context import Record, Source, select
from plaino.governing_state import GoverningStore

rules = GoverningStore("rules.sqlite")
for revision, text in enumerate(("Use Python 3.13", "Use Python 3.14")):
    rule = Record(Source("project", "python", str(revision), "user"), text)
    approval = Record(Source("project", "approval", str(revision), "user"), "Adopt")
    proposal = propose(rules.load("project"), "python", select(rule, start=0, end=len(text)))
    rules.record_proposal(str(revision), proposal, original_record=rule)
    rules.adopt("project", str(revision), expected_revision=revision, current_record=rule,
                decision=select(approval, start=0, end=5))
''')
    question = "What is the current target?"
    envelope = json.dumps({"kind": "evidence", "source": source, "start": 0, "end": 15,
                           "text": prompt}, separators=(",", ":"))
    expected = {
        "model": "fixture", "stream": True, "instructions": "Use Python 3.14",
        "input": [{"role": "user", "content": [{"type": "input_text", "text": text}]}
                  for text in (envelope, question)],
    }
    answer = "Current target: Python 3.14."

    def checked_reply(handler):
        if posts[-1]["body"] != expected:
            handler.send_error(400, "Unexpected governed request")
            return
        sse_reply(sse_wire(stream_events(answer)))(handler)

    replies.append(checked_reply)
    return question, expected, answer


def acquire_host_quote(tmp_path, installed, encoding, adapter):
    acquired = json.loads(installed('''
from contextlib import closing
from dataclasses import asdict
from hashlib import sha256
import json
import sqlite3
from plaino.evidence_store import EvidenceStore
from plaino.journal_memory import acquire_journal_messages
from plaino.store import TurnStore

encoding, adapter = sys.argv[1:]
path = Path("journal.sqlite")
if adapter == "hex":
    sqlite3.register_adapter(bytes, bytes.hex)
else:
    with closing(sqlite3.connect(path)) as database:
        database.execute(f"PRAGMA encoding='{encoding}'")
        database.execute("""CREATE TABLE messages (
            message_id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT COLLATE NOCASE NOT NULL REFERENCES sessions(session_id),
            role TEXT NOT NULL, content TEXT NOT NULL)""")
with TurnStore(path) as writer:
    for owner, prompt in (("CI", "Use Python 3.13"), ("ci", "Use Python 3.12")):
        writer.create_session(owner)
        writer.begin_turn(owner, owner, {})
        writer.publish_turn(owner, {
            "schema": "plaino.session.turn/1",
            "messages": [{"role": "user", "content": prompt},
                         {"role": "assistant", "content": "excluded reply"}],
        })
before = path.read_bytes()
if adapter == "lower":
    sqlite3.register_adapter(bytes, bytes.lower)
archive = EvidenceStore("quotes.sqlite", allowed_scopes=("CI",))
with TurnStore(path, read_only=True) as journal:
    rows = journal.message_page("CI", limit=2, max_bytes=4096)["rows"]
    assert [row["id"] for row in rows] == ([1, 2] if adapter == "lower" else [1])
    receipt = rows[0]["content"]
    page_bytes = len(json.dumps(rows[0], ensure_ascii=False, separators=(",", ":")).encode())
    options = dict(session_id="CI", message_id=1, indexes=(0,), max_messages=1,
                   max_page_bytes=page_bytes, max_selected_bytes=15,
                   expected_receipt_sha256=sha256(receipt.encode()).hexdigest())
    changed = receipt.replace("excluded reply", "changed reply")
    assert changed != receipt
    failures = [({"max_page_bytes": page_bytes - 1}, "max_bytes"),
                ({"max_messages": 0}, "max_messages"),
                ({"max_selected_bytes": 14}, "max_selected_bytes"),
                ({"expected_receipt_sha256": sha256(changed.encode()).hexdigest()}, "revision mismatch")]
    if adapter == "lower":
        other = sha256(rows[1]["content"].encode()).hexdigest()
        failures.insert(0, ({"message_id": 2, "expected_receipt_sha256": other}, "not found in session"))
    for change, reason in failures:
        try:
            acquire_journal_messages(journal, archive, **(options | change))
        except ValueError as error:
            assert reason in str(error), error
        else:
            raise AssertionError(change)
        with closing(sqlite3.connect("quotes.sqlite")) as database:
            assert database.execute("SELECT COUNT(*) FROM plaino_evidence_records").fetchone() == (0,)
    pin, = acquire_journal_messages(journal, archive, **options)
    assert acquire_journal_messages(journal, archive, **options) == (pin,)
    print(json.dumps(asdict(pin)))
assert path.read_bytes() == before
with closing(sqlite3.connect(":memory:")) as database:
    assert database.execute("SELECT ?", (b"CI",)).fetchone() == (("4349",) if adapter == "hex" else (b"ci",))
''', encoding, adapter))
    with closing(sqlite3.connect(tmp_path / "journal.sqlite")) as database:
        assert database.execute("PRAGMA encoding").fetchone() == (encoding,)
        database.text_factory = bytes
        first, second = database.execute(
            "SELECT message_id, session_id, role, content FROM messages ORDER BY message_id"
        )
    assert first[:3] == (1, b"CI", b"assistant") and second[:3] == (2, b"ci", b"assistant")
    assert json.loads(second[3])["messages"][0]["content"] == "Use Python 3.12"
    body = json.loads(first[3])["messages"][0]
    assert body == {"role": "user", "content": "Use Python 3.13"}
    key = f"published/1:message:1:{hashlib.sha256(first[3]).hexdigest()}:0"
    revision = digest(body["content"])
    assert acquired == {"scope": "CI", "key": key, "revision": revision, "role": "user"}
    assert raw_quotes(tmp_path / "quotes.sqlite") == [("CI", key, revision, "user", body["content"])]
    return acquired


@pytest.mark.parametrize("encoding,adapter", [("UTF-8", "hex"), ("UTF-16le", "lower"), ("UTF-16be", "lower")])
def test_installed_host_keeps_journal_encoding_and_adapter(tmp_path, installed_quote_host, encoding, adapter):
    acquire_host_quote(tmp_path, installed_quote_host, encoding, adapter)


def test_installed_cli_quotes_literal_owner_with_host_bytes_adapter(tmp_path, installed_quote_host, provider):
    installed = installed_quote_host
    base_url, posts, _ = provider
    pin = acquire_host_quote(tmp_path, installed, "UTF-8", "lower")
    question, expected, answer = governed_question(installed, provider, pin, "Use Python 3.13")
    assert posts == []
    cli = "import runpy; runpy.run_module('plaino.cli', run_name='__main__')"
    chat = ["--durable-stream", "--state", "review.sqlite", "--session-id", "review",
            "--base-url", base_url.removesuffix("/v1") + "/journal/v1", "--model", "fixture",
            "--api-key-env", "CHAT_KEY"]
    result = installed(cli, *chat, "--governing-state", "rules.sqlite", "--project-scope", "project",
                       "--evidence-archive", "quotes.sqlite", "--evidence-scope", "CI",
                       "--archive-evidence", json.dumps({**pin, "start": 0, "end": 15}), question)
    assert result == answer + "\n"
    print(result, end="")
    post, = posts
    assert post["path"] == "/journal/v1/responses" and post["body"] == expected
    with closing(sqlite3.connect(tmp_path / "review.sqlite")) as database:
        (turn_id, request, publication), = database.execute(
            "SELECT turn_id, request_json, response_json FROM turns WHERE session_id='review'"
        )
        assert database.execute("SELECT session_id, role, content FROM messages").fetchall() == [
            ("review", "assistant", publication)]
        assert database.execute("SELECT turn_id, payload_json FROM events WHERE kind='published'").fetchall() == [
            (turn_id, publication)]
    proposal = json.loads(request)
    assert proposal["request"] == post["body"]
    assert proposal["context"]["origins"] == ["governing", "selected", "current_input"]
    assert proposal["context"]["provenance"][1] == {
        "item_index": 1, "kind": "evidence", "source": pin, "start": 0, "end": 15,
        "request_path": ["input", 0, "content", 0, "text"], "request_start": 0,
        "request_end": len(expected["input"][0]["content"][0]["text"]),
    }
    assert json.loads(publication)["messages"] == [
        {"role": "user", "content": question}, {"role": "assistant", "content": answer},
    ]
    turn, = json.loads(installed(cli, *chat, "--state-status"))["turns"]
    assert (turn["turn_id"], turn["status"]) == (turn_id, "published")
    assert len(posts) == 1
