"""Speaker-text discovery in pinned CLI transcript exports."""

from contextlib import closing
from dataclasses import FrozenInstanceError, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import threading

import pytest

from plaino.cancellation import CancellationRequested, CancellationToken
from plaino.transcript import Evidence, Limits, TranscriptError, export_jsonl, find_published_text
from test_cli import KEY, installed_cli, sse_wire, stream_events
from test_transcript import cancelling_file


LIMITS = Limits(max_records=100, max_bytes=1_000_000, max_record_bytes=100_000)
SESSION = "conversation"


def envelope(message_id, role, text):
    return Evidence(f"message:{message_id}", "message", role, message_id, "recorded",
                    {"message_id": message_id, "session_id": SESSION, "content": text})


def receipt(*messages):
    return json.dumps({"schema": "plaino.session.turn/1", "messages": [
        {"role": role, "content": text} for role, text in messages
    ]}, ensure_ascii=False, separators=(",", ":"))


def export(tmp_path, records):
    path = tmp_path / "conversation.jsonl"
    export_jsonl(records, path, limits=LIMITS)
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def search(path, revision, **overrides):
    options = {"limits": LIMITS, "expected_revision": revision,
               "expected_session_id": SESSION, "role": "user", "literal": "Python 3.13",
               "max_hits": 1, "max_receipt_bytes": 100_000}
    options.update(overrides)
    return find_published_text(path, **options)


def test_finds_user_text_inside_receipt_and_pins_parent_and_unicode_offsets(tmp_path):
    text = "\U0001f600 e\u0301\nEarlier: Python 3.13. Was Python 3.13 required?"
    literal = "Was Python 3.13 required?"
    path, revision = export(tmp_path, (
        envelope(1, "assistant", receipt(("assistant", "Python 3.13 appeared first."),
                                         ("user", text), ("assistant", "Answer."))),
        Evidence("event:1", "event", "store", 1, "published",
                 {"text": "Python 3.13 is diagnostic only"}),
    ))
    result = search(path, revision, literal=literal)
    start = text.index(literal)
    assert len(result.hits) == 1
    hit, = result.hits
    assert (hit.revision, hit.session_id, hit.identity, hit.index,
            hit.role, hit.start, hit.end) == (
        revision, SESSION, "message:1", 1, "user", start, start + len(literal))
    assert hit.parent_sha256 == hashlib.sha256(
        json.loads(path.read_text(encoding="utf-8").splitlines()[1])["content"]["content"].encode()
    ).hexdigest()
    with pytest.raises(FrozenInstanceError):
        hit.start = 0
    assert result.truncated is False


def test_hit_budget_truncates_only_on_an_additional_real_match(tmp_path):
    text = "Python 3.13 then Python 3.13"
    path, revision = export(tmp_path, (envelope(1, "assistant", receipt(("user", text))),))
    result = search(path, revision)
    assert [(hit.start, hit.end) for hit in result.hits] == [(0, 11)]
    assert result.truncated is True
    exact = search(path, revision, max_hits=2)
    assert [(hit.start, hit.end) for hit in exact.hits] == [(0, 11), (17, 28)]
    assert exact.truncated is False


@pytest.mark.parametrize("role, literal, hits", [
    ("assistant", "Python 3.13", 1), ("user", "Python 3.13", 1),
    ("user", "metadata-secret", 0), ("assistant", "ordinary answer", 0),
    ("assistant", "plaino.session.turn/1", 0), ("user", "python 3.13", 0),
])
def test_search_uses_only_requested_speaker_text(role, literal, hits, tmp_path):
    path, revision = export(tmp_path, (
        envelope(1, "assistant", receipt(("user", "Python 3.13"),
                                         ("assistant", "Python 3.13"))),
        envelope(2, "assistant", "ordinary answer Python 3.13"),
        Evidence("tool:1", "tool", "assistant", 3, "proposal", {"text": "metadata-secret"}),
    ))
    result = search(path, revision, role=role, literal=literal)
    assert len(result.hits) == hits
    assert not result.truncated
    for hit in result.hits:
        assert hit.index == (1 if role == "assistant" else 0)


def test_validates_full_tail_and_rejects_stale_revision_or_wrong_session(tmp_path):
    path, revision = export(tmp_path, (envelope(1, "assistant", receipt(("user", "Python 3.13"))),))
    with path.open("ab") as stream:
        stream.write(b'{"truncated":')
    with pytest.raises(TranscriptError, match="truncated final record"):
        search(path, revision)
    path, revision = export(tmp_path, (envelope(1, "assistant", receipt(("user", "Python 3.13"))),))
    path.write_bytes(b" " + path.read_bytes())
    with pytest.raises(TranscriptError, match="revision changed"):
        search(path, revision)
    path, revision = export(tmp_path, (
        Evidence("message:1", "message", "assistant", 1, "recorded",
                 {"message_id": 1, "session_id": "other", "content": receipt(("user", "Python 3.13"))}),
    ))
    with pytest.raises(TranscriptError, match="session mismatch"):
        search(path, revision)


def test_rejects_malformed_claimed_receipt_and_oversized_receipt(tmp_path):
    first = envelope(1, "assistant", receipt(("user", "Python 3.13 Python 3.13")))
    malformed = '{"schema":"plaino.session.turn/1","messages":[],"schema":"ordinary"}'
    path, revision = export(tmp_path, (first, envelope(2, "assistant", malformed)))
    with pytest.raises(TranscriptError, match="invalid published conversation receipt"):
        search(path, revision)
    body = receipt(("assistant", "\u00e9" * 40))
    path, revision = export(tmp_path, (first, envelope(2, "assistant", body)))
    assert search(path, revision, max_receipt_bytes=len(body.encode())).truncated
    with pytest.raises(TranscriptError, match="receipt exceeds"):
        search(path, revision, max_receipt_bytes=len(body.encode()) - 1)


def test_bounds_validate_before_open_and_require_positive_non_bool_values(tmp_path):
    with pytest.raises(ValueError, match="max_hits"):
        search(tmp_path / "missing", "0" * 64, max_hits=True)
    with pytest.raises(ValueError, match="max_receipt_bytes"):
        search(tmp_path / "missing", "0" * 64, max_receipt_bytes=0)
    with pytest.raises(ValueError, match="literal"):
        search(tmp_path / "missing", "0" * 64, literal="")
    for invalid in ({"literal": "\ud800"}, {"literal": "\u00e9" * 16, "max_receipt_bytes": 31},
                    {"role": "User"}, {"role": "tool"}, {"expected_session_id": " "},
                    {"expected_revision": "A" * 64}, {"max_hits": 0}, {"max_receipt_bytes": True}):
        with pytest.raises(ValueError):
            search(tmp_path / "missing", "0" * 64, **invalid)


def test_non_overlapping_decoded_matches_in_file_then_logical_order(tmp_path):
    body = receipt(("assistant", "aa"), ("user", "\U0001f600aaaaa"), ("user", " aa"))
    path, revision = export(tmp_path, (
        envelope(8, "assistant", body.replace("a" * 5, r"\u0061" * 5)),
        envelope(2, "assistant", receipt(("user", "aa"))),
    ))
    result = search(path, revision, literal="aa", max_hits=4)
    assert [(hit.identity, hit.index, hit.start, hit.end) for hit in result.hits] == [
        ("message:8", 1, 1, 3), ("message:8", 1, 3, 5),
        ("message:8", 2, 1, 3), ("message:2", 0, 0, 2),
    ]
    assert not result.truncated
    assert search(path, revision, literal=" ").hits[0].index == 2


def test_envelope_mismatch_or_cancellation_never_releases_prefix(tmp_path):
    first = envelope(1, "assistant", receipt(("user", "Python 3.13")))
    second = envelope(2, "assistant", receipt(("user", "another question")))
    for invalid in (replace(second, identity="message:3"), replace(second, order=3),
                    replace(second, content={**second.content, "message_id": True})):
        path, revision = export(tmp_path, (first, invalid))
        with pytest.raises(TranscriptError, match="envelope"):
            search(path, revision)
    token = CancellationToken()
    token.request("stop")
    with pytest.raises(CancellationRequested, match="stop"):
        search(tmp_path / "missing", revision, cancellation=token)


def test_cancellation_after_scanning_hits_closes_file_without_returning(tmp_path, cancelling_file):
    path, revision = export(tmp_path, (envelope(1, "assistant", receipt(("user", "Python 3.13"))),))
    token = CancellationToken()
    handles, lines = cancelling_file(token, on_close=True)
    with pytest.raises(CancellationRequested, match="import handle closed"):
        search(path, revision, cancellation=token)
    assert lines[-1] == b"" and handles[0].closed


@pytest.fixture
def dialogue_provider():
    posts = []
    answers = ["Previously Python 3.13.", "Check the current rule.", "Current: 3.14."]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            posts.append((self.path, self.rfile.read(int(self.headers["Content-Length"]))))
            if len(posts) > len(answers):
                self.send_error(400)
                return
            events = stream_events(answers[len(posts) - 1])
            if len(posts) < 3:
                events[-1]["response"]["metadata"] = {"version": "Python 3.13"}
            body = sse_wire(events)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", posts
        finally:
            server.shutdown()
            thread.join(timeout=5)
            assert not thread.is_alive()


DISCOVER = '''
from dataclasses import asdict
import json
from plaino.transcript import Limits, browse_jsonl, find_published_text

limits = Limits(100, 2000000, 1000000)
path = "old.jsonl"
revision = browse_jsonl(path, limits=limits, page_count=1, max_metadata_bytes=1024).revision
result = find_published_text(path, limits=limits, expected_revision=revision,
                             expected_session_id="old", role="user", literal="Python 3.13",
                             max_hits=1, max_receipt_bytes=1000000)
print(json.dumps(asdict(result)))
'''


ACQUIRE = '''
from dataclasses import asdict
import json
from plaino.context import select
from plaino.evidence_store import EvidenceStore
from plaino.memory_context import select_published_messages
from plaino.transcript import Limits, TranscriptError
from plaino.transcript_memory import import_messages

hit = json.loads(sys.argv[1])
archive = EvidenceStore("originals.sqlite", allowed_scopes=("old",))
def acquire():
    return import_messages(archive, "old.jsonl", limits=Limits(100, 2000000, 1000000),
                           expected_session_id=hit["session_id"], selected_identities=(hit["identity"],),
                           expected_revision=hit["revision"], max_selected_count=1,
                           max_selected_record_bytes=1000000, max_selected_body_bytes=1000000)
'''


def test_installed_export_search_then_governed_quote(tmp_path, installed_cli, dialogue_provider):
    _, target = installed_cli
    base, posts = dialogue_provider
    assert not tmp_path.is_relative_to(Path(__file__).resolve().parents[1])
    bootstrap = f"import runpy, sys; sys.path.insert(0, {str(target)!r})\n"

    def installed(script, *args):
        process = subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-W", "error", "-c", bootstrap + script, *args],
            cwd=tmp_path, env={**os.environ, "CHAT_KEY": KEY}, capture_output=True,
            encoding="utf-8", timeout=30,
        )
        assert process.returncode == 0, process.stdout + process.stderr
        assert not process.stderr
        return process.stdout

    cli = "runpy.run_module('plaino.cli', run_name='__main__')"
    chat = ["--durable-stream", "--model", "fixture", "--api-key-env", "CHAT_KEY"]
    old = [*chat, "--state", "old.sqlite", "--base-url", base + "/old/v1", "--session-id", "old"]
    original = "Was Python 3.13 required?"
    assert installed(cli, *old, "What version was suggested?") == "Previously Python 3.13.\n"
    assert installed(cli, *old, original) == "Check the current rule.\n"
    exported = installed(cli, "--state", "old.sqlite", "--session-id", "old",
                         "--export-transcript", "old.jsonl")
    assert json.loads(exported)["session_id"] == "old"
    path = tmp_path / "old.jsonl"
    raw = path.read_bytes()
    assert original.encode() in raw
    records = [json.loads(line) for line in raw.splitlines()[1:]]
    earlier, later = [row for row in records if row["kind"] == "message"]
    prior = json.loads(earlier["content"]["content"])
    assert prior["messages"][1] == {"role": "assistant", "content": "Previously Python 3.13."}
    assert prior["responses"][0]["metadata"] == {"version": "Python 3.13"}
    assert (later["identity"], later["role"], later["content"]["session_id"]) == ("message:2", "assistant", "old")
    body = later["content"]["content"]
    assert json.loads(body)["messages"][0] == {"role": "user", "content": original}
    digest = hashlib.sha256(body.encode()).hexdigest()
    before = set(tmp_path.iterdir())
    result = json.loads(installed(DISCOVER))
    hit, = result["hits"]
    assert result["truncated"] is False
    assert hit == {"revision": hashlib.sha256(raw).hexdigest(), "session_id": "old",
                   "identity": "message:2", "parent_sha256": digest, "index": 0,
                   "role": "user", "start": 4, "end": 15}
    print(f"{hit['identity']} {hit['role']}[{hit['index']}] {hit['start']}:{hit['end']}")
    assert set(tmp_path.iterdir()) == before and path.read_bytes() == raw
    assert not (tmp_path / "originals.sqlite").exists() and not (tmp_path / "quotes.sqlite").exists()
    assert [route for route, _ in posts] == ["/old/v1/responses"] * 2

    replacement = tmp_path / "replacement.jsonl"
    replacement.write_bytes(b" " + raw)
    replacement.replace(path)
    installed(ACQUIRE + '''
try:
    acquire()
except TranscriptError as error:
    assert "revision changed" in str(error)
else:
    raise AssertionError("acquired a different export revision")
assert archive.records("old", max_records=1, max_archive_bytes=2000000) == ()
''', json.dumps(hit))
    path.write_bytes(raw)
    passage = json.loads(installed(ACQUIRE + '''
from plaino.authority import propose
from plaino.context import Record, Source
from plaino.governing_state import GoverningStore

acquired = acquire()
assert acquired.inserted_count == 1
parent, = acquired.sources
assert parent.revision == hit["parent_sha256"] and parent.role == "assistant"
receipt, = archive.records("old", max_records=1, max_archive_bytes=2000000)
assert receipt.source == parent
speaker, = select_published_messages(receipt, indexes=(hit["index"],), max_messages=1,
                                     max_receipt_bytes=1000000, max_selected_bytes=1024)
assert EvidenceStore("quotes.sqlite", allowed_scopes=("old",)).archive((speaker,)) == 1
selected = select(speaker, start=hit["start"], end=hit["end"])
store = GoverningStore("rules.sqlite")
for revision, text in enumerate(("Use Python 3.13", "Use Python 3.14")):
    rule = Record(Source("project", "python", str(revision), "user"), text)
    decision = Record(Source("project", "approval", str(revision), "user"), "Adopt")
    proposal = propose(store.load("project"), "python", select(rule, start=0, end=len(text)))
    store.record_proposal(str(revision), proposal, original_record=rule)
    store.adopt("project", str(revision), expected_revision=revision, current_record=rule,
                decision=select(decision, start=0, end=5))
print(json.dumps(asdict(selected)))
''', json.dumps(hit)))
    source = {"scope": "old", "key": f"published/1:message:2:{digest}:0",
              "revision": hashlib.sha256(original.encode()).hexdigest(), "role": "user"}
    assert passage == {"source": source, "start": 4, "end": 15, "text": "Python 3.13"}
    assert len(posts) == 2
    question = "What is current?"
    pin = {**passage["source"], "start": passage["start"], "end": passage["end"]}
    answer = installed(cli, *chat, "--base-url", base + "/quote/v1", "--state", "quoted.sqlite",
                       "--session-id", "later", "--governing-state", "rules.sqlite", "--project-scope", "project",
                       "--evidence-archive", "quotes.sqlite", "--evidence-scope", "old",
                       "--archive-evidence", json.dumps(pin), question)
    assert answer == "Current: 3.14.\n"
    print(answer, end="")
    quoted = json.dumps({"kind": "evidence", "source": source, "start": 4, "end": 15,
                         "text": "Python 3.13"}, separators=(",", ":"))
    expected = {"model": "fixture", "instructions": "Use Python 3.14",
                "input": [{"role": "user", "content": [{"type": "input_text", "text": text}]}
                          for text in (quoted, question)], "stream": True}
    assert posts[2:] == [("/quote/v1/responses", json.dumps(expected).encode())]
    with closing(sqlite3.connect(tmp_path / "quoted.sqlite")) as database:
        (request, publication), = database.execute(
            "SELECT request_json, response_json FROM turns WHERE session_id='later'")
        assert database.execute("SELECT count(*) FROM events WHERE kind='published' AND session_id='later'"
                                ).fetchone() == (1,)
        assert database.execute("SELECT role, content FROM messages WHERE session_id='later'").fetchall() == [
            ("assistant", publication)]
    assert json.loads(publication)["messages"] == [
        {"role": "user", "content": question}, {"role": "assistant", "content": "Current: 3.14."}]
    proposal = json.loads(request)
    assert proposal["request"] == expected
    assert proposal["context"]["origins"] == ["governing", "selected", "current_input"]
    assert proposal["context"]["provenance"][1] == {
        "item_index": 1, "kind": "evidence", "source": source, "start": 4, "end": 15,
        "request_path": ["input", 0, "content", 0, "text"], "request_start": 0, "request_end": len(quoted),
    }
