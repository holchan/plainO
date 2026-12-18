"""Selected live bytes, atomic SQLite originals, and independently captured wire input."""

from contextlib import closing, contextmanager
from dataclasses import FrozenInstanceError, asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import inspect
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import threading
from unittest.mock import patch

import pytest

from plaino.authority import propose
from plaino.cancellation import CancellationRequested, CancellationToken
from plaino.context import Passage, Record, Source, select
from plaino.conversation_context import ConversationBinding
from plaino.evidence_store import EvidenceStore, ScopeDeniedError, SourceConflictError
from plaino.file_memory import FileAcquisitionError, FileSelection, acquire_files
from plaino.file_tools import ScopedFiles
from plaino.governing_state import GoverningStore
from plaino.grant_store import GrantStore
from plaino.memory_context import MemoryContext
from plaino.responses import ResponsesClient
from plaino.retrieval import LexicalIndex, RetrievalLimits, RetrievalQuery
from plaino.search_tools import ScopedSearch
from plaino.streaming_turn import compose_streamed_turn
from plaino.tools import ToolRegistry


RAW = b"\xef\xbb\xbfArchive\r\n\r\nUse Python 3.13\r\n\r\nCafe\xcc\x81 \xf0\x9f\x99\x82\r\n"
TEXT = "\ufeffArchive\r\n\r\nUse Python 3.13\r\n\r\nCafe\u0301 \U0001f642\r\n"
SCOPE = "earlier-files"


def revision(raw):
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def sqlite_rows(database):
    with closing(sqlite3.connect(database)) as db, db:
        return db.execute("""
            SELECT scope, source_key, revision, role, original_text
            FROM plaino_evidence_records ORDER BY scope, source_key, revision
        """).fetchall()


@pytest.mark.parametrize("missing_table", [False, True], ids=["success", "query-failure"])
def test_sqlite_readback_closes_connection_on_every_exit(tmp_path, monkeypatch, missing_table):
    database = tmp_path / "memory.sqlite"
    if not missing_table:
        EvidenceStore(database, allowed_scopes=(SCOPE,))
    connect = sqlite3.connect
    connections = []

    def retain_connection(*args, **kwargs):
        db = connect(*args, **kwargs)
        connections.append(db)
        return db

    monkeypatch.setattr(sqlite3, "connect", retain_connection)
    try:
        if missing_table:
            with pytest.raises(sqlite3.OperationalError, match="no such table"):
                sqlite_rows(database)
        else:
            assert sqlite_rows(database) == []
        db, = connections
        with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
            db.execute("SELECT 1")
    finally:
        for db in connections:
            db.close()


class ObservedFiles(ScopedFiles):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.calls = []

    def inspect_file(self, path):
        self.calls.append(("inspect", path))
        return super().inspect_file(path)

    def read_file(self, path, revision, start, end, max_bytes):
        self.calls.append(("read", path, revision, start, end, max_bytes))
        return super().read_file(path, revision, start, end, max_bytes)


class ObservedArchive(EvidenceStore):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.batches = []

    def archive(self, records):
        self.batches.append(records)
        return super().archive(records)


def accept_current_rule(database):
    governing = GoverningStore(database)
    for number, version in enumerate(("3.13", "3.14")):
        rule = Record(Source("project", "python", str(number), "user"),
                      f"Use Python {version}")
        decision = Record(Source("project", "decision", str(number), "user"), "Accept this rule.")
        proposal = propose(governing.load("project"), "python",
                           select(rule, start=0, end=15))
        governing.record_proposal(str(number), proposal, original_record=rule)
        governing.adopt("project", str(number), expected_revision=number,
                        decision=select(decision, start=0, end=len(decision.text)), current_record=rule)
    return governing.load("project")


@contextmanager
def wire_provider():
    requests = []
    event = {"type": "response.completed", "response": {
        "id": "retained-file-response", "status": "completed", "output": [],
    }}
    body = ("data: " + json.dumps(event) + "\n\n").encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            requests.append((self.path, self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)
        assert not thread.is_alive()


def capture_original(root, database):
    root.mkdir()
    (root / "notes.txt").write_bytes(RAW)
    observed = ScopedSearch(root).search_text("Use Python 3.13", 1, 100, 1)
    assert observed["status"] == "complete"
    match, = observed["results"]
    assert (match["text"], match["start"], match["end"]) == ("Use Python 3.13", 12, 27)
    assert match["source"]["revision"] == revision(RAW)
    selection = FileSelection(match["source"]["path"], match["source"]["revision"])
    files = ObservedFiles(root, max_source_bytes=46, max_read_bytes=46)
    archive = ObservedArchive(database, allowed_scopes=(SCOPE,))
    assert sqlite_rows(database) == []  # Search alone archives nothing.
    pins = acquire_files(files, archive, scope=SCOPE, selections=(selection,),
                         max_files=1, max_archive_bytes=143)
    expected = Source(SCOPE, "notes.txt", revision(RAW), "tool")
    assert pins == (expected,)
    assert files.calls == [("inspect", "notes.txt"), ("read", "notes.txt", revision(RAW), 0, 40, 46)]
    assert archive.batches == [(Record(expected, TEXT),)]
    assert sqlite_rows(database) == [(SCOPE, "notes.txt", revision(RAW), "tool", TEXT)]
    assert len(RAW) == 46 and len(TEXT) == 40
    assert TEXT.encode("utf-8", errors="strict") == RAW
    return expected


def prepare_retained(database, pin):
    owner = MemoryContext(GoverningStore(database), EvidenceStore(database, allowed_scopes=(SCOPE,)))
    assert owner.archive.get(pin) == Record(pin, TEXT)
    assert owner.archive.get(pin).text.encode("utf-8", errors="strict") == RAW
    assert owner.archive.select(pin, start=0, end=40) == Passage(pin, 0, 40, TEXT)
    assert owner.archive.select(pin, start=31, end=40) == Passage(pin, 31, 40, "Cafe\u0301 \U0001f642\r\n")
    limits = RetrievalLimits(1, 143, 10, 1, 100)
    query = RetrievalQuery("Use Python 3.13", (SCOPE,), "pinned", limits, (pin,))
    index = LexicalIndex()
    assert owner.acquire_pinned(query, index).result.passages == ()  # No implicit rebuild.
    index.rebuild(owner.records(query), limits=limits)
    acquired = owner.acquire_pinned(query, index)
    assert acquired.result.passages == (Passage(pin, 12, 27, "Use Python 3.13"),)
    question = Record(Source("chat-2", "question", "draft-1", "user"), "What applies?")
    prepared = owner.prepare(
        ConversationBinding("project", "chat-2", 2),
        current_input=select(question, start=0, end=13), model="fixture-model",
        acquisitions=(acquired,), max_items=4, max_bytes=200,
        max_request_bytes=4000, max_candidates=4,
    )
    provenance, = (p for p in prepared.context.request.provenance if p.kind == "evidence")
    assert (provenance.source, provenance.start, provenance.end) == (pin, 12, 27)
    assert owner.governing.load("project").revision == 2
    return prepared


def assert_wire(requests, pin):
    assert len(requests) == 1
    path, raw = requests[0]
    assert path == "/responses"
    payload = json.loads(raw)
    assert payload["instructions"] == "Use Python 3.14"
    assert payload["model"] == "fixture-model" and payload["stream"] is True
    assert len(payload["input"]) == 2
    evidence, question = payload["input"]
    assert evidence["role"] == "user" and len(evidence["content"]) == 1
    assert evidence["content"][0]["type"] == "input_text"
    assert json.loads(evidence["content"][0]["text"]) == {
        "kind": "evidence", "source": asdict(pin), "start": 12, "end": 27, "text": "Use Python 3.13",
    }
    assert question == {"role": "user", "content": [{"type": "input_text", "text": "What applies?"}]}


@pytest.mark.parametrize("remove", [False, True], ids=["changed", "removed"])
def test_full_file_search_capture_reopen_retrieve_and_submit(tmp_path, monkeypatch, remove):
    database = tmp_path / "memory.sqlite"
    before = accept_current_rule(database)
    root = tmp_path / "live"
    forbidden_actions = []

    def forbidden(*args, **kwargs):
        forbidden_actions.append("unexpected effect")
        raise AssertionError("file acquisition executed an unrelated effect")

    with wire_provider() as (endpoint, requests):
        with monkeypatch.context() as guard:
            guard.setattr(GrantStore, "create", forbidden)
            guard.setattr(GoverningStore, "adopt", forbidden)
            guard.setattr(GoverningStore, "record_proposal", forbidden)
            guard.setattr(ToolRegistry, "dispatch", forbidden)
            guard.setattr(ResponsesClient, "stream", forbidden)
            pin = capture_original(root, database)
        assert forbidden_actions == [] and requests == []
        assert GoverningStore(database).load("project") == before
        if remove:
            (root / "notes.txt").unlink()
            root.rmdir()
        else:
            (root / "notes.txt").write_bytes(b"Use Python 3.15")
        # SQLite remains real; no Python file opener or scoped source API may run
        # while reading the saved pin, rebuilding the index or preparing input.
        with patch("builtins.open", forbidden), patch("io.open", forbidden), patch("os.open", forbidden), \
                patch.object(ScopedFiles, "inspect_file", forbidden), patch.object(ScopedFiles, "read_file", forbidden):
            prepared = prepare_retained(database, pin)
        assert requests == []  # Preparation and retrieval do not submit work.
        result = compose_streamed_turn(ResponsesClient(endpoint, timeout=5), prepared.context.request.payload)
        assert result.status == "completed"
    assert_wire(requests, pin)
    assert forbidden_actions == []
    assert GoverningStore(database).load("project") == before
    assert sqlite_rows(database) == [(SCOPE, "notes.txt", revision(RAW), "tool", TEXT)]


def test_all_configuration_is_admitted_before_any_source_acquisition(tmp_path):
    files = ObservedFiles(tmp_path)
    archive = ObservedArchive(tmp_path / "memory.sqlite", allowed_scopes=(SCOPE,))
    first = FileSelection("first.txt", revision(b"first"))
    second = FileSelection("second.txt", revision(b"second"))
    valid = dict(files=files, archive=archive, scope=SCOPE, selections=(first, second),
                 max_files=2, max_archive_bytes=1000)
    invalid = [
        ({"files": object()}, TypeError), ({"archive": object()}, TypeError),
        ({"scope": "private"}, ScopeDeniedError), ({"scope": " "}, ValueError),
        ({"scope": 3}, ValueError), ({"scope": "bad\ud800"}, ValueError),
        ({"selections": [first]}, TypeError), ({"selections": iter((first,))}, TypeError),
        ({"selections": (first, object())}, TypeError),
        ({"selections": (first, first)}, ValueError),
        ({"selections": (first, FileSelection("first.txt", revision(b"changed")))}, ValueError),
        ({"max_files": 1}, ValueError), ({"max_files": True}, ValueError),
        ({"max_files": -1}, ValueError), ({"max_archive_bytes": False}, ValueError),
        ({"max_archive_bytes": float("inf")}, ValueError), ({"max_archive_bytes": 1.5}, ValueError),
        ({"max_archive_bytes": -1}, ValueError),
    ]
    for override, error in invalid:
        with pytest.raises(error):
            acquire_files(**(valid | override))
        assert files.calls == [] and archive.batches == []
    assert sqlite_rows(tmp_path / "memory.sqlite") == []


def test_selection_has_immutable_scalar_labels_and_portable_paths(tmp_path):
    for path in ("../notes.txt", "C:/notes.txt", "nested\\notes.txt", "nested//notes.txt", "NUL", "bad\ud800"):
        with pytest.raises(ValueError):
            FileSelection(path, revision(b"abc"))
    for value in ("sha256:" + "A" * 64, "sha256:" + "0" * 63, "latest", "sha256:" + "0" * 64 + "\n", 1):
        with pytest.raises(ValueError):
            FileSelection("notes.txt", value)
    selection = FileSelection("folder/e\u0301-\U0001f642.txt", revision(b"abc"))
    with pytest.raises(FrozenInstanceError):
        selection.path = "other.txt"


def test_empty_batch_performs_no_acquisition_or_publication(tmp_path):
    files = ObservedFiles(tmp_path)
    archive = ObservedArchive(tmp_path / "memory.sqlite", allowed_scopes=(SCOPE,))
    assert acquire_files(files, archive, scope=SCOPE, selections=(), max_files=0, max_archive_bytes=0) == ()
    assert files.calls == [] and archive.batches == []
    assert sqlite_rows(tmp_path / "memory.sqlite") == []


def test_cancellation_is_admitted_before_archive_access_or_selection_processing(tmp_path, monkeypatch):
    files = ObservedFiles(tmp_path)
    archive = ObservedArchive(tmp_path / "memory.sqlite", allowed_scopes=(SCOPE,))

    def forbidden(*args):
        raise AssertionError("cancellation must precede archive/selection access")

    monkeypatch.setattr(EvidenceStore, "allowed_scopes", property(forbidden))
    monkeypatch.setattr(FileSelection, "__post_init__", forbidden)
    for invalid in (False, "cancel", object()):
        with pytest.raises(TypeError, match="cancellation must be a CancellationToken or None"):
            acquire_files(files, archive, scope=SCOPE, selections=object(),
                          max_files=1, max_archive_bytes=1000, cancellation=invalid)
    token = CancellationToken(turn_id="capture-7")
    token.request("Stop capture")
    for selections in ((), object()):
        with pytest.raises(CancellationRequested) as caught:
            acquire_files(files, archive, scope=SCOPE, selections=selections,
                          max_files=1, max_archive_bytes=1000, cancellation=token)
        assert (caught.value.reason, caught.value.turn_id) == ("Stop capture", "capture-7")
    assert files.calls == [] and archive.batches == []
    assert sqlite_rows(tmp_path / "memory.sqlite") == []


@pytest.mark.parametrize("timing", ["inspect", "read", "later_digest", "before_archive"])
def test_cancelled_capture_preserves_reopened_originals_and_authority_then_allows_explicit_retry(
    tmp_path, monkeypatch, timing,
):
    database = tmp_path / "memory.sqlite"
    governing_before = accept_current_rule(database)
    assert governing_before.revision == 2
    assert tuple(passage.text for passage in governing_before.instructions) == ("Use Python 3.14",)
    archive = ObservedArchive(database, allowed_scopes=(SCOPE,))
    existing = Record(Source(SCOPE, "previous", "r1", "assistant"), "Previous original.")
    archive.archive((existing,))
    archive.batches.clear()
    before = sqlite_rows(database)
    root = tmp_path / "live"
    root.mkdir()
    # Deliberately unsorted, with a later original spanning multiple digest chunks.
    pairs = (("z-first.txt", TEXT), ("a-second.txt", TEXT * 220), ("m-third.txt", "Last\r\n"))
    for path, text in pairs:
        (root / path).write_bytes(text.encode("utf-8"))
    selections = tuple(FileSelection(path, revision(text.encode("utf-8"))) for path, text in pairs)
    files = ObservedFiles(root)
    token = CancellationToken(turn_id="capture-7")
    digest_chunks = []
    with monkeypatch.context() as hooks:
        if timing in ("inspect", "read"):
            name = "inspect_file" if timing == "inspect" else "read_file"
            original = getattr(files, name)

            def stop_after_source(*args):
                result = original(*args)
                token.request("Stop capture")
                return result

            hooks.setattr(files, name, stop_after_source)
        else:
            original_sha256 = hashlib.sha256
            digests = []

            class ObservedDigest:
                def __init__(self):
                    self.inner = original_sha256()
                    digests.append(self)

                def update(self, chunk):
                    self.inner.update(chunk)
                    if len(digests) == 2:
                        digest_chunks.append(chunk)
                        if timing == "later_digest":
                            token.request("Stop capture")

                def hexdigest(self):
                    result = self.inner.hexdigest()
                    if timing == "before_archive" and len(digests) == 3:
                        token.request("Stop capture")
                    return result

            # Keep ScopedFiles' whole-byte digests real. Only instrument the
            # composition's incremental digest, after actual source readback.
            hooks.setattr(hashlib, "sha256", lambda *args, **kwargs: (
                original_sha256(*args, **kwargs) if args or kwargs else ObservedDigest()
            ))

        def forbidden(*args, **kwargs):
            raise AssertionError("capture must not adopt rules or request a model")

        hooks.setattr(GoverningStore, "adopt", forbidden)
        hooks.setattr(GoverningStore, "record_proposal", forbidden)
        hooks.setattr(ResponsesClient, "stream", forbidden)
        returned = None
        with pytest.raises(CancellationRequested) as caught:
            returned = acquire_files(files, archive, scope=SCOPE, selections=selections,
                                     max_files=3, max_archive_bytes=20000, cancellation=token)
        assert returned is None
        assert (caught.value.reason, caught.value.turn_id) == ("Stop capture", "capture-7")

    expected_calls = []
    for path, text in pairs:
        expected_calls.append(("inspect", path))
        if timing == "inspect":
            break
        expected_calls.append(("read", path, revision(text.encode("utf-8")), 0,
                               len(text), len(text.encode("utf-8"))))
        if timing == "read" or (timing == "later_digest" and path == "a-second.txt"):
            break
    assert files.calls == expected_calls
    if timing == "later_digest":
        assert digest_chunks == [pairs[1][1][:4096].encode("utf-8")]
    assert archive.batches == []
    # Stores retain no connections: reopen and inspect actual committed rows.
    del archive
    reopened = EvidenceStore(database, allowed_scopes=(SCOPE,))
    assert sqlite_rows(database) == before
    assert reopened.records(SCOPE, max_records=10, max_archive_bytes=20000) == (existing,)
    assert GoverningStore(database).load("project") == governing_before

    # Only a fresh token and deliberate call may publish the selected batch.
    retry = ObservedArchive(database, allowed_scopes=(SCOPE,))
    pins = acquire_files(files, retry, scope=SCOPE, selections=selections,
                         max_files=3, max_archive_bytes=20000, cancellation=CancellationToken())
    assert pins == tuple(Source(SCOPE, s.path, s.revision, "tool") for s in selections)
    assert len(retry.batches) == 1 and len(retry.batches[0]) == 3
    for path, _ in pairs:
        (root / path).unlink()
    reopened = EvidenceStore(database, allowed_scopes=(SCOPE,))
    assert tuple(reopened.get(pin) for pin in pins) == tuple(
        Record(pin, text) for pin, (_, text) in zip(pins, pairs)
    )
    assert len(sqlite_rows(database)) == 4
    assert GoverningStore(database).load("project") == governing_before


@pytest.mark.parametrize("operation", ["inspect_file", "read_file"])
def test_source_cancellation_propagates_the_original_exception(tmp_path, monkeypatch, operation):
    (tmp_path / "notes.txt").write_bytes(RAW)
    files = ObservedFiles(tmp_path)
    archive = ObservedArchive(tmp_path / "memory.sqlite", allowed_scopes=(SCOPE,))
    original = CancellationRequested("Source stopped", turn_id="source-7")

    def stop(*args):
        raise original

    monkeypatch.setattr(files, operation, stop)
    with pytest.raises(CancellationRequested) as caught:
        acquire_files(files, archive, scope=SCOPE, selections=(FileSelection("notes.txt", revision(RAW)),),
                      max_files=1, max_archive_bytes=1000)
    assert caught.value is original
    assert archive.batches == [] and sqlite_rows(tmp_path / "memory.sqlite") == []


def test_shared_caller_token_interrupts_inside_real_source_read_and_releases_handles(tmp_path, monkeypatch):
    raw = RAW * 4000
    (tmp_path / "notes.txt").write_bytes(raw)
    selection = FileSelection("notes.txt", revision(raw))
    token = CancellationToken(turn_id="capture-7")
    files = ObservedFiles(tmp_path, max_read_bytes=len(raw), cancellation=token)
    archive = ObservedArchive(tmp_path / "memory.sqlite", allowed_scopes=(SCOPE,))
    source_reads = []
    original_read_file, original_os_read = files.read_file, os.read

    def stop_in_read(fd, size):
        chunk = original_os_read(fd, size)
        source_reads.append(len(chunk))
        token.request("Stop capture")
        return chunk

    def read(*args):
        with patch.object(os, "read", stop_in_read):
            return original_read_file(*args)

    monkeypatch.setattr(files, "read_file", read)
    with pytest.raises(CancellationRequested) as caught:
        acquire_files(files, archive, scope=SCOPE, selections=(selection,),
                      max_files=1, max_archive_bytes=len(raw) + 1000, cancellation=token)
    assert (caught.value.reason, caught.value.turn_id) == ("Stop capture", "capture-7")
    assert source_reads == [65536]
    assert files.calls == [("inspect", "notes.txt"),
                           ("read", "notes.txt", selection.revision, 0, len(TEXT) * 4000, len(raw))]
    assert archive.batches == [] and sqlite_rows(tmp_path / "memory.sqlite") == []
    (tmp_path / "notes.txt").unlink()  # Windows also verifies no denying source handle remains.


def test_cancellation_after_real_archive_commit_preserves_successful_receipt(tmp_path):
    (tmp_path / "notes.txt").write_bytes(RAW)
    database = tmp_path / "memory.sqlite"
    governing_before = accept_current_rule(database)
    token = CancellationToken(turn_id="capture-7")

    class CancellingArchive(ObservedArchive):
        def archive(self, records):
            result = super().archive(records)
            token.request("Stop capture")
            return result

    archive = CancellingArchive(database, allowed_scopes=(SCOPE,))
    pin = Source(SCOPE, "notes.txt", revision(RAW), "tool")
    assert acquire_files(ObservedFiles(tmp_path), archive, scope=SCOPE,
                         selections=(FileSelection("notes.txt", pin.revision),),
                         max_files=1, max_archive_bytes=1000, cancellation=token) == (pin,)
    assert token.requested and archive.batches == [(Record(pin, TEXT),)]
    assert sqlite_rows(database) == [(SCOPE, "notes.txt", pin.revision, "tool", TEXT)]
    assert EvidenceStore(database, allowed_scopes=(SCOPE,)).get(pin) == Record(pin, TEXT)
    assert GoverningStore(database).load("project") == governing_before


def test_aggregate_bytes_include_repeated_unicode_metadata_and_exact_fit(tmp_path):
    scope = "files-\u00e9"
    # UTF-8 lengths: scope=8, paths=8/10, revision=71, role=4,
    # bodies=2/4. Both records cost 190 bytes, including all repeated labels.
    pairs = (("z-\u00e9.txt", b"\xc3\xa9"), ("a-\U0001f642.txt", b"\xf0\x9f\x99\x82"))
    for path, raw in pairs:
        (tmp_path / path).write_bytes(raw)
    selections = tuple(FileSelection(path, revision(raw)) for path, raw in pairs)
    files = ObservedFiles(tmp_path)
    archive = ObservedArchive(tmp_path / "memory.sqlite", allowed_scopes=(scope,))
    with pytest.raises(ValueError, match="max_archive_bytes"):
        acquire_files(files, archive, scope=scope, selections=selections, max_files=2, max_archive_bytes=189)
    assert archive.batches == [] and sqlite_rows(tmp_path / "memory.sqlite") == []
    pins = acquire_files(files, archive, scope=scope, selections=selections, max_files=2, max_archive_bytes=190)
    assert pins == tuple(Source(scope, path, revision(raw), "tool") for path, raw in pairs)
    assert len(archive.batches) == 1
    assert len(sqlite_rows(tmp_path / "memory.sqlite")) == 2
    assert EvidenceStore(tmp_path / "memory.sqlite", allowed_scopes=(scope,)).get(pins[1]).text == "\U0001f642"
    # Idempotence still charges the complete selected originals and metadata.
    with pytest.raises(ValueError, match="max_archive_bytes"):
        acquire_files(files, archive, scope=scope, selections=selections, max_files=2, max_archive_bytes=189)
    assert len(archive.batches) == 1


def test_metadata_overflow_precedes_source_access_and_empty_originals_are_retained(tmp_path):
    (tmp_path / "empty.txt").write_bytes(b"")
    selection = FileSelection("empty.txt", revision(b""))
    files = ObservedFiles(tmp_path)
    archive = ObservedArchive(tmp_path / "memory.sqlite", allowed_scopes=(SCOPE,))
    # 13-byte scope + 9-byte path + 71-byte revision + 4-byte role = 97.
    with pytest.raises(ValueError, match="max_archive_bytes"):
        acquire_files(files, archive, scope=SCOPE, selections=(selection,), max_files=1, max_archive_bytes=96)
    assert files.calls == [] and archive.batches == []
    pin, = acquire_files(files, archive, scope=SCOPE, selections=(selection,), max_files=1, max_archive_bytes=97)
    assert EvidenceStore(tmp_path / "memory.sqlite", allowed_scopes=(SCOPE,)).get(pin) == Record(pin, "")
    assert files.calls == [("inspect", "empty.txt"), ("read", "empty.txt", revision(b""), 0, 0, 0)]


@pytest.mark.parametrize("source_ceiling,read_ceiling,code", [
    (45, 46, "source_too_large"), (46, 45, "read_too_large"),
])
def test_existing_source_and_read_ceilings_are_respected(tmp_path, source_ceiling, read_ceiling, code):
    (tmp_path / "notes.txt").write_bytes(RAW)
    files = ObservedFiles(tmp_path, max_source_bytes=source_ceiling, max_read_bytes=read_ceiling)
    archive = ObservedArchive(tmp_path / "memory.sqlite", allowed_scopes=(SCOPE,))
    with pytest.raises(FileAcquisitionError) as caught:
        acquire_files(files, archive, scope=SCOPE, selections=(FileSelection("notes.txt", revision(RAW)),),
                      max_files=1, max_archive_bytes=143)
    assert (caught.value.path, caught.value.code) == ("notes.txt", code)
    assert archive.batches == [] and sqlite_rows(tmp_path / "memory.sqlite") == []
    assert files.read_file("notes.txt", revision(RAW), 0, 40, 46)["error"]["code"] == code


@pytest.mark.parametrize("failure", ["missing", "encoding", "unavailable", "unsafe"])
def test_visible_source_failures_never_publish_a_prefix(tmp_path, monkeypatch, failure):
    root = tmp_path / "live"
    root.mkdir()
    (root / "first.txt").write_bytes(b"first")
    (root / "second.txt").write_bytes(b"second")
    selections = (FileSelection("first.txt", revision(b"first")), FileSelection("second.txt", revision(b"second")))
    files = ObservedFiles(root)
    archive = ObservedArchive(tmp_path / "memory.sqlite", allowed_scopes=(SCOPE,))
    if failure == "missing":
        (root / "second.txt").unlink()
        code = "not_found"
    elif failure == "encoding":
        (root / "second.txt").write_bytes(b"\xff")
        code = "invalid_encoding"
    elif failure == "unsafe":
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "second.txt").write_bytes(b"second")
        alias = root / "alias"
        if os.name == "nt":
            import _winapi
            _winapi.CreateJunction(str(outside), str(alias))
        else:
            alias.symlink_to(outside, target_is_directory=True)
        code = "unsafe_path"
        selections = (selections[0], FileSelection("alias/second.txt", revision(b"second")))
    else:
        real_open = files._open

        def reject(parts):
            if parts == ("second.txt",):
                raise PermissionError("FAKE_PRIVATE_OS_MESSAGE")
            return real_open(parts)

        monkeypatch.setattr(files, "_open", reject)
        code = "file_unavailable"
    with pytest.raises(FileAcquisitionError) as caught:
        acquire_files(files, archive, scope=SCOPE, selections=selections, max_files=2, max_archive_bytes=1000)
    assert (caught.value.path, caught.value.code) == (selections[1].path, code)
    assert str(root) not in str(caught.value) and "FAKE_PRIVATE" not in str(caught.value)
    assert files.calls[:2] == [("inspect", "first.txt"), ("read", "first.txt", revision(b"first"), 0, 5, 5)]
    assert archive.batches == [] and sqlite_rows(tmp_path / "memory.sqlite") == []
    if failure == "unsafe" and os.name == "nt":
        alias.rmdir()


@pytest.mark.parametrize("timing", ["before_inspection", "before_read", "stale_result"])
def test_changed_second_selection_rolls_back_without_replacing_expected_revision(tmp_path, monkeypatch, timing):
    database = tmp_path / "memory.sqlite"
    governing_before = accept_current_rule(database)
    root = tmp_path / "live"
    root.mkdir()
    for name in ("first", "second"):
        (root / f"{name}.txt").write_bytes(name.encode())
    archive = ObservedArchive(database, allowed_scopes=(SCOPE,))
    existing = Record(Source(SCOPE, "previous", "r1", "assistant"), "Previous evidence.")
    archive.archive((existing,))
    archive.batches.clear()
    before = sqlite_rows(database)
    selections = tuple(FileSelection(f"{name}.txt", revision(name.encode())) for name in ("first", "second"))
    files = ObservedFiles(root)
    if timing == "before_inspection":
        (root / "second.txt").write_bytes(b"edited")
    else:
        real_read = files.read_file

        def read(path, expected, start, end, max_bytes):
            if path == "second.txt" and timing == "before_read":
                (root / path).write_bytes(b"edited")
            result = real_read(path, expected, start, end, max_bytes)
            if path == "second.txt" and timing == "stale_result":
                result["source"]["revision"] = revision(b"edited")
            return result

        monkeypatch.setattr(files, "read_file", read)
    with pytest.raises(FileAcquisitionError) as caught:
        acquire_files(files, archive, scope=SCOPE, selections=selections, max_files=2, max_archive_bytes=1000)
    assert (caught.value.path, caught.value.code) == ("second.txt", "stale_revision")
    if timing != "before_inspection":
        assert files.calls[-1][2] == selections[1].revision  # The caller's pin was never substituted.
    assert archive.batches == [] and sqlite_rows(database) == before
    assert GoverningStore(database).load("project") == governing_before
    assert EvidenceStore(database, allowed_scopes=(SCOPE,)).get(existing.source) == existing
    # A later, deliberate selection can succeed; failure initiates no retry.
    monkeypatch.undo()
    fresh = tuple(FileSelection(path, files.inspect_file(path)["source"]["revision"])
                  for path in ("first.txt", "second.txt"))
    accepted = acquire_files(files, archive, scope=SCOPE, selections=fresh, max_files=2, max_archive_bytes=1000)
    assert accepted == tuple(Source(SCOPE, s.path, s.revision, "tool") for s in fresh)
    assert len(archive.batches) == 1 and len(sqlite_rows(database)) == 3


def test_captured_body_digest_is_verified_even_when_read_metadata_matches(tmp_path, monkeypatch):
    (tmp_path / "notes.txt").write_bytes(b"original")
    files = ObservedFiles(tmp_path)
    real_read = files.read_file

    def corrupted(*args):
        result = real_read(*args)
        result["text"] = "tampered"  # Same length/byte count, unchanged full-file metadata.
        return result

    monkeypatch.setattr(files, "read_file", corrupted)
    archive = ObservedArchive(tmp_path / "memory.sqlite", allowed_scopes=(SCOPE,))
    with pytest.raises(FileAcquisitionError) as caught:
        acquire_files(files, archive, scope=SCOPE, selections=(FileSelection("notes.txt", revision(b"original")),),
                      max_files=1, max_archive_bytes=1000)
    assert caught.value.code == "stale_revision"
    assert archive.batches == [] and sqlite_rows(tmp_path / "memory.sqlite") == []


def test_real_archive_conflict_rolls_back_new_prefix_then_identical_repeats_are_idempotent(tmp_path):
    database = tmp_path / "memory.sqlite"
    before_governing = accept_current_rule(database)
    root = tmp_path / "live"
    root.mkdir()
    (root / "new.txt").write_bytes(b"new")
    (root / "collision.txt").write_bytes(b"collision")
    archive = ObservedArchive(database, allowed_scopes=(SCOPE,))
    collision = Record(Source(SCOPE, "collision.txt", revision(b"collision"), "tool"), "Previous original.")
    archive.archive((collision,))
    archive.batches.clear()
    before = sqlite_rows(database)
    selections = (FileSelection("new.txt", revision(b"new")), FileSelection("collision.txt", revision(b"collision")))
    files = ObservedFiles(root)
    with pytest.raises(SourceConflictError):
        acquire_files(files, archive, scope=SCOPE, selections=selections, max_files=2, max_archive_bytes=1000)
    assert len(archive.batches) == 1 and sqlite_rows(database) == before
    assert GoverningStore(database).load("project") == before_governing
    assert EvidenceStore(database, allowed_scopes=(SCOPE,)).get(collision.source) == collision
    (root / "collision.txt").write_bytes(b"Deliberately chosen new revision.")
    selections = (selections[0], FileSelection("collision.txt", revision(b"Deliberately chosen new revision.")))
    pins = acquire_files(files, archive, scope=SCOPE, selections=selections, max_files=2, max_archive_bytes=1000)
    accepted_rows = sqlite_rows(database)
    assert len(accepted_rows) == 3
    assert acquire_files(files, archive, scope=SCOPE, selections=selections, max_files=2, max_archive_bytes=1000) == pins
    assert sqlite_rows(database) == accepted_rows
    (root / "new.txt").write_bytes(b"Changed after capture.")
    reopened = EvidenceStore(database, allowed_scopes=(SCOPE,))
    assert reopened.get(pins[0]) == Record(pins[0], "new")
    assert reopened.get(collision.source) == collision
    assert sqlite_rows(database) == accepted_rows


def test_import_and_selection_construction_have_no_file_or_provider_work(tmp_path):
    code = r'''
import sys
sys.path.insert(0, sys.argv[1])
from unittest.mock import patch
import os
from plaino.file_tools import ScopedFiles
from plaino.responses import ResponsesClient
def forbidden(*args, **kwargs):
    raise AssertionError("import or construction performed work")
with patch.object(os, "scandir", forbidden), patch.object(os, "walk", forbidden), \
        patch.object(ScopedFiles, "inspect_file", forbidden), patch.object(ScopedFiles, "read_file", forbidden), \
        patch.object(ResponsesClient, "stream", forbidden):
    import plaino.file_memory as module
    module.FileSelection("notes.txt", "sha256:" + "0" * 64)
print("No acquisition or model work")
'''
    product = Path(inspect.getfile(acquire_files)).resolve().parents[1]
    result = subprocess.run([sys.executable, "-I", "-B", "-c", code, str(product)],
                            cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == "No acquisition or model work"


def test_installed_wheel_captures_then_reopens_outside_checkout_and_submits_literal_request(tmp_path):
    repository = Path(__file__).resolve().parents[1]
    wheels, target = tmp_path / "wheels", tmp_path / "installed"

    def run(*arguments):
        result = subprocess.run([sys.executable, "-I", "-B", *map(str, arguments)], cwd=tmp_path,
                                capture_output=True, text=True, encoding="utf-8", timeout=120)
        assert result.returncode == 0, result.stdout + result.stderr
        return result.stdout

    run("-m", "pip", "wheel", "--no-index", "--no-deps", "--no-build-isolation",
        "--wheel-dir", wheels, repository)
    wheel, = wheels.glob("*.whl")
    run("-m", "pip", "install", "--no-index", "--no-deps", "--target", target, wheel)
    example = (repository / "docs/file-memory.md").read_text(encoding="utf-8").split(
        "```python\n", 1,
    )[1].split("```", 1)[0]
    documented = "import sys\nsys.path.insert(0, sys.argv[1])\nexec(sys.argv[2])\nprint('Documented capture passed')"
    assert run("-S", "-c", documented, target, example).strip() == "Documented capture passed"
    # Reuse the behavioral scenario against installed modules in two fresh
    # interpreters. The parent checks SQLite rows and captured HTTP bytes too.
    imports = Path(__file__).read_text(encoding="utf-8").split("RAW =", 1)[0].replace("import pytest\n", "")
    probe = "import sys\nsys.path.insert(0, sys.argv[1])\n" + imports
    probe += f"\nRAW = {RAW!r}\nTEXT = {TEXT!r}\nSCOPE = {SCOPE!r}\n"
    for definition in (revision, sqlite_rows, ObservedFiles, ObservedArchive,
                       accept_current_rule, capture_original, prepare_retained):
        probe += "\n" + inspect.getsource(definition)
    probe += '''
import plaino.file_memory as module
assert Path(module.__file__).resolve().is_relative_to(Path(sys.argv[1]))
assert not Path.cwd().is_relative_to(Path(sys.argv[2]))
database = Path('memory.sqlite')
root = Path('live')
'''
    with wire_provider() as (endpoint, requests):
        capture = probe + '''
before = accept_current_rule(database)
pin = capture_original(root, database)
assert GoverningStore(database).load('project') == before
(root / 'notes.txt').unlink()
root.rmdir()
print(json.dumps(asdict(pin)))
'''
        saved = json.loads(run("-S", "-c", capture, target, repository))
        assert requests == []
        assert sqlite_rows(tmp_path / "memory.sqlite") == [(SCOPE, "notes.txt", revision(RAW), "tool", TEXT)]
        retrieve = probe + '''
assert not root.exists()
pin = Source(**json.loads(sys.argv[3]))
def forbidden(*args, **kwargs):
    raise AssertionError('Saved-pin retrieval reopened the live filesystem')
with patch('builtins.open', forbidden), patch('io.open', forbidden), patch('os.open', forbidden), \\
        patch.object(ScopedFiles, 'inspect_file', forbidden), patch.object(ScopedFiles, 'read_file', forbidden):
    prepared = prepare_retained(database, pin)
result = compose_streamed_turn(ResponsesClient(sys.argv[4], timeout=5), prepared.context.request.payload)
assert result.status == 'completed'
print('Installed file retention and governed request passed')
'''
        assert run("-S", "-c", retrieve, target, repository, json.dumps(saved), endpoint).strip() == (
            "Installed file retention and governed request passed")
    assert_wire(requests, Source(SCOPE, "notes.txt", revision(RAW), "tool"))
    assert sqlite_rows(tmp_path / "memory.sqlite") == [(SCOPE, "notes.txt", revision(RAW), "tool", TEXT)]
