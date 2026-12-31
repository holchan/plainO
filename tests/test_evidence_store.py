from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict, replace
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import textwrap
from threading import Barrier
import traceback
import tracemalloc

import pytest

from plaino.context import Passage, Record, Source, assemble
from plaino.context_cache import ContextCache, ContextKey
from plaino.context_selection import MissingSourceError, StaleSourceError
from plaino.evidence_store import EvidenceStore, ScopeDeniedError, SourceConflictError
from test_cli import adopt_cli_rule, completed, installed_cli, provider, sse_reply, sse_wire, stream_events


def record(text="Original observation", *, scope="archive", key="note", revision="1", role="assistant"):
    return Record(Source(scope, key, revision, role), text)


def child(code, directory, *args):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    result = subprocess.run(
        [sys.executable, "-B", "-c", textwrap.dedent(code), *map(str, args)],
        cwd=directory, env=env, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


def sqlite_snapshot(path):
    """Observe all persisted owners, schema and file settings independently."""
    with closing(sqlite3.connect(path)) as db, db:
        db.text_factory = bytes
        schema = db.execute("SELECT * FROM sqlite_master ORDER BY name").fetchall()
        tables = db.execute("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name").fetchall()
        rows = {}
        for (name,) in tables:
            quoted = name.decode("utf-8").replace('"', '""')
            rows[name] = db.execute(f'SELECT * FROM "{quoted}" ORDER BY rowid').fetchall()
        return schema, rows, tuple(db.execute(f"PRAGMA {name}").fetchone()
                                   for name in ("encoding", "schema_version", "user_version"))


def test_sources_discover_pins_without_reading_bodies_and_prepare_exact_request(
    encoded_database, monkeypatch,
):
    from plaino.context_request import prepare_context_request

    path = encoded_database
    source = Source("archive", "notes-\U0001f642e\u0301", "10", "assistant")
    original = Record(source, "\U0001f642e\u0301|Publish drafts?|" + "z" * 8_388_608)
    newer = Record(replace(source, revision="2", role="user"), "Keep drafts private.")
    capital = record("Capital key", key="A")
    writer = EvidenceStore(path, allowed_scopes=["archive", "private"])
    writer.archive([original, capital, record(scope="private")])
    writer.archive([newer])
    before = sqlite_snapshot(path)
    del writer
    reader = EvidenceStore(path, allowed_scopes=["archive"])
    connect = sqlite3.connect

    class BodyForbiddenConnection(sqlite3.Connection):
        def blobopen(self, table, column, row, **kwargs):
            assert column != "original_text", "browsing scanned an original body"
            return super().blobopen(table, column, row, **kwargs)

    def metadata_connection(*args, **kwargs):
        db = connect(*args, **kwargs, factory=BodyForbiddenConnection)

        def authorize(action, table, column, *rest):
            if action == sqlite3.SQLITE_READ and column == "original_text":
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        db.set_authorizer(authorize)
        return db

    # Fixture construction/snapshots are excluded; SQL and incremental BLOB
    # boundaries both reject access to bodies while real metadata reads run.
    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", metadata_connection)
        tracemalloc.start()
        try:
            pins = reader.sources("archive", max_sources=3, max_metadata_bytes=100)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
    assert peak < 512 * 1024, f"metadata browsing allocated {peak} Python bytes"
    assert pins == (capital.source, source, newer.source)
    assert reader.revisions(source.scope, source.key) == (source, newer.source)
    discovered = pins[1]
    quote = reader.select(discovered, start=4, end=19, max_selected_bytes=15)
    assert quote == Passage(source, 4, 19, "Publish drafts?")
    context = assemble("chat", selected=[quote], max_items=1, max_bytes=15)
    request = prepare_context_request("chat", context, model="example", max_items=1, max_bytes=1000)
    envelope = ('{"kind":"evidence","source":{"scope":"archive","key":"notes-\U0001f642e\u0301",'
                '"revision":"10","role":"assistant"},"start":4,"end":19,'
                '"text":"Publish drafts?"}')
    assert request.payload == {
        "model": "example", "instructions": "",
        "input": [{"role": "user", "content": [{"type": "input_text", "text": envelope}]}],
    }
    assert [asdict(entry) for entry in request.provenance] == [{
        "item_index": 0, "kind": "evidence",
        "source": {"scope": "archive", "key": "notes-\U0001f642e\u0301", "revision": "10", "role": "assistant"},
        "start": 4, "end": 19, "request_path": ("input", 0, "content", 0, "text"),
        "request_start": 0, "request_end": len(envelope),
    }]
    assert reader.get(discovered) == original
    assert sqlite_snapshot(path) == before


def test_sources_limits_count_repeated_strict_utf8_metadata(encoded_database):
    first = Source("\u4e2d", "k\U0001f642", "10", "u-e\u0301")
    second = replace(first, revision="2")
    store = EvidenceStore(encoded_database, allowed_scopes=["\u4e2d", "empty"])
    store.archive([Record(second, "irrelevant"), Record(first, "")])
    before = sqlite_snapshot(encoded_database)
    # Per pin: scope 3 + key 5 + revision (2 or 1) + role 5 = 15 and 14.
    assert store.sources("empty", max_sources=0, max_metadata_bytes=0) == ()
    assert store.sources("\u4e2d", max_sources=2, max_metadata_bytes=29) == (first, second)
    sentinel = object()
    for count, size, message in ((0, 29, "sources exceeds max_sources"),
                                 (1, 29, "sources exceeds max_sources"),
                                 (2, 28, "sources exceeds max_metadata_bytes"),
                                 (2, 0, "sources exceeds max_metadata_bytes")):
        result = sentinel
        with pytest.raises(ValueError) as caught:
            result = store.sources("\u4e2d", max_sources=count, max_metadata_bytes=size)
        assert str(caught.value) == message
        assert result is sentinel
    assert sqlite_snapshot(encoded_database) == before


def test_sources_validate_limits_and_deny_scope_before_database_access(tmp_path):
    path = tmp_path / "evidence.sqlite"
    store = EvidenceStore(path, allowed_scopes=["archive"])
    store.archive([record()])
    for scope in ("private", "archive"):
        denied = EvidenceStore(path, allowed_scopes=[])
        with pytest.raises(ScopeDeniedError, match="^source scope is not allowed$"):
            denied.sources(scope, max_sources=1, max_metadata_bytes=1000)
    path.unlink()
    for limit in ("max_sources", "max_metadata_bytes"):
        for value in (-1, True, False, 1.0, float("inf"), "1", None):
            limits = {"max_sources": 1, "max_metadata_bytes": 1000, limit: value}
            with pytest.raises(ValueError) as caught:
                store.sources("archive", **limits)
            assert str(caught.value) == f"{limit} must be a nonnegative integer"
    with pytest.raises(ScopeDeniedError, match="^source scope is not allowed$"):
        store.sources("private", max_sources=1, max_metadata_bytes=1000)
    assert not path.exists()


@pytest.mark.parametrize("field", ["key", "revision", "role"])
def test_sources_bound_rejected_large_labels_and_decode_chunk_boundaries(encoded_database, field):
    # Supplementary and combining scalars straddle decoder chunk boundaries.
    label = "a" * 4095 + "\U0001f642e\u0301" + "z" * 2_097_152
    source = replace(record().source, **{field: label})
    store = EvidenceStore(encoded_database, allowed_scopes=["archive"])
    store.archive([Record(source, "small")])
    tracemalloc.start()
    try:
        with pytest.raises(ValueError, match="^sources exceeds max_metadata_bytes$"):
            store.sources("archive", max_sources=1, max_metadata_bytes=1024)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 512 * 1024, f"rejected metadata allocated {peak} Python bytes"
    # Default metadata costs 21 bytes; replace one field by the 2,101,254-byte label.
    allowance = 21 - len(getattr(record().source, field)) + 2_101_254
    assert store.sources("archive", max_sources=1, max_metadata_bytes=allowance) == (source,)
    with pytest.raises(ValueError, match="^sources exceeds max_metadata_bytes$"):
        store.sources("archive", max_sources=1, max_metadata_bytes=allowance - 1)


@pytest.mark.parametrize("field,expression", [
    ("source_key", "X'FF'"), ("revision", "CAST(X'EDA080' AS TEXT)"),
    ("role", "42"), ("source_key", "NULL"), ("revision", "''"), ("role", "'  '"),
])
def test_sources_reject_malformed_metadata_without_exposing_contents(tmp_path, field, expression):
    path = tmp_path / "evidence.sqlite"
    store = EvidenceStore(path, allowed_scopes=["archive"])
    store.archive([record()])
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("ALTER TABLE plaino_evidence_records RENAME TO previous_records")
        db.execute("CREATE TABLE plaino_evidence_records (scope, source_key, revision, role, original_text)")
        db.execute("INSERT INTO plaino_evidence_records SELECT * FROM previous_records")
        db.execute(f"UPDATE plaino_evidence_records SET {field} = {expression}")
    before = sqlite_snapshot(path)
    # Metadata validation finishes even when the byte allowance is insufficient.
    for budget in (0, 1000):
        with pytest.raises(ValueError, match="^invalid stored evidence record$"):
            store.source_page("archive", limit=1, max_metadata_bytes=budget)
        with pytest.raises(ValueError, match="^invalid stored evidence record$") as caught:
            store.sources("archive", max_sources=1, max_metadata_bytes=budget)
        formatted = "".join(traceback.format_exception(caught.value))
        assert "UnicodeDecodeError" not in formatted
        assert "Original observation" not in formatted
    assert sqlite_snapshot(path) == before


def test_sources_browse_does_not_attest_original_body_validity(encoded_database):
    store = EvidenceStore(encoded_database, allowed_scopes=["archive"])
    original = record("a" * 12288)
    store.archive([original])
    with closing(sqlite3.connect(encoded_database)) as db, db:
        encoding = db.execute("PRAGMA encoding").fetchone()[0]
        rowid = db.execute("SELECT rowid FROM plaino_evidence_records").fetchone()[0]
        with db.blobopen("plaino_evidence_records", "original_text", rowid) as blob:
            blob.seek(len(blob) - 2)
            blob.write({"UTF-8": b"\xed\xa0", "UTF-16le": b"\x00\xd8",
                        "UTF-16be": b"\xd8\x00"}[encoding])
    reader = EvidenceStore(encoded_database, allowed_scopes=["archive"])
    pins = reader.sources("archive", max_sources=1, max_metadata_bytes=21)
    assert pins == (original.source,)
    assert reader.source_page("archive", limit=1, max_metadata_bytes=21)["rows"] == pins
    with pytest.raises(ValueError, match="^invalid stored evidence record$"):
        reader.select(pins[0], start=0, end=1, max_selected_bytes=1)


def test_sources_use_one_snapshot_and_stop_at_first_excess(tmp_path, monkeypatch):
    import plaino.evidence_store as evidence_store

    path = tmp_path / "evidence.sqlite"
    store = EvidenceStore(path, allowed_scopes=["archive"])
    originals = (record(key="a"), record(key="b"))
    store.archive(originals)
    with closing(sqlite3.connect(path)) as db, db:
        assert db.execute("PRAGMA journal_mode = WAL").fetchone() == ("wal",)
    measure = evidence_store._stored_fields_size
    committed = []

    def measure_with_commit(*args):
        size = measure(*args)
        if not committed:
            with closing(sqlite3.connect(path)) as db, db:
                db.execute("UPDATE plaino_evidence_records SET role = 'changed' WHERE source_key = 'a'")
                db.execute("UPDATE plaino_evidence_records SET role = X'FF' WHERE source_key = 'b'")
            committed.append(True)
        return size

    with monkeypatch.context() as patch:
        patch.setattr(evidence_store, "_stored_fields_size", measure_with_commit)
        assert store.sources("archive", max_sources=2, max_metadata_bytes=100) == tuple(
            value.source for value in originals
        )
    assert committed == [True]
    for count, size, message in ((0, 100, "sources exceeds max_sources"),
                                 (1, 100, "sources exceeds max_sources"),
                                 (2, 0, "sources exceeds max_metadata_bytes")):
        with pytest.raises(ValueError) as caught:
            store.sources("archive", max_sources=count, max_metadata_bytes=size)
        assert str(caught.value) == message
    with pytest.raises(ValueError, match="^invalid stored evidence record$"):
        store.sources("archive", max_sources=2, max_metadata_bytes=100)


def test_source_page_resumes_in_rowid_order_and_fences_later_inserts(tmp_path):
    path = tmp_path / "paged.sqlite"
    writer = EvidenceStore(path, allowed_scopes=["old", "private"])
    first = record("first", scope="old", key="a")
    hidden = record("hidden", scope="private", key="x")
    latter = record("Use Python 3.13", scope="old", key="z", role="user")
    writer.archive([first, hidden, latter])
    reader = EvidenceStore(path, allowed_scopes=["old"])
    page = reader.source_page("old", limit=1, max_metadata_bytes=100)
    assert page == {"rows": (first.source,), "upper_id": 3,
                    "next_after_id": 1, "exhausted": False}
    writer.archive([record("new", scope="old", key="new")])
    second = EvidenceStore(path, allowed_scopes=["old"]).source_page(
        "old", limit=1, max_metadata_bytes=100,
        after_id=page["next_after_id"], upper_id=page["upper_id"],
    )
    assert second == {"rows": (latter.source,), "upper_id": 3,
                      "next_after_id": None, "exhausted": True}
    fresh = reader.source_page("old", limit=10, max_metadata_bytes=1000)
    assert [pin.key for pin in fresh["rows"]] == ["a", "z", "new"]


def test_source_page_empty_allowed_scope(tmp_path):
    store = EvidenceStore(tmp_path / "empty.sqlite", allowed_scopes=["archive", "empty"])
    store.archive([record()])
    assert store.source_page("empty", limit=1, max_metadata_bytes=0) == {
        "rows": (), "upper_id": 0, "next_after_id": None, "exhausted": True,
    }


def test_source_page_uses_rowid_order_without_scope_sort(tmp_path, monkeypatch):
    path = tmp_path / "page-query-plan.sqlite"
    store = EvidenceStore(path, allowed_scopes=["old", "private"])
    store.archive(record(str(index), scope="old" if index % 2 == 0 else "private",
                         key=f"key-{2000 - index}") for index in range(2000))
    connect = sqlite3.connect
    steps = 0

    def count_steps():
        nonlocal steps
        steps += 1
        return 0

    def measured_connection(*args, **kwargs):
        db = connect(*args, **kwargs)
        db.set_progress_handler(count_steps, 1)
        return db

    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", measured_connection)
        page = store.source_page("old", limit=1, max_metadata_bytes=100)
    assert page == {"rows": (record(scope="old", key="key-2000").source,),
                    "upper_id": 1999, "next_after_id": 1, "exhausted": False}
    assert 0 < steps < 1000, f"one pin required {steps} SQLite VM steps"


def test_installed_paged_pin_in_governed_cli(tmp_path, installed_cli, installed_host, provider):
    from plaino.governing_state import GoverningStore

    destination, target = installed_cli
    archive = tmp_path / "archive.sqlite"
    governing = tmp_path / "governing.sqlite"
    state = tmp_path / "release.sqlite"
    cursor = tmp_path / "cursor.json"
    adopt_cli_rule(governing, "Use Python 3.13")
    authority = GoverningStore(governing, read_only=True)
    assert authority.load("catalogue").revision == 1
    adopt_cli_rule(governing, "Use Python 3.14")
    before = authority.load("catalogue")
    assert before.revision == 2
    installed_host('''
from plaino.context import Record
writer = EvidenceStore(sys.argv[1], allowed_scopes=["old", "private"])
assert writer.archive([
    Record(Source("old", "a", "r1", "assistant"), "Earlier assistant note."),
    Record(Source("private", "hidden", "r1", "user"), "Private note."),
    Record(Source("old", "z", "r1", "user"), "Use Python 3.13"),
]) == 3
reader = EvidenceStore(sys.argv[1], allowed_scopes=["old"])
try:
    reader.sources("old", max_sources=1, max_metadata_bytes=100)
except ValueError as error:
    assert str(error) == "sources exceeds max_sources"
else:
    raise AssertionError("sources returned a partial catalogue")
first = reader.source_page("old", limit=1, max_metadata_bytes=100)
assert first == {"rows": (Source("old", "a", "r1", "assistant"),),
                 "upper_id": 3, "next_after_id": 1, "exhausted": False}
Path(sys.argv[2]).write_text(json.dumps({"after_id": first["next_after_id"],
                                       "upper_id": first["upper_id"]}), encoding="utf-8")
assert writer.archive([Record(Source("old", "b", "r1", "user"), "Later append.")]) == 1
''', archive, cursor)
    assert json.loads(cursor.read_text(encoding="utf-8")) == {"after_id": 1, "upper_id": 3}
    with closing(sqlite3.connect(archive.as_uri() + "?mode=ro", uri=True)) as db:
        assert db.execute("""
            SELECT rowid, scope, source_key, revision, role FROM plaino_evidence_records ORDER BY rowid
        """).fetchall() == [
            (1, "old", "a", "r1", "assistant"), (2, "private", "hidden", "r1", "user"),
            (3, "old", "z", "r1", "user"), (4, "old", "b", "r1", "user"),
        ]
    saved = archive.read_bytes()
    selection = json.loads(installed_host('''
from dataclasses import asdict
reader = EvidenceStore(sys.argv[1], allowed_scopes=["old"])
cursor = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
second = reader.source_page("old", limit=1, max_metadata_bytes=100, **cursor)
assert second == {"rows": (Source("old", "z", "r1", "user"),),
                  "upper_id": 3, "next_after_id": None, "exhausted": True}
pin, = second["rows"]
quote = reader.select(pin, start=4, end=15, max_selected_bytes=11)
assert quote.text == "Python 3.13" and quote.source == pin
fresh = reader.source_page("old", limit=3, max_metadata_bytes=100)
assert [source.key for source in fresh["rows"]] == ["a", "z", "b"]
assert fresh["upper_id"] == 4 and fresh["exhausted"]
print(json.dumps({**asdict(pin), "start": quote.start, "end": quote.end}))
''', archive, cursor))
    expected = {"scope": "old", "key": "z", "revision": "r1", "role": "user"}
    assert selection == {**expected, "start": 4, "end": 15}
    assert provider[1] == [] and not state.exists()
    assert authority.load("catalogue") == before and archive.read_bytes() == saved

    answer = "Current 3.14; historical 3.13."
    question = "Which Python version is current?"
    provider[2].append(sse_reply(sse_wire(stream_events(answer))))
    bootstrap = (
        "import sys,runpy;sys.path.insert(0," + repr(str(target)) + ");"
        "runpy.run_module('plaino.cli',run_name='__main__')"
    )
    cli = [sys.executable, "-I", "-S", "-B", "-W", "error", "-c", bootstrap,
           "--durable-stream", "--state", str(state), "--session-id", "release"]
    result = subprocess.run([
        *cli, "--model", "fixture-model", "--base-url", provider[0].removesuffix("/v1") + "/pins/v1",
        "--api-key-env", "CHAT_KEY", "--governing-state", str(governing), "--project-scope", "catalogue",
        "--evidence-archive", str(archive), "--evidence-scope", "old",
        "--archive-evidence", json.dumps(selection), question,
    ], cwd=destination, env={**os.environ, "CHAT_KEY": "test-key"}, capture_output=True,
        encoding="utf-8", timeout=15)
    assert result.returncode == 0, result.stderr
    assert result.stdout == answer + "\n" and result.stderr == ""
    print(result.stdout, end="")
    sent, = provider[1]
    assert sent["path"] == "/pins/v1/responses"
    envelope = {"kind": "evidence", "source": expected, "start": 4, "end": 15, "text": "Python 3.13"}
    assert sent["body"] == {
        "model": "fixture-model", "stream": True, "instructions": "Use Python 3.14",
        "input": [
            {"role": "user", "content": [{"type": "input_text", "text": json.dumps(
                envelope, separators=(",", ":"))}]},
            {"role": "user", "content": [{"type": "input_text", "text": question}]},
        ],
    }
    status = subprocess.run([*cli, "--state-status"], cwd=destination, capture_output=True, timeout=10)
    assert status.returncode == 0 and status.stderr == b""
    turn, = json.loads(status.stdout)["turns"]
    assert turn["status"] == "published" and provider[1] == [sent]
    assert authority.load("catalogue") == before and archive.read_bytes() == saved

    retained = Path(__file__).resolve().parents[1] / ".state" / "atdd-paged-pins.sqlite"
    retained.parent.mkdir(exist_ok=True)
    with closing(sqlite3.connect(state.as_uri() + "?mode=ro", uri=True)) as source, \
            closing(sqlite3.connect(retained)) as backup:
        source.backup(backup)
    with closing(sqlite3.connect(retained.as_uri() + "?mode=ro", uri=True)) as db:
        (request_json,), = db.execute("SELECT request_json FROM turns WHERE session_id='release'")
        assert db.execute(
            "SELECT count(*) FROM events WHERE session_id='release' AND kind='published'",
        ).fetchone() == (1,)
        (publication,), = db.execute(
            "SELECT content FROM messages WHERE session_id='release' AND role='assistant'",
        )
    assert json.loads(publication)["messages"] == [
        {"role": "user", "content": question}, {"role": "assistant", "content": answer},
    ]
    request = json.loads(request_json)
    assert request["request"]["instructions"] == "Use Python 3.14"
    context = request["context"]
    assert context["binding"] == {"project_scope": "catalogue", "session_scope": "release",
                                  "authority_revision": 2}
    assert context["request"]["instructions"] == "Use Python 3.14"
    assert context["origins"] == ["governing", "selected", "current_input"]
    rule, evidence, prompt = context["provenance"]
    assert rule["source"]["revision"] == "2" and prompt["source"]["scope"] == "release"
    assert evidence["source"] == expected and (evidence["start"], evidence["end"]) == (4, 15)


def test_source_page_preserves_scope_with_host_text_adapter(encoded_database, installed_host):
    store = EvidenceStore(encoded_database, allowed_scopes=["old\r\nnotes", "old\nnotes"])
    store.archive([
        record(scope="old\r\nnotes", key="a"),
        record(scope="old\nnotes", key="hidden"),
        record(scope="old\r\nnotes", key="z"),
        record(scope="old\nnotes", key="later-private"),
    ])
    before = sqlite_snapshot(encoded_database)
    installed_host(r'''
import sqlite3
sqlite3.register_adapter(str, lambda text: text.replace("\r\n", "\n"))
reader = EvidenceStore(sys.argv[1], allowed_scopes=["old\r\nnotes"])
first = reader.source_page("old\r\nnotes", limit=1, max_metadata_bytes=100)
assert first == {"rows": (Source("old\r\nnotes", "a", "1", "assistant"),),
                 "upper_id": 3, "next_after_id": 1, "exhausted": False}
second = reader.source_page("old\r\nnotes", limit=1, max_metadata_bytes=100,
                            after_id=first["next_after_id"], upper_id=first["upper_id"])
assert second == {"rows": (Source("old\r\nnotes", "z", "1", "assistant"),),
                  "upper_id": 3, "next_after_id": None, "exhausted": True}
''', encoded_database)
    assert sqlite_snapshot(encoded_database) == before


def test_source_page_metadata_budget_and_validation_are_payload_free(encoded_database):
    path = encoded_database
    source = Source("\u4e2d", "k\U0001f642", "10", "u-e\u0301")
    store = EvidenceStore(path, allowed_scopes=["\u4e2d"])
    later = replace(source, revision="11")
    store.archive([Record(source, "body"), Record(later, "later")])
    before = sqlite_snapshot(path)
    exact = 3 + 5 + 2 + 5
    page = store.source_page(source.scope, limit=2, max_metadata_bytes=2 * exact - 1)
    assert page == {"rows": (source,), "next_after_id": 1, "upper_id": 2, "exhausted": False}
    cursor = {"after_id": page["next_after_id"], "upper_id": page["upper_id"]}
    with pytest.raises(ValueError, match="^source page exceeds max_metadata_bytes$"):
        store.source_page(source.scope, limit=2, max_metadata_bytes=exact - 1, **cursor)
    assert store.source_page(source.scope, limit=2, max_metadata_bytes=exact, **cursor) == {
        "rows": (later,), "next_after_id": None, "upper_id": 2, "exhausted": True,
    }
    assert store.source_page(source.scope, limit=2, max_metadata_bytes=2 * exact)["rows"] == (source, later)
    for name, value in (("limit", 0), ("max_metadata_bytes", -1),
                        ("after_id", -1), ("upper_id", -1)):
        for invalid in (value, True, 1.0):
            kwargs = {"limit": 1, "max_metadata_bytes": exact, name: invalid}
            with pytest.raises(ValueError, match=f"^{name} must be a .* integer$"):
                store.source_page(source.scope, **kwargs)
    denied = EvidenceStore(path, allowed_scopes=[])
    with pytest.raises(ScopeDeniedError, match="^source scope is not allowed$"):
        denied.source_page(source.scope, limit=1, max_metadata_bytes=exact, **cursor)
    assert sqlite_snapshot(path) == before


def test_source_page_uses_one_snapshot(tmp_path, monkeypatch):
    import plaino.evidence_store as evidence_store

    path = tmp_path / "page-snapshot.sqlite"
    store = EvidenceStore(path, allowed_scopes=["archive"])
    records = (record("bad body", key="a"), record("later", key="b"))
    store.archive(records)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("PRAGMA journal_mode = WAL")
    measure = evidence_store._stored_fields_size
    committed = []

    def measure_with_commit(*args):
        size = measure(*args)
        if not committed:
            with closing(sqlite3.connect(path)) as db, db:
                db.execute("UPDATE plaino_evidence_records SET role='user' WHERE source_key='b'")
                db.execute("INSERT INTO plaino_evidence_records VALUES (?, ?, ?, ?, ?)",
                           ("archive", "new", "1", "user", "new body"))
            committed.append(True)
        return size

    with monkeypatch.context() as patch:
        patch.setattr(evidence_store, "_stored_fields_size", measure_with_commit)
        page = store.source_page("archive", limit=2, max_metadata_bytes=100)
    assert committed == [True]
    assert page["rows"] == tuple(item.source for item in records)
    assert page["upper_id"] == 2
    fresh = store.source_page("archive", limit=10, max_metadata_bytes=1000)
    assert fresh["rows"][1].role == "user" and fresh["rows"][-1].key == "new"


def test_source_page_does_not_read_bodies(tmp_path, monkeypatch):
    valid_path = tmp_path / "page-body.sqlite"
    valid_store = EvidenceStore(valid_path, allowed_scopes=["archive"])
    valid_store.archive([record("body")])
    connect = sqlite3.connect

    def metadata_connection(*args, **kwargs):
        db = connect(*args, **kwargs)

        def deny_body(action, table, column, *rest):
            if action == sqlite3.SQLITE_READ and column == "original_text":
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        db.set_authorizer(deny_body)
        return db

    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", metadata_connection)
        assert valid_store.source_page("archive", limit=1, max_metadata_bytes=100)["rows"]


def test_sources_fresh_process_reopen_and_bounded_request(tmp_path):
    path = tmp_path / "evidence.sqlite"
    child('''
        import sys
        from plaino.context import Record, Source
        from plaino.evidence_store import EvidenceStore
        store = EvidenceStore(sys.argv[1], allowed_scopes=["archive", "private"])
        store.archive([
            Record(Source("archive", "unknown", "10", "assistant"), "omit|Publish drafts?|tail"),
            Record(Source("archive", "unknown", "2", "user"), "Keep drafts private."),
            Record(Source("private", "unknown", "1", "user"), "Do not acquire."),
        ])
    ''', tmp_path, path)
    before = sqlite_snapshot(path)
    output = child('''
        import json, sys
        from dataclasses import asdict
        from plaino.context import assemble
        from plaino.context_request import prepare_context_request
        from plaino.evidence_store import EvidenceStore
        store = EvidenceStore(sys.argv[1], allowed_scopes=["archive"])
        pins = store.sources("archive", max_sources=2, max_metadata_bytes=100)
        assert [pin.revision for pin in pins] == ["10", "2"]
        quote = store.select(pins[0], start=5, end=20, max_selected_bytes=15)
        context = assemble("chat", selected=[quote], max_items=1, max_bytes=15)
        request = prepare_context_request("chat", context, model="example", max_items=1, max_bytes=1000)
        print(json.dumps({"quote": asdict(quote), "payload": request.payload}))
    ''', tmp_path, path)
    assert json.loads(output) == {
        "quote": {"source": {"scope": "archive", "key": "unknown", "revision": "10", "role": "assistant"},
                  "start": 5, "end": 20, "text": "Publish drafts?"},
        "payload": {
            "model": "example", "instructions": "",
            "input": [{"role": "user", "content": [{"type": "input_text", "text":
                '{"kind":"evidence","source":{"scope":"archive","key":"unknown",'
                '"revision":"10","role":"assistant"},"start":5,"end":20,"text":"Publish drafts?"}'}]}],
        },
    }
    assert sqlite_snapshot(path) == before


def test_installed_wheel_runs_documented_browse_select_request(tmp_path):
    root = Path(__file__).resolve().parents[1]
    wheels = tmp_path / "wheels"
    target = tmp_path / "installed"

    def run(*args):
        result = subprocess.run(
            [sys.executable, "-B", *map(str, args)], cwd=tmp_path,
            capture_output=True, text=True, encoding="utf-8", timeout=120,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        return result.stdout

    run("-m", "pip", "wheel", "--no-index", "--no-deps", "--no-build-isolation",
        "--wheel-dir", wheels, root)
    wheel, = wheels.glob("*.whl")
    run("-m", "pip", "install", "--no-index", "--no-deps", "--target", target, wheel)
    guide = (root / "docs/evidence-store.md").read_text(encoding="utf-8")
    example = guide.split("## Browse pins before selecting original text", 1)[1].split(
        "```python\n", 1,
    )[1].split("```", 1)[0]
    output = run("-I", "-X", "utf8", "-c", textwrap.dedent('''
        import json, sys
        from pathlib import Path
        sys.path.insert(0, sys.argv[1])
        import plaino.evidence_store as module
        exec(sys.argv[2])
        print(json.dumps({"module": str(Path(module.__file__).resolve()),
                          "payload": request.payload,
                          "pins": [[p.scope, p.key, p.revision, p.role] for p in pins],
                          "range": [quote.start, quote.end]}))
    '''), target, example)
    result = json.loads(output)
    assert Path(result["module"]).is_relative_to(target)
    assert result["pins"] == [
        ["earlier-chat", "storage-notes", "10", "assistant"],
        ["earlier-chat", "storage-notes", "2", "user"],
    ]
    assert result["range"] == [5, 20]
    assert result["payload"] == {
        "model": "example", "instructions": "",
        "input": [{"role": "user", "content": [{"type": "input_text", "text":
            '{"kind":"evidence","source":{"scope":"earlier-chat","key":"storage-notes",'
            '"revision":"10","role":"assistant"},"start":5,"end":20,"text":"Publish drafts?"}'}]}],
    }


def test_scoped_records_rebuild_real_index_after_process_restart(tmp_path):
    path = tmp_path / "evidence.sqlite"
    child('''
        import sys
        from plaino.context import Record, Source
        from plaino.evidence_store import EvidenceStore
        store = EvidenceStore(sys.argv[1], allowed_scopes=["project", "private"])
        assert store.archive([
            Record(Source("project", "z-notes", "opaque", "assistant"), "Grow tomatoes."),
            Record(Source("project", "deployment", "r2", "user"),
                   "Falcon timeout is 30 seconds, only for staging."),
            Record(Source("private", "deployment", "r3", "user"), "Falcon timeout is private."),
            Record(Source("project", "deployment", "r1", "user"), "Falcon timeout is 10 seconds."),
        ]) == 4
    ''', tmp_path, path)
    before = sqlite_snapshot(path)
    output = child('''
        import json, sys
        from dataclasses import asdict, replace
        from plaino.context import Record, Source
        from plaino.evidence_store import EvidenceStore
        from plaino.retrieval import LexicalIndex, RetrievalLimits, RetrievalQuery, retrieve
        store = EvidenceStore(sys.argv[1], allowed_scopes=["project"])
        records = store.records("project", max_records=3, max_archive_bytes=1000)
        assert records == (
            Record(Source("project", "deployment", "r1", "user"), "Falcon timeout is 10 seconds."),
            Record(Source("project", "deployment", "r2", "user"),
                   "Falcon timeout is 30 seconds, only for staging."),
            Record(Source("project", "z-notes", "opaque", "assistant"), "Grow tomatoes."),
        )
        limits = RetrievalLimits(3, 1000, 10, 10, 1000)
        index = LexicalIndex()
        index.rebuild(records, limits=limits)
        query = RetrievalQuery("Falcon timeout", ("project",), "all", limits)
        historical = retrieve(records, query, index)
        current = replace(query, revision_policy="current")
        assert retrieve(records, current, index).passages == ()
        # The caller can explicitly designate either opaque revision as current.
        assert retrieve(records, replace(current, pins=(records[0].source,)), index).passages == (
            historical.passages[0],
        )
        assert retrieve(records, replace(current, pins=(records[1].source,)), index).passages == (
            historical.passages[1],
        )
        for passage in historical.passages:
            assert store.select(passage.source, start=passage.start, end=passage.end) == passage
        print(json.dumps([asdict(passage) for passage in historical.passages]))
    ''', tmp_path, path)
    assert json.loads(output) == [
        {"source": {"scope": "project", "key": "deployment", "revision": "r1", "role": "user"},
         "start": 0, "end": 29, "text": "Falcon timeout is 10 seconds."},
        {"source": {"scope": "project", "key": "deployment", "revision": "r2", "role": "user"},
         "start": 0, "end": 47, "text": "Falcon timeout is 30 seconds, only for staging."},
    ]
    assert sqlite_snapshot(path) == before


def test_records_limits_count_utf8_metadata_and_empty_text_without_mutation(encoded_database):
    path = encoded_database
    original = Record(Source("\u4e2d", "k\U0001f642", "r-\u00e9", "u-e\u0301"),
                      "\u00e9\U0001f642e\u0301\x00\r\n")
    empty = Record(Source("\u4e2d", "z", "opaque", "user"), "")
    store = EvidenceStore(path, allowed_scopes=["\u4e2d", "empty", "private"])
    store.archive([record(scope="private"), original])
    # Literal UTF-8 oracle: scope 3 + key 5 + revision 4 + role 5 + text 12 = 29.
    before = sqlite_snapshot(path)
    assert store.records("empty", max_records=0, max_archive_bytes=0) == ()
    assert store.records("\u4e2d", max_records=1, max_archive_bytes=29) == (original,)
    sentinel = object()
    for count, size, message in [(0, 29, "archive exceeds max_records"),
                                 (1, 0, "archive exceeds max_archive_bytes"),
                                 (1, 28, "archive exceeds max_archive_bytes")]:
        result = sentinel
        with pytest.raises(ValueError) as caught:
            result = store.records("\u4e2d", max_records=count, max_archive_bytes=size)
        assert str(caught.value) == message
        assert result is sentinel
    assert store.records("\u4e2d", max_records=1, max_archive_bytes=29) == (original,)
    assert sqlite_snapshot(path) == before

    store.archive([empty])
    before = sqlite_snapshot(path)
    # Empty text still costs scope 3 + key 1 + revision 6 + role 4 = 14 bytes.
    for count, size, message in [(1, 43, "archive exceeds max_records"),
                                 (2, 42, "archive exceeds max_archive_bytes")]:
        result = sentinel
        with pytest.raises(ValueError) as caught:
            result = store.records("\u4e2d", max_records=count, max_archive_bytes=size)
        assert str(caught.value) == message
        assert result is sentinel
    assert store.records("\u4e2d", max_records=2, max_archive_bytes=43) == (original, empty)
    reopened = EvidenceStore(path, allowed_scopes=["\u4e2d"])
    assert reopened.records("\u4e2d", max_records=2, max_archive_bytes=43) == (original, empty)
    assert sqlite_snapshot(path) == before


def test_records_use_binary_key_then_opaque_revision_order(tmp_path):
    store = EvidenceStore(tmp_path / "evidence.sqlite", allowed_scopes=["archive"])
    values = (record("second", key="a", revision="2"), record("last", key="z"),
              record("first", key="a", revision="10", role="user"), record("capital", key="A"))
    store.archive(values)
    assert store.records("archive", max_records=4, max_archive_bytes=1000) == (
        values[3], values[2], values[0], values[1],
    )


@pytest.mark.parametrize("count,size,prefix,category", [
    (0, 0, False, "max_records"),
    (1, 0, False, "max_archive_bytes"),
    (1, 1024, False, "max_archive_bytes"),
    (1, 1024, True, "max_records"),
    (2, 1024, True, "max_archive_bytes"),
])
def test_records_reject_large_original_before_payload_allocation(
    encoded_database, count, size, prefix, category,
):
    path = encoded_database
    large = record("A" * 8_388_608, key="z")
    originals = (record("small", key="a"), large) if prefix else (large,)
    writer = EvidenceStore(path, allowed_scopes=["archive"])
    writer.archive(originals)
    before = sqlite_snapshot(path)
    reader = EvidenceStore(path, allowed_scopes=["archive"])
    # Trace only the public read, excluding fixture construction and SQLite's
    # native page cache. A rejected 8 MiB body must not become a Python payload.
    tracemalloc.start()
    try:
        with pytest.raises(ValueError) as caught:
            reader.records("archive", max_records=count, max_archive_bytes=size)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert str(caught.value) == f"archive exceeds {category}"
    assert peak < 512 * 1024, f"rejected original allocated {peak} Python bytes"
    assert reader.records("archive", max_records=2, max_archive_bytes=8_389_608) == originals
    assert sqlite_snapshot(path) == before


@pytest.mark.parametrize("field", ["key", "revision", "role"])
def test_records_bound_rejected_metadata_allocation(encoded_database, field):
    source = replace(record().source, **{field: "A" * 2_097_152})
    original = Record(source, "small")
    store = EvidenceStore(encoded_database, allowed_scopes=["archive"])
    store.archive([original])
    tracemalloc.start()
    try:
        with pytest.raises(ValueError, match="^archive exceeds max_archive_bytes$"):
            store.records("archive", max_records=1, max_archive_bytes=1024)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 512 * 1024, f"rejected metadata allocated {peak} Python bytes"
    assert store.records("archive", max_records=1, max_archive_bytes=2_098_152) == (original,)


def test_records_count_unicode_across_streaming_boundaries(encoded_database):
    original = record("a" * 4095 + "\U0001f642e\u0301\x00")
    store = EvidenceStore(encoded_database, allowed_scopes=["archive"])
    store.archive([original])
    before = sqlite_snapshot(encoded_database)
    # Body: 4095 + 4 + 1 + 2 + 1 = 4103 UTF-8 bytes; metadata: 7 + 4 + 1 + 9.
    # The supplementary scalar crosses both a UTF-8 and a UTF-16 chunk boundary.
    with pytest.raises(ValueError, match="^archive exceeds max_archive_bytes$"):
        store.records("archive", max_records=1, max_archive_bytes=4123)
    assert store.records("archive", max_records=1, max_archive_bytes=4124) == (original,)
    assert sqlite_snapshot(encoded_database) == before


@pytest.fixture
def installed_host(installed_cli, tmp_path):
    _, target = installed_cli
    root = Path(__file__).resolve().parents[1]
    assert not tmp_path.resolve().is_relative_to(root)
    assert not target.resolve().is_relative_to(root)
    bootstrap = f'''
import json, sys
from pathlib import Path
sys.path.insert(0, {str(target)!r})
from plaino import evidence_store
assert Path(evidence_store.__file__).resolve().is_relative_to(sys.path[0])
from plaino.context import Passage, Source
from plaino.evidence_store import EvidenceStore, StaleSourceError
'''

    def run(script, *args):
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-W", "error", "-c", bootstrap + script, *args],
            cwd=tmp_path, capture_output=True, encoding="utf-8", timeout=30,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert result.stderr == ""
        return result.stdout.strip()

    return run


def review_cli(installed_host, *args):
    return installed_host('''
import os, runpy
os.environ["REVIEW_KEY"] = "loopback-fixture"
runpy.run_module("plaino.cli", run_name="__main__")
''', "--durable-stream", "--state", "chat.sqlite", "--session-id", "review", *args)


def test_installed_capture_preserves_line_endings_in_reopened_chat(tmp_path, installed_host, provider):
    endpoint, posts, replies = provider
    project = tmp_path / "project"
    project.mkdir()
    live = project / "ci.txt"
    raw = b"CI\r\n3.13!\r\n"
    live.write_bytes(raw)
    receipt = installed_host(r'''
from contextlib import closing
from dataclasses import asdict
import sqlite3
from plaino.file_memory import FileSelection, acquire_files
from plaino.file_tools import ScopedFiles

sqlite3.register_adapter(str, lambda text: text.replace("\r\n", "\n"))
files = ScopedFiles("project", max_read_bytes=128)
selection = FileSelection("ci.txt", files.inspect_file("ci.txt")["source"]["revision"])
store = EvidenceStore("old.sqlite", allowed_scopes=["old"])
pin, = acquire_files(files, store, scope="old", selections=(selection,), max_files=1, max_archive_bytes=128)
with closing(sqlite3.connect(":memory:")) as host:
    assert host.execute("SELECT ?", ("one\r\ntwo",)).fetchone() == ("one\ntwo",)
print(json.dumps(asdict(pin)))
''')
    pin = Source("old", "ci.txt", "sha256:" + sha256(raw).hexdigest(), "tool")
    assert json.loads(receipt) == asdict(pin)
    with closing(sqlite3.connect(tmp_path / "old.sqlite")) as db:
        assert db.execute("""SELECT scope, source_key, revision, role, typeof(original_text), hex(original_text)
                             FROM plaino_evidence_records""").fetchall() == [
            ("old", "ci.txt", pin.revision, "tool", "text", "43490D0A332E3133210D0A")]

    rules = tmp_path / "rules.sqlite"
    adopt_cli_rule(rules, "Use Python 3.13")
    options = ("--model", "review-model", "--base-url", endpoint, "--api-key-env", "REVIEW_KEY",
               "--governing-state", "rules.sqlite", "--project-scope", "catalogue")
    assert posts == []
    replies.append(sse_reply(sse_wire(stream_events("Ready."))))
    assert review_cli(installed_host, *options, "Start review.") == "Ready."
    assert len(posts) == 1
    live.write_bytes(b"CI\r\n3.14!\r\n")
    adopt_cli_rule(rules, "Use Python 3.14")
    installed_host(r'''
from plaino.context import Record
pin = Source(**json.loads(sys.argv[1]))
digest = pin.revision.removeprefix("sha256:")
store = EvidenceStore("old.sqlite", allowed_scopes=["old"])
assert store.get(pin) == Record(pin, "CI\r\n3.13!\r\n")
assert store.select(pin, start=4, end=8, max_selected_bytes=4, expected_sha256=digest) == Passage(pin, 4, 8, "3.13")
assert store.select_lines(pin, start_line=2, end_line=2, max_selected_bytes=7,
                          expected_sha256=digest) == Passage(pin, 4, 11, "3.13!\r\n")
''', receipt)
    assert len(posts) == 1

    def echo_quote(handler):
        envelope = json.loads(posts[-1]["body"]["input"][0]["content"][0]["text"])
        sse_reply(sse_wire(stream_events("Quote: " + envelope["text"])))(handler)

    replies.append(echo_quote)
    question = "Which version did we review?"
    selection = {**asdict(pin), "start": 4, "end": 8}
    output = review_cli(installed_host, *options, "--evidence-archive", "old.sqlite", "--evidence-scope", "old",
                        "--archive-evidence", json.dumps(selection), "--max-evidence-bytes", "4", question)
    print(output)
    assert output == "Quote: 3.13"
    assert [post["path"] for post in posts] == ["/v1/responses"] * 2

    def message(role, text):
        return {"role": role, "content": [{"type": "input_text", "text": text}]}

    envelope = json.dumps({"kind": "evidence", "source": asdict(pin), "start": 4, "end": 8,
                           "text": "3.13"}, separators=(",", ":"))
    first = message("user", "Start review.")
    assert [post["body"] for post in posts] == [
        {"model": "review-model", "stream": True, "instructions": "Use Python 3.13", "input": [first]},
        {"model": "review-model", "stream": True, "instructions": "Use Python 3.14",
         "input": [message("user", envelope), first, message("assistant", "Ready."), message("user", question)]},
    ]
    with closing(sqlite3.connect(tmp_path / "chat.sqlite")) as db:
        rows = db.execute("SELECT response_json FROM turns WHERE session_id='review' ORDER BY rowid").fetchall()
    assert [json.loads(publication)["messages"] for publication, in rows] == [
        [{"role": "user", "content": "Start review."}, {"role": "assistant", "content": "Ready."}],
        [{"role": "user", "content": question}, {"role": "assistant", "content": "Quote: 3.13"}],
    ]


@pytest.fixture
def review_session(tmp_path, installed_host, provider):
    project = tmp_path / "project"
    project.mkdir()
    raw = b'{"python":"3.13","tail":"private tail' + b"x" * 131072 + b'"}'
    live = project / "ci.json"
    live.write_bytes(raw)
    receipt = installed_host('''
from dataclasses import asdict
from plaino.file_memory import FileSelection, acquire_files
from plaino.file_tools import ScopedFiles

files = ScopedFiles("project", max_read_bytes=200000)
selection = FileSelection("ci.json", files.inspect_file("ci.json")["source"]["revision"])
archive = EvidenceStore("saved.sqlite", allowed_scopes=["old"])
pin, = acquire_files(files, archive, scope="old", selections=(selection,), max_files=1, max_archive_bytes=200000)
print(json.dumps(asdict(pin)))
''')
    pin = Source(**json.loads(receipt))
    assert pin == Source("old", "ci.json", "sha256:" + sha256(raw).hexdigest(), "tool")
    live.unlink()
    rules = tmp_path / "rules.sqlite"
    adopt_cli_rule(rules, "Use Python 3.13")
    options = ("--model", "review-model", "--base-url", provider[0], "--api-key-env", "REVIEW_KEY",
               "--governing-state", "rules.sqlite", "--project-scope", "catalogue")
    provider[2].append(sse_reply(sse_wire(stream_events("Ready."))))
    assert review_cli(installed_host, *options, "Begin review.") == "Ready."
    assert len(provider[1]) == 1
    assert provider[1][0]["body"]["instructions"] == "Use Python 3.13"
    adopt_cli_rule(rules, "Use Python 3.14")
    return pin, raw, options


def compare_archived_version(installed_host, pin, archive, endpoint):
    return installed_host('''
from plaino.context_budget import OptionalEvidence
from plaino.conversation_context import ConversationBinding, prepare_conversation_context
from plaino.governing_state import GoverningStore
from plaino.responses import ResponsesClient
from plaino.session import TurnRunner, prepare_conversation_history
from plaino.store import TurnStore

receipt, archive, endpoint = sys.argv[1:]
pin = Source(**json.loads(receipt))
reader = EvidenceStore(archive, allowed_scopes=["old"])
try:
    quote = reader.select(pin, start=11, end=15, max_selected_bytes=4,
                          expected_sha256=pin.revision.removeprefix("sha256:"))
except StaleSourceError as error:
    print(type(error).__name__, str(error))
else:
    authority = GoverningStore("rules.sqlite", read_only=True).load("catalogue")
    prompt = "Compare versions."
    with TurnStore("chat.sqlite") as turns:
        history = prepare_conversation_history(turns.messages("review"))
        recent = tuple(Passage(Source("review", f"message-{index}", "published", message["role"]),
                               0, len(message["content"]), message["content"])
                       for index, message in enumerate(history))
        prepared = prepare_conversation_context(
            ConversationBinding("catalogue", "review", authority.revision), authority=authority,
            current_input=Passage(Source("review", "question", "1", "user"), 0, len(prompt), prompt),
            recent=recent, selected=(OptionalEvidence(quote),), model="review-model",
            max_items=5, max_bytes=128, max_request_bytes=4096,
        )
        runner = TurnRunner(ResponsesClient(endpoint, timeout=5), store=turns)
        result = runner.run("review", prompt, model="review-model", prepared_context=prepared, authority=authority)
        print(result.messages[-1]["content"])
''', json.dumps(asdict(pin)), archive, endpoint)


def test_installed_verified_range_in_reopened_governed_chat(tmp_path, installed_host, provider, review_session):
    pin, _, options = review_session
    endpoint, posts, replies = provider
    answer = "Archived 3.13; current 3.14."
    replies.extend([completed(answer, response_id="comparison"), sse_reply(sse_wire(stream_events(answer)))])
    assert compare_archived_version(installed_host, pin, "saved.sqlite", endpoint) == answer
    output = review_cli(installed_host, *options, "Repeat the comparison.")
    print(output)
    assert output == answer
    assert [post["path"] for post in posts] == ["/v1/responses"] * 3

    def message(role, text):
        return {"role": role, "content": [{"type": "input_text", "text": text}]}

    envelope = json.dumps({"kind": "evidence", "source": asdict(pin), "start": 11, "end": 15,
                           "text": "3.13"}, separators=(",", ":"))
    history = [message("user", "Begin review."), message("assistant", "Ready.")]
    prompt = message("user", "Compare versions.")
    request = {"model": "review-model", "instructions": "Use Python 3.14",
               "input": [message("user", envelope), *history, prompt]}
    assert [post["body"] for post in posts] == [
        {"model": "review-model", "stream": True, "instructions": "Use Python 3.13", "input": history[:1]},
        {**request, "stream": False},
        {**request, "stream": True, "input": [*history, prompt, message("assistant", answer),
                                              message("user", "Repeat the comparison.")]},
    ]
    with closing(sqlite3.connect(tmp_path / "chat.sqlite")) as db:
        rows = db.execute("""SELECT request_json, response_json FROM turns
                             WHERE session_id='review' ORDER BY rowid""").fetchall()
        assert db.execute("SELECT count(*) FROM effects WHERE result_json IS NULL").fetchone() == (0,)
    assert len(rows) == 3 and all(publication for _, publication in rows)
    assert all("private tail" not in proposal for proposal, _ in rows)
    first, middle, last = [json.loads(proposal) for proposal, _ in rows]
    assert first["context"]["binding"]["authority_revision"] == 1
    assert last["request"] == posts[-1]["body"]
    context = middle["context"]
    assert middle["request"] == context["request"] == request
    assert context["binding"] == {"project_scope": "catalogue", "session_scope": "review", "authority_revision": 2}
    assert context["origins"] == ["governing", "selected", "recent", "recent", "current_input"]
    assert context["provenance"][0]["source"] == asdict(Source("catalogue", "storage", "2", "user"))
    assert context["provenance"][1] == {
        "item_index": 1, "kind": "evidence", "source": asdict(pin), "start": 11, "end": 15,
        "request_path": ["input", 0, "content", 0, "text"], "request_start": 0, "request_end": len(envelope),
    }


def test_installed_stale_range_preserves_prior_cli_turn(tmp_path, installed_host, provider, review_session):
    pin, raw, _ = review_session
    endpoint, posts, _ = provider
    comparison = endpoint.removesuffix("/v1") + "/compare/v1"
    state = tmp_path / "chat.sqlite"
    rules = tmp_path / "rules.sqlite"
    journal = sqlite_snapshot(state)
    governing = sqlite_snapshot(rules)
    saved = (tmp_path / "saved.sqlite").read_bytes()
    for name, changed in (("version", raw.replace(b"3.13", b"3.99")), ("suffix", raw[:-3] + b'y"}')):
        archive = tmp_path / f"{name}.sqlite"
        substitute = EvidenceStore(archive, allowed_scopes=["old"])
        assert substitute.archive([Record(pin, changed.decode())]) == 1
        assert substitute.select(pin, start=11, end=15, max_selected_bytes=4).text == changed[11:15].decode()
        before = archive.read_bytes()
        result = compare_archived_version(installed_host, pin, archive, comparison)
        assert result == "StaleSourceError archived original does not match expected_sha256"
        assert archive.read_bytes() == before
        assert (tmp_path / "saved.sqlite").read_bytes() == saved
        assert sqlite_snapshot(state) == journal
        assert sqlite_snapshot(rules) == governing
    status = review_cli(installed_host, "--state-status")
    print(status)
    turn, = json.loads(status)["turns"]
    assert turn["status"] == "published"
    assert [post["path"] for post in posts] == ["/v1/responses"]
    assert sqlite_snapshot(state) == journal
    with closing(sqlite3.connect(state)) as db:
        assert db.execute("SELECT count(*) FROM turns WHERE session_id='review'").fetchone() == (1,)
        assert db.execute("SELECT count(*) FROM effects WHERE result_json IS NULL").fetchone() == (0,)


@pytest.fixture
def saved_notes(tmp_path, installed_host):
    root = tmp_path / "project"
    root.mkdir()
    live = root / "notes.txt"
    raw = b"Use Python 3.13\r\n" * 2 + b"private tail"
    live.write_bytes(raw)
    digest = sha256(raw).hexdigest()
    rules = tmp_path / "rules.sqlite"
    adopt_cli_rule(rules, "Use Python 3.13")
    receipt = installed_host('''
from dataclasses import asdict
from plaino.file_memory import FileSelection, acquire_files
from plaino.file_tools import ScopedFiles

files = ScopedFiles("project")
selection = FileSelection("notes.txt", files.inspect_file("notes.txt")["source"]["revision"])
archive = EvidenceStore("saved.sqlite", allowed_scopes=["old"])
pin, = acquire_files(files, archive, scope="old", selections=(selection,), max_files=1, max_archive_bytes=512)
print(json.dumps(asdict(pin)))
''')
    pin = Source(**json.loads(receipt))
    assert pin == Source("old", "notes.txt", "sha256:" + digest, "tool")
    assert live.read_bytes() == raw
    with closing(sqlite3.connect(tmp_path / "saved.sqlite")) as db:
        assert db.execute("SELECT CAST(original_text AS BLOB) FROM plaino_evidence_records").fetchall() == [(raw,)]
    live.write_bytes(b"Use Python 3.14")
    adopt_cli_rule(rules, "Use Python 3.14")
    return pin, digest


def compare_notes(tmp_path, installed_host, saved_notes, provider, archive, lane):
    from plaino.governing_state import GoverningStore

    pin, digest = saved_notes
    rules = GoverningStore(tmp_path / "rules.sqlite", read_only=True)
    before = rules.load("catalogue")
    assert before.revision == 2
    saved = (tmp_path / "saved.sqlite").read_bytes()
    selected = archive.read_bytes()
    endpoint = provider[0].removesuffix("/v1") + f"/{lane}/v1"
    outcome = installed_host('''
from plaino.context_budget import OptionalEvidence
from plaino.conversation_context import ConversationBinding, prepare_conversation_context
from plaino.file_tools import register_file_tools
from plaino.governing_state import GoverningStore
from plaino.responses import ResponsesClient
from plaino.session import ToolObservations, TurnRunner
from plaino.store import TurnStore
from plaino.tools import ToolRegistry

archive, receipt, digest, state, endpoint = sys.argv[1:]
pin = Source(**json.loads(receipt))
reader = EvidenceStore(archive, allowed_scopes=["old"])
authority = GoverningStore("rules.sqlite", read_only=True).load("catalogue")
observations = ToolObservations()
tools = ToolRegistry(observe=observations)
register_file_tools(tools, allowed_root="project", max_read_bytes=15)
with TurnStore(state) as turns:
    turns.create_session("review")
    runner = TurnRunner(ResponsesClient(endpoint, timeout=5), tools, turns, tool_observations=observations)
    try:
        quote = reader.select_lines(pin, start_line=2, end_line=2, max_selected_bytes=17, expected_sha256=digest)
    except StaleSourceError as error:
        assert observations.events() == []
        print(type(error).__name__, str(error))
    else:
        assert quote == Passage(pin, 17, 34, "Use Python 3.13\\r\\n")
        prompt = "Compare versions."
        prepared = prepare_conversation_context(
            ConversationBinding("catalogue", "review", authority.revision), authority=authority,
            current_input=Passage(Source("review", "question", "1", "user"), 0, len(prompt), prompt),
            selected=(OptionalEvidence(quote),), model="comparison", max_items=3, max_bytes=100,
            max_request_bytes=4096,
        )
        result = runner.run("review", prompt, model="comparison", prepared_context=prepared, authority=authority)
        assert [event["phase"] for event in observations.events()] == ["attempted", "completed"]
        print(result.messages[-1]["content"])
''', archive, json.dumps(asdict(pin)), digest, f"{lane}.sqlite", endpoint)
    assert rules.load("catalogue") == before
    assert (tmp_path / "project/notes.txt").read_bytes() == b"Use Python 3.14"
    assert (tmp_path / "saved.sqlite").read_bytes() == saved
    assert archive.read_bytes() == selected
    print(outcome)
    return outcome


def test_installed_archived_line_comparison(tmp_path, installed_host, saved_notes, provider):
    pin, digest = saved_notes
    _, posts, replies = provider
    rule = "Use Python 3.14"
    prompt = "Compare versions."
    answer = "Archived 3.13; current 3.14"
    envelope = ('{"kind":"evidence","source":{"scope":"old","key":"notes.txt","revision":"sha256:'
                + digest + '","role":"tool"},"start":17,"end":34,"text":"Use Python 3.13\\r\\n"}')
    first = {"model": "comparison", "instructions": rule, "input": [
        {"role": "user", "content": [{"type": "input_text", "text": envelope}]},
        {"role": "user", "content": [{"type": "input_text", "text": prompt}]},
    ]}
    revision = "sha256:" + sha256(b"Use Python 3.14").hexdigest()
    arguments = {"path": "notes.txt", "revision": revision, "start": 0, "end": 15, "max_bytes": 15}
    call = {"type": "function_call", "id": "read-item", "call_id": "current-1",
            "name": "read_file", "arguments": json.dumps(arguments)}
    current = {"kind": "evidence", "source": {"path": "notes.txt", "revision": revision, "encoding": "utf-8",
                                              "bytes": 15, "characters": 15},
               "start": 0, "end": 15, "text": rule, "selected_bytes": 15}
    result = {"type": "function_call_output", "call_id": "current-1",
              "output": json.dumps(current, separators=(",", ":"))}
    second = {"model": "comparison", "instructions": rule, "previous_response_id": "inspect", "input": [result]}

    def checked_reply(expected, response):
        def send(handler):
            body = posts[-1]["body"]
            if (handler.path != "/compare/v1/responses" or "private tail" in json.dumps(body)
                    or body != {**expected, "tools": body.get("tools"), "stream": False}
                    or "read_file" not in [tool["name"] for tool in body["tools"]]):
                handler.send_error(400, "Unexpected comparison request")
                return
            payload = json.dumps(response).encode()
            handler.send_response(200)
            handler.send_header("Content-Type", "application/json")
            handler.send_header("Content-Length", str(len(payload)))
            handler.end_headers()
            handler.wfile.write(payload)
        return send

    question = {"id": "inspect", "object": "response", "status": "completed", "output": [call]}
    final = completed(answer, response_id="compared")
    replies.extend([checked_reply(first, question), checked_reply(second, final)])
    outcome = compare_notes(tmp_path, installed_host, saved_notes, provider, tmp_path / "saved.sqlite", "compare")
    assert outcome == answer
    assert [post["path"] for post in posts] == ["/compare/v1/responses"] * 2
    assert posts[0]["body"]["tools"] == posts[1]["body"]["tools"]
    with closing(sqlite3.connect(tmp_path / "compare.sqlite")) as db:
        (session, request, publication), = db.execute("SELECT session_id, request_json, response_json FROM turns")
        assert session == "review"
        assert "private tail" not in request
        assert db.execute("SELECT session_id, role, content FROM messages").fetchall() == [
            ("review", "assistant", publication)]
        assert db.execute("SELECT payload_json FROM events WHERE kind='published'").fetchall() == [(publication,)]
        effects = [(key, json.loads(action), json.loads(outcome)) for key, action, outcome in db.execute(
            "SELECT call_id, tool_call_json, result_json FROM effects ORDER BY rowid")]
    assert [action["type"] for _, action, _ in effects] == ["model_request", "function_call", "model_request"]
    assert effects[1] == ("current-1", call, result)
    assert json.loads(publication)["responses"] == [question, final]
    assert json.loads(publication)["messages"] == [
        {"role": "user", "content": prompt}, {"role": "assistant", "content": answer},
    ]
    provenance = []
    for index, (kind, source, start, end, path, text) in enumerate([
        ("instruction", Source("catalogue", "storage", "2", "user"), 0, 15, ["instructions"], rule),
        ("evidence", pin, 17, 34, ["input", 0, "content", 0, "text"], envelope),
        ("message", Source("review", "question", "1", "user"), 0, len(prompt), ["input", 1, "content", 0, "text"], prompt),
    ]):
        provenance.append({"item_index": index, "kind": kind, "source": asdict(source), "start": start, "end": end,
                           "request_path": path, "request_start": 0, "request_end": len(text)})
    assert json.loads(request) == {
        "schema": "plaino.session.proposal/1", "request": {**first, "tools": posts[0]["body"]["tools"]},
        "context": {"schema": "plaino.conversation.submission/1", "request": first, "provenance": provenance,
                    "binding": {"project_scope": "catalogue", "session_scope": "review", "authority_revision": 2},
                    "origins": ["governing", "selected", "current_input"]},
    }


def test_archived_line_tail_changed_before_comparison(tmp_path, installed_host, saved_notes, provider):
    pin, digest = saved_notes
    changed = tmp_path / "changed.sqlite"
    text = "Use Python 3.13\r\n" * 2 + "altered tail"
    assert EvidenceStore(changed, allowed_scopes=["old"]).archive([Record(pin, text)]) == 1
    outcome = compare_notes(tmp_path, installed_host, saved_notes, provider, changed, "rejected")
    assert outcome == "StaleSourceError archived original does not match expected_sha256"
    assert provider[1] == []
    with closing(sqlite3.connect(tmp_path / "rejected.sqlite")) as db:
        for table in ("turns", "effects", "messages"):
            assert db.execute(f"SELECT count(*) FROM {table}").fetchone() == (0,)
    (tmp_path / "project/notes.txt").unlink()
    copy = tmp_path / "copy.sqlite"
    copy.write_bytes((tmp_path / "saved.sqlite").read_bytes())
    assert EvidenceStore(copy, allowed_scopes=["old"]).select_lines(
        pin, start_line=2, end_line=2, max_selected_bytes=17, expected_sha256=digest,
    ) == Passage(pin, 17, 34, "Use Python 3.13\r\n")


def test_select_lines_physical_boundaries_and_utf8_allowance(encoded_database):
    store = EvidenceStore(encoded_database, allowed_scopes=["archive"])
    with closing(sqlite3.connect(encoded_database)) as db:
        encoding = db.execute("PRAGMA encoding").fetchone()[0]
    width = 4096 if encoding == "UTF-8" else 2048
    prefix = "a" * (width - 1) + "\r\n"
    window = "b" * (width - 2) + "\U0001f642e\u0301\r\x00\u2028\n\r\n"
    original = record(prefix + window + "last\r")
    store.archive([original])
    before = sqlite_snapshot(encoded_database)
    digest = sha256(original.text.encode()).hexdigest()
    size = len(window.encode())

    def quote(first, last, limit=size):
        return store.select_lines(original.source, start_line=first, end_line=last,
                                  max_selected_bytes=limit, expected_sha256=digest)

    start = len(prefix)
    end = start + len(window)
    assert quote(2, 4) == Passage(original.source, start, end, window)
    assert quote(4, 4, 2) == Passage(original.source, end - 2, end, "\r\n")
    assert quote(5, 5, 5) == Passage(original.source, end, end + 5, "last\r")
    with pytest.raises(StaleSourceError):
        store.select_lines(original.source, start_line=1, end_line=1, max_selected_bytes=start,
                           expected_sha256=sha256((original.text[:-1] + "\n").encode()).hexdigest())
    with pytest.raises(ValueError, match="max_selected_bytes"):
        quote(2, 4, size - 1)
    for first, last in ((1, 6), (6, 6), (3, 2), (0, 1), (True, 1), (1, 1.0)):
        with pytest.raises(ValueError):
            quote(first, last, 50000)
    assert sqlite_snapshot(encoded_database) == before


def test_select_lines_requires_explicit_digest_and_exact_pin(tmp_path):
    store = EvidenceStore(tmp_path / "records.sqlite", allowed_scopes=["archive"])
    original = record("\nnew", revision="opaque")
    empty = record("")
    store.archive([original, empty])
    digest = sha256(original.text.encode()).hexdigest()

    def quote(source, expected=digest, limit=3):
        return store.select_lines(source, start_line=2, end_line=2,
                                  max_selected_bytes=limit, expected_sha256=expected)

    assert quote(original.source) == Passage(original.source, 1, 4, "new")
    for invalid in (None, digest.upper(), digest[:-1], "sha256:" + digest, "g" * 64, digest + "\n"):
        with pytest.raises(ValueError, match="expected_sha256"):
            quote(original.source, invalid)
    for limit in (None, True, -1, 3.0, 0):
        with pytest.raises(ValueError, match="max_selected_bytes"):
            quote(original.source, limit=limit)
    with pytest.raises(ValueError, match="line count"):
        store.select_lines(empty.source, start_line=1, end_line=1, max_selected_bytes=0,
                           expected_sha256=sha256(b"").hexdigest())
    for field, error in (("scope", ScopeDeniedError), ("key", MissingSourceError),
                         ("role", SourceConflictError), ("revision", StaleSourceError)):
        with pytest.raises(error):
            quote(replace(original.source, **{field: "other"}))


def test_select_lines_does_not_recreate_moved_archive(tmp_path):
    path = tmp_path / "saved #1%20.sqlite"
    store = EvidenceStore(path, allowed_scopes=["archive"])
    original = record("first\r\nsecond\r\n")
    store.archive([original])
    before = path.read_bytes()

    def quote():
        return store.select_lines(original.source, start_line=2, end_line=2, max_selected_bytes=8,
                                  expected_sha256=sha256(original.text.encode()).hexdigest())

    assert quote() == Passage(original.source, 7, 15, "second\r\n")
    preserved = path.rename(tmp_path / "preserved.sqlite")
    with pytest.raises(sqlite3.OperationalError):
        quote()
    assert not path.exists()
    assert preserved.read_bytes() == before


@pytest.mark.parametrize("depth", [0, 3])
def test_select_lines_supports_extended_length_archive_path(tmp_path, depth):
    directory = tmp_path.joinpath(*(f"segment-{index}-" + "x" * 72 for index in range(depth)))
    directory.mkdir(parents=True, exist_ok=True)
    ordinary_path = directory / "saved #1%20.sqlite"
    path = "\\\\?\\" + str(ordinary_path) if os.name == "nt" else str(ordinary_path)
    store = EvidenceStore(path, allowed_scopes=["archive"])
    original = record("first\r\nsecond\r\n")
    store.archive([original])
    before = ordinary_path.read_bytes()

    assert store.select_lines(
        original.source, start_line=2, end_line=2, max_selected_bytes=8,
        expected_sha256=sha256(original.text.encode()).hexdigest(),
    ) == Passage(original.source, 7, 15, "second\r\n")

    preserved = ordinary_path.with_name("preserved.sqlite")
    ordinary_path.rename(preserved)
    with pytest.raises(sqlite3.OperationalError):
        store.select_lines(
            original.source, start_line=2, end_line=2, max_selected_bytes=8,
            expected_sha256=sha256(original.text.encode()).hexdigest(),
        )
    assert not ordinary_path.exists()
    assert preserved.read_bytes() == before


def test_select_lines_bounds_rejected_role_allocation(tmp_path):
    store = EvidenceStore(tmp_path / "saved.sqlite", allowed_scopes=["archive"])
    pin = record(role="tool").source
    store.archive([Record(replace(pin, role="x" * 4_194_304), "ok\n")])
    tracemalloc.start()
    try:
        with pytest.raises(SourceConflictError, match="pinned source role conflicts"):
            store.select_lines(pin, start_line=1, end_line=1, max_selected_bytes=3,
                               expected_sha256=sha256(b"ok\n").hexdigest())
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 512 * 1024, f"rejected role allocated {peak} Python bytes"


@pytest.mark.parametrize("expression", ["X'746f6f6c'", "'  '", "CAST(X'FF' AS TEXT)"])
def test_select_lines_distinguishes_invalid_stored_role_from_conflict(tmp_path, expression):
    path = tmp_path / "saved.sqlite"
    store = EvidenceStore(path, allowed_scopes=["archive"])
    original = record("ok\n", role="tool")
    store.archive([original])
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(f"UPDATE plaino_evidence_records SET role = {expression}")
    with pytest.raises(ValueError, match="^invalid stored evidence record$"):
        store.select_lines(original.source, start_line=1, end_line=1, max_selected_bytes=3,
                           expected_sha256=sha256(b"ok\n").hexdigest())


def test_select_lines_bounds_omitted_and_rejected_large_lines(encoded_database):
    store = EvidenceStore(encoded_database, allowed_scopes=["archive"])
    prefix = "x" * 4_194_304 + "\n" * 100_000
    original = record(prefix + "end")
    store.archive([original])
    digest = sha256(original.text.encode()).hexdigest()
    tracemalloc.start()
    try:
        quote = store.select_lines(original.source, start_line=100001, end_line=100001,
                                   max_selected_bytes=3, expected_sha256=digest)
        with pytest.raises(ValueError, match="max_selected_bytes"):
            store.select_lines(original.source, start_line=1, end_line=1,
                               max_selected_bytes=3, expected_sha256=digest)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 512 * 1024, f"line selection allocated {peak} Python bytes"
    assert quote == Passage(original.source, len(prefix), len(prefix) + 3, "end")


def test_bounded_select_reopens_large_original_with_bounded_python_allocation(encoded_database):
    path = encoded_database
    quote_text = "\U0001f642e\u0301\x00"
    # The supplementary scalar straddles a 4096-byte decoder input boundary in
    # UTF-8 and both UTF-16 byte orders. Caller-owned fixtures are not traced.
    original = record("a" * 4095 + quote_text + "z" * 8_388_608)
    writer = EvidenceStore(path, allowed_scopes=["archive"])
    writer.archive([original, record("newer revision", revision="2", role="user")])
    before = sqlite_snapshot(path)
    del writer  # Operations close their connections; reopen the persisted file.
    reader = EvidenceStore(path, allowed_scopes=["archive"])
    for start, end, allowance in ((4095, 4099, 8), (0, len(original.text), 8)):
        # Only the public bounded read is measured. SQLite's native page cache
        # is outside tracemalloc, as are all fixture construction and snapshots.
        tracemalloc.start()
        try:
            if start:
                quote = reader.select(original.source, start=start, end=end,
                                      max_selected_bytes=allowance)
            else:
                with pytest.raises(ValueError, match="^selection exceeds max_selected_bytes$"):
                    reader.select(original.source, start=start, end=end,
                                  max_selected_bytes=allowance)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert peak < 512 * 1024, f"bounded selection allocated {peak} Python bytes"
    assert quote == Passage(original.source, 4095, 4099, "\U0001f642e\u0301\x00")
    with pytest.raises(ValueError, match="^selection exceeds max_selected_bytes$"):
        reader.select(original.source, start=4095, end=4099, max_selected_bytes=7)
    assert reader.select(original.source, start=4097, end=4097,
                         max_selected_bytes=0) == Passage(original.source, 4097, 4097, "")
    assert reader.select(original.source, start=len(original.text), end=len(original.text),
                         max_selected_bytes=0).text == ""
    assert reader.get(original.source) == original
    assert reader.select(original.source, start=4095, end=4099) == quote
    assert sqlite_snapshot(path) == before


def test_verified_range_snapshot_and_space(encoded_database, monkeypatch):
    import plaino.evidence_store as evidence_store

    raw = b"a" * 4095 + b"\xf0\x9f\x99\x82e\xcc\x81\x00" + b"z" * 8_388_608
    digest = sha256(raw).hexdigest()
    original = record(raw.decode("utf-8"))
    EvidenceStore(encoded_database, allowed_scopes=["archive"]).archive([original])
    with closing(sqlite3.connect(encoded_database)) as db, db:
        assert db.execute("PRAGMA journal_mode = WAL").fetchone() == ("wal",)
    reader = EvidenceStore(encoded_database, allowed_scopes=["archive"])

    def read(limit, end=4099):
        return reader.select(original.source, start=4095, end=end, max_selected_bytes=limit,
                             expected_sha256=digest)

    expected = Passage(original.source, 4095, 4099, "\U0001f642e\u0301\x00")
    with pytest.raises(ValueError, match="^selection exceeds max_selected_bytes$"):
        read(7)
    assert read(None) == expected
    assert read(0, end=4095).text == ""

    def measure(stale):
        tracemalloc.start()
        try:
            if stale:
                with pytest.raises(StaleSourceError, match="^archived original does not match expected_sha256$"):
                    read(8)
            else:
                assert read(8) == expected
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        print(f"verified range stale={stale}: {peak} peak Python bytes")
        assert peak < 512 * 1024

    measure(False)
    decode = evidence_store._record
    changed = (raw[:-1] + b"!").decode("utf-8")

    def replace_suffix_after_pin(row):
        pin = decode(row)
        with closing(sqlite3.connect(encoded_database)) as writer, writer:
            writer.execute("UPDATE plaino_evidence_records SET original_text = ?", (changed,))
        return pin

    with monkeypatch.context() as patch:
        patch.setattr(evidence_store, "_record", replace_suffix_after_pin)
        end = len(original.text)
        assert reader.select(original.source, start=end - 1, end=end, max_selected_bytes=1,
                             expected_sha256=digest) == Passage(original.source, end - 1, end, "z")
    measure(True)
    with pytest.raises(StaleSourceError):
        read(0, end=4095)
    with pytest.raises(StaleSourceError):
        read(None)
    assert reader.select(original.source, start=4095, end=4099, max_selected_bytes=8) == expected
    with closing(sqlite3.connect(encoded_database)) as db:
        rows = db.execute("SELECT scope, source_key, revision, original_text FROM plaino_evidence_records")
        assert rows.fetchall() == [("archive", "note", "1", changed)]


def test_bounded_select_combining_sequences_across_chunks(encoded_database):
    store = EvidenceStore(encoded_database, allowed_scopes=["archive"])
    # Both a combining sequence across a UTF-16 chunk and a combining scalar
    # split across UTF-8 chunks preserve Python character offsets and spelling.
    for prefix in (2047, 4094):
        original = record("a" * prefix + "e\u0301\U0001f642|tail", key=str(prefix))
        store.archive([original])
        assert store.select(original.source, start=prefix, end=prefix + 3,
                            max_selected_bytes=7) == Passage(
            original.source, prefix, prefix + 3, "e\u0301\U0001f642",
        )
        with pytest.raises(ValueError, match="^selection exceeds max_selected_bytes$"):
            store.select(original.source, start=prefix, end=prefix + 3, max_selected_bytes=6)


def test_bounded_select_validates_outside_range_even_after_overflow(encoded_database):
    path = encoded_database
    original = record("a\n" + "a" * 12286)
    store = EvidenceStore(path, allowed_scopes=["archive"])
    store.archive([original])
    with closing(sqlite3.connect(path)) as db, db:
        encoding = db.execute("PRAGMA encoding").fetchone()[0]
        rowid = db.execute("SELECT rowid FROM plaino_evidence_records").fetchone()[0]
        with db.blobopen("plaino_evidence_records", "original_text", rowid) as blob:
            blob.seek(len(blob) - 2)
            # Invalid UTF-8 or an unpaired high surrogate in the file byte order.
            blob.write({"UTF-8": b"\xed\xa0", "UTF-16le": b"\x00\xd8",
                        "UTF-16be": b"\xd8\x00"}[encoding])
    before = sqlite_snapshot(path)
    for end in (1, 12288):
        with pytest.raises(ValueError, match="^invalid stored evidence record$") as caught:
            store.select(original.source, start=0, end=end, max_selected_bytes=1)
        assert "UnicodeDecodeError" not in "".join(traceback.format_exception(caught.value))
    for limit in (1, 2):
        with pytest.raises(ValueError, match="^invalid stored evidence record$"):
            store.select_lines(original.source, start_line=1, end_line=1, max_selected_bytes=limit,
                               expected_sha256=sha256(original.text.encode()).hexdigest())
    assert sqlite_snapshot(path) == before


def test_bounded_select_validates_allowance_and_denies_scope_before_database_access(tmp_path):
    path = tmp_path / "evidence.sqlite"
    store = EvidenceStore(path, allowed_scopes=["archive"])
    path.unlink()
    for invalid in (False, b"a" * 64, "A" * 64, "f" * 63, "g" * 64, "a" * 64 + "\n", "sha256:" + "b" * 64):
        with pytest.raises(ValueError, match="expected_sha256"):
            store.select(record().source, start=0, end=1, expected_sha256=invalid)
    for allowance in (-1, True, False, 1.0, float("inf"), "1"):
        with pytest.raises(ValueError, match="^max_selected_bytes must be a nonnegative integer$"):
            store.select(record().source, start=0, end=1, max_selected_bytes=allowance)
    with pytest.raises(ScopeDeniedError, match="^source scope is not allowed$"):
        store.select(record(scope="private").source, start=0, end=1, max_selected_bytes=1)
    assert not path.exists()


def test_bounded_select_preserves_pinned_lookup_and_range_failures(tmp_path):
    store = EvidenceStore(tmp_path / "evidence.sqlite", allowed_scopes=["archive"])
    original = record("abc")
    store.archive([original, record("later", revision="2", role="user")])
    for source, error, message in (
        (replace(original.source, key="private-missing"), MissingSourceError,
         "no archived source matches the requested scope and key"),
        (replace(original.source, revision="private-stale"), StaleSourceError,
         "requested pinned revision is unavailable"),
        (replace(original.source, role="private-role"), SourceConflictError,
         "pinned source role conflicts with original evidence"),
    ):
        with pytest.raises(error) as caught:
            store.select(source, start=0, end=1, max_selected_bytes=0)
        assert str(caught.value) == message
    for start, end in ((-1, 1), (0, 4), (2, 1), (True, 1), (0, 1.0), (4, 4)):
        with pytest.raises(ValueError) as caught:
            store.select(original.source, start=start, end=end, max_selected_bytes=0)
        assert "max_selected_bytes" not in str(caught.value)
    assert store.get(original.source) == original


def test_bounded_select_snapshot_survives_concurrent_identity_role_and_body_rewrite(tmp_path, monkeypatch):
    import plaino.evidence_store as evidence_store

    path = tmp_path / "evidence.sqlite"
    store = EvidenceStore(path, allowed_scopes=["archive"])
    original = record("prefix|Pinned quote|" + "z" * 8192)
    store.archive([original])
    with closing(sqlite3.connect(path)) as db, db:
        assert db.execute("PRAGMA journal_mode = WAL").fetchone() == ("wal",)
    decode = evidence_store._record
    committed = []

    def decode_with_concurrent_commit(row):
        value = decode(row)
        if not committed:
            with closing(sqlite3.connect(path)) as db, db:
                db.execute("""UPDATE plaino_evidence_records SET revision = '2', role = 'system',
                              original_text = CAST(X'FF' AS TEXT)""")
            committed.append(True)
        return value

    # Synchronize after real SQLite metadata read, before incremental body
    # validation/admission. A separate connection really commits in WAL mode.
    with monkeypatch.context() as patch:
        patch.setattr(evidence_store, "_record", decode_with_concurrent_commit)
        assert store.select(original.source, start=7, end=19, max_selected_bytes=12) == Passage(
            original.source, 7, 19, "Pinned quote",
        )
    assert committed == [True]
    with pytest.raises(StaleSourceError):
        store.select(original.source, start=7, end=19, max_selected_bytes=12)
    changed = replace(original.source, revision="2", role="system")
    with pytest.raises(ValueError, match="^invalid stored evidence record$"):
        store.select(changed, start=0, end=0, max_selected_bytes=0)


def test_select_lines_snapshot_survives_concurrent_identity_role_and_body_rewrite(tmp_path, monkeypatch):
    import plaino.evidence_store as evidence_store

    path = tmp_path / "evidence.sqlite"
    store = EvidenceStore(path, allowed_scopes=["archive"])
    original = record("prefix\nPinned quote\n" + "z" * 8192)
    store.archive([original])
    with closing(sqlite3.connect(path)) as db, db:
        assert db.execute("PRAGMA journal_mode = WAL").fetchone() == ("wal",)
    decode = evidence_store._record
    committed = []

    def decode_with_concurrent_commit(row):
        value = decode(row)
        if not committed:
            with closing(sqlite3.connect(path)) as db, db:
                db.execute("""UPDATE plaino_evidence_records SET revision = '2', role = 'system',
                              original_text = CAST(X'FF' AS TEXT)""")
            committed.append(True)
        return value

    with monkeypatch.context() as patch:
        patch.setattr(evidence_store, "_record", decode_with_concurrent_commit)
        assert store.select_lines(
            original.source, start_line=2, end_line=2, max_selected_bytes=13,
            expected_sha256=sha256(original.text.encode()).hexdigest(),
        ) == Passage(original.source, 7, 20, "Pinned quote\n")
    assert committed == [True]
    with pytest.raises(StaleSourceError):
        store.select_lines(
            original.source, start_line=2, end_line=2, max_selected_bytes=13,
            expected_sha256=sha256(original.text.encode()).hexdigest(),
        )


def test_bounded_select_composes_literal_evidence_and_request_provenance(tmp_path):
    from plaino.context_request import prepare_context_request

    store = EvidenceStore(tmp_path / "evidence.sqlite", allowed_scopes=["archive"])
    store.archive([record("omit|Publish drafts?|tail")])
    quote = store.select(record().source, start=5, end=20, max_selected_bytes=15)
    context = assemble("chat", selected=[quote], max_items=1, max_bytes=15)
    request = prepare_context_request("chat", context, model="example", max_items=1, max_bytes=1000)
    envelope = ('{"kind":"evidence","source":{"scope":"archive","key":"note",'
                '"revision":"1","role":"assistant"},"start":5,"end":20,'
                '"text":"Publish drafts?"}')
    assert request.payload == {
        "model": "example", "instructions": "",
        "input": [{"role": "user", "content": [{"type": "input_text", "text": envelope}]}],
    }
    assert [asdict(entry) for entry in request.provenance] == [{
        "item_index": 0, "kind": "evidence", "source": asdict(record().source),
        "start": 5, "end": 20, "request_path": ("input", 0, "content", 0, "text"),
        "request_start": 0, "request_end": len(envelope),
    }]


def test_records_preserve_malformed_row_precedence_with_small_byte_budget(tmp_path):
    path = tmp_path / "evidence.sqlite"
    store = EvidenceStore(path, allowed_scopes=["archive"])
    original = record()
    store.archive([original])
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("UPDATE plaino_evidence_records SET original_text = CAST(? AS TEXT)",
                   (b"a" * 8192 + b"\xed\xa0\x80",))
    before = sqlite_snapshot(path)
    with pytest.raises(ValueError, match="^invalid stored evidence record$"):
        store.get(original.source)
    # Validation reaches the malformed tail without retaining a rejected body.
    for size in (0, 10000):
        with pytest.raises(ValueError, match="^invalid stored evidence record$"):
            store.records("archive", max_records=1, max_archive_bytes=size)
    with pytest.raises(ValueError, match="^archive exceeds max_records$"):
        store.records("archive", max_records=0, max_archive_bytes=0)
    assert sqlite_snapshot(path) == before


@pytest.mark.parametrize("limit", ["max_records", "max_archive_bytes"])
@pytest.mark.parametrize("value", [-1, True, False, 1.0, float("inf"), "1", None])
def test_records_validate_limits_before_database_access(tmp_path, limit, value):
    path = tmp_path / "evidence.sqlite"
    store = EvidenceStore(path, allowed_scopes=["archive"])
    # Removing the file makes an accidental read observable even if it returns ().
    path.unlink()
    limits = {"max_records": 1, "max_archive_bytes": 1000, limit: value}
    with pytest.raises(ValueError) as caught:
        store.records("archive", **limits)
    assert str(caught.value) == f"{limit} must be a nonnegative integer"
    assert not path.exists()


@pytest.mark.parametrize("exists", [True, False])
def test_records_deny_scope_before_database_access(tmp_path, exists):
    path = tmp_path / "evidence.sqlite"
    writer = EvidenceStore(path, allowed_scopes=["private"])
    if exists:
        writer.archive([record(scope="private")])
    store = EvidenceStore(path, allowed_scopes=["public"])
    with pytest.raises(ScopeDeniedError, match="^source scope is not allowed$"):
        store.records("private", max_records=0, max_archive_bytes=0)
    path.unlink()
    with pytest.raises(ScopeDeniedError, match="^source scope is not allowed$"):
        store.records("private", max_records=1, max_archive_bytes=1000)
    assert not path.exists()


def test_records_read_one_sqlite_snapshot_during_concurrent_archive(tmp_path, monkeypatch):
    import plaino.evidence_store as evidence_store

    path = tmp_path / "evidence.sqlite"
    store = EvidenceStore(path, allowed_scopes=["archive"])
    originals = (record("A", key="a"), record("Z", key="z"))
    store.archive(originals)
    with closing(sqlite3.connect(path)) as db, db:
        assert db.execute("PRAGMA journal_mode = WAL").fetchone() == ("wal",)
    late = record("Written during read", key="m")
    decode = evidence_store._record
    inserted = []

    def decode_with_concurrent_commit(row):
        value = decode(row)
        if not inserted:
            inserted.append(store.archive([late]))
        return value

    # Synchronize after SQLite has produced a row; keep its real cursor and
    # transaction open while a separate real connection commits in WAL mode.
    with monkeypatch.context() as patch:
        patch.setattr(evidence_store, "_record", decode_with_concurrent_commit)
        assert store.records("archive", max_records=2, max_archive_bytes=1000) == originals
    assert inserted == [1]
    assert store.records("archive", max_records=3, max_archive_bytes=1000) == (
        originals[0], late, originals[1],
    )


def test_records_stop_at_first_excess_without_reading_later_malformed_row(tmp_path):
    path = tmp_path / "evidence.sqlite"
    store = EvidenceStore(path, allowed_scopes=["archive"])
    store.archive([record("A", key="a"), record("B", key="b"), record("C", key="c")])
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("UPDATE plaino_evidence_records SET original_text = X'FF' WHERE source_key = 'c'")
    before = sqlite_snapshot(path)
    # The malformed third row must not replace the second row's limit failure.
    for count, size, message in [(1, 1000, "archive exceeds max_records"),
                                 (3, 20, "archive exceeds max_archive_bytes")]:
        with pytest.raises(ValueError) as caught:
            store.records("archive", max_records=count, max_archive_bytes=size)
        assert str(caught.value) == message
    with pytest.raises(ValueError, match="^invalid stored evidence record$"):
        store.records("archive", max_records=3, max_archive_bytes=1000)
    assert sqlite_snapshot(path) == before


@pytest.mark.parametrize("field", ["source_key", "revision", "role", "original_text"])
@pytest.mark.parametrize("expression", ["X'FF'", "CAST(X'EDA080' AS TEXT)", "42", "NULL", "''"])
def test_records_reject_malformed_stored_fields(tmp_path, field, expression):
    path = tmp_path / "evidence.sqlite"
    store = EvidenceStore(path, allowed_scopes=["archive"])
    store.archive([record()])
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("ALTER TABLE plaino_evidence_records RENAME TO previous_records")
        db.execute("CREATE TABLE plaino_evidence_records (scope, source_key, revision, role, original_text)")
        db.execute("INSERT INTO plaino_evidence_records SELECT * FROM previous_records")
        db.execute(f"UPDATE plaino_evidence_records SET {field} = {expression}")
    before = sqlite_snapshot(path)
    if field == "original_text" and expression == "''":
        assert store.records("archive", max_records=1, max_archive_bytes=1000) == (record(""),)
    else:
        with pytest.raises(ValueError, match="^invalid stored evidence record$") as caught:
            store.records("archive", max_records=1, max_archive_bytes=1000)
        assert "Original observation" not in "".join(traceback.format_exception(caught.value))
    assert sqlite_snapshot(path) == before


def test_records_preserve_sqlite_errors(tmp_path):
    path = tmp_path / "evidence.sqlite"
    store = EvidenceStore(path, allowed_scopes=["archive"])
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("DROP TABLE plaino_evidence_records")
    with pytest.raises(sqlite3.OperationalError, match="no such table: plaino_evidence_records"):
        store.records("archive", max_records=1, max_archive_bytes=1000)


@pytest.fixture(params=["UTF-8", "UTF-16le", "UTF-16be"])
def encoded_database(tmp_path, request):
    path = tmp_path / "encoded.sqlite"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(f"PRAGMA encoding = '{request.param}'")
        # Persist the selected encoding before the archive initializes its tables.
        db.execute("CREATE TABLE other_owner (text TEXT)")
        db.execute("INSERT INTO other_owner VALUES (?)", ("retained \u4e2d",))
        assert db.execute("PRAGMA encoding").fetchone() == (request.param,)
    return path


def test_host_adapter_keeps_distinct_pins_and_atomic_batches(encoded_database, installed_host):
    prior = record("prior\n", key="ci\nfile")
    store = EvidenceStore(encoded_database, allowed_scopes=["archive"])
    assert store.archive([prior]) == 1
    installed_host(r'''
import sqlite3
from plaino.context import Record
from plaino.evidence_store import SourceConflictError

sqlite3.register_adapter(str, lambda text: text.replace("\r\n", "\n"))
store = EvidenceStore(sys.argv[1], allowed_scopes=["archive"])
pin = Source("archive", "ci\r\nfile", "1", "assistant")
original = Record(pin, "\u4e2d\r\n3.13!\r\n")
assert store.archive([original, original]) == 1
assert store.archive([original]) == 0
assert store.get(pin) == original
assert store.revisions(pin.scope, pin.key) == (pin,)
other = Record(Source("archive", "other", "2", "user"), "not committed")
try:
    store.archive([other, Record(pin, original.text.replace("\r\n", "\n"))])
except SourceConflictError:
    pass
else:
    raise AssertionError("conflicting original was accepted")
''', encoded_database)
    assert store.records("archive", max_records=2, max_archive_bytes=256) == (
        prior, record("\u4e2d\r\n3.13!\r\n", key="ci\r\nfile"),
    )


def test_database_encoding_preserves_original_ranges_and_revision_pins(encoded_database, tmp_path):
    path = encoded_database
    source = Source("\u4e2d", "notes\x00\U0001f642", "v1-\u00e9", "assistant-\u4e2d")
    newer = replace(source, revision="v2-e\u0301", role="user-\U0001f642")
    original = Record(source, "start|caf\u00e9 e\u0301 \U0001f642\x00\r\n\u4e2d|end")
    store = EvidenceStore(path, allowed_scopes=["\u4e2d"])
    assert store.archive([original, Record(newer, "Later original")]) == 2
    with closing(sqlite3.connect(path)) as db, db:
        assert db.execute("SELECT * FROM plaino_evidence_records ORDER BY revision").fetchall() == [
            ("\u4e2d", "notes\x00\U0001f642", "v1-\u00e9", "assistant-\u4e2d",
             "start|caf\u00e9 e\u0301 \U0001f642\x00\r\n\u4e2d|end"),
            ("\u4e2d", "notes\x00\U0001f642", "v2-e\u0301", "user-\U0001f642", "Later original"),
        ]
        assert db.execute("SELECT text FROM other_owner").fetchall() == [("retained \u4e2d",)]
        assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)

    output = child(r'''
        from dataclasses import asdict
        import json, sys
        from plaino.context import Source
        from plaino.evidence_store import EvidenceStore
        reader = EvidenceStore(sys.argv[1], allowed_scopes=["\u4e2d"])
        source = Source("\u4e2d", "notes\x00\U0001f642", "v1-\u00e9", "assistant-\u4e2d")
        print(json.dumps([
            asdict(reader.get(source)),
            asdict(reader.select(source, start=15, end=20)),
            reader.select(source, start=0, end=0).text,
            [asdict(pin) for pin in reader.revisions(source.scope, source.key)],
        ]))
    ''', tmp_path, path)
    assert json.loads(output) == [
        {"source": {"scope": "\u4e2d", "key": "notes\x00\U0001f642", "revision": "v1-\u00e9",
                    "role": "assistant-\u4e2d"}, "text": "start|caf\u00e9 e\u0301 \U0001f642\x00\r\n\u4e2d|end"},
        {"source": {"scope": "\u4e2d", "key": "notes\x00\U0001f642", "revision": "v1-\u00e9",
                    "role": "assistant-\u4e2d"}, "start": 15, "end": 20, "text": "\x00\r\n\u4e2d|"},
        "",
        [{"scope": "\u4e2d", "key": "notes\x00\U0001f642", "revision": "v1-\u00e9", "role": "assistant-\u4e2d"},
         {"scope": "\u4e2d", "key": "notes\x00\U0001f642", "revision": "v2-e\u0301", "role": "user-\U0001f642"}],
    ]


def test_database_encoding_preserves_duplicate_and_conflict_checks(encoded_database):
    path = encoded_database
    original = record("caf\u00e9 e\u0301 \U0001f642\x00\r\n\u4e2d")
    store = EvidenceStore(path, allowed_scopes=["archive"])
    assert store.archive([original]) == 1
    reopened = EvidenceStore(path, allowed_scopes=["archive"])
    assert reopened.archive([original]) == 0
    for changed in (replace(original, text="different"),
                    replace(original, source=replace(original.source, role="user"))):
        with pytest.raises(SourceConflictError):
            reopened.archive([record(key="pending"), changed])
        with closing(sqlite3.connect(path)) as db, db:
            assert db.execute("SELECT * FROM plaino_evidence_records").fetchall() == [
                ("archive", "note", "1", "assistant", "caf\u00e9 e\u0301 \U0001f642\x00\r\n\u4e2d"),
            ]


@pytest.mark.parametrize("scalar", ["\ufffe", "\uffff"])
@pytest.mark.parametrize("field", ["text", "scope", "key", "revision", "role"])
def test_noncharacter_encoding_policy_is_atomic_and_repeatable(encoded_database, scalar, field):
    path = encoded_database
    label = "private-fixture-" + scalar
    value = (record(label) if field == "text"
             else replace(record(), source=replace(record().source, **{field: label})))
    store = EvidenceStore(path, allowed_scopes=["archive", value.source.scope])
    assert store.archive([record(key="retained")]) == 1
    with closing(sqlite3.connect(path)) as db, db:
        encoding = db.execute("PRAGMA encoding").fetchone()[0]
        before = db.execute("SELECT * FROM plaino_evidence_records").fetchall()

    if encoding == "UTF-8":
        assert store.archive([record(key="pending"), value]) == 2
        reopened = EvidenceStore(path, allowed_scopes=[value.source.scope])
        assert reopened.archive([value]) == 0
        assert reopened.get(value.source) == value
        assert value in reopened.records(value.source.scope, max_records=3, max_archive_bytes=1000)
        assert reopened.select(value.source, start=0, end=len(value.text)).text == value.text
        assert reopened.select(value.source, start=0, end=len(value.text),
                               max_selected_bytes=len(value.text.encode("utf-8"))).text == value.text
        assert reopened.revisions(value.source.scope, value.source.key) == (value.source,)
        source = value.source
        expected = before + [
            ("archive", "pending", "1", "assistant", "Original observation"),
            (source.scope, source.key, source.revision, source.role, value.text),
        ]
    else:
        with pytest.raises(ValueError, match=r"U\+FFFE.*U\+FFFF.*UTF-16") as caught:
            store.archive([record(key="pending"), value])
        assert "private-fixture" not in "".join(traceback.format_exception(caught.value))
        reopened = EvidenceStore(path, allowed_scopes=[value.source.scope])
        with pytest.raises(ValueError, match="UTF-16"):
            reopened.archive([value])
        expected = before

    with closing(sqlite3.connect(path)) as db, db:
        assert db.execute("SELECT * FROM plaino_evidence_records ORDER BY rowid").fetchall() == expected
        assert db.execute("SELECT text FROM other_owner").fetchall() == [("retained \u4e2d",)]
        assert db.execute("PRAGMA encoding").fetchone() == (encoding,)
        assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)


@pytest.mark.parametrize("scalar", ["\ufffe", "\uffff"])
@pytest.mark.parametrize("field", ["scope", "key", "revision", "role"])
def test_noncharacter_pins_never_alias_replacement_characters(encoded_database, scalar, field):
    path = encoded_database
    source = replace(record().source, **{field: "label-" + scalar})
    replacement = replace(source, **{field: "label-\ufffd"})
    replacement_reader = EvidenceStore(path, allowed_scopes=[replacement.scope])
    assert replacement_reader.archive([Record(replacement, "Separate original")]) == 1
    reader = EvidenceStore(path, allowed_scopes=[source.scope])
    with closing(sqlite3.connect(path)) as db, db:
        encoding = db.execute("PRAGMA encoding").fetchone()[0]

    if encoding == "UTF-8" and field == "role":
        # Role is pinned provenance, not a distinct primary-key identity.
        with pytest.raises(SourceConflictError):
            reader.archive([Record(source, "Pinned original")])
        with pytest.raises(SourceConflictError):
            reader.get(source)
    elif encoding == "UTF-8":
        assert reader.archive([Record(source, "Pinned original")]) == 1
        assert reader.archive([Record(source, "Pinned original")]) == 0
        assert reader.get(source) == Record(source, "Pinned original")
    else:
        with pytest.raises(ValueError, match="UTF-16"):
            reader.archive([Record(source, "Pinned original")])
        with pytest.raises(ValueError, match="UTF-16"):
            reader.get(source)
        with pytest.raises(ValueError, match="UTF-16"):
            reader.select(source, start=0, end=1)
        with pytest.raises(ValueError, match="UTF-16"):
            reader.select(source, start=0, end=1, max_selected_bytes=1)
        if field in ("scope", "key"):
            with pytest.raises(ValueError, match="UTF-16"):
                reader.revisions(source.scope, source.key)
        if field == "scope":
            with pytest.raises(ValueError, match="UTF-16"):
                reader.records(source.scope, max_records=1, max_archive_bytes=1000)
            with pytest.raises(ValueError, match="UTF-16"):
                reader.sources(source.scope, max_sources=1, max_metadata_bytes=1000)
    assert replacement_reader.get(replacement) == Record(replacement, "Separate original")
    if field == "scope":
        assert replacement_reader.revisions(replacement.scope, replacement.key) == (replacement,)
        with pytest.raises(ScopeDeniedError):
            replacement_reader.get(source)
        with pytest.raises(ScopeDeniedError):
            reader.get(replacement)


@pytest.mark.parametrize("scalar", ["\ufffe", "\uffff"])
def test_utf8_noncharacters_survive_process_exit_with_exact_ranges(tmp_path, scalar):
    path = tmp_path / "noncharacters.sqlite"
    source = Source("scope-" + scalar, "key-" + scalar, "rev-" + scalar, "role-" + scalar)
    original = Record(source, "A" + scalar + "\U0001f642B")
    assert EvidenceStore(path, allowed_scopes=[source.scope]).archive([original]) == 1
    output = child('''
        from dataclasses import asdict
        import json, sys
        from plaino.context import Record, Source
        from plaino.evidence_store import EvidenceStore
        value = json.loads(sys.argv[2])
        source = Source(**value["source"])
        reader = EvidenceStore(sys.argv[1], allowed_scopes=[source.scope])
        print(json.dumps([
            asdict(reader.get(source)),
            asdict(reader.select(source, start=1, end=3)),
            [asdict(pin) for pin in reader.revisions(source.scope, source.key)],
            reader.archive([Record(source, value["text"])]),
        ]))
    ''', tmp_path, path, json.dumps(asdict(original)))
    assert json.loads(output) == [
        asdict(original),
        {"source": asdict(source), "start": 1, "end": 3, "text": scalar + "\U0001f642"},
        [asdict(source)],
        0,
    ]


def test_originals_survive_writer_exit_and_fresh_reader_process(tmp_path):
    path = tmp_path / "evidence.sqlite"
    child(r'''
        from plaino.context import Record, Source
        from plaino.evidence_store import EvidenceStore
        import sys
        store = EvidenceStore(sys.argv[1], allowed_scopes=["session-A"])
        assert store.archive([
            Record(Source("session-A", "notes", "rev-1", "assistant"),
                   "start|caf\u00e9 e\u0301 \U0001f642\x00\r\n\u4e2d|end"),
            Record(Source("session-A", "notes", "rev-2", "user"), "Corrected observation"),
        ]) == 2
    ''', tmp_path, path)

    store = EvidenceStore(path, allowed_scopes=["session-A"])
    original = Source("session-A", "notes", "rev-1", "assistant")
    assert store.get(original) == Record(original, "start|caf\u00e9 e\u0301 \U0001f642\x00\r\n\u4e2d|end")
    assert store.select(original, start=6, end=20) == Passage(
        original, 6, 20, "caf\u00e9 e\u0301 \U0001f642\x00\r\n\u4e2d|",
    )
    output = child('''
        from dataclasses import asdict
        import json, sys
        from plaino.context import Source
        from plaino.evidence_store import EvidenceStore
        store = EvidenceStore(sys.argv[1], allowed_scopes=["session-A"])
        print(json.dumps([
            asdict(store.get(Source("session-A", "notes", "rev-2", "user"))),
            asdict(store.select(Source("session-A", "notes", "rev-1", "assistant"), start=15, end=20)),
        ]))
    ''', tmp_path, path)
    assert json.loads(output) == [
        {"source": {"scope": "session-A", "key": "notes", "revision": "rev-2", "role": "user"},
         "text": "Corrected observation"},
        {"source": {"scope": "session-A", "key": "notes", "revision": "rev-1", "role": "assistant"},
         "start": 15, "end": 20, "text": "\x00\r\n\u4e2d|"},
    ]


@pytest.mark.parametrize("text", ["", "\r\n\x00", "\u00e9e\u0301\U0001f642\u4e2d", "  unchanged\n\n"])
def test_every_character_range_round_trips_without_normalization(tmp_path, text):
    source = Source("\u4e2d", " key\x00\U0001f642 ", "rev-\u00e9", "tool")
    EvidenceStore(tmp_path / "evidence.sqlite", allowed_scopes=["\u4e2d"]).archive([Record(source, text)])
    store = EvidenceStore(tmp_path / "evidence.sqlite", allowed_scopes=["\u4e2d"])
    assert store.get(source) == Record(source, text)
    for start in range(len(text) + 1):
        for end in range(start, len(text) + 1):
            passage = store.select(source, start=start, end=end)
            assert asdict(passage) == {
                "source": {"scope": "\u4e2d", "key": " key\x00\U0001f642 ",
                           "revision": "rev-\u00e9", "role": "tool"},
                "start": start, "end": end, "text": text[start:end],
            }


def test_revision_listing_and_lookup_distinguish_missing_stale_and_conflict(tmp_path):
    store = EvidenceStore(tmp_path / "evidence.sqlite", allowed_scopes=["archive", "other"])
    values = [record("second", revision="2", role="user"), record("first", revision="10")]
    assert store.archive(values) == 2
    assert store.revisions("archive", "note") == (values[1].source, values[0].source)
    assert store.revisions("other", "note") == ()
    assert store.revisions("archive", "missing") == ()
    assert store.get(values[1].source).text == "first"
    with pytest.raises(MissingSourceError):
        store.get(replace(values[0].source, key="missing"))
    with pytest.raises(MissingSourceError):
        store.get(replace(values[0].source, scope="other"))
    with pytest.raises(StaleSourceError):
        store.get(replace(values[0].source, revision="3"))
    with pytest.raises(SourceConflictError):
        store.get(replace(values[0].source, role="system"))


@pytest.mark.parametrize("operation", ["get", "select", "revisions", "archive"])
@pytest.mark.parametrize("exists", [True, False])
def test_scope_denial_precedes_lookup_and_rejects_entire_batch(tmp_path, operation, exists):
    path = tmp_path / "evidence.sqlite"
    private = record(scope="private")
    writer = EvidenceStore(path, allowed_scopes=["private"])
    if exists:
        writer.archive([private])
    scopes = ["public"]
    reader = EvidenceStore(path, allowed_scopes=scopes)
    scopes.append("private")  # Mutating caller policy cannot broaden this instance.
    assert reader.allowed_scopes == frozenset(["public"])
    with pytest.raises(ScopeDeniedError, match="source scope is not allowed"):
        if operation == "get":
            reader.get(private.source)
        elif operation == "select":
            reader.select(private.source, start=0, end=1)
        elif operation == "revisions":
            reader.revisions("private", "note")
        else:
            reader.archive([record(scope="public"), private])
    assert reader.revisions("public", "note") == ()
    assert writer.revisions("private", "note") == ((private.source,) if exists else ())


def test_scopes_keep_identical_source_keys_independent_and_deny_by_default(tmp_path):
    path = tmp_path / "evidence.sqlite"
    store = EvidenceStore(path, allowed_scopes=["a", "b"])
    assert store.archive([record("A", scope="a"), record("B", scope="b")]) == 2
    assert store.get(Source("a", "note", "1", "assistant")).text == "A"
    assert store.get(Source("b", "note", "1", "assistant")).text == "B"
    with pytest.raises(ScopeDeniedError):
        EvidenceStore(path, allowed_scopes=[]).get(Source("a", "note", "1", "assistant"))


@pytest.mark.parametrize("change", ["text", "role"])
@pytest.mark.parametrize("preexisting", [True, False])
def test_conflicting_identity_rolls_back_every_new_record(tmp_path, change, preexisting):
    path = tmp_path / "evidence.sqlite"
    store = EvidenceStore(path, allowed_scopes=["archive"])
    original = record()
    if preexisting:
        store.archive([original])
    changed = (replace(original, text="Rewritten summary") if change == "text"
               else replace(original, source=replace(original.source, role="system")))
    batch = [record(key="new"), original, changed]
    with pytest.raises(SourceConflictError):
        store.archive(batch)
    reopened = EvidenceStore(path, allowed_scopes=["archive"])
    assert reopened.revisions("archive", "new") == ()
    assert reopened.revisions("archive", "note") == ((original.source,) if preexisting else ())
    if preexisting:
        assert reopened.get(original.source) == original


@pytest.mark.parametrize("change", ["text", "role"])
def test_conflict_with_stored_record_rolls_back_earlier_insert(tmp_path, change):
    path = tmp_path / "evidence.sqlite"
    original = record()
    store = EvidenceStore(path, allowed_scopes=["archive"])
    store.archive([original])
    changed = (replace(original, text="different") if change == "text"
               else replace(original, source=replace(original.source, role="user")))
    with pytest.raises(SourceConflictError):
        store.archive([record(key="new"), changed])
    assert EvidenceStore(path, allowed_scopes=["archive"]).revisions("archive", "new") == ()
    assert store.get(original.source) == original


def test_exact_duplicate_archive_is_idempotent_across_reopen(tmp_path):
    path = tmp_path / "evidence.sqlite"
    original = record()
    store = EvidenceStore(path, allowed_scopes=["archive"])
    assert store.archive([original, original]) == 1
    reopened = EvidenceStore(path, allowed_scopes=["archive"])
    assert reopened.archive([original, record(key="new"), original]) == 1
    assert reopened.archive([original]) == 0
    assert reopened.archive([]) == 0
    with closing(sqlite3.connect(path)) as db, db:
        assert db.execute("SELECT source_key, original_text FROM plaino_evidence_records ORDER BY source_key").fetchall() == [
            ("new", "Original observation"), ("note", "Original observation"),
        ]


def test_sqlite_failure_rolls_back_partial_batch_and_allows_later_write(tmp_path):
    path = tmp_path / "evidence.sqlite"
    store = EvidenceStore(path, allowed_scopes=["archive"])
    store.archive([record(key="retained")])
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("""CREATE TRIGGER fail_insert BEFORE INSERT ON plaino_evidence_records
            WHEN NEW.source_key = 'blocked' BEGIN SELECT RAISE(ABORT, 'injected failure'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="injected failure"):
        store.archive([record(key="new"), record(key="blocked")])
    reopened = EvidenceStore(path, allowed_scopes=["archive"])
    assert reopened.revisions("archive", "new") == ()
    assert reopened.revisions("archive", "blocked") == ()
    assert reopened.get(record(key="retained").source).text == "Original observation"
    assert reopened.archive([record(key="after-failure")]) == 1


def test_caller_iterator_executes_without_writer_lock_and_failure_writes_nothing(tmp_path):
    path = tmp_path / "evidence.sqlite"
    store = EvidenceStore(path, allowed_scopes=["archive"])
    other = EvidenceStore(path, allowed_scopes=["archive"])

    def records():
        yield record(key="pending")
        assert other.archive([record(key="independent")]) == 1
        raise RuntimeError("caller stopped")

    with pytest.raises(RuntimeError, match="caller stopped"):
        store.archive(records())
    assert store.revisions("archive", "pending") == ()
    assert store.get(record(key="independent").source).text == "Original observation"


@pytest.mark.parametrize("same_text", [True, False])
def test_concurrent_writers_serialize_duplicates_and_conflicts(tmp_path, same_text):
    path = tmp_path / "evidence.sqlite"
    stores = [EvidenceStore(path, allowed_scopes=["archive"]) for _ in range(2)]
    barrier = Barrier(2)

    def write(index):
        value = record("same" if same_text else f"writer-{index}")
        barrier.wait(timeout=10)
        try:
            return stores[index].archive([value]), value
        except SourceConflictError:
            return "conflict", value

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(write, range(2)))
    if same_text:
        assert sorted(result[0] for result in results) == [0, 1]
        expected = "same"
    else:
        assert sum(result[0] == "conflict" for result in results) == 1
        expected = next(value.text for result, value in results if result == 1)
    assert EvidenceStore(path, allowed_scopes=["archive"]).get(record().source).text == expected
    with closing(sqlite3.connect(path)) as db, db:
        assert db.execute("SELECT COUNT(*) FROM plaino_evidence_records").fetchone() == (1,)


@pytest.mark.parametrize("start,end", [(-1, 1), (0, 100), (2, 1), (True, 1), (0, 1.0)])
def test_ranges_are_not_clamped_or_coerced(tmp_path, start, end):
    store = EvidenceStore(tmp_path / "evidence.sqlite", allowed_scopes=["archive"])
    store.archive([record("abc")])
    with pytest.raises(ValueError):
        store.select(record().source, start=start, end=end)
    assert store.get(record().source).text == "abc"


@pytest.mark.parametrize("field", ["text", "scope", "key", "revision", "role"])
def test_invalid_unicode_batch_is_atomic_and_diagnostics_do_not_show_payload(tmp_path, field):
    path = tmp_path / "evidence.sqlite"
    store = EvidenceStore(path, allowed_scopes=["archive"])
    invalid = "private-fixture\ud800"
    value = (record(invalid) if field == "text"
             else replace(record(), source=replace(record().source, **{field: invalid})))
    with pytest.raises(ValueError, match="Unicode scalar") as caught:
        store.archive([record(key="pending"), value])
    assert "private-fixture" not in "".join(traceback.format_exception(caught.value))
    assert store.revisions("archive", "pending") == ()


@pytest.mark.parametrize("scopes", ["archive", b"archive", [""], ["\ud800"]])
def test_invalid_allowlist_does_not_create_database(tmp_path, scopes):
    path = tmp_path / "never-created.sqlite"
    with pytest.raises((ValueError, TypeError)):
        EvidenceStore(path, allowed_scopes=scopes)
    assert not path.exists()


@pytest.mark.parametrize("path", ["", " ", ":memory:"])
def test_persistent_path_is_required(path):
    with pytest.raises(ValueError):
        EvidenceStore(path, allowed_scopes=[])


def test_relative_database_path_is_pinned_and_source_keys_are_not_opened(tmp_path, monkeypatch):
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    monkeypatch.chdir(first)
    store = EvidenceStore("evidence.sqlite", allowed_scopes=["archive"])
    external = first / "notes.txt"
    external.write_text("source before edit", encoding="utf-8")
    value = record(external.read_text(encoding="utf-8"), key=str(external))
    store.archive([value])
    external.write_text("source changed", encoding="utf-8")
    external.unlink()
    monkeypatch.chdir(second)
    assert store.get(value.source) == value
    assert not (second / "evidence.sqlite").exists()


def test_future_schema_is_rejected_without_creating_records_or_changing_other_state(tmp_path):
    path = tmp_path / "evidence.sqlite"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE plaino_evidence_meta (singleton INTEGER, schema_version INTEGER)")
        db.execute("INSERT INTO plaino_evidence_meta VALUES (1, 2)")
        before = tuple(db.iterdump())
    with pytest.raises(ValueError, match="unsupported evidence schema version"):
        EvidenceStore(path, allowed_scopes=[])
    with closing(sqlite3.connect(path)) as db, db:
        assert tuple(db.iterdump()) == before


@pytest.mark.parametrize("expression", ["X'FF'", "CAST(X'EDA080' AS TEXT)", "42", "NULL"])
def test_invalid_stored_text_is_visible_without_leaking_payload(tmp_path, expression):
    path = tmp_path / "evidence.sqlite"
    store = EvidenceStore(path, allowed_scopes=["archive"])
    store.archive([record()])
    # Use a real malformed SQLite cell, retaining NULL via a table without NOT NULL.
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("ALTER TABLE plaino_evidence_records RENAME TO previous_records")
        db.execute("CREATE TABLE plaino_evidence_records (scope, source_key, revision, role, original_text)")
        db.execute("INSERT INTO plaino_evidence_records SELECT * FROM previous_records")
        db.execute(f"UPDATE plaino_evidence_records SET original_text = {expression}")
    with pytest.raises(ValueError, match="invalid stored evidence record") as caught:
        store.get(record().source)
    assert "Original observation" not in "".join(traceback.format_exception(caught.value))
    with pytest.raises(ValueError, match="^invalid stored evidence record$"):
        store.select(record().source, start=0, end=0, max_selected_bytes=0)


def test_archive_coexists_with_other_sqlite_owners_without_changing_their_rows(tmp_path):
    from plaino.authority import propose
    from plaino.context import select
    from plaino.governing_state import GoverningStore
    from plaino.grant_store import GrantStore
    from plaino.store import TurnStore

    path = tmp_path / "shared.sqlite"
    governing = GoverningStore(path)
    suggestion = record("Keep drafts private.", scope="chat")
    approval = record("Adopt this instruction.", scope="chat", key="approval", role="user")
    quote = select(suggestion, start=0, end=len(suggestion.text))
    proposal = propose(governing.load("chat"), "storage", quote)
    governing.record_proposal("proposal-1", proposal, original_record=suggestion)
    accepted = governing.adopt("chat", "proposal-1", expected_revision=0,
                               decision=select(approval, start=0, end=len(approval.text)),
                               current_record=suggestion)
    GrantStore(path)
    with TurnStore(path) as turns:
        turns.create_session("chat")
        turns.append_user_message("chat", "What is retained?")
    with closing(sqlite3.connect(path)) as db, db:
        names = [row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
        before = {name: db.execute(f'SELECT * FROM "{name}"').fetchall() for name in names}
        db.execute("PRAGMA user_version = 73")

    store = EvidenceStore(path, allowed_scopes=["chat"])
    assert store.archive([suggestion]) == 1
    assert store.get(suggestion.source) == suggestion
    snapshot = sqlite_snapshot(path)
    with pytest.raises(ValueError, match="^archive exceeds max_records$"):
        store.records("chat", max_records=0, max_archive_bytes=1000)
    assert store.records("chat", max_records=1, max_archive_bytes=1000) == (suggestion,)
    assert EvidenceStore(path, allowed_scopes=["chat"]).records(
        "chat", max_records=1, max_archive_bytes=1000,
    ) == (suggestion,)
    assert sqlite_snapshot(path) == snapshot
    with closing(sqlite3.connect(path)) as db, db:
        assert {name: db.execute(f'SELECT * FROM "{name}"').fetchall() for name in names} == before
        assert db.execute("PRAGMA user_version").fetchone() == (73,)
        new_tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")} - set(names)
        assert new_tables == {"plaino_evidence_meta", "plaino_evidence_records"}
    assert GoverningStore(path).load("chat") == accepted
    with TurnStore(path) as turns:
        assert [message["content"] for message in turns.messages("chat")] == ["What is retained?"]


def test_evidence_rebuilds_context_after_cache_loss_and_remains_original(tmp_path):
    path = tmp_path / "evidence.sqlite"
    original = record("idea|Publish drafts?|tail")
    store = EvidenceStore(path, allowed_scopes=["archive"])
    store.archive([original])
    quote = store.select(original.source, start=5, end=20)
    context = assemble("new-chat", selected=[quote], max_items=1, max_bytes=15)
    cache = ContextCache(max_entries=1, max_bytes=1000)
    key = ContextKey.from_passages("new-chat", instruction_revision="current-2", selected=[quote])
    assert cache.put(key, context)
    cache.clear()
    assert cache.get(key) is None
    reopened = EvidenceStore(path, allowed_scopes=["archive"])
    rebuilt = assemble("new-chat", selected=[reopened.select(original.source, start=5, end=20)],
                       max_items=1, max_bytes=15)
    assert rebuilt == context
    assert [(item.kind, item.passage.source.role, item.passage.text) for item in rebuilt] == [
        ("evidence", "assistant", "Publish drafts?"),
    ]
    assert reopened.get(original.source).text == "idea|Publish drafts?|tail"


def test_import_has_no_database_access_or_discovery(tmp_path):
    output = child('''
        import contextlib, os, pathlib, sqlite3, sys
        import plaino.context_selection
        import importlib.util
        # Warm the import finder before auditing module execution and file opens.
        importlib.util.find_spec("plaino.evidence_store")
        def audit(event, args):
            if event.startswith("sqlite3.connect") or event in ("os.listdir", "os.scandir"):
                raise AssertionError("import accessed or discovered storage")
            if event == "open" and not str(args[0]).endswith((".py", ".pyc")):
                raise AssertionError("import opened a data file")
        sys.addaudithook(audit)
        import plaino.evidence_store
        print("imported without storage access")
    ''', tmp_path)
    assert output.strip() == "imported without storage access"
    assert list(tmp_path.iterdir()) == []
