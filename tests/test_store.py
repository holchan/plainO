import inspect
import json
import math
import os
import shutil
import sqlite3
import subprocess
import sys
import threading
import traceback
from contextlib import closing
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from plaino.store import TurnStore
from plaino.transcript import Evidence, Limits, TranscriptError, import_jsonl


EXPORT_LIMITS = Limits(max_records=100, max_bytes=100_000, max_record_bytes=10_000)


@pytest.fixture
def paged_database(tmp_path):
    path = tmp_path / "pages.sqlite"
    with TurnStore(path) as store:
        for session in ("chat", "other", "empty"):
            store.create_session(session)
        store.append_user_message("chat", "caf\u00e9 e\u0301 \U0001f680\r\n")
        store.append_user_message("other", "excluded")
        store.begin_turn("chat", "t1", {"input": "caf\u00e9", "extra": [None, True]})
        store.begin_turn("other", "ot", {"input": "excluded"})
        store.record_attempt("t1", "e1", tool_call())
        store.record_attempt("ot", "oe", tool_call("other-call"))
        store.record_observation("t1", "e1", {"output": "found\r\n", "extra": {"n": 1.5}})
        store.record_observation("ot", "oe", {"output": "excluded"})
        store.publish_turn("t1", {"output": [{"text": "caf\u00e9 \U0001f680\r\n"}], "provider": "receipt"})
        store.publish_turn("ot", {"output": "excluded"})
        store.append_user_message("chat", "later")
        store.append_user_message("other", "excluded again")
        store.begin_turn("chat", "pending", {"input": "later"})
        store.begin_turn("other", "other-pending", {"input": "excluded"})
        store.record_attempt("pending", "unknown", tool_call("pending-call"))
    return path


# Literal expected values do not depend on complete-read/page implementations.
PAGE_MESSAGES = [
    {"id": 1, "role": "user", "content": "caf\u00e9 e\u0301 \U0001f680\r\n"},
    {"id": 3, "role": "assistant",
     "content": '{"output":[{"text":"caf\u00e9 \U0001f680\\r\\n"}],"provider":"receipt"}'},
    {"id": 5, "role": "user", "content": "later"},
]
PAGE_EVENTS = [
    {"id": 1, "turn_id": "t1", "effect_id": None, "type": "proposal",
     "data": {"input": "caf\u00e9", "extra": [None, True]}},
    {"id": 3, "turn_id": "t1", "effect_id": "e1", "type": "attempt",
     "data": {"type": "function_call", "call_id": "call-1", "name": "lookup", "arguments": {"key": "cafe"}}},
    {"id": 5, "turn_id": "t1", "effect_id": "e1", "type": "observation",
     "data": {"output": "found\r\n", "extra": {"n": 1.5}}},
    {"id": 7, "turn_id": "t1", "effect_id": None, "type": "published",
     "data": {"output": [{"text": "caf\u00e9 \U0001f680\r\n"}], "provider": "receipt"}},
    {"id": 9, "turn_id": "pending", "effect_id": None, "type": "proposal", "data": {"input": "later"}},
    {"id": 11, "turn_id": "pending", "effect_id": "unknown", "type": "attempt",
     "data": {"type": "function_call", "call_id": "pending-call", "name": "lookup", "arguments": {"key": "cafe"}}},
]


@pytest.mark.parametrize("method,expected,upper", [
    ("message_page", PAGE_MESSAGES, 5), ("event_page", PAGE_EVENTS, 11),
])
def test_pages_reopen_selected_interleaved_history_and_remain_detached(paged_database, method, expected, upper):
    before = raw_database_snapshot(paged_database)
    with TurnStore(paged_database, read_only=True) as store:
        read = getattr(store, method)
        found, after = [], 0
        while True:
            page = read("chat", after_id=after, upper_id=upper, limit=2, max_bytes=10_000)
            assert page["upper_id"] == upper
            assert len(page["rows"]) <= 2
            found.extend(page["rows"])
            if page["exhausted"]:
                assert page["next_after_id"] is None
                break
            assert page["next_after_id"] == page["rows"][-1]["id"] > after
            after = page["next_after_id"]
        assert found == expected
        assert store.messages("chat") == PAGE_MESSAGES
        assert store.events("chat") == PAGE_EVENTS
        if method == "event_page":
            found[0]["data"]["extra"].append("changed")
        else:
            found[0]["content"] = "changed"
        assert read("chat", limit=20, max_bytes=10_000)["rows"] == expected
        assert store.recover("chat")[1]["status"] == "needs_reconciliation"
    assert raw_database_snapshot(paged_database) == before


def test_page_boundaries_exclude_concurrent_appends_until_explicit_new_traversal(paged_database):
    with TurnStore(paged_database, read_only=True) as reader:
        messages = reader.message_page("chat", limit=2, max_bytes=10_000)
        events = reader.event_page("chat", limit=2, max_bytes=10_000)
        assert messages["upper_id"] == 5
        assert events["upper_id"] == 11
        with TurnStore(paged_database) as writer:
            writer.append_user_message("chat", "new")
            writer.begin_turn("chat", "new-turn", {"input": "new"})
        for method, first, expected in (
            (reader.message_page, messages, PAGE_MESSAGES), (reader.event_page, events, PAGE_EVENTS),
        ):
            page, rows = first, list(first["rows"])
            while not page["exhausted"]:
                page = method("chat", after_id=page["next_after_id"], upper_id=first["upper_id"],
                              limit=2, max_bytes=10_000)
                assert page["upper_id"] == first["upper_id"]
                rows.extend(page["rows"])
            assert rows == expected
            fresh = method("chat", limit=100, max_bytes=10_000)
            assert fresh["rows"][:-1] == expected
            assert fresh["upper_id"] == fresh["rows"][-1]["id"] > first["upper_id"]
        assert reader.message_page("chat", after_id=5, limit=2, max_bytes=10_000)["rows"] == [
            {"id": 7, "role": "user", "content": "new"},
        ]
        assert reader.event_page("chat", after_id=11, limit=2, max_bytes=10_000)["rows"] == [
            {"id": 12, "turn_id": "new-turn", "effect_id": None, "type": "proposal", "data": {"input": "new"}},
        ]


@pytest.mark.parametrize("method", ["message_page", "event_page"])
def test_page_arguments_validate_before_sql_and_empty_ranges_are_explicit(paged_database, method):
    with TurnStore(paged_database, read_only=True) as store:
        read, statements = getattr(store, method), []
        store._connection.set_trace_callback(statements.append)
        for name in ("limit", "max_bytes", "after_id", "upper_id"):
            invalid_values = (-1, True, False, 1.5, "2", None)
            if name == "limit":
                invalid_values += (0,)
            for invalid in invalid_values:
                if name == "upper_id" and invalid is None:
                    continue
                arguments = {"limit": 2, "max_bytes": 10_000, name: invalid}
                with pytest.raises(ValueError, match=f"^{name} must be a (nonnegative|positive) integer$"):
                    read("chat", **arguments)
        for invalid in (None, "", " \t", 3):
            with pytest.raises(ValueError, match="^session_id must be a nonempty string$"):
                read(invalid, limit=2, max_bytes=0)
        assert statements == []
        for session in ("empty", "missing"):
            assert read(session, limit=1, max_bytes=0) == {
                "rows": [], "upper_id": 0, "next_after_id": None, "exhausted": True,
            }
        assert read("chat", upper_id=0, limit=1, max_bytes=0) == {
            "rows": [], "upper_id": 0, "next_after_id": None, "exhausted": True,
        }
        assert read("chat", after_id=10**100, upper_id=10**100, limit=10**100, max_bytes=0) == {
            "rows": [], "upper_id": 10**100, "next_after_id": None, "exhausted": True,
        }
        assert not store._connection.in_transaction


@pytest.mark.parametrize("encoding", ["UTF-8", "UTF-16le", "UTF-16be"])
def test_page_budgets_charge_complete_compact_utf8_envelopes(tmp_path, encoding):
    path = tmp_path / "bytes.sqlite"
    with closing(sqlite3.connect(path)) as sql:
        sql.execute(f"PRAGMA encoding = '{encoding}'")
        sql.execute("CREATE TABLE encoding_marker (value TEXT)")
    with TurnStore(path) as store:
        store.create_session("chat")
        store.append_user_message("chat", "\u00e9\U0001f680\n")
        store.append_user_message("chat", "next")
        store.begin_turn("chat", "t", {"input": "\u00e9\U0001f680\n"})
    # Literal wire envelopes include identities, keys, punctuation, escaped LF
    # and multi-byte scalars; expected budgets are not computed by the encoder.
    message_bytes = b'{"id":1,"role":"user","content":"\xc3\xa9\xf0\x9f\x9a\x80\\n"}'
    next_bytes = b'{"id":2,"role":"user","content":"next"}'
    event_bytes = (b'{"id":1,"turn_id":"t","effect_id":null,"type":"proposal",'
                   b'"data":{"input":"\xc3\xa9\xf0\x9f\x9a\x80\\n"}}')
    with TurnStore(path, read_only=True) as reader:
        for method, size in ((reader.message_page, len(message_bytes)), (reader.event_page, len(event_bytes))):
            exact = method("chat", limit=1, max_bytes=size)
            assert len(exact["rows"]) == 1
            for budget in (0, size - 1):
                with pytest.raises(ValueError, match="^page exceeds max_bytes$") as caught:
                    method("chat", limit=1, max_bytes=budget)
                assert caught.value.__traceback__ is not None
                assert not reader._connection.in_transaction
                with closing(sqlite3.connect(path, timeout=0)) as writer:
                    writer.execute("UPDATE messages SET content = content")
                    writer.commit()
        assert len(reader.message_page("chat", limit=2, max_bytes=len(message_bytes + next_bytes))["rows"]) == 2
        # The first row fits, but the selected second row does not: no prefix.
        with pytest.raises(ValueError, match="^page exceeds max_bytes$"):
            reader.message_page("chat", limit=2, max_bytes=len(message_bytes + next_bytes) - 1)


def test_pages_decode_only_selected_payloads_and_release_failed_readers(paged_database):
    with closing(sqlite3.connect(paged_database)) as sql:
        sql.execute("PRAGMA ignore_check_constraints = ON")
        sql.execute("UPDATE messages SET content = CAST(x'ff' AS TEXT) WHERE message_id IN (2, 3)")
        sql.execute("UPDATE events SET payload_json = ? WHERE event_id IN (2, 3)",
                    ('{"fake-private-member":"fake-private-body","fake-private-member":2}',))
        sql.execute("UPDATE events SET kind = CAST(x'ff' AS TEXT) WHERE event_id = 5")
        sql.commit()
    before = raw_database_snapshot(paged_database)
    with TurnStore(paged_database, read_only=True) as reader:
        # Invalid payloads occupy the identity-only lookahead and later rows.
        for method, expected in ((reader.message_page, PAGE_MESSAGES[0]), (reader.event_page, PAGE_EVENTS[0])):
            page = method("chat", limit=1, max_bytes=10_000)
            assert page["rows"] == [expected]
            assert page["next_after_id"] == 1 and not page["exhausted"]
        error = assert_private_decode_failure(
            lambda: reader.event_page("chat", after_id=1, limit=2, max_bytes=10_000),
        )
        assert error.__traceback__ is not None
        for method, after in ((reader.message_page, 1), (reader.event_page, 3)):
            with pytest.raises(ValueError, match="^invalid stored turn text$") as caught:
                method("chat", after_id=after, limit=2, max_bytes=10_000)
            assert caught.value.__suppress_context__
            assert not reader._connection.in_transaction
            with closing(sqlite3.connect(paged_database, timeout=0)) as writer:
                writer.execute("UPDATE messages SET content = content WHERE message_id = 1")
                writer.commit()
        assert reader.message_page("chat", after_id=3, limit=2, max_bytes=10_000)["rows"] == PAGE_MESSAGES[2:]
        assert reader.event_page("chat", after_id=5, limit=4, max_bytes=10_000)["rows"] == PAGE_EVENTS[3:]
    assert raw_database_snapshot(paged_database)[1:] == before[1:]


@pytest.mark.parametrize("method", ["message_page", "event_page"])
def test_pages_preserve_caller_snapshot_on_success_and_failure(paged_database, method):
    with TurnStore(paged_database) as reader:
        connection = reader._connection
        connection.execute("SAVEPOINT caller")
        if method == "message_page":
            connection.execute("INSERT INTO messages(session_id, role, content) VALUES ('chat', 'user', 'local')")
        else:
            connection.execute("INSERT INTO events(session_id, kind, payload_json) VALUES ('chat', 'proposal', '{}')")
        read = getattr(reader, method)
        assert read("chat", limit=100, max_bytes=10_000)["rows"][-1]["id"] in (7, 12)
        with pytest.raises(ValueError, match="^page exceeds max_bytes$"):
            read("chat", limit=2, max_bytes=0)
        assert connection.in_transaction
        connection.execute("ROLLBACK TO caller")
        assert connection.in_transaction
        connection.execute("RELEASE caller")
        assert read("chat", limit=100, max_bytes=10_000)["rows"] == (
            PAGE_MESSAGES if method == "message_page" else PAGE_EVENTS
        )


@pytest.mark.parametrize("read_only", [False, True])
def test_event_page_filters_exact_turn_under_fixed_budget(tmp_path, read_only):
    path = tmp_path / "events.sqlite"
    with TurnStore(path) as writer:
        writer.create_session("chat")
        writer.create_session("other")
        writer.begin_turn("chat", "old", {"text": "x" * 100_001})
        writer.begin_turn("chat", "current", {"input": "\u00e9\U0001f680\n"})
        writer.begin_turn("other", "foreign", {})
        writer.record_attempt("current", "effect", tool_call())
        writer.begin_turn("chat", "later", {})
        writer.record_observation("current", "effect", {"output": "\u03b2"})
        writer.record_attempt("later", "later-effect", tool_call("later-call"))
    with closing(sqlite3.connect(path)) as sql, sql:
        sql.execute("UPDATE events SET payload_json = '{' WHERE event_id IN (3, 5)")
        sql.execute("UPDATE events SET payload_json = CAST(x'ff' AS TEXT) WHERE event_id = 7")
    expected = [
        {"id": 2, "turn_id": "current", "effect_id": None, "type": "proposal",
         "data": {"input": "\u00e9\U0001f680\n"}},
        {"id": 4, "turn_id": "current", "effect_id": "effect", "type": "attempt", "data": tool_call()},
        {"id": 6, "turn_id": "current", "effect_id": "effect", "type": "observation", "data": {"output": "\u03b2"}},
    ]
    first_bytes = (b'{"id":2,"turn_id":"current","effect_id":null,"type":"proposal",'
                   b'"data":{"input":"\xc3\xa9\xf0\x9f\x9a\x80\\n"}}')
    size = sum(len(json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode()) for row in expected)
    before = path.read_bytes()
    with TurnStore(path, read_only=read_only) as reader:
        arguments = dict(turn_id="current", limit=3, max_bytes=size)
        assert reader.event_page("chat", **arguments) == {
            "rows": expected, "upper_id": 6, "next_after_id": None, "exhausted": True}
        assert reader.event_page("chat", upper_id=7, **arguments) == {
            "rows": expected, "upper_id": 7, "next_after_id": None, "exhausted": True}
        assert reader.event_page("chat", after_id=6, upper_id=7, **arguments) == {
            "rows": [], "upper_id": 7, "next_after_id": None, "exhausted": True}
        first = reader.event_page("chat", turn_id="current", limit=1, max_bytes=len(first_bytes))
        assert first == {"rows": expected[:1], "upper_id": 6, "next_after_id": 2, "exhausted": False}
        for budget, count in ((size - 1, 3), (len(first_bytes) - 1, 1)):
            with pytest.raises(ValueError, match="^page exceeds max_bytes$"):
                reader.event_page("chat", turn_id="current", limit=count, max_bytes=budget)
            assert not reader._connection.in_transaction
        first["rows"][0]["data"]["input"] = "detached"
        assert reader.event_page("chat", **arguments)["rows"] == expected
        for turn_id in ("missing", "foreign"):
            assert reader.event_page("chat", turn_id=turn_id, limit=1, max_bytes=0) == {
                "rows": [], "upper_id": 0, "next_after_id": None, "exhausted": True}
        with pytest.raises(ValueError, match="max_bytes"):
            reader.event_page("chat", limit=10, max_bytes=size)
    assert path.read_bytes() == before
    with closing(sqlite3.connect(path, timeout=0)) as sql, sql:
        assert sql.execute("SELECT count(*) FROM events WHERE session_id='chat' AND turn_id='current'").fetchone() == (3,)
        sql.execute("UPDATE events SET payload_json = '{' WHERE event_id = 4")
    with TurnStore(path, read_only=read_only) as reader:
        assert reader.event_page("chat", turn_id="current", limit=1, max_bytes=size)["rows"] == expected[:1]
        with pytest.raises(ValueError, match="invalid stored turn JSON"):
            reader.event_page("chat", **arguments)
        assert not reader._connection.in_transaction
        with closing(sqlite3.connect(path, timeout=0)) as sql, sql:
            sql.execute("UPDATE events SET payload_json = '{}' WHERE event_id = 4")
    print("Selected 3 current events; earlier payloads not decoded")


def test_event_page_validates_turn_before_sql_and_preserves_literal_selection(paged_database):
    literal = " t'_%\x00\u00e9\U0001f680 "
    with TurnStore(paged_database) as writer:
        writer.begin_turn("chat", literal, {"literal": True})
        writer.begin_turn("chat", "t", {"literal": False})
    with TurnStore(paged_database, read_only=True) as reader:
        statements = []
        reader._connection.set_trace_callback(statements.append)
        for invalid in ("", " \t", True, 3, [], {}):
            with pytest.raises(ValueError, match="^turn_id must be a nonempty string$"):
                reader.event_page("chat", turn_id=invalid, limit=1, max_bytes=1000)
        assert statements == []
        reader._connection.set_trace_callback(None)
        selected = reader.event_page("chat", turn_id=literal, limit=1, max_bytes=1000)
        assert selected == {"rows": [{"id": 12, "turn_id": literal, "effect_id": None,
                                     "type": "proposal", "data": {"literal": True}}],
                            "upper_id": 12, "next_after_id": None, "exhausted": True}


@pytest.mark.parametrize("read_only", [False, True])
def test_filtered_event_page_snapshot_and_captured_boundary(paged_database, read_only):
    with closing(sqlite3.connect(paged_database)) as sql:
        assert sql.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
    with TurnStore(paged_database) as writer, TurnStore(paged_database, read_only=read_only) as reader:
        connection = reader._connection
        appends = []

        def append_between_reads(statement):
            if statement.startswith("SELECT") and "MAX(" not in statement and not appends:
                writer.record_attempt("pending", "new", tool_call("new-call"))
                appends.append(True)

        connection.set_trace_callback(append_between_reads)
        first = reader.event_page("chat", turn_id="pending", limit=1, max_bytes=1000)
        connection.set_trace_callback(None)
        assert appends and first["upper_id"] == 11 and first["next_after_id"] == 9
        last = reader.event_page("chat", turn_id="pending", after_id=9, upper_id=11, limit=1, max_bytes=1000)
        assert last == {"rows": PAGE_EVENTS[-1:], "upper_id": 11, "next_after_id": None, "exhausted": True}
        assert not connection.in_transaction
        connection.execute("SAVEPOINT caller")
        if not read_only:
            connection.execute(
                "INSERT INTO events(session_id,turn_id,kind,payload_json) VALUES ('chat','pending','proposal','{}')")
        captured = reader.event_page("chat", turn_id="pending", limit=10, max_bytes=1000)
        if read_only:
            writer.record_attempt("pending", "newer", tool_call("newer-call"))
        else:
            assert captured["rows"][-1]["type"] == "proposal" and captured["upper_id"] == 13
        assert reader.event_page("chat", turn_id="pending", limit=10, max_bytes=1000) == captured
        with pytest.raises(ValueError, match="max_bytes"):
            reader.event_page("chat", turn_id="pending", limit=10, max_bytes=0)
        assert connection.in_transaction
        connection.execute("ROLLBACK TO caller")
        connection.execute("RELEASE caller")
        fresh = reader.event_page("chat", turn_id="pending", limit=10, max_bytes=1000)
        assert fresh["rows"][:2] == PAGE_EVENTS[-2:] and fresh["upper_id"] > 11


def test_event_page_preserves_admitted_deep_json_and_exact_byte_budget(tmp_path):
    # Probe in an isolated child: decoder nesting budgets differ by Python
    # version and call depth. Never alter the interpreter's recursion settings.
    script = r'''
import sqlite3, sys
from contextlib import closing
from plaino.store import TurnStore

path = sys.argv[1]
recursion_limit = sys.getrecursionlimit()
with TurnStore(path) as store:
    store.create_session("chat")
    store.begin_turn("chat", "t", {})

def payload(depth):
    return ('{"items":' + '[' * depth + '0' + ']' * depth
            + ',"\u00e9\\n":[null,true,false,-0.0,1e+30,"\U0001f680\\t",{},[]]}')

with closing(sqlite3.connect(path)) as sql, TurnStore(path, read_only=True) as reader:
    def replace(depth):
        sql.execute("UPDATE events SET payload_json = ?", (payload(depth),))
        sql.commit()

    # Find the unchanged complete reader's admission boundary, so the test
    # exercises the extra envelope depth on every supported decoder runtime.
    low, high = 0, max(4000, recursion_limit * 4)
    replace(high)
    try:
        reader.events("chat")
    except ValueError as error:
        assert str(error) == "invalid stored turn JSON"
    else:
        raise AssertionError("probe must exceed the stored decoder limit")
    while low + 1 < high:
        middle = (low + high) // 2
        replace(middle)
        try:
            reader.events("chat")
        except ValueError as error:
            assert str(error) == "invalid stored turn JSON"
            high = middle
        else:
            low = middle
    assert low > 100
    replace(low)

# Reopen the real file before testing the selected page and its byte allowance.
with TurnStore(path, read_only=True) as reader:
    complete = reader.events("chat")
    assert len(complete) == 1
    envelope = ('{"id":1,"turn_id":"t","effect_id":null,"type":"proposal","data":'
                + payload(low) + '}')
    exact_size = len(envelope.encode("utf-8"))
    for allowance in (100_000, exact_size):
        page = reader.event_page("chat", limit=1, max_bytes=allowance)
        assert page.keys() == {"rows", "upper_id", "next_after_id", "exhausted"}
        assert page["upper_id"] == 1 and page["exhausted"]
        assert page["next_after_id"] is None
        row, = page["rows"]
        assert {key: value for key, value in row.items() if key != "data"} == {
            "id": 1, "turn_id": "t", "effect_id": None, "type": "proposal",
        }
        # Inspect iteratively; ordinary deep equality can itself recurse.
        for data in (complete[0]["data"], row["data"]):
            assert list(data) == ["items", "\u00e9\n"]
            assert data["\u00e9\n"] == [None, True, False, -0.0, 1e30, "\U0001f680\t", {}, []]
            leaf = data["items"]
            for _ in range(low):
                assert isinstance(leaf, list) and len(leaf) == 1
                leaf = leaf[0]
            assert leaf == 0
        assert not reader._connection.in_transaction
    try:
        reader.event_page("chat", limit=1, max_bytes=exact_size - 1)
    except ValueError as error:
        assert str(error) == "page exceeds max_bytes"
    else:
        raise AssertionError("one-byte-short allowance must fail the page")
    assert not reader._connection.in_transaction
    with closing(sqlite3.connect(path, timeout=0)) as writer:
        writer.execute("UPDATE events SET payload_json = payload_json")
        writer.commit()
assert sys.getrecursionlimit() == recursion_limit
'''
    completed = subprocess.run(
        [sys.executable, "-B", "-c", script, str(tmp_path / "deep-page.sqlite")],
        capture_output=True, text=True, timeout=30,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")},
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert completed.stdout == completed.stderr == ""


@pytest.fixture
def recovery_pages_database(tmp_path):
    path = tmp_path / "recovery-pages.sqlite"
    with TurnStore(path) as store:
        for session in ("chat", "other", "empty"):
            store.create_session(session)
        store.begin_turn("chat", "z\u00e9", {"input": "caf\u00e9\r\n", "extra": [None, True]})
        store.begin_turn("other", "excluded-1", {"input": "excluded"})
        store.begin_turn("chat", "a\U0001f680", {"input": "uncertain"})
        store.record_attempt("a\U0001f680", "unknown", {
            "call_id": "c-u", "name": "send", "arguments": '{"to":"caf\u00e9"}',
        })
        store.begin_turn("other", "excluded-2", {})
        store.begin_turn("chat", "m\u0301", {"input": "observed"})
        store.record_attempt("m\u0301", "seen", {"call_id": "c-o", "name": "read", "arguments": {}})
        store.record_observation("m\u0301", "seen", {"output": "found", "extra": [1.5]})
        store.begin_turn("chat", "b\u03b2", {"input": "published"})
        store.record_attempt("b\u03b2", "published", {"call_id": "c-p", "name": "read", "arguments": {}})
        store.record_observation("b\u03b2", "published", {"output": "done"})
        store.publish_turn("b\u03b2", {"output": ["answer"], "receipt": "original"})
    return path


RECOVERY_ROWS = [
    {"id": 1, "turn_id": "z\u00e9", "session_id": "chat", "status": "proposed",
     "request": {"input": "caf\u00e9\r\n", "extra": [None, True]}, "response": None, "effects": []},
    {"id": 3, "turn_id": "a\U0001f680", "session_id": "chat", "status": "needs_reconciliation",
     "request": {"input": "uncertain"}, "response": None, "effects": [
         {"effect_id": "unknown", "call_id": "c-u", "status": "unknown",
          "tool_call": {"call_id": "c-u", "name": "send", "arguments": '{"to":"caf\u00e9"}'}, "result": None},
     ]},
    {"id": 5, "turn_id": "m\u0301", "session_id": "chat", "status": "proposed",
     "request": {"input": "observed"}, "response": None, "effects": [
         {"effect_id": "seen", "call_id": "c-o", "status": "observed",
          "tool_call": {"call_id": "c-o", "name": "read", "arguments": {}},
          "result": {"output": "found", "extra": [1.5]}},
     ]},
    {"id": 6, "turn_id": "b\u03b2", "session_id": "chat", "status": "published",
     "request": {"input": "published"}, "response": {"output": ["answer"], "receipt": "original"}, "effects": [
         {"effect_id": "published", "call_id": "c-p", "status": "observed",
          "tool_call": {"call_id": "c-p", "name": "read", "arguments": {}}, "result": {"output": "done"}},
     ]},
]


def test_recovery_pages_reopen_complete_records_and_preserve_originals(recovery_pages_database):
    before = raw_database_snapshot(recovery_pages_database), recovery_pages_database.read_bytes()
    with TurnStore(recovery_pages_database, read_only=True) as reader:
        first = reader.recovery_page("chat", limit=2, max_effects=1, max_bytes=10_000)
        assert first == {"rows": RECOVERY_ROWS[:2], "upper_id": 6, "next_after_id": 3, "exhausted": False}
        second = reader.recovery_page("chat", limit=2, max_effects=2, max_bytes=10_000,
                                      after_id=first["next_after_id"], upper_id=first["upper_id"])
        assert second == {"rows": RECOVERY_ROWS[2:], "upper_id": 6, "next_after_id": None, "exhausted": True}
        assert first["rows"] + second["rows"] == RECOVERY_ROWS
        assert reader.recover("chat") == [{k: v for k, v in row.items() if k != "id"} for row in RECOVERY_ROWS]
        first["rows"][0]["request"]["extra"].clear()
        second["rows"][-1]["effects"][0]["result"].clear()
        assert reader.recovery_page("chat", limit=4, max_effects=3, max_bytes=10_000)["rows"] == RECOVERY_ROWS
        assert not reader._connection.in_transaction
    assert (raw_database_snapshot(recovery_pages_database), recovery_pages_database.read_bytes()) == before


def test_unpublished_page_counts_effects_without_reading_bodies(paged_database):
    with TurnStore(paged_database) as store:
        store.record_attempt("pending", "known", tool_call("known-call"))
        store.record_observation("pending", "known", {})
        store.begin_turn("chat", "observed", {})
        store.record_attempt("observed", "only", tool_call("only-call"))
        store.record_observation("observed", "only", {})
        store.begin_turn("other", "last", {})
        store.publish_turn("last", {})
    with closing(sqlite3.connect(paged_database)) as sql, sql:
        sql.execute("UPDATE turns SET request_json = CAST(x'ff' AS TEXT)")
        sql.execute("UPDATE turns SET response_json = x'ff' WHERE response_json IS NOT NULL")
        sql.execute("UPDATE effects SET tool_call_json = x'ff'")
        sql.execute("UPDATE effects SET result_json = 'null' WHERE result_json IS NOT NULL")
        sql.execute("UPDATE messages SET content = x'ff'")
        sql.execute("UPDATE events SET payload_json = x'ff'")
    before = raw_database_snapshot(paged_database)
    with TurnStore(paged_database, read_only=True) as store:
        assert store.unpublished_page(limit=3, max_metadata_bytes=100) == {
            "rows": [
                {"id": 3, "session_id": "chat", "turn_id": "pending", "attempt_count": 2, "unobserved_count": 1},
                {"id": 4, "session_id": "other", "turn_id": "other-pending", "attempt_count": 0, "unobserved_count": 0},
                {"id": 5, "session_id": "chat", "turn_id": "observed", "attempt_count": 1, "unobserved_count": 0},
            ], "upper_id": 6, "next_after_id": None, "exhausted": True,
        }
    assert raw_database_snapshot(paged_database) == before


def test_unpublished_page_counts_without_loading_large_observations_on_read_only_store(tmp_path):
    path = tmp_path / "observations.sqlite"
    with TurnStore(path) as store:
        store.create_session("returning")
        store.begin_turn("returning", "unsent", {})
        store.create_session("other")
        store.begin_turn("other", "published", {})
        store.record_attempt("published", "done", tool_call())
        store.record_observation("published", "done", {"output": "a" * (1 << 20)})
        store.publish_turn("published", {})
        store.begin_turn("returning", "observed", {})
        store.record_attempt("observed", "large", tool_call("second"))
        store.record_observation("observed", "large", {"output": "b" * (1 << 20)})
    with TurnStore(path, read_only=True) as store:
        store._connection.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 65536)
        assert store.unpublished_page(limit=1, max_metadata_bytes=15, upper_id=1) == {
            "rows": [{"id": 1, "session_id": "returning", "turn_id": "unsent",
                      "attempt_count": 0, "unobserved_count": 0}],
            "upper_id": 1, "next_after_id": None, "exhausted": True,
        }
        assert store.unpublished_page(limit=1, max_metadata_bytes=17, after_id=1)["rows"] == [
            {"id": 3, "session_id": "returning", "turn_id": "observed",
             "attempt_count": 1, "unobserved_count": 0},
        ]


@pytest.mark.parametrize("encoding", ["UTF-8", "UTF-16le", "UTF-16be"])
def test_unpublished_page_ignores_oversized_off_page_effect_key(tmp_path, encoding):
    path = tmp_path / "effect-keys.sqlite"
    with closing(sqlite3.connect(path)) as sql:
        sql.execute(f"PRAGMA encoding='{encoding}'")
        sql.execute("CREATE TABLE seed (value TEXT)")
    with TurnStore(path) as store:
        store.create_session("a")
        store.begin_turn("a", "t", {})
        large_id = "f" * (1 << 20)
        store.begin_turn("a", large_id, {})
        store.record_attempt(large_id, "large", tool_call("outside"))
        store.begin_turn("a", "u", {})
        store.record_attempt("u", "small", tool_call("inside"))
    with TurnStore(path, read_only=True) as store:
        store._connection.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 65536)
        first = {"id": 1, "session_id": "a", "turn_id": "t", "attempt_count": 0, "unobserved_count": 0}
        assert store.unpublished_page(limit=1, max_metadata_bytes=2, upper_id=1) == {
            "rows": [first], "upper_id": 1, "next_after_id": None, "exhausted": True}
        assert store.unpublished_page(limit=1, max_metadata_bytes=2) == {
            "rows": [first], "upper_id": 3, "next_after_id": 1, "exhausted": False}
        assert store.unpublished_page(limit=1, max_metadata_bytes=2, after_id=2)["rows"] == [
            {**first, "id": 3, "turn_id": "u", "attempt_count": 1, "unobserved_count": 1}]


@pytest.mark.parametrize("locator, budget", [("unpublished_page", 2), ("unobserved_page", 4)])
def test_locator_page_does_not_fetch_large_identity_past_limit(tmp_path, locator, budget):
    path = tmp_path / "lookahead.sqlite"
    with TurnStore(path) as store:
        store.create_session("a")
        store.begin_turn("a", "t", {})
        large_id = "f" * (1 << 20)
        if locator == "unpublished_page":
            store.create_session(large_id)
            store.begin_turn(large_id, "u", {})
        else:
            store.record_attempt("t", "e", tool_call("c"))
            store.begin_turn("a", "u", {})
            store.record_attempt("u", large_id, tool_call("d"))
    with TurnStore(path, read_only=True) as store:
        store._connection.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 65536)
        read = getattr(store, locator)
        page = read(limit=1, max_metadata_bytes=budget)
        assert page["upper_id"] == 2 and page["next_after_id"] == 1 and not page["exhausted"]
        assert [row["turn_id"] for row in page["rows"]] == ["t"]
        assert read(limit=1, max_metadata_bytes=budget, upper_id=1) == {
            "rows": page["rows"], "upper_id": 1, "next_after_id": None, "exhausted": True,
        }


def test_unpublished_page_snapshots_then_refreshes_within_boundary(paged_database):
    with closing(sqlite3.connect(paged_database)) as sql:
        assert sql.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
    with TurnStore(paged_database) as writer, TurnStore(paged_database, read_only=True) as reader:
        writer.begin_turn("chat", "remaining", {})
        writer.record_attempt("remaining", "later", tool_call("later-call"))
        committed = []

        def change_after_boundary(statement):
            if statement.startswith("SELECT") and "MAX(" not in statement and not committed:
                writer.record_observation("pending", "unknown", {})
                writer.publish_turn("other-pending", {})
                writer.record_observation("remaining", "later", {})
                writer.begin_turn("other", "new", {})
                committed.append(True)

        reader._connection.set_trace_callback(change_after_boundary)
        try:
            first = reader.unpublished_page(limit=1, max_metadata_bytes=100)
        finally:
            reader._connection.set_trace_callback(None)
        assert committed and first["rows"][0]["unobserved_count"] == 1
        assert first["upper_id"] == 5 and first["next_after_id"] == 3 and not first["exhausted"]
        rest = reader.unpublished_page(limit=10, max_metadata_bytes=100, after_id=first["next_after_id"],
                                       upper_id=first["upper_id"])
        assert rest == {
            "rows": [{"id": 5, "session_id": "chat", "turn_id": "remaining",
                      "attempt_count": 1, "unobserved_count": 0}],
            "upper_id": 5, "next_after_id": None, "exhausted": True,
        }
        assert reader.unpublished_page(limit=1, max_metadata_bytes=100, after_id=5)["rows"][0]["turn_id"] == "new"


def test_unpublished_page_identity_budget_and_caller_savepoint(tmp_path):
    path = tmp_path / "unpublished.sqlite"
    with closing(sqlite3.connect(path)) as sql:
        sql.execute("PRAGMA encoding='UTF-16le'")
        sql.execute("CREATE TABLE seed (value TEXT)")
    with TurnStore(path) as store:
        for name in ("limit", "max_metadata_bytes", "after_id", "upper_id"):
            with pytest.raises(ValueError, match=name):
                store.unpublished_page(**{"limit": 1, "max_metadata_bytes": 10, name: True})
        assert store.unpublished_page(limit=1, max_metadata_bytes=0) == {
            "rows": [], "upper_id": 0, "next_after_id": None, "exhausted": True}
        store.create_session("\u00e9")
        store.begin_turn("\u00e9", "\U0001f680", {})
        store.begin_turn("\u00e9", "x", {})
        with pytest.raises(ValueError, match="increase max_metadata_bytes"):
            store.unpublished_page(limit=2, max_metadata_bytes=5)
        assert not store._connection.in_transaction
        first = store.unpublished_page(limit=2, max_metadata_bytes=6)
        assert first["next_after_id"] == 1 and not first["exhausted"]
        assert store.unpublished_page(limit=2, max_metadata_bytes=8) == first
        last = store.unpublished_page(limit=1, after_id=1, upper_id=2, max_metadata_bytes=3)
        assert last["exhausted"] and last["rows"][0]["turn_id"] == "x"
        assert store.unpublished_page(limit=10**30, max_metadata_bytes=9)["rows"] == first["rows"] + last["rows"]
        connection = store._connection
        connection.execute("SAVEPOINT caller")
        connection.execute("INSERT INTO sessions(session_id) VALUES (x'61')")
        connection.execute("UPDATE turns SET session_id = x'61' WHERE rowid = 2")
        assert store.unpublished_page(limit=1, max_metadata_bytes=6) == first
        with pytest.raises(ValueError, match="invalid stored turn text"):
            store.unpublished_page(limit=2, max_metadata_bytes=100)
        connection.execute("ROLLBACK TO caller")
        connection.execute("RELEASE caller")
        assert store.unpublished_page(limit=1, after_id=1, max_metadata_bytes=3) == last


def test_unobserved_page_validates_before_sql_and_handles_empty_and_large_positions(tmp_path):
    path = tmp_path / "empty-pages.sqlite"
    with TurnStore(path) as store:
        statements = []
        store._connection.set_trace_callback(statements.append)
        for name in ("limit", "max_metadata_bytes", "after_id", "upper_id"):
            for invalid in (-1, True, False, 1.0, "2", None, 0):
                if (invalid is None and name == "upper_id") or (type(invalid) is int and invalid == 0 and name != "limit"):
                    continue
                arguments = {"limit": 2, "max_metadata_bytes": 100, name: invalid}
                with pytest.raises(ValueError, match=f"^{name} must be a .* integer$"):
                    store.unobserved_page(**arguments)
        assert statements == []
        store._connection.set_trace_callback(None)
        assert store.unobserved_page(limit=2, max_metadata_bytes=0) == {
            "rows": [], "upper_id": 0, "next_after_id": None, "exhausted": True}
        store.create_session("one")
        store.begin_turn("one", "turn", {})
        store.record_attempt("turn", "effect", tool_call())
        huge = 10**100
        assert store.unobserved_page(limit=huge, max_metadata_bytes=huge, upper_id=huge) == {
            "rows": [{"id": 1, "turn_position": 1, "session_id": "one", "turn_id": "turn",
                      "effect_id": "effect", "call_id": "call-1"}], "upper_id": huge,
            "next_after_id": None, "exhausted": True}
        for after, upper in ((1, 1), (2, 1), (huge, None), (huge, huge), (0, 0)):
            assert store.unobserved_page(limit=2, max_metadata_bytes=0, after_id=after, upper_id=upper) == {
                "rows": [], "upper_id": 1 if upper is None else upper, "next_after_id": None, "exhausted": True}


def test_unobserved_page_uses_one_snapshot_for_boundary_rows_and_lookahead(paged_database):
    with closing(sqlite3.connect(paged_database)) as sql:
        assert sql.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
    with TurnStore(paged_database) as writer, TurnStore(paged_database, read_only=True) as reader:
        writer.record_attempt("other-pending", "next", tool_call("next-call"))
        commits = []

        def observe_between_reads(statement):
            if statement.startswith("SELECT") and "MAX(" not in statement and not commits:
                writer.record_observation("pending", "unknown", {"output": "settled"})
                writer.record_observation("other-pending", "next", {"output": "settled"})
                commits.append(True)

        reader._connection.set_trace_callback(observe_between_reads)
        try:
            page = reader.unobserved_page(limit=1, max_metadata_bytes=100)
        finally:
            reader._connection.set_trace_callback(None)
        assert commits and page["upper_id"] == 4 and page["next_after_id"] == 3
        assert page["rows"][0]["effect_id"] == "unknown" and not page["exhausted"]
        assert reader.unobserved_page(limit=1, max_metadata_bytes=0) == {
            "rows": [], "upper_id": 4, "next_after_id": None, "exhausted": True}


def test_unobserved_page_fences_inserts_but_drops_new_observations(paged_database):
    with TurnStore(paged_database) as writer:
        writer.record_attempt("other-pending", "next", tool_call("next-call"))
        writer.record_attempt("pending", "seen", tool_call("seen-call"))
        writer.record_observation("pending", "seen", {"output": "done"})
    with closing(sqlite3.connect(paged_database)) as sql, sql:
        sql.execute("UPDATE turns SET request_json = '{'")
        sql.execute("UPDATE effects SET tool_call_json = CAST(x'ff' AS TEXT)")
        sql.execute("UPDATE effects SET result_json = 'null' WHERE effect_id = 'seen'")
    with TurnStore(paged_database, read_only=True) as store:
        reads = []

        def metadata_only(action, table, column, *_):
            if action == sqlite3.SQLITE_READ:
                reads.append((table, column))
                if table not in ("turns", "effects") or column in ("request_json", "response_json", "tool_call_json"):
                    return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        store._connection.set_authorizer(metadata_only)
        first = store.unobserved_page(limit=1, max_metadata_bytes=100)
        assert ("effects", "result_json") in reads
        assert first == {
            "rows": [{"id": 3, "turn_position": 3, "session_id": "chat", "turn_id": "pending",
                      "effect_id": "unknown", "call_id": "pending-call"}],
            "upper_id": 5, "next_after_id": 3, "exhausted": False,
        }
        with TurnStore(paged_database) as writer:
            writer.record_observation("other-pending", "next", {"output": "settled"})
            writer.record_attempt("other-pending", "new", tool_call("new-call"))
        second = store.unobserved_page(
            limit=1, max_metadata_bytes=0, after_id=first["next_after_id"], upper_id=first["upper_id"],
        )
        assert second == {"rows": [], "upper_id": 5, "next_after_id": None, "exhausted": True}
        assert store.unobserved_page(limit=10**30, max_metadata_bytes=100, after_id=3)["rows"] == [{
            "id": 6, "turn_position": 4, "session_id": "other", "turn_id": "other-pending",
            "effect_id": "new", "call_id": "new-call",
        }]


@pytest.mark.parametrize("encoding", ["UTF-8", "UTF-16be"])
def test_unobserved_page_charges_complete_literal_identities(tmp_path, encoding):
    path = tmp_path / "unobserved-budget.sqlite"
    with closing(sqlite3.connect(path)) as sql:
        sql.execute(f"PRAGMA encoding = '{encoding}'")
        sql.execute("CREATE TABLE encoding_marker (value TEXT)")
    with TurnStore(path) as store:
        store.create_session(" caf\u00e9 ")
        store.begin_turn(" caf\u00e9 ", "\U0001f680", {})
        store.record_attempt("\U0001f680", "e\u0301", tool_call("\u03b2"))
        store.record_attempt("\U0001f680", "a", tool_call("b"))
    with TurnStore(path, read_only=True) as store:
        with pytest.raises(ValueError, match="max_metadata_bytes") as caught:
            store.unobserved_page(limit=2, max_metadata_bytes=15)
        assert not store._connection.in_transaction and caught.value.__traceback__
        first = store.unobserved_page(limit=2, max_metadata_bytes=16)
        assert first == {
            "rows": [{"id": 1, "turn_position": 1, "session_id": " caf\u00e9 ", "turn_id": "\U0001f680",
                      "effect_id": "e\u0301", "call_id": "\u03b2"}],
            "upper_id": 2, "next_after_id": 1, "exhausted": False,
        }
        last = store.unobserved_page(limit=1, max_metadata_bytes=13, after_id=1, upper_id=2)
        assert last["exhausted"] and last["next_after_id"] is None
        assert store.unobserved_page(limit=2, max_metadata_bytes=28) == first
        assert store.unobserved_page(limit=2, max_metadata_bytes=29)["rows"] == first["rows"] + last["rows"]


@pytest.mark.parametrize("bad_call", ["CAST(x'ff' AS TEXT)", "x'61'", "' '"])
def test_unobserved_page_rejects_selected_corruption_and_releases_snapshot(paged_database, bad_call):
    with TurnStore(paged_database) as writer:
        writer.record_attempt("other-pending", "late", tool_call("late-call"))
        writer.record_attempt("other-pending", "last", tool_call("last-call"))
    with closing(sqlite3.connect(paged_database)) as sql, sql:
        sql.execute(f"UPDATE effects SET call_id = {bad_call} WHERE effect_id = 'late'")
    with TurnStore(paged_database, read_only=True) as store:
        assert store.unobserved_page(limit=1, max_metadata_bytes=100)["next_after_id"] == 3
        with pytest.raises(ValueError, match="invalid stored turn text|call_id must be a nonempty string") as error:
            store.unobserved_page(limit=3, max_metadata_bytes=100)
        assert error.value.__traceback__ and not store._connection.in_transaction
        with closing(sqlite3.connect(paged_database, timeout=0)) as writer, writer:
            writer.execute("UPDATE effects SET call_id = 'restored' WHERE effect_id = 'late'")


def test_unobserved_page_preserves_caller_changes_and_savepoint(paged_database):
    with TurnStore(paged_database) as store:
        connection = store._connection
        connection.execute("SAVEPOINT caller")
        connection.execute("UPDATE effects SET call_id = 'local' WHERE effect_id = 'unknown'")
        assert store.unobserved_page(limit=1, max_metadata_bytes=100)["rows"][0]["call_id"] == "local"
        with pytest.raises(ValueError, match="max_metadata_bytes"):
            store.unobserved_page(limit=1, max_metadata_bytes=0)
        assert connection.in_transaction
        connection.execute("ROLLBACK TO caller")
        connection.execute("RELEASE caller")
        assert store.unobserved_page(limit=1, max_metadata_bytes=100)["rows"][0]["call_id"] == "pending-call"


@pytest.mark.parametrize("encoding", ["UTF-8", "UTF-16le", "UTF-16be"])
def test_read_unobserved_attempt_charges_only_detached_compact_envelope(tmp_path, encoding):
    path = tmp_path / "attempt.sqlite"
    with closing(sqlite3.connect(path)) as database:
        database.execute(f"PRAGMA encoding = '{encoding}'")
    call = {**tool_call("next"), "arguments": '{ "path": "café\\n\\\"🚀" }', "native": [True, {"n": 3}]}
    with TurnStore(path) as writer:
        writer.create_session("chat")
        writer.begin_turn("chat", "turn", {})
        writer.record_attempt("turn", "first", tool_call())
        writer.record_observation("turn", "first", {"text": "x" * 70_000})
        writer.record_attempt("turn", "pending", call)
        writer.record_attempt("turn", "large", {**tool_call("sibling"), "arguments": "x" * 70_000})
        writer._connection.execute("UPDATE effects SET tool_call_json = x'ff' WHERE effect_id = 'first'")
        writer._connection.execute("UPDATE turns SET request_json = 'broken'")
        writer._connection.execute("UPDATE events SET payload_json = 'broken'")
    locator = {"id": 2, "turn_position": 1, "session_id": "chat", "turn_id": "turn",
               "effect_id": "pending", "call_id": "next"}
    expected = {**locator, "status": "unknown", "tool_call": call}
    size = len(json.dumps(expected, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    with TurnStore(path, read_only=True) as reader:
        reader._connection.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 4096)
        with pytest.raises(ValueError, match="no matching"):
            reader.read_unobserved_attempt({**locator, "id": 3}, max_bytes=size)
        attempt = reader.read_unobserved_attempt(locator, max_bytes=size)
        assert attempt == expected
        attempt["tool_call"]["native"].clear()
        assert reader.read_unobserved_attempt(locator, max_bytes=size) == expected
        for budget in (size - 1, 0, -1, True, 1000.0, None):
            with pytest.raises(ValueError, match="max_bytes"):
                reader.read_unobserved_attempt(locator, max_bytes=budget)


def test_read_unobserved_attempt_requires_current_complete_locator(paged_database):
    with TurnStore(paged_database) as writer:
        writer._connection.execute("PRAGMA journal_mode=WAL")
        writer.record_attempt("other-pending", "other-effect", tool_call("different"))
        selected, other = writer.unobserved_page(limit=2, max_metadata_bytes=256)["rows"]
        invalid = [None, {}, {**selected, "status": "unknown"}]
        for key in selected:
            wrong = (0, True, 2**63, 3.0) if key in ("id", "turn_position") else (" ", 42, "\ud800")
            invalid.extend({**selected, key: value} for value in (*wrong, other[key]))
        for locator in invalid:
            with pytest.raises(ValueError):
                writer.read_unobserved_attempt(locator, max_bytes=1024)
        expected = {**selected, "status": "unknown", "tool_call": tool_call("pending-call")}
        assert writer.read_unobserved_attempt(selected, max_bytes=1024) == expected
        with TurnStore(paged_database, read_only=True) as reader:
            reader._connection.execute("BEGIN")
            assert reader.read_unobserved_attempt(selected, max_bytes=1024) == expected
            writer.record_observation("pending", "unknown", {"output": "read back"})
            with pytest.raises(ValueError, match="max_bytes"):
                reader.read_unobserved_attempt(selected, max_bytes=0)
            assert reader.read_unobserved_attempt(selected, max_bytes=1024) == expected
            reader._connection.rollback()
            with pytest.raises(ValueError, match="no matching"):
                reader.read_unobserved_attempt(selected, max_bytes=1024)


def test_read_unobserved_attempt_rejects_published_or_damaged_evidence(paged_database):
    with TurnStore(paged_database) as store:
        locator, = store.unobserved_page(limit=1, max_metadata_bytes=256)["rows"]
        connection = store._connection
        connection.execute("BEGIN")
        connection.execute("UPDATE turns SET response_json = '{}' WHERE turn_id = 'pending'")
        with pytest.raises(ValueError, match="no matching"):
            store.read_unobserved_attempt(locator, max_bytes=1024)
        connection.rollback()
        for damaged in (json.dumps(tool_call("private-marker")), json.dumps(tool_call("pending-call")).encode(),
                        '{"call_id":"pending-call","name":"private-marker","name":"dup","arguments":{}}',
                        '"private-marker"',
                        '{"call_id":"pending-call","name":"private-marker","arguments":null}'):
            connection.execute("UPDATE effects SET tool_call_json = ? WHERE effect_id = 'unknown'", (damaged,))
            with pytest.raises(ValueError) as error:
                store.read_unobserved_attempt(locator, max_bytes=1024)
            assert "private-marker" not in "".join(traceback.format_exception(error.value))
        connection.execute("UPDATE effects SET tool_call_json = CAST(x'ff' AS TEXT) WHERE effect_id = 'unknown'")
        with pytest.raises(ValueError, match="invalid stored turn text"):
            store.read_unobserved_attempt(locator, max_bytes=1024)


@pytest.fixture
def dispatch_store(tmp_path):
    path = tmp_path / "dispatch.sqlite"
    with TurnStore(path) as store:
        store.create_session("chat")
        store.begin_turn("chat", "turn", {"input": "x" * 70_000})
        store.record_attempt("turn", "model", {**tool_call("request"), "type": "model_request",
                                               "arguments": {"input": "x" * 70_000}})
        store.record_observation("turn", "model", {"response": "ok"})
        for identity in ("manual", "settings"):
            call = {**tool_call(identity), "arguments": '{ "key": "caf\u00e9" }', "trace": [identity]}
            store.record_attempt("turn", identity, call)
            output = {"type": "function_call_output", "call_id": identity, "output": "\U0001f680"}
            terminal = {"phase": "failed", "handler_started": True, "call": call, "result": output}
            store.record_attempt("turn", "diag-" + identity, {
                "type": "dispatch_observation", "call_id": "turn:dispatch:" + identity,
                "name": "tools.dispatch.observation", "arguments": {"effect_id": identity, "observation": terminal},
            })
            store.record_observation("turn", "diag-" + identity, terminal)
        locator, = [item for item in store.unobserved_page(limit=5, max_metadata_bytes=512)["rows"]
                    if item["call_id"] == "settings"]
    return path, locator


def bounded_dispatch_row(cursor, values):
    assert not any(isinstance(value, (str, bytes)) and len(value) > 4096 for value in values)
    return sqlite3.Row(cursor, values)


@pytest.mark.parametrize("members,first,second", [
    ('"type":"dispatch_observation","name":"tools.dispatch.observation","arguments":{"effect_id":"manual"},%s',
     '"call_id":"other"', '"call_id":"turn:dispatch:settings"'),
    ('"name":"other","arguments":{"effect_id":"settings"},%s',
     '"type":"other"', '"type":"dispatch_observation"'),
    ('"type":"other","arguments":{"effect_id":"settings"},%s',
     '"name":"other"', '"name":"tools.dispatch.observation"'),
    ('"type":"dispatch_observation","name":"tools.dispatch.observation",%s',
     '"arguments":{"effect_id":"manual"}', '"arguments":{"effect_id":"settings"}'),
    ('"type":"dispatch_observation","name":"tools.dispatch.observation","arguments":{%s}',
     '"effect_id":"manual"', '"effect_id":"settings"'),
], ids=["call_id", "type", "name", "arguments", "effect_id"])
@pytest.mark.parametrize("reverse", [False, True])
def test_pending_dispatch_rejects_ambiguous_sibling_links(dispatch_store, members, first, second, reverse):
    path, locator = dispatch_store
    pair = (second, first) if reverse else (first, second)
    prefix = "" if first.startswith('"call_id"') else '"call_id":"other",'
    raw = "{" + prefix + members % ",".join(pair) + "}"
    with closing(sqlite3.connect(path)) as sql, sql:
        sql.execute("INSERT INTO effects VALUES ('other','turn','other',?,?)", (raw, json.dumps({"data": "x" * 70_000})))
    with TurnStore(path, read_only=True) as reader:
        reader._connection.row_factory = bounded_dispatch_row
        with pytest.raises(ValueError):
            reader.read_pending_dispatch(locator, max_bytes=4096, max_effects=6)


@pytest.mark.parametrize("field", ["arguments", "effect_id"])
@pytest.mark.parametrize("shadow_first", [True, False])
def test_pending_dispatch_checks_exact_sibling_keys(dispatch_store, field, shadow_first):
    path, locator = dispatch_store
    with closing(sqlite3.connect(path)) as sql:
        original, = sql.execute("SELECT tool_call_json FROM effects WHERE effect_id='diag-settings'").fetchone()
    call = json.loads(original)
    call["call_id"] = "competing"
    parent = call if field == "arguments" else call["arguments"]
    parent[field + "\0note"] = {"effect_id": "manual"} if field == "arguments" else "manual"
    if shadow_first:
        parent[field] = parent.pop(field)
    with TurnStore(path) as store:
        store.record_attempt("turn", "competing", call)
        store.record_observation("turn", "competing", call["arguments"]["observation"])
    with TurnStore(path, read_only=True) as reader:
        reader._connection.row_factory = bounded_dispatch_row
        with pytest.raises(ValueError, match="inconsistent dispatch identity"):
            reader.read_pending_dispatch(locator, max_bytes=4096, max_effects=6)


def test_pending_dispatch_excludes_pending_model_request(tmp_path):
    path = tmp_path / "pending.sqlite"
    request = {"call_id": "turn:model:0", "type": "model_request", "name": "responses.create",
               "arguments": {"input": [{"role": "user", "content": "x" * 70_000}]}}
    with TurnStore(path) as store:
        store.create_session("chat")
        store.begin_turn("chat", "turn", request["arguments"])
        store.record_attempt("turn", "model", request)
    with TurnStore(path, read_only=True) as reader:
        locator, = reader.unobserved_page(limit=1, max_metadata_bytes=512)["rows"]
        assert reader.read_unobserved_attempt(locator, max_bytes=80_000)["tool_call"] == request
        reader._connection.row_factory = bounded_dispatch_row
        with pytest.raises(ValueError):
            reader.read_pending_dispatch(locator, max_bytes=4096, max_effects=1)


@pytest.mark.parametrize("collision", ["foreign", "model", "type", "name", "effect_id", "shadow", "[]", "{}"])
def test_pending_dispatch_rejects_collision_before_loading_bodies(tmp_path, collision):
    path = tmp_path / "collision.sqlite"
    identity = collision if collision in ("[]", "{}") else "id"
    with TurnStore(path) as store:
        store.create_session("chat")
        store.begin_turn("chat", "turn", {})
        store.record_attempt("turn", identity, {**tool_call("settings"), "arguments": "{}"})
        owner = "turn"
        if collision == "foreign":
            owner = "foreign"
            store.create_session("other")
            store.begin_turn("other", owner, {})
        call = {"type": "dispatch_observation", "name": "tools.dispatch.observation",
                "call_id": "turn:dispatch:" + identity,
                "arguments": {"effect_id": identity, "observation": {"input": "x" * 70_000}}}
        if collision == "model":
            call.update(type="model_request", name="model", arguments={"input": "x" * 70_000})
        elif collision in ("[]", "{}"):
            call["arguments"]["effect_id"] = json.loads(identity)
        elif collision == "shadow":
            call["arguments"] = {"effect_id\0note": identity, **call["arguments"], "effect_id": "other"}
        elif collision == "effect_id":
            call["arguments"]["effect_id"] = "other"
        elif collision != "foreign":
            call[collision] = "other"
        store.record_attempt(owner, "collision", call)
        store.record_observation(owner, "collision", {"output": "y" * 80_000})
    with TurnStore(path, read_only=True) as reader:
        locator, = reader.unobserved_page(limit=1, max_metadata_bytes=512)["rows"]
        reader._connection.row_factory = bounded_dispatch_row
        with pytest.raises(ValueError):
            reader.read_pending_dispatch(locator, max_bytes=4096, max_effects=2)


def test_pending_dispatch_bounds_detached_report_not_other_payloads(dispatch_store):
    path, locator = dispatch_store
    with closing(sqlite3.connect(path)) as sql, sql:
        sql.execute("UPDATE turns SET request_json='invalid'")
        sql.execute("UPDATE effects SET result_json=x'ff' WHERE effect_id IN ('manual', 'diag-manual')")
        sql.execute("UPDATE events SET payload_json='invalid'")

    with TurnStore(path, read_only=True) as store:
        store._connection.row_factory = bounded_dispatch_row
        read = store.read_pending_dispatch
        report = read(locator, max_bytes=4096, max_effects=5)
        assert report.diagnostic_effect_id == "diag-settings" and report.handler_started is True
        encoded = json.dumps(asdict(report), ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
        assert read(locator, max_bytes=len(encoded), max_effects=5) == report
        report.tool_call["trace"].clear()
        report.output.clear()
        fresh = read(locator, max_bytes=len(encoded), max_effects=5)
        assert fresh.tool_call["trace"] == ["settings"] and fresh.output["output"] == "\U0001f680"
        for budget in (len(encoded) - 1, 0, -1, True, 4096.0):
            with pytest.raises(ValueError, match="max_bytes"):
                read(locator, max_bytes=budget, max_effects=5)
        for count in (4, 0, -1, True, 5.0):
            with pytest.raises(ValueError, match="max_effects"):
                read(locator, max_bytes=4096, max_effects=count)
        assert not store._connection.in_transaction


def test_pending_dispatch_does_not_borrow_sibling_or_commit_caller_changes(dispatch_store):
    path, locator = dispatch_store
    with TurnStore(path) as store:
        sql = store._connection
        sql.execute("SAVEPOINT caller")
        sql.execute("UPDATE effects SET result_json=NULL WHERE effect_id='diag-settings'")
        unknown = store.read_pending_dispatch(locator, max_bytes=4096, max_effects=5)
        assert unknown.diagnostic_effect_id == "diag-settings" and unknown.diagnostic_status == "unknown"
        sql.execute("DELETE FROM events WHERE effect_id='diag-settings'")
        sql.execute("DELETE FROM effects WHERE effect_id='diag-settings'")
        missing = store.read_pending_dispatch(locator, max_bytes=4096, max_effects=4)
        assert missing.diagnostic_effect_id is missing.diagnostic_status is None
        for report in (unknown, missing):
            assert report.diagnostic is report.phase is report.handler_started is report.output is None
            assert report.action == "await_readback" and report.call_id == "settings"
        with pytest.raises(ValueError, match="max_bytes"):
            store.read_pending_dispatch(locator, max_bytes=1, max_effects=4)
        sql.execute("ROLLBACK TO caller")
        sql.execute("RELEASE caller")
    with TurnStore(path, read_only=True) as reader:
        report = reader.read_pending_dispatch(locator, max_bytes=4096, max_effects=5)
        assert report.diagnostic_status == "observed"


def test_pending_dispatch_rechecks_locator_and_fences_concurrent_settlement(dispatch_store):
    path, locator = dispatch_store
    with TurnStore(path) as writer, TurnStore(path, read_only=True) as reader:
        assert writer._connection.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
        for key, value in locator.items():
            changed = value + 1 if type(value) is int else value + " "
            with pytest.raises(ValueError):
                reader.read_pending_dispatch({**locator, key: changed}, max_bytes=4096, max_effects=5)
        selects = []

        def settle_after_first_select(statement):
            if statement.startswith("SELECT"):
                selects.append(statement)
                if len(selects) == 2:
                    writer.record_observation("turn", "settings", {"readback": "confirmed"})
                    writer.record_attempt("turn", "later", tool_call("later"))

        reader._connection.set_trace_callback(settle_after_first_select)
        try:
            report = reader.read_pending_dispatch(locator, max_bytes=4096, max_effects=5)
        finally:
            reader._connection.set_trace_callback(None)
        assert report.diagnostic_status == "observed" and len(selects) >= 2
        with pytest.raises(ValueError, match="no matching"):
            reader.read_pending_dispatch(locator, max_bytes=4096, max_effects=6)


@pytest.mark.parametrize("damage", [
    "UPDATE turns SET response_json='{}'",
    "UPDATE effects SET tool_call_json=json_set(tool_call_json,'$.type','stream_publication') WHERE effect_id='settings'",
    "UPDATE effects SET tool_call_json=json_set(tool_call_json,'$.arguments.effect_id','manual') "
    "WHERE effect_id='diag-settings'",
    "UPDATE effects SET tool_call_json=json_set(tool_call_json,'$.arguments.effect_id','settings') "
    "WHERE effect_id='diag-manual'",
    "UPDATE effects SET turn_id='foreign' WHERE effect_id='diag-settings'",
    "UPDATE effects SET result_json=json_set(result_json,'$.handler_started',1) WHERE effect_id='diag-settings'",
    "UPDATE effects SET result_json='{}' WHERE effect_id='diag-settings'",
    "UPDATE effects SET result_json=x'ff' WHERE effect_id='diag-settings'",
    "UPDATE effects SET tool_call_json='{\"name\":1,\"name\":2}' WHERE effect_id='diag-settings'",
])
def test_pending_dispatch_rejects_damaged_selection(dispatch_store, damage):
    path, locator = dispatch_store
    with closing(sqlite3.connect(path)) as sql, sql:
        sql.execute("INSERT INTO turns(turn_id,session_id,request_json) VALUES ('foreign','chat','{}')")
        sql.execute(damage)
    with TurnStore(path, read_only=True) as reader:
        with pytest.raises(ValueError):
            reader.read_pending_dispatch(locator, max_bytes=4096, max_effects=5)
        assert not reader._connection.in_transaction


def test_recovery_page_boundary_fences_membership_but_not_later_observations(recovery_pages_database):
    with TurnStore(recovery_pages_database, read_only=True) as reader:
        first = reader.recovery_page("chat", limit=1, max_effects=0, max_bytes=10_000)
        assert first["upper_id"] == 6
        with TurnStore(recovery_pages_database) as writer:
            writer.begin_turn("chat", "new", {"input": "later"})
            writer.record_observation("a\U0001f680", "unknown", {"output": "independent readback"})
        changed = {**RECOVERY_ROWS[1], "status": "proposed", "effects": [
            {**RECOVERY_ROWS[1]["effects"][0], "status": "observed", "result": {"output": "independent readback"}},
        ]}
        second = reader.recovery_page("chat", limit=2, max_effects=2, max_bytes=10_000,
                                      after_id=1, upper_id=first["upper_id"])
        assert second["rows"] == [changed, RECOVERY_ROWS[2]]
        last = reader.recovery_page("chat", limit=2, max_effects=1, max_bytes=10_000,
                                    after_id=second["next_after_id"], upper_id=first["upper_id"])
        assert last["rows"] == RECOVERY_ROWS[3:] and last["exhausted"]
        assert reader.recovery_page("chat", limit=10, max_effects=3, max_bytes=10_000)["rows"][-1] == {
            "id": 7, "turn_id": "new", "session_id": "chat", "status": "proposed",
            "request": {"input": "later"}, "response": None, "effects": [],
        }


def test_recovery_page_validates_before_sql_and_handles_empty_and_huge_ranges(recovery_pages_database):
    with TurnStore(recovery_pages_database, read_only=True) as reader:
        statements = []
        reader._connection.set_trace_callback(statements.append)
        for name in ("limit", "max_effects", "max_bytes", "after_id", "upper_id"):
            for invalid in (-1, True, False, 1.5, float("inf"), "2", None, 0):
                if (invalid is None and name == "upper_id") or (type(invalid) is int and invalid == 0 and name != "limit"):
                    continue
                arguments = {"limit": 2, "max_effects": 3, "max_bytes": 10_000, name: invalid}
                with pytest.raises(ValueError, match=f"^{name} must be a (positive|nonnegative) integer$"):
                    reader.recovery_page("chat", **arguments)
        for session in (None, "", " \t", 2):
            with pytest.raises(ValueError, match="^session_id must be a nonempty string$"):
                reader.recovery_page(session, limit=1, max_effects=0, max_bytes=0)
        assert statements == []
        for session in ("empty", "missing"):
            assert reader.recovery_page(session, limit=1, max_effects=0, max_bytes=0) == {
                "rows": [], "upper_id": 0, "next_after_id": None, "exhausted": True,
            }
        for after, upper in ((0, 0), (6, 6), (10**100, 10**100)):
            assert reader.recovery_page("chat", after_id=after, upper_id=upper, limit=10**100,
                                        max_effects=0, max_bytes=0) == {
                "rows": [], "upper_id": upper, "next_after_id": None, "exhausted": True,
            }
        assert reader.recovery_page("chat", limit=10**100, upper_id=10**100,
                                    max_effects=10**100, max_bytes=10**100)["rows"] == RECOVERY_ROWS


@pytest.mark.parametrize("encoding", ["UTF-8", "UTF-16le", "UTF-16be"])
def test_recovery_page_exact_compact_utf8_and_aggregate_effect_budgets(tmp_path, encoding):
    path = tmp_path / "recovery-bytes.sqlite"
    with closing(sqlite3.connect(path)) as sql:
        sql.execute(f"PRAGMA encoding = '{encoding}'")
        sql.execute("CREATE TABLE encoding_marker (value TEXT)")
    with TurnStore(path) as store:
        store.create_session("chat")
        store.begin_turn("chat", "\u00e9", {"input": "\U0001f680\n"})
        store.record_attempt("\u00e9", "e", {"call_id": "c", "name": "n", "arguments": {}})
        store.begin_turn("chat", "next", {})
        store.record_attempt("next", "e2", {"call_id": "c2", "name": "n", "arguments": {}})
    # Independent literal byte envelopes include positions and every effect field.
    first = (b'{"id":1,"turn_id":"\xc3\xa9","session_id":"chat","status":"needs_reconciliation",'
             b'"request":{"input":"\xf0\x9f\x9a\x80\\n"},"response":null,"effects":['
             b'{"effect_id":"e","call_id":"c","status":"unknown","tool_call":'
             b'{"call_id":"c","name":"n","arguments":{}},"result":null}]}')
    second = (b'{"id":2,"turn_id":"next","session_id":"chat","status":"needs_reconciliation",'
              b'"request":{},"response":null,"effects":[{"effect_id":"e2","call_id":"c2",'
              b'"status":"unknown","tool_call":{"call_id":"c2","name":"n","arguments":{}},"result":null}]}')
    with TurnStore(path, read_only=True) as reader:
        assert reader.recovery_page("chat", limit=1, max_effects=1, max_bytes=len(first))["rows"] == [json.loads(first)]
        assert reader.recovery_page("chat", limit=2, max_effects=2, max_bytes=len(first + second))["rows"] == [
            json.loads(first), json.loads(second),
        ]
        for limit, effects, size, error in (
            (1, 1, len(first) - 1, "max_bytes"), (1, 1, 0, "max_bytes"),
            (1, 0, len(first), "max_effects"), (2, 1, len(first + second), "max_effects"),
            (2, 2, len(first + second) - 1, "max_bytes"),
        ):
            with pytest.raises(ValueError, match=f"^recovery page exceeds {error}$") as caught:
                reader.recovery_page("chat", limit=limit, max_effects=effects, max_bytes=size)
            assert caught.value.__traceback__ is not None
            assert not reader._connection.in_transaction
            with closing(sqlite3.connect(path, timeout=0)) as writer:
                writer.execute("UPDATE turns SET request_json = request_json")
                writer.commit()


def test_recovery_page_stops_before_later_corruption_and_releases_failed_snapshots(recovery_pages_database):
    path = recovery_pages_database
    with closing(sqlite3.connect(path)) as sql:
        sql.execute("UPDATE turns SET request_json = ? WHERE rowid IN (2, 5)",
                    ('{"fake-private-member":"fake-private-body","fake-private-member":2}',))
        sql.execute("UPDATE turns SET response_json = CAST(x'ff' AS TEXT) WHERE rowid = 6")
        sql.execute("UPDATE effects SET result_json = CAST(x'7b7d' AS BLOB) WHERE effect_id = 'published'")
        sql.commit()
    before = raw_database_snapshot(path)

    def assert_released(reader):
        assert not reader._connection.in_transaction
        with closing(sqlite3.connect(path, timeout=0)) as writer:
            writer.execute("UPDATE turns SET request_json = request_json WHERE rowid = 1")
            writer.commit()

    with TurnStore(path, read_only=True) as reader:
        assert reader.recovery_page("chat", limit=2, max_effects=1, max_bytes=10_000)["rows"] == RECOVERY_ROWS[:2]
        assert_private_decode_failure(lambda: reader.recovery_page(
            "chat", after_id=3, limit=1, max_effects=1, max_bytes=10_000,
        ))
        assert_released(reader)
        assert_private_text_failure(lambda: reader.recovery_page(
            "chat", after_id=5, limit=1, max_effects=1, max_bytes=10_000,
        ))
        assert_released(reader)
        for budget, expected in (({"max_bytes": 0}, "max_bytes"), ({"max_effects": 0}, "max_effects")):
            with pytest.raises(ValueError, match=f"^recovery page exceeds {expected}$") as caught:
                reader.recovery_page("chat", limit=4, **{"max_effects": 3, "max_bytes": 10_000, **budget})
            assert not reader._connection.in_transaction
            with closing(sqlite3.connect(path, timeout=0)) as writer:
                writer.execute("UPDATE turns SET request_json = request_json WHERE rowid = 1")
                writer.commit()
        # SQL failures retain their category and release the partially read page.
        reader._connection.set_authorizer(lambda action, table, *_: (
            sqlite3.SQLITE_DENY if action == sqlite3.SQLITE_READ and table == "effects" else sqlite3.SQLITE_OK
        ))
        try:
            with pytest.raises(sqlite3.DatabaseError) as caught:
                reader.recovery_page("chat", limit=2, max_effects=1, max_bytes=10_000)
        finally:
            reader._connection.set_authorizer(None)
        assert not reader._connection.in_transaction
        with closing(sqlite3.connect(path, timeout=0)) as writer:
            writer.execute("UPDATE turns SET request_json = request_json WHERE rowid = 1")
            writer.commit()
        # After repairing response TEXT, the corrupt effect is still rejected.
        with closing(sqlite3.connect(path)) as writer:
            writer.execute("UPDATE turns SET response_json = NULL WHERE rowid = 6")
            writer.commit()
        assert_private_text_failure(lambda: reader.recovery_page(
            "chat", after_id=5, limit=1, max_effects=1, max_bytes=10_000,
        ))
        assert_released(reader)
        with pytest.raises(ValueError, match="^recovery page exceeds max_effects$"):
            reader.recovery_page("chat", after_id=5, limit=1, max_effects=0, max_bytes=10_000)
        assert_released(reader)
        with closing(sqlite3.connect(path, timeout=0)) as writer:
            writer.execute("UPDATE turns SET response_json = CAST(x'ff' AS TEXT) WHERE rowid = 6")
            writer.commit()
    # Deliberate repair commits can change SQLite header counters.
    assert raw_database_snapshot(path)[1:] == before[1:]


@pytest.mark.parametrize("outcome", ["success", "bytes", "effects", "decode", "sql"])
def test_recovery_page_preserves_caller_savepoint_and_local_evidence(recovery_pages_database, outcome):
    path = recovery_pages_database
    before = database_snapshot(path)
    with TurnStore(path) as reader:
        connection = reader._connection
        connection.execute("SAVEPOINT plaino_recovery_page")
        connection.execute("INSERT INTO turns VALUES ('local', 'chat', '{}', NULL)")
        if outcome == "decode":
            connection.execute("UPDATE turns SET request_json = '{' WHERE rowid = 1")
        if outcome == "sql":
            connection.set_authorizer(lambda action, table, *_: (
                sqlite3.SQLITE_DENY if action == sqlite3.SQLITE_READ and table == "effects" else sqlite3.SQLITE_OK
            ))
        statements = []
        connection.set_trace_callback(statements.append)
        arguments = {"limit": 10, "max_effects": 3, "max_bytes": 10_000}
        if outcome in ("bytes", "effects"):
            arguments["max_" + outcome] = 0
        try:
            if outcome == "success":
                assert reader.recovery_page("chat", **arguments)["rows"][-1] == {
                    "id": 7, "turn_id": "local", "session_id": "chat", "status": "proposed",
                    "request": {}, "response": None, "effects": [],
                }
            else:
                with pytest.raises(sqlite3.DatabaseError if outcome == "sql" else ValueError):
                    reader.recovery_page("chat", **arguments)
        finally:
            connection.set_authorizer(None)
            connection.set_trace_callback(None)
        assert connection.in_transaction
        assert not any(sql.split()[0] in {"BEGIN", "COMMIT", "ROLLBACK", "SAVEPOINT", "RELEASE"} for sql in statements)
        assert connection.execute("SELECT turn_id FROM turns WHERE turn_id = 'local'").fetchone()
        connection.execute("ROLLBACK TO plaino_recovery_page")
        connection.execute("RELEASE plaino_recovery_page")
    assert database_snapshot(path) == before


def test_recovery_page_publication_cannot_split_response_and_observations(tmp_path, publication_recovery_states):
    path = tmp_path / "page-publication.sqlite"
    old, new = publication_recovery_states
    with TurnStore(path) as store:
        assert store._connection.execute("PRAGMA journal_mode = WAL").fetchone()[0] == "wal"
        store.create_session("chat")
        store.begin_turn("chat", "turn-1", {"input": ["question"]})
        store.record_attempt("turn-1", "publication", {
            "type": "stream_publication", "call_id": "publish-1", "name": "stream.publish", "arguments": {},
        })
    with TurnStore(path, read_only=True) as reader, closing(sqlite3.connect(path)) as writer:
        writer.execute("BEGIN IMMEDIATE")
        writer.execute("UPDATE effects SET result_json = '{\"type\":\"stream_publication_recorded\"}'")
        writer.execute("UPDATE turns SET response_json = '{\"output\":[\"answer\"]}'")
        commits, errors = [], []

        def commit_before_effects(statement):
            if "FROM effects WHERE turn_id" in statement and not commits:
                try:
                    writer.commit()
                    commits.append(True)
                except BaseException as error:
                    errors.append(error)

        reader._connection.set_trace_callback(commit_before_effects)
        try:
            page = reader.recovery_page("chat", limit=2, max_effects=1, max_bytes=10_000)
        finally:
            reader._connection.set_trace_callback(None)
        assert commits == [True] and errors == []
        assert page == {"rows": [{"id": 1, **old[0]}], "upper_id": 1, "next_after_id": None, "exhausted": True}
        assert not reader._connection.in_transaction
        assert reader.recovery_page("chat", limit=1, max_effects=1, max_bytes=10_000,
                                    upper_id=page["upper_id"])["rows"] == [{"id": 1, **new[0]}]


SESSION_IDENTITIES = ("z-empty", "a-user", "published🚀", "é-unknown", "middle")


@pytest.fixture
def session_pages_database(tmp_path):
    path = tmp_path / "session-pages.sqlite"
    with TurnStore(path) as store:
        for identity in SESSION_IDENTITIES:
            store.create_session(identity)
        store.append_user_message("a-user", "Only a user message")
        store.begin_turn("published🚀", "done", {"input": "Q"})
        store.publish_turn("done", {"output": "A"})
        store.begin_turn("é-unknown", "pending", {"input": "Unresolved"})
        store.record_attempt("pending", "unknown", tool_call())
    return path


@pytest.mark.parametrize("read_only", [False, True])
def test_session_pages_reopen_insertion_order_and_select_original_recovery(session_pages_database, read_only):
    before = raw_database_snapshot(session_pages_database)
    with TurnStore(session_pages_database, read_only=read_only) as store:
        page = store.session_page(limit=2, max_metadata_bytes=24)
        rows = list(page["rows"])
        assert page["upper_id"] == 5
        while not page["exhausted"]:
            page = store.session_page(limit=2, max_metadata_bytes=24,
                                      after_id=page["next_after_id"], upper_id=5)
            assert page["upper_id"] == 5
            rows.extend(page["rows"])
        assert rows == [{"id": i, "session_id": name} for i, name in enumerate(SESSION_IDENTITIES, 1)]
        assert page["next_after_id"] is None
        selected = rows[3]["session_id"]
        assert store.recover(selected) == [{
            "turn_id": "pending", "session_id": "é-unknown", "status": "needs_reconciliation",
            "request": {"input": "Unresolved"}, "response": None,
            "effects": [{"effect_id": "unknown", "call_id": "call-1", "status": "unknown",
                         "tool_call": {"type": "function_call", "call_id": "call-1", "name": "lookup",
                                       "arguments": {"key": "cafe"}}, "result": None}],
        }]
        assert store.messages(rows[1]["session_id"]) == [
            {"id": 1, "role": "user", "content": "Only a user message"}]
        rows[0]["session_id"] = "detached edit"
        assert store.session_page(limit=1, max_metadata_bytes=7)["rows"] == [
            {"id": 1, "session_id": "z-empty"}]
        with closing(sqlite3.connect(session_pages_database, timeout=0)) as writer:
            writer.execute("UPDATE sessions SET session_id = session_id")
            writer.commit()
    assert raw_database_snapshot(session_pages_database)[1:] == before[1:]


def test_session_page_boundary_excludes_append_until_new_traversal(session_pages_database):
    with TurnStore(session_pages_database, read_only=True) as reader:
        page = reader.session_page(limit=2, max_metadata_bytes=100)
        rows, boundary = list(page["rows"]), page["upper_id"]
        with TurnStore(session_pages_database) as writer:
            writer.create_session("!new-first-lexically")
        while not page["exhausted"]:
            page = reader.session_page(limit=2, max_metadata_bytes=100,
                                       after_id=page["next_after_id"], upper_id=boundary)
            rows.extend(page["rows"])
        assert [row["session_id"] for row in rows] == list(SESSION_IDENTITIES)
        assert reader.session_page(limit=10, max_metadata_bytes=100)["rows"] == rows + [
            {"id": 6, "session_id": "!new-first-lexically"}]


def test_session_page_validates_before_sql_and_handles_empty_and_large_positions(tmp_path):
    path = tmp_path / "empty-pages.sqlite"
    with TurnStore(path) as store:
        statements = []
        store._connection.set_trace_callback(statements.append)
        for name in ("limit", "max_metadata_bytes", "after_id", "upper_id"):
            for invalid in (-1, True, False, 1.0, "2", None, 0):
                if (invalid is None and name == "upper_id") or (type(invalid) is int and invalid == 0 and name != "limit"):
                    continue
                arguments = {"limit": 2, "max_metadata_bytes": 100, name: invalid}
                with pytest.raises(ValueError, match=f"^{name} must be a .* integer$"):
                    store.session_page(**arguments)
        assert statements == []
        store._connection.set_trace_callback(None)
        assert store.session_page(limit=2, max_metadata_bytes=0) == {
            "rows": [], "upper_id": 0, "next_after_id": None, "exhausted": True}
        store.create_session("one")
        huge = 10**100
        assert store.session_page(limit=huge, max_metadata_bytes=huge, upper_id=huge) == {
            "rows": [{"id": 1, "session_id": "one"}], "upper_id": huge,
            "next_after_id": None, "exhausted": True}
        for after, upper in ((1, 1), (2, 1), (huge, None), (huge, huge), (0, 0)):
            assert store.session_page(limit=2, max_metadata_bytes=0, after_id=after, upper_id=upper) == {
                "rows": [], "upper_id": 1 if upper is None else upper, "next_after_id": None, "exhausted": True}


@pytest.mark.parametrize("encoding", ["UTF-8", "UTF-16le", "UTF-16be"])
def test_session_page_complete_identity_byte_budgets_and_literal_preservation(tmp_path, encoding):
    path = tmp_path / "session-encoding.sqlite"
    with closing(sqlite3.connect(path)) as sql:
        sql.execute(f"PRAGMA encoding = '{encoding}'")
        sql.execute("CREATE TABLE encoding_marker (value TEXT)")
    with TurnStore(path) as store:
        store.create_session("🚀é")  # Four + one + two UTF-8 bytes, regardless of storage encoding.
        store.create_session("x")
    before = raw_database_snapshot(path)
    with TurnStore(path, read_only=True) as store:
        assert store.session_page(limit=2, max_metadata_bytes=8) == {
            "rows": [{"id": 1, "session_id": "🚀é"}, {"id": 2, "session_id": "x"}],
            "upper_id": 2, "next_after_id": None, "exhausted": True}
        prefix = store.session_page(limit=2, max_metadata_bytes=7)
        assert prefix == {"rows": [{"id": 1, "session_id": "🚀é"}],
                          "upper_id": 2, "next_after_id": 1, "exhausted": False}
        assert store.session_page(limit=2, max_metadata_bytes=1, after_id=prefix["next_after_id"],
                                  upper_id=prefix["upper_id"]) == {
            "rows": [{"id": 2, "session_id": "x"}], "upper_id": 2, "next_after_id": None, "exhausted": True}
        for allowance in (6, 0):
            with pytest.raises(ValueError, match="^session identity exceeds max_metadata_bytes; increase max_metadata_bytes$") as caught:
                store.session_page(limit=2, max_metadata_bytes=allowance)
            assert not store._connection.in_transaction
            assert caught.value.__traceback__ is not None
            with closing(sqlite3.connect(path, timeout=0)) as writer:
                writer.execute("UPDATE sessions SET session_id = session_id")
                writer.commit()
    assert raw_database_snapshot(path)[1:] == before[1:]


def test_session_pages_read_only_metadata_despite_corrupt_original_payloads(session_pages_database):
    with closing(sqlite3.connect(session_pages_database)) as sql:
        sql.execute("UPDATE messages SET content = CAST(x'ff' AS TEXT)")
        sql.execute("UPDATE events SET payload_json = '{'")
        sql.execute("UPDATE turns SET request_json = '{', response_json = '{'")
        sql.execute("UPDATE effects SET tool_call_json = '{', result_json = '{'")
        sql.commit()
    before = raw_database_snapshot(session_pages_database)
    with TurnStore(session_pages_database, read_only=True) as store:
        reads = []

        def metadata_only(action, table, *_):
            if action == sqlite3.SQLITE_READ:
                reads.append(table)
                if table != "sessions":
                    return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        store._connection.set_authorizer(metadata_only)
        try:
            assert store.session_page(limit=10, max_metadata_bytes=100)["rows"] == [
                {"id": i, "session_id": name} for i, name in enumerate(SESSION_IDENTITIES, 1)]
        finally:
            store._connection.set_authorizer(None)
        assert reads and set(reads) == {"sessions"}
    assert raw_database_snapshot(session_pages_database) == before


@pytest.mark.parametrize("outcome", ["success", "bytes", "decode", "sql"])
def test_session_page_releases_owned_snapshot_on_every_outcome(session_pages_database, outcome):
    if outcome == "decode":
        with closing(sqlite3.connect(session_pages_database)) as sql:
            sql.execute("UPDATE sessions SET session_id = CAST(x'ff' AS TEXT) WHERE rowid = 5")
            sql.commit()
    before = raw_database_snapshot(session_pages_database)
    with TurnStore(session_pages_database, read_only=True) as store:
        if outcome == "decode":
            # Continuation probes must not admit the unselected malformed TEXT.
            assert store.session_page(limit=2, max_metadata_bytes=100)["next_after_id"] == 2
        if outcome == "sql":
            store._connection.set_authorizer(lambda action, table, *_: (
                sqlite3.SQLITE_DENY if action == sqlite3.SQLITE_READ and table == "sessions" else sqlite3.SQLITE_OK))
        try:
            if outcome == "success":
                page = store.session_page(limit=1, max_metadata_bytes=100)
                assert page["exhausted"] is False
            else:
                with pytest.raises(sqlite3.DatabaseError if outcome == "sql" else ValueError) as caught:
                    store.session_page(limit=10, max_metadata_bytes=0 if outcome == "bytes" else 100)
                assert caught.value.__traceback__ is not None
                if outcome == "decode":
                    assert str(caught.value) == "invalid stored turn text"
                    assert "UnicodeDecodeError" not in "".join(traceback.format_exception(caught.value))
        finally:
            store._connection.set_authorizer(None)
        assert not store._connection.in_transaction
        assert raw_database_snapshot(session_pages_database) == before
        with closing(sqlite3.connect(session_pages_database, timeout=0)) as writer:
            writer.execute("UPDATE messages SET content = content")
            writer.commit()
    assert raw_database_snapshot(session_pages_database)[1:] == before[1:]


@pytest.mark.parametrize("read_only", [False, True])
def test_session_page_preserves_caller_savepoint_on_success_and_failure(session_pages_database, read_only):
    before = raw_database_snapshot(session_pages_database)
    with TurnStore(session_pages_database, read_only=read_only) as store:
        connection = store._connection
        connection.execute("SAVEPOINT plaino_session_page")
        if not read_only:
            connection.execute("INSERT INTO sessions VALUES ('local draft')")
        statements = []
        connection.set_trace_callback(statements.append)
        page = store.session_page(limit=10, max_metadata_bytes=100)
        assert len(page["rows"]) == (5 if read_only else 6)
        if not read_only:
            assert page["rows"][-1] == {"id": 6, "session_id": "local draft"}
        with pytest.raises(ValueError, match="session identity exceeds max_metadata_bytes"):
            store.session_page(limit=2, max_metadata_bytes=0)
        connection.set_trace_callback(None)
        assert connection.in_transaction
        assert not any(sql.split()[0] in {"BEGIN", "COMMIT", "ROLLBACK", "SAVEPOINT", "RELEASE"} for sql in statements)
        assert raw_database_snapshot(session_pages_database) == before
        connection.execute("ROLLBACK TO plaino_session_page")
        connection.execute("RELEASE plaino_session_page")
        assert not connection.in_transaction
    assert raw_database_snapshot(session_pages_database)[1:] == before[1:]


@pytest.fixture
def catalogue_database(tmp_path):
    path = tmp_path / "catalogue.sqlite"
    with TurnStore(path) as store:
        store.create_session("empty")
        store.create_session("caf\u00e9")
        store.append_user_message("caf\u00e9", "Only a user message")
        store.create_session("e\u0301\U0001f680")
        store.begin_turn("e\u0301\U0001f680", "pending", {"input": "Unresolved"})
        store.record_attempt("pending", "unknown", tool_call())
    return path


@pytest.mark.parametrize("read_only", [False, True])
def test_sessions_rediscover_empty_user_only_and_unresolved_conversations(catalogue_database, read_only):
    before = raw_database_snapshot(catalogue_database)
    with TurnStore(catalogue_database, read_only=read_only) as store:
        statements, reads = [], []
        store._connection.set_trace_callback(statements.append)

        def catalogue_only(action, table, column, *_):
            if action == sqlite3.SQLITE_READ:
                reads.append((table, column))
                if table != "sessions":
                    return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        store._connection.set_authorizer(catalogue_only)
        assert store.sessions(max_sessions=3, max_metadata_bytes=17) == ("empty", "caf\u00e9", "e\u0301\U0001f680")
        store._connection.set_authorizer(None)
        store._connection.set_trace_callback(None)
        assert reads and all(table == "sessions" for table, _ in reads)
        assert len(statements) == 1 and statements[0].startswith("SELECT ")
        assert not store._connection.in_transaction
        assert store.messages("empty") == []
        assert store.messages("caf\u00e9") == [{"id": 1, "role": "user", "content": "Only a user message"}]
        assert store.recover("caf\u00e9") == []
        assert store.recover("e\u0301\U0001f680") == [{
            "turn_id": "pending", "session_id": "e\u0301\U0001f680", "status": "needs_reconciliation",
            "request": {"input": "Unresolved"}, "response": None,
            "effects": [{"effect_id": "unknown", "call_id": "call-1", "status": "unknown",
                         "tool_call": {"type": "function_call", "call_id": "call-1", "name": "lookup",
                                       "arguments": {"key": "cafe"}},
                         "result": None}],
        }]
    assert raw_database_snapshot(catalogue_database) == before


@pytest.mark.parametrize("read_only", [False, True])
def test_sessions_empty_and_zero_budgets(tmp_path, read_only):
    path = tmp_path / "empty.sqlite"
    with TurnStore(path):
        pass
    before = raw_database_snapshot(path)
    with TurnStore(path, read_only=read_only) as store:
        assert store.sessions(max_sessions=0, max_metadata_bytes=0) == ()
    assert raw_database_snapshot(path) == before


def test_sessions_validate_both_limits_before_sql(catalogue_database):
    with TurnStore(catalogue_database, read_only=True) as store:
        statements = []
        store._connection.set_trace_callback(statements.append)
        for name in ("max_sessions", "max_metadata_bytes"):
            for invalid in (-1, True, False, 1.0, "3", None):
                limits = {"max_sessions": 3, "max_metadata_bytes": 17, name: invalid}
                with pytest.raises(ValueError, match=f"^{name} must be a nonnegative integer$"):
                    store.sessions(**limits)
        assert statements == []


@pytest.mark.parametrize("read_only", [False, True])
def test_sessions_stop_on_first_overflow_and_release_reader(catalogue_database, read_only):
    # The malformed fourth row must not be admitted after an earlier overflow.
    with closing(sqlite3.connect(catalogue_database)) as sql:
        sql.execute("INSERT INTO sessions VALUES (CAST(x'ff' AS TEXT))")
        sql.commit()
    before = raw_database_snapshot(catalogue_database)
    with TurnStore(catalogue_database, read_only=read_only) as store:
        for count, size, message in ((1, 100, "max_sessions"), (3, 100, "max_sessions"), (0, 100, "max_sessions"),
                                     (4, 9, "max_metadata_bytes"), (4, 0, "max_metadata_bytes")):
            with pytest.raises(ValueError, match=f"^sessions exceeds {message}$") as caught:
                store.sessions(max_sessions=count, max_metadata_bytes=size)
            assert not store._connection.in_transaction
            # Keep the exception (and its cursor frame) alive while a real
            # independent writer commits in rollback journal mode.
            assert caught.value.__traceback__ is not None
            with closing(sqlite3.connect(catalogue_database, timeout=0)) as writer:
                writer.execute("UPDATE messages SET content = content")
                writer.commit()
    assert raw_database_snapshot(catalogue_database) == before


@pytest.mark.parametrize("encoding", ["UTF-8", "UTF-16le", "UTF-16be"])
def test_sessions_count_utf8_bytes_independently_of_storage_encoding(tmp_path, encoding):
    path = tmp_path / "encoded.sqlite"
    with closing(sqlite3.connect(path)) as sql:
        sql.execute(f"PRAGMA encoding = '{encoding}'")
        sql.execute("CREATE TABLE encoding_marker (value TEXT)")
    with TurnStore(path) as store:
        store.create_session("empty")
        store.create_session("caf\u00e9")
        store.create_session("e\u0301\U0001f680")
    before = raw_database_snapshot(path)
    with TurnStore(path, read_only=True) as store:
        assert store.sessions(max_sessions=3, max_metadata_bytes=17) == ("empty", "caf\u00e9", "e\u0301\U0001f680")
        with pytest.raises(ValueError, match="^sessions exceeds max_metadata_bytes$"):
            store.sessions(max_sessions=3, max_metadata_bytes=16)
        assert raw_database_snapshot(path) == before
        with closing(sqlite3.connect(path, timeout=0)) as writer:
            writer.execute("UPDATE sessions SET session_id = session_id")
            writer.commit()
    # The deliberate writer may change SQLite header counters, but not records.
    assert raw_database_snapshot(path)[1:] == before[1:]


@pytest.mark.parametrize("encoding,expression,value", [
    ("UTF-8", "CAST(? AS TEXT)", b"\xff"),
    ("UTF-16le", "CAST(? AS TEXT)", b"\x00\xd8"),
    ("UTF-16be", "CAST(? AS TEXT)", b"\xd8\x00"),
    ("UTF-8", "?", b"valid UTF-8 blob"),
    ("UTF-16le", "?", "valid blob".encode("utf-16le")),
    ("UTF-16be", "?", "valid blob".encode("utf-16be")),
    ("UTF-8", "?", None),
    ("UTF-8", "?", ""),
    ("UTF-8", "?", " \t"),
])
def test_sessions_reject_malformed_identities_and_release_reader(tmp_path, encoding, expression, value):
    path = tmp_path / "invalid-identity.sqlite"
    with closing(sqlite3.connect(path)) as sql:
        sql.execute(f"PRAGMA encoding = '{encoding}'")
        sql.execute("CREATE TABLE encoding_marker (value TEXT)")
    with TurnStore(path) as store:
        store.create_session("first")
    with closing(sqlite3.connect(path)) as sql:
        if encoding != "UTF-8" and expression.startswith("CAST"):
            sql.execute("INSERT INTO sessions VALUES ('malformed-catalogue')")
        else:
            sql.execute(f"INSERT INTO sessions VALUES ({expression})", (value,))
        sql.execute("INSERT INTO sessions VALUES ('last')")
        sql.commit()
    if encoding != "UTF-8" and expression.startswith("CAST"):
        # SQLite transcodes malformed UTF-16 while populating its text index.
        # Corrupt equal-length retained bytes in both table and index instead.
        original = "malformed-catalogue".encode(encoding)
        value = value + original[2:]
        data = path.read_bytes()
        assert data.count(original) == 2
        path.write_bytes(data.replace(original, value))
    with closing(sqlite3.connect(path)) as sql:
        if expression.startswith("CAST"):
            assert sql.execute("SELECT CAST(session_id AS BLOB) FROM sessions WHERE rowid = 2").fetchone() == (value,)
    before = raw_database_snapshot(path)
    with TurnStore(path, read_only=True) as store:
        with pytest.raises(ValueError, match="^(invalid stored turn text|session_id must be a nonempty string)$") as caught:
            store.sessions(max_sessions=3, max_metadata_bytes=100)
        with pytest.raises(ValueError, match="^(invalid stored turn text|session_id must be a nonempty string)$") as page_error:
            store.session_page(limit=1, max_metadata_bytes=100, after_id=1)
        assert not store._connection.in_transaction
        assert caught.value.__traceback__ is not None
        assert page_error.value.__traceback__ is not None
        assert raw_database_snapshot(path) == before
        with closing(sqlite3.connect(path, timeout=0)) as writer:
            writer.execute("UPDATE sessions SET session_id = session_id WHERE rowid = 1")
            writer.commit()
    assert raw_database_snapshot(path)[1:] == before[1:]


@pytest.mark.parametrize("payload", ["message", "request"])
def test_sessions_do_not_load_corrupt_payloads(catalogue_database, payload):
    with closing(sqlite3.connect(catalogue_database)) as sql:
        if payload == "message":
            sql.execute("UPDATE messages SET content = CAST(x'ff' AS TEXT)")
        else:
            sql.execute("UPDATE turns SET request_json = '{'")
        sql.commit()
    before = raw_database_snapshot(catalogue_database)
    with TurnStore(catalogue_database, read_only=True) as store:
        assert store.sessions(max_sessions=3, max_metadata_bytes=17) == ("empty", "caf\u00e9", "e\u0301\U0001f680")
        with pytest.raises(ValueError, match="invalid stored turn"):
            if payload == "message":
                store.messages("caf\u00e9")
            else:
                store.recover("e\u0301\U0001f680")
    assert raw_database_snapshot(catalogue_database) == before


@pytest.mark.parametrize("read_only", [False, True])
def test_sessions_preserve_caller_savepoint_on_success_and_failure(catalogue_database, read_only):
    before = raw_database_snapshot(catalogue_database)
    with TurnStore(catalogue_database, read_only=read_only) as store:
        connection = store._connection
        connection.execute("SAVEPOINT caller")
        if not read_only:
            connection.execute("INSERT INTO sessions VALUES ('pending-local')")
        expected = ("empty", "caf\u00e9", "e\u0301\U0001f680") + (() if read_only else ("pending-local",))
        assert store.sessions(max_sessions=4, max_metadata_bytes=100) == expected
        with pytest.raises(ValueError, match="sessions exceeds max_sessions"):
            store.sessions(max_sessions=1, max_metadata_bytes=100)
        assert connection.in_transaction
        assert raw_database_snapshot(catalogue_database) == before
        connection.execute("ROLLBACK TO caller")
        assert connection.in_transaction
        connection.execute("RELEASE caller")
        assert not connection.in_transaction
    # The caller's outer writable RELEASE can update SQLite header counters.
    assert raw_database_snapshot(catalogue_database)[1:] == before[1:]


@pytest.fixture
def export_database(tmp_path):
    path = tmp_path / "originals.sqlite"
    with TurnStore(path) as store:
        store.create_session("chat")
        store.append_user_message("chat", "Q")
        store.begin_turn("chat", "t1", {"input": "Q", "extra": [None, True, 3]})
        store.record_attempt("t1", "e1", tool_call())
        store.record_observation("t1", "e1", {"output": "found\r\nline\rline\n", "extra": {"n": 1.5}})
        store.publish_turn("t1", {"output": [{"text": "caf\u00e9 e\u0301 \U0001f680\r\n"}], "provider": "receipt"})
        store.begin_turn("chat", "t2", {"input": "later"})
        store.record_attempt("t2", "e2", tool_call("later-call"))
        store.create_session("other")
        store.append_user_message("other", "excluded")
        store.begin_turn("other", "other-turn", {"private": "excluded"})
    return path


def test_export_reopened_session_preserves_every_original_and_recovery(export_database, tmp_path):
    path = export_database
    before = raw_database_snapshot(path)
    destination = tmp_path / "archive.jsonl"
    with closing(sqlite3.connect(path)) as sql:
        messages = sql.execute(
            "SELECT message_id, session_id, role, content FROM messages WHERE session_id = 'chat' ORDER BY message_id"
        ).fetchall()
        events = sql.execute(
            "SELECT event_id, session_id, turn_id, effect_id, kind, payload_json "
            "FROM events WHERE session_id = 'chat' ORDER BY event_id"
        ).fetchall()
    # Independent literal oracle for the canonical receipt, including combining
    # and supplementary code points and the original embedded CR/LF spelling.
    assert messages == [(1, "chat", "user", "Q"), (2, "chat", "assistant",
        '{"output":[{"text":"caf\u00e9 e\u0301 \U0001f680\\r\\n"}],"provider":"receipt"}')]
    with TurnStore(path, read_only=True) as store:
        recovery = store.recover("chat")
        assert recovery[1]["status"] == "needs_reconciliation"
        assert store.export_transcript("chat", destination, limits=EXPORT_LIMITS, include_hashes=True) == 8
        restored = import_jsonl(destination, limits=EXPORT_LIMITS)
        expected = [Evidence(f"message:{mid}", "message", role, mid, "recorded",
                             {"message_id": mid, "session_id": sid, "content": content})
                    for mid, sid, role, content in messages]
        expected += [Evidence(f"event:{eid}", "event", "store", eid, kind,
                              {"event_id": eid, "session_id": sid, "turn_id": tid,
                               "effect_id": effect, "data": json.loads(payload)})
                     for eid, sid, tid, effect, kind, payload in events]
        assert len(restored) == len(expected)
        for record, original in zip(restored, expected, strict=True):
            assert record.sha256 is not None
            assert Evidence(record.identity, record.kind, record.role, record.order,
                            record.state, record.content) == original
        assert restored[4].content["data"] == {"output": "found\r\nline\rline\n", "extra": {"n": 1.5}}
        assert [record.state for record in restored[2:]] == [
            "proposal", "attempt", "observation", "published", "proposal", "attempt"]
        assert [record.content["effect_id"] for record in restored[2:]] == [None, "e1", "e1", None, None, "e2"]
        assert store.recover("chat") == recovery
        assert not store._connection.in_transaction
    assert raw_database_snapshot(path) == before


def test_export_empty_and_unknown_sessions(export_database, tmp_path):
    with TurnStore(export_database) as store:
        store.create_session("empty")
    destination = tmp_path / "archive.jsonl"
    with TurnStore(export_database, read_only=True) as store:
        assert store.export_transcript("empty", destination, limits=EXPORT_LIMITS) == 0
        assert import_jsonl(destination, limits=EXPORT_LIMITS) == ()
        before = destination.read_bytes()
        with pytest.raises(KeyError, match="unknown session_id"):
            store.export_transcript("missing", destination, limits=EXPORT_LIMITS)
        assert destination.read_bytes() == before
        assert not store._connection.in_transaction
    assert not list(tmp_path.glob(".transcript-*"))


@pytest.mark.parametrize("limits", [Limits(1, 100_000, 10_000), Limits(100, 250, 10_000),
                                   Limits(100, 100_000, 180)], ids=["count", "bytes", "line"])
def test_export_limits_stop_traversal_and_preserve_destination(export_database, tmp_path, limits):
    # An invalid late event must never be reached after the earlier overflow.
    with closing(sqlite3.connect(export_database)) as sql:
        sql.execute("UPDATE events SET payload_json = '{' WHERE event_id = 6")
        sql.commit()
    before = raw_database_snapshot(export_database)
    destination = tmp_path / "archive.jsonl"
    destination.write_bytes(b"previous archive")
    with TurnStore(export_database, read_only=True) as store:
        with pytest.raises(TranscriptError, match="max_"):
            store.export_transcript("chat", destination, limits=limits)
        assert not store._connection.in_transaction
    assert destination.read_bytes() == b"previous archive"
    assert raw_database_snapshot(export_database) == before
    assert not list(tmp_path.glob(".transcript-*"))


@pytest.mark.parametrize("table,column,value", [
    ("messages", "content", sqlite3.Binary(b"not text")),
    ("events", "payload_json", '{"nested":{"x":1,"x":2}}'),
    ("events", "payload_json", '{"value":"\\ud800"}'),
    ("events", "payload_json", '{"value":1e999}'),
    ("events", "kind", sqlite3.Binary(b"attempt")),
])
def test_export_rejects_malformed_selected_evidence(export_database, tmp_path, table, column, value):
    with closing(sqlite3.connect(export_database)) as sql:
        sql.execute("PRAGMA ignore_check_constraints = ON")
        sql.execute(f"UPDATE {table} SET {column} = ? WHERE session_id = 'chat'", (value,))
        sql.commit()
    before = raw_database_snapshot(export_database)
    destination = tmp_path / "archive.jsonl"
    destination.write_bytes(b"keep")
    with TurnStore(export_database, read_only=True) as store:
        with pytest.raises(ValueError, match="invalid stored turn"):
            store.export_transcript("chat", destination, limits=EXPORT_LIMITS)
        assert not store._connection.in_transaction
        # The other session remains independently exportable.
        assert store.export_transcript("other", tmp_path / "other.jsonl", limits=EXPORT_LIMITS) == 2
    assert destination.read_bytes() == b"keep"
    assert raw_database_snapshot(export_database) == before
    assert not list(tmp_path.glob(".transcript-*"))


@pytest.mark.parametrize("failure", ["staging", "write", "replace", "iterator-close"])
def test_export_destination_failures_release_snapshot(export_database, tmp_path, monkeypatch, failure):
    import plaino.store as store_module
    import plaino.transcript as transcript

    before = raw_database_snapshot(export_database)
    destination = tmp_path / "archive.jsonl"
    destination.write_bytes(b"keep")
    with TurnStore(export_database, read_only=True) as store:
        recovery = store.recover("chat")
        with monkeypatch.context() as patch:
            def fail(*args, **kwargs):
                raise OSError("injected destination failure")

            if failure == "staging":
                patch.setattr(transcript.tempfile, "NamedTemporaryFile", fail)
            elif failure == "write":
                patch.setattr(transcript.os, "fsync", fail)
            elif failure == "replace":
                def fail_replace(*args):
                    assert not store._connection.in_transaction
                    fail()
                patch.setattr(transcript.os, "replace", fail_replace)
            else:
                # Exercise early iterator finalization with a live cursor/snapshot.
                def close_early(records, *args, **kwargs):
                    assert next(records).content["content"] == "Q"
                    assert store._connection.in_transaction
                    records.close()
                    fail()
                patch.setattr(store_module, "export_jsonl", close_early)
            with pytest.raises(OSError, match="injected destination failure"):
                store.export_transcript("chat", destination, limits=EXPORT_LIMITS)
        assert not store._connection.in_transaction
        assert store.recover("chat") == recovery
        # In rollback journal mode a leaked read cursor would block this writer.
        with closing(sqlite3.connect(export_database, timeout=0)) as writer:
            writer.execute("BEGIN EXCLUSIVE")
            writer.rollback()
    assert destination.read_bytes() == b"keep"
    assert raw_database_snapshot(export_database) == before
    assert not list(tmp_path.glob(".transcript-*"))


def test_export_rejects_source_file_and_same_file_alias(export_database, tmp_path):
    alias = tmp_path / "alias.sqlite"
    os.link(export_database, alias)
    before = raw_database_snapshot(export_database)
    with TurnStore(export_database, read_only=True) as store:
        for destination in (export_database, alias):
            with pytest.raises(ValueError, match="source database"):
                store.export_transcript("chat", destination, limits=EXPORT_LIMITS)
        assert not store._connection.in_transaction
    assert alias.read_bytes() == export_database.read_bytes()
    assert raw_database_snapshot(export_database) == before


@pytest.mark.parametrize("overflow", [False, True])
def test_export_preserves_caller_savepoint_and_pending_changes(export_database, tmp_path, overflow):
    before = raw_database_snapshot(export_database)
    with TurnStore(export_database) as store:
        store._connection.execute("SAVEPOINT plaino_export")
        store._connection.execute("INSERT INTO sessions VALUES ('caller-owned')")
        if overflow:
            with pytest.raises(TranscriptError):
                store.export_transcript("chat", tmp_path / "archive.jsonl", limits=Limits(0, 1000, 1000))
        else:
            assert store.export_transcript("chat", tmp_path / "archive.jsonl", limits=EXPORT_LIMITS) == 8
        assert store._connection.in_transaction
        assert store._connection.execute("SELECT 1 FROM sessions WHERE session_id = 'caller-owned'").fetchone()
        assert raw_database_snapshot(export_database) == before
        store._connection.execute("ROLLBACK TO plaino_export")
        assert store._connection.in_transaction
        store._connection.rollback()
    assert raw_database_snapshot(export_database) == before


def test_export_atomic_publication_cannot_split_messages_and_events(export_database, tmp_path):
    with TurnStore(export_database) as setup:
        setup._connection.execute("PRAGMA journal_mode = WAL")
    at_events = threading.Event()
    published = threading.Event()
    errors = []

    def append_and_publish():
        try:
            assert at_events.wait(10)
            with TurnStore(export_database) as writer:
                writer.append_user_message("chat", "concurrent")
                writer.record_observation("t2", "e2", {"output": "now known"})
                writer.publish_turn("t2", {"output": "new response"})
        except BaseException as error:
            errors.append(error)
        finally:
            published.set()

    worker = threading.Thread(target=append_and_publish)
    worker.start()
    with TurnStore(export_database, read_only=True) as reader:
        boundaries = []
        def pause_before_events(sql):
            if "FROM events WHERE session_id" in sql:
                boundaries.append(sql)
                at_events.set()
                if not published.wait(10):
                    errors.append(AssertionError("writer did not finish"))
        reader._connection.set_trace_callback(pause_before_events)
        try:
            old_path = tmp_path / "old.jsonl"
            assert reader.export_transcript("chat", old_path, limits=EXPORT_LIMITS) == 8
        finally:
            reader._connection.set_trace_callback(None)
            at_events.set()
            worker.join(timeout=10)
        assert not worker.is_alive()
        assert not errors
        assert len(boundaries) == 1
        old = import_jsonl(old_path, limits=EXPORT_LIMITS)
        assert [item.content["content"] for item in old if item.kind == "message"][0] == "Q"
        assert len([item for item in old if item.kind == "message"]) == 2
        assert [item.state for item in old if item.kind == "event"] == [
            "proposal", "attempt", "observation", "published", "proposal", "attempt"]
        new_path = tmp_path / "new.jsonl"
        assert reader.export_transcript("chat", new_path, limits=EXPORT_LIMITS) == 12
        new = import_jsonl(new_path, limits=EXPORT_LIMITS)
        assert [item.content["content"] for item in new if item.kind == "message"][2:] == [
            "concurrent", '{"output":"new response"}']
        assert [item.state for item in new if item.kind == "event"][-2:] == ["observation", "published"]
        assert not reader._connection.in_transaction


def test_catalogue_pages_and_export_from_isolated_installed_wheel(
    export_database, catalogue_database, session_pages_database, tmp_path
):
    root = Path(__file__).resolve().parents[1]
    wheels, target = tmp_path / "wheels", tmp_path / "installed"
    wheels.mkdir()
    built = subprocess.run(
        [sys.executable, "-B", "-m", "pip", "wheel", "--no-deps", "--no-build-isolation",
         "--wheel-dir", str(wheels), str(root)],
        cwd=tmp_path, capture_output=True, text=True, timeout=90,
    )
    assert built.returncode == 0, built.stdout + built.stderr
    wheel, = wheels.glob("*.whl")
    installed = subprocess.run(
        [sys.executable, "-B", "-m", "pip", "install", "--no-deps", "--no-compile",
         "--target", str(target), str(wheel)],
        cwd=tmp_path, capture_output=True, text=True, timeout=90,
    )
    assert installed.returncode == 0, installed.stdout + installed.stderr
    script = r'''
import pathlib, sys
target, database, archive, catalogue, session_catalogue = map(pathlib.Path, sys.argv[1:])
sys.path.insert(0, str(target))
import plaino.store
assert pathlib.Path(plaino.store.__file__).is_relative_to(target)
from plaino.store import TurnStore
from plaino.transcript import Limits, import_jsonl
with TurnStore(session_catalogue, read_only=True) as store:
    page = store.session_page(limit=2, max_metadata_bytes=24)
    boundary, rows = page['upper_id'], list(page['rows'])
    while not page['exhausted']:
        page = store.session_page(limit=2, max_metadata_bytes=24,
                                  after_id=page['next_after_id'], upper_id=boundary)
        rows.extend(page['rows'])
    assert rows == [
        {'id': 1, 'session_id': 'z-empty'}, {'id': 2, 'session_id': 'a-user'},
        {'id': 3, 'session_id': 'published\U0001f680'},
        {'id': 4, 'session_id': 'e\u0301-unknown'}, {'id': 5, 'session_id': 'middle'},
    ]
    assert boundary == 5 and page['next_after_id'] is None
    recovery, = store.recover(rows[3]['session_id'])
    assert recovery['turn_id'] == 'pending' and recovery['status'] == 'needs_reconciliation'
    effect, = recovery['effects']
    assert effect['effect_id'] == 'unknown' and effect['status'] == 'unknown' and effect['result'] is None
with TurnStore(catalogue, read_only=True) as store:
    identities = store.sessions(max_sessions=3, max_metadata_bytes=17)
    assert identities == ('empty', 'caf\u00e9', 'e\u0301\U0001f680')
    assert store.messages(identities[1]) == [{'id': 1, 'role': 'user', 'content': 'Only a user message'}]
    assert store.recover(identities[1]) == []
limits = Limits(100, 100_000, 10_000)
with TurnStore(database, read_only=True) as store:
    def traverse(read, *, limit=2, **budgets):
        page = read('chat', limit=limit, max_bytes=10_000, **budgets)
        upper, rows = page['upper_id'], list(page['rows'])
        while not page['exhausted']:
            page = read('chat', after_id=page['next_after_id'], upper_id=upper, limit=limit, max_bytes=10_000, **budgets)
            assert page['upper_id'] == upper
            rows.extend(page['rows'])
        assert page['next_after_id'] is None
        return rows
    assert traverse(store.message_page) == [
        {'id': 1, 'role': 'user', 'content': 'Q'},
        {'id': 2, 'role': 'assistant',
         'content': '{"output":[{"text":"caf\u00e9 e\u0301 \U0001f680\\r\\n"}],"provider":"receipt"}'},
    ]
    events = traverse(store.event_page)
    assert [event['id'] for event in events] == [1, 2, 3, 4, 5, 6]
    assert [event['type'] for event in events] == ['proposal', 'attempt', 'observation', 'published', 'proposal', 'attempt']
    assert events[-1]['effect_id'] == 'e2'
    assert events[-1]['data'] == {
        'type': 'function_call', 'call_id': 'later-call', 'name': 'lookup', 'arguments': {'key': 'cafe'},
    }
    recovery = traverse(store.recovery_page, limit=1, max_effects=1)
    assert recovery == [
        {'id': 1, 'turn_id': 't1', 'session_id': 'chat', 'status': 'published',
         'request': {'input': 'Q', 'extra': [None, True, 3]},
         'response': {'output': [{'text': 'caf\u00e9 e\u0301 \U0001f680\r\n'}], 'provider': 'receipt'},
         'effects': [{'effect_id': 'e1', 'call_id': 'call-1', 'status': 'observed',
                      'tool_call': {'type': 'function_call', 'call_id': 'call-1', 'name': 'lookup',
                                    'arguments': {'key': 'cafe'}},
                      'result': {'output': 'found\r\nline\rline\n', 'extra': {'n': 1.5}}}]},
        {'id': 2, 'turn_id': 't2', 'session_id': 'chat', 'status': 'needs_reconciliation',
         'request': {'input': 'later'}, 'response': None,
         'effects': [{'effect_id': 'e2', 'call_id': 'later-call', 'status': 'unknown',
                      'tool_call': {'type': 'function_call', 'call_id': 'later-call', 'name': 'lookup',
                                    'arguments': {'key': 'cafe'}}, 'result': None}]},
    ]
    assert store.recovery_page('chat', limit=1, max_effects=1, max_bytes=10_000)['next_after_id'] == 1
    assert store.export_transcript('chat', archive, limits=limits) == 8
    evidence = import_jsonl(archive, limits=limits)
    assert evidence[0].content == {'message_id': 1, 'session_id': 'chat', 'content': 'Q'}
    assert evidence[1].content['content'] == '{"output":[{"text":"caf\u00e9 e\u0301 \U0001f680\\r\\n"}],"provider":"receipt"}'
    assert evidence[-1].state == 'attempt'
    assert evidence[-1].content['effect_id'] == 'e2'
    assert store.recover('chat')[1]['status'] == 'needs_reconciliation'
print('installed wheel catalogue, pages and export/import passed')
'''
    before = raw_database_snapshot(export_database)
    catalogue_before = raw_database_snapshot(catalogue_database)
    session_catalogue_before = raw_database_snapshot(session_pages_database)
    smoke = subprocess.run(
        [sys.executable, "-I", "-B", "-c", script, str(target), str(export_database),
         str(tmp_path / "wheel.jsonl"), str(catalogue_database), str(session_pages_database)],
        cwd=tmp_path, capture_output=True, text=True, timeout=30,
    )
    assert smoke.returncode == 0, smoke.stdout + smoke.stderr
    assert smoke.stdout.strip() == "installed wheel catalogue, pages and export/import passed"
    assert raw_database_snapshot(export_database) == before
    assert raw_database_snapshot(catalogue_database) == catalogue_before
    assert raw_database_snapshot(session_pages_database) == session_catalogue_before


@pytest.fixture
def installed_store(tmp_path):
    root = Path(__file__).resolve().parents[1]
    wheels, target = tmp_path / "wheels", tmp_path / "installed"
    wheels.mkdir()
    built = subprocess.run(
        [sys.executable, "-B", "-m", "pip", "wheel", "--no-index", "--no-deps", "--no-build-isolation",
         "--wheel-dir", str(wheels), str(root)],
        cwd=tmp_path, capture_output=True, text=True, timeout=90,
    )
    assert built.returncode == 0, built.stdout + built.stderr
    wheel, = wheels.glob("*.whl")
    installed = subprocess.run(
        [sys.executable, "-B", "-m", "pip", "install", "--no-index", "--no-deps", "--no-compile",
         "--target", str(target), str(wheel)],
        cwd=tmp_path, capture_output=True, text=True, timeout=90,
    )
    assert installed.returncode == 0, installed.stdout + installed.stderr
    return target


@pytest.fixture
def interrupted_stream():
    posts = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            posts.append((self.path, self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            if self.path == "/fresh/v1/responses":
                answer = {"id": "msg_fresh", "type": "message", "role": "assistant", "status": "completed",
                          "content": [{"type": "output_text", "text": "Fresh answer."}]}
                completed = {"id": "resp_fresh", "status": "completed", "model": "fixture-model", "output": [answer]}
                for event in (
                    {"type": "response.created", "response": {"id": "resp_fresh", "status": "in_progress"}},
                    {"type": "response.completed", "response": completed},
                ):
                    self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
                return
            for event in (
                {"type": "response.created", "response": {"id": "resp_notes", "status": "in_progress"}},
                {"type": "response.output_text.delta", "item_id": "msg_notes", "output_index": 0,
                 "content_index": 0, "delta": "Partial answer."},
            ):
                self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1", posts
        finally:
            server.shutdown()
            thread.join(timeout=5)
            assert not thread.is_alive()


@pytest.fixture
def journal_http():
    posts, replies = [], []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            posts.append((self.path, self.rfile.read(int(self.headers["Content-Length"]))))
            if not replies:
                self.send_error(500, "Unexpected POST")
                return
            content_type, body = replies.pop(0)
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", posts, replies
        finally:
            server.shutdown()
            thread.join(timeout=5)
            assert not thread.is_alive()


@pytest.fixture
def installed_python(tmp_path, installed_store):
    bootstrap = (
        "import sys, pathlib; sys.path.insert(0, sys.argv.pop(1)); import plaino.store; "
        "assert pathlib.Path(plaino.store.__file__).resolve().is_relative_to(sys.path[0]); "
    )

    def run(script, *args, send=False, expected=0):
        env = {key: os.environ[key] for key in ("SYSTEMROOT", "TEMP", "TMP", "TMPDIR") if key in os.environ}
        if send:
            env.update(OPENAI_API_KEY="fixture-release-only", NO_PROXY="127.0.0.1")
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-W", "error", "-c", bootstrap + script, installed_store, *args],
            cwd=tmp_path, env=env, stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8", timeout=30,
        )
        assert result.returncode == expected, result.stdout + result.stderr
        if expected == 0:
            assert result.stderr == ""
        return result

    return run


def test_installed_publication_admits_only_selected_object(installed_python, paged_database):
    raw = r' { "custom": ["caf\u00e9", "\ud83d\ude80", "e\u0301\r\n", null] } '
    with TurnStore(paged_database) as store:
        store.begin_turn("chat", "broken", {})
        store.publish_turn("broken", {})
    with closing(sqlite3.connect(paged_database)) as connection, connection:
        connection.execute("UPDATE turns SET response_json=?, request_json='bad' WHERE turn_id='t1'", (raw,))
        connection.execute("UPDATE effects SET tool_call_json='bad', result_json='bad' WHERE turn_id='t1'")
        connection.execute("UPDATE turns SET response_json=? WHERE turn_id='broken'", ('{"a":1,"a":2}',))
    before = exact_database_snapshot(paged_database)
    installed_python(r'''
from plaino.store import TurnStore
expected = {"custom": ["caf\u00e9", "\U0001f680", "e\u0301\r\n", None]}
limit = len('{"custom":["caf\u00e9","\U0001f680","e\u0301\\r\\n",null]}'.encode("utf-8"))
with TurnStore(sys.argv[1], read_only=True) as store:
    selected = store.publication("chat", "t1", max_bytes=limit)
    assert selected == expected
    selected["custom"].clear()
    assert store.publication("chat", "t1", max_bytes=limit) == expected
    for session, turn, budget, error_type, message in (
        ("chat", "t1", limit - 1, ValueError, "publication exceeds max_bytes"),
        ("chat", "broken", limit, ValueError, "invalid stored turn JSON"),
        ("other", "t1", limit, KeyError, "no published response for this session and turn"),
    ):
        try:
            store.publication(session, turn, max_bytes=budget)
        except error_type as error:
            assert error.args == (message,)
        else:
            raise AssertionError((session, turn, budget))
''', paged_database)
    assert exact_database_snapshot(paged_database) == before


def test_publication_preserves_caller_changes_and_rejects_unsettled_turns(paged_database):
    with TurnStore(paged_database) as store:
        connection = store._connection
        connection.execute("SAVEPOINT host")
        connection.execute("UPDATE turns SET response_json='{}' WHERE turn_id='t1'")
        assert store.publication("chat", "t1", max_bytes=2) == {}
        with pytest.raises(ValueError, match="publication exceeds max_bytes"):
            store.publication("chat", "t1", max_bytes=1)
        connection.execute("UPDATE effects SET result_json=NULL WHERE turn_id='t1'")
        for turn in ("t1", "pending", "missing"):
            with pytest.raises(KeyError):
                store.publication("chat", turn, max_bytes=1000)
        connection.execute("ROLLBACK TO host")
        connection.execute("RELEASE host")
        assert store.publication("chat", "t1", max_bytes=1000) == json.loads(PAGE_MESSAGES[1]["content"])
        store.record_observation("pending", "unknown", {"status": "cancelled"})
        with pytest.raises(KeyError):
            store.publication("chat", "pending", max_bytes=1000)


def test_publication_requires_one_matching_publication_event(paged_database):
    with closing(sqlite3.connect(paged_database, isolation_level=None)) as writer:
        writer.execute("UPDATE turns SET session_id='other' WHERE turn_id='t1'")
        with TurnStore(paged_database, read_only=True) as store:
            for session in ("other", "chat"):
                with pytest.raises(KeyError):
                    store.publication(session, "t1", max_bytes=1000)
            writer.execute("UPDATE turns SET session_id='chat' WHERE turn_id='t1'")
            writer.execute("INSERT INTO events(session_id, turn_id, kind, payload_json) "
                           "VALUES ('chat', 't1', 'published', '{}')")
            with pytest.raises(KeyError):
                store.publication("chat", "t1", max_bytes=1000)
            writer.execute("DELETE FROM events WHERE turn_id='t1' AND kind='published'")
            with pytest.raises(KeyError):
                store.publication("chat", "t1", max_bytes=1000)


def test_publication_validates_before_read_and_releases_failed_readers(paged_database):
    with TurnStore(paged_database, read_only=True) as store:
        statements = []
        store._connection.set_trace_callback(statements.append)
        for limit in (True, 0, -1, 1.5, "10", None):
            with pytest.raises(ValueError, match="max_bytes must be a positive integer"):
                store.publication("chat", "t1", max_bytes=limit)
        for session, turn in ((" ", "t1"), ("chat", "")):
            with pytest.raises(ValueError, match="nonempty string"):
                store.publication(session, turn, max_bytes=1000)
        assert statements == []
        with closing(sqlite3.connect(paged_database, timeout=0, isolation_level=None)) as writer:
            for raw, category in ((b"{}", "text"), (r'{"x":"\ud800"}', "JSON"), ('{"x":1e999}', "JSON")):
                writer.execute("UPDATE turns SET response_json=? WHERE turn_id='t1'", (raw,))
                with pytest.raises(ValueError, match=f"^invalid stored turn {category}$") as failure:
                    store.publication("chat", "t1", max_bytes=1000)
                assert failure.value.__traceback__ and not store._connection.in_transaction
                writer.execute("BEGIN EXCLUSIVE")
                writer.rollback()
        assert len(statements) == 3 and all(sql.startswith("SELECT") for sql in statements)


@pytest.fixture
def release_cli(tmp_path, installed_python, journal_http):
    origin, posts, replies = journal_http
    state = tmp_path / "release.sqlite"

    def cli(prompt=None, *, durable=True, expected=0):
        args = ["--state", state, "--session-id", "release"]
        if durable:
            args.append("--durable-stream")
        if prompt is None:
            args.append("--state-status")
        else:
            args.extend(["--base-url", origin + "/answer/v1", "--model", "fixture-model",
                         "--instructions", "Use Python 3.14", prompt])
        return installed_python("import runpy; runpy.run_module('plaino.cli', run_name='__main__')",
                                *args, send=prompt is not None, expected=expected)

    return state, cli, posts, replies


READ_PUBLICATION = r'''
import json, os
from plaino.session import prepare_conversation_history
from plaino.store import TurnStore
assert "OPENAI_API_KEY" not in os.environ
database, session, turn, limit = sys.argv[1:]
with TurnStore(database, read_only=True) as store:
    receipt = store.publication(session, turn, max_bytes=int(limit))
    assert receipt["schema"] == "plaino.session.turn/1"
    history = prepare_conversation_history([{"role": "assistant", "content": json.dumps(receipt)}])
    question, answer = history
    assert question["role"] == "user" and answer["role"] == "assistant"
    print(json.dumps(receipt))
    print(answer["content"])
'''


def read_saved_answer(run, state, turn_id, expected_response, *, stream=None):
    with closing(sqlite3.connect(state)) as connection:
        (raw,), = connection.execute(
            "SELECT response_json FROM turns WHERE session_id='release' AND turn_id=?", (turn_id,),
        )
        assert connection.execute(
            "SELECT payload_json FROM events WHERE session_id='release' AND turn_id=? AND kind='published'",
            (turn_id,),
        ).fetchall() == [(raw,)]
        assert connection.execute(
            "SELECT count(*) FROM messages WHERE session_id='release' AND role='assistant' AND content=?", (raw,),
        ).fetchone() == (1,)
    budget = len(raw.encode("utf-8"))
    result = run(READ_PUBLICATION, state, "release", turn_id, str(budget))
    encoded, text = result.stdout.splitlines()
    receipt = json.loads(encoded)
    assert receipt == json.loads(raw)
    assert receipt["responses"] == [expected_response]
    if stream is not None:
        assert receipt["stream"]["raw_evidence"] == stream
    assert text == expected_response["output"][0]["content"][0]["text"]
    return text, budget


def test_installed_host_reads_one_cli_publication(release_cli, installed_python):
    from test_cli import completed, sse_wire, stream_events

    state, cli, posts, replies = release_cli
    events = stream_events("Use 3.13")
    events[-1]["response"] = completed("Use 3.14")
    replies.append(("text/event-stream", sse_wire(events)))
    cli("Which version?")
    before = exact_database_snapshot(state)
    status = json.loads(cli().stdout)
    assert status["session_id"] == "release"
    turn, = status["turns"]
    assert turn["status"] == "published"
    text, _ = read_saved_answer(installed_python, state, turn["turn_id"], events[-1]["response"], stream=events)
    assert text == "Use 3.14"
    assert exact_database_snapshot(state) == before
    (path, body), = posts
    assert path == "/answer/v1/responses"
    request = json.loads(body)
    assert request["instructions"] == "Use Python 3.14" and request["stream"] is True
    artifact = Path(__file__).resolve().parents[1] / ".state" / "atdd-selected-reply.sqlite"
    artifact.parent.mkdir(exist_ok=True)
    shutil.copyfile(state, artifact)
    assert exact_database_snapshot(artifact) == before
    print(text)


def test_installed_host_selects_before_interruption(release_cli, installed_python):
    from test_cli import completed, sse_wire, stream_events

    state, cli, posts, replies = release_cli
    large = completed("Long answer. " * 1024, response_id="resp_earlier")
    selected = stream_events("Short answer.")
    replies.extend([
        ("application/json", json.dumps(large).encode()),
        ("text/event-stream", sse_wire(selected)),
        ("text/event-stream", sse_wire(stream_events("Partial.")[:-1])),
    ])
    cli("Long version?", durable=False)
    cli("Summary?")
    cli("More?", expected=1)
    before = exact_database_snapshot(state)
    earlier, chosen, stopped = json.loads(cli().stdout)["turns"]
    assert [turn["status"] for turn in (earlier, chosen, stopped)] == [
        "published", "published", "needs_reconciliation",
    ]
    _, large_bytes = read_saved_answer(installed_python, state, earlier["turn_id"], large)
    _, limit = read_saved_answer(installed_python, state, chosen["turn_id"], selected[-1]["response"])
    assert limit < large_bytes
    installed_python(r'''
from plaino.store import TurnStore
database, earlier, chosen, stopped, limit = sys.argv[1:]
with TurnStore(database, read_only=True) as store:
    for session, turn in [("release", stopped), ("other", chosen)]:
        try:
            store.publication(session, turn, max_bytes=int(limit))
        except KeyError:
            continue
        raise AssertionError("substituted a publication")
    try:
        store.publication("release", earlier, max_bytes=int(limit))
    except ValueError as error:
        assert str(error) == "publication exceeds max_bytes"
    else:
        raise AssertionError("large receipt fit the selected budget")
''', state, earlier["turn_id"], chosen["turn_id"], stopped["turn_id"], str(limit))
    blocked = cli("Do not send", expected=1)
    assert "retained outcomes require inspection" in blocked.stderr and blocked.stdout == ""
    assert [path for path, _ in posts] == ["/answer/v1/responses"] * 3
    assert exact_database_snapshot(state) == before


def test_reconciled_stream_is_not_a_publication(release_cli, installed_python):
    from test_cli import sse_wire, stream_events

    state, cli, posts, replies = release_cli
    partial = stream_events("Partial answer.")[:-1]
    replies.append(("text/event-stream", sse_wire(partial)))
    cli("More?", expected=1)
    turn, = json.loads(cli().stdout)["turns"]
    assert turn["status"] == "needs_reconciliation"
    readback = state.with_suffix(".json")
    readback.write_text(json.dumps({
        "session_id": "release", "turn_id": turn["turn_id"],
        "effect_ids": [effect["effect_id"] for effect in turn["effects"] if effect["status"] == "unknown"],
        "provider": {"status": "cancelled", "response_id": partial[0]["response"]["id"], "readback_id": "fixture-check"},
        "publication": {"status": "not_published"},
        "authority": {"actor": "test-operator", "decision": "allow_new_turn"},
    }), encoding="utf-8")
    installed_python("import runpy; runpy.run_module('plaino.cli', run_name='__main__')",
                     "--state", state, "--session-id", "release", "--reconcile-turn", turn["turn_id"],
                     "--reconciliation", readback)
    reconciled, = json.loads(cli().stdout)["turns"]
    assert reconciled["status"] == "reconciled"
    with TurnStore(state, read_only=True) as store:
        with pytest.raises(KeyError):
            store.publication("release", turn["turn_id"], max_bytes=65_536)
    assert len(posts) == 1


def test_installed_cli_discovers_unpublished_turn_before_first_attempt(tmp_path, installed_store, interrupted_stream):
    base_url, posts = interrupted_stream
    database = tmp_path / ".state" / "atdd-unpublished.sqlite"
    database.parent.mkdir()

    def run(*arguments, expected=0):
        result = subprocess.run(
            [sys.executable, "-B", "-P", "-S", "-W", "error", *arguments], cwd=tmp_path,
            env={**os.environ, "PYTHONPATH": str(installed_store), "OPENAI_API_KEY": "fixture-only",
                 "NO_PROXY": "127.0.0.1", "PYTHONOPTIMIZE": "0"}, stdin=subprocess.DEVNULL, capture_output=True,
            text=True, encoding="utf-8", timeout=30,
        )
        assert result.returncode == expected, result.stdout + result.stderr
        return result

    def send(session, route, prompt, expected=1):
        return run("-m", "plaino.cli", "--state", database, "--session-id", session, "--durable-stream",
                   "--base-url", f"{base_url.removesuffix('/v1')}/{route}/v1", "--model", "fixture-model",
                   prompt, expected=expected)

    run("-c", r'''
import pathlib, sys, plaino.store
assert pathlib.Path(plaino.store.__file__).resolve().is_relative_to(sys.argv[1])
with plaino.store.TurnStore(sys.argv[2]) as store:
    store.create_session("blocked")
''', installed_store, database)
    with closing(sqlite3.connect(database)) as sql:
        sql.execute("CREATE TRIGGER fail_first_attempt BEFORE INSERT ON events WHEN NEW.kind = 'attempt' "
                    "BEGIN SELECT RAISE(ABORT, 'injected'); END")
        failed = send("blocked", "fresh", "Interrupted before send")
        sql.execute("DROP TRIGGER fail_first_attempt")
        assert not failed.stdout and "stream failed" in failed.stderr and "No automatic retry" in failed.stderr
        (position, session, turn_id, proposal, response), = sql.execute(
            "SELECT rowid, session_id, turn_id, request_json, response_json FROM turns")
        assert session == "blocked" and response is None
        assert sql.execute("SELECT kind, turn_id, payload_json FROM events").fetchall() == [
            ("proposal", turn_id, proposal)]
        assert sql.execute("SELECT COUNT(*) FROM effects").fetchone() == (0,)
    before = raw_database_snapshot(database)
    refused = send("blocked", "fresh", "Do not replay retained work")
    assert "retained outcomes require inspection" in refused.stderr and not refused.stdout and not posts

    host = r'''
import json, sys
from plaino.store import TurnStore
from plaino.streaming_store import DurableStreamingTurnRunner

class NoProvider:
    def stream(self, payload):
        raise AssertionError("inspection cannot send")

def inspect(runner, row):
    position = row["id"]
    turn, = runner.recovery_page(row["session_id"], after_id=position - 1, upper_id=position,
                                 limit=1, max_effects=4, max_bytes=65536)["rows"]
    for key in ("id", "session_id", "turn_id"):
        assert turn[key] == row[key]
    assert turn["request"]["schema"] == "plaino.streaming.proposal/1"
    assert turn["request"]["request"]["stream"] is True and turn["response"] is None
    return turn

bounds = dict(limit=10, max_metadata_bytes=1024)
'''
    discovery = run("-c", host + r'''
with TurnStore(sys.argv[1], read_only=True) as store:
    assert store.unobserved_page(**bounds)["rows"] == []
    selected, = store.unpublished_page(**bounds)["rows"]
    turn = inspect(DurableStreamingTurnRunner(NoProvider(), store), selected)
    print(json.dumps([selected, turn]))
''', database)
    selected, turn = json.loads(discovery.stdout)
    assert selected == {"id": position, "session_id": session, "turn_id": turn_id,
                        "attempt_count": 0, "unobserved_count": 0}
    assert turn["request"] == json.loads(proposal) and turn["effects"] == []
    assert turn["request"]["request"]["input"] == [{"role": "user", "content": "Interrupted before send"}]
    assert turn["status"] == "needs_reconciliation" and raw_database_snapshot(database) == before

    with closing(sqlite3.connect(database)) as sql:
        assert sql.execute("SELECT rowid, session_id, turn_id, response_json FROM turns").fetchall() == [
            (position, session, turn_id, None)]
        assert sql.execute("SELECT COUNT(*) FROM effects").fetchone() == (0,)
        assert sql.execute("SELECT COUNT(*) FROM messages").fetchone() == (0,)
    before_posts = len(posts)
    assert before_posts == 0
    decision = {"actor": "operator", "decision": "allow_new_turn", "turn_id": turn_id,
                "loopback_posts": before_posts, "publication": "not_published", "provider": "not_entered"}
    run("-c", host + r'''
with TurnStore(sys.argv[1]) as store:
    runner = DurableStreamingTurnRunner(NoProvider(), store)
    row, = store.unpublished_page(**bounds)["rows"]
    assert row == json.loads(sys.argv[2])
    current = inspect(runner, row)
    assert current["status"] == "needs_reconciliation" and current["effects"] == []
    runner.reconcile(row["session_id"], row["turn_id"], json.loads(sys.argv[3]))
''', database, json.dumps(selected), json.dumps(decision))
    reopened = run("-c", host + r'''
with TurnStore(sys.argv[1], read_only=True) as store:
    row, = store.unpublished_page(**bounds)["rows"]
    print(json.dumps([row, inspect(DurableStreamingTurnRunner(NoProvider(), store), row)]))
''', database)
    row, reconciled = json.loads(reopened.stdout)
    assert row == {**selected, "attempt_count": 1}
    assert reconciled["status"] == "reconciled" and reconciled["request"] == turn["request"]
    marker, = reconciled["effects"]
    assert marker["tool_call"]["type"] == "stream_reconciliation" and marker["result"]["evidence"] == decision
    assert not posts
    fresh = send("blocked", "fresh", "Only this fresh prompt", expected=0)
    assert fresh.stdout == "Fresh answer.\n" and len(posts) == 1
    route, body = posts[0]
    assert route == "/fresh/v1/responses"
    request = json.loads(body)
    assert request["stream"] is True and request["input"] == [{"role": "user", "content": "Only this fresh prompt"}]
    with closing(sqlite3.connect(database)) as sql:
        (role, receipt), = sql.execute("SELECT role, content FROM messages")
        assert role == "assistant" and json.loads(receipt)["messages"] == [
            *request["input"], {"role": "assistant", "content": "Fresh answer."}]
        assert sql.execute("SELECT response_json FROM turns ORDER BY rowid").fetchall() == [(None,), (receipt,)]

    partial = send("dropped", "drop", "Attempted and dropped")
    assert partial.stdout == "Partial answer." and "displayed text is partial" in partial.stderr
    dropped_before = raw_database_snapshot(database)
    run("-c", host + r'''
with TurnStore(sys.argv[1], read_only=True) as store:
    old, dropped = store.unpublished_page(**bounds)["rows"]
    assert old == json.loads(sys.argv[2]) and dropped["session_id"] == "dropped"
    assert (dropped["attempt_count"], dropped["unobserved_count"]) == (3, 2)
    turn = inspect(DurableStreamingTurnRunner(NoProvider(), store), dropped)
    assert turn["status"] == "needs_reconciliation"
    assert [effect["tool_call"]["type"] for effect in turn["effects"] if effect["status"] == "unknown"] == [
        "model_request", "stream_publication"]
''', database, json.dumps(row))
    blocked = send("dropped", "drop", "Never retry")
    assert not blocked.stdout and "retained outcomes require inspection" in blocked.stderr
    assert raw_database_snapshot(database) == dropped_before
    routes = [path for path, body in posts]
    assert routes == ["/fresh/v1/responses", "/drop/v1/responses"]
    artifact = tmp_path / "read-only-comparison" / database.name
    artifact.parent.mkdir(exist_ok=True)
    artifact.write_bytes(database.read_bytes())
    assert raw_database_snapshot(artifact) == dropped_before
    print(f"{session} attempts={selected['attempt_count']} unobserved={selected['unobserved_count']} "
          f"before_posts={before_posts} reconciled_attempts={row['attempt_count']} "
          f"fresh_posts={routes.count('/fresh/v1/responses')} dropped_posts={routes.count('/drop/v1/responses')}")


def test_locate_unobserved_attempts_across_reopened_cli_sessions(tmp_path, installed_store, interrupted_stream):
    base_url, posts = interrupted_stream
    database = tmp_path / "attempts.sqlite"
    archive = Path(__file__).resolve().parents[1] / ".state" / "atdd-outstanding.jsonl"
    archive.parent.mkdir(exist_ok=True)

    def run(*args, expected=0):
        result = subprocess.run(
            [sys.executable, "-B", "-P", "-S", "-W", "error", *args], cwd=tmp_path,
            env={**os.environ, "PYTHONPATH": str(installed_store), "OPENAI_API_KEY": "fixture-notes-only",
                 "NO_PROXY": "127.0.0.1"}, stdin=subprocess.DEVNULL, capture_output=True,
            text=True, encoding="utf-8", timeout=30,
        )
        assert result.returncode == expected, result.stdout + result.stderr
        return result

    run("-c", r'''
import sys, pathlib, plaino.store
assert pathlib.Path(plaino.store.__file__).resolve().is_relative_to(sys.argv[1])
with plaino.store.TurnStore(sys.argv[2]) as store:
    store.create_session("notes")
    store.begin_turn("notes", "earlier", {"input": "x" * 65536})
    store.publish_turn("earlier", {"output": "Saved answer."})
''', installed_store, database)
    cli = ["-m", "plaino.cli", "--state", database, "--session-id", "notes"]
    send = [*cli, "--durable-stream", "--base-url", base_url, "--model", "fixture-model"]
    stopped = run(*send, "Continue notes", expected=1)
    assert stopped.stdout == "Partial answer." and "displayed text is partial" in stopped.stderr
    assert len(posts) == 1 and posts[0][0] == "/v1/responses"
    request = json.loads(posts[0][1])
    assert request["stream"] is True and request["input"][-1] == {"role": "user", "content": "Continue notes"}

    run("-c", r'''
import sys
from plaino.store import TurnStore
with TurnStore(sys.argv[1]) as store:
    store.create_session("other")
    store.begin_turn("other", "independent", {})
    store.record_attempt("independent", "pending", {"call_id": "other-call", "name": "send", "arguments": {}})
''', database)
    before = raw_database_snapshot(database)
    host = run("-c", r'''
import json, sys
from plaino.store import TurnStore
with TurnStore(sys.argv[1], read_only=True) as store:
    rows, after, upper = [], 0, None
    while True:
        page = store.unobserved_page(limit=1, max_metadata_bytes=512, after_id=after, upper_id=upper)
        row, = page["rows"]
        assert row["id"] > after and upper in (None, page["upper_id"])
        rows.append(row)
        if page["exhausted"]:
            assert page["next_after_id"] is None
            break
        after, upper = page["next_after_id"], page["upper_id"]
        assert after == row["id"]
    selected = next(row for row in rows if row["session_id"] == "notes")
    position = selected["turn_position"]
    bounds = dict(limit=1, max_effects=3, max_bytes=16384)
    try:
        store.recovery_page("notes", **bounds)
    except ValueError as error:
        assert str(error) == "recovery page exceeds max_bytes"
    else:
        raise AssertionError("the earlier oversized request unexpectedly fit")
    turn, = store.recovery_page("notes", after_id=position - 1, upper_id=position, **bounds)["rows"]
    assert (turn["id"], turn["turn_id"], turn["session_id"]) == (position, selected["turn_id"], "notes")
    unknown = [effect for effect in turn["effects"] if effect["status"] == "unknown"]
    assert [effect["tool_call"]["type"] for effect in unknown] == ["model_request", "stream_publication"]
    assert [(effect["effect_id"], effect["call_id"]) for effect in unknown] == [
        (row["effect_id"], row["call_id"]) for row in rows if row["turn_id"] == turn["turn_id"]]
    print(json.dumps(rows))
''', database)
    rows = json.loads(host.stdout)
    with closing(sqlite3.connect(database)) as sql:
        sql.row_factory = sqlite3.Row
        expected = sql.execute(
            "SELECT effects.rowid AS id, turns.rowid AS turn_position, session_id, turn_id, effect_id, call_id "
            "FROM turns JOIN effects USING (turn_id) WHERE result_json IS NULL ORDER BY effects.rowid"
        ).fetchall()
        assert rows == [dict(row) for row in expected]
        diagnostic, = sql.execute("SELECT effect_id, result_json FROM effects WHERE result_json IS NOT NULL")
        assert json.loads(diagnostic["result_json"]) == {"type": "stream_evidence_recorded"}
        assert diagnostic["effect_id"] not in {row["effect_id"] for row in rows}
    sessions = [row["session_id"] for row in rows]
    assert sessions == ["notes", "notes", "other"]
    print("; ".join(f"{name}: {sessions.count(name)} unobserved" for name in dict.fromkeys(sessions)))
    status = run(*cli, "--state-status", "--durable-stream")
    print(status.stdout, end="")
    earlier, interrupted = json.loads(status.stdout)["turns"]
    assert earlier["status"] == "published" and interrupted["status"] == "needs_reconciliation"
    assert interrupted["turn_id"] == rows[0]["turn_id"] == rows[1]["turn_id"]
    blocked = run(*send, "Do not repeat", expected=1)
    assert "retained outcomes require inspection" in blocked.stderr and not blocked.stdout
    assert len(posts) == 1 and raw_database_snapshot(database) == before
    run(*cli, "--export-transcript", archive)
    header, *records = [json.loads(line) for line in archive.read_text(encoding="utf-8").splitlines()]
    assert header == {"format": "plaino.transcript", "version": 1}
    assert all(record["content"]["session_id"] == "notes" for record in records)
    events = [record for record in records if record["content"].get("turn_id") == interrupted["turn_id"]]
    assert [(record["state"], record["content"]["effect_id"]) for record in events] == [
        ("proposal", None), ("attempt", rows[0]["effect_id"]), ("attempt", rows[1]["effect_id"]),
        ("attempt", diagnostic["effect_id"]), ("observation", diagnostic["effect_id"]),
    ]
    assert events[2]["content"]["data"]["type"] == "stream_publication"
    observation = events[3]["content"]["data"]["arguments"]["observation"]
    assert observation["terminal_status"] is None and observation["raw_evidence"][-1]["delta"] == "Partial answer."
    assert events[-1]["content"]["data"] == {"type": "stream_evidence_recorded"}
    assert [json.loads(record["content"]["content"]) for record in records if record["kind"] == "message"] == [
        {"output": "Saved answer."}]
    assert len(posts) == 1 and raw_database_snapshot(database) == before


def _run_pin_host(base, mode, phase):
    import json
    from contextlib import nullcontext
    from pathlib import Path

    from plaino.grant_store import GrantStore
    from plaino.responses import ResponsesClient
    from plaino.session import ToolObservations, TurnError, TurnRunner
    from plaino.store import TurnStore
    from plaino.streaming_store import DurableStreamingTurnError, DurableStreamingTurnRunner
    from plaino.tool_permissions import grant_permission
    from plaino.world_tools import GrantSelection, WorldTool, WorldTools

    database = mode + "-pins.sqlite"
    if phase == "inspect":
        with TurnStore(database, read_only=True) as store:
            rows = store.unobserved_page(limit=10, max_metadata_bytes=1024)["rows"]
            locator, = [row for row in rows if row["call_id"] == "settings"]
            attempt = store.read_unobserved_attempt(locator, max_bytes=1024)
            call = attempt["tool_call"]
            target = json.loads(call["arguments"])
            print(f"{attempt['call_id']}: {call['name']} {target['path']}@{target['revision']} ({attempt['status']})")
            print(json.dumps(attempt))
            try:
                store.recovery_page("chat", limit=1, max_effects=30, max_bytes=65_536)
            except ValueError as error:
                assert "exceeds max_bytes" in str(error)
            else:
                raise AssertionError("oversized recovery row was admitted")
        return

    def read_pin(path, revision):
        assert revision == "r7" and path in ("manual.txt", "ci.toml")
        text = Path(path).read_text(encoding="ascii")
        with Path("reads.log").open("a", encoding="ascii") as log:
            print(path, revision, len(text), file=log)
        if path == "ci.toml":
            raise TimeoutError("lost acknowledgement after read")
        return text

    definition = WorldTool("read_pin", "Read a pinned file", {
        "type": "object", "properties": {"path": {"type": "string"}, "revision": {"type": "string"}},
        "required": ["path", "revision"], "additionalProperties": False,
    }, "read", "fixture-r7", lambda path, revision: None, read_pin)
    grants = GrantStore("grants.sqlite")
    with TurnStore(database) as store:
        observations = ToolObservations()
        tools = WorldTools(session_id="chat", store=store, grants=grants, tools=[definition],
                           observations=observations, clock=lambda: 110,
                           select_grant=lambda call: GrantSelection(call["call_id"], 1))
        if phase == "send":
            store.create_session("chat")
            for grant, path in (("manual", "manual.txt"), ("settings", "ci.toml")):
                proposal = tools.proposal("read_pin", {"path": path, "revision": "r7"})
                grants.create(grant_permission(proposal, source="user", user_event_id="allow-" + grant,
                                               grant_id=grant, now=100, expires_at=200, one_use=True))
        runner_type = DurableStreamingTurnRunner if mode == "sse" else TurnRunner
        runner = runner_type(ResponsesClient(base, timeout=5), store=store, tools=tools,
                             tool_observations=observations)
        try:
            with tools.bind_stream(runner) if mode == "sse" else nullcontext():
                runner.run("chat", "Read both pins", instructions="Use revision r7.", max_tool_rounds=2)
        except (TurnError, DurableStreamingTurnError) as error:
            assert error.code == "needs_reconciliation", error.code
        else:
            raise AssertionError("pending read did not fence the turn")


@pytest.mark.parametrize("mode", ["direct", "sse"])
def test_installed_pending_target_after_large_result(tmp_path, installed_store, mode):
    assert not tmp_path.resolve().is_relative_to(Path(__file__).resolve().parents[1])
    database = tmp_path / (mode + "-pins.sqlite")
    grants = tmp_path / "grants.sqlite"
    manual = "x" * 70_000
    (tmp_path / "manual.txt").write_text(manual, encoding="ascii")
    (tmp_path / "ci.toml").write_text("ci=true", encoding="ascii")
    posts = []
    calls = [{"type": "function_call", "name": "read_pin", "call_id": name, "id": "item-" + name,
              "status": "completed", "provider": {"trace": [name, 7]},
              "arguments": '{ "path":"' + path + '", "revision": "r7" }'}
             for name, path in (("manual", "manual.txt"), ("settings", "ci.toml"))]

    class Provider(BaseHTTPRequestHandler):
        def do_POST(self):
            posts.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            if len(posts) > 2:
                self.send_error(409)
                return
            response = {"id": f"r{len(posts)}", "status": "completed", "output": [calls[len(posts) - 1]]}
            if mode == "sse":
                events = [{"type": "response.created", "response": {"id": response["id"], "status": "in_progress"}},
                          {"type": "response.completed", "response": response}]
                body = "".join("data: " + json.dumps(event) + "\n\n" for event in events).encode()
            else:
                body = json.dumps(response).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream" if mode == "sse" else "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    def run(*args, program=None):
        result = subprocess.run(
            [sys.executable, "-B", "-P", "-S", "-W", "error", *args], cwd=tmp_path, input=program,
            env={**os.environ, "PYTHONPATH": str(installed_store), "NO_PROXY": "127.0.0.1"},
            capture_output=True, text=True, encoding="utf-8", timeout=30,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        return result.stdout

    def host(phase):
        bootstrap = """
import sys, pathlib, plaino.store
assert pathlib.Path(plaino.store.__file__).resolve().is_relative_to(sys.argv[1])
"""
        program = bootstrap + inspect.getsource(_run_pin_host) + "\n_run_pin_host(*sys.argv[2:])\n"
        return run("-", installed_store, base, mode, phase, program=program)

    with HTTPServer(("127.0.0.1", 0), Provider) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_port}/v1"
            host("send")
            assert [path for path, body in posts] == ["/v1/responses"] * 2
            first, second = [body for path, body in posts]
            assert all(body["stream"] == (mode == "sse") and body["instructions"] == "Use revision r7."
                       for body in (first, second))
            assert "previous_response_id" not in first and second["previous_response_id"] == "r1"
            assert second["input"] == [{"type": "function_call_output", "call_id": "manual",
                                         "output": json.dumps(manual)}]
            before = raw_database_snapshot(database), raw_database_snapshot(grants)
            summary, encoded = host("inspect").splitlines()
            assert summary == "settings: read_pin ci.toml@r7 (unknown)"
            print(summary)
            status = run("-m", "plaino.cli", "--state", database, "--state-status",
                         *(["--durable-stream"] if mode == "sse" else []))
            print(status, end="")
            host("reenter")
        finally:
            server.shutdown()
            thread.join(timeout=5)
            assert not thread.is_alive()

    assert len(posts) == 2
    assert before == (raw_database_snapshot(database), raw_database_snapshot(grants))
    assert (tmp_path / "reads.log").read_text(encoding="ascii").splitlines() == ["manual.txt r7 70000", "ci.toml r7 7"]
    with closing(sqlite3.connect(database)) as sql:
        sql.row_factory = sqlite3.Row
        assert sql.execute("SELECT count(*) FROM messages").fetchone()[0] == 0
        assert sql.execute("SELECT response_json FROM turns").fetchone()[0] is None
        rows = sql.execute(
            "SELECT effects.rowid AS id, turns.rowid AS turn_position, session_id, turn_id, effect_id, call_id, "
            "tool_call_json FROM effects JOIN turns USING (turn_id) WHERE result_json IS NULL ORDER BY effects.rowid"
        ).fetchall()
        assert [json.loads(row["tool_call_json"])["type"] for row in rows] == (
            ["stream_publication", "function_call"] if mode == "sse" else ["function_call"])
        expected = dict(rows[-1])
        assert json.loads(expected.pop("tool_call_json")) == calls[1]
        assert json.loads(encoded) == {**expected, "status": "unknown", "tool_call": calls[1]}
        assert len(json.dumps(json.loads(encoded), separators=(",", ":")).encode()) <= 1024
        attempts = sql.execute("SELECT effect_id, call_id FROM effects "
                               "WHERE call_id IN ('manual', 'settings') ORDER BY rowid").fetchall()
        assert [row["call_id"] for row in attempts] == ["manual", "settings"]
        assert sql.execute("SELECT length(result_json) FROM effects WHERE call_id = 'manual'").fetchone()[0] > 65_536
    with closing(sqlite3.connect(grants)) as sql:
        claims = sql.execute("SELECT attempt_id, call_id, grant_id FROM plaino_grant_receipts ORDER BY rowid").fetchall()
        assert claims == [(row["effect_id"], row["call_id"], row["call_id"]) for row in attempts]
    turn, = json.loads(status)["turns"]
    assert turn["status"] == "needs_reconciliation" and turn["turn_id"] == expected["turn_id"]
    assert [item["call_id"] for item in turn["effects"] if item["status"] == "unknown"] == [
        row["call_id"] for row in rows]


@pytest.mark.parametrize("mode", ["direct", "sse"])
def test_installed_bounded_pending_dispatch_after_large_result(
    tmp_path, installed_store, installed_python, journal_http, mode,
):
    test_installed_pending_target_after_large_result(tmp_path, installed_store, mode)
    database, grants = tmp_path / (mode + "-pins.sqlite"), tmp_path / "grants.sqlite"
    before = raw_database_snapshot(database), raw_database_snapshot(grants)
    inspected = installed_python("""
import json
from dataclasses import asdict
from plaino.store import TurnStore
with TurnStore(sys.argv[1], read_only=True) as store:
    rows = store.unobserved_page(limit=10, max_metadata_bytes=1024)["rows"]
    locator, = [row for row in rows if row["call_id"] == "settings"]
    report = store.read_pending_dispatch(locator, max_effects=16, max_bytes=4096)
    print(json.dumps(asdict(report)))
""", database)
    report = json.loads(inspected.stdout)
    origin, posts, replies = journal_http
    installed_python("\n" + inspect.getsource(_run_pin_host) + "\n_run_pin_host(*sys.argv[1:])",
                     origin + "/v1", mode, "reenter", send=True)
    assert posts == []
    assert before == (raw_database_snapshot(database), raw_database_snapshot(grants))
    with closing(sqlite3.connect(database)) as sql:
        sql.row_factory = sqlite3.Row
        attempt, = sql.execute(
            "SELECT session_id, turn_id, effect_id, call_id, tool_call_json FROM effects "
            "JOIN turns USING(turn_id) WHERE call_id='settings' AND result_json IS NULL AND response_json IS NULL"
        )
        call = json.loads(attempt["tool_call_json"])
        diagnostic, = sql.execute(
            "SELECT effect_id, tool_call_json, result_json FROM effects WHERE turn_id=? AND call_id=?",
            (attempt["turn_id"], attempt["turn_id"] + ":dispatch:" + attempt["effect_id"]),
        )
        evidence = json.loads(diagnostic["result_json"])
        assert json.loads(diagnostic["tool_call_json"])["arguments"] == {
            "effect_id": attempt["effect_id"], "observation": evidence,
        }
        terminal = evidence["dispatch"] if mode == "sse" else evidence
        assert terminal["call"] == {key: call[key] for key in ("call_id", "name", "arguments")}
        assert report == {
            **{key: attempt[key] for key in ("session_id", "turn_id", "effect_id", "call_id")},
            "tool_call": call, "diagnostic_effect_id": diagnostic["effect_id"],
            "diagnostic_status": "observed", "diagnostic": evidence, "phase": "failed",
            "handler_started": True, "output": terminal["result"], "action": "await_readback",
        }
    target = json.loads(call["arguments"])
    failure = json.loads(report["output"]["output"])["error"]
    assert target == {"path": "ci.toml", "revision": "r7"} and failure["exception_type"] == "TimeoutError"
    assert report["output"]["call_id"] == report["call_id"] == "settings"
    print(f"{mode} settings ci.toml@r7 diagnostic=observed phase=failed "
          "handler_started=true TimeoutError await_readback")


@pytest.mark.parametrize("mode", ["direct", "sse"])
def test_independent_chat_after_pending_dispatch(
    tmp_path, installed_store, installed_python, journal_http, mode,
):
    test_installed_bounded_pending_dispatch_after_large_result(
        tmp_path, installed_store, installed_python, journal_http, mode,
    )
    database, grants = tmp_path / (mode + "-pins.sqlite"), tmp_path / "grants.sqlite"
    before = raw_database_snapshot(grants)
    origin, posts, replies = journal_http
    with closing(sqlite3.connect(database)) as sql:
        turn_id, = sql.execute("SELECT turn_id FROM effects WHERE call_id='settings'").fetchone()

    def pending_snapshot():
        with closing(sqlite3.connect(database)) as sql:
            return [sql.execute(f"SELECT * FROM {table} WHERE turn_id=? ORDER BY rowid",
                                (turn_id,)).fetchall() for table in ("turns", "effects", "events")]

    pending = pending_snapshot()
    instructions = "Current Python is 3.14. Reply with the version only."
    question = "What is the current Python version?"
    answer = {"type": "message", "role": "assistant", "status": "completed",
              "content": [{"type": "output_text", "text": "3.14"}]}
    replies.append(("application/json", json.dumps({"id": "independent", "status": "completed",
                                                    "output": [answer]}).encode()))
    result = installed_python("import runpy; runpy.run_module('plaino.cli', run_name='__main__')",
                              "--base-url", origin + "/v1", "--model", "loopback", "--state", database,
                              "--session-id", "ordinary", "--instructions", instructions, question, send=True)
    assert result.stdout.strip() == "3.14" and pending_snapshot() == pending
    assert raw_database_snapshot(grants) == before
    assert (tmp_path / "reads.log").read_text(encoding="ascii") == "manual.txt r7 70000\nci.toml r7 7\n"
    (path, body), = posts
    request = json.loads(body)
    assert path == "/v1/responses" and not request.get("tools") and "previous_response_id" not in request
    assert request["input"] == [{"role": "user", "content": question}] and request["instructions"] == instructions
    print(mode, result.stdout.strip())


def tool_call(call_id="call-1"):
    return {"type": "function_call", "call_id": call_id, "name": "lookup", "arguments": {"key": "cafe"}}


def test_session_messages_and_published_turn_survive_database_reopen(tmp_path):
    path = tmp_path / "turns.sqlite"
    with TurnStore(path) as store:
        store.create_session("chat")
        first = store.append_user_message("chat", "Hello")
        assert first == {"id": 1, "role": "user", "content": "Hello"}
        original_request = {"model": "example", "input": [{"role": "user", "content": "Hello"}]}
        store.begin_turn("chat", "turn-1", original_request)
        original_request["input"].clear()
        store.record_attempt("turn-1", "effect-1", tool_call())
        store.record_observation("turn-1", "effect-1", {"output": "Hi"})
        store.publish_turn("turn-1", {"id": "resp-1", "status": "completed", "output": [{"text": "Hi"}]})

    with TurnStore(path) as reopened:
        assert reopened.messages("chat") == [
            {"id": 1, "role": "user", "content": "Hello"},
            {"id": 2, "role": "assistant", "content": '{"id":"resp-1","status":"completed","output":[{"text":"Hi"}]}'},
        ]
        assert reopened.recover("chat") == [{
            "turn_id": "turn-1", "session_id": "chat", "status": "published",
            "request": {"model": "example", "input": [{"role": "user", "content": "Hello"}]},
            "response": {"id": "resp-1", "status": "completed", "output": [{"text": "Hi"}]},
            "effects": [{"effect_id": "effect-1", "call_id": "call-1", "status": "observed",
                         "tool_call": tool_call(), "result": {"output": "Hi"}}],
        }]


def test_attempt_without_observation_is_ambiguous_after_process_crash(tmp_path):
    path = tmp_path / "crash.sqlite"
    with TurnStore(path) as store:
        store.create_session("chat")
        store.begin_turn("chat", "turn-crash", {"input": "run tool"})
    script = """
import os, sys
from plaino.store import TurnStore
store = TurnStore(sys.argv[1])
store.record_attempt('turn-crash', 'effect-crash', {
    'type': 'function_call', 'call_id': 'stable-call', 'name': 'write', 'arguments': {'value': 1}
})
os._exit(23)
"""
    completed = subprocess.run(
        [sys.executable, "-c", script, str(path)], check=False,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")},
    )
    assert completed.returncode == 23
    with TurnStore(path) as recovered:
        turn = recovered.recover("chat")[0]
        assert turn["status"] == "needs_reconciliation"
        assert turn["response"] is None
        assert turn["effects"] == [{
            "effect_id": "effect-crash", "call_id": "stable-call", "status": "unknown",
            "tool_call": {"type": "function_call", "call_id": "stable-call", "name": "write", "arguments": {"value": 1}},
            "result": None,
        }]
        with pytest.raises(ValueError, match="unobserved"):
            recovered.publish_turn("turn-crash", {"status": "completed"})


def test_duplicate_ids_and_invalid_envelopes_fail_without_partial_events(tmp_path):
    with TurnStore(tmp_path / "ids.sqlite") as store:
        store.create_session("chat")
        with pytest.raises(sqlite3.IntegrityError):
            store.create_session("chat")
        store.begin_turn("chat", "turn-1", {"input": "original"})
        with pytest.raises(sqlite3.IntegrityError):
            store.begin_turn("chat", "turn-1", {"input": "changed"})
        with pytest.raises(ValueError, match="call_id"):
            store.record_attempt("turn-1", "effect-1", {"name": "lookup", "arguments": {}})
        store.record_attempt("turn-1", "effect-1", tool_call())
        store.begin_turn("chat", "turn-2", {"input": "second"})
        with pytest.raises(sqlite3.IntegrityError):
            store.record_attempt("turn-2", "effect-2", tool_call())
        assert [turn["turn_id"] for turn in store.recover()] == ["turn-1", "turn-2"]
        assert [turn["effects"] for turn in store.recover()] == [[{
            "effect_id": "effect-1", "call_id": "call-1", "status": "unknown",
            "tool_call": tool_call(), "result": None,
        }], []]
        with pytest.raises(ValueError, match="JSON values"):
            store.begin_turn("chat", "bad-json", {"number": float("nan")})


def test_duplicate_observation_and_publish_are_rejected_without_rewriting_originals(tmp_path):
    with TurnStore(tmp_path / "immutable.sqlite") as store:
        store.create_session("chat")
        store.begin_turn("chat", "turn-1", {"input": "original"})
        store.record_attempt("turn-1", "effect-1", tool_call())
        store.record_observation("turn-1", "effect-1", {"value": "first"})
        with pytest.raises(ValueError, match="already has"):
            store.record_observation("turn-1", "effect-1", {"value": "changed"})
        store.publish_turn("turn-1", {"status": "completed"})
        with pytest.raises(ValueError, match="already published"):
            store.publish_turn("turn-1", {"status": "failed"})
        assert store.recover()[0]["request"] == {"input": "original"}
        assert store.recover()[0]["effects"][0]["result"] == {"value": "first"}


def test_published_response_and_message_roll_back_together_on_database_failure(tmp_path):
    with TurnStore(tmp_path / "atomic-publish.sqlite") as store:
        store.create_session("chat")
        store.begin_turn("chat", "turn-1", {"input": "question"})
        store._connection.execute(
            "CREATE TRIGGER reject_assistant BEFORE INSERT ON messages "
            "WHEN NEW.role = 'assistant' BEGIN SELECT RAISE(ABORT, 'injected failure'); END"
        )
        with pytest.raises(sqlite3.IntegrityError, match="injected failure"):
            store.publish_turn("turn-1", {"status": "completed"})
        assert store.messages("chat") == []
        assert store.events("chat") == [{
            "id": 1, "turn_id": "turn-1", "effect_id": None,
            "type": "proposal", "data": {"input": "question"},
        }]
        assert store.recover()[0]["status"] == "proposed"


def test_two_connections_racing_for_same_turn_id_have_one_winner(tmp_path):
    path = tmp_path / "writers.sqlite"
    with TurnStore(path) as setup:
        setup.create_session("chat")
    barrier = threading.Barrier(2)
    outcomes = []

    def write(request):
        barrier.wait()
        with TurnStore(path) as store:
            try:
                store.begin_turn("chat", "same-id", {"input": request})
                outcomes.append((request, "committed"))
            except Exception as error:
                outcomes.append((request, type(error)))

    threads = [threading.Thread(target=write, args=("first",)),
               threading.Thread(target=write, args=("second",))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert all(not thread.is_alive() for thread in threads)
    assert sum(result == "committed" for _, result in outcomes) == 1
    with TurnStore(path) as check:
        winner = check.recover()[0]
        assert winner["request"]["input"] in {"first", "second"}
        assert len(check._connection.execute("SELECT event_id FROM events WHERE turn_id = 'same-id'").fetchall()) == 1


def test_foreign_key_failure_rolls_back_proposal_and_session_failure(tmp_path):
    with TurnStore(tmp_path / "rollback.sqlite") as store:
        with pytest.raises(sqlite3.IntegrityError):
            store.append_user_message("missing", "must not appear")
        with pytest.raises(sqlite3.IntegrityError):
            store.begin_turn("missing", "orphan", {"input": "must not appear"})
        store.create_session("chat")
        assert store.messages("chat") == []
        assert store.recover() == []


def test_effect_observation_must_match_owning_turn(tmp_path):
    with TurnStore(tmp_path / "ownership.sqlite") as store:
        store.create_session("chat")
        store.begin_turn("chat", "turn-1", {})
        store.begin_turn("chat", "turn-2", {})
        store.record_attempt("turn-1", "effect-1", tool_call())
        with pytest.raises(KeyError, match="unknown effect"):
            store.record_observation("turn-2", "effect-1", {"ok": True})
        assert store.recover()[0]["effects"][0]["status"] == "unknown"


def test_events_keep_proposal_attempt_observation_and_publication_order(tmp_path):
    with TurnStore(tmp_path / "events.sqlite") as store:
        store.create_session("chat")
        store.begin_turn("chat", "turn-1", {"input": "question"})
        store.record_attempt("turn-1", "effect-1", tool_call())
        store.record_observation("turn-1", "effect-1", {"value": 42})
        store.publish_turn("turn-1", {"status": "completed"})
        assert [(event["type"], event["turn_id"], event["effect_id"]) for event in store.events("chat")] == [
            ("proposal", "turn-1", None), ("attempt", "turn-1", "effect-1"),
            ("observation", "turn-1", "effect-1"), ("published", "turn-1", None),
        ]


@pytest.mark.parametrize("boundary", ["request", "tool_call", "result", "response"])
@pytest.mark.parametrize("key, string_key", [(1, "1"), (True, "true"), (None, "null"), (1.5, "1.5")])
@pytest.mark.parametrize("nested", [False, True], ids=["root", "inside-array"])
def test_non_string_keys_are_rejected_without_durable_mutation(tmp_path, boundary, key, string_key, nested):
    path = tmp_path / "invalid-keys.sqlite"
    invalid = {key: "original", string_key: "distinct"}
    payload = {"metadata": [{"nested": invalid}]} if nested else invalid
    with TurnStore(path) as store:
        store.create_session("chat")
        store.append_user_message("chat", "Keep the original inputs")
        if boundary != "request":
            store.begin_turn("chat", "turn-1", {"input": "original"})
        if boundary == "result":
            store.record_attempt("turn-1", "effect-1", tool_call())
        before = (store.recover(), store.events("chat"), store.messages("chat"))
        with pytest.raises(ValueError, match="JSON"):
            if boundary == "request":
                store.begin_turn("chat", "turn-1", payload)
            elif boundary == "tool_call":
                store.record_attempt("turn-1", "effect-1", {**tool_call(), **payload})
            elif boundary == "result":
                store.record_observation("turn-1", "effect-1", payload)
            else:
                store.publish_turn("turn-1", payload)
    with TurnStore(path) as reopened:
        assert (reopened.recover(), reopened.events("chat"), reopened.messages("chat")) == before


def test_json_values_and_string_keys_survive_all_boundaries_unchanged(tmp_path):
    path = tmp_path / "json-values.sqlite"
    supplementary = chr(0x1F9EA)
    expected = {
        "1": "integer spelling", "true": "boolean spelling", "null": "null spelling",
        "": {"café": [None, True, False, 0, -2, 1.5, "text", [], {}]},
    }
    expected[supplementary] = supplementary
    request = {"input": expected}
    call = {**tool_call(), "arguments": expected}
    result = {"output": expected}
    response = {"output": [expected]}
    with TurnStore(path) as store:
        store.create_session("chat")
        store.begin_turn("chat", "turn-1", request)
        store.record_attempt("turn-1", "effect-1", call)
        store.record_observation("turn-1", "effect-1", result)
        store.publish_turn("turn-1", response)
        expected[""]["café"].clear()

    originals = {
        "1": "integer spelling", "true": "boolean spelling", "null": "null spelling",
        "": {"café": [None, True, False, 0, -2, 1.5, "text", [], {}]},
    }
    originals[supplementary] = supplementary
    with TurnStore(path) as reopened:
        turn = reopened.recover()[0]
        assert turn["request"] == {"input": originals}
        assert turn["effects"][0]["tool_call"]["arguments"] == originals
        assert turn["effects"][0]["result"] == {"output": originals}
        assert turn["response"] == {"output": [originals]}
        assert [event["data"] for event in reopened.events("chat")] == [
            {"input": originals}, {**tool_call(), "arguments": originals},
            {"output": originals}, {"output": [originals]},
        ]
        assert json.loads(reopened.messages("chat")[0]["content"]) == {"output": [originals]}


@pytest.mark.parametrize("boundary", ["request", "tool_call", "result", "response"])
@pytest.mark.parametrize("location", ["string", "object-key"])
@pytest.mark.parametrize("codepoint", [0xD800, 0xDFFF], ids=["high-surrogate", "low-surrogate"])
def test_invalid_unicode_is_rejected_before_transaction_without_durable_mutation(
    tmp_path, boundary, location, codepoint
):
    path = tmp_path / f"invalid-unicode-{boundary}-{location}-{codepoint:x}.sqlite"
    invalid_character = chr(codepoint)
    invalid = {"nested": [{"value": invalid_character}]} if location == "string" else {
        "nested": [{invalid_character: "value"}]
    }
    with TurnStore(path) as store:
        store.create_session("chat")
        store.append_user_message("chat", "Keep the original message")
        if boundary != "request":
            store.begin_turn("chat", "turn-1", {"input": "original"})
        if boundary in ("result", "response"):
            store.record_attempt("turn-1", "effect-1", tool_call())
            if boundary == "response":
                store.record_observation("turn-1", "effect-1", {"value": "original"})

        before = (store.recover(), store.events("chat"), store.messages("chat"))
        statements = []
        store._connection.set_trace_callback(statements.append)
        with pytest.raises(ValueError, match="Unicode scalar"):
            if boundary == "request":
                store.begin_turn("chat", "turn-invalid", invalid)
            elif boundary == "tool_call":
                store.record_attempt("turn-1", "effect-invalid", {**tool_call(), **invalid})
            elif boundary == "result":
                store.record_observation("turn-1", "effect-1", invalid)
            else:
                store.publish_turn("turn-1", invalid)
        assert not any(statement.strip().upper().startswith("BEGIN") for statement in statements)

    with TurnStore(path) as reopened:
        assert (reopened.recover(), reopened.events("chat"), reopened.messages("chat")) == before


def database_snapshot(path):
    """Independent SQL oracle including schema, sequences and every stored row."""
    with closing(sqlite3.connect(path)) as connection:
        schema = connection.execute("SELECT * FROM sqlite_schema ORDER BY type, name").fetchall()
        tables = [row[0] for row in connection.execute(
            "SELECT name FROM sqlite_schema WHERE type = 'table' ORDER BY name"
        )]
        rows = {table: connection.execute(f'SELECT * FROM "{table}" ORDER BY rowid').fetchall()
                for table in tables}
        return schema, rows


def test_database_snapshots_release_connections_without_delayed_diagnostics(tmp_path):
    # Keep garbage collection independent of earlier tests' resources. A
    # transaction context alone leaves SQLite connections open until collection.
    script = """
import gc, pathlib, runpy, sys, warnings
namespace = runpy.run_path(sys.argv[1])
path = pathlib.Path(sys.argv[2])
namespace["seed_stored_json_history"](path)
before = path.read_bytes()
with warnings.catch_warnings(record=True) as recorded:
    warnings.simplefilter("always")
    snapshots = [namespace["database_snapshot"](path) for _ in range(3)]
    gc.collect()
assert snapshots[0] == snapshots[1] == snapshots[2]
assert path.read_bytes() == before
assert recorded == [], [(item.category.__name__, str(item.message)) for item in recorded]
"""
    completed = subprocess.run(
        [sys.executable, "-c", script, __file__, str(tmp_path / "snapshot-cleanup.sqlite")],
        capture_output=True, text=True, check=False, timeout=30,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")},
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert completed.stdout == completed.stderr == ""


@pytest.fixture
def publication_recovery_states():
    """Expected projections on either side of the atomic stream publication."""
    return ([{
        "turn_id": "turn-1", "session_id": "chat", "status": "needs_reconciliation",
        "request": {"input": ["question"]}, "response": None,
        "effects": [{
            "effect_id": "publication", "call_id": "publish-1", "status": "unknown",
            "tool_call": {"type": "stream_publication", "call_id": "publish-1",
                          "name": "stream.publish", "arguments": {}},
            "result": None,
        }],
    }], [{
        "turn_id": "turn-1", "session_id": "chat", "status": "published",
        "request": {"input": ["question"]}, "response": {"output": ["answer"]},
        "effects": [{
            "effect_id": "publication", "call_id": "publish-1", "status": "observed",
            "tool_call": {"type": "stream_publication", "call_id": "publish-1",
                          "name": "stream.publish", "arguments": {}},
            "result": {"type": "stream_publication_recorded"},
        }],
    }])


def recover_across_commit(path, reader, writer, session_id, turn_id):
    """Commit an independent WAL writer after the turn row, before its effects."""
    boundary = []
    committed = []
    errors = []
    reader_statements = []
    writer_statements = []
    writer.set_trace_callback(writer_statements.append)

    def before_effects(statement):
        reader_statements.append(statement)
        if f"FROM effects WHERE turn_id = '{turn_id}'" in statement and not boundary:
            boundary.append(statement)
            # sqlite3 suppresses trace callback exceptions, so retain them for
            # an explicit assertion outside the callback.
            try:
                writer.commit()
                committed.append(database_snapshot(path))
            except BaseException as error:
                errors.append(error)

    changes = reader._connection.total_changes
    reader._connection.set_trace_callback(before_effects)
    try:
        recovered = reader.recover(session_id)
    finally:
        reader._connection.set_trace_callback(None)
    assert not errors
    assert len(boundary) == len(committed) == 1
    assert writer_statements.count("COMMIT") == 1
    assert not writer.in_transaction
    assert not reader._connection.in_transaction
    assert reader._connection.total_changes == changes
    # Admission reads recovery before validating a new request. Inspection
    # must preserve the existing rejection boundary without issuing BEGIN.
    assert not any(sql.lstrip().upper().startswith("BEGIN") for sql in reader_statements)
    assert database_snapshot(path) == committed[0]
    return recovered


@pytest.mark.parametrize("read_only", [False, True])
@pytest.mark.parametrize("session_id", ["chat", None], ids=["selected-session", "all-sessions"])
@pytest.mark.parametrize("multiple", [False, True], ids=["single-turn", "last-of-many"])
def test_recovery_keeps_atomic_publication_in_one_snapshot(
    tmp_path, publication_recovery_states, read_only, session_id, multiple,
):
    old, new = publication_recovery_states
    path = tmp_path / "publication.sqlite"
    prefix = []
    with TurnStore(path) as setup:
        assert setup._connection.execute("PRAGMA journal_mode = WAL").fetchone()[0] == "wal"
        setup.create_session("chat")
        setup.create_session("other")
        if multiple:
            setup.begin_turn("chat", "earlier", {"input": "earlier"})
            prefix.append({"turn_id": "earlier", "session_id": "chat", "status": "proposed",
                           "request": {"input": "earlier"}, "response": None, "effects": []})
        if multiple or session_id is not None:
            setup.begin_turn("other", "other-turn", {"input": "other"})
            if session_id is None:
                prefix.append({"turn_id": "other-turn", "session_id": "other", "status": "proposed",
                               "request": {"input": "other"}, "response": None, "effects": []})
        setup.begin_turn("chat", "turn-1", {"input": ["question"]})
        setup.record_attempt("turn-1", "publication", {
            "type": "stream_publication", "call_id": "publish-1",
            "name": "stream.publish", "arguments": {},
        })

    with TurnStore(path, read_only=read_only) as reader, closing(sqlite3.connect(path)) as writer:
        # Match DurableStreamingTurnRunner._publish's single durable boundary:
        # receipt, observation, response, assistant message and publication.
        writer.execute("BEGIN IMMEDIATE")
        writer.execute("UPDATE effects SET result_json = ? WHERE effect_id = 'publication'",
                       ('{"type":"stream_publication_recorded"}',))
        writer.execute("INSERT INTO events(session_id, turn_id, effect_id, kind, payload_json) "
                       "VALUES ('chat', 'turn-1', 'publication', 'observation', ?)",
                       ('{"type":"stream_publication_recorded"}',))
        writer.execute("UPDATE turns SET response_json = ? WHERE turn_id = 'turn-1'",
                       ('{"output":["answer"]}',))
        writer.execute("INSERT INTO messages(session_id, role, content) VALUES ('chat', 'assistant', ?)",
                       ('{"output":["answer"]}',))
        writer.execute("INSERT INTO events(session_id, turn_id, kind, payload_json) "
                       "VALUES ('chat', 'turn-1', 'published', ?)", ('{"output":["answer"]}',))
        assert recover_across_commit(path, reader, writer, session_id, "turn-1") == prefix + old
        after = database_snapshot(path)
        for _ in range(2):
            detached = reader.recover(session_id)
            assert detached == prefix + new
            detached[-1]["request"]["input"].clear()
            detached[-1]["response"]["output"].clear()
            detached[-1]["effects"][0]["tool_call"]["arguments"]["changed"] = True
            detached[-1]["effects"][0]["result"].clear()
        assert reader.recover("missing") == []
        assert not reader._connection.in_transaction
        assert database_snapshot(path) == after
        with closing(sqlite3.connect(path)) as check:
            assert check.execute("SELECT kind, count(*) FROM events GROUP BY kind ORDER BY kind").fetchall() == [
                ("attempt", 1), ("observation", 1), ("proposal", len(after[1]["turns"])), ("published", 1),
            ]
            assert check.execute("SELECT content FROM messages").fetchall() == [('{"output":["answer"]}',)]


@pytest.mark.parametrize("read_only", [False, True])
@pytest.mark.parametrize("session_id", ["chat", None], ids=["selected-session", "all-sessions"])
def test_recovery_excludes_turns_and_effects_inserted_after_snapshot(tmp_path, read_only, session_id):
    path = tmp_path / "inserts.sqlite"
    with TurnStore(path) as setup:
        assert setup._connection.execute("PRAGMA journal_mode = WAL").fetchone()[0] == "wal"
        setup.create_session("chat")
        setup.create_session("other")
        setup.begin_turn("chat", "first", {"input": "first"})
        setup.begin_turn("other", "last", {"input": "last"})
    old = [
        {"turn_id": "first", "session_id": "chat", "status": "proposed",
         "request": {"input": "first"}, "response": None, "effects": []},
        {"turn_id": "last", "session_id": "other", "status": "proposed",
         "request": {"input": "last"}, "response": None, "effects": []},
    ]
    new = [
        {"turn_id": "first", "session_id": "chat", "status": "needs_reconciliation",
         "request": {"input": "first"}, "response": None, "effects": [{
             "effect_id": "new-effect", "call_id": "new-call", "status": "unknown",
             "tool_call": {"call_id": "new-call", "name": "lookup", "arguments": {}}, "result": None,
         }]},
        {"turn_id": "last", "session_id": "other", "status": "proposed",
         "request": {"input": "last"}, "response": None, "effects": []},
        {"turn_id": "inserted", "session_id": "chat", "status": "proposed",
         "request": {"input": "inserted"}, "response": None, "effects": []},
    ]
    with TurnStore(path, read_only=read_only) as reader, closing(sqlite3.connect(path)) as writer:
        writer.execute("BEGIN IMMEDIATE")
        writer.execute("INSERT INTO turns(turn_id, session_id, request_json) VALUES ('inserted', 'chat', ?)",
                       ('{"input":"inserted"}',))
        writer.execute("INSERT INTO effects(effect_id, turn_id, call_id, tool_call_json) "
                       "VALUES ('new-effect', 'first', 'new-call', ?)",
                       ('{"call_id":"new-call","name":"lookup","arguments":{}}',))
        expected_old = old if session_id is None else [old[0]]
        expected_new = new if session_id is None else [new[0], new[2]]
        assert recover_across_commit(path, reader, writer, session_id, "first") == expected_old
        after = database_snapshot(path)
        assert reader.recover(session_id) == expected_new
        assert reader.recover(session_id) == expected_new
        assert database_snapshot(path) == after
        assert len(after[1]["turns"]) == 3
        assert len(after[1]["effects"]) == 1


@pytest.mark.parametrize("read_only", [False, True])
@pytest.mark.parametrize("failure", ["request_json", "response_json", "tool_call_json", "result_json",
                                   "turn-query", "effect-query"])
def test_recovery_releases_owned_snapshot_after_decode_or_query_failure(tmp_path, read_only, failure):
    path = tmp_path / "failed-read.sqlite"
    with TurnStore(path) as setup:
        setup.create_session("chat")
        setup.begin_turn("chat", "first", {"input": "question"})
        setup.record_attempt("first", "effect", tool_call())
        setup.record_observation("first", "effect", {"output": "answer"})
        setup.publish_turn("first", {"output": "answer"})
        # Leave another turn pending on the cursor when decoding the first fails.
        setup.begin_turn("chat", "last", {})
        if failure.endswith("_json"):
            table = "turns" if failure in ("request_json", "response_json") else "effects"
            setup._connection.execute(f"UPDATE {table} SET {failure} = '{{'")

    with TurnStore(path, read_only=read_only) as reader:
        if failure.endswith("query"):
            denied_table = "turns" if failure == "turn-query" else "effects"

            def deny_read(action, table, column, database, trigger):
                return sqlite3.SQLITE_DENY if action == sqlite3.SQLITE_READ and table == denied_table else sqlite3.SQLITE_OK

            reader._connection.set_authorizer(deny_read)
        before = exact_database_snapshot(path)
        error = sqlite3.DatabaseError if failure.endswith("query") else ValueError
        try:
            with pytest.raises(error) as caught:
                reader.recover()
            if failure.endswith("_json"):
                assert type(caught.value) is ValueError
                assert str(caught.value) == "invalid stored turn JSON"
        finally:
            reader._connection.set_authorizer(None)
        assert not reader._connection.in_transaction
        assert exact_database_snapshot(path) == before
        with TurnStore(path, read_only=True):
            assert exact_database_snapshot(path) == before
        assert len(reader.messages("chat")) == 1
        # In rollback-journal mode a leaked cursor/read lock blocks this real
        # independent commit. Repair JSON too so recovery can run again.
        with closing(sqlite3.connect(path, timeout=0)) as repair:
            if failure.endswith("_json"):
                repair.execute(f"UPDATE {table} SET {failure} = '{{}}'")
            repair.execute("INSERT INTO sessions VALUES ('external-write')")
            repair.commit()
        assert len(reader.recover()) == 2
        assert not reader._connection.in_transaction
        if not read_only:
            reader.begin_turn("chat", "after-failure", {})
            assert reader.recover()[-1]["turn_id"] == "after-failure"


@pytest.mark.parametrize("read_only", [False, True])
@pytest.mark.parametrize("outcome", ["success", "decode-failure", "query-failure"])
@pytest.mark.parametrize("transaction", ["BEGIN", "SAVEPOINT plaino_recovery"], ids=["transaction", "savepoint"])
def test_recovery_preserves_caller_transaction_on_success_and_failure(tmp_path, read_only, outcome, transaction):
    path = tmp_path / "caller-transaction.sqlite"
    with TurnStore(path) as setup:
        assert setup._connection.execute("PRAGMA journal_mode = WAL").fetchone()[0] == "wal"
        setup.create_session("chat")
        setup.begin_turn("chat", "turn", {})
        if outcome == "decode-failure":
            setup._connection.execute("UPDATE turns SET request_json = '{'")
    before = exact_database_snapshot(path)
    with TurnStore(path, read_only=read_only) as reader:
        connection = reader._connection
        # Even a caller savepoint with the same name remains caller-owned.
        connection.execute(transaction)
        if not read_only:
            connection.execute("INSERT INTO sessions VALUES ('caller-owned')")
        statements = []
        connection.set_trace_callback(statements.append)
        if outcome == "query-failure":
            connection.set_authorizer(lambda action, table, *_: (
                sqlite3.SQLITE_DENY if action == sqlite3.SQLITE_READ and table == "effects" else sqlite3.SQLITE_OK
            ))
        try:
            if outcome == "success":
                assert reader.recover() == [{
                    "turn_id": "turn", "session_id": "chat", "status": "proposed",
                    "request": {}, "response": None, "effects": [],
                }]
            else:
                error = ValueError if outcome == "decode-failure" else sqlite3.DatabaseError
                with pytest.raises(error) as caught:
                    reader.recover()
                if outcome == "decode-failure":
                    assert type(caught.value) is ValueError
                    assert str(caught.value) == "invalid stored turn JSON"
        finally:
            connection.set_authorizer(None)
            connection.set_trace_callback(None)
        assert connection.in_transaction
        assert not any(sql.split()[0] in {"BEGIN", "COMMIT", "ROLLBACK", "SAVEPOINT", "RELEASE"}
                       for sql in statements)
        if not read_only:
            assert connection.execute("SELECT session_id FROM sessions WHERE session_id = 'caller-owned'").fetchone()
        # This is the caller's decision; recovery must neither publish nor
        # discard the pending marker. Independent readers see no marker.
        assert exact_database_snapshot(path) == before
        connection.rollback()
        assert exact_database_snapshot(path) == before
    with TurnStore(path, read_only=True):
        assert exact_database_snapshot(path) == before


@pytest.fixture
def recovery_database(tmp_path):
    directory = tmp_path / "caf\u00e9 # %25 & +"
    directory.mkdir()
    # Question marks are valid URI-significant filename characters on POSIX.
    path = directory / ("turns?#%.sqlite" if os.name != "nt" else "turns#%.sqlite")
    with TurnStore(path) as store:
        for session in ("chat", "other"):
            store.create_session(session)
            store.append_user_message(session, "private conversation")
            for state in ("proposed", "unknown", "observed", "published"):
                turn_id = f"{session}-{state}"
                store.begin_turn(session, turn_id, {"input": "private request"})
                if state != "proposed":
                    store.record_attempt(turn_id, turn_id, tool_call(turn_id))
                    if state != "unknown":
                        store.record_observation(turn_id, turn_id, {"output": "private result"})
                if state == "published":
                    store.publish_turn(turn_id, {"status": "completed", "text": "private response"})
    return path


def test_read_only_reads_match_recovery_after_reopen_and_remain_detached(recovery_database):
    path = recovery_database
    before = database_snapshot(path)
    with TurnStore(path) as writable:
        expected = writable.recover()
        messages = writable.messages("chat")
        events = writable.events("chat")
    with TurnStore(path, read_only=True) as reader:
        assert reader.recover() == expected
        assert [turn["status"] for turn in reader.recover("chat")] == [
            "proposed", "needs_reconciliation", "proposed", "published",
        ]
        assert reader.messages("chat") == messages
        assert reader.events("chat") == events
        assert reader.recover("missing") == []
        assert reader.messages("missing") == reader.events("missing") == []
        detached = reader.recover()
        detached[0]["request"].clear()
        assert reader.recover() == expected
        # Verify native SQLite protection too, independently of the API guard.
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            reader._connection.execute("INSERT INTO sessions VALUES ('forbidden')")
    assert database_snapshot(path) == before


@pytest.mark.parametrize("method, arguments", [
    ("create_session", ("new-session",)),
    ("append_user_message", ("chat", "must not be written")),
    ("begin_turn", ("chat", "new-turn", {"input": "must not be written"})),
    ("record_attempt", ("chat-proposed", "new-effect", tool_call("new-call"))),
    ("record_observation", ("chat-unknown", "chat-unknown", {"result": "must not be written"})),
    ("publish_turn", ("chat-observed", {"status": "completed"})),
])
def test_read_only_rejects_every_mutation_before_transaction(recovery_database, method, arguments):
    path = recovery_database
    before = database_snapshot(path)
    with TurnStore(path, read_only=True) as reader:
        statements = []
        reader._connection.set_trace_callback(statements.append)
        with pytest.raises(PermissionError, match="TurnStore is read-only"):
            getattr(reader, method)(*arguments)
        assert not statements
        assert not reader._connection.in_transaction
    assert database_snapshot(path) == before
    with TurnStore(path, read_only=True) as reopened:
        assert reopened.recover("chat")[1]["status"] == "needs_reconciliation"


@pytest.mark.parametrize("value", [None, 0, 1, "true", [], {}])
def test_read_only_option_accepts_only_bool_without_creating_file(tmp_path, value):
    path = tmp_path / "absent.sqlite"
    with pytest.raises(TypeError, match="read_only must be a bool"):
        TurnStore(path, read_only=value)
    assert not path.exists()


def test_read_only_missing_file_and_directory_do_not_create_state(tmp_path):
    path = tmp_path / "absent #%.sqlite"
    before = list(tmp_path.iterdir())
    for invalid in (path, tmp_path, tmp_path / "absent-parent" / "absent.sqlite"):
        with pytest.raises(sqlite3.OperationalError):
            TurnStore(invalid, read_only=True)
    assert list(tmp_path.iterdir()) == before


@pytest.mark.parametrize("kind", ["empty", "unrelated", "missing-column", "wrong-type", "view", "not-sqlite"])
def test_read_only_incompatible_schema_is_rejected_without_changes(tmp_path, kind):
    path = tmp_path / "incompatible.sqlite"
    if kind == "not-sqlite":
        path.write_bytes(b"fake-private-invalid-database")
    elif kind in ("empty", "unrelated"):
        with closing(sqlite3.connect(path)) as connection, connection:
            if kind == "unrelated":
                connection.execute("CREATE TABLE private_data (payload TEXT)")
                connection.execute("INSERT INTO private_data VALUES ('fake-private-text')")
    else:
        with TurnStore(path):
            pass
        with closing(sqlite3.connect(path)) as connection, connection:
            if kind == "missing-column":
                connection.execute("ALTER TABLE effects DROP COLUMN result_json")
            elif kind == "wrong-type":
                connection.execute("DROP TABLE messages")
                connection.execute("CREATE TABLE messages (message_id INTEGER, session_id TEXT, role TEXT, content BLOB)")
            else:
                connection.execute("DROP TABLE sessions")
                connection.execute("CREATE VIEW sessions AS SELECT 'chat' AS session_id")
    before = path.read_bytes()
    with pytest.raises(sqlite3.DatabaseError):
        TurnStore(path, read_only=True)
    assert path.read_bytes() == before


STORED_JSON_COLUMNS = {
    "payload_json": ("events", "event_id", 7),
    "request_json": ("turns", "turn_id", "fake-private-identity"),
    "response_json": ("turns", "turn_id", "fake-private-identity"),
    "tool_call_json": ("effects", "effect_id", "later-effect"),
    "result_json": ("effects", "effect_id", "later-effect"),
}
PRIVATE_MARKERS = ("fake-private-member", "fake-private-body", "fake-private-identity")


def seed_stored_json_history(path):
    """Create public, durable history with accepted rows preceding every target."""
    with TurnStore(path) as store:
        store.create_session("clean")
        store.begin_turn("clean", "safe-turn", {})
        store.create_session("chat")
        store.append_user_message("chat", "original message")
        store.begin_turn("chat", "earlier-turn", {"input": "earlier"})
        store.begin_turn("chat", "fake-private-identity", {"input": "later"})
        for position in ("earlier", "later"):
            store.record_attempt("fake-private-identity", f"{position}-effect", tool_call(f"{position}-call"))
            store.record_observation("fake-private-identity", f"{position}-effect", {"output": position})
        store.publish_turn("fake-private-identity", {"output": "answer"})


def replace_stored_json(path, column, raw):
    table, key, identity = STORED_JSON_COLUMNS[column]
    with closing(sqlite3.connect(path)) as connection:
        cursor = connection.execute(f"UPDATE {table} SET {column} = ? WHERE {key} = ?", (raw, identity))
        assert cursor.rowcount == 1
        connection.commit()
        assert connection.execute(f"SELECT {column} FROM {table} WHERE {key} = ?", (identity,)).fetchone() == (raw,)


def exact_database_snapshot(path):
    """Observe both physical bytes and independently queried schema/rows."""
    return path.read_bytes(), database_snapshot(path)


def assert_private_decode_failure(operation):
    with pytest.raises(ValueError) as caught:
        operation()
    error = caught.value
    assert type(error) is ValueError
    assert str(error) == "invalid stored turn JSON"
    assert repr(error) == "ValueError('invalid stored turn JSON')"
    assert error.__suppress_context__
    displayed = "".join(traceback.format_exception(type(error), error, error.__traceback__))
    assert displayed.rstrip().endswith("ValueError: invalid stored turn JSON")
    for marker in PRIVATE_MARKERS:
        assert marker not in str(error) + repr(error) + displayed
    return error


INVALID_STORED_JSON = [
    pytest.param(fixture, id=f"{kind}-{location}")
    for kind, raw in (
        ("conflicting-duplicate", '{"fake-private-member":"fake-private-body","fake-private-member":"changed"}'),
        ("equal-duplicate", '{"fake-private-member":"fake-private-body","fake-private-member":"fake-private-body"}'),
        ("escaped-duplicate", r'{"fake-private-member":"fake-private-body","\u0066ake-private-member":"changed"}'),
    )
    for location, fixture in (("root", raw), ("inside-array", '{"extension":[' + raw + "]}"))
] + [
    pytest.param('{"fake-private-member":["fake-private-body",' + constant + "]}", id=constant)
    for constant in ("NaN", "Infinity", "-Infinity", "1e999")
] + [
    pytest.param(raw, id=kind)
    for kind, raw in (
        ("null-root", "null"),
        ("empty-array-root", "[]"),
        ("array-root", '["fake-private-body"]'),
        ("string-root", '"fake-private-body"'),
        ("integer-root", "7"),
        ("float-root", "1.25"),
        ("bool-root", "true"),
        ("malformed", '{"fake-private-member":"fake-private-body",'),
    )
] + [
    pytest.param(raw, id=f"{kind}-{location}")
    for kind, escape in (("high-surrogate", r"\ud800"), ("low-surrogate", r"\udfff"))
    for location, raw in (
        ("key", '{"extension":[{"' + escape + '":"fake-private-body"}]}'),
        ("value", '{"extension":[{"fake-private-member":"fake-private-body' + escape + '"}]}'),
    )
]


@pytest.mark.parametrize("column", STORED_JSON_COLUMNS)
@pytest.mark.parametrize("raw", INVALID_STORED_JSON)
@pytest.mark.parametrize("read_only", [False, True])
def test_invalid_stored_json_rejects_whole_read_without_durable_changes(
    tmp_path, capsys, caplog, column, raw, read_only
):
    path = tmp_path / "changed.sqlite"
    seed_stored_json_history(path)
    replace_stored_json(path, column, raw)
    before = exact_database_snapshot(path)
    for _ in range(2):
        with TurnStore(path, read_only=read_only) as reader:
            assert reader.recover("clean") == [{
                "turn_id": "safe-turn", "session_id": "clean", "status": "proposed",
                "request": {}, "response": None, "effects": [],
            }]
            assert reader.events("clean") == [{
                "id": 1, "turn_id": "safe-turn", "effect_id": None, "type": "proposal", "data": {},
            }]
            operations = [lambda: reader.events("chat")] if column == "payload_json" else [
                lambda: reader.recover("chat"), reader.recover,
            ]
            for operation in operations:
                assert_private_decode_failure(operation)
                assert not reader._connection.in_transaction
                assert reader._connection.total_changes == 0
                assert exact_database_snapshot(path) == before
            assert reader.recover("missing") == reader.events("missing") == []
            assert reader.messages("chat") == [
                {"id": 1, "role": "user", "content": "original message"},
                {"id": 2, "role": "assistant", "content": '{"output":"answer"}'},
            ]
        assert exact_database_snapshot(path) == before

    # A rejected file cannot contaminate independent store instances.
    separate = tmp_path / "separate.sqlite"
    with TurnStore(separate) as store:
        store.create_session("new")
        store.begin_turn("new", "new-turn", {})
        store.publish_turn("new-turn", {})
    with TurnStore(separate, read_only=True) as reader:
        assert reader.recover() == [{
            "turn_id": "new-turn", "session_id": "new", "status": "published",
            "request": {}, "response": {}, "effects": [],
        }]
    captured = capsys.readouterr()
    for marker in PRIVATE_MARKERS:
        assert marker not in captured.out + captured.err + caplog.text


def test_duplicate_and_null_results_expose_the_original_lossy_recovery_oracle(tmp_path):
    """The fixtures must distinguish last-member-wins and observed/null readback."""
    path = tmp_path / "result-oracles.sqlite"
    seed_stored_json_history(path)
    duplicate = '{"output":"original","output":"fabricated"}'
    assert json.loads(duplicate) == {"output": "fabricated"}
    for raw, legacy_result in ((duplicate, {"output": "fabricated"}), ("null", None)):
        replace_stored_json(path, "result_json", raw)
        before = exact_database_snapshot(path)
        # Independent SQL establishes the pinned status predicate and lossy value.
        with closing(sqlite3.connect(path)) as connection:
            stored, observed = connection.execute(
                "SELECT result_json, result_json IS NOT NULL FROM effects WHERE effect_id = 'later-effect'"
            ).fetchone()
        assert observed == 1
        assert json.loads(stored) == legacy_result
        with TurnStore(path, read_only=True) as reader:
            assert_private_decode_failure(reader.recover)
        assert exact_database_snapshot(path) == before


VALID_STORED_JSON = [
    pytest.param(" \n { } \t ", {}, id="empty-object"),
    pytest.param(
        r' { "te\u0078t": "caf\u00e9", "\ud83e\uddea": "\ud83e\uddea", '
        r'"e\u0301": "e\u0301", "literal": "\\ud800", '
        r'"numbers": [0, -2, 1.25, 1e2, 1e-999, -0.0, 1.7976931348623157e308], '
        r'"extension": [{"": [null, true, false, [], {}]}], '
        r'"arguments": "{\"duplicate\":1,\"duplicate\":2,\"bad\":NaN}" }',
        {
            "text": "caf\u00e9", "\U0001f9ea": "\U0001f9ea", "e\u0301": "e\u0301",
            "literal": r"\ud800",
            "numbers": [0, -2, 1.25, 100.0, 0.0, -0.0, 1.7976931348623157e308],
            "extension": [{"": [None, True, False, [], {}]}],
            "arguments": '{"duplicate":1,"duplicate":2,"bad":NaN}',
        },
        id="escapes-finite-numbers-and-extensions",
    ),
]


@pytest.mark.parametrize("raw, expected", VALID_STORED_JSON)
@pytest.mark.parametrize("read_only", [False, True])
def test_valid_stored_json_has_complete_detached_projections(tmp_path, raw, expected, read_only):
    path = tmp_path / "valid-readback.sqlite"
    with TurnStore(path) as store:
        store.create_session("chat")
        store.append_user_message("chat", '{"duplicate":1,"duplicate":2}')
        store.begin_turn("chat", "turn", {})
        store.record_attempt("turn", "effect", tool_call())
        store.record_observation("turn", "effect", {})
        store.publish_turn("turn", {"canonical": "original"})
        store.begin_turn("chat", "pending", {})
        store.record_attempt("pending", "unknown", tool_call("unknown-call"))
        store.begin_turn("chat", "no-effects", {})
    # Hand-authored whitespace and escapes need not match the write spelling.
    with closing(sqlite3.connect(path)) as connection:
        connection.execute("UPDATE events SET payload_json = ?", (raw,))
        connection.execute("UPDATE turns SET request_json = ?", (raw,))
        connection.execute("UPDATE turns SET response_json = ? WHERE response_json IS NOT NULL", (raw,))
        connection.execute("UPDATE effects SET tool_call_json = ?", (raw,))
        connection.execute("UPDATE effects SET result_json = ? WHERE result_json IS NOT NULL", (raw,))
        connection.commit()
    before = exact_database_snapshot(path)
    recovery = [
        {
            "turn_id": "turn", "session_id": "chat", "status": "published",
            "request": expected, "response": expected,
            "effects": [{
                "effect_id": "effect", "call_id": "call-1", "status": "observed",
                "tool_call": expected, "result": expected,
            }],
        },
        {
            "turn_id": "pending", "session_id": "chat", "status": "needs_reconciliation",
            "request": expected, "response": None,
            "effects": [{
                "effect_id": "unknown", "call_id": "unknown-call", "status": "unknown",
                "tool_call": expected, "result": None,
            }],
        },
        {
            "turn_id": "no-effects", "session_id": "chat", "status": "proposed",
            "request": expected, "response": None, "effects": [],
        },
    ]
    events = [
        {"id": 1, "turn_id": "turn", "effect_id": None, "type": "proposal", "data": expected},
        {"id": 2, "turn_id": "turn", "effect_id": "effect", "type": "attempt", "data": expected},
        {"id": 3, "turn_id": "turn", "effect_id": "effect", "type": "observation", "data": expected},
        {"id": 4, "turn_id": "turn", "effect_id": None, "type": "published", "data": expected},
        {"id": 5, "turn_id": "pending", "effect_id": None, "type": "proposal", "data": expected},
        {"id": 6, "turn_id": "pending", "effect_id": "unknown", "type": "attempt", "data": expected},
        {"id": 7, "turn_id": "no-effects", "effect_id": None, "type": "proposal", "data": expected},
    ]
    for _ in range(2):
        with TurnStore(path, read_only=read_only) as reader:
            detached = reader.recover()
            assert detached == recovery
            if "numbers" in expected:
                numbers = detached[0]["request"]["numbers"]
                assert [type(number) for number in numbers] == [int, int, float, float, float, float, float]
                assert math.copysign(1, numbers[5]) == -1
            detached[0]["request"]["changed"] = True
            assert detached[0]["response"] == expected
            detached[0]["effects"][0]["result"]["changed"] = True
            assert detached[0]["effects"][0]["tool_call"] == expected
            assert reader.recover("chat") == recovery
            detached_events = reader.events("chat")
            assert detached_events == events
            detached_events[0]["data"]["changed"] = True
            assert detached_events[1]["data"] == expected
            assert reader.events("chat") == events
            assert reader.messages("chat") == [
                {"id": 1, "role": "user", "content": '{"duplicate":1,"duplicate":2}'},
                {"id": 2, "role": "assistant", "content": '{"canonical":"original"}'},
            ]
        assert exact_database_snapshot(path) == before


def exercise_stored_decoder_exhaustion(path, kind, column, read_only):
    """Run only in an isolated child, leaving runtime recursion settings intact."""
    limit = sys.getrecursionlimit()
    # These are hand-authored documents, not encoder-generated structures.
    # CPython 3.13 has a separate C decoder recursion budget; 2 * the Python
    # limit does not exhaust it on Windows. Reproduction below is mandatory.
    depth = max(4000, limit * 4)
    prefix, suffix = ("[", "]") if kind == "array" else ('{"child":', "}")
    raw = ('{"fake-private-member":' + prefix * depth
           + '"fake-private-body"' + suffix * depth + "}")
    with pytest.raises(RecursionError):
        json.loads(raw)
    assert sys.getrecursionlimit() == limit
    seed_stored_json_history(path)
    replace_stored_json(path, column, raw)
    before = exact_database_snapshot(path)
    for _ in range(2):
        with TurnStore(path, read_only=read_only) as reader:
            if column == "payload_json":
                error = assert_private_decode_failure(lambda: reader.events("chat"))
            else:
                error = assert_private_decode_failure(lambda: reader.recover("chat"))
                assert exact_database_snapshot(path) == before
                assert_private_decode_failure(reader.recover)
            assert isinstance(error.__context__, RecursionError)
            assert not reader._connection.in_transaction
            assert exact_database_snapshot(path) == before
        assert exact_database_snapshot(path) == before
    assert sys.getrecursionlimit() == limit
    # A document below the unchanged decoder limit must remain admissible;
    # structural checks cannot introduce an unrelated lower depth ceiling.
    admitted = ('{"fake-private-member":' + prefix * (limit // 2)
                + '"fake-private-body"' + suffix * (limit // 2) + "}")
    expected = json.loads(admitted)
    replace_stored_json(path, column, admitted)
    before = exact_database_snapshot(path)
    with TurnStore(path, read_only=read_only) as reader:
        if column == "payload_json":
            actual = reader.events("chat")[-2]["data"]
        else:
            turn = reader.recover("chat")[-1]
            actual = {
                "request_json": turn["request"], "response_json": turn["response"],
                "tool_call_json": turn["effects"][-1]["tool_call"], "result_json": turn["effects"][-1]["result"],
            }[column]
        assert actual == expected
    assert exact_database_snapshot(path) == before
    assert sys.getrecursionlimit() == limit


@pytest.mark.parametrize("read_only", [False, True])
def test_event_decode_failure_closes_cursor_and_preserves_sqlite_errors(tmp_path, read_only):
    path = tmp_path / "event-failure.sqlite"
    seed_stored_json_history(path)
    replace_stored_json(path, "payload_json", '{"fake-private-member":NaN}')
    before = exact_database_snapshot(path)
    with TurnStore(path, read_only=read_only) as reader:
        assert_private_decode_failure(lambda: reader.events("chat"))
        assert exact_database_snapshot(path) == before
        with TurnStore(path, read_only=True):
            assert exact_database_snapshot(path) == before
        # An unclosed event cursor in rollback-journal mode blocks this commit.
        with closing(sqlite3.connect(path, timeout=0)) as writer:
            writer.execute("INSERT INTO sessions VALUES ('independent-writer')")
            writer.commit()
        before_query_failure = exact_database_snapshot(path)
        reader._connection.set_authorizer(lambda action, table, *_: (
            sqlite3.SQLITE_DENY if action == sqlite3.SQLITE_READ and table == "events" else sqlite3.SQLITE_OK
        ))
        try:
            with pytest.raises(sqlite3.DatabaseError):
                reader.events("chat")
        finally:
            reader._connection.set_authorizer(None)
        assert exact_database_snapshot(path) == before_query_failure
    with TurnStore(path, read_only=True):
        assert exact_database_snapshot(path) == before_query_failure


@pytest.mark.parametrize("kind", ["array", "object"])
@pytest.mark.parametrize("column", STORED_JSON_COLUMNS)
@pytest.mark.parametrize("read_only", [False, True])
def test_stored_decoder_exhaustion_is_private_and_preserves_database(
    tmp_path, capsys, caplog, kind, column, read_only
):
    script = """
import logging, pathlib, runpy, sys
logging.basicConfig(level=logging.DEBUG)
namespace = runpy.run_path(sys.argv[1])
namespace["exercise_stored_decoder_exhaustion"](
    pathlib.Path(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5] == "True",
)
print("decoder exhaustion reproduced; stored read rejected; database unchanged")
"""
    completed = subprocess.run(
        [sys.executable, "-c", script, __file__, str(tmp_path / "deep.sqlite"), kind, column, str(read_only)],
        capture_output=True, text=True, check=False, timeout=30,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")},
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert completed.stdout == "decoder exhaustion reproduced; stored read rejected; database unchanged\n"
    assert completed.stderr == ""
    captured = capsys.readouterr()
    for marker in PRIVATE_MARKERS:
        assert marker not in completed.stdout + completed.stderr + captured.out + captured.err + caplog.text


STORED_TEXT_CELLS = [
    (table, column)
    for table, columns in (
        ("messages", ("role", "content")),
        ("events", ("turn_id", "effect_id", "kind", "payload_json")),
        ("turns", ("turn_id", "session_id", "request_json", "response_json")),
        ("effects", ("effect_id", "call_id", "tool_call_json", "result_json")),
    )
    for column in columns
]
INVALID_UTF8 = [
    pytest.param(raw, id=name)
    for name, raw in (
        ("leading-byte", b"\xff"),
        ("continuation-byte", b"\x80"),
        ("incomplete-sequence", b"\xf0\x9f\xa7"),
        ("high-surrogate", b"\xed\xa0\x80"),
        ("low-surrogate", b"\xed\xbf\xbf"),
    )
]
TEXT_PRIVATE_MARKERS = (*PRIVATE_MARKERS, "fake-private-cell")


def raw_database_snapshot(path):
    """Independent raw byte/type/schema oracle, including sequences and FKs."""
    with closing(sqlite3.connect(path)) as connection:
        connection.text_factory = bytes
        schema = connection.execute("SELECT * FROM sqlite_schema ORDER BY type, name").fetchall()
        rows = {}
        for (table,) in connection.execute("SELECT name FROM sqlite_schema WHERE type = 'table' ORDER BY name"):
            table = table.decode("ascii")
            columns = [row[1].decode("ascii") for row in connection.execute(f'PRAGMA table_info("{table}")')]
            projection = ", ".join(
                f'"{column}", CAST("{column}" AS BLOB), typeof("{column}")' for column in columns
            )
            rows[table] = connection.execute(f'SELECT {projection} FROM "{table}" ORDER BY rowid').fetchall()
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
    return path.read_bytes(), schema, rows


def corrupt_stored_text(path, table, column, raw, storage):
    """Corrupt a cell, matching referenced identities with deferred FK checks."""
    expression = "CAST(? AS TEXT)" if storage == "text" else "?"
    with closing(sqlite3.connect(path)) as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        assert connection.execute("PRAGMA foreign_keys").fetchone() == (1,)
        # Only role/kind corruption needs to bypass their closed write CHECKs.
        # FK enforcement remains enabled, including at the eventual commit.
        if column in ("role", "kind"):
            connection.execute("PRAGMA ignore_check_constraints = ON")
        connection.execute("BEGIN")
        connection.execute("PRAGMA defer_foreign_keys = ON")
        if column == "turn_id":
            targets = [("turns", "turn_id"), ("effects", "turn_id"), ("events", "turn_id")]
            identity = "fake-private-identity"
        elif column == "effect_id":
            targets = [("effects", "effect_id"), ("events", "effect_id")]
            identity = "later-effect"
        elif column == "session_id":
            targets = [(name, "session_id") for name in ("sessions", "messages", "turns", "events")]
            identity = "chat"
        else:
            key, identity = {
                "messages": ("message_id", 2), "events": ("event_id", 7),
                "turns": ("turn_id", "fake-private-identity"), "effects": ("effect_id", "later-effect"),
            }[table]
            cursor = connection.execute(
                f"UPDATE {table} SET {column} = {expression} WHERE {key} = ?", (raw, identity),
            )
            assert cursor.rowcount == 1
            targets = []
        for target_table, target_column in targets:
            cursor = connection.execute(
                f"UPDATE {target_table} SET {target_column} = {expression} WHERE {target_column} = ?",
                (raw, identity),
            )
            assert cursor.rowcount > 0
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
        connection.commit()
        # These bytes must really be SQLite TEXT (or deliberately BLOB), not a
        # Python codec fixture that never crossed the persistence boundary.
        assert connection.execute(
            f"SELECT count(*) FROM {table} WHERE typeof({column}) = ? AND CAST({column} AS BLOB) = ?",
            (storage, raw),
        ).fetchone()[0] > 0


def stored_text_operations(reader, table, column):
    if table == "messages":
        return [lambda: reader.messages("chat")]
    operations = []
    if table == "events" or column in ("turn_id", "effect_id"):
        operations.append(lambda: reader.events("chat"))
    if table != "events" or column in ("turn_id", "effect_id"):
        if column != "session_id":
            operations.append(lambda: reader.recover("chat"))
        operations.append(reader.recover)
    return operations


def assert_private_text_failure(operation):
    with pytest.raises(ValueError) as caught:
        operation()
    error = caught.value
    assert type(error) is ValueError
    assert str(error) == "invalid stored turn text"
    assert repr(error) == "ValueError('invalid stored turn text')"
    assert error.__suppress_context__
    displayed = "".join(traceback.format_exception(type(error), error, error.__traceback__, chain=True))
    assert displayed.rstrip().endswith("ValueError: invalid stored turn text")
    for marker in TEXT_PRIVATE_MARKERS:
        assert marker not in str(error) + repr(error) + displayed
    return error


@pytest.mark.parametrize("table,column", STORED_TEXT_CELLS)
@pytest.mark.parametrize("invalid", INVALID_UTF8)
@pytest.mark.parametrize("read_only", [False, True])
def test_raw_stored_text_rejects_private_invalid_utf8_before_sqlite_decodes(
    tmp_path, capsys, caplog, table, column, invalid, read_only,
):
    raw = b'{"fake-private-cell":"fake-private-body","fake-private-identity":"' + invalid
    exercise_stored_text_rejection(tmp_path, table, column, raw, "text", read_only)
    captured = capsys.readouterr()
    for marker in TEXT_PRIVATE_MARKERS:
        assert marker not in captured.out + captured.err + caplog.text


@pytest.mark.parametrize("table,column", STORED_TEXT_CELLS)
@pytest.mark.parametrize("raw", [
    pytest.param(b'{"fake-private-cell":"fake-private-body"}', id="valid-utf8-and-json"),
    pytest.param(b'{"fake-private-cell":"fake-private-body\xff"}', id="invalid-utf8"),
])
@pytest.mark.parametrize("read_only", [False, True])
def test_blob_cells_are_rejected_even_when_bytes_are_valid_json(
    tmp_path, capsys, caplog, table, column, raw, read_only,
):
    exercise_stored_text_rejection(tmp_path, table, column, raw, "blob", read_only)
    captured = capsys.readouterr()
    for marker in TEXT_PRIVATE_MARKERS:
        assert marker not in captured.out + captured.err + caplog.text


def exercise_stored_text_rejection(tmp_path, table, column, raw, storage, read_only):
    path = tmp_path / "raw-text.sqlite"
    seed_stored_json_history(path)
    corrupt_stored_text(path, table, column, raw, storage)
    before = raw_database_snapshot(path)
    for _ in range(2):
        with TurnStore(path, read_only=read_only) as reader:
            assert reader.messages("clean") == []
            assert reader.events("clean") == [{
                "id": 1, "turn_id": "safe-turn", "effect_id": None, "type": "proposal", "data": {},
            }]
            assert reader.recover("clean") == [{
                "turn_id": "safe-turn", "session_id": "clean", "status": "proposed",
                "request": {}, "response": None, "effects": [],
            }]
            for operation in stored_text_operations(reader, table, column):
                assert_private_text_failure(operation)
                assert not reader._connection.in_transaction
                assert reader._connection.total_changes == 0
                assert raw_database_snapshot(path) == before
            assert reader.messages("missing") == reader.events("missing") == reader.recover("missing") == []
        assert raw_database_snapshot(path) == before
    # A retained cursor or owned snapshot would prevent this independent commit
    # in the default rollback journal mode. No repair is needed for progress.
    with closing(sqlite3.connect(path, timeout=0)) as writer:
        writer.execute("PRAGMA foreign_keys = ON")
        writer.execute("INSERT INTO sessions VALUES ('after-rejection')")
        writer.commit()


def test_raw_request_fixtures_distinguish_original_sqlite_and_blob_json_boundaries(tmp_path):
    path = tmp_path / "pinned-boundaries.sqlite"
    seed_stored_json_history(path)
    raw = b'{"fake-private-cell":"fake-private-body\xff"}'
    corrupt_stored_text(path, "turns", "request_json", raw, "text")
    before = raw_database_snapshot(path)
    # This is the old read boundary, independently exercised against SQLite.
    with closing(sqlite3.connect(path)) as connection:
        with pytest.raises(sqlite3.OperationalError, match="decode to UTF-8"):
            connection.execute("SELECT request_json FROM turns ORDER BY rowid").fetchall()
    with TurnStore(path, read_only=True) as reader:
        assert_private_text_failure(reader.recover)
    assert raw_database_snapshot(path) == before

    raw = b'{"fake-private-cell":"fake-private-body"}'
    corrupt_stored_text(path, "turns", "request_json", raw, "blob")
    before = raw_database_snapshot(path)
    with closing(sqlite3.connect(path)) as connection:
        stored = connection.execute("SELECT request_json FROM turns ORDER BY rowid DESC LIMIT 1").fetchone()[0]
    assert type(stored) is bytes
    assert json.loads(stored) == {"fake-private-cell": "fake-private-body"}
    with TurnStore(path, read_only=True) as reader:
        assert_private_text_failure(reader.recover)
    assert raw_database_snapshot(path) == before


@pytest.mark.parametrize("table,column", [
    ("messages", "content"), ("events", "payload_json"), ("turns", "request_json"), ("effects", "result_json"),
])
@pytest.mark.parametrize("read_only", [False, True])
def test_raw_text_rejection_releases_locks_with_reader_and_traceback_alive(tmp_path, table, column, read_only):
    path = tmp_path / "raw-text-cleanup.sqlite"
    seed_stored_json_history(path)
    corrupt_stored_text(path, table, column, b"fake-private-body\xff", "text")
    before = raw_database_snapshot(path)
    with TurnStore(path, read_only=read_only) as reader:
        operation = stored_text_operations(reader, table, column)[0]
        error = assert_private_text_failure(operation)
        assert error.__traceback__ is not None
        assert not reader._connection.in_transaction
        assert reader._connection.total_changes == 0
        assert raw_database_snapshot(path) == before
        # Keep the exception's cursor-owning frames alive during this commit.
        # Closing the reader or collecting its traceback cannot release locks.
        with closing(sqlite3.connect(path, timeout=0)) as writer:
            writer.execute("PRAGMA foreign_keys = ON")
            writer.execute("INSERT INTO sessions VALUES ('independent-writer')")
            writer.commit()
        assert error.__traceback__ is not None
        assert reader._connection.execute(
            "SELECT session_id FROM sessions WHERE session_id = 'independent-writer'",
        ).fetchone()[0] == "independent-writer"


@pytest.mark.parametrize("table,column", [
    ("messages", "content"), ("events", "payload_json"), ("turns", "request_json"), ("effects", "result_json"),
])
@pytest.mark.parametrize("transaction", ["BEGIN", "SAVEPOINT plaino_recovery"])
@pytest.mark.parametrize("read_only", [False, True])
def test_raw_text_rejection_leaves_caller_snapshot_and_savepoint_unchanged(
    tmp_path, table, column, transaction, read_only,
):
    path = tmp_path / "caller-raw-text.sqlite"
    seed_stored_json_history(path)
    corrupt_stored_text(path, table, column, b"fake-private-body\xed\xa0\x80", "text")
    before = raw_database_snapshot(path)
    with TurnStore(path, read_only=read_only) as reader:
        connection = reader._connection
        connection.execute(transaction)
        if not read_only:
            connection.execute("INSERT INTO sessions VALUES ('caller-pending')")
        changes = connection.total_changes
        statements = []
        connection.set_trace_callback(statements.append)
        try:
            for operation in stored_text_operations(reader, table, column):
                assert_private_text_failure(operation)
        finally:
            connection.set_trace_callback(None)
        assert connection.in_transaction
        assert connection.total_changes == changes
        assert not any(sql.split()[0] in {"BEGIN", "COMMIT", "ROLLBACK", "SAVEPOINT", "RELEASE"}
                       for sql in statements)
        if not read_only:
            assert connection.execute("SELECT session_id FROM sessions WHERE session_id = 'caller-pending'").fetchone()
        assert raw_database_snapshot(path) == before
        if transaction.startswith("SAVEPOINT"):
            connection.execute("ROLLBACK TO plaino_recovery")
            assert connection.in_transaction
            assert connection.execute("SELECT session_id FROM sessions WHERE session_id = 'caller-pending'").fetchone() is None
        # Releasing an outer write savepoint commits even after ROLLBACK TO,
        # changing SQLite's file header. Fully roll back caller-owned work so
        # the final byte oracle measures rejection rather than a caller commit.
        connection.rollback()
        assert not connection.in_transaction
    assert raw_database_snapshot(path) == before


@pytest.mark.parametrize("read_only", [False, True])
@pytest.mark.parametrize("encoding", ["UTF-8", "UTF-16le", "UTF-16be"])
def test_complete_unicode_text_reads_preserve_literals_and_original_assistant_envelope(tmp_path, read_only, encoding):
    path = tmp_path / "unicode-text.sqlite"
    with closing(sqlite3.connect(path)) as connection:
        connection.execute(f"PRAGMA encoding = '{encoding}'")
        # Encoding becomes durable with the first schema write. TurnStore owns
        # its schema; this independent marker only establishes the file format.
        connection.execute("CREATE TABLE encoding_marker (value TEXT)")
        assert connection.execute("PRAGMA encoding").fetchone() == (encoding,)
    session = "chat-\U0001f9ea-e\u0301"
    turn = "turn-\U0001f9ea-e\u0301"
    effect = "effect-\U0001f9ea-e\u0301"
    call = {"call_id": "call-\U0001f9ea-e\u0301", "name": "lookup", "arguments": r"\ud800"}
    request = {"input": "\U0001f9ea e\u0301", "literal": r"\ud800"}
    result = {"output": "\U0001f9ea e\u0301", "extension": [r"\udfff", ""]}
    response = {"output": [{"text": "\U0001f9ea e\u0301"}], "literal": r"\ud800"}
    # Independent literal oracle, including the encoder's original field order.
    assistant = '{"output":[{"text":"\U0001f9ea e\u0301"}],"literal":"\\\\ud800"}'
    with TurnStore(path) as store:
        store.create_session(session)
        store.append_user_message(session, "")
        store.append_user_message(session, 'literal \\ud800 \U0001f9ea e\u0301 {"x":1,"x":2}')
        store.begin_turn(session, turn, request)
        store.record_attempt(turn, effect, call)
        store.record_observation(turn, effect, result)
        store.publish_turn(turn, response)
        store.begin_turn(session, "pending", {})
        store.record_attempt("pending", "unknown", tool_call("unknown-call"))
    before = raw_database_snapshot(path)
    with closing(sqlite3.connect(path)) as connection:
        assert connection.execute("PRAGMA encoding").fetchone() == (encoding,)
        assert connection.execute(
            "SELECT CAST(content AS BLOB) FROM messages WHERE role = 'assistant'",
        ).fetchone() == (assistant.encode(encoding),)
    messages = [
        {"id": 1, "role": "user", "content": ""},
        {"id": 2, "role": "user", "content": 'literal \\ud800 \U0001f9ea e\u0301 {"x":1,"x":2}'},
        {"id": 3, "role": "assistant", "content": assistant},
    ]
    events = [
        {"id": 1, "turn_id": turn, "effect_id": None, "type": "proposal", "data": request},
        {"id": 2, "turn_id": turn, "effect_id": effect, "type": "attempt", "data": call},
        {"id": 3, "turn_id": turn, "effect_id": effect, "type": "observation", "data": result},
        {"id": 4, "turn_id": turn, "effect_id": None, "type": "published", "data": response},
        {"id": 5, "turn_id": "pending", "effect_id": None, "type": "proposal", "data": {}},
        {"id": 6, "turn_id": "pending", "effect_id": "unknown", "type": "attempt", "data": tool_call("unknown-call")},
    ]
    recovery = [
        {"turn_id": turn, "session_id": session, "status": "published", "request": request,
         "response": response, "effects": [{"effect_id": effect, "call_id": "call-\U0001f9ea-e\u0301",
                                             "status": "observed", "tool_call": call, "result": result}]},
        {"turn_id": "pending", "session_id": session, "status": "needs_reconciliation", "request": {},
         "response": None, "effects": [{"effect_id": "unknown", "call_id": "unknown-call", "status": "unknown",
                                        "tool_call": tool_call("unknown-call"), "result": None}]},
    ]
    for _ in range(2):
        with TurnStore(path, read_only=read_only) as reader:
            assert reader.messages(session) == messages
            assert reader.events(session) == events
            assert reader.recover(session) == reader.recover() == recovery
            detached = reader.recover()
            detached[0]["effects"][0]["result"]["extension"].clear()
            detached[0]["request"]["input"] = "changed"
            assert reader.recover() == recovery
            reader.events(session)[0]["data"].clear()
            reader.messages(session)[0]["content"] = "changed"
            assert reader.events(session) == events
            assert reader.messages(session) == messages
            if not read_only:
                with pytest.raises(ValueError, match="unobserved effect"):
                    reader.publish_turn("pending", {})
        assert raw_database_snapshot(path) == before


@pytest.mark.parametrize("encoding", ["UTF-16le", "UTF-16be"])
@pytest.mark.parametrize("read_only", [False, True])
def test_utf16_raw_admission_rejects_blobs_privately(tmp_path, capsys, caplog, encoding, read_only):
    # Representative owners cover literal text, event JSON and recovery JSON.
    for table, column in (("messages", "content"), ("events", "payload_json"), ("turns", "request_json")):
        path = tmp_path / f"{table}.sqlite"
        with closing(sqlite3.connect(path)) as connection:
            connection.execute(f"PRAGMA encoding = '{encoding}'")
            connection.execute("CREATE TABLE encoding_marker (value TEXT)")
        seed_stored_json_history(path)
        # BLOBs remain invalid even with bytes in the file's own encoding or
        # UTF-8 (which the JSON decoder would otherwise accept directly).
        for raw, storage in (
            ('{"fake-private-cell":"fake-private-body"}'.encode(encoding), "blob"),
            (b'{"fake-private-cell":"fake-private-body"}', "blob"),
        ):
            corrupt_stored_text(path, table, column, raw, storage)
            before = raw_database_snapshot(path)
            for _ in range(2):
                with TurnStore(path, read_only=read_only) as reader:
                    assert reader.recover("clean") == [{
                        "turn_id": "safe-turn", "session_id": "clean", "status": "proposed",
                        "request": {}, "response": None, "effects": [],
                    }]
                    for operation in stored_text_operations(reader, table, column):
                        error = assert_private_text_failure(operation)
                        assert not reader._connection.in_transaction
                        assert reader._connection.total_changes == 0
                        assert raw_database_snapshot(path) == before
                    with closing(sqlite3.connect(path, timeout=0)) as writer:
                        writer.execute("BEGIN IMMEDIATE")
                        writer.commit()
                    assert error.__traceback__ is not None
                assert raw_database_snapshot(path) == before
    captured = capsys.readouterr()
    for marker in TEXT_PRIVATE_MARKERS:
        assert marker not in captured.out + captured.err + caplog.text


@pytest.mark.parametrize("table,column", [("turns", "turn_id"), ("effects", "effect_id")])
@pytest.mark.parametrize("read_only", [False, True])
def test_nullable_sqlite_primary_keys_are_not_optional_evidence_identities(tmp_path, table, column, read_only):
    path = tmp_path / "null-identity.sqlite"
    with TurnStore(path) as store:
        store.create_session("chat")
        store.begin_turn("chat", "turn", {})
        if table == "effects":
            store.record_attempt("turn", "effect", tool_call())
    with closing(sqlite3.connect(path)) as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        # Remove the optional event reference; the required parent identity must
        # still reject NULL even though SQLite's TEXT PRIMARY KEY permits it.
        connection.execute(f"UPDATE events SET {column} = NULL")
        connection.execute(f"UPDATE {table} SET {column} = NULL")
        connection.commit()
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
    before = raw_database_snapshot(path)
    with TurnStore(path, read_only=read_only) as reader:
        events = [{"id": 1, "turn_id": None if table == "turns" else "turn",
                   "effect_id": None, "type": "proposal", "data": {}}]
        if table == "effects":
            events.append({"id": 2, "turn_id": "turn", "effect_id": None, "type": "attempt", "data": tool_call()})
        assert reader.events("chat") == events
        assert_private_text_failure(reader.recover)
        assert not reader._connection.in_transaction
    assert raw_database_snapshot(path) == before


@pytest.mark.parametrize("method,table", [("messages", "messages"), ("events", "events"), ("recover", "turns")])
@pytest.mark.parametrize("read_only", [False, True])
def test_raw_text_admission_does_not_reclassify_query_or_lock_errors(tmp_path, method, table, read_only):
    path = tmp_path / "sqlite-failure.sqlite"
    seed_stored_json_history(path)
    with TurnStore(path, read_only=read_only) as reader:
        reader._connection.execute("PRAGMA busy_timeout = 0")
        with closing(sqlite3.connect(path, timeout=0, isolation_level=None)) as locker:
            locker.execute("BEGIN EXCLUSIVE")
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                getattr(reader, method)("chat")
            locker.rollback()
        assert not reader._connection.in_transaction
        # Read-only opening validated this schema, so mutate it independently
        # after opening to exercise the public query's real error boundary.
        with closing(sqlite3.connect(path)) as writer:
            writer.execute(f"ALTER TABLE {table} RENAME TO unavailable")
            writer.commit()
        before = raw_database_snapshot(path)
        with pytest.raises(sqlite3.OperationalError, match="no such table"):
            getattr(reader, method)("chat")
        assert not reader._connection.in_transaction
        assert raw_database_snapshot(path) == before
