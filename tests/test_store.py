import json
import os
import sqlite3
import subprocess
import sys
import threading
from contextlib import closing

import pytest

from plaino.store import TurnStore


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
    completed = subprocess.run([sys.executable, "-c", script, str(path)], check=False, env=os.environ.copy())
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
    with sqlite3.connect(path) as connection:
        schema = connection.execute("SELECT * FROM sqlite_schema ORDER BY type, name").fetchall()
        tables = [row[0] for row in connection.execute(
            "SELECT name FROM sqlite_schema WHERE type = 'table' ORDER BY name"
        )]
        rows = {table: connection.execute(f'SELECT * FROM "{table}" ORDER BY rowid').fetchall()
                for table in tables}
        return schema, rows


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
        with sqlite3.connect(path) as check:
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
        before = database_snapshot(path)
        error = sqlite3.DatabaseError if failure.endswith("query") else json.JSONDecodeError
        try:
            with pytest.raises(error):
                reader.recover()
        finally:
            reader._connection.set_authorizer(None)
        assert not reader._connection.in_transaction
        assert database_snapshot(path) == before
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
    before = database_snapshot(path)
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
                error = json.JSONDecodeError if outcome == "decode-failure" else sqlite3.DatabaseError
                with pytest.raises(error):
                    reader.recover()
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
        assert database_snapshot(path) == before
        connection.rollback()
        assert database_snapshot(path) == before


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
        with sqlite3.connect(path) as connection:
            if kind == "unrelated":
                connection.execute("CREATE TABLE private_data (payload TEXT)")
                connection.execute("INSERT INTO private_data VALUES ('fake-private-text')")
    else:
        with TurnStore(path):
            pass
        with sqlite3.connect(path) as connection:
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
