"""Interrupt actual SQLite commits and reopen with a separate reader."""

from contextlib import closing
import json
import os
import sqlite3
import subprocess
import sys

import pytest

from plaino.reconciliation_progress import inspect_reconciliation_progress
from plaino.responses import ResponsesClient
from plaino.store import TurnStore
from plaino.streaming_store import DurableStreamingTurnError, DurableStreamingTurnRunner
from test_cli import installed_cli, saved_state_snapshot, sse_reply, sse_wire, stream_events
from test_responses import json_reply, provider
from test_session import prepared_drafts
from test_streaming_store import fail_write, remove_write_failure


WINDOW = {"limit": 1, "max_effects": 4, "max_bytes": 100_000}


def partial_stream():
    partial = stream_events("Part")[:-1]
    partial[0]["response"]["id"] = "resp-7"
    return partial


def interrupt(path, kind):
    fail_write(path, "NEW.kind = 'observation' AND EXISTS (SELECT 1 FROM effects "
               "WHERE effect_id = NEW.effect_id AND json_extract(tool_call_json, '$.type') "
               f"= '{kind}')")


def effects(path, turn_id):
    with closing(sqlite3.connect(path)) as database:
        return database.execute("SELECT effect_id, tool_call_json, result_json FROM effects "
                                "WHERE turn_id = ? ORDER BY rowid", (turn_id,)).fetchall()


def decision(turn_id, ids, readback_id):
    return {
        "session_id": "chat", "turn_id": turn_id, "effect_ids": ids,
        "provider": {"response_id": "resp-7", "status": "cancelled", "readback_id": readback_id},
        "publication": {"status": "not_published"},
        "authority": {"actor": "operator", "decision": "allow_new_turn"},
    }


@pytest.fixture(scope="module")
def dropped(tmp_path_factory):
    path = tmp_path_factory.mktemp("drop") / "original.sqlite"
    with provider(sse_reply(sse_wire(partial_stream()))) as (base, requests), TurnStore(path) as store:
        store.create_session("chat")
        store.begin_turn("chat", "earlier", {})
        runner = DurableStreamingTurnRunner(ResponsesClient(base + "/v1", timeout=3), store)
        with pytest.raises(DurableStreamingTurnError, match="stream_unknown") as stopped:
            runner.run("chat", "Question", model="fixture-model")
        assert len(requests) == 1
    return path.read_bytes(), stopped.value.turn_id


def interrupted(tmp_path, dropped, fault):
    original, turn_id = dropped
    path = tmp_path / "interrupted.sqlite"
    path.write_bytes(original)
    model, publication, diagnostic = effects(path, turn_id)
    assert diagnostic[2] is not None
    ids = [model[0], publication[0]]
    interrupt(path, fault)
    with TurnStore(path) as store:
        runner = DurableStreamingTurnRunner(ResponsesClient("http://127.0.0.1:1/v1", timeout=1), store)
        with pytest.raises(sqlite3.IntegrityError, match="injected disk write failure"):
            runner.reconcile("chat", turn_id, decision(turn_id, ids, "check-7"))
    marker = effects(path, turn_id)[-1][0]
    return path, dict(session_id="chat", turn_id=turn_id, marker_effect_id=marker,
                      after_id=1, upper_id=2, **WINDOW), (*ids, marker)


@pytest.mark.parametrize("fault, count", [("model_request", 0), ("stream_publication", 1),
                                          ("stream_reconciliation", 2)])
def test_saved_prefix(tmp_path, dropped, fault, count):
    path, options, ids = interrupted(tmp_path, dropped, fault)
    before = saved_state_snapshot(path)
    with TurnStore(path, read_only=True) as store:
        facts = inspect_reconciliation_progress(store, **options)
        for change in ({"max_effects": 3}, {"max_bytes": 1}, {"after_id": 0}, {"upper_id": 1},
                       {"session_id": "other"}, {"turn_id": "earlier"}, {"marker_effect_id": ids[0]}):
            with pytest.raises(ValueError):
                inspect_reconciliation_progress(store, **{**options, **change})
    assert (facts.model_effect_id, facts.publication_effect_id, facts.marker_effect_id) == ids
    assert facts.response_id == "resp-7"
    assert facts.observed_effect_ids == ids[:count]
    assert facts.remaining_unknown_effect_ids == ids[count:]
    expected = ("check-7", "operator", "cancelled") if count else (None, None, None)
    assert (facts.readback_id, facts.actor, facts.terminal_disposition) == expected
    assert "Part" not in repr(facts) and "allow_new_turn" not in repr(facts)
    assert saved_state_snapshot(path) == before
    with TurnStore(path) as writable, pytest.raises(ValueError, match="read-only"):
        inspect_reconciliation_progress(writable, **options)


def test_one_complete_turn_in_a_larger_window(tmp_path, dropped):
    path, options, ids = interrupted(tmp_path, dropped, "stream_reconciliation")
    with TurnStore(path) as store:
        store.begin_turn("chat", "later", {})
    with TurnStore(path, read_only=True) as store:
        facts = inspect_reconciliation_progress(store, **{**options, "upper_id": None})
        assert facts.remaining_unknown_effect_ids == ids[-1:]
    with closing(sqlite3.connect(path)) as database, database:
        database.execute("UPDATE effects SET rowid=10 WHERE effect_id=?", (ids[1],))
    with TurnStore(path, read_only=True) as store, pytest.raises(ValueError):
        inspect_reconciliation_progress(store, **options)


def test_rejects_model_stream_integer_substitution(tmp_path, dropped):
    path, options, _ = interrupted(tmp_path, dropped, "stream_reconciliation")
    with closing(sqlite3.connect(path)) as database, database:
        database.execute("UPDATE effects SET tool_call_json=json_set(tool_call_json, "
                         "'$.arguments.stream', 1) WHERE json_extract(tool_call_json, "
                         "'$.type')='model_request'")
    with TurnStore(path, read_only=True) as store, pytest.raises(ValueError):
        inspect_reconciliation_progress(store, **options)


def test_accepts_governed_text_part_input(tmp_path):
    journal = tmp_path / "governed.sqlite"
    prepared, authority = prepared_drafts(session="chat")
    with provider(sse_reply(sse_wire(partial_stream()))) as (base, requests), TurnStore(journal) as store:
        store.create_session("chat")
        store.begin_turn("chat", "earlier", {})
        runner = DurableStreamingTurnRunner(ResponsesClient(base + "/v1", timeout=3), store)
        with pytest.raises(DurableStreamingTurnError, match="stream_unknown") as stopped:
            runner.run("chat", "Where do drafts go?", model="example-model",
                       prepared_context=prepared, authority=authority)
    request = json.loads(requests[0]["body"])
    assert request["input"][-1]["content"] == [{"type": "input_text", "text": "Where do drafts go?"}]
    assert request["instructions"] == "Keep drafts private."
    path, options, _ = interrupted(tmp_path, (journal.read_bytes(), stopped.value.turn_id),
                                   "stream_reconciliation")
    with TurnStore(path, read_only=True) as store:
        facts = inspect_reconciliation_progress(store, **options)
    assert facts.response_id == "resp-7"
    assert facts.readback_id == "check-7"


@pytest.mark.parametrize("location, content", [
    ("content", [{"type": "function_call_output", "call_id": "previous", "output": "test"}]),
    ("content", [{"type": "input_text", "text": 7}]),
    ("instructions", 7),
])
def test_rejects_unsupported_cli_request(tmp_path, dropped, location, content):
    path, options, _ = interrupted(tmp_path, dropped, "stream_reconciliation")
    member = "instructions" if location == "instructions" else "input[0].content"
    with closing(sqlite3.connect(path)) as database, database:
        database.execute("UPDATE turns SET request_json=json_set(request_json, ?, json(?)) WHERE turn_id=?",
                         ("$.request." + member, json.dumps(content), options["turn_id"]))
        database.execute("UPDATE effects SET tool_call_json=json_set(tool_call_json, ?, json(?)) "
                         "WHERE turn_id=? AND json_extract(tool_call_json, '$.type')='model_request'",
                         ("$.arguments." + member, json.dumps(content), options["turn_id"]))
        proposal, = database.execute("SELECT request_json FROM turns WHERE turn_id=?",
                                     (options["turn_id"],)).fetchone()
    attempted = json.loads(effects(path, options["turn_id"])[0][1])["arguments"]
    assert attempted == json.loads(proposal)["request"]
    saved = attempted["instructions"] if location == "instructions" else attempted["input"][0]["content"]
    assert saved == content
    with TurnStore(path, read_only=True) as store, pytest.raises(ValueError):
        inspect_reconciliation_progress(store, **options)


@pytest.mark.parametrize("column, index, member, value", [
    ("result_json", 0, None, None),
    ("result_json", 0, "$.evidence.effect_ids[1]", "foreign"),
    ("result_json", 0, "$.evidence.turn_id", "foreign"),
    ("result_json", 0, "$.evidence.session_id", "foreign"),
    ("result_json", 0, "$.evidence.authority.decision", "deny"),
    ("result_json", 1, "$.evidence.authority.actor", "other"),
    ("result_json", 1, "$.evidence.provider.readback_id", "other"),
    ("result_json", 1, "$.evidence.provider.status", "completed"),
    ("result_json", 0, "$.evidence.provider.response_id", "foreign"),
    ("result_json", 0, "$.evidence.publication.status", "published"),
    ("tool_call_json", 1, "$.arguments.model_effect_id", "foreign"),
    ("tool_call_json", 2, "$.arguments.observation.terminal_status", "incomplete"),
    ("tool_call_json", 2, "$.arguments.observation.raw_evidence[1].response_id", "foreign"),
    ("tool_call_json", 2, "$.arguments.observation.output_events[0].response_id", "foreign"),
    ("tool_call_json", 3, "$.call_id", "foreign"),
])
def test_rejects_hole_or_conflict(tmp_path, dropped, column, index, member, value):
    path, options, _ = interrupted(tmp_path, dropped, "stream_reconciliation")
    effect_id = effects(path, options["turn_id"])[index][0]
    with closing(sqlite3.connect(path)) as database, database:
        if member is None:
            database.execute("UPDATE effects SET result_json=NULL WHERE effect_id=?", (effect_id,))
        else:
            database.execute(f"UPDATE effects SET {column}=json_set({column}, ?, ?) WHERE effect_id=?",
                             (member, value, effect_id))
    with TurnStore(path, read_only=True) as store, pytest.raises(ValueError) as rejected:
        inspect_reconciliation_progress(store, **options)
    assert "Part" not in str(rejected.value) and "foreign" not in str(rejected.value)


@pytest.mark.parametrize("field, value", [
    ("[0].event.raw", '{"type":"response.created","response":{"id":"resp-other","status":"in_progress"}}'),
    ("[1].response_status", "completed"),
    ("[1].event.complete", True),
])
def test_rejects_conflicting_output(tmp_path, dropped, field, value):
    path, options, _ = interrupted(tmp_path, dropped, "stream_reconciliation")
    with closing(sqlite3.connect(path)) as database, database:
        database.execute("UPDATE effects SET tool_call_json=json_set(tool_call_json, ?, json(?)) "
                         "WHERE json_extract(tool_call_json, '$.type')='stream_evidence'",
                         ("$.arguments.observation.output_events" + field, json.dumps(value)))
    with TurnStore(path, read_only=True) as store, pytest.raises(ValueError) as rejected:
        inspect_reconciliation_progress(store, **options)
    assert "resp-other" not in str(rejected.value) and "Part" not in str(rejected.value)


READBACK = """
import json
from plaino.responses import ResponsesClient
client = ResponsesClient(sys.argv[1], timeout=3)
print(json.dumps(client.retrieve(sys.argv[2])))
"""

INSPECT = """
from plaino.reconciliation_progress import inspect_reconciliation_progress
from plaino.store import TurnStore
path, turn_id, model, publication, marker = sys.argv[1:]
with TurnStore(path, read_only=True) as store:
    facts = inspect_reconciliation_progress(store, session_id="chat", turn_id=turn_id,
        marker_effect_id=marker, limit=1, max_effects=4, max_bytes=100_000)
assert facts.observed_effect_ids == (model, publication)
assert facts.remaining_unknown_effect_ids == (marker,)
assert (facts.actor, facts.terminal_disposition, facts.response_id) == ("operator", "cancelled", "resp-7")
print(f"pending=marker readback={facts.readback_id}")
"""


def test_installed_reopen_interrupted_decision(installed_cli, tmp_path):
    destination, target = installed_cli
    state, receipt = tmp_path / "resume.sqlite", tmp_path / "decision.json"
    partial = partial_stream()
    streams = iter((partial, stream_events("Ready again")))
    terminal = {"id": "resp-7", "status": "cancelled", "output": []}

    def respond(handler):
        if handler.command == "GET":
            json_reply(terminal)(handler)
        else:
            sse_reply(sse_wire(next(streams)))(handler)

    def installed(script, *args):
        bootstrap = f"import runpy, sys; sys.path.insert(0, {str(target)!r})\n"
        return subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-W", "error", "-c", bootstrap + script, *args],
            cwd=destination, env={**os.environ, "CHAT_KEY": "loopback-test-key"},
            input=b"", capture_output=True, timeout=15, check=False,
        )

    def cli(*args):
        return installed("runpy.run_module('plaino.cli', run_name='__main__')", "--state", state, *args)

    with provider(respond) as (base, requests):
        chat = ["--model", "fixture-model", "--base-url", base + "/v1", "--api-key-env", "CHAT_KEY",
                "--durable-stream"]
        stopped = cli(*chat, "Question")
        assert (stopped.returncode, stopped.stdout) == (1, b"Part"), stopped.stderr
        assert b"displayed text is partial" in stopped.stderr
        with closing(sqlite3.connect(state)) as database:
            (turn_id,), = database.execute("SELECT turn_id FROM turns").fetchall()
        model, publication, diagnostic = effects(state, turn_id)
        assert model[2] is publication[2] is None
        observation = json.loads(diagnostic[1])["arguments"]["observation"]
        assert observation["raw_evidence"] == partial
        assert json.loads(diagnostic[2]) == {"type": "stream_evidence_recorded"}
        lookup = installed(READBACK, base + "/v1", observation["response_id"])
        assert lookup.returncode == 0 and not lookup.stderr, lookup.stderr
        assert json.loads(lookup.stdout) == terminal
        ids = [model[0], publication[0]]
        first = decision(turn_id, ids, "check-7")
        receipt.write_text(json.dumps(first), encoding="utf-8")
        reconcile = ["--reconcile-turn", turn_id, "--reconciliation", receipt]
        interrupt(state, "stream_reconciliation")
        failed = cli(*reconcile)
        assert failed.returncode == 1 and b"not fully recorded" in failed.stderr
        before = saved_state_snapshot(state)
        rows = effects(state, turn_id)
        assert len(rows) == 4 and rows[2] == diagnostic
        assert [json.loads(row[2]) for row in rows[:2]] == [
            {"schema": "plaino.streaming.reconciliation/1", "evidence": first}] * 2
        marker, call, result = rows[-1]
        assert json.loads(call)["type"] == "stream_reconciliation" and result is None
        reopened = installed(INSPECT, state, turn_id, *ids, marker)
        assert reopened.returncode == 0 and not reopened.stderr, reopened.stderr
        assert reopened.stdout.splitlines() == [b"pending=marker readback=check-7"]
        print(reopened.stdout.decode().strip())
        status = cli("--state-status", "--durable-stream")
        assert status.returncode == 0 and not status.stderr, status.stderr
        turn, = json.loads(status.stdout)["turns"]
        assert turn["turn_id"] == turn_id and turn["status"] == "needs_reconciliation"
        pending = [item["effect_id"] for item in turn["effects"] if item["status"] == "unknown"]
        assert pending == [marker]
        blocked = cli(*chat, "Must not send")
        assert (blocked.returncode, blocked.stdout) == (1, b"") and b"no work sent" in blocked.stderr
        assert saved_state_snapshot(state) == before
        assert [entry["method"] for entry in requests] == ["POST", "GET"]

        remove_write_failure(state)
        stale = cli(*reconcile)
        assert stale.returncode == 1 and b"reconciliation rejected" in stale.stderr
        assert saved_state_snapshot(state)[1] == before[1]
        second = decision(turn_id, pending, "check-7")
        second["authority"]["actor"] = "returning-operator"
        receipt.write_text(json.dumps(second), encoding="utf-8")
        settled = cli(*reconcile)
        assert settled.returncode == 0 and not settled.stderr, settled.stderr
        assert json.loads(settled.stdout)["turns"][0]["status"] == "reconciled"
        final = effects(state, turn_id)
        assert len(final) == 5 and final[:3] == rows[:3] and final[3][:2] == rows[3][:2]
        for _, call, result in final[3:]:
            assert json.loads(call)["type"] == "stream_reconciliation"
            assert json.loads(result) == {"schema": "plaino.streaming.reconciliation/1", "evidence": second}
        with TurnStore(state, read_only=True) as store, pytest.raises(ValueError):
            inspect_reconciliation_progress(
                store, session_id="chat", turn_id=turn_id, marker_effect_id=marker,
                limit=1, max_effects=5, max_bytes=100_000,
            )
        assert not saved_state_snapshot(state)[1]["messages"]
        assert len(requests) == 2
        fresh = cli(*chat, "New question")
        assert fresh.returncode == 0 and not fresh.stderr, fresh.stderr
        assert fresh.stdout.splitlines() == [b"Ready again"]
        print(fresh.stdout.decode().strip())
    assert [(entry["method"], entry["path"]) for entry in requests] == [
        ("POST", "/v1/responses"), ("GET", "/v1/responses/resp-7"), ("POST", "/v1/responses")]
    assert json.loads(requests[-1]["body"])["input"] == [{"role": "user", "content": "New question"}]
    with closing(sqlite3.connect(state)) as database:
        assert database.execute("SELECT turn_id FROM turns WHERE response_json IS NULL").fetchall() == [(turn_id,)]
        published, = database.execute("SELECT turn_id FROM events WHERE kind='published'").fetchall()
        assert published[0] != turn_id
        assert database.execute("SELECT count(*) FROM effects WHERE json_extract(tool_call_json,'$.type')"
                                "='stream_reconciliation' AND result_json IS NOT NULL").fetchone() == (2,)
