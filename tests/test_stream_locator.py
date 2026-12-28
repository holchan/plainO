"""Local stream discovery and explicit readback over scripted loopback HTTP."""

from contextlib import closing
from dataclasses import asdict
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys

import pytest

from plaino.responses import ResponsesClient
from plaino.store import TurnStore
from plaino.stream_readback import locate_interrupted_streams
from plaino.streaming_store import DurableStreamingTurnError, DurableStreamingTurnRunner
from test_cli import installed_cli, saved_state_snapshot, stream_events
from test_responses import json_reply, provider, reply
from test_streaming_store import append_call, counting_tools, tool_stream, wire


WINDOW = dict(limit=10, max_effects=30, max_bytes=100_000)
PROPOSAL = {"schema": "plaino.streaming.proposal/1"}


def attempt(store, turn, *, session="chat", stream=True, proposal=PROPOSAL):
    store.begin_turn(session, turn, proposal)
    store.record_attempt(turn, turn + "-model", {
        "type": "model_request", "name": "responses.stream", "call_id": turn + "-call",
        "arguments": {"stream": stream, "input": "private prompt", "previous_response_id": "parent"},
    })


def diagnostic(store, turn, identity, *, suffix="-evidence", link=None, marker="stream_evidence_recorded"):
    effect = turn + suffix
    store.record_attempt(turn, effect, {
        "type": "stream_evidence", "name": "stream.evidence", "call_id": effect + "-call",
        "arguments": {"model_effect_id": link or turn + "-model", "observation": {
            "response_id": identity, "raw_evidence": [{"response_id": "nested", "text": "private reply"}],
        }},
    })
    if marker is not None:
        store.record_observation(turn, effect, {"type": marker})


def test_collisions_are_ordered_session_local_and_detached(tmp_path):
    with TurnStore(tmp_path / "collisions.sqlite") as store:
        store.create_session("chat")
        store.create_session("other")
        for session, turn in [("chat", "z"), ("other", "middle"), ("chat", "a")]:
            attempt(store, turn, session=session)
            diagnostic(store, turn, "Resp /1")
        page = locate_interrupted_streams(store, session_id="chat", response_id="Resp /1", **WINDOW)
        other = locate_interrupted_streams(store, session_id="other", response_id="Resp /1", **WINDOW)
        assert [item.turn_id for item in other.matches] == ["middle"]
        for identity in ("parent", "nested", "resp /1", "Resp /1 "):
            assert not locate_interrupted_streams(store, session_id="chat", response_id=identity, **WINDOW).matches
        store.record_observation("z", "z-model", {"response_id": "Resp /1"})
        refreshed = locate_interrupted_streams(store, session_id="chat", response_id="Resp /1", **WINDOW)
        assert refreshed.matches == page.matches[1:]
    assert [asdict(item) for item in page.matches] == [
        dict(session_id="chat", turn_id=turn, effect_id=turn + "-model", call_id=turn + "-call",
             evidence_effect_id=turn + "-evidence", evidence_call_id=turn + "-evidence-call",
             response_id="Resp /1") for turn in ("z", "a")]


def test_missing_identity_is_not_a_negative_result(tmp_path):
    with TurnStore(tmp_path / "missing.sqlite") as store:
        store.create_session("chat")
        store.begin_turn("chat", "only-proposed", PROPOSAL)
        attempt(store, "no-diagnostic")
        attempt(store, "no-id")
        diagnostic(store, "no-id", None)
        attempt(store, "ordinary", proposal={})
        diagnostic(store, "ordinary", "nested")
        attempt(store, "not-streamed", stream=1)
        diagnostic(store, "not-streamed", "nested")
        page = locate_interrupted_streams(store, session_id="chat", response_id="nested", **WINDOW)
        assert not page.matches and page.exhausted
        assert page.unidentifiable_effect_ids == ("no-diagnostic-model", "no-id-model")
        attempt(store, "new")
        diagnostic(store, "new", "nested")
        assert locate_interrupted_streams(store, session_id="chat", response_id="nested",
                                          upper_id=page.upper_id, **WINDOW) == page


def test_conflicting_call_identity_cannot_be_returned(tmp_path):
    path = tmp_path / "identity.sqlite"
    with TurnStore(path) as store:
        store.create_session("chat")
        attempt(store, "selected")
        diagnostic(store, "selected", "remote")
    with closing(sqlite3.connect(path)) as database, database:
        database.execute("UPDATE effects SET call_id='wrong' WHERE effect_id='selected-evidence'")
    with TurnStore(path, read_only=True) as store, pytest.raises(ValueError, match="call identity"):
        locate_interrupted_streams(store, session_id="chat", response_id="remote", **WINDOW)


def test_reject_incomplete_or_ambiguous_page_even_after_a_match(tmp_path):
    with TurnStore(tmp_path / "limits.sqlite") as store:
        store.create_session("chat")
        attempt(store, "one")
        diagnostic(store, "one", "remote")
        attempt(store, "two")
        diagnostic(store, "two", "remote", marker=None)
        options = dict(session_id="chat", response_id="remote", **WINDOW)
        for key, value in [("max_effects", 3), ("max_bytes", 1), ("limit", 0), ("response_id", " ")]:
            with pytest.raises(ValueError, match=key):
                locate_interrupted_streams(store, **{**options, key: value})
        with pytest.raises(ValueError, match="not recorded"):
            locate_interrupted_streams(store, **options)
        store.record_observation("two", "two-evidence", {"type": "stream_evidence_recorded"})
        diagnostic(store, "two", "different", suffix="-conflict")
        with pytest.raises(ValueError, match="exactly one linked"):
            locate_interrupted_streams(store, **options)
        diagnostic(store, "one", "remote", suffix="-wrong", link="two-model")
        with pytest.raises(ValueError, match="in this turn"):
            locate_interrupted_streams(store, **{**options, "limit": 1})


def test_empty_pages_preserve_recovery_bounds_and_cursors(tmp_path):
    with TurnStore(tmp_path / "pages.sqlite") as store:
        store.create_session("chat")
        page = locate_interrupted_streams(store, session_id="chat", response_id="remote", **WINDOW)
        assert (page.matches, page.unidentifiable_effect_ids, page.after_id, page.upper_id,
                page.next_after_id, page.exhausted) == ((), (), 0, 0, None, True)
        attempt(store, "settled")
        diagnostic(store, "settled", "remote")
        store.record_observation("settled", "settled-model", {"response_id": "remote"})
        store.begin_turn("chat", "later", {})
        first = locate_interrupted_streams(store, session_id="chat", response_id="remote", limit=1,
                                           max_effects=20, max_bytes=100_000)
        assert not first.matches and first.next_after_id is not None and not first.exhausted
        final = locate_interrupted_streams(store, session_id="chat", response_id="remote", limit=1,
                                           max_effects=20, max_bytes=100_000, after_id=first.next_after_id,
                                           upper_id=first.upper_id)
        assert final.matches == () and final.exhausted and final.upper_id == first.upper_id


def dropped_stream(first, identity):
    partial = stream_events("Partial")[:-1]
    partial[0]["response"]["id"] = identity
    streams = iter((first, partial))

    def respond(handler):
        if handler.command == "GET":
            json_reply({"id": identity, "status": "completed", "output": []})(handler)
            return
        stream = next(streams)
        body = wire(stream)
        if stream is first:
            reply(handler, body, media_type="text/event-stream")
            return
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.send_header("Content-Length", str(len(body) + 100))
        handler.end_headers()
        handler.wfile.write(body)
        handler.wfile.flush()
        handler.close_connection = True

    return respond, partial


def test_dropped_tool_followup_never_matches_its_parent(tmp_path):
    path, output = tmp_path / "tools.sqlite", tmp_path / "appended.txt"
    tools, observations = counting_tools(output)
    respond, _ = dropped_stream(tool_stream(append_call(), identity="parent"), "child")
    with provider(respond) as (base, requests):
        with TurnStore(path) as store:
            store.create_session("chat")
            runner = DurableStreamingTurnRunner(ResponsesClient(base + "/v1", timeout=3), store,
                                                tools=tools, tool_observations=observations)
            with pytest.raises(DurableStreamingTurnError, match="stream_unknown") as interrupted:
                runner.run("chat", "Append and report", model="fixture-model")
        with TurnStore(path, read_only=True) as store:
            parent = locate_interrupted_streams(store, session_id="chat", response_id="parent", **WINDOW)
            assert not parent.matches and not parent.unidentifiable_effect_ids
            child, = locate_interrupted_streams(store, session_id="chat", response_id="child", **WINDOW).matches
            assert (child.turn_id, child.effect_id) == (interrupted.value.turn_id, interrupted.value.effect_id)
        assert [request["method"] for request in requests] == ["POST", "POST"]
        assert json.loads(requests[1]["body"])["previous_response_id"] == "parent"
        assert output.read_text(encoding="utf-8").splitlines() == ["first"]


INSTALLED_HOST = """
from dataclasses import asdict
import json
from plaino.providers import ProviderCapabilities, ResponsesProvider
from plaino.responses import ResponsesClient
from plaino.store import TurnStore
from plaino.stream_readback import inspect_stream_attempt, locate_interrupted_streams

window = dict(limit=1, max_effects=3, max_bytes=100_000)
with TurnStore('.state/locator.sqlite', read_only=True) as store:
    if not sys.argv[1:]:
        first = locate_interrupted_streams(store, session_id='chat', response_id='resp_trace', **window)
        second = locate_interrupted_streams(store, session_id='chat', response_id='resp_trace',
                                            after_id=first.next_after_id, upper_id=first.upper_id, **window)
        print(json.dumps([asdict(first), asdict(second)]))
    else:
        client = ResponsesClient(sys.argv[1], timeout=3)
        adapter = ResponsesProvider(client, capabilities=ProviderCapabilities(outcome_inspection=True),
                                    inspect=client.retrieve)
        receipt = inspect_stream_attempt(store, adapter, **json.loads(sys.argv[2]), **window)
        print(f"{receipt.response_id} local={receipt.local_status} remote={receipt.observation['status']}")
"""


def test_installed_find_dropped_cli_response(installed_cli):
    destination, target = installed_cli
    assert not destination.is_relative_to(Path(__file__).resolve().parents[1])
    state = destination / ".state/locator.sqlite"
    state.parent.mkdir()
    bootstrap = f"""
import runpy, sys
from pathlib import Path
sys.path.insert(0, {str(target)!r})
import plaino, plaino.stream_readback
assert Path(plaino.__file__).resolve().parent == Path(sys.path[0]) / 'plaino'
assert Path(plaino.stream_readback.__file__).resolve().parent == Path(sys.path[0]) / 'plaino'
"""

    def installed(script, *args):
        return subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-W", "error", "-c", bootstrap + script, *args],
            cwd=destination, env={**os.environ, "CHAT_KEY": "FAKE-loopback-test-key"}, input=b"",
            capture_output=True, timeout=15, check=False,
        )

    def cli(prompt):
        return installed("runpy.run_module('plaino.cli', run_name='__main__')", "--durable-stream",
                         "--state", state, "--api-key-env", "CHAT_KEY", "--model", "fixture-model",
                         "--base-url", base + "/v1", prompt)

    respond, partial = dropped_stream(stream_events("Published"), "resp_trace")
    with provider(respond) as (base, requests):
        first_chat = cli("First question")
        assert (first_chat.returncode, first_chat.stdout.strip()) == (0, b"Published"), first_chat.stderr
        stopped = cli("Second question")
        assert (stopped.returncode, stopped.stdout) == (1, b"Partial"), stopped.stderr
        assert b"displayed text is partial" in stopped.stderr
        before = saved_state_snapshot(state)
        with closing(sqlite3.connect(state.as_uri() + "?mode=ro", uri=True)) as database:
            first_row, last_row = database.execute(
                "SELECT rowid, turn_id, response_json FROM turns WHERE session_id='chat' ORDER BY rowid")
            assert first_row[2] is not None and last_row[2] is None
            model, publication, evidence = database.execute(
                "SELECT effect_id, call_id, tool_call_json, result_json FROM effects WHERE turn_id=? ORDER BY rowid",
                (last_row[1],))
            assert model[3] is publication[3] is None
            assert json.loads(model[2])["type"] == "model_request"
            assert json.loads(publication[2])["type"] == "stream_publication"
            assert json.loads(evidence[3]) == {"type": "stream_evidence_recorded"}
            arguments = json.loads(evidence[2])["arguments"]
            assert arguments["model_effect_id"] == model[0]
            assert arguments["observation"]["raw_evidence"] == partial
            assert arguments["observation"]["response_id"] == "resp_trace"
        local = installed(INSTALLED_HOST)
        assert local.returncode == 0, local.stderr
        first, second = json.loads(local.stdout)
        assert first == dict(matches=[], unidentifiable_effect_ids=[], after_id=0, upper_id=last_row[0],
                             next_after_id=first_row[0], exhausted=False)
        expected = dict(session_id="chat", turn_id=last_row[1], effect_id=model[0], call_id=model[1],
                        evidence_effect_id=evidence[0], evidence_call_id=evidence[1], response_id="resp_trace")
        assert second == dict(matches=[expected], unidentifiable_effect_ids=[], after_id=first_row[0],
                              upper_id=last_row[0], next_after_id=None, exhausted=True)
        posts = [("POST", "/v1/responses")] * 2
        assert [(item["method"], item["path"]) for item in requests] == posts
        assert [json.loads(item["body"])["input"][-1]["content"] for item in requests] == [
            "First question", "Second question"]
        match, = second["matches"]
        selection = {key: match[key] for key in ("session_id", "turn_id", "effect_id")}
        selection.update(after_id=second["after_id"], upper_id=second["upper_id"])
        lookup = installed(INSTALLED_HOST, base + "/v1", json.dumps(selection))
        assert lookup.returncode == 0, lookup.stderr
        assert lookup.stdout.strip() == b"resp_trace local=unknown remote=completed"
        blocked = cli("Do not repeat")
        assert (blocked.returncode, blocked.stdout) == (1, b""), blocked.stderr
        assert b"retained outcomes require inspection" in blocked.stderr
        assert [(item["method"], item["path"]) for item in requests] == posts + [
            ("GET", "/v1/responses/resp_trace")]
        assert saved_state_snapshot(state) == before
        with closing(sqlite3.connect(state.as_uri() + "?mode=ro", uri=True)) as database:
            assert database.execute("SELECT count(*) FROM effects WHERE result_json IS NULL").fetchone() == (2,)
            assert database.execute("SELECT count(*) FROM messages WHERE session_id='chat'").fetchone() == (1,)
        print(lookup.stdout.decode().strip())
