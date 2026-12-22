"""Scripted provider replies over real loopback HTTP, with durable local effects."""

from contextlib import closing
from dataclasses import replace
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys

import pytest

from plaino.providers import ProviderCapabilities, ResponsesProvider, UnsupportedCapability
from plaino.responses import ResponsesClient, ResponsesProtocolError
from plaino.store import TurnStore
from plaino.stream_readback import StreamReadback, inspect_stream_attempt, prepare_stream_reconciliation
from plaino.streaming_store import DurableStreamingTurnError, DurableStreamingTurnRunner
from test_cli import adopt_cli_rule, installed_cli, saved_state_snapshot, sse_reply, stream_events
from test_responses import json_reply, provider, reply
from test_streaming_store import append_call, counting_tools, events, tool_stream, wire


WINDOW = {"limit": 1, "max_effects": 10, "max_bytes": 100_000}
DECISION = {"readback_id": "lookup-73", "actor": "operator", "decision": "allow_new_turn"}


def inspector(base):
    client = ResponsesClient(base + "/v1", timeout=3)
    return ResponsesProvider(client, capabilities=ProviderCapabilities(outcome_inspection=True),
                             inspect=client.retrieve)


def test_inspect_interrupted_second_round(tmp_path):
    path, consequences = tmp_path / "turns.sqlite", tmp_path / "appended.txt"
    tools, observations = counting_tools(consequences)
    first = tool_stream(append_call(), identity="resp_first")
    partial = events("resp_second")[:2]
    completed = events("resp_second", "Remote answer")[-1]["response"]
    streams = iter((first, partial))

    def respond(handler):
        if handler.command == "GET":
            json_reply(completed)(handler)
            return
        stream = next(streams)
        if stream is first:
            reply(handler, wire(stream), media_type="text/event-stream")
            return
        body = wire(stream)
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.send_header("Content-Length", str(len(body) + 100))
        handler.end_headers()
        handler.wfile.write(body)
        handler.wfile.flush()
        handler.close_connection = True

    with provider(respond) as (base, requests):
        with TurnStore(path) as store:
            store.create_session("chat")
            runner = DurableStreamingTurnRunner(ResponsesClient(base + "/v1", timeout=3), store,
                                                tools=tools, tool_observations=observations)
            with pytest.raises(DurableStreamingTurnError, match="stream_unknown") as interrupted:
                runner.run("chat", "Append first and summarize", model="explicit-model")
            before = store.recover("chat")
            original_events = store.events("chat")
        posts = [("POST", "/v1/responses")] * 2
        assert [(item["method"], item["path"]) for item in requests] == posts
        continuation = json.loads(requests[1]["body"])
        assert continuation["previous_response_id"] == "resp_first"
        assert continuation["input"] == [{"type": "function_call_output", "call_id": "write-1",
                                           "output": '{"appended":"first"}'}]
        assert consequences.read_text(encoding="utf-8").splitlines() == ["first"]

        adapter = inspector(base)
        with TurnStore(path, read_only=True) as store:
            turn, = store.recovery_page("chat", **WINDOW)["rows"]
            successful, interrupted_model = [effect for effect in turn["effects"]
                                             if effect["tool_call"]["type"] == "model_request"]
            evidence, = [effect for effect in turn["effects"]
                         if effect["tool_call"]["type"] == "stream_evidence"]
            assert successful["result"]["response_id"] == "resp_first"
            assert interrupted_model["status"] == "unknown"
            assert interrupted_model["effect_id"] == interrupted.value.effect_id
            assert turn["turn_id"] == interrupted.value.turn_id
            arguments = evidence["tool_call"]["arguments"]
            assert arguments["model_effect_id"] == interrupted_model["effect_id"]
            assert arguments["observation"]["raw_evidence"] == partial
            selection = dict(session_id="chat", turn_id=turn["turn_id"],
                             effect_id=interrupted_model["effect_id"], **WINDOW)
            with pytest.raises(ValueError, match="unknown model_request"):
                inspect_stream_attempt(store, adapter, **{**selection, "effect_id": successful["effect_id"]})
            with pytest.raises(ValueError, match="matching turn"):
                inspect_stream_attempt(store, adapter, **{**selection, "session_id": "elsewhere"})
            assert len(requests) == 2
            receipt = inspect_stream_attempt(store, adapter, **selection)
            assert (receipt.session_id, receipt.turn_id) == ("chat", turn["turn_id"])
            assert receipt.effect_id == interrupted_model["effect_id"]
            assert receipt.call_id == interrupted_model["call_id"]
            assert receipt.evidence_effect_id == evidence["effect_id"]
            assert receipt.evidence_call_id == evidence["call_id"]
            assert receipt.local_status == "unknown"
            assert receipt.response_id == "resp_second"
            assert receipt.observation == completed
            assert receipt.observation["status"] == "completed"
            with pytest.raises(ValueError, match="single unpublished stream"):
                prepare_stream_reconciliation(store, receipt, **DECISION, **WINDOW)
            assert store.messages("chat") == []
            assert store.recover("chat") == before
            assert store.events("chat") == original_events

        with TurnStore(path) as store:
            successor = DurableStreamingTurnRunner(ResponsesClient(base + "/v1", timeout=3), store,
                                                   tools=tools, tool_observations=observations)
            with pytest.raises(DurableStreamingTurnError, match="needs_reconciliation"):
                successor.run("chat", "Do not replay")
            assert store.recover("chat") == before
            assert store.messages("chat") == []
        assert [(item["method"], item["path"]) for item in requests] == posts + [
            ("GET", "/v1/responses/resp_second")]
        dispatches = consequences.read_text(encoding="utf-8").splitlines()
        assert dispatches == ["first"]
        lookup = requests[-1]
        print(f"{lookup['method']} {lookup['path']} remote={receipt.observation['status']} "
              f"local={receipt.local_status} dispatches={len(dispatches)}")


def record_diagnostic(store, identity, response_id, *, link="model", marker="stream_evidence_recorded"):
    store.record_attempt("selected", identity, {
        "type": "stream_evidence", "name": "stream.evidence", "call_id": "call-" + identity,
        "arguments": {"model_effect_id": link, "observation": {"response_id": response_id}},
    })
    if marker is not None:
        store.record_observation("selected", identity, {"type": marker})


@pytest.fixture
def interrupted(tmp_path):
    with TurnStore(tmp_path / "stream.sqlite") as store:
        store.create_session("chat")
        store.begin_turn("chat", "earlier", {})
        store.begin_turn("chat", "selected", {"schema": "plaino.streaming.proposal/1"})
        store.record_attempt("selected", "model", {
            "type": "model_request", "name": "responses.stream", "call_id": "model-call",
            "arguments": {"stream": True},
        })
        record_diagnostic(store, "diagnostic", "remote")
        receipt = StreamReadback("chat", "selected", "model", "model-call", "unknown", "diagnostic",
                                 "call-diagnostic", "remote", {"id": "remote", "status": "completed",
                                                               "output_text": "not for the draft"})
        page = store.recovery_page("chat", **WINDOW)
        yield store, receipt, dict(**WINDOW, **DECISION, after_id=page["next_after_id"], upper_id=page["upper_id"])


def record_publication(store, link="model"):
    store.record_attempt("selected", "publication", {
        "type": "stream_publication", "name": "stream.publish", "call_id": "publish",
        "arguments": {"model_effect_id": link},
    })


def test_only_current_matched_terminal_receipts_can_be_prepared(interrupted):
    store, receipt, options = interrupted
    record_publication(store)
    before = store.events("chat")
    with pytest.raises(TypeError, match="StreamReadback"):
        prepare_stream_reconciliation(store, receipt.observation, **options)
    for field in ("session_id", "turn_id", "effect_id", "call_id", "local_status",
                  "evidence_effect_id", "evidence_call_id", "response_id"):
        with pytest.raises(ValueError):
            prepare_stream_reconciliation(store, replace(receipt, **{field: "different"}), **options)
    for observation in ({"id": "wrong", "status": "completed"}, {"id": "remote"},
                        {"id": "remote", "status": "in_progress"}, None):
        with pytest.raises(ValueError):
            prepare_stream_reconciliation(store, replace(receipt, observation=observation), **options)
    for changes in ({"actor": " "}, {"readback_id": "\t"}, {"decision": "retry"}, {"after_id": 0},
                    {"upper_id": 0}, {"max_bytes": 1}, {"max_effects": 2}):
        with pytest.raises(ValueError):
            prepare_stream_reconciliation(store, receipt, **{**options, **changes})
    assert store.events("chat") == before
    store.record_observation("selected", "model", {"response_id": "remote"})
    with pytest.raises(ValueError, match="unknown model_request"):
        prepare_stream_reconciliation(store, receipt, **options)


def test_draft_is_detached_and_bounded_in_compact_utf8(interrupted):
    store, receipt, options = interrupted
    record_publication(store)
    draft = prepare_stream_reconciliation(store, receipt, **options)
    receipt.observation["status"] = "failed"
    assert draft["provider"] == {"status": "completed", "response_id": "remote", "readback_id": "lookup-73"}
    failed = prepare_stream_reconciliation(store, receipt, **options)
    assert failed["provider"]["status"] == "failed"
    encoded = json.dumps(failed, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    assert b"not for the draft" not in encoded
    extra = 65536 - len(encoded)
    options["actor"] += "\u00e9" * (extra // 2) + "x" * (extra % 2)
    exact = prepare_stream_reconciliation(store, receipt, **options)
    assert len(json.dumps(exact, ensure_ascii=False, separators=(",", ":")).encode("utf-8")) == 65536
    options["actor"] += "x"
    with pytest.raises(ValueError, match="64 KiB"):
        prepare_stream_reconciliation(store, receipt, **options)


@pytest.mark.parametrize("issue", ["wrong_link", "observed", "stream_reconciliation", "tool_call"])
def test_reject_unrelated_or_settled_work(interrupted, issue):
    store, receipt, options = interrupted
    record_publication(store, "other-model" if issue == "wrong_link" else "model")
    if issue == "observed":
        store.record_observation("selected", "publication", {"type": "stream_publication_recorded"})
    if issue in ("stream_reconciliation", "tool_call"):
        store.record_attempt("selected", "extra", {"type": issue, "name": issue, "call_id": "extra", "arguments": {}})
    before = store.recover("chat")
    with pytest.raises(ValueError, match="single unpublished stream"):
        prepare_stream_reconciliation(store, receipt, **options)
    assert store.recover("chat") == before


@pytest.fixture
def attempts(tmp_path):
    with TurnStore(tmp_path / "attempts.sqlite") as store:
        store.create_session("chat")
        store.begin_turn("chat", "earlier", {})
        store.begin_turn("chat", "selected", {})
        store.record_attempt("selected", "model", {
            "type": "model_request", "name": "responses.stream", "call_id": "model-call",
            "arguments": {"previous_response_id": "previous", "stream": True},
        })
        record_diagnostic(store, "unrelated", "previous", link="other-model")
        page = store.recovery_page("chat", **WINDOW)
        selection = dict(session_id="chat", turn_id="selected", effect_id="model",
                         after_id=page["next_after_id"], upper_id=page["upper_id"], **WINDOW)
        yield store, selection


def test_reject_missing_ambiguous_or_unrecorded_evidence_before_lookup(attempts):
    store, selection = attempts
    with provider(json_reply({})) as (base, requests):
        adapter = inspector(base)
        with pytest.raises(ValueError, match="exactly one linked"):
            inspect_stream_attempt(store, adapter, **selection)
        record_diagnostic(store, "partial", "remote", marker=None)
        with pytest.raises(ValueError, match="not recorded"):
            inspect_stream_attempt(store, adapter, **selection)
        store.record_observation("selected", "partial", {"type": "stream_evidence_recorded"})
        record_diagnostic(store, "conflicting", "different")
        with pytest.raises(ValueError, match="exactly one linked"):
            inspect_stream_attempt(store, adapter, **selection)
        assert requests == []


def test_other_observations_cannot_stand_in_for_a_recorded_diagnostic(attempts):
    store, selection = attempts
    record_diagnostic(store, "diagnostic", "remote", marker="stream_reconciliation")
    store.record_attempt("selected", "publication", {
        "type": "stream_publication", "name": "stream.publish", "call_id": "publish",
        "arguments": {"model_effect_id": "model"},
    })
    record_diagnostic(store, "wrong-target", "remote", link="publication")
    with provider(json_reply({})) as (base, requests):
        with pytest.raises(ValueError, match="not recorded"):
            inspect_stream_attempt(store, inspector(base), **selection)
        with pytest.raises(ValueError, match="unknown model_request"):
            inspect_stream_attempt(store, inspector(base), **{**selection, "effect_id": "publication"})
        assert requests == []


@pytest.mark.parametrize("identity", [None, " \t", 17])
def test_unusable_response_id_never_reaches_provider(attempts, identity):
    store, selection = attempts
    record_diagnostic(store, "diagnostic", identity)

    class Untouched:
        @property
        def capabilities(self):
            pytest.fail("accessed provider before validating response_id")

    with pytest.raises(ValueError, match="response_id"):
        inspect_stream_attempt(store, Untouched(), **selection)


def test_single_window_and_capability_are_required_before_lookup(attempts):
    store, selection = attempts
    record_diagnostic(store, "diagnostic", "remote")
    with provider(json_reply({})) as (base, requests):
        for changes, reason in [({"after_id": 0}, "matching turn"), ({"upper_id": 0}, "matching turn"),
                                ({"max_effects": 2}, "max_effects"), ({"max_bytes": 1}, "max_bytes")]:
            with pytest.raises(ValueError, match=reason):
                inspect_stream_attempt(store, inspector(base), **{**selection, **changes})
        disabled = ResponsesProvider(ResponsesClient(base), capabilities=ProviderCapabilities())
        with pytest.raises(UnsupportedCapability, match="outcome_inspection"):
            inspect_stream_attempt(store, disabled, **selection)
        assert requests == []


@pytest.mark.parametrize("reply_id", ["other", "remote"])
def test_single_lookup_never_polls_or_settles(attempts, reply_id):
    store, selection = attempts
    record_diagnostic(store, "diagnostic", "remote")
    before = store.recover("chat")
    pending = {"id": reply_id, "status": "in_progress", "output": [], "detail": "still running"}
    with provider(json_reply(pending)) as (base, requests):
        if reply_id == "other":
            with pytest.raises(ResponsesProtocolError, match="identity mismatch"):
                inspect_stream_attempt(store, inspector(base), **selection)
        else:
            receipt = inspect_stream_attempt(store, inspector(base), **selection)
            assert receipt.observation == pending
            assert receipt.local_status == "unknown"
        assert [(item["method"], item["path"]) for item in requests] == [("GET", "/v1/responses/remote")]
    assert store.recover("chat") == before
    assert store.messages("chat") == []


INSPECT_AND_PREPARE = """
import json
from plaino.providers import ProviderCapabilities, ResponsesProvider
from plaino.responses import ResponsesClient
from plaino.store import TurnStore
from plaino.stream_readback import inspect_stream_attempt, prepare_stream_reconciliation

path, endpoint = sys.argv[1:]
client = ResponsesClient(endpoint, timeout=3)
adapter = ResponsesProvider(client, capabilities=ProviderCapabilities(outcome_inspection=True),
                            inspect=client.retrieve)
window = dict(limit=1, max_effects=3, max_bytes=100_000)
with TurnStore(path, read_only=True) as store:
    turn, = store.recovery_page("chat", **window)["rows"]
    model, = [effect for effect in turn["effects"] if effect["tool_call"]["type"] == "model_request"]
    receipt = inspect_stream_attempt(store, adapter, session_id="chat", turn_id=turn["turn_id"],
                                     effect_id=model["effect_id"], **window)
assert receipt.observation == {"id": "resp-lost-7", "status": "cancelled", "output": []}
with TurnStore(path, read_only=True) as store:
    draft = prepare_stream_reconciliation(store, receipt, readback_id="lookup-73", actor="operator",
                                          decision="allow_new_turn", **window)
sys.stdout.buffer.write(json.dumps(draft, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
"""


def test_terminal_inspection_to_explicit_cli_reconciliation(installed_cli, tmp_path):
    destination, target = installed_cli
    state, rules, path = tmp_path / "chat.sqlite", tmp_path / "rules.sqlite", tmp_path / "draft.json"
    export = Path(".state/atdd-stream-readback.jsonl").resolve()
    export.parent.mkdir(exist_ok=True)
    adopt_cli_rule(rules, "Original rule.")
    partial = stream_events("Part")[:-1]
    partial[0]["response"]["id"] = "resp-lost-7"
    streams = iter((partial, stream_events("Fresh answer.")))

    def respond(handler):
        if handler.command == "GET":
            json_reply({"id": "resp-lost-7", "status": "cancelled", "output": []})(handler)
        else:
            sse_reply(wire(next(streams)))(handler)

    def installed(script, *args):
        bootstrap = f"import sys, runpy; sys.path.insert(0, {str(target)!r})\n"
        return subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-W", "error", "-c", bootstrap + script, *args],
            cwd=destination, env={**os.environ, "CHAT_KEY": "loopback-test-key"}, input=b"",
            capture_output=True, timeout=15, check=False,
        )

    def cli(*args):
        return installed("runpy.run_module('plaino.cli', run_name='__main__')", "--state", state, *args)

    with provider(respond) as (base, requests):
        chat = ["--model", "fixture-model", "--base-url", base + "/v1", "--api-key-env", "CHAT_KEY",
                "--durable-stream", "--governing-state", rules, "--project-scope", "catalogue"]
        stopped = cli(*chat, "First question")
        assert (stopped.returncode, stopped.stdout) == (1, b"Part"), stopped.stderr
        assert b"displayed text is partial" in stopped.stderr
        before = saved_state_snapshot(state)
        assert before[1]["messages"] == []
        with closing(sqlite3.connect(state)) as database:
            turn_id, = database.execute("SELECT turn_id FROM turns").fetchone()
            unknown = [row[0] for row in database.execute(
                "SELECT effect_id FROM effects WHERE result_json IS NULL ORDER BY rowid")]
            diagnostic_id, original, recorded = database.execute(
                "SELECT effect_id, tool_call_json, result_json FROM effects WHERE result_json IS NOT NULL"
            ).fetchone()
        diagnostic = json.loads(original)
        assert len(unknown) == 2 and diagnostic["type"] == "stream_evidence"
        assert diagnostic["arguments"]["model_effect_id"] == unknown[0]
        assert diagnostic["arguments"]["observation"]["raw_evidence"] == partial
        assert json.loads(recorded) == {"type": "stream_evidence_recorded"}
        prepared = installed(INSPECT_AND_PREPARE, state, base + "/v1")
        assert prepared.returncode == 0 and not prepared.stderr, prepared.stderr
        draft = json.loads(prepared.stdout)
        assert draft == {
            "session_id": "chat", "turn_id": turn_id, "effect_ids": unknown,
            "provider": {"response_id": "resp-lost-7", "status": "cancelled", "readback_id": "lookup-73"},
            "publication": {"status": "not_published"},
            "authority": {"actor": "operator", "decision": "allow_new_turn"},
        }
        assert saved_state_snapshot(state) == before
        adopt_cli_rule(rules, "Corrected rule.")
        blocked = cli(*chat, "Must not send")
        assert (blocked.returncode, blocked.stdout) == (1, b"") and b"no work sent" in blocked.stderr
        assert saved_state_snapshot(state) == before
        assert [request["method"] for request in requests] == ["POST", "GET"]
        path.write_bytes(prepared.stdout)
        apply = ["--reconcile-turn", draft["turn_id"], "--reconciliation", path]
        reconciled = cli(*apply)
        assert reconciled.returncode == 0 and not reconciled.stderr, reconciled.stderr
        turn, = json.loads(reconciled.stdout)["turns"]
        assert (turn["turn_id"], turn["status"]) == (turn_id, "reconciled")
        print(reconciled.stdout.decode("utf-8").rstrip())
        settled = saved_state_snapshot(state)
        assert not settled[1]["messages"] and len(requests) == 2
        stale = cli(*apply)
        assert stale.returncode == 1 and b"reconciliation rejected" in stale.stderr
        assert saved_state_snapshot(state) == settled
        fresh = cli(*chat, "New question")
        assert fresh.returncode == 0 and not fresh.stderr, fresh.stderr
        assert fresh.stdout.decode().splitlines() == ["Fresh answer."]
        print(fresh.stdout.decode().rstrip())
        exported = cli("--session-id", "chat", "--export-transcript", export)
        assert exported.returncode == 0 and not exported.stderr, exported.stderr
    assert [(request["method"], request["path"]) for request in requests] == [
        ("POST", "/v1/responses"), ("GET", "/v1/responses/resp-lost-7"), ("POST", "/v1/responses"),
    ]
    for request, prompt, rule in [(requests[0], "First question", "Original rule."),
                                  (requests[2], "New question", "Corrected rule.")]:
        assert json.loads(request["body"]) == {
            "model": "fixture-model", "stream": True, "instructions": rule,
            "input": [{"role": "user", "content": [{"type": "input_text", "text": prompt}]}],
        }
    marker = {"schema": "plaino.streaming.reconciliation/1", "evidence": draft}
    with closing(sqlite3.connect(state)) as database:
        rows = database.execute("SELECT effect_id, tool_call_json, result_json FROM effects "
                                "WHERE turn_id = ? ORDER BY rowid", (turn_id,)).fetchall()
        assert len(rows) == 4 and rows[2] == (diagnostic_id, original, recorded)
        marker_id, call, result = rows[3]
        assert json.loads(call)["type"] == "stream_reconciliation" and json.loads(result) == marker
        assert [json.loads(row[2]) for row in rows[:2]] == [marker, marker]
        assert database.execute("SELECT turn_id FROM turns WHERE response_json IS NULL").fetchall() == [(turn_id,)]
        assert database.execute("SELECT count(*) FROM turns WHERE response_json IS NOT NULL").fetchone() == (1,)
    header, *records = [json.loads(line) for line in export.read_bytes().splitlines()]
    assert header == {"format": "plaino.transcript", "version": 1}
    assert json.loads(exported.stdout) == {"session_id": "chat", "records": len(records)}
    message, = [json.loads(row["content"]["content"]) for row in records if row["kind"] == "message"]
    assert message["messages"] == [{"role": "user", "content": "New question"},
                                   {"role": "assistant", "content": "Fresh answer."}]
    events = [(row["state"], row["content"]["effect_id"], row["content"]["data"]) for row in records
              if row["kind"] == "event" and row["content"]["turn_id"] == turn_id]
    assert not any(kind == "published" for kind, _, _ in events)
    assert ("attempt", diagnostic_id, diagnostic) in events
    assert ("observation", diagnostic_id, json.loads(recorded)) in events
    assert ("attempt", marker_id, json.loads(call)) in events
    assert ("observation", marker_id, marker) in events
