"""Scripted provider replies over real loopback HTTP, with durable local effects."""

from contextlib import closing
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys

import pytest

from plaino.context import ContextItem, Passage, Source
from plaino.context_request import prepare_context_request
from plaino.providers import FixtureProvider, ProviderCapabilities, ResponsesProvider, UnsupportedCapability
from plaino.responses import ResponsesClient, ResponsesProtocolError
from plaino.store import TurnStore
from plaino.session import TurnError, TurnRunner
from plaino.stream_readback import inspect_prepared_response, prepare_direct_reconciliation
from plaino.stream_readback import StreamReadback, inspect_stream_attempt, prepare_stream_reconciliation
from plaino.streaming_store import DurableStreamingTurnError, DurableStreamingTurnRunner
from test_cli import adopt_cli_rule, completed, installed_cli, saved_state_snapshot, sse_reply, stream_events
from test_responses import json_reply, provider, reply
from test_streaming_store import append_call, counting_tools, events, tool_stream, wire


WINDOW = {"limit": 1, "max_effects": 10, "max_bytes": 100_000}
DECISION = {"readback_id": "lookup-73", "actor": "operator", "decision": "allow_new_turn"}


class DirectInspector:
    capabilities = ProviderCapabilities(outcome_inspection=True)

    def __init__(self, observation=None):
        self.observation = observation or {"id": "job-7", "status": "completed", "output": []}
        self.calls = []

    def inspect_response(self, response_id):
        self.calls.append(response_id)
        return self.observation


@pytest.fixture
def queued_direct(tmp_path):
    path = tmp_path / "queued.sqlite"
    current = Passage(Source("release", "question", "1", "user"), 0, 16, "Queued question?")
    selected = Passage(Source("archive", "quote", "1", "document"), 2, 7, "3.13.")
    prepared = prepare_context_request("release", [ContextItem("evidence", selected), ContextItem("message", current)],
                                       model="fixture-model", max_items=2, max_bytes=10_000)
    request = prepared.payload
    proposal = {"schema": "plaino.session.proposal/1", "request": request, "context": {
        "schema": "plaino.conversation.submission/1", "request": request,
        "origins": ["selected", "current_input"], "provenance": [asdict(entry) for entry in prepared.provenance],
        "binding": {"session_scope": "release", "project_scope": "catalogue", "authority_revision": 1}}}
    with TurnStore(path) as store:
        store.create_session("release")
        store.begin_turn("release", "direct", proposal)
        store.record_attempt("direct", "model", {"type": "model_request", "name": "responses.create",
            "call_id": "direct:model:0", "arguments": request})
        store.record_observation("direct", "model", {"type": "model_response", "response": {
            "id": "job-7", "status": "queued", "output": []}})
    return path, dict(session_id="release", turn_id="direct", effect_id="model", **WINDOW)


@pytest.mark.parametrize("local_status", ["queued", "in_progress"])
@pytest.mark.parametrize("status", ["completed", "failed", "cancelled", "queued", "in_progress"])
def test_direct_readback_is_detached_and_never_settles(queued_direct, local_status, status):
    path, selection = queued_direct
    with closing(sqlite3.connect(path)) as database, database:
        database.execute("UPDATE effects SET result_json=json_set(result_json,'$.response.status',?)",
                         (local_status,))
    remote = DirectInspector({"id": "job-7", "response_id": "job-7", "status": status, "tool_choice": "auto",
        "usage": {"input_tokens": 0, "output_tokens": None, "input_tokens_details": {"cached_tokens": 0}},
        "metadata": {"response_id": "opaque"}, "output": [
            {"type": "reasoning", "id": "reason", "summary": [{"type": "summary_text", "text": "Summary"}],
             "content": [{"type": "reasoning_text", "text": "Evidence", "response_id": "job-7"}]},
            {"type": "message", "id": "answer", "role": "assistant", "response_id": "job-7",
             "status": "in_progress" if status in ("queued", "in_progress") else "completed",
             "content": [{"type": "output_text", "text": "A", "response_id": "job-7"}]}
        ],
                              **({"error": {"code": "failed", "message": "Stopped"}} if status == "failed" else {})})
    with TurnStore(path, read_only=True) as store:
        before = store.recover("release"), store.events("release")
        receipt = inspect_prepared_response(store, remote, **selection)
        assert (receipt.local_status, receipt.call_id, receipt.response_id) == (local_status, "direct:model:0", "job-7")
        remote.observation["status"] = "changed"
        assert receipt.observation["status"] == status
        if status in ("queued", "in_progress"):
            with pytest.raises(ValueError, match="terminal"):
                prepare_direct_reconciliation(store, receipt, **DECISION, **WINDOW)
        else:
            draft = prepare_direct_reconciliation(store, receipt, **DECISION, **WINDOW)
            assert draft["effect_ids"] == [] and draft["provider"]["status"] == status
            assert "Queued question?" not in json.dumps(draft)
            draft["provider"]["status"] = "changed"
            assert receipt.observation["status"] == status
        assert (store.recover("release"), store.events("release")) == before
    assert remote.calls == ["job-7"]


@pytest.mark.parametrize("column,location,value", [
    ("request_json", "$.schema", "plaino.streaming.proposal/1"),
    ("request_json", "$.context.binding.session_scope", "foreign"),
    ("request_json", "$.context.binding.authority_revision", True),
    ("request_json", "$.context.binding.project_scope", []),
    ("request_json", "$.context.request", []),
    ("request_json", "$.context.origins", []),
    ("request_json", "$.context.provenance[1].source.scope", "foreign"),
    ("request_json", "$.context.provenance[1].source.role", "assistant"),
    ("request_json", "$.context.provenance[1].request_path", ["input", 0, "content", 0, "text"]),
    ("request_json", "$.context.provenance[0].source", {"scope": "release", "key": "question", "revision": "1", "role": "user"}),
    ("request_json", "$.context.provenance[0].end", True),
    ("request_json", "$.context.provenance[0].request_end", 1),
    ("request_json", "$.request.tools", []),
    ("request_json", "$.request.previous_response_id", "parent"),
    ("request_json", "$.request.stream", True),
    ("tool_call_json", "$.arguments", {}),
    ("tool_call_json", "$.call_id", "foreign"),
    ("tool_call_json", "$.name", "other.create"),
    ("result_json", "$.type", "other"),
    ("result_json", "$.response.id", " "),
    ("result_json", "$.response.id", 7),
    ("result_json", "$.response.status", []),
    ("result_json", "$.response.status", "completed"),
    ("result_json", "$.response.output", {}),
    ("result_json", "$.response.output", [{"type": "function_call"}]),
    ("result_json", "$.response.error", {"code": "failed"}),
    ("result_json", "$.response.response_id", "foreign"),
    ("result_json", "$.response.tool_choice", "required"),
    ("result_json", "$.response.usage", {"input_tokens": True}),
])
def test_direct_invalid_local_links_never_lookup(queued_direct, column, location, value):
    path, selection = queued_direct
    table = "turns" if column == "request_json" else "effects"
    with closing(sqlite3.connect(path)) as database, database:
        database.execute(f"UPDATE {table} SET {column}=json_set({column},?,json(?))",
                         (location, json.dumps(value)))
    remote = DirectInspector()
    with TurnStore(path, read_only=True) as store, pytest.raises(ValueError):
        inspect_prepared_response(store, remote, **selection)
    assert remote.calls == []


@pytest.mark.parametrize("change", ["marker", "missing", "published", "unknown", "foreign", "budget", "bytes", "window", "provider"])
def test_direct_rejects_unrelated_work_before_lookup(queued_direct, change):
    path, selection = queued_direct
    remote = DirectInspector()
    with TurnStore(path) as store:
        if change == "marker":
            store.record_attempt("direct", "marker", {"type": "context_reconciliation", "call_id": "marker",
                                                       "name": "session.reconcile", "arguments": {}})
        elif change == "published":
            store.publish_turn("direct", {"output": []})
    with closing(sqlite3.connect(path)) as database, database:
        if change == "missing":
            database.execute("DELETE FROM effects")
        elif change == "unknown":
            database.execute("UPDATE effects SET result_json=NULL")
    if change == "foreign":
        selection["effect_id"] = "foreign"
    elif change == "budget":
        selection["max_effects"] = 0
    elif change == "bytes":
        selection["max_bytes"] = 0
    elif change == "window":
        selection["upper_id"] = 0
    elif change == "provider":
        remote.capabilities = ProviderCapabilities()
    with TurnStore(path, read_only=True) as store, pytest.raises((ValueError, UnsupportedCapability)):
        inspect_prepared_response(store, remote, **selection)
    assert remote.calls == []


@pytest.mark.parametrize("patch", [
    {"id": "other"}, {"status": []}, {"status": "incomplete"}, {"output": None},
    {"output": [{"type": "function_call", "call_id": "forbidden"}]},
    {"error": {"code": "conflict"}}, {"incomplete_details": {"reason": "limit"}},
    {"output": [{"type": "message", "role": "user", "content": []}]},
    {"status": "failed"}, {"status": "queued", "output": [{"type": "message"}]},
    {"response_id": "foreign"}, {"previous_response_id": "parent"},
    {"tool_choice": {"type": "function", "name": "read_file"}}, {"tool_choice": "required"},
    {"status": "failed", "error": {"code": "failed", "message": "Stopped", "response_id": "foreign"}},
    {"usage": {"input_tokens": True}}, {"usage": {"input_tokens_details": []}},
    {"usage": {"input_tokens_details": {"cached_tokens": -1}}},
    *({"output": [{"type": "reasoning", "summary": [], **item}]} for item in [
        {"response_id": "foreign"}, {"status": "in_progress"}, {"id": " "}, {"id": "\ud800"},
        {"content": [{"type": "function_call", "call_id": "other"}]},
        {"summary": [{"type": "summary_text", "text": "A", "response_id": "foreign"}]},
        {"content": [{"type": "reasoning_text", "text": "A", "response_id": "foreign"}]},
    ]),
    {"output": [{"type": "message", "id": "duplicate", "role": "assistant", "content": []},
                {"type": "reasoning", "id": "duplicate", "summary": []}]},
    {"output": [{"type": "message", "role": "assistant", "status": "incomplete", "content": []}]},
])
def test_direct_conflicts_fail_inspection_and_offline_drafting(queued_direct, patch):
    path, selection = queued_direct
    remote = DirectInspector()
    with TurnStore(path, read_only=True) as store:
        receipt = inspect_prepared_response(store, remote, **selection)
        changed = replace(receipt, observation={**receipt.observation, **patch})
        with pytest.raises(ResponsesProtocolError):
            prepare_direct_reconciliation(store, changed, **DECISION, **WINDOW)
        remote.observation = changed.observation
        with pytest.raises(ResponsesProtocolError):
            inspect_prepared_response(store, remote, **selection)
    assert remote.calls == ["job-7", "job-7"]


def test_direct_pending_fixture_working_text_remains_inspectable(queued_direct):
    class Working:
        def submit(self, request):
            pytest.fail("Inspection must not submit")

        def inspect(self, identity):
            assert identity == "job-7"
            return {"turn": identity, "state": "working", "segments": [
                {"kind": "text", "key": "partial", "value": "Still checking"}]}
    path, selection = queued_direct
    with TurnStore(path, read_only=True) as store:
        receipt = inspect_prepared_response(store, FixtureProvider(
            Working(), capabilities=ProviderCapabilities(outcome_inspection=True)), **selection)
        assert receipt.observation["output"][0]["content"][0]["text"] == "Still checking"
        with pytest.raises(ValueError, match="terminal"):
            prepare_direct_reconciliation(store, receipt, **DECISION, **WINDOW)


@pytest.mark.parametrize("change", ["identity", "decision", "missing", "request", "receipt", "marker", "overflow"])
def test_direct_draft_rechecks_current_record(queued_direct, change):
    path, selection = queued_direct
    remote = DirectInspector()
    with TurnStore(path, read_only=True) as store:
        receipt = inspect_prepared_response(store, remote, **selection)
    options = dict(DECISION, **WINDOW)
    if change == "identity":
        receipt = replace(receipt, call_id="foreign")
    elif change == "decision":
        options["decision"] = "continue"
    elif change == "overflow":
        options["actor"] = "x" * 65536
    elif change == "marker":
        with TurnStore(path) as store:
            TurnRunner(ResponsesClient("http://127.0.0.1:1/v1"), store=store).reconcile(
                "release", "direct", {"operator": "reviewed"})
    else:
        with closing(sqlite3.connect(path)) as database, database:
            if change == "missing":
                database.execute("DELETE FROM effects")
            elif change == "request":
                database.execute("UPDATE turns SET request_json=json_set(request_json,'$.context.provenance',json('[]'))")
            else:
                database.execute("UPDATE effects SET result_json=json_set(result_json,'$.response.status','in_progress')")
    with TurnStore(path, read_only=True) as store, pytest.raises(ValueError):
        prepare_direct_reconciliation(store, receipt, **options)
    assert remote.calls == ["job-7"]


@pytest.mark.parametrize("remote", [
    {"id": "job-7", "status": "in_progress", "output": []},
    {"id": "other-job", "status": "completed", "output": []},
])
def test_direct_running_or_mismatched_loopback_reply(queued_direct, remote):
    path, selection = queued_direct
    before = saved_state_snapshot(path)
    with provider(json_reply(remote)) as (base, requests), TurnStore(path, read_only=True) as store:
        if remote["id"] != "job-7":
            with pytest.raises(ResponsesProtocolError, match="identity mismatch"):
                inspect_prepared_response(store, inspector(base), **selection)
        else:
            receipt = inspect_prepared_response(store, inspector(base), **selection)
            with pytest.raises(ValueError, match="terminal"):
                prepare_direct_reconciliation(store, receipt, **DECISION, **WINDOW)
        assert [(item["method"], item["path"]) for item in requests] == [("GET", "/v1/responses/job-7")]
    assert saved_state_snapshot(path) == before


def test_direct_terminal_reasoning_is_evidence_not_draft_text(queued_direct):
    path, selection = queued_direct
    remote = DirectInspector({"id": "job-7", "status": "completed", "output": [
        {"type": "reasoning", "summary": [{"type": "summary_text", "text": "Remote summary"}]}]})
    with TurnStore(path, read_only=True) as store:
        receipt = inspect_prepared_response(store, remote, **selection)
        draft = prepare_direct_reconciliation(store, receipt, **DECISION, **WINDOW)
    assert receipt.observation == remote.observation and "Remote summary" not in json.dumps(draft)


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


QUEUED_DIRECT_HOST = """
import json
from dataclasses import asdict
from pathlib import Path
from plaino.context import Record, Source, select
from plaino.conversation_context import ConversationBinding, prepare_conversation_context
from plaino.governing_state import GoverningStore
from plaino.providers import ProviderCapabilities, ResponsesProvider
from plaino.responses import ResponsesClient
from plaino.session import TurnError, TurnRunner, prepare_conversation_history
from plaino.store import TurnStore
from plaino.stream_readback import (PreparedResponseReadback, inspect_prepared_response,
                                    prepare_direct_reconciliation)

action, state, rules, endpoint, receipt_path = sys.argv[1:]
client = ResponsesClient(endpoint, timeout=3)
window = dict(limit=2, max_effects=4, max_bytes=100_000)
if action == "submit":
    authority = GoverningStore(rules, read_only=True).load("catalogue")
    def passage(key, role, text):
        record = Record(Source("release", key, "1", role), text)
        return select(record, start=0, end=len(text))
    with TurnStore(state) as store:
        history = prepare_conversation_history(store.messages("release"))
        prepared = prepare_conversation_context(
            ConversationBinding("catalogue", "release", authority.revision), authority=authority,
            current_input=passage("pending", "user", "Queued question?"), model="fixture-model",
            recent=tuple(passage(str(index), item["role"], item["content"])
                         for index, item in enumerate(history)),
            max_items=32, max_bytes=20_000, max_request_bytes=30_000)
        try:
            TurnRunner(client, store=store).run("release", "Queued question?", model="fixture-model",
                                                prepared_context=prepared, authority=authority)
        except TurnError as error:
            assert error.code == "unfinished_response", error.code
        else:
            raise AssertionError("Queued response was published")
elif action == "inspect":
    adapter = ResponsesProvider(client, capabilities=ProviderCapabilities(outcome_inspection=True),
                                inspect=client.retrieve)
    with TurnStore(state, read_only=True) as store:
        turn, = [row for row in store.recovery_page("release", **window)["rows"]
                 if row["request"].get("schema") == "plaino.session.proposal/1"]
        model, = turn["effects"]
        receipt = inspect_prepared_response(store, adapter, session_id="release", turn_id=turn["turn_id"],
                                            effect_id=model["effect_id"], **window)
    Path(receipt_path).write_text(json.dumps(asdict(receipt)), encoding="utf-8")
    print(f"{receipt.response_id}: {receipt.local_status} -> {receipt.observation['status']}; unpublished")
else:
    receipt = PreparedResponseReadback(**json.loads(Path(receipt_path).read_text(encoding="utf-8")))
    with TurnStore(state, read_only=True) as store:
        draft = prepare_direct_reconciliation(store, receipt, readback_id="checked-job-7", actor="operator",
                                               decision="allow_new_turn", **window)
    assert "Remote queued answer" not in json.dumps(draft)
    if action == "apply":
        with TurnStore(state) as store:
            TurnRunner(client, store=store).reconcile("release", receipt.turn_id, draft)
    else:
        assert action == "draft"
    print(json.dumps(draft))
"""


def test_installed_queued_direct_readback_and_cli_reentry(installed_cli, tmp_path):
    destination, target = installed_cli
    state, rules, receipt = (tmp_path / name for name in ("queued.sqlite", "rules.sqlite", "receipt.json"))
    adopt_cli_rule(rules, "Use Python 3.13")
    post_count = 0
    remote = {"id": "job-7", "status": "completed", "output": [{
        "type": "message", "role": "assistant", "status": "completed",
        "content": [{"type": "output_text", "text": "Remote queued answer"}]}]}

    def respond(handler):
        nonlocal post_count
        if handler.command == "GET":
            json_reply(remote)(handler)
        else:
            post_count += 1
            if post_count == 2:
                json_reply({"id": "job-7", "status": "queued", "output": []})(handler)
            else:
                text = "Saved first answer." if post_count == 1 else "Current rule: 3.14"
                sse_reply(wire(stream_events(text)))(handler)

    def installed(script, *args):
        bootstrap = f"import sys, runpy; sys.path.insert(0, {str(target)!r})\n"
        return subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-W", "error", "-c", bootstrap + script, *args],
            cwd=destination, env={**os.environ, "CHAT_KEY": "loopback-test-key"}, input=b"",
            capture_output=True, timeout=20, check=False)

    with provider(respond) as (base, requests):
        endpoint = base + "/queued/v1"
        chat = ["--state", state, "--session-id", "release", "--model", "fixture-model",
                "--base-url", endpoint, "--api-key-env", "CHAT_KEY", "--durable-stream",
                "--governing-state", rules, "--project-scope", "catalogue"]

        def cli(*args):
            return installed("runpy.run_module('plaino.cli', run_name='__main__')", *chat, *args)

        def host(action):
            return installed(QUEUED_DIRECT_HOST, action, state, rules, endpoint, receipt)

        first = cli("First question?")
        assert first.returncode == 0 and first.stdout.replace(b"\r\n", b"\n") == b"Saved first answer.\n", first.stderr
        submitted = host("submit")
        assert submitted.returncode == 0 and not submitted.stderr, submitted.stderr
        before = saved_state_snapshot(state)
        assert [item["method"] for item in requests] == ["POST", "POST"]
        with TurnStore(state, read_only=True) as store:
            turn, = [row for row in store.recovery_page("release", limit=2, max_effects=4, max_bytes=100_000)["rows"]
                     if row["request"].get("schema") == "plaino.session.proposal/1"]
            model, = turn["effects"]
            with pytest.raises(ValueError, match="unknown model_request"):
                inspect_stream_attempt(store, inspector(base), session_id="release", turn_id=turn["turn_id"],
                                        effect_id=model["effect_id"], limit=2, max_effects=4, max_bytes=100_000)
        checked = host("inspect")
        assert checked.returncode == 0 and not checked.stderr, checked.stderr
        assert checked.stdout.strip() == b"job-7: queued -> completed; unpublished"
        drafted = host("draft")
        assert drafted.returncode == 0 and not drafted.stderr, drafted.stderr
        draft = json.loads(drafted.stdout)
        assert draft["effect_ids"] == [] and draft["provider"]["response_id"] == "job-7"
        status = installed("runpy.run_module('plaino.cli', run_name='__main__')", "--state", state,
                           "--session-id", "release", "--durable-stream", "--state-status")
        assert status.returncode == 0, status.stderr
        blocked = cli("Must not send")
        assert blocked.returncode == 1 and b"retained outcomes require inspection; no work sent" in blocked.stderr, blocked.stderr
        assert saved_state_snapshot(state) == before
        assert [(item["method"], item["path"]) for item in requests] == [
            ("POST", "/queued/v1/responses"), ("POST", "/queued/v1/responses"),
            ("GET", "/queued/v1/responses/job-7")]
        applied = host("apply")
        assert applied.returncode == 0 and not applied.stderr, applied.stderr
        stale = host("draft")
        assert stale.returncode != 0 and b"single unpublished prepared" in stale.stderr
        assert len(requests) == 3
        adopt_cli_rule(rules, "Use Python 3.14")
        resumed = cli("New question?")
        assert resumed.returncode == 0 and resumed.stdout.replace(b"\r\n", b"\n") == b"Current rule: 3.14\n", resumed.stderr
        assert [(item["method"], item["path"]) for item in requests] == [
            ("POST", "/queued/v1/responses"), ("POST", "/queued/v1/responses"),
            ("GET", "/queued/v1/responses/job-7"), ("POST", "/queued/v1/responses")]
        payloads = [json.loads(item["body"]) for item in requests if item["method"] == "POST"]
        assert payloads[0]["instructions"] == payloads[1]["instructions"] == "Use Python 3.13"
        assert payloads[2] == {"model": "fixture-model", "stream": True, "instructions": "Use Python 3.14", "input": [
            {"role": "user", "content": [{"type": "input_text", "text": "First question?"}]},
            {"role": "assistant", "content": [{"type": "input_text", "text": "Saved first answer."}]},
            {"role": "user", "content": [{"type": "input_text", "text": "New question?"}]}]}
    export = Path(".state/atdd-queued-direct.sqlite").resolve()
    export.parent.mkdir(exist_ok=True)
    export.write_bytes(state.read_bytes())
    with closing(sqlite3.connect(export)) as database:
        assert database.execute("SELECT count(*) FROM events WHERE session_id='release' AND kind='published'").fetchone() == (2,)
        assert database.execute("SELECT count(*) FROM effects WHERE json_extract(result_json,'$.schema')="
                                "'plaino.session.reconciliation/1' AND json_extract(result_json,'$.complete')=1").fetchone() == (1,)
        assert database.execute("SELECT effect_id,tool_call_json,result_json FROM effects WHERE turn_id=? ORDER BY rowid",
                                (turn["turn_id"],)).fetchall()[:1] == [
            row[0:1] + row[3:5] for row in before[1]["effects"] if row[1] == turn["turn_id"]]
        assert database.execute("SELECT count(*) FROM effects e JOIN turns t USING(turn_id) WHERE t.response_json IS NULL "
            "AND json_extract(e.result_json,'$.response.id')='job-7' "
            "AND json_extract(e.result_json,'$.response.status')='queued'").fetchone() == (1,)
    print(checked.stdout.decode().strip())
    print(resumed.stdout.decode())


CUTOFF_READBACK = """
import json
from plaino.providers import ProviderCapabilities, ResponsesProvider
from plaino.responses import ResponsesClient
from plaino.store import TurnStore
from plaino.stream_readback import inspect_stream_attempt, prepare_stream_reconciliation

path, endpoint, expected = sys.argv[1:]
client = ResponsesClient(endpoint, timeout=3)
adapter = ResponsesProvider(client, capabilities=ProviderCapabilities(outcome_inspection=True),
                            inspect=client.retrieve)
window = dict(limit=1, max_effects=3, max_bytes=100_000)
with TurnStore(path, read_only=True) as store:
    page = store.recovery_page("chat", **window)
    if not page["exhausted"]:
        window.update(after_id=page["next_after_id"], upper_id=page["upper_id"])
        page = store.recovery_page("chat", **window)
    turn, = page["rows"]
    model, = [effect for effect in turn["effects"] if effect["tool_call"]["type"] == "model_request"]
    receipt = inspect_stream_attempt(store, adapter, session_id="chat", turn_id=turn["turn_id"],
                                     effect_id=model["effect_id"], **window)
assert receipt.observation == json.loads(expected)
options = dict(readback_id="lookup-73", actor="operator", decision="allow_new_turn", **window)

def reject_cutoff(store):
    try:
        prepare_stream_reconciliation(store, receipt, **options)
    except ValueError as error:
        assert str(error) == "completed response declares incomplete details"
    else:
        raise AssertionError("Contradictory completion produced a draft")

with TurnStore(path, read_only=True) as store:
    reject_cutoff(store)
    assert receipt.observation == json.loads(expected)
    for details in ({}, [], False, 0, "", {"reason": "max_output_tokens"}):
        receipt.observation["incomplete_details"] = details
        reject_cutoff(store)
    del receipt.observation["incomplete_details"]
    draft = prepare_stream_reconciliation(store, receipt, **options)
    assert draft == {
        "session_id": "chat", "turn_id": turn["turn_id"],
        "effect_ids": [effect["effect_id"] for effect in turn["effects"] if effect["status"] == "unknown"],
        "provider": {"response_id": "resp-cut", "status": "completed", "readback_id": "lookup-73"},
        "publication": {"status": "not_published"},
        "authority": {"actor": "operator", "decision": "allow_new_turn"},
    }
    assert len(draft["effect_ids"]) == 2
    receipt.observation["incomplete_details"] = None
    assert prepare_stream_reconciliation(store, receipt, **options) == draft
    for status in ("failed", "cancelled"):
        receipt.observation["status"] = status
        assert prepare_stream_reconciliation(store, receipt, **options) == {
            **draft, "provider": {**draft["provider"], "status": status}}
"""


@pytest.fixture
def installed_stream_host(installed_cli):
    destination, target = installed_cli

    def installed(script, *args):
        bootstrap = (
            f"import sys, runpy; from pathlib import Path; sys.path.insert(0, {str(target)!r})\n"
            f"import plaino; assert Path(plaino.__file__).resolve().parent == Path({str(target / 'plaino')!r})\n"
        )
        return subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-W", "error", "-c", bootstrap + script, *args],
            cwd=destination, env={**os.environ, "CHAT_KEY": "loopback-test-key"}, input=b"",
            capture_output=True, timeout=15, check=False,
        )

    return installed


def test_installed_cutoff_lookup_cannot_draft_stream_completion(installed_stream_host, tmp_path):
    check_cutoff_lookup(installed_stream_host, tmp_path, seeded=True)


def test_installed_cutoff_on_first_stream(installed_stream_host, tmp_path):
    check_cutoff_lookup(installed_stream_host, tmp_path, seeded=False)


def check_cutoff_lookup(installed, tmp_path, *, seeded):
    state, rules = tmp_path / "chat.sqlite", tmp_path / "rules.sqlite"
    partial = stream_events("Use ")[:-1]
    partial[0]["response"]["id"] = "resp-cut"
    remote = completed("Use Python 3.14 for CI.", response_id="resp-cut")
    remote["incomplete_details"] = {"reason": "max_output_tokens"}
    baseline = stream_events("3.13")
    baseline[0]["response"]["id"] = baseline[-1]["response"]["id"] = "resp-baseline"
    streams = iter([baseline, partial, stream_events("3.14")] if seeded else [partial])

    def respond(handler):
        if handler.command == "GET":
            json_reply(remote)(handler)
        else:
            sse_reply(wire(next(streams)))(handler)

    def cli(*args):
        return installed("runpy.run_module('plaino.cli', run_name='__main__')", "--state", state, *args)

    def chat_records(path):
        with closing(sqlite3.connect(path)) as database:
            turns = database.execute("SELECT turn_id, response_json FROM turns WHERE session_id='chat' "
                                     "ORDER BY rowid").fetchall()
            effects = database.execute("SELECT effect_id, tool_call_json, result_json FROM effects "
                                       "WHERE turn_id=? ORDER BY rowid", (turns[-1][0],)).fetchall()
        return turns, effects

    question = "Which Python version should CI use?"
    current = "What version does the current project rule specify? Reply with the version only."
    with provider(respond) as (base, requests):
        endpoint = base + "/v1"
        chat = ["--model", "fixture-model", "--base-url", endpoint, "--anonymous", "--durable-stream",
                "--governing-state", rules, "--project-scope", "catalogue"]
        if seeded:
            adopt_cli_rule(rules, "Use Python 3.13")
            seed = cli(*chat, "Which version is the baseline?")
            assert seed.returncode == 0 and seed.stdout.splitlines() == [b"3.13"], seed.stderr
        adopt_cli_rule(rules, "Use Python 3.14")
        stopped = cli(*chat, question)
        assert (stopped.returncode, stopped.stdout) == (1, b"Use "), stopped.stderr
        assert b"displayed text is partial" in stopped.stderr
        before = saved_state_snapshot(state)
        turns, effects = chat_records(state)
        assert len(turns) == (2 if seeded else 1) and turns[-1][1] is None
        if seeded:
            assert json.loads(turns[0][1])["messages"][1] == {"role": "assistant", "content": "3.13"}
        model, publication, diagnostic = effects
        assert model[2] is publication[2] is None
        assert [json.loads(row[1])["type"] for row in effects] == [
            "model_request", "stream_publication", "stream_evidence"]
        arguments = json.loads(diagnostic[1])["arguments"]
        assert arguments["model_effect_id"] == model[0] and arguments["observation"]["raw_evidence"] == partial
        assert json.loads(diagnostic[2]) == {"type": "stream_evidence_recorded"}
        inspected = installed(CUTOFF_READBACK, state, endpoint, json.dumps(remote))
        assert inspected.returncode == 0 and not inspected.stdout and not inspected.stderr, inspected.stderr
        assert saved_state_snapshot(state) == before
        status = cli("--state-status", "--durable-stream")
        assert status.returncode == 0 and not status.stderr, status.stderr
        pending = json.loads(status.stdout)["turns"][-1]
        assert (pending["turn_id"], pending["status"]) == (turns[-1][0], "needs_reconciliation")
        assert [effect["effect_id"] for effect in pending["effects"] if effect["status"] == "unknown"] == [
            model[0], publication[0]]
        blocked = cli(*chat, "Continue the CI answer")
        assert (blocked.returncode, blocked.stdout) == (1, b"")
        assert b"retained outcomes require inspection; no work sent." in blocked.stderr
        assert saved_state_snapshot(state) == before
        post = ("POST", "/v1/responses")
        expected = [post] * len(turns) + [("GET", "/v1/responses/resp-cut")]
        assert [(item["method"], item["path"]) for item in requests] == expected
        if not seeded:
            return
        independent = cli(*chat, "--session-id", "independent", current)
        assert independent.returncode == 0 and not independent.stderr, independent.stderr
        assert independent.stdout.splitlines() == [b"3.14"]
        print(status.stdout.decode().rstrip())
        print(blocked.stderr.decode().rstrip(), file=sys.stderr)
        print(independent.stdout.decode().rstrip())
    assert [(item["method"], item["path"]) for item in requests] == expected + [post]
    seed_request, dropped, separate = [json.loads(item["body"]) for item in requests if item["method"] == "POST"]
    assert seed_request["instructions"] == "Use Python 3.13"
    assert dropped["instructions"] == "Use Python 3.14" and dropped["input"][-1]["content"][0]["text"] == question
    assert separate == {
        "model": "fixture-model", "stream": True, "instructions": "Use Python 3.14",
        "input": [{"role": "user", "content": [{"type": "input_text", "text": current}]}],
    }
    snapshot = Path(".state/atdd-cutoff-readback.sqlite")
    snapshot.parent.mkdir(exist_ok=True)
    with closing(sqlite3.connect(state)) as source, closing(sqlite3.connect(snapshot)) as saved:
        source.backup(saved)
        assert not saved.execute("SELECT 1 FROM effects WHERE json_extract(tool_call_json, '$.type') "
                                 "= 'stream_reconciliation'").fetchall()
        (answer,), = saved.execute("SELECT response_json FROM turns WHERE session_id='independent'").fetchall()
        assert json.loads(answer)["messages"] == [{"role": "user", "content": current},
                                                  {"role": "assistant", "content": "3.14"}]
    assert chat_records(snapshot) == (turns, effects)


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
