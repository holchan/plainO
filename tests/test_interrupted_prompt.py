"""Local journal selection and installed hosts against scripted loopback SSE."""

from contextlib import closing
from dataclasses import asdict
import json
import os
import sqlite3
import subprocess
import sys

import pytest

from plaino.authority import Authority
from plaino.context import Passage, Source
from plaino.conversation_context import ConversationBinding, prepare_conversation_context
from plaino.event_output import adapt_response_events
from plaino.grant_store import GrantStore
from plaino.interrupted_prompt import InterruptedPrompt, read_interrupted_prompt
from plaino.store import TurnStore
from plaino.streaming_store import DurableStreamingTurnError, DurableStreamingTurnRunner
from test_cli import installed_cli
from test_responses import provider, reply
from test_session import prepared_drafts
from test_streaming_store import counting_tools, events, tool_call, tool_stream, wire


WINDOW = dict(limit=1, max_effects=10, max_bytes=100_000, max_prompt_bytes=256)


@pytest.fixture
def installed(installed_cli, tmp_path):
    _, target = installed_cli

    def run(script, *args, status=0):
        bootstrap = f"import sys, runpy; sys.path.insert(0, {str(target)!r})\n"
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-W", "error", "-c", bootstrap + script, *args],
            cwd=tmp_path, input=b"", capture_output=True, timeout=20,
            env={**os.environ, "LOOPBACK_KEY": "local-fixture"},
        )
        assert result.returncode == status, (result.stdout, result.stderr)
        return result

    return run


READ = '''
from dataclasses import asdict
import json
from plaino.interrupted_prompt import read_interrupted_prompt
from plaino.store import TurnStore

path, turn_id, effect_id = sys.argv[1:]
with TurnStore(path, read_only=True) as store:
    question = read_interrupted_prompt(store, session_id="lost", turn_id=turn_id, effect_id=effect_id,
                                       limit=1, max_effects=10, max_bytes=100000, max_prompt_bytes=256)
print(json.dumps(asdict(question)))
'''


def disconnect(handler):
    body = wire([{"type": "response.output_text.delta", "item_id": "draft", "output_index": 0,
                  "content_index": 0, "delta": "Partial"}])
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream")
    handler.send_header("Content-Length", str(len(body) + 100))
    handler.end_headers()
    handler.wfile.write(body)
    handler.wfile.flush()
    handler.close_connection = True


def journal(path):
    with TurnStore(path, read_only=True) as store:
        assert store.messages("lost") == []
        turn, = store.recover("lost")
        assert turn["response"] is None and turn["status"] == "needs_reconciliation"
        return turn, store.events("lost")


def test_installed_reopen_unpublished_cli_prompt(installed, tmp_path):
    path = tmp_path / "questions.sqlite"
    question = "  Which Python? ☃ e\u0301  "

    def cli(*args, status=0):
        return installed("runpy.run_module('plaino.cli', run_name='__main__')", "--state", path,
                         "--session-id", "lost", *args, status=status)

    with provider(disconnect) as (base, requests):
        chat = ["--model", "fixture", "--base-url", base + "/v1", "--durable-stream",
                "--api-key-env", "LOOPBACK_KEY", "--timeout", "3"]
        dropped = cli(*chat, question, status=1)
        assert b"displayed text is partial" in dropped.stderr
        before = journal(path)
        status = json.loads(cli("--state-status").stdout)
        turn, = status["turns"]
        assert status["session_id"] == "lost" and turn["status"] == "needs_reconciliation"
        turn_id = turn["turn_id"]
        model, = [item for item in turn["effects"] if item["call_id"] == f"{turn_id}:model:0"]
        assert model["status"] == "unknown" and "Which Python" not in str(status)
        effect_id = model["effect_id"]
        recovered = json.loads(installed(READ, path, turn_id, effect_id).stdout)
        assert recovered == dict(session_id="lost", turn_id=turn_id, initial_effect_id=effect_id,
                                 effect_id=effect_id, text=question, source=None, start=None, end=None)
        refused = cli(*chat, "Another question", status=1)
        assert b"needs_reconciliation" in refused.stderr and b"no work sent" in refused.stderr
        assert journal(path) == before
    request, = requests
    assert (request["method"], request["path"]) == ("POST", "/v1/responses")
    assert json.loads(request["body"]) == {"model": "fixture", "stream": True,
                                          "input": [{"role": "user", "content": question}]}
    print(turn["status"], "one POST, no publication")


TOOL_HOST = '''
import hashlib
from pathlib import Path
from plaino.authority import Authority
from plaino.context import Passage, Source
from plaino.conversation_context import ConversationBinding, prepare_conversation_context
from plaino.file_tools import ScopedFiles
from plaino.grant_store import GrantStore
from plaino.responses import ResponsesClient
from plaino.session import ToolObservations
from plaino.store import TurnStore
from plaino.streaming_store import DurableStreamingTurnError, DurableStreamingTurnRunner
from plaino.tool_permissions import grant_permission
from plaino.world_tools import GrantSelection, WorldTool, WorldTools

base, mode = sys.argv[1:]
files = ScopedFiles(Path.cwd())
revision = "sha256:" + hashlib.sha256(b"3.12").hexdigest()
def check(path):
    assert path == "python.txt"

def read(path):
    check(path)
    with open("reads.txt", "a", encoding="ascii") as log:
        print(path, file=log)
    return {"python": files.read_file(path, revision, 0, 4, 4)["text"]}

schema = {"type": "object", "properties": {"path": {"type": "string"}},
          "required": ["path"], "additionalProperties": False}
tool = WorldTool("lookup", "Read Python selection", schema, "read", revision, check, read)
grants = GrantStore("grants.sqlite")
observations = ToolObservations()
with TurnStore("lost.sqlite") as store:
    tools = WorldTools(session_id="lost", store=store, grants=grants, tools=[tool],
                       select_grant=lambda call: GrantSelection("once", 1),
                       observations=observations, clock=lambda: 110)
    runner = DurableStreamingTurnRunner(ResponsesClient(base + "/v1", timeout=3), store,
                                       tools=tools, tool_observations=observations)
    if mode == "send":
        store.create_session("lost")
        permission = tools.proposal("lookup", {"path": "python.txt"})
        grants.create(grant_permission(permission, source="user", user_event_id="approval",
                                       grant_id="once", now=100, expires_at=200, one_use=True))
    question = "Which Python was selected?" if mode == "send" else "New question"
    authority = Authority("project")
    prepared = prepare_conversation_context(
        ConversationBinding("project", "lost", 0), authority=authority, model="fixture",
        recent=[Passage(Source("lost", "prior", "1", "user"), 0, 6, "Older?")],
        current_input=Passage(Source("lost", "draft", "7", "user"), 5, 5 + len(question), question),
        max_items=4, max_bytes=1000, max_request_bytes=10000)
    with tools.bind_stream(runner):
        try:
            runner.run("lost", question, model="fixture", prepared_context=prepared, authority=authority)
        except DurableStreamingTurnError as error:
            print(error.code)
        else:
            raise AssertionError("unexpected publication")
'''


def test_installed_question_after_followup_disconnect(installed, tmp_path):
    path = tmp_path / "lost.sqlite"
    (tmp_path / "python.txt").write_bytes(b"3.12")
    call = tool_call("read-1", "lookup", '{"path":"python.txt"}')

    def respond(handler):
        if len(requests) == 1:
            reply(handler, wire(tool_stream(call, identity="first")), media_type="text/event-stream")
        else:
            disconnect(handler)

    with provider(respond) as (base, requests):
        assert installed(TOOL_HOST, base, "send").stdout.strip() == b"stream_unknown"
        before = journal(path)
        turn = before[0]
        initial, marker, tool, admission, pending, diagnostic = turn["effects"]
        assert [item["status"] for item in turn["effects"]] == [
            "observed", "unknown", "observed", "observed", "unknown", "observed"]
        assert diagnostic["tool_call"]["arguments"]["observation"]["response_id"] is None
        grants = GrantStore(tmp_path / "grants.sqlite", read_only=True)
        receipts = grants.list_receipts("lost", max_receipts=2, max_bytes=10000)
        receipt, = receipts
        assert receipt == grants.get_receipt(tool["effect_id"], "read-1")
        assert (receipt.grant.grant_id, receipt.revision, receipt.grant.consumed_at) == ("once", 2, 110)
        recovered = json.loads(installed(READ, path, turn["turn_id"], pending["effect_id"]).stdout)
        assert recovered == dict(session_id="lost", turn_id=turn["turn_id"], text="Which Python was selected?",
                                 initial_effect_id=initial["effect_id"], effect_id=pending["effect_id"],
                                 source=dict(scope="lost", key="draft", revision="7", role="user"), start=5, end=31)
        assert installed(TOOL_HOST, base, "retry").stdout.strip() == b"needs_reconciliation"
        assert journal(path) == before
        assert grants.list_receipts("lost", max_receipts=2, max_bytes=10000) == receipts
        assert (tmp_path / "reads.txt").read_text(encoding="ascii").splitlines() == ["python.txt"]
    assert [(item["method"], item["path"]) for item in requests] == [("POST", "/v1/responses")] * 2
    first, followup = [json.loads(item["body"]) for item in requests]
    assert first["input"] == [
        {"role": "user", "content": [{"type": "input_text", "text": "Older?"}]},
        {"role": "user", "content": [{"type": "input_text", "text": "Which Python was selected?"}]},
    ]
    assert followup["previous_response_id"] == "first"
    assert followup["input"] == [{"type": "function_call_output", "call_id": "read-1",
                                  "output": '{"python":"3.12"}'}]
    print(recovered["text"], "two POSTs, one read, needs_reconciliation")


def _partial_turn(store, question="  Exact café e\u0301?  ", *, model="fixture", **options):
    class Partial:
        def stream(self, request):
            return (item for item in events()[:2])

    store.create_session("lost")
    runner = DurableStreamingTurnRunner(Partial(), store)
    with pytest.raises(DurableStreamingTurnError, match="stream_unknown") as interrupted:
        runner.run("lost", question, model=model, **options)
    return runner, interrupted.value.turn_id, interrupted.value.effect_id


def _read(store, turn_id, effect_id, **limits):
    options = {"session_id": "lost", **WINDOW, **limits}
    return read_interrupted_prompt(store, turn_id=turn_id, effect_id=effect_id, **options)


def test_local_projection_is_bounded_detached_and_rejects_other_records(tmp_path):
    path = tmp_path / "direct.sqlite"
    with TurnStore(path) as store:
        runner, turn_id, effect_id = _partial_turn(store)
        before = store.events("lost")
        question = _read(store, turn_id, effect_id)
        assert question == InterruptedPrompt("lost", turn_id, effect_id, effect_id,
                                             "  Exact café e\u0301?  ")
        assert question.source is question.start is question.end is None
        assert store.events("lost") == before and store.messages("lost") == []
        for selected_turn, selected_effect, limits in (
            ("not-this-turn", effect_id, {}), (turn_id, "not-this-attempt", {}),
            (turn_id, effect_id, {"max_prompt_bytes": len(question.text.encode()) - 1}),
            (turn_id, effect_id, {"max_prompt_bytes": True}),
            (turn_id, effect_id, {"session_id": "other"}),
            (turn_id, effect_id, {"after_id": 1}), (turn_id, effect_id, {"upper_id": 0}),
            (turn_id, effect_id, {"max_effects": 1}),
            (turn_id, effect_id, {"max_bytes": 1}),
        ):
            with pytest.raises(ValueError):
                _read(store, selected_turn, selected_effect, **limits)
        assert store.events("lost") == before
        runner.reconcile("lost", turn_id, {"operator": "inspect only"})
        with pytest.raises(ValueError):
            _read(store, turn_id, effect_id)


def test_local_projection_rejects_published_attempt_without_replay(tmp_path):
    path = tmp_path / "published.sqlite"

    class Complete:
        def stream(self, request):
            return (item for item in events())

    with TurnStore(path) as store:
        store.create_session("lost")
        result = DurableStreamingTurnRunner(Complete(), store).run("lost", "Already answered?", model="fixture")
        turn, = store.recover("lost")
        effect, = [item for item in turn["effects"] if item["tool_call"]["type"] == "model_request"]
        assert result.publication and store.messages("lost")
        before = store.events("lost")
        with pytest.raises(ValueError):
            _read(store, result.turn_id, effect["effect_id"])
        assert store.events("lost") == before


def test_governed_question_returns_only_its_retained_source_and_range(tmp_path):
    path = tmp_path / "governed.sqlite"
    question = "  Which release? ☃  "
    authority = Authority("project")
    prepared = prepare_conversation_context(
        ConversationBinding("project", "lost", authority.revision), authority=authority,
        recent=[Passage(Source("lost", "prior", "current-9", "user"), 12, 12 + len(question), question)],
        current_input=Passage(Source("lost", "draft", "current-9", "user"), 12, 12 + len(question), question),
        model="fixture", max_items=3, max_bytes=1000, max_request_bytes=10000)

    with TurnStore(path) as store:
        _, turn_id, effect_id = _partial_turn(store, question, prepared_context=prepared, authority=authority)
        selected = _read(store, turn_id, effect_id)
        assert selected.text == question
        assert selected.source == Source("lost", "draft", "current-9", "user")
        assert (selected.start, selected.end) == (12, 12 + len(question))
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("UPDATE turns SET request_json=json_set(request_json, "
                   "'$.context.provenance[1].source.key', 'prior')")
    with TurnStore(path, read_only=True) as store, pytest.raises(ValueError):
        _read(store, selected.turn_id, selected.effect_id)


def test_followup_requires_one_consistent_stream_and_continuable_dispatches(tmp_path):
    path, log = tmp_path / "followup.sqlite", tmp_path / "appended.txt"
    tools, observations = counting_tools(log)
    batch = tool_stream({"id": "metadata"}, tool_call("ok", "append", '{"value":"once"}'),
                        tool_call("refused", "append", "{}"))
    rounds = iter([batch, events()[:1]])

    class Client:
        def stream(self, request):
            yield from next(rounds)

    with TurnStore(path) as store:
        store.create_session("lost")
        runner = DurableStreamingTurnRunner(Client(), store, tools=tools, tool_observations=observations)
        with pytest.raises(DurableStreamingTurnError, match="stream_unknown") as interrupted:
            runner.run("lost", "Question?")
        turn_id, effect_id = interrupted.value.turn_id, interrupted.value.effect_id
        model, _, completed, refused, pending, _ = store.recover("lost")[0]["effects"]
        assert pending["effect_id"] == effect_id and log.read_text() == "once\n"
        assert refused["result"]["dispatch"]["phase"] == "failed"
        assert refused["result"]["dispatch"]["handler_started"] is False
        assert _read(store, turn_id, effect_id).text == "Question?"
    with closing(sqlite3.connect(path)) as db:
        for effect, field, replacement in (
            (model, "raw_evidence[0].response.id", "other"),
            (model, "raw_evidence[0].response_id", "other"),
            (model, "output_events[0].event.reference.turn", "foreign"),
            (model, "output_events[1].event.reference.origin", effect_id),
            (completed, "dispatch.phase", "failed"),
            (completed, "dispatch.handler_started", 1),
            (refused, "dispatch.phase", "completed"),
            (pending, "previous_response_id", "other"),
        ):
            column = "tool_call_json" if effect is pending else "result_json"
            key = "$.arguments." + field if effect is pending else "$." + field
            with db:
                db.execute(f"UPDATE effects SET {column}=json_set({column}, ?, json(?)) WHERE effect_id=?",
                           (key, json.dumps(replacement), effect["effect_id"]))
            with TurnStore(path, read_only=True) as store, pytest.raises(ValueError):
                _read(store, turn_id, effect_id)
            with db:
                original = effect["tool_call" if effect is pending else "result"]
                db.execute(f"UPDATE effects SET {column}=? WHERE effect_id=?",
                           (json.dumps(original), effect["effect_id"]))
        for kind in ("custom_tool_call", "message"):
            batch[-1]["response"]["output"][0]["type"] = kind
            adapted = adapt_response_events(batch, response_id="tool-response", turn=turn_id, origin=model["effect_id"])
            result = dict(model["result"], raw_evidence=batch, output_events=[asdict(event) for event in adapted])
            with db:
                db.execute("UPDATE effects SET result_json=? WHERE effect_id=?", (json.dumps(result), model["effect_id"]))
            with TurnStore(path, read_only=True) as store, pytest.raises(ValueError):
                _read(store, turn_id, effect_id)


def test_reject_corrupt_provenance_attempt_and_fence_without_quoting_evidence(tmp_path):
    path = tmp_path / "damaged.sqlite"
    prepared, authority = prepared_drafts(session="lost")

    with TurnStore(path) as store:
        _, turn_id, effect_id = _partial_turn(store, "Where do drafts go?", model="example-model",
                                              prepared_context=prepared, authority=authority)
        assert _read(store, turn_id, effect_id).text == "Where do drafts go?"
    with closing(sqlite3.connect(path)) as db:
        for field, replacement in (
            ("binding.session_scope", "foreign"), ("origins[3]", "current_input"),
            ("provenance[3].source.role", "assistant"),
            ("provenance[5].source.role", "assistant"), ("provenance[5].source.scope", "other"),
            ("provenance[5].request_path[1]", 2), ("provenance[5].request_start", False),
            ("provenance[5].end", 20), ("request.input[4].content[0].text", "Earlier?"),
        ):
            with db:
                db.execute("UPDATE turns SET request_json=(SELECT payload_json FROM events "
                           "WHERE turn_id=? AND kind='proposal') WHERE turn_id=?", (turn_id, turn_id))
                db.execute("UPDATE turns SET request_json=json_set(request_json, ?, json(?))",
                           ("$.context." + field, json.dumps(replacement)))
            with TurnStore(path, read_only=True) as store, pytest.raises(ValueError) as rejected:
                _read(store, turn_id, effect_id)
            assert str(rejected.value) == "No matching interrupted prompt in recovery page", field
