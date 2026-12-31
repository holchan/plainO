from collections import UserDict
from collections.abc import Mapping
from contextlib import closing
from copy import deepcopy
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer
import inspect
import json
from pathlib import Path
import pickle
import sqlite3
import subprocess
import sys
from threading import Thread
import traceback
from unittest.mock import Mock

import pytest

from plaino.recovery import (
    EffectAttempt,
    EffectClassification,
    EffectObservation,
    EffectRecord,
    PublishedOutcome,
    ReadbackEvidence,
    RecoveryAction,
    RecoveryDecision,
    RecoveryPlan,
    TurnRecord,
    classify_effect,
    inspect_pending_dispatch,
    plan_recovery,
    plan_turn_recovery,
)
from plaino.store import TurnStore


def _run_writes(base):
    from contextlib import nullcontext
    from pathlib import Path
    from plaino.grant_store import GrantStore
    from plaino.responses import ResponsesClient
    from plaino.session import ToolObservations, TurnError, TurnRunner
    from plaino.store import TurnStore
    from plaino.streaming_store import DurableStreamingTurnError, DurableStreamingTurnRunner
    from plaino.tool_permissions import grant_permission
    from plaino.world_tools import GrantSelection, WorldTool, WorldTools

    def append(path, line):
        assert path == "writes.txt" and line == session
        with Path(path).open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(line + "\n")
        raise TimeoutError("lost acknowledgement")

    definition = WorldTool("append", "Append a line", {
        "type": "object", "properties": {"path": {"type": "string"}, "line": {"type": "string"}},
        "required": ["path", "line"], "additionalProperties": False,
    }, "write", "scratch-log-v1", lambda path, line: None, append)
    grants = GrantStore("grants.sqlite")
    with TurnStore("dispatch.sqlite") as store:
        for session, call_id in (("direct", "write-d"), ("stream", "write-s")):
            store.create_session(session)
            observations = ToolObservations()
            tools = WorldTools(session_id=session, store=store, grants=grants, tools=[definition],
                               observations=observations, clock=lambda: 110,
                               select_grant=lambda call: GrantSelection(call_id, 1) if call["call_id"] == call_id else None)
            scope = tools.proposal("append", {"path": "writes.txt", "line": session})
            grants.create(grant_permission(scope, source="user", user_event_id="approve-" + session,
                                           grant_id=call_id, now=100, expires_at=200))
            runner_type = TurnRunner if session == "direct" else DurableStreamingTurnRunner
            runner = runner_type(ResponsesClient(base, timeout=5), store=store, tools=tools,
                                 tool_observations=observations)
            try:
                with tools.bind_stream(runner) if session == "stream" else nullcontext():
                    runner.run(session, "Append " + session, max_tool_rounds=1)
            except (TurnError, DurableStreamingTurnError) as error:
                assert error.code == "needs_reconciliation", error.code
            else:
                raise AssertionError("lost acknowledgement allowed publication")


def _read_writes(base):
    import json
    from pathlib import Path
    from plaino.grant_store import GrantStore
    from plaino.recovery import inspect_pending_dispatch
    from plaino.responses import ResponsesClient
    from plaino.session import TurnError, TurnRunner
    from plaino.store import TurnStore
    from plaino.streaming_store import DurableStreamingTurnError, DurableStreamingTurnRunner

    reports = {}
    grants = GrantStore("grants.sqlite", read_only=True)
    with TurnStore("dispatch.sqlite", read_only=True) as store:
        pending = store.unobserved_page(limit=4, max_metadata_bytes=2048)
        assert pending["exhausted"] and len(pending["rows"]) == 3
        for locator in pending["rows"]:
            session, position = locator["session_id"], locator["turn_position"]
            row, = store.recovery_page(session, limit=1, after_id=position - 1, upper_id=position,
                                       max_effects=5, max_bytes=65536)["rows"]
            assert row["id"] == position and row["turn_id"] == locator["turn_id"]
            assert row["response"] is None and store.messages(session) == []
            effect, = [item for item in row["effects"] if item["effect_id"] == locator["effect_id"]]
            assert effect["result"] is None and effect["status"] == "unknown"
            if effect["tool_call"]["type"] == "stream_publication":
                assert session == "stream" and locator["call_id"] == row["turn_id"] + ":publication"
                try:
                    inspect_pending_dispatch(row, session_id=session, turn_id=locator["turn_id"],
                                             effect_id=locator["effect_id"], max_effects=5)
                except ValueError:
                    pass
                else:
                    raise AssertionError("publication was accepted as a function dispatch")
                continue
            report = inspect_pending_dispatch(row, session_id=session, turn_id=locator["turn_id"],
                                              effect_id=locator["effect_id"], max_effects=len(row["effects"]))
            assert report.session_id == session and report.turn_id == row["turn_id"]
            assert report.effect_id == effect["effect_id"] and report.call_id == locator["call_id"]
            assert report.tool_call == effect["tool_call"] and report.tool_call["name"] == "append"
            assert report.tool_call["provider"] == {"trace": [session, 7]}
            assert report.tool_call["arguments"] == '{ "path":"writes.txt", "line": "' + session + '" }'
            assert report.action == "await_readback" and report.handler_started is True and report.phase == "failed"
            assert report.output["type"] == "function_call_output" and report.output["call_id"] == report.call_id
            error = json.loads(report.output["output"])["error"]
            assert error["code"] == "handler_error" and error["exception_type"] == "TimeoutError"
            diagnostic, = [item for item in row["effects"] if item["tool_call"]["type"] == "dispatch_observation"]
            assert report.diagnostic_effect_id == diagnostic["effect_id"] and report.diagnostic == diagnostic["result"]
            assert ("dispatch" in report.diagnostic) == (session == "stream")
            assert grants.get_receipt(report.effect_id, report.call_id).grant.grant_id == report.call_id
            reports[session] = report
    assert set(reports) == {"direct", "stream"}
    targets = [json.loads(report.tool_call["arguments"]) for report in reports.values()]
    assert {target["path"] for target in targets} == {"writes.txt"}
    lines = Path(targets[0]["path"]).read_text(encoding="utf-8").splitlines()
    assert lines == [target["line"] for target in targets] == ["direct", "stream"]
    with TurnStore("dispatch.sqlite") as store:
        for session, runner in (("direct", TurnRunner), ("stream", DurableStreamingTurnRunner)):
            before = store.events(session)
            try:
                runner(ResponsesClient(base, timeout=5), store=store).run(session, "New prompt")
            except (TurnError, DurableStreamingTurnError) as error:
                assert error.code == "needs_reconciliation"
            else:
                raise AssertionError("reentry was not blocked")
            assert store.events(session) == before
    print(json.dumps({"calls": {key: report.call_id for key, report in reports.items()}, "readbacks": len(lines)}))


def test_inspect_pending_dispatch_crash_before_terminal_stays_unknown(tmp_path):
    program = r"""
import os
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from plaino.session import ToolObservations, TurnRunner
from plaino.store import TurnStore
from plaino.tools import ToolRegistry

class Provider:
    def create(self, payload):
        return {"id": "fixture", "status": "completed", "output": [
            {"type": "function_call", "call_id": "crashed", "name": "write", "arguments": "{}"}]}

def write():
    Path("changed.txt").write_bytes(b"applied")
    os._exit(43)

observations = ToolObservations()
registry = ToolRegistry(observe=observations)
registry.register("write", "Write one file", {"type": "object", "properties": {}}, write)
with TurnStore("crash.sqlite") as store:
    store.create_session("chat")
    TurnRunner(Provider(), tools=registry, store=store, tool_observations=observations).run("chat", "Write")
"""
    package_root = Path(sys.modules[TurnStore.__module__].__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, "-I", "-B", "-W", "error", "-", package_root], input=program,
                            cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert result.returncode == 43, result.stdout + result.stderr
    with TurnStore(tmp_path / "crash.sqlite", read_only=True) as store:
        locator, = store.unobserved_page(limit=2, max_metadata_bytes=1024)["rows"]
        row, = store.recovery_page("chat", limit=1, max_effects=2, max_bytes=16384)["rows"]
        report = inspect_pending_dispatch(row, session_id="chat", turn_id=locator["turn_id"],
                                          effect_id=locator["effect_id"], max_effects=2)
        assert report.call_id == locator["call_id"] == "crashed"
        assert report.action == "await_readback"
        assert report.handler_started is None and report.phase is None and report.output is None
        assert report.diagnostic_effect_id is None and report.diagnostic is None
        assert report.diagnostic_status is None
    assert (tmp_path / "changed.txt").read_bytes() == b"applied"


@pytest.fixture
def pending_dispatch_row(tmp_path):
    call = {"type": "function_call", "call_id": "write-1", "name": "append",
            "arguments": '{ "line": "private-marker" }', "provider": {"trace": [7]}}
    outcome = {"type": "function_call_output", "call_id": "write-1", "output": "{}"}
    terminal = {"phase": "failed", "handler_started": True, "result": outcome,
                "call": {key: call[key] for key in ("call_id", "name", "arguments")}}
    diagnostic = {"result": outcome, "dispatch": terminal}
    with TurnStore(tmp_path / "records.sqlite") as store:
        store.create_session("chat")
        store.begin_turn("chat", "turn", {})
        store.record_attempt("turn", "edit", call)
        store.record_attempt("turn", "diagnostic", {
            "type": "dispatch_observation", "call_id": "turn:dispatch:edit", "name": "tools.dispatch.observation",
            "arguments": {"effect_id": "edit", "observation": diagnostic},
        })
        store.record_observation("turn", "diagnostic", diagnostic)
        row, = store.recovery_page("chat", limit=1, max_effects=2, max_bytes=4096)["rows"]
    return row


def test_pending_dispatch_detaches_evidence_and_keeps_generic_alias_protection(pending_dispatch_row):
    row = pending_dispatch_row
    report = inspect_pending_dispatch(row, session_id="chat", turn_id="turn", effect_id="edit", max_effects=2)
    expected = deepcopy(row)
    report.tool_call["provider"]["trace"].append(8)
    report.diagnostic["dispatch"]["call"]["arguments"] = "changed"
    report.output["output"] = "changed"
    assert row == expected
    assert report.diagnostic["dispatch"]["result"]["output"] == "{}"
    with pytest.raises(ValueError, match="ambiguous recovery fields"):
        TurnRecord.from_mapping(row)


def test_pending_dispatch_distinguishes_admission_from_conflicting_link(pending_dispatch_row):
    row = pending_dispatch_row
    admission = {"type": "world_admission", "name": "world.admission", "call_id": "admission",
                 "arguments": {"effect_id": "edit"}}
    row["effects"].append({"effect_id": "receipt", "call_id": "admission", "tool_call": admission,
                           "status": "observed", "result": {"accepted": True}})
    selection = dict(session_id="chat", turn_id="turn", effect_id="edit", max_effects=3)
    report = inspect_pending_dispatch(row, **selection)
    assert report.diagnostic_effect_id == "diagnostic" and report.action == "await_readback"
    row["effects"].pop(1)
    missing = inspect_pending_dispatch(row, **selection)
    assert missing.diagnostic_status is missing.handler_started is None
    admission["name"] = "tools.dispatch.observation"
    with pytest.raises(ValueError, match="mismatched dispatch observation"):
        inspect_pending_dispatch(row, **selection)


def test_pending_dispatch_accepts_direct_terminal_metadata(pending_dispatch_row):
    row = deepcopy(pending_dispatch_row)
    diagnostic = row["effects"][1]
    terminal = diagnostic["result"]["dispatch"]
    terminal["call"].update(id="host-item", status="host-metadata", metadata={"host": True})
    diagnostic["result"] = terminal
    diagnostic["tool_call"]["arguments"]["observation"] = deepcopy(terminal)

    report = inspect_pending_dispatch(row, session_id="chat", turn_id="turn", effect_id="edit", max_effects=2)

    assert report.call_id == "write-1"
    assert report.diagnostic["call"]["metadata"] == {"host": True}
    assert report.output == terminal["result"]
    assert report.diagnostic_status == "observed"


@pytest.mark.parametrize("streamed", [False, True])
def test_pending_dispatch_identifies_unobserved_diagnostic(pending_dispatch_row, streamed):
    row = pending_dispatch_row
    diagnostic = row["effects"][1]
    if not streamed:
        diagnostic["tool_call"]["arguments"]["observation"] = diagnostic["result"]["dispatch"]
    diagnostic.update(status="unknown", result=None)
    original = deepcopy(row)

    report = inspect_pending_dispatch(row, session_id="chat", turn_id="turn", effect_id="edit", max_effects=2)

    assert report.tool_call == original["effects"][0]["tool_call"]
    assert report.diagnostic_effect_id == "diagnostic" and report.diagnostic_status == "unknown"
    assert report.action == "await_readback"
    assert report.diagnostic is report.phase is report.handler_started is report.output is None
    report.tool_call["provider"]["trace"].append(8)
    assert row == original


@pytest.mark.parametrize("defect", ["link", "identity", "duplicate", "call", "name", "arguments",
                                  "result", "pair", "shape", "status", "missing_result", "null_observation",
                                  "boolean", "terminal"])
def test_pending_dispatch_rejects_conflicting_unobserved_diagnostic(pending_dispatch_row, defect):
    row = pending_dispatch_row
    effect, diagnostic = row["effects"]
    arguments = diagnostic["tool_call"]["arguments"]
    terminal = arguments["observation"]["dispatch"]
    diagnostic.update(status="unknown", result=None)
    if defect == "link":
        arguments["effect_id"] = "private-marker"
    elif defect == "identity":
        diagnostic["call_id"] = diagnostic["tool_call"]["call_id"] = "turn:dispatch:private-marker"
    elif defect == "duplicate":
        row["effects"].append(dict(diagnostic, effect_id="private-marker"))
    elif defect in ("call", "name", "arguments"):
        terminal["call"]["call_id" if defect == "call" else defect] = "private-marker"
    elif defect == "result":
        terminal["result"]["call_id"] = "private-marker"
    elif defect == "pair":
        arguments["observation"]["result"]["output"] = "private-marker"
    elif defect == "shape":
        arguments["observation"].pop("result")
    elif defect == "status":
        diagnostic["status"] = "observed"
    elif defect == "missing_result":
        diagnostic.pop("result")
    elif defect == "boolean":
        terminal["handler_started"] = 1
    elif defect == "terminal":
        terminal.update(phase="completed", handler_started=False)
    else:
        arguments["observation"] = None
    original = deepcopy(row)
    with pytest.raises(ValueError) as caught:
        inspect_pending_dispatch(row, session_id="chat", turn_id="turn", effect_id="edit", max_effects=3)
    assert "private-marker" not in "".join(traceback.format_exception(caught.value))
    assert row == original and effect["result"] is None
    print("conflict rejected; lookup still unknown")


def test_pending_dispatch_enforces_effect_budget_on_snapshot(pending_dispatch_row):
    row = deepcopy(pending_dispatch_row)
    row["effects"].append({
        "effect_id": "extra", "call_id": "extra", "status": "observed",
        "tool_call": {"type": "model_request", "call_id": "extra", "name": "model", "arguments": "{}"},
        "result": {},
    })
    with pytest.raises(ValueError, match="max_effects"):
        inspect_pending_dispatch(row, session_id="chat", turn_id="turn", effect_id="edit", max_effects=2)

    class MisreportingEffects(list):
        def __len__(self):
            return 2

    rejected = dict(row, effects=MisreportingEffects(row["effects"]))
    with pytest.raises(TypeError, match="effects array"):
        inspect_pending_dispatch(rejected, session_id="chat", turn_id="turn", effect_id="edit", max_effects=2)

@pytest.mark.parametrize("defect", ["wrong_link", "wrong_call_key", "conflicting_record", "changed_arguments",
                                    "changed_result_id", "stream_result_disagrees", "not_boolean",
                                    "impossible_terminal", "unsupported_shape", "duplicate"])
def test_pending_dispatch_rejects_corrupted_diagnostics(pending_dispatch_row, defect):
    row = pending_dispatch_row
    effect, diagnostic = row["effects"]
    arguments = diagnostic["tool_call"]["arguments"]
    result = diagnostic["result"]
    terminal = result["dispatch"]
    if defect == "wrong_link":
        arguments["effect_id"] = "other-effect"
    elif defect == "wrong_call_key":
        diagnostic["call_id"] = diagnostic["tool_call"]["call_id"] = "turn:dispatch:other-effect"
    elif defect == "conflicting_record":
        arguments["observation"]["dispatch"]["handler_started"] = False
    elif defect == "changed_arguments":
        terminal["call"]["arguments"] = json.dumps(json.loads(effect["tool_call"]["arguments"]))
    elif defect == "changed_result_id":
        result["result"]["call_id"] = terminal["result"]["call_id"] = "other-call"
    elif defect == "stream_result_disagrees":
        result["result"]["output"] = "null"
    elif defect == "not_boolean":
        terminal["handler_started"] = 1
    elif defect == "impossible_terminal":
        terminal.update(phase="completed", handler_started=False)
    elif defect == "unsupported_shape":
        result.pop("result")
    else:
        row["effects"].append(dict(diagnostic, effect_id="duplicate-diagnostic"))
    if defect != "conflicting_record":
        arguments["observation"] = deepcopy(result)
    with pytest.raises(ValueError) as caught:
        inspect_pending_dispatch(row, session_id="chat", turn_id="turn", effect_id="edit", max_effects=3)
    assert "private-marker" not in "".join(traceback.format_exception(caught.value))
    assert effect["result"] is None


@pytest.mark.parametrize("diagnostic_status", ["observed", "unknown"])
def test_pending_dispatch_rejects_stale_identity_and_inadmissible_rows(pending_dispatch_row, diagnostic_status):
    row = pending_dispatch_row
    if diagnostic_status == "unknown":
        row["effects"][1].update(status="unknown", result=None)
    selection = dict(session_id="chat", turn_id="turn", effect_id="edit", max_effects=2)
    for changes in ({"session_id": "other"}, {"turn_id": "other"}, {"effect_id": "diagnostic"},
                    {"effect_id": "  "}, {"effect_id": "\ud800"}, {"max_effects": 1}, {"max_effects": True}):
        with pytest.raises(ValueError):
            inspect_pending_dispatch(row, **(selection | changes))
    with pytest.raises(ValueError, match="unpublished"):
        inspect_pending_dispatch(dict(row, response={}), **selection)
    row = dict(row, effects=row["effects"][:1])
    for fields in ({"name": "responses.create"}, {"arguments": {}}, {"call_id": "other"}):
        invalid = deepcopy(row)
        invalid["effects"][0]["tool_call"].update(fields)
        with pytest.raises(ValueError):
            inspect_pending_dispatch(invalid, **selection)
    for kind in ("model_request", "stream_publication", "world_admission"):
        changed = deepcopy(row)
        changed["effects"][0]["tool_call"]["type"] = kind
        with pytest.raises(ValueError):
            inspect_pending_dispatch(changed, **selection)
    settled = deepcopy(row)
    settled["effects"][0].update(status="observed", result={})
    with pytest.raises(ValueError):
        inspect_pending_dispatch(settled, **selection)
    nested = None
    for _ in range(65):
        nested = [nested]
    with pytest.raises(ValueError, match="JSON depth limit"):
        inspect_pending_dispatch(dict(row, extra=nested), **selection)
    with pytest.raises(ValueError, match="JSON node limit"):
        inspect_pending_dispatch(dict(row, extra=[None] * 200_000), **selection)


def _interrupt_lookup_diagnostics(base):
    from contextlib import closing
    import json
    import sqlite3
    from plaino.responses import ResponsesClient
    from plaino.session import ToolObservations, TurnError, TurnRunner
    from plaino.store import TurnStore
    from plaino.streaming_store import DurableStreamingTurnError, DurableStreamingTurnRunner
    from plaino.tools import ToolRegistry

    with TurnStore("order.sqlite") as store:
        for session in ("json", "sse"):
            store.create_session(session)
    with closing(sqlite3.connect("order.sqlite")) as database, database:
        database.executescript("""
            CREATE TRIGGER interrupt_diagnostic BEFORE UPDATE OF result_json ON effects
            WHEN json_extract(OLD.tool_call_json, '$.type') = 'dispatch_observation'
            BEGIN SELECT RAISE(ABORT, 'diagnostic result interrupted'); END;
        """)
    evidence = {}
    for session, runner_type in (("json", TurnRunner), ("sse", DurableStreamingTurnRunner)):
        def lookup(order):
            assert type(order) is int and order == 42
            with Path("handlers.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"session": session, "order": order}) + "\n")
            raise TimeoutError("lookup needs independent readback")

        observations = ToolObservations()
        registry = ToolRegistry(observe=observations)
        registry.register("lookup", "Look up an order", {
            "type": "object", "properties": {"order": {"type": "integer"}}, "required": ["order"],
            "additionalProperties": False,
        }, lookup)
        with TurnStore("order.sqlite") as store:
            runner = runner_type(ResponsesClient(base, timeout=5), store=store, tools=registry,
                                 tool_observations=observations)
            try:
                runner.run(session, "Look up order 42", max_tool_rounds=1)
            except (TurnError, DurableStreamingTurnError):
                pass
            else:
                raise AssertionError("interrupted diagnostic allowed publication")
            events = observations.events()
            assert [event["phase"] for event in events] == ["attempted", "failed"]
            assert events[-1]["handler_started"] is True
            locators = store.unobserved_page(limit=10, max_metadata_bytes=8192)["rows"]
            locator, = [item for item in locators if item["session_id"] == session
                        and item["call_id"] == "read-" + session]
            row, = store.recovery_page(session, limit=1, max_effects=4, max_bytes=65536)["rows"]
            diagnostic, = [effect for effect in row["effects"]
                           if effect["tool_call"]["type"] == "dispatch_observation"]
            assert diagnostic["status"] == "unknown" and diagnostic["result"] is None
            attempted = diagnostic["tool_call"]["arguments"]["observation"]
            assert (attempted["dispatch"] if session == "sse" else attempted) == events[-1]
            evidence[session] = {"locator": locator, "row": row, "callbacks": events}
    Path("evidence.json").write_text(json.dumps(evidence), encoding="utf-8")


def _inspect_lookup_diagnostics(base):
    import json
    from plaino.recovery import inspect_pending_dispatch
    from plaino.store import TurnStore

    evidence = json.loads(Path("evidence.json").read_text(encoding="utf-8"))
    with TurnStore("order.sqlite", read_only=True) as store:
        for session in ("json", "sse"):
            original = evidence[session]
            locator = original["locator"]
            row, = store.recovery_page(session, limit=1, max_effects=4, max_bytes=65536)["rows"]
            assert row == original["row"]
            report = inspect_pending_dispatch(row, session_id=session, turn_id=locator["turn_id"],
                                              effect_id=locator["effect_id"], max_effects=4)
            assert store.read_pending_dispatch(locator, max_effects=4, max_bytes=4096) == report
            call = {"type": "function_call", "name": "lookup", "call_id": "read-" + session,
                    "arguments": '{ "order":42 }', "id": "item-" + session, "status": "completed"}
            assert report.tool_call == call and report.call_id == locator["call_id"]
            assert (report.session_id, report.turn_id, report.effect_id) == (
                session, locator["turn_id"], locator["effect_id"])
            diagnostic, = [effect for effect in row["effects"]
                           if effect["tool_call"]["type"] == "dispatch_observation"]
            assert report.diagnostic_effect_id == diagnostic["effect_id"] != report.effect_id
            assert report.diagnostic_status == "unknown" and report.action == "await_readback"
            assert report.diagnostic is report.phase is report.handler_started is report.output is None
            report.tool_call["arguments"] = "changed"
            assert row == original["row"]
    print("read-json read-sse order=42 diagnostic=unknown action=await_readback")


def test_installed_inspect_dispatch_after_diagnostic_rollback(tmp_path):
    root = Path(__file__).resolve().parents[1]
    wheels, target = tmp_path / "wheels", tmp_path / "installed"
    requests = []

    class Provider(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, request))
            session = "sse" if request["stream"] else "json"
            output = [{"type": "function_call", "name": "lookup", "call_id": "read-" + session,
                       "arguments": '{ "order":42 }', "id": "item-" + session, "status": "completed"}]
            if not request.get("tools"):
                output = [{"type": "message", "role": "assistant", "status": "completed",
                           "content": [{"type": "output_text", "text": "3.14"}]}]
            response = {"id": "resp-" + str(len(requests)), "status": "completed", "output": output}
            body = json.dumps(response).encode()
            if request["stream"]:
                events = [{"type": "response.created", "response": {"id": response["id"], "status": "in_progress"}},
                          {"type": "response.completed", "response": response}]
                body = "".join("data: " + json.dumps(event) + "\n\n" for event in events).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream" if request["stream"] else "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    def run(*arguments, program=None, expected=0):
        environment = dict(__import__("os").environ, OPENAI_API_KEY="loopback-test-key")
        result = subprocess.run([sys.executable, "-B", "-I", *map(str, arguments)], cwd=tmp_path,
                                input=program, capture_output=True, text=True, encoding="utf-8",
                                timeout=90, env=environment)
        assert result.returncode == expected, result.stdout + result.stderr
        return result

    run("-m", "pip", "wheel", "--no-index", "--no-cache-dir", "--no-deps", "--no-build-isolation",
        "--wheel-dir", wheels, root)
    wheel, = wheels.glob("*.whl")
    run("-m", "pip", "install", "--no-index", "--no-cache-dir", "--no-deps", "--target", target, wheel)
    bootstrap = """
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import plaino.recovery
assert Path(plaino.recovery.__file__).resolve().is_relative_to(sys.argv[1])
assert not Path.cwd().resolve().is_relative_to(sys.argv[2])
"""

    def host(function, base):
        return run("-S", "-W", "error", "-", target, root, base,
                   program=bootstrap + inspect.getsource(function) + f"\n{function.__name__}(sys.argv[3])\n")

    def cli(base, session, *arguments, expected=0):
        return run("-S", "-W", "error", "-", target, root, "--base-url", base, "--model", "loopback",
                   "--state", "order.sqlite", "--session-id", session, *arguments, expected=expected,
                   program=bootstrap + "\nfrom plaino.cli import main\nraise SystemExit(main(sys.argv[3:]))\n")

    def snapshot():
        with closing(sqlite3.connect((tmp_path / "order.sqlite").as_uri() + "?mode=ro", uri=True)) as database:
            return {table: database.execute(f"SELECT * FROM {table} ORDER BY rowid").fetchall()
                    for table in ("sessions", "turns", "effects", "events", "messages")}

    with HTTPServer(("127.0.0.1", 0), Provider) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_port}/v1"
            host(_interrupt_lookup_diagnostics, base)
            before = snapshot()
            files = {name: (tmp_path / name).read_bytes() for name in ("evidence.json", "handlers.jsonl")}
            assert [json.loads(line) for line in files["handlers.jsonl"].splitlines()] == [
                {"session": "json", "order": 42}, {"session": "sse", "order": 42}]
            inspected = host(_inspect_lookup_diagnostics, base)
            assert "read-json read-sse order=42 diagnostic=unknown action=await_readback" in inspected.stdout
            print(inspected.stdout, end="")
            for session in ("json", "sse"):
                status = cli(base, session, "--state-status", "--durable-stream")
                assert "needs_reconciliation" in status.stdout
                fenced = cli(base, session, "--durable-stream", "Look up order 42 again", expected=1)
                assert "retained outcomes require inspection; no work sent" in fenced.stderr
                print(fenced.stderr, file=sys.stderr, end="")
            assert len(requests) == 2 and snapshot() == before
            answer = cli(base, "ordinary", "--instructions", "Current Python is 3.14. Reply with the version only.",
                         "What is the current Python version?")
            assert answer.stdout.strip() == "3.14"
            print(answer.stdout, end="")
            after = snapshot()
            turn_ids = {row[0] for row in before["turns"]}
            for table in ("turns", "effects", "events", "messages"):
                owners = turn_ids if table == "effects" else {"json", "sse"}
                assert [row for row in after[table] if row[1] in owners] == before[table]
            assert all((tmp_path / name).read_bytes() == value for name, value in files.items())
        finally:
            server.shutdown()
            thread.join()
    assert [path for path, _ in requests] == ["/v1/responses"] * 3
    assert [body["stream"] for _, body in requests] == [False, True, False]
    for _, request in requests[:2]:
        assert request["tools"][0]["name"] == "lookup"
    ordinary = requests[-1][1]
    assert not ordinary.get("tools") and "previous_response_id" not in ordinary
    assert ordinary["instructions"] == "Current Python is 3.14. Reply with the version only."
    assert ordinary["input"] == [{"role": "user", "content": "What is the current Python version?"}]
    with closing(sqlite3.connect((tmp_path / "order.sqlite").as_uri() + "?mode=ro", uri=True)) as database:
        assert database.execute("SELECT count(*) FROM effects WHERE result_json IS NULL AND "
                                "json_extract(tool_call_json,'$.type') IN ('function_call','dispatch_observation')"
                                ).fetchone() == (4,)
        assert database.execute("SELECT session_id, response_json FROM turns WHERE session_id IN ('json','sse') "
                                "ORDER BY session_id").fetchall() == [("json", None), ("sse", None)]
        assert database.execute("SELECT count(*) FROM effects WHERE result_json IS NULL AND "
                                "json_extract(tool_call_json,'$.type')='stream_publication'").fetchone() == (1,)


def test_installed_inspect_pending_dispatch_across_runner_shapes(tmp_path):
    root = Path(__file__).resolve().parents[1]
    wheels, target = tmp_path / "wheels", tmp_path / "installed"
    requests = []

    class Provider(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, request))
            session, call_id = ("stream", "write-s") if request["stream"] else ("direct", "write-d")
            call = {"type": "function_call", "name": "append", "call_id": call_id, "id": "item-" + session,
                    "status": "completed", "provider": {"trace": [session, 7]},
                    "arguments": '{ "path":"writes.txt", "line": "' + session + '" }'}
            response = {"id": "resp-" + session, "status": "completed", "output": [call], "model": "local"}
            if request["stream"]:
                events = [{"type": "response.created", "response": {"id": response["id"], "status": "in_progress"}},
                          {"type": "response.completed", "response": response}]
                body = "".join("data: " + json.dumps(event) + "\n\n" for event in events).encode()
            else:
                body = json.dumps(response).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream" if request["stream"] else "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    def run(*args, program=None):
        result = subprocess.run([sys.executable, "-B", "-I", *args], cwd=tmp_path, input=program,
                                capture_output=True, text=True, encoding="utf-8", timeout=90)
        assert result.returncode == 0, result.stdout + result.stderr
        return result.stdout

    run("-m", "pip", "wheel", "--no-index", "--no-cache-dir", "--no-deps", "--no-build-isolation",
        "--wheel-dir", wheels, root)
    wheel, = wheels.glob("*.whl")
    run("-m", "pip", "install", "--no-index", "--no-cache-dir", "--no-deps", "--target", target, wheel)
    bootstrap = """
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import plaino.recovery
assert Path(plaino.recovery.__file__).resolve().is_relative_to(sys.argv[1])
assert not Path.cwd().resolve().is_relative_to(sys.argv[2])
"""
    with HTTPServer(("127.0.0.1", 0), Provider) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_port}/v1"
            def run_host(host):
                program = bootstrap + inspect.getsource(host) + f"\n{host.__name__}(sys.argv[3])\n"
                return run("-S", "-W", "error", "-", target, root, base, program=program)

            run_host(_run_writes)
            assert len(requests) == 2
            before = (tmp_path / "writes.txt").read_bytes()
            stdout = run_host(_read_writes)
            assert len(requests) == 2
        finally:
            server.shutdown()
            thread.join()
    assert [(path, body["stream"]) for path, body in requests] == [("/v1/responses", False), ("/v1/responses", True)]
    assert all("previous_response_id" not in body and body["tools"][0]["name"] == "append" for _, body in requests)
    observed = json.loads(stdout)
    assert observed["calls"] == {"direct": "write-d", "stream": "write-s"}
    writes = (tmp_path / "writes.txt").read_bytes()
    assert writes == before == b"direct\nstream\n"
    with closing(sqlite3.connect((tmp_path / "dispatch.sqlite").as_uri() + "?mode=ro", uri=True)) as database:
        assert database.execute("SELECT session_id, response_json FROM turns ORDER BY session_id").fetchall() == [
            ("direct", None), ("stream", None)]
        assert database.execute("SELECT call_id FROM effects WHERE result_json IS NULL AND "
                                "json_extract(tool_call_json,'$.type')='function_call' ORDER BY call_id").fetchall() == [
            ("write-d",), ("write-s",)]
        assert database.execute("SELECT count(*) FROM effects WHERE result_json IS NOT NULL AND "
                                "json_extract(tool_call_json,'$.type')='dispatch_observation'").fetchone() == (2,)
    print(f"direct={observed['calls']['direct']} stream={observed['calls']['stream']} "
          f"readbacks={observed['readbacks']} replays={len(writes.splitlines()) - len(before.splitlines())}")


@pytest.mark.parametrize("sibling_first", [False, True])
def test_selected_dispatch_ignores_sibling_diagnostic_in_either_order(pending_dispatch_row, sibling_first):
    row = deepcopy(pending_dispatch_row)
    sibling = {
        "effect_id": "sibling", "call_id": "sibling-call", "status": "unknown", "result": None,
        "tool_call": {"type": "function_call", "call_id": "sibling-call", "name": "read",
                      "arguments": '{ "path":"sibling.txt" }', "status": "completed"},
    }
    terminal = {
        "phase": "failed", "handler_started": True,
        "call": {key: sibling["tool_call"][key] for key in ("call_id", "name", "arguments")},
        "result": {"type": "function_call_output", "call_id": "sibling-call", "output": "lost acknowledgement"},
    }
    diagnostic = {
        "effect_id": "sibling-diagnostic", "call_id": "turn:dispatch:sibling",
        "status": "observed", "result": terminal,
        "tool_call": {"type": "dispatch_observation", "call_id": "turn:dispatch:sibling",
                      "name": "tools.dispatch.observation",
                      "arguments": {"effect_id": "sibling", "observation": terminal}},
    }
    selected, selected_diagnostic = row["effects"]
    row["effects"] = ([sibling, diagnostic, selected, selected_diagnostic] if sibling_first
                      else [selected, selected_diagnostic, sibling, diagnostic])

    report = inspect_pending_dispatch(row, session_id="chat", turn_id="turn", effect_id="edit", max_effects=4)

    assert report.call_id == "write-1"
    assert report.diagnostic_effect_id == "diagnostic"
    assert report.phase == "failed" and report.handler_started is True


@pytest.mark.parametrize("sibling_first", [False, True])
@pytest.mark.parametrize("sibling_status", ["observed", "unknown"])
def test_unobserved_dispatch_ignores_sibling_diagnostic(pending_dispatch_row, sibling_first, sibling_status):
    row = deepcopy(pending_dispatch_row)
    selected, selected_diagnostic = row["effects"]
    selected_diagnostic.update(status="unknown", result=None)
    sibling = {
        "effect_id": "sibling", "call_id": "sibling-call", "status": "unknown", "result": None,
        "tool_call": {"type": "function_call", "call_id": "sibling-call", "name": "read",
                      "arguments": '{ "path":"sibling.txt" }'},
    }
    terminal = {
        "phase": "failed", "handler_started": True,
        "call": {key: sibling["tool_call"][key] for key in ("call_id", "name", "arguments")},
        "result": {"type": "function_call_output", "call_id": "sibling-call", "output": "unknown"},
    }
    diagnostic = {
        "effect_id": "sibling-diagnostic", "call_id": "turn:dispatch:sibling", "status": sibling_status,
        "result": terminal if sibling_status == "observed" else None,
        "tool_call": {"type": "dispatch_observation", "call_id": "turn:dispatch:sibling",
                      "name": "tools.dispatch.observation",
                      "arguments": {"effect_id": "sibling", "observation": terminal}},
    }
    row["effects"] = ([sibling, diagnostic, selected, selected_diagnostic] if sibling_first
                      else [selected, selected_diagnostic, sibling, diagnostic])
    original = deepcopy(row)

    report = inspect_pending_dispatch(row, session_id="chat", turn_id="turn", effect_id="edit", max_effects=4)

    assert report.call_id == "write-1" and report.tool_call == selected["tool_call"]
    assert report.diagnostic_effect_id == "diagnostic" and report.diagnostic_status == "unknown"
    assert report.diagnostic is report.phase is report.handler_started is report.output is None
    assert report.action == "await_readback" and row == original


def test_selected_dispatch_allows_settled_sibling_and_missing_selected_terminal(pending_dispatch_row):
    row = deepcopy(pending_dispatch_row)
    selected, diagnostic = row["effects"]
    sibling = {
        "effect_id": "settled-sibling", "call_id": "sibling-call", "status": "observed", "result": {},
        "tool_call": {"type": "function_call", "call_id": "sibling-call", "name": "read",
                      "arguments": '{ "path":"sibling.txt" }', "status": "completed"},
    }
    row["effects"] = [sibling, selected]
    report = inspect_pending_dispatch(row, session_id="chat", turn_id="turn", effect_id="edit", max_effects=3)
    assert report.phase is None and report.handler_started is None and report.output is None
    assert report.diagnostic is None
    assert selected["status"] == "unknown" and diagnostic["status"] == "observed"


def test_installed_select_pending_dispatch_from_host_batch(tmp_path):
    root = Path(__file__).resolve().parents[1]
    wheels, target = tmp_path / "wheels", tmp_path / "installed"
    wheels.mkdir()
    files = {".state/atdd-selected-dispatch-first.txt": b"3.13", ".state/atdd-selected-dispatch-second.txt": b"3.14"}
    (tmp_path / ".state").mkdir()
    for name, contents in files.items():
        (tmp_path / name).write_bytes(contents)
    requests = []

    class Provider(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, payload))
            body = json.dumps({"id": "ordinary-reply", "status": "completed", "model": "local",
                               "output": [{"type": "message", "role": "assistant", "content": [
                                   {"type": "output_text", "text": "ordinary chat reply"}]}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    def run(program, *arguments, expected=0):
        environment = dict(__import__("os").environ, OPENAI_API_KEY="loopback-test-key")
        result = subprocess.run([sys.executable, "-B", "-I", "-S", "-W", "error", "-", *map(str, arguments)],
                                cwd=tmp_path, input=program, capture_output=True, text=True,
                                encoding="utf-8", timeout=90, env=environment)
        assert result.returncode == expected, result.stdout + result.stderr
        return result.stdout, result.stderr

    subprocess.run([sys.executable, "-B", "-I", "-m", "pip", "wheel", "--no-index", "--no-cache-dir",
                    "--no-deps", "--no-build-isolation", "--wheel-dir", str(wheels), str(root)],
                   cwd=tmp_path, check=True, capture_output=True, text=True, timeout=90)
    wheel, = wheels.glob("*.whl")
    subprocess.run([sys.executable, "-B", "-I", "-m", "pip", "install", "--no-index", "--no-cache-dir",
                    "--no-deps", "--target", str(target), str(wheel)],
                   cwd=tmp_path, check=True, capture_output=True, text=True, timeout=90)
    bootstrap = '''
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import plaino
assert Path(plaino.__file__).resolve().is_relative_to(sys.argv[1])
assert not Path.cwd().resolve().is_relative_to(sys.argv[2])
'''
    with HTTPServer(("127.0.0.1", 0), Provider) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_port}/v1"
            cli = bootstrap + '''
from plaino.cli import main
raise SystemExit(main(["--model", "loopback-model", "--base-url", sys.argv[3], "--state", ".state/atdd-selected-dispatch.sqlite",
                       "--session-id", "batch", "--api-key-env", "OPENAI_API_KEY", "hello"]))
'''
            stdout, _ = run(cli, target, root, base)
            assert "ordinary chat reply" in stdout
            assert len(requests) == 1

            dispatch = bootstrap + '''
from pathlib import Path
from plaino.session import ToolObservations
from plaino.store import TurnStore
from plaino.tools import ToolRegistry

root = Path.cwd()
handler_entries = []
call_effects = {"read-1": "effect-1", "read-2": "effect-2"}
providers = {"read-1": {"ordinal": 1}, "read-2": {"ordinal": 2}}
turn_id = "host-batch"
with TurnStore(".state/atdd-selected-dispatch.sqlite") as store:
    store.begin_turn("batch", turn_id, {"host": "explicit batch"})
    observations = ToolObservations()
    def persist(event):
        observations(event)
        call = event["call"]
        effect_id = call_effects[call["call_id"]]
        if event["phase"] == "attempted":
            store.record_attempt(turn_id, effect_id, {"type": "function_call", **call,
                                                      "status": "completed", "provider": providers[call["call_id"]]})
        else:
            terminal = {"phase": "failed", "handler_started": event["handler_started"],
                        "call": call, "result": event["result"]}
            diagnostic = {"dispatch": terminal, "result": event["result"]}
            diagnostic_id = effect_id + "-diagnostic"
            store.record_attempt(turn_id, diagnostic_id, {
                "type": "dispatch_observation", "call_id": turn_id + ":dispatch:" + effect_id,
                "name": "tools.dispatch.observation",
                "arguments": {"effect_id": effect_id, "observation": diagnostic}})
            store.record_observation(turn_id, diagnostic_id, diagnostic)
    registry = ToolRegistry(observe=persist)
    def read(path):
        value = (root / path).read_text(encoding="utf-8")
        handler_entries.append(path + ":" + value)
        raise TimeoutError("injected lost acknowledgement after read " + value)
    registry.register("read", "Read one local file", {
        "type": "object", "properties": {"path": {"type": "string"}},
        "required": ["path"], "additionalProperties": False}, read)
    calls = [
        {"type": "function_call", "call_id": "read-1", "name": "read",
         "arguments": '{ "path":".state/atdd-selected-dispatch-first.txt" }', "id": "provider-1", "status": "completed",
         "provider": {"ordinal": 1}},
        {"type": "function_call", "call_id": "read-2", "name": "read",
         "arguments": '{ "path":".state/atdd-selected-dispatch-second.txt" }', "id": "provider-2", "status": "completed",
         "provider": {"ordinal": 2}},
    ]
    for call in calls:
        registry.dispatch(call)
    assert [event["phase"] for event in observations.events()] == ["attempted", "failed", "attempted", "failed"]
    assert handler_entries == [".state/atdd-selected-dispatch-first.txt:3.13", ".state/atdd-selected-dispatch-second.txt:3.14"]
'''
            run(dispatch, target, root)
            before_rows = _journal_snapshot(tmp_path / ".state" / "atdd-selected-dispatch.sqlite")
            inspect = bootstrap + '''
from plaino.recovery import inspect_pending_dispatch
from plaino.store import TurnStore
with TurnStore(".state/atdd-selected-dispatch.sqlite", read_only=True) as store:
    page = store.recovery_page("batch", limit=4, max_effects=8, max_bytes=65536)
    row, = [item for item in page["rows"] if item["turn_id"] == "host-batch"]
    reports = []
    for effect_id, call_id, target in (("effect-1", "read-1", ".state/atdd-selected-dispatch-first.txt"),
                                       ("effect-2", "read-2", ".state/atdd-selected-dispatch-second.txt")):
        report = inspect_pending_dispatch(row, session_id="batch", turn_id="host-batch",
                                          effect_id=effect_id, max_effects=8)
        assert report.call_id == call_id and report.action.value == "await_readback"
        assert report.tool_call["arguments"] == '{ "path":"' + target + '" }'
        assert report.tool_call["provider"] == {"ordinal": int(call_id[-1])}
        assert report.phase == "failed" and report.handler_started is True
        assert report.diagnostic_effect_id == effect_id + "-diagnostic"
        reports.append(report.call_id)
    print(",".join(reports))
'''
            selected, _ = run(inspect, target, root)
            assert selected.strip() == "read-1,read-2"
            fenced = bootstrap + '''
from plaino.cli import main
raise SystemExit(main(["--model", "loopback-model", "--base-url", sys.argv[3], "--state", ".state/atdd-selected-dispatch.sqlite",
                       "--session-id", "batch", "--api-key-env", "OPENAI_API_KEY", "blocked reentry"]))
'''
            _, error = run(fenced, target, root, base, expected=1)
            assert "No automatic retry" in error
            assert len(requests) == 1
        finally:
            server.shutdown()
            thread.join()
    assert [path for path, _ in requests] == ["/v1/responses"]
    assert all(body["model"] == "loopback-model" for _, body in requests)
    assert {name: (tmp_path / name).read_bytes() for name in files} == files
    assert _journal_snapshot(tmp_path / ".state" / "atdd-selected-dispatch.sqlite") == before_rows
    with closing(sqlite3.connect((tmp_path / ".state" / "atdd-selected-dispatch.sqlite").as_uri() + "?mode=ro", uri=True)) as database:
        assert database.execute("SELECT count(*) FROM turns WHERE session_id='batch' AND response_json IS NULL").fetchone() == (1,)
        assert database.execute("SELECT count(*) FROM effects WHERE result_json IS NULL AND "
                                "json_extract(tool_call_json,'$.type')='function_call'").fetchone() == (2,)
        assert database.execute("SELECT count(*) FROM effects WHERE result_json IS NOT NULL AND "
                                "json_extract(tool_call_json,'$.type')='dispatch_observation'").fetchone() == (2,)
        assert database.execute("SELECT count(*) FROM effects WHERE json_extract(tool_call_json,'$.type')='stream_publication'").fetchone() == (0,)
    print("selected=read-1,read-2 unresolved=2 replays=0")


def _journal_snapshot(path):
    with closing(sqlite3.connect((path).as_uri() + "?mode=ro", uri=True)) as database:
        return tuple(database.execute("SELECT 'turns', turn_id, session_id, request_json, response_json FROM turns "
                                      "UNION ALL SELECT 'effects', effect_id, turn_id, tool_call_json, result_json FROM effects "
                                      "UNION ALL SELECT 'events', CAST(event_id AS TEXT), session_id, kind, payload_json FROM events "
                                      "ORDER BY 1, 2").fetchall())


def turn(revision="turn-r4"):
    return {"turn_id": "turn-17", "revision": revision}


def proposal(*, attempt=None, observation=None, published=None, revision="turn-r4"):
    attempts = [] if attempt is None else [attempt]
    observations = [] if observation is None else [observation]
    return {
        "effect_id": "effect-write-8",
        "turn_id": "turn-17",
        "proposal": {"operation": "write", "target": "report.txt", "value": "ready"},
        "attempts": attempts,
        "observations": observations,
        "published": published,
    }


ATTEMPT = {
    "attempt_id": "attempt-1",
    "sequence": 1,
    "revision": "turn-r4",
    "request": {"target": "report.txt", "value": "ready"},
}


def observation(outcome="success"):
    return {
        "observation_id": "obs-1",
        "attempt_id": "attempt-1",
        "outcome": outcome,
        "evidence": {"target_value": "ready"} if outcome == "success" else {"target_value": "old"},
    }


def test_plan_turn_readbacks_as_one_snapshot(tmp_path, monkeypatch):
    from plaino.responses import ResponsesClient
    from plaino.store import TurnStore
    from plaino.tools import ToolRegistry

    dispatch = Mock(side_effect=AssertionError("unexpected tool dispatch"))
    other_io = Mock(side_effect=AssertionError("unexpected provider or store call"))
    monkeypatch.setattr(ToolRegistry, "dispatch", dispatch)
    for method in ("create", "stream", "retrieve"):
        monkeypatch.setattr(ResponsesClient, method, other_io)
    for method in ("record_attempt", "record_observation", "publish_turn"):
        monkeypatch.setattr(TurnStore, method, other_io)

    snapshot = {
        "turn": turn(),
        "effects": [
            dict(proposal(attempt=ATTEMPT), effect_id="edit"),
            {
                **proposal(attempt=ATTEMPT, observation=observation(), published={
                    "attempt_id": "attempt-1", "observation_id": "obs-1", "outcome": "success",
                }),
                "effect_id": "backup",
                "proposal": {"operation": "backup", "target": "report.txt"},
            },
            dict(proposal(attempt=ATTEMPT), effect_id="verify", proposal={"operation": "verify", "target": "report.txt"}),
        ],
    }
    path = tmp_path / "recovery.json"
    path.write_text(json.dumps(snapshot), encoding="utf-8")

    def reopen():
        retained = json.loads(path.read_text(encoding="utf-8"))
        assert retained == snapshot
        return TurnRecord.from_mapping(retained["turn"]), tuple(
            EffectRecord.from_mapping(item) for item in retained["effects"]
        )

    current, effects = reopen()
    readback = ReadbackEvidence(
        "edit", "turn-17", "attempt-1", "success", {"contents": ["ready"]},
        turn_revision="turn-r4", attempt_sequence=1, readback_id="check-edit",
    )
    result = plan_turn_recovery(current, effects, readbacks=(readback,))
    assert result.turn == current
    assert result.unknown_effect_ids == ("edit", "verify")
    assert result.awaiting_readback_ids == ("verify",)
    assert [plan.effect.effect_id for plan in result.effect_plans] == ["edit", "backup", "verify"]
    edit, backup, verify = result.effect_plans
    assert edit.actions == ("record_readback", "publish_success")
    assert edit.effect.observations == () and edit.effect.published is None
    assert edit.reconciled_observation.to_mapping() == {
        "attempt_id": "attempt-1", "observation_id": "check-edit",
        "outcome": "success", "evidence": {"contents": ["ready"]},
    }
    assert backup.actions == ("already_published",)
    assert verify.actions == ("await_readback",)
    assert [effect.to_mapping() for effect in effects] == snapshot["effects"]
    effects[0].attempts[0].request["value"] = "changed"
    readback.evidence["contents"].clear()
    assert edit.effect.attempts[0].request["value"] == "ready"
    assert edit.readback.evidence == {"contents": ["ready"]}
    assert edit.reconciled_observation.evidence == {"contents": ["ready"]}

    reopened = plan_turn_recovery(*reopen())
    assert reopened.unknown_effect_ids == reopened.awaiting_readback_ids == ("edit", "verify")
    assert [plan.actions for plan in reopened.effect_plans] == [
        ("await_readback",), ("already_published",), ("await_readback",),
    ]
    other_io.assert_not_called()
    dispatch.assert_not_called()
    print(
        f"unknown={','.join(result.unknown_effect_ids)} "
        f"awaiting={','.join(result.awaiting_readback_ids)} replay={dispatch.call_count}"
    )


def test_turn_recovery_rejects_the_whole_snapshot_after_a_valid_readback():
    current = TurnRecord.from_mapping(turn())
    edit = EffectRecord.from_mapping(dict(proposal(attempt=ATTEMPT), effect_id="edit"))
    verify = replace(edit, effect_id="verify")
    receipt = ReadbackEvidence("edit", "turn-17", "attempt-1", "success", {"saved": True}, readback_id="one")
    second = replace(receipt, effect_id="verify", readback_id="two")
    effects = (edit, verify)
    with pytest.raises(ValueError, match="duplicate effect_id"):
        plan_turn_recovery(current, (edit, verify, edit), readbacks=(receipt,))
    with pytest.raises(ValueError, match="different turn"):
        plan_turn_recovery(current, (edit, replace(verify, turn_id="other")), readbacks=(receipt,))
    with pytest.raises(ValueError, match="unclaimed"):
        plan_turn_recovery(current, (edit,), readbacks=(receipt, second))
    with pytest.raises(ValueError, match="duplicate readback for effect"):
        plan_turn_recovery(current, effects, readbacks=(receipt, replace(receipt, readback_id="two")))
    with pytest.raises(ValueError, match="duplicate readback_id"):
        plan_turn_recovery(current, effects, readbacks=(receipt, replace(second, readback_id="one")))
    with pytest.raises(ValueError, match="different turn"):
        plan_turn_recovery(current, effects, readbacks=(receipt, replace(second, turn_id="other")))
    with pytest.raises(ValueError, match="sequence is stale"):
        plan_turn_recovery(current, effects, readbacks=(receipt, replace(second, attempt_sequence=2)))
    with pytest.raises(ValueError, match="not ambiguous"):
        plan_turn_recovery(current, (edit, replace(verify, attempts=())), readbacks=(receipt, second))
    assert plan_turn_recovery(current, effects).awaiting_readback_ids == ("edit", "verify")


def test_turn_recovery_matches_reversed_readbacks_at_the_count_limit():
    current = TurnRecord.from_mapping(turn())
    assert plan_turn_recovery(current, ()).effect_plans == ()
    attempted = EffectRecord.from_mapping(proposal(attempt=ATTEMPT))
    effects = tuple(replace(attempted, effect_id=str(index)) for index in range(256))
    readbacks = tuple(
        ReadbackEvidence(effect.effect_id, "turn-17", "attempt-1", "failure", {"missing": effect.effect_id})
        for effect in reversed(effects)
    )
    result = plan_turn_recovery(current, effects, readbacks=readbacks)
    assert result.unknown_effect_ids == tuple(str(index) for index in range(256))
    assert result.awaiting_readback_ids == ()
    assert len(result.effect_plans) == 256
    for index, plan in enumerate(result.effect_plans):
        assert plan.actions == ("record_readback", "publish_failure")
        assert plan.reconciled_observation.evidence == {"missing": str(index)}
        assert plan.effect.observations == ()
    with pytest.raises(ValueError, match="count limit"):
        plan_turn_recovery(current, effects + (attempted,))
    with pytest.raises(ValueError, match="count limit"):
        plan_turn_recovery(current, effects, readbacks=readbacks + (replace(readbacks[0], effect_id="extra"),))


def test_crash_after_proposal_allows_initial_dispatch():
    plan = plan_recovery(turn(), proposal())

    assert plan.classification is EffectClassification.PROPOSED_ONLY
    assert plan.decision is RecoveryDecision.DISPATCH_PROPOSAL
    assert plan.actions == (RecoveryAction.DISPATCH,)
    assert plan.to_mapping()["effect"]["attempts"] == []


def test_crash_after_attempt_before_acknowledgement_requires_readback_and_never_dispatches():
    original = proposal(attempt=ATTEMPT)
    before = deepcopy(original)

    plan = plan_recovery(turn(), original)

    assert plan.classification is EffectClassification.ATTEMPTED_OUTCOME_UNKNOWN
    assert plan.decision is RecoveryDecision.AWAIT_READBACK
    assert plan.actions == (RecoveryAction.AWAIT_READBACK,)
    assert RecoveryAction.DISPATCH not in plan.actions
    assert original == before
    assert plan.to_mapping()["effect"]["attempts"] == [ATTEMPT]


@pytest.mark.parametrize(
    "outcome,expected_state,expected_action",
    [
        ("success", EffectClassification.OBSERVED_SUCCESS, RecoveryAction.PUBLISH_SUCCESS),
        ("failure", EffectClassification.OBSERVED_FAILURE, RecoveryAction.PUBLISH_FAILURE),
    ],
)
def test_crash_after_observation_publishes_recorded_fact(outcome, expected_state, expected_action):
    plan = plan_recovery(turn(), proposal(attempt=ATTEMPT, observation=observation(outcome)))

    assert plan.classification is expected_state
    assert plan.decision is RecoveryDecision.PUBLISH_OBSERVED
    assert plan.actions == (expected_action,)


def test_crash_after_publication_does_not_publish_twice():
    record = proposal(
        attempt=ATTEMPT,
        observation=observation("success"),
        published={"attempt_id": "attempt-1", "observation_id": "obs-1", "outcome": "success"},
    )

    plan = plan_recovery(turn(), record)

    assert plan.classification is EffectClassification.PUBLISHED
    assert plan.decision is RecoveryDecision.ALREADY_PUBLISHED
    assert plan.actions == (RecoveryAction.ALREADY_PUBLISHED,)


def test_caller_readback_reconciles_exact_ambiguous_attempt_without_erasing_original():
    original = proposal(attempt=ATTEMPT)
    readback = {
        "effect_id": "effect-write-8",
        "turn_id": "turn-17",
        "turn_revision": "turn-r4",
        "attempt_id": "attempt-1",
        "attempt_sequence": 1,
        "readback_id": "remote-check-22",
        "outcome": "success",
        "evidence": {"target": "report.txt", "observed_contents": "ready"},
    }
    before = deepcopy(original)

    plan = plan_recovery(turn(), original, readback=readback)
    encoded = plan.to_mapping()

    assert plan.classification is EffectClassification.OBSERVED_SUCCESS
    assert plan.decision is RecoveryDecision.RECONCILE_READBACK
    assert plan.actions == (RecoveryAction.RECORD_READBACK, RecoveryAction.PUBLISH_SUCCESS)
    assert encoded["effect"]["attempts"] == [ATTEMPT]
    assert encoded["effect"]["observations"] == []
    assert encoded["reconciled_observation"] == {
        "attempt_id": "attempt-1",
        "outcome": "success",
        "evidence": {"target": "report.txt", "observed_contents": "ready"},
        "observation_id": "remote-check-22",
    }
    assert original == before


def test_caller_readback_can_establish_that_ambiguous_effect_failed():
    plan = plan_recovery(
        turn(), proposal(attempt=ATTEMPT),
        readback={
            "effect_id": "effect-write-8", "turn_id": "turn-17", "attempt_id": "attempt-1",
            "outcome": "failure", "evidence": {"target_exists": False},
        },
    )

    assert plan.classification is EffectClassification.OBSERVED_FAILURE
    assert plan.actions == (RecoveryAction.RECORD_READBACK, RecoveryAction.PUBLISH_FAILURE)


def test_readback_is_required_and_never_synthesized_from_an_empty_response():
    with pytest.raises(ValueError, match="readback evidence"):
        plan_recovery(
            turn(), proposal(attempt=ATTEMPT),
            readback={
                "effect_id": "effect-write-8", "turn_id": "turn-17", "attempt_id": "attempt-1",
                "outcome": "success", "evidence": {},
            },
        )
    assert plan_recovery(turn(), proposal(attempt=ATTEMPT)).actions == (RecoveryAction.AWAIT_READBACK,)


@pytest.mark.parametrize(
    "readback,match",
    [
        ({"effect_id": "other", "turn_id": "turn-17", "attempt_id": "attempt-1", "outcome": "success", "evidence": {"found": True}}, "different effect"),
        ({"effect_id": "effect-write-8", "turn_id": "other", "attempt_id": "attempt-1", "outcome": "success", "evidence": {"found": True}}, "different turn"),
        ({"effect_id": "effect-write-8", "turn_id": "turn-17", "attempt_id": "old-attempt", "outcome": "success", "evidence": {"found": True}}, "stale"),
        ({"effect_id": "effect-write-8", "turn_id": "turn-17", "turn_revision": "turn-r3", "attempt_id": "attempt-1", "outcome": "success", "evidence": {"found": True}}, "revision is stale"),
        ({"effect_id": "effect-write-8", "turn_id": "turn-17", "attempt_id": "attempt-1", "attempt_sequence": 2, "outcome": "success", "evidence": {"found": True}}, "sequence is stale"),
    ],
)
def test_stale_or_mismatched_readback_is_rejected(readback, match):
    with pytest.raises(ValueError, match=match):
        plan_recovery(turn(), proposal(attempt=ATTEMPT), readback=readback)


def test_readback_cannot_override_an_existing_observation_or_publication():
    with pytest.raises(ValueError, match="not ambiguous"):
        plan_recovery(
            turn(), proposal(attempt=ATTEMPT, observation=observation()),
            readback={
                "effect_id": "effect-write-8", "turn_id": "turn-17", "attempt_id": "attempt-1",
                "outcome": "failure", "evidence": {"found": False},
            },
        )


def test_contradictory_history_is_rejected_instead_of_retried():
    with pytest.raises(ValueError, match="after an unobserved attempt"):
        classify_effect(turn(), {
            **proposal(attempt=ATTEMPT),
            "attempts": [ATTEMPT, {**ATTEMPT, "attempt_id": "attempt-2", "sequence": 2}],
        })

    with pytest.raises(ValueError, match="match its observed outcome"):
        classify_effect(turn(), proposal(
            attempt=ATTEMPT,
            observation=observation("failure"),
            published={"attempt_id": "attempt-1", "outcome": "success"},
        ))

    with pytest.raises(ValueError, match="different observation"):
        classify_effect(turn(), proposal(
            attempt=ATTEMPT,
            observation=observation("success"),
            published={"attempt_id": "attempt-1", "outcome": "success", "observation_id": "stale-observation"},
        ))


def test_stale_turn_snapshot_and_non_json_values_are_rejected():
    with pytest.raises(ValueError, match="revision is stale"):
        plan_recovery(turn("turn-r5"), proposal(attempt=ATTEMPT))

    with pytest.raises(TypeError, match="JSON-compatible"):
        plan_recovery(turn(), proposal() | {"proposal": {"target": object()}})


def test_pure_records_copy_mutable_caller_evidence():
    original = {"evidence": {"exists": True}}
    plan = plan_recovery(
        turn(), proposal(attempt=ATTEMPT),
        readback={
            "effect_id": "effect-write-8", "turn_id": "turn-17", "attempt_id": "attempt-1",
            "outcome": "success", "evidence": original["evidence"],
        },
    )
    original["evidence"]["exists"] = False

    assert plan.reconciled_observation.evidence == {"exists": True}


def recovery_snapshot(record_kind):
    """Provide a valid snapshot at the boundary containing the selected record."""
    effect = proposal()
    inputs = {"turn": turn(), "effect": effect}
    if record_kind == "turn":
        return inputs, inputs["turn"]
    if record_kind == "effect":
        return inputs, effect
    effect["attempts"] = [deepcopy(ATTEMPT)]
    if record_kind == "attempt":
        return inputs, effect["attempts"][0]
    if record_kind == "readback":
        inputs["readback"] = {
            "effect_id": "effect-write-8", "turn_id": "turn-17", "attempt_id": "attempt-1",
            "outcome": "success", "evidence": {"target_value": "ready"},
            "turn_revision": "turn-r4", "attempt_sequence": 1, "readback_id": "check-1",
        }
        return inputs, inputs["readback"]
    effect["observations"] = [observation()]
    if record_kind == "observation":
        return inputs, effect["observations"][0]
    assert record_kind == "publication"
    effect["published"] = {
        "attempt_id": "attempt-1", "outcome": "success",
        "publication_id": "publication-1", "observation_id": "obs-1",
    }
    return inputs, effect["published"]


# Each supported alias is exercised at its public classification/planning boundary.
# Alternate values deliberately include foreign identities and stale revisions/sequences.
RECORD_ALIASES = [
    ("turn", "turn_id", "id", "foreign-private-identity"),
    ("turn", "revision", "turn_revision", "stale-private-revision"),
    ("effect", "effect_id", "id", "foreign-private-identity"),
    ("effect", "turn_id", "turn", "foreign-private-identity"),
    ("effect", "proposal", "operation", {"private_request": "alternate"}),
    ("effect", "attempts", "original_attempts", [ATTEMPT]),
    ("effect", "observations", "original_observations", [observation()]),
    ("attempt", "attempt_id", "id", "foreign-private-identity"),
    ("attempt", "sequence", "attempt_sequence", 2),
    ("attempt", "revision", "turn_revision", "stale-private-revision"),
    ("attempt", "request", "payload", {"private_request": "alternate"}),
    ("observation", "attempt_id", "attempt", "foreign-private-identity"),
    ("observation", "outcome", "status", "failure"),
    ("observation", "evidence", "details", {"private_evidence": "alternate"}),
    ("observation", "observation_id", "id", "foreign-private-identity"),
    ("publication", "attempt_id", "attempt", "foreign-private-identity"),
    ("publication", "outcome", "status", "failure"),
    ("publication", "publication_id", "id", "foreign-private-identity"),
]
READBACK_ALIASES = [
    ("readback", "effect_id", "effect", "foreign-private-identity"),
    ("readback", "turn_id", "turn", "foreign-private-identity"),
    ("readback", "attempt_id", "attempt", "foreign-private-identity"),
    ("readback", "outcome", "status", "failure"),
    ("readback", "evidence", "details", {"private_evidence": "alternate"}),
    ("readback", "turn_revision", "revision", "stale-private-revision"),
    ("readback", "attempt_sequence", "sequence", 2),
    ("readback", "readback_id", "id", "foreign-private-identity"),
]


@pytest.mark.parametrize("operation", [classify_effect, plan_recovery])
@pytest.mark.parametrize("equal_values", [False, True], ids=["conflicting", "equal"])
@pytest.mark.parametrize("record_kind,canonical,alias,alternate", RECORD_ALIASES)
def test_public_recovery_rejects_record_alias_collisions(
    operation, equal_values, record_kind, canonical, alias, alternate,
):
    inputs, record = recovery_snapshot(record_kind)
    record[alias] = deepcopy(record[canonical] if equal_values else alternate)
    before = deepcopy(inputs)

    with pytest.raises(ValueError) as error:
        operation(**inputs)

    # Only field names may appear, never identity values, requests or evidence.
    assert str(error.value) == f"ambiguous recovery fields: '{canonical}', '{alias}'"
    assert inputs == before


@pytest.mark.parametrize("equal_values", [False, True], ids=["conflicting", "equal"])
@pytest.mark.parametrize("record_kind,canonical,alias,alternate", READBACK_ALIASES)
def test_planner_rejects_readback_alias_collisions(
    equal_values, record_kind, canonical, alias, alternate,
):
    inputs, record = recovery_snapshot(record_kind)
    record[alias] = deepcopy(record[canonical] if equal_values else alternate)
    before = deepcopy(inputs)

    with pytest.raises(ValueError) as error:
        plan_recovery(**inputs)

    assert str(error.value) == f"ambiguous recovery fields: '{canonical}', '{alias}'"
    assert inputs == before


@pytest.mark.parametrize("operation", [classify_effect, plan_recovery])
@pytest.mark.parametrize("canonical_populated", [False, True])
@pytest.mark.parametrize("history,alias", [
    ("attempts", "original_attempts"), ("observations", "original_observations"),
])
def test_ambiguous_histories_cannot_hide_attempts_or_observations(
    operation, canonical_populated, history, alias,
):
    original = proposal(attempt=deepcopy(ATTEMPT))
    populated = [deepcopy(ATTEMPT)] if history == "attempts" else [observation()]
    original[history] = populated if canonical_populated else []
    original[alias] = [] if canonical_populated else populated
    before = deepcopy(original)

    with pytest.raises(ValueError) as error:
        operation(turn(), original)

    assert str(error.value) == f"ambiguous recovery fields: '{history}', '{alias}'"
    assert original == before


@pytest.mark.parametrize("operation", [classify_effect, plan_recovery])
def test_alias_collision_rejection_does_not_use_python_value_equality(operation):
    # False == 0 in Python, and both were accepted as an absent optional ID.
    original = proposal(attempt=deepcopy(ATTEMPT), observation=observation())
    original["observations"][0].update(observation_id=False, id=0)
    before = deepcopy(original)

    with pytest.raises(ValueError, match="'observation_id', 'id'"):
        operation(turn(), original)

    assert original == before


@pytest.mark.parametrize("operation", [classify_effect, plan_recovery])
@pytest.mark.parametrize("canonical_outcome,alias_outcome", [
    ("success", "failure"), ("failure", "success"),
])
def test_conflicting_observation_histories_cannot_select_a_publication(
    operation, canonical_outcome, alias_outcome,
):
    original = proposal(attempt=deepcopy(ATTEMPT), observation=observation(canonical_outcome))
    original["original_observations"] = [observation(alias_outcome)]
    before = deepcopy(original)

    with pytest.raises(ValueError, match="'observations', 'original_observations'"):
        operation(turn(), original)

    assert original == before


def use_aliases(inputs):
    effect = inputs["effect"]
    records = {"turn": inputs["turn"], "effect": effect}
    if effect.get("attempts"):
        records["attempt"] = effect["attempts"][0]
    if effect.get("observations"):
        records["observation"] = effect["observations"][0]
    if effect.get("published") is not None:
        records["publication"] = effect["published"]
    if "readback" in inputs:
        records["readback"] = inputs["readback"]
    for record_kind, canonical, alias, _ in RECORD_ALIASES + READBACK_ALIASES:
        if record_kind in records and canonical in records[record_kind]:
            record = records[record_kind]
            record[alias] = record.pop(canonical)


@pytest.mark.parametrize("alias_only", [False, True], ids=["canonical", "alias"])
@pytest.mark.parametrize("scenario,outcome,expected_classification,expected_actions", [
    ("proposal", None, "proposed_only", ["dispatch"]),
    ("unknown", None, "attempted_outcome_unknown", ["await_readback"]),
    ("readback", "success", "observed_success", ["record_readback", "publish_success"]),
    ("readback", "failure", "observed_failure", ["record_readback", "publish_failure"]),
    ("observed", "success", "observed_success", ["publish_success"]),
    ("observed", "failure", "observed_failure", ["publish_failure"]),
    ("published", "success", "published", ["already_published"]),
    ("published", "failure", "published", ["already_published"]),
])
def test_single_spelling_records_preserve_expected_recovery_behavior(
    alias_only, scenario, outcome, expected_classification, expected_actions,
):
    kind = {
        "proposal": "effect", "unknown": "attempt", "readback": "readback",
        "observed": "observation", "published": "publication",
    }[scenario]
    inputs, _ = recovery_snapshot(kind)
    effect = inputs["effect"]
    for observed in effect["observations"]:
        observed.update(observation(outcome))
    if effect["published"] is not None:
        effect["published"]["outcome"] = outcome
    if "readback" in inputs:
        inputs["readback"]["outcome"] = outcome

    if alias_only:
        use_aliases(inputs)

    before = deepcopy(inputs)
    if scenario != "readback":
        assert classify_effect(**inputs).value == expected_classification
    encoded = plan_recovery(**inputs).to_mapping()
    assert encoded["classification"] == expected_classification
    assert encoded["actions"] == expected_actions
    assert inputs == before


@pytest.mark.parametrize("alias_only", [False, True], ids=["canonical", "alias"])
def test_single_spelling_records_keep_omitted_field_defaults(alias_only):
    inputs = {
        "turn": {"turn_id": "turn-17"},
        "effect": {"effect_id": "effect-write-8", "turn_id": "turn-17"},
    }
    if alias_only:
        use_aliases(inputs)
    encoded = plan_recovery(**inputs).to_mapping()
    assert encoded["turn"] == {"turn_id": "turn-17", "revision": "0"}
    assert encoded["effect"] == {
        "effect_id": "effect-write-8", "turn_id": "turn-17", "proposal": {},
        "attempts": [], "observations": [], "published": None,
    }
    assert encoded["actions"] == ["dispatch"]

    inputs = {
        "turn": {"turn_id": "turn-17"},
        "effect": {
            "effect_id": "effect-write-8", "turn_id": "turn-17",
            "attempts": [{"attempt_id": "attempt-1"}],
            "observations": [{"attempt_id": "attempt-1", "outcome": "success"}],
            "published": {"attempt_id": "attempt-1", "outcome": "success"},
        },
    }
    if alias_only:
        use_aliases(inputs)
    encoded = plan_recovery(**inputs).to_mapping()
    assert encoded["effect"]["attempts"] == [
        {"attempt_id": "attempt-1", "sequence": 1, "revision": "0", "request": {}},
    ]
    assert encoded["effect"]["observations"] == [
        {"attempt_id": "attempt-1", "outcome": "success", "evidence": {}},
    ]
    assert encoded["effect"]["published"] == {"attempt_id": "attempt-1", "outcome": "success"}
    assert encoded["actions"] == ["already_published"]

    inputs = {
        "turn": {"turn_id": "turn-17"},
        "effect": {
            "effect_id": "effect-write-8", "turn_id": "turn-17",
            "attempts": [{"attempt_id": "attempt-1"}],
        },
        "readback": {
            "effect_id": "effect-write-8", "turn_id": "turn-17", "attempt_id": "attempt-1",
            "outcome": "success", "evidence": {"found": True},
        },
    }
    if alias_only:
        use_aliases(inputs)
    encoded = plan_recovery(**inputs).to_mapping()
    assert encoded["readback"] == {
        "effect_id": "effect-write-8", "turn_id": "turn-17", "attempt_id": "attempt-1",
        "outcome": "success", "evidence": {"found": True},
    }
    assert encoded["actions"] == ["record_readback", "publish_success"]


RECORD_TYPES = {
    "turn": TurnRecord, "effect": EffectRecord, "attempt": EffectAttempt,
    "observation": EffectObservation, "publication": PublishedOutcome,
    "readback": ReadbackEvidence,
}
IDENTITY_FIELDS = [
    ("turn", "turn_id"), ("turn", "revision"),
    ("effect", "effect_id"), ("effect", "turn_id"),
    ("attempt", "attempt_id"), ("attempt", "revision"),
    ("observation", "attempt_id"), ("observation", "observation_id"),
    ("publication", "attempt_id"), ("publication", "publication_id"),
    ("publication", "observation_id"),
    ("readback", "effect_id"), ("readback", "turn_id"), ("readback", "attempt_id"),
    ("readback", "turn_revision"), ("readback", "readback_id"),
]
DIAGNOSTIC_BOUNDARIES = {
    "turn", "effect", "attempt", "observation", "published", "readback",
    "proposal", "attempt request", "observation evidence", "readback evidence",
    "turn_id", "revision", "effect_id", "effect turn_id", "attempt_id",
    "attempt revision", "observation attempt_id", "observation_id",
    "published attempt_id", "publication_id", "readback effect_id",
    "readback turn_id", "readback attempt_id", "readback turn_revision", "readback_id",
}


def admit_record(kind, record, *, constructor):
    record_type = RECORD_TYPES[kind]
    if not constructor:
        if kind == "attempt":
            return record_type.from_mapping(record, default_sequence=1)
        return record_type.from_mapping(record)
    if kind == "effect":
        record = {
            **record,
            "attempts": tuple(EffectAttempt(**item) for item in record["attempts"]),
            "observations": tuple(EffectObservation(**item) for item in record["observations"]),
            "published": PublishedOutcome(**record["published"]) if record["published"] else None,
        }
    return record_type(**record)


def assert_private_rejection(operation, source):
    before = deepcopy(source)
    with pytest.raises((TypeError, ValueError)) as error:
        operation()
    diagnostic = "".join(traceback.format_exception(error.value))
    # Check the whole displayed chain, including any UnicodeEncodeError cause.
    for marker in ("private-key", "private-value", "private-identity", "78173"):
        assert marker not in diagnostic
    assert str(error.value) in {
        boundary + reason
        for boundary in DIAGNOSTIC_BOUNDARIES
        for reason in (
            " must be JSON-compatible", " mapping keys must be strings",
            " must contain finite JSON numbers", " must contain only Unicode scalar values",
        )
    }
    assert source == before
    return str(error.value)


@pytest.mark.parametrize("constructor", [False, True], ids=["from-mapping", "constructor"])
@pytest.mark.parametrize("kind,field", IDENTITY_FIELDS)
@pytest.mark.parametrize("surrogate", ["\ud800", "\udfff"], ids=["high", "low"])
def test_record_admission_rejects_surrogate_identities(constructor, kind, field, surrogate):
    inputs, record = recovery_snapshot(kind)
    record[field] = "private-identity" + surrogate
    assert_private_rejection(lambda: admit_record(kind, record, constructor=constructor), record)
    assert_private_rejection(lambda: plan_recovery(**inputs), inputs)
    if kind != "readback":
        assert_private_rejection(lambda: classify_effect(**inputs), inputs)


INVALID_PAYLOADS = [
    pytest.param(("private-value",), id="unsupported-type"),
    pytest.param(float("nan"), id="nan"),
    pytest.param(float("inf"), id="positive-infinity"),
    pytest.param(float("-inf"), id="negative-infinity"),
    pytest.param({78173: "private-value"}, id="nonstring-key"),
    pytest.param("private-value\ud800", id="high-surrogate-value"),
    pytest.param("private-value\udfff", id="low-surrogate-value"),
    pytest.param({"private-key\ud800": "private-value"}, id="high-surrogate-key"),
    pytest.param({"private-key\udfff": "private-value"}, id="low-surrogate-key"),
]
PAYLOAD_FIELDS = [
    ("effect", "proposal"), ("attempt", "request"),
    ("observation", "evidence"), ("readback", "evidence"),
]


def private_payload(invalid):
    return {"private-key-outer": [{"private-key-inner": invalid}], "label": "private-value"}


@pytest.mark.parametrize("constructor", [False, True], ids=["from-mapping", "constructor"])
@pytest.mark.parametrize("kind,field", PAYLOAD_FIELDS)
@pytest.mark.parametrize("invalid", INVALID_PAYLOADS)
def test_record_payload_admission_keeps_diagnostics_private(constructor, kind, field, invalid):
    _, record = recovery_snapshot(kind)
    record[field] = private_payload(invalid)
    assert_private_rejection(lambda: admit_record(kind, record, constructor=constructor), record)


@pytest.mark.parametrize("kind", RECORD_TYPES)
@pytest.mark.parametrize("invalid", INVALID_PAYLOADS)
def test_uninterpreted_extensions_are_validated_without_disclosing_keys(kind, invalid):
    inputs, record = recovery_snapshot(kind)
    record["private-key-extension"] = private_payload(invalid)
    assert_private_rejection(lambda: admit_record(kind, record, constructor=False), inputs)
    assert_private_rejection(lambda: plan_recovery(**inputs), inputs)
    if kind != "readback":
        assert_private_rejection(lambda: classify_effect(**inputs), inputs)


@pytest.mark.parametrize("kind,field", PAYLOAD_FIELDS)
@pytest.mark.parametrize("invalid", INVALID_PAYLOADS)
@pytest.mark.parametrize("typed", [False, True], ids=["mapping", "mutated-typed"])
def test_public_planning_rechecks_every_evidence_boundary(kind, field, invalid, typed):
    inputs, record = recovery_snapshot(kind)
    if typed:
        inputs = {
            "turn": TurnRecord.from_mapping(inputs["turn"]),
            "effect": EffectRecord.from_mapping(inputs["effect"]),
            **({"readback": ReadbackEvidence.from_mapping(inputs["readback"])}
               if "readback" in inputs else {}),
        }
        record = {
            "effect": inputs["effect"],
            "attempt": inputs["effect"].attempts[0] if inputs["effect"].attempts else None,
            "observation": inputs["effect"].observations[0] if inputs["effect"].observations else None,
            "readback": inputs.get("readback"),
        }[kind]
        payload = getattr(record, field)
    else:
        payload = record[field]
    payload["private-key-extension"] = private_payload(invalid)

    # A typed record's frozen attributes do not freeze its caller-visible dicts.
    # Invalid evidence cannot yield a classification, dispatch or publication plan.
    assert_private_rejection(lambda: plan_recovery(**inputs), inputs)
    if kind != "readback":
        assert_private_rejection(lambda: classify_effect(**inputs), inputs)


@pytest.mark.parametrize("kind,field", [("attempt", "request"), ("observation", "evidence")])
def test_effect_constructor_rechecks_mutated_typed_children(kind, field):
    inputs, _ = recovery_snapshot(kind)
    effect = EffectRecord.from_mapping(inputs["effect"])
    child = effect.attempts[0] if kind == "attempt" else effect.observations[0]
    getattr(child, field)["private-key-extension"] = {"private-key": "private-value\ud800"}
    assert_private_rejection(lambda: replace(effect), effect)


@pytest.mark.parametrize("boundary", ["effect", "readback", "reconciled_observation"])
@pytest.mark.parametrize("contradictory", [False, True])
def test_plan_constructor_rechecks_mutated_nested_evidence(boundary, contradictory):
    inputs, _ = recovery_snapshot("readback")
    plan = plan_recovery(**inputs)
    record = getattr(plan, boundary)
    payload = record.proposal if boundary == "effect" else record.evidence
    payload["private-key"] = "private-value\udfff"
    changes = {"classification": EffectClassification.PROPOSED_ONLY} if contradictory else {}
    assert_private_rejection(lambda: replace(plan, **changes), plan)


VALID_PAYLOAD = {
    "\U0001f680e\u0301": [None, True, False, 0, -17, 2.5, "", "\U0001f680", "e\u0301", r"\ud800"],
    "nested": UserDict({"empty": UserDict(), "items": []}),
}


@pytest.mark.parametrize("constructor", [False, True], ids=["from-mapping", "constructor"])
@pytest.mark.parametrize("kind,field", IDENTITY_FIELDS)
def test_scalar_identity_text_is_preserved_exactly(constructor, kind, field):
    _, record = recovery_snapshot(kind)
    record[field] = "\U0001f680e\u0301" + r"\ud800"
    admitted = admit_record(kind, record, constructor=constructor)
    assert admitted.to_mapping()[field] == record[field]


@pytest.mark.parametrize("alias_only", [False, True], ids=["canonical", "alias"])
@pytest.mark.parametrize("typed", [False, True], ids=["mapping", "typed"])
@pytest.mark.parametrize("admission", ["planner", "constructor", "replace"])
@pytest.mark.parametrize("kind,outcome,classification,decision,actions", [
    ("effect", None, "proposed_only", "dispatch_proposal", ["dispatch"]),
    ("attempt", None, "attempted_outcome_unknown", "await_readback", ["await_readback"]),
    ("observation", "success", "observed_success", "publish_observed", ["publish_success"]),
    ("observation", "failure", "observed_failure", "publish_observed", ["publish_failure"]),
    ("readback", "success", "observed_success", "reconcile_readback", ["record_readback", "publish_success"]),
    ("readback", "failure", "observed_failure", "reconcile_readback", ["record_readback", "publish_failure"]),
    ("publication", "success", "published", "already_published", ["already_published"]),
])
def test_admitted_plans_are_strict_utf8_json_and_detached(
    alias_only, typed, admission, kind, outcome, classification, decision, actions,
):
    inputs, _ = recovery_snapshot(kind)
    effect = inputs["effect"]
    effect["proposal"] = UserDict(deepcopy(VALID_PAYLOAD))
    for attempt in effect["attempts"]:
        attempt["request"] = UserDict(deepcopy(VALID_PAYLOAD))
    for observed in effect["observations"]:
        observed.update(outcome=outcome, evidence=UserDict(deepcopy(VALID_PAYLOAD)))
    if effect["published"]:
        effect["published"]["outcome"] = outcome
    if "readback" in inputs:
        inputs["readback"].update(outcome=outcome, evidence=UserDict(deepcopy(VALID_PAYLOAD)))
    records = [inputs["turn"], effect, *effect["attempts"], *effect["observations"]]
    records += [effect["published"]] if effect["published"] else []
    records += [inputs["readback"]] if "readback" in inputs else []
    for record in records:
        for field in {name for _, name in IDENTITY_FIELDS}:
            if field in record:
                record[field] += "\U0001f680e\u0301" + r"\ud800"
    if alias_only:
        use_aliases(inputs)
    inputs = {name: UserDict(record) for name, record in inputs.items()}
    if typed:
        inputs = {
            name: {"turn": TurnRecord, "effect": EffectRecord, "readback": ReadbackEvidence}[name].from_mapping(record)
            for name, record in inputs.items()
        }
    before = deepcopy(inputs)

    if admission == "planner":
        plan = plan_recovery(**inputs)
    else:
        records = inputs if typed else {
            name: {"turn": TurnRecord, "effect": EffectRecord, "readback": ReadbackEvidence}[name].from_mapping(record)
            for name, record in inputs.items()
        }
        readback = records.get("readback")
        reconciled = (EffectObservation(readback.attempt_id, readback.outcome, readback.evidence, readback.readback_id)
                      if readback is not None else None)
        plan = RecoveryPlan(
            **records, classification=EffectClassification(classification), decision=RecoveryDecision(decision),
            actions=tuple(RecoveryAction(action) for action in actions), reconciled_observation=reconciled,
        )
        if admission == "replace":
            plan = replace(plan)
    encoded = plan.to_mapping()
    assert encoded["classification"] == classification
    assert encoded["decision"] == decision
    assert encoded["actions"] == actions
    assert encoded["effect"]["proposal"] == VALID_PAYLOAD
    for attempt in encoded["effect"]["attempts"]:
        assert attempt["request"] == VALID_PAYLOAD
    for observed in encoded["effect"]["observations"]:
        assert observed["evidence"] == VALID_PAYLOAD
    if kind == "readback":
        assert encoded["effect"]["observations"] == []
        assert encoded["readback"]["evidence"] == VALID_PAYLOAD
        assert encoded["reconciled_observation"]["evidence"] == VALID_PAYLOAD
    wire = json.dumps(encoded, ensure_ascii=False, allow_nan=False).encode("utf-8", errors="strict")
    assert json.loads(wire) == encoded
    assert inputs == before

    # Every returned mapping is independent, and typed inputs must not become
    # the plan's owner merely because they already passed a constructor once.
    expected = deepcopy(encoded)
    for snapshot in (encoded, plan.to_mapping()):
        snapshot["effect"]["proposal"]["nested"]["items"].append("changed")
        for attempt in snapshot["effect"]["attempts"]:
            attempt["request"]["nested"]["items"].append("changed")
        for observed in snapshot["effect"]["observations"]:
            observed["evidence"]["nested"]["items"].append("changed")
        if snapshot["readback"]:
            snapshot["readback"]["evidence"]["nested"]["items"].append("changed")
            snapshot["reconciled_observation"]["evidence"]["nested"]["items"].append("changed")
    assert plan.to_mapping() == expected
    assert inputs == before
    if typed:
        source_effect = inputs["effect"]
        source_payloads = [source_effect.proposal]
        source_payloads += [item.request for item in source_effect.attempts]
        source_payloads += [item.evidence for item in source_effect.observations]
        source_payloads += [inputs["readback"].evidence] if "readback" in inputs else []
    else:
        source_effect = inputs["effect"]
        source_payloads = [source_effect["operation" if alias_only else "proposal"]]
        source_payloads += [item["payload" if alias_only else "request"]
                            for item in source_effect["original_attempts" if alias_only else "attempts"]]
        source_payloads += [item["details" if alias_only else "evidence"]
                            for item in source_effect["original_observations" if alias_only else "observations"]]
        source_payloads += [inputs["readback"]["details" if alias_only else "evidence"]] if "readback" in inputs else []
    for payload in source_payloads:
        payload["nested"]["items"].append("source changed")
    assert plan.to_mapping() == expected


def nested_evidence(depth, leaf="private-value"):
    value = leaf
    for _ in range(depth):
        value = {"private-key": value}
    return value


STRUCTURAL_ERRORS = {
    "dict-cycle": "recovery JSON container cycle",
    "list-cycle": "recovery JSON container cycle",
    "mixed-cycle": "recovery JSON container cycle",
    "depth": "recovery JSON depth limit exceeded",
    "nodes": "recovery JSON node limit exceeded",
}


def structural_evidence(case):
    if case == "dict-cycle":
        value = {}
        value["private-key"] = value
        return value
    if case == "list-cycle":
        value = []
        value.append(value)
        return {"private-key": value}
    if case == "mixed-cycle":
        value = {}
        value["private-key"] = [value]
        return value
    if case == "depth":
        return nested_evidence(65)
    # Only 30 distinct lists, but over a billion serialized occurrences.
    value = "private-value"
    for _ in range(30):
        value = [value, value]
    return {"private-key": value}


def assert_structural_rejection(operation, source, case):
    # Pickle's memo records cycles and sharing without expanding the graph or
    # relying on recursive equality of cyclic/compact exponential fixtures.
    before = pickle.dumps(source)
    with pytest.raises(ValueError) as error:
        operation()
    assert str(error.value) == STRUCTURAL_ERRORS[case]
    diagnostic = "".join(traceback.format_exception(error.value))
    assert "private-key" not in diagnostic
    assert "private-value" not in diagnostic
    assert pickle.dumps(source) == before


@pytest.mark.parametrize("constructor", [False, True], ids=["from-mapping", "constructor"])
@pytest.mark.parametrize("kind,field", PAYLOAD_FIELDS)
@pytest.mark.parametrize("case", STRUCTURAL_ERRORS)
def test_record_admission_bounds_recursive_evidence(constructor, kind, field, case):
    _, record = recovery_snapshot(kind)
    record[field] = structural_evidence(case)
    assert_structural_rejection(
        lambda: admit_record(kind, record, constructor=constructor), record, case,
    )


@pytest.mark.parametrize("typed", [False, True], ids=["mapping", "mutated-typed"])
@pytest.mark.parametrize("kind,field", PAYLOAD_FIELDS)
@pytest.mark.parametrize("case", STRUCTURAL_ERRORS)
def test_planning_bounds_recursive_evidence_at_every_boundary(typed, kind, field, case):
    inputs, record = recovery_snapshot(kind)
    if typed:
        inputs = {
            name: {"turn": TurnRecord, "effect": EffectRecord, "readback": ReadbackEvidence}[name].from_mapping(value)
            for name, value in inputs.items()
        }
        effect = inputs["effect"]
        record = {
            "effect": effect,
            "attempt": effect.attempts[0] if effect.attempts else None,
            "observation": effect.observations[0] if effect.observations else None,
            "readback": inputs.get("readback"),
        }[kind]
        getattr(record, field).update(structural_evidence(case))
    else:
        record[field] = structural_evidence(case)
    assert_structural_rejection(lambda: plan_recovery(**inputs), inputs, case)
    if kind != "readback":
        assert_structural_rejection(lambda: classify_effect(**inputs), inputs, case)


@pytest.mark.parametrize("kind", RECORD_TYPES)
@pytest.mark.parametrize("case", STRUCTURAL_ERRORS)
def test_recursive_extensions_cannot_bypass_admission(kind, case):
    inputs, record = recovery_snapshot(kind)
    record["private-key-extension"] = structural_evidence(case)
    assert_structural_rejection(lambda: admit_record(kind, record, constructor=False), inputs, case)
    assert_structural_rejection(lambda: plan_recovery(**inputs), inputs, case)
    if kind != "readback":
        assert_structural_rejection(lambda: classify_effect(**inputs), inputs, case)


@pytest.mark.parametrize("kind,field", [("attempt", "request"), ("observation", "evidence")])
@pytest.mark.parametrize("case", STRUCTURAL_ERRORS)
def test_effect_constructor_bounds_mutated_children(kind, field, case):
    inputs, _ = recovery_snapshot(kind)
    effect = EffectRecord.from_mapping(inputs["effect"])
    child = effect.attempts[0] if kind == "attempt" else effect.observations[0]
    getattr(child, field).update(structural_evidence(case))
    assert_structural_rejection(lambda: replace(effect), effect, case)


@pytest.mark.parametrize("boundary", ["effect", "readback", "reconciled_observation"])
@pytest.mark.parametrize("case", STRUCTURAL_ERRORS)
def test_plan_constructor_bounds_mutated_evidence(boundary, case):
    inputs, _ = recovery_snapshot("readback")
    plan = plan_recovery(**inputs)
    record = getattr(plan, boundary)
    payload = record.proposal if boundary == "effect" else record.evidence
    payload.update(structural_evidence(case))
    assert_structural_rejection(lambda: replace(plan), plan, case)


@pytest.mark.parametrize("leaf", [None, {}, []], ids=["scalar", "mapping", "list"])
def test_depth_64_is_admitted_and_depth_65_is_rejected(leaf):
    evidence = nested_evidence(64, leaf)
    record = EffectObservation("attempt-1", "success", evidence)
    assert record.evidence == evidence
    assert record.evidence is not evidence
    assert_structural_rejection(
        lambda: EffectObservation("attempt-1", "success", nested_evidence(65, leaf)), evidence, "depth",
    )


class GuardedList(list):
    def __init__(self, values, *, sentinel=False):
        super().__init__(values)
        self.visited = 0
        self.sentinel = sentinel

    def __iter__(self):
        for item in super().__iter__():
            self.visited += 1
            yield item
        if self.sentinel:
            raise AssertionError("traversal requested a later list sentinel")


@pytest.mark.parametrize("excess", [False, True], ids=["exact-limit", "first-excess"])
def test_node_budget_counts_root_key_list_and_each_element(excess):
    # Root mapping + key + list = 3; 199997 elements reach exactly 200000.
    items = GuardedList([None] * (199997 + excess), sentinel=excess)
    evidence = {"items": items}
    if excess:
        with pytest.raises(ValueError, match="^recovery JSON node limit exceeded$"):
            EffectObservation("attempt-1", "success", evidence)
    else:
        record = EffectObservation("attempt-1", "success", evidence)
        assert record.evidence == {"items": [None] * 199997}
        assert record.evidence["items"] is not items
    assert items.visited == 199997 + excess
    assert len(items) == 199997 + excess


class GuardedMapping(Mapping):
    def __init__(self, *, excess_at_key):
        self.excess_at_key = excess_at_key
        self.keys_visited = 0
        self.values_visited = 0

    def __len__(self):
        return 100000

    def __iter__(self):
        for key in ["head", *map(str, range(99998)), "excess"]:
            self.keys_visited += 1
            yield key
        raise AssertionError("traversal requested a later mapping sentinel")

    def __getitem__(self, key):
        if key == "excess" and self.excess_at_key:
            raise AssertionError("traversal requested the value after an excess key")
        self.values_visited += 1
        if key == "head":
            return [None] if self.excess_at_key else []
        return None


@pytest.mark.parametrize("excess_at_key", [False, True], ids=["excess-value", "excess-key"])
def test_mapping_keys_and_values_share_the_node_budget(excess_at_key):
    # Head consumes 3 nodes (or 4 with its element); 99998 key/value pairs
    # consume 199996 more. The last pair exceeds at its value (or its key).
    evidence = GuardedMapping(excess_at_key=excess_at_key)
    with pytest.raises(ValueError, match="^recovery JSON node limit exceeded$"):
        EffectObservation("attempt-1", "success", evidence)
    assert evidence.keys_visited == 100000
    assert evidence.values_visited == 100000 - excess_at_key


def test_depth_excess_key_does_not_request_its_value_or_a_later_key():
    evidence = nested_evidence(64, GuardedMapping(excess_at_key=True))
    with pytest.raises(ValueError, match="^recovery JSON depth limit exceeded$"):
        EffectObservation("attempt-1", "success", evidence)
    deepest = evidence
    for _ in range(64):
        deepest = deepest["private-key"]
    assert deepest.keys_visited == 1
    assert deepest.values_visited == 0


def test_depth_excess_list_element_does_not_request_a_later_sentinel():
    items = GuardedList([None], sentinel=True)
    evidence = nested_evidence(64, items)
    with pytest.raises(ValueError, match="^recovery JSON depth limit exceeded$"):
        EffectObservation("attempt-1", "success", evidence)
    assert items.visited == 1
    assert len(items) == 1


@pytest.mark.parametrize("excess", [False, True], ids=["exact-limit", "first-excess"])
def test_from_mapping_counts_the_record_root_and_uninterpreted_extension_nodes(excess):
    # Root, two keys, turn ID and extension list consume five nodes.
    items = GuardedList([None] * (199995 + excess), sentinel=excess)
    source = {"turn_id": "turn-17", "extension": items}
    if excess:
        with pytest.raises(ValueError, match="^recovery JSON node limit exceeded$"):
            TurnRecord.from_mapping(source)
    else:
        assert TurnRecord.from_mapping(source).to_mapping() == {"turn_id": "turn-17", "revision": "0"}
    assert items.visited == 199995 + excess
    assert source["extension"] is items
    assert len(items) == 199995 + excess


def test_from_mapping_depth_includes_the_record_wrapper():
    source = {"turn_id": "turn-17", "extension": nested_evidence(63)}
    assert TurnRecord.from_mapping(source).to_mapping() == {"turn_id": "turn-17", "revision": "0"}
    source["extension"] = nested_evidence(64)
    assert_structural_rejection(lambda: TurnRecord.from_mapping(source), source, "depth")


def test_node_budget_is_shared_across_sibling_subtrees_and_counts_repeated_occurrences():
    # 1 root + 4 keys + 4 lists + 4*49998 scalars = 200001 nodes.
    # The compact source has only one list. The fourth occurrence must fail
    # at its last scalar, rather than reset its budget or reuse a cached copy.
    child = GuardedList([None] * 49998)
    evidence = dict.fromkeys(("a", "b", "c", "d"), child)
    with pytest.raises(ValueError, match="^recovery JSON node limit exceeded$"):
        EffectObservation("attempt-1", "success", evidence)
    assert child.visited == 4 * 49998
    assert all(value is child for value in evidence.values())


def test_small_shared_subtrees_are_copied_as_independent_values():
    child = {"items": ["original"]}
    evidence = {"left": child, "right": child}
    record = EffectObservation("attempt-1", "success", evidence)
    assert record.evidence == {"left": {"items": ["original"]}, "right": {"items": ["original"]}}
    record.evidence["left"]["items"].append("copy edit")
    assert record.evidence["right"] == {"items": ["original"]}
    assert child == {"items": ["original"]}
    child["items"].append("source edit")
    assert record.evidence["right"] == {"items": ["original"]}


@pytest.mark.parametrize("case", STRUCTURAL_ERRORS)
@pytest.mark.parametrize("outcome,actions", [
    ("success", ["record_readback", "publish_success"]),
    ("failure", ["record_readback", "publish_failure"]),
])
def test_rejected_readback_preserves_unknown_fence_and_allows_deliberate_reconciliation(case, outcome, actions):
    inputs, readback = recovery_snapshot("readback")
    original = deepcopy(inputs["effect"])
    valid = deepcopy(readback)
    valid["outcome"] = outcome
    readback["evidence"] = structural_evidence(case)
    assert_structural_rejection(lambda: plan_recovery(**inputs), inputs, case)
    assert inputs["effect"] == original
    assert plan_recovery(inputs["turn"], inputs["effect"]).to_mapping()["actions"] == ["await_readback"]
    assert plan_recovery(inputs["turn"], inputs["effect"], readback=valid).to_mapping()["actions"] == actions
    assert inputs["effect"] == original


DIRECT_DISPOSITIONS = [
    ("proposal", "proposed_only", "dispatch_proposal", ["dispatch"]),
    ("unknown", "attempted_outcome_unknown", "await_readback", ["await_readback"]),
    ("success", "observed_success", "publish_observed", ["publish_success"]),
    ("failure", "observed_failure", "publish_observed", ["publish_failure"]),
    ("published", "published", "already_published", ["already_published"]),
    ("reconcile_success", "observed_success", "reconcile_readback", ["record_readback", "publish_success"]),
    ("reconcile_failure", "observed_failure", "reconcile_readback", ["record_readback", "publish_failure"]),
]


def direct_plan_fixture(scenario):
    _, classification, decision, actions = next(row for row in DIRECT_DISPOSITIONS if row[0] == scenario)
    original = proposal(attempt=deepcopy(ATTEMPT) if scenario != "proposal" else None)
    original["proposal"] = deepcopy(VALID_PAYLOAD)
    readback = None
    reconciled = None
    if scenario in ("success", "failure", "published"):
        original["observations"] = [observation("failure" if scenario == "failure" else "success")]
    if scenario == "published":
        original["published"] = {"attempt_id": "attempt-1", "outcome": "success", "observation_id": "obs-1"}
    if scenario.startswith("reconcile_"):
        # Preserve a previous failed attempt as well as the latest unknown one.
        original["observations"] = [observation("failure")]
        original["attempts"].append({**deepcopy(ATTEMPT), "attempt_id": "attempt-2", "sequence": 2})
        outcome = "success" if scenario == "reconcile_success" else "failure"
        readback = {
            "effect_id": "effect-write-8", "turn_id": "turn-17", "attempt_id": "attempt-2",
            "outcome": outcome, "evidence": deepcopy(VALID_PAYLOAD),
            "readback_id": "check-2", "turn_revision": "turn-r4", "attempt_sequence": 2,
        }
        reconciled = {
            "attempt_id": "attempt-2", "outcome": outcome,
            "evidence": deepcopy(VALID_PAYLOAD), "observation_id": "check-2",
        }
    expected = {
        "turn": turn(), "effect": original, "classification": classification,
        "decision": decision, "actions": actions, "readback": readback,
        "reconciled_observation": reconciled,
    }
    values = {
        "turn": TurnRecord(**turn()), "effect": EffectRecord.from_mapping(original),
        "classification": EffectClassification(classification), "decision": RecoveryDecision(decision),
        "actions": tuple(RecoveryAction(action) for action in actions),
        "readback": ReadbackEvidence(**readback) if readback else None,
        "reconciled_observation": EffectObservation(**reconciled) if reconciled else None,
    }
    return values, expected


@pytest.mark.parametrize("scenario,classification,decision,actions", DIRECT_DISPOSITIONS)
def test_direct_plan_has_complete_independent_mapping(scenario, classification, decision, actions):
    values, expected = direct_plan_fixture(scenario)
    before = deepcopy(values)
    plan = RecoveryPlan(**values)
    copied = replace(plan)
    assert plan.to_mapping() == copied.to_mapping() == expected
    assert json.loads(json.dumps(plan.to_mapping(), ensure_ascii=False, allow_nan=False).encode("utf-8")) == expected
    for candidate in (plan, copied):
        exported = candidate.to_mapping()
        exported["effect"]["proposal"]["nested"]["items"].append("changed")
        if exported["reconciled_observation"]:
            exported["readback"]["evidence"]["nested"]["items"].append("changed")
            exported["reconciled_observation"]["evidence"]["nested"]["items"].append("changed")
        assert candidate.to_mapping() == expected
    assert values == before
    values["effect"].proposal["nested"]["items"].append("caller edit")
    if values["readback"]:
        values["readback"].evidence["nested"]["items"].append("caller edit")
        values["reconciled_observation"].evidence["nested"]["items"].append("caller edit")
    assert plan.to_mapping() == copied.to_mapping() == expected


def assert_disposition_rejected(values, changes, via_replace, message, capsys):
    before = deepcopy(values)
    changed_before = deepcopy(changes)
    with pytest.raises((TypeError, ValueError)) as error:
        if via_replace:
            replace(RecoveryPlan(**values), **changes)
        else:
            RecoveryPlan(**{**values, **changes})
    assert str(error.value) == message
    diagnostic = "".join(traceback.format_exception(error.value))
    output = capsys.readouterr()
    for marker in ("private-identity", "private-key", "private-value"):
        assert marker not in diagnostic + output.out + output.err
    assert values == before
    assert changes == changed_before


@pytest.mark.parametrize("via_replace", [False, True], ids=["constructor", "replace"])
@pytest.mark.parametrize("scenario,changes", [
    # This fixture exported ['dispatch'] successfully before constructor validation.
    ("unknown", {"classification": EffectClassification.PROPOSED_ONLY,
                 "decision": RecoveryDecision.DISPATCH_PROPOSAL, "actions": (RecoveryAction.DISPATCH,)}),
    ("failure", {"actions": (RecoveryAction.PUBLISH_SUCCESS,)}),
    ("success", {"actions": (RecoveryAction.PUBLISH_FAILURE,)}),
    ("unknown", {"classification": EffectClassification.PUBLISHED,
                 "decision": RecoveryDecision.ALREADY_PUBLISHED, "actions": (RecoveryAction.ALREADY_PUBLISHED,)}),
    ("published", {"decision": RecoveryDecision.PUBLISH_OBSERVED, "actions": (RecoveryAction.PUBLISH_SUCCESS,)}),
    ("proposal", {"classification": EffectClassification.ATTEMPTED_OUTCOME_UNKNOWN}),
    ("unknown", {"actions": ()}),
    ("unknown", {"actions": (RecoveryAction.AWAIT_READBACK, RecoveryAction.DISPATCH)}),
    ("reconcile_success", {"actions": (RecoveryAction.PUBLISH_SUCCESS, RecoveryAction.RECORD_READBACK)}),
    ("reconcile_failure", {"actions": (RecoveryAction.RECORD_READBACK, RecoveryAction.PUBLISH_SUCCESS)}),
    ("reconcile_success", {"classification": EffectClassification.OBSERVED_FAILURE}),
    ("reconcile_success", {"actions": (RecoveryAction.RECORD_READBACK,)}),
    ("reconcile_success", {"actions": (RecoveryAction.RECORD_READBACK, RecoveryAction.PUBLISH_SUCCESS, RecoveryAction.DISPATCH)}),
])
def test_plan_rejects_contradictory_disposition(via_replace, scenario, changes, capsys):
    values, expected = direct_plan_fixture(scenario)
    assert_disposition_rejected(values, changes, via_replace, "recovery plan disposition contradicts its evidence", capsys)
    # Rejection cannot repair the inputs or remove the unknown-attempt fence.
    safe_actions = ["await_readback"] if scenario.startswith("reconcile_") else expected["actions"]
    assert plan_recovery(values["turn"], values["effect"]).to_mapping()["actions"] == safe_actions


@pytest.mark.parametrize("via_replace", [False, True], ids=["constructor", "replace"])
@pytest.mark.parametrize("field,value,message", [
    ("classification", "private-identity", "classification must be an EffectClassification"),
    ("decision", {"private-key": "private-value"}, "decision must be a RecoveryDecision"),
    ("actions", [RecoveryAction.AWAIT_READBACK], "actions must be a tuple of RecoveryAction values"),
    ("actions", [], "actions must be a tuple of RecoveryAction values"),
    ("actions", "private-value", "actions must be a tuple of RecoveryAction values"),
    ("actions", None, "actions must be a tuple of RecoveryAction values"),
    ("actions", ("private-identity",), "actions must be a tuple of RecoveryAction values"),
    ("actions", ({"private-key": "private-value"},), "actions must be a tuple of RecoveryAction values"),
])
def test_plan_rejects_unsupported_disposition_values(via_replace, field, value, message, capsys):
    values, _ = direct_plan_fixture("unknown")
    assert_disposition_rejected(values, {field: value}, via_replace, message, capsys)


@pytest.mark.parametrize("via_replace", [False, True], ids=["constructor", "replace"])
@pytest.mark.parametrize("child", ["turn", "effect", "attempt"])
def test_plan_checks_turn_ownership_and_all_attempt_revisions(via_replace, child, capsys):
    values, _ = direct_plan_fixture("reconcile_success")
    if child == "turn":
        changes = {"turn": replace(values["turn"], turn_id="private-identity")}
    elif child == "effect":
        changes = {"effect": replace(values["effect"], turn_id="private-identity")}
    else:
        attempts = values["effect"].attempts
        changes = {"effect": replace(values["effect"], attempts=(replace(attempts[0], revision="private-identity"), attempts[1]))}
    message = "effect attempt revision is stale for this turn" if child == "attempt" else "effect belongs to a different turn"
    assert_disposition_rejected(values, changes, via_replace, message, capsys)


@pytest.mark.parametrize("via_replace", [False, True], ids=["constructor", "replace"])
@pytest.mark.parametrize("field,value,message", [
    ("effect_id", "private-identity", "readback belongs to a different effect"),
    ("turn_id", "private-identity", "readback belongs to a different turn"),
    ("attempt_id", "attempt-1", "readback is stale; it must identify the latest attempt"),
    ("turn_revision", "private-identity", "readback revision is stale"),
    ("attempt_sequence", 1, "readback attempt sequence is stale"),
])
def test_direct_reconciliation_checks_readback_ownership(via_replace, field, value, message, capsys):
    values, _ = direct_plan_fixture("reconcile_success")
    changes = {"readback": replace(values["readback"], **{field: value})}
    assert_disposition_rejected(values, changes, via_replace, message, capsys)
    assert plan_recovery(values["turn"], values["effect"]).to_mapping()["actions"] == ["await_readback"]


@pytest.mark.parametrize("via_replace", [False, True], ids=["constructor", "replace"])
@pytest.mark.parametrize("field,value", [
    ("attempt_id", "private-identity"), ("outcome", "failure"), ("observation_id", "private-identity"),
    ("evidence", {"private-key": "private-value"}),
])
def test_reconciliation_requires_exact_observation(via_replace, field, value, capsys):
    values, _ = direct_plan_fixture("reconcile_success")
    changes = {"reconciled_observation": replace(values["reconciled_observation"], **{field: value})}
    assert_disposition_rejected(values, changes, via_replace, "reconciled observation must match readback", capsys)


@pytest.mark.parametrize("via_replace", [False, True], ids=["constructor", "replace"])
@pytest.mark.parametrize("scenario,change_kind", [
    ("unknown", "observation_only"), ("unknown", "readback_only"),
    ("unknown", "facts_without_decision"),
    ("reconcile_success", "missing_readback"), ("reconcile_success", "missing_observation"),
    ("success", "reconciliation"), ("failure", "reconciliation"),
    ("published", "reconciliation"), ("proposal", "reconciliation"),
])
def test_plan_rejects_missing_or_extraneous_reconciliation(via_replace, scenario, change_kind, capsys):
    values, _ = direct_plan_fixture(scenario)
    reconciliation, _ = direct_plan_fixture("reconcile_success")
    if change_kind == "observation_only":
        changes = {"reconciled_observation": reconciliation["reconciled_observation"]}
    elif change_kind == "readback_only":
        changes = {"readback": reconciliation["readback"]}
    elif change_kind == "missing_readback":
        changes = {"readback": None}
    elif change_kind == "missing_observation":
        changes = {"reconciled_observation": None}
    elif change_kind == "facts_without_decision":
        changes = {key: reconciliation[key] for key in ("readback", "reconciled_observation")}
    else:
        changes = {key: reconciliation[key] for key in (
            "readback", "reconciled_observation", "classification", "decision", "actions",
        )}
    message = ("readback is stale because the effect is not ambiguous" if change_kind == "reconciliation"
               else "recovery plan reconciliation facts contradict its decision")
    assert_disposition_rejected(values, changes, via_replace, message, capsys)


@pytest.mark.parametrize("scenario", ["reconcile_success", "reconcile_failure"])
def test_direct_reconciliation_allows_omitted_optional_readback_constraints(scenario):
    values, expected = direct_plan_fixture(scenario)
    values["readback"] = replace(values["readback"], turn_revision=None, attempt_sequence=None, readback_id="")
    values["reconciled_observation"] = replace(values["reconciled_observation"], observation_id="")
    for field in ("turn_revision", "attempt_sequence", "readback_id"):
        expected["readback"].pop(field)
    expected["reconciled_observation"].pop("observation_id")
    assert RecoveryPlan(**values).to_mapping() == expected
    assert replace(RecoveryPlan(**values)).to_mapping() == expected


@pytest.mark.parametrize("via_replace", [False, True], ids=["constructor", "replace"])
@pytest.mark.parametrize("read_value,observation_value", [(True, 1), (False, 0), (1, 1.0)])
def test_reconciliation_evidence_preserves_json_scalar_types(via_replace, read_value, observation_value, capsys):
    values, _ = direct_plan_fixture("reconcile_success")
    evidence = {"private-key": [{"private-value": read_value}]}
    values["readback"] = replace(values["readback"], evidence=evidence)
    values["reconciled_observation"] = replace(values["reconciled_observation"], evidence=evidence)
    changes = {"reconciled_observation": replace(
        values["reconciled_observation"], evidence={"private-key": [{"private-value": observation_value}]},
    )}
    assert_disposition_rejected(values, changes, via_replace, "reconciled observation must match readback", capsys)
    assert plan_recovery(values["turn"], values["effect"], readback=values["readback"]).to_mapping()["actions"] == [
        "record_readback", "publish_success",
    ]


@pytest.mark.parametrize("via_replace", [False, True], ids=["constructor", "replace"])
@pytest.mark.parametrize("field,message", [
    ("turn", "turn must be a TurnRecord"), ("effect", "effect must be an EffectRecord"),
    ("readback", "readback must be a ReadbackEvidence or None"),
    ("reconciled_observation", "reconciled_observation must be an EffectObservation or None"),
])
def test_plan_requires_typed_record_children(via_replace, field, message, capsys):
    values, _ = direct_plan_fixture("reconcile_success")
    assert_disposition_rejected(values, {field: {"private-key": "private-value"}}, via_replace, message, capsys)


EXPORT_ALIASES = ("to_mapping", "as_mapping", "to_record")


def assert_export_rejected(operation, retained, error_type, message, capsys, caplog):
    before = pickle.dumps(retained)
    result = "no mapping returned"
    with pytest.raises(error_type) as error:
        result = operation()
    assert result == "no mapping returned"
    assert str(error.value) == message
    output = capsys.readouterr()
    diagnostic = (
        str(error.value) + repr(error.value) + "".join(traceback.format_exception(error.value))
        + output.out + output.err + caplog.text
    )
    for marker in ("private-identity", "private-key", "private-value", "78173"):
        assert marker not in diagnostic
    assert pickle.dumps(retained) == before


@pytest.mark.parametrize("side", ["readback", "reconciled_observation"])
@pytest.mark.parametrize("edit", ["target_exists", "nested-bool-number", "nested-int-float", "empty"])
def test_exports_reject_edited_reconciliation_without_changing_unknown_effect(side, edit, capsys, caplog):
    original = proposal(attempt=deepcopy(ATTEMPT))
    readback = {
        "effect_id": "effect-write-8", "turn_id": "turn-17", "attempt_id": "attempt-1",
        "outcome": "success", "readback_id": "private-identity",
        "evidence": {"target_exists": True, "private-key": [{"private-value": 1}]},
    }
    original_before = deepcopy(original)
    readback_before = deepcopy(readback)
    plan = plan_recovery(turn(), original, readback=readback)
    expected = {
        "turn": turn(), "effect": original_before, "classification": "observed_success",
        "decision": "reconcile_readback", "actions": ["record_readback", "publish_success"],
        "readback": readback_before,
        "reconciled_observation": {
            "attempt_id": "attempt-1", "outcome": "success", "observation_id": "private-identity",
            "evidence": deepcopy(readback_before["evidence"]),
        },
    }
    earlier = plan.to_mapping()
    assert earlier == expected
    evidence = getattr(plan, side).evidence
    if edit == "target_exists":
        evidence["target_exists"] = False
    elif edit == "nested-bool-number":
        evidence["private-key"][0]["private-value"] = True
    elif edit == "nested-int-float":
        evidence["private-key"][0]["private-value"] = 1.0
    else:
        evidence.clear()
    message = ("readback evidence must be a nonempty JSON mapping" if side == "readback" and edit == "empty"
               else "reconciled observation must match readback")
    for alias in EXPORT_ALIASES:
        assert_export_rejected(getattr(plan, alias), plan, ValueError, message, capsys, caplog)
    assert plan.actions == (RecoveryAction.RECORD_READBACK, RecoveryAction.PUBLISH_SUCCESS)
    assert plan.effect.observations == ()
    assert earlier == expected
    assert original == original_before
    assert readback == readback_before
    assert plan_recovery(turn(), original).actions == (RecoveryAction.AWAIT_READBACK,)
    # Reconciliation is a separate deliberate call, not a repair during export.
    assert plan_recovery(turn(), original, readback=readback).to_mapping() == expected


def export_record_fixture(boundary):
    values, _ = direct_plan_fixture("reconcile_success")
    if boundary == "attempt":
        record = EffectAttempt("attempt-1", 1, "turn-r4", {})
        return record, record.request, record.to_mapping
    if boundary == "observation":
        record = EffectObservation("attempt-1", "success", {})
        return record, record.evidence, record.to_mapping
    if boundary == "effect":
        record = EffectRecord("effect-write-8", "turn-17", {})
        return record, record.proposal, record.to_mapping
    if boundary == "effect_attempt":
        record = values["effect"]
        return record, record.attempts[0].request, record.to_mapping
    if boundary == "effect_observation":
        record = values["effect"]
        return record, record.observations[0].evidence, record.to_mapping
    if boundary == "readback":
        record = values["readback"]
        return record, record.evidence, record.to_mapping
    plan = RecoveryPlan(**values)
    if boundary == "plan_effect":
        return plan, plan.effect.proposal, plan.to_mapping
    if boundary == "plan_attempt":
        return plan, plan.effect.attempts[0].request, plan.to_mapping
    if boundary == "plan_observation":
        return plan, plan.effect.observations[0].evidence, plan.to_mapping
    if boundary == "plan_readback":
        return plan, plan.readback.evidence, plan.to_mapping
    if boundary == "plan_reconciled_observation":
        return plan, plan.reconciled_observation.evidence, plan.to_mapping
    raise AssertionError(f"unknown test boundary: {boundary}")


EXPORT_EVIDENCE_FIELDS = {
    "attempt": "attempt request", "observation": "observation evidence", "effect": "proposal",
    "effect_attempt": "attempt request", "effect_observation": "observation evidence",
    "readback": "readback evidence", "plan_effect": "proposal", "plan_attempt": "attempt request",
    "plan_observation": "observation evidence", "plan_readback": "readback evidence",
    "plan_reconciled_observation": "observation evidence",
}

EXPORT_INVALID_PAYLOADS = [
    pytest.param(("private-value",), "must be JSON-compatible", id="unsupported-object"),
    pytest.param({78173: "private-value"}, "mapping keys must be strings", id="nonstring-key"),
    pytest.param(float("nan"), "must contain finite JSON numbers", id="nan"),
    pytest.param(float("inf"), "must contain finite JSON numbers", id="infinity"),
    pytest.param(float("-inf"), "must contain finite JSON numbers", id="negative-infinity"),
    pytest.param("private-value\ud800", "must contain only Unicode scalar values", id="high-surrogate"),
    pytest.param("private-value\udfff", "must contain only Unicode scalar values", id="low-surrogate"),
    pytest.param("\ud800\udfff", "must contain only Unicode scalar values", id="adjacent-surrogates"),
    pytest.param({"private-key\ud800": None}, "must contain only Unicode scalar values", id="surrogate-key"),
    pytest.param("depth", "recovery JSON depth limit exceeded", id="depth-limit"),
    pytest.param("nodes", "recovery JSON node limit exceeded", id="node-limit"),
    pytest.param("cycle", "recovery JSON container cycle", id="active-path-cycle"),
    pytest.param("list-cycle", "recovery JSON container cycle", id="list-cycle"),
    pytest.param("mixed-cycle", "recovery JSON container cycle", id="mixed-cycle"),
]


def export_invalid_value(invalid):
    if invalid == "depth":
        return nested_evidence(64)
    if invalid == "nodes":
        return structural_evidence("nodes")
    if invalid in ("list-cycle", "mixed-cycle"):
        return structural_evidence(invalid)
    if invalid == "cycle":
        value = {}
        value["private-key"] = value
        return value
    return invalid


@pytest.mark.parametrize("boundary", EXPORT_EVIDENCE_FIELDS)
@pytest.mark.parametrize("invalid,message_fragment", EXPORT_INVALID_PAYLOADS)
def test_exports_readmit_mutated_evidence_at_every_record_boundary(
    boundary, invalid, message_fragment, capsys, caplog,
):
    record, evidence, export = export_record_fixture(boundary)
    bad_value = export_invalid_value(invalid)
    evidence["private-key"] = bad_value
    if invalid in ("depth", "nodes", "cycle", "list-cycle", "mixed-cycle"):
        message = message_fragment
    else:
        message = f"{EXPORT_EVIDENCE_FIELDS[boundary]} {message_fragment}"
    error_type = TypeError if message_fragment in ("must be JSON-compatible", "mapping keys must be strings") else ValueError
    assert_export_rejected(export, record, error_type, message, capsys, caplog)


def test_plan_exports_reject_changed_identity_history_and_ownership_without_repair(capsys, caplog):
    values, _ = direct_plan_fixture("reconcile_success")
    plan = RecoveryPlan(**values)
    earlier = plan.to_mapping()
    plan.effect.attempts[0].request["private-key"] = "caller edit"
    plan.effect.proposal["private-key"] = "caller edit"
    object.__setattr__(plan.effect.attempts[0], "revision", "private-identity")
    for alias in EXPORT_ALIASES:
        assert_export_rejected(
            getattr(plan, alias), plan, ValueError, "effect attempt revision is stale for this turn",
            capsys, caplog,
        )
    assert earlier["actions"] == ["record_readback", "publish_success"]
    assert plan.actions == (RecoveryAction.RECORD_READBACK, RecoveryAction.PUBLISH_SUCCESS)


def test_valid_coherent_retained_reconciliation_edits_export_exact_detached_snapshots():
    original = proposal(attempt=deepcopy(ATTEMPT))
    original_before = deepcopy(original)
    readback = {
        "effect_id": "effect-write-8", "turn_id": "turn-17", "attempt_id": "attempt-1",
        "outcome": "success", "readback_id": "check-1",
        "evidence": {"target_exists": True, "nested": [1, True, 1.0], "text": "\U0001f680e\u0301" + r"\ud800"},
    }
    plan = plan_recovery(turn(), original, readback=readback)
    earlier = plan.to_mapping()
    edited = {"target_exists": False, "nested": [2, False, 2.0], "text": "\U0001f680e\u0301" + r"\ud800"}
    plan.readback.evidence.clear()
    plan.readback.evidence.update(deepcopy(edited))
    plan.reconciled_observation.evidence.clear()
    plan.reconciled_observation.evidence.update(deepcopy(edited))
    expected = deepcopy(earlier)
    expected["readback"]["evidence"] = deepcopy(edited)
    expected["reconciled_observation"]["evidence"] = deepcopy(edited)
    exports = [getattr(plan, alias)() for alias in EXPORT_ALIASES]
    assert exports == [expected] * len(EXPORT_ALIASES)
    for exported in exports:
        assert json.loads(json.dumps(exported, ensure_ascii=False, allow_nan=False).encode("utf-8", errors="strict")) == expected
    assert earlier["readback"]["evidence"] != edited
    exports[0]["readback"]["evidence"]["nested"].append("export edit")
    exports[1]["reconciled_observation"]["evidence"]["nested"].append("other export")
    assert exports[2] == expected
    assert plan.to_mapping() == expected
    assert original == original_before


@pytest.mark.parametrize("scenario,classification,decision,actions", DIRECT_DISPOSITIONS)
def test_all_dispositions_export_complete_current_evidence_after_valid_edits(scenario, classification, decision, actions):
    values, expected = direct_plan_fixture(scenario)
    sources_before = deepcopy(values)
    plan = RecoveryPlan(**values)
    earlier = plan.to_mapping()
    earlier_expected = deepcopy(expected)
    child = {"items": [None, True, False, 0, -17, 2.5, "", "\U0001f680e\u0301", r"\ud800"]}
    edited = {"left": child, "right": child}
    payloads = [(plan.effect.proposal, expected["effect"]["proposal"])]
    payloads += [(item.request, raw["request"]) for item, raw in zip(plan.effect.attempts, expected["effect"]["attempts"])]
    payloads += [(item.evidence, raw["evidence"]) for item, raw in zip(plan.effect.observations, expected["effect"]["observations"])]
    if plan.readback is not None:
        payloads += [
            (plan.readback.evidence, expected["readback"]["evidence"]),
            (plan.reconciled_observation.evidence, expected["reconciled_observation"]["evidence"]),
        ]
    for retained, raw in payloads:
        retained["retained_edit"] = edited
        raw["retained_edit"] = deepcopy(edited)

    exports = [getattr(plan, alias)() for alias in EXPORT_ALIASES]
    for exported in exports:
        assert exported == expected
        wire = json.dumps(exported, ensure_ascii=False, allow_nan=False).encode("utf-8", errors="strict")
        assert json.loads(wire) == expected
    # Shared acyclic caller values become independent JSON occurrences.
    exports[0]["effect"]["proposal"]["retained_edit"]["left"]["items"].append("export edit")
    assert exports[0]["effect"]["proposal"]["retained_edit"]["right"] == child
    assert exports[1] == exports[2] == expected
    assert plan.to_mapping() == expected
    assert earlier == earlier_expected
    assert values == sources_before
    child["items"].append("caller edit")
    assert exports[1] == exports[2] == expected


@pytest.mark.parametrize("kind,field", IDENTITY_FIELDS)
def test_every_record_export_readmits_edited_identity_fields(kind, field, capsys, caplog):
    _, original = recovery_snapshot(kind)
    record = admit_record(kind, original, constructor=True)
    object.__setattr__(record, field, "private-identity\ud800")
    boundary = {
        ("effect", "turn_id"): "effect turn_id", ("attempt", "revision"): "attempt revision",
        ("observation", "attempt_id"): "observation attempt_id",
        ("publication", "attempt_id"): "published attempt_id",
    }.get((kind, field), f"readback {field}" if kind == "readback" and field != "readback_id" else field)
    assert_export_rejected(
        record.to_mapping, record, ValueError, f"{boundary} must contain only Unicode scalar values", capsys, caplog,
    )


@pytest.mark.parametrize("field,value,message", [
    ("classification", EffectClassification.OBSERVED_FAILURE, "recovery plan disposition contradicts its evidence"),
    ("decision", RecoveryDecision.PUBLISH_OBSERVED, "recovery plan reconciliation facts contradict its decision"),
    ("actions", (), "recovery plan disposition contradicts its evidence"),
    ("actions", (RecoveryAction.PUBLISH_SUCCESS, RecoveryAction.RECORD_READBACK), "recovery plan disposition contradicts its evidence"),
    ("actions", (RecoveryAction.RECORD_READBACK, RecoveryAction.PUBLISH_FAILURE), "recovery plan disposition contradicts its evidence"),
    ("actions", (RecoveryAction.RECORD_READBACK, RecoveryAction.PUBLISH_SUCCESS, RecoveryAction.DISPATCH), "recovery plan disposition contradicts its evidence"),
    ("readback", None, "recovery plan reconciliation facts contradict its decision"),
    ("reconciled_observation", None, "recovery plan reconciliation facts contradict its decision"),
])
def test_export_rejects_changed_complete_disposition(field, value, message, capsys, caplog):
    values, expected = direct_plan_fixture("reconcile_success")
    plan = RecoveryPlan(**values)
    earlier = plan.to_mapping()
    object.__setattr__(plan, field, value)
    for alias in EXPORT_ALIASES:
        assert_export_rejected(getattr(plan, alias), plan, ValueError, message, capsys, caplog)
    assert earlier == expected


@pytest.mark.parametrize("child,field,value,message", [
    ("readback", "effect_id", "private-identity", "readback belongs to a different effect"),
    ("readback", "turn_id", "private-identity", "readback belongs to a different turn"),
    ("readback", "attempt_id", "attempt-1", "readback is stale; it must identify the latest attempt"),
    ("readback", "turn_revision", "private-identity", "readback revision is stale"),
    ("readback", "attempt_sequence", 1, "readback attempt sequence is stale"),
    ("readback", "readback_id", "private-identity", "reconciled observation must match readback"),
    ("reconciled_observation", "attempt_id", "private-identity", "reconciled observation must match readback"),
    ("reconciled_observation", "outcome", "failure", "reconciled observation must match readback"),
    ("reconciled_observation", "observation_id", "private-identity", "reconciled observation must match readback"),
])
def test_export_rechecks_readback_identity_and_observation_coherence(child, field, value, message, capsys, caplog):
    values, expected = direct_plan_fixture("reconcile_success")
    sources_before = deepcopy(values)
    plan = RecoveryPlan(**values)
    earlier = plan.to_mapping()
    object.__setattr__(getattr(plan, child), field, value)
    for alias in EXPORT_ALIASES:
        assert_export_rejected(getattr(plan, alias), plan, ValueError, message, capsys, caplog)
    assert earlier == expected
    assert values == sources_before


@pytest.mark.parametrize("in_plan", [False, True], ids=["effect", "plan"])
@pytest.mark.parametrize("edit,message", [
    ("duplicate", "attempt_id values must be unique"),
    ("sequence", "attempt sequences must be strictly increasing"),
    ("observation", "observation refers to an unknown attempt"),
    ("publication", "published outcome must match its observed outcome"),
])
def test_export_readmits_current_nested_history(in_plan, edit, message, capsys, caplog):
    values, _ = direct_plan_fixture("reconcile_success" if edit != "publication" else "published")
    plan = RecoveryPlan(**values)
    record = plan if in_plan else plan.effect
    effect = plan.effect
    if edit == "duplicate":
        object.__setattr__(effect.attempts[-1], "attempt_id", "attempt-1")
    elif edit == "sequence":
        object.__setattr__(effect.attempts[-1], "sequence", 1)
    elif edit == "observation":
        object.__setattr__(effect.observations[0], "attempt_id", "private-identity")
    else:
        object.__setattr__(effect.published, "outcome", "failure")
    assert_export_rejected(record.to_mapping, record, ValueError, message, capsys, caplog)


@pytest.mark.parametrize("boundary", ["observation", "plan_effect"])
@pytest.mark.parametrize("depth", [64, 65])
def test_export_preserves_exact_depth_limit(boundary, depth):
    _, evidence, export = export_record_fixture(boundary)
    evidence.clear()
    evidence.update(nested_evidence(depth, []))
    if depth == 65:
        with pytest.raises(ValueError, match="^recovery JSON depth limit exceeded$"):
            export()
    else:
        result = export()
        payload = result["evidence"] if boundary == "observation" else result["effect"]["proposal"]
        assert payload == nested_evidence(64, [])
        json.dumps(result, ensure_ascii=False, allow_nan=False).encode("utf-8", errors="strict")


@pytest.mark.parametrize("boundary", ["observation", "plan_effect"])
@pytest.mark.parametrize("excess", [False, True], ids=["exact-limit", "first-excess"])
def test_export_preserves_exact_node_limit_and_stops_before_later_elements(boundary, excess):
    _, evidence, export = export_record_fixture(boundary)
    items = GuardedList([None] * (199997 + excess), sentinel=excess)
    evidence.clear()
    evidence["items"] = items
    if excess:
        with pytest.raises(ValueError, match="^recovery JSON node limit exceeded$"):
            export()
        assert items.visited == 199998
    else:
        result = export()
        payload = result["evidence"] if boundary == "observation" else result["effect"]["proposal"]
        assert payload == {"items": [None] * 199997}
        json.dumps(result, ensure_ascii=False, allow_nan=False).encode("utf-8", errors="strict")


@pytest.mark.parametrize("boundary", ["observation", "plan_readback"])
@pytest.mark.parametrize("excess_at_key", [False, True], ids=["excess-value", "excess-key"])
def test_export_stops_before_later_mapping_keys_and_excess_key_values(boundary, excess_at_key):
    record, _, export = export_record_fixture(boundary)
    evidence = GuardedMapping(excess_at_key=excess_at_key)
    child = record if boundary == "observation" else record.readback
    object.__setattr__(child, "evidence", evidence)
    with pytest.raises(ValueError, match="^recovery JSON node limit exceeded$"):
        export()
    assert evidence.keys_visited == 100000
    assert evidence.values_visited == 100000 - excess_at_key


@pytest.mark.parametrize("container", ["mapping", "list"])
def test_export_depth_excess_stops_before_lookups_and_later_items(container):
    record = EffectObservation("attempt-1", "success", {})
    child = GuardedMapping(excess_at_key=True) if container == "mapping" else GuardedList([None], sentinel=True)
    record.evidence.update(nested_evidence(64, child))
    with pytest.raises(ValueError, match="^recovery JSON depth limit exceeded$"):
        record.to_mapping()
    if container == "mapping":
        assert child.keys_visited == 1
        assert child.values_visited == 0
    else:
        assert child.visited == 1


@pytest.mark.parametrize("boundary", ["attempt", "plan_readback"])
@pytest.mark.parametrize("failure_at", ["keys", "lookup", "elements"])
def test_export_preserves_caller_mapping_and_iterator_exception_ownership(boundary, failure_at):
    failure = RuntimeError("caller-owned private-value")

    class FailingMapping(Mapping):
        def __len__(self):
            return 1

        def __iter__(self):
            if failure_at == "keys":
                raise failure
            yield "private-key"

        def __getitem__(self, key):
            raise failure

    class FailingList(list):
        def __iter__(self):
            raise failure

    _, evidence, export = export_record_fixture(boundary)
    evidence["private-key"] = FailingList() if failure_at == "elements" else FailingMapping()
    with pytest.raises(RuntimeError) as error:
        export()
    assert error.value is failure


OPTIONAL_RECEIPT_FIELDS = [
    ("observation", "observation_id"),
    ("publication", "publication_id"),
    ("publication", "observation_id"),
    ("readback", "readback_id"),
]


@pytest.mark.parametrize("kind,field", OPTIONAL_RECEIPT_FIELDS)
@pytest.mark.parametrize("invalid", [0, False, None, [], 78173, {"private-key": "private-value"}])
def test_optional_receipt_ids_reject_nonstrings_at_admission_and_export(kind, field, invalid, capsys, caplog):
    _, raw = recovery_snapshot(kind)
    record = admit_record(kind, raw, constructor=True)
    earlier = record.to_mapping()
    earlier_before = deepcopy(earlier)
    supplied = {**raw, field: invalid}
    message = f"{field} must be a nonempty string"
    assert_export_rejected(
        lambda: admit_record(kind, supplied, constructor=True), supplied, ValueError, message, capsys, caplog,
    )
    assert_export_rejected(
        lambda: replace(record, **{field: invalid}), record, ValueError, message, capsys, caplog,
    )
    # Mapping admission keeps its null compatibility, but must not coerce other
    # supplied nonstrings to the empty-string sentinel, under either spelling.
    if invalid is not None:
        spellings = (field,) if kind == "publication" and field == "observation_id" else (field, "id")
        for spelling in spellings:
            mapped = {key: value for key, value in raw.items() if key != field}
            mapped[spelling] = invalid
            assert_export_rejected(
                lambda: admit_record(kind, mapped, constructor=False), mapped, ValueError, message, capsys, caplog,
            )
    object.__setattr__(record, field, invalid)
    assert_export_rejected(record.to_mapping, record, ValueError, message, capsys, caplog)
    assert earlier == earlier_before


def test_invalid_retained_readback_id_cannot_reconcile_or_export_a_plan(capsys, caplog):
    original = proposal(attempt=deepcopy(ATTEMPT))
    before = deepcopy(original)
    readback = ReadbackEvidence(
        "effect-write-8", "turn-17", "attempt-1", "success",
        {"private-key": "private-value"}, readback_id="check-1",
    )
    plan = plan_recovery(turn(), original, readback=readback)
    earlier = plan.to_mapping()
    earlier_before = deepcopy(earlier)
    object.__setattr__(readback, "readback_id", 0)
    assert_export_rejected(
        lambda: plan_recovery(turn(), original, readback=readback), original,
        ValueError, "readback_id must be a nonempty string", capsys, caplog,
    )
    object.__setattr__(plan.readback, "readback_id", False)
    for alias in EXPORT_ALIASES:
        assert_export_rejected(
            getattr(plan, alias), plan, ValueError, "readback_id must be a nonempty string", capsys, caplog,
        )
    assert earlier == earlier_before
    assert original == before
    safe = plan_recovery(turn(), original)
    assert safe.classification is EffectClassification.ATTEMPTED_OUTCOME_UNKNOWN
    assert safe.actions == (RecoveryAction.AWAIT_READBACK,)
    assert plan.actions == (RecoveryAction.RECORD_READBACK, RecoveryAction.PUBLISH_SUCCESS)


@pytest.mark.parametrize("outcome,actions", [
    ("success", ["record_readback", "publish_success"]),
    ("failure", ["record_readback", "publish_failure"]),
])
def test_unicode_receipt_ids_are_exported_exactly_and_reconcile_only_the_unknown_attempt(outcome, actions):
    observed = EffectObservation("a", "success", {}, observation_id="obs-\U0001f680e\u0301")
    published = PublishedOutcome("a", "success", publication_id="pub-\U0001d11ea\u0301", observation_id="obs-\U0001f680e\u0301")
    assert replace(observed).to_mapping() == {
        "attempt_id": "a", "outcome": "success", "evidence": {}, "observation_id": "obs-\U0001f680e\u0301",
    }
    assert replace(published).to_mapping() == {
        "attempt_id": "a", "outcome": "success",
        "publication_id": "pub-\U0001d11ea\u0301", "observation_id": "obs-\U0001f680e\u0301",
    }
    original = proposal(attempt=deepcopy(ATTEMPT))
    before = deepcopy(original)
    readback = ReadbackEvidence(
        "effect-write-8", "turn-17", "attempt-1", outcome, {"verified": True},
        readback_id="read-\U0001f6f0o\u0301",
    )
    expected_readback = {
        "effect_id": "effect-write-8", "turn_id": "turn-17", "attempt_id": "attempt-1",
        "outcome": outcome, "evidence": {"verified": True}, "readback_id": "read-\U0001f6f0o\u0301",
    }
    assert replace(readback).to_mapping() == expected_readback
    plan = plan_recovery(turn(), original, readback=readback)
    exported = plan.to_mapping()
    assert exported["readback"] == expected_readback
    assert exported["reconciled_observation"] == {
        "attempt_id": "attempt-1", "outcome": outcome, "evidence": {"verified": True},
        "observation_id": "read-\U0001f6f0o\u0301",
    }
    assert exported["actions"] == actions
    assert plan.reconciled_observation.observation_id == "read-\U0001f6f0o\u0301"
    assert exported["effect"] == original == before


def test_empty_typed_receipt_ids_and_absent_or_null_mapping_ids_are_omitted():
    records = [
        (EffectObservation("a", "success", {}, observation_id=""),
         {"attempt_id": "a", "outcome": "success", "evidence": {}}),
        (PublishedOutcome("a", "success", publication_id="", observation_id=""),
         {"attempt_id": "a", "outcome": "success"}),
        (ReadbackEvidence("e", "t", "a", "success", {"verified": True}, readback_id=""),
         {"effect_id": "e", "turn_id": "t", "attempt_id": "a", "outcome": "success", "evidence": {"verified": True}}),
    ]
    for record, expected in records:
        assert replace(record).to_mapping() == expected
        assert type(record).from_mapping(expected).to_mapping() == expected
        fields = [field for kind, field in OPTIONAL_RECEIPT_FIELDS if RECORD_TYPES[kind] is type(record)]
        for spelling in ("canonical", "alias"):
            supplied = dict(expected)
            for field in fields:
                key = "id" if spelling == "alias" and field == fields[0] else field
                supplied[key] = None
            assert type(record).from_mapping(supplied).to_mapping() == expected
