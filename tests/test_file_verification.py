"""Snapshot binding checks plus installed, scripted SSE with real Windows children."""

from contextlib import closing
from dataclasses import replace
import hashlib
import inspect
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys

import pytest

from plaino.file_tools import ScopedFiles
from plaino.file_verification import file_verification_tool
from plaino.grant_store import GrantStore
from plaino.process_tools import (
    CapturedOutput, LocalProcessProvider, ProcessObservation, ProcessRequest, ProcessWorld,
)
from plaino.session import ToolObservations
from plaino.store import TurnStore
from plaino.tool_permissions import grant_permission
from plaino.world_tools import GrantSelection, WorldPreconditionError, WorldTools
from test_cli import installed_cli, provider, sse_reply, sse_wire
from test_streaming_store import events, tool_call, tool_stream


ORIGINAL = b"Python 3.14\r\n"
REVISION = "sha256:" + hashlib.sha256(ORIGINAL).hexdigest()
ARGUMENTS = {"operation_id": "verify-7", "path": "version.txt", "revision": REVISION}
CHILD = ("import sys; from pathlib import Path; data=sys.stdin.buffer.read(); "
         "Path('received.txt').write_bytes(data); "
         "runs=Path('runs.txt'); runs.write_bytes((runs.read_bytes() if runs.exists() else b'')+b'verify-7\\n'); "
         "assert data==b'Python 3.14\\r\\n'; print('verified')")


def request_for(root, **changes):
    request = ProcessRequest(sys.executable, ("-I", "-B", "-W", "error", "-c", CHILD),
                             str(root), "replace", {}, 10, "", 64, 64, 64)
    return replace(request, **changes)


def output_for(call, output):
    return {"type": "function_call_output", "call_id": call["call_id"], "output": json.dumps(output)}


class ObservedProvider:
    def __init__(self, *, incomplete=False):
        self.launches = []
        self.incomplete = incomplete

    def launch(self, operation_id, request):
        self.launches.append((operation_id, request))
        return request

    def readback(self, request):
        return ProcessObservation(0, True, CapturedOutput(b"ok", 2, True), CapturedOutput(b"", 0, True),
                                  0 if self.incomplete else len(request.stdin.encode()), not self.incomplete)


def test_definition_is_lazy_and_binds_host_configuration(tmp_path, monkeypatch):
    files = ScopedFiles(tmp_path)
    observed = ObservedProvider()
    world = ProcessWorld(observed, authorize=lambda request: True)
    verifier = request_for(tmp_path)
    for method in ("inspect_file", "read_file"):
        monkeypatch.setattr(files, method, lambda *args: pytest.fail("pre-grant source read"))
    definition = file_verification_tool(files, world, verifier=verifier, binding="trusted-v1")
    definition.preflight(**ARGUMENTS)
    assert definition.name == "verify_file" and definition.effect == "external"
    assert set(definition.parameters["properties"]) == set(ARGUMENTS)
    assert definition.parameters["additionalProperties"] is False and not observed.launches
    assert file_verification_tool(files, world, verifier=verifier, binding="trusted-v1").binding == definition.binding
    for changed in (replace(verifier, argv=("-V",)), replace(verifier, max_input_bytes=63),
                    replace(verifier, max_stdout_bytes=63), replace(verifier, timeout_seconds=9),
                    replace(verifier, environment={"MODE": "check"})):
        assert file_verification_tool(files, world, verifier=changed, binding="trusted-v1").binding != definition.binding
    assert file_verification_tool(ScopedFiles(tmp_path, max_read_bytes=32), world,
                                  verifier=verifier, binding="trusted-v1").binding != definition.binding
    other = tmp_path / "other"
    other.mkdir()
    assert file_verification_tool(ScopedFiles(other), world, verifier=verifier,
                                  binding="trusted-v1").binding != definition.binding
    for invalid in (replace(verifier, stdin="data"), replace(verifier, environment_policy="inherit")):
        with pytest.raises(ValueError):
            file_verification_tool(files, world, verifier=invalid, binding="trusted-v1")
    for changes in ({"path": "../version.txt"}, {"operation_id": ""}, {"revision": "latest"}):
        with pytest.raises(WorldPreconditionError):
            definition.preflight(**{**ARGUMENTS, **changes})


@pytest.mark.parametrize("case,code", [
    ("stale", "stale_revision"), ("missing", "not_found"), ("invalid", "invalid_encoding"),
    ("allowance", "input_too_large"), ("read_budget", "read_too_large"),
    ("changed_after_inspect", "stale_revision"),
])
def test_refuse_uncaptured_input_without_launch(tmp_path, monkeypatch, case, code):
    source = tmp_path / "version.txt"
    source.write_bytes(ORIGINAL)
    observed = ObservedProvider()
    files = ScopedFiles(tmp_path, max_read_bytes=4 if case == "read_budget" else 64)
    if case == "changed_after_inspect":
        read = files.read_file
        def change_then_read(*args):
            source.write_bytes(b"Python 3.15\r\n")
            return read(*args)
        monkeypatch.setattr(files, "read_file", change_then_read)
    elif case == "stale":
        source.write_bytes(b"Python 3.15\r\n")
    elif case == "missing":
        source.unlink()
    elif case == "invalid":
        source.write_bytes(b"\xff")
    definition = file_verification_tool(files, ProcessWorld(observed, authorize=lambda request: True),
                                        verifier=request_for(tmp_path, max_input_bytes=4 if case == "allowance" else 64),
                                        binding="trusted-v1")
    output = definition.execute(**ARGUMENTS)
    assert output["error"]["code"] == code and output["verified"] is False and output["native"] is None
    call = tool_call("check-1", "verify_file", json.dumps(ARGUMENTS))
    assert definition.settled(call, output_for(call, output)) is True and observed.launches == []


@pytest.mark.parametrize("case", ["no_grant", "changed_grant", "changed_arguments", "denied"])
def test_grant_and_launch_authority_prevent_child(tmp_path, monkeypatch, case):
    (tmp_path / "version.txt").write_bytes(ORIGINAL)
    files = ScopedFiles(tmp_path)
    observed = ObservedProvider()
    definition = file_verification_tool(files, ProcessWorld(observed, authorize=lambda request: False),
                                        verifier=request_for(tmp_path), binding="trusted-v1")
    with TurnStore(tmp_path / "turn.sqlite") as store:
        store.create_session("chat")
        grants = GrantStore(tmp_path / "grants.sqlite")
        tools = WorldTools(session_id="chat", store=store, grants=grants, tools=[definition],
                           observations=ToolObservations(), clock=lambda: 110,
                           select_grant=lambda item: None if case == "no_grant" else GrantSelection("approval", 1))
        grant = grant_permission(tools.proposal("verify_file", ARGUMENTS), source="user", user_event_id="approval",
                                 grant_id="approval", now=100, expires_at=200, one_use=True)
        grants.create(grant)
        if case == "changed_grant":
            grants.revoke("approval", expected_revision=1, source="user", user_event_id="revoke", now=105)
        if case != "denied":
            monkeypatch.setattr(files, "inspect_file", lambda *args: pytest.fail("read before grant"))
        arguments = {**ARGUMENTS, "operation_id": "other"} if case == "changed_arguments" else ARGUMENTS
        call = tool_call("check-1", "verify_file", json.dumps(arguments))
        store.begin_turn("chat", "turn-1", {"model": "fixture"})
        store.record_attempt("turn-1", "effect-1", call)
        result = json.loads(tools.dispatch(call)["output"])
        if case == "denied":
            assert result["native"]["state"] == "denied" and result["verified"] is False
        else:
            assert result["error"]["code"] == {"no_grant": "no_grant", "changed_grant": "stale_grant_revision",
                                                "changed_arguments": "scope_mismatch"}[case]
        assert len(grants.list_receipts("chat", max_receipts=1, max_bytes=8192)) == (1 if case == "denied" else 0)
        assert observed.launches == []


@pytest.mark.parametrize("case", ["nonzero", "truncated", "incomplete", "malformed", "unknown", "mismatched"])
def test_unsuccessful_checks_do_not_become_verified(tmp_path, case):
    (tmp_path / "version.txt").write_bytes(ORIGINAL)
    with LocalProcessProvider() as provider:
        observed = ObservedProvider(incomplete=True) if case == "incomplete" else provider
        class ResultWorld(ProcessWorld):
            def run_process(self, **arguments):
                if case == "malformed":
                    return {"state": "exited", "operation_id": "verify-7", "exit_code": 0}
                if case == "unknown":
                    return {"state": "unknown", "operation_id": "verify-7"}
                result = super().run_process(**arguments)
                return {**result, "operation_id": "wrong-operation"} if case == "mismatched" else result
        command = CHILD + ("; sys.exit(7)" if case == "nonzero" else "")
        verifier = request_for(tmp_path, argv=("-I", "-B", "-W", "error", "-c", command),
                               max_stdout_bytes=1 if case == "truncated" else 64)
        definition = file_verification_tool(ScopedFiles(tmp_path), ResultWorld(observed, authorize=lambda request: True),
                                            verifier=verifier, binding="trusted-v1")
        output = definition.execute(**ARGUMENTS)
        call = tool_call("check-1", "verify_file", json.dumps(ARGUMENTS))
        assert output["verified"] is False and "stdin" not in json.dumps(output)
        assert definition.settled(call, output_for(call, output)) is (case in ("nonzero", "truncated", "incomplete"))
        if case in ("nonzero", "truncated", "mismatched"):
            assert (tmp_path / "runs.txt").read_bytes() == b"verify-7\n"
            assert (tmp_path / "received.txt").read_bytes() == ORIGINAL
        if case == "incomplete":
            assert len(observed.launches) == 1 and output["native"]["input_complete"] is False


@pytest.mark.parametrize("raw", [b"", "\ufeffcaf\u00e9\r\n".encode("utf-8")])
def test_exact_utf8_and_empty_snapshot_at_input_limit(tmp_path, raw):
    (tmp_path / "version.txt").write_bytes(raw)
    arguments = {**ARGUMENTS, "revision": "sha256:" + hashlib.sha256(raw).hexdigest()}
    observed = ObservedProvider()
    definition = file_verification_tool(ScopedFiles(tmp_path), ProcessWorld(observed, authorize=lambda request: True),
                                        verifier=request_for(tmp_path, max_input_bytes=len(raw)), binding="trusted-v1")
    output = definition.execute(**arguments)
    call = tool_call("check-1", "verify_file", json.dumps(arguments))
    assert definition.settled(call, output_for(call, output)) is True
    assert output["verified"] is True and output["input_bytes"] == len(raw)
    (operation_id, request), = observed.launches
    assert operation_id == "verify-7" and request.stdin.encode("utf-8") == raw


def installed_snapshot_host():
    import base64
    from dataclasses import replace
    import hashlib
    import json
    from pathlib import Path
    import sys
    import time
    target, base, state, lost, child = sys.argv[1:]
    sys.path.insert(0, target)
    import plaino
    from plaino.file_tools import ScopedFiles
    from plaino.file_verification import file_verification_tool
    from plaino.grant_store import GrantStore
    from plaino.process_tools import AmbiguousLaunch, LocalProcessProvider, ProcessRequest, ProcessWorld
    from plaino.responses import ResponsesClient
    from plaino.session import ToolObservations, TurnError, TurnRunner
    from plaino.store import TurnStore
    from plaino.streaming_store import DurableStreamingTurnError, DurableStreamingTurnRunner
    from plaino.tool_permissions import grant_permission
    from plaino.world_tools import GrantSelection, WorldDispatchError, WorldTools
    assert Path(plaino.__file__).resolve().parent == Path(target) / "plaino"
    lost = lost == "True"
    root = Path.cwd()
    original = b"Python 3.14\r\n"
    revision = "sha256:" + hashlib.sha256(original).hexdigest()
    arguments = {"operation_id": "verify-7", "path": "version.txt", "revision": revision}
    verifier = ProcessRequest(sys.executable, ("-I", "-B", "-W", "error", "-c", child),
                              str(root), "replace", {}, 10, "", 64, 64, 64)
    admissions, launches, selections = [], [], []
    proposal = None
    selection = GrantSelection("approval", 1)
    def authorize(request):
        assert request == replace(verifier, stdin="Python 3.14\r\n")
        admissions.append(request)
        (root / "version.txt").write_bytes(b"Python 3.15\r\n")
        return True
    class Verifier(LocalProcessProvider):
        def launch(self, operation_id, request):
            receipt, = GrantStore("grants.sqlite").list_receipts("chat", max_receipts=1, max_bytes=8192)
            assert receipt.grant.proposal == proposal and receipt.call_id == "check-1"
            assert operation_id == "verify-7" and len(admissions) == 1
            launches.append(operation_id)
            handle = super().launch(operation_id, request)
            if lost:
                raise AmbiguousLaunch(handle)
            return handle
    def compose(store):
        observations = ToolObservations()
        def select(item):
            selections.append(item["call_id"])
            return selection
        tools = WorldTools(session_id="chat", store=store, grants=GrantStore("grants.sqlite"),
                           tools=[definition], observations=observations, clock=lambda: 110,
                           select_grant=select)
        runner = DurableStreamingTurnRunner(client, store, tools=tools, tool_observations=observations)
        return tools, runner
    def blocked(runner):
        try:
            runner.run("chat", "Verify again", model="fixture", max_tool_rounds=1)
        except (TurnError, DurableStreamingTurnError) as error:
            assert error.code == "needs_reconciliation"
        else:
            raise AssertionError("unknown verification allowed a successor")
    client = ResponsesClient(base, timeout=5)
    with Verifier() as provider:
        world = ProcessWorld(provider, authorize=authorize)
        definition = file_verification_tool(ScopedFiles(root), world, verifier=verifier, binding="local-v1")
        with TurnStore(state) as store:
            store.create_session("chat")
            tools, runner = compose(store)
            proposal = tools.proposal("verify_file", arguments)
            tools.grants.create(grant_permission(proposal, source="user", user_event_id="approved-check",
                                                grant_id="approval", now=100, expires_at=200, one_use=True))
            assert not admissions and not launches and not tools.observations.events()
            with tools.bind_stream(runner):
                if lost:
                    blocked(runner)
                else:
                    result = runner.run("chat", "Verify again", model="fixture", max_tool_rounds=1)
                    assert result.publication["messages"][-1]["content"] == "Verified Python 3.14."
                    print(result.publication["messages"][-1]["content"])
            attempted, terminal = tools.observations.events()
            assert attempted["phase"] == "attempted" and terminal["call"] == attempted["call"]
        with TurnStore(state) as store:
            tools, runner = compose(store)
            saved, = runner.recover("chat")
            original_effect, = [effect for effect in saved["effects"] if effect["call_id"] == "check-1"]
            receipt, = tools.grants.list_receipts("chat", max_receipts=1, max_bytes=8192)
            assert receipt.grant.one_use and receipt.grant.proposal == proposal
            assert receipt.attempt_id == original_effect["effect_id"] and receipt.revision == 2
            if lost:
                assert saved["status"] == "needs_reconciliation" and saved["response"] is None
                assert original_effect["result"] is None and store.messages("chat") == []
                diagnostic, = [effect for effect in saved["effects"]
                                if effect["tool_call"]["type"] == "dispatch_observation"]
                assert terminal["phase"] == "failed" and terminal["registry_observation"]["phase"] == "completed"
                assert diagnostic["result"]["dispatch"] == terminal
                assert json.loads(terminal["result"]["output"])["native"]["state"] == "unknown"
                row, = store.recovery_page("chat", limit=1, max_effects=16, max_bytes=100000)["rows"]
                inspected = tools.inspect_admission(row, turn_id=saved["turn_id"],
                                                     effect_id=original_effect["effect_id"], max_effects=16)
                assert inspected.state == "admission_observed" and inspected.action == "await_readback"
                successor = {**arguments, "operation_id": "verify-8",
                             "revision": "sha256:" + hashlib.sha256(b"Python 3.15\r\n").hexdigest()}
                tools.grants.create(grant_permission(tools.proposal("verify_file", successor), source="user",
                                                     user_event_id="approved-successor", grant_id="successor",
                                                     now=100, expires_at=200, one_use=True))
                selection = GrantSelection("successor", 1)
                blocked(TurnRunner(client, tools, store, tool_observations=tools.observations))
                with tools.bind_stream(runner):
                    blocked(runner)
                try:
                    tools.dispatch(original_effect["tool_call"])
                except WorldDispatchError as error:
                    assert error.code == "needs_reconciliation"
                else:
                    raise AssertionError("original tool was redispatched")
                deadline = time.monotonic() + 10
                while True:
                    readback = world.read_process("verify-7")
                    if readback["state"] == "exited":
                        break
                    assert time.monotonic() < deadline, readback
                    time.sleep(0.02)
                assert readback["exit_code"] == 0 and readback["input_complete"] is True
                assert base64.b64decode(readback["stdout"]["base64"]) == b"verified\r\n"
                with tools.bind_stream(runner):
                    blocked(runner)
                assert runner.recover("chat") == [saved] and not tools.observations.events()
                print("needs_reconciliation: launches=1 receipts=1 unpublished")
            else:
                assert saved["status"] == "published" and original_effect["result"]["dispatch"] == terminal
                output = json.loads(original_effect["result"]["result"]["output"])
                assert output["verified"] is True and output["revision"] == revision and output["input_bytes"] == 13
                native = output["native"]
                assert native == world.read_process("verify-7") and native["exit_code"] == 0
                assert native["direct_child_exited"] and native["descendants_quiescent"]
                assert native["stdout"]["complete"] and native["stderr"]["complete"] and native["input_complete"]
                publication = json.loads(store.messages("chat")[-1]["content"])
                assert publication["messages"][-1] == {"role": "assistant", "content": "Verified Python 3.14."}
            assert launches == ["verify-7"] and len(admissions) == 1 and selections == ["check-1"]


def run_installed_snapshot(tmp_path, installed_cli, provider, *, lost):
    target = installed_cli[1]
    base, requests, replies = provider
    prefix = "/uncertain" if lost else "/verify"
    base = base.removesuffix("/v1") + prefix + "/v1"
    state = "uncertain.sqlite" if lost else "verification.sqlite"
    (tmp_path / "version.txt").write_bytes(ORIGINAL)
    call = tool_call("check-1", "verify_file", json.dumps(ARGUMENTS))
    replies.append(sse_reply(sse_wire(tool_stream(call, identity="verification"))))
    if not lost:
        replies.append(sse_reply(sse_wire(events("answer", "Verified Python 3.14."))))
    script = inspect.getsource(installed_snapshot_host) + "\ninstalled_snapshot_host()"
    run = subprocess.run([sys.executable, "-I", "-S", "-B", "-W", "error", "-c", script,
                          str(target), base, state, str(lost), CHILD], cwd=tmp_path,
                         capture_output=True, encoding="utf-8", timeout=60,
                         creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    print(run.stdout, end="")
    assert run.returncode == 0 and not run.stderr, run.stdout + run.stderr
    assert [request["path"] for request in requests] == [prefix + "/v1/responses"] * (1 if lost else 2)
    assert (tmp_path / "received.txt").read_bytes() == ORIGINAL
    assert (tmp_path / "version.txt").read_bytes() == b"Python 3.15\r\n"
    assert (tmp_path / "runs.txt").read_bytes() == b"verify-7\n"
    with closing(sqlite3.connect(tmp_path / "grants.sqlite")) as connection:
        assert connection.execute("SELECT call_id FROM plaino_grant_receipts").fetchall() == [("check-1",)]
    with closing(sqlite3.connect(tmp_path / state)) as connection:
        (encoded_call, encoded_result), = connection.execute(
            "SELECT tool_call_json,result_json FROM effects WHERE json_extract(tool_call_json,'$.name')='verify_file'")
        assert json.loads(encoded_call) == call
        assert connection.execute("SELECT count(*) FROM events WHERE kind='published'").fetchone() == (0 if lost else 1,)
        if lost:
            assert encoded_result is None and connection.execute("SELECT * FROM messages").fetchall() == []
        else:
            output = json.loads(encoded_result)["result"]
            first = requests[0]["body"]
            assert first["input"] == [{"role": "user", "content": "Verify again"}]
            assert [spec["name"] for spec in first["tools"]] == ["verify_file"]
            assert first["stream"] is True
            assert requests[1]["body"] == {**first, "input": [output], "previous_response_id": "verification"}
            assert "Python 3.14\\r\\n" not in output["output"]


def test_granted_snapshot_reaches_verifier_stdin(tmp_path, installed_cli, provider):
    run_installed_snapshot(tmp_path, installed_cli, provider, lost=False)


def test_lost_verifier_ack_stays_fenced(tmp_path, installed_cli, provider):
    run_installed_snapshot(tmp_path, installed_cli, provider, lost=True)
